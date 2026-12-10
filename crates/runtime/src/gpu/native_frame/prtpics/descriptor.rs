//! The picture resolver uses its own bounded ring during flagged replay.
//! Shader diagnostics can fill the frame ring without displacing picture records.
use super::super::{issue::seam::Hole, ring};
use crate::gpu::vk::ctx;
use ash::vk;

// desc_resolve evaluates up to eight word chains, with at most one USE_POINTER_CANONICAL
// per op. A key miss adds five USE_KEYMISS_WORDS records and one HOLE. Every other
// outcome adds at most one USE or HOLE after the chains.
const RECORDS_PER_JOB: usize = 8 * rdna::kernels::RESOLVE_MAX_OPS + 6;
const CAPACITY: usize = 4096;

pub(in super::super) struct Ring {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    address: u64,
    capacity: u32,
    pending: bool,
    uses: Vec<ring::UseEntry>,
    holes: Vec<Hole>,
    overflow: bool,
}

// SAFETY: The replay recorder owns this persistent mapping and submits on one queue.
unsafe impl Send for Ring {}

impl Ring {
    pub fn new() -> Result<Self, String> {
        Self::with_capacity(CAPACITY)
    }

    fn with_capacity(capacity: usize) -> Result<Self, String> {
        assert!(capacity >= RECORDS_PER_JOB);
        let bytes = ring::HEADER_BYTES + capacity * ring::ENTRY_BYTES;
        let c = ctx();
        let (buffer, memory, mapped) = c.host_buffer(
            bytes as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        let ring = Self {
            buffer,
            memory,
            mapped,
            address: c.buffer_address(buffer),
            capacity: capacity as u32,
            pending: false,
            uses: Vec::new(),
            holes: Vec::new(),
            overflow: false,
        };
        if ring.address == 0 {
            return Err("prt_picture_descriptor_ring_no_address".into());
        }
        Ok(ring)
    }

    pub fn job_limit(&self) -> usize {
        self.capacity as usize / RECORDS_PER_JOB
    }

    pub fn begin_batch(&mut self) -> Result<u64, &'static str> {
        if self.pending {
            return Err("prt_picture_descriptor_ring_fence_pending");
        }
        // Vulkan Synchronization, Host Write Ordering Guarantees: "The first
        // synchronization scope includes execution of vkQueueSubmit". The
        // host writes the coherent header before submit and only after reuse is safe.
        let header = [0, self.capacity, 0, 0].map(u32::to_le_bytes);
        unsafe {
            std::ptr::copy_nonoverlapping(header.as_ptr().cast(), self.mapped, ring::HEADER_BYTES);
        }
        self.pending = true;
        Ok(self.address)
    }

    pub fn drain_after_fence(&mut self) {
        if !std::mem::take(&mut self.pending) {
            return;
        }
        // VkRecorder's ring barrier covers all shader writes, including this
        // buffer. The fence completes that dependency before the host reads it.
        let header = unsafe { std::slice::from_raw_parts(self.mapped, ring::HEADER_BYTES) };
        let count = u32::from_le_bytes(header[..4].try_into().unwrap()).min(self.capacity);
        let len = ring::HEADER_BYTES + count as usize * ring::ENTRY_BYTES;
        let bytes = unsafe { std::slice::from_raw_parts(self.mapped, len) };
        self.uses.extend(ring::uses_from_bytes(bytes));
        let holes = ring::holes_from_bytes(bytes);
        self.overflow |= holes.iter().any(|h| h.name == ring::RING_OVERFLOW);
        self.holes.extend(holes);
    }

    pub fn uses_after_fence(&self, cursor: &mut usize) -> (&[ring::UseEntry], bool) {
        let start = *cursor;
        *cursor = self.uses.len();
        (&self.uses[start..], self.overflow)
    }

    pub fn take_diagnostics(&mut self, holes: &mut Vec<Hole>, uses: &mut Vec<ring::UseEntry>) {
        holes.append(&mut self.holes);
        uses.append(&mut self.uses);
    }

    pub fn clear_frame(&mut self) {
        debug_assert!(!self.pending);
        self.uses.clear();
        self.holes.clear();
        self.overflow = false;
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        let device = &ctx().device;
        unsafe {
            device.unmap_memory(self.memory);
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::{
        issue::{arena::Written, barrier::VkRecorder, seam::Recorder},
        resolve::{Job, record_picture_batches},
    };
    use rdna::translate::ring::{KIND_USE, USE_IMAGE};
    use std::sync::Arc;

    fn image_use(slot: u32) -> [u32; 8] {
        [9, USE_IMAGE, 4, 0, 2, KIND_USE, slot, 0]
    }

    #[test]
    fn tiny_picture_ring_recycles_after_each_fence_even_if_the_frame_ring_is_full() {
        let _one = crate::mem::test_state::DEVICE.lock();
        if let Err(e) = crate::gpu::vk::init() {
            eprintln!("PRT picture descriptor ring device unavailable: {e}");
            return;
        }
        let mut rec = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
        assert!(rec.picture_resolve_jobs().is_none());
        if rec.ring().address() == 0 {
            rec.enable_picture_descriptors().unwrap();
            assert!(rec.picture_resolve_jobs().is_none());
            return;
        }
        rec.submit_wait().unwrap();
        let full_frame_ring = [1, 1, 0, 0]
            .into_iter()
            .chain(image_use(99))
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        rec.ring().seed(&full_frame_ring);

        let tiny = Ring::with_capacity(RECORDS_PER_JOB).unwrap();
        let address = tiny.address;
        let buffer = tiny.buffer;
        rec.set_test_picture_descriptors(tiny);
        let jobs = (1..=3)
            .map(|slot| Job::table_entry(Vec::new(), slot, 4))
            .collect::<Vec<_>>();
        let limit = rec.picture_resolve_jobs().unwrap();
        assert_eq!(limit, 1);
        let mut chunk_number = 0u32;
        let start = rec.recording();
        record_picture_batches(&mut rec, limit, &jobs, 0, |cb, chunk, stamp, ring| {
            assert_eq!(ring, address);
            assert_eq!(stamp.recording, start + u64::from(chunk_number));
            assert_eq!(chunk.len(), 1);
            chunk_number += 1;
            // Make each device batch exactly full. Include the picture entry
            // last so losing even one ring record loses a texture.
            let n = RECORDS_PER_JOB as u32;
            let mut words = vec![n, n, 0, 0];
            for _ in 1..n {
                words.extend([
                    9,
                    rdna::kernels::USE_POINTER_CANONICAL,
                    0,
                    0,
                    2,
                    KIND_USE,
                    0,
                    0,
                ]);
            }
            words.extend(image_use(chunk[0].out));
            let bytes = words
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>();
            unsafe { ctx().device.cmd_update_buffer(cb, buffer, 0, &bytes) };
            Ok(true)
        })
        .unwrap();
        assert_eq!(rec.recording(), start + 2);
        rec.submit_wait().unwrap();
        let ring = rec.picture_descriptors().unwrap();
        let mut cursor = 0;
        let (uses, overflow) = ring.uses_after_fence(&mut cursor);
        assert!(!overflow);
        let slots = uses
            .iter()
            .filter(|u| u.code == USE_IMAGE)
            .map(|u| u.extra)
            .collect::<Vec<_>>();
        assert_eq!(slots, [1, 2, 3]);
        assert!(ring.uses_after_fence(&mut cursor).0.is_empty());
        let (mut holes, mut uses) = rec.ring().after_fence();
        assert!(holes.is_empty());
        assert_eq!(uses[0].extra, 99);
        rec.picture_descriptors()
            .unwrap()
            .take_diagnostics(&mut holes, &mut uses);
        assert!(holes.is_empty());
        assert_eq!(uses.len(), 1 + 3 * RECORDS_PER_JOB);
    }
}
