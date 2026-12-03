//! Host-coherent stage 1 copies. Each recorder slot retains its GPU ranges.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk;

use super::derive::DerivedMember;
use super::record::{NotOwned, RECORD_BYTES};

pub const RING_BYTES: usize = 64 * 1024;

/// Shared byte budget, charged once per eligible card-read walk. Losing four
/// attempts returns the whole walk without waiting for another recorder.
#[derive(Default)]
pub struct FlipBudget(AtomicU64);

impl FlipBudget {
    fn reserve(&self, flip: u64, requested: usize) -> bool {
        const BITS: usize = 17;
        if flip >= 1 << (64 - BITS) || requested > RING_BYTES {
            return false;
        }
        let mut current = self.0.load(Relaxed);
        for _ in 0..4 {
            let old_flip = current >> BITS;
            if old_flip > flip {
                return false;
            }
            let used = if old_flip == flip {
                current as usize & ((1 << BITS) - 1)
            } else {
                0
            };
            let next = used + requested;
            if next > RING_BYTES {
                return false;
            }
            let next = (flip << BITS) | next as u64;
            match self.0.compare_exchange_weak(current, next, Relaxed, Relaxed) {
                Ok(_) => return true,
                Err(latest) => current = latest,
            }
        }
        false
    }
}

#[derive(Clone, Copy, Default)]
struct Cursor {
    next: usize,
}

impl Cursor {
    fn reserve(&mut self, bytes: usize) -> Option<usize> {
        let start = self.next.next_multiple_of(4);
        self.next = start.checked_add(bytes).filter(|&end| end <= RING_BYTES)?;
        Some(start)
    }
}

pub struct Allocation {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    pointer: usize,
}

impl Allocation {
    fn new(usage: vk::BufferUsageFlags) -> Result<Arc<Self>, String> {
        let (buffer, memory, pointer) = crate::gpu::vk::ctx().host_buffer(RING_BYTES as u64, usage)?;
        Ok(Arc::new(Self {
            buffer,
            memory,
            pointer: pointer as usize,
        }))
    }

    /// The slot owns a non-overlapping, newly reserved range. The mapped
    /// allocation is coherent, and its GPU uses start after recording.
    unsafe fn write(&self, offset: usize, bytes: &[u8]) {
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (self.pointer as *mut u8).add(offset), bytes.len()) };
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        if !crate::gpu::shutting_down() {
            let d = &crate::gpu::vk::ctx().device;
            unsafe {
                d.unmap_memory(self.memory);
                d.destroy_buffer(self.buffer, None);
                d.free_memory(self.memory, None);
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct Uploaded {
    pub sgpr: vk::Buffer,
    pub sgpr_base: u64,
    pub sgpr_range: u64,
    pub indirect: vk::Buffer,
    pub indirect_base: u64,
    pub copied_records: u64,
    pub copy_bytes: u64,
}

pub(super) trait Upload {
    fn stage(&mut self, flip: u64, sgpr: &[u32], card: Option<&[DerivedMember]>) -> Result<Uploaded, NotOwned>;
}

/// Both rings belong to one slot. C3 retains the slot or its lease until the
/// submission completes, and resets cursors only on proven slot reuse.
pub struct RecorderUpload<'a> {
    sgpr: Arc<Allocation>,
    indirect: Arc<Allocation>,
    sgpr_cursor: Cursor,
    indirect_cursor: Cursor,
    budget: &'a FlipBudget,
}

impl<'a> RecorderUpload<'a> {
    /// Maps the buffers at startup. No frame path calls this.
    pub fn new(budget: &'a FlipBudget) -> Result<Self, String> {
        let sgpr = Allocation::new(vk::BufferUsageFlags::STORAGE_BUFFER)?;
        let indirect = Allocation::new(vk::BufferUsageFlags::INDIRECT_BUFFER)?;
        Ok(Self {
            sgpr,
            indirect,
            budget,
            sgpr_cursor: Cursor::default(),
            indirect_cursor: Cursor::default(),
        })
    }

    pub fn lease(&self) -> [Arc<Allocation>; 2] {
        [self.sgpr.clone(), self.indirect.clone()]
    }

    /// All GPU work previously recorded in this slot must be complete.
    pub unsafe fn gpu_completed(&mut self) {
        self.sgpr_cursor = Cursor::default();
        self.indirect_cursor = Cursor::default();
    }
}

pub(super) fn card_bytes(members: &[DerivedMember]) -> usize {
    members.last().map_or(0, |m| (usize::from(m.bit) + 1) * RECORD_BYTES)
}

pub(super) fn record_bytes(words: [u32; 5]) -> [u8; RECORD_BYTES] {
    let mut out = [0; RECORD_BYTES];
    for (dst, word) in out.chunks_exact_mut(4).zip(words) {
        dst.copy_from_slice(&word.to_le_bytes());
    }
    out
}

impl Upload for RecorderUpload<'_> {
    fn stage(&mut self, flip: u64, sgpr: &[u32], card: Option<&[DerivedMember]>) -> Result<Uploaded, NotOwned> {
        let mut sgpr_cursor = self.sgpr_cursor;
        let mut indirect_cursor = self.indirect_cursor;
        let sgpr_bytes = std::mem::size_of_val(sgpr);
        let sgpr_base = sgpr_cursor
            .reserve(sgpr_bytes)
            .ok_or(NotOwned::reason("sgpr_ring_full"))?;
        let mut uploaded = Uploaded {
            sgpr: self.sgpr.buffer,
            sgpr_base: sgpr_base as u64,
            sgpr_range: RING_BYTES as u64,
            ..Uploaded::default()
        };
        if let Some(members) = card {
            let reserved = card_bytes(members);
            let base = indirect_cursor
                .reserve(reserved)
                .ok_or(NotOwned::reason("indirect_ring_full"))?;
            if !self.budget.reserve(flip, reserved) {
                return Err(NotOwned::reason("indirect_flip_budget"));
            }
            for member in members {
                let offset = base + usize::from(member.bit) * RECORD_BYTES;
                unsafe { self.indirect.write(offset, &record_bytes(member.words)) };
            }
            uploaded.indirect = self.indirect.buffer;
            uploaded.indirect_base = base as u64;
            uploaded.copied_records = members.len() as u64;
            uploaded.copy_bytes = (members.len() * RECORD_BYTES) as u64;
        }
        let bytes = unsafe { std::slice::from_raw_parts(sgpr.as_ptr().cast::<u8>(), sgpr_bytes) };
        unsafe { self.sgpr.write(sgpr_base, bytes) };
        self.sgpr_cursor = sgpr_cursor;
        self.indirect_cursor = indirect_cursor;
        Ok(uploaded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budgets_and_cursors_return_whole_walks() {
        let budget = FlipBudget::default();
        let mut cursor = Cursor::default();
        assert!(budget.reserve(1, RING_BYTES - 20));
        assert!(!budget.reserve(1, 40));
        assert!(budget.reserve(1, 20));
        assert!(!budget.reserve(1, 20));
        assert!(budget.reserve(2, 20));
        assert!(!budget.reserve(1, 20));
        assert_eq!(cursor.reserve(RING_BYTES - 4), Some(0));
        assert_eq!(cursor.reserve(8), None);
        assert_eq!(cursor.reserve(4), Some(RING_BYTES - 4));
        assert_eq!(cursor.reserve(4), None);
    }
}
