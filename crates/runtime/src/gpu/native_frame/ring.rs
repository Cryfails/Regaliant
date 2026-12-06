//! The GPU refusal ring (GPU-data plan, step 5, contract C1): one engine buffer a shader appends to when it refuses
//! to resolve something, read by the host after the frame's last fence and turned into named holes.
//!
//! Layout (little endian). Header, 16 bytes: `{count, cap, overflow, frame}`. Then `cap` entries of 32 bytes each:
//! `{seq u32, code u32, addr u64, detail u32, kind u32, extra u64}`. A shader takes a slot with one atomic add on
//! `count`; a slot at or past `cap` is not written and sets `overflow` instead.
//!
//! * `seq` is the command's sequence number (the walk's `At::seq`) and `detail` is its queue (`At::queue`).
//! * `kind` is [`KIND_HOLE`] or [`KIND_USE`]. A HOLE entry is a refusal and becomes a named hole. A USE entry records
//!   what a GPU-resolved read bound; it is written only by a replay or test translator option and is never a hole
//!   here (a shipping shader never writes one).
//! * `code` names the refusal through the one fixed table below ([`code_name`]).
//!
//! The ring is reset at frame start (one `vkCmdUpdateBuffer` of the 16-byte header, which sets `cap` and `frame`) and
//! read only after the frame's final fence ([`Ring::holes_after_fence`]); nothing is read inside the frame. Its
//! device address is carried in `seam::Ctx::ring` for the shaders that append to it.
//!
//! Vulkan rules this relies on, from the Vulkan specification: `vkCmdUpdateBuffer` needs `TRANSFER_DST` usage, a
//! 4-byte aligned offset and size, and a size of at most 65536 bytes; a shader write becomes visible to a host read
//! only through a memory dependency whose destination is `PIPELINE_STAGE_2_HOST` and access `ACCESS_2_HOST_READ`,
//! recorded before the submit whose fence the host then waits on.

use super::issue::seam::Hole;
use super::compute::At;
use crate::gpu::vk::ctx;
use ash::vk;

pub const HEADER_BYTES: usize = 16;
pub const ENTRY_BYTES: usize = 32;
/// Entries the ring holds (a clean frame has none).
pub const CAP: u32 = 4096;
pub const KIND_HOLE: u32 = 0;
pub const KIND_USE: u32 = 1;

/// The hole for a count or overflow bit past the ring's capacity: some refusals were not recorded.
pub const RING_OVERFLOW: &str = "ring_overflow";
/// An entry whose code is not in the table, or whose kind is neither HOLE nor USE.
pub const RING_CODE_UNKNOWN: &str = "ring_code_unknown";

/// A destination-select component of an image descriptor was SEL_1 (RDNA2 ISA, the image resource's dst_sel fields);
/// refused, never mapped to 0.
pub const CODE_DESC_GPU_DST_SEL_ONE: u32 = 1;

/// The fixed table from a ring code to its hole name. Code 0 is not a code (a zeroed entry).
pub fn code_name(code: u32) -> Option<&'static str> {
    match code {
        CODE_DESC_GPU_DST_SEL_ONE => Some("desc_gpu_dst_sel_one"),
        _ => None,
    }
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

/// The holes a ring's bytes name, in slot order; `ring_overflow` (address 0) last when `overflow` is set or `count`
/// is past what the ring holds.
pub fn holes_from_bytes(b: &[u8]) -> Vec<Hole> {
    let mut out = Vec::new();
    if b.len() < HEADER_BYTES {
        return out;
    }
    let (count, cap, overflow) = (u32_at(b, 0), u32_at(b, 4), u32_at(b, 8));
    let fits = ((b.len() - HEADER_BYTES) / ENTRY_BYTES) as u32;
    let room = cap.min(fits);
    for i in 0..count.min(room) as usize {
        let o = HEADER_BYTES + i * ENTRY_BYTES;
        let (seq, code, addr, detail, kind) = (u32_at(b, o), u32_at(b, o + 4), u64_at(b, o + 8), u32_at(b, o + 16), u32_at(b, o + 20));
        match (kind, code_name(code)) {
            (KIND_USE, _) => {}
            (KIND_HOLE, Some(name)) => {
                let mut h = Hole::new(name, addr);
                h.at = Some(At { queue: detail, submit: 0, packet: addr, seq: u64::from(seq) });
                out.push(h);
            }
            _ => out.push(Hole::new(RING_CODE_UNKNOWN, addr)),
        }
    }
    if overflow != 0 || count > room {
        out.push(Hole::new(RING_OVERFLOW, 0));
    }
    out
}

pub struct Ring {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ptr: *mut u8,
    addr: u64,
    /// Frames this ring was reset for (the header's `frame`).
    frame: u32,
}

// SAFETY: the mapped pointer is the ring's own memory; the walk is the only user.
unsafe impl Send for Ring {}

impl Ring {
    const BYTES: u64 = (HEADER_BYTES + CAP as usize * ENTRY_BYTES) as u64;

    /// A storage buffer with a device address, in host-visible coherent memory, mapped for good.
    pub fn create() -> Result<Ring, String> {
        let c = ctx();
        let (buffer, memory, ptr) = c.host_buffer(Self::BYTES, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST)?;
        let addr = c.buffer_address(buffer);
        unsafe { std::ptr::write_bytes(ptr, 0, HEADER_BYTES) };
        Ok(Ring { buffer, memory, ptr, addr, frame: 0 })
    }

    /// The buffer's device address (0 when the device has none).
    pub fn address(&self) -> u64 {
        self.addr
    }

    /// Records the frame-start reset: the 16-byte header becomes `{0, CAP, 0, frame}`, and the write is made visible
    /// to every later command.
    pub fn reset(&mut self, cb: vk::CommandBuffer) {
        let c = ctx();
        let mut h = [0u8; HEADER_BYTES];
        h[4..8].copy_from_slice(&CAP.to_le_bytes());
        h[12..16].copy_from_slice(&self.frame.to_le_bytes());
        self.frame = self.frame.wrapping_add(1);
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        unsafe {
            c.device.cmd_update_buffer(cb, self.buffer, 0, &h);
            c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb));
        }
    }

    /// Records the dependency that makes the ring's shader writes visible to the host; goes before a submit whose
    /// fence the host waits on.
    pub fn to_host(&self, cb: vk::CommandBuffer) {
        let c = ctx();
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        unsafe { c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb)) };
    }

    /// The bytes the host sees. Only after the fence of the submit that ended with [`Ring::to_host`].
    pub fn bytes(&self) -> Vec<u8> {
        let mut v = vec![0u8; Self::BYTES as usize];
        unsafe { std::ptr::copy_nonoverlapping(self.ptr, v.as_mut_ptr(), v.len()) };
        v
    }

    /// The holes the frame's shaders named. Read after the frame's final fence (replay and test builds; a live
    /// frame reads it late, for the log only).
    pub fn holes_after_fence(&self) -> Vec<Hole> {
        holes_from_bytes(&self.bytes())
    }

    /// Test seed: bytes written into the mapped ring as a shader would have left them.
    #[cfg(test)]
    pub fn seed(&self, b: &[u8]) {
        assert!(b.len() as u64 <= Self::BYTES);
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), self.ptr, b.len()) };
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        let c = ctx();
        unsafe {
            c.device.destroy_buffer(self.buffer, None);
            c.device.free_memory(self.memory, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring_bytes(count: u32, cap: u32, overflow: u32, entries: &[(u32, u32, u64, u32, u32)]) -> Vec<u8> {
        let mut b = vec![0u8; HEADER_BYTES + cap as usize * ENTRY_BYTES];
        b[0..4].copy_from_slice(&count.to_le_bytes());
        b[4..8].copy_from_slice(&cap.to_le_bytes());
        b[8..12].copy_from_slice(&overflow.to_le_bytes());
        for (i, (seq, code, addr, detail, kind)) in entries.iter().enumerate() {
            let o = HEADER_BYTES + i * ENTRY_BYTES;
            b[o..o + 4].copy_from_slice(&seq.to_le_bytes());
            b[o + 4..o + 8].copy_from_slice(&code.to_le_bytes());
            b[o + 8..o + 16].copy_from_slice(&addr.to_le_bytes());
            b[o + 16..o + 20].copy_from_slice(&detail.to_le_bytes());
            b[o + 20..o + 24].copy_from_slice(&kind.to_le_bytes());
        }
        b
    }

    #[test]
    fn a_seeded_entry_is_one_hole_with_its_seq_and_address() {
        let b = ring_bytes(1, 8, 0, &[(77, CODE_DESC_GPU_DST_SEL_ONE, 0xdead_0000, 2, KIND_HOLE)]);
        let h = holes_from_bytes(&b);
        assert_eq!(h.len(), 1);
        assert_eq!(h[0].name, "desc_gpu_dst_sel_one");
        assert_eq!(h[0].addr, 0xdead_0000);
        assert_eq!(h[0].at.map(|a| (a.queue, a.seq)), Some((2, 77)));
        assert_eq!(h[0].to_string(), "hole desc_gpu_dst_sel_one 0xdead0000 q2 #77");
    }

    #[test]
    fn an_empty_ring_and_a_use_entry_name_nothing() {
        assert!(holes_from_bytes(&ring_bytes(0, 8, 0, &[])).is_empty());
        assert!(holes_from_bytes(&ring_bytes(1, 8, 0, &[(1, 5, 0x10, 0, KIND_USE)])).is_empty());
    }

    #[test]
    fn overflow_is_ring_overflow_after_the_recorded_entries() {
        let e = (3, CODE_DESC_GPU_DST_SEL_ONE, 0x40, 0, KIND_HOLE);
        let h = holes_from_bytes(&ring_bytes(2, 2, 1, &[e, e]));
        assert_eq!(h.iter().map(|h| h.name.as_str()).collect::<Vec<_>>(), ["desc_gpu_dst_sel_one", "desc_gpu_dst_sel_one", "ring_overflow"]);
        // A count past the capacity without the bit is the same overflow; entries past the ring are never read.
        let h = holes_from_bytes(&ring_bytes(5, 2, 0, &[e, e]));
        assert_eq!(h.len(), 3);
        assert_eq!(h[2].name, RING_OVERFLOW);
    }

    #[test]
    fn an_unknown_code_or_kind_is_named_not_dropped() {
        let h = holes_from_bytes(&ring_bytes(2, 4, 0, &[(1, 99, 0x20, 0, KIND_HOLE), (1, 1, 0x30, 0, 7)]));
        assert_eq!(h.iter().map(|h| (h.name.as_str(), h.addr)).collect::<Vec<_>>(), [(RING_CODE_UNKNOWN, 0x20), (RING_CODE_UNKNOWN, 0x30)]);
    }

    /// Needs a device: `cargo test ... ring_on_the_device -- --ignored`. A reset writes the header; seeded entries
    /// come back through the host after a fence.
    #[test]
    #[ignore]
    fn ring_on_the_device() {
        crate::gpu::vk::init().unwrap();
        let written = std::sync::Arc::new(super::super::issue::arena::Written::default());
        let mut r = super::super::issue::barrier::VkRecorder::new(vec![], written).unwrap();
        r.submit_wait().unwrap();
        let ring = r.ring();
        let b = ring.bytes();
        assert_eq!((u32_at(&b, 0), u32_at(&b, 4), u32_at(&b, 8)), (0, CAP, 0), "reset by the recorder");
        assert!(ring.holes_after_fence().is_empty());
        ring.seed(&ring_bytes(1, CAP, 0, &[(9, CODE_DESC_GPU_DST_SEL_ONE, 0x1234, 1, KIND_HOLE)]));
        let h = ring.holes_after_fence();
        assert_eq!((h.len(), h[0].addr), (1, 0x1234));
    }
}
