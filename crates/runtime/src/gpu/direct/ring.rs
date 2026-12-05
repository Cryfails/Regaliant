//! Host-coherent stage 1 copies. Each recorder slot retains its GPU ranges.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk;

use super::counts::{BINDINGS, Price, UPLOAD};
use super::derive::DerivedMember;
use super::record::{MAX_MEMBERS, NotOwned, RECORD_BYTES};

pub const RING_BYTES: usize = 64 * 1024;

/// Shared byte budget, charged once per eligible card-read walk. Losing four
/// attempts returns the whole walk without waiting for another recorder.
#[derive(Default)]
pub struct FlipBudget(AtomicU64);

impl FlipBudget {
    fn reserve(&self, flip: u64, requested: usize) -> Option<usize> {
        const BITS: usize = 17;
        if flip >= 1 << (64 - BITS) || requested > RING_BYTES {
            return None;
        }
        let mut current = self.0.load(Relaxed);
        for _ in 0..4 {
            let old_flip = current >> BITS;
            if old_flip > flip {
                return None;
            }
            let used = if old_flip == flip {
                current as usize & ((1 << BITS) - 1)
            } else {
                0
            };
            let total = used + requested;
            if total > RING_BYTES {
                return None;
            }
            let next = (flip << BITS) | total as u64;
            match self.0.compare_exchange_weak(current, next, Relaxed, Relaxed) {
                Ok(_) => return Some(total),
                Err(latest) => current = latest,
            }
        }
        None
    }
}

#[derive(Clone, Copy, Default)]
struct Cursor {
    next: usize,
}

impl Cursor {
    fn reserve(&mut self, bytes: usize) -> Option<usize> {
        self.reserve_aligned(bytes, 4)
    }

    /// A range that starts on a multiple of `align` (a power of two, at least 4).
    fn reserve_aligned(&mut self, bytes: usize, align: usize) -> Option<usize> {
        let start = self.next.next_multiple_of(align.max(4));
        self.next = start.checked_add(bytes).filter(|&end| end <= RING_BYTES)?;
        Some(start)
    }
}

/// A walk's SGPR bytes in the ring. A uniform block's descriptor covers whole `uvec4`s: its range is
/// the block's bytes rounded up to 16, so the reservation covers that range, also at the ring's end
/// (a block that fits unrounded but not rounded is not owned).
fn reserve_sgpr(cursor: &mut Cursor, bytes: usize, align: usize) -> Option<usize> {
    cursor.reserve_aligned(bytes.next_multiple_of(16), align)
}

/// The offset alignment of a uniform block in the ring, the way the old fill computes it
/// (`exec.rs` `ubo_align`): the larger of the two minimum offset alignments and 16.
pub(in crate::gpu) fn ubo_align(min_uniform: u64, min_storage: u64) -> usize {
    min_uniform.max(min_storage).max(16) as usize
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
    pub flip_bytes: u64,
}

pub(super) trait Upload {
    fn stage(
        &mut self,
        flip: u64,
        sgpr: &[u32],
        card: Option<&[DerivedMember]>,
        price: &mut Price,
    ) -> Result<Uploaded, NotOwned>;
}

/// Both rings belong to one slot. C3 retains the slot or its lease until the
/// submission completes, and resets cursors only on proven slot reuse.
pub struct RecorderUpload<'a> {
    sgpr: Arc<Allocation>,
    indirect: Arc<Allocation>,
    sgpr_cursor: Cursor,
    indirect_cursor: Cursor,
    /// Where each walk's SGPR block starts: a uniform block inside it starts on a multiple of this
    /// from the block's base, so the base is one too (at most `ubo_align - 4` bytes of ring per walk).
    sgpr_align: usize,
    card_scratch: [u8; MAX_MEMBERS * RECORD_BYTES],
    budget: &'a FlipBudget,
}

impl<'a> RecorderUpload<'a> {
    /// Maps the buffers at startup. No frame path calls this.
    pub fn new(budget: &'a FlipBudget) -> Result<Self, String> {
        // Storage for the push interface's block, uniform for a uniform pair's blocks.
        let sgpr = Allocation::new(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::UNIFORM_BUFFER)?;
        let indirect = Allocation::new(vk::BufferUsageFlags::INDIRECT_BUFFER)?;
        let limits = &crate::gpu::vk::ctx().limits;
        Ok(Self {
            sgpr_align: ubo_align(limits.min_uniform_buffer_offset_alignment, limits.min_storage_buffer_offset_alignment),
            sgpr,
            indirect,
            budget,
            sgpr_cursor: Cursor::default(),
            indirect_cursor: Cursor::default(),
            card_scratch: [0; MAX_MEMBERS * RECORD_BYTES],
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

pub(super) fn pack_records(members: &[DerivedMember], bytes: &mut [u8]) {
    // Only set bits have frozen records. Holes keep their bit offsets and
    // no indirect call can reach them.
    bytes.fill(0);
    for member in members {
        let offset = usize::from(member.bit) * RECORD_BYTES;
        bytes[offset..][..RECORD_BYTES].copy_from_slice(&record_bytes(member.words));
    }
}

impl Upload for RecorderUpload<'_> {
    fn stage(
        &mut self,
        flip: u64,
        sgpr: &[u32],
        card: Option<&[DerivedMember]>,
        price: &mut Price,
    ) -> Result<Uploaded, NotOwned> {
        let mut sgpr_cursor = self.sgpr_cursor;
        let mut indirect_cursor = self.indirect_cursor;
        let sgpr_bytes = std::mem::size_of_val(sgpr);
        let sgpr_base = reserve_sgpr(&mut sgpr_cursor, sgpr_bytes, self.sgpr_align)
            .ok_or(NotOwned::reason("sgpr_ring_full"))?;
        let mut uploaded = Uploaded {
            sgpr: self.sgpr.buffer,
            sgpr_base: sgpr_base as u64,
            sgpr_range: RING_BYTES as u64,
            ..Uploaded::default()
        };
        if let Some(members) = card {
            price.phase(UPLOAD, || {
                let size = card_bytes(members);
                let base = indirect_cursor
                    .reserve(size)
                    .ok_or(NotOwned::at("ring_full", "indirect_ring_full", 0))?;
                let flip_bytes =
                    self.budget
                        .reserve(flip, size)
                        .ok_or(NotOwned::at("ring_full", "indirect_flip_budget", 0))?;
                let packed = &mut self.card_scratch[..size];
                pack_records(members, packed);
                unsafe { self.indirect.write(base, packed) };
                uploaded.indirect = self.indirect.buffer;
                uploaded.indirect_base = base as u64;
                uploaded.copied_records = members.len() as u64;
                uploaded.copy_bytes = size as u64;
                uploaded.flip_bytes = flip_bytes as u64;
                Ok(())
            })?;
        }
        price.phase(BINDINGS, || {
            let bytes = unsafe { std::slice::from_raw_parts(sgpr.as_ptr().cast::<u8>(), sgpr_bytes) };
            unsafe { self.sgpr.write(sgpr_base, bytes) };
        });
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
        assert_eq!(budget.reserve(1, RING_BYTES - 20), Some(RING_BYTES - 20));
        assert_eq!(budget.reserve(1, 40), None);
        assert_eq!(budget.reserve(1, 20), Some(RING_BYTES));
        assert_eq!(budget.reserve(1, 20), None);
        assert_eq!(budget.reserve(2, 20), Some(20));
        assert_eq!(budget.reserve(1, 20), None);
        assert_eq!(cursor.reserve(RING_BYTES - 4), Some(0));
        assert_eq!(cursor.reserve(8), None);
        assert_eq!(cursor.reserve(4), Some(RING_BYTES - 4));
        assert_eq!(cursor.reserve(4), None);
    }

    #[test]
    fn the_reservation_covers_the_rounded_range_also_at_the_rings_end() {
        // 98 dwords are 392 bytes, a 400 byte uniform range.
        let mut cursor = Cursor { next: RING_BYTES - 396 };
        assert_eq!(reserve_sgpr(&mut cursor, 392, 4), None, "400 bytes do not fit in 396");
        assert_eq!(cursor.next, RING_BYTES - 396, "a refusal moves nothing");
        let mut cursor = Cursor { next: RING_BYTES - 400 };
        assert_eq!(reserve_sgpr(&mut cursor, 392, 4), Some(RING_BYTES - 400));
        assert_eq!(cursor.next, RING_BYTES, "the whole range is taken");
        // The next block starts after the range, not after the 392 bytes.
        let mut cursor = Cursor::default();
        assert_eq!(reserve_sgpr(&mut cursor, 392, 64), Some(0));
        assert_eq!(reserve_sgpr(&mut cursor, 8, 64), Some(448));
        // Whole uvec4s only: 40 bytes reserve 48.
        let mut cursor = Cursor::default();
        assert_eq!((reserve_sgpr(&mut cursor, 40, 16), cursor.next), (Some(0), 48));
    }

    #[test]
    fn a_uniform_block_starts_on_the_ubo_alignment() {
        // The old fill's alignment: the larger minimum, and never under 16.
        assert_eq!((ubo_align(4, 4), ubo_align(256, 16), ubo_align(16, 64), ubo_align(0, 0)), (16, 256, 64, 16));
        let mut cursor = Cursor::default();
        assert_eq!(cursor.reserve_aligned(400, 64), Some(0));
        assert_eq!(cursor.reserve_aligned(8, 64), Some(448));
        assert_eq!(cursor.reserve(4), Some(456), "a plain reserve is still 4 aligned");
        assert_eq!(cursor.reserve_aligned(RING_BYTES - 448, 64), None, "the padding counts against the ring");
        assert_eq!(Cursor::default().reserve_aligned(RING_BYTES, 256), Some(0));
    }
}
