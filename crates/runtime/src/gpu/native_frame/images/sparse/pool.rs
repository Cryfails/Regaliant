//! The sparse page pool (piece prtb3bind): device-local chunks of 64 MiB cut into 64 KiB pages, a free list, and the rule for when a freed page may be
//! used again. Pure: the device memory itself is made by the caller's `grow` (the submit backend's `alloc_chunk`), the pool only numbers chunks and
//! hands out page runs.
//!
//! Sources, quoted from the Vulkan specification (Sparse Resources):
//! - A sparse image block is as large as `VkMemoryRequirements::alignment`; "All currently defined standard sparse image block shapes are 64 KB in
//!   size." The page is therefore 64 KiB; a request is rounded up to whole pages and aligned to the image's own alignment.
//! - `VkSparseMemoryBind` / `VkSparseImageMemoryBind`: "memory and memoryOffset must match the memory requirements" of the image, so the memory type
//!   comes from the image's `memoryTypeBits` (`pick_memory_type`), never from a card or vendor.
//! - "sparse binding operations are not automatically ordered against command buffer execution": memory unbound by a bind batch may be bound again only
//!   after that batch has executed, which the bind timeline's value shows. A page freed by an unbind joins the free list only when the batch's
//!   bind value has passed (`PagePool::reclaim`).
//!
//! Refusal: a request the pool cannot serve (no memory type allowed by the image's bits is device-local, a request larger than a chunk, an alignment a
//! page cannot honour, or the device refusing a new chunk) is `prt_page_pool_full`: the image takes route C (the dense fallback); nothing here
//! stops a read.
//!
//! Per-frame cost: none (the pool is touched only when a pool of the game changes: an allocation walks the free list of one memory type once).

use ash::vk;
use rdna::seal::{Evaluation, EvaluationPolicy, Off};
use std::collections::{BTreeMap, VecDeque};

use super::PageRef;
use crate::gpu::native_frame::images::name;

/// One page of the pool, in bytes (the standard sparse image block size, 64 KiB).
pub const PAGE: u64 = 64 * 1024;
/// One chunk of device memory, in bytes (64 MiB).
pub const CHUNK: u64 = 64 * 1024 * 1024;
/// Pages in a chunk.
pub const CHUNK_PAGES: u32 = (CHUNK / PAGE) as u32;

/// The free pages of one memory type: runs of pages by (chunk, first page), and the runs an unbind has freed that wait for their bind value.
#[derive(Default)]
pub struct PagePool {
    free: BTreeMap<(u32, u32), u32>,
    /// (bind value that frees them, chunk, first page, pages), in value order.
    pending: VecDeque<(u64, u32, u32, u32)>,
}

impl PagePool {
    /// Adds a new chunk, every page free.
    pub fn add_chunk(&mut self, chunk: u32) {
        self.free_run(chunk, 0, CHUNK_PAGES);
    }

    fn free_run(&mut self, chunk: u32, first: u32, n: u32) {
        let (mut first, mut n) = (first, n);
        // Join the run before it and the run after it.
        if let Some((&(c, f), &len)) = self.free.range(..(chunk, first)).next_back() {
            if c == chunk && f + len == first {
                self.free.remove(&(c, f));
                first = f;
                n += len;
            }
        }
        if let Some(&len) = self.free.get(&(chunk, first + n)) {
            self.free.remove(&(chunk, first + n));
            n += len;
        }
        self.free.insert((chunk, first), n);
    }

    /// `pages` free pages starting at a multiple of `align_pages` in their chunk, first fit. None: no free run fits (grow, or refuse).
    pub fn alloc(&mut self, pages: u32, align_pages: u32) -> Option<(u32, u32)> {
        let align = align_pages.max(1);
        let hit = self.free.iter().find_map(|(&(c, f), &len)| {
            let start = f.div_ceil(align) * align;
            (start + pages <= f + len).then_some((c, f, len, start))
        })?;
        let (c, f, len, start) = hit;
        self.free.remove(&(c, f));
        if start > f {
            self.free.insert((c, f), start - f);
        }
        let end = start + pages;
        if end < f + len {
            self.free.insert((c, end), f + len - end);
        }
        Some((c, start))
    }

    /// Gives pages back that were never bound (an allocation of a change set that failed), reusable at once.
    pub fn free_now(&mut self, chunk: u32, first: u32, pages: u32) {
        self.free_run(chunk, first, pages);
    }

    /// Gives pages back that an unbind frees: they are reusable once bind value `value` has passed. Values are queued in non-decreasing order.
    pub fn free_after(&mut self, chunk: u32, first: u32, pages: u32, value: u64) {
        debug_assert!(self.pending.back().is_none_or(|p| p.0 <= value), "bind values only grow");
        self.pending.push_back((value, chunk, first, pages));
    }

    /// The bind timeline has passed `passed`: every run freed by a batch with a value at most that is free again. Returns the pages released.
    pub fn reclaim(&mut self, passed: u64) -> u32 {
        let mut n = 0;
        while let Some(&(v, c, f, p)) = self.pending.front() {
            if v > passed {
                break;
            }
            self.pending.pop_front();
            self.free_run(c, f, p);
            n += p;
        }
        n
    }

    /// Some freed run is waiting for its bind value.
    pub fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Free pages now, and pages waiting for their bind value.
    pub fn counts(&self) -> (u32, u32) {
        (self.free.values().sum(), self.pending.iter().map(|p| p.3).sum())
    }
}

/// The lowest memory type allowed by `type_bits` (the image's `memoryTypeBits`) that is device-local. None: the image allows no device-local type.
pub fn pick_memory_type(type_bits: u32, types: &[vk::MemoryPropertyFlags]) -> Option<u32> {
    take_memory_type(&mut Evaluation::<Off>::off(), type_bits, types)
}

// VkMemoryRequirements: "memoryTypeBits is a bitmask and contains one bit set for
// every supported memory type for the resource." Only such a type may be used.
#[inline(always)]
fn decide_memory_type<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, type_bits: u32, types: &[vk::MemoryPropertyFlags],
) -> Option<u32> {
    for (i, flags) in types.iter().enumerate() {
        if type_bits & (1 << i) != 0 && flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
            return rdna::decide!(P, evaluation, "image.sparse.memory_type.found", Some(i as u32));
        }
    }
    rdna::decide!(P, evaluation, "image.sparse.memory_type.unavailable", None)
}

#[inline(always)]
pub(super) fn take_memory_type<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, type_bits: u32, types: &[vk::MemoryPropertyFlags],
) -> Option<u32> {
    let memory_type = decide_memory_type(evaluation, type_bits, types);
    rdna::consume_decision!(P, evaluation, "image.sparse.memory_type.consume", memory_type)
}

/// The pools of every memory type, with one chunk numbering across them.
#[derive(Default)]
pub struct Pools {
    by_type: BTreeMap<u32, PagePool>,
    next_chunk: u32,
    /// The memory type of each chunk (index = chunk number).
    chunk_type: Vec<u32>,
}

impl Pools {
    /// `bytes` of pages aligned to `align` bytes in memory type `type_index`. Free pages come first (after `passed()` has reclaimed what the bind
    /// timeline has passed); only when none fits does `grow(type_index, chunk, CHUNK)` make a new chunk. Err: `prt_page_pool_full`.
    pub fn alloc(&mut self, type_index: u32, bytes: u64, align: u64, passed: &mut dyn FnMut() -> u64, grow: &mut dyn FnMut(u32, u32, u64) -> bool) -> Result<PageRef, &'static str> {
        let full = Err(name::PRT_PAGE_POOL_FULL);
        let pages = bytes.div_ceil(PAGE).max(1);
        if pages > u64::from(CHUNK_PAGES) {
            return full;
        }
        // An alignment is served only when pages and alignments divide one another: 64 KiB, or a multiple of it, or a divisor of it.
        let align_pages = if align == 0 {
            return full;
        } else if align <= PAGE && PAGE % align == 0 {
            1
        } else if align % PAGE == 0 {
            (align / PAGE) as u32
        } else {
            return full;
        };
        if align_pages > CHUNK_PAGES {
            return full;
        }
        let pages = pages as u32;
        let pool = self.by_type.entry(type_index).or_default();
        // Pages an unbind freed come back first, once the bind timeline has passed their batch (one read of the timeline, only while some wait).
        if pool.has_pending() {
            pool.reclaim(passed());
        }
        if let Some((c, p)) = pool.alloc(pages, align_pages) {
            return Ok(PageRef { chunk: c, offset: u64::from(p) * PAGE });
        }
        let chunk = self.next_chunk;
        if !grow(type_index, chunk, CHUNK) {
            return full;
        }
        self.next_chunk += 1;
        self.chunk_type.push(type_index);
        let pool = self.by_type.entry(type_index).or_default();
        pool.add_chunk(chunk);
        match pool.alloc(pages, align_pages) {
            Some((c, p)) => Ok(PageRef { chunk: c, offset: u64::from(p) * PAGE }),
            None => full,
        }
    }

    fn pool_of(&mut self, chunk: u32) -> Option<&mut PagePool> {
        let t = *self.chunk_type.get(chunk as usize)?;
        self.by_type.get_mut(&t)
    }

    /// Pages of an allocation that was not bound (the change set failed): free at once.
    pub fn free_now(&mut self, at: PageRef, bytes: u64) {
        if let Some(p) = self.pool_of(at.chunk) {
            p.free_now(at.chunk, (at.offset / PAGE) as u32, bytes.div_ceil(PAGE).max(1) as u32);
        }
    }

    /// Pages an unbind of bind value `value` frees: reusable once `value` has passed.
    pub fn free_after(&mut self, at: PageRef, bytes: u64, value: u64) {
        if let Some(p) = self.pool_of(at.chunk) {
            p.free_after(at.chunk, (at.offset / PAGE) as u32, bytes.div_ceil(PAGE).max(1) as u32, value);
        }
    }

    /// (free pages, pages waiting for a bind value) of memory type `type_index`.
    pub fn counts(&self, type_index: u32) -> (u32, u32) {
        self.by_type.get(&type_index).map_or((0, 0), PagePool::counts)
    }

    /// Chunks made so far.
    pub fn chunks(&self) -> u32 {
        self.next_chunk
    }

    /// The size and memory type of chunk `chunk` (`bindcheck::check_memory`); None for a chunk the pool never made.
    pub fn chunk_facts(&self, chunk: u32) -> Option<super::bindcheck::ChunkFacts> {
        self.chunk_type.get(chunk as usize).map(|&t| super::bindcheck::ChunkFacts { size: CHUNK, memory_type: t })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device that makes `n` chunks and then refuses.
    struct Dev {
        left: u32,
        made: Vec<(u32, u32)>,
        passed: u64,
    }
    impl Dev {
        fn alloc(&mut self, pools: &mut Pools, t: u32, bytes: u64, align: u64) -> Result<PageRef, &'static str> {
            let (left, made, passed) = (&mut self.left, &mut self.made, self.passed);
            pools.alloc(t, bytes, align, &mut || passed, &mut |ty, c, _| {
                if *left == 0 {
                    return false;
                }
                *left -= 1;
                made.push((ty, c));
                true
            })
        }
    }

    #[test]
    fn pages_are_64_kib_and_chunks_64_mib() {
        assert_eq!((PAGE, CHUNK, CHUNK_PAGES), (65536, 67108864, 1024));
    }

    #[test]
    fn a_request_rounds_up_to_pages_and_the_first_one_makes_a_chunk() {
        let mut p = Pools::default();
        let mut d = Dev { left: 4, made: vec![], passed: 0 };
        let a = d.alloc(&mut p, 2, 1, 0x1_0000).unwrap();
        assert_eq!((a.chunk, a.offset), (0, 0));
        let b = d.alloc(&mut p, 2, 0x1_0001, 0x1_0000).unwrap();
        assert_eq!((b.chunk, b.offset), (0, 0x1_0000), "one byte over a page takes two pages");
        let c = d.alloc(&mut p, 2, 0x1_0000, 0x1_0000).unwrap();
        assert_eq!(c.offset, 0x3_0000);
        assert_eq!(d.made, vec![(2, 0)], "one chunk so far");
    }

    #[test]
    fn an_allocation_honours_the_alignment() {
        let mut p = Pools::default();
        let mut d = Dev { left: 1, made: vec![], passed: 0 };
        d.alloc(&mut p, 0, 0x1_0000, 0x1_0000).unwrap();
        let a = d.alloc(&mut p, 0, 0x1_0000, 0x10_0000).unwrap();
        assert_eq!(a.offset % 0x10_0000, 0, "1 MiB alignment: the page after the first page is skipped");
        assert_eq!(a.offset, 0x10_0000);
        // The skipped pages stay free.
        let b = d.alloc(&mut p, 0, 0x1_0000, 0x1_0000).unwrap();
        assert_eq!(b.offset, 0x1_0000);
    }

    #[test]
    fn a_page_freed_by_an_unbind_is_not_reused_before_its_bind_value_passes() {
        let mut p = Pools::default();
        let mut d = Dev { left: 1, made: vec![], passed: 0 };
        // Fill the one chunk with one allocation, so any reuse is the freed pages.
        let all = d.alloc(&mut p, 0, CHUNK, PAGE).unwrap();
        assert_eq!(all.offset, 0);
        p.free_after(all, CHUNK, 5);
        assert_eq!(p.counts(0), (0, 1024));
        // The bind timeline is at 4: not reusable, and the device refuses a second chunk: pool full.
        d.passed = 4;
        assert_eq!(d.alloc(&mut p, 0, PAGE, PAGE), Err(name::PRT_PAGE_POOL_FULL));
        assert_eq!(p.counts(0), (0, 1024), "nothing was released early");
        // The timeline reaches 5: the same pages are free again.
        d.passed = 5;
        let again = d.alloc(&mut p, 0, PAGE, PAGE).unwrap();
        assert_eq!((again.chunk, again.offset), (0, 0));
        assert_eq!(p.counts(0), (1023, 0));
    }

    #[test]
    fn a_later_value_waits_while_an_earlier_one_is_released() {
        let mut p = Pools::default();
        let mut d = Dev { left: 1, made: vec![], passed: 0 };
        let a = d.alloc(&mut p, 0, PAGE, PAGE).unwrap();
        let b = d.alloc(&mut p, 0, PAGE, PAGE).unwrap();
        p.free_after(a, PAGE, 2);
        p.free_after(b, PAGE, 3);
        let pool = p.by_type.get_mut(&0).unwrap();
        assert_eq!(pool.reclaim(2), 1);
        assert_eq!(pool.counts(), (1023, 1), "the 3 batch has not passed");
        assert_eq!(pool.reclaim(3), 1);
        assert_eq!(pool.counts(), (1024, 0));
        assert_eq!(pool.free.len(), 1, "the runs joined into the whole chunk again");
    }

    #[test]
    fn growth_refused_is_prt_page_pool_full_and_a_made_chunk_is_numbered_once() {
        let mut p = Pools::default();
        let mut d = Dev { left: 1, made: vec![], passed: 0 };
        d.alloc(&mut p, 1, CHUNK, PAGE).unwrap();
        assert_eq!(d.alloc(&mut p, 1, PAGE, PAGE), Err(name::PRT_PAGE_POOL_FULL));
        assert_eq!(p.chunks(), 1, "a refused chunk takes no number");
        d.left = 1;
        let r = d.alloc(&mut p, 1, PAGE, PAGE).unwrap();
        assert_eq!((r.chunk, r.offset), (1, 0));
        assert_eq!(d.made, vec![(1, 0), (1, 1)]);
    }

    #[test]
    fn requests_the_pool_cannot_serve_are_pool_full() {
        let mut p = Pools::default();
        let mut d = Dev { left: 8, made: vec![], passed: 0 };
        assert_eq!(d.alloc(&mut p, 0, CHUNK + 1, PAGE), Err(name::PRT_PAGE_POOL_FULL), "bigger than a chunk");
        assert_eq!(d.alloc(&mut p, 0, PAGE, 3 * PAGE / 2), Err(name::PRT_PAGE_POOL_FULL), "an alignment a page cannot honour");
        assert_eq!(d.alloc(&mut p, 0, PAGE, 0), Err(name::PRT_PAGE_POOL_FULL), "alignment 0");
        assert!(d.made.is_empty(), "no chunk is made for a request that cannot be served");
        // A divisor of the page is served at page alignment.
        assert!(d.alloc(&mut p, 0, 4096, 4096).is_ok());
    }

    #[test]
    fn memory_types_are_chosen_from_the_images_bits_and_device_local_only() {
        let dl = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE;
        let types = [host, dl, dl | host, dl];
        assert_eq!(pick_memory_type(0b1111, &types), Some(1));
        assert_eq!(pick_memory_type(0b1100, &types), Some(2), "type 1 is not allowed by the image");
        assert_eq!(pick_memory_type(0b0001, &types), None, "the only allowed type is not device-local");
        assert_eq!(pick_memory_type(0, &types), None);
        assert_eq!(pick_memory_type(0b1000, &types), Some(3));
    }

    #[test]
    fn each_memory_type_has_its_own_free_list_and_chunk_numbers_run_across_types() {
        let mut p = Pools::default();
        let mut d = Dev { left: 4, made: vec![], passed: 0 };
        let a = d.alloc(&mut p, 1, PAGE, PAGE).unwrap();
        let b = d.alloc(&mut p, 3, PAGE, PAGE).unwrap();
        assert_eq!((a.chunk, b.chunk), (0, 1));
        p.free_after(b, PAGE, 1);
        d.passed = 1;
        let c = d.alloc(&mut p, 3, PAGE, PAGE).unwrap();
        assert_eq!((c.chunk, c.offset), (1, 0), "type 3's own pages, page 0 reclaimed once value 1 has passed");
    }
}
