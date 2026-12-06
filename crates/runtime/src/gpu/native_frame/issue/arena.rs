//! Lane A: the frame's guest memory on the device (the seam's [`Arena`]).
//!
//! The saved blocks of the frame are placed in GPU buffers, one buffer per run of adjacent guest blocks (a run ends
//! at a gap, at a block shorter than 64 KiB, or at [`RUN_CAP`]). A guest range inside one run is one buffer plus an
//! offset; a range that crosses a gap, or lies outside every saved block, is the hole `arena_gap`.
//!
//! Frame space: a CP write (write, fill, copy destination) that lies outside every saved block, inside one 64 KiB
//! guest block that no saved run touches, gets a device buffer of that block (allocated once). Saved blocks are 64 KiB
//! aligned, so such a block holds no saved byte. Only the bytes the frame wrote are readable ([`FrameSpace`]); a read
//! of any other byte stays `arena_gap`, and so does a write across a block edge or into a partly saved block.
//!
//! Two views of the same memory:
//! * the device copy (what shaders and the recorded CP writes see), which the walk's recorder keeps current;
//! * the CPU view (`FileHost`: the frame's blocks with the CP writes walked so far), which descriptors, program
//!   words and detile input are read from ([`Arena::read`]).
//! A range a shader wrote ([`Written`]) is not in the CPU view: reading it through `read` is refused by name
//! (`desc_block_gpu_written`), and the walk reads a word of it back from the device when a wait, a CP read or a consumer asks.

use super::super::compute::{GuestRange, refusal};
use super::super::file_host::{BLOCK_BYTES, FileHost};
use super::seam::{Arena, BufRef, hole};
use crate::gpu::vk::ctx;
use ash::vk;
use parking_lot::Mutex;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// The longest run in one buffer.
pub const RUN_CAP: u64 = 2 << 30;
/// Bytes staged per upload submission.
const CHUNK: u64 = 64 << 20;

// ---------------------------------------------------------------------------------------------
// Sets of guest ranges
// ---------------------------------------------------------------------------------------------

/// Disjoint half-open guest ranges (start to end), merged when they touch.
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct RangeSet(BTreeMap<u64, u64>);

impl RangeSet {
    pub fn add(&mut self, start: u64, end: u64) {
        if start >= end {
            return;
        }
        let (mut s, mut e) = (start, end);
        if let Some((&ps, &pe)) = self.0.range(..=s).next_back() {
            if pe >= s {
                s = ps;
                e = e.max(pe);
            }
        }
        let inside: Vec<u64> = self.0.range(s..=e).map(|(k, _)| *k).collect();
        for k in inside {
            if let Some(ke) = self.0.remove(&k) {
                e = e.max(ke);
            }
        }
        self.0.insert(s, e);
    }

    pub fn overlaps(&self, start: u64, end: u64) -> bool {
        if start >= end {
            return false;
        }
        if let Some((_, &pe)) = self.0.range(..start).next_back() {
            if pe > start {
                return true;
            }
        }
        self.0.range(start..end).next().is_some()
    }

    /// Whether one stored range holds all of `start..end` (an empty range is not covered).
    pub fn covers(&self, start: u64, end: u64) -> bool {
        if start >= end {
            return false;
        }
        self.0.range(..=start).next_back().is_some_and(|(_, &e)| e >= end)
    }

    /// Takes `start..end` out of the set; a range that straddles an edge is split.
    pub fn remove(&mut self, start: u64, end: u64) {
        if start >= end {
            return;
        }
        let from = self.0.range(..=start).next_back().map_or(0, |(&k, _)| k);
        let hit: Vec<(u64, u64)> = self.0.range(from..end).filter(|&(_, &e)| e > start).map(|(&s, &e)| (s, e)).collect();
        for (s, e) in hit {
            self.0.remove(&s);
            if s < start {
                self.0.insert(s, start);
            }
            if e > end {
                self.0.insert(end, e);
            }
        }
    }

    /// The range holding `a`.
    pub fn span_at(&self, a: u64) -> Option<(u64, u64)> {
        self.0.range(..=a).next_back().filter(|&(_, &e)| e > a).map(|(&s, &e)| (s, e))
    }

    /// The parts of the set inside `start..end`, each cut to it, in address order.
    pub fn pieces(&self, start: u64, end: u64) -> Vec<(u64, u64)> {
        if start >= end {
            return Vec::new();
        }
        let from = self.0.range(..=start).next_back().map_or(0, |(&k, _)| k);
        self.0.range(from..end).filter(|&(_, &e)| e > start).map(|(&s, &e)| (s.max(start), e.min(end))).collect()
    }

    #[cfg(test)]
    pub fn ranges(&self) -> Vec<(u64, u64)> {
        self.0.iter().map(|(&s, &e)| (s, e)).collect()
    }
}

/// What the recorded device work wrote in guest ranges (shader and draw writes): the CPU view of these bytes is
/// stale. Shared by the arena, the recorder and the walk's host.
#[derive(Default)]
pub struct Written {
    any: AtomicBool,
    set: Mutex<RangeSet>,
}

impl Written {
    pub fn add(&self, start: u64, end: u64) {
        self.set.lock().add(start, end);
        self.any.store(true, Ordering::Release);
    }

    /// One relaxed load while nothing was written yet.
    #[inline]
    pub fn overlaps(&self, start: u64, end: u64) -> bool {
        self.any.load(Ordering::Acquire) && self.set.lock().overlaps(start, end)
    }

    /// The written parts of `start..end`, each cut to it.
    pub fn pieces(&self, start: u64, end: u64) -> Vec<(u64, u64)> {
        if !self.any.load(Ordering::Acquire) {
            return Vec::new();
        }
        self.set.lock().pieces(start, end)
    }

    /// `start..end` is no longer written as far as the CPU view goes (it was read back into it).
    pub fn clear(&self, start: u64, end: u64) {
        self.set.lock().remove(start, end);
    }
}

// ---------------------------------------------------------------------------------------------
// The run table (pure)
// ---------------------------------------------------------------------------------------------

/// Where the runs lie in guest memory.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunTable {
    /// (base, length), in address order, disjoint.
    runs: Vec<(u64, u64)>,
}

impl RunTable {
    pub fn new(runs: Vec<(u64, u64)>) -> RunTable {
        RunTable { runs }
    }

    pub fn len(&self) -> usize {
        self.runs.len()
    }

    pub fn run(&self, i: usize) -> (u64, u64) {
        self.runs[i]
    }

    /// The run holding the whole range and the offset in it, or `arena_gap`.
    pub fn find(&self, r: GuestRange) -> Result<(usize, u64), &'static str> {
        let end = r.base.checked_add(r.len).ok_or(hole::ARENA_GAP)?;
        let after = self.runs.partition_point(|&(b, _)| b <= r.base);
        let i = after.checked_sub(1).ok_or(hole::ARENA_GAP)?;
        let (base, len) = self.runs[i];
        if end > base + len {
            return Err(hole::ARENA_GAP);
        }
        Ok((i, r.base - base))
    }

    /// Whether the range lies inside one run.
    pub fn contains(&self, base: u64, len: u64) -> bool {
        self.find(GuestRange { base, len }).is_ok()
    }

    pub fn total_bytes(&self) -> u64 {
        self.runs.iter().map(|r| r.1).sum()
    }

    /// Whether any run overlaps `start..end`.
    pub fn touches(&self, start: u64, end: u64) -> bool {
        if start >= end {
            return false;
        }
        let after = self.runs.partition_point(|&(b, _)| b < end);
        after.checked_sub(1).is_some_and(|i| {
            let (b, l) = self.runs[i];
            b + l > start
        })
    }
}

/// Where a guest range is on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Run(usize, u64),
    /// In the frame-space buffer of 64 KiB guest block `block` (its base address); `new`: the block has no buffer yet.
    Space { block: u64, offset: u64, new: bool },
}

/// The 64 KiB guest blocks given device bytes for CP writes outside every saved block, and which bytes the frame wrote.
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct FrameSpace {
    blocks: BTreeSet<u64>,
    written: RangeSet,
}

impl FrameSpace {
    /// Where a CP write of `r` goes: a run, or frame space when `r` lies in one block no run touches.
    pub fn place_write(&self, table: &RunTable, r: GuestRange) -> Result<Place, &'static str> {
        if let Ok((i, off)) = table.find(r) {
            return Ok(Place::Run(i, off));
        }
        let end = r.base.checked_add(r.len).ok_or(hole::ARENA_GAP)?;
        if r.len == 0 {
            return Err(hole::ARENA_GAP);
        }
        let block = r.base & !(BLOCK_BYTES - 1);
        if end > block + BLOCK_BYTES || table.touches(block, block + BLOCK_BYTES) {
            return Err(hole::ARENA_GAP);
        }
        Ok(Place::Space { block, offset: r.base - block, new: !self.blocks.contains(&block) })
    }

    /// Where a read of `r` goes: a run, or frame space only when every byte was written by the frame.
    pub fn place_read(&self, table: &RunTable, r: GuestRange) -> Result<Place, &'static str> {
        if let Ok((i, off)) = table.find(r) {
            return Ok(Place::Run(i, off));
        }
        let end = r.base.checked_add(r.len).ok_or(hole::ARENA_GAP)?;
        let block = r.base & !(BLOCK_BYTES - 1);
        if self.blocks.contains(&block) && end <= block + BLOCK_BYTES && self.written.covers(r.base, end) {
            return Ok(Place::Space { block, offset: r.base - block, new: false });
        }
        Err(hole::ARENA_GAP)
    }

    pub fn note_written(&mut self, block: u64, r: GuestRange) {
        self.blocks.insert(block);
        self.written.add(r.base, r.base + r.len);
    }
}

/// The new hole name: a frame-space buffer could not be allocated.
pub const ARENA_FRAME_SPACE_ALLOC: &str = "arena_frame_space_alloc";

/// Groups saved blocks (address, bytes) into runs: adjacent blocks follow each other, a block shorter than 64 KiB ends
/// its run, and a run holds at most `cap` bytes. Returns, per block, its run and its offset in it, and the table.
pub fn plan_runs(blocks: &[(u64, u64)], cap: u64) -> (RunTable, Vec<(usize, u64)>) {
    let mut runs: Vec<(u64, u64)> = Vec::new();
    let mut places = Vec::with_capacity(blocks.len());
    let mut open = false;
    for &(addr, len) in blocks {
        let extend = open && runs.last().is_some_and(|&(b, l)| b + l == addr && l + len <= cap);
        if extend {
            let idx = runs.len() - 1;
            let last = &mut runs[idx];
            places.push((idx, last.1));
            last.1 += len;
        } else {
            runs.push((addr, len));
            places.push((runs.len() - 1, 0));
        }
        // A short block ends its run.
        open = len == BLOCK_BYTES;
    }
    (RunTable::new(runs), places)
}

// ---------------------------------------------------------------------------------------------
// Save holes
// ---------------------------------------------------------------------------------------------

/// The save hole kinds whose address is a 64 KiB block of memory (`save.rs`: the block the save could not prove).
fn block_kind(name: &str) -> bool {
    matches!(name, "block_not_snapshotted" | "gpu_write_not_undone" | "cpu_write_during_frame")
}

/// The first save hole that overlaps the range. A block kind covers the 64 KiB block holding its address; every other
/// kind names a surface or a range by its base address (the save prints no length), so it is found when the range
/// contains that base.
pub fn save_hole_of<'a>(holes: &'a [(String, u64)], r: GuestRange) -> Option<&'a str> {
    let end = r.base.saturating_add(r.len);
    holes
        .iter()
        .find(|(n, a)| {
            if block_kind(n) {
                let b = a & !(BLOCK_BYTES - 1);
                b < end && r.base < b + BLOCK_BYTES
            } else {
                r.base <= *a && *a < end
            }
        })
        .map(|(n, _)| n.as_str())
}

// ---------------------------------------------------------------------------------------------
// The arena on the device
// ---------------------------------------------------------------------------------------------

pub struct Run {
    pub base: u64,
    pub len: u64,
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

/// What building the arena did.
#[derive(Clone, Debug, Default)]
pub struct ArenaStats {
    pub blocks: u64,
    pub bytes: u64,
    pub runs: usize,
    pub upload_ms: f64,
    /// Blocks the frame lists that the save cannot give: (kind, address, why).
    pub problems: Vec<(String, u64, String)>,
}

fn arena_usage() -> vk::BufferUsageFlags {
    vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::UNIFORM_BUFFER
        | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER
        | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
        | vk::BufferUsageFlags::INDEX_BUFFER
        | vk::BufferUsageFlags::VERTEX_BUFFER
        | vk::BufferUsageFlags::INDIRECT_BUFFER
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
}

pub struct GpuArena {
    table: Arc<RunTable>,
    space: FrameSpace,
    space_bufs: BTreeMap<u64, (vk::Buffer, vk::DeviceMemory)>,
    runs: Vec<Run>,
    host: Arc<FileHost>,
    save_holes: Vec<(String, u64)>,
    pub written: Arc<Written>,
    pub stats: ArenaStats,
}

impl GpuArena {
    /// Places frame `frame`'s saved blocks on the device (inflates every block the frame lists).
    pub fn build(host: &Arc<FileHost>, frame: usize) -> Result<GpuArena, String> {
        let t0 = std::time::Instant::now();
        let save = host.save().clone();
        let list = save.frame_blocks(frame)?;
        let mut listed: Vec<(u64, u64)> = list.iter().map(|(&a, &h)| (a, h)).collect();
        listed.sort_unstable();
        let mut stats = ArenaStats::default();
        let mut blocks: Vec<(u64, Arc<Vec<u8>>)> = Vec::with_capacity(listed.len());
        for (addr, hash) in listed {
            match save.raw_block(hash) {
                Ok(d) => blocks.push((addr, d)),
                Err((kind, why)) => stats.problems.push((kind.to_string(), addr, why)),
            }
        }
        let sizes: Vec<(u64, u64)> = blocks.iter().map(|(a, d)| (*a, d.len() as u64)).collect();
        let (table, places) = plan_runs(&sizes, RUN_CAP);
        let c = ctx();
        let mut runs: Vec<Run> = Vec::with_capacity(table.len());
        let usage = arena_usage();
        for i in 0..table.len() {
            let (base, len) = table.run(i);
            match c.device_buffer(len, usage) {
                Ok((buffer, memory)) => runs.push(Run { base, len, buffer, memory }),
                Err(e) => {
                    free_runs(&runs);
                    return Err(format!("arena run {base:#x}+{len:#x}: {e}"));
                }
            }
        }
        if let Err(e) = upload(&runs, &blocks, &places) {
            free_runs(&runs);
            return Err(e);
        }
        stats.blocks = blocks.len() as u64;
        stats.bytes = table.total_bytes();
        stats.runs = table.len();
        stats.upload_ms = t0.elapsed().as_secs_f64() * 1e3;
        let save_holes = save.meta.holes[frame].clone();
        Ok(GpuArena { table: Arc::new(table), space: FrameSpace::default(), space_bufs: BTreeMap::new(), runs, host: host.clone(), save_holes, written: Arc::new(Written::default()), stats })
    }

    pub fn table(&self) -> Arc<RunTable> {
        self.table.clone()
    }

    /// (buffer, guest base, length) of each run: the recorder maps a buffer range back to guest memory with it.
    pub fn buffers(&self) -> Vec<(vk::Buffer, u64, u64)> {
        self.runs.iter().map(|r| (r.buffer, r.base, r.len)).collect()
    }

    /// Where a CP op on `r` goes. A new frame-space block gets its buffer here; the second value is then
    /// (buffer, guest base, length) for the recorder (`VkRecorder::add_run`).
    pub fn cp_target(&mut self, r: GuestRange) -> Result<(BufRef, Option<(vk::Buffer, u64, u64)>), &'static str> {
        match self.space.place_write(&self.table, r)? {
            Place::Run(i, off) => Ok((BufRef { buffer: self.runs[i].buffer, offset: off, len: r.len }, None)),
            Place::Space { block, offset, new } => {
                let mut added = None;
                if new {
                    let (buffer, memory) = ctx().device_buffer(BLOCK_BYTES, arena_usage()).map_err(|_| ARENA_FRAME_SPACE_ALLOC)?;
                    self.space_bufs.insert(block, (buffer, memory));
                    added = Some((buffer, block, BLOCK_BYTES));
                }
                let buffer = self.space_bufs[&block].0;
                Ok((BufRef { buffer, offset, len: r.len }, added))
            }
        }
    }

    /// Records that the frame wrote `r` (call after the CP op succeeded). A range in a saved run needs no note.
    pub fn note_cp_written(&mut self, r: GuestRange) {
        if self.table.find(r).is_ok() {
            return;
        }
        let block = r.base & !(BLOCK_BYTES - 1);
        if self.space_bufs.contains_key(&block) {
            self.space.note_written(block, r);
        }
    }

    fn bufref(&self, p: Place, len: u64) -> BufRef {
        match p {
            Place::Run(i, off) => BufRef { buffer: self.runs[i].buffer, offset: off, len },
            Place::Space { block, offset, .. } => BufRef { buffer: self.space_bufs[&block].0, offset, len },
        }
    }
}

impl Drop for GpuArena {
    fn drop(&mut self) {
        free_runs(&self.runs);
        let c = ctx();
        unsafe {
            for (buffer, memory) in self.space_bufs.values() {
                c.device.destroy_buffer(*buffer, None);
                c.device.free_memory(*memory, None);
            }
        }
    }
}

fn free_runs(runs: &[Run]) {
    let c = ctx();
    unsafe {
        c.device.device_wait_idle().ok();
        for r in runs {
            c.device.destroy_buffer(r.buffer, None);
            c.device.free_memory(r.memory, None);
        }
    }
}

impl Arena for GpuArena {
    fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
        Ok(self.bufref(self.space.place_read(&self.table, r)?, r.len))
    }

    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        if out.len() as u64 != r.len {
            return Err("arena_read_length");
        }
        self.space.place_read(&self.table, r)?;
        if self.written.overlaps(r.base, r.base + r.len) {
            return Err(refusal::DESC_BLOCK_GPU_WRITTEN);
        }
        self.host.read_bytes(r.base, out);
        Ok(())
    }

    fn save_hole(&self, r: GuestRange) -> Option<&str> {
        save_hole_of(&self.save_holes, r)
    }
}

/// Copies the blocks into their runs through one staging buffer, `CHUNK` bytes per submission.
fn upload(runs: &[Run], blocks: &[(u64, Arc<Vec<u8>>)], places: &[(usize, u64)]) -> Result<(), String> {
    if blocks.is_empty() {
        return Ok(());
    }
    let c = ctx();
    let (staging, staging_mem, ptr) = c.host_buffer(CHUNK, vk::BufferUsageFlags::TRANSFER_SRC)?;
    unsafe {
        let pool = c
            .device
            .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None)
            .map_err(|e| format!("upload command pool: {e}"))?;
        let cmd = c
            .device
            .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))
            .map_err(|e| format!("upload command buffer: {e}"))?[0];
        let fence = c.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| format!("upload fence: {e}"))?;
        let result = (|| -> Result<(), String> {
            let mut i = 0usize;
            while i < blocks.len() {
                // (staging offset, run, run offset, length), merged while the next block follows the last.
                let mut regions: Vec<(u64, usize, u64, u64)> = Vec::new();
                let mut fill = 0u64;
                while i < blocks.len() {
                    let data = &blocks[i].1;
                    let n = data.len() as u64;
                    if fill + n > CHUNK {
                        break;
                    }
                    std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.add(fill as usize), data.len());
                    let (run, off) = places[i];
                    match regions.last_mut() {
                        Some(r) if r.1 == run && r.2 + r.3 == off && r.0 + r.3 == fill => r.3 += n,
                        _ => regions.push((fill, run, off, n)),
                    }
                    fill += n;
                    i += 1;
                }
                c.device.reset_fences(&[fence]).map_err(|e| format!("upload fence: {e}"))?;
                c.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(|e| format!("upload reset: {e}"))?;
                c.device
                    .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                    .map_err(|e| format!("upload begin: {e}"))?;
                let mut k = 0usize;
                while k < regions.len() {
                    let run = regions[k].1;
                    let mut copies = Vec::new();
                    while k < regions.len() && regions[k].1 == run {
                        copies.push(vk::BufferCopy { src_offset: regions[k].0, dst_offset: regions[k].2, size: regions[k].3 });
                        k += 1;
                    }
                    c.device.cmd_copy_buffer(cmd, staging, runs[run].buffer, &copies);
                }
                c.device.end_command_buffer(cmd).map_err(|e| format!("upload end: {e}"))?;
                c.submit(cmd, &[], &[], fence)?;
                c.device.wait_for_fences(&[fence], true, 60_000_000_000).map_err(|e| format!("the arena upload did not finish in 60 s: {e}"))?;
            }
            Ok(())
        })();
        c.device.destroy_fence(fence, None);
        c.device.destroy_command_pool(pool, None);
        c.device.destroy_buffer(staging, None);
        c.device.free_memory(staging_mem, None);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const B: u64 = BLOCK_BYTES;

    #[test]
    fn range_set_merges_and_finds_overlaps() {
        let mut s = RangeSet::default();
        s.add(100, 200);
        s.add(300, 400);
        assert!(!s.overlaps(0, 100), "a range that ends where another starts does not overlap it");
        assert!(s.overlaps(0, 101));
        assert!(s.overlaps(199, 250));
        assert!(!s.overlaps(200, 300));
        assert!(s.overlaps(150, 350));
        s.add(200, 300);
        assert_eq!(s.ranges(), vec![(100, 400)], "touching ranges merge");
        s.add(50, 120);
        s.add(390, 500);
        assert_eq!(s.ranges(), vec![(50, 500)]);
        assert!(!s.overlaps(500, 600) && !s.overlaps(0, 50) && !s.overlaps(10, 10));
        s.add(700, 700);
        assert_eq!(s.ranges().len(), 1, "an empty range adds nothing");
    }

    #[test]
    fn range_set_remove_splits_and_span_at_and_pieces_find() {
        let mut s = RangeSet::default();
        s.add(100, 200);
        s.add(300, 400);
        s.remove(120, 150);
        assert_eq!(s.ranges(), vec![(100, 120), (150, 200), (300, 400)], "a range cut in the middle is split");
        s.remove(0, 110);
        assert_eq!(s.ranges(), vec![(110, 120), (150, 200), (300, 400)], "the front is cut");
        s.remove(190, 310);
        assert_eq!(s.ranges(), vec![(110, 120), (150, 190), (310, 400)], "a cut across a gap trims both sides");
        s.remove(0, 1000);
        assert!(s.ranges().is_empty());
        s.add(10, 20);
        s.remove(20, 30);
        s.remove(0, 10);
        s.remove(15, 15);
        assert_eq!(s.ranges(), vec![(10, 20)], "touching or empty removals change nothing");

        let mut s = RangeSet::default();
        s.add(100, 200);
        s.add(300, 400);
        assert_eq!(s.span_at(100), Some((100, 200)));
        assert_eq!(s.span_at(199), Some((100, 200)));
        assert_eq!(s.span_at(200), None, "the end is outside");
        assert_eq!(s.span_at(250), None);
        assert_eq!(s.span_at(99), None);
        assert_eq!(s.pieces(150, 350), vec![(150, 200), (300, 350)], "each piece is cut to the range");
        assert_eq!(s.pieces(0, 1000), vec![(100, 200), (300, 400)]);
        assert_eq!(s.pieces(200, 300), Vec::<(u64, u64)>::new());
        assert_eq!(s.pieces(120, 130), vec![(120, 130)]);
        assert!(s.pieces(5, 5).is_empty());
    }

    #[test]
    fn written_pieces_and_clear() {
        let w = Written::default();
        assert!(w.pieces(0, u64::MAX).is_empty());
        w.add(0x1000, 0x2000);
        w.add(0x3000, 0x3100);
        assert_eq!(w.pieces(0x1f00, 0x3080), vec![(0x1f00, 0x2000), (0x3000, 0x3080)]);
        w.clear(0x1800, 0x1900);
        assert!(!w.overlaps(0x1800, 0x1900) && w.overlaps(0x17ff, 0x1801) && w.overlaps(0x18ff, 0x1901));
    }

    #[test]
    fn written_reports_nothing_until_a_write() {
        let w = Written::default();
        assert!(!w.overlaps(0, u64::MAX));
        w.add(0x1000, 0x2000);
        assert!(w.overlaps(0x1fff, 0x2001) && !w.overlaps(0x2000, 0x3000));
    }

    #[test]
    fn runs_follow_adjacent_blocks_and_stop_at_gaps_and_short_blocks() {
        let blocks = [(0x10_0000, B), (0x11_0000, B), (0x13_0000, B), (0x14_0000, 0x1000), (0x14_1000, B), (0x15_0000, B)];
        let (t, places) = plan_runs(&blocks, RUN_CAP);
        // 0x10..0x12 one run; a gap; 0x13..0x14 and the short block; the short block ends its run even though 0x14_1000 follows it.
        assert_eq!(t.run(0), (0x10_0000, 2 * B));
        assert_eq!(t.run(1), (0x13_0000, B + 0x1000));
        assert_eq!(t.run(2), (0x14_1000, B), "the block after a short one starts a new run (and 0x15_0000 does not follow a short end)");
        assert_eq!(t.run(3), (0x15_0000, B));
        assert_eq!(places, vec![(0, 0), (0, B), (1, 0), (1, B), (2, 0), (3, 0)]);
        // The cap splits a long run at a block.
        let long: Vec<(u64, u64)> = (0..5).map(|i| (0x40_0000 + i * B, B)).collect();
        let (t, _) = plan_runs(&long, 2 * B);
        assert_eq!((t.run(0).1, t.run(1).1, t.run(2).1), (2 * B, 2 * B, B));
    }

    #[test]
    fn locate_is_one_run_or_a_gap() {
        let t = RunTable::new(vec![(0x10_0000, 2 * B), (0x40_0000, B)]);
        assert_eq!(t.find(GuestRange { base: 0x10_0000, len: 4 }), Ok((0, 0)));
        assert_eq!(t.find(GuestRange { base: 0x11_fffc, len: 4 }), Ok((0, 2 * B - 4)), "up to the last byte of a run");
        assert_eq!(t.find(GuestRange { base: 0x11_fffc, len: 8 }), Err(hole::ARENA_GAP), "one byte past the run");
        assert_eq!(t.find(GuestRange { base: 0x20_0000, len: 4 }), Err(hole::ARENA_GAP), "between runs");
        assert_eq!(t.find(GuestRange { base: 0x0f_0000, len: 4 }), Err(hole::ARENA_GAP), "before the first run");
        assert_eq!(t.find(GuestRange { base: 0x40_0010, len: 0x20 }), Ok((1, 0x10)));
        assert_eq!(t.find(GuestRange { base: u64::MAX - 1, len: 8 }), Err(hole::ARENA_GAP), "a range that wraps");
        assert!(t.contains(0x10_0000, 2 * B) && !t.contains(0x10_0000, 2 * B + 1));
    }

    fn gr(base: u64, len: u64) -> GuestRange {
        GuestRange { base, len }
    }

    #[test]
    fn frame_space_takes_cp_writes_outside_saved_blocks() {
        let t = RunTable::new(vec![(0x10_0000, 2 * B)]);
        let mut fs = FrameSpace::default();
        let p = fs.place_write(&t, gr(0x40_0010, 8)).unwrap();
        assert_eq!(p, Place::Space { block: 0x40_0000, offset: 0x10, new: true });
        assert_eq!(fs.place_read(&t, gr(0x40_0010, 8)), Err(hole::ARENA_GAP), "not written yet");
        fs.note_written(0x40_0000, gr(0x40_0010, 8));
        assert_eq!(fs.place_read(&t, gr(0x40_0010, 8)), Ok(Place::Space { block: 0x40_0000, offset: 0x10, new: false }));
        assert_eq!(fs.place_read(&t, gr(0x40_0018, 8)), Err(hole::ARENA_GAP));
        assert_eq!(fs.place_read(&t, gr(0x40_000c, 8)), Err(hole::ARENA_GAP), "partly written");
        assert_eq!(fs.place_write(&t, gr(0x40_0020, 8)), Ok(Place::Space { block: 0x40_0000, offset: 0x20, new: false }));
        assert_eq!(fs.place_write(&t, gr(0x10_0000, 8)), Ok(Place::Run(0, 0)), "saved bytes stay in their run");
    }

    #[test]
    fn frame_space_refuses_what_it_cannot_hold() {
        let fs = FrameSpace::default();
        let t = RunTable::new(vec![]);
        assert_eq!(fs.place_write(&t, gr(0x40_fffc, 8)), Err(hole::ARENA_GAP), "across a 64 KiB edge");
        assert_eq!(fs.place_write(&t, gr(0x40_0000, 0)), Err(hole::ARENA_GAP));
        let t = RunTable::new(vec![(0x10_0000, 0x1000)]);
        assert_eq!(fs.place_write(&t, gr(0x10_2000, 8)), Err(hole::ARENA_GAP), "block holds a saved run");
        assert_eq!(fs.place_write(&t, gr(0x10_0ffc, 8)), Err(hole::ARENA_GAP), "crosses the end of a saved run");
        assert!(t.touches(0x10_0000, 0x11_0000) && !t.touches(0x11_0000, 0x12_0000) && !t.touches(0xf_0000, 0x10_0000));
    }

    #[test]
    fn range_set_covers_one_stored_range() {
        let mut s = RangeSet::default();
        s.add(100, 200);
        s.add(300, 400);
        assert!(s.covers(100, 200) && s.covers(150, 160) && s.covers(399, 400));
        assert!(!s.covers(150, 201) && !s.covers(190, 310) && !s.covers(0, 50) && !s.covers(250, 260));
        assert!(!s.covers(150, 150), "an empty range");
        s.add(200, 300);
        assert!(s.covers(190, 310), "merged ranges cover across the old gap");
    }

    #[test]
    fn empty_frame_space_answers_like_the_run_table() {
        let t = RunTable::new(vec![(0x10_0000, 2 * B), (0x40_0000, B)]);
        let fs = FrameSpace::default();
        for r in [
            gr(0x10_0000, 4),
            gr(0x11_fffc, 4),
            gr(0x11_fffc, 8),
            gr(0x20_0000, 4),
            gr(0x0f_0000, 4),
            gr(0x40_0010, 0x20),
            gr(u64::MAX - 1, 8),
        ] {
            let want = t.find(r).map(|(i, o)| Place::Run(i, o));
            assert_eq!(fs.place_read(&t, r), want, "{r:?}");
        }
    }

    #[test]
    fn save_holes_by_kind() {
        let holes = vec![
            ("gpu_image_contents".to_string(), 0x10c1_2500_00),
            ("block_not_snapshotted".to_string(), 0x11dc_1000_00),
            ("cpu_write_during_frame".to_string(), 0x2000_0123),
        ];
        // A surface kind is found by its base address inside the range.
        let r = |base, len| GuestRange { base, len };
        assert_eq!(save_hole_of(&holes, r(0x10c1_2500_00, 16)), Some("gpu_image_contents"));
        assert_eq!(save_hole_of(&holes, r(0x10c1_2400_00, 0x2_0000)), Some("gpu_image_contents"));
        assert_eq!(save_hole_of(&holes, r(0x10c1_2500_01, 16)), None, "the save prints no length: a range past the base is not named");
        // A block kind covers its whole 64 KiB block.
        assert_eq!(save_hole_of(&holes, r(0x11dc_1007_d0, 8)), Some("block_not_snapshotted"));
        assert_eq!(save_hole_of(&holes, r(0x11dc_1100_00 - 4, 4)), Some("block_not_snapshotted"));
        assert_eq!(save_hole_of(&holes, r(0x11dc_1100_00, 4)), None);
        assert_eq!(save_hole_of(&holes, r(0x2000_0000, 4)), Some("cpu_write_during_frame"), "the block holding the first differing byte");
        assert_eq!(save_hole_of(&[], r(0, 4)), None);
    }
}
