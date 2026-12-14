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
//! (`desc_gpu_written_load`). A native command that stands on such a word never reads it on the CPU: the descriptor resolver
//! kernel follows the chain on the device, through the device run table (`GpuArena::device_runs`, `resolve.rs`).

use crate::gpu::native_frame::hostlife::vk_lost;
use super::super::fixcompc as seal;
use rdna::seal::{Evaluation, EvaluationPolicy};
use super::super::compute::{GuestRange, refusal};
use super::super::file_host::{BLOCK_BYTES, FileHost, SparseMapEvidence};
use super::super::savefmt::{CpuVer, SavedPlaneLayouts, SavedStencilLayout, SavedTexels};
use super::seam::{Arena, BufRef, hole};
use crate::gpu::vk::ctx;
use ash::vk;
use parking_lot::Mutex;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// The live content clock over range marks (`Arena::content_stamp` of the live engine).
pub mod clock;

/// The longest run in one buffer.
pub const RUN_CAP: u64 = 2 << 30;
/// Bytes staged per upload submission.
const CHUNK: u64 = 64 << 20;

// ---------------------------------------------------------------------------------------------
// Sets of guest ranges
// ---------------------------------------------------------------------------------------------

/// What the frames of a session after the first may have done to the texels the session started with (the save's GPU image
/// texels, read at the hold that starts frame 0; the device holds them from then on and nothing loads them again): a texel
/// set is still the contents of a surface until a command wrote it (`written`: a command that ran, one that was fetched for
/// writing, or a refused or skipped one that would have written it), and it is only the best known where a command that did not
/// run may have written it (`dirty`: an unknown writer, guest memory that meets it, or the surface named by base).
#[derive(Default, Debug, Clone)]
pub struct GpuCarry {
    unknown: bool,
    ranges: RangeSet,
    surfaces: BTreeSet<u64>,
    /// The surfaces (guest base) a command of an earlier frame wrote or tried to write, all frames so far.
    pub written: BTreeSet<u64>,
    /// The guest memory of every surface a command of an earlier frame wrote or tried to write: a surface that overlaps another
    /// surface's memory holds what that command wrote there.
    written_ranges: RangeSet,
    /// Every other write between the session's start and now that the replay knows of: what the device wrote to guest memory
    /// (shaders, command processor and DMA writes, fills, copy destinations, a write of unknown extent: everything), what the
    /// CPU wrote (the save's `cpuw` pages, its `cpuv` page versions, the blocks whose bytes changed from one frame's list to the
    /// next, the CPU save holes' blocks and pages, the pages the replay swapped), and what the walk mirrored into the process's
    /// copy. Each frame's own are in from its start; the first frame's are kept for the second, because the session starts at the
    /// hold before the first frame's commands.
    memory: RangeSet,
    /// The CPU may have written anywhere (a save that holds GPU texels and no `cpuw` list for a frame).
    cpu_unknown: bool,
    /// A frame after the first has started: the texels are looked at as an earlier session's.
    active: bool,
}

impl GpuCarry {
    /// A frame ended: `prev` is what its refused and skipped commands may have written, `written` the image store's surfaces
    /// written or tried so far, `written_ranges` their guest memory.
    pub fn frame(&mut self, prev: &super::seam::PrevWrites, written: BTreeSet<u64>, written_ranges: &RangeSet) {
        self.active = true;
        self.unknown |= prev.unknown_writer;
        self.ranges.union_with(&prev.ranges);
        self.surfaces.extend(prev.surfaces.iter().copied());
        self.written = written;
        self.written_ranges.union_with(written_ranges);
    }

    /// The memory the replay knows was written since the session started, by the device or by the CPU, as of the frame loaded last
    /// (see `memory`): what a surface kept from the save's texels must not meet, whether it is made later or kept.
    pub fn memory(&self) -> Arc<RangeSet> {
        let mut all = self.memory.clone();
        if self.cpu_unknown {
            all.add(0, u64::MAX);
        }
        Arc::new(all)
    }

    /// Whether the texels of a surface over `r` may be older than the device's contents.
    pub fn dirty(&self, r: GuestRange) -> bool {
        let end = r.base.saturating_add(r.len);
        self.active
            && (self.unknown
                || self.cpu_unknown
                || self.surfaces.contains(&r.base)
                || self.ranges.overlaps(r.base, end)
                || self.memory.overlaps(r.base, end)
                || self.written_ranges.overlaps(r.base, end))
    }
}

/// Disjoint half-open guest ranges (start to end), merged when they touch.
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct RangeSet(BTreeMap<u64, u64>);

impl RangeSet {
    /// The disjoint ranges, lowest first.
    pub fn spans(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.0.iter().map(|(&s, &e)| (s, e))
    }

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

    /// How many disjoint ranges it holds.
    pub fn len(&self) -> usize {
        self.0.len()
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

    /// First intersecting span, without visiting the rest or allocating a list.
    fn next_span(&self, start: u64, end: u64) -> Option<(u64, u64)> {
        if start >= end {
            return None;
        }
        self.span_at(start).map(|(_, e)| (start, e.min(end)))
            .or_else(|| self.0.range(start..end).next().map(|(&s, &e)| (s, e.min(end))))
    }

    pub fn ranges(&self) -> Vec<(u64, u64)> {
        self.0.iter().map(|(&s, &e)| (s, e)).collect()
    }

    /// Adds every range of `other`.
    pub fn union_with(&mut self, other: &RangeSet) {
        for (&s, &e) in &other.0 {
            self.add(s, e);
        }
    }
}

/// The page granule of [`PageVersions`].
const VERSION_PAGE: u64 = 4096;
/// A change over more pages than this is noted for the whole memory (a bulk fill or copy), not page by page.
const VERSION_PAGES_MAX: u64 = 256;

/// What a reader of the CPU view may rely on: a stamp that grows with every change to what [`Arena::read`] returns, and
/// for each 4 KiB page the stamp of its last change. A result computed from reads (a memo) keeps the stamp it was
/// taken at and the ranges it read, attempted ones included; it still holds when no page of those ranges changed
/// since ([`PageVersions::unchanged`]). A change is noted after the bytes changed, a stamp is taken before the reads,
/// so a change in between only makes a result stale, never fresh.
#[derive(Default)]
pub struct PageVersions {
    now: std::sync::atomic::AtomicU64,
    /// The stamp of the last change noted for everything (a new frame, a bulk change).
    floor: std::sync::atomic::AtomicU64,
    pages: Mutex<HashMap<u64, u64>>,
    /// Ranges whose first change matters to one reader (a proven copy's source): id to range. A change that touches one ends
    /// the watch, a bulk change elsewhere does not (the floor above would end every copy's claim at once).
    watched: Mutex<BTreeMap<u64, (u64, u64)>>,
    next_watch: std::sync::atomic::AtomicU64,
}

impl PageVersions {
    /// The stamp now: a change noted later has a greater one.
    pub fn stamp(&self) -> u64 {
        let _g = self.pages.lock();
        self.now.load(Ordering::Acquire)
    }

    /// Starts watching `start..end`: the id is live until a change touches the range (or everything changes).
    pub fn watch(&self, start: u64, end: u64) -> u64 {
        let id = self.next_watch.fetch_add(1, Ordering::AcqRel) + 1;
        self.watched.lock().insert(id, (start, end));
        id
    }

    /// Whether nothing changed in the range of watch `id` since it began.
    pub fn watching(&self, id: u64) -> bool {
        self.watched.lock().contains_key(&id)
    }

    pub fn unwatch(&self, id: u64) {
        self.watched.lock().remove(&id);
    }

    /// The bytes of `start..end` changed (call after they did).
    pub fn changed(&self, start: u64, end: u64) {
        if start >= end {
            return;
        }
        {
            let mut w = self.watched.lock();
            if !w.is_empty() {
                w.retain(|_, &mut (s, e)| !(s < end && start < e));
            }
        }
        let (first, last) = (start / VERSION_PAGE, (end - 1) / VERSION_PAGE);
        if last - first >= VERSION_PAGES_MAX {
            self.changed_all_pages();
            return;
        }
        let mut pages = self.pages.lock();
        let v = self.now.fetch_add(1, Ordering::AcqRel) + 1;
        for p in first..=last {
            pages.insert(p, v);
        }
    }

    /// Everything may have changed (another frame, another list of blocks).
    pub fn changed_all(&self) {
        self.watched.lock().clear();
        self.changed_all_pages();
    }

    fn changed_all_pages(&self) {
        let mut pages = self.pages.lock();
        let v = self.now.fetch_add(1, Ordering::AcqRel) + 1;
        self.floor.store(v, Ordering::Release);
        pages.clear();
    }

    /// Whether no page of the ranges (start, length) changed after `stamp`.
    pub fn unchanged(&self, ranges: &[(u64, u64)], stamp: u64) -> bool {
        let pages = self.pages.lock();
        if self.now.load(Ordering::Acquire) == stamp {
            return true;
        }
        if self.floor.load(Ordering::Acquire) > stamp {
            return false;
        }
        ranges.iter().all(|&(base, len)| {
            if len == 0 {
                return true;
            }
            let end = base.saturating_add(len);
            (base / VERSION_PAGE..=(end - 1) / VERSION_PAGE).all(|p| pages.get(&p).is_none_or(|&v| v <= stamp))
        })
    }
}

/// What the recorded device work wrote in guest ranges (shader and draw writes): the CPU view of these bytes is
/// stale. Shared by the arena, the recorder and the walk's host.
#[derive(Default)]
pub struct Written {
    any: AtomicBool,
    set: Mutex<RangeSet>,
    /// The same bytes as `set`, split by the write that last covered them: start to (end, stamp of [`write_stamp`]). Disjoint, not
    /// merged across stamps. A stamp of 0 is a write of unknown extent (`add_unbounded`): it proves no byte newer than anything.
    /// 48 bytes or so per entry, one entry per recorded write that nothing newer covered.
    stamped: Mutex<BTreeMap<u64, (u64, u64)>>,
    /// The parts of `set` a proven copy made from other memory (`copyproof.rs`): by destination start, with the watch (`PageVersions::watch`)
    /// of its source. A later write over a destination drops it; a change to its source ends the watch and voids it.
    fwd: Mutex<BTreeMap<u64, (super::super::copyproof::Copied, u64)>>, // by destination start: the copy and the watch id of its source
    /// Where a change of the set is noted (reads of a range turn refused when it is written, and readable again when it
    /// is cleared).
    versions: Option<Arc<PageVersions>>,
}

impl Written {
    /// A set whose changes are noted in `versions`.
    pub fn tracked(versions: Arc<PageVersions>) -> Written {
        Written { versions: Some(versions), ..Written::default() }
    }

    pub fn add(&self, start: u64, end: u64) {
        self.add_stamped(start, end, write_stamp());
    }

    /// A write of unknown extent over `start..end` (a write by a device address: any byte of the range may have been written, none is
    /// known to be). Its stamp is 0: no image write is proven older than it.
    pub fn add_unbounded(&self, start: u64, end: u64) {
        self.add_stamped(start, end, 0);
    }

    fn add_stamped(&self, start: u64, end: u64, stamp: u64) {
        self.drop_forwards(start, end);
        self.set.lock().add(start, end);
        if start < end {
            let mut m = self.stamped.lock();
            stamped_cut(&mut m, start, end);
            m.insert(start, (end, stamp));
        }
        self.any.store(true, Ordering::Release);
        if let Some(v) = &self.versions {
            v.changed(start, end);
        }
    }

    /// A write over `start..end`: no copy forwarded there holds any more.
    fn drop_forwards(&self, start: u64, end: u64) {
        let mut f = self.fwd.lock();
        if f.is_empty() {
            return;
        }
        let hit: Vec<u64> = f.iter().filter(|(_, (c, _))| (c.dst.base < end && start < c.dst.base + c.dst.len) || (c.src.base < end && start < c.src.base + c.src.len)).map(|(k, _)| *k).collect();
        for k in hit {
            if let (Some((_, id)), Some(v)) = (f.remove(&k), &self.versions) {
                v.unwatch(id);
            }
        }
    }

    /// The dispatch recorded just now copied `c` (call after its write was noted). Nothing is forwarded without a version clock.
    pub fn set_forward(&self, c: &super::super::copyproof::Copied) {
        let Some(v) = &self.versions else { return };
        self.drop_forwards(c.dst.base, c.dst.base + c.dst.len);
        let id = v.watch(c.src.base, c.src.base + c.src.len);
        self.fwd.lock().insert(c.dst.base, (c.clone(), id));
    }

    /// The address of the dword a forwarded copy made the dword at `addr` from, while its source and destination are unchanged.
    pub fn forward_source(&self, addr: u64) -> Option<u64> {
        let v = self.versions.as_ref()?;
        let f = self.fwd.lock();
        let (_, (c, id)) = f.range(..=addr).next_back()?;
        if addr >= c.dst.base + c.dst.len || !v.watching(*id) {
            return None;
        }
        Some(c.source_of(addr))
    }

    /// Whether `start..end` is written and every written part of it is forwarded.
    pub fn forwarded(&self, start: u64, end: u64) -> bool {
        let Some(v) = &self.versions else { return false };
        let pieces = self.pieces(start, end);
        if pieces.is_empty() {
            return false;
        }
        let f = self.fwd.lock();
        pieces.into_iter().all(|(a, b)| {
            let mut at = a;
            while at < b {
                let Some((_, (c, id))) = f.range(..=at).next_back() else { return false };
                let end = c.dst.base + c.dst.len;
                if at >= end || !v.watching(*id) {
                    return false;
                }
                at = end;
            }
            true
        })
    }

    pub(super) fn version(&self) -> u64 {
        self.versions.as_ref().map_or(0, |versions| versions.now.load(Ordering::Acquire))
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

    /// Whether every byte of `start..end` was written by recorded work with a stamp above `stamp` (a write of unknown extent never
    /// counts). Work: one map walk over the entries inside the range, at most one per write that left bytes in it.
    pub fn newer_than(&self, start: u64, end: u64, stamp: u64) -> bool {
        if start >= end {
            return true;
        }
        if !self.any.load(Ordering::Acquire) {
            return false;
        }
        let m = self.stamped.lock();
        let from = m.range(..=start).next_back().map_or(0, |(&k, _)| k);
        let mut at = start;
        for (&s, &(e, st)) in m.range(from..end) {
            if e <= at {
                continue;
            }
            if s > at || st <= stamp {
                return false;
            }
            at = e;
            if at >= end {
                return true;
            }
        }
        at >= end
    }

    /// The parts of `start..end` written by recorded work with a stamp above `stamp`, sorted and merged, each cut to the range; None
    /// when a write of unknown extent (stamp 0) touched the range, since any byte of it may then be newer and no part can be told from
    /// another. Work: one map walk over the entries inside the range.
    pub fn newer_pieces(&self, start: u64, end: u64, stamp: u64) -> Option<Vec<(u64, u64)>> {
        let mut out: Vec<(u64, u64)> = Vec::new();
        if start >= end || !self.any.load(Ordering::Acquire) {
            return Some(out);
        }
        let m = self.stamped.lock();
        let from = m.range(..=start).next_back().map_or(0, |(&k, _)| k);
        for (&s, &(e, st)) in m.range(from..end) {
            if e <= start {
                continue;
            }
            if st == 0 {
                return None;
            }
            if st > stamp {
                let (a, b) = (s.max(start), e.min(end));
                match out.last_mut() {
                    Some(l) if l.1 == a => l.1 = b,
                    _ => out.push((a, b)),
                }
            }
        }
        Some(out)
    }

    /// Whether no byte of `start..end` was written by recorded work with a stamp above `stamp` (a write of unknown extent counts as newer:
    /// its stamp is 0 and it may have written any byte). Every write that touched the range is then older than `stamp`, or none did.
    /// Work: one map walk over the entries inside the range.
    pub fn none_newer_than(&self, start: u64, end: u64, stamp: u64) -> bool {
        if start >= end || !self.any.load(Ordering::Acquire) {
            return true;
        }
        let m = self.stamped.lock();
        let from = m.range(..=start).next_back().map_or(0, |(&k, _)| k);
        m.range(from..end).all(|(_, &(e, st))| e <= start || (st != 0 && st <= stamp))
    }

    /// `start..end` is no longer written as far as the CPU view goes (it was read back into it).
    pub fn clear(&self, start: u64, end: u64) {
        self.drop_forwards(start, end);
        self.set.lock().remove(start, end);
        stamped_cut(&mut self.stamped.lock(), start, end);
        if let Some(v) = &self.versions {
            v.changed(start, end);
        }
    }
}

/// The stamp of the next recorded write (buffer or image, in the order the walk records them): every call returns a greater number
/// than the one before, 1 first. One relaxed atomic add.
pub fn write_stamp() -> u64 {
    WRITE_CLOCK.fetch_add(1, Ordering::Relaxed) + 1
}

static WRITE_CLOCK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Takes `start..end` out of the stamped ranges; a range that straddles an edge is cut.
fn stamped_cut(m: &mut BTreeMap<u64, (u64, u64)>, start: u64, end: u64) {
    if start >= end {
        return;
    }
    let from = m.range(..=start).next_back().map_or(0, |(&k, _)| k);
    let hit: Vec<(u64, u64, u64)> = m.range(from..end).filter(|&(_, &(e, _))| e > start).map(|(&s, &(e, st))| (s, e, st)).collect();
    for (s, e, st) in hit {
        m.remove(&s);
        if s < start {
            m.insert(s, (start, st));
        }
        if e > end {
            m.insert(end, (e, st));
        }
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

/// What frame space needs to know of where the saved blocks lie: the run holding a whole range, and whether any saved
/// byte lies in a span.
pub trait Layout {
    fn find(&self, r: GuestRange) -> Result<(usize, u64), &'static str>;
    fn touches(&self, start: u64, end: u64) -> bool;
}

impl Layout for RunTable {
    fn find(&self, r: GuestRange) -> Result<(usize, u64), &'static str> {
        RunTable::find(self, r)
    }

    fn touches(&self, start: u64, end: u64) -> bool {
        RunTable::touches(self, start, end)
    }
}

/// The runs of a session (the union of its frames' blocks) seen through the blocks the current frame lists: a range
/// is found only when every byte of it lies in a block this frame lists (`live`); a block only other frames list is
/// `arena_gap` for this one, as in a one-frame run.
#[derive(Clone, Debug, Default)]
pub struct LiveTable {
    runs: Arc<RunTable>,
    live: RangeSet,
}

impl LiveTable {
    pub fn new(runs: Arc<RunTable>, live: RangeSet) -> LiveTable {
        LiveTable { runs, live }
    }

    /// Whether the range lies inside one run and in listed blocks.
    pub fn contains(&self, base: u64, len: u64) -> bool {
        Layout::find(self, GuestRange { base, len }).is_ok()
    }

    pub fn is_live(&self, start: u64, end: u64) -> bool {
        self.live.covers(start, end)
    }
}

impl Layout for LiveTable {
    fn find(&self, r: GuestRange) -> Result<(usize, u64), &'static str> {
        let found = self.runs.find(r)?;
        if r.len > 0 && !self.live.covers(r.base, r.base + r.len) {
            return Err(hole::ARENA_GAP);
        }
        Ok(found)
    }

    fn touches(&self, start: u64, end: u64) -> bool {
        self.live.overlaps(start, end)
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
    pub fn place_write(&self, table: &impl Layout, r: GuestRange) -> Result<Place, &'static str> {
        self.place_write_with(table, r, &mut Evaluation::off())
    }

    fn place_write_with<P: EvaluationPolicy>(
        &self, table: &impl Layout, r: GuestRange, evaluation: &mut Evaluation<'_, P>,
    ) -> Result<Place, &'static str> {
        let place = self.decide_place_write(table, r, evaluation);
        rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.cp_destination.use", place)
    }

    #[inline(always)]
    fn decide_place_write<P: EvaluationPolicy>(
        &self, table: &impl Layout, r: GuestRange, evaluation: &mut Evaluation<'_, P>,
    ) -> Result<Place, &'static str> {
        if let Ok((i, off)) = table.find(r) {
            return rdna::decide!(P, evaluation, "wifcomp.fixcompc.cp_destination.saved", Ok(Place::Run(i, off)));
        }
        let Some(end) = r.base.checked_add(r.len) else {
            return rdna::decide!(P, evaluation, "wifcomp.fixcompc.cp_destination.overflow", Err(hole::ARENA_GAP));
        };
        if r.len == 0 {
            return rdna::decide!(P, evaluation, "wifcomp.fixcompc.cp_destination.empty_unmapped", Err(hole::ARENA_GAP));
        }
        let block = r.base & !(BLOCK_BYTES - 1);
        if end > block + BLOCK_BYTES || table.touches(block, block + BLOCK_BYTES) {
            return rdna::decide!(P, evaluation, "wifcomp.fixcompc.cp_destination.crosses_or_touches", Err(hole::ARENA_GAP));
        }
        rdna::decide!(P, evaluation, "wifcomp.fixcompc.cp_destination.frame_space",
            Ok(Place::Space { block, offset: r.base - block, new: !self.blocks.contains(&block) }))
    }

    /// Where a read of `r` goes: a run, or frame space only when every byte was written by the frame.
    pub fn place_read(&self, table: &impl Layout, r: GuestRange) -> Result<Place, &'static str> {
        self.place_read_with(table, r, &mut Evaluation::off())
    }

    fn place_read_with<P: EvaluationPolicy>(
        &self, table: &impl Layout, r: GuestRange, evaluation: &mut Evaluation<'_, P>,
    ) -> Result<Place, &'static str> {
        let place = self.decide_place_read(table, r, evaluation);
        rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.copy_source.use", place)
    }

    #[inline(always)]
    fn decide_place_read<P: EvaluationPolicy>(
        &self, table: &impl Layout, r: GuestRange, evaluation: &mut Evaluation<'_, P>,
    ) -> Result<Place, &'static str> {
        if let Ok((i, off)) = table.find(r) {
            return rdna::decide!(P, evaluation, "wifcomp.fixcompc.copy_source.saved", Ok(Place::Run(i, off)));
        }
        let Some(end) = r.base.checked_add(r.len) else {
            return rdna::decide!(P, evaluation, "wifcomp.fixcompc.copy_source.overflow", Err(hole::ARENA_GAP));
        };
        let block = r.base & !(BLOCK_BYTES - 1);
        if self.blocks.contains(&block) && end <= block + BLOCK_BYTES && self.written.covers(r.base, end) {
            return rdna::decide!(P, evaluation, "wifcomp.fixcompc.copy_source.frame_space",
                Ok(Place::Space { block, offset: r.base - block, new: false }));
        }
        rdna::decide!(P, evaluation, "wifcomp.fixcompc.copy_source.unmapped", Err(hole::ARENA_GAP))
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

/// The save hole kinds whose address is a 64 KiB block of memory (`save.rs`: the block the save could not prove;
/// `gpu_home_not_written_back` pushes the block's address as well).
pub(crate) fn block_kind(name: &str) -> bool {
    matches!(name, "block_not_snapshotted" | "gpu_write_not_undone" | "cpu_write_during_frame" | "gpu_home_not_written_back")
}

/// The pages the CPU wrote during frame `frame` (`cpuw-<i>.pages`): None when the save has no such list for the frame.
fn cpuw_pages(dir: &std::path::Path, frame: usize) -> Result<Option<Vec<u64>>, String> {
    if !dir.join(format!("cpuw-{frame}.pages")).exists() {
        return Ok(None);
    }
    super::super::savefmt::read_cpuw_pages(dir, frame).map(Some)
}

/// The page the CPU-write kinds name (`save.rs` `PAGE`; `resolve_cpu` and `post_holes` print the page's base address).
const SAVE_PAGE: u64 = 4096;

/// The page kind a no-game player's carry between saved frames names when the native engine's own work wrote (or was booked to write)
/// a page the game's CPU also wrote: the save cannot say which came last, so the page is not written and a read over it is refused.
pub const CARRY_PAGE_GPU_WRITTEN: &str = "carry_page_gpu_written";
/// The page kind the carry names when the saved bytes of a page changed between two frames and nothing the save lists (no CPU-written
/// page) and nothing the engine did (no write noted or booked) explains the change: the page is not written.
pub const CARRY_PAGE_CHANGED_UNLISTED: &str = "carry_page_changed_unlisted";

/// The save hole kinds whose address is a 4 KiB page of memory: the CPU's writes the save could not prove
/// (`cpu_take_failed` prints a take index, not an address: it stays out of this list and matches nothing real) and the two pages a
/// no-game player's carry names (`CARRY_PAGE_GPU_WRITTEN`, `CARRY_PAGE_CHANGED_UNLISTED`; a saved frame's own list never holds them).
fn page_kind(name: &str) -> bool {
    matches!(
        name,
        "cpu_start_not_saved"
            | "cpu_version_not_kept"
            | "cpu_rewrote_between_reads"
            | "read_after_cpu_wait"
            | "cpu_write_after_frame"
            | "cpu_write_unseen"
            | CARRY_PAGE_GPU_WRITTEN
            | CARRY_PAGE_CHANGED_UNLISTED
    )
}

/// Whether the save hole `name` at `a` overlaps the range. A block kind covers the 64 KiB block holding its address, a
/// page kind the 4 KiB page; every other kind names a surface or a range by its base address (the save prints no length),
/// so it is found when the range contains that base.
fn hole_overlaps(name: &str, a: u64, r: GuestRange) -> bool {
    let end = r.base.saturating_add(r.len);
    if block_kind(name) {
        let b = a & !(BLOCK_BYTES - 1);
        b < end && r.base < b + BLOCK_BYTES
    } else if page_kind(name) {
        let p = a & !(SAVE_PAGE - 1);
        p < end && r.base < p + SAVE_PAGE
    } else {
        r.base <= a && a < end
    }
}

/// Whether the save hole `name` at `a` is one of GPU-image memory whose bytes the device copy holds since an image sync (`GpuArena::synced`).
fn is_synced(synced: &BTreeSet<u64>, name: &str, a: u64) -> bool {
    synced.contains(&a) && super::super::images::is_gpu_kind(name)
}

/// The sorted, distinct bases of the save holes that name GPU-image memory (`images::is_gpu_kind`).
pub fn gpu_hole_bases_of(holes: &[(String, u64)]) -> Vec<u64> {
    let mut v: Vec<u64> = holes.iter().filter(|(n, _)| super::super::images::is_gpu_kind(n)).map(|(_, a)| *a).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// Whether any span of `nonres` (`(start, end)`, sorted by start, disjoint) holds a byte of `r` (one binary search): the frame's
/// non-resident texture memory.
pub fn non_resident_of(nonres: &[(u64, u64)], r: GuestRange) -> bool {
    let end = r.base.saturating_add(r.len);
    let first = nonres.partition_point(|s| s.1 <= r.base);
    nonres.get(first).is_some_and(|s| s.0 < end)
}

/// The parts of `nonres` (`(start, end)`, sorted by start, disjoint) inside `r`, each cut to `r`, sorted: the exact spans behind
/// [`non_resident_of`] (one binary search and one step per span met). For `r.len > 0` the result is empty exactly when `non_resident_of` is
/// false; a zero-length `r` holds no byte, so it has no span.
pub fn non_resident_spans_of(nonres: &[(u64, u64)], r: GuestRange) -> Vec<(u64, u64)> {
    let end = r.base.saturating_add(r.len);
    let first = nonres.partition_point(|s| s.1 <= r.base);
    nonres[first..].iter().take_while(|s| s.0 < end).map(|s| (s.0.max(r.base), s.1.min(end))).filter(|s| s.0 < s.1).collect()
}

/// The spans of `r` for which `any` (the answer of `Arena::non_resident` or `Host::non_resident`: some byte of the range is non-resident) holds,
/// found by halving: the exact byte spans, sorted, adjacent ones joined. The default of `Arena::non_resident_spans` for an arena that answers
/// only the yes or no; one `any` call per halving step (about `2 * 64` per span met), so an arena that holds its spans answers with
/// [`non_resident_spans_of`] instead.
pub fn non_resident_spans_by(r: GuestRange, any: &dyn Fn(GuestRange) -> bool) -> Vec<(u64, u64)> {
    fn go(lo: u64, hi: u64, any: &dyn Fn(GuestRange) -> bool, out: &mut Vec<(u64, u64)>) {
        if lo >= hi || !any(GuestRange { base: lo, len: hi - lo }) {
            return;
        }
        if hi - lo == 1 {
            match out.last_mut() {
                Some(last) if last.1 == lo => last.1 = hi,
                _ => out.push((lo, hi)),
            }
            return;
        }
        let mid = lo + (hi - lo) / 2;
        go(lo, mid, any, out);
        go(mid, hi, any, out);
    }
    let mut out = Vec::new();
    go(r.base, r.base.saturating_add(r.len), any, &mut out);
    out
}

/// The least base of `sorted` that is `base` or above (one binary search).
pub fn first_at_or_above(sorted: &[u64], base: u64) -> Option<u64> {
    sorted.get(sorted.partition_point(|b| *b < base)).copied()
}

/// The first save hole that overlaps the range.
pub fn save_hole_of<'a>(holes: &'a [(String, u64)], r: GuestRange) -> Option<&'a str> {
    holes.iter().find(|(n, a)| hole_overlaps(n, *a, r)).map(|(n, _)| n.as_str())
}

/// The first save hole that overlaps the range and is not of kind `kind`.
pub fn save_hole_besides_of<'a>(holes: &'a [(String, u64)], r: GuestRange, kind: &str) -> Option<&'a str> {
    holes.iter().find(|(n, a)| n != kind && hole_overlaps(n, *a, r)).map(|(n, _)| n.as_str())
}

/// The numbering of a frame's submissions the save tool uses (`save.rs`: the walk runs the submissions in order and writes
/// a `START` record for each, with the queue's own count): (queue, the record's base) to the record's place among the
/// `START` records of the trace, in file order.
pub fn submission_map(records: &[super::super::trace::Record]) -> HashMap<(u32, u64), u32> {
    let mut m = HashMap::new();
    let mut k = 0u32;
    for r in records.iter().filter(|r| r.kind == super::super::trace::KIND_SUBMISSION_START) {
        m.insert((r.queue, r.base), k);
        k += 1;
    }
    m
}

/// The word at `addr` in the version of its page that submission `sub` sees: `vers` is sorted by (page, first
/// submission). None: no record of that page covers the submission, or `addr` is not 4-aligned.
pub fn cpu_word_of(vers: &[CpuVer], sub: u32, addr: u64) -> Option<u32> {
    if addr % 4 != 0 {
        return None;
    }
    let page = addr & !(SAVE_PAGE - 1);
    let (_, bytes) = cpu_page_of(vers, sub, page)?;
    let off = (addr - page) as usize;
    Some(u32::from_le_bytes(bytes.get(off..off + 4)?.try_into().ok()?))
}

/// The version of the page at `page` that submission `sub` sees: its index in `vers` and its bytes (`cpu_word_of`'s rule).
pub fn cpu_page_of(vers: &[CpuVer], sub: u32, page: u64) -> Option<(u32, &[u8])> {
    let n = vers.partition_point(|v| (v.page, v.first_sub) <= (page, sub));
    let i = n.checked_sub(1)?;
    let v = vers.get(i)?;
    (v.page == page && sub <= v.last_sub).then(|| (i as u32, v.bytes.as_slice()))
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

/// What loading a frame into the arena did.
#[derive(Clone, Debug, Default)]
pub struct ArenaStats {
    /// Blocks the frame lists and the save can give.
    pub blocks: u64,
    /// Bytes of those blocks (a one-frame run: the bytes of its runs).
    pub bytes: u64,
    /// Runs of the arena (a session: of the union of its frames).
    pub runs: usize,
    pub upload_ms: f64,
    /// Blocks and bytes sent to the device for this frame (a session's later frames send only what changed).
    pub uploaded_blocks: u64,
    pub uploaded_bytes: u64,
    /// Blocks the frame lists that the save cannot give: (kind, address, why).
    pub problems: Vec<(String, u64, String)>,
}

pub(super) fn arena_usage() -> vk::BufferUsageFlags {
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

/// The blocks a later frame sends to the device: those it lists that the device does not hold as listed. A block is
/// sent when it is new, when its hash differs from the one last uploaded, or when device work wrote it since (`dirty`:
/// the save wins, so the device bytes go back to the save's). Pure. Sorted by address.
pub fn upload_plan(uploaded: &HashMap<u64, u64>, list: &HashMap<u64, u64>, dirty: &RangeSet) -> Vec<u64> {
    let mut v: Vec<u64> = list
        .iter()
        .filter(|(addr, hash)| uploaded.get(addr) != Some(hash) || dirty.overlaps(**addr, **addr + BLOCK_BYTES))
        .map(|(addr, _)| *addr)
        .collect();
    v.sort_unstable();
    v
}

/// The blocks whose bytes frame k does not share with the frame before it: listed in only one of the two, or listed
/// with another hash. Pure.
pub fn changed_blocks(prev: &HashMap<u64, u64>, list: &HashMap<u64, u64>) -> BTreeSet<u64> {
    let mut out = BTreeSet::new();
    for (addr, hash) in list {
        if prev.get(addr) != Some(hash) {
            out.insert(*addr);
        }
    }
    for addr in prev.keys() {
        if !list.contains_key(addr) {
            out.insert(*addr);
        }
    }
    out
}

pub(super) type CpTarget = (BufRef, Option<(vk::Buffer, u64, u64)>);

pub struct GpuArena {
    /// The runs: the blocks of every frame of the session (a one-frame run: the frame's).
    runs_table: Arc<RunTable>,
    /// The runs seen through the blocks the current frame lists.
    table: Arc<LiveTable>,
    /// Where each block address of the union lies: (run, offset in it).
    places: HashMap<u64, (usize, u64)>,
    /// The hash of the bytes the device holds at each block address, as last sent from the save.
    uploaded: HashMap<u64, u64>,
    /// The block list of the frame loaded last.
    prev_list: Option<Arc<HashMap<u64, u64>>>,
    space: FrameSpace,
    space_bufs: BTreeMap<u64, (vk::Buffer, vk::DeviceMemory)>,
    runs: Vec<Run>,
    host: Arc<FileHost>,
    /// The CPU view's change stamps (the host's: every write of the walk, and what this arena adds: the written set, the
    /// frame space and the frame's own load).
    vers: Arc<PageVersions>,
    save_holes: Vec<(String, u64)>,
    /// The bases of the save holes that name GPU-image memory (`images::is_gpu_kind`), sorted: where the arena's bytes stop being the
    /// memory's contents (`Arena::gpu_image_from`).
    gpu_hole_bases: Vec<u64>,
    /// The bases of the GPU-image holes whose memory the device copy holds as the image's own bytes since this frame began: the image
    /// store wrote the image's guest-layout bytes into the arena (`ImageStore::sync_to_arena`), so the save's stale bytes are gone from the
    /// device and the hole no longer applies there. Empty at a frame's start.
    synced: Mutex<BTreeSet<u64>>,
    /// The frame's non-resident texture memory (`Meta::nonres`), sorted: not mapped, inside a PRT aperture; read as zero bytes, which is the value the
    /// device gives a fetch of a non-resident region (Vulkan `residencyNonResidentStrict`: "as if the resource was populated with 0"; owner G391: best
    /// evidence, counted `prt_nonresident_device_value`, not a claim about what a console returns).
    nonres: Vec<(u64, u64)>,
    sparse_map_evidence: Option<SparseMapEvidence>,
    sparse_hold: super::super::images::sparse::feed::SavedHold,
    sparse_apertures: [(u64, u64); 3],
    /// The current frame's page versions (`cpuv-<i>.bin`), empty when the save has none.
    cpu_vers: Arc<Vec<CpuVer>>,
    /// The version (`cpu_vers` index) each page holds on the device after a replay swap (`cpu_page`); a page absent holds the
    /// bytes the frame loaded. The blocks of these pages are sent again when the next frame loads.
    cpu_dev: std::sync::Mutex<HashMap<u64, u32>>,
    /// The wait-release page versions (`cpur-<i>.bin`) the current frame's file holds, counted; no read is served from them.
    cpur_versions: u64,
    /// `Arena::uint_block_route`: false for an NFSAVE3 save.
    uint_block_route: bool,
    /// The GPU image texels the save holds for the session's first frame (`gimg-<i>.bin`), by base, several images at a base in
    /// the file's order; empty after that frame and for a save with none.
    gpu_images: HashMap<u64, Vec<(SavedTexels, SavedPlaneLayouts)>>,
    /// What the frames of the session after the first carry of the texels in `gpu_images` (they are the session's start; the device
    /// holds them from then on, nothing loads them again): a skipped command of an earlier frame that may have written anywhere,
    /// the guest memory refused or skipped commands wrote, the surfaces they named, and the surfaces a command of an earlier
    /// frame wrote or tried to write (`carry_frame`).
    carry: GpuCarry,
    /// The current frame's submission numbering (`submission_map`), empty until the frame's trace is known.
    subs: HashMap<(u32, u64), u32>,
    pub written: Arc<Written>,
    pub stats: ArenaStats,
    /// A number that grows with every change to where guest memory lies on the device (a frame load, a frame-space block, a
    /// range the frame space holds): the run table the resolver kernel reads is sent again when it differs.
    devver: u64,
    /// The device run table of `devver`.
    dev_cache: std::sync::Mutex<Option<(u64, Arc<Vec<DevRun>>)>>,
}

/// One run of the device run table (`GpuArena::device_runs`): a guest range that lies in one device buffer, with the buffer's
/// device address at its start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DevRun {
    pub start: u64,
    pub end: u64,
    pub dev: u64,
}

/// The device run table: sorted and disjoint, with a version number that changes when it does.
#[derive(Clone, Debug)]
pub struct DeviceRuns {
    pub version: u64,
    pub runs: Arc<Vec<DevRun>>,
}

impl GpuArena {
    /// Places frame `frame`'s saved blocks on the device (inflates every block the frame lists).
    pub fn build(host: &Arc<FileHost>, frame: usize) -> Result<GpuArena, String> {
        Self::build_run(host, &[frame])
    }

    /// The runs of the union of the frames' blocks, with `frames[0]` loaded. Later frames of the session are loaded
    /// with [`GpuArena::begin_frame`].
    pub fn build_run(host: &Arc<FileHost>, frames: &[usize]) -> Result<GpuArena, String> {
        let t0 = std::time::Instant::now();
        let save = host.save().clone();
        let first = *frames.first().ok_or("an arena of no frames")?;
        // Every address any frame lists, with the longest block the save gives for it.
        let mut longest: BTreeMap<u64, u64> = BTreeMap::new();
        for &f in frames {
            for (&addr, &hash) in save.frame_blocks(f)?.iter() {
                if let Ok(len) = save.block_len(hash) {
                    let e = longest.entry(addr).or_default();
                    *e = (*e).max(len as u64);
                }
            }
        }
        let sizes: Vec<(u64, u64)> = longest.into_iter().collect();
        let (table, placed) = plan_runs(&sizes, RUN_CAP);
        let places: HashMap<u64, (usize, u64)> = sizes.iter().zip(placed).map(|((a, _), p)| (*a, p)).collect();
        let c = ctx();
        let mut runs: Vec<Run> = Vec::with_capacity(table.len());
        let usage = arena_usage();
        for i in 0..table.len() {
            let (base, len) = table.run(i);
            match c.device_buffer(len, usage) {
                Ok((buffer, memory)) => {
                    // (Named in a device fault report: `faultnames`; forgotten in `free_runs` and the drop.)
                    super::super::faultnames::note_arena_run(buffer, base, len);
                    runs.push(Run { base, len, buffer, memory });
                }
                Err(e) => {
                    free_runs(&runs);
                    return Err(format!("arena run {base:#x}+{len:#x}: {e}"));
                }
            }
        }
        let runs_table = Arc::new(table);
        let mut arena = GpuArena {
            runs_table: runs_table.clone(),
            table: Arc::new(LiveTable::new(runs_table, RangeSet::default())),
            places,
            uploaded: HashMap::new(),
            prev_list: None,
            space: FrameSpace::default(),
            space_bufs: BTreeMap::new(),
            runs,
            host: host.clone(),
            vers: host.versions(),
            save_holes: Vec::new(),
            gpu_hole_bases: Vec::new(),
            synced: Mutex::new(BTreeSet::new()),
            nonres: Vec::new(),
            sparse_map_evidence: None,
            sparse_hold: Default::default(),
            sparse_apertures: [(0, 0); 3],
            cpu_vers: Arc::new(Vec::new()),
            cpu_dev: Default::default(),
            cpur_versions: 0,
            uint_block_route: true,
            gpu_images: HashMap::new(),
            carry: GpuCarry::default(),
            subs: HashMap::new(),
            written: Arc::new(Written::tracked(host.versions())),
            stats: ArenaStats::default(),
            devver: 1,
            dev_cache: std::sync::Mutex::new(None),
        };
        // (On an error the arena's drop frees the runs.)
        arena.load_frame(first, &RangeSet::default())?;
        arena.stats.upload_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(arena)
    }

    /// Starts frame `frame` of the session: the blocks it lists are the arena's live blocks, and those whose bytes the
    /// device does not hold as listed are sent (new, another hash, or written by device work since: `dirty`, so the save
    /// wins). Nothing was written yet, the frame space starts empty. Returns the blocks whose bytes differ from the
    /// previous frame's list (new, another hash, or no longer listed), for the image store.
    pub fn begin_frame(&mut self, frame: usize, dirty: &RangeSet) -> Result<BTreeSet<u64>, String> {
        let t0 = std::time::Instant::now();
        let changed = self.load_frame(frame, dirty)?;
        self.stats.upload_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(changed)
    }

    pub(super) fn enable_sparse_replay(&mut self, frame: usize, evidence: SparseMapEvidence) {
        self.sparse_map_evidence = Some(evidence);
        self.set_sparse_hold(frame);
    }

    fn set_sparse_hold(&mut self, frame: usize) {
        let meta = &self.host.save().meta;
        self.sparse_hold = super::super::images::sparse::feed::SavedHold(meta.maps[frame].as_ref().map_or(0, |maps| maps.gen0));
        self.sparse_apertures = [(0, 0); 3];
        for &(index, base, size) in &meta.prt[frame] {
            self.sparse_apertures[index as usize] = (base, size);
        }
    }

    fn load_frame(&mut self, frame: usize, dirty: &RangeSet) -> Result<BTreeSet<u64>, String> {
        let save = self.host.save().clone();
        // A page the replay swapped no longer holds what was uploaded: its block is sent again if this frame lists it.
        let swapped = std::mem::take(&mut *self.cpu_dev.lock().unwrap());
        for (page, _) in &swapped {
            self.uploaded.remove(&(page & !(BLOCK_BYTES - 1)));
        }
        let list = save.frame_blocks(frame)?;
        let mut stats = ArenaStats { runs: self.runs_table.len(), ..ArenaStats::default() };
        // The blocks the save can give (the index has them: no byte of a block is inflated for this), and where this frame's live
        // ones lie. A block that is in the index but does not inflate is found when it is sent, and then is not live.
        let mut known: HashMap<u64, u32> = HashMap::with_capacity(list.len());
        let mut listed: Vec<(u64, u64)> = list.iter().map(|(&a, &h)| (a, h)).collect();
        listed.sort_unstable();
        for (addr, hash) in listed {
            match save.block_len(hash) {
                Ok(len) => {
                    if !self.places.contains_key(&addr) {
                        return Err(format!("frame {frame} lists block {addr:#x}, which is not in this arena's frames"));
                    }
                    known.insert(addr, len);
                }
                Err((kind, why)) => stats.problems.push((kind.to_string(), addr, why)),
            }
        }
        let send: Vec<u64> = upload_plan(&self.uploaded, &list, dirty).into_iter().filter(|a| known.contains_key(a)).collect();
        // A block device work wrote no longer holds what was uploaded, whether or not this frame lists it.
        self.uploaded.retain(|a, _| !dirty.overlaps(*a, *a + BLOCK_BYTES));
        let jobs: Vec<SendJob> = send.iter().map(|a| SendJob { addr: *a, hash: list[a], len: known[a], place: self.places[a] }).collect();
        // The blocks are inflated into the staging buffer a chunk at a time (nothing of the frame's saved memory is held
        // on the host for the upload).
        let failed = upload(&self.runs, &jobs, &save, &self.host)?;
        let mut sent = jobs.len() as u64;
        let mut sent_bytes = jobs.iter().map(|j| j.len as u64).sum::<u64>();
        for (k, kind, why) in &failed {
            let j = &jobs[*k];
            known.remove(&j.addr);
            stats.problems.push((kind.to_string(), j.addr, why.clone()));
            sent -= 1;
            sent_bytes -= j.len as u64;
        }
        let failed_at: std::collections::HashSet<usize> = failed.iter().map(|f| f.0).collect();
        for (k, j) in jobs.iter().enumerate() {
            if !failed_at.contains(&k) {
                self.uploaded.insert(j.addr, j.hash);
            }
        }
        stats.uploaded_blocks = sent;
        stats.uploaded_bytes = sent_bytes;
        let mut live = RangeSet::default();
        for (&addr, &len) in &known {
            live.add(addr, addr + len as u64);
            stats.blocks += 1;
            stats.bytes += len as u64;
        }
        // (The first frame an arena loads starts the session.)
        let first_load = self.prev_list.is_none();
        let changed = match &self.prev_list {
            Some(prev) => changed_blocks(prev, &list),
            None => BTreeSet::new(),
        };
        self.table = Arc::new(LiveTable::new(self.runs_table.clone(), live));
        self.prev_list = Some(list);
        self.save_holes = save.meta.holes[frame].clone();
        self.gpu_hole_bases = gpu_hole_bases_of(&self.save_holes);
        // (The frame's blocks were sent again where device work wrote them: the save's bytes are on the device, the holes apply again.)
        self.synced.lock().clear();
        self.nonres = save.meta.nonres.get(frame).cloned().unwrap_or_default();
        self.nonres.sort_unstable();
        if self.sparse_map_evidence.is_some() {
            self.set_sparse_hold(frame);
        }
        self.cpu_vers = Arc::new(save.cpu_versions(frame)?.unwrap_or_default());
        // (NFSAVE3: the wait-release versions are read and counted; no read is served from them, `read_after_cpu_wait` still refuses.)
        self.cpur_versions = save.cpur(frame)?.map_or(0, |f| f.vers.len() as u64);
        if self.cpur_versions > 0 {
            crate::info!("native-frame: frame {frame}: {} wait-release page versions in cpur-{frame}.bin (counted; reads after a CPU wait stay refused)", self.cpur_versions);
        }
        use super::super::file_host::{FORMAT_V1, FORMAT_V2};
        self.uint_block_route = matches!(save.meta.format.as_str(), FORMAT_V1 | FORMAT_V2);
        // What wrote guest memory since the session started, besides the commands the image store records (`GpuCarry::memory`):
        // the frame before's device writes (`dirty`, which holds a write of unknown extent as the whole arena), the blocks whose
        // bytes changed, and the CPU's writes in this frame (every kind the save records).
        self.carry.memory.union_with(dirty);
        for a in &changed {
            self.carry.memory.add(*a, *a + BLOCK_BYTES);
        }
        for v in self.cpu_vers.iter() {
            self.carry.memory.add(v.page, v.page + SAVE_PAGE);
        }
        for (name, a) in &self.save_holes {
            if block_kind(name) {
                let b = *a & !(BLOCK_BYTES - 1);
                self.carry.memory.add(b, b + BLOCK_BYTES);
            } else if page_kind(name) {
                let p = *a & !(SAVE_PAGE - 1);
                self.carry.memory.add(p, p + SAVE_PAGE);
            }
        }
        for (page, _) in &swapped {
            self.carry.memory.add(*page & !(SAVE_PAGE - 1), (*page & !(SAVE_PAGE - 1)) + SAVE_PAGE);
        }
        match cpuw_pages(&save.dir, frame) {
            Ok(Some(pages)) => {
                for p in pages {
                    self.carry.memory.add(p, p + SAVE_PAGE);
                }
            }
            // The save lists no pages the CPU wrote in this frame: the CPU's writes are not known, and a surface made from GPU texels
            // cannot be said to hold what the device does.
            Ok(None) => self.carry.cpu_unknown = true,
            Err(e) => return Err(e),
        }
        // The images were read at the hold that starts each saved frame: they are the contents of a session that starts there (the
        // first frame the arena loads: frame 0 of a run of every frame, or the one frame a run of one names). The device holds
        // them from then on and they are loaded once (a frame after the first keeps the texels in memory, and `gpu_image` hands
        // one out only for a surface nothing wrote since: `carry_frame`).
        if first_load {
            self.gpu_images.clear();
            for (texels, layouts) in save.gpu_images(frame)? {
                self.gpu_images.entry(texels.base).or_default().push((texels, layouts));
            }
        }
        self.subs.clear();
        self.written = Arc::new(Written::tracked(self.vers.clone()));
        self.space = FrameSpace::default();
        self.devver += 1;
        self.stats = stats;
        // (After the frame's holes, list and written set are in: a read made before them is stale.)
        self.vers.changed_all();
        Ok(changed)
    }

    /// A frame of the session ended and the next one starts: what the frames so far may have written, for the texels the session
    /// started with (`gpu_images`). `prev` is the frame that ended (its refused and skipped writes), `written` the image store's
    /// surfaces a command wrote or tried to write (`ImageStore::written_bases`, all frames so far). Called once per frame after
    /// the first, before its commands.
    pub fn carry_frame(&mut self, prev: &super::seam::PrevWrites, written: BTreeSet<u64>, written_ranges: &RangeSet) {
        self.carry.frame(prev, written, written_ranges);
    }

    /// The memory written since the session started that the save and the replay know of (`GpuCarry::memory`), as of the frame
    /// loaded last.
    pub fn carry_memory(&self) -> Arc<RangeSet> {
        self.carry.memory()
    }

    /// The current frame's submission numbering (`submission_map` of its trace's records).
    pub fn set_submissions(&mut self, subs: HashMap<(u32, u64), u32>) {
        self.subs = subs;
    }

    /// The pages the CPU rewrote in the current frame, as each submission sees them, for the readers' command-processor reads
    /// (`reader::CpuPages`); None when the frame has none.
    pub fn cpu_pages(&self) -> Option<Arc<super::super::reader::CpuPages>> {
        super::super::reader::CpuPages::new(self.cpu_vers.clone(), &self.save_holes, self.subs.clone()).map(Arc::new)
    }

    /// The runs seen through the current frame's blocks.
    pub fn table(&self) -> Arc<LiveTable> {
        self.table.clone()
    }

    /// The runs the device holds guest memory in, as a sorted table of the pieces `locate` finds: each live part of an arena
    /// run (the blocks the frame lists, merged where they touch inside one run) and each part of a frame-space block the frame
    /// wrote. A range lies in exactly one piece when `locate` places it (the twin of `RunTable::find`); the resolver kernel
    /// searches the same table on the device. The table is made again only when `devver` changed.
    pub fn device_runs(&self) -> DeviceRuns {
        let mut cache = self.dev_cache.lock().unwrap();
        if let Some((v, runs)) = cache.as_ref() {
            if *v == self.devver {
                return DeviceRuns { version: *v, runs: runs.clone() };
            }
        }
        let c = ctx();
        let mut out: Vec<DevRun> = Vec::new();
        for r in &self.runs {
            let addr = c.buffer_address(r.buffer);
            for (s, e) in self.table.live.pieces(r.base, r.base + r.len) {
                out.push(DevRun { start: s, end: e, dev: addr + (s - r.base) });
            }
        }
        for (&block, (buffer, _)) in &self.space_bufs {
            let addr = c.buffer_address(*buffer);
            for (s, e) in self.space.written.pieces(block, block + BLOCK_BYTES) {
                out.push(DevRun { start: s, end: e, dev: addr + (s - block) });
            }
        }
        out.sort_unstable_by_key(|r| r.start);
        let runs = Arc::new(out);
        *cache = Some((self.devver, runs.clone()));
        DeviceRuns { version: self.devver, runs }
    }

    /// (buffer, guest base, length) of each run: the recorder maps a buffer range back to guest memory with it.
    pub fn buffers(&self) -> Vec<(vk::Buffer, u64, u64)> {
        self.runs.iter().map(|r| (r.buffer, r.base, r.len)).collect()
    }

    /// Where a CP op on `r` goes. A new frame-space block gets its buffer here; the second value is then
    /// (buffer, guest base, length) for the recorder (`VkRecorder::add_run`).
    pub(super) fn check_cp_target(&self, r: GuestRange) -> Result<(), &'static str> {
        self.space.place_write(&*self.table, r).map(|_| ())
    }

    /// Stable placement geometry before allocating a missing frame-space buffer.
    pub(super) fn what_if_cp_target(&self, r: GuestRange) -> Result<(u64, Option<vk::Buffer>), &'static str> {
        Ok(match self.space.place_write(&*self.table, r)? {
            Place::Run(i, off) => (off, Some(self.runs[i].buffer)),
            Place::Space { block, offset, .. } => (offset, self.space_bufs.get(&block).map(|(buffer, _)| *buffer)),
        })
    }

    pub(super) fn cp_target_evaluated<P: seal::TracePolicy>(
        &mut self, r: GuestRange, destination: Option<&'static seal::Site>, trace: &mut seal::Trace<'_, P>,
    ) -> Result<CpTarget, &'static str> {
        let place = if let Some(site) = destination {
            self.space.place_write_with(&*self.table, r, &mut trace.entry(site, || self.devver))
        } else {
            self.space.place_write(&*self.table, r)
        };
        let allocated = match &place {
            Ok(Place::Space { block, new: true, .. }) if !self.space_bufs.contains_key(block) => {
                Some(ctx().device_buffer_cp(BLOCK_BYTES, arena_usage(), &mut trace.entry(&seal::CP_HEAP, || self.devver))
                    .map_err(|error| if error == crate::gpu::vk::CP_HEAP_NO_FIT {
                        crate::gpu::vk::CP_HEAP_NO_FIT
                    } else {
                        ARENA_FRAME_SPACE_ALLOC
                    }))
            }
            _ => None,
        };
        let evaluation = &mut trace.entry(&seal::CP_PLACEMENT, || self.devver);
        let target = self.decide_cp_target(r, place, allocated, evaluation);
        rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.cp_placement.use", target)
    }

    #[inline(always)]
    fn decide_cp_target<P: EvaluationPolicy>(
        &mut self, r: GuestRange, place: Result<Place, &'static str>,
        allocated: Option<Result<(vk::Buffer, vk::DeviceMemory), &'static str>>,
        evaluation: &mut Evaluation<'_, P>,
    ) -> Result<CpTarget, &'static str> {
        match place {
            Err(name) => rdna::decide!(P, evaluation, "wifcomp.fixcompc.cp_placement.unavailable", Err(name)),
            Ok(Place::Run(i, off)) => rdna::decide!(P, evaluation, "wifcomp.fixcompc.cp_placement.saved",
                Ok((BufRef { buffer: self.runs[i].buffer, offset: off, len: r.len }, None))),
            Ok(Place::Space { block, offset, .. }) => {
                let mut added = None;
                // A later frame can reuse the buffer with an empty written set.
                if let Some(allocated) = allocated {
                    let (buffer, memory) = match allocated {
                        Ok(memory) => memory,
                        Err(name) => return rdna::decide!(P, evaluation, "wifcomp.fixcompc.cp_placement.allocation_refused", Err(name)),
                    };
                    super::super::faultnames::note_frame_space(buffer, block, BLOCK_BYTES);
                    self.space_bufs.insert(block, (buffer, memory));
                    self.devver += 1;
                    added = Some((buffer, block, BLOCK_BYTES));
                }
                let buffer = self.space_bufs[&block].0;
                rdna::decide!(P, evaluation, "wifcomp.fixcompc.cp_placement.frame_space",
                    Ok((BufRef { buffer, offset, len: r.len }, added)))
            }
        }
    }

    pub(super) fn locate_cp<P: seal::TracePolicy>(
        &self, r: GuestRange, trace: &mut seal::Trace<'_, P>,
    ) -> Result<BufRef, &'static str> {
        Ok(self.bufref(self.space.place_read_with(&*self.table, r,
            &mut trace.entry(&seal::COPY_SOURCE, || self.devver))?, r.len))
    }

    /// Records that the frame wrote `r` (call after the CP op succeeded). A range in a saved run needs no note.
    pub fn note_cp_written(&mut self, r: GuestRange) {
        if self.table.find(r).is_ok() {
            return;
        }
        let block = r.base & !(BLOCK_BYTES - 1);
        if self.space_bufs.contains_key(&block) {
            self.space.note_written(block, r);
            self.devver += 1;
            // A range the frame space now holds is readable.
            self.vers.changed(r.base, r.base + r.len);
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
        // The texel buffer views of the arena's buffers (`bindless::Table::texel`) go with them.
        if let Some(mut t) = super::super::bindless::existing() {
            unsafe { ctx().wait_idle() };
            t.drop_texel_views();
        }
        free_runs(&self.runs);
        let c = ctx();
        unsafe {
            for (buffer, memory) in self.space_bufs.values() {
                super::super::faultnames::forget(*buffer);
                c.device.destroy_buffer(*buffer, None);
                c.device.free_memory(*memory, None);
            }
        }
    }
}

fn free_runs(runs: &[Run]) {
    let c = ctx();
    unsafe {
        c.wait_idle();
        for r in runs {
            super::super::faultnames::forget(r.buffer);
            c.device.destroy_buffer(r.buffer, None);
            c.device.free_memory(r.memory, None);
        }
    }
}

impl Arena for GpuArena {
    fn read_for_what_if(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        if out.len() as u64 != r.len {
            return Err("arena_read_length");
        }
        self.host.read_for_what_if(r.base, out)
    }

    fn what_if_byte(&self, addr: u64) -> Option<u8> {
        self.space.place_read(&*self.table, GuestRange { base: addr, len: 1 }).ok()?;
        self.host.what_if_byte(addr)
    }

    fn what_if_word(&self, addr: u64) -> Option<u32> {
        self.space.place_read(&*self.table, GuestRange { base: addr, len: 4 }).ok()?;
        self.host.what_if_word(addr)
    }

    fn what_if_next_span(&self, start: u64, end: u64) -> Option<(u64, u64)> {
        self.table.live.next_span(start, end).into_iter()
            .chain(self.space.written.next_span(start, end))
            .min_by_key(|&(lo, _)| lo)
    }

    fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
        Ok(self.bufref(self.space.place_read(&*self.table, r)?, r.len))
    }

    fn buffer_ends_at(&self, range: GuestRange, placed: BufRef) -> bool {
        let Ok(place) = self.space.place_read(&*self.table, range) else { return false };
        let size = match place {
            Place::Run(i, _) => self.runs[i].len,
            Place::Space { .. } => BLOCK_BYTES,
        };
        self.bufref(place, range.len) == placed && placed.offset.checked_add(range.len) == Some(size)
    }

    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        if out.len() as u64 != r.len {
            return Err("arena_read_length");
        }
        self.space.place_read(&*self.table, r)?;
        if self.written.overlaps(r.base, r.base + r.len) {
            return Err(refusal::DESC_GPU_WRITTEN_LOAD);
        }
        self.host.read_bytes(r.base, out);
        Ok(())
    }

    fn read_texture(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        if out.len() as u64 != r.len {
            return Err("arena_read_length");
        }
        let end = r.base.saturating_add(r.len);
        let first = self.nonres.partition_point(|s| s.1 <= r.base);
        let mut at = r.base;
        for &(lo, hi) in self.nonres[first..].iter().take_while(|s| s.0 < end) {
            let (lo, hi) = (lo.max(r.base), hi.min(end));
            if at < lo {
                self.read(GuestRange { base: at, len: lo - at }, &mut out[(at - r.base) as usize..(lo - r.base) as usize])?;
            }
            out[(lo - r.base) as usize..(hi - r.base) as usize].fill(0);
            at = hi;
        }
        if at < end {
            self.read(GuestRange { base: at, len: end - at }, &mut out[(at - r.base) as usize..])?;
        }
        Ok(())
    }

    fn read_stand_in(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        if out.len() as u64 != r.len {
            return Err("arena_read_length");
        }
        self.space.place_read(&*self.table, r)?;
        // Not the `written` check: the CPU view's bytes as they stand (the frame start's, the CP writes walked so far).
        self.host.read_bytes(r.base, out);
        Ok(())
    }

    fn non_resident(&self, r: GuestRange) -> bool {
        non_resident_of(&self.nonres, r)
    }

    fn non_resident_spans(&self, r: GuestRange) -> Vec<(u64, u64)> {
        non_resident_spans_of(&self.nonres, r)
    }

    fn prt_region(&self, r: GuestRange) -> bool {
        super::super::images::sparse::feed::in_prt_aperture(r, &self.sparse_apertures)
    }

    fn unordered_sparse_map(&self, r: GuestRange, depth: bool) -> bool {
        self.sparse_map_evidence.as_ref().is_some_and(|evidence| evidence.may_change(r, depth))
    }

    fn saved_sparse_log(&self) -> Option<&dyn super::super::images::sparse::feed::MapLog> {
        self.sparse_map_evidence.as_ref().map(|_| &self.sparse_hold as &dyn super::super::images::sparse::feed::MapLog)
    }

    fn gpu_written(&self, r: GuestRange) -> bool {
        self.written.overlaps(r.base, r.base.saturating_add(r.len))
    }

    fn gpu_written_pieces(&self, r: GuestRange) -> Vec<(u64, u64)> {
        self.written.pieces(r.base, r.base.saturating_add(r.len))
    }

    fn gpu_written_newer(&self, r: GuestRange, stamp: u64) -> bool {
        self.written.newer_than(r.base, r.base.saturating_add(r.len), stamp)
    }

    fn gpu_written_newer_pieces(&self, r: GuestRange, stamp: u64) -> Option<Vec<(u64, u64)>> {
        self.written.newer_pieces(r.base, r.base.saturating_add(r.len), stamp)
    }

    fn forward_source(&self, addr: u64) -> Option<u64> {
        self.written.forward_source(addr)
    }

    fn forwarded(&self, r: GuestRange) -> bool {
        self.written.forwarded(r.base, r.base.saturating_add(r.len))
    }

    fn set_forward(&self, c: &super::super::copyproof::Copied) {
        self.written.set_forward(c);
    }

    fn device_runs(&self) -> Option<DeviceRuns> {
        Some(GpuArena::device_runs(self))
    }

    fn save_hole(&self, r: GuestRange) -> Option<&str> {
        let synced = self.synced.lock();
        if synced.is_empty() {
            return save_hole_of(&self.save_holes, r);
        }
        self.save_holes.iter().find(|(n, a)| !is_synced(&synced, n, *a) && hole_overlaps(n, *a, r)).map(|(n, _)| n.as_str())
    }

    fn save_hole_at(&self, base: u64) -> Option<&str> {
        let synced = self.synced.lock();
        self.save_holes.iter().find(|(n, a)| !block_kind(n) && *a == base && !is_synced(&synced, n, *a)).map(|(n, _)| n.as_str())
    }

    /// The save's map table of the frame (`FileHost`, `ptrext::SavedMaps`).
    fn pointer_extent(&self, base: u64, write: bool) -> Result<u64, &'static str> {
        super::super::effects::Host::pointer_extent(&*self.host, base, write)
    }

    fn gpu_image_from(&self, base: u64) -> Option<u64> {
        let synced = self.synced.lock();
        let mut from = base;
        // (The bases the device copy holds as the image's own bytes are not where the arena's bytes stop being the memory's.)
        while let Some(b) = first_at_or_above(&self.gpu_hole_bases, from) {
            if !synced.contains(&b) {
                return Some(b);
            }
            from = b.checked_add(1)?;
        }
        None
    }

    fn note_synced(&self, base: u64) {
        self.synced.lock().insert(base);
    }

    fn save_hole_besides(&self, r: GuestRange, kind: &str) -> Option<&str> {
        let synced = self.synced.lock();
        self.save_holes.iter().find(|(n, a)| n != kind && !is_synced(&synced, n, *a) && hole_overlaps(n, *a, r)).map(|(n, _)| n.as_str())
    }

    fn save_hole_matching(&self, r: GuestRange, accept: &dyn Fn(&str, u64) -> bool) -> Option<&str> {
        let synced = self.synced.lock();
        self.save_holes.iter().find(|(n, a)| !is_synced(&synced, n, *a) && hole_overlaps(n, *a, r) && accept(n, *a)).map(|(n, _)| n.as_str())
    }

    fn gpu_written_none_newer(&self, r: GuestRange, stamp: u64) -> bool {
        self.written.none_newer_than(r.base, r.base.saturating_add(r.len), stamp)
    }

    fn gpu_image(&self, base: u64) -> Option<&SavedTexels> {
        if self.carry.written.contains(&base) {
            return None;
        }
        self.gpu_images.get(&base)?.first().map(|(texels, _)| texels)
    }

    fn uint_block_route(&self) -> bool {
        self.uint_block_route
    }

    fn gpu_image_where(&self, base: u64, fits: &dyn Fn(&SavedTexels) -> bool) -> Option<&SavedTexels> {
        if self.carry.written.contains(&base) {
            return None;
        }
        self.gpu_images.get(&base)?.iter().map(|(texels, _)| texels).find(|texels| fits(texels))
    }

    fn gpu_image_stencil_where(&self, base: u64, fits: &dyn Fn(&SavedTexels, Option<SavedStencilLayout>) -> bool) -> Option<&SavedTexels> {
        if self.carry.written.contains(&base) {
            return None;
        }
        self.gpu_images.get(&base)?.iter().find(|(texels, layout)| fits(texels, layout.stencil)).map(|(texels, _)| texels)
    }

    fn gpu_plane_records<'a>(&'a self, base: u64, visit: &mut dyn FnMut(&'a SavedTexels, SavedPlaneLayouts)) {
        if !self.carry.written.contains(&base) {
            for (record, layouts) in self.gpu_images.get(&base).into_iter().flatten() {
                visit(record, *layouts);
            }
        }
    }

    fn gpu_image_dirty(&self, r: GuestRange) -> bool {
        self.carry.dirty(r)
    }

    fn submission(&self, queue: u32, submit: u64) -> Option<u32> {
        self.subs.get(&(queue, submit)).copied()
    }

    fn cpu_word(&self, sub: u32, addr: u64) -> Option<u32> {
        cpu_word_of(&self.cpu_vers, sub, addr)
    }

    fn cpu_page(&self, sub: u32, page: u64) -> Option<(u32, &[u8])> {
        cpu_page_of(&self.cpu_vers, sub, page)
    }

    fn cpu_on_device(&self, page: u64) -> Option<u32> {
        self.cpu_dev.lock().unwrap().get(&page).copied()
    }

    fn set_cpu_on_device(&self, page: u64, ver: u32) {
        self.cpu_dev.lock().unwrap().insert(page, ver);
    }

    fn content_stamp(&self) -> Option<u64> {
        Some(self.vers.stamp())
    }

    fn unchanged_since(&self, ranges: &[(u64, u64)], stamp: u64) -> bool {
        self.vers.unchanged(ranges, stamp)
    }
}

/// One block to send to the device: where it goes (`place`: run and offset) and what the index says of it.
struct SendJob {
    addr: u64,
    hash: u64,
    len: u32,
    place: (usize, u64),
}

/// A write-once view of the staging buffer for the threads that inflate blocks into it (each block has its own bytes).
struct StageBytes(*mut u8);
unsafe impl Send for StageBytes {}
unsafe impl Sync for StageBytes {}

impl StageBytes {
    fn at(&self, off: u64) -> *mut u8 {
        unsafe { self.0.add(off as usize) }
    }
}

/// Sends the blocks to the device in submissions of at most [`CHUNK`] bytes of staging. A block that several addresses list
/// (the same bytes at many places: a frame lists 13050 addresses for 5813 different blocks) is inflated once and sits once in
/// the staging buffer; each address it goes to is a copy region from it. The blocks of a chunk are inflated straight into the
/// staging buffer, by as many threads as the machine has up to 8, and nothing of them is kept. Returns the jobs that did not
/// inflate (their index in `jobs`, the hole's name, why): they are not copied.
fn upload(runs: &[Run], jobs: &[SendJob], save: &super::super::file_host::Save, host: &FileHost) -> Result<Vec<(usize, &'static str, String)>, String> {
    let mut failed: Vec<(usize, &'static str, String)> = Vec::new();
    if jobs.is_empty() {
        return Ok(failed);
    }
    // The distinct blocks (in the order their first address comes) and the jobs each one goes to.
    let mut distinct: Vec<u64> = Vec::new();
    let mut users: Vec<Vec<usize>> = Vec::new();
    {
        let mut at: HashMap<u64, usize> = HashMap::with_capacity(jobs.len());
        for (k, j) in jobs.iter().enumerate() {
            let g = *at.entry(j.hash).or_insert_with(|| {
                distinct.push(j.hash);
                users.push(Vec::new());
                distinct.len() - 1
            });
            users[g].push(k);
        }
    }
    let len_of = |g: usize| jobs[users[g][0]].len as u64;
    let adopt = host.adopt_index();
    let c = ctx();
    let (staging, staging_mem, ptr) = c.host_buffer(CHUNK, vk::BufferUsageFlags::TRANSFER_SRC)?;
    unsafe {
        let pool = c
            .device
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(c.queue_family)
                    // VUID-vkResetCommandBuffer-commandBuffer-00046: a command buffer reset on its own (the loop below resets
                    // it once per staging chunk) must come from a pool created with RESET_COMMAND_BUFFER.
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            ).map_err(vk_lost("vkCreateCommandPool"))
            .map_err(|e| format!("upload command pool: {e}"))?;
        let cmd = c
            .device
            .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).map_err(vk_lost("vkAllocateCommandBuffers"))
            .map_err(|e| format!("upload command buffer: {e}"))?[0];
        let fence = c.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(vk_lost("vkCreateFence")).map_err(|e| format!("upload fence: {e}"))?;
        let result = (|| -> Result<(), String> {
            let mut i = 0usize;
            while i < distinct.len() {
                // The chunk: the distinct blocks from `i` that fit the staging buffer, each at its offset in it.
                let mut offsets: Vec<u64> = Vec::new();
                let mut fill = 0u64;
                let mut j = i;
                while j < distinct.len() {
                    let n = len_of(j);
                    if fill + n > CHUNK {
                        break;
                    }
                    offsets.push(fill);
                    fill += n;
                    j += 1;
                }
                if j == i {
                    let job = &jobs[users[i][0]];
                    return Err(format!("upload: block {:#x} of {} bytes does not fit the {CHUNK}-byte staging buffer", job.addr, job.len));
                }
                let stage = StageBytes(ptr);
                // Each distinct block is inflated once, straight into the staging, and from the same inflate into the host's block memory
                // while the host adopts (`FileHost::set_adopt_inflated`); the upload never reads from the host's copy.
                let lost = save.inflate_each(&distinct[i..j], |k, d| {
                    if d.len() as u64 == len_of(i + k) {
                        std::ptr::copy_nonoverlapping(d.as_ptr(), stage.at(offsets[k]), d.len());
                        if let Some(ix) = &adopt {
                            host.adopt_block(ix, distinct[i + k], d);
                        }
                    }
                });
                let mut lost_at: std::collections::HashSet<usize> = std::collections::HashSet::new();
                for (k, kind, why) in lost {
                    lost_at.insert(k);
                    for &u in &users[i + k] {
                        failed.push((u, kind, why.clone()));
                    }
                }
                // (staging offset, run, run offset, length): one per address the chunk's blocks go to, by run and offset so that
                // blocks that follow each other (in the run and in the staging) are one copy.
                let mut regions: Vec<(u64, usize, u64, u64)> = Vec::new();
                for g in i..j {
                    if lost_at.contains(&(g - i)) {
                        continue;
                    }
                    for &u in &users[g] {
                        let (run, off) = jobs[u].place;
                        regions.push((offsets[g - i], run, off, jobs[u].len as u64));
                    }
                }
                regions.sort_unstable_by_key(|r| (r.1, r.2));
                let mut merged: Vec<(u64, usize, u64, u64)> = Vec::with_capacity(regions.len());
                for r in regions {
                    match merged.last_mut() {
                        Some(m) if m.1 == r.1 && m.2 + m.3 == r.2 && m.0 + m.3 == r.0 => m.3 += r.3,
                        _ => merged.push(r),
                    }
                }
                let regions = merged;
                i = j;
                if regions.is_empty() {
                    continue;
                }
                c.device.reset_fences(&[fence]).map_err(vk_lost("vkResetFences")).map_err(|e| format!("upload fence: {e}"))?;
                c.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(vk_lost("vkResetCommandBuffer")).map_err(|e| format!("upload reset: {e}"))?;
                c.device
                    .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vk_lost("vkBeginCommandBuffer"))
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
                c.device.end_command_buffer(cmd).map_err(vk_lost("vkEndCommandBuffer")).map_err(|e| format!("upload end: {e}"))?;
                c.submit(cmd, &[], &[], fence)?;
                c.device.wait_for_fences(&[fence], true, 60_000_000_000).map_err(vk_lost("vkWaitForFences")).map_err(|e| format!("the arena upload did not finish in 60 s: {e}"))?;
            }
            Ok(())
        })();
        c.device.destroy_fence(fence, None);
        c.device.destroy_command_pool(pool, None);
        c.device.destroy_buffer(staging, None);
        c.device.free_memory(staging_mem, None);
        result.map(|_| failed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const B: u64 = BLOCK_BYTES;

    #[test]
    fn the_sessions_gpu_texels_are_dirty_only_where_something_may_have_written() {
        use super::super::seam::PrevWrites;
        let r = |base, len| GuestRange { base, len };
        let none = RangeSet::default();
        // The first frame, and a frame after nothing skipped or written anything: the texels are the contents.
        let mut c = GpuCarry::default();
        assert!(!c.dirty(r(0x10_0000, 0x1000)));
        c.frame(&PrevWrites::default(), BTreeSet::new(), &none);
        assert!(!c.dirty(r(0x10_0000, 0x1000)) && c.written.is_empty());
        // Memory a skipped command wrote meets one surface and not the next; the surface named by base is dirty.
        let mut ranges = RangeSet::default();
        ranges.add(0x10_0800, 0x10_0900);
        c.frame(&PrevWrites { ranges: Arc::new(ranges), surfaces: Arc::new([0x30_0000u64].into_iter().collect()), ..PrevWrites::default() }, [0x40_0000u64].into_iter().collect(), &none);
        assert!(c.dirty(r(0x10_0000, 0x1000)) && !c.dirty(r(0x20_0000, 0x1000)) && c.dirty(r(0x30_0000, 0x10)));
        assert!(c.written.contains(&0x40_0000));
        // An unknown writer makes every surface dirty, for every later frame; a later frame's quiet does not clear it.
        c.frame(&PrevWrites { unknown_writer: true, ..PrevWrites::default() }, BTreeSet::new(), &none);
        c.frame(&PrevWrites::default(), BTreeSet::new(), &none);
        assert!(c.dirty(r(0x20_0000, 0x1000)));
    }

    #[test]
    fn the_sessions_gpu_texels_are_dirty_where_the_device_or_the_cpu_wrote_memory_or_another_surface_did() {
        use super::super::seam::PrevWrites;
        let r = |base, len| GuestRange { base, len };
        let quiet = PrevWrites::default();
        let mut c = GpuCarry::default();
        // What the first frame's save says the CPU wrote and the device wrote is kept for the second, not held against the first.
        c.memory.add(0x50_0000, 0x50_1000);
        assert!(!c.dirty(r(0x50_0000, 0x1000)), "the first frame is the session's start");
        c.frame(&quiet, BTreeSet::new(), &RangeSet::default());
        assert!(c.dirty(r(0x50_0800, 0x10)) && c.dirty(r(0x4f_0000, 0x2_0000)) && !c.dirty(r(0x60_0000, 0x1000)));
        assert!(c.memory().overlaps(0x50_0000, 0x50_0001) && !c.memory().overlaps(0x60_0000, 0x60_0001));
        // Another surface's write over the same memory.
        let mut wr = RangeSet::default();
        wr.add(0x70_0000, 0x71_0000);
        c.frame(&quiet, BTreeSet::new(), &wr);
        assert!(c.dirty(r(0x70_8000, 0x100)) && !c.dirty(r(0x71_0000, 0x100)));
        // A save with no page list of the CPU's writes: nothing is known to be clean.
        c.cpu_unknown = true;
        assert!(c.dirty(r(0x90_0000, 0x10)) && c.memory().overlaps(0x90_0000, 0x90_0001));
    }

    /// The written set keeps the stamp of the write that last covered each byte: newer writes win, a part left over keeps its own.
    #[test]
    fn written_bytes_keep_the_stamp_of_the_write_that_last_covered_them() {
        let w = Written::default();
        assert!(!w.newer_than(0x10, 0x20, 0), "nothing written");
        assert!(w.newer_than(0x20, 0x20, 5), "an empty range is vacuously covered");
        w.add_stamped(0x1000, 0x3000, 10);
        w.add_stamped(0x2000, 0x2800, 20);
        // 0x1000..0x2000 is 10, 0x2000..0x2800 is 20, 0x2800..0x3000 is 10.
        assert!(w.newer_than(0x1000, 0x3000, 9) && !w.newer_than(0x1000, 0x3000, 10));
        assert!(w.newer_than(0x2000, 0x2800, 19) && !w.newer_than(0x2000, 0x2800, 20));
        assert!(!w.newer_than(0x1f00, 0x2100, 10), "the first part is stamp 10, not above 10");
        assert!(w.newer_than(0x1f00, 0x2100, 9));
        // A gap, or bytes past the end, are not covered.
        assert!(!w.newer_than(0x2f00, 0x3100, 0) && !w.newer_than(0x800, 0x1100, 0));
        w.add_stamped(0x3800, 0x4000, 30);
        assert!(!w.newer_than(0x2800, 0x4000, 0), "a gap between two writes");
        // Unknown extent counts as no stamp at all, and replaces what it covers.
        w.add_unbounded(0x1000, 0x1800);
        assert!(!w.newer_than(0x1000, 0x1800, 0), "a write of unknown extent proves nothing newer");
        // The plain set is the same bytes it always was.
        assert!(w.overlaps(0x1000, 0x1001) && w.pieces(0x1000, 0x4000) == vec![(0x1000, 0x3000), (0x3800, 0x4000)]);
        // A cleared range is no longer covered, its neighbours are.
        w.clear(0x2400, 0x2600);
        assert!(!w.newer_than(0x2000, 0x2800, 0) && w.newer_than(0x2000, 0x2400, 0) && w.newer_than(0x2600, 0x2800, 19));
    }

    #[test]
    fn the_write_clock_only_grows() {
        let (a, b) = (write_stamp(), write_stamp());
        assert!(a >= 1 && b > a);
    }

    #[test]
    fn a_proven_copy_makes_its_destination_the_words_of_its_source_until_either_changes() {
        use super::super::super::copyproof::Copied;
        let versions = Arc::new(PageVersions::default());
        let w = Written::tracked(versions.clone());
        // 72 elements of 4 bytes copied to 0x10000 from 0x20000 by `e mod 8`.
        let c = Copied::plain(0x10000, 0x20000, 288, Some(8));
        w.add(0x10000, 0x10400);
        assert!(!w.forwarded(0x10000, 0x10020));
        assert_eq!(w.forward_source(0x10000), None);
        w.set_forward(&c);
        assert_eq!(w.forward_source(0x10000 + 4 * 9), Some(0x20000 + 4));
        assert_eq!(w.forward_source(0x10000 + 288), None);
        // Every written part of the range is a copy: the range is forwarded; one that reaches written bytes no copy covers is not.
        assert!(w.forwarded(0x10000, 0x10000 + 288));
        assert!(!w.forwarded(0x10000, 0x10400));
        // A change to the source voids the copy.
        versions.changed(0x20000, 0x20004);
        assert_eq!(w.forward_source(0x10000), None);
        assert!(!w.forwarded(0x10000, 0x10020));
        // A later shader write over the destination drops it.
        w.set_forward(&c);
        assert!(w.forwarded(0x10000, 0x10020));
        w.add(0x10040, 0x10044);
        assert_eq!(w.forward_source(0x10000), None);
    }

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

    fn live_of(runs: &Arc<RunTable>, blocks: &[(u64, u64)]) -> LiveTable {
        let mut live = RangeSet::default();
        for &(a, l) in blocks {
            live.add(a, a + l);
        }
        LiveTable::new(runs.clone(), live)
    }

    #[test]
    fn live_set_refuses_unlisted_blocks() {
        // Three adjacent blocks are one run of the session; the frame lists only the first and the third.
        let runs = Arc::new(RunTable::new(vec![(0x10_0000, 3 * B)]));
        let t = live_of(&runs, &[(0x10_0000, B), (0x12_0000, B)]);
        assert_eq!(t.find(gr(0x10_0000, 16)), Ok((0, 0)));
        assert_eq!(t.find(gr(0x12_0010, 16)), Ok((0, 2 * B + 0x10)));
        assert_eq!(t.find(gr(0x11_0000, 16)), Err(hole::ARENA_GAP), "a block only another frame lists");
        assert_eq!(t.find(gr(0x10_fff8, 16)), Err(hole::ARENA_GAP), "a range into an unlisted block");
        assert!(t.contains(0x10_0000, B) && !t.contains(0x10_0000, 2 * B));
        // Listed neighbours give one range.
        let both = live_of(&runs, &[(0x10_0000, B), (0x11_0000, B)]);
        assert_eq!(both.find(gr(0x10_fff8, 16)), Ok((0, B - 8)));
        // Frame space follows the live blocks: an unlisted block of a run takes CP writes like a block outside every run.
        let fs = FrameSpace::default();
        assert_eq!(fs.place_write(&t, gr(0x11_0010, 8)), Ok(Place::Space { block: 0x11_0000, offset: 0x10, new: true }));
        assert_eq!(fs.place_write(&t, gr(0x10_0010, 8)), Ok(Place::Run(0, 0x10)), "a listed block keeps its run");
        assert_eq!(fs.place_read(&t, gr(0x11_0010, 8)), Err(hole::ARENA_GAP), "nothing written there yet");
        // With every block live it answers as the plain run table (a one-frame run).
        let one = live_of(&runs, &[(0x10_0000, 3 * B)]);
        for r in [gr(0x10_0000, 4), gr(0x12_fffc, 4), gr(0x12_fffc, 8), gr(0x13_0000, 4), gr(0x0f_0000, 4), gr(0x10_fff8, 16)] {
            assert_eq!(Layout::find(&one, r), runs.find(r), "{r:?}");
        }
    }

    #[test]
    fn upload_plan_sends_new_changed_and_dirty_only() {
        let uploaded: HashMap<u64, u64> = [(0x10_0000, 1), (0x11_0000, 2), (0x12_0000, 3)].into_iter().collect();
        // List: the first the same, the second another hash, the third the same but written by device work, a new fourth.
        let list: HashMap<u64, u64> = [(0x10_0000, 1), (0x11_0000, 22), (0x12_0000, 3), (0x13_0000, 4)].into_iter().collect();
        let mut dirty = RangeSet::default();
        dirty.add(0x12_0100, 0x12_0200);
        // A write in a block the frame does not list sends nothing for it.
        dirty.add(0x40_0000, 0x40_0010);
        assert_eq!(upload_plan(&uploaded, &list, &dirty), vec![0x11_0000, 0x12_0000, 0x13_0000]);
        assert!(upload_plan(&uploaded, &list, &RangeSet::default()).contains(&0x11_0000));
        assert_eq!(upload_plan(&uploaded, &list, &RangeSet::default()), vec![0x11_0000, 0x13_0000], "nothing dirty: the same block stays");
        assert_eq!(upload_plan(&HashMap::new(), &list, &RangeSet::default()).len(), 4, "the first frame sends all");
    }

    #[test]
    fn changed_blocks_are_new_other_or_dropped() {
        let prev: HashMap<u64, u64> = [(1 * B, 10), (2 * B, 20), (3 * B, 30)].into_iter().collect();
        let list: HashMap<u64, u64> = [(1 * B, 10), (2 * B, 21), (4 * B, 40)].into_iter().collect();
        assert_eq!(changed_blocks(&prev, &list).into_iter().collect::<Vec<_>>(), vec![2 * B, 3 * B, 4 * B]);
        assert!(changed_blocks(&list, &list).is_empty());
    }

    #[test]
    fn the_gpu_image_bases_are_sorted_and_found_from_a_base() {
        let holes: Vec<(String, u64)> = vec![
            ("gpu_image_contents".into(), 0x3000),
            ("cpu_write_during_frame".into(), 0x1000),
            ("target_contents".into(), 0x2000),
            ("gpu_image_contents".into(), 0x3000),
            ("target_htile".into(), 0x5000),
        ];
        let b = gpu_hole_bases_of(&holes);
        assert_eq!(b, vec![0x2000, 0x3000, 0x5000]);
        assert_eq!(first_at_or_above(&b, 0), Some(0x2000));
        assert_eq!(first_at_or_above(&b, 0x2000), Some(0x2000));
        assert_eq!(first_at_or_above(&b, 0x2001), Some(0x3000));
        assert_eq!(first_at_or_above(&b, 0x5001), None);
        assert_eq!(first_at_or_above(&[], 7), None);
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

    #[test]
    fn a_hole_besides_a_kind_ignores_that_kind_only() {
        let holes = vec![("cpu_rewrote_between_reads".to_string(), 0x144a906000), ("read_after_cpu_wait".to_string(), 0x144a906000), ("block_not_snapshotted".to_string(), 0x144a900000)];
        let r = |base, len| GuestRange { base, len };
        assert_eq!(save_hole_of(&holes, r(0x144a906010, 4)), Some("cpu_rewrote_between_reads"));
        assert_eq!(save_hole_besides_of(&holes, r(0x144a906010, 4), "cpu_rewrote_between_reads"), Some("read_after_cpu_wait"));
        assert_eq!(save_hole_besides_of(&holes[..1], r(0x144a906010, 4), "cpu_rewrote_between_reads"), None);
        assert_eq!(save_hole_besides_of(&holes[..1], r(0x144a907010, 4), "x"), None, "outside the page");
        // The block kind covers the page's block: it is a hole besides.
        assert_eq!(save_hole_besides_of(&holes[..1].iter().cloned().chain(holes[2..].iter().cloned()).collect::<Vec<_>>(), r(0x144a906010, 4), "cpu_rewrote_between_reads"), Some("block_not_snapshotted"));
    }

    #[test]
    fn a_word_is_the_version_the_submission_sees() {
        let ver = |page, first_sub, last_sub, w: u32| {
            let mut bytes = vec![0u8; 4096];
            bytes[0x10..0x14].copy_from_slice(&w.to_le_bytes());
            CpuVer { page, first_sub, last_sub, bytes }
        };
        let vers = vec![ver(0x1000, 0, 0, 0xA), ver(0x1000, 1, u32::MAX, 0xB), ver(0x5000, 3, 4, 0xC)];
        assert_eq!(cpu_word_of(&vers, 0, 0x1010), Some(0xA));
        assert_eq!(cpu_word_of(&vers, 1, 0x1010), Some(0xB));
        assert_eq!(cpu_word_of(&vers, 99, 0x1010), Some(0xB));
        assert_eq!(cpu_word_of(&vers, 3, 0x5010), Some(0xC));
        assert_eq!(cpu_word_of(&vers, 2, 0x5010), None, "before the page's first record");
        assert_eq!(cpu_word_of(&vers, 5, 0x5010), None, "past the page's last record");
        assert_eq!(cpu_word_of(&vers, 3, 0x3010), None, "no record of the page");
        assert_eq!(cpu_word_of(&vers, 0, 0x1012), None, "not 4-aligned");
        assert_eq!(cpu_word_of(&vers, 0, 0x1ffc), Some(0), "the page's last word");
        assert_eq!(cpu_word_of(&[], 0, 0x1000), None);
    }

    #[test]
    fn submissions_are_numbered_by_the_start_records_in_file_order() {
        use super::super::super::trace::{KIND_INDIRECT_BUFFER, KIND_SUBMISSION_BUFFER, KIND_SUBMISSION_START, Record};
        let rec = |queue, kind, base, n: usize| Record { queue, kind, base, words: vec![0; n] };
        // Interleaved queues, each with its own count (1-based) in the records' base, as the save's walk writes them.
        let m = submission_map(&[
            rec(u32::MAX, KIND_SUBMISSION_START, 1, 0),
            rec(u32::MAX, KIND_SUBMISSION_BUFFER, 0x1000, 16),
            rec(0x50, KIND_SUBMISSION_START, 1, 0),
            rec(0x50, KIND_SUBMISSION_BUFFER, 0x2000, 4),
            rec(u32::MAX, KIND_SUBMISSION_START, 2, 0),
            rec(u32::MAX, KIND_INDIRECT_BUFFER, 0x500, 8),
            rec(0x50, KIND_SUBMISSION_START, 2, 0),
            rec(u32::MAX, KIND_SUBMISSION_START, 3, 0),
        ]);
        assert_eq!(m.len(), 5);
        assert_eq!([m[&(u32::MAX, 1)], m[&(0x50, 1)], m[&(u32::MAX, 2)], m[&(0x50, 2)], m[&(u32::MAX, 3)]], [0, 1, 2, 3, 4]);
        assert_eq!(m.get(&(0x50, 3)), None);
        assert!(submission_map(&[]).is_empty());
    }

    #[test]
    fn page_kinds_cover_their_page() {
        let holes = vec![
            ("cpu_rewrote_between_reads".to_string(), 0x144a906000),
            ("cpu_start_not_saved".to_string(), 0x1000_2000),
            ("gpu_home_not_written_back".to_string(), 0x11dc_2000_00),
        ];
        let r = |base, len| GuestRange { base, len };
        // Every byte of the 4 KiB page is named, not only its first.
        assert_eq!(save_hole_of(&holes, r(0x144a906000, 4)), Some("cpu_rewrote_between_reads"));
        assert_eq!(save_hole_of(&holes, r(0x144a906fd0, 4)), Some("cpu_rewrote_between_reads"));
        assert_eq!(save_hole_of(&holes, r(0x144a906fff - 3, 4)), Some("cpu_rewrote_between_reads"));
        // A range that reaches into the page from below is named; the neighbours are not.
        assert_eq!(save_hole_of(&holes, r(0x144a906000 - 4, 8)), Some("cpu_rewrote_between_reads"));
        assert_eq!(save_hole_of(&holes, r(0x144a906000 - 4, 4)), None);
        assert_eq!(save_hole_of(&holes, r(0x144a907000, 4)), None);
        assert_eq!(save_hole_of(&holes, r(0x1000_2ff0, 8)), Some("cpu_start_not_saved"));
        // The block of a home not written back is covered whole.
        assert_eq!(save_hole_of(&holes, r(0x11dc_2000_00 + 0xf000, 4)), Some("gpu_home_not_written_back"));
    }

    /// The two names a carry between saved frames gives a page are page kinds (the 4 KiB page is named whole, a neighbour is not); every
    /// name the saved arena knew before answers as it did (page kinds, block kinds, kinds that name a base, a name no table lists).
    #[test]
    fn the_carry_page_kinds_cover_their_page_and_the_old_names_answer_as_before() {
        let r = |base, len| GuestRange { base, len };
        for name in [CARRY_PAGE_GPU_WRITTEN, CARRY_PAGE_CHANGED_UNLISTED] {
            assert!(page_kind(name) && !block_kind(name), "{name}");
            let holes = vec![(name.to_string(), 0x5000_3000)];
            assert_eq!(save_hole_of(&holes, r(0x5000_3000, 4)), Some(name));
            assert_eq!(save_hole_of(&holes, r(0x5000_3ffc, 4)), Some(name), "the last word of the page");
            assert_eq!(save_hole_of(&holes, r(0x5000_2ff0, 0x20)), Some(name), "a range that reaches into the page from below");
            assert_eq!(save_hole_of(&holes, r(0x5000_2ffc, 4)), None);
            assert_eq!(save_hole_of(&holes, r(0x5000_4000, 4)), None);
            assert_eq!(save_hole_besides_of(&holes, r(0x5000_3000, 4), name), None);
            assert_eq!(save_hole_besides_of(&holes, r(0x5000_3000, 4), "target_dcc"), Some(name));
        }
        for old in ["cpu_start_not_saved", "cpu_version_not_kept", "cpu_rewrote_between_reads", "read_after_cpu_wait", "cpu_write_after_frame", "cpu_write_unseen"] {
            assert!(page_kind(old) && !block_kind(old), "{old}");
        }
        for old in ["cpu_write_during_frame", "block_not_snapshotted", "gpu_write_not_undone", "gpu_home_not_written_back"] {
            assert!(!page_kind(old) && block_kind(old), "{old}");
        }
        for old in ["cpu_take_failed", "gpu_image_contents", "target_contents", "target_dcc", "an_unlisted_kind", "carry_page", ""] {
            assert!(!page_kind(old) && !block_kind(old), "{old}");
        }
    }
}
