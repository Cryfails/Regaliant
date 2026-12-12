//! Piece rhost: the game's side of the Host seam for the live replay.
//!
//! A no-game run has no game, so the engine's one question to "the game" (the `Host` trait) is answered here, from a save. `ReplayHost`
//! is `LiveHost` for every memory call (guest memory is mapped in place at its own addresses, so the live engine reads and writes it as
//! in a boot) and answers the flip, the display, the busy test, the end-of-pipe interrupt and the flip count from the save, as the
//! saved-frame host does (`file_host::flip_info`, the one function both call).
//!
//! The frame-start facts the save names and the game cannot (the save holes with their kinds, the GPU-image bases, the non-resident
//! spans) enter the engine only through the five `Host` fact methods whose `LiveHost` answer is the game's (None, false). They can only
//! add named refusals: no value, no texel and no old-core byte enters through them. The same tables the saved arena answers from
//! (`issue::arena`: `save_hole_of`, `save_hole_besides_of`, `gpu_hole_bases_of`, `first_at_or_above`, `non_resident_of`) answer them here.

// (Nothing in the game's path uses this file: the player piece does.)
#![allow(dead_code)]

use crate::gpu::native_frame::compute::GuestRange;
use crate::gpu::native_frame::effects::{FlipInfo, Host, LiveHost, Words};
use crate::gpu::native_frame::file_host::{Meta, Save, flip_info};
use crate::gpu::native_frame::issue::arena::{RangeSet, block_kind, first_at_or_above, gpu_hole_bases_of, non_resident_of, non_resident_spans_of, save_hole_besides_of, save_hole_of};
use parking_lot::{Mutex, RwLock};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

/// The page the engine's writes are told in and the carry names (the save's `cpuw` page).
const PAGE: u64 = 4096;

/// A hole name as a `&'static str`: each distinct name is kept once for the life of the process (the names are the save's hole kinds and the
/// carry's, a handful, never one per hole).
fn intern(name: &str) -> &'static str {
    static NAMES: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());
    let mut names = NAMES.lock();
    if let Some(n) = names.get(name).copied() {
        return n;
    }
    let n: &'static str = Box::leak(name.to_string().into_boxed_str());
    names.insert(n);
    n
}

/// The frame-start facts of one saved frame: what `GpuArena` holds after it loads the frame (`save.meta.holes[frame]`, which the
/// save's parser already completes with the NFSAVE2 rule that names a record's base `gpu_image_contents`; `gpu_hole_bases_of`; the
/// frame's non-resident spans sorted), without the arena's `synced` set (a live arena never copies an image into its memory).
pub(crate) struct SaveFacts {
    holes: Vec<(String, u64)>,
    /// The sorted, distinct bases of the holes that name GPU-image memory.
    gpu_bases: Vec<u64>,
    /// The surface-kind holes (not a 64 KiB block kind) as (base, index into `holes`), stable-sorted by base: the first in the save's
    /// order at a base is the first of its run.
    surfaces: Vec<(u64, usize)>,
    /// The non-resident spans, sorted by start.
    nonres: Vec<(u64, u64)>,
}

impl SaveFacts {
    pub fn new(holes: Vec<(String, u64)>, mut nonres: Vec<(u64, u64)>) -> SaveFacts {
        nonres.sort_unstable();
        let gpu_bases = gpu_hole_bases_of(&holes);
        let mut surfaces: Vec<(u64, usize)> = holes.iter().enumerate().filter(|(_, (n, _))| !block_kind(n)).map(|(i, (_, a))| (*a, i)).collect();
        surfaces.sort_by_key(|s| s.0);
        SaveFacts { holes, gpu_bases, surfaces, nonres }
    }

    /// Frame `frame` of the save's meta.
    pub fn of_meta(meta: &Meta, frame: usize) -> Result<SaveFacts, String> {
        let holes = meta.holes.get(frame).ok_or_else(|| format!("save has no frame {frame} (frames={})", meta.frames))?;
        Ok(SaveFacts::new(holes.clone(), meta.nonres.get(frame).cloned().unwrap_or_default()))
    }

    // (The names come back as `&'static str` (`intern`): the host swaps its facts between frames under a lock, so an answer cannot borrow from them.)
    pub fn save_hole(&self, r: GuestRange) -> Option<&'static str> {
        save_hole_of(&self.holes, r).map(intern)
    }

    pub fn save_hole_at(&self, base: u64) -> Option<&'static str> {
        let first = self.surfaces.partition_point(|s| s.0 < base);
        self.surfaces.get(first).filter(|s| s.0 == base).map(|s| intern(self.holes[s.1].0.as_str()))
    }

    pub fn save_hole_besides(&self, r: GuestRange, kind: &str) -> Option<&'static str> {
        save_hole_besides_of(&self.holes, r, kind).map(intern)
    }

    pub fn gpu_image_from(&self, base: u64) -> Option<u64> {
        first_at_or_above(&self.gpu_bases, base)
    }

    pub fn non_resident(&self, r: GuestRange) -> bool {
        non_resident_of(&self.nonres, r)
    }

    /// The save's non-resident spans inside `r`, cut to it (`non_resident_spans_of`).
    pub fn non_resident_spans(&self, r: GuestRange) -> Vec<(u64, u64)> {
        non_resident_spans_of(&self.nonres, r)
    }
}

/// The frame the host answers for and its facts: swapped as one by `ReplayHost::set_frame`.
struct Current {
    frame: usize,
    facts: SaveFacts,
}

/// What the engine told the host its work wrote (`Host::device_wrote`), kept while recording is on.
#[derive(Default)]
struct Noted {
    /// `[start, end)` ranges in the order told; a range that starts where the last one ended extends it.
    ranges: Vec<(u64, u64)>,
    /// A write of unknown extent was raised.
    unknown: bool,
}

/// The game's side for a no-game run of a saved frame, or of frames one after another (`set_frame`).
pub(crate) struct ReplayHost {
    /// The memory, the clock, the pause and the wait budget: the process's own (a stand-in in the tests).
    inner: Arc<dyn Host>,
    save: Arc<Save>,
    /// The frame and its facts: one read take per Host call that answers from them.
    cur: RwLock<Current>,
    flips: AtomicU64,
    eops: AtomicU64,
    /// Whether `device_wrote` and `device_wrote_unknown` keep what they are told (on for the frames a later frame follows).
    recording: AtomicBool,
    noted: Mutex<Noted>,
    /// The calls kept while recording was on (the carry's line prints them).
    wrote_calls: AtomicU64,
    /// The frame's saved map table, read once per frame (`Host::pointer_extent`).
    maps: super::super::ptrext::SavedMaps,
}

impl ReplayHost {
    /// The host for frame `frame` of the save, over the process's memory (`LiveHost`).
    pub fn new(save: Arc<Save>, frame: usize) -> Result<ReplayHost, String> {
        Self::over(Arc::new(LiveHost::new()), save, frame)
    }

    /// The same over another memory host.
    pub fn over(inner: Arc<dyn Host>, save: Arc<Save>, frame: usize) -> Result<ReplayHost, String> {
        if frame >= save.meta.frames || frame >= save.meta.flip.len() || frame >= save.meta.display.len() {
            return Err(format!("save has no frame {frame} (frames={})", save.meta.frames));
        }
        let facts = SaveFacts::of_meta(&save.meta, frame)?;
        Ok(ReplayHost {
            inner,
            save,
            cur: RwLock::new(Current { frame, facts }),
            flips: AtomicU64::new(0),
            eops: AtomicU64::new(0),
            recording: AtomicBool::new(false),
            noted: Mutex::new(Noted::default()),
            wrote_calls: AtomicU64::new(0),
            maps: Default::default(),
        })
    }

    /// Makes frame `frame` of the save the frame the host answers for: its holes (the save's, then `extra_holes`: the carry's page holes,
    /// each `(name, page base)`), its GPU-image bases, its non-resident spans and its display, swapped as one (a Host call sees the old
    /// frame's facts or the new one's whole). Called between frames, with the queues idle; the flip and interrupt counts go on.
    pub fn set_frame(&self, frame: usize, extra_holes: Vec<(String, u64)>) -> Result<(), String> {
        if frame >= self.save.meta.frames || frame >= self.save.meta.flip.len() || frame >= self.save.meta.display.len() {
            return Err(format!("save has no frame {frame} (frames={})", self.save.meta.frames));
        }
        let mut holes = self.save.meta.holes.get(frame).cloned().ok_or_else(|| format!("save has no frame {frame} (frames={})", self.save.meta.frames))?;
        holes.extend(extra_holes);
        let facts = SaveFacts::new(holes, self.save.meta.nonres.get(frame).cloned().unwrap_or_default());
        *self.cur.write() = Current { frame, facts };
        Ok(())
    }

    /// The frame the host answers for.
    pub fn frame(&self) -> usize {
        self.cur.read().frame
    }

    /// Keeps (true) or drops (false) what the engine tells the host its work wrote. On for the frames a later frame follows, off for the
    /// judged frame (a relaxed load and nothing else per told range).
    pub fn set_recording(&self, on: bool) {
        self.recording.store(on, Ordering::Release);
    }

    /// Takes what was kept since the last take: the 4 KiB pages every told range meets (merged, `[start, end)` page bounds), and whether
    /// a write of unknown extent was raised.
    pub fn take_written(&self) -> (RangeSet, bool) {
        let n = std::mem::take(&mut *self.noted.lock());
        let mut pages = RangeSet::default();
        for (s, e) in n.ranges {
            pages.add(s & !(PAGE - 1), e.saturating_add(PAGE - 1) & !(PAGE - 1));
        }
        (pages, n.unknown)
    }

    /// How many told ranges and unknown writes were kept so far (they count while recording is on).
    pub fn wrote_calls(&self) -> u64 {
        self.wrote_calls.load(Ordering::Relaxed)
    }

    /// How this frame's saved bytes are mapped (piece lrrmap, `maps::plan`): by the save's own table when it has one, else all writable.
    pub fn map_plan(&self) -> Result<super::maps::FramePlan, String> {
        super::maps::plan(&self.save, self.frame())
    }

    /// Flips accepted so far.
    pub fn flips(&self) -> u64 {
        self.flips.load(Ordering::Relaxed)
    }

    /// End-of-pipe interrupts raised so far.
    pub fn eops(&self) -> u64 {
        self.eops.load(Ordering::Relaxed)
    }
}

impl Host for ReplayHost {
    fn valid(&self, a: u64, len: u64) -> bool {
        self.inner.valid(a, len)
    }
    fn view(&self, a: u64, dwords: u64) -> Option<Words> {
        self.inner.view(a, dwords)
    }
    fn mapped(&self, a: u64, len: u64) -> bool {
        self.inner.mapped(a, len)
    }
    /// The save's map table of the frame the host answers for (`ptrext::SavedMaps`), not the process's own.
    fn pointer_extent(&self, base: u64, write: bool) -> Result<u64, &'static str> {
        self.maps.extent(&self.save, self.frame(), base, write)
    }
    fn check_read(&self, a: u64, len: u64, hole: &'static str) -> bool {
        self.inner.check_read(a, len, hole)
    }
    fn rd32(&self, a: u64) -> u32 {
        self.inner.rd32(a)
    }
    fn rd64(&self, a: u64) -> u64 {
        self.inner.rd64(a)
    }
    fn wr32(&self, a: u64, v: u32) {
        self.inner.wr32(a, v)
    }
    fn wr64(&self, a: u64, v: u64) {
        self.inner.wr64(a, v)
    }
    fn fill32(&self, a: u64, v: u32, dwords: u64) {
        self.inner.fill32(a, v, dwords)
    }
    fn copy(&self, dst: u64, src: u64, bytes: u64) {
        self.inner.copy(dst, src, bytes)
    }
    fn frame_start_stale(&self, a: u64, len: u64) -> bool {
        self.inner.frame_start_stale(a, len)
    }
    fn clock(&self) -> u64 {
        self.inner.clock()
    }
    fn shutting_down(&self) -> bool {
        self.inner.shutting_down()
    }
    /// Counted; no title waits for it (the save has no event queue to wake).
    fn eop(&self, _ctx: u32) {
        self.eops.fetch_add(1, Ordering::Relaxed);
    }
    /// Accepted and answered with the display the save names for this frame (`file_host::flip_info`).
    fn flip(&self, _handle: i32, _index: i32, _arg: i64) -> Result<FlipInfo, i32> {
        self.flips.fetch_add(1, Ordering::Relaxed);
        flip_info(&self.save.meta, self.cur.read().frame)
    }
    /// The display the save names for this frame, whatever the buffer index: what a live engine copies at the flip. None: the save names
    /// none (a flip then fails with `ERR_NO_DISPLAY`).
    fn display(&self, _index: i32) -> Option<FlipInfo> {
        flip_info(&self.save.meta, self.cur.read().frame).ok()
    }
    fn display_busy(&self, _handle: i32, _index: i32) -> bool {
        false
    }
    fn note_flip(&self) -> u64 {
        self.flips.load(Ordering::Relaxed)
    }
    fn pause(&self, spins: u32) {
        self.inner.pause(spins)
    }
    fn wait_budget(&self) -> Duration {
        self.inner.wait_budget()
    }
    fn wait_packet(&self, at: u64, label: u64, reference: u64, met: bool) {
        self.inner.wait_packet(at, label, reference, met)
    }
    fn save_hole(&self, r: GuestRange) -> Option<&str> {
        self.cur.read().facts.save_hole(r)
    }
    fn save_hole_at(&self, base: u64) -> Option<&str> {
        self.cur.read().facts.save_hole_at(base)
    }
    fn save_hole_besides(&self, r: GuestRange, kind: &str) -> Option<&str> {
        self.cur.read().facts.save_hole_besides(r, kind)
    }
    fn gpu_image_from(&self, base: u64) -> Option<u64> {
        self.cur.read().facts.gpu_image_from(base)
    }
    fn non_resident(&self, r: GuestRange) -> bool {
        self.cur.read().facts.non_resident(r)
    }
    /// Kept while recording is on (a frame a later frame follows): one relaxed load otherwise.
    fn device_wrote(&self, start: u64, end: u64) {
        if start >= end || !self.recording.load(Ordering::Relaxed) {
            return;
        }
        self.wrote_calls.fetch_add(1, Ordering::Relaxed);
        let mut n = self.noted.lock();
        match n.ranges.last_mut() {
            Some(last) if last.1 == start => last.1 = end,
            _ => n.ranges.push((start, end)),
        }
    }
    fn device_wrote_unknown(&self) {
        if !self.recording.load(Ordering::Relaxed) {
            return;
        }
        self.wrote_calls.fetch_add(1, Ordering::Relaxed);
        self.noted.lock().unknown = true;
    }
    fn device_writes_wanted(&self) -> bool {
        self.recording.load(Ordering::Relaxed)
    }
    fn non_resident_spans(&self, r: GuestRange) -> Vec<(u64, u64)> {
        self.cur.read().facts.non_resident_spans(r)
    }
    // A no-game run's residency is the save's frame-start state: the log of its own mapping at load is no game call and moves nothing; the
    // save's `mapchg` ranges (the title's changes between the hold and the frame's end) are only counted against the sparse images they meet.
    fn sparse_follows_map_log(&self) -> bool {
        false
    }
    fn replay_map_changes(&self) -> &[(u64, u64, u64)] {
        self.save.meta.mapchg.get(self.frame()).map_or(&[], |v| v.as_slice())
    }
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

/// A one-frame save on disk for the tests of the hosts built over a save (`live::tests` builds its facts through it too).
#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use crate::gpu::native_frame::file_host::testsave::{Deflate, TestFrame, display, temp_dir, write};

    /// Every form of save hole the engine's tables know: the four 64 KiB block kinds, the six 4 KiB page kinds, the six GPU-image kinds
    /// (one base named twice), a kind that prints a take index, and a name no table lists.
    pub const HOLE_LINES: &str = "hole.0.0=cpu_write_during_frame 20000123
hole.0.1=block_not_snapshotted 11dc100000
hole.0.2=gpu_write_not_undone 30000000
hole.0.3=gpu_home_not_written_back 40000000
hole.0.4=cpu_start_not_saved 50000010
hole.0.5=cpu_version_not_kept 51000000
hole.0.6=cpu_rewrote_between_reads 144a906000
hole.0.7=read_after_cpu_wait 144a906000
hole.0.8=cpu_write_after_frame 52000000
hole.0.9=cpu_write_unseen 53000000
hole.0.10=gpu_image_contents 10c1250000
hole.0.11=target_contents 60000000
hole.0.12=target_depth 61000000
hole.0.13=target_stencil 62000000
hole.0.14=target_htile 63000000
hole.0.15=target_dcc 64000000
hole.0.16=cpu_take_failed 5
hole.0.17=target_dcc 60000000
hole.0.18=an_unlisted_kind 70000000
";

    /// Frame 0 of a one-frame save whose meta ends with `extra` (hole and nonres lines); `display` false takes the display line out. Its folder
    /// comes back with it: remove it once every clone of the save is dropped.
    pub fn save_with(tag: &str, extra: &str, with_display: bool) -> (Arc<Save>, std::path::PathBuf) {
        let dir = temp_dir(tag);
        write(&dir, "title", &[TestFrame { flip: 7, display: display(), trace: Vec::new(), blocks: Vec::new() }], Deflate::Zlib);
        let meta = dir.join("meta.txt");
        let mut text = std::fs::read_to_string(&meta).unwrap();
        if !with_display {
            text = text.lines().filter(|l| !l.starts_with("frame.0.display=")).map(|l| format!("{l}\n")).collect();
        }
        text.push_str(extra);
        std::fs::write(&meta, text).unwrap();
        (Arc::new(Save::open(&dir).expect("the test save opens")), dir)
    }
}

#[cfg(test)]
mod tests {
    use super::testing::*;
    use super::*;
    use crate::gpu::native_frame::effects::SparseHost;
    use crate::gpu::native_frame::file_host::ERR_NO_DISPLAY;

    fn r(base: u64, len: u64) -> GuestRange {
        GuestRange { base, len }
    }

    fn table() -> Vec<(String, u64)> {
        Meta::parse(&format!("format=NFSAVE3\nscreen=t\nexe=x\nframes=1\nframe.0.flip=1\n{HOLE_LINES}")).unwrap().holes[0].clone()
    }

    /// The addresses worth asking about: each hole's base, one below, one above, the edges of its block and page, and a far one.
    fn probes(holes: &[(String, u64)]) -> Vec<u64> {
        let mut v = vec![0, 1, 0x1000, u64::MAX - 8];
        for (_, a) in holes {
            for d in [0u64, 1, 4, 0xFFF, 0x1000, 0xFFFF, 0x1_0000] {
                v.push(a.saturating_add(d));
                v.push(a.saturating_sub(d));
            }
            v.push(a & !0xFFF);
            v.push(a & !0xFFFF);
            v.push((a & !0xFFFF) + 0x1_0000);
        }
        v.sort_unstable();
        v.dedup();
        v
    }

    /// `SaveFacts` answers every one of the five facts as the saved arena's own tables do (`issue::arena`), for every form of hole.
    #[test]
    fn the_save_facts_are_the_saved_arenas_tables_for_every_hole_form() {
        let holes = table();
        assert_eq!(holes.len(), 19, "the test table is the one the lines above name");
        let facts = SaveFacts::new(holes.clone(), vec![(0x9000, 0xA000), (0x1000, 0x2000)]);
        let bases = gpu_hole_bases_of(&holes);
        for a in probes(&holes) {
            for len in [1u64, 4, 0x1000, 0x1_0000, 0x10_0000] {
                let range = r(a, len);
                assert_eq!(facts.save_hole(range), save_hole_of(&holes, range), "save_hole {a:#x}+{len:#x}");
                for kind in ["cpu_rewrote_between_reads", "target_dcc", "block_not_snapshotted", "no_such_kind"] {
                    assert_eq!(facts.save_hole_besides(range, kind), save_hole_besides_of(&holes, range, kind), "besides {kind} {a:#x}+{len:#x}");
                }
            }
            // `GpuArena::save_hole_at` without its synced set: the first hole in the save's order named exactly at the base, no block kind.
            let at = holes.iter().find(|(n, b)| !block_kind(n) && *b == a).map(|(n, _)| n.as_str());
            assert_eq!(facts.save_hole_at(a), at, "save_hole_at {a:#x}");
            // The least GPU-image base at or above.
            let from = holes.iter().filter(|(n, b)| crate::gpu::native_frame::images::is_gpu_kind(n) && *b >= a).map(|(_, b)| *b).min();
            assert_eq!(facts.gpu_image_from(a), from, "gpu_image_from {a:#x}");
            assert_eq!(facts.gpu_image_from(a), first_at_or_above(&bases, a));
        }
        // By hand, per form.
        assert_eq!(facts.save_hole(r(0x2000_0000, 4)), Some("cpu_write_during_frame"), "a block kind covers the 64 KiB block of its address");
        assert_eq!(facts.save_hole(r(0x2001_0000, 4)), None);
        assert_eq!(facts.save_hole(r(0x144a_907010, 4)), None, "a page kind covers the 4 KiB page of its address");
        assert_eq!(facts.save_hole(r(0x144a_906010, 4)), Some("cpu_rewrote_between_reads"));
        assert_eq!(facts.save_hole(r(0x10c1_2500_00, 4)), Some("gpu_image_contents"), "a surface kind is found by its base inside the range");
        assert_eq!(facts.save_hole(r(0x10c1_2500_01, 4)), None, "the save prints no length: a range past the base is not named");
        assert_eq!(facts.save_hole_besides(r(0x144a_906010, 4), "cpu_rewrote_between_reads"), Some("read_after_cpu_wait"));
        // At a base two kinds name, the first of the save's order; a block kind's address is not a surface base.
        assert_eq!(facts.save_hole_at(0x6000_0000), Some("target_contents"));
        assert_eq!(facts.save_hole_at(0x2000_0123), None);
        assert_eq!(facts.save_hole_at(0x7000_0000), Some("an_unlisted_kind"));
        assert_eq!(facts.save_hole_at(0x144a_906000), Some("cpu_rewrote_between_reads"), "a page kind is a named base too (as the saved arena's)");
        // GPU-image bases: a kind that is not one of memory is not a base.
        assert_eq!(facts.gpu_image_from(0), Some(0x6000_0000));
        assert_eq!(facts.gpu_image_from(0x6000_0001), Some(0x6100_0000));
        assert_eq!(facts.gpu_image_from(0x6400_0001), Some(0x10c1_2500_00));
        assert_eq!(facts.gpu_image_from(0x10c1_2500_01), None);
        // Non-resident spans (given unsorted): one binary search, [start, end).
        assert!(facts.non_resident(r(0x1000, 1)) && facts.non_resident(r(0x1FFF, 1)) && facts.non_resident(r(0x800, 0x1000)));
        assert!(!facts.non_resident(r(0x2000, 0x100)) && !facts.non_resident(r(0xF00, 0x100)) && !facts.non_resident(r(0xA000, 4)));
        assert!(facts.non_resident(r(0x9FFF, 2)) && facts.non_resident(r(0, u64::MAX)));
        assert!(!facts.non_resident(r(0x3000, 0x6000)), "the gap between the spans");
    }

    /// The save's spans cut to a range (`non_resident_spans`): whole, partly, between; none with no span.
    #[test]
    fn the_facts_give_the_save_spans_cut_to_the_range() {
        let facts = SaveFacts::new(Vec::new(), vec![(0x9000, 0xa000), (0x1000, 0x2000)]);
        assert_eq!(facts.non_resident_spans(r(0, u64::MAX)), vec![(0x1000, 0x2000), (0x9000, 0xa000)]);
        assert_eq!(facts.non_resident_spans(r(0x1800, 0x100)), vec![(0x1800, 0x1900)]);
        assert_eq!(facts.non_resident_spans(r(0x1f00, 0x7200)), vec![(0x1f00, 0x2000), (0x9000, 0x9100)]);
        assert!(facts.non_resident_spans(r(0x3000, 0x6000)).is_empty() && facts.non_resident_spans(r(0xa000, 0x100)).is_empty());
        assert!(SaveFacts::new(Vec::new(), Vec::new()).non_resident_spans(r(0, u64::MAX)).is_empty());
    }

    /// Must change nothing: no hole, no span, no fact; and the game's host (`LiveHost`) and a plain host answer none.
    #[test]
    fn no_facts_and_the_games_host_answer_none_and_false() {
        let empty = SaveFacts::new(Vec::new(), Vec::new());
        let game = LiveHost::new();
        let sparse = SparseHost::new();
        for a in [0u64, 0x1000, 0x4_0000_0000, u64::MAX - 8] {
            for len in [0u64, 1, 0x1_0000, u64::MAX] {
                assert_eq!((empty.save_hole(r(a, len)), empty.save_hole_besides(r(a, len), "x"), empty.non_resident(r(a, len))), (None, None, false));
                assert_eq!((game.save_hole(r(a, len)), game.save_hole_besides(r(a, len), "x"), game.non_resident(r(a, len))), (None, None, false));
                assert_eq!((sparse.save_hole(r(a, len)), sparse.save_hole_besides(r(a, len), "x"), sparse.non_resident(r(a, len))), (None, None, false));
                assert!(empty.non_resident_spans(r(a, len)).is_empty() && game.non_resident_spans(r(a, len)).is_empty() && sparse.non_resident_spans(r(a, len)).is_empty());
            }
            assert_eq!((empty.save_hole_at(a), empty.gpu_image_from(a)), (None, None));
            assert_eq!((game.save_hole_at(a), game.gpu_image_from(a)), (None, None));
            assert_eq!((sparse.save_hole_at(a), sparse.gpu_image_from(a)), (None, None));
        }
    }

    /// The loader's rules reach the facts: the `gpu.<i>.<k>` lines, and for NFSAVE2 the name a record's base gets (NFSAVE3 adds none).
    #[test]
    fn the_facts_hold_what_the_loader_names_in_every_save_format() {
        let head = "format=NFSAVE2\nscreen=t\nexe=x\nframes=1\nframe.0.flip=1\n";
        let gimg = "frame.0.gimg=gimg-0.bin images=1 bytes=64\ngimg.0.0=base=400100000 vkformat=37 width=4 height=4 layers=1 levels=1 offset=0 bytes=64 fnv=00000000000000ab\n";
        let v2 = Meta::parse(&format!("{head}{gimg}gpu.0.0=target_depth 500000000\nnonres.0.0=7000 8000\n")).unwrap();
        let f = SaveFacts::of_meta(&v2, 0).unwrap();
        assert_eq!(f.save_hole_at(0x4_0010_0000), Some("gpu_image_contents"), "NFSAVE2: the record's base is named");
        assert_eq!(f.save_hole_at(0x5_0000_0000), Some("target_depth"));
        assert_eq!(f.gpu_image_from(0), Some(0x4_0010_0000));
        assert_eq!(f.gpu_image_from(0x4_0010_0001), Some(0x5_0000_0000));
        assert!(f.non_resident(r(0x7ff0, 0x20)) && !f.non_resident(r(0x8000, 4)));
        let v3 = Meta::parse(&format!("{}{gimg}", head.replace("NFSAVE2", "NFSAVE3"))).unwrap();
        let f = SaveFacts::of_meta(&v3, 0).unwrap();
        assert_eq!((f.save_hole_at(0x4_0010_0000), f.gpu_image_from(0)), (None, None), "NFSAVE3 names what its own lines name");
        assert!(SaveFacts::of_meta(&v3, 1).is_err());
    }

    /// The host over a save answers the flip, the display, the busy test, the interrupt and the count from the save; its memory is the inner's.
    #[test]
    fn the_replay_host_flips_to_the_saves_display_and_its_memory_is_the_inner_hosts() {
        let (save, dir) = save_with("lrrhost-flip", "", true);
        let inner = Arc::new(SparseHost::new());
        inner.set_limits(0x1_0000_0000, 0x8000_0000);
        inner.set_wait_budget(Duration::from_millis(123));
        let h = ReplayHost::over(inner.clone(), save.clone(), 0).unwrap();
        let want = FlipInfo { display_ordinal: 7, address: 0x4_2000_0000, width: 1920, height: 1080, pitch: 0, pixel_format: 0x8000_0000 };
        assert_eq!(h.flip(3, 0, 9), Ok(want));
        assert_eq!(h.flip(3, 1, 9), Ok(want), "whatever the buffer index: the save names one display per frame");
        assert_eq!(h.display(5), Some(want));
        assert_eq!(h.flip_reserved(3, 0, 0), Ok((want, None)), "no ticket: ready at once");
        assert_eq!((h.flips(), h.note_flip()), (3, 3), "a display query is not a flip");
        assert!(!h.display_busy(3, 0));
        h.eop(5);
        h.eop(6);
        assert_eq!((h.eops(), inner.eops.load(Ordering::Relaxed)), (2, 0), "counted here, not forwarded");
        assert_eq!(inner.flips.load(Ordering::Relaxed), 0);
        // Memory, clock, limits and the wait budget are the inner host's.
        h.wr32(0x1000, 0xAABB_CCDD);
        h.wr64(0x2000, 0x1122_3344_5566_7788);
        assert_eq!((inner.rd32(0x1000), inner.rd64(0x2000)), (0xAABB_CCDD, 0x1122_3344_5566_7788));
        inner.wr32(0x3000, 77);
        assert_eq!((h.rd32(0x3000), h.rd64(0x2000)), (77, 0x1122_3344_5566_7788));
        h.fill32(0x4000, 5, 3);
        assert_eq!((inner.rd32(0x4000), inner.rd32(0x4008), inner.rd32(0x400C)), (5, 5, 0));
        h.copy(0x5000, 0x4000, 12);
        assert_eq!((inner.rd32(0x5000), inner.rd32(0x5008)), (5, 5));
        assert!(h.valid(0x1000, 0x1000) && !h.valid(0x1_0000_0000, 1));
        assert!(h.mapped(0x7FFF_FFFC, 4) && !h.mapped(0x8000_0000, 4));
        assert_eq!(h.wait_budget(), Duration::from_millis(123));
        let (c1, c2) = (h.clock(), h.clock());
        assert!(c2 > c1, "the inner clock counts");
        assert!(h.check_read(0x1000, 4, "x") && !h.frame_start_stale(0x1000, 4));
        inner.mark_stale(0x1000);
        assert!(h.frame_start_stale(0x1000, 4), "the inner's own answer");
        assert!(!h.shutting_down());
        drop((h, save));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_frame_with_no_display_fails_its_flip_by_name_and_is_still_counted() {
        let (save, dir) = save_with("lrrhost-nodisplay", "", false);
        let h = ReplayHost::over(Arc::new(SparseHost::new()), save.clone(), 0).unwrap();
        assert_eq!(h.flip(1, 0, 0), Err(ERR_NO_DISPLAY));
        assert_eq!(h.flip_reserved(1, 0, 0), Err(ERR_NO_DISPLAY));
        assert_eq!(h.display(0), None);
        assert!(!h.display_busy(1, 0));
        assert_eq!(h.note_flip(), 2);
        // A frame the save does not have is refused by name when the host is made.
        assert!(ReplayHost::over(Arc::new(SparseHost::new()), save.clone(), 1).is_err());
        drop((h, save));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The host over a save answers the five facts from frame 0's list; the same host is the one the arena asks.
    #[test]
    fn the_replay_host_answers_the_facts_of_its_frame() {
        let (save, dir) = save_with("lrrhost-facts", &format!("{HOLE_LINES}nonres.0.0=9000 a000\nnonres.0.1=1000 2000\n"), true);
        let h = ReplayHost::over(Arc::new(SparseHost::new()), save.clone(), 0).unwrap();
        let holes = table();
        for a in probes(&holes) {
            assert_eq!(h.save_hole(r(a, 4)), save_hole_of(&holes, r(a, 4)));
            assert_eq!(h.save_hole_besides(r(a, 0x1_0000), "target_dcc"), save_hole_besides_of(&holes, r(a, 0x1_0000), "target_dcc"));
        }
        assert_eq!((h.save_hole_at(0x6100_0000), h.gpu_image_from(0x6100_0001), h.non_resident(r(0x9800, 8))), (Some("target_depth"), Some(0x6200_0000), true));
        assert!(!h.non_resident(r(0x2000, 8)));
        // The game's own host (`LiveHost::new()`), over the same ranges, names nothing.
        let game = LiveHost::new();
        assert_eq!((game.save_hole(r(0x6100_0000, 4)), game.gpu_image_from(0)), (None, None));
        drop((h, save));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The replay host gives the frame's `mapchg` ranges (counted against the sparse images, never applied) and does not follow the kernel's map
    /// log; a save with no `mapchg` line gives none, and the game's own host (and the test host) follows the log and has no ranges.
    #[test]
    fn the_replay_host_gives_the_frames_map_changes_and_does_not_follow_the_map_log() {
        let (save, dir) = save_with("lrrhost-mapchg", "mapchg.0.0=3 2000010000 2000011000
mapchg.0.1=4 2000020000 2000030000
", true);
        let h = ReplayHost::over(Arc::new(SparseHost::new()), save.clone(), 0).unwrap();
        assert_eq!(h.replay_map_changes(), &[(3, 0x2_0000_10000, 0x2_0000_11000), (4, 0x2_0000_20000, 0x2_0000_30000)][..]);
        assert!(!h.sparse_follows_map_log());
        let (none, dir2) = save_with("lrrhost-nomapchg", "", true);
        let n = ReplayHost::over(Arc::new(SparseHost::new()), none.clone(), 0).unwrap();
        assert!(n.replay_map_changes().is_empty() && !n.sparse_follows_map_log());
        let (game, test) = (LiveHost::new(), SparseHost::new());
        assert!(game.replay_map_changes().is_empty() && game.sparse_follows_map_log() && test.replay_map_changes().is_empty() && test.sparse_follows_map_log());
        drop((h, n, save, none));
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&dir2);
    }

    /// The worker (`mod.rs`) takes its reader's host and its start seed from `live`, once per thread start, in this order.
    #[test]
    fn the_worker_asks_live_for_its_host_and_seeds_its_reader_once() {
        let m = include_str!("../mod.rs");
        let worker = &m[m.find("pub(super) fn worker(").unwrap()..];
        let new = worker.find("Reader::new(name, q.id, q.id != super::GFX, live::host(),").expect("the reader is made over live::host()");
        let seed = worker.find("live::seed_start(&mut reader, q.id);").expect("the reader is seeded");
        assert!(new < seed && seed < worker.find("reader.wait_flag").unwrap() && seed < worker.find("loop {").unwrap());
        assert_eq!(worker.matches("live::seed_start(").count(), 1);
        assert!(!worker.contains("Arc::new(LiveHost::new())"), "no second host of the process's own in the worker");
    }

    /// A two-frame save: frame 0 and frame 1 name other holes, spans and displays.
    fn two_frame_save(tag: &str, extra: &str) -> (Arc<Save>, std::path::PathBuf) {
        use crate::gpu::native_frame::file_host::testsave::{Deflate, TestFrame, display, temp_dir, write};
        let dir = temp_dir(tag);
        let second = crate::gpu::native_frame::file_host::Display { address: 0x4_3000_0000, ..display() };
        let frames = [
            TestFrame { flip: 7, display: display(), trace: Vec::new(), blocks: Vec::new() },
            TestFrame { flip: 8, display: second, trace: Vec::new(), blocks: Vec::new() },
        ];
        write(&dir, "title", &frames, Deflate::Zlib);
        let meta = dir.join("meta.txt");
        let mut text = std::fs::read_to_string(&meta).unwrap();
        text.push_str(extra);
        std::fs::write(&meta, text).unwrap();
        (Arc::new(Save::open(&dir).expect("the test save opens")), dir)
    }

    /// `device_wrote` and `device_wrote_unknown` are kept only while recording is on; `take_written` gives the 4 KiB pages the told ranges
    /// meet, merged (a range that starts where the last one ended too), and whether an unknown write was raised; a take empties it.
    #[test]
    fn device_wrote_is_kept_only_while_recording_and_take_written_merges_to_pages() {
        let (save, dir) = save_with("lrrcarry-wrote", "", true);
        let h = ReplayHost::over(Arc::new(SparseHost::new()), save.clone(), 0).unwrap();
        // Off (the judged frame): nothing kept, nothing counted, the engine is told the host wants none.
        assert!(!h.device_writes_wanted());
        h.device_wrote(0x1000, 0x1010);
        h.device_wrote_unknown();
        assert_eq!((h.take_written(), h.wrote_calls()), ((RangeSet::default(), false), 0));
        // On: every form of range.
        h.set_recording(true);
        assert!(h.device_writes_wanted());
        h.device_wrote(0x1ff0, 0x2010);
        h.device_wrote(0x2010, 0x2020);
        h.device_wrote(0x9000, 0x9001);
        h.device_wrote(0x5000, 0x5000);
        h.device_wrote(0x6000, 0x5000);
        h.device_wrote(0x6000, 0x7000);
        h.device_wrote(0x7000, 0x7ffe);
        assert_eq!(h.wrote_calls(), 5, "an empty or backwards range is not a write");
        let (pages, unknown) = h.take_written();
        assert!(!unknown);
        assert_eq!(pages.ranges(), vec![(0x1000, 0x3000), (0x6000, 0x8000), (0x9000, 0xA000)]);
        assert_eq!(h.take_written(), (RangeSet::default(), false), "a take empties what was kept");
        h.device_wrote_unknown();
        let (pages, unknown) = h.take_written();
        assert!(unknown && pages.len() == 0);
        assert_eq!(h.wrote_calls(), 6);
        // Off again: the later writes are not kept.
        h.set_recording(false);
        h.device_wrote(0x1000, 0x2000);
        h.device_wrote_unknown();
        assert_eq!((h.take_written(), h.wrote_calls()), ((RangeSet::default(), false), 6));
        drop((h, save));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Must change nothing: the game's host and a plain host keep nothing and answer that they want nothing.
    #[test]
    fn the_games_host_ignores_what_the_engine_tells_it() {
        let game = LiveHost::new();
        let sparse = SparseHost::new();
        for h in [&game as &dyn Host, &sparse as &dyn Host] {
            h.device_wrote(0x1000, 0x2000);
            h.device_wrote(0, u64::MAX);
            h.device_wrote_unknown();
            assert!(!h.device_writes_wanted());
        }
        // The host over a save does the same until recording is switched on.
        let (save, dir) = save_with("lrrcarry-ignore", "", true);
        let h = ReplayHost::over(Arc::new(SparseHost::new()), save.clone(), 0).unwrap();
        h.device_wrote(0, u64::MAX);
        assert_eq!(h.take_written().0.len(), 0);
        drop((h, save));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `set_frame(m, extra)` swaps the frame's facts as one: the holes (the save's of frame m, then the carry's pages), the GPU bases, the
    /// non-resident spans and the display; the counts go on; a frame the save does not have changes nothing. A carry page hole answers
    /// `save_hole` for an address inside the page and `save_hole_at` for the page's base.
    #[test]
    fn set_frame_swaps_holes_gpu_bases_spans_and_display_and_a_carry_page_answers_inside_the_page() {
        let extra = "hole.0.0=target_depth 61000000\nhole.1.0=cpu_write_unseen 53000000\nhole.1.1=target_contents 62000000\nnonres.0.0=1000 2000\nnonres.1.0=9000 a000\n";
        let (save, dir) = two_frame_save("lrrcarry-setframe", extra);
        let h = ReplayHost::over(Arc::new(SparseHost::new()), save.clone(), 0).unwrap();
        let (d0, d1) = (flip_info(&save.meta, 0).unwrap(), flip_info(&save.meta, 1).unwrap());
        assert_ne!(d0, d1);
        assert_eq!((h.frame(), h.display(0), h.save_hole_at(0x6100_0000), h.non_resident(r(0x1800, 4))), (0, Some(d0), Some("target_depth"), true));
        assert_eq!(h.flip(1, 0, 0), Ok(d0));
        // Frame 1 with two carry pages (one a page the save also names, one a page of its own).
        h.set_frame(1, vec![("carry_page_gpu_written".to_string(), 0x7000_2000), ("carry_page_changed_unlisted".to_string(), 0x7000_5000)]).unwrap();
        assert_eq!(h.frame(), 1);
        assert_eq!((h.display(0), h.flip(1, 0, 0)), (Some(d1), Ok(d1)));
        assert_eq!((h.flips(), h.note_flip()), (2, 2), "the counts go on");
        assert_eq!(h.save_hole_at(0x6100_0000), None, "frame 0's hole is gone");
        assert_eq!(h.save_hole_at(0x6200_0000), Some("target_contents"));
        assert_eq!((h.gpu_image_from(0), h.gpu_image_from(0x6200_0001)), (Some(0x6200_0000), None));
        assert!(!h.non_resident(r(0x1800, 4)) && h.non_resident(r(0x9800, 4)));
        // The save's own page kind and the carry's.
        assert_eq!(h.save_hole(r(0x5300_0ff0, 8)), Some("cpu_write_unseen"));
        assert_eq!(h.save_hole(r(0x7000_2abc, 4)), Some("carry_page_gpu_written"), "an address inside the page");
        assert_eq!(h.save_hole(r(0x7000_2ffc, 4)), Some("carry_page_gpu_written"));
        assert_eq!(h.save_hole(r(0x7000_3000, 4)), None);
        assert_eq!(h.save_hole(r(0x7000_1ffc, 4)), None);
        assert_eq!(h.save_hole_at(0x7000_2000), Some("carry_page_gpu_written"), "the page's base");
        assert_eq!(h.save_hole(r(0x7000_5000, 0x2000)), Some("carry_page_changed_unlisted"));
        assert_eq!(h.save_hole_besides(r(0x7000_5000, 4), "carry_page_changed_unlisted"), None);
        assert_eq!(h.save_hole_besides(r(0x7000_5000, 4), "target_dcc"), Some("carry_page_changed_unlisted"));
        // Back to frame 0 with no carry page: exactly as `over` made it (no carry page survives).
        h.set_frame(0, Vec::new()).unwrap();
        assert_eq!((h.frame(), h.display(0), h.save_hole_at(0x6100_0000), h.save_hole(r(0x7000_2abc, 4))), (0, Some(d0), Some("target_depth"), None));
        // A frame the save does not have: refused by name, nothing changes.
        assert!(h.set_frame(2, Vec::new()).is_err());
        assert_eq!((h.frame(), h.display(0)), (0, Some(d0)));
        drop((h, save));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The names the host hands back are one allocation per distinct name (no leak per hole).
    #[test]
    fn an_interned_name_is_one_string_for_every_answer() {
        let a = intern("carry_page_gpu_written");
        let b = intern(&String::from("carry_page_gpu_written"));
        assert!(std::ptr::eq(a, b));
        assert_ne!(intern("carry_page_changed_unlisted"), a);
    }
}
