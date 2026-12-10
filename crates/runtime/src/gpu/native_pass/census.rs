//! GPU-write census for the owned pass's protected words (count only, no behavior change).
//!
//! For each whole-pass attempt that reaches the live facts call, the command window and every pair table of the sealed
//! capture is classified by what the title's own mapping table says about its pages (`mem::gpu_write_class`), and two
//! rows (`NPASS GPUWRITE_CENSUS ... kind=cmd` and `kind=pair`) report the buckets. Nothing here changes an outcome: the
//! seal's result goes back unchanged. No bucket is a proof; Unreadable is its own bucket and never counts as a yes, and
//! pages whose flags we set ourselves (Module, Internal, file mmap) are refused_kind, never no_gpu_write. With the
//! window off `armed()` is one relaxed load and nothing else runs.

use super::packet::spot::{ColourBranch, DepthBranch, PairSlice, Refusal, SealWindow, SpotPassCapture, ViewportBranch};
use crate::mem::GpuWriteClass;
use parking_lot::Mutex;
use std::fmt::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::{Relaxed, SeqCst}};

/// Armed with the whole-pass window (`whole::set_armed`). False: nothing below runs.
static ARMED: AtomicBool = AtomicBool::new(false);
/// A mapping change could not be recorded (the ring was full).
static RING_FULL: AtomicBool = AtomicBool::new(false);
static RING: Mutex<Ring> = Mutex::new(Ring { entries: Vec::new() });
static STATE: Mutex<State> = Mutex::new(State { arm_flip: 0, memo: Vec::new(), rows: [Row::ZERO; 2] });
#[cfg(test)]
static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

const RING_CAP: usize = 4096;
const MEMO_CAP: usize = 64;
const RANGE_CAP: usize = 16;
const CMD: usize = 0;
const PAIR: usize = 1;
const KINDS: [&str; 2] = ["cmd", "pair"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bucket {
    NoGpuWrite, GpuWrite, Unmapped, RefusedKind, AliasGpuWrite, ChangedSinceArm,
    UnreadableLock, UnreadableAlias, UnreadableRing, UnreadableRange,
}
const BUCKETS: usize = 10;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Row {
    attempts: u64,
    ranges: u64,
    n: [u64; BUCKETS],
    ticks: u64,
}

impl Row {
    const ZERO: Row = Row { attempts: 0, ranges: 0, n: [0; BUCKETS], ticks: 0 };
    fn unreadable(&self) -> u64 { self.n[6..].iter().sum() }
}

/// The mapping changes logged since the arm: (generation, start, end).
struct Ring {
    entries: Vec<(u64, u64, u64)>,
}

impl Ring {
    fn push(&mut self, change: (u64, u64, u64)) {
        if self.entries.len() >= RING_CAP { RING_FULL.store(true, Relaxed); } else { self.entries.push(change); }
    }
    fn overlaps(&self, lo: u64, hi: u64) -> bool { self.entries.iter().any(|&(_, s, e)| s < hi && lo < e) }
}

struct State {
    arm_flip: u64,
    /// (lo, hi, MAP_GEN, bucket) of the window's ranges, at most `MEMO_CAP`. A repeat range at the same generation
    /// costs one lookup: every map, unmap and protect bumps the generation.
    memo: Vec<(u64, u64, u64, Bucket)>,
    rows: [Row; 2],
}

/// What a classification reads from outside: the generation, the title's table, the change ring.
struct Env<'a> {
    generation: u64,
    ring_full: bool,
    ring: &'a Ring,
    mem: &'a dyn Fn(u64, u64, u64) -> GpuWriteClass,
}

/// Whether the census runs (one relaxed load).
#[inline]
pub(in crate::gpu::native_pass) fn armed() -> bool { ARMED.load(Relaxed) }

/// The window's arming: on takes the arm snapshot (`gpu::FRAMES`, an empty ring and memo, zero rows); off stops the
/// census and keeps the rows for the report.
pub(in crate::gpu::native_pass) fn arm(on: bool) {
    if !on { ARMED.store(false, Relaxed); return; }
    let mut st = STATE.lock();
    let mut ring = RING.lock();
    ring.entries.clear();
    RING_FULL.store(false, Relaxed);
    st.arm_flip = crate::gpu::FRAMES.load(Relaxed);
    st.memo.clear();
    st.rows = [Row::ZERO; 2];
    drop(ring);
    ARMED.store(true, SeqCst);
}

/// Logs one mapping change (`span::mapping_changed`, inside the MEM lock). The census never takes MEM, so waiting for
/// the ring lock here cannot deadlock.
pub(in crate::gpu::native_pass) fn changed(generation: u64, start: u64, end: u64) {
    RING.lock().push((generation, start, end));
}

#[inline]
fn tsc() -> u64 {
    use std::arch::x86_64::{_mm_lfence, _rdtsc};
    unsafe {
        _mm_lfence();
        let value = _rdtsc();
        _mm_lfence();
        value
    }
}

/// Counts one pass attempt and returns the seal's result untouched. `sealed` is `seal::spot_pass`'s result: with a
/// refusal only the attempt is counted, with no ranges.
pub(in crate::gpu::native_pass) fn counted(
    win: &SealWindow, sealed: Result<Arc<SpotPassCapture>, Refusal>,
) -> Result<Arc<SpotPassCapture>, Refusal> {
    if !ARMED.load(Relaxed) { return sealed; }
    #[cfg(test)]
    CALLS.fetch_add(1, Relaxed);
    let capture = sealed.as_ref().ok().map(|c| &**c);
    let mem = |lo: u64, hi: u64, flip: u64| crate::mem::gpu_write_class(lo, hi, flip);
    let mut st = STATE.lock();
    let t0 = tsc();
    let cmd: Vec<Option<(u64, u64)>> = capture.map(|_| vec![Some((win.bind, win.close))]).unwrap_or_default();
    attempt(&mut st, CMD, capture.is_some(), &cmd, &mem);
    let t1 = tsc();
    let pairs = capture.map(pair_ranges).unwrap_or_default();
    attempt(&mut st, PAIR, capture.is_some(), &pairs, &mem);
    let t2 = tsc();
    st.rows[CMD].ticks += t1.saturating_sub(t0);
    st.rows[PAIR].ticks += t2.saturating_sub(t1);
    sealed
}

/// One range per PairSlice of the capture: [position, position + 8 * pairs). None: a missing slice, a missing
/// position, an empty or overflowing range (unreadable_range).
fn pair_ranges(cap: &SpotPassCapture) -> Vec<Option<(u64, u64)>> {
    let mut out = Vec::new();
    match &cap.depth {
        Some(DepthBranch::Owner { depth, companion }) => {
            out.push(depth.as_ref().and_then(range_of));
            if let Some(c) = companion { out.push(range_of(c)); }
        }
        Some(DepthBranch::NullTemplate { depth }) => out.push(depth.as_ref().and_then(range_of)),
        Some(DepthBranch::Skipped) | None => {}
    }
    for c in cap.colours.iter().flatten() {
        if let ColourBranch::Emitted { pairs, .. } = c { out.push(pairs.as_ref().and_then(range_of)); }
    }
    if let Some(ViewportBranch::Emitted(w)) = &cap.viewport { out.push(w.as_ref().and_then(|w| range_of(&w.slice))); }
    out
}

fn range_of(s: &PairSlice) -> Option<(u64, u64)> {
    let bytes = u64::try_from(s.pairs.len()).ok()?.checked_mul(8)?;
    if s.position == 0 || bytes == 0 { return None; }
    Some((s.position, s.position.checked_add(bytes)?))
}

/// One kind's attempt: the attempt always, and (when the seal held) each range once.
fn attempt(st: &mut State, kind: usize, sealed: bool, ranges: &[Option<(u64, u64)>], mem: &dyn Fn(u64, u64, u64) -> GpuWriteClass) {
    st.rows[kind].attempts += 1;
    if !sealed { return; }
    let ring = RING.lock();
    let env = Env { generation: crate::mem::MAP_GEN.load(SeqCst), ring_full: RING_FULL.load(Relaxed), ring: &ring, mem };
    attempt_in(st, &env, kind, ranges);
}

fn attempt_in(st: &mut State, env: &Env, kind: usize, ranges: &[Option<(u64, u64)>]) {
    for (i, r) in ranges.iter().enumerate() {
        let b = if i >= RANGE_CAP { Bucket::UnreadableRange } else { classify(st, env, *r) };
        let row = &mut st.rows[kind];
        row.ranges += 1;
        row.n[b as usize] += 1;
    }
}

fn classify(st: &mut State, env: &Env, range: Option<(u64, u64)>) -> Bucket {
    let Some((lo, hi)) = range.filter(|(lo, hi)| lo < hi) else { return Bucket::UnreadableRange };
    if env.ring_full { return Bucket::UnreadableRing; }
    if let Some(&(.., b)) = st.memo.iter().find(|m| m.0 == lo && m.1 == hi && m.2 == env.generation) { return b; }
    let b = match (env.mem)(lo, hi, st.arm_flip) {
        GpuWriteClass::UnreadableRange => Bucket::UnreadableRange,
        GpuWriteClass::UnreadableLock => return Bucket::UnreadableLock,
        GpuWriteClass::UnreadableAlias => Bucket::UnreadableAlias,
        GpuWriteClass::Unmapped => Bucket::Unmapped,
        GpuWriteClass::RefusedKind => Bucket::RefusedKind,
        GpuWriteClass::Born => Bucket::ChangedSinceArm,
        _ if env.ring.overlaps(lo, hi) => Bucket::ChangedSinceArm,
        GpuWriteClass::GpuWrite => Bucket::GpuWrite,
        GpuWriteClass::AliasGpuWrite => Bucket::AliasGpuWrite,
        GpuWriteClass::NoGpuWrite => Bucket::NoGpuWrite,
    };
    if st.memo.len() < MEMO_CAP { st.memo.push((lo, hi, env.generation, b)); }
    b
}

/// The window's census rows, after `NPASS WHOLE_SPOT`. Nothing without an attempt. `us` is the census's own cost per
/// kind: the TSC ticks of its calls less one lfenced start/stop pair each (as the existing TSC rows), at `tsc_hz`.
pub(in crate::gpu::native_pass) fn render_rows(out: &mut String, label: &str, view: &str) {
    let st = STATE.lock();
    if st.rows[CMD].attempts == 0 { return; }
    render(&st, out, label, view, super::cost::reader::tsc_pair_ticks(), crate::hle::kernel::time::tsc_hz());
}

fn render(st: &State, out: &mut String, label: &str, view: &str, pair_ticks: f64, tsc_hz: u64) {
    for (kind, name) in KINDS.iter().enumerate() {
        let r = &st.rows[kind];
        if r.attempts == 0 { continue; }
        let us = if tsc_hz == 0 { "unavailable".to_owned() } else {
            format!("{:.1}", (r.ticks as f64 - r.attempts as f64 * pair_ticks).max(0.0) * 1e6 / tsc_hz as f64)
        };
        let n = &r.n;
        let _ = writeln!(out,
            "NPASS GPUWRITE_CENSUS label={label} view={view} kind={name} attempts={} ranges={} no_gpu_write={} gpu_write={} unmapped={} refused_kind={} alias_gpu_write={} changed_since_arm={} unreadable={} unreadable_lock={} unreadable_alias={} unreadable_ring={} unreadable_range={} us={us}",
            r.attempts, r.ranges, n[0], n[1], n[2], n[3], n[4], n[5], r.unreadable(), n[6], n[7], n[8], n[9]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem::{GpuWriteClass as C, PROT_CPU_READ, PROT_CPU_WRITE, PROT_GPU_READ, PROT_GPU_WRITE, Vma, VmaKind, gpu_write_class_in};
    use std::cell::Cell;
    use std::collections::BTreeMap;

    const RW: u32 = PROT_CPU_READ | PROT_CPU_WRITE | PROT_GPU_READ;
    const P: u64 = 0x4000;

    fn vma(start: u64, size: u64, kind: VmaKind, prot: u32, phys: u64, name: &str) -> Vma {
        Vma { start, size, kind, prot, phys, mtype: 0, name: name.to_owned(), slots: 0, off: 0, born: 0 }
    }

    fn table(list: Vec<Vma>) -> BTreeMap<u64, Vma> { list.into_iter().map(|v| (v.start, v)).collect() }

    fn state() -> State { State { arm_flip: 10, memo: Vec::new(), rows: [Row::ZERO; 2] } }

    fn bucket_of(vmas: &BTreeMap<u64, Vma>, lo: u64, hi: u64) -> Bucket { bucket_with(vmas, &Ring { entries: Vec::new() }, false, lo, hi) }

    fn bucket_with(vmas: &BTreeMap<u64, Vma>, ring: &Ring, full: bool, lo: u64, hi: u64) -> Bucket {
        let mem = |lo: u64, hi: u64, flip: u64| gpu_write_class_in(vmas, lo, hi, flip);
        classify(&mut state(), &Env { generation: 1, ring_full: full, ring, mem: &mem }, Some((lo, hi)))
    }

    fn base() -> BTreeMap<u64, Vma> {
        table(vec![
            vma(0x1_0000, 4 * P, VmaKind::Direct, RW, 0x10_0000, "direct"),
            vma(0x2_0000, 4 * P, VmaKind::Direct, RW | PROT_GPU_WRITE, 0x20_0000, "gpu"),
            vma(0x3_0000, 4 * P, VmaKind::Module, RW, 0, "mod"),
            vma(0x4_0000, 4 * P, VmaKind::Internal, RW, 0, "arena"),
            vma(0x5_0000, 4 * P, VmaKind::Flexible, RW, 0, "mmap-file"),
            vma(0x6_0000, 4 * P, VmaKind::Flexible, RW, 0, "mmap"),
            vma(0x7_0000, 4 * P, VmaKind::Reserved, 0, 0, "res"),
            vma(0x8_0000, 4 * P, VmaKind::Direct, RW, 0x20_0000, "alias of gpu"),
        ])
    }

    #[test]
    fn each_bucket_has_its_own_range() {
        let m = base();
        assert_eq!(bucket_of(&m, 0x1_0000, 0x1_0100), Bucket::NoGpuWrite);
        assert_eq!(bucket_of(&m, 0x6_0000, 0x6_0100), Bucket::NoGpuWrite, "an anonymous mmap carries the title's own prot");
        assert_eq!(bucket_of(&m, 0x2_0000, 0x2_0100), Bucket::GpuWrite);
        assert_eq!(bucket_of(&m, 0x9_0000, 0x9_0100), Bucket::Unmapped);
        assert_eq!(bucket_of(&m, 0x7_0000, 0x7_0100), Bucket::Unmapped, "a Reserved mapping is not mapped");
        assert_eq!(bucket_of(&m, 0x8_0000, 0x8_0000 + 4 * P + 8), Bucket::Unmapped, "a gap after the mapping, one byte past is enough");
        assert_eq!(bucket_of(&m, 0x8_0000, 0x8_0100), Bucket::AliasGpuWrite);
    }

    #[test]
    fn our_own_flags_are_refused_never_no_gpu_write() {
        let m = base();
        assert_eq!(bucket_of(&m, 0x3_0000, 0x3_0100), Bucket::RefusedKind, "Module");
        assert_eq!(bucket_of(&m, 0x4_0000, 0x4_0100), Bucket::RefusedKind, "Internal");
        assert_eq!(bucket_of(&m, 0x5_0000, 0x5_0100), Bucket::RefusedKind, "file mmap");
        // One piece of the range is enough, and refused beats a GPU write elsewhere in the range.
        let m2 = table(vec![vma(0x1_0000, P, VmaKind::Direct, RW, 0x10_0000, "d"), vma(0x1_0000 + P, P, VmaKind::Module, RW, 0, "m")]);
        assert_eq!(bucket_of(&m2, 0x1_0000, 0x1_0000 + 2 * P), Bucket::RefusedKind);
        assert_eq!(bucket_of(&m2, 0x1_0000, 0x1_0000 + P), Bucket::NoGpuWrite, "the Direct piece alone");
    }

    #[test]
    fn a_range_spanning_pieces_reads_every_piece() {
        let m = table(vec![
            vma(0x1_0000, P, VmaKind::Direct, RW, 0x10_0000, "a"),
            vma(0x1_0000 + P, P, VmaKind::Direct, RW | PROT_GPU_WRITE, 0x10_0000 + P, "b"),
            vma(0x1_0000 + 2 * P, P, VmaKind::Direct, RW, 0x10_0000 + 2 * P, "c"),
        ]);
        assert_eq!(bucket_of(&m, 0x1_0000, 0x1_0000 + 3 * P), Bucket::GpuWrite, "the middle piece");
        assert_eq!(bucket_of(&m, 0x1_0000, 0x1_0000 + P), Bucket::NoGpuWrite);
    }

    #[test]
    fn alias_is_by_physical_offset_not_address() {
        let m = base();
        // Aliased pages: [0x8_0000..) maps physical 0x20_0000, where 0x2_0000 is GPU-writable.
        assert_eq!(bucket_of(&m, 0x8_0000, 0x8_0000 + P), Bucket::AliasGpuWrite);
        // A same-length range at a different physical page does not overlap it.
        let apart = table(vec![
            vma(0x2_0000, P, VmaKind::Direct, RW | PROT_GPU_WRITE, 0x20_0000, "gpu"),
            vma(0x8_0000, 2 * P, VmaKind::Direct, RW, 0x20_0000 - P, "below"),
        ]);
        assert_eq!(bucket_of(&apart, 0x8_0000, 0x8_0000 + P), Bucket::NoGpuWrite, "the first page ends where the writable one starts");
        assert_eq!(bucket_of(&apart, 0x8_0000, 0x8_0000 + 2 * P), Bucket::AliasGpuWrite, "the second page is the writable one's");
    }

    #[test]
    fn born_after_the_arm_is_changed_since_arm() {
        let mut m = base();
        m.get_mut(&0x1_0000).unwrap().born = 11;
        assert_eq!(bucket_of(&m, 0x1_0000, 0x1_0100), Bucket::ChangedSinceArm);
        m.get_mut(&0x1_0000).unwrap().born = 10;
        assert_eq!(bucket_of(&m, 0x1_0000, 0x1_0100), Bucket::NoGpuWrite, "born at the arm flip is not after it");
    }

    #[test]
    fn a_protect_after_the_arm_is_caught_by_the_ring_only() {
        let m = base();
        let mut ring = Ring { entries: Vec::new() };
        assert_eq!(bucket_with(&m, &ring, false, 0x1_0000, 0x1_0100), Bucket::NoGpuWrite);
        ring.push((5, 0x1_0000 + 0x80, 0x1_0000 + P)); // protect keeps `born`; only the ring sees it
        assert_eq!(bucket_with(&m, &ring, false, 0x1_0000, 0x1_0100), Bucket::ChangedSinceArm);
        assert_eq!(bucket_with(&m, &ring, false, 0x1_0000 + P, 0x1_0000 + P + 8), Bucket::NoGpuWrite, "no overlap");
        assert_eq!(bucket_with(&m, &ring, false, 0x1_0000, 0x1_0000 + 0x80), Bucket::NoGpuWrite, "end is exclusive");
        // Refused and unmapped keep their precedence over a change.
        assert_eq!(bucket_with(&m, &ring, false, 0x3_0000, 0x3_0100), Bucket::RefusedKind);
    }

    #[test]
    fn a_full_ring_makes_every_later_range_unreadable() {
        let _whole = crate::mem::test_state::whole();
        RING_FULL.store(false, Relaxed);
        let mut ring = Ring { entries: Vec::new() };
        for i in 0..RING_CAP as u64 { ring.push((i, 0xf_0000, 0xf_0010)); }
        assert!(!RING_FULL.load(Relaxed), "4096 entries still fit");
        ring.push((9999, 0xf_0000, 0xf_0010));
        assert!(RING_FULL.load(Relaxed));
        let m = base();
        assert_eq!(bucket_with(&m, &ring, true, 0x1_0000, 0x1_0100), Bucket::UnreadableRing);
        assert_eq!(bucket_with(&m, &ring, true, 0x3_0000, 0x3_0100), Bucket::UnreadableRing, "even a refused kind");
        RING_FULL.store(false, Relaxed);
    }

    #[test]
    fn unreadable_is_its_own_bucket() {
        let mut m = base();
        m.insert(0xa_0000, { let mut v = vma(0xa_0000, P, VmaKind::Flexible, RW, 0, "shared"); v.slots = 0b101; v });
        m.insert(0xb_0000, vma(0xb_0000, 2 * P, VmaKind::Direct, RW, u64::MAX - P, "overflow"));
        assert_eq!(bucket_of(&m, 0xa_0000, 0xa_0100), Bucket::UnreadableAlias, "more than one alias slot");
        assert_eq!(bucket_of(&m, 0xb_0000, 0xb_0000 + 2 * P), Bucket::UnreadableAlias, "the physical lookup fails");
        m.get_mut(&0xa_0000).unwrap().slots = 0b100;
        assert_eq!(bucket_of(&m, 0xa_0000, 0xa_0100), Bucket::NoGpuWrite, "one slot, no alias views");
        // Unreadable beats unmapped.
        m.get_mut(&0xa_0000).unwrap().slots = 0b11;
        assert_eq!(bucket_of(&m, 0xa_0000, 0xa_0000 + 2 * P), Bucket::UnreadableAlias);
        assert_eq!(bucket_of(&m, 0x9_0000, 0x9_0000), Bucket::UnreadableRange, "empty");
        let st = &mut state();
        let ring = Ring { entries: Vec::new() };
        let mem = |_: u64, _: u64, _: u64| C::NoGpuWrite;
        let env = Env { generation: 1, ring_full: false, ring: &ring, mem: &mem };
        assert_eq!(classify(st, &env, None), Bucket::UnreadableRange, "a missing position");
    }

    #[test]
    fn try_lock_failure_is_unreadable_lock_and_is_not_memoised() {
        let held = crate::mem::test_state::mem_body();
        assert_eq!(crate::mem::gpu_write_class(0x1_0000, 0x1_0100, 0), C::UnreadableLock);
        let mem = |lo: u64, hi: u64, flip: u64| crate::mem::gpu_write_class(lo, hi, flip);
        let ring = Ring { entries: Vec::new() };
        let mut st = state();
        let env = Env { generation: 1, ring_full: false, ring: &ring, mem: &mem };
        assert_eq!(classify(&mut st, &env, Some((0x1_0000, 0x1_0100))), Bucket::UnreadableLock);
        drop(held);
        assert!(st.memo.is_empty());
    }

    #[test]
    fn a_repeat_range_costs_one_lookup_until_the_generation_moves() {
        let m = base();
        let calls = Cell::new(0);
        let mem = |lo: u64, hi: u64, flip: u64| { calls.set(calls.get() + 1); gpu_write_class_in(&m, lo, hi, flip) };
        let ring = Ring { entries: Vec::new() };
        let mut st = state();
        let at = |generation| Env { generation, ring_full: false, ring: &ring, mem: &mem };
        for _ in 0..3 { assert_eq!(classify(&mut st, &at(1), Some((0x1_0000, 0x1_0100))), Bucket::NoGpuWrite); }
        assert_eq!(calls.get(), 1);
        classify(&mut st, &at(2), Some((0x1_0000, 0x1_0100)));
        assert_eq!(calls.get(), 2);
        for i in 0..100u64 { classify(&mut st, &at(3), Some((0x1_0000 + i * 8, 0x1_0000 + i * 8 + 4))); }
        assert_eq!(st.memo.len(), MEMO_CAP);
    }

    #[test]
    fn every_range_lands_in_exactly_one_bucket_and_more_than_sixteen_overflow() {
        let m = base();
        let mem = |lo: u64, hi: u64, flip: u64| gpu_write_class_in(&m, lo, hi, flip);
        let ring = Ring { entries: Vec::new() };
        let env = Env { generation: 1, ring_full: false, ring: &ring, mem: &mem };
        let mut st = state();
        let mixed = [Some((0x1_0000, 0x1_0100)), Some((0x2_0000, 0x2_0100)), Some((0x3_0000, 0x3_0100)), Some((0x9_0000, 0x9_0100)), None];
        attempt_in(&mut st, &env, PAIR, &mixed);
        let r = st.rows[PAIR];
        assert_eq!((r.ranges, r.n.iter().sum::<u64>()), (5, 5));
        assert_eq!((r.n[0], r.n[1], r.n[2], r.n[3], r.n[9]), (1, 1, 1, 1, 1));
        let many = vec![Some((0x1_0000, 0x1_0100)); 20];
        attempt_in(&mut st, &env, CMD, &many);
        let c = st.rows[CMD];
        assert_eq!((c.ranges, c.n[0], c.n[9]), (20, 16, 4), "the 17th range on is unreadable_range");
    }

    #[test]
    fn a_refused_seal_counts_attempts_only_and_row_is_one_per_kind() {
        let mut st = state();
        attempt(&mut st, CMD, false, &[], &|_, _, _| C::NoGpuWrite);
        attempt(&mut st, PAIR, false, &[], &|_, _, _| C::NoGpuWrite);
        assert_eq!((st.rows[CMD].attempts, st.rows[CMD].ranges, st.rows[PAIR].attempts, st.rows[PAIR].ranges), (1, 0, 1, 0));
        let mut out = String::new();
        render(&st, &mut out, "w", "7", 20.0, 0);
        assert_eq!(out.lines().count(), 2);
        assert!(out.starts_with("NPASS GPUWRITE_CENSUS label=w view=7 kind=cmd attempts=1 ranges=0 no_gpu_write=0 gpu_write=0 unmapped=0 refused_kind=0 alias_gpu_write=0 changed_since_arm=0 unreadable=0 unreadable_lock=0 unreadable_alias=0 unreadable_ring=0 unreadable_range=0 us=unavailable\n"), "{out}");
        assert!(out.contains("kind=pair attempts=1"));
        let mut priced = String::new();
        let mut s2 = state();
        s2.rows[CMD] = Row { attempts: 2, ticks: 4_000_000 + 2 * 20, ..Row::ZERO };
        render(&s2, &mut priced, "w", "7", 20.0, 2_000_000_000);
        assert!(priced.contains("kind=cmd") && priced.trim_end().ends_with("us=2000.0"), "{priced}");
    }

    fn capture_with(depth: Option<DepthBranch>, viewport: Option<ViewportBranch>, colours: [Option<ColourBranch>; 8]) -> SpotPassCapture {
        use super::super::packet::spot::{ClearCapture, ClearOutcome, Identity};
        SpotPassCapture {
            identity: Identity { epoch: 1, producer: 2, encoder: 3, cb: 4, mapping: 5, generation: None, bind_serial: 6 },
            set: None, bind: Default::default(), stencil_address: None, targets: None, depth, colours, viewport,
            clear: ClearCapture { outcome: Some(ClearOutcome::NoOp), ..Default::default() },
            calls: Vec::new(), optional_drawer_taken: None, raster: None, fade_return: None, refusals: Vec::new(), view: 0,
        }
    }

    fn slice(position: u64, pairs: usize) -> PairSlice {
        PairSlice { caller: 0, source: 0, block: 0, data_cb: 0, data_bounds: [0; 3], arena: 0, table_at_append: 0, header_at_append: [0; 4],
            capacity: 0, remaining: 0, front_cursor: 0, first_pair: 0, position, pairs: vec![[0, 0]; pairs].into() }
    }

    #[test]
    fn pair_ranges_follow_the_capture_slices() {
        let mut colours: [Option<ColourBranch>; 8] = Default::default();
        colours[0] = Some(ColourBranch::Skipped { selected: 0 });
        colours[1] = Some(ColourBranch::Emitted { selected: 1, pairs: Some(slice(0x3000, 2)) });
        colours[2] = Some(ColourBranch::Emitted { selected: 2, pairs: None });
        let cap = capture_with(
            Some(DepthBranch::Owner { depth: Some(slice(0x1000, 6)), companion: Some(slice(0x2000, 3)) }),
            Some(ViewportBranch::Emitted(None)), colours);
        assert_eq!(pair_ranges(&cap), vec![Some((0x1000, 0x1030)), Some((0x2000, 0x2018)), Some((0x3000, 0x3010)), None, None]);
        let cap = capture_with(Some(DepthBranch::Skipped), Some(ViewportBranch::Skipped { predecessor_candidate: None }), Default::default());
        assert!(pair_ranges(&cap).is_empty());
        assert_eq!(range_of(&slice(0, 4)), None, "a missing position");
        assert_eq!(range_of(&slice(u64::MAX - 8, 4)), None, "an overflowing range");
        assert_eq!(range_of(&slice(0x10, 0)), None, "an empty range");
    }

    #[test]
    fn off_runs_nothing_and_prints_nothing() {
        let _whole = crate::mem::test_state::whole();
        assert!(!armed(), "no test arms the census");
        let calls = CALLS.load(Relaxed);
        let win = SealWindow { epoch: 1, producer: 2, bind_serial: 3, cb: 4, bind: 0x1000, close: 0x1100 };
        let refusal = counted(&win, Err(Refusal::PacketConsumedUnchecked));
        assert_eq!(refusal.err(), Some(Refusal::PacketConsumedUnchecked));
        let ok = counted(&win, Ok(Arc::new(capture_with(None, None, Default::default()))));
        assert!(ok.is_ok());
        assert_eq!(CALLS.load(Relaxed), calls, "zero calls");
        let mut out = String::from("rows before");
        render_rows(&mut out, "w", "1");
        assert_eq!(out, "rows before", "byte-equal row set");
    }
}
