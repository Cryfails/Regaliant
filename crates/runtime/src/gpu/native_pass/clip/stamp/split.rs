//! Count-only split timers (lane 7B.56): where the stamp's cost per flip goes on the title's job threads.
//!
//! Every counter is written by one thread only: each thread claims one slot of a fixed array the first time it
//! runs a stamp-armed split (a `fetch_add` on a claim cursor; no lock, no allocation), then bumps plain relaxed
//! load/store pairs in its own cache-line-aligned slot. No lock-prefixed instruction and no shared line is touched
//! per call. The report sums the claimed slots with relaxed loads. Emit and patch take a cycle-counter pair on 1 call
//! in `EVERY` (the thread's own call count is the tick) and the report scales their ticks by `EVERY`; construct and
//! the two hooks time every call. Everything runs behind the callers' own live-epoch check, so the stamp off pays
//! nothing. A thread that finds no free slot counts one `overflow` and goes untimed.

use std::cell::Cell;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// One call in `EVERY` of a sampled split takes a cycle-counter pair; the report scales its ticks by this.
pub(super) const EVERY: u64 = 16;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    /// `begin_emit` and `finish_emit` of one emit (sampled).
    Emit,
    /// `patch_header` (sampled).
    Patch,
    /// `construct` (every call).
    Construct,
    /// The Submit subscriber loop of the hook dispatcher (every call).
    SubmitHook,
    /// The clip hook, `stamp::hook` (every call).
    ClipHook,
}

const KINDS: usize = 5;
#[cfg(test)]
const SLOTS: usize = 4096;
#[cfg(not(test))]
const SLOTS: usize = 128;

#[repr(align(128))]
struct Slot {
    calls: [AtomicU64; KINDS],
    ticks: [AtomicU64; KINDS],
    samples: [AtomicU64; KINDS],
}

impl Slot {
    const fn new() -> Self {
        Self {
            calls: [const { AtomicU64::new(0) }; KINDS],
            ticks: [const { AtomicU64::new(0) }; KINDS],
            samples: [const { AtomicU64::new(0) }; KINDS],
        }
    }
}

static BLOCKS: [Slot; SLOTS] = [const { Slot::new() }; SLOTS];
/// Slots claimed so far (never given back: a dead thread's sums stay in the report).
static CLAIMED: AtomicU64 = AtomicU64::new(0);
/// Threads that found every slot taken.
static OVERFLOW: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static MINE: Cell<Option<&'static Slot>> = const { Cell::new(None) };
    static TRIED: Cell<bool> = const { Cell::new(false) };
    /// The sampled `begin_emit` part of the current emit, plus one; 0 when this emit is not sampled.
    static PART: Cell<u64> = const { Cell::new(0) };
}

#[inline]
fn bump(cell: &AtomicU64, by: u64) {
    // One writer per slot: a plain load and store, never a locked add.
    cell.store(cell.load(Relaxed).wrapping_add(by), Relaxed);
}

#[cold]
fn claim() -> Option<&'static Slot> {
    if TRIED.replace(true) { return None; }
    let index = CLAIMED.fetch_add(1, Relaxed) as usize;
    let Some(slot) = BLOCKS.get(index) else {
        CLAIMED.store(SLOTS as u64, Relaxed);
        OVERFLOW.fetch_add(1, Relaxed);
        return None;
    };
    MINE.set(Some(slot));
    Some(slot)
}

#[inline]
fn mine() -> Option<&'static Slot> {
    match MINE.get() {
        Some(slot) => Some(slot),
        None => claim(),
    }
}

/// The cycle counter (the clock `threadcpu::tsc_hz` measures).
#[inline]
pub(super) fn tsc() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// One call of a sampled split: counted. True when this call takes a cycle-counter pair.
#[inline]
pub(super) fn tick(kind: Kind) -> bool {
    let Some(slot) = mine() else { return false; };
    let calls = slot.calls[kind as usize].load(Relaxed).wrapping_add(1);
    slot.calls[kind as usize].store(calls, Relaxed);
    calls % EVERY == 0
}

/// A sampled call's cycles (the sample is counted here).
#[inline]
pub(super) fn sample(kind: Kind, cycles: u64) {
    let Some(slot) = mine() else { return; };
    bump(&slot.ticks[kind as usize], cycles);
    bump(&slot.samples[kind as usize], 1);
}

/// One call of an every-call split, with its cycles from `start` (a `tsc()` read before it).
#[inline]
pub(super) fn timed(kind: Kind, start: u64) {
    let cycles = tsc().wrapping_sub(start);
    let Some(slot) = mine() else { return; };
    bump(&slot.calls[kind as usize], 1);
    bump(&slot.ticks[kind as usize], cycles);
}

/// The sampled `begin_emit` part (cycles), or none when this emit is not sampled.
#[inline]
pub(super) fn set_part(part: Option<u64>) { PART.set(part.map_or(0, |cycles| cycles.wrapping_add(1))); }

/// Takes the sampled `begin_emit` part for the `finish_emit` that follows it on this thread.
#[inline]
pub(super) fn take_part() -> Option<u64> {
    match PART.get() {
        0 => None,
        part => {
            PART.set(0);
            Some(part - 1)
        }
    }
}

/// Zero every claimed slot (arm, before the epoch goes live).
pub(super) fn reset() {
    let claimed = (CLAIMED.load(Relaxed) as usize).min(SLOTS);
    for slot in &BLOCKS[..claimed] {
        for cell in slot.calls.iter().chain(&slot.ticks).chain(&slot.samples) { cell.store(0, Relaxed); }
    }
    OVERFLOW.store(0, Relaxed);
}

/// (calls, cycles, samples) of one kind over every thread.
pub(super) fn total(kind: Kind) -> (u64, u64, u64) {
    let claimed = (CLAIMED.load(Relaxed) as usize).min(SLOTS);
    BLOCKS[..claimed].iter().fold((0, 0, 0), |sum, slot| (
        sum.0.wrapping_add(slot.calls[kind as usize].load(Relaxed)),
        sum.1.wrapping_add(slot.ticks[kind as usize].load(Relaxed)),
        sum.2.wrapping_add(slot.samples[kind as usize].load(Relaxed)),
    ))
}

pub(super) fn overflow() -> u64 { OVERFLOW.load(Relaxed) }

/// Microseconds of cycle-counter ticks.
pub(super) fn micros(cycles: u64, scale: u64) -> f64 {
    cycles as f64 * scale as f64 * 1e6 / crate::gpu::threadcpu::tsc_hz()
}

/// The new row fields, appended after every older one. `submit_all_ticks` is the submit path in the recorder's
/// clock (`submit_total` plus the UE prepare and bind time); it is converted with `clock_hz`.
pub(super) fn append_row(out: &mut String, submit_all_ticks: u64, clock_hz: u64) {
    let (emit_calls, emit_ticks, emit_samples) = total(Kind::Emit);
    let (patch_calls, patch_ticks, patch_samples) = total(Kind::Patch);
    let _ = write!(out, " emit_calls={emit_calls} emit_us={:.1} emit_samples={emit_samples}", micros(emit_ticks, EVERY));
    let _ = write!(out, " patch_calls={patch_calls} patch_us={:.1} patch_samples={patch_samples}", micros(patch_ticks, EVERY));
    for (name, kind) in [("construct", Kind::Construct), ("submit_hook", Kind::SubmitHook), ("clip_hook", Kind::ClipHook)] {
        let (calls, ticks, _) = total(kind);
        let _ = write!(out, " {name}_calls={calls} {name}_us={:.1}", micros(ticks, 1));
    }
    let _ = write!(out, " submit_all_us={:.1} split_slots_overflow={}",
        submit_all_ticks as f64 * 1e6 / clock_hz.max(1) as f64, overflow());
}

/// This thread's (calls, cycles, samples) of one kind (tests: other tests' threads do not move it).
#[cfg(test)]
pub(super) fn mine_total(kind: Kind) -> (u64, u64, u64) {
    MINE.get().map_or((0, 0, 0), |slot| (
        slot.calls[kind as usize].load(Relaxed), slot.ticks[kind as usize].load(Relaxed), slot.samples[kind as usize].load(Relaxed),
    ))
}

/// Whether this thread holds a slot (tests: the stamp off claims none).
#[cfg(test)]
pub(super) fn claimed_here() -> bool { MINE.get().is_some() || TRIED.get() }
