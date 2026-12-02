use std::cell::Cell;
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::report::timing_armed;
use crate::gpu::flightrec::{frequency_hz, now};

#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum Group {
    WalkEntry,
    WalkExit,
    Lifecycle,
    PayloadReceipt,
    SubmitReceipt,
    SealSubmit,
    OriginReceipt,
    PacketReceipt,
    IssueReceipt,
    BindingReceipt,
    BatchReceipt,
    Comparison,
    FamilyDecode,
    FlipAccept,
    FlipCut,
    FlipPresented,
    FlipShown,
}

const NAMES: [&str; Group::FlipShown as usize + 1] = [
    "walk_entry", "walk_exit", "lifecycle", "payload_receipt", "submit_receipt",
    "seal_submit", "origin_receipt", "packet_receipt", "issue_receipt", "binding_receipt", "batch_receipt",
    "comparison", "family_decode", "flip_accept", "flip_cut", "flip_presented", "flip_shown",
];
const READ_BASE: usize = 2 * NAMES.len();
const EXIT_BASE: usize = READ_BASE + 6;
const DATA_BASE: usize = EXIT_BASE + 4;
pub(super) const FIELDS: usize = DATA_BASE + 3;
static TOTALS: [AtomicU64; FIELDS] = [const { AtomicU64::new(0) }; FIELDS];

pub(crate) struct TickPair {
    group: Group,
    start: u64,
}

impl TickPair {
    #[inline]
    pub(crate) fn start(group: Group) -> Option<Self> {
        timing_armed().then(|| Self { group, start: now() })
    }
}

impl Drop for TickPair {
    fn drop(&mut self) {
        let elapsed = now().saturating_sub(self.start);
        let field = 2 * self.group as usize;
        TOTALS[field].fetch_add(1, Relaxed);
        TOTALS[field + 1].fetch_add(elapsed, Relaxed);
    }
}

/// Keep one hook's read costs local until the callback returns.
pub(super) struct ReadMeter {
    field: usize,
    totals: Cell<(u64, u64)>,
}

impl ReadMeter {
    pub(super) fn new(group: Group) -> Self {
        let field = match group {
            Group::WalkEntry => READ_BASE,
            Group::WalkExit => READ_BASE + 2,
            Group::SealSubmit => READ_BASE + 4,
            _ => unreachable!(),
        };
        Self { field, totals: Cell::new((0, 0)) }
    }

    pub(super) fn measure<T>(&self, read: impl FnOnce() -> T) -> T {
        let start = now();
        let result = read();
        let ticks = now().saturating_sub(start);
        let (reads, sum) = self.totals.get();
        self.totals.set((reads + 1, sum + ticks));
        result
    }
}

impl Drop for ReadMeter {
    fn drop(&mut self) {
        let (reads, ticks) = self.totals.get();
        if reads != 0 {
            TOTALS[self.field].fetch_add(reads, Relaxed);
            TOTALS[self.field + 1].fetch_add(ticks, Relaxed);
        }
    }
}

#[repr(usize)]
#[derive(Clone, Copy)]
pub(super) enum ExitPhase {
    Match,
    Inputs,
    Writers,
    Publish,
}

pub(super) struct ExitMeter(ExitPhase, u64);

impl ExitMeter {
    pub(super) fn start(phase: ExitPhase, timed: bool) -> Option<Self> {
        timed.then(|| Self(phase, now()))
    }
}

impl Drop for ExitMeter {
    fn drop(&mut self) {
        TOTALS[EXIT_BASE + self.0 as usize].fetch_add(now().saturating_sub(self.1), Relaxed);
    }
}

pub(super) fn note_submitted_data(bytes: u64, ranges: u64, skipped: u64) {
    TOTALS[DATA_BASE].fetch_add(bytes, Relaxed);
    TOTALS[DATA_BASE + 1].fetch_add(ranges, Relaxed);
    if skipped != 0 {
        TOTALS[DATA_BASE + 2].fetch_add(skipped, Relaxed);
    }
}

pub(super) fn capture() -> [u64; FIELDS] {
    std::array::from_fn(|i| TOTALS[i].load(Relaxed))
}

pub(super) fn pair_ticks_per_hit() -> f64 {
    const PAIRS: u32 = 256;
    let start = now();
    for _ in 0..PAIRS {
        std::hint::black_box(0u64);
        std::hint::black_box(0u64);
    }
    let empty = now().saturating_sub(start);
    let start = now();
    for _ in 0..PAIRS {
        std::hint::black_box(now());
        std::hint::black_box(now());
    }
    now().saturating_sub(start).saturating_sub(empty) as f64 / f64::from(PAIRS)
}

pub(super) fn render(
    out: &mut String, label: &str, flips: usize, pair_ticks: f64,
    delta: impl Fn(usize) -> Option<u64>,
) {
    for (i, name) in NAMES.iter().enumerate() {
        let pair = delta(2 * i).zip(delta(2 * i + 1)).filter(|_| flips != 0);
        let (hits, ticks) = pair.unwrap_or_default();
        let per_flip = if flips != 0 {
            ticks as f64 * 1_000_000.0 / frequency_hz() as f64 / flips as f64
        } else {
            0.0
        };
        let cut = u8::from(pair.is_some());
        let _ = write!(out,
            "NPASS COST label={label} group={name} hits={hits} ticks={ticks} per_flip_us={per_flip:.3} pair_ticks_per_hit={pair_ticks:.3} cut={cut}");
        if i <= Group::WalkExit as usize {
            let reads = delta(READ_BASE + 2 * i).unwrap_or(0);
            let read_ticks = delta(READ_BASE + 2 * i + 1).unwrap_or(0);
            let _ = write!(out, " reads={reads} read_ticks={read_ticks}");
        }
        if i == Group::SealSubmit as usize {
            let reads = delta(READ_BASE + 4).unwrap_or(0);
            let read_ticks = delta(READ_BASE + 5).unwrap_or(0);
            let bytes = delta(DATA_BASE).unwrap_or(0);
            let ranges = delta(DATA_BASE + 1).unwrap_or(0);
            let skipped = delta(DATA_BASE + 2).unwrap_or(0);
            let _ = write!(out, " reads={reads} read_ticks={read_ticks} class2_bytes={bytes} class2_ranges={ranges} class2_skipped={skipped}");
        }
        if i == Group::WalkExit as usize {
            for (j, key) in ["match_ticks", "input_ticks", "writer_ticks", "publish_ticks"].iter().enumerate() {
                let _ = write!(out, " {key}={}", delta(EXIT_BASE + j).unwrap_or(0));
            }
        }
        out.push('\n');
    }
}
