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
    "seal_submit", "origin_receipt", "packet_receipt", "binding_receipt", "batch_receipt",
    "comparison", "family_decode", "flip_accept", "flip_cut", "flip_presented", "flip_shown",
];
pub(super) const FIELDS: usize = 2 * NAMES.len();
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
        let _ = writeln!(out,
            "NPASS COST label={label} group={name} hits={hits} ticks={ticks} per_flip_us={per_flip:.3} pair_ticks_per_hit={pair_ticks:.3} cut={cut}");
    }
}
