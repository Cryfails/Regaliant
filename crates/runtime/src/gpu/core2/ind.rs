//! Core2 indirect draws read on the card (`tune core2_ind`, draft core2-step1-ind): the
//! statistics and the `core2 ind:` status line. Slice I1 counts what the planner sees; the
//! counters the later slices fill print as 0 until then.

use std::sync::atomic::{AtomicU64, Ordering};

// Counters, by index.
/// Planned indirect draws: single indexed, single non-indexed, multi.
pub(super) const I_PLAN: usize = 0;
/// Of them, readable by the card (the packet names no SGPR to fill).
pub(super) const I_ELIGIBLE: usize = 3;
/// Horizons made at indirect draws that name SGPRs or need a draw id from memory.
pub(super) const I_HORIZON: usize = 6;
// Filled by I2 to I4.
pub(crate) const I_CARD: usize = 7;
pub(crate) const I_CPU_READS: usize = 8;
pub(crate) const I_INDCPU: usize = 9;
pub(super) const I_EMPTY: usize = 10;
pub(super) const I_BARRIERS: usize = 11;
pub(super) const I_CUTS_LOST: usize = 12;
pub(super) const I_WHOLE_INDEX: usize = 13;
pub(super) const I_CHECKED: usize = 14;
pub(super) const I_PAST_INDEX: usize = 15;
pub(super) const I_LATCHES: usize = 16;
// IndCpu sub-reasons (draft 4.2): 8-bit indices or none, INDEX_BUFFER_SIZE 0, a record or index
// buffer outside the mirror span, a diagnostic mode on, SGPRs named, a count from memory that
// needs a draw id, and the executor cannot (no draw parameters, a program that needs the word).
pub(crate) const I_SUB: usize = 17;
pub(crate) const S_8BIT: usize = 0;
pub(crate) const S_INDEX0: usize = 1;
pub(crate) const S_SPAN: usize = 2;
pub(crate) const S_DIAG: usize = 3;
pub(crate) const S_SGPR: usize = 4;
pub(crate) const S_COUNTMEM: usize = 5;
pub(crate) const S_UNSUPPORTED: usize = 6;
const N: usize = 24;

static CNT: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

pub(crate) fn count(i: usize) {
    CNT[i].fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn reset() {
    for x in CNT.iter() {
        x.store(0, Ordering::Relaxed);
    }
}

fn c(i: usize) -> u64 {
    CNT[i].load(Ordering::Relaxed)
}

/// The `core2 ind:` line (empty while `core2_ind` is 0 and nothing was counted).
pub fn report(flips: f64) -> String {
    let mode = super::super::tune::core2_ind();
    if mode == 0 && CNT.iter().all(|x| x.load(Ordering::Relaxed) == 0) {
        return String::new();
    }
    let per = |i: usize| c(i) as f64 / flips;
    format!(
        "    core2 ind: mode {mode}; a flip: planned indirect draws single indexed {:.1}, non-indexed {:.1}, multi {:.1}, readable by the card {:.1} / {:.1} / {:.1}; horizons at indirect draws {:.2}; on the card {:.1}; CPU record reads {:.1}; IndCpu give-backs {:.2}; empty records recorded {:.1}; barriers added {:.1}; seamless cuts lost {:.1}; whole-index placements {:.1}; IndCpu by reason: 8-bit {:.2}, index size 0 {:.2}, outside the mirror {:.2}, diagnostics {:.2}, SGPRs {:.2}, count from memory with draw id {:.2}, executor cannot {:.2}; mode 2: records checked {:.1}, past their index buffer {}, latches {}\n",
        per(I_PLAN),
        per(I_PLAN + 1),
        per(I_PLAN + 2),
        per(I_ELIGIBLE),
        per(I_ELIGIBLE + 1),
        per(I_ELIGIBLE + 2),
        per(I_HORIZON),
        per(I_CARD),
        per(I_CPU_READS),
        per(I_INDCPU),
        per(I_EMPTY),
        per(I_BARRIERS),
        per(I_CUTS_LOST),
        per(I_WHOLE_INDEX),
        per(I_SUB),
        per(I_SUB + 1),
        per(I_SUB + 2),
        per(I_SUB + 3),
        per(I_SUB + 4),
        per(I_SUB + 5),
        per(I_SUB + 6),
        per(I_CHECKED),
        c(I_PAST_INDEX),
        c(I_LATCHES)
    )
}
