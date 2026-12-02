//! The committer (on gpu-gfx): it takes the planner's pieces in order. A piece a recorder
//! recorded is checked and pushed (its batches go to the queue in stream order); the rest the
//! committer records itself with the full command processor. Each piece is checked first against
//! what the planner walked: its command words, the indirect buffer packets before it, the words
//! the walk read, and the state it was planned to start from (the state a recorder's piece left
//! is adopted, so the next piece's check holds). A miss makes the committer run the rest of the
//! submission itself (a horizon) and the planner starts again from its true state.
//!
//! Where a recorder stopped, the committer pushes what it recorded and records the rest of the
//! piece itself, from the state the recorder left.

use super::piece::*;
use super::planner::{self, Take};
use super::recorder::RecOut;
use super::sets::{Actions, ReadSet, Rerecord};
use super::versions::{Match, VersionTable, WLog};
use super::super::exec::{self, Who};
use super::oth;
use super::sub;
use super::{po_add, PO_ABSORB, PO_ACTIONS, PO_ADD_RUN, PO_DROP_OUT, PO_GIVEBACK, PO_PRUNE, PO_RUNX, PO_SUB, PO_SUBMIT, PO_WAITS, PH_CHECK, PH_PUSH, PH_RESULT, PH_RUN, PH_TAKE, PH_TOTAL, ph_add, tsc, C_CM_CMDS, C_CM_HORIZON_RUNS, C_CM_NS, C_CM_PIECES, C_CM_WAIT_NS, C_MISS_CHAIN, C_MISS_HASH, C_MISS_LOST, C_MISS_ORDER, C_MISS_READS, C_MISS_STATE, C_REC_CMDS, C_REC_NONE, C_REC_PART, C_REC_PIECES, C_REC_WHOLE, C_RESTARTS, add, count, giveback};
use super::super::cp::Cp;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

/// State differences logged.
static LOGGED: AtomicU32 = AtomicU32::new(0);

// Y.4 counters: the state check by part (hash, chain, walk reads, state diff; TSC cycles), and the
// `core2_submit` calls with those that found the committer's open batch empty.
static SC_CYCLES: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
static SUBMIT_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Pieces where the two state comparisons disagreed (`tune core2_scheck` 3).
static SC_DISAGREE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SUBMIT_EMPTY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// TSC cycles spent in `core2_submit` calls on an empty open batch (K6, `tune core2_pcount` 1).
static SUBMIT_EMPTY_CYC: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Lane SCK2 (`tune core2_scheck` 4 and up): counters of the walk reads the state check re-reads. Counts
/// and TSC cycles only; they decide nothing. Indexes into `SW`.
const SW_PASSES: usize = 0;
const SW_WORDS: usize = 1;
const SW_RUNS: usize = 2;
const SW_LINES: usize = 3;
const SW_MAX: usize = 4;
/// Passes by words: under 64, 64 to 255, 256 to 1023, 1024 and up (four slots).
const SW_BUCKET: usize = 5;
const SW_DUP_RUNS: usize = 9;
const SW_DUP_WORDS: usize = 10;
/// The flat path by part: build, pass, compare (cycles).
const SW_FLAT: usize = 11;
/// The run path by part: pass, compare (cycles).
const SW_RUN: usize = 14;
/// Runs read from an address that is not 4-aligned (expected 0).
const SW_UNAL: usize = 16;
/// The check mode (level 6): pieces compared, pieces where the two verdicts differ, planted misses, planted
/// misses found.
const SW_CMPD: usize = 17;
const SW_DIS: usize = 18;
const SW_PLANT: usize = 19;
const SW_CAUGHT: usize = 20;
const SW_N: usize = 21;
static SW: [std::sync::atomic::AtomicU64; SW_N] = [const { std::sync::atomic::AtomicU64::new(0) }; SW_N];
/// What the planner read, by the packet that read it (context, sh, uconfig, other): packets in slots 0 to 3,
/// words in slots 4 to 7.
static SW_PLAN: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// A run of the run path was not 4-aligned (`Cp::core2_runs_differ`).
pub(crate) fn sw_unaligned() {
    SW[SW_UNAL].fetch_add(1, Ordering::Relaxed);
}

/// The planner read `words` words in one packet of kind `kind` (`Cp::core2_walk_read_kind`).
pub(super) fn sw_plan(kind: usize, words: usize) {
    SW_PLAN[kind].fetch_add(1, Ordering::Relaxed);
    SW_PLAN[4 + kind].fetch_add(words as u64, Ordering::Relaxed);
}

/// The reads of a piece as runs of next-word addresses: (address, first index in the values, words), and
/// the values.
fn sw_runs_of(reads: &[WalkRead]) -> (Vec<(u64, u32, u32)>, Vec<u32>) {
    let mut runs: Vec<(u64, u32, u32)> = Vec::new();
    let mut vals: Vec<u32> = Vec::with_capacity(reads.len());
    for r in reads {
        if runs.last().is_some_and(|x| x.0 + 4 * x.2 as u64 == r.addr) {
            if let Some(x) = runs.last_mut() {
                x.2 += 1;
            }
        } else {
            runs.push((r.addr, vals.len() as u32, 1));
        }
        vals.push(r.value);
    }
    (runs, vals)
}

/// One pass of a piece: its runs and words, cache lines, size class, duplicate runs.
fn sw_count(runs: &[(u64, u32, u32)], vals: &[u32]) {
    let words = vals.len() as u64;
    if words == 0 {
        return;
    }
    let mut lines = 0u64;
    for &(a, _, n) in runs {
        lines += ((a + 4 * n as u64 - 1) >> 6) - (a >> 6) + 1;
    }
    SW[SW_PASSES].fetch_add(1, Ordering::Relaxed);
    SW[SW_WORDS].fetch_add(words, Ordering::Relaxed);
    SW[SW_RUNS].fetch_add(runs.len() as u64, Ordering::Relaxed);
    SW[SW_LINES].fetch_add(lines, Ordering::Relaxed);
    SW[SW_MAX].fetch_max(words, Ordering::Relaxed);
    let b = match words {
        0..=63 => 0,
        64..=255 => 1,
        256..=1023 => 2,
        _ => 3,
    };
    SW[SW_BUCKET + b].fetch_add(1, Ordering::Relaxed);
    // (Duplicate runs: the same address, words and values as an earlier run of the piece. Sorted by address and words; no hash set.)
    let mut idx: Vec<u32> = (0..runs.len() as u32).collect();
    idx.sort_unstable_by_key(|&i| (runs[i as usize].0, runs[i as usize].2));
    let (mut dr, mut dw) = (0u64, 0u64);
    for k in 1..idx.len() {
        let (a, f, n) = runs[idx[k] as usize];
        let mut j = k;
        while j > 0 {
            j -= 1;
            let (a2, f2, n2) = runs[idx[j] as usize];
            if a2 != a || n2 != n {
                break;
            }
            if vals[f as usize..(f + n) as usize] == vals[f2 as usize..(f2 + n2) as usize] {
                dr += 1;
                dw += n as u64;
                break;
            }
        }
    }
    SW[SW_DUP_RUNS].fetch_add(dr, Ordering::Relaxed);
    SW[SW_DUP_WORDS].fetch_add(dw, Ordering::Relaxed);
}

/// The check mode text of the `core2` line (lane SCK2, `tune core2_scheck` 6): empty while the level is not 6
/// and nothing counted.
pub fn walk_check_report(flips: f64) -> String {
    let c = |i: usize| SW[i].load(Ordering::Relaxed) as f64 / flips;
    let any = (SW_CMPD..=SW_CAUGHT).any(|i| SW[i].load(Ordering::Relaxed) != 0);
    if super::super::tune::core2_scheck() != 6 && !any {
        return String::new();
    }
    format!(
        "walk reads level 6: compared a flip {:.1}, disagreements a flip {:.2}, planted a flip {:.1}, caught a flip {:.1}",
        c(SW_CMPD),
        c(SW_DIS),
        c(SW_PLANT),
        c(SW_CAUGHT)
    )
}

/// The walk-read text of the `core2` line (lane SCK2): empty while `core2_scheck` is under 4 and nothing counted.
pub fn walk_report(flips: f64, hz: f64) -> String {
    let c = |i: usize| SW[i].load(Ordering::Relaxed) as f64;
    let any = SW.iter().any(|x| x.load(Ordering::Relaxed) != 0) || SW_PLAN.iter().any(|x| x.load(Ordering::Relaxed) != 0);
    if super::super::tune::core2_scheck() < 4 && !any {
        return String::new();
    }
    let ms = |i: usize| c(i) * 1e3 / hz / flips;
    let p = |i: usize| SW_PLAN[i].load(Ordering::Relaxed) as f64 / flips;
    let passes = c(SW_PASSES);
    format!(
        "walk reads (tune core2_scheck 4+): passes a flip {:.1}, words a flip {:.0} ({:.0} bytes), runs a flip {:.1}, cache lines a flip {:.0}, words per pass mean {:.1} and largest {:.0}, passes by words <64 {:.1} / 64-255 {:.1} / 256-1023 {:.1} / 1024+ {:.1}, duplicate runs a flip {:.1} (words {:.0}); words by packet a flip (planned): context {:.0} ({:.1} packets), sh {:.0} ({:.1}), uconfig {:.0} ({:.1}), other {:.0} ({:.1}); flat path ms a flip: build {:.3}, pass {:.3}, compare {:.3}; run path ms a flip: pass {:.3}, compare {:.3}; unaligned runs a flip {:.2}",
        passes / flips,
        c(SW_WORDS) / flips,
        c(SW_WORDS) * 4.0 / flips,
        c(SW_RUNS) / flips,
        c(SW_LINES) / flips,
        if passes > 0.0 { c(SW_WORDS) / passes } else { 0.0 },
        c(SW_MAX),
        c(SW_BUCKET) / flips,
        c(SW_BUCKET + 1) / flips,
        c(SW_BUCKET + 2) / flips,
        c(SW_BUCKET + 3) / flips,
        c(SW_DUP_RUNS) / flips,
        c(SW_DUP_WORDS) / flips,
        p(4),
        p(0),
        p(5),
        p(1),
        p(6),
        p(2),
        p(7),
        p(3),
        ms(SW_FLAT),
        ms(SW_FLAT + 1),
        ms(SW_FLAT + 2),
        ms(SW_RUN),
        ms(SW_RUN + 1),
        c(SW_UNAL) / flips
    )
}

/// Lane C42 (`tune core2_c42` 1): the committer thread's batch-slot waits (ns, count). Pairs 0 to 3: in
/// `run_piece` by source (own pieces, unreached, give-back rests, re-records); pair 4: elsewhere (check 0
/// submit, push, buffer end, horizon, fallback). Pairs 5 and 6: the segment loop's committer-packet runs and
/// its pushes (`segment::commit`).
static C42: [std::sync::atomic::AtomicU64; 14] = [const { std::sync::atomic::AtomicU64::new(0) }; 14];
const C42_OWN: usize = 0;
const C42_UNREACHED: usize = 1;
pub(super) const C42_REST: usize = 2;
pub(super) const C42_RERECORD: usize = 3;
pub(super) const C42_ELSE: usize = 4;
pub(super) const C42_SEG_RUN: usize = 5;
pub(super) const C42_SEG_PUSH: usize = 6;

/// The thread's slot wait total now, or zeros while the tune is 0.
#[inline]
pub(super) fn c42_mark() -> (u64, u64) {
    if super::super::tune::core2_c42() != 0 { exec::c42_slot() } else { (0, 0) }
}

/// Adds what this thread waited since `m0` to pair `i`.
#[inline]
pub(super) fn c42_add(i: usize, m0: (u64, u64)) {
    if super::super::tune::core2_c42() == 0 {
        return;
    }
    let (n, k) = exec::c42_slot();
    if k != m0.1 {
        C42[2 * i].fetch_add(n.wrapping_sub(m0.0), Ordering::Relaxed);
        C42[2 * i + 1].fetch_add(k.wrapping_sub(m0.1), Ordering::Relaxed);
    }
}

/// The `core2` line part of lane C42. Empty while `core2_c42` is 0 and nothing counted.
pub fn c42_report(flips: f64) -> String {
    let c = |i: usize| C42[i].load(Ordering::Relaxed);
    if super::super::tune::core2_c42() == 0 && (0..14).all(|i| c(i) == 0) {
        return String::new();
    }
    let ms = |p: usize| c(2 * p) as f64 / 1e6 / flips;
    let run = ms(C42_OWN) + ms(C42_UNREACHED) + ms(C42_REST) + ms(C42_RERECORD) + ms(C42_SEG_RUN) + ms(C42_SEG_PUSH);
    let waits = (0..7).map(|p| c(2 * p + 1)).sum::<u64>() as f64 / flips;
    let closed = SUBMIT_CALLS.load(Ordering::Relaxed).saturating_sub(SUBMIT_EMPTY.load(Ordering::Relaxed)) as f64 / flips;
    let holder = exec::c42x_report(flips, super::super::tune::core2_c42());
    let line = format!(
        "committer batch-slot waits ms a flip (tune core2_c42 {}): in run {:.2} (own pieces {:.2}, unreached {:.2}, give-back rests {:.2}, re-records {:.2}, segment runs {:.2}, segment pushes {:.2}), elsewhere {:.2}; waits a flip {:.1}; batches the committer closed a flip {:.1}",
        super::super::tune::core2_c42(),
        run,
        ms(C42_OWN),
        ms(C42_UNREACHED),
        ms(C42_REST),
        ms(C42_RERECORD),
        ms(C42_SEG_RUN),
        ms(C42_SEG_PUSH),
        ms(C42_ELSE),
        waits,
        closed
    );
    if holder.is_empty() { line } else { format!("{line}; {holder}") }
}

/// Lane PUSH (`tune core2_push` 1 and up, counting): the committer's push phase by part (TSC cycles), and the
/// pre-resolve batch-slot waits. Parts: deps, pre-resolve record, pre-resolve submit, forward publish,
/// `push_packed`, adopt; then pieces pushed, pre-resolves, slot wait ns, slot waits.
static PU: [std::sync::atomic::AtomicU64; 11] = [const { std::sync::atomic::AtomicU64::new(0) }; 11];
const PU_DEPS: usize = 0;
const PU_PREREC: usize = 1;
const PU_PRESUB: usize = 2;
const PU_FWD: usize = 3;
const PU_PP: usize = 4;
const PU_ADOPT: usize = 5;
const PU_PIECES: usize = 6;
const PU_PRES: usize = 7;
const PU_WAIT_NS: usize = 8;
const PU_WAIT_N: usize = 9;
/// Segments pushed by the segment loop (a mixed piece counts once in `PU_PIECES`, its segments here).
const PU_SEGS: usize = 10;

/// Lane PUSH: a mixed piece's `n` segments were pushed by the segment loop (`segment::commit`).
#[inline]
pub(super) fn pu_segs(n: u64) {
    if n != 0 && super::super::tune::core2_push() != 0 {
        PU[PU_PIECES].fetch_add(1, Ordering::Relaxed);
        PU[PU_SEGS].fetch_add(n, Ordering::Relaxed);
    }
}

/// Adds the cycles since `*mark` to push part `i` and moves the mark to now.
#[inline]
fn pu_part(i: usize, mark: &mut u64) {
    let t = tsc();
    PU[i].fetch_add(t.wrapping_sub(*mark), Ordering::Relaxed);
    *mark = t;
}

/// Lane PUSH for the `core2` line. Empty while `core2_push` is 0 and nothing was counted.
pub fn push_report(flips: f64, hz: f64) -> String {
    let c = |i: usize| PU[i].load(Ordering::Relaxed);
    let s = exec::push_split();
    let lvl = super::super::tune::core2_push();
    if lvl == 0 && (0..11).all(|i| c(i) == 0) && s.iter().all(|&v| v == 0) {
        return String::new();
    }
    let ms = |cyc: u64| cyc as f64 * 1e3 / hz / flips;
    let per = |n: u64| n as f64 / flips;
    let mut line = format!(
        "push ms a flip by part (tune core2_push {}): deps {:.3}, pre-resolve record {:.3}, pre-resolve submit {:.3}, forward {:.3}, push_packed {:.3} (push_batch {:.3}, batch notes {:.3}, mailbox {:.3}), adopt {:.3}; pre-resolve slot waits ms a flip {:.3} in {:.1} waits; pieces pushed a flip {:.1}, segments pushed a flip {:.1}, batches pushed a flip {:.1} (pieces with 1 batch {:.1}, 2 {:.1}, 3-4 {:.1}, 5+ {:.1}); pre-resolves a flip {:.1}",
        lvl,
        ms(c(PU_DEPS)),
        ms(c(PU_PREREC)),
        ms(c(PU_PRESUB)),
        ms(c(PU_FWD)),
        ms(c(PU_PP)),
        ms(s[exec::PS_PB]),
        ms(s[exec::PS_NOTE]),
        ms(s[exec::PS_MAIL]),
        ms(c(PU_ADOPT)),
        c(PU_WAIT_NS) as f64 / 1e6 / flips,
        per(c(PU_WAIT_N)),
        per(c(PU_PIECES)),
        per(c(PU_SEGS)),
        per(s[exec::PS_BATCHES]),
        per(s[exec::PS_H1]),
        per(s[exec::PS_H2]),
        per(s[exec::PS_H34]),
        per(s[exec::PS_H5]),
        per(c(PU_PRES))
    );
    if lvl == 2 || lvl == 4 || s[exec::PS_SIDE_MADE] != 0 || s[exec::PS_SIDE_WAIT_N] != 0 || s[exec::PS_SIDE_REFUSED] != 0 {
        line.push_str(&format!(
            "; side slots made {}, side slot waits ms a flip {:.3} in {:.1}, refused {}",
            s[exec::PS_SIDE_MADE],
            s[exec::PS_SIDE_WAIT_NS] as f64 / 1e6 / flips,
            per(s[exec::PS_SIDE_WAIT_N]),
            s[exec::PS_SIDE_REFUSED]
        ));
    }
    if lvl == 3 || lvl == 4 || s[exec::PS_HELD] != 0 || s[exec::PS_GIVEN] != 0 {
        line.push_str(&format!("; wakes held a flip {:.1}, given {:.1}", per(s[exec::PS_HELD]), per(s[exec::PS_GIVEN])));
    }
    line
}

fn sc_add(i: usize, t0: u64) {
    SC_CYCLES[i].fetch_add(tsc().wrapping_sub(t0), Ordering::Relaxed);
}

/// Lane RCK (`tune core2_rck` 1 and up, counting): the result check by part, TSC cycles. Parts: gens and
/// 4e, 4f confirm, 4f served reads, 4g, 4h, the wide set shadow, S5 uploads, the rest.
const RC_GENS: usize = 0;
const RC_CONFIRM: usize = 1;
const RC_SERVED: usize = 2;
const RC_4G: usize = 3;
const RC_4H: usize = 4;
const RC_SHADOW: usize = 5;
const RC_UPLOADS: usize = 6;
const RC_REST: usize = 7;
/// Level 6 and up: the committer's one walk of the piece (`exec::hist_piece_walk`).
const RC_WALK: usize = 8;
static RC_PARTS: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];

/// Times the parts of `result_check`: `to` ends the current part and starts the next; the drop ends the
/// last one, so every return path adds its last part. Off (one load) while `tune core2_rck` is 0.
struct RcTimer {
    on: bool,
    part: usize,
    t: u64,
}

impl RcTimer {
    #[inline]
    fn start() -> RcTimer {
        let on = super::super::tune::core2_rck() >= 1;
        RcTimer { on, part: RC_GENS, t: if on { tsc() } else { 0 } }
    }

    #[inline]
    fn to(&mut self, next: usize) {
        if self.on {
            let t = tsc();
            RC_PARTS[self.part].fetch_add(t.wrapping_sub(self.t), Ordering::Relaxed);
            self.part = next;
            self.t = t;
        }
    }
}

impl Drop for RcTimer {
    fn drop(&mut self) {
        if self.on {
            RC_PARTS[self.part].fetch_add(tsc().wrapping_sub(self.t), Ordering::Relaxed);
        }
    }
}

/// Lane RCK for the `core2` line: the result check by part and the history walks of check 4f. Empty
/// while `core2_rck` is 0 and nothing was counted.
pub fn rck_report(flips: f64, hz: f64) -> String {
    let k = |i: usize| exec::RCK_N[i].load(Ordering::Relaxed);
    if super::super::tune::core2_rck() == 0 && RC_PARTS.iter().all(|c| c.load(Ordering::Relaxed) == 0) && (0..exec::K_N).all(|i| k(i) == 0) {
        return String::new();
    }
    let ms = |i: usize| RC_PARTS[i].load(Ordering::Relaxed) as f64 * 1e3 / hz / flips;
    let per = |i: usize| k(i) as f64 / flips;
    let mean = |a: u64, n: u64| if n == 0 { 0.0 } else { a as f64 / n as f64 };
    format!(
        "result check ms a flip by part (tune core2_rck {}): gens 4e {:.3}, 4f confirm {:.3}, 4f served {:.3}, 4g {:.3}, 4h {:.3}, shadow {:.3}, uploads {:.3}, rest {:.3}; version input walks a flip {:.1}, entries per walk {:.1}, of them at or after p0 {:.1}; served-read history passes a flip {:.1}, entries per pass {:.1}; recorder version input walks a flip {:.1}, entries per walk {:.1}, versions decided from them a flip {:.1}; level 4: compared a flip {:.1}, disagreements a flip {:.2}",
        super::super::tune::core2_rck(),
        ms(RC_GENS),
        ms(RC_CONFIRM),
        ms(RC_SERVED),
        ms(RC_4G),
        ms(RC_4H),
        ms(RC_SHADOW),
        ms(RC_UPLOADS),
        ms(RC_REST),
        k(exec::K_VIN_WALKS) as f64 / flips,
        mean(k(exec::K_VIN_ENTRIES), k(exec::K_VIN_WALKS)),
        mean(k(exec::K_VIN_AFTER), k(exec::K_VIN_WALKS)),
        k(exec::K_HE_PASSES) as f64 / flips,
        mean(k(exec::K_HE_ENTRIES), k(exec::K_HE_PASSES)),
        per(exec::K_VIN_PRE),
        mean(k(exec::K_VIN_PRE_ENTRIES), k(exec::K_VIN_PRE)),
        per(exec::K_VIN_PRE_USED),
        per(exec::K_CMP),
        per(exec::K_DIS)
    ) + &rck5_report(flips, hz)
        + &rck7_report(flips)
}

/// Lane RCK, level 7, for `rck_report`: empty below level 7 while its counters are 0.
fn rck7_report(flips: f64) -> String {
    let k = |i: usize| exec::RCK_N[i].load(Ordering::Relaxed);
    if super::super::tune::core2_rck() < 7 && k(exec::K_CMP2) == 0 && k(exec::K_DIS2) == 0 {
        return String::new();
    }
    format!("; level 7: compared a flip {:.1}, disagreements a flip {:.2}", k(exec::K_CMP2) as f64 / flips, k(exec::K_DIS2) as f64 / flips)
}

/// Lane RCK, level 5 and up, for `rck_report`: empty below level 5 while its counters are 0.
fn rck5_report(flips: f64, hz: f64) -> String {
    let k = |i: usize| exec::RCK_N[i].load(Ordering::Relaxed);
    if super::super::tune::core2_rck() < 5 && k(exec::K_FP) == 0 && k(exec::K_CW) == 0 {
        return String::new();
    }
    let mean = |a: u64, n: u64| if n == 0 { 0.0 } else { a as f64 / n as f64 };
    format!(
        "; level 5 and up: recorder passes a flip {:.1}, sets per pass {:.1}; committer piece walks a flip {:.1}, sets per walk {:.1}, entries per walk {:.1}, walk ms a flip {:.3}",
        k(exec::K_FP) as f64 / flips,
        mean(k(exec::K_FP_SETS), k(exec::K_FP)),
        k(exec::K_CW) as f64 / flips,
        mean(k(exec::K_CW_SETS), k(exec::K_CW)),
        mean(k(exec::K_CW_ENTRIES), k(exec::K_CW)),
        RC_PARTS[RC_WALK].load(Ordering::Relaxed) as f64 * 1e3 / hz / flips
    )
}

/// `profile reset`.
pub fn reset() {
    for c in SC_CYCLES.iter().chain(RC_PARTS.iter()).chain([&SUBMIT_CALLS, &SUBMIT_EMPTY, &SC_DISAGREE, &SUBMIT_EMPTY_CYC]) {
        c.store(0, Ordering::Relaxed);
    }
    for c in C42.iter().chain(PU.iter()) {
        c.store(0, Ordering::Relaxed);
    }
    exec::c42x_reset();
    exec::push_split_reset();
    for c in SW.iter().chain(SW_PLAN.iter()) {
        c.store(0, Ordering::Relaxed);
    }
}

/// K6 for the `core2` line: the time of the submits on an empty open batch (their count is in
/// `check_report`). Empty while `core2_pcount` is 0 and nothing counted.
pub fn pcount_report(flips: f64, hz: f64) -> String {
    let cyc = SUBMIT_EMPTY_CYC.load(Ordering::Relaxed);
    if super::super::tune::core2_pcount() == 0 && cyc == 0 {
        return String::new();
    }
    format!(
        "pcount core2_submit calls on an empty open batch a flip {:.1}, their ms a flip {:.3}",
        SUBMIT_EMPTY.load(Ordering::Relaxed) as f64 / flips,
        cyc as f64 * 1e3 / hz / flips
    )
}

/// The Y.4 counters of the committer for the `core2` line. `hz`: TSC cycles a second.
pub fn check_report(flips: f64, hz: f64) -> String {
    let ms = |i: usize| SC_CYCLES[i].load(Ordering::Relaxed) as f64 * 1e3 / hz / flips;
    format!(
        "state check ms a flip: hash {:.2}, chain {:.2}, walk_reads {:.2}, diff {:.2}; state check disagreements a flip {:.2} (tune core2_scheck {}); core2_submit calls a flip {:.1}, with an empty open batch {:.1}",
        ms(0),
        ms(1),
        ms(2),
        ms(3),
        SC_DISAGREE.load(Ordering::Relaxed) as f64 / flips,
        super::super::tune::core2_scheck(),
        SUBMIT_CALLS.load(Ordering::Relaxed) as f64 / flips,
        SUBMIT_EMPTY.load(Ordering::Relaxed) as f64 / flips
    )
}

/// Where the submission stands, for a fallback.
enum Pos {
    Start,
    /// Inside the top-level buffers: the piece last run.
    Mid(Arc<Piece>),
    /// This many top-level buffers are done.
    Bufs(usize),
}

pub struct Committer {
    /// The planner's generation.
    gn: u64,
    /// The planner needs a start at the next submission.
    restart: bool,
    /// The planner's versions confirmed at their pieces' commits (S3b-2).
    pub(super) vt: VersionTable,
    /// X4H: a hard-block piece was passed and no recorded piece since (counts the unclaimed command pieces
    /// behind a hard block).
    after_hard: bool,
    /// Lane OTH (`tune core2_oth` 1 or more, counting only): the committer ran commands since its last
    /// `core2_submit` of a piece's check 0.
    cmds_open: bool,
    /// Lane SUB (`tune core2_sub` 1 or more, counting only): the last thing the committer did was push a whole
    /// recorded piece that had batches; the open batch was begun by a run right after that; a run since the
    /// last check 0 had waits; the slot wait (ns, count) of the runs since the last check 0.
    pub(super) sub_whole: bool,
    sub_open_whole: bool,
    sub_waits: bool,
    sub_slot: (u64, u64),
}

/// What the committer made of a piece it ran from some packet on: its position write log and what
/// its executor made of each version at packets from there.
pub(super) struct Ran {
    pub(super) wlog: WLog,
    pub(super) m: Vec<Match>,
}

impl Committer {
    pub fn new() -> Committer {
        Committer { gn: 0, restart: true, vt: VersionTable::default(), after_hard: false, cmds_open: false, sub_whole: false, sub_open_whole: false, sub_waits: false, sub_slot: (0, 0) }
    }

    /// The command processor's state was set from a saved one: the planner's chain is wrong.
    pub fn state_jumped(&mut self) {
        oth::flush();
        self.restart = true;
    }

    /// Core2 stops (`tune core2` 0): nothing more is planned, what recorders made is given back
    /// to their slots. Recorders still recording find their piece gone and give theirs back.
    pub fn leave(&mut self) {
        super::copy::RUNNING.store(false, Ordering::Relaxed);
        super::set_ahead(false);
        oth::flush();
        planner::leave();
        self.vt = VersionTable::default();
        self.restart = true;
    }

    /// Runs title submission `index` from the planner's pieces.
    pub fn run_submission(&mut self, cp: &mut Cp, index: u64, bufs: &[(u64, u32)], at: Instant) {
        let t0 = Instant::now();
        let tc0 = tsc();
        // (Lane OTH: `tune core2_oth`, read once for the submission.)
        let lvl = oth::level();
        oth::set_on(lvl);
        if lvl >= 2 {
            oth::ensure();
        }
        let mut wait_ns = 0u64;
        cp.submitted_at = Some(at);
        cp.sub_index = index;
        super::copy::COMMIT_SUB.store(index, Ordering::Relaxed);
        super::copy::RUNNING.store(true, Ordering::Relaxed);
        cp.new_submission();
        super::super::scout::ensure_started();
        if super::super::tune::core2_rec() != 0 {
            super::recorder::ensure();
        }
        // (The write history is kept while recorders may record ahead; this thread's pushes are
        // the committer's.)
        super::set_ahead(super::super::tune::core2_rec() != 0);
        let prev_who = exec::hist_who(Who::Committer);
        let mut restarted = false;
        if self.restart {
            // (From the command processor's own state at this submission's start.)
            self.gn = planner::start(cp.walk_start(), index, bufs);
            self.restart = false;
            restarted = true;
            count(C_RESTARTS);
        } else {
            planner::offer(index, bufs);
        }
        let nbufs = bufs.len();
        let mut pos = Pos::Start;
        self.after_hard = false;
        // (`tune core2_prune` N above 0: the pieces since the last prune.)
        let mut since_prune = 0u64;
        // (`tune core2_fuse` 1, read once for the submission: one planner lock a piece. The piece done is
        // handed to the next take, which redoes, pops, finds the floor and takes the front in that lock.)
        let fuse = super::super::tune::core2_fuse() != 0;
        // (`tune core2_take` 2 and up, with `core2_fuse` 1 and `core2_wake` 1 or more, read once for the submission:
        // one lock hands out up to 16 pieces; the pieces done are passed to the next lock together.)
        let batch_on = fuse && super::super::tune::core2_take() >= 2 && super::super::tune::core2_wake() >= 1;
        let mut fz = planner::Fused::new();
        fz.k = if batch_on { 16 } else { 0 };
        if batch_on {
            fz.batch.reserve(16);
        }
        // (A floor asked for while the next piece came from the batch: whether it is the `core2_prune` 0 kind.)
        let mut floor_due: Option<bool> = None;
        let mut end_floor: Option<u64> = None;
        if lvl >= 1 {
            po_add(PO_SUB, tc0);
        }
        loop {
            fz.now = None;
            fz.floor = None;
            fz.lifted = 0;
            fz.behind = 0;
            let taken = if fuse {
                // (The floor is found only when the prune below would run, as the other way finds it.)
                let mut every0 = false;
                let mut due = false;
                if super::recording_ahead() {
                    let every = super::super::tune::core2_prune();
                    if every == 0 {
                        every0 = true;
                        due = true;
                    } else {
                        since_prune += 1;
                        if since_prune >= every {
                            since_prune = 0;
                            due = true;
                        }
                    }
                }
                // (`tune core2_take` 2: the next piece comes from the batch unless it is empty or the last piece
                // done passed a slow wait.)
                let from_batch = !fz.batch.is_empty() && fz.dones.last().is_some_and(|d| d.cause.is_none());
                if from_batch {
                    if due {
                        floor_due = Some(every0);
                        planner::note_floor_deferred();
                    }
                    planner::note_batch_piece();
                    match fz.batch.pop_front() {
                        Some((p, out, s0)) => Take::Got(p, out, s0),
                        None => Take::Lost,
                    }
                } else {
                    if !fz.batch.is_empty() {
                        let left: Vec<(u64, Option<Box<RecOut>>)> = fz.batch.drain(..).map(|(p, o, _)| (p.id, o)).collect();
                        fz.back = left;
                    }
                    if due {
                        fz.now = Some(exec::next_seq());
                        floor_due = None;
                    } else if let Some(e0) = floor_due.take() {
                        every0 = e0;
                        fz.now = Some(exec::next_seq());
                    }
                    let tt = tsc();
                    let taken = planner::take_fused(self.gn, index, restarted, &mut wait_ns, &mut fz);
                    ph_add(PH_TAKE, tt);
                    if let Some(f) = fz.floor.take() {
                        let tp = tsc();
                        if every0 {
                            exec::hist_prune(f);
                        } else {
                            exec::hist_prune_front(f);
                        }
                        po_add(PO_PRUNE, tp);
                    }
                    taken
                }
            } else {
                if super::recording_ahead() {
                    // (Entries before the oldest claim a recorder still holds are no longer needed.)
                    let tp = tsc();
                    let every = super::super::tune::core2_prune();
                    if every == 0 {
                        exec::hist_prune(planner::history_floor(exec::next_seq()));
                    } else {
                        since_prune += 1;
                        if since_prune >= every {
                            since_prune = 0;
                            exec::hist_prune_front(planner::history_floor(exec::next_seq()));
                        }
                    }
                    po_add(PO_PRUNE, tp);
                }
                let tt = tsc();
                let taken = planner::take(self.gn, index, restarted, &mut wait_ns);
                ph_add(PH_TAKE, tt);
                taken
            };
            restarted = false;
            let (p, out, s0) = match taken {
                Take::Got(p, out, s0) => (p, out, s0),
                Take::Lost | Take::Timeout => {
                    count(C_MISS_LOST);
                    self.fallback(cp, index, bufs, &pos);
                    break;
                }
            };
            let mut stop = false;
            // A blocking piece with waits a label can lift (draft 1j, counter a): what its waits are
            // now, and whether a scan lifted its hold.
            let tw = tsc();
            let lifted = if planner::lift_info_wanted(&p) {
                // (`tune core2_fuse` 1: the queue's side was read under the take's lock.)
                if fuse { planner::blocking_reached_fused(&p, fz.lifted, fz.behind) } else { planner::blocking_reached(self.gn, &p) }
            } else {
                0
            };
            let slow0 = cp.core2_slow_waits();
            po_add(PO_WAITS, tw);
            if p.sub != index {
                count(C_MISS_ORDER);
                Self::drop_out(out);
                self.fallback(cp, index, bufs, &pos);
                stop = true;
            } else {
                match p.end {
                    PieceEnd::Buffer => {
                        let tw = tsc();
                        let c42 = c42_mark();
                        cp.core2_buffer_end(p.top_buf, nbufs);
                        c42_add(C42_ELSE, c42);
                        po_add(PO_WAITS, tw);
                        let old = std::mem::replace(&mut pos, Pos::Bufs(p.top_buf + 1));
                        Self::drop_pos(old, lvl);
                    }
                    PieceEnd::Submission => stop = true,
                    PieceEnd::None => {
                        if p.kind == PieceKind::Horizon {
                            Self::drop_out(out);
                            self.horizon(cp, bufs, &p.rest, p.top_buf);
                            stop = true;
                        } else if {
                            let tk = tsc();
                            // (`tune core2_scheck` 2: the state check is for a piece with a result to push.)
                            // (Lane PASS: a piece recorded in segments has a result to push too.)
                            let push = out.as_ref().is_some_and(|o| (o.state.is_some() && o.packed.is_some()) || !o.segs.is_empty());
                            let miss = self.check(cp, &p, push);
                            ph_add(PH_CHECK, tk);
                            miss
                        } {
                            Self::drop_out(out);
                            self.horizon(cp, bufs, &p.rest, p.top_buf);
                            stop = true;
                        } else {
                            // (X4H: the unclaimed command pieces taken after a hard block, none recorded since.)
                            if out.is_some() {
                                self.after_hard = false;
                            } else if p.block && p.hard_block {
                                self.after_hard = true;
                            } else if self.after_hard && planner::claimable_shape(&p) {
                                count(super::C_BEHIND_HARD);
                                add(super::C_BEHIND_HARD_CMDS, p.cost as u64);
                            }
                            self.commit_piece(cp, &p, out, s0, nbufs);
                            let old = std::mem::replace(&mut pos, Pos::Mid(p.clone()));
                            Self::drop_pos(old, lvl);
                            if p.barrier && p.cost == 0 && !p.waits.is_empty() {
                                // (A barrier piece that passed a wait and recorded no command, counted.)
                                planner::note_barrier_wait();
                            }
                        }
                    }
                }
            }
            // A wait this piece passed that did not pass at once (blocked, 'M', 'K'): what recorders
            // took after it rested on a label that may not have been as it was then (draft 1i, support 4).
            let tw = tsc();
            let slow1 = cp.core2_slow_waits();
            let cause = (0..3).find(|&k| slow1[k] > slow0[k]);
            if fuse {
                // (The redo and the pop come with the next take; at a stop, here, with the floor for the
                // prune at the submission's end.)
                let mut woke = false;
                if batch_on && !stop && cause.is_none() && (p.barrier || p.cpk > 0) && !fz.batch.is_empty() {
                    // (A barrier or committer-packet piece with more pieces in the batch: the recorders are woken now, outside the
                    // lock, as its pop would have woken them.)
                    planner::finish_wake_now();
                    woke = true;
                }
                fz.dones.push(planner::Done { id: p.id, cause, lifted, woke });
                if stop {
                    // (Pieces of the batch not reached: given back with a slow wait, else as they were.)
                    let left: Vec<(u64, Option<Box<RecOut>>)> = fz.batch.drain(..).map(|(p, o, _)| (p.id, o)).collect();
                    let now = (super::recording_ahead() && super::super::tune::core2_prune() != 0).then(exec::next_seq);
                    end_floor = planner::finish_done(self.gn, &mut fz.dones, left, now);
                }
            } else {
                if let Some(cause) = cause {
                    planner::redo_after(self.gn, p.id, cause, lifted);
                }
                planner::finish(self.gn);
            }
            po_add(PO_WAITS, tw);
            oth::drop_piece(p, lvl);
            if stop {
                break;
            }
        }
        if super::recording_ahead() && super::super::tune::core2_prune() != 0 {
            // (`tune core2_prune`: the end of the submission.)
            let tp = tsc();
            let floor = match end_floor.take() {
                Some(f) => f,
                None => planner::history_floor(exec::next_seq()),
            };
            exec::hist_prune_front(floor);
            po_add(PO_PRUNE, tp);
        }
        let tail = if lvl >= 1 { tsc() } else { 0 };
        exec::hist_who(prev_who);
        add(C_CM_NS, t0.elapsed().as_nanos() as u64);
        add(C_CM_WAIT_NS, wait_ns);
        if lvl >= 2 {
            oth::flush();
        }
        if lvl >= 1 {
            po_add(PO_SUB, tail);
        }
        ph_add(PH_TOTAL, tc0);
    }

    /// The position the submission left is replaced: a piece it held is dropped (lane OTH counts and times it).
    fn drop_pos(old: Pos, lvl: u64) {
        if let Pos::Mid(a) = old {
            oth::drop_piece(a, lvl);
        }
    }

    /// `VersionTable::absorb`, timed as the committer's "absorb" part of "other".
    pub(super) fn absorb_t(&mut self) {
        let t = tsc();
        self.vt.absorb();
        po_add(PO_ABSORB, t);
    }

    /// A recorder's result nobody will use: its batches go back to their slots.
    fn drop_out(out: Option<Box<RecOut>>) {
        if let Some(o) = out.filter(|o| o.packed.is_some() || !o.segs.is_empty()) {
            let tg = tsc();
            o.release();
            po_add(PO_GIVEBACK, tg);
        }
    }

    /// The committer records `p` from packet `from` on with its full command processor. `stats`: the
    /// executor's entries are compared with the planner's versions and counted (agree, differ), as
    /// before S3b-2. With `tune core2_serve` 1 the run also keeps its position write log and the
    /// comparison, for the version table (`VersionTable::add_run`).
    pub(super) fn run_piece(&mut self, cp: &mut Cp, p: &Arc<Piece>, from: u64, nbufs: usize, stats: bool, src: usize) -> Ran {
        // (`tune core2_lean` bit 2: the agree and differ counting is skipped.)
        let stats = stats && super::super::tune::core2_lean() & 2 == 0;
        // (Lane OTH: `tune core2_oth`, read once for the piece. Level 1 and up: the cycles of this call outside
        // the run are `PO_RUNX`, and the committer has commands in its open batch now.)
        let lvl = oth::level();
        let trx = if lvl >= 1 { tsc() } else { 0 };
        // (Lane SUB: `tune core2_sub`, read once for the piece.)
        let sl = sub::level();
        if (lvl >= 1 || sl >= 1) && p.cost > 0 {
            self.cmds_open = true;
        }
        let (sub_e0, sub_w0) = if sl >= 1 { (cp.core2_open_empty(), exec::c42_slot()) } else { (false, (0, 0)) };
        let serve = super::super::tune::core2_serve() != 0;
        let mine = serve && p.versions.list.iter().any(|v| v.pos >= from);
        if stats {
            super::super::forward::log_begin();
            super::copy::set_current(Some(p));
        } else if mine {
            super::super::forward::log_begin();
        }
        if mine {
            super::super::forward::wlog_begin();
        }
        let tr = tsc();
        let c42 = c42_mark();
        cp.core2_run(from, ((p.to - from) / 4) as u32, p.depth, p.top_buf, nbufs);
        c42_add(src, c42);
        if sl >= 1 {
            let w1 = exec::c42_slot();
            self.sub_slot.0 += w1.0.wrapping_sub(sub_w0.0);
            self.sub_slot.1 += w1.1.wrapping_sub(sub_w0.1);
            if sub_e0 && !cp.core2_open_empty() {
                self.sub_open_whole = self.sub_whole && p.barrier && p.cost == 0;
            }
            if !p.waits.is_empty() {
                self.sub_waits = true;
            }
            self.sub_whole = false;
        }
        ph_add(PH_RUN, tr);
        let run_cyc = if lvl >= 1 { tsc().wrapping_sub(tr) } else { 0 };
        if stats {
            super::copy::set_current(None);
        }
        let wlog = if mine { super::super::forward::wlog_take() } else { Vec::new() };
        let m = if stats || mine { Self::verify_versions(p, from, super::super::forward::log_take(), stats) } else { Vec::new() };
        if lvl >= 1 {
            // (`po_add` adds now less its start: the start moved on by the run's cycles leaves the rest.)
            po_add(PO_RUNX, trx.wrapping_add(run_cyc));
        }
        Ran { wlog, m }
    }

    /// Check 0 (draft 1c): the committer's own open batch is submitted, so its writes count as pushed before
    /// what follows. `t0`: the TSC when the caller began (the empty submits' time is counted from it); `lvl`:
    /// `tune core2_oth` as the caller read it (lane OTH: the submit noted, the open commands flag cleared).
    /// True: the open batch was empty (`tune core2_lean` bit 4 then skips the call). Lane PASS: a mixed piece
    /// does this before each segment after a committer-packet run (`segment::commit`).
    ///
    /// `had` (lane SUB): Some(whether the recorded result has batches) at a piece's check 0 in
    /// `commit_piece`, counted by `sub::note_check0` at `tune core2_sub` 1 or more; from the segment loop
    /// (`seg`) the same, in the set of the segment loop (`had`: the segment, or all of them, has batches).
    pub(super) fn submit_open(&mut self, cp: &mut Cp, t0: u64, lvl: u64, had: Option<bool>, seg: bool) -> bool {
        // (Lane SUB: `tune core2_sub`, read once for the check.)
        let sl = sub::level();
        SUBMIT_CALLS.fetch_add(1, Ordering::Relaxed);
        let empty = cp.core2_open_empty();
        if empty {
            SUBMIT_EMPTY.fetch_add(1, Ordering::Relaxed);
        }
        // (`tune core2_lean` bit 4: with nothing open the call does nothing.)
        if !(empty && super::super::tune::core2_lean() & 4 != 0) {
            let c42 = c42_mark();
            if let (true, false, Some(had)) = (sl >= 1, empty, had) {
                let mix = cp.core2_open_mix();
                let parts = cp.core2_submit_split();
                c42_add(C42_ELSE, c42);
                let cyc = tsc().wrapping_sub(t0);
                sub::note_check0(seg, self.cmds_open, cyc, parts, mix, self.sub_open_whole, self.sub_waits, self.sub_slot, had);
                if lvl >= 1 {
                    oth::note_submit(self.cmds_open, cyc);
                }
            } else {
                cp.core2_submit();
                c42_add(C42_ELSE, c42);
                if lvl >= 1 && !empty {
                    oth::note_submit(self.cmds_open, tsc().wrapping_sub(t0));
                }
            }
        }
        if sl >= 1 {
            self.sub_open_whole = false;
            self.sub_waits = false;
            self.sub_slot = (0, 0);
        }
        if lvl >= 1 || sl >= 1 {
            self.cmds_open = false;
        }
        if empty && super::super::tune::core2_pcount() != 0 {
            SUBMIT_EMPTY_CYC.fetch_add(tsc().wrapping_sub(t0), Ordering::Relaxed);
        }
        empty
    }

    /// The piece passed its checks: push what a recorder made of it, and record the rest.
    fn commit_piece(&mut self, cp: &mut Cp, p: &Arc<Piece>, out: Option<Box<RecOut>>, s0: u64, nbufs: usize) {
        let lvl = oth::level();
        let serve = super::super::tune::core2_serve() != 0;
        if serve {
            // (Versions whose batches were pushed since: dated.)
            self.absorb_t();
        }
        // (Its timestamps are written: the planner did.)
        let ts = tsc();
        cp.core2_set_ts_planned(true);
        po_add(PO_ACTIONS, ts);
        let Some(out) = out else {
            let ran = self.run_piece(cp, p, p.from, nbufs, true, if planner::claimable_shape(p) { C42_UNREACHED } else { C42_OWN });
            if serve && !p.versions.list.is_empty() {
                {
                    let ta = tsc();
                    self.vt.add_run(p, p.from, &ran.m, &Arc::new(ran.wlog));
                    po_add(PO_ADD_RUN, ta);
                }
            }
            count(C_CM_PIECES);
            add(C_CM_CMDS, p.cost as u64);
            // (X4H: no recorder had it; a recorder could have recorded it, or none could.)
            add(if planner::claimable_shape(p) { super::C_SRC_UNREACHED } else { super::C_SRC_OTHER }, p.cost as u64);
            return;
        };
        // (Lane OTH, level 1 and up: the Box of the result is freed here, timed as part of `PO_DROP_OUT`.)
        let tbox = if lvl >= 1 { tsc() } else { 0 };
        let mut out = *out;
        if lvl >= 1 {
            po_add(PO_DROP_OUT, tbox);
        }
        count(C_REC_PIECES);
        if !p.versions.list.is_empty() {
            super::copy::add(super::copy::K_NOT_CHECKED, p.versions.list.len() as u64);
        }
        // (Lane PASS: a piece recorded in segments, with committer-packet runs between them.)
        if !out.segs.is_empty() {
            return super::segment::commit(self, cp, p, out, s0, nbufs);
        }
        let (Some(state), Some(mut packed)) = (out.state.take(), out.packed.take()) else {
            // (Nothing was recorded: the whole piece is the committer's.)
            count(C_REC_NONE);
            {
                let tg = tsc();
                giveback(out.why);
                po_add(PO_GIVEBACK, tg);
            }
            // (Lane fclr, `tune core2_l2n` 1, counting only: the first fast clear resolve of the committer
            // after this counts whether it finds the clear.)
            if super::super::tune::core2_l2n() != 0 && out.why.starts_with("fast clear (the current frame's") {
                exec::note_clear_resume();
            }
            let ran = self.run_piece(cp, p, p.from, nbufs, false, C42_REST);
            if serve && !p.versions.list.is_empty() {
                {
                    let ta = tsc();
                    self.vt.add_run(p, p.from, &ran.m, &Arc::new(ran.wlog));
                    po_add(PO_ADD_RUN, ta);
                }
            }
            count(C_CM_PIECES);
            add(C_CM_CMDS, p.cost as u64);
            super::giveback_cmds(out.why, p.cost as u64);
            return;
        };
        // Check 0 (draft 1c): the committer's own open batch is submitted first, so its writes count
        // as pushed after the claim. It comes first in the stream; the recorder's batches follow it.
        let tsu = tsc();
        // (Lane SUB: `tune core2_sub`, read once for the piece; whether the result has batches, for the
        // check-0 count.)
        let sl = sub::level();
        let had = packed.has_batches();
        self.submit_open(cp, tsu, lvl, Some(had), false);
        po_add(PO_SUBMIT, tsu);
        // (The recorded part: the packets before where the recorder stopped; the rest is the committer's.)
        let upto = out.stopped.unwrap_or(p.to);
        let rwlog: Arc<WLog> = Arc::new(std::mem::take(&mut out.writes.wlog));
        if serve {
            self.absorb_t();
        }
        let trc = tsc();
        let mut up_dep = 0u64;
        let ups = packed.uploads();
        let mut pre_clears: Vec<super::super::images::FastClear> = Vec::new();
        let failed = self.result_check(p, &out.reads, &rwlog, s0, upto, serve, &ups, &mut up_dep, &mut pre_clears, out.pre.as_ref(), true);
        ph_add(PH_RESULT, trc);
        if let Some(why) = failed {
            // (The result is dropped, no action applied: the committer records the whole piece.)
            super::rerecord(why);
            super::rerecord_cmds(why, p.cost as u64);
            let tg = tsc();
            super::super::exec::drop_packed(packed);
            po_add(PO_GIVEBACK, tg);
            let ran = self.run_piece(cp, p, p.from, nbufs, false, C42_RERECORD);
            if serve && !p.versions.list.is_empty() {
                {
                    let ta = tsc();
                    self.vt.add_run(p, p.from, &ran.m, &Arc::new(ran.wlog));
                    po_add(PO_ADD_RUN, ta);
                }
            }
            count(C_CM_PIECES);
            add(C_CM_CMDS, p.cost as u64);
            return;
        }
        // (S5, counting only: the uploads of the piece lie over a write through a write log, a batch
        // pushed, since the claim; `tune core2_lean` bit 2 skips it.)
        if super::super::tune::core2_lean() & 2 == 0 {
            if !ups.is_empty() {
                let mut r = super::super::ranges::Ranges::new();
                for &(_, a, e) in &ups {
                    r.insert(a, e - a);
                }
                if exec::hist_gpu_hit(&r, s0) {
                    super::up_add(super::UP_OVER_GPU, 1);
                }
            }
        }
        // The ordering the passed waits left on the committer's executor moves onto the first batch
        // pushed (a barrier piece that recorded no command left no open batch to carry it), and, while
        // the latest CP effect with a write is not done, that batch waits for it on the GPU (the cpu_fx
        // rule): the recorded batches are not ordered after it otherwise.
        let plv = super::super::tune::core2_push();
        let tpu = tsc();
        let mut pu_t = tpu;
        if packed.has_batches() {
            if packed.add_deps(cp.core2_take_deps()) {
                planner::note_deps_moved();
            }
            let fx = cp.core2_cpu_fx();
            if fx != 0 {
                packed.raise_cpu_wait(fx);
            }
            // (S5, `tune core2_up` 2: its uploads come after the other queue's unfinished writer.)
            if up_dep != 0 {
                if let Some(d) = exec::upload_deps(up_dep) {
                    if packed.add_deps(d) {
                        super::up_add(super::UP_ORDERS, 1);
                    }
                }
            }
        }
        // (Lane DCL: the clears the commit took for the piece, deferred or S4, come before its batches: recorded by the
        // committer's executor between batches and submitted alone. With none, nothing here runs.)
        if plv != 0 {
            pu_part(PU_DEPS, &mut pu_t);
            PU[PU_PIECES].fetch_add(1, Ordering::Relaxed);
        }
        // (`tune core2_push` 3 and 4: the queue wakes of this piece's batches, the pre-resolve's and the recorder's, are
        // given once, when they are all queued. Not in check mode: the batches are drained there.)
        let hold = (plv == 3 || plv == 4) && !exec::check_mode();
        if hold {
            exec::push_hold(true);
        }
        if !pre_clears.is_empty() {
            let clears = std::mem::take(&mut pre_clears);
            if plv == 0 {
                cp.core2_pre_resolve(clears);
                cp.core2_submit();
            } else {
                // (Counting: the slot waits this thread made over the pre-resolve and its submit.)
                let w0 = exec::c42_slot();
                if plv == 2 || plv == 4 {
                    cp.core2_pre_resolve_submit(clears);
                    pu_part(PU_PREREC, &mut pu_t);
                } else {
                    cp.core2_pre_resolve(clears);
                    pu_part(PU_PREREC, &mut pu_t);
                    cp.core2_submit();
                    pu_part(PU_PRESUB, &mut pu_t);
                }
                let w1 = exec::c42_slot();
                PU[PU_WAIT_NS].fetch_add(w1.0.wrapping_sub(w0.0), Ordering::Relaxed);
                PU[PU_WAIT_N].fetch_add(w1.1.wrapping_sub(w0.1), Ordering::Relaxed);
                PU[PU_PRES].fetch_add(1, Ordering::Relaxed);
            }
        }
        {
            let _who = exec::who_scope(Who::Piece(p.id));
            // The forward entries its writes ended go, before its batches are queued (`forward::
            // submitted` dates the entries the push adds; a recorder adds none).
            super::super::forward::publish_chunk(out.fwd.take(), || std::borrow::Cow::Borrowed(&out.writes.gpu), |_| 0);
            if plv != 0 {
                pu_part(PU_FWD, &mut pu_t);
            }
            let c42 = c42_mark();
            let (_, last) = super::super::exec::push_packed(packed);
            c42_add(C42_ELSE, c42);
            if hold {
                exec::push_hold(false);
            }
            if plv != 0 {
                pu_part(PU_PP, &mut pu_t);
            }
            cp.core2_adopt(&state, last);
            if plv != 0 {
                pu_part(PU_ADOPT, &mut pu_t);
            }
        }
        ph_add(PH_PUSH, tpu);
        if serve {
            // (The batches just pushed date the versions the piece made.)
            self.absorb_t();
        }
        let tac = tsc();
        Self::apply_actions(&out.reads, std::mem::take(&mut out.actions));
        po_add(PO_ACTIONS, tac);
        add(C_REC_CMDS, out.cmds);
        match out.stopped {
            None => {
                count(C_REC_WHOLE);
                if sl >= 1 {
                    self.sub_whole = had;
                }
                if serve && !p.versions.list.is_empty() {
                    let ta = tsc();
                    self.vt.publish(p, p.to, &rwlog);
                    po_add(PO_ADD_RUN, ta);
                }
            }
            Some(at) => {
                count(C_REC_PART);
                {
                    let tg = tsc();
                    giveback(out.why);
                    po_add(PO_GIVEBACK, tg);
                }
                if super::super::tune::core2_l2n() != 0 && out.why.starts_with("fast clear (the current frame's") {
                    exec::note_clear_resume();
                }
                let ran = self.run_piece(cp, p, at, nbufs, false, C42_REST);
                if serve && !p.versions.list.is_empty() {
                    // (The log of the whole piece: the recorder's writes, then the committer's.)
                    let mut all: WLog = (*rwlog).clone();
                    all.extend_from_slice(&ran.wlog);
                    let all = Arc::new(all);
                    let ta = tsc();
                    self.vt.set_log(p, at, &all);
                    self.vt.add_run(p, at, &ran.m, &all);
                    self.vt.publish(p, at, &all);
                    po_add(PO_ADD_RUN, ta);
                }
                count(C_CM_PIECES);
                add(C_CM_CMDS, (p.cost as u64).saturating_sub(out.cmds));
                super::giveback_cmds(out.why, (p.cost as u64).saturating_sub(out.cmds));
            }
        }
        // (The result, its end state and its write log are done with. Lane OTH, level 1 and up: counted and timed.)
        oth::retire_out(lvl, out, state, rwlog);
    }

    /// The planner's copy versions of a piece the committer ran from packet `from` on, against the
    /// entries its own executor made at the same dispatches (draft 5.3: a version that does not match
    /// was made from inputs that were not as the planner read them). What the executor made of each,
    /// in order; with `stats` the agreement is counted.
    fn verify_versions(p: &Piece, from: u64, log: Vec<(u64, Vec<u32>)>, stats: bool) -> Vec<Match> {
        use super::copy::{K_AGREE, K_DIFFER, K_EXEC_ONLY, K_NO_EXEC, count as kcount};
        let mut used = vec![false; log.len()];
        let mut res = Vec::new();
        for v in p.versions.list.iter().filter(|v| v.pos >= from) {
            match (0..log.len()).find(|&k| !used[k] && log[k].0 == v.dst.0 && 4 * log[k].1.len() as u64 == v.dst.1) {
                Some(k) => {
                    used[k] = true;
                    if log[k].1[..] == v.words[..] {
                        if stats {
                            kcount(K_AGREE);
                        }
                        res.push(Match::Agree);
                    } else {
                        res.push(Match::Differ);
                        if stats {
                            kcount(K_DIFFER);
                            static LOGGED: AtomicU32 = AtomicU32::new(0);
                            if LOGGED.fetch_add(1, Ordering::Relaxed) < 20 {
                                let d = log[k].1.iter().zip(v.words.iter()).position(|(a, b)| a != b).unwrap_or(0);
                                crate::info!("core2: copy version at {:#x} (dispatch {:#x}, piece {}) differs from the executor's entry at word {d}", v.dst.0, v.pos, p.id);
                            }
                        }
                    }
                }
                None => {
                    if stats {
                        kcount(K_NO_EXEC);
                    }
                    res.push(Match::NoExec);
                }
            }
        }
        if stats {
            for u in used.iter().filter(|u| !**u) {
                let _ = u;
                kcount(K_EXEC_ONLY);
            }
        }
        res
    }

    /// What the committer applies for a recorded piece after pushing its batches (draft 1c step 5):
    /// the targets it bound through the image cache's slow path, its targets' metadata claims, its
    /// own fast clears and overwrites noted (`Images::apply_held`), and its LOD bank stores, in
    /// the order a command processor would have made them.
    fn apply_actions(reads: &ReadSet, a: Actions) {
        Self::apply_actions_m(&reads.metas, a)
    }

    /// `apply_actions` with the targets' metadata claims given (a mixed piece applies the notes of its last
    /// pushed segment, which are cumulative).
    pub(super) fn apply_actions_m(metas: &[(super::super::images::ImageKey, u64, [u32; 2])], a: Actions) {
        if !(a.targets.is_empty() && metas.is_empty() && a.clears.is_empty() && a.over.is_empty() && a.stores.is_empty()) {
            super::super::images::with(|im| {
                for s in &a.targets {
                    im.bind_note(s);
                }
                for &(k, meta, clear) in metas {
                    im.claim_meta(k, meta, clear);
                }
                if !a.stores.is_empty() {
                    im.apply_stores(&a.stores);
                }
                if !a.clears.is_empty() || !a.over.is_empty() {
                    im.apply_held(&a.clears, &a.over);
                }
            });
        }
        if !a.lod.is_empty() {
            super::super::lodstats::apply_rec(&a.lod);
        }
    }

    /// The checks of draft 1c step 4 on a recorder's result that this slice has (4a tune
    /// generation, 4b mapping generation, 4e image lookups and pending image work, 4f versions, 4g CPU
    /// reads, 4h placed ranges); the first that fails. 4c and 4d come with S3b-3. `upto`: the recorder
    /// recorded the packets before it; `wlog` its position write log. S5, after 4h, the checks of the
    /// piece's uploaded ranges only (`Packed::uploads`, `tune core2_up` read once here): a page front end
    /// 4 holds now, and an unfinished writer on the other device queue (level 1 re-records; at level 2
    /// `up_dep` is raised to its batch, the caller orders the first batch after it). Lane DCL: the fast clears the
    /// committer is to record before the piece's batches (deferred clears, `tune core2_aclr` 2, and ImagePending
    /// hits resolved at commit, `tune core2_x3i` 1) are put in `pre_clears`, taken from the cache.
    /// Lane PASS: `ups` are the uploads of the recorded batches (`Packed::uploads`; a mixed piece gives those of
    /// every segment), and `take` false leaves the piece's adopted fast clears untaken (the segment loop takes
    /// each segment's own, `take_adopted_check`).
    pub(super) fn result_check(&mut self, p: &Piece, reads: &ReadSet, wlog: &Arc<WLog>, s0: u64, upto: u64, serve: bool, ups: &[(bool, u64, u64)], up_dep: &mut u64, pre_clears: &mut Vec<super::super::images::FastClear>, pre: Option<&exec::PreCheck>, take: bool) -> Option<Rerecord> {
        let mut rc = RcTimer::start();
        if reads.tune_gen != super::super::tune::generation() {
            return Some(Rerecord::TuneChanged);
        }
        if reads.map_gen != crate::mem::MAP_GEN.load(Ordering::Acquire) {
            return Some(Rerecord::MapChanged);
        }
        if reads.lookup_gen != super::super::images::LOOKUP_GEN.load(Ordering::Acquire) {
            return Some(Rerecord::ImageMap);
        }
        // (Lane fclr: the fast clears the piece adopted are pending by design; `take_adopted` checks them last.)
        let mut s4: Vec<super::super::images::ImageKey> = Vec::new();
        if !reads.image_keys.is_empty() && (if reads.adopted.is_empty() { super::super::images::pending_hit(&reads.image_keys) } else { super::super::images::pending_hit_except(&reads.image_keys, &reads.adopted) }) {
            // (Lane DCL, `tune core2_x3i` 1: the hit images the piece first used at a resolving site are resolved by the
            // committer before the piece's batches (S4); at 0 this is as it was.)
            if !(super::super::tune::core2_x3i() == 1 && Self::s4_keys(reads, &mut s4)) {
                if super::super::tune::core2_x3n() == 1 {
                    super::rr3::ip_keys(reads);
                }
                return Some(Rerecord::ImagePending);
            }
        }
        // (A target bound on metadata a fast clear is pending on under another image: the claim moves
        // that clear to this target, which the recorder could not see.)
        // (Lane fclr: the entries on the metadata the piece adopted are not elsewhere for it.)
        if reads.metas.iter().any(|&(k, meta, _)| {
            super::super::images::pending_meta_hit(meta)
                && super::super::images::with(|im| if reads.adopted.is_empty() { im.meta_pending_elsewhere(k, meta) } else { im.meta_pending_elsewhere_except(k, meta, &reads.adopted) })
        }) {
            if super::super::tune::core2_x3n() == 1 {
                super::rr3::ip_metas(reads);
            }
            return Some(Rerecord::ImagePending);
        }
        // (Lane RCK, `tune core2_rck` 6 and up: with a valid pre-check, one walk of the history from its start
        // answers the version inputs of 4f, the CPU reads of 4g and the placed ranges of 4h. Nothing is pushed
        // by the committer between the walk and those checks. The checks use it below.)
        let walk = match pre {
            Some(c) if super::super::tune::core2_rck() >= 6 && exec::hist_level() == 1 && super::super::tune::core2_prune() != 0 && (serve || reads.versions.is_empty()) && exec::hist_pre_valid(c) => {
                rc.to(RC_WALK);
                let vins = serve && !p.versions.list.is_empty() && c.vinp.len() == c.vin.len();
                let cpu = if c.hit.is_none() && !reads.cpu.is_empty() { Some((&reads.cpu, s0)) } else { None };
                let placed = if c.hit.is_none() && c.effect_done && !c.effect && !reads.placed.is_empty() { Some((&reads.placed, s0)) } else { None };
                Some(exec::hist_piece_walk(c, vins, cpu, placed))
            }
            _ => None,
        };
        // Check 4f (draft 1g): the versions the piece made are confirmed first, then each version it
        // was served passes or the piece is re-recorded.
        if serve {
            rc.to(RC_CONFIRM);
            if !p.versions.list.is_empty() {
                // (Lane RCK, `tune core2_rck` 3 and up: the recorder's walks of the version inputs, while the
                // pre-check holds, as for 4g and 4h below.)
                let vpre = match pre {
                    Some(c) if super::super::tune::core2_rck() >= 3 && super::super::tune::core2_hist() != 0 && super::super::tune::core2_prune() != 0 && exec::hist_pre_valid(c) => Some(c),
                    _ => None,
                };
                self.vt.confirm_recorded(p, upto, wlog, vpre, if vpre.is_some() { walk.as_ref().filter(|w| w.vin_on) } else { None });
            }
            rc.to(RC_SERVED);
            if !reads.versions.is_empty() {
                if let Some(why) = self.vt.check_reads(p, &reads.versions, wlog) {
                    return Some(why);
                }
                // (S3b-4: the words served from compute queues' versions, whatever `tune core2_cplan` is
                // now: a switch turned off with such reads in flight still checks them.)
                if reads.versions.iter().any(|r| r.foreign.is_some()) {
                    if let Some(why) = super::cplan::check_foreign(&reads.versions) {
                        return Some(why);
                    }
                }
            }
        } else if !reads.versions.is_empty() {
            return Some(Rerecord::VersionRefused);
        }
        // (`tune core2_hist` (C3b): a recorder ran 4g and 4h over this read set when it was done, and saw the
        // history to a count. What it saw is not walked again: only the entries pushed after it. The check
        // stands only while the history loses entries from its front (`tune core2_prune` above 0) and has
        // not been pruned by `retain` or cleared since. Level 2 walks both ways, the old verdict stands, and
        // the pieces they disagree on are counted. Lane HFM: level 3 runs as 1 and 4 as 2, the walkers reading the
        // write log marks with the history lock held.)
        rc.to(RC_4G);
        let lvl = exec::hist_level();
        let pre = match pre {
            Some(c) if lvl != 0 && super::super::tune::core2_prune() != 0 && exec::hist_pre_valid(c) => {
                exec::c3b_add(exec::B_USED, 1);
                Some(c)
            }
            Some(_) => {
                exec::c3b_add(exec::B_IGNORED, 1);
                None
            }
            None => None,
        };
        let found_g = match pre {
            Some(c) if lvl < 2 => match &walk {
                Some(w) if w.cpu_on => c.hit.or(w.cpu),
                _ => c.hit.or_else(|| exec::hist_hit_from(&reads.cpu, s0, c.start)),
            },
            Some(c) => {
                let old = exec::hist_hit(&reads.cpu, s0);
                let new = c.hit.or_else(|| exec::hist_hit_from(&reads.cpu, s0, c.start));
                exec::c3b_add(exec::B_CMP, 1);
                if old.is_some() != new.is_some() {
                    exec::c3b_add(exec::B_DIS_G, 1);
                }
                old
            }
            None => exec::hist_hit(&reads.cpu, s0),
        };
        // (Lane X3S, `tune core2_x3s` 1: a hit only over the committer's immediate CP writes, whose bytes the
        // snapshot copies of the piece lacked, is mended by writing them into the copies. Then no hit.)
        let found_g = if found_g.is_some() && super::rr3::x3s_check(reads, s0) { None } else { found_g };
        if let Some(h) = found_g {
            super::hit(h.who, p.id, h.bytes, super::copy::is_copy_dst(h.at, h.len), super::cplan::is_dst(h.at, h.len));
            // (Counting only: a hit that is gone once every range served from a version is taken out
            // of the CPU reads was a served word still in the read set.)
            if !reads.versions.is_empty() {
                let mut left = reads.cpu.clone();
                for v in &reads.versions {
                    for (a, n) in v.ranges.iter() {
                        left.remove(a, n);
                    }
                }
                if exec::hist_hit(&left, s0).is_none() {
                    super::count_cd_served();
                }
            }
            if super::super::tune::core2_x3n() == 1 {
                super::rr3::cd_split(reads, &h, s0);
            }
            return Some(Rerecord::CardData);
        }
        rc.to(RC_4H);
        let found_h = match pre {
            Some(c) if c.effect_done && lvl < 2 => match &walk {
                Some(w) if w.placed_on => c.effect || w.placed,
                _ => c.effect || exec::hist_effect_hit_from(&reads.placed, s0, c.start),
            },
            Some(c) if c.effect_done => {
                let old = exec::hist_effect_hit(&reads.placed, s0);
                let new = c.effect || exec::hist_effect_hit_from(&reads.placed, s0, c.start);
                exec::c3b_add(exec::B_CMP, 1);
                if old != new {
                    exec::c3b_add(exec::B_DIS_H, 1);
                }
                old
            }
            _ => exec::hist_effect_hit(&reads.placed, s0),
        };
        if found_h {
            Self::effect_hit_count(&reads.placed, s0, ups);
            if super::super::tune::core2_x3n() == 1 {
                super::rr3::efx_split(reads, s0);
            }
            return Some(Rerecord::EffectOverlap);
        }
        rc.to(RC_SHADOW);
        // (Counting, `core2_x3n` 1 and `core2_x3p` 1: the old wide set tested on a piece with no hit.)
        // (Lane RCK, `tune core2_rck` 2 and up: not made. It only counts and decides nothing.)
        if super::super::tune::core2_x3n() == 1 && super::super::tune::core2_x3p() == 1 && super::super::tune::core2_rck() < 2 {
            super::rr3::efx_shadow(reads, s0);
        }
        rc.to(RC_UPLOADS);
        let level = super::super::tune::core2_up();
        if level != 0 {
            if ups.iter().any(|&(_, a, e)| super::super::fe2::c4_any_held(a, e)) {
                return Some(Rerecord::UploadHeld);
            }
            for &(on_c, a, e) in ups {
                if let Some(s) = exec::upload_other_queue(on_c, a, e) {
                    // (Level 2 orders a main-queue batch after the compute writer; any other case, and
                    // a push that would not apply the order, re-records.)
                    if level >= 2 && !on_c && exec::upload_deps(s).is_some() {
                        *up_dep = (*up_dep).max(s);
                    } else {
                        return Some(Rerecord::UploadOtherQueue);
                    }
                }
            }
        }
        rc.to(RC_REST);
        // (Lane fclr, `tune core2_l2n` 1, counting only: a block copy or depth copy is pending for the images
        // of a piece that passed every check. Nothing here checks it; `MISSED_COPY`.)
        if super::super::tune::core2_l2n() != 0 && !reads.image_keys.is_empty() {
            let depth = super::super::tune::depth_views();
            let keys = &reads.image_keys;
            if super::super::images::with(|im| !im.block_copies(keys).is_empty() || (depth && !im.depth_copies(keys).is_empty())) {
                exec::fclr_add(exec::FC_MISSED_COPY, 1);
            }
        }
        // (Lane fclr, `tune core2_aclr` 1, last, so that nothing can fail after it: the fast clears the piece
        // adopted are checked as adopted and taken under one lock; else the piece is recorded again.)
        // (Lane PASS: `take` false, a mixed piece: its segments' plain adopted clears are taken one segment at a time
        // by the segment loop, `take_adopted_check`. Its deferred clears and S4 keys (lane DCL) are taken here for the
        // whole piece, with none of the plain ones, and go to `pre_clears`: the loop records them before its first
        // segment's batches, as `commit_piece` does before the piece's.)
        if !take && reads.defer.is_empty() && s4.is_empty() {
            return None;
        }
        if !take && reads.defer.iter().any(|d| d.claim.is_some()) && reads.adopted.iter().any(|a| !reads.defer.iter().any(|d| d.key == a.0)) {
            // (A deferred clear's metadata claim may move a plain adopted clear of a later segment, which the whole
            // piece's take tests after the moves and the segments' takes cannot: nothing is taken, and the committer
            // records the piece.)
            return Some(Rerecord::ClearChanged);
        }
        let (adopted, words) = if take { (&reads.adopted[..], &reads.words[..]) } else { (&reads.adopted[..0], &reads.words[..0]) };
        if !adopted.is_empty() || !words.is_empty() || !s4.is_empty() || !reads.defer.is_empty() {
            // (Lane DCL: a piece with deferred clears or S4 keys is taken by `Images::take_at_commit`; any other as before.)
            let res: Result<(), (super::super::images::AdoptFail, bool)> = if reads.defer.is_empty() && s4.is_empty() {
                let fail = super::super::images::with(|im| im.take_adopted(adopted, words));
                if fail == super::super::images::AdoptFail::None { Ok(()) } else { Err((fail, false)) }
            } else {
                match super::super::images::with(|im| im.take_at_commit(adopted, words, &reads.defer, &s4, &reads.metas, &reads.first)) {
                    Ok(clears) => {
                        exec::dcl_add(exec::D_COMMIT_PIECES, 1);
                        exec::dcl_add(exec::D_COMMIT_TAKEN, clears.len() as u64);
                        if !s4.is_empty() {
                            exec::dcl_add(exec::D_S4_PIECES, 1);
                            exec::dcl_add(exec::D_S4_KEYS, s4.len() as u64);
                        }
                        *pre_clears = clears;
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            };
            if let Err((fail, is_s4)) = res {
                if fail == super::super::images::AdoptFail::Claimed {
                    exec::dcl_add(exec::D_COMMIT_CLAIMED, 1);
                }
                if is_s4 {
                    // (An S4 key failed the final lock: the piece is given back for ImagePending, as without S4.)
                    exec::dcl_add(exec::D_S4_FAIL, 1);
                    return Some(Rerecord::ImagePending);
                }
                Self::adopt_fail_count(fail);
                return Some(Rerecord::ClearChanged);
            }
            if !adopted.is_empty() || !words.is_empty() {
                exec::fclr_add(exec::FC_ADOPT_TAKEN, 1);
            }
        }
        None
    }

    /// Lane fclr, the last check of a segment of a mixed piece (lane PASS): the fast clears it adopted are
    /// checked as adopted and taken under one lock; None: they were, or it adopted none.
    pub(super) fn take_adopted_check(reads: &ReadSet) -> Option<Rerecord> {
        if !reads.adopted.is_empty() || !reads.words.is_empty() {
            let fail = super::super::images::with(|im| im.take_adopted(&reads.adopted, &reads.words));
            if fail != super::super::images::AdoptFail::None {
                Self::adopt_fail_count(fail);
                return Some(Rerecord::ClearChanged);
            }
            exec::fclr_add(exec::FC_ADOPT_TAKEN, 1);
        }
        None
    }

    /// `tune core2_l2n` 1, counting only: which test of the adopted clears' take failed.
    fn adopt_fail_count(fail: super::super::images::AdoptFail) {
        if super::super::tune::core2_l2n() != 0 {
            use super::super::images::AdoptFail as F;
            // (Lane DCL: `Claimed` comes only from `Images::take_at_commit`, counted on its own line.)
            let which = match fail {
                F::Gone | F::None => Some(exec::FC_CC_GONE),
                F::ChangedKnown => Some(exec::FC_CC_KNOWN),
                F::ChangedUnknown => Some(exec::FC_CC_UNKNOWN),
                F::Overwrite => Some(exec::FC_CC_OVERWRITE),
                F::Words => Some(exec::FC_CC_WORDS),
                F::Claimed => None,
            };
            if let Some(i) = which {
                exec::fclr_add(i, 1);
            }
        }
    }

    /// Lane DCL (`tune core2_x3i` 1), check 4e: the images of the piece with a fast clear or an overwrite pending
    /// that it did not adopt, under one images lock. True, with them in `out`, when the committer may resolve them
    /// itself before the piece's batches: each was first used at a resolving site with nothing of its own noted (the
    /// first-use record), has a pending clear with a known value and no overwrite, and its image and metadata
    /// exist. False (counted by the first reason) leaves the ImagePending verdict as without S4.
    fn s4_keys(reads: &ReadSet, out: &mut Vec<super::super::images::ImageKey>) -> bool {
        if reads.first.is_empty() {
            exec::dcl_add(exec::D_S4_REF_NOREC, 1);
            return false;
        }
        let r: Result<Vec<super::super::images::ImageKey>, usize> = super::super::images::with(|im| {
            let mut keys = Vec::new();
            for k in &reads.image_keys {
                if reads.adopted.iter().any(|a| a.0 == *k) {
                    continue;
                }
                let clear = im.pending_clear_of(*k);
                let over = im.overwrites_pending(std::slice::from_ref(k));
                if clear.is_none() && !over {
                    continue;
                }
                if !reads.first.iter().any(|f| f.0 == *k) {
                    return Err(exec::D_S4_REF_FIRST);
                }
                let Some(e) = clear else {
                    return Err(exec::D_S4_REF_OVER);
                };
                if e.1.is_none() {
                    return Err(exec::D_S4_REF_UNKNOWN);
                }
                if over {
                    return Err(exec::D_S4_REF_OVER);
                }
                if im.fast_clear_of(*k, e.0, e.1, e.2, e.3).is_none() {
                    return Err(exec::D_S4_REF_MISSING);
                }
                keys.push(*k);
            }
            Ok(keys)
        });
        match r {
            Ok(keys) if !keys.is_empty() => {
                *out = keys;
                true
            }
            Ok(_) => false,
            Err(why) => {
                exec::dcl_add(why, 1);
                false
            }
        }
    }

    /// Core2 X4H, counting: a check 4h hit is counted by where it lies. Outside: a write of the
    /// committer's own over the placed ranges less the piece's own uploads (rounded to pages); else
    /// other queue: a write of another queue over the placed ranges; else inside: only over the pages
    /// the piece uploaded itself. Only on a hit, which always stands (the own-upload exclusion was tried
    /// and dropped: its pass line missed).
    fn effect_hit_count(placed: &super::super::ranges::Ranges, s0: u64, ups: &[(bool, u64, u64)]) {
        let page = super::super::resident::PAGE;
        let mut rest = placed.clone();
        for &(_, a, e) in ups {
            let lo = a & !(page - 1);
            rest.remove(lo, e.div_ceil(page) * page - lo);
        }
        let k = if exec::hist_effect_hit_q(&rest, s0, false) {
            super::EFX_OUTSIDE
        } else if exec::hist_effect_hit_q(placed, s0, true) {
            super::EFX_OTHER
        } else {
            super::EFX_INSIDE
        };
        super::efx_add(k);
    }

    /// The checks of a piece before it is committed. True: a miss was found (counted). `push`: a
    /// recorder's result is to be pushed (`tune core2_scheck` 2 makes the state check only then).
    fn check(&mut self, cp: &Cp, p: &Piece, push: bool) -> bool {
        let t = tsc();
        let bad = Cp::core2_hash_range(p.from, ((p.to - p.from) / 4) as u32) != p.hash;
        sc_add(0, t);
        if bad {
            count(C_MISS_HASH);
            return true;
        }
        let t = tsc();
        let bad = p.chk.iter().any(|&(a, dw, h)| Cp::core2_hash_range(a, dw) != h);
        sc_add(1, t);
        if bad {
            count(C_MISS_CHAIN);
            return true;
        }
        if !p.walk_reads.is_empty() || !p.walk_runs.is_empty() {
            let t = tsc();
            // (Lane SCK2, `tune core2_scheck` 4 to 6: the same re-read, with its time split and the words counted.
            // A piece the planner kept as runs (`wrun` 1, level 5) is compared to the stored words, not read as a list.)
            let cnt = (4..=6).contains(&super::super::tune::core2_scheck());
            let mut split = [0u64; 3];
            let mut rs = [0u64; 2];
            let bad = if p.wrun == 1 {
                Cp::core2_runs_differ(&p.walk_runs, &p.walk_vals, &mut rs) != Ok(None)
            } else if cnt {
                let tb = tsc();
                let reads: Vec<(u64, u32)> = p.walk_reads.iter().map(|r| (r.addr, r.value)).collect();
                split[0] = tsc().wrapping_sub(tb);
                let mut sp = [0u64; 2];
                let bad = Cp::core2_reads_differ_split(&reads, &mut sp).is_some();
                split[1] = sp[0];
                split[2] = sp[1];
                bad
            } else {
                let reads: Vec<(u64, u32)> = p.walk_reads.iter().map(|r| (r.addr, r.value)).collect();
                Cp::core2_reads_differ(&reads).is_some()
            };
            sc_add(2, t);
            if cnt {
                for i in 0..3 {
                    SW[SW_FLAT + i].fetch_add(split[i], Ordering::Relaxed);
                }
                for i in 0..2 {
                    SW[SW_RUN + i].fetch_add(rs[i], Ordering::Relaxed);
                }
                if p.wrun == 0 {
                    let (runs, vals) = sw_runs_of(&p.walk_reads);
                    sw_count(&runs, &vals);
                } else {
                    sw_count(&p.walk_runs, &p.walk_vals);
                }
            }
            if p.wrun == 2 {
                // (Lane SCK2, level 6, a check mode: the run compare too, timed apart; the flat verdict wins. Then
                // the run compare once more with the last stored word taken as its value xor 1: it must find it.)
                let mut r2 = [0u64; 2];
                let run_bad = Cp::core2_runs_differ(&p.walk_runs, &p.walk_vals, &mut r2) != Ok(None);
                SW[SW_RUN].fetch_add(r2[0], Ordering::Relaxed);
                SW[SW_RUN + 1].fetch_add(r2[1], Ordering::Relaxed);
                SW[SW_CMPD].fetch_add(1, Ordering::Relaxed);
                if run_bad != bad {
                    SW[SW_DIS].fetch_add(1, Ordering::Relaxed);
                }
                if !bad && !run_bad {
                    // Keep every run and index intact so the probe exercises the production compare.
                    let mut probe = p.walk_vals.clone();
                    if let (Some(word), Some(last)) = (probe.last_mut(), p.walk_reads.last()) {
                        *word ^= 1;
                        let miss = Cp::core2_runs_differ(&p.walk_runs, &probe, &mut [0; 2]);
                        SW[SW_PLANT].fetch_add(1, Ordering::Relaxed);
                        if miss == Ok(Some(last.addr)) {
                            SW[SW_CAUGHT].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
            if bad {
                count(C_MISS_READS);
                return true;
            }
        }
        let t = tsc();
        let diff = match super::super::tune::core2_scheck() {
            0 => cp.core2_state_diff(&p.start.walk),
            // (A check mode: both comparisons, the old verdict wins, the pieces they disagree on are counted.)
            3 => {
                let same = cp.core2_state_matches(&p.start.walk);
                let d = cp.core2_state_diff(&p.start.walk);
                if same != d.is_none() {
                    SC_DISAGREE.fetch_add(1, Ordering::Relaxed);
                }
                d
            }
            2 | 4 | 5 | 6 if !push => None,
            // (In place; the old comparison only on a miss, for the verdict and the log.)
            _ => {
                if cp.core2_state_matches(&p.start.walk) {
                    None
                } else {
                    cp.core2_state_diff(&p.start.walk)
                }
            }
        };
        sc_add(3, t);
        if let Some((diffs, fields)) = diff {
            count(C_MISS_STATE);
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 20 {
                crate::info!(
                    "core2: submission {} piece {} at {:#x}: the planned start state differs from the command processor's: registers (space 0 ctx, 1 sh, 2 uc; index) {:?}, other fields agree {}",
                    p.sub,
                    p.id,
                    p.from,
                    diffs,
                    fields
                );
            }
            return true;
        }
        false
    }

    /// Runs `rest` (what is left of the buffer it was in and its callers) and the submission's
    /// later top-level buffers with the full command processor; the planner starts again after
    /// the submission.
    fn horizon(&mut self, cp: &mut Cp, bufs: &[(u64, u32)], rest: &[(u64, u32, u32)], top_buf: usize) {
        count(C_CM_HORIZON_RUNS);
        cp.core2_set_ts_planned(false);
        let nbufs = bufs.len();
        let c42 = c42_mark();
        for &(addr, dwords, depth) in rest {
            cp.core2_run_rest(addr, dwords, depth, top_buf, nbufs);
        }
        self.run_bufs(cp, bufs, top_buf + 1);
        c42_add(C42_ELSE, c42);
        self.restart = true;
    }

    /// Top-level buffers `from` on, as the old core runs them.
    fn run_bufs(&mut self, cp: &mut Cp, bufs: &[(u64, u32)], from: usize) {
        let nbufs = bufs.len();
        for (i, &(addr, size)) in bufs.iter().enumerate().skip(from) {
            cp.core2_run_rest(addr, size, 0, i, nbufs);
        }
    }

    /// The planner cannot go on with this submission: the committer runs what is left.
    fn fallback(&mut self, cp: &mut Cp, index: u64, bufs: &[(u64, u32)], pos: &Pos) {
        match pos {
            Pos::Mid(p) => self.horizon(cp, bufs, &p.rest_to, p.top_buf),
            Pos::Bufs(n) => {
                count(C_CM_HORIZON_RUNS);
                cp.core2_set_ts_planned(false);
                let c42 = c42_mark();
                self.run_bufs(cp, bufs, *n);
                c42_add(C42_ELSE, c42);
                self.restart = true;
            }
            Pos::Start => {
                // (Only the planner ends an epoch at a submission: when it never reached this
                // one, it is ended here.)
                if !planner::planned(self.gn, index) {
                    super::super::precache::end_scope(0);
                }
                count(C_CM_HORIZON_RUNS);
                cp.core2_set_ts_planned(false);
                let c42 = c42_mark();
                self.run_bufs(cp, bufs, 0);
                c42_add(C42_ELSE, c42);
                self.restart = true;
            }
        }
    }
}
