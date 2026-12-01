//! Lane OTH: the committer's "other" (the part of a committer cycle that no phase covers). `tune core2_oth`
//! 0 (default): nothing here runs. 1: counters only (the old "rest" split by part, the drops of pieces and
//! results, the table publish, the submit split). 2 and 3 add their fixes below. Every counter prints on the
//! `core2` line only while the tune is 1 or more or a counter is not 0.

use super::{po_add, tsc, PO_DROP_OUT, PO_DROP_PIECE};
use super::piece::Piece;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Counters (`OC`), by index.
/// Pieces dropped by the committer (a held piece, counted before its drop), those it held last, those whose
/// live list (`Piece::start_versions`) went with them, and the lengths of those lists.
const O_PIECE_DROPS: usize = 0;
const O_LAST_HOLDER: usize = 1;
const O_LIVE_FREED: usize = 2;
const O_LIVE_LEN: usize = 3;
/// Results dropped at the end of a recorded piece, with the sizes of their read sets: `cpu` ranges,
/// version reads and CPU read tags.
const O_OUT_DROPS: usize = 4;
const O_OUT_CPU: usize = 5;
const O_OUT_VERS: usize = 6;
const O_OUT_TAGS: usize = 7;
/// `po_add` and `ph_add` calls (while counting is on).
const O_TIMERS: usize = 8;
/// Publishing recorded versions: cycles of `VersionTable::publish`, of `forward::add_version` in it, of the
/// wait for the `ENTRIES` write lock in that, the versions published and the calls that published any.
const O_PUB_CYC: usize = 9;
const O_ADD_CYC: usize = 10;
const O_LOCK_CYC: usize = 11;
const O_PUB_VERS: usize = 12;
const O_PUB_CALLS: usize = 13;
/// Real `core2_submit` calls after committer commands (count, cycles) and with CP writes or labels only.
const O_SUB_CMD_N: usize = 14;
const O_SUB_CMD_CYC: usize = 15;
const O_SUB_CP_N: usize = 16;
const O_SUB_CP_CYC: usize = 17;
const N_OC: usize = 18;
static OC: [AtomicU64; N_OC] = [const { AtomicU64::new(0) }; N_OC];

/// Counting is on (`tune core2_oth` 1 or more at the committer's last submission start).
static ON: AtomicBool = AtomicBool::new(false);

/// `tune core2_oth`.
#[inline]
pub(super) fn level() -> u64 {
    super::super::tune::core2_oth()
}

/// Whether the counters count now.
#[inline]
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// The committer sets it at each submission start from the tune it read.
#[inline]
pub(super) fn set_on(lvl: u64) {
    ON.store(lvl != 0, Ordering::Relaxed);
}

#[inline]
fn add(i: usize, n: u64) {
    OC[i].fetch_add(n, Ordering::Relaxed);
}

#[inline]
fn c(i: usize) -> u64 {
    OC[i].load(Ordering::Relaxed)
}

/// A timer call (`po_add`, `ph_add`) happened.
#[inline]
pub(super) fn note_timer() {
    add(O_TIMERS, 1);
}

/// `profile reset`.
pub fn reset() {
    for x in OC.iter() {
        x.store(0, Ordering::Relaxed);
    }
}

/// The committer drops a piece it held (the one before, or its own at the end of a cycle). Level 1 and up:
/// counted before, timed as `PO_DROP_PIECE`.
pub(super) fn drop_piece(p: Arc<Piece>, lvl: u64) {
    if lvl == 0 {
        drop(p);
        return;
    }
    add(O_PIECE_DROPS, 1);
    if Arc::strong_count(&p) == 1 {
        add(O_LAST_HOLDER, 1);
        if Arc::strong_count(&p.start_versions) == 1 {
            add(O_LIVE_FREED, 1);
            add(O_LIVE_LEN, p.start_versions.len() as u64);
        }
    }
    let t = tsc();
    drop(p);
    po_add(PO_DROP_PIECE, t);
}

/// The committer's result of a recorded piece is done with (the success paths): counted, and dropped timed
/// as `PO_DROP_OUT`.
pub(super) fn retire_out(lvl: u64, out: super::recorder::RecOut, state: super::super::cp::ChunkState, rwlog: Arc<super::versions::WLog>) {
    if lvl == 0 {
        return;
    }
    add(O_OUT_DROPS, 1);
    add(O_OUT_CPU, out.reads.cpu.len() as u64);
    add(O_OUT_VERS, out.reads.versions.len() as u64);
    add(O_OUT_TAGS, out.reads.cpu_tags.len() as u64);
    let t = tsc();
    drop(out);
    drop(state);
    drop(rwlog);
    po_add(PO_DROP_OUT, t);
}

/// One `VersionTable::publish` call that published `n` versions in `cyc` cycles, `add` of them in
/// `forward::add_version`.
pub(super) fn note_publish(n: u64, cyc: u64, add_cyc: u64) {
    add(O_PUB_CALLS, 1);
    add(O_PUB_VERS, n);
    add(O_PUB_CYC, cyc);
    add(O_ADD_CYC, add_cyc);
}

/// The wait for the `ENTRIES` write lock in `forward::add_version`, from `t0`.
#[inline]
pub fn note_lock(t0: u64) {
    add(O_LOCK_CYC, tsc().wrapping_sub(t0));
}

/// A real `core2_submit` of the committer took `cyc` cycles; `after_cmds`: the committer ran commands since
/// the last one.
pub(super) fn note_submit(after_cmds: bool, cyc: u64) {
    if after_cmds {
        add(O_SUB_CMD_N, 1);
        add(O_SUB_CMD_CYC, cyc);
    } else {
        add(O_SUB_CP_N, 1);
        add(O_SUB_CP_CYC, cyc);
    }
}

/// Cycles of one timer call (`tsc` and a relaxed add), found once by 1,000 calls back to back.
fn timer_cycles() -> f64 {
    static CYC: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *CYC.get_or_init(|| {
        let x = AtomicU64::new(0);
        let t = tsc();
        for _ in 0..1000 {
            let t0 = tsc();
            x.fetch_add(tsc().wrapping_sub(t0), Ordering::Relaxed);
        }
        tsc().wrapping_sub(t) as f64 / 1000.0
    })
}

/// Whether anything counted (the lines print).
pub fn active() -> bool {
    level() != 0 || OC.iter().any(|x| x.load(Ordering::Relaxed) != 0)
}

/// The fields of the `core2` line for lane OTH (each starts without a separator).
pub fn report(flips: f64, hz: f64) -> Vec<String> {
    if !active() {
        return Vec::new();
    }
    let per = |i: usize| c(i) as f64 / flips;
    let ms = |i: usize| c(i) as f64 * 1e3 / hz / flips;
    let mean = |s: usize, n: usize| c(s) as f64 / (c(n).max(1)) as f64;
    let mut v = Vec::new();
    v.push(format!(
        "piece drops a flip: all {:.1}, last holder {:.1}, live lists freed {:.1} (mean length {:.0})",
        per(O_PIECE_DROPS),
        per(O_LAST_HOLDER),
        per(O_LIVE_FREED),
        mean(O_LIVE_LEN, O_LIVE_FREED)
    ));
    v.push(format!(
        "result drops a flip {:.1} (mean read set: cpu ranges {:.1}, versions {:.1}, cpu_tags {:.1})",
        per(O_OUT_DROPS),
        mean(O_OUT_CPU, O_OUT_DROPS),
        mean(O_OUT_VERS, O_OUT_DROPS),
        mean(O_OUT_TAGS, O_OUT_DROPS)
    ));
    v.push(format!("timer calls a flip {:.0} (about {:.3} ms)", per(O_TIMERS), per(O_TIMERS) * timer_cycles() * 1e3 / hz));
    let other = c(O_PUB_CYC).saturating_sub(c(O_ADD_CYC)) as f64 * 1e3 / hz / flips;
    v.push(format!(
        "publish ms a flip: add_version {:.2} (of it the ENTRIES lock wait {:.2}), other {:.2}; versions published a flip {:.1} in {:.1} calls",
        ms(O_ADD_CYC),
        ms(O_LOCK_CYC),
        other,
        per(O_PUB_VERS),
        per(O_PUB_CALLS)
    ));
    v.push(format!(
        "real core2_submit calls a flip: after committer commands {:.1} ({:.2} ms), CP writes or labels only {:.1} ({:.2} ms)",
        per(O_SUB_CMD_N),
        ms(O_SUB_CMD_CYC),
        per(O_SUB_CP_N),
        ms(O_SUB_CP_CYC)
    ));
    v
}
