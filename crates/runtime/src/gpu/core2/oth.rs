//! Lane OTH: the committer's "other" (the part of a committer cycle that no phase covers). `tune core2_oth`
//! 0 (default): nothing here runs. 1: counters only (the old "rest" split by part, the drops of pieces and
//! results, the table publish, the submit split). 2 and 3 add their fixes below. Every counter prints on the
//! `core2` line only while the tune is 1 or more or a counter is not 0.

use super::{po_add, tsc, PO_DROP_OUT, PO_DROP_PIECE, PO_REAP};
use super::piece::Piece;
use parking_lot::{Condvar, Mutex};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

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
/// The reaper (level 2 and up): graves it emptied, and its cycles outside waiting.
const O_REAPED: usize = 18;
const O_REAP_BUSY: usize = 19;
const N_OC: usize = 20;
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
    let last = Arc::strong_count(&p) == 1;
    if last {
        add(O_LAST_HOLDER, 1);
        if Arc::strong_count(&p.start_versions) == 1 {
            add(O_LIVE_FREED, 1);
            add(O_LIVE_LEN, p.start_versions.len() as u64);
        }
    }
    if lvl >= 2 && last {
        // (Level 2: the last holder hands the piece to the reaper.)
        reap([Grave::Piece(p)]);
        return;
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
    // (Level 2: only after the batches were pushed and the forward view was taken, as on the success paths.)
    if lvl >= 2 && out.packed.is_none() && out.fwd.is_none() {
        reap([Grave::Out(out), Grave::State(state), Grave::Log(rwlog)]);
        return;
    }
    let t = tsc();
    drop(out);
    drop(state);
    drop(rwlog);
    po_add(PO_DROP_OUT, t);
}

/// The segment loop is done with a mixed piece's result (its segments pushed, the rest handed on): counted as
/// `retire_out` counts, in the same parts. The drop itself stays where it was (at the end of the loop).
pub(super) fn note_seg_out(lvl: u64, out: &super::recorder::RecOut) {
    if lvl == 0 {
        return;
    }
    add(O_OUT_DROPS, 1);
    add(O_OUT_CPU, out.reads.cpu.len() as u64);
    add(O_OUT_VERS, out.reads.versions.len() as u64);
    add(O_OUT_TAGS, out.reads.cpu_tags.len() as u64);
}

/// What the committer hands to the reaper: only memory is freed (no type here has a `Drop` with effects).
#[allow(dead_code)]
enum Grave {
    Piece(Arc<Piece>),
    Out(super::recorder::RecOut),
    State(super::super::cp::ChunkState),
    Log(Arc<super::versions::WLog>),
}

static GRAVE: Mutex<Vec<Grave>> = Mutex::new(Vec::new());
static WAKE: Condvar = Condvar::new();
/// The reaper thread runs (set once it started).
static STARTED: AtomicBool = AtomicBool::new(false);
/// The grave is woken when it holds this many.
const WAKE_AT: usize = 32;

thread_local! {
    /// Lane SUB (`tune core2_sub` 2 or more): the graves the committer holds until it has `LOCAL_AT`, or its
    /// submission ends. Empty at levels 0 and 1.
    static LOCAL: std::cell::RefCell<Vec<Grave>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Lane SUB: the committer hands its held graves over when it has this many.
const LOCAL_AT: usize = 64;

/// Lane SUB: the held graves go to the reaper under one lock, and the reaper is woken. Nothing held: nothing.
fn hand_over() {
    let moved = LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        if l.is_empty() {
            return false;
        }
        GRAVE.lock().extend(l.drain(..));
        true
    });
    if moved {
        WAKE.notify_one();
    }
}

/// Starts the `core2-reap` thread (level 2 and up; once).
pub(super) fn ensure() {
    if STARTED.load(Ordering::Relaxed) {
        return;
    }
    // (Set first so a second call cannot start another; undone when no thread came.)
    if STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    if let Err(e) = crate::thread::spawn_host("core2-reap", 1 << 20, Box::new(reaper_main)) {
        crate::warn!("core2: no thread for the reaper: {e}");
        STARTED.store(false, Ordering::Release);
    }
}

fn reaper_main() {
    crate::log::set_thread_name("core2-reap");
    let mut batch: Vec<Grave> = Vec::with_capacity(64);
    loop {
        {
            let mut g = GRAVE.lock();
            if g.is_empty() {
                WAKE.wait_for(&mut g, Duration::from_millis(20));
            }
            // (The list is swapped out; the committer's pushes go to the emptied one, which has room.)
            std::mem::swap(&mut *g, &mut batch);
        }
        if batch.is_empty() {
            continue;
        }
        let n = batch.len() as u64;
        let t = tsc();
        batch.clear();
        add(O_REAP_BUSY, tsc().wrapping_sub(t));
        add(O_REAPED, n);
    }
}

/// Hands `graves` to the reaper (dropped here when it is not running). Timed as `PO_REAP`.
fn reap<const N: usize>(graves: [Grave; N]) {
    if !STARTED.load(Ordering::Acquire) {
        drop(graves);
        return;
    }
    if super::super::tune::core2_sub() >= 2 {
        // (Lane SUB level 2: held here, handed over in batches.)
        let t = tsc();
        let full = LOCAL.with(|l| {
            let mut l = l.borrow_mut();
            l.extend(graves);
            l.len() >= LOCAL_AT
        });
        if full {
            hand_over();
        }
        po_add(PO_REAP, t);
        return;
    }
    let t = tsc();
    let n = {
        let mut g = GRAVE.lock();
        g.extend(graves);
        g.len()
    };
    if n >= WAKE_AT {
        WAKE.notify_one();
    }
    po_add(PO_REAP, t);
}

/// Wakes the reaper (a submission ends, core2 leaves, the state jumped).
pub(super) fn flush() {
    if STARTED.load(Ordering::Relaxed) {
        hand_over();
        WAKE.notify_one();
    }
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
    if level() >= 2 || c(O_REAPED) != 0 {
        v.push(format!("reaped a flip {:.1}, reaper busy {:.2} ms a flip", per(O_REAPED), ms(O_REAP_BUSY)));
    }
    v.push(format!(
        "real core2_submit calls a flip: after committer commands {:.1} ({:.2} ms), CP writes or labels only {:.1} ({:.2} ms)",
        per(O_SUB_CMD_N),
        ms(O_SUB_CMD_CYC),
        per(O_SUB_CP_N),
        ms(O_SUB_CP_CYC)
    ));
    v
}
