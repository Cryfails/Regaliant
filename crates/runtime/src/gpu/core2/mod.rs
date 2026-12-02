//! Core2: the new recording core (design: planner, recorders, committer).
//!
//! Slice S2: the planner (on the scout's thread) walks the graphics submissions and cuts
//! pieces; the committer (on gpu-gfx) runs every piece itself, in order, with the full command
//! processor. The recorder pool comes later. Nothing here is entered while `tune core2` is 0.

pub mod committer;
pub mod copy;
pub mod cplan;
pub mod ind;
pub mod oth;
pub mod piece;
pub mod planner;
pub mod recorder;
pub mod rcs;
pub mod rcsc;
pub mod rr3;
pub mod segment;
pub mod sets;
pub mod sub;
pub mod versions;

use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

// Counters (`CNT`), by index.
pub(super) const C_SUBS: usize = 0;
pub(super) const C_PIECES: usize = 1;
pub(super) const C_HORIZONS: usize = 2;
pub(super) const C_CMDS: usize = 3;
/// W1 to W5 are C_WAIT .. C_WAIT + 4.
pub(super) const C_WAIT: usize = 4;
pub(super) const C_TS: usize = 9;
pub(super) const C_EPOCH_SUB: usize = 10;
pub(super) const C_EPOCH_W2: usize = 11;
pub(super) const C_PLAN_NS: usize = 12;
pub(super) const C_CAP_STALLS: usize = 13;
pub(super) const C_CM_PIECES: usize = 14;
pub(super) const C_CM_CMDS: usize = 15;
pub(super) const C_CM_HORIZON_RUNS: usize = 16;
pub(super) const C_MISS_HASH: usize = 17;
pub(super) const C_MISS_CHAIN: usize = 18;
pub(super) const C_MISS_READS: usize = 19;
pub(super) const C_MISS_STATE: usize = 20;
pub(super) const C_MISS_ORDER: usize = 21;
pub(super) const C_MISS_LOST: usize = 22;
pub(super) const C_CM_NS: usize = 23;
pub(super) const C_CM_WAIT_NS: usize = 24;
pub(super) const C_RESTARTS: usize = 25;
pub(super) const C_DEPTH_MAX: usize = 26;
pub(super) const C_REC_PIECES: usize = 27;
pub(super) const C_REC_WHOLE: usize = 28;
pub(super) const C_REC_PART: usize = 29;
pub(super) const C_REC_NONE: usize = 30;
pub(super) const C_REC_CMDS: usize = 31;
pub(super) const C_REC_NS: usize = 32;
/// X4H: the committer's commands (`C_CM_CMDS`) by where the piece came from: a recorder's give-back (the
/// whole piece or the rest after a part), a re-record, a piece no recorder reached (a recorder could have
/// recorded it), and any other piece (no recorder could: unknown registers). Then the unclaimed command
/// pieces taken after a hard block with no recorded piece between, and their commands.
pub(super) const C_SRC_GIVEBACK: usize = 33;
pub(super) const C_SRC_RERECORD: usize = 34;
pub(super) const C_SRC_UNREACHED: usize = 35;
pub(super) const C_SRC_OTHER: usize = 36;
pub(super) const C_BEHIND_HARD: usize = 37;
pub(super) const C_BEHIND_HARD_CMDS: usize = 38;
const N_COUNTERS: usize = 39;

/// The committer's cycles by phase (`tsc`, TSC ticks; `PH_*`): taking pieces (with the wait for the
/// planner and recorders), the state check, the result checks, pushing a result's batches,
/// recording itself (`core2_run`), and the whole of every submission (the rest is "other").
pub(super) const PH_TAKE: usize = 0;
pub(super) const PH_CHECK: usize = 1;
pub(super) const PH_RESULT: usize = 2;
pub(super) const PH_PUSH: usize = 3;
pub(super) const PH_RUN: usize = 4;
pub(super) const PH_TOTAL: usize = 5;
static PH: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// The committer's "other" by part (cycles, `PO_*`): the history prune with its floor, `absorb`,
/// `add_run` with `set_log` and `publish`, the waits and bookkeeping around a piece (`blocking_reached`,
/// `core2_slow_waits`, `core2_buffer_end`, `redo_after`, `finish`), the give-backs and drops of recorded
/// batches, `apply_actions` with `core2_set_ts_planned`, and `core2_submit`. Lane OTH (`tune core2_oth` 1 or
/// more) adds: a submission's setup and tail (`PO_SUB`), the drops of pieces and of results
/// (`PO_DROP_PIECE`, `PO_DROP_OUT`), `run_piece` outside the run (`PO_RUNX`), and the pushes to the reaper
/// (`PO_REAP`, level 2 and up). Nothing else is timed here: the rest is "other" less these.
pub(super) const PO_PRUNE: usize = 0;
pub(super) const PO_ABSORB: usize = 1;
pub(super) const PO_ADD_RUN: usize = 2;
pub(super) const PO_WAITS: usize = 3;
pub(super) const PO_GIVEBACK: usize = 4;
pub(super) const PO_ACTIONS: usize = 5;
pub(super) const PO_SUBMIT: usize = 6;
pub(super) const PO_SUB: usize = 7;
pub(super) const PO_DROP_PIECE: usize = 8;
pub(super) const PO_DROP_OUT: usize = 9;
pub(super) const PO_RUNX: usize = 10;
pub(super) const PO_REAP: usize = 11;
static PO: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

/// The committer's `take` by part (cycles, `PT_*`): the waits in `planner::take` while no piece is queued
/// (for the planner) and while the front piece is being recorded (for recorders), and getting the lock.
/// The rest of `take` is the phase less these.
pub(super) const PT_PLANNER: usize = 0;
pub(super) const PT_RECORDERS: usize = 1;
pub(super) const PT_LOCK: usize = 2;
static PT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

#[inline]
pub(super) fn po_add(i: usize, t0: u64) {
    if oth::on() {
        oth::note_timer();
    }
    PO[i].fetch_add(tsc().wrapping_sub(t0), Ordering::Relaxed);
}

#[inline]
pub(super) fn pt_add(i: usize, t0: u64) {
    PT[i].fetch_add(tsc().wrapping_sub(t0), Ordering::Relaxed);
}

/// The cycle counter (a few ns; only the committer's phases read it).
#[inline]
pub(super) fn tsc() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}

#[inline]
pub(super) fn ph_add(i: usize, t0: u64) {
    if oth::on() {
        oth::note_timer();
    }
    PH[i].fetch_add(tsc().wrapping_sub(t0), Ordering::Relaxed);
}

/// Whether recorders may be recording ahead of the committer now: the write history is kept
/// while it holds (`exec::hist_*`). Set by the committer at each submission (`tune core2_rec`),
/// cleared when core2 leaves.
static AHEAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[inline]
pub fn recording_ahead() -> bool {
    AHEAD.load(Ordering::Relaxed)
}

pub(super) fn set_ahead(on: bool) {
    if AHEAD.swap(on, Ordering::Relaxed) && !on {
        super::exec::hist_clear();
    }
}

/// Recorder results the committer dropped and recorded the pieces itself, by reason
/// (`sets::Rerecord`).
static RERECORDS: [AtomicU64; sets::RERECORDS] = [const { AtomicU64::new(0) }; sets::RERECORDS];

/// CardData re-records whose hit lay only over words served from versions (should read about 0).
static CD_SERVED: AtomicU64 = AtomicU64::new(0);

pub(super) fn count_cd_served() {
    CD_SERVED.fetch_add(1, Ordering::Relaxed);
}

pub(super) fn rerecord(r: sets::Rerecord) {
    RERECORDS[r as usize].fetch_add(1, Ordering::Relaxed);
}

/// S5 (uploads in recorders), counters: upload runs and pages recorded by recorders; duplicate pages
/// (valid already when their batch is pushed); pieces whose uploads lie over a GPU write pushed since
/// the claim (counting only); pages staged by a recorder (must stay 0); pieces whose first batch the
/// committer ordered after an other-queue writer (`tune core2_up` 2).
pub(super) const UP_RUNS: usize = 0;
pub(super) const UP_PAGES: usize = 1;
pub(super) const UP_DUP: usize = 2;
pub(super) const UP_OVER_GPU: usize = 3;
pub(super) const UP_STAGED: usize = 4;
pub(super) const UP_ORDERS: usize = 5;
static UP: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

pub(crate) fn up_add(i: usize, n: u64) {
    UP[i].fetch_add(n, Ordering::Relaxed);
}

/// Check 4h hits (X4H), by where they lie: all inside the pages the piece uploaded itself (`Packed::
/// uploads`, rounded to pages), some outside them (the committer's own ordered writes), and by another
/// queue's write (none of the committer's outside the uploads).
pub(super) const EFX_INSIDE: usize = 0;
pub(super) const EFX_OUTSIDE: usize = 1;
pub(super) const EFX_OTHER: usize = 2;
static EFX: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(super) fn efx_add(i: usize) {
    EFX[i].fetch_add(1, Ordering::Relaxed);
}

/// "EffectOverlap hits a flip: inside own uploads X.XX, outside X.XX, other queue X.XX".
fn efx_report(flips: f64) -> String {
    let per = |i: usize| EFX[i].load(Ordering::Relaxed) as f64 / flips;
    format!("EffectOverlap hits a flip: inside own uploads {:.2}, outside {:.2}, other queue {:.2}", per(EFX_INSIDE), per(EFX_OUTSIDE), per(EFX_OTHER))
}

/// The store note counters of the `core2` line (lane simg), empty while `tune core2_simg` is 0 and
/// nothing was counted: "store notes (tune core2_simg N): noted a flip X.X, applied a flip X.X".
fn simg_report(flips: f64) -> String {
    let n = super::images::STORE_CTR[0].load(Ordering::Relaxed);
    let a = super::images::STORE_CTR[1].load(Ordering::Relaxed);
    if super::tune::core2_simg() == 0 && n == 0 && a == 0 {
        return String::new();
    }
    format!("store notes (tune core2_simg {}): noted a flip {:.1}, applied a flip {:.1}", super::tune::core2_simg(), n as f64 / flips, a as f64 / flips)
}

/// The upload counters of the `core2` line.
fn up_report(flips: f64) -> String {
    let per = |i: usize| UP[i].load(Ordering::Relaxed) as f64 / flips;
    format!(
        "uploads in recorders (tune core2_up {}): upload runs and pages recorded by recorders a flip {:.1} and {:.1}; duplicate upload pages a flip {:.1}; uploads over GPU writes pushed since the claim a flip {:.2}; pages staged by recorders a flip {:.2}; orders after an other-queue writer a flip {:.2}",
        super::tune::core2_up(),
        per(UP_RUNS),
        per(UP_PAGES),
        per(UP_DUP),
        per(UP_OVER_GPU),
        per(UP_STAGED),
        per(UP_ORDERS)
    )
}

/// Commit read hits (check 4g) by writer: a recorded piece, the committer's own batch, another
/// queue, a CP effect, a CPU write of the committer. Counts and the bytes of the write ranges.
static HIT_N: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static HIT_BYTES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Hits whose writer was a recorded piece, by its distance in pieces to the reader: 1, 2 to 3,
/// 4 to 7, 8 and more.
static HIT_DIST: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Commit read hits whose overlap lies in a copy destination, by writer: other queues, CP effects and
/// CPU writes (0); the graphics queue's own, a recorded piece or the committer (1); another queue's
/// batch over the destination of a copy a compute queue's plan made a version of (2, S3b-4).
static HIT_COPY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(super) fn hit(who: super::exec::Who, reader: u64, bytes: u64, copy_dst: bool, compute_dst: bool) {
    use super::exec::Who;
    let k = match who {
        Who::Piece(w) => {
            let d = reader.saturating_sub(w);
            HIT_DIST[match d {
                0 | 1 => 0,
                2 | 3 => 1,
                4..=7 => 2,
                _ => 3,
            }]
            .fetch_add(1, Ordering::Relaxed);
            0
        }
        Who::Committer => 1,
        Who::Other => 2,
        Who::CpEffect => 3,
        Who::CpuWrite => 4,
    };
    HIT_N[k].fetch_add(1, Ordering::Relaxed);
    HIT_BYTES[k].fetch_add(bytes, Ordering::Relaxed);
    if compute_dst && matches!(who, Who::Other) {
        // (The bytes lie in the destination of a copy a compute queue's plan made a version of, and
        // another queue's batch wrote them: the writer is that compute copy. Counting only.)
        HIT_COPY[2].fetch_add(1, Ordering::Relaxed);
    } else if copy_dst {
        // (The bytes lie in the destination of a copy the planner made a version of: the writer is the
        // copy kernel. Its own queue: a recorded piece or the committer.)
        HIT_COPY[matches!(who, Who::Piece(_) | Who::Committer) as usize].fetch_add(1, Ordering::Relaxed);
    }
}

/// Why recorders gave pieces back (in whole or in part), and how often.
static GIVEBACKS: Mutex<BTreeMap<&'static str, u64>> = Mutex::new(BTreeMap::new());

/// A recorder's piece was given back (the reason is the executor's stop).
pub(super) fn giveback(why: &'static str) {
    *GIVEBACKS.lock().entry(why).or_default() += 1;
}

/// The committer's commands after a give-back, by the reason (`giveback`'s keys): the whole piece when
/// nothing was recorded, the rest after a part.
static GIVEBACK_CMDS: Mutex<BTreeMap<&'static str, u64>> = Mutex::new(BTreeMap::new());

pub(super) fn giveback_cmds(why: &'static str, cmds: u64) {
    add(C_SRC_GIVEBACK, cmds);
    *GIVEBACK_CMDS.lock().entry(why).or_default() += cmds;
}

/// The committer's commands after a re-record, by reason.
static RERECORD_CMDS: [AtomicU64; sets::RERECORDS] = [const { AtomicU64::new(0) }; sets::RERECORDS];

pub(super) fn rerecord_cmds(r: sets::Rerecord, cmds: u64) {
    add(C_SRC_RERECORD, cmds);
    RERECORD_CMDS[r as usize].fetch_add(cmds, Ordering::Relaxed);
}

static CNT: [AtomicU64; N_COUNTERS] = [const { AtomicU64::new(0) }; N_COUNTERS];
/// `FRAMES` when the counters started.
static BASE_FRAMES: AtomicU64 = AtomicU64::new(0);

pub(super) fn count(i: usize) {
    CNT[i].fetch_add(1, Ordering::Relaxed);
}

pub(super) fn add(i: usize, v: u64) {
    CNT[i].fetch_add(v, Ordering::Relaxed);
}

fn c(i: usize) -> u64 {
    CNT[i].load(Ordering::Relaxed)
}

/// `tune core2_nbs`: "no batch slot" stops in a recorder: [0] stops, [1] sum of parked batches at the stop,
/// [2] sum of the closed batches of the piece at the stop, [3] stops where a slot could have been made (below
/// the cap), [4] stops at the piece's first begin (no batch closed yet), [5] stops right after a full close,
/// [6] most parked plus closed seen, [7] failed `Slot::new` in a recorder.
pub(super) static NBS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// `tune core2_nbs` 2 and 4: [0] claim gate waits, [1] recorder ns spent in them, [2] waits that gave up after 2 ms.
pub(super) static NBSG: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The `core2_nbs` text for the `core2` line, with its leading "; ": empty while the tune is 0 and no counter moved.
fn nbs_report(flips: f64) -> String {
    let n = |i: usize| NBS[i].load(Ordering::Relaxed);
    let lvl = super::tune::core2_nbs();
    if lvl == 0 && NBS.iter().chain(NBSG.iter()).all(|x| x.load(Ordering::Relaxed) == 0) {
        return String::new();
    }
    let stops = n(0).max(1) as f64;
    format!(
        "; no batch slot stops a flip (tune core2_nbs {lvl}): {:.2}, parked at the stop (mean) {:.1}, own closed (mean) {:.1}, slot not made {:.2}, at the piece's first begin {:.2}, after a full close {:.2}, most pending {}, slot makes failed {:.2}, claim gate waits {:.2} (recorder ms {:.3}, gave up after 2 ms {:.2})",
        n(0) as f64 / flips,
        n(1) as f64 / stops,
        n(2) as f64 / stops,
        n(3) as f64 / flips,
        n(4) as f64 / flips,
        n(5) as f64 / flips,
        n(6),
        n(7) as f64 / flips,
        NBSG[0].load(Ordering::Relaxed) as f64 / flips,
        NBSG[1].load(Ordering::Relaxed) as f64 / 1e6 / flips,
        NBSG[2].load(Ordering::Relaxed) as f64 / flips
    )
}

/// `profile reset`: the counters start again.
pub fn reset() {
    for x in NBS.iter().chain(NBSG.iter()) {
        x.store(0, Ordering::Relaxed);
    }
    for x in CNT.iter().chain(PH.iter()).chain(PO.iter()).chain(PT.iter()) {
        x.store(0, Ordering::Relaxed);
    }
    BASE_FRAMES.store(super::FRAMES.load(Ordering::Relaxed), Ordering::Relaxed);
    GIVEBACKS.lock().clear();
    GIVEBACK_CMDS.lock().clear();
    super::cp::WALK_UNMAPPED.store(0, Ordering::Relaxed);
    super::cp::WALK_PASSES[0].store(0, Ordering::Relaxed);
    super::cp::WALK_PASSES[1].store(0, Ordering::Relaxed);
    super::cp::LABEL_READS[0].store(0, Ordering::Relaxed);
    super::cp::LABEL_READS[1].store(0, Ordering::Relaxed);
    CD_SERVED.store(0, Ordering::Relaxed);
    super::exec::full_wait_reset();
    super::exec::fclr_reset();
    super::exec::hist_stat_reset();
    super::flightrec::c2lock_reset();
    for x in UP.iter().chain(EFX.iter()).chain(super::images::STORE_CTR.iter()) {
        x.store(0, Ordering::Relaxed);
    }
    for x in RERECORDS.iter().chain(RERECORD_CMDS.iter()).chain(HIT_N.iter()).chain(HIT_BYTES.iter()).chain(HIT_DIST.iter()).chain(HIT_COPY.iter()) {
        x.store(0, Ordering::Relaxed);
    }
    planner::reset();
    committer::reset();
    oth::reset();
    sub::reset();
    ind::reset();
    copy::reset();
    cplan::reset();
    rr3::reset();
    segment::seg_reset();
    rcs::reset();
    rcsc::reset();
}

/// The reason core2 cannot run with the current switches, or None. Diagnostic and test modes,
/// `rec_up`, the scout's own mode and the older memory modes are refused.
pub fn refusal() -> Option<&'static str> {
    if super::tune::rec_up() != 0 {
        return Some("rec_up is not 0");
    }
    if super::tune::core2_up() != 0 && super::tune::fuse_war() >= 4 {
        // (A recorded upload's `fuse_war` mark, `FW_UP_PENDING`, is set at record and stays when its batch is
        // dropped: refused rather than cleared in `drop_packed`.)
        return Some("fuse_war is 4 or more with core2_up 1 or more");
    }
    if super::tune::split_every() != 0 {
        return Some("split_every is not 0");
    }
    if super::tune::core2_pass() != 0 && super::tune::rc3_label() != 0 {
        return Some("core2_pass is not 0 with rc3_label not 0");
    }
    if super::tune::xwait_skip() {
        return Some("xwait_skip is on");
    }
    if super::tune::ingest_scout() != 0 {
        return Some("ingest_scout is not 0 (the planner uses the scout's thread)");
    }
    static ENV: OnceLock<Option<&'static str>> = OnceLock::new();
    let env = |n: &str| std::env::var(n).ok();
    let e = *ENV.get_or_init(|| {
        if env("DS_GPU_SYNC").as_deref() == Some("1") {
            Some("DS_GPU_SYNC is 1")
        } else if super::resident::wanted() || super::resident::mirror_wanted() {
            Some("DS_RESIDENT is set (residency or mirror mode)")
        } else if env("DS_MM_LAZY").as_deref() == Some("1") {
            Some("DS_MM_LAZY is 1")
        } else if env("DS_CAPTURE").is_some() {
            Some("frame capture is on")
        } else {
            None
        }
    });
    if e.is_some() {
        return e;
    }
    if super::capture::capturing() {
        return Some("frame capture is on");
    }
    None
}

/// What was last logged: None nothing, Some(None) on, Some(Some(why)) fell back.
static LOGGED: Mutex<Option<Option<&'static str>>> = Mutex::new(None);

/// Whether core2 runs now (read live: `tune core2` may change). Logs a change once; with
/// `tune core2` 0 it logs nothing.
pub fn enabled() -> bool {
    if super::tune::core2() == 0 {
        if super::tune::core2_ind() != 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::info!("core2: core2_ind needs core2 1; ignored"));
        }
        let mut g = LOGGED.lock();
        if g.take().is_some_and(|l| l.is_none()) {
            crate::info!("core2: off");
        }
        return false;
    }
    let r = refusal();
    let mut g = LOGGED.lock();
    if *g != Some(r) {
        *g = Some(r);
        match r {
            Some(why) => crate::info!("core2: falling back to the old core: {why}"),
            None => crate::info!("core2: on (piece {} commands, at most {} uncommitted pieces)", super::tune::core2_piece(), super::tune::core2_cap()),
        }
    }
    r.is_none()
}

/// The re-record and read-hit text of the `core2` line: re-records a flip by reason, commit read
/// hits a flip by writer with the mean write range, hits by a recorded piece by distance in pieces.
fn rerecord_report(flips: f64) -> String {
    let per = |n: u64| n as f64 / flips;
    // (Lane fclr: `ClearChanged` shows only when it happened, so the line at `tune core2_aclr` 0 is as before.)
    let rr: Vec<String> = sets::Rerecord::ALL.iter().filter(|r| !matches!(**r, sets::Rerecord::ClearChanged | sets::Rerecord::SegCardData | sets::Rerecord::SegEffect | sets::Rerecord::SegVersion) || RERECORDS[**r as usize].load(Ordering::Relaxed) != 0).map(|r| format!("{} {:.2}", r.name(), per(RERECORDS[*r as usize].load(Ordering::Relaxed)))).collect();
    const WHO: [&str; 5] = ["recorded piece", "committer", "other queue", "CP effect", "CPU write"];
    let hits: Vec<String> = (0..5)
        .map(|k| {
            let (n, b) = (HIT_N[k].load(Ordering::Relaxed), HIT_BYTES[k].load(Ordering::Relaxed));
            if n == 0 { format!("{} 0", WHO[k]) } else { format!("{} {:.2} (mean write range {} bytes)", WHO[k], per(n), b / n) }
        })
        .collect();
    let d: Vec<u64> = HIT_DIST.iter().map(|x| x.load(Ordering::Relaxed)).collect();
    format!(
        "re-records a flip by reason: {}; commit read hits a flip by writer: {}; hits by a recorded piece by its distance in pieces a flip: 1 {:.2}, 2 to 3 {:.2}, 4 to 7 {:.2}, 8 and more {:.2}; CardData hits a flip whose overlap lies in a copy destination: writer copy, own queue {:.2}, compute copy {:.2}, other writers {:.2}; CardData hits only over served words {:.2}",
        rr.join(", "),
        hits.join(", "),
        per(d[0]),
        per(d[1]),
        per(d[2]),
        per(d[3]),
        per(HIT_COPY[1].load(Ordering::Relaxed)),
        per(HIT_COPY[2].load(Ordering::Relaxed)),
        per(HIT_COPY[0].load(Ordering::Relaxed)),
        per(CD_SERVED.load(Ordering::Relaxed))
    )
}

/// The committer's commands by source (X4H), a flip, and the unclaimed command pieces behind a hard
/// block. The sources are added where `C_CM_CMDS` is, so they sum to it.
fn cmd_source_report(flips: f64) -> String {
    let per = |n: u64| n as f64 / flips;
    let mut gb: Vec<(&'static str, u64)> = GIVEBACK_CMDS.lock().iter().map(|(k, v)| (*k, *v)).collect();
    gb.sort_by(|a, b| b.1.cmp(&a.1));
    let gb: Vec<String> = gb.iter().take(14).map(|(k, v)| format!("{k} {:.1}", per(*v))).collect();
    let mut rr: Vec<(&'static str, u64)> = sets::Rerecord::ALL.iter().map(|r| (r.name(), RERECORD_CMDS[*r as usize].load(Ordering::Relaxed))).filter(|x| x.1 != 0).collect();
    rr.sort_by(|a, b| b.1.cmp(&a.1));
    let rr: Vec<String> = rr.iter().map(|(k, v)| format!("{k} {:.1}", per(*v))).collect();
    format!(
        "committer commands a flip by source: give-back rests {:.0} (by reason: {}), re-records {:.0} (by reason: {}), pieces no recorder reached {:.0}, other {:.0}; unclaimed command pieces behind a hard block a flip {:.1} (commands {:.1})",
        per(c(C_SRC_GIVEBACK)),
        if gb.is_empty() { "none".to_string() } else { gb.join(", ") },
        per(c(C_SRC_RERECORD)),
        if rr.is_empty() { "none".to_string() } else { rr.join(", ") },
        per(c(C_SRC_UNREACHED)),
        per(c(C_SRC_OTHER)),
        per(c(C_BEHIND_HARD)),
        per(c(C_BEHIND_HARD_CMDS))
    )
}

/// The `core2` line of `profile report` (empty while it never ran).
pub fn report() -> String {
    let flips = super::FRAMES.load(Ordering::Relaxed).saturating_sub(BASE_FRAMES.load(Ordering::Relaxed)).max(1) as f64;
    let ind = ind::report(flips) + &copy::report(flips) + &copy::cover_report(flips) + &cplan::report(flips) + &rr3::report(flips) + &rcsc::report(flips);
    if c(C_SUBS) == 0 && c(C_CM_PIECES) == 0 {
        return ind;
    }
    let per = |n: u64| n as f64 / flips;
    let ms = |ns: u64| ns as f64 / 1e6 / flips;
    let cm_cmds = c(C_CM_CMDS);
    let planned = c(C_CMDS).max(1);
    let wait = |i: usize| per(c(C_WAIT + i));
    let rec_cmds = c(C_REC_CMDS);
    let mut gb: Vec<(&'static str, u64)> = GIVEBACKS.lock().iter().map(|(k, v)| (*k, *v)).collect();
    gb.sort_by(|a, b| b.1.cmp(&a.1));
    let gb: Vec<String> = gb.iter().take(14).map(|(k, v)| format!("{k} {:.2}", per(*v))).collect();
    // (With `core2_ind` 0 every indirect draw the walk passes puts its offset registers in `unknown`,
    // and the planner claims no piece after one: the recorders have nothing to do.)
    let idle = if super::tune::core2_rec() != 0 && super::tune::core2_ind() == 0 { "recorders idle: core2_ind 0; " } else { "" };
    let claims = planner::claim_report(flips);
    let claims = if claims.is_empty() { claims } else { format!("{claims}; {}", super::exec::full_wait_line(flips)) };
    let claims = if claims.is_empty() { claims } else { format!("; {claims}") };
    let lift = planner::lift_report(flips);
    let claims = if lift.is_empty() { claims } else { format!("{claims}; {lift}") };
    let claims = format!("{claims}; {}; {}; {}", up_report(flips), efx_report(flips), cmd_source_report(flips));
    let simg = simg_report(flips);
    let claims = if simg.is_empty() { claims } else { format!("{claims}; {simg}") };
    let rec = format!(
        "{idle}recorders {} (tune core2_rec): pieces recorded in a recorder a flip {:.1} (whole {:.1}, in part {:.1}, none {:.1}); commands recorded by recorders a flip {:.0} ({:.1}% of commands in pieces), by the committer {:.0} ({:.1}%); recorders busy {:.2} ms a flip; give-backs a flip by reason: {}; {}{}",
        super::tune::core2_rec(),
        per(c(C_REC_PIECES)),
        per(c(C_REC_WHOLE)),
        per(c(C_REC_PART)),
        per(c(C_REC_NONE)),
        per(rec_cmds),
        rec_cmds as f64 * 100.0 / planned as f64,
        per(cm_cmds),
        cm_cmds as f64 * 100.0 / planned as f64,
        ms(c(C_REC_NS)),
        format!("{}; claims where the view was raised above Piece::want a flip {:.1}{}", if gb.is_empty() { "none".to_string() } else { gb.join(", ") }, planner::view_raised(flips), nbs_report(flips)),
        rerecord_report(flips),
        claims
    );
    // (Cycles to ms a flip: take, check, result_check, push, run, then the total less those.)
    let hz = super::threadcpu::tsc_hz();
    let pt = |i: usize| PH[i].load(Ordering::Relaxed) as f64 * 1e3 / hz / flips;
    let parts = [pt(PH_TAKE), pt(PH_CHECK), pt(PH_RESULT), pt(PH_PUSH), pt(PH_RUN)];
    let phase_ms = [parts[0], parts[1], parts[2], parts[3], parts[4], (pt(PH_TOTAL) - parts.iter().sum::<f64>()).max(0.0)];
    // (The parts of the `core2` line after the phase field: the committer's counters by part, lock and the history.)
    let mut extra = String::new();
    let cyc = |x: &AtomicU64| x.load(Ordering::Relaxed) as f64 * 1e3 / hz / flips;
    let po: Vec<f64> = PO.iter().map(cyc).collect();
    let tk: Vec<f64> = PT.iter().map(cyc).collect();
    // (Lane OTH: its parts print after submit while `tune core2_oth` is 1 or more or a counter is not 0.)
    let oth_on = oth::active();
    let oth_parts = if oth_on {
        let reap = if super::tune::core2_oth() >= 2 || po[PO_REAP] > 0.0 { format!(", reap {:.2}", po[PO_REAP]) } else { String::new() };
        format!(", sub {:.2}, drop_piece {:.2}, drop_out {:.2}, runx {:.2}{}", po[PO_SUB], po[PO_DROP_PIECE], po[PO_DROP_OUT], po[PO_RUNX], reap)
    } else {
        String::new()
    };
    extra.push_str(&format!(
        "; committer other ms a flip by part: prune {:.2}, absorb {:.2}, add_run {:.2}, waits {:.2}, giveback {:.2}, actions {:.2}, submit {:.2}{}, rest {:.2}",
        po[PO_PRUNE],
        po[PO_ABSORB],
        po[PO_ADD_RUN],
        po[PO_WAITS],
        po[PO_GIVEBACK],
        po[PO_ACTIONS],
        po[PO_SUBMIT],
        oth_parts,
        (phase_ms[5] - po.iter().sum::<f64>()).max(0.0)
    ));
    for s in oth::report(flips, hz) {
        extra.push_str(&format!("; {s}"));
    }
    if let Some(s) = sub::report(flips, hz) {
        extra.push_str(&format!("; {s}"));
    }
    let abs = copy::absorb_report(flips);
    if !abs.is_empty() {
        extra.push_str(&format!("; {abs}"));
    }
    let take_rest = (parts[0] - tk.iter().sum::<f64>()).max(0.0);
    extra.push_str(&format!(
        "; committer take ms a flip by part: wait planner {:.2}, wait recorders {:.2}, lock {:.2}, rest {:.2}",
        tk[PT_PLANNER],
        tk[PT_RECORDERS],
        tk[PT_LOCK],
        take_rest
    ));
    // (Lane TAKE: only while `tune core2_take` is 1 or more or a counter is not 0.)
    if let Some(s) = planner::take_report(flips, hz, take_rest) {
        extra.push_str(&format!("; {s}"));
    }
    extra.push_str(&format!("; {}", super::flightrec::c2lock_report(flips)));
    extra.push_str(&format!("; {}", super::exec::hist_stat_report()));
    extra.push_str(&format!("; {}", planner::floor_report()));
    extra.push_str(&format!("; {}", planner::wake_report(flips, hz)));
    extra.push_str(&format!("; {}", planner::fuse_report(flips)));
    if let Some(s) = planner::cpw_report(flips, hz) {
        extra.push_str(&format!("; {}", s));
    }
    extra.push_str(&format!("; {}", planner::order_report(flips)));
    extra.push_str(&format!("; {}", committer::check_report(flips, hz)));
    extra.push_str(&format!("; {}", super::exec::hist_walk_report(flips)));
    let c3b = super::exec::c3b_report(flips);
    if !c3b.is_empty() {
        extra.push_str(&format!("; {c3b}"));
    }
    extra.push_str(&format!("; {}", copy::aged_report(flips)));
    for line in [planner::pcount_report(flips), committer::pcount_report(flips, hz), committer::rck_report(flips, hz), committer::c42_report(flips), committer::push_report(flips, hz), committer::walk_report(flips, hz), committer::walk_check_report(flips)] {
        if !line.is_empty() {
            extra.push_str(&format!("; {line}"));
        }
    }
    // (Lane PASS: only while `tune core2_pass` is above 0 or a counter is not 0.)
    let seg = segment::seg_report(flips, hz);
    if !seg.is_empty() {
        extra.push_str(&format!("; {seg}"));
    }
    // (Lane fclr: only while `tune core2_l2n` is 1 or a counter is not 0.)
    if let Some(l) = super::exec::fclr_report(flips) {
        extra.push_str(&format!("; {l}"));
    }
    // (Lane DCL: only while `tune core2_aclr` is 2, `core2_x3i` is not 0 or a counter is not 0.)
    if let Some(l) = super::exec::dcl_report(flips) {
        extra.push_str(&format!("; {l}"));
    }
    let vend = copy::vend_report(flips);
    if !vend.is_empty() {
        extra.push_str(&format!("; {vend}"));
    }
    let rdw = copy::rdw_report(flips);
    if !rdw.is_empty() {
        extra.push_str(&format!("; {rdw}"));
    }
    // (Lane RCS: only while `tune core2_rcs` is 1 or 2 or a counter is not 0.)
    let rcs_line = rcs::report(flips, hz, c(C_REC_PIECES), c(C_REC_CMDS), c(C_REC_NS));
    if !rcs_line.is_empty() {
        extra.push_str(&format!("; {rcs_line}"));
    }
    format!(
        "    core2 ({}, {:.0} flips): pieces a flip {:.1} (horizon {:.2}), commands in pieces a flip {:.0}; committer recorded {} of {} commands in pieces ({:.1}%), pieces {} of {}, horizon runs {}, {}; walk misses a flip {:.2} (state {}, hash {}, chain {}, reads {}, order {}, planner lost {}; first state diffs logged); walk re-reads on unmapped memory a flip {:.2}; walk re-read passes a flip: from the table {:.1}, by the system query {:.1}; label reads a flip: from the table {:.1}, by the system query {:.1}; waits a flip W1 {:.1} W2 {:.1} W3 {:.1} W4 {:.2} W5 {:.2}; title timestamps by the planner a flip {:.1}; epochs ended by the planner a flip: submissions {:.1}, W2 {:.1}; ms a flip: committer {:.2} (waiting for the planner {:.2}), planner busy {:.2}; committer ms a flip by phase: take {:.2}, state check {:.2}, result check {:.2}, push {:.2}, run {:.2}, other {:.2}{}; planner at the cap {}; restarts {}; most pieces waiting {}{}\n",
        if enabled() { "on" } else { "off" },
        flips,
        per(c(C_PIECES)),
        per(c(C_HORIZONS)),
        per(c(C_CMDS)),
        cm_cmds,
        c(C_CMDS),
        cm_cmds as f64 * 100.0 / planned as f64,
        c(C_CM_PIECES),
        c(C_PIECES),
        c(C_CM_HORIZON_RUNS),
        rec,
        per(c(C_MISS_HASH) + c(C_MISS_CHAIN) + c(C_MISS_READS) + c(C_MISS_STATE) + c(C_MISS_ORDER) + c(C_MISS_LOST)),
        c(C_MISS_STATE),
        c(C_MISS_HASH),
        c(C_MISS_CHAIN),
        c(C_MISS_READS),
        c(C_MISS_ORDER),
        c(C_MISS_LOST),
        per(super::cp::WALK_UNMAPPED.load(Ordering::Relaxed)),
        per(super::cp::WALK_PASSES[0].load(Ordering::Relaxed)),
        per(super::cp::WALK_PASSES[1].load(Ordering::Relaxed)),
        per(super::cp::LABEL_READS[0].load(Ordering::Relaxed)),
        per(super::cp::LABEL_READS[1].load(Ordering::Relaxed)),
        wait(0),
        wait(1),
        wait(2),
        wait(3),
        wait(4),
        per(c(C_TS)),
        per(c(C_EPOCH_SUB)),
        per(c(C_EPOCH_W2)),
        ms(c(C_CM_NS)),
        ms(c(C_CM_WAIT_NS)),
        ms(c(C_PLAN_NS)),
        phase_ms[0],
        phase_ms[1],
        phase_ms[2],
        phase_ms[3],
        phase_ms[4],
        phase_ms[5],
        extra,
        c(C_CAP_STALLS),
        c(C_RESTARTS),
        c(C_DEPTH_MAX),
        planner::horizon_causes()
    ) + &ind
}
