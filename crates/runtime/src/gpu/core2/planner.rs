//! The planner (on the scout's thread): it walks the graphics queue's submissions as the title
//! queues them, follows the register state, and cuts each command buffer into pieces
//! (`tune core2_piece` commands each). It also ends front end 2 epochs at the title's
//! synchronization points (draft 8.3), writes the title's GPU timestamps in stream order (6.5),
//! and tags each wait W1 to W5 (6.3).
//!
//! It plans a whole submission at a time. A packet whose effect it cannot know ahead (COND_EXEC,
//! REWIND, BRANCH, COPY_DATA into a register, a bad packet) makes a Horizon piece: the
//! committer runs the rest of the submission itself and the planner starts again after it,
//! from the committer's state. A walk miss found by the committer does the same.
//!
//! Locks, both leaves: `SH` (the committer, the submit path and the planner) and `PL` (only the
//! scout thread).

use super::piece::*;
use super::super::cp::{self, Cp, Step, WalkEnd, WalkPkt, WalkSink, WalkState, addr64};
use super::copy::{self, K_EVAL, K_MADE, K_NS, K_REF_BUSY, K_REF_SHAPE, K_REF_THROUGH_REF, K_REF_THROUGH_UNSURE, K_THROUGH, K_EVICTED};
use super::rcs;
use super::recorder::RecOut;
use super::segment::{self, Route, SEG_MAX};
use super::super::flightrec;
use super::{C_CAP_STALLS, C_CMDS, C_DEPTH_MAX, C_EPOCH_SUB, C_EPOCH_W2, C_HORIZONS, C_PIECES, C_PLAN_NS, C_SUBS, C_TS, C_WAIT, add, count};
use crate::hle::libs::agc_cmd::{DS_MAGIC, op, pop};
use parking_lot::{Condvar, Mutex};
use std::collections::{BTreeMap, HashMap, VecDeque};

/// Earlier versions' words a version keeps (as `forward`'s `EARLIER_MAX`).
const EARLIER_MAX: usize = 8;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

/// Submissions, pieces and the generation, shared between the committer, the submit path and
/// the planner.
struct Shared {
    /// Bumped at every start, restart and leave: older pieces are void.
    gn: u64,
    active: bool,
    /// The pieces planned and not yet committed, in order.
    pieces: VecDeque<Entry>,
    /// The newest submission the planner began planning in this generation.
    planned: u64,
    /// Submissions fed by the title's submit path or offered by the committer, by number.
    inbox: BTreeMap<u64, Vec<(u64, u32)>>,
    /// The newest submission the committer has taken (numbers below it that are not in the
    /// inbox are control entries).
    popped: u64,
    /// The state and the submission the planner starts at (a start or a restart).
    start: Option<(WalkState, u64)>,
}

/// A planned piece and who has it.
struct Entry {
    piece: Arc<Piece>,
    st: St,
    /// When it was planned (the lift's delay, draft 1j).
    planned_at: Instant,
    /// A wait the committer passed did not pass at once after a recorder took it: its result is
    /// dropped when the recorder completes (`redo_after`).
    stale: bool,
    /// How scans lifted its hold (a blocking piece).
    lift: LiftSlot,
    /// `exec::next_seq()` less one when a recorder claimed it (0: not claimed): every write
    /// pushed from this sequence on is after what the recorder may have read (draft 1c).
    s0: u64,
    /// `tune core2_cpw` 1: the tsc of the claim, the scan index it was claimed at, whether a hold passed
    /// in that scan was lifted fewer than 16 entries ahead of it, and the tsc the committer first
    /// waited for it as the front (0: not yet). Counting only.
    ctsc: u64,
    cdist: u32,
    cfresh: bool,
    ep: u64,
    /// `tune core2_cpw` 3 (lane CPX2): how the blocking piece ahead of it was passed at the claim: 0 no
    /// blocking piece ahead, 1 lifted by memory, 2 by a promise, 3 already committed, 4 other.
    chsrc: u8,
    /// The compute queues' versions its readers may be served (S3b-4): the plan's at the time the
    /// piece was planned, and those the claim-time lookup added when a hold before it lifted.
    foreign: Arc<[Arc<super::cplan::CVersion>]>,
    /// The oldest `p0` of `foreign` (`u64::MAX`: none): the write history is kept back to it
    /// (`history_floor`).
    fmin: u64,
    /// What a claim scan and `finish` need of the piece, copied at the publish so that they read no
    /// piece (`tune core2_wake` 1): a horizon, a blocking piece (and whether the block is hard, and
    /// its kind), a barrier piece, and `claimable_shape`.
    horizon: bool,
    block: bool,
    hard_block: bool,
    block_kind: u8,
    barrier: bool,
    shape: bool,
    /// Lane PASS: the piece holds a committer-packet run (`Piece::cpk`): once it is committed a recorder
    /// may find a label or memory changed, as after a barrier piece.
    cpk: bool,
    /// Exact copies of `piece.id` and `piece.min_p0` (never changed after the cut), so that `floor_of`,
    /// `redo_in` and `complete` read no piece (`tune core2_take` 2).
    id: u64,
    mp0: u64,
}

/// The entry of a piece the planner publishes.
fn new_entry(piece: Arc<Piece>) -> Entry {
    Entry {
        foreign: piece.foreign.clone(),
        fmin: foreign_min(&piece.foreign),
        horizon: piece.kind == PieceKind::Horizon,
        block: piece.block,
        hard_block: piece.hard_block,
        block_kind: piece.block_kind,
        barrier: piece.barrier,
        cpk: piece.cpk > 0,
        shape: claimable_shape(&piece),
        id: piece.id,
        mp0: piece.min_p0,
        piece,
        st: St::Planned,
        planned_at: Instant::now(),
        stale: false,
        lift: LiftSlot::default(),
        s0: 0,
        ctsc: 0,
        cdist: 0,
        cfresh: false,
        ep: 0,
        chsrc: 0,
    }
}

/// Holds of queued blocking entries a scan can lift and has not lifted (`block` and not `hard_block`,
/// `lift.src` 0), kept under `SH`; `poke` reads it (`tune core2_wake` 2).
static UNLIFTED: AtomicU64 = AtomicU64::new(0);

/// One hold less in `UNLIFTED` (never below 0).
fn unlifted_sub() {
    let _ = UNLIFTED.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_sub(1));
}

/// The oldest `p0` of the versions in `v` (`u64::MAX`: none).
/// `tune core2_rdw` 1 and up: a version ends (reason 0 held, 1 dead, 2 refused); it goes to the grave
/// of ended ones, and is counted if an unfinished batch still writes its destination.
fn rdw_note_ended(v: &Version, done: u64, reason: u8) {
    copy::note_ended(v.dst.0, v.dst.1, v.seq.load(Ordering::Acquire), reason);
    if rdw_unfinished(v, done) {
        copy::count(copy::K_RDW_ENDED_UNF + reason as usize);
    }
}

/// An unfinished batch (later than `done`) is noted as writing the version's destination.
fn rdw_unfinished(v: &Version, done: u64) -> bool {
    super::super::exec::inflight_latest(&[v.dst]).is_some_and(|s| s > done)
}

fn foreign_min(v: &[Arc<super::cplan::CVersion>]) -> u64 {
    v.iter().map(|x| x.p0).min().unwrap_or(u64::MAX)
}

/// The oldest `p0` in the planner's own set of compute queues' versions, published by the planner
/// when the set changes (`history_floor` reads it, as it cannot take the planner's lock).
static FOREIGN_MIN_P0: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// Most compute queue versions a planner or an entry keeps (the oldest go).
const FOREIGN_MAX: usize = 512;

/// Adds version `a` to the set `v` (by id): the versions of the same queue over an overlapping
/// destination with a lower id go (a newer copy replaces an older one, which no reader may be
/// served instead); it is not added when a newer one of its queue overlaps it. True: `v` changed.
fn add_foreign(v: &mut Vec<Arc<super::cplan::CVersion>>, a: &Arc<super::cplan::CVersion>) -> bool {
    let over = |x: &Arc<super::cplan::CVersion>| x.queue == a.queue && x.dst.0 < a.dst.0 + a.dst.1 && a.dst.0 < x.dst.0 + x.dst.1;
    if v.iter().any(|x| x.id == a.id || (over(x) && x.id > a.id)) {
        return false;
    }
    v.retain(|x| !(over(x) && x.id < a.id));
    v.push(a.clone());
    true
}

/// `cur` with the versions of `add` it has not got (by id, `add_foreign`), sorted by (destination,
/// id); None when nothing changed.
fn merge_foreign(cur: &Arc<[Arc<super::cplan::CVersion>]>, add: &[Arc<super::cplan::CVersion>]) -> Option<Arc<[Arc<super::cplan::CVersion>]>> {
    let mut v: Vec<Arc<super::cplan::CVersion>> = cur.to_vec();
    let mut changed = false;
    for a in add {
        if a.bad.load(Ordering::Relaxed) == 0 {
            changed |= add_foreign(&mut v, a);
        }
    }
    if !changed {
        return None;
    }
    if v.len() > FOREIGN_MAX {
        v.sort_by_key(|x| x.id);
        v.drain(..v.len() - FOREIGN_MAX);
    }
    v.sort_by_key(|x| (x.dst.0, x.id));
    Some(v.into())
}

/// What the claim scans keep of a blocking entry: how its hold lifted, the promises seen for its
/// waits, and the epoch a lift on a CPU-written label began.
#[derive(Default)]
struct LiftSlot {
    /// 0 not lifted yet, 1 by memory, 2 by a promise.
    src: u8,
    /// The view of a lift the last scan found (`tune core2_wake` 2); valid while `pgen` is the promise
    /// generation of that scan.
    ready: Option<u64>,
    epoch: u64,
    /// `PROMISE_GEN` when the promises of its waits were last looked at, and what they said.
    pgen: u64,
    pcache: Vec<Option<(u64, u32)>>,
}

enum St {
    /// Nobody has it.
    Planned,
    /// A recorder is recording it.
    Recording,
    /// A recorder is done (or gave it back).
    Done(Box<RecOut>),
    /// The committer has it (it stays in the queue until `finish`).
    Committing,
}

/// Drops what a cleared piece holds (a recorder's batches are given back to their slots).
fn drop_entries(list: VecDeque<Entry>) {
    for e in list {
        if let St::Done(out) = e.st {
            out.release();
        }
    }
}

static SH: Mutex<Shared> = Mutex::new(Shared { gn: 0, active: false, pieces: VecDeque::new(), planned: 0, inbox: BTreeMap::new(), popped: 0, start: None });
static CV: Condvar = Condvar::new();
/// `tune core2_wake` 1 and 2: the committer waits on `CV_C`, recorders on `CV_R` (both with `SH`).
static CV_C: Condvar = Condvar::new();
static CV_R: Condvar = Condvar::new();

// What woke recorders (Y.4): each notify site tags its cause before it notifies; a recorder whose scan
// found nothing counts the cause of the wake it came from (`WK_*`). `WK_TIMEOUT`: its wait ended by
// time; `WK_OTHER`: the first scan of a claim call, a restart or a leave.
const WK_FINISH: u8 = 0;
const WK_COMPLETE: u8 = 1;
const WK_CYCLE: u8 = 2;
const WK_REDO: u8 = 3;
const WK_POKE: u8 = 4;
const WK_TIMEOUT: u8 = 5;
const WK_OTHER: u8 = 6;
/// `tune core2_take` 3: a recorder that claimed woke the next one.
const WK_CHAIN: u8 = 7;
const WK_N: usize = 8;
const WK_NAMES: [&str; WK_N] = ["finish", "complete", "cycle", "redo_after", "poke", "timeout", "other", "chain"];
static WAKE_LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(WK_OTHER);
/// Recorder scans that found nothing, by what woke them.
static EMPTY_BY: [std::sync::atomic::AtomicU64; WK_N] = [const { std::sync::atomic::AtomicU64::new(0) }; WK_N];

/// Wakes everyone waiting on `SH` (the committer and the recorders), tagged with its cause.
fn wake_all(cause: u8) {
    WAKE_LAST.store(cause, Ordering::Relaxed);
    if super::super::tune::core2_wake() == 0 {
        CV.notify_all();
    } else {
        CV_C.notify_all();
        CV_R.notify_all();
    }
}

/// `tune core2_take` 3 with `core2_fuse` 1 and `core2_wake` 1 or more: one recorder is woken a wake, and a
/// recorder that claims wakes the next.
#[inline]
fn one_on() -> bool {
    take_lvl() >= 3 && super::super::tune::core2_fuse() != 0 && super::super::tune::core2_wake() >= 1
}

/// Wakes one recorder (`one_on`), tagged with its cause.
fn wake_one_recorder(cause: u8) {
    WAKE_LAST.store(cause, Ordering::Relaxed);
    TB_ONE.fetch_add(1, Ordering::Relaxed);
    if cause == WK_CHAIN {
        TB_CHAIN.fetch_add(1, Ordering::Relaxed);
    }
    CV_R.notify_one();
}

/// The wake after the planner published pieces: the committer, and the recorders (`one_on`: one of them).
fn wake_cycle() {
    if one_on() {
        wake_committer(WK_CYCLE);
        wake_one_recorder(WK_CYCLE);
    } else {
        wake_all(WK_CYCLE);
    }
}

/// Wakes the recorders (with `tune core2_wake` 0: everyone, on the one condition variable).
fn wake_recorders(cause: u8) {
    WAKE_LAST.store(cause, Ordering::Relaxed);
    if super::super::tune::core2_wake() == 0 {
        CV.notify_all();
    } else {
        CV_R.notify_all();
    }
}

/// Wakes the committer (with `tune core2_wake` 0: everyone, on the one condition variable).
fn wake_committer(cause: u8) {
    WAKE_LAST.store(cause, Ordering::Relaxed);
    if super::super::tune::core2_wake() == 0 {
        CV.notify_all();
    } else {
        CV_C.notify_all();
    }
}

// The committer's waits in `take` (Y.4), by cause (`TW_*`): the count of `wait_for` calls and the cycles
// waited. Planner not started on the submission: `planned` is below it and the planner is not planning
// it; planning in progress: the planner is planning it; after a restart: the first take after the
// planner was started again; front Recording: the front piece is being recorded; other: a queue that
// is empty with the submission planned.
const TW_NOT_STARTED: usize = 0;
const TW_PLANNING: usize = 1;
const TW_RESTART: usize = 2;
const TW_RECORDING: usize = 3;
const TW_OTHER: usize = 4;
const TW_N: usize = 5;
const TW_NAMES: [&str; TW_N] = ["planner not started on the submission", "planning in progress", "after a restart", "front Recording", "other"];
static TW_COUNT: [std::sync::atomic::AtomicU64; TW_N] = [const { std::sync::atomic::AtomicU64::new(0) }; TW_N];
static TW_CYCLES: [std::sync::atomic::AtomicU64; TW_N] = [const { std::sync::atomic::AtomicU64::new(0) }; TW_N];
/// The submission the planner is planning (its number plus one; 0: none).
static PLANNING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// `tune core2_cpw` 1: front Recording episodes by claim distance (0 to 3, 4 to 15, 16 and more), those
// behind a hold lifted fewer than 16 entries ahead, the claim age at arrival (cycles), and the cycles
// from arrival to Done with the pieces counted.
static CPW_EP: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static CPW_FRESH: AtomicU64 = AtomicU64::new(0);
static CPW_AGE: AtomicU64 = AtomicU64::new(0);
static CPW_DONE: AtomicU64 = AtomicU64::new(0);
static CPW_DONE_N: AtomicU64 = AtomicU64::new(0);
// `tune core2_cpw` 1 and up: the commands of the waited front pieces. At 2 (lane CPX): the cuts the small
// cap made, for the first and the second piece behind a hold.
static CPW_CMDS: AtomicU64 = AtomicU64::new(0);
static CPX_CUT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
// `tune core2_cpw` 3 and up (lane CPX2), counting only. Waited front pieces (episodes) by the `BK_*` of the
// blocking piece ahead (0: none): count and commands; those behind a liftable hold by how the claim passed
// it (memory, promise, committed, other); by command pieces behind the blocking piece (0, 1, 2-3, 4-7,
// 8+); by commands (under 8, 8-15, 16-31, 32+). Blocking pieces cut by kind, and those not a barrier piece.
// The census of command pieces behind a blocking piece: [liftable, hard][position 1, 2, 3-8, 9+][pieces,
// commands, at least 8, at least 16]. Capped cuts of levels 4 and 5 behind a liftable hold and behind a hard block.
static EPB_N: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
static EPB_C: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
static EPL_N: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static EPL_C: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static EPP_N: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static EPP_C: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static EPS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static BLK_CUT: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
static BLK_NOT_BAR: AtomicU64 = AtomicU64::new(0);
static CEN: [[[AtomicU64; 4]; 4]; 2] = [const { [const { [const { AtomicU64::new(0) }; 4] }; 4] }; 2];
static CAP_L: AtomicU64 = AtomicU64::new(0);
static CAP_H: AtomicU64 = AtomicU64::new(0);

/// "front Recording episodes a flip ..." (`core2` line); None while `core2_cpw` is 0 and nothing counted.
pub fn cpw_report(flips: f64, hz: f64) -> Option<String> {
    let c = |a: &AtomicU64| a.load(Ordering::Relaxed);
    let n: u64 = CPW_EP.iter().map(c).sum();
    if super::super::tune::core2_cpw() == 0 && n == 0 && c(&CPW_DONE_N) == 0 {
        return None;
    }
    let us = |cyc: u64, k: u64| if k == 0 { 0.0 } else { cyc as f64 * 1e6 / hz / k as f64 };
    let text = format!(
        "front Recording episodes a flip {:.1} (claim distance 0-3 {:.1}, 4-15 {:.1}, 16+ {:.1}), behind a fresh lift {:.1}; claim age at arrival (mean) {:.1} us; arrival to done (mean) {:.1} us; waited front piece commands (mean) {:.1}; capped cuts behind a hold a flip (tune core2_cpw 2): first {:.2}, second {:.2}",
        n as f64 / flips,
        c(&CPW_EP[0]) as f64 / flips,
        c(&CPW_EP[1]) as f64 / flips,
        c(&CPW_EP[2]) as f64 / flips,
        c(&CPW_FRESH) as f64 / flips,
        us(c(&CPW_AGE), n),
        us(c(&CPW_DONE), c(&CPW_DONE_N)),
        if n == 0 { 0.0 } else { c(&CPW_CMDS) as f64 / n as f64 },
        c(&CPX_CUT[0]) as f64 / flips,
        c(&CPX_CUT[1]) as f64 / flips
    );
    let lvl = super::super::tune::core2_cpw();
    Some(if lvl >= 3 { format!("(tune core2_cpw {}) {}{}", lvl, text, cpw3_text(flips)) } else { text })
}

/// The text `tune core2_cpw` 3 and up adds to the CPW line (lane CPX2). Kinds with 0 are left out.
fn cpw3_text(flips: f64) -> String {
    let c = |a: &AtomicU64| a.load(Ordering::Relaxed);
    let mean = |cc: u64, n: u64| if n == 0 { 0.0 } else { cc as f64 / n as f64 };
    let row = |name: &str, n: u64, cc: u64| format!("{} {:.2} ({:.1})", name, n as f64 / flips, mean(cc, n));
    let mut kinds: Vec<String> = Vec::new();
    for k in 1..10 {
        if c(&EPB_N[k]) > 0 {
            kinds.push(row(BK_NAMES[k], c(&EPB_N[k]), c(&EPB_C[k])));
        }
    }
    if c(&EPB_N[0]) > 0 {
        kinds.push(row("none", c(&EPB_N[0]), c(&EPB_C[0])));
    }
    let mut cut: Vec<String> = Vec::new();
    for k in 1..10 {
        if c(&BLK_CUT[k]) > 0 {
            cut.push(format!("{} {:.2}", BK_NAMES[k], c(&BLK_CUT[k]) as f64 / flips));
        }
    }
    let pos_names = ["first", "second", "3-4", "5-8", "9+"];
    let pos: Vec<String> = (0..5).map(|b| row(pos_names[b], c(&EPP_N[b]), c(&EPP_C[b]))).collect();
    let siz_names = ["under 8", "8-15", "16-31", "32+"];
    let siz: Vec<String> = (0..4).map(|b| format!("{} {:.2}", siz_names[b], c(&EPS[b]) as f64 / flips)).collect();
    let cpos = ["1", "2", "3-8", "9+"];
    let cen = |s: usize| -> String {
        (0..4)
            .map(|p| {
                let n = c(&CEN[s][p][0]);
                format!("{} ({:.2}, {:.1}, {:.2}, {:.2})", cpos[p], n as f64 / flips, mean(c(&CEN[s][p][1]), n), c(&CEN[s][p][2]) as f64 / flips, c(&CEN[s][p][3]) as f64 / flips)
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "; waited front pieces by the nearest blocking piece ahead (a flip, mean commands): {}; liftable ones lifted {} / {} / {} / other {:.2}; by command pieces behind it: {}; by commands: {}; blocking pieces cut a flip: {}; not barrier {:.2}; command pieces behind a liftable hold by position (pieces, mean commands, at least 8, at least 16) a flip: {}; the same behind a hard block: {}; capped cuts a flip behind a liftable hold {:.2}, behind a hard block {:.2}",
        kinds.join(", "),
        row("by memory", c(&EPL_N[1]), c(&EPL_C[1])),
        row("by promise", c(&EPL_N[2]), c(&EPL_C[2])),
        row("committed before the claim", c(&EPL_N[3]), c(&EPL_C[3])),
        c(&EPL_N[4]) as f64 / flips,
        pos.join(", "),
        siz.join(", "),
        cut.join(", "),
        c(&BLK_NOT_BAR) as f64 / flips,
        cen(0),
        cen(1),
        c(&CAP_L) as f64 / flips,
        c(&CAP_H) as f64 / flips
    )
}

/// Z.1 counter: how often the committer took `SH` (a take, each wake loop of a take, a finish, a floor,
/// a blocking piece's look, a redo, an offer, a start, a "planned" question). It counts at `tune
/// core2_fuse` 0 too, so the two levels compare. One relaxed add on a line only the committer writes.
static SH_ACQ: AtomicU64 = AtomicU64::new(0);

#[inline]
fn sh_acq() {
    SH_ACQ.fetch_add(1, Ordering::Relaxed);
}

// Lane TAKE (`tune core2_take` 1 and up, counting only): who held `SH` when the committer missed it and for how
// long, how long each kind of holder held it, and the committer's take rest by part. The holder tag is one
// relaxed store after each acquisition; the times are TSC cycles.
const HD_COMMITTER: u8 = 0;
const HD_SCAN: u8 = 1;
const HD_COMPLETE: u8 = 2;
const HD_PLANNER: u8 = 3;
const HD_FEED: u8 = 4;
const HD_OTHER: u8 = 5;
const HD_N: usize = 6;
/// The names of the holders, in the order the report prints them (indexes of `HD_*`).
const HD_ORDER: [(usize, &str); HD_N] = [(1, "recorder scan"), (2, "recorder complete"), (3, "planner"), (4, "title feed"), (0, "committer"), (5, "other")];
static SH_HOLDER: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(HD_OTHER);
/// The committer's `SH` waits at a miss, by the holder tag then (cycles and count).
static HW_NS: [AtomicU64; HD_N] = [const { AtomicU64::new(0) }; HD_N];
static HW_N: [AtomicU64; HD_N] = [const { AtomicU64::new(0) }; HD_N];
// `SH` held (cycles and count) by site: recorder scans that claimed, that found nothing, recorder results, the planner.
const HS_CLAIMED: usize = 0;
const HS_EMPTY: usize = 1;
const HS_COMPLETE: usize = 2;
const HS_PLANNER: usize = 3;
static HELD_NS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static HELD_N: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// The committer's take rest by part (cycles): `fused_front` less its wakes and floor, the wakes, the floor, the
/// batch build (level 2), the unlock.
static TK: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const TK_FRONT: usize = 0;
const TK_WAKES: usize = 1;
const TK_FLOOR: usize = 2;
const TK_BATCH: usize = 3;
const TK_UNLOCK: usize = 4;

#[inline]
fn take_lvl() -> u64 {
    super::super::tune::core2_take()
}

/// Just after an acquisition of `SH` by holder `h`: at level 1 and up the tag is stored and the TSC returned
/// (0 at level 0).
#[inline]
fn hold(h: u8) -> u64 {
    if take_lvl() == 0 {
        return 0;
    }
    SH_HOLDER.store(h, Ordering::Relaxed);
    super::tsc()
}

/// Just before a release of `SH` held since `t` (from `hold`; 0: not timed): the hold is counted at `site`.
#[inline]
fn held(site: usize, t: u64) {
    if t != 0 {
        HELD_NS[site].fetch_add(super::tsc().wrapping_sub(t), Ordering::Relaxed);
        HELD_N[site].fetch_add(1, Ordering::Relaxed);
    }
}

/// A scope-long hold of `SH` timed at its end (declare it after the guard: it drops first).
struct HeldTimer {
    t: u64,
    site: usize,
}

impl HeldTimer {
    #[inline]
    fn new(h: u8, site: usize) -> HeldTimer {
        HeldTimer { t: hold(h), site }
    }
}

impl Drop for HeldTimer {
    #[inline]
    fn drop(&mut self) {
        held(self.site, self.t);
    }
}

/// The committer's lock of `SH`. At level 0 of `tune core2_take` the committer's counted lock; at 1 and up
/// a miss also counts the wait by the holder tag read at the miss, and the committer tags itself.
fn lock_sh_c() -> parking_lot::MutexGuard<'static, Shared> {
    if take_lvl() == 0 {
        return flightrec::lock_c2_k(&SH, flightrec::L_PLANNER);
    }
    if let Some(g) = SH.try_lock() {
        SH_HOLDER.store(HD_COMMITTER, Ordering::Relaxed);
        return g;
    }
    let h = SH_HOLDER.load(Ordering::Relaxed) as usize;
    let t = super::tsc();
    let g = flightrec::lock_c2_k(&SH, flightrec::L_PLANNER);
    HW_NS[h.min(HD_N - 1)].fetch_add(super::tsc().wrapping_sub(t), Ordering::Relaxed);
    HW_N[h.min(HD_N - 1)].fetch_add(1, Ordering::Relaxed);
    SH_HOLDER.store(HD_COMMITTER, Ordering::Relaxed);
    g
}

/// The committer's take rest by part, cycles: front, wakes, floor, batch, unlock (`tune core2_take` 1 and up).
pub fn take_parts() -> [u64; 5] {
    std::array::from_fn(|i| TK[i].load(Ordering::Relaxed))
}

/// The `tune core2_take` segments of the `core2` line, joined by "; " (None while the tune is 0 and nothing
/// counted). `rest_ms`: the committer's take rest ms a flip.
pub fn take_report(flips: f64, hz: f64, rest_ms: f64) -> Option<String> {
    let lvl = take_lvl();
    let c = |a: &AtomicU64| a.load(Ordering::Relaxed);
    let counted = HW_N.iter().chain(HELD_N.iter()).chain(TK.iter()).any(|a| c(a) != 0);
    let batched = [&TB_TAKES, &TB_PIECES, &TB_BACK, &TB_WAKES, &TB_FLOORS].iter().any(|a| c(*a) != 0);
    let one = c(&TB_ONE) != 0 || c(&TB_CHAIN) != 0;
    if lvl == 0 && !counted && !batched && !one {
        return None;
    }
    let ms = |cyc: u64| cyc as f64 * 1e3 / hz / flips;
    let tp = take_parts();
    let other = (rest_ms - tp.iter().map(|&x| ms(x)).sum::<f64>()).max(0.0);
    let mut out = format!(
        "committer take rest ms a flip by part (tune core2_take {}): front {:.2}, wakes {:.2}, floor {:.2}, batch {:.2}, unlock {:.2}, other {:.2}",
        lvl,
        ms(tp[TK_FRONT]),
        ms(tp[TK_WAKES]),
        ms(tp[TK_FLOOR]),
        ms(tp[TK_BATCH]),
        ms(tp[TK_UNLOCK]),
        other
    );
    let w: Vec<String> = HD_ORDER.iter().map(|&(k, name)| format!("{} {:.2} (n {:.1})", name, ms(c(&HW_NS[k])), c(&HW_N[k]) as f64 / flips)).collect();
    out.push_str(&format!("; committer SH waits by holder at the miss: {}", w.join(", ")));
    let h = |k: usize, name: &str| {
        let n = c(&HELD_N[k]);
        format!("{} {:.2} (n {:.1}, mean {:.1} us)", name, ms(c(&HELD_NS[k])), n as f64 / flips, if n == 0 { 0.0 } else { c(&HELD_NS[k]) as f64 * 1e6 / hz / n as f64 })
    };
    out.push_str(&format!(
        "; SH held ms a flip by site: {}, {}, {}, {}",
        h(HS_CLAIMED, "recorder scans that claimed"),
        h(HS_EMPTY, "recorder scans that found nothing"),
        h(HS_COMPLETE, "recorder complete"),
        h(HS_PLANNER, "planner")
    ));
    if lvl >= 2 || batched {
        let (t, p) = (c(&TB_TAKES), c(&TB_PIECES));
        out.push_str(&format!(
            "; take batch: SH takes a flip {:.1}, pieces from the batch a flip {:.1} (mean batch {:.2}), given back {:.1}, barrier wakes outside the lock {:.1}, floors deferred {:.1}",
            t as f64 / flips,
            p as f64 / flips,
            if t == 0 { 0.0 } else { (t + p) as f64 / t as f64 },
            c(&TB_BACK) as f64 / flips,
            c(&TB_WAKES) as f64 / flips,
            c(&TB_FLOORS) as f64 / flips
        ));
    }
    if lvl >= 3 || one {
        out.push_str(&format!(
            "; recorder wakes a flip (tune core2_take 3): one recorder {:.1}, chain {:.1}",
            c(&TB_ONE) as f64 / flips,
            c(&TB_CHAIN) as f64 / flips
        ));
    }
    Some(out)
}

/// "committer SH acquisitions a flip X.X (tune core2_fuse N)" (`core2` line).
pub fn fuse_report(flips: f64) -> String {
    format!("committer SH acquisitions a flip {:.1} (tune core2_fuse {})", SH_ACQ.load(Ordering::Relaxed) as f64 / flips, super::super::tune::core2_fuse())
}

/// The wake and take-wait counters of Y.4 for the `core2` line. `hz`: TSC cycles a second.
pub fn wake_report(flips: f64, hz: f64) -> String {
    // (The "chain" field only when a scan was woken by a chain wake: the line is as before at `tune core2_take` below 3.)
    let e: Vec<String> = (0..WK_N)
        .filter(|&k| k != WK_CHAIN as usize || EMPTY_BY[k].load(Ordering::Relaxed) != 0)
        .map(|k| format!("{} {:.1}", WK_NAMES[k], EMPTY_BY[k].load(Ordering::Relaxed) as f64 / flips))
        .collect();
    let t: Vec<String> = (0..TW_N)
        .map(|k| format!("{} {:.1} ({:.2} ms)", TW_NAMES[k], TW_COUNT[k].load(Ordering::Relaxed) as f64 / flips, TW_CYCLES[k].load(Ordering::Relaxed) as f64 * 1e3 / hz / flips))
        .collect();
    format!("empty recorder scans a flip by what woke them: {}; take waits a flip by cause (count of waits, ms): {}", e.join(", "), t.join(", "))
}
/// Why horizons were made, and how often.
static CAUSES: Mutex<BTreeMap<&'static str, u64>> = Mutex::new(BTreeMap::new());

fn wake() {
    super::super::scout::wake_planner();
}

/// The title queued submission `index` (the submit path; the scout thread is started).
pub fn feed(index: u64, bufs: Vec<(u64, u32)>) {
    {
        let mut g = SH.lock();
        hold(HD_FEED);
        if g.inbox.len() > 4096 {
            g.inbox.clear();
        }
        g.inbox.entry(index).or_insert(bufs);
    }
    wake();
}

/// The committer takes submission `index`.
pub fn offer(index: u64, bufs: &[(u64, u32)]) {
    {
        let mut g = lock_sh_c();
        sh_acq();
        g.inbox.entry(index).or_insert_with(|| bufs.to_vec());
        g.popped = g.popped.max(index);
    }
    wake();
}

/// The planner starts (or starts again) at submission `index` from `state`: the committer's own
/// state at that submission's start. Returns the new generation.
pub fn start(state: WalkState, index: u64, bufs: &[(u64, u32)]) -> u64 {
    let gn = {
        let mut g = lock_sh_c();
        sh_acq();
        g.gn += 1;
        g.active = true;
        drop_entries(std::mem::take(&mut g.pieces));
        UNLIFTED.store(0, Ordering::Relaxed);
        g.planned = 0;
        g.inbox.insert(index, bufs.to_vec());
        g.popped = index;
        g.start = Some((state, index));
        g.gn
    };
    wake_all(WK_OTHER);
    wake();
    gn
}

/// The committer leaves core2: nothing more is planned.
pub fn leave() {
    {
        let mut g = SH.lock();
        hold(HD_OTHER);
        g.gn += 1;
        g.active = false;
        drop_entries(std::mem::take(&mut g.pieces));
        UNLIFTED.store(0, Ordering::Relaxed);
        g.inbox.clear();
        g.start = None;
    }
    wake_all(WK_OTHER);
}

/// What `take` found.
pub enum Take {
    /// The next piece, what a recorder made of it (None: the committer records it), and the
    /// sequence its reads are checked from (`claim`; 0 when no recorder had it).
    Got(Arc<Piece>, Option<Box<RecOut>>, u64),
    /// The planner was started again or stopped.
    Lost,
    /// No piece for a long time.
    Timeout,
}

/// The next piece of generation `gn`; waits for it (the time is added to `wait_ns`). The
/// committer calls `finish` when it is done with it. `sub`: the submission it runs; `restarted`: the
/// planner was started again for it and this is the first take (only to count the waits by cause).
pub fn take(gn: u64, sub: u64, restarted: bool, wait_ns: &mut u64) -> Take {
    take_with(gn, sub, restarted, wait_ns, None)
}

/// What the committer is done with when it asks for the next piece (`tune core2_fuse` 1): the piece's id,
/// the slow wait it passed (0 to 2: a block, 'M', 'K'; None: none) and how its hold was lifted.
pub struct Done {
    pub id: u64,
    pub cause: Option<usize>,
    pub lifted: u8,
    /// `tune core2_take` 2 and up: the committer already woke the recorders for this barrier piece (outside the
    /// lock), so its pop does not (false at levels 0 and 1).
    pub woke: bool,
}

/// `tune core2_fuse` 1: what one `SH` lock does for the committer, in and out. In: the piece done (its
/// redo, then its pop), `now` (`exec::next_seq()`) when the history floor is wanted. Out: the floor, and,
/// for a taken blocking piece with waits a label can lift (`lift_info_wanted`), how its hold was lifted and
/// the claimable pieces behind it still unclaimed.
pub struct Fused {
    /// The pieces done since the last lock, in order (levels 0 and 1: at most one). Each is redone (the last
    /// one, when it passed a slow wait) and popped by the next lock.
    pub dones: Vec<Done>,
    pub now: Option<u64>,
    pub floor: Option<u64>,
    pub lifted: u8,
    pub behind: u64,
    /// `tune core2_take` 1 and up: the cycles `fused_front` spent in its wakes and in the floor (this take).
    pub tw: u64,
    pub tl: u64,
    /// `tune core2_take` 2 and up: how many entries one take may hand out at most (0: one, as before).
    pub k: usize,
    /// Out: the pieces taken behind the front, in order (the committer's batch).
    pub batch: VecDeque<(Arc<Piece>, Option<Box<RecOut>>, u64)>,
    /// In: the pieces of the batch the committer gives back (their ids and results), when the last piece done
    /// passed a slow wait.
    pub back: Vec<(u64, Option<Box<RecOut>>)>,
}

impl Fused {
    pub fn new() -> Fused {
        Fused { dones: Vec::new(), now: None, floor: None, lifted: 0, behind: 0, tw: 0, tl: 0, k: 0, batch: VecDeque::new(), back: Vec::new() }
    }
}

impl Default for Fused {
    fn default() -> Fused {
        Fused::new()
    }
}

/// `take` for `tune core2_fuse` 1: the redo, the pop, the floor and the take of the front in one lock.
pub fn take_fused(gn: u64, sub: u64, restarted: bool, wait_ns: &mut u64, fz: &mut Fused) -> Take {
    take_with(gn, sub, restarted, wait_ns, Some(fz))
}

fn take_with(gn: u64, sub: u64, restarted: bool, wait_ns: &mut u64, fz: Option<&mut Fused>) -> Take {
    // (The flight recorder's span of the wait now going on: its column and start; start 0: none.)
    let mut span: (u8, u64) = (0, 0);
    let r = take_in(gn, sub, restarted, wait_ns, &mut span, fz);
    flightrec_span(&mut span, u8::MAX);
    r
}

/// A blocking piece with waits a label can lift (draft 1j, counter a): the committer looks at its holds
/// (`blocking_reached`).
pub fn lift_info_wanted(p: &Piece) -> bool {
    p.block && p.end == PieceEnd::None && p.waits.iter().any(|w| matches!(w.tag, WaitTag::W3 | WaitTag::W4 | WaitTag::W5))
}

/// The claimable pieces behind position `at` still unclaimed, up to a horizon or a hard block (the count
/// `blocking_reached` tallies).
fn behind_unclaimed(g: &Shared, at: usize) -> u64 {
    let mut n = 0u64;
    for e in g.pieces.iter().skip(at + 1) {
        if e.piece.kind == PieceKind::Horizon || (e.piece.block && e.piece.hard_block) {
            break;
        }
        if matches!(e.st, St::Planned) && !e.piece.barrier && e.piece.kind == PieceKind::Record && e.piece.cost > 0 {
            n += 1;
        }
    }
    n
}

/// The wake after a pop (`finish`): `recorders` the popped piece may have changed what they find, `left` the
/// pieces still queued.
fn finish_wake(recorders: bool, left: usize) {
    if super::super::tune::core2_wake() == 0 {
        wake_all(WK_FINISH);
        wake();
        return;
    }
    if recorders {
        if one_on() {
            wake_one_recorder(WK_FINISH);
        } else {
            wake_recorders(WK_FINISH);
        }
    }
    // (The planner waits only at the cap.)
    if left < super::super::tune::core2_cap().max(1) as usize {
        wake();
    }
}

/// `tune core2_fuse` 1, under `SH`: what the committer finished with its last piece, in today's order:
/// the redo (a slow wait), the pop with its wake, then the history floor. The wakes go out under the lock,
/// before any wait of the take that follows. Nothing when the generation moved (the take says Lost).
fn fused_front(g: &mut Shared, gn: u64, f: &mut Fused) {
    if g.gn != gn {
        for (_, out) in f.back.drain(..) {
            drop_result(out);
        }
        return;
    }
    if !f.dones.is_empty() {
        let last = f.dones.len() - 1;
        if let Some(cause) = f.dones[last].cause {
            // (`tune core2_take` 2: the batch the committer still holds is given back first, then the entries
            // after the last piece done are redone as before.)
            let mut n = 0u64;
            if !f.back.is_empty() {
                TB_BACK.fetch_add(f.back.len() as u64, Ordering::Relaxed);
                n += give_back(g, f.dones.len(), &mut f.back);
            }
            n += redo_in(g, f.dones[last].id);
            redo_note(n, cause, f.dones[last].lifted);
        }
        let mut recorders = false;
        for d in f.dones.drain(..) {
            let popped = g.pieces.pop_front();
            if popped.as_ref().is_some_and(|e| e.block && !e.hard_block && e.lift.src == 0) {
                unlifted_sub();
            }
            if !d.woke && popped.as_ref().is_none_or(|e| e.block || e.horizon || e.barrier || e.cpk) {
                recorders = true;
            }
            drop(popped);
        }
        let tw = if take_lvl() >= 1 { super::tsc() } else { 0 };
        finish_wake(recorders, g.pieces.len());
        if tw != 0 {
            f.tw += super::tsc().wrapping_sub(tw);
        }
    }
    if let Some(now) = f.now {
        let tl = if take_lvl() >= 1 { super::tsc() } else { 0 };
        f.floor = Some(floor_of(g, now));
        if tl != 0 {
            f.tl += super::tsc().wrapping_sub(tl);
        }
    }
}

/// `tune core2_fuse` 1: the committer is done with its last piece and takes no more (a stop): the redo,
/// the pop and, when `now` is given, the floor, in one lock. The floor.
///
/// `tune core2_take` 2 and up: `dones` are all the pieces done since the last lock, `left` the batch pieces the
/// committer did not reach (their ids and results). With a slow wait on the last piece done they are given back
/// as in `fused_front`; without one they go back to the state they had before the take (a result: Done, none:
/// Planned).
pub fn finish_done(gn: u64, dones: &mut Vec<Done>, left: Vec<(u64, Option<Box<RecOut>>)>, now: Option<u64>) -> Option<u64> {
    let mut g = lock_sh_c();
    sh_acq();
    let mut f = Fused::new();
    f.dones = std::mem::take(dones);
    f.now = now;
    if !left.is_empty() {
        if g.gn != gn {
            for (_, out) in left {
                drop_result(out);
            }
        } else if f.dones.last().is_some_and(|d| d.cause.is_some()) {
            f.back = left;
        } else {
            let limit = f.dones.len() + left.len();
            for (id, out) in left {
                match g.pieces.iter_mut().take(limit).find(|e| e.id == id) {
                    Some(e) => e.st = match out {
                        Some(o) => St::Done(o),
                        None => St::Planned,
                    },
                    None => drop_result(out),
                }
            }
        }
    }
    fused_front(&mut g, gn, &mut f);
    f.floor
}

/// A result nobody will use: its batches go back to their slots.
fn drop_result(out: Option<Box<RecOut>>) {
    if let Some(p) = out.and_then(|o| o.packed) {
        super::super::exec::drop_packed(p);
    }
}

/// `tune core2_take` 2 and up, under `SH`: the batch the committer gives back goes to Planned again (its
/// results dropped); the entries are the `back.len()` after the first `skip`. The number that had a result.
fn give_back(g: &mut Shared, skip: usize, back: &mut Vec<(u64, Option<Box<RecOut>>)>) -> u64 {
    let limit = skip + back.len();
    let mut n = 0u64;
    for (id, out) in back.drain(..) {
        if let Some(e) = g.pieces.iter_mut().take(limit).find(|e| e.id == id) {
            e.st = St::Planned;
            e.s0 = 0;
            if out.is_some() {
                n += 1;
            }
        }
        drop_result(out);
    }
    n
}

/// `tune core2_take` 2 and up, under `SH`, with the front entry taken: the entries behind it the committer may
/// take now, up to `f.k` in all. Stops before a horizon, a blocking piece, an entry a recorder has or the
/// committer has, a claimable one (left to the recorders), and after a piece that ends the submission.
fn take_batch(g: &mut Shared, f: &mut Fused) {
    let n = g.pieces.len().min(f.k);
    for i in 1..n {
        let e = &mut g.pieces[i];
        if e.horizon || e.block {
            break;
        }
        let kind = match e.st {
            St::Planned => 0,
            St::Done(_) => 1,
            _ => 2,
        };
        let item = match kind {
            0 if !e.shape => {
                e.st = St::Committing;
                (e.piece.clone(), None, 0)
            }
            1 => match std::mem::replace(&mut e.st, St::Committing) {
                St::Done(out) => (e.piece.clone(), Some(out), e.s0),
                _ => break,
            },
            _ => break,
        };
        let ends = item.0.end == PieceEnd::Submission;
        f.batch.push_back(item);
        if ends {
            break;
        }
    }
}

/// `tune core2_take` 2 and up, under `SH`, for a front piece `p` just taken: the batch, when the front is not a
/// horizon, a blocking piece or the end of the submission. `lv`: time the build.
fn batch_after(g: &mut Shared, p: &Piece, front_ok: bool, f: &mut Fused, lv: bool) {
    if f.k == 0 {
        return;
    }
    TB_TAKES.fetch_add(1, Ordering::Relaxed);
    if !front_ok || p.end == PieceEnd::Submission {
        return;
    }
    let tb = if lv { super::tsc() } else { 0 };
    take_batch(g, f);
    if lv {
        TK[TK_BATCH].fetch_add(super::tsc().wrapping_sub(tb), Ordering::Relaxed);
    }
}

// `tune core2_take` 2 and up: the takes under `SH`, the pieces the committer took from its batch, the pieces
// given back, the barrier wakes made outside the lock, the floors deferred to a later take.
static TB_TAKES: AtomicU64 = AtomicU64::new(0);
static TB_PIECES: AtomicU64 = AtomicU64::new(0);
static TB_BACK: AtomicU64 = AtomicU64::new(0);
static TB_WAKES: AtomicU64 = AtomicU64::new(0);
static TB_FLOORS: AtomicU64 = AtomicU64::new(0);
// `tune core2_take` 3: the recorder wakes made as a single wake, and those made by a claiming recorder (chain).
static TB_ONE: AtomicU64 = AtomicU64::new(0);
static TB_CHAIN: AtomicU64 = AtomicU64::new(0);

/// The committer took a piece from its batch (no lock).
pub fn note_batch_piece() {
    TB_PIECES.fetch_add(1, Ordering::Relaxed);
}

/// The committer asked for the history floor at the next lock instead of this piece.
pub fn note_floor_deferred() {
    TB_FLOORS.fetch_add(1, Ordering::Relaxed);
}

/// The committer woke the recorders for a finished barrier piece, outside the lock (its pop will not).
pub fn finish_wake_now() {
    TB_WAKES.fetch_add(1, Ordering::Relaxed);
    if one_on() {
        wake_one_recorder(WK_FINISH);
    } else {
        wake_recorders(WK_FINISH);
    }
}

/// Moves the committer's wait span to column `col` (`u8::MAX`: none): the span going on ends when the
/// reason changes, so the spans never overlap. With the flight recorder off `begin` gives 0.
fn flightrec_span(span: &mut (u8, u64), col: u8) {
    if span.1 != 0 && span.0 == col {
        return;
    }
    if span.1 != 0 {
        flightrec::end(span.1, span.0);
        *span = (0, 0);
    }
    if col != u8::MAX {
        let t = flightrec::begin();
        if t != 0 {
            *span = (col, t);
        }
    }
}

fn take_in(gn: u64, sub: u64, restarted: bool, wait_ns: &mut u64, span: &mut (u8, u64), mut fz: Option<&mut Fused>) -> Take {
    let t0 = Instant::now();
    let tl = super::tsc();
    let mut g = lock_sh_c();
    sh_acq();
    super::pt_add(super::PT_LOCK, tl);
    let lv = take_lvl() >= 1;
    if let Some(f) = fz.as_deref_mut() {
        f.tw = 0;
        f.tl = 0;
        let tf = if lv { super::tsc() } else { 0 };
        fused_front(&mut g, gn, f);
        if lv {
            TK[TK_FRONT].fetch_add(super::tsc().wrapping_sub(tf).saturating_sub(f.tw + f.tl), Ordering::Relaxed);
            TK[TK_WAKES].fetch_add(f.tw, Ordering::Relaxed);
            TK[TK_FLOOR].fetch_add(f.tl, Ordering::Relaxed);
        }
    }
    loop {
        if g.gn != gn || !g.active {
            *wait_ns += t0.elapsed().as_nanos() as u64;
            return Take::Lost;
        }
        if let Some(e) = g.pieces.front_mut() {
            match std::mem::replace(&mut e.st, St::Committing) {
                St::Planned => {
                    let p = e.piece.clone();
                    let front_ok = !e.horizon && !e.block;
                    if let Some(f) = fz.as_deref_mut() {
                        fused_info(&g, &p, f);
                        batch_after(&mut g, &p, front_ok, f, lv);
                    }
                    let tu = if lv { super::tsc() } else { 0 };
                    drop(g);
                    if lv {
                        TK[TK_UNLOCK].fetch_add(super::tsc().wrapping_sub(tu), Ordering::Relaxed);
                    }
                    *wait_ns += t0.elapsed().as_nanos() as u64;
                    return Take::Got(p, None, 0);
                }
                St::Done(out) => {
                    let p = e.piece.clone();
                    let s0 = e.s0;
                    let front_ok = !e.horizon && !e.block;
                    if let Some(f) = fz.as_deref_mut() {
                        fused_info(&g, &p, f);
                        batch_after(&mut g, &p, front_ok, f, lv);
                    }
                    let tu = if lv { super::tsc() } else { 0 };
                    drop(g);
                    if lv {
                        TK[TK_UNLOCK].fetch_add(super::tsc().wrapping_sub(tu), Ordering::Relaxed);
                    }
                    *wait_ns += t0.elapsed().as_nanos() as u64;
                    return Take::Got(p, Some(out), s0);
                }
                St::Recording => {
                    // (A front entry a recorder is recording: the old core's "parallel workers".)
                    e.st = St::Recording;
                    if e.ep == 0 && e.ctsc != 0 && super::super::tune::core2_cpw() >= 1 {
                        // (`tune core2_cpw` 1: the first wait for this front piece is one episode.)
                        let now = super::tsc();
                        e.ep = now;
                        CPW_EP[(e.cdist >= 4) as usize + (e.cdist >= 16) as usize].fetch_add(1, Ordering::Relaxed);
                        if e.cfresh {
                            CPW_FRESH.fetch_add(1, Ordering::Relaxed);
                        }
                        CPW_AGE.fetch_add(now.wrapping_sub(e.ctsc), Ordering::Relaxed);
                        CPW_CMDS.fetch_add(e.piece.cost as u64, Ordering::Relaxed);
                        if super::super::tune::core2_cpw() >= 3 {
                            // (Lane CPX2, counting only: where the waited piece sits.)
                            let cc = e.piece.cost as u64;
                            let hk = (e.piece.hold_kind as usize).min(9);
                            EPB_N[hk].fetch_add(1, Ordering::Relaxed);
                            EPB_C[hk].fetch_add(cc, Ordering::Relaxed);
                            if hk != BK_NONE as usize {
                                if bk_liftable(e.piece.hold_kind) {
                                    let s = (e.chsrc as usize).clamp(1, 4);
                                    EPL_N[s].fetch_add(1, Ordering::Relaxed);
                                    EPL_C[s].fetch_add(cc, Ordering::Relaxed);
                                }
                                let b = match e.piece.hold_pos {
                                    0 => 0,
                                    1 => 1,
                                    2..=3 => 2,
                                    4..=7 => 3,
                                    _ => 4,
                                };
                                EPP_N[b].fetch_add(1, Ordering::Relaxed);
                                EPP_C[b].fetch_add(cc, Ordering::Relaxed);
                            }
                            EPS[(cc >= 8) as usize + (cc >= 16) as usize + (cc >= 32) as usize].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    flightrec_span(span, flightrec::W_WORKERS);
                }
                St::Committing => {
                    // (A piece not finished: a bug; the committer falls back.)
                    *wait_ns += t0.elapsed().as_nanos() as u64;
                    return Take::Lost;
                }
            }
        }
        if t0.elapsed() > Duration::from_secs(3) {
            *wait_ns += t0.elapsed().as_nanos() as u64;
            return Take::Timeout;
        }
        let none_queued = g.pieces.front().is_none();
        if none_queued {
            // (A submission not yet planned.)
            flightrec_span(span, flightrec::W_C2PLAN);
        }
        wake();
        // (Counted: the wait for the planner while no piece is queued, else for the recorder of the front piece.)
        let cause = if !none_queued {
            TW_RECORDING
        } else if restarted {
            TW_RESTART
        } else if g.planned < sub {
            if PLANNING.load(Ordering::Relaxed) == sub.wrapping_add(1) { TW_PLANNING } else { TW_NOT_STARTED }
        } else {
            TW_OTHER
        };
        let tw = super::tsc();
        if super::super::tune::core2_wake() == 0 {
            CV.wait_for(&mut g, Duration::from_millis(1));
        } else {
            CV_C.wait_for(&mut g, Duration::from_millis(1));
        }
        sh_acq();
        super::pt_add(if none_queued { super::PT_PLANNER } else { super::PT_RECORDERS }, tw);
        TW_COUNT[cause].fetch_add(1, Ordering::Relaxed);
        TW_CYCLES[cause].fetch_add(super::tsc().wrapping_sub(tw), Ordering::Relaxed);
    }
}

/// `tune core2_fuse` 1, under `SH`, for the front piece `p` just taken: what `blocking_reached` reads of the
/// queue (how its hold lifted, the unclaimed claimable pieces behind it), when the committer will ask.
fn fused_info(g: &Shared, p: &Piece, f: &mut Fused) {
    if lift_info_wanted(p) {
        f.lifted = g.pieces.front().map_or(0, |e| e.lift.src);
        f.behind = behind_unclaimed(g, 0);
    }
}

/// The committer is done with the piece `take` gave it.
pub fn finish(gn: u64) {
    let (recorders, left) = {
        let mut g = lock_sh_c();
        sh_acq();
        if g.gn != gn {
            return;
        }
        // (A hold nobody lifted leaves the count of unlifted holds.)
        let popped = g.pieces.pop_front();
        if popped.as_ref().is_some_and(|e| e.block && !e.hard_block && e.lift.src == 0) {
            unlifted_sub();
        }
        // (`tune core2_wake` 1: what recorders may now find changed: a blocking piece, a horizon or a barrier
        // piece went, which may have written a label a hold waits on.)
        (popped.as_ref().is_none_or(|e| e.block || e.horizon || e.barrier || e.cpk), g.pieces.len())
    };
    finish_wake(recorders, left);
}

/// Whether a recorder may take the entry now (the scan has already passed what is ahead of it).
fn claimable_ok(e: &Entry) -> bool {
    matches!(e.st, St::Planned) && claimable_shape(&e.piece)
}

/// The part of `claimable_ok` that is the piece's own: a recorder could record it (a command piece with
/// no unknown registers), whatever its state or what is ahead of it.
pub fn claimable_shape(p: &Piece) -> bool {
    !p.barrier && p.kind == PieceKind::Record && p.end == PieceEnd::None && p.cost > 0 && p.start.walk.unknown.is_empty()
}

/// Terms that stop a scan that found nothing, for the claim counter: the blocking piece that
/// stopped it (by what blocks, draft 1i), or the term of `claimable_ok` that stopped the first
/// Planned piece. Blocking kinds are `BK_W3` to `BK_HORIZON` shifted by one.
const CS_EMPTY: usize = 0;
const CS_NOT_PLANNED: usize = 1;
const CS_BLOCK: usize = 1;
const CS_KIND: usize = 11;
const CS_END: usize = 12;
const CS_COST: usize = 13;
const CS_UNKNOWN: usize = 14;
const CS_BARRIER: usize = 15;
/// A claimable piece lay inside the lead (`tune core2_lead`) and nothing else was open.
const CS_LEAD: usize = 16;
const CS_NAMES: [&str; 17] = [
    "no pieces",
    "not Planned",
    "blocking piece ahead: wait W3",
    "blocking piece ahead: wait W4",
    "blocking piece ahead: wait W5",
    "blocking piece ahead: wait on a register or an unreadable label",
    "blocking piece ahead: FLIP",
    "blocking piece ahead: WAIT_SAFE_FOR_RENDERING",
    "blocking piece ahead: LOD_STATS",
    "blocking piece ahead: other private op",
    "blocking piece ahead: horizon",
    "kind",
    "end",
    "cost 0",
    "unknown registers",
    "barrier piece (the committer's)",
    "claimable piece inside the lead (core2_lead)",
];

use std::sync::atomic::AtomicU64;

/// Scans that found nothing, by the term that stopped them (`CS_*`).
static CLAIM_NONE: [AtomicU64; 17] = [const { AtomicU64::new(0) }; 17];
/// Pieces recorders claimed.
static CLAIMED: AtomicU64 = AtomicU64::new(0);
// Z.3 counters (C6): the entries between the committer's front and the piece, summed over the claims
// (the front is 0); scans that passed a claimable piece inside the lead; flushes of the planner and the
// pieces they published. Each is one relaxed add, at a claim or a flush (about a thousand a flip).
static CLAIM_DIST: AtomicU64 = AtomicU64::new(0);
static LEAD_SKIPS: AtomicU64 = AtomicU64::new(0);
static FLUSHES: AtomicU64 = AtomicU64::new(0);
static FLUSHED: AtomicU64 = AtomicU64::new(0);

/// "claim order (...)" for the `core2` line: how far from the committer's front claims are, and the planner's flushes.
pub fn order_report(flips: f64) -> String {
    let c = |x: &AtomicU64| x.load(Ordering::Relaxed);
    let claimed = c(&CLAIMED);
    format!(
        "claim order (tune core2_lead {}, core2_flush {}): distance from the committer's front at claim (mean) {:.1}; scans that passed a claimable piece inside the lead a flip {:.1}; planner flushes a flip {:.1} (pieces published by them a flip {:.1})",
        super::super::tune::core2_lead(),
        super::super::tune::core2_flush(),
        if claimed == 0 { 0.0 } else { c(&CLAIM_DIST) as f64 / claimed as f64 },
        c(&LEAD_SKIPS) as f64 / flips,
        c(&FLUSHES) as f64 / flips,
        c(&FLUSHED) as f64 / flips
    )
}

// Lift and wait counters (`LC_*`).
/// Holds lifted by a scan: by memory, by a promise; holds the committer reached unlifted; ms from a
/// piece's planning to its lift (sum) and the lifts timed.
const LC_LIFT_MEM: usize = 0;
const LC_LIFT_PROMISE: usize = 1;
const LC_LIFT_COMMITTER: usize = 2;
const LC_LIFT_MS: usize = 3;
const LC_LIFT_N: usize = 4;
/// Claims behind a lifted hold the committer had not passed.
const LC_BEHIND_LIFTED: usize = 5;
/// Epochs ended by a lift on a label the CPU wrote.
const LC_LIFT_EPOCH: usize = 6;
/// Blocking waits the committer reached, by state: met, promised, neither (three counters), and the
/// claimable pieces behind the met and promised ones still unclaimed then (two sums), with the
/// pieces counted (two).
const LC_BW: usize = 7;
const LC_BW_BEHIND: usize = 10;
const LC_BW_PIECES: usize = 12;
/// Redo-after events with an effect, and results dropped, by cause (block, 'M', 'K') and by how the
/// hold behind was lifted (none, memory, promise): nine counters each.
const LC_REDO_EV: usize = 14;
const LC_REDO_DROPPED: usize = 23;
/// Deps moved onto a pushed batch; barrier pieces that passed a wait and recorded no command;
/// claims where the view rose above `Piece::want`.
const LC_DEPS: usize = 32;
const LC_BARRIER_WAIT: usize = 33;
const LC_VIEW_RAISED: usize = 34;
const LC_N: usize = 35;
static LC: [AtomicU64; LC_N] = [const { AtomicU64::new(0) }; LC_N];

fn lc(i: usize) {
    LC[i].fetch_add(1, Ordering::Relaxed);
}

fn lc_add(i: usize, v: u64) {
    LC[i].fetch_add(v, Ordering::Relaxed);
}

/// A claim: the generation, the piece, the sequence its reads are checked from, and the view the
/// holds lifted before it raise (0: none; draft 1j).
pub struct Claim {
    pub gn: u64,
    pub piece: Arc<Piece>,
    pub s0: u64,
    pub view: u64,
    /// The compute queues' versions the piece's readers may be served (S3b-4, `core2::cplan`).
    pub foreign: Arc<[Arc<super::cplan::CVersion>]>,
}

/// One more claim where the recorder's view rose above `Piece::want` (draft 1i continued).
pub fn note_view_raised() {
    lc(LC_VIEW_RAISED);
}

/// Claims where the view was raised above `Piece::want`, a flip.
pub fn view_raised(flips: f64) -> f64 {
    LC[LC_VIEW_RAISED].load(Ordering::Relaxed) as f64 / flips
}

/// One more push that moved a non-empty dep onto the first batch.
pub fn note_deps_moved() {
    lc(LC_DEPS);
}

/// The committer passed a wait in a barrier piece that recorded no command.
pub fn note_barrier_wait() {
    lc(LC_BARRIER_WAIT);
}

/// A promise was made: recorders look at the holds again (core2 on).
pub fn poke() {
    match super::super::tune::core2_wake() {
        0 => wake_all(WK_POKE),
        1 => {
            if one_on() {
                wake_one_recorder(WK_POKE);
            } else {
                wake_recorders(WK_POKE);
            }
        }
        // (A promise matters to a scan only while a hold waits for one.)
        _ => {
            if UNLIFTED.load(Ordering::Relaxed) > 0 {
                wake_recorders(WK_POKE);
            }
        }
    }
}

/// Whether the holds of a blocking entry can lift now (draft 1j): every W3, W4 and W5 wait of its
/// piece is met in memory, or a promised value meets it. Memory is read on every call, the
/// promises only when `pgen` moved. Some(the view the lift raises).
fn entry_ready(e: &mut Entry, pgen: u64) -> Option<u64> {
    let p = e.piece.clone();
    if e.lift.pcache.len() != p.waits.len() {
        e.lift.pcache = vec![None; p.waits.len()];
        e.lift.pgen = u64::MAX;
    }
    let moved = e.lift.pgen != pgen;
    let (mut ok, mut src, mut view, mut cpu_mem) = (true, 1u8, 0u64, false);
    for (k, w) in p.waits.iter().enumerate() {
        if !matches!(w.tag, WaitTag::W3 | WaitTag::W4 | WaitTag::W5) {
            continue;
        }
        if let Some((v, cpu)) = Cp::core2_wait_memory(w.addr, w.wide, w.func, w.mask, w.reference) {
            view = view.max(v.map_or(0, |v| v as u64));
            cpu_mem |= cpu;
            continue;
        }
        if moved {
            e.lift.pcache[k] = Cp::core2_wait_promise(w.addr, w.wide, w.func, w.mask, w.reference);
        }
        match e.lift.pcache[k] {
            Some((_, v)) => {
                src = 2;
                view = view.max(v as u64);
            }
            None => ok = false,
        }
    }
    e.lift.pgen = pgen;
    if !ok {
        return None;
    }
    if e.lift.src == 0 {
        e.lift.src = src;
        unlifted_sub();
        lc(if src == 1 { LC_LIFT_MEM } else { LC_LIFT_PROMISE });
        lc(LC_LIFT_N);
        lc_add(LC_LIFT_MS, e.planned_at.elapsed().as_millis() as u64);
    }
    if cpu_mem {
        // (The CPU released the label and memory shows it: the CPU's writes before it are visible; a
        // new epoch begins, once for this hold, 8.3.)
        if e.lift.epoch == 0 {
            super::super::precache::end_scope(1);
            e.lift.epoch = super::super::precache::epoch();
            lc(LC_LIFT_EPOCH);
        }
        view = view.max(e.lift.epoch);
    }
    Some(view)
}

/// The index of the claim counter's term for a blocking kind.
fn cs_of_block(k: u8) -> usize {
    CS_BLOCK + k as usize
}

/// The term of `claimable_ok` that stops the first Planned piece in `pieces` (a scan found nothing
/// and met no blocking piece); `CS_NOT_PLANNED` when every piece is taken already.
fn claim_stop(pieces: &VecDeque<Entry>) -> usize {
    if pieces.is_empty() {
        return CS_EMPTY;
    }
    for e in pieces.iter() {
        let p = &e.piece;
        if !matches!(e.st, St::Planned) {
            continue;
        }
        return if p.barrier {
            CS_BARRIER
        } else if p.kind != PieceKind::Record {
            CS_KIND
        } else if p.end != PieceEnd::None {
            CS_END
        } else if p.cost == 0 {
            CS_COST
        } else {
            CS_UNKNOWN
        };
    }
    CS_NOT_PLANNED
}

/// The claim counter's text for the status line (empty while nothing was counted).
pub fn claim_report(flips: f64) -> String {
    let n: Vec<u64> = CLAIM_NONE.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let claimed = CLAIMED.load(Ordering::Relaxed);
    if claimed == 0 && n.iter().all(|&x| x == 0) {
        return String::new();
    }
    let by: Vec<String> = CS_NAMES.iter().zip(n.iter()).filter(|(_, v)| **v != 0).map(|(k, v)| format!("{k} {:.1}", *v as f64 / flips)).collect();
    format!(
        "claims: pieces claimed a flip {:.1}; recorder scans that found nothing a flip {:.1}, by the term that stopped them: {}",
        claimed as f64 / flips,
        n.iter().sum::<u64>() as f64 / flips,
        if by.is_empty() { "none".to_string() } else { by.join(", ") }
    )
}

/// The lift counters' text for the status line (empty while nothing was counted): holds lifted,
/// blocking waits by state when the committer reached them, redo-after by cause, deps moved.
pub fn lift_report(flips: f64) -> String {
    let c = |i: usize| LC[i].load(Ordering::Relaxed);
    if (0..LC_N).all(|i| c(i) == 0) {
        return String::new();
    }
    let per = |n: u64| n as f64 / flips;
    let ms = if c(LC_LIFT_N) == 0 { 0.0 } else { c(LC_LIFT_MS) as f64 / c(LC_LIFT_N) as f64 };
    let behind = |k: usize| if c(LC_BW_PIECES + k) == 0 { 0.0 } else { c(LC_BW_BEHIND + k) as f64 / c(LC_BW_PIECES + k) as f64 };
    const CAUSE: [&str; 3] = ["a block", "'M'", "'K'"];
    const HOW: [&str; 3] = ["not lifted", "lifted by memory", "lifted by promise"];
    let mut redo: Vec<String> = Vec::new();
    for k in 0..3 {
        for h in 0..3 {
            let (ev, dr) = (c(LC_REDO_EV + 3 * k + h), c(LC_REDO_DROPPED + 3 * k + h));
            if ev != 0 {
                redo.push(format!("{} {}: {:.2} events, {:.2} results dropped", CAUSE[k], HOW[h], per(ev), per(dr)));
            }
        }
    }
    format!(
        "holds a flip lifted by memory {:.2} / by promise {:.2} / by the committer {:.2}; ms from the piece's planning to its lift (mean) {:.1}; pieces claimed behind a lifted hold before the committer passed it, a flip {:.1}; epochs ended by a lift {:.2} a flip; blocking waits a flip when the committer reached them: already met {:.2} (unclaimed pieces behind, mean {:.1}) / promised by a submitted stream {:.2} (mean {:.1}) / neither {:.2}; redo-after a flip: {}; deps transferred a flip {:.2}; barrier pieces that passed a wait and recorded no commands a flip {:.2}",
        per(c(LC_LIFT_MEM)),
        per(c(LC_LIFT_PROMISE)),
        per(c(LC_LIFT_COMMITTER)),
        ms,
        per(c(LC_BEHIND_LIFTED)),
        per(c(LC_LIFT_EPOCH)),
        per(c(LC_BW)),
        behind(0),
        per(c(LC_BW + 1)),
        behind(1),
        per(c(LC_BW + 2)),
        if redo.is_empty() { "none".to_string() } else { redo.join("; ") },
        per(c(LC_DEPS)),
        per(c(LC_BARRIER_WAIT))
    )
}

/// A recorder waits for a piece it may record. The scan passes barrier pieces (the committer
/// records them) and stops only at a blocking piece (draft 1i): a hold its waits can lift (memory
/// meets them or a promise does, draft 1j, `tune core2_lift` 1) is passed too. Returns the claim;
/// None after `give_up` returned true.
pub fn claim(give_up: &dyn Fn() -> bool) -> Option<Claim> {
    // (Lane RCS, `tune core2_rcs` 1: the waits for the shared lock and in the condition variable are timed
    // into the recorder's totals. Counting only.)
    let rc = super::super::tune::core2_rcs() == 1;
    let mut g = if rc {
        match SH.try_lock() {
            Some(g) => g,
            None => {
                let t0 = super::tsc();
                let g = SH.lock();
                rcs::outside(rcs::O_SHW, super::tsc().wrapping_sub(t0));
                g
            }
        }
    } else {
        SH.lock()
    };
    let mut th = hold(HD_SCAN);
    let mut woke = WK_OTHER;
    loop {
        if give_up() {
            return None;
        }
        if g.active && super::super::tune::core2_rec() != 0 {
            let gn = g.gn;
            let wake_lvl = super::super::tune::core2_wake();
            let lift_on = super::super::tune::core2_lift() != 0;
            // (`tune core2_lead` N: the pieces fewer than N entries from the committer's front are left to it.)
            let lead = super::super::tune::core2_lead() as usize;
            let mut lead_skipped = false;
            let pgen = cp::core2_promise_gen();
            let mut found = None;
            let mut stopped_at: Option<usize> = None;
            let (mut view, mut behind) = (0u64, false);
            // (`tune core2_cpw` 1: the scan index of the last hold passed.)
            let mut last_hold = 0usize;
            // (S3b-4: the versions the compute plans have for the waits of a hold that lifted in this scan.)
            let mut lifted_found: Vec<(usize, Vec<Arc<super::cplan::CVersion>>)> = Vec::new();
            for i in 0..g.pieces.len() {
                let e = &mut g.pieces[i];
                // (`tune core2_wake` 1: the entry carries what the scan asks, so no piece is read.)
                let (is_horizon, is_block) = if wake_lvl >= 1 { (e.horizon, e.block) } else { (e.piece.kind == PieceKind::Horizon, e.piece.block) };
                if is_horizon {
                    stopped_at = Some(cs_of_block(BK_HORIZON));
                    break;
                }
                if is_block {
                    let (hard, kind) = if wake_lvl >= 1 { (e.hard_block, e.block_kind) } else { (e.piece.hard_block, e.piece.block_kind) };
                    if !lift_on || hard {
                        stopped_at = Some(cs_of_block(kind));
                        break;
                    }
                    let was_lifted = e.lift.src != 0;
                    // (`tune core2_wake` 2: a lift found stays until the promises move.)
                    let ready = if wake_lvl >= 2 && e.lift.ready.is_some() && e.lift.pgen == pgen {
                        e.lift.ready
                    } else {
                        let r = entry_ready(e, pgen);
                        e.lift.ready = if wake_lvl >= 2 { r } else { None };
                        r
                    };
                    match ready {
                        Some(v) => {
                            view = view.max(v);
                            behind = true;
                            last_hold = i;
                            if !was_lifted && super::cplan::wanted() {
                                // (The claim-time lookup, once per lift: the label write its wait wants is
                                // promised or met by now, so a compute plan fed after this piece was
                                // planned may have it. The pieces behind it carry what it finds.)
                                let mut found: Vec<Arc<super::cplan::CVersion>> = Vec::new();
                                for w in e.piece.waits.iter().filter(|w| matches!(w.tag, WaitTag::W3 | WaitTag::W4 | WaitTag::W5)) {
                                    if let Some(vs) = super::cplan::versions_at_claim(w.addr, w.func, w.reference, w.mask, w.wide) {
                                        found.extend(vs);
                                    }
                                }
                                if !found.is_empty() {
                                    lifted_found.push((i, found));
                                }
                            }
                        }
                        None => {
                            stopped_at = Some(cs_of_block(kind));
                            break;
                        }
                    }
                    continue;
                }
                let open = if wake_lvl >= 1 { matches!(e.st, St::Planned) && e.shape } else { claimable_ok(e) };
                if open {
                    if i < lead {
                        lead_skipped = true;
                        continue;
                    }
                    found = Some(i);
                    break;
                }
            }
            for (i, vs) in lifted_found {
                for e in g.pieces.iter_mut().skip(i + 1).filter(|e| matches!(e.st, St::Planned)) {
                    if let Some(m) = merge_foreign(&e.foreign, &vs) {
                        e.fmin = foreign_min(&m);
                        e.foreign = m;
                    }
                }
            }
            if let Some(i) = found {
                // (One less than the next sequence: a batch handed its sequence but not yet noted in
                // the write logs, as its push goes on, still counts as after the claim.)
                let s0 = super::super::exec::next_seq().saturating_sub(1).max(1);
                // (`tune core2_cpw` 3, lane CPX2, counting only: how the blocking piece ahead was passed.)
                let chsrc = if super::super::tune::core2_cpw() >= 3 {
                    let hid = g.pieces[i].piece.hold_id;
                    if behind && g.pieces[last_hold].piece.id == hid {
                        g.pieces[last_hold].lift.src
                    } else if hid == u64::MAX {
                        0
                    } else if !behind {
                        3
                    } else {
                        4
                    }
                } else {
                    0
                };
                let e = &mut g.pieces[i];
                e.st = St::Recording;
                e.s0 = s0;
                if super::super::tune::core2_cpw() >= 1 {
                    e.ctsc = super::tsc();
                    e.cdist = i as u32;
                    e.cfresh = behind && i - last_hold < 16;
                    e.ep = 0;
                    e.chsrc = chsrc;
                }
                CLAIMED.fetch_add(1, Ordering::Relaxed);
                CLAIM_DIST.fetch_add(i as u64, Ordering::Relaxed);
                if behind {
                    lc(LC_BEHIND_LIFTED);
                }
                held(HS_CLAIMED, th);
                if one_on() {
                    // (`tune core2_take` 3: the pieces behind this one may be claimable too: the next recorder
                    // is woken, not all of them.)
                    wake_one_recorder(WK_CHAIN);
                }
                return Some(Claim { gn, piece: e.piece.clone(), s0, view, foreign: e.foreign.clone() });
            }
            if lead_skipped {
                LEAD_SKIPS.fetch_add(1, Ordering::Relaxed);
            }
            let term = stopped_at.unwrap_or_else(|| if lead_skipped { CS_LEAD } else { claim_stop(&g.pieces) });
            CLAIM_NONE[term].fetch_add(1, Ordering::Relaxed);
            EMPTY_BY[woke as usize].fetch_add(1, Ordering::Relaxed);
            held(HS_EMPTY, th);
        }
        let w0 = if rc { super::tsc() } else { 0 };
        let r = if super::super::tune::core2_wake() == 0 { CV.wait_for(&mut g, Duration::from_millis(2)) } else { CV_R.wait_for(&mut g, Duration::from_millis(2)) };
        if rc {
            rcs::outside(rcs::O_IDLE, super::tsc().wrapping_sub(w0));
        }
        woke = if r.timed_out() { WK_TIMEOUT } else { WAKE_LAST.load(Ordering::Relaxed) };
        th = hold(HD_SCAN);
    }
}

/// The committer reached the blocking piece `p` with waits a label can lift (draft 1j, counter a):
/// each wait's state now (met, promised, neither), and, when all could pass, the claimable pieces
/// behind it still unclaimed. Returns how a scan lifted its hold (0 not, 1 memory, 2 promise).
pub fn blocking_reached(gn: u64, p: &Piece) -> u8 {
    let (all_ready, all_mem) = blocking_waits(p);
    let g = lock_sh_c();
    sh_acq();
    if g.gn != gn {
        return 0;
    }
    let Some(at) = g.pieces.iter().position(|e| e.piece.id == p.id) else { return 0 };
    let lifted = g.pieces[at].lift.src;
    if lifted == 0 && !p.hard_block {
        lc(LC_LIFT_COMMITTER);
    }
    if all_ready {
        blocking_tally(all_mem, behind_unclaimed(&g, at));
    }
    lifted
}

/// `blocking_reached` for `tune core2_fuse` 1: the queue's side (`lifted`, `behind`) was read under the take's
/// lock (`fused_info`). Returns how a scan lifted the hold.
pub fn blocking_reached_fused(p: &Piece, lifted: u8, behind: u64) -> u8 {
    let (all_ready, all_mem) = blocking_waits(p);
    if lifted == 0 && !p.hard_block {
        lc(LC_LIFT_COMMITTER);
    }
    if all_ready {
        blocking_tally(all_mem, behind);
    }
    lifted
}

/// Each W3 to W5 wait of `p` by its state now, counted; whether all could pass, and whether all are met in memory.
fn blocking_waits(p: &Piece) -> (bool, bool) {
    let (mut all_ready, mut all_mem) = (true, true);
    for w in p.waits.iter().filter(|w| matches!(w.tag, WaitTag::W3 | WaitTag::W4 | WaitTag::W5)) {
        match Cp::core2_wait_ready(w.addr, w.wide, w.func, w.mask, w.reference) {
            Some(cp::Lift::Memory(..)) => lc(LC_BW),
            Some(cp::Lift::Promise(..)) => {
                lc(LC_BW + 1);
                all_mem = false;
            }
            None => {
                lc(LC_BW + 2);
                all_ready = false;
            }
        }
    }
    (all_ready, all_mem)
}

/// The claimable pieces behind a blocking piece whose waits could all pass: `n`, by how they pass.
fn blocking_tally(all_mem: bool, n: u64) {
    let k = if all_mem { 0 } else { 1 };
    lc_add(LC_BW_BEHIND + k, n);
    lc(LC_BW_PIECES + k);
}

/// The committer passed a wait that did not pass at once (a block, 'M' or 'K', `cause` 0 to 2) in
/// piece `id` whose hold was lifted as `lifted` (0 to 2): what was recorded ahead after it may rest
/// on a label that was not as it was taken (draft 1i, support 4). Results of the pieces after it
/// are dropped and they are claimed again; a recorder still recording one finds its result
/// dropped when it completes. Returns the entries redone.
pub fn redo_after(gn: u64, id: u64, cause: usize, lifted: u8) -> u64 {
    let n = {
        let mut g = lock_sh_c();
        sh_acq();
        if g.gn != gn {
            return 0;
        }
        redo_in(&mut g, id)
    };
    redo_note(n, cause, lifted);
    n
}

/// `redo_after`, under `SH`: the entries after piece `id` are given back (their results dropped); the number.
fn redo_in(g: &mut Shared, id: u64) -> u64 {
    let mut n = 0u64;
    let l2 = take_lvl() >= 2;
    for e in g.pieces.iter_mut().filter(|e| (if l2 { e.id } else { e.piece.id }) > id) {
        match std::mem::replace(&mut e.st, St::Planned) {
            St::Done(out) => {
                out.release();
                e.s0 = 0;
                n += 1;
            }
            St::Recording => {
                e.st = St::Recording;
                e.stale = true;
                n += 1;
            }
            St::Committing => e.st = St::Committing,
            St::Planned => {}
        }
    }
    n
}

/// A redo that had an effect (`n` entries): counted by cause and hold, and the recorders woken.
fn redo_note(n: u64, cause: usize, lifted: u8) {
    if n > 0 {
        let k = 3 * cause.min(2) + lifted.min(2) as usize;
        lc(LC_REDO_EV + k);
        lc_add(LC_REDO_DROPPED + k, n);
        // (The pieces are claimable again: the recorders; the committer is the caller.)
        wake_recorders(WK_REDO);
    }
}

/// The oldest `s0` of the pieces recorders took and the committer has not finished, or `now` when none, and
/// the oldest `p0` of the versions queued pieces hold: the write history before it is no longer needed.
pub fn history_floor(now: u64) -> u64 {
    let g = lock_sh_c();
    sh_acq();
    floor_of(&g, now)
}

/// `history_floor` under `SH`.
fn floor_of(g: &Shared, now: u64) -> u64 {
    // (One pass over the queue for the three terms that read it: the oldest claim, the oldest version a
    // queued piece may take or make, the oldest compute queue version a queued piece may be served.)
    let (mut claimed, mut versions, mut foreign) = (now, u64::MAX, u64::MAX);
    let mut oldest_claim = u64::MAX;
    let l2 = take_lvl() >= 2;
    for e in g.pieces.iter() {
        if e.s0 != 0 && e.s0 < oldest_claim && matches!(e.st, St::Recording | St::Done(_) | St::Committing) {
            oldest_claim = e.s0;
        }
        versions = versions.min(if l2 { e.mp0 } else { e.piece.min_p0 });
        foreign = foreign.min(e.fmin);
    }
    if oldest_claim != u64::MAX {
        claimed = oldest_claim;
    }
    // (S3b-2: back to the oldest version a queued piece may take or make: its inputs are checked
    // against the writes since it was planned, and a served read against those since its batch.
    // S3b-4: the versions of compute queues the queued pieces may be served, and those the planner
    // carries to the pieces it cuts next. Not the plans' other versions: a read of one is refused for the history, `check_foreign`.)
    let planner_foreign = if super::cplan::wanted() { FOREIGN_MIN_P0.load(Ordering::Relaxed) } else { u64::MAX };
    // (Y.2, counting: which term is the lowest, the first on a tie, and how far behind `now` it is.)
    let terms = [claimed, versions, LIVE_MIN_P0.load(Ordering::Relaxed), foreign, planner_foreign];
    let mut low = 0;
    for k in 1..terms.len() {
        if terms[k] < terms[low] {
            low = k;
        }
    }
    FL_BY[low].fetch_add(1, Ordering::Relaxed);
    FL_AGE.fetch_add(now.saturating_sub(terms[low]), Ordering::Relaxed);
    FL_N.fetch_add(1, Ordering::Relaxed);
    terms[low]
}

// Write history floor counters (Y.2): the term of `history_floor` that was the lowest (claimed `s0`,
// queued pieces' `min_p0`, the live versions, queued entries' `fmin`, the planner's foreign set), the
// sum of `now` less the floor, and the calls.
const FL_TERMS: usize = 5;
static FL_BY: [AtomicU64; FL_TERMS] = [const { AtomicU64::new(0) }; FL_TERMS];
static FL_AGE: AtomicU64 = AtomicU64::new(0);
static FL_N: AtomicU64 = AtomicU64::new(0);
// The oldest live version when the planner rebuilds its snapshot (Y.2): its age in sequence numbers
// (sum), its destination (last), the live list length (sum), the rebuilds counted. Then, for the 8
// oldest live versions of a rebuild: versions looked at, those whose words guest memory holds now, and
// those with `done_seq` at or past their `p0`.
static OLDV_AGE: AtomicU64 = AtomicU64::new(0);
static OLDV_DST: AtomicU64 = AtomicU64::new(0);
static OLDV_LEN: AtomicU64 = AtomicU64::new(0);
static OLDV_N: AtomicU64 = AtomicU64::new(0);
static OLD8_N: AtomicU64 = AtomicU64::new(0);
static OLD8_HELD: AtomicU64 = AtomicU64::new(0);
static OLD8_DONE: AtomicU64 = AtomicU64::new(0);

/// The Y.2 counters' text for the `core2` line (what holds the write history floor back, and how old
/// the oldest live versions are).
pub fn floor_report() -> String {
    let c = |x: &AtomicU64| x.load(Ordering::Relaxed);
    let n = c(&FL_N).max(1) as f64;
    let pc = |i: usize| c(&FL_BY[i]) as f64 * 100.0 / n;
    let m = c(&OLDV_N).max(1) as f64;
    let k = c(&OLD8_N).max(1) as f64;
    format!(
        "write history floor held by: claimed {:.1}%, piece versions {:.1}%, live versions {:.1}%, foreign {:.1}%, planner foreign {:.1}%; mean age of the floor {:.1} seqs; oldest live version: age {:.1} seqs (mean), destination {:#x} (last), live list length {:.1} (mean); oldest live versions: memory holds their words {:.1}%, done_seq past p0 {:.1}%",
        pc(0),
        pc(1),
        pc(2),
        pc(3),
        pc(4),
        c(&FL_AGE) as f64 / n,
        c(&OLDV_AGE) as f64 / m,
        c(&OLDV_DST),
        c(&OLDV_LEN) as f64 / m,
        c(&OLD8_HELD) as f64 * 100.0 / k,
        c(&OLD8_DONE) as f64 * 100.0 / k
    )
}

/// A recorder is done with piece `id` of generation `gn`.
pub fn complete(gn: u64, id: u64, out: Box<RecOut>, rec_ns: u64) {
    // (Lane RCS, `tune core2_rcs` 1: a wait for the shared lock is timed into the recorder's totals.)
    let mut g = if super::super::tune::core2_rcs() == 1 {
        match SH.try_lock() {
            Some(g) => g,
            None => {
                let t0 = super::tsc();
                let g = SH.lock();
                rcs::outside(rcs::O_DONEW, super::tsc().wrapping_sub(t0));
                g
            }
        }
    } else {
        SH.lock()
    };
    let th = hold(HD_COMPLETE);
    if g.gn == gn {
        // (`tune core2_take` 2: the entry is `id` less the front's id from the front, when ids run in steps of one.)
        let at = if take_lvl() >= 2 {
            let fast = g.pieces.front().and_then(|fr| id.checked_sub(fr.id)).map(|d| d as usize).filter(|&i| i < g.pieces.len() && g.pieces[i].id == id);
            fast.or_else(|| g.pieces.iter().position(|e| e.id == id))
        } else {
            g.pieces.iter().position(|e| e.piece.id == id)
        };
        if let Some(i) = at {
            let e = &mut g.pieces[i];
            if std::mem::take(&mut e.stale) {
                // (A wait the committer passed did not pass at once after this piece was taken:
                // `redo_after`. The result is dropped and the piece is claimed again.)
                e.st = St::Planned;
                e.s0 = 0;
                held(HS_COMPLETE, th);
                drop(g);
                out.release();
                wake_all(WK_COMPLETE);
                return;
            }
            if e.ep != 0 {
                CPW_DONE.fetch_add(super::tsc().wrapping_sub(e.ep), Ordering::Relaxed);
                CPW_DONE_N.fetch_add(1, Ordering::Relaxed);
                e.ep = 0;
            }
            e.st = St::Done(out);
            held(HS_COMPLETE, th);
            drop(g);
            // (`tune core2_wake` 1: a result matters to the committer only.)
            wake_committer(WK_COMPLETE);
            return;
        }
    }
    held(HS_COMPLETE, th);
    drop(g);
    // (K5, `core2_pcount` 1: the recorder time a restart threw away.)
    if super::super::tune::core2_pcount() != 0 {
        DROP_NS.fetch_add(rec_ns, Ordering::Relaxed);
        DROP_N.fetch_add(1, Ordering::Relaxed);
    }
    // (Cleared meanwhile: its batches go back to their slots.)
    out.release();
}

/// Whether the planner has begun planning submission `index` in generation `gn`.
pub fn planned(gn: u64, index: u64) -> bool {
    let g = lock_sh_c();
    sh_acq();
    g.gn == gn && g.planned >= index
}

/// `profile reset`.
pub fn reset() {
    CAUSES.lock().clear();
    for c in CLAIM_NONE.iter().chain(LC.iter()) {
        c.store(0, Ordering::Relaxed);
    }
    CLAIMED.store(0, Ordering::Relaxed);
    SH_ACQ.store(0, Ordering::Relaxed);
    for c in [&CLAIM_DIST, &LEAD_SKIPS, &FLUSHES, &FLUSHED] {
        c.store(0, Ordering::Relaxed);
    }
    for c in CPW_EP.iter().chain(CPX_CUT.iter()).chain([&CPW_FRESH, &CPW_AGE, &CPW_DONE, &CPW_DONE_N, &CPW_CMDS]) {
        c.store(0, Ordering::Relaxed);
    }
    for c in EPB_N.iter().chain(EPB_C.iter()).chain(EPL_N.iter()).chain(EPL_C.iter()).chain(EPP_N.iter()).chain(EPP_C.iter()).chain(EPS.iter()).chain(BLK_CUT.iter()).chain([&BLK_NOT_BAR, &CAP_L, &CAP_H]) {
        c.store(0, Ordering::Relaxed);
    }
    for c in CEN.iter().flatten().flatten() {
        c.store(0, Ordering::Relaxed);
    }
    for c in EMPTY_BY.iter().chain(TW_COUNT.iter()).chain(TW_CYCLES.iter()) {
        c.store(0, Ordering::Relaxed);
    }
    for c in SH_PIECES.iter().chain(SH_RUNS.iter()).chain([&SH_CLOSE_VER, &SH_CLOSE_CAP, &DROP_NS, &DROP_N]) {
        c.store(0, Ordering::Relaxed);
    }
    for c in FL_BY.iter().chain([&FL_AGE, &FL_N, &OLDV_AGE, &OLDV_DST, &OLDV_LEN, &OLDV_N, &OLD8_N, &OLD8_HELD, &OLD8_DONE]) {
        c.store(0, Ordering::Relaxed);
    }
    for c in HW_NS.iter().chain(HW_N.iter()).chain(HELD_NS.iter()).chain(HELD_N.iter()).chain(TK.iter()).chain([&TB_TAKES, &TB_PIECES, &TB_BACK, &TB_WAKES, &TB_FLOORS, &TB_ONE, &TB_CHAIN]) {
        c.store(0, Ordering::Relaxed);
    }
}

/// `tune core2_pcount` (K1, K5): a shadow of how part A would cut the pieces. Counting only.
/// Pieces the shadow cut at 32 and at 64 commands.
static SH_PIECES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Committer-packet runs by kind (counted in the shadow at 32): wait W1 or W2, memory write, other, unclassified.
static SH_RUNS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Shadow closes before a committer packet at 32: the open piece had versions, or six runs.
static SH_CLOSE_VER: AtomicU64 = AtomicU64::new(0);
static SH_CLOSE_CAP: AtomicU64 = AtomicU64::new(0);
/// Recorder time and count of the pieces a restart dropped (K5).
static DROP_NS: AtomicU64 = AtomicU64::new(0);
static DROP_N: AtomicU64 = AtomicU64::new(0);
/// The shadow's piece size limits.
const SH_LIMIT: [u32; 2] = [32, 64];

/// The shadow's open piece (one per size limit).
#[derive(Clone, Copy, Default)]
struct Sh {
    open: bool,
    cmds: u32,
    /// Committer-packet runs in it.
    cpk: u32,
    /// The last packet was a committer packet.
    in_run: bool,
    /// It holds a copy version.
    vers: bool,
}

/// The `core2_pcount` text of the `core2` line: K1 and K5. Empty while it is 0 and nothing counted.
pub fn pcount_report(flips: f64) -> String {
    let g = |c: &AtomicU64| c.load(Ordering::Relaxed);
    let any = g(&SH_PIECES[0]) + g(&SH_PIECES[1]) + g(&DROP_N) + SH_RUNS.iter().map(g).sum::<u64>();
    if super::super::tune::core2_pcount() == 0 && any == 0 {
        return String::new();
    }
    let per = |n: u64| n as f64 / flips;
    format!(
        "pcount pieces a flip: real {:.1}, shadow at 32 {:.1}, shadow at 64 {:.1}; committer-packet runs a flip: wait {:.1}, memory write {:.1}, other {:.1}, unclassified {:.1}; shadow closes a flip at 32: version {:.1}, run cap {:.1}; pcount recorder ms a flip on dropped pieces {:.2} ({:.1} pieces a flip)",
        per(super::CNT[C_PIECES].load(Ordering::Relaxed)),
        per(g(&SH_PIECES[0])),
        per(g(&SH_PIECES[1])),
        per(g(&SH_RUNS[0])),
        per(g(&SH_RUNS[1])),
        per(g(&SH_RUNS[2])),
        per(g(&SH_RUNS[3])),
        per(g(&SH_CLOSE_VER)),
        per(g(&SH_CLOSE_CAP)),
        g(&DROP_NS) as f64 / 1e6 / flips,
        per(g(&DROP_N))
    )
}

/// The horizon causes, for the status line.
pub fn horizon_causes() -> String {
    let g = CAUSES.lock();
    if g.is_empty() {
        return String::new();
    }
    format!("; horizons by cause: {}", g.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", "))
}

/// The oldest `p0` among the live versions the planner last handed to a piece (`u64::MAX`: none).
static LIVE_MIN_P0: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// The most live versions the planner keeps (the oldest goes first). 1,024 in both `tune
/// core2_serve` levels, so that "versions that left the list before a read wanted them" measures
/// the same list in both (draft 1k (S3b-2), term 5).
pub(super) const LIVE_MAX: usize = 1024;

/// A copy version the planner holds for later copies to read through, or a refused one.
struct Live {
    id: u64,
    /// Destination: address and bytes.
    dst: (u64, u64),
    /// None: refused (no words).
    words: Option<Arc<Vec<u32>>>,
    /// Other GPU work came after it in the stream: it may no longer hold.
    unsure: bool,
    /// The version (None: refused). Its `piece` is set when its piece is cut.
    ver: Option<Arc<Version>>,
    /// `tune core2_vend`: memory differed at the last test; not read again until `done_seq` passes this.
    retry: u64,
}

/// An open piece: packets from `from` on.
struct Open {
    from: u64,
    start: PieceStart,
    cmds: u32,
    waits: Vec<PieceWait>,
    reads: Vec<WalkRead>,
    /// A title synchronization (event, acquire, wait, flip) lies in it.
    sync: bool,
    /// It holds a packet that orders the GPU's work (`Cp::core2_is_barrier`).
    barrier: bool,
    /// It holds a packet that blocks the claim scan (draft 1i): what (`BK_*`), and whether some
    /// cause is not a wait a label can lift.
    block: bool,
    block_kind: u8,
    hard: bool,
    /// The copy versions made at its dispatches, in stream order.
    versions: Vec<Arc<Version>>,
    /// The live versions with words at its start (`Piece::start_versions`), and the oldest `p0` of them.
    svers: Arc<[Arc<Version>]>,
    smin: u64,
    /// The compute queues' versions known when it opened (`Piece::foreign`).
    fvers: Arc<[Arc<super::cplan::CVersion>]>,
    /// Lane PASS (`core2_pass` 1): the committer-packet runs it holds ([at, next) and kind, `Piece::runs`),
    /// whether the last packet was one (the run goes on), and how many runs (`cpk`).
    cpk: u32,
    runs: Vec<(u64, u64, u8)>,
    in_run: bool,
    /// Lane SCK2 (`Piece::walk_runs`, `walk_vals`): the words the walk read as runs, built while the piece's
    /// `wrun` is 1 or 2.
    wruns: Vec<(u64, u32, u32)>,
    wvals: Vec<u32>,
}

/// One level of indirect buffer nesting: where its buffer ends, and where the parent goes on
/// after the INDIRECT_BUFFER packet.
struct Level {
    end: u64,
    resume: u64,
}

/// An INDIRECT_BUFFER packet the walk stopped at.
struct Ib {
    target: u64,
    size: u32,
    chain: bool,
    next: u64,
}

struct Planner {
    gn: u64,
    /// The walk's state; None before the first start and while halted.
    w: Option<WalkState>,
    next_sub: u64,
    halted: bool,
    next_id: u64,
    part: u64,
    want: u64,
    /// Labels this queue's walk wrote since the last flip (W1): address -> (value, bytes; 0 bytes: a
    /// timestamp, value unknown).
    own: HashMap<u64, (u64, u8)>,
    // The submission being planned.
    sub: u64,
    out: Vec<Arc<Piece>>,
    open: Option<Open>,
    levels: Vec<Level>,
    cur: (u64, u32),
    top_buf: usize,
    depth: u32,
    pending_chk: Vec<(u64, u32, u64)>,
    req: Option<Ib>,
    halt: bool,
    piece_size: u32,
    /// `tune core2_cpw` 2 (lane CPX), read once a submission: small first pieces behind a hold.
    cpx: bool,
    /// `tune core2_cpw`, read once a submission (lane CPX2: 3 and up count where the waited front piece sits).
    lvl: u64,
    /// The nearest blocking piece cut in this generation (`u64::MAX`: none), its `BK_*`, and the command
    /// pieces cut since (saturating). Kept across submissions; reset on a new generation.
    hb_id: u64,
    hb_kind: u8,
    hb_cmdp: u16,
    /// `tune core2_cpw` 4 and 5 (lane CPX2): command pieces left in the window behind a liftable hold.
    win: u8,
    /// `tune core2_cpw` 5 (lane CPX2): command pieces left in the window behind a hard block (2 at the block).
    hwin: u8,
    /// 0 normal; 2 the next command piece is the first behind a liftable hold; 1 the second.
    after_hold: u8,
    /// Lane PASS: `tune core2_pass`, read once a submission (0 as before), and whether the packet being
    /// walked is a blocking one, whose piece ends after it (`after`).
    pass: u8,
    cut_after: bool,
    /// `tune core2_pcount`, read once a submission; the shadow pieces at `SH_LIMIT` (K1).
    pcount: bool,
    /// Lane SCK2: `tune core2_scheck` 4 to 6, read once a submission: the words the walk read are counted.
    wcount: bool,
    /// Lane SCK2: how the walk reads are kept (`Piece::wrun`), from `tune core2_scheck` read once a
    /// submission: 5 gives 1, 6 gives 2, else 0.
    wrun: u8,
    sh: [Sh; 2],
    frame: u64,
    /// Stalled at the cap (counted once per stall).
    stalled: bool,
    /// Which (program address, shader registrations) are the copy kernel.
    memo: std::collections::HashMap<(u64, u64), bool>,
    /// Copy versions held for read-through (draft 5.5), oldest first.
    live: Vec<Live>,
    next_vid: u64,
    /// The live versions with words, by destination (copy on write: rebuilt when the list changed
    /// and a piece opens, shared by the pieces that open on the same list), and the oldest `p0`.
    snap: Arc<[Arc<Version>]>,
    snap_min: u64,
    snap_dirty: bool,
    /// `tune core2_vend`: `done_seq` at the last walk.
    vend_done: u64,
    /// The compute queues' versions the waits tagged so far found (S3b-4): carried by every later
    /// piece, until a later copy overlaps them. Shared as a sorted slice, rebuilt when it changed.
    foreign: Vec<Arc<super::cplan::CVersion>>,
    fsnap: Arc<[Arc<super::cplan::CVersion>]>,
    fdirty: bool,
}

static PL: Mutex<Option<Box<Planner>>> = Mutex::new(None);

/// Why the last turn of the planner that planned nothing did not (`flightrec::PL_*`).
static IDLE_WHY: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The flight recorder's kind of the planner's last idle turn.
pub fn idle_why() -> usize {
    IDLE_WHY.load(Ordering::Relaxed) as usize
}

/// One turn of the planner (the scout thread): true when it planned a submission.
pub fn cycle() -> bool {
    let mut guard = PL.lock();
    let pl = guard.get_or_insert_with(|| Box::new(Planner::new()));
    let cap = super::super::tune::core2_cap().max(1) as usize;
    let (sub, bufs) = {
        let mut g = SH.lock();
        let _ht = HeldTimer::new(HD_PLANNER, HS_PLANNER);
        if g.gn != pl.gn {
            pl.gn = g.gn;
            pl.halted = false;
            pl.own.clear();
            pl.live.clear();
            pl.snap_dirty = true;
            pl.foreign.clear();
            pl.after_hold = 0;
            pl.hb_id = u64::MAX;
            pl.hb_kind = BK_NONE;
            pl.hb_cmdp = 0;
            pl.win = 0;
            pl.hwin = 0;
            pl.fdirty = true;
            FOREIGN_MIN_P0.store(u64::MAX, Ordering::Relaxed);
            pl.stalled = false;
            match g.start.take() {
                Some((w, next)) => {
                    pl.w = Some(w);
                    pl.next_sub = next;
                }
                None => pl.w = None,
            }
        }
        if !g.active || pl.w.is_none() || pl.halted {
            IDLE_WHY.store(flightrec::PL_HALT as u8, Ordering::Relaxed);
            return false;
        }
        if g.pieces.len() >= cap {
            if !pl.stalled {
                pl.stalled = true;
                count(C_CAP_STALLS);
            }
            IDLE_WHY.store(flightrec::PL_CAP as u8, Ordering::Relaxed);
            return false;
        }
        pl.stalled = false;
        let found = loop {
            if let Some(b) = g.inbox.get(&pl.next_sub) {
                break Some((pl.next_sub, b.clone()));
            }
            if g.popped >= pl.next_sub {
                // (A control entry took the number.)
                pl.next_sub += 1;
                continue;
            }
            break None;
        };
        let keep = g.inbox.split_off(&pl.next_sub);
        g.inbox = keep;
        match found {
            Some(f) => f,
            None => {
                IDLE_WHY.store(flightrec::PL_NOSUB as u8, Ordering::Relaxed);
                return false;
            }
        }
    };
    pl.next_sub = sub + 1;
    let t = Instant::now();
    PLANNING.store(sub.wrapping_add(1), Ordering::Relaxed);
    pl.plan_submission(sub, &bufs);
    PLANNING.store(0, Ordering::Relaxed);
    copy::PLANNED_SUB.store(sub, Ordering::Relaxed);
    add(C_PLAN_NS, t.elapsed().as_nanos() as u64);
    {
        let mut g = SH.lock();
        let _ht = HeldTimer::new(HD_PLANNER, HS_PLANNER);
        if g.gn == pl.gn {
            let before = g.pieces.len();
            g.pieces.extend(pl.out.drain(..).map(new_entry));
            UNLIFTED.fetch_add(g.pieces.iter().skip(before).filter(|e| e.block && !e.hard_block).count() as u64, Ordering::Relaxed);
            g.planned = g.planned.max(sub);
            super::CNT[C_DEPTH_MAX].fetch_max(g.pieces.len() as u64, Ordering::Relaxed);
        } else {
            pl.out.clear();
        }
    }
    wake_cycle();
    true
}

impl Planner {
    fn new() -> Planner {
        Planner {
            gn: 0,
            w: None,
            next_sub: 0,
            halted: false,
            next_id: 0,
            part: 0,
            want: 0,
            own: HashMap::new(),
            sub: 0,
            out: Vec::new(),
            open: None,
            levels: Vec::new(),
            cur: (0, 0),
            top_buf: 0,
            depth: 0,
            pending_chk: Vec::new(),
            req: None,
            halt: false,
            piece_size: 64,
            cpx: false,
            lvl: 0,
            hb_id: u64::MAX,
            hb_kind: BK_NONE,
            hb_cmdp: 0,
            win: 0,
            hwin: 0,
            after_hold: 0,
            pass: 0,
            cut_after: false,
            pcount: false,
            wcount: false,
            wrun: 0,
            sh: [Sh::default(); 2],
            frame: 0,
            stalled: false,
            memo: std::collections::HashMap::new(),
            live: Vec::new(),
            next_vid: 1,
            snap: Arc::from(Vec::new()),
            snap_min: u64::MAX,
            snap_dirty: false,
            vend_done: 0,
            foreign: Vec::new(),
            fsnap: Arc::from(Vec::new()),
            fdirty: false,
        }
    }

    /// Plans submission `sub`: its pieces are left in `self.out`.
    fn plan_submission(&mut self, sub: u64, bufs: &[(u64, u32)]) {
        count(C_SUBS);
        self.sub = sub;
        self.out.clear();
        self.open = None;
        self.pending_chk.clear();
        self.req = None;
        self.halt = false;
        self.piece_size = super::super::tune::core2_piece().clamp(1, 1 << 16) as u32;
        self.lvl = super::super::tune::core2_cpw();
        self.cpx = self.lvl == 2;
        if !matches!(self.lvl, 4 | 5) {
            self.win = 0;
        }
        if self.lvl != 5 {
            self.hwin = 0;
        }
        self.pass = super::super::tune::core2_pass().min(2) as u8;
        self.cut_after = false;
        if !self.cpx {
            self.after_hold = 0;
        }
        self.pcount = super::super::tune::core2_pcount() != 0;
        self.wcount = (4..=6).contains(&super::super::tune::core2_scheck());
        self.wrun = match super::super::tune::core2_scheck() {
            5 => 1,
            6 => 2,
            _ => 0,
        };
        self.sh = [Sh::default(); 2];
        // A title submission starts an epoch: the title wrote before it submitted (8.3).
        super::super::precache::end_scope(0);
        count(C_EPOCH_SUB);
        self.want = super::super::precache::epoch();
        self.frame = super::super::FRAMES.load(Ordering::Relaxed);
        let Some(mut w) = self.w.take() else { return };
        for (i, &(addr, size)) in bufs.iter().enumerate() {
            self.top_buf = i;
            self.depth = 0;
            self.levels.clear();
            self.levels.push(Level { end: addr + 4 * size as u64, resume: 0 });
            self.cur = (addr, size);
            if self.walk_buffer(&mut w, addr, size).is_err() {
                break;
            }
            self.emit_marker(&w, PieceEnd::Buffer);
        }
        if self.halt {
            // (The planner starts again from the committer's state after the horizon.)
            self.halted = true;
            return;
        }
        self.depth = 0;
        self.emit_marker(&w, PieceEnd::Submission);
        self.w = Some(w);
    }

    /// Walks one command buffer (and the buffers it calls). Err: a horizon was made.
    fn walk_buffer(&mut self, w: &mut WalkState, addr: u64, size: u32) -> Result<(), ()> {
        let (mut addr, mut size) = (addr, size);
        let mut from = addr;
        loop {
            let d = self.levels.len() - 1;
            self.levels[d].end = addr + 4 * size as u64;
            self.cur = (addr, size);
            self.depth = d as u32;
            match Cp::core2_walk(w, addr, size, from, self) {
                WalkEnd::End => {
                    self.sh_close_all();
                    self.close_open(addr + 4 * size as u64);
                    return Ok(());
                }
                WalkEnd::Bad(why, at) => {
                    self.sh_close_all();
                    self.close_open(at);
                    self.horizon_at(at, w, why);
                    return Err(());
                }
                WalkEnd::Stopped(at) => {
                    if self.halt {
                        return Err(());
                    }
                    let Some(ib) = self.req.take() else {
                        self.horizon_at(at, w, "walk stopped");
                        return Err(());
                    };
                    if ib.chain {
                        addr = ib.target;
                        size = ib.size;
                        from = ib.target;
                        continue;
                    }
                    if ib.size > 0 {
                        self.levels.push(Level { end: 0, resume: ib.next });
                        let r = self.walk_buffer(w, ib.target, ib.size);
                        self.levels.pop();
                        r?;
                    }
                    from = ib.next;
                }
            }
        }
    }

    /// Opens the piece packet `at` goes into: a piece is either barrier packets (and the state
    /// between them) or commands (and state): the other kind of packet ends it.
    fn open_for(&mut self, at: u64, w: &WalkState, bar: bool, cmd: bool) {
        // (Lane PASS, `core2_pass` 1: a piece holds both kinds of packet, the committer-packet runs
        // between its segments. What a packet asks of the cut is `route_before`.)
        if self.pass == 0 {
            if let Some(o) = &self.open {
                if (bar && !o.barrier) || (cmd && o.barrier) {
                    self.close_open(at);
                }
            }
        }
        self.ensure_open(at, w);
        if let Some(o) = self.open.as_mut() {
            if bar && self.pass == 0 {
                o.barrier = true;
            }
        }
    }

    /// Lane PASS (`core2_pass` 1), before a packet joins a piece: a blocking packet is a piece of its own, so
    /// the open piece ends here and ends again after the packet (`cut_after`, `after`); a committer packet
    /// does not start a run in a piece that holds versions, or a run beyond `SEG_MAX`.
    fn route_before(&mut self, rt: Route, at: u64) {
        match rt {
            Route::Block => {
                self.close_open(at);
                self.cut_after = true;
            }
            Route::Committer(_) => {
                let Some(o) = self.open.as_ref() else { return };
                if !o.versions.is_empty() {
                    segment::sc_add(segment::SC_VER, 1);
                    self.close_open(at);
                } else if !o.in_run && o.cpk >= SEG_MAX {
                    segment::sc_add(segment::SC_CAP, 1);
                    self.close_open(at);
                }
            }
            Route::Through => {}
        }
    }

    /// Lane PASS, after the packet joined its piece: a committer packet starts a run in it or goes on with
    /// the last one ([at, next), the kind of the packet that started it); any other packet ends the run.
    fn route_after(&mut self, rt: Route, at: u64, next: u64) {
        let Some(o) = self.open.as_mut() else { return };
        match rt {
            Route::Committer(kind) => {
                if o.in_run {
                    if let Some(r) = o.runs.last_mut() {
                        r.1 = next;
                    }
                } else {
                    o.cpk += 1;
                    o.runs.push((at, next, kind as u8));
                    o.in_run = true;
                }
            }
            Route::Through | Route::Block => o.in_run = false,
        }
    }

    fn ensure_open(&mut self, at: u64, w: &WalkState) {
        if self.open.is_none() {
            let mut ws = w.clone();
            ws.labels.clear();
            ws.flip = None;
            let (svers, smin) = self.snapshot();
            let fvers = if super::cplan::wanted() { self.foreign_snap() } else { Arc::from(Vec::new()) };
            self.open = Some(Open { from: at, start: PieceStart { walk: ws, fence_pending: false, unknown: Vec::new() }, cmds: 0, waits: Vec::new(), reads: Vec::new(), sync: false, barrier: false, block: false, block_kind: BK_NONE, hard: false, versions: Vec::new(), svers, smin, fvers, cpk: 0, runs: Vec::new(), in_run: false, wruns: Vec::new(), wvals: Vec::new() });
        }
    }

    /// The open piece holds a packet that blocks the claim scan: `kind` (`BK_*`). A cause no label
    /// can lift wins over a wait.
    fn mark_block(&mut self, kind: u8) {
        let Some(o) = self.open.as_mut() else { return };
        let hard = !bk_liftable(kind);
        if o.block_kind == BK_NONE || (hard && !o.hard) {
            o.block_kind = kind;
        }
        o.hard |= hard;
        o.block = true;
    }

    /// The shadow's piece `i` ends (K1).
    fn sh_close(&mut self, i: usize) {
        if self.sh[i].open {
            SH_PIECES[i].fetch_add(1, Ordering::Relaxed);
            self.sh[i] = Sh::default();
        }
    }

    /// An indirect buffer, a buffer end or a horizon ends every shadow piece.
    fn sh_close_all(&mut self) {
        if self.pcount {
            self.sh_close(0);
            self.sh_close(1);
        }
    }

    /// The shadow takes a packet (K1; part A's cuts, design 1.3).
    fn sh_packet(&mut self, k: Route) {
        if !self.pcount {
            return;
        }
        for i in 0..2 {
            match k {
                Route::Block => {
                    // (Closed before and after: a piece of its own.)
                    self.sh_close(i);
                    SH_PIECES[i].fetch_add(1, Ordering::Relaxed);
                }
                Route::Committer(kind) => {
                    let s = self.sh[i];
                    if s.open && s.vers {
                        if i == 0 {
                            SH_CLOSE_VER.fetch_add(1, Ordering::Relaxed);
                        }
                        self.sh_close(i);
                    } else if s.open && !s.in_run && s.cpk >= SEG_MAX {
                        if i == 0 {
                            SH_CLOSE_CAP.fetch_add(1, Ordering::Relaxed);
                        }
                        self.sh_close(i);
                    }
                    let s = &mut self.sh[i];
                    s.open = true;
                    if !s.in_run {
                        s.cpk += 1;
                        s.in_run = true;
                        if i == 0 {
                            SH_RUNS[kind].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                Route::Through => {
                    let s = &mut self.sh[i];
                    s.open = true;
                    s.in_run = false;
                }
            }
        }
    }

    /// The shadow takes a copy version made at the packet being walked: no committer packet in a
    /// piece with versions (design I5c).
    fn sh_version(&mut self) {
        for i in 0..2 {
            if self.sh[i].open && self.sh[i].cpk > 0 {
                self.sh_close(i);
            }
            let s = &mut self.sh[i];
            s.open = true;
            s.vers = true;
        }
    }

    /// A piece is cut: it waits in `out` for the submission's end, or, with `tune core2_flush` N above 0, goes to
    /// `SH` with the others cut since the last flush once N are waiting.
    fn push_out(&mut self, p: Arc<Piece>) {
        self.out.push(p);
        let every = super::super::tune::core2_flush() as usize;
        if every != 0 && self.out.len() >= every {
            self.flush();
        }
    }

    /// `tune core2_flush`: the pieces cut so far in this submission are published, in order, as the end of the
    /// submission would publish them; the first flush sets `planned`. The committer and the recorders are woken.
    /// When the generation moved they are dropped, as the end of the submission drops them.
    fn flush(&mut self) {
        let n = self.out.len() as u64;
        let published = {
            let mut g = SH.lock();
            let _ht = HeldTimer::new(HD_PLANNER, HS_PLANNER);
            if g.gn == self.gn {
                let before = g.pieces.len();
                g.pieces.extend(self.out.drain(..).map(new_entry));
                UNLIFTED.fetch_add(g.pieces.iter().skip(before).filter(|e| e.block && !e.hard_block).count() as u64, Ordering::Relaxed);
                g.planned = g.planned.max(self.sub);
                super::CNT[C_DEPTH_MAX].fetch_max(g.pieces.len() as u64, Ordering::Relaxed);
                true
            } else {
                self.out.clear();
                false
            }
        };
        if published {
            FLUSHES.fetch_add(1, Ordering::Relaxed);
            FLUSHED.fetch_add(n, Ordering::Relaxed);
            wake_cycle();
        }
    }

    /// The open piece ends at `to` (exclusive).
    fn close_open(&mut self, to: u64) {
        if let Some(o) = self.open.take() {
            if to > o.from {
                let p = self.piece(o, to, PieceKind::Record, PieceEnd::None);
                self.push_out(p);
            }
        }
    }

    /// What is left to run from `at` in the buffer being walked and its callers: (address,
    /// dwords, depth), innermost first.
    fn rest_from(&self, at: u64) -> Vec<(u64, u32, u32)> {
        let d = self.levels.len() - 1;
        let mut v = vec![(at, (self.levels[d].end.saturating_sub(at) / 4) as u32, d as u32)];
        for k in (0..d).rev() {
            let r = self.levels[k + 1].resume;
            v.push((r, (self.levels[k].end.saturating_sub(r) / 4) as u32, k as u32));
        }
        v
    }

    fn piece(&mut self, o: Open, to: u64, kind: PieceKind, end: PieceEnd) -> Arc<Piece> {
        let dwords = (to.saturating_sub(o.from) / 4) as u32;
        if self.cpx {
            // (Lane CPX: the first two command pieces behind a liftable hold are cut small. Barrier
            // pieces, markers and horizons do not use up the count.)
            if self.after_hold > 0 && o.cmds > 0 && !o.barrier && kind == PieceKind::Record {
                self.after_hold -= 1;
            }
            if o.block && !o.hard && kind == PieceKind::Record {
                self.after_hold = 2;
            }
        }
        let id = self.next_id;
        self.next_id += 1;
        if matches!(self.lvl, 4 | 5) {
            // (Lane CPX2, levels 4 and 5: the window of 8 command pieces behind a liftable hold. Hard blocks leave it as it is.)
            if o.cmds > 0 && !o.barrier && kind == PieceKind::Record {
                self.win = self.win.saturating_sub(1);
            }
            if o.block && !o.hard && kind == PieceKind::Record {
                self.win = 8;
            }
        }
        if self.lvl == 5 {
            // (Lane CPX2, level 5: the first two command pieces behind a hard block.)
            if o.cmds > 0 && !o.barrier && kind == PieceKind::Record {
                self.hwin = self.hwin.saturating_sub(1);
            }
            if o.block && o.hard && kind == PieceKind::Record {
                self.hwin = 2;
            }
        }
        // (`tune core2_cpw` 3 and up, lane CPX2, counting only: tag the piece with the nearest blocking piece
        // before it, and count the command pieces behind blocking pieces.)
        let (mut t_id, mut t_kind, mut t_pos) = (u64::MAX, BK_NONE, 0u16);
        if self.lvl >= 3 {
            let cmd_piece = o.cmds > 0 && !o.barrier && kind == PieceKind::Record;
            t_id = self.hb_id;
            t_kind = self.hb_kind;
            t_pos = self.hb_cmdp;
            if cmd_piece {
                if t_kind != BK_NONE {
                    let s = !bk_liftable(t_kind) as usize;
                    let p = match t_pos {
                        0 => 0,
                        1 => 1,
                        2..=7 => 2,
                        _ => 3,
                    };
                    let ce = &CEN[s][p];
                    ce[0].fetch_add(1, Ordering::Relaxed);
                    ce[1].fetch_add(o.cmds as u64, Ordering::Relaxed);
                    if o.cmds >= 8 {
                        ce[2].fetch_add(1, Ordering::Relaxed);
                    }
                    if o.cmds >= 16 {
                        ce[3].fetch_add(1, Ordering::Relaxed);
                    }
                }
                self.hb_cmdp = self.hb_cmdp.saturating_add(1);
            }
            if o.block && kind == PieceKind::Record {
                self.hb_id = id;
                self.hb_kind = o.block_kind;
                self.hb_cmdp = 0;
                BLK_CUT[(o.block_kind as usize).min(9)].fetch_add(1, Ordering::Relaxed);
                if !o.barrier {
                    BLK_NOT_BAR.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        count(C_PIECES);
        add(C_CMDS, o.cmds as u64);
        let part = self.part;
        if o.sync {
            self.part += 1;
        }
        if o.cpk > 0 && !o.versions.is_empty() {
            // (Lane PASS: the version rule keeps this at 0.)
            segment::sc_add(segment::SC_VER_CPK, 1);
        }
        // (The versions it made now know their piece; the live list keeps the cut ones, which the
        // pieces that open next share.)
        let mut made = Vec::with_capacity(o.versions.len());
        let mut min_p0 = o.smin;
        for v in o.versions {
            let nv = Arc::new(Version { piece: id, ..(*v).clone() });
            if let Some(l) = self.live.iter_mut().rev().find(|l| l.id == nv.id) {
                l.ver = Some(nv.clone());
                self.snap_dirty = true;
            }
            if nv.p0 != 0 {
                min_p0 = min_p0.min(nv.p0);
            }
            made.push(nv);
        }
        Arc::new(Piece {
            id,
            gn: self.gn,
            sub: self.sub,
            buf: self.cur,
            top_buf: self.top_buf,
            from: o.from,
            to,
            depth: self.depth,
            start: o.start,
            want: self.want,
            frame: self.frame,
            tune_gen: 0,
            versions: VersionSet { list: made },
            start_versions: o.svers,
            foreign: o.fvers,
            min_p0,
            waits: o.waits,
            kind,
            cost: o.cmds,
            walk_reads: o.reads,
            wrun: self.wrun,
            walk_runs: o.wruns,
            walk_vals: o.wvals,
            part,
            barrier: o.barrier && self.pass == 0,
            pass: self.pass,
            cpk: o.cpk as u16,
            runs: o.runs,
            block: o.block || kind == PieceKind::Horizon,
            block_kind: if kind == PieceKind::Horizon { BK_HORIZON } else { o.block_kind },
            hard_block: o.hard || kind == PieceKind::Horizon,
            hold_id: t_id,
            hold_kind: t_kind,
            hold_pos: t_pos,
            end,
            hash: Cp::core2_hash_range(o.from, dwords),
            chk: std::mem::take(&mut self.pending_chk),
            rest: self.rest_from(o.from),
            rest_to: self.rest_from(to),
        })
    }

    /// The live versions with words as a sorted shared list (see `snap`), and the oldest `p0`. Empty
    /// with `tune core2_serve` 0: recorders then take no version.
    fn snapshot(&mut self) -> (Arc<[Arc<Version>]>, u64) {
        if super::super::tune::core2_serve() == 0 {
            LIVE_MIN_P0.store(u64::MAX, Ordering::Relaxed);
            return (Arc::from(Vec::new()), u64::MAX);
        }
        let vage = super::super::tune::core2_vage();
        if vage != 0 {
            // (Y.3, an instrument: the live versions whose `p0` lags `next_seq` by more than `vage` go, as
            // an eviction does, and are counted apart. Queued pieces keep their `min_p0`.)
            let now = super::super::exec::next_seq();
            let mut gone: Vec<(u64, u64)> = Vec::new();
            self.live.retain(|l| match &l.ver {
                Some(v) if v.p0 != 0 && now.saturating_sub(v.p0) > vage => {
                    gone.push(l.dst);
                    false
                }
                _ => true,
            });
            for &(a, n) in &gone {
                copy::count(K_EVICTED);
                copy::count(copy::K_AGED);
                copy::note_evicted(a, n);
                copy::note_aged(a, n);
            }
            if !gone.is_empty() {
                self.snap_dirty = true;
            }
        }
        let vend = super::super::tune::core2_vend();
        let rdw = super::super::tune::core2_rdw();
        if vend != 0 {
            // (Z.4: a live version whose copy is done on the card (its batch's sequence is at or below
            // `done_seq`) and whose words guest memory holds ends. Oldest first; the walk stops at the
            // first copy not done. Not `note_evicted`: the reads it served are now plain memory reads.)
            let done = super::super::exec::done_seq();
            if vend == 2 || done != self.vend_done {
                let t0 = Instant::now();
                self.vend_done = done;
                let k_max = if vend == 2 { 32 } else if vend == 4 { 16 } else { 8 };
                let mut reads = 0;
                let mut ended: Vec<u64> = Vec::new();
                for l in self.live.iter_mut() {
                    if reads >= k_max {
                        break;
                    }
                    let Some(v) = &l.ver else { continue };
                    let s = v.seq.load(Ordering::Acquire);
                    if s == u64::MAX {
                        copy::count(copy::K_VEND_REFUSED);
                        if vend == 4 {
                            // (Level 4: refused at commit, nothing needs it; it ends, counted once.)
                            if rdw >= 1 {
                                rdw_note_ended(v, done, 2);
                            }
                            ended.push(l.id);
                        }
                        continue;
                    }
                    if s == 0 || s > done {
                        copy::count(copy::K_VEND_NOTDONE);
                        break;
                    }
                    if done < l.retry {
                        continue;
                    }
                    reads += 1;
                    copy::count(copy::K_VEND_TESTED);
                    let mem = super::super::forward::read_guest_words(v.dst.0, v.words.len());
                    if !mem.is_empty() && mem[..] == v.words[..] {
                        if vend == 3 {
                            l.retry = done + 64;
                        } else {
                            if rdw >= 2 && rdw_unfinished(v, done) {
                                // (Level 2: an unfinished batch still writes it; it keeps serving until that batch is done.)
                                copy::count(copy::K_RDW_KEPT);
                                l.retry = done + 1;
                                continue;
                            }
                            if rdw >= 1 {
                                rdw_note_ended(v, done, 0);
                            }
                            ended.push(l.id);
                        }
                    } else if vend == 4 && !mem.is_empty() && mem.len() == v.words.len() && {
                        // (Level 4: every word that differs is neither old nor an earlier word: the guard refuses it.)
                        (0..mem.len()).all(|k| {
                            let m = mem[k];
                            m == v.words[k] || (v.old.get(k) != Some(&m) && !v.earlier.iter().any(|e| e.get(k) == Some(&m)))
                        })
                    } {
                        if rdw >= 2 && rdw_unfinished(v, done) {
                            copy::count(copy::K_RDW_KEPT);
                            l.retry = done + 1;
                            continue;
                        }
                        copy::count(copy::K_VEND_DEAD);
                        if rdw >= 1 {
                            rdw_note_ended(v, done, 1);
                        }
                        ended.push(l.id);
                    } else {
                        if vend == 4 && !mem.is_empty() {
                            copy::count(copy::K_VEND_HOLDOLD);
                        }
                        copy::count(copy::K_VEND_DIFFERS);
                        l.retry = done + 64;
                    }
                }
                if !ended.is_empty() {
                    copy::add(copy::K_VEND_ENDED, ended.len() as u64);
                    self.live.retain(|l| !ended.contains(&l.id));
                    self.snap_dirty = true;
                }
                copy::add(copy::K_VEND_NS, t0.elapsed().as_nanos() as u64);
            }
        }
        if self.snap_dirty {
            let mut v: Vec<Arc<Version>> = self.live.iter().filter_map(|l| l.ver.clone()).collect();
            v.sort_by_key(|x| x.dst.0);
            self.snap_min = v.iter().map(|x| x.p0).filter(|&p| p != 0).min().unwrap_or(u64::MAX);
            // (Y.2, counting: the oldest live version's age and destination, and for the 8 oldest whether
            // guest memory already holds their words and `done_seq` is at or past their `p0`.)
            if self.snap_min != u64::MAX {
                let now = super::super::exec::next_seq();
                let mut old: Vec<&Arc<Version>> = v.iter().filter(|x| x.p0 != 0).collect();
                if old.len() > 8 {
                    old.select_nth_unstable_by_key(7, |x| x.p0);
                    old.truncate(8);
                }
                if let Some(o) = old.iter().min_by_key(|x| x.p0) {
                    OLDV_AGE.fetch_add(now.saturating_sub(o.p0), Ordering::Relaxed);
                    OLDV_DST.store(o.dst.0, Ordering::Relaxed);
                    OLDV_LEN.fetch_add(self.live.len() as u64, Ordering::Relaxed);
                    OLDV_N.fetch_add(1, Ordering::Relaxed);
                }
                let done = super::super::exec::done_seq();
                for x in old {
                    OLD8_N.fetch_add(1, Ordering::Relaxed);
                    if super::super::forward::read_guest_words(x.dst.0, x.words.len())[..] == x.words[..] {
                        OLD8_HELD.fetch_add(1, Ordering::Relaxed);
                    }
                    if done >= x.p0 {
                        OLD8_DONE.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            self.snap = v.into();
            self.snap_dirty = false;
            // (A piece the planner cuts later may take any of these: the write history is kept back to
            // the oldest, `history_floor`.)
            LIVE_MIN_P0.store(self.snap_min, Ordering::Relaxed);
        }
        (self.snap.clone(), self.snap_min)
    }

    /// The compute queues' versions the waits found, as a shared slice by destination (rebuilt when
    /// the set changed; a version its command processor refused is left out).
    fn foreign_snap(&mut self) -> Arc<[Arc<super::cplan::CVersion>]> {
        if self.fdirty {
            self.foreign.retain(|v| v.bad.load(Ordering::Relaxed) == 0);
            let mut v = self.foreign.clone();
            v.sort_by_key(|x| (x.dst.0, x.id));
            FOREIGN_MIN_P0.store(foreign_min(&v), Ordering::Relaxed);
            self.fsnap = v.into();
            self.fdirty = false;
        }
        self.fsnap.clone()
    }

    /// A copy over [dst, dst + bytes) (a version, or one refused for shape or busy inputs) ends the
    /// compute queues' versions over it: later pieces do not carry them.
    fn drop_foreign(&mut self, dst: u64, bytes: u64) {
        let n = self.foreign.len();
        self.foreign.retain(|v| !(v.dst.0 < dst + bytes && dst < v.dst.0 + v.dst.1));
        if self.foreign.len() != n {
            self.fdirty = true;
        }
    }

    /// A direct dispatch of the walk: when it is the copy kernel, its version (draft 5.1 to 5.5).
    /// Not a copy: other GPU work, which makes the versions held unsure.
    fn eval_copy(&mut self, w: &WalkState, at: u64, groups: [u32; 3]) {
        use std::cell::{Cell, RefCell};
        let t = Instant::now();
        let serve = super::super::tune::core2_serve() != 0;
        let (hit_ref, hit_unsure, through) = (Cell::new(false), Cell::new(false), RefCell::new(Vec::<Through>::new()));
        let r = {
            let live = &self.live;
            // (Words read from a version of ours, not from guest memory: the copy it reads from
            // has not run yet on the card.)
            let overlay = |addr: u64, out: &mut [u32]| {
                let end = addr + 4 * out.len() as u64;
                for l in live.iter() {
                    let (b, len) = l.dst;
                    if b >= end || addr >= b + len {
                        continue;
                    }
                    let Some(words) = &l.words else {
                        hit_ref.set(true);
                        continue;
                    };
                    if l.unsure {
                        hit_unsure.set(true);
                    }
                    through.borrow_mut().push(Through { vid: l.id, lo: addr.max(b), hi: end.min(b + len), pkt: at });
                    for (k, o) in out.iter_mut().enumerate() {
                        let a = addr + 4 * k as u64;
                        if a >= b && a < b + 4 * words.len() as u64 {
                            *o = words[((a - b) / 4) as usize];
                        }
                    }
                }
            };
            Cp::core2_eval_copy(w, groups, &mut self.memo, &overlay, &|r| super::super::exec::Exec::ranges_busy(r))
        };
        let dst_of = |d: u64, bytes: u64| (d, bytes);
        let p0 = if serve { super::super::exec::next_seq().max(1) } else { 0 };
        match r {
            cp::CopyEval::Not => {
                for l in self.live.iter_mut() {
                    l.unsure = true;
                }
            }
            cp::CopyEval::Made { dst, words, from, program, hash } => {
                copy::count(K_EVAL);
                // (Lane PASS: no committer packet in a piece that makes a version; the open piece ends before
                // this dispatch and the version goes to a new one.)
                if self.pass != 0 && self.open.as_ref().is_some_and(|o| o.cpk > 0) {
                    segment::sc_add(segment::SC_VER, 1);
                    self.close_open(at);
                    self.ensure_open(at, w);
                }
                let bytes = 4 * words.len() as u64;
                // (The words of the versions this one replaces over the same destination: memory may
                // hold one of them until this copy runs. Oldest first, at most 8.)
                let mut earlier: Vec<Arc<Vec<u32>>> = Vec::new();
                if serve {
                    if let Some(v) = self.live.iter().filter(|l| l.dst.0 == dst).find_map(|l| l.ver.as_ref()) {
                        earlier.extend(v.earlier.iter().cloned());
                        earlier.push(v.words.clone());
                        if earlier.len() > EARLIER_MAX {
                            earlier.drain(..earlier.len() - EARLIER_MAX);
                        }
                    }
                }
                self.live.retain(|l| !(l.dst.0 < dst + bytes && dst < l.dst.0 + l.dst.1));
                self.drop_foreign(dst, bytes);
                copy::forget_evicted(dst, bytes);
                let id = self.next_vid;
                self.next_vid += 1;
                if hit_ref.get() || hit_unsure.get() {
                    copy::count(if hit_ref.get() { K_REF_THROUGH_REF } else { K_REF_THROUGH_UNSURE });
                    copy::note_refused(dst, if hit_ref.get() { 2 } else { 3 }, self.frame);
                    self.live.push(Live { id, dst: dst_of(dst, bytes), words: None, unsure: false, ver: None, retry: 0 });
                } else {
                    let through = through.into_inner();
                    if !through.is_empty() {
                        copy::count(K_THROUGH);
                    }
                    copy::count(K_MADE);
                    let words = Arc::new(words);
                    let inputs = super::super::forward::inputs_ranges(&from).to_vec();
                    let old: Arc<[u32]> = if serve { super::super::forward::read_guest_words(dst, words.len()) } else { Arc::from(Vec::new()) };
                    copy::note_dst(dst, bytes);
                    let v = Arc::new(Version { id, piece: 0, pos: at, p0, seq: Arc::new(std::sync::atomic::AtomicU64::new(0)), dst: dst_of(dst, bytes), words: words.clone(), old, earlier, inputs, through, program, hash, from: Arc::new(from) });
                    self.live.push(Live { id, dst: v.dst, words: Some(words), unsure: false, ver: Some(v.clone()), retry: 0 });
                    if let Some(o) = self.open.as_mut() {
                        o.versions.push(v);
                    }
                }
            }
            cp::CopyEval::Refused { busy, dst } => {
                copy::count(K_EVAL);
                copy::count(if busy { K_REF_BUSY } else { K_REF_SHAPE });
                if let Some((d, bytes)) = dst {
                    copy::note_refused(d, busy as u8, self.frame);
                    self.live.retain(|l| !(l.dst.0 < d + bytes && d < l.dst.0 + l.dst.1));
                    self.drop_foreign(d, bytes);
                    copy::forget_evicted(d, bytes);
                    let id = self.next_vid;
                    self.next_vid += 1;
                    self.live.push(Live { id, dst: (d, bytes), words: None, unsure: false, ver: None, retry: 0 });
                }
            }
        }
        self.snap_dirty = true;
        if self.live.len() > LIVE_MAX {
            // (Counted, and its destination remembered: a read that wants it later is counted as
            // "left the live list", `copy::note_wanted`.)
            let l = self.live.remove(0);
            if l.ver.is_some() {
                copy::count(K_EVICTED);
                copy::note_evicted(l.dst.0, l.dst.1);
            }
        }
        copy::add(K_NS, t.elapsed().as_nanos() as u64);
    }

    /// A marker piece: a top-level buffer or the submission ended.
    fn emit_marker(&mut self, w: &WalkState, end: PieceEnd) {
        let at = self.levels.first().map_or(0, |l| l.end);
        let mut ws = w.clone();
        ws.labels.clear();
        ws.flip = None;
        let o = Open { from: at, start: PieceStart { walk: ws, fence_pending: false, unknown: Vec::new() }, cmds: 0, waits: Vec::new(), reads: Vec::new(), sync: false, barrier: false, block: false, block_kind: BK_NONE, hard: false, versions: Vec::new(), svers: Arc::from(Vec::new()), smin: u64::MAX, fvers: Arc::from(Vec::new()), cpk: 0, runs: Vec::new(), in_run: false, wruns: Vec::new(), wvals: Vec::new() };
        let p = self.piece(o, at, PieceKind::Record, end);
        // (A marker is not a piece of commands.)
        super::CNT[C_PIECES].fetch_sub(1, Ordering::Relaxed);
        self.push_out(p);
    }

    /// The committer runs the rest of the submission from `at`; nothing more is planned until it
    /// has.
    fn horizon_at(&mut self, at: u64, w: &WalkState, why: &'static str) {
        self.halt = true;
        count(C_HORIZONS);
        *CAUSES.lock().entry(why).or_default() += 1;
        let mut ws = w.clone();
        ws.labels.clear();
        ws.flip = None;
        let o = Open { from: at, start: PieceStart { walk: ws, fence_pending: false, unknown: Vec::new() }, cmds: 0, waits: Vec::new(), reads: Vec::new(), sync: false, barrier: false, block: false, block_kind: BK_NONE, hard: false, versions: Vec::new(), svers: Arc::from(Vec::new()), smin: u64::MAX, fvers: Arc::from(Vec::new()), cpk: 0, runs: Vec::new(), in_run: false, wruns: Vec::new(), wvals: Vec::new() };
        let p = self.piece(o, at, PieceKind::Horizon, PieceEnd::None);
        self.push_out(p);
    }

    fn horizon(&mut self, pkt: &WalkPkt, w: &WalkState, why: &'static str) -> Step {
        self.sh_close_all();
        self.close_open(pkt.at);
        self.horizon_at(pkt.at, w, why);
        Step::Stop
    }
}

/// What `Cp::core2_classify_wait` found of a wait on memory.
pub struct WaitClass {
    pub addr: u64,
    pub tag: WaitTag,
    /// The CPU, not a GPU queue, wrote the label last.
    pub cpu: bool,
    /// For a W2 wait on a label a GPU queue wrote: that queue's fe2 view.
    pub view: Option<u32>,
    /// The label could not be read (class W5, never lifted).
    pub unreadable: bool,
    pub wide: bool,
    pub func: u32,
    pub mask: u64,
    pub reference: u64,
}

impl WalkSink for Planner {
    fn before(&mut self, pkt: &WalkPkt, p: &dyn Fn(u64) -> u32, w: &mut WalkState) -> Step {
        let (opc, n, at) = (pkt.opcode, pkt.n, pkt.at);
        match opc {
            op::NOP if n >= 2 && p(0) == DS_MAGIC => match p(1) {
                pop::FLIP => {
                    // A flip is a piece of its own.
                    self.sh_packet(Route::Block);
                    self.close_open(at);
                    self.open_for(at, w, true, false);
                    if let Some(o) = self.open.as_mut() {
                        o.sync = true;
                    }
                    self.mark_block(BK_FLIP);
                    self.close_open(pkt.next);
                    self.own.clear();
                    return Step::Done;
                }
                pop::BRANCH => return self.horizon(pkt, w, "BRANCH"),
                pop::CONTEXT_STATE if n >= 3 && p(2) == 2 && w.stack.is_empty() => {
                    // (A pop without a push: nothing to restore.)
                    self.sh_packet(Route::Through);
                    self.open_for(at, w, false, false);
                    self.route_after(Route::Through, at, pkt.next);
                    return Step::Done;
                }
                _ => {}
            },
            op::INDIRECT_BUFFER => {
                let target = addr64(p(0) & !3, p(1));
                let c = p(2);
                let size = c & 0xF_FFFF;
                if self.levels.len() > 6 {
                    return self.horizon(pkt, w, "indirect buffers nested too deep");
                }
                if size > 0 && !Cp::core2_readable(target, 4 * size as u64) {
                    return self.horizon(pkt, w, "indirect buffer not mapped");
                }
                self.sh_close_all();
                self.close_open(at);
                // (The packet itself is checked with the first piece after it; the buffer it
                // calls by that buffer's own pieces.)
                self.pending_chk.push((at, (n + 1) as u32, Cp::core2_hash_range(at, (n + 1) as u32)));
                self.req = Some(Ib { target, size, chain: c & (1 << 20) != 0, next: pkt.next });
                return Step::Stop;
            }
            op::COND_EXEC => return self.horizon(pkt, w, "COND_EXEC"),
            op::REWIND => return self.horizon(pkt, w, "REWIND"),
            op::COPY_DATA if (p(0) >> 8) & 0xF == 0 => return self.horizon(pkt, w, "COPY_DATA to a register"),
            op::WRITE_DATA if (p(0) >> 8) & 0xF == 0 => {
                self.sh_packet(Route::Through);
                self.open_for(at, w, true, false);
                self.route_after(Route::Through, at, pkt.next);
                Cp::core2_walk_write_regs(w, n, p);
                return Step::Done;
            }
            _ => {}
        }
        let (ind_kind, ind_ok) = Cp::core2_ind_class(w, opc, p);
        if ind_kind != 0 {
            use super::ind::{I_ELIGIBLE, I_HORIZON, I_PLAN, count as icount};
            icount(I_PLAN + ind_kind as usize - 1);
            if ind_ok {
                icount(I_ELIGIBLE + ind_kind as usize - 1);
            } else if super::super::tune::core2_ind() != 0 {
                // The SGPR value is card data: the committer runs this draw itself (4.1).
                icount(I_HORIZON);
                return self.horizon(pkt, w, "indirect draw SGPRs");
            }
        }
        let bar = Cp::core2_is_barrier(opc, n, p);
        let cmd = cp::is_command(opc) || matches!(opc, op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI);
        // (A wait is classed before the piece is chosen: part A's route depends on its tag. The class reads
        // memory and the walk's own labels only.)
        let class = if matches!(opc, op::WAIT_REG_MEM | op::WAIT_REG_MEM64) { Cp::core2_classify_wait(opc, &self.own, p) } else { None };
        // (K1: how part A routes this packet, `segment::route`.)
        let sk = segment::route(opc, n, p, bar, class.as_ref().map(|c| c.tag));
        if self.pass != 0 {
            self.route_before(sk, at);
        }
        self.open_for(at, w, bar, cmd);
        if self.pass != 0 {
            self.route_after(sk, at, pkt.next);
        }
        // (Port private ops block the scan, except the markers and the context state: the
        // committer records them, so a recorder must not run ahead of them.)
        if opc == op::NOP && n >= 2 && p(0) == DS_MAGIC {
            match p(1) {
                pop::WAIT_SAFE_FOR_RENDERING => self.mark_block(BK_SAFE),
                pop::LOD_STATS => self.mark_block(BK_LOD),
                pop::CONTEXT_STATE | pop::PUSH_MARKER | pop::SET_MARKER | pop::POP_MARKER => {}
                _ => self.mark_block(BK_OTHER),
            }
        }
        if opc == op::DISPATCH_DIRECT {
            let nv = self.open.as_ref().map_or(0, |o| o.versions.len());
            self.eval_copy(w, at, [p(0), p(1), p(2)]);
            if self.pcount && self.open.as_ref().map_or(0, |o| o.versions.len()) > nv {
                self.sh_version();
            }
        } else if cmd {
            // (Other GPU work: a version may no longer hold what it was.)
            for l in self.live.iter_mut() {
                l.unsure = true;
            }
        }
        match opc {
            op::RELEASE_MEM => {
                if Cp::core2_timestamp(opc, p) {
                    count(C_TS);
                }
                if let Some(o) = self.open.as_mut() {
                    o.sync = true;
                }
            }
            op::EVENT_WRITE | op::ACQUIRE_MEM => {
                if let Some(o) = self.open.as_mut() {
                    o.sync = true;
                }
            }
            op::WAIT_REG_MEM | op::WAIT_REG_MEM64 => {
                if let Some(o) = self.open.as_mut() {
                    o.sync = true;
                }
                match class {
                    Some(c) => {
                        count(C_WAIT + c.tag.index());
                        if c.tag != WaitTag::W1 && super::cplan::wanted() {
                            // (The compute queues' plans: the versions planned before the label write
                            // that meets this wait. Every later piece carries them, until a later copy
                            // overlaps them; a wait with none adds nothing, counted.)
                            if let Some(vs) = super::cplan::versions_before_label(c.addr, c.func, c.reference, c.mask, c.wide) {
                                for v in vs {
                                    if add_foreign(&mut self.foreign, &v) {
                                        FOREIGN_MIN_P0.fetch_min(v.p0, Ordering::Relaxed);
                                        self.fdirty = true;
                                    }
                                }
                                if self.foreign.len() > FOREIGN_MAX {
                                    self.foreign.sort_by_key(|x| x.id);
                                    let n = self.foreign.len() - FOREIGN_MAX;
                                    self.foreign.drain(..n);
                                }
                            }
                        }
                        if let Some(o) = self.open.as_mut() {
                            o.waits.push(PieceWait { at, addr: c.addr, tag: c.tag, wide: c.wide, func: c.func, mask: c.mask, reference: c.reference });
                        }
                        match c.tag {
                            WaitTag::W3 => self.mark_block(BK_W3),
                            WaitTag::W4 => self.mark_block(BK_W4),
                            WaitTag::W5 => self.mark_block(if c.unreadable { BK_REG } else { BK_W5 }),
                            _ => {}
                        }
                        if c.tag == WaitTag::W2 {
                            if c.cpu {
                                // A wait the CPU released and the label meets now: the CPU's writes
                                // before it are visible; a new epoch begins (8.3).
                                super::super::precache::end_scope(1);
                                count(C_EPOCH_W2);
                                self.want = super::super::precache::epoch();
                            } else if let Some(v) = c.view {
                                // A GPU queue wrote the label and it is met: later pieces need the
                                // view that queue had then (draft 1i, support 3).
                                self.want = self.want.max(v as u64);
                            }
                        }
                    }
                    // (A wait on a register: nothing a label can lift.)
                    None => {
                        self.mark_block(BK_REG);
                    }
                }
            }
            _ => {}
        }
        self.sh_packet(sk);
        Step::Go
    }

    fn after(&mut self, pkt: &WalkPkt, w: &mut WalkState, reads: Vec<(u64, u32)>) {
        for (a, v, n) in w.labels.drain(..) {
            self.own.insert(a, (v, n));
        }
        let piece_size = self.piece_size;
        // (Lane CPX2, levels 4 and 5: a cap of piece_size/4 for the command pieces in the window behind a liftable hold.)
        let win_on = matches!(self.lvl, 4 | 5);
        let cap_l = if win_on && self.win > 0 { piece_size >> 2 } else { piece_size };
        // (Level 5: the first two command pieces behind a hard block, at piece_size/8 and piece_size/4.)
        let cap_h = match (self.lvl, self.hwin) {
            (5, 2) => piece_size >> 3,
            (5, 1) => piece_size >> 2,
            _ => piece_size,
        };
        let cap = if win_on {
            cap_l.min(cap_h)
        } else {
            match (self.cpx, self.after_hold) {
                (true, 2) => piece_size >> 3,
                (true, 1) => piece_size >> 2,
                _ => piece_size,
            }
        }
        .max(1);
        let mut cut = false;
        if self.wcount && !reads.is_empty() {
            super::committer::sw_plan(Cp::core2_walk_read_kind(pkt.opcode), reads.len());
        }
        let wrun = self.wrun;
        if let Some(o) = self.open.as_mut() {
            if wrun >= 1 {
                // (Lane SCK2: every pair in order; a run grows only by the exact next-word address.)
                for &(a, v) in &reads {
                    if o.wruns.last().is_some_and(|r| r.0 + 4 * r.2 as u64 == a) {
                        if let Some(r) = o.wruns.last_mut() {
                            r.2 += 1;
                        }
                    } else {
                        o.wruns.push((a, o.wvals.len() as u32, 1));
                    }
                    o.wvals.push(v);
                }
            }
            if wrun != 1 {
                o.reads.extend(reads.into_iter().map(|(addr, value)| WalkRead { addr, value }));
            }
            if cp::is_command(pkt.opcode) {
                o.cmds += 1;
            }
            cut = o.cmds >= cap;
        }
        if cut {
            if win_on {
                if cap < piece_size {
                    if cap_l <= cap_h {
                        CAP_L.fetch_add(1, Ordering::Relaxed);
                    } else {
                        CAP_H.fetch_add(1, Ordering::Relaxed);
                    }
                }
            } else if self.cpx && self.after_hold > 0 && cap < piece_size {
                CPX_CUT[(2 - self.after_hold) as usize].fetch_add(1, Ordering::Relaxed);
            }
            self.close_open(pkt.next);
        }
        if self.cut_after {
            // (Lane PASS: a blocking packet is a piece of its own.)
            self.cut_after = false;
            self.close_open(pkt.next);
        }
        if self.pcount {
            // (K1: the shadow's size cut, at 32 and at 64 commands.)
            for i in 0..2 {
                if self.sh[i].open {
                    if cp::is_command(pkt.opcode) {
                        self.sh[i].cmds += 1;
                    }
                    if self.sh[i].cmds >= SH_LIMIT[i] {
                        self.sh_close(i);
                    }
                }
            }
        }
    }
}
