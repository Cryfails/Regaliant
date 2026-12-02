//! Copy kernel versions (draft section 5): the planner evaluates each direct dispatch of the
//! copy kernel in stream order (`planner::eval_copy`), reading through its own earlier versions.
//! In this slice the committer does not take them: its executor evaluates the same dispatch
//! itself and publishes to the global table, which serves its stage reads; the planner's version
//! is compared with that entry (agree, differ). The counters and the `core2 copy:` line.

use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) const K_EVAL: usize = 0;
pub(crate) const K_MADE: usize = 1;
pub(crate) const K_REF_SHAPE: usize = 2;
pub(crate) const K_REF_BUSY: usize = 3;
pub(crate) const K_REF_THROUGH_REF: usize = 4;
pub(crate) const K_REF_THROUGH_UNSURE: usize = 5;
pub(crate) const K_THROUGH: usize = 6;
pub(crate) const K_AGREE: usize = 7;
pub(crate) const K_DIFFER: usize = 8;
pub(crate) const K_NO_EXEC: usize = 9;
pub(crate) const K_EXEC_ONLY: usize = 10;
pub(crate) const K_NS: usize = 11;
pub(crate) const K_NOT_CHECKED: usize = 12;
/// Versions that left the live list (its cap, `planner::LIVE_MAX`).
pub(crate) const K_EVICTED: usize = 13;
/// Stage reads served by a planner version: of the piece's own, of its start list.
pub(crate) const K_SERVED_IN: usize = 14;
pub(crate) const K_SERVED_START: usize = 15;
/// Reads that overlapped a version in the view and were not served: the staleness guard refused
/// it, the view was not asked (inactive), `tune read_lean` skipped the overlay.
pub(crate) const K_MISS_GUARD: usize = 16;
pub(crate) const K_MISS_INACTIVE: usize = 17;
pub(crate) const K_MISS_SKIP: usize = 18;
/// Stage syncs in a recorder that wanted a version that had left the live list.
pub(crate) const K_WANT_LEFT: usize = 19;
/// Stage syncs that had words served and still gave back (a read wait on the rest).
pub(crate) const K_GAVE_BACK: usize = 20;
/// Versions confirmed at their piece's commit and dated with their batch, versions published to
/// the global table.
pub(crate) const K_CONF: usize = 21;
pub(crate) const K_PUBLISHED: usize = 22;
/// Versions refused at commit, by reason (`VR_*`, `K_VR` + reason).
pub(crate) const K_VR: usize = 23;
pub(crate) const VR_INPUTS: usize = 0;
pub(crate) const VR_INPUTS_PIECE: usize = 1;
pub(crate) const VR_THROUGH_REF: usize = 2;
pub(crate) const VR_THROUGH_ENDED: usize = 3;
pub(crate) const VR_DIFFER: usize = 4;
pub(crate) const VR_NO_EXEC: usize = 5;
pub(crate) const VR_NO_DATE: usize = 6;
pub(crate) const VR_UNPLANNED: usize = 7;
pub(crate) const VR_NAMES: [&str; 8] = ["inputs written after the plan", "inputs written earlier in the piece", "read through a version not confirmed", "read through a version a write ended", "the executor's entry differs", "no executor entry", "batch not found", "planned with core2_serve 0"];
/// Served reads checked at commit (one per version a piece was served from).
pub(crate) const K_READS_CHECKED: usize = 31;
/// Versions confirmed that the committer's own executor made (its piece ran on it).
pub(crate) const K_CONF_RUN: usize = 32;
/// Stage syncs in a recorder left with reads (after the served words) that had no version in view
/// and none that left the live list over them (none made).
pub(crate) const K_NONE_MADE: usize = 33;
/// Stage reads served by a compute queue's version (S3b-4: the fourth source), and stage syncs with
/// words served from one that still gave back.
pub(crate) const K_SERVED_FOREIGN: usize = 34;
pub(crate) const K_GAVE_BACK_FOREIGN: usize = 35;
/// Live versions the planner aged out (`tune core2_vage`), and stage syncs that wanted a destination
/// aged out, whenever it left (Y.3).
pub(crate) const K_AGED: usize = 36;
pub(crate) const K_WANT_AGED: usize = 37;
/// Live versions the planner ended (`tune core2_vend`), versions whose memory it read, those kept
/// because memory differs, passes that stopped at a copy not done, entries seen refused at commit, and
/// the ns the walk took.
pub(crate) const K_VEND_ENDED: usize = 38;
pub(crate) const K_VEND_TESTED: usize = 39;
pub(crate) const K_VEND_DIFFERS: usize = 40;
pub(crate) const K_VEND_NOTDONE: usize = 41;
pub(crate) const K_VEND_REFUSED: usize = 42;
pub(crate) const K_VEND_NS: usize = 43;
/// `VersionTable::absorb` (always counting): dated entries taken, those that matched no pending
/// version, and pending entries walked.
pub(crate) const K_ABS_DATED: usize = 44;
pub(crate) const K_ABS_MISS: usize = 45;
pub(crate) const K_ABS_WALK: usize = 46;
/// `core2_vend` 4: versions ended because memory differs only in words the guard refuses, those kept
/// because a differing word equals an old or earlier word.
pub(crate) const K_VEND_DEAD: usize = 47;
pub(crate) const K_VEND_HOLDOLD: usize = 48;
/// `core2_rdw` 1: versions the planner ended while an unfinished batch still writes their destination
/// (by reason: held, dead, refused; three cells), read-wait give-backs whose reads overlap an ended
/// destination, and of those the ones whose latest unfinished writer is later than the ended version's
/// batch, and the others.
pub(crate) const K_RDW_ENDED_UNF: usize = 49;
pub(crate) const K_RDW_WAIT_ENDED: usize = 52;
pub(crate) const K_RDW_WAIT_LATER: usize = 53;
pub(crate) const K_RDW_WAIT_SAME_OR_EARLIER: usize = 54;
/// `core2_rdw` 2: held or dead versions kept live because an unfinished batch still writes their destination.
pub(crate) const K_RDW_KEPT: usize = 55;
/// `core2_rdw` 3: read-wait give-backs by cause (eight cells, `Exec::rdw_cause`), piece starts on a
/// recorder, those with batches parked, the batches parked, the ranges in the parked union and in the
/// exact list, starts whose list is not exact, parked reads let through (level 4), parked sets emptied.
pub(crate) const K_RDW_CAUSE: usize = 56;
pub(crate) const K_RDW_START: usize = 64;
pub(crate) const K_RDW_START_PARKED: usize = 65;
pub(crate) const K_RDW_PARKED_B: usize = 66;
pub(crate) const K_RDW_UNION_R: usize = 67;
pub(crate) const K_RDW_EXACT_R: usize = 68;
pub(crate) const K_RDW_UNTRACKED: usize = 69;
pub(crate) const K_RDW_LET: usize = 70;
pub(crate) const K_RDW_CLEAR: usize = 71;
const N: usize = 72;

/// `DS_CORE2_COVER=1`, read once: the cover counter (it needs `DS_FLIP_WRITES=1`, whose noted
/// writes it reads).
pub fn cover_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_CORE2_COVER").ok().as_deref() == Some("1"))
}

static CNT: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

pub(crate) fn count(i: usize) {
    CNT[i].fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn add(i: usize, v: u64) {
    CNT[i].fetch_add(v, Ordering::Relaxed);
}

pub(crate) fn reset() {
    for x in CNT.iter() {
        x.store(0, Ordering::Relaxed);
    }
    for c in COVER.iter() {
        for x in c.iter() {
            x.store(0, Ordering::Relaxed);
        }
    }
    COVER_FLIPS.store(0, Ordering::Relaxed);
}

fn c(i: usize) -> u64 {
    CNT[i].load(Ordering::Relaxed)
}

/// Versions that left the live list, by destination: base -> (end, the flip it left at). Bounded.
static GRAVE: parking_lot::RwLock<(std::collections::BTreeMap<u64, (u64, u64)>, std::collections::VecDeque<u64>)> = parking_lot::RwLock::new((std::collections::BTreeMap::new(), std::collections::VecDeque::new()));
static GRAVE_N: AtomicU64 = AtomicU64::new(0);

/// A version over [a, a + n) left the live list.
pub(super) fn note_evicted(a: u64, n: u64) {
    let flip = super::super::FRAMES.load(Ordering::Relaxed);
    let mut g = GRAVE.write();
    g.0.insert(a, (a + n, flip));
    g.1.push_back(a);
    if g.1.len() > 4096 {
        if let Some(k) = g.1.pop_front() {
            g.0.remove(&k);
        }
    }
    GRAVE_N.store(g.0.len() as u64, Ordering::Relaxed);
}

/// Versions the planner ended (`tune core2_rdw` 1 and up), by destination: base -> (end, the ended
/// version's batch sequence, reason 0 held / 1 dead / 2 refused, the flip it ended at). Bounded.
static ENDED: parking_lot::RwLock<(std::collections::BTreeMap<u64, (u64, u64, u8, u64)>, std::collections::VecDeque<u64>)> = parking_lot::RwLock::new((std::collections::BTreeMap::new(), std::collections::VecDeque::new()));
static ENDED_N: AtomicU64 = AtomicU64::new(0);

/// The planner ended a version over [a, a + n) (its batch sequence `seq`; `reason` as `ENDED`).
pub(super) fn note_ended(a: u64, n: u64, seq: u64, reason: u8) {
    let flip = super::super::FRAMES.load(Ordering::Relaxed);
    let mut g = ENDED.write();
    g.0.insert(a, (a + n, seq, reason, flip));
    g.1.push_back(a);
    if g.1.len() > 4096 {
        if let Some(k) = g.1.pop_front() {
            g.0.remove(&k);
        }
    }
    ENDED_N.store(g.0.len() as u64, Ordering::Relaxed);
}

/// A recorder gives back with a read wait over `reads`: counted once if the reads overlap an ended
/// destination, split by whether the latest unfinished writer over them is later than that version's batch.
pub(crate) fn note_wait_ended(reads: &[(u64, u64)]) {
    if ENDED_N.load(Ordering::Relaxed) == 0 {
        return;
    }
    let seq = {
        let g = ENDED.read();
        reads.iter().find_map(|&(a, n)| g.0.range(..a + n).rev().take(4).find(|&(&b, &(e, _, _, _))| b < a + n && a < e).map(|(_, &(_, s, _, _))| s))
    };
    let Some(seq) = seq else { return };
    count(K_RDW_WAIT_ENDED);
    if super::super::exec::inflight_latest(reads).is_some_and(|l| l > seq) {
        count(K_RDW_WAIT_LATER);
    } else {
        count(K_RDW_WAIT_SAME_OR_EARLIER);
    }
}

/// The `core2_rdw` text for the `core2` line: empty while the tune is 0 and no counter moved.
pub fn rdw_report(flips: f64) -> String {
    let t = super::super::tune::core2_rdw();
    if t == 0 && (K_RDW_ENDED_UNF..=K_RDW_KEPT).all(|i| c(i) == 0) {
        return String::new();
    }
    let f = |i: usize| c(i) as f64 / flips;
    let x = f(K_RDW_ENDED_UNF) + f(K_RDW_ENDED_UNF + 1) + f(K_RDW_ENDED_UNF + 2);
    let mut head = format!(
        "core2 rdw: ended with an unfinished write over it a flip {:.2} (held {:.2}, dead {:.2}, refused {:.2}); read-wait give-backs over an ended destination {:.2} (latest writer later than its batch {:.2}, at or before {:.2}); kept live {:.2}; tune core2_rdw {}",
        x,
        f(K_RDW_ENDED_UNF),
        f(K_RDW_ENDED_UNF + 1),
        f(K_RDW_ENDED_UNF + 2),
        f(K_RDW_WAIT_ENDED),
        f(K_RDW_WAIT_LATER),
        f(K_RDW_WAIT_SAME_OR_EARLIER),
        f(K_RDW_KEPT),
        t
    );
    if t >= 3 {
        let sp = c(K_RDW_START_PARKED).max(1) as f64;
        let ex = c(K_RDW_START_PARKED).saturating_sub(c(K_RDW_UNTRACKED)).max(1) as f64;
        head.push_str(&format!(
            "; read-wait give-backs by cause a flip: open batch {:.2}, closed batch {:.2}, earlier piece not pushed {:.2}, own pushed not done {:.2}, another not done {:.2}, earlier piece pushed (stale) {:.2}, parked not tracked {:.2}, no writer {:.2}; piece starts on recorders a flip {:.1}, with batches parked {:.1} (mean batches {:.2}, mean ranges: all parked {:.1}, not pushed only {:.1}), not tracked {:.2}; parked sets emptied a flip {:.1}; parked reads let through (level 4) a flip {:.2}",
            f(K_RDW_CAUSE),
            f(K_RDW_CAUSE + 1),
            f(K_RDW_CAUSE + 2),
            f(K_RDW_CAUSE + 3),
            f(K_RDW_CAUSE + 4),
            f(K_RDW_CAUSE + 5),
            f(K_RDW_CAUSE + 6),
            f(K_RDW_CAUSE + 7),
            f(K_RDW_START),
            f(K_RDW_START_PARKED),
            c(K_RDW_PARKED_B) as f64 / sp,
            c(K_RDW_UNION_R) as f64 / sp,
            c(K_RDW_EXACT_R) as f64 / ex,
            f(K_RDW_UNTRACKED),
            f(K_RDW_CLEAR),
            f(K_RDW_LET)
        ));
    }
    head
}

/// A newer copy (a version or a refusal) now covers [a, a + n): what left the live list over it is
/// not wanted any more.
pub(super) fn forget_evicted(a: u64, n: u64) {
    if GRAVE_N.load(Ordering::Relaxed) != 0 {
        let mut g = GRAVE.write();
        let gone: Vec<u64> = g.0.range(..a + n).rev().take(8).filter(|&(&b, &(e, _))| b < a + n && a < e).map(|(&b, _)| b).collect();
        for b in gone {
            g.0.remove(&b);
        }
        GRAVE_N.store(g.0.len() as u64, Ordering::Relaxed);
    }
    if AGED_N.load(Ordering::Relaxed) != 0 {
        let mut g = AGED.write();
        let gone: Vec<u64> = g.0.range(..a + n).rev().take(8).filter(|&(&b, &e)| b < a + n && a < e).map(|(&b, _)| b).collect();
        for b in gone {
            g.0.remove(&b);
        }
        AGED_N.store(g.0.len() as u64, Ordering::Relaxed);
    }
}

/// Versions the planner aged out (`tune core2_vage`), by destination: base -> end. Bounded; no time
/// limit (Y.3). A newer copy over a range takes what lay over it out (`forget_evicted`).
static AGED: parking_lot::RwLock<(std::collections::BTreeMap<u64, u64>, std::collections::VecDeque<u64>)> = parking_lot::RwLock::new((std::collections::BTreeMap::new(), std::collections::VecDeque::new()));
static AGED_N: AtomicU64 = AtomicU64::new(0);

/// A version over [a, a + n) was aged out of the live list.
pub(super) fn note_aged(a: u64, n: u64) {
    let mut g = AGED.write();
    g.0.insert(a, a + n);
    g.1.push_back(a);
    if g.1.len() > 4096 {
        if let Some(k) = g.1.pop_front() {
            g.0.remove(&k);
        }
    }
    AGED_N.store(g.0.len() as u64, Ordering::Relaxed);
}

/// "live versions aged out a flip X; reads that wanted an aged-out version a flip X" (the `core2` line).
pub fn aged_report(flips: f64) -> String {
    format!("live versions aged out a flip {:.2} (tune core2_vage {}); reads that wanted an aged-out version a flip {:.2}", c(K_AGED) as f64 / flips, super::super::tune::core2_vage(), c(K_WANT_AGED) as f64 / flips)
}

/// The `absorb` counters for the committer "other" part line: empty while all are 0.
pub fn absorb_report(flips: f64) -> String {
    if (K_ABS_DATED..=K_ABS_WALK).all(|i| c(i) == 0) {
        return String::new();
    }
    format!("absorb a flip: dated {:.1}, misses {:.1}, pending walked {:.0}", c(K_ABS_DATED) as f64 / flips, c(K_ABS_MISS) as f64 / flips, c(K_ABS_WALK) as f64 / flips)
}

/// The `core2_vend` text for the `core2` line: empty while the tune is 0 and no counter moved.
pub fn vend_report(flips: f64) -> String {
    let t = super::super::tune::core2_vend();
    if t == 0 && (K_VEND_ENDED..=K_VEND_NS).all(|i| c(i) == 0) && c(K_VEND_DEAD) == 0 && c(K_VEND_HOLDOLD) == 0 {
        return String::new();
    }
    let f = |i: usize| c(i) as f64 / flips;
    let extra = if t == 4 || c(K_VEND_DEAD) != 0 || c(K_VEND_HOLDOLD) != 0 {
        format!("; ended dead {:.2}, kept because a word equals an old word {:.2}, ended refused {:.2}", f(K_VEND_DEAD), f(K_VEND_HOLDOLD), f(K_VEND_REFUSED))
    } else {
        String::new()
    };
    format!(
        "live versions ended a flip {:.2}, tested {:.2}, kept because memory differs {:.2}, kept because the copy is not done {:.2} (refused at commit {:.2}); vend ms a flip {:.3}{}; tune core2_vend {}",
        f(K_VEND_ENDED),
        f(K_VEND_TESTED),
        f(K_VEND_DIFFERS),
        f(K_VEND_NOTDONE),
        f(K_VEND_REFUSED),
        c(K_VEND_NS) as f64 / 1e6 / flips,
        extra,
        t
    )
}

/// A stage sync in a recorder (`reads`: what is left after the served words) wants a version that
/// left the live list within the last two flips: counted once per sync.
pub(crate) fn note_wanted(reads: &[(u64, u64)]) {
    if reads.is_empty() {
        return;
    }
    let hit = GRAVE_N.load(Ordering::Relaxed) != 0 && {
        let now = super::super::FRAMES.load(Ordering::Relaxed);
        let g = GRAVE.read();
        reads.iter().any(|&(a, n)| g.0.range(..a + n).rev().take(4).any(|(&b, &(e, f))| b < a + n && a < e && now.saturating_sub(f) <= 2))
    };
    // (A read left after the served words: a version that left the live list over it, else none was
    // made for it.)
    count(if hit { K_WANT_LEFT } else { K_NONE_MADE });
    // (Y.3, counting: a destination the planner aged out, whenever it left and while no newer copy covers it.)
    if AGED_N.load(Ordering::Relaxed) != 0 {
        let g = AGED.read();
        if reads.iter().any(|&(a, n)| g.0.range(..a + n).rev().take(4).any(|(&b, &e)| b < a + n && a < e)) {
            count(K_WANT_AGED);
        }
    }
}

/// The destinations of every version the planner made (merged): a CardData hit over one of them
/// was written by a copy.
static DSTS: parking_lot::Mutex<super::super::ranges::Ranges> = parking_lot::Mutex::new(super::super::ranges::Ranges::new());

pub(super) fn note_dst(a: u64, n: u64) {
    DSTS.lock().insert(a, n);
}

/// Whether [a, a + n) lies in a copy's destination (a planner version's).
pub(crate) fn is_copy_dst(a: u64, n: u64) -> bool {
    DSTS.lock().overlaps(a, n)
}

/// The `core2 copy:` line (empty while nothing was evaluated).
pub fn report(flips: f64) -> String {
    if CNT.iter().all(|x| x.load(Ordering::Relaxed) == 0) {
        return String::new();
    }
    let per = |i: usize| c(i) as f64 / flips;
    let served = c(K_SERVED_IN) + c(K_SERVED_START) + c(K_SERVED_FOREIGN);
    let refused: u64 = (0..VR_NAMES.len()).map(|k| c(K_VR + k)).sum();
    let by: Vec<String> = (0..VR_NAMES.len()).map(|k| format!("{} {:.2}", VR_NAMES[k], per(K_VR + k))).collect();
    format!(
        "    core2 copy: a flip: copies evaluated by the planner {:.1}, versions made {:.1} (read through another version {:.1}), refused: shape {:.1}, inputs still written {:.1}, read through a refused version {:.1}, read through after other GPU work {:.1}; against the committer's own entries: agree {:.1}, differ {}, none made by the executor {:.1}, made by the executor only {:.1}, not checked (a recorder ran part) {:.1}; stage reads served by a planner version {:.1} (in the piece {:.1}, from the start list {:.1}, foreign {:.1} (a compute queue's version, S3b-4), from the global table 0: recorders do not take it in S3b-2); served misses: guard refused {:.1}, view inactive {:.1}, skipped by read_lean {:.1}; stage syncs that wanted a version that had left the live list of {} {:.1} (versions that left it {:.1}; counted in recorders at their stage syncs, no DS_FLIP_WRITES needed); stage syncs with reads left that had no version in view and none that left the live list over them (none made) {:.1}; served syncs that still gave back {:.1} (of them with words served from a foreign version {:.1}); versions confirmed at commit and dated {:.1} (of them run by the committer {:.1}) / refused {:.2} by reason: {}; served reads checked at commit {:.1}; versions published {:.1}; planner copy evaluation {:.2} ms; tune core2_serve {}\n",
        per(K_EVAL),
        per(K_MADE),
        per(K_THROUGH),
        per(K_REF_SHAPE),
        per(K_REF_BUSY),
        per(K_REF_THROUGH_REF),
        per(K_REF_THROUGH_UNSURE),
        per(K_AGREE),
        c(K_DIFFER),
        per(K_NO_EXEC),
        per(K_EXEC_ONLY),
        per(K_NOT_CHECKED),
        served as f64 / flips,
        per(K_SERVED_IN),
        per(K_SERVED_START),
        per(K_SERVED_FOREIGN),
        per(K_MISS_GUARD),
        per(K_MISS_INACTIVE),
        per(K_MISS_SKIP),
        super::planner::LIVE_MAX,
        per(K_WANT_LEFT),
        per(K_EVICTED),
        per(K_NONE_MADE),
        per(K_GAVE_BACK),
        per(K_GAVE_BACK_FOREIGN),
        per(K_CONF),
        per(K_CONF_RUN),
        refused as f64 / flips,
        by.join(", "),
        per(K_READS_CHECKED),
        per(K_PUBLISHED),
        c(K_NS) as f64 / 1e6 / flips,
        super::super::tune::core2_serve()
    )
}

// ---------------------------------------------------------------------------------------------
// The cover counter (`DS_CORE2_COVER=1`, test only): what the planner's versions would cover.

use super::piece::Piece;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// Whether the cover counter counts now: the switch is set and the core2 committer runs.
#[inline]
pub(crate) fn cover_active() -> bool {
    cover_on() && RUNNING.load(Ordering::Relaxed)
}

/// Flips the cover counts rest on (the committer ran).
static COVER_FLIPS: AtomicU64 = AtomicU64::new(0);

/// A flip passed (`flipw::flip`).
pub(crate) fn note_flip() {
    if cover_active() {
        COVER_FLIPS.fetch_add(1, Ordering::Relaxed);
    }
}

/// The committer is running pieces (set by it).
pub(in crate::gpu) static RUNNING: AtomicBool = AtomicBool::new(false);
/// The newest submission the planner planned, and the one the committer runs.
pub(super) static PLANNED_SUB: AtomicU64 = AtomicU64::new(0);
pub(super) static COMMIT_SUB: AtomicU64 = AtomicU64::new(0);
/// Copies the planner refused, by destination: (reason 0 shape, 1 busy, 2 through a refused
/// version, 3 through after other GPU work; the flip it planned at).
static REFUSED: parking_lot::Mutex<Option<HashMap<u64, (u8, u64)>>> = parking_lot::Mutex::new(None);

thread_local! {
    /// The piece the committer runs, and which of its versions were matched to a write.
    static CUR: RefCell<Option<(Arc<Piece>, Vec<bool>)>> = const { RefCell::new(None) };
}

/// The committer runs piece `p` (None: no piece).
pub(super) fn set_current(p: Option<&Arc<Piece>>) {
    if !cover_on() {
        return;
    }
    CUR.with(|c| *c.borrow_mut() = p.map(|p| (p.clone(), vec![false; p.versions.list.len()])));
}

/// The planner refused a copy into `dst` (reason as `REFUSED`).
pub(super) fn note_refused(dst: u64, reason: u8, flip: u64) {
    if cover_on() {
        REFUSED.lock().get_or_insert_with(HashMap::new).insert(dst, (reason, flip));
    }
}

/// A write of the copy kernel [a, a + n) noted while the committer runs a piece: the first
/// version of the piece, not matched yet, whose destination starts in it (address, bytes).
pub fn match_version(a: u64, n: u64) -> Option<(u64, u64)> {
    let r = CUR.with(|c| {
        let mut g = c.borrow_mut();
        let Some((p, used)) = g.as_mut() else { return Err(()) };
        let k = (0..used.len()).find(|&k| !used[k] && p.versions.list[k].dst.0 >= a && p.versions.list[k].dst.0 < a + n);
        Ok(k.map(|k| {
            used[k] = true;
            p.versions.list[k].dst
        }))
    });
    match r {
        Ok(v) => v,
        // (Not the committer: a compute queue's command processor, the version `core2::cplan` made of
        // the dispatch it is at.)
        Err(()) => super::cplan::match_here(a, n),
    }
}

/// Per reader kind (0 draw stage, 1 dispatch stage): reads, full, part, none, and none by reason
/// (other queue, refused x4, indirect copy, before the planner reached it, other).
static COVER: [[AtomicU64; 12]; 2] = [const { [const { AtomicU64::new(0) }; 12] }; 2];

/// A read of `n` bytes of reader kind `k` (3 draw stage, 1 dispatch stage) met copy writes;
/// `covered` of its bytes lie in versions; `last` is the latest write it met.
pub(crate) fn note_cover(k: usize, covered: u64, n: u64, last: &(u64, u64, u8, u16, u32, Option<(u64, u64)>), q: u16) {
    if !RUNNING.load(Ordering::Relaxed) {
        return;
    }
    let c = &COVER[(k == 1) as usize];
    c[0].fetch_add(1, Ordering::Relaxed);
    if covered >= n {
        c[1].fetch_add(1, Ordering::Relaxed);
        return;
    }
    if covered > 0 {
        c[2].fetch_add(1, Ordering::Relaxed);
        return;
    }
    c[3].fetch_add(1, Ordering::Relaxed);
    let flip = super::super::FRAMES.load(Ordering::Relaxed);
    let reason = if last.3 != q {
        0
    } else if last.2 & 0x80 != 0 {
        5
    } else if last.5.is_some() {
        7
    } else if let Some((r, _f)) = REFUSED.lock().as_ref().and_then(|m| m.get(&last.0).copied()).filter(|x| flip.saturating_sub(x.1) <= 2) {
        1 + r as usize
    } else if PLANNED_SUB.load(Ordering::Relaxed) < COMMIT_SUB.load(Ordering::Relaxed) {
        6
    } else {
        7
    };
    c[4 + reason].fetch_add(1, Ordering::Relaxed);
}

/// The `core2 cover:` line (empty when `DS_CORE2_COVER` is unset).
pub fn cover_report(flips: f64) -> String {
    if !cover_on() {
        return String::new();
    }
    if COVER.iter().all(|c| c.iter().all(|x| x.load(Ordering::Relaxed) == 0)) {
        return format!("    core2 cover: no counts ({})\n", if RUNNING.load(Ordering::Relaxed) { "none met a same-flip copy write; needs DS_FLIP_WRITES=1" } else { "core2 off" });
    }
    let nf = COVER_FLIPS.load(Ordering::Relaxed);
    let flips = nf.max(1) as f64;
    let mut s = format!("    core2 cover: ({nf} flips)");
    for (i, name) in ["draw stage", "dispatch stage"].iter().enumerate() {
        let v: Vec<f64> = COVER[i].iter().map(|x| x.load(Ordering::Relaxed) as f64 / flips).collect();
        s.push_str(&format!(
            " {name} a flip: reads overlapping a same-flip copy write {:.1}, full {:.1}, part {:.1}, none {:.1} (none by reason: other queue {:.1}, refused: shape {:.1}, inputs still written {:.1}, read through a refused version {:.1}, read through after other GPU work {:.1}, indirect copy {:.1}, recorded before the planner reached it {:.1}, other {:.1});",
            v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11]
        ));
    }
    s.push('\n');
    s
}
