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
const N: usize = 13;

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

/// The `core2 copy:` line (empty while nothing was evaluated).
pub fn report(flips: f64) -> String {
    if CNT.iter().all(|x| x.load(Ordering::Relaxed) == 0) {
        return String::new();
    }
    let per = |i: usize| c(i) as f64 / flips;
    format!(
        "    core2 copy: a flip: copies evaluated by the planner {:.1}, versions made {:.1} (read through another version {:.1}), refused: shape {:.1}, inputs still written {:.1}, read through a refused version {:.1}, read through after other GPU work {:.1}; against the committer's own entries: agree {:.1}, differ {}, none made by the executor {:.1}, made by the executor only {:.1}, not checked (a recorder ran part) {:.1}; stage reads served by a planner version 0 (the committer's reads are served by its executor's own entries); planner copy evaluation {:.2} ms\n",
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
        c(K_NS) as f64 / 1e6 / flips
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
pub(super) static RUNNING: AtomicBool = AtomicBool::new(false);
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
