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
