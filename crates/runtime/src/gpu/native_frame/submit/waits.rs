//! Wait rules of lane S, device free: what a timed-out WAIT_REG_MEM is called, and the wait-for graph that
//! finds a cycle between waiting readers. Pure functions; the spine feeds them facts it read.

use super::{Cfg, MAX_QUEUES, name};
use std::time::Duration;

/// What the spine knows about a wait that has not met, at one moment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Facts {
    /// The wait-for graph has this reader in a cycle with at least one other reader (only checked at a report tick).
    pub cycle: bool,
    /// Some queue's newest pending native write to the address would meet the compare.
    pub pending_meets: bool,
    /// Some pending native write to the address exists (met or not).
    pub pending_any: bool,
    /// The address has an executed native write that meets the compare and was written after the wait began.
    pub history_match_after: bool,
    /// The address has any executed native write.
    pub history_any: bool,
}

/// The name of a wait that must end now, or None to go on waiting. `elapsed` is the wait's age.
///
/// Order: a cycle (found at a report tick) ends the wait at once; a pending write that would meet the compare but
/// has not completed ends it as `wait_native_label` after `gpu_stall`; after `never` the rest are named by what the
/// native write history shows.
pub fn classify(elapsed: Duration, cfg: &Cfg, f: Facts) -> Option<&'static str> {
    if f.cycle {
        return Some(name::WAIT_CYCLE);
    }
    if f.pending_meets && elapsed >= cfg.gpu_stall {
        return Some(name::WAIT_NATIVE_LABEL);
    }
    if elapsed < cfg.never {
        return None;
    }
    if f.pending_meets {
        return Some(name::WAIT_NATIVE_LABEL);
    }
    if f.history_match_after {
        return Some(name::WAIT_VALUE_PASSED);
    }
    if f.history_any || f.pending_any {
        return Some(name::WAIT_NEVER_SIGNALLED);
    }
    Some(name::WAIT_UNKNOWN_WRITER)
}

/// The wait-for graph. `edges[i]` is `Some(mask)` for a reader that waits and whose awaited word has no pending
/// native write: the mask holds the queues (other than i) that have written the word before. A reader with no
/// edges, or that is not waiting, is `None`. A waiter is stuck when every queue that could write for it is itself
/// a stuck waiter; the result is the mask of stuck waiters. Fewer than two stuck waiters is no cycle (a reader
/// waiting on its own past writes alone is `wait_unknown_writer` or `wait_never_signalled`, not a cycle).
pub fn stuck(edges: &[Option<u8>; MAX_QUEUES]) -> u8 {
    let mut set = 0u8;
    for (i, e) in edges.iter().enumerate() {
        if e.is_some_and(|m| m & !(1 << i) != 0) {
            set |= 1 << i;
        }
    }
    loop {
        let mut next = set;
        for i in 0..MAX_QUEUES {
            if set & (1 << i) == 0 {
                continue;
            }
            let writers = edges[i].unwrap_or(0) & !(1 << i);
            if writers & !set != 0 {
                next &= !(1 << i);
            }
        }
        if next == set {
            break;
        }
        set = next;
    }
    if set.count_ones() >= 2 { set } else { 0 }
}
