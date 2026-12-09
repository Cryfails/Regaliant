//! Wait rules of lane S, device free: what a WAIT_REG_MEM that has not met does, decided by who can still write the
//! word and never by the clock, and the wait-for graph that finds a cycle between waiting readers. Pure functions; the
//! spine feeds them facts it read.

use super::{MAX_QUEUES, name};

/// The name of a compare that no value of the word can ever meet, or None when some value can (func 0 always meets).
///
/// The compare is `(value & m) func (reference & m)` with m the mask narrowed to the width of the word. Over every value:
/// `<` (1) cannot meet when r == 0, `>` (6) cannot when r == m (no masked value exceeds m), `!=` (4) cannot when m == 0
/// (both sides are 0), and the reserved function 7 never meets (`compare` answers false). `<=` (2), `==` (3) and `>=` (5)
/// meet at value 0, r and m, always. Function 0 is `always` and needs no writer.
pub fn never_meets(func: u32, wide: bool, mask: u64, reference: u64) -> Option<&'static str> {
    let m = if wide { mask } else { mask & 0xFFFF_FFFF };
    let r = reference & m;
    let never = match func & 7 {
        1 => r == 0,
        4 => m == 0,
        6 => r == m,
        7 => true,
        _ => false,
    };
    never.then_some(name::WAIT_COMPARE_UNSATISFIABLE)
}

/// What a live engine's book says of one word: the newest note of a command that was refused or skipped over it (its record
/// sequence and the queue that noted it), and per queue the record sequence of the newest command since the last flip that
/// may have written anywhere (0: none).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Book {
    pub refused: Option<(u64, usize)>,
    pub unknown: [u64; MAX_QUEUES],
}

/// The part of a [`Book`] that is newer than the word's newest native write (`written`: its record sequence, 0 for none).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Newer {
    /// The queue that noted a refused write over the word after the newest native write.
    pub refused: Option<usize>,
    /// The queues that raised an unknown writer after the newest native write.
    pub unknown: u8,
}

impl Newer {
    pub fn any(&self) -> bool {
        self.refused.is_some() || self.unknown != 0
    }
}

pub fn newer(book: &Book, written: u64) -> Newer {
    let mut n = Newer { refused: book.refused.filter(|&(seq, _)| seq > written).map(|(_, q)| q), unknown: 0 };
    for (q, &seq) in book.unknown.iter().enumerate() {
        if seq > written {
            n.unknown |= 1 << q;
        }
    }
    n
}

/// What the spine knows about a wait that has not met, at one moment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Facts {
    /// The wait-for graph has this reader in a cycle with at least one other reader.
    pub cycle: bool,
    /// Some native write to the word is pending (a CP effect that does not meet the compare, or a recorded shader write):
    /// its batch will publish, then the word is read again.
    pub pending: bool,
    pub newer: Newer,
}

/// What a waiting reader does next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resolve {
    /// A writer is on its way: wait for it (the batches that write the word), then read the word again.
    WaitPending,
    /// The wait ends now by this name; the reader goes on, ordered after the writer the book names.
    Fail(&'static str),
    /// Nothing the engine knows writes the word: the writer is the CPU or a first write still to come. Poll, with no
    /// timeout, as the CP does.
    Poll,
}

/// Order: a cycle ends the wait; a pending native write is waited for; a refused write noted after the newest native
/// write ends it as `wait_writer_refused`; an unknown writer raised after it, as `wait_writer_unknown`; else poll.
pub fn resolve(f: Facts) -> Resolve {
    if f.cycle {
        return Resolve::Fail(name::WAIT_CYCLE);
    }
    if f.pending {
        return Resolve::WaitPending;
    }
    if f.newer.refused.is_some() {
        return Resolve::Fail(name::WAIT_WRITER_REFUSED);
    }
    if f.newer.unknown != 0 {
        return Resolve::Fail(name::WAIT_WRITER_UNKNOWN);
    }
    Resolve::Poll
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
