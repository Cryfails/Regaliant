//! Wait rules of lane S, device free: what a WAIT_REG_MEM that has not met does, decided by who can still write the
//! word and never by the clock, and the wait-for graph that finds a cycle between waiting readers. Pure functions; the
//! spine feeds them facts it read.

use super::{MAX_QUEUES, name};
use super::super::resource::{Batch, Timeline};

pub(super) const MISSING_BATCH: &str = "queue_dependency_missing_batch";
pub(super) const UNORDERED: &str = "queue_dependency_unordered";

/// One greatest predecessor per exact timeline. This can summarize an ordered
/// prefix but cannot be used to prove anything about an earlier batch in it.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Predecessors {
    game: [u64; MAX_QUEUES],
    side: [u64; MAX_QUEUES],
    bind: u64,
}

impl Predecessors {
    pub(super) fn note(&mut self, batch: Batch) {
        let value = match batch.timeline {
            Timeline::Queue(slot) => &mut self.game[slot],
            Timeline::GraphicsSide(slot) => &mut self.side[slot],
            Timeline::SparseBind => &mut self.bind,
        };
        *value = (*value).max(batch.value);
    }

    pub(super) fn covers(&self, batch: Batch) -> bool {
        batch.value != 0 && match batch.timeline {
            Timeline::Queue(slot) => self.game.get(slot).is_some_and(|&v| v >= batch.value),
            Timeline::GraphicsSide(slot) => self.side.get(slot).is_some_and(|&v| v >= batch.value),
            Timeline::SparseBind => self.bind >= batch.value,
        }
    }

    pub(super) fn batches(self) -> impl Iterator<Item = Batch> {
        self.game.into_iter().enumerate().map(|(slot, value)| Batch { timeline: Timeline::Queue(slot), value })
            .chain(self.side.into_iter().enumerate().map(|(slot, value)| Batch { timeline: Timeline::GraphicsSide(slot), value }))
            .chain(std::iter::once(Batch { timeline: Timeline::SparseBind, value: self.bind }))
            .filter(|batch| batch.value != 0)
    }

    pub(super) fn game_waits(&mut self, waits: &super::WaitValues) {
        for (old, &new) in self.game.iter_mut().zip(waits) {
            *old = (*old).max(new);
        }
    }

    pub(super) fn game_batch(&mut self, slot: usize, batch: &super::Batch) {
        self.game_waits(&batch.waits);
        if let Some(value) = batch.side_wait {
            self.note(Batch { timeline: Timeline::GraphicsSide(slot), value });
        }
        if let Some(value) = batch.bind_wait {
            self.note(Batch { timeline: Timeline::SparseBind, value });
        }
    }

    pub(super) fn side_batch(&mut self, slot: usize, side: &super::Side) {
        self.game_waits(&side.waits);
        self.note(Batch { timeline: Timeline::Queue(slot), value: side.after });
        if let Some(value) = side.bind_wait {
            self.note(Batch { timeline: Timeline::SparseBind, value });
        }
    }

    pub(super) fn bind_batch(&mut self, bind: &super::binds::BindBatch) {
        self.game_waits(&bind.waits);
        for (old, &new) in self.side.iter_mut().zip(&bind.side_waits) {
            *old = (*old).max(new);
        }
    }
}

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

/// Wait for a pending native write before deciding from the refusal book or the wait graph.
pub fn resolve(f: Facts) -> Resolve {
    if f.pending {
        return Resolve::WaitPending;
    }
    if f.cycle {
        return Resolve::Fail(name::WAIT_CYCLE);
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
/// edges, or that is not waiting, is `None`. Remove every waiter with an available producer, then identify only
/// waiters that can reach themselves through another queue. A dependent of a cycle can resume when the cycle breaks.
pub fn cycle_members(edges: &[Option<u8>; MAX_QUEUES]) -> u8 {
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
    if set.count_ones() < 2 {
        return 0;
    }
    let mut reach: [u8; MAX_QUEUES] = std::array::from_fn(|i| {
        if set & (1 << i) != 0 { edges[i].unwrap_or(0) & set & !(1 << i) } else { 0 }
    });
    for via in 0..MAX_QUEUES {
        let next = reach[via];
        for path in &mut reach {
            if *path & (1 << via) != 0 {
                *path |= next;
            }
        }
    }
    reach.iter().enumerate().fold(0, |mask, (i, path)| mask | (path & (1 << i)))
}
