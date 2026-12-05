//! Title recording positions and the exact port entry that accepted them.

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}};

mod book;
use book::{Book, BOOK};
#[cfg(test)]
pub(super) use book::accepted_fixture;

mod capture;
pub(crate) use capture::{Attempt, construct, construct_counted, construction_epoch, epoch, invalidate, take_attempt, wait};
pub(super) use capture::{
    accept, arm, arm_constructions, cbinit_cost, cancel_walks, checked, draw, end, enter_walk, frame, generation,
    install, leave_walk, lose, record, render, seal_dropped, stop, submit_route, word,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub(crate) enum Event {
    Draw = 0,
    Copy = 1,
    Clear = 2,
    Dispatch = 3,
    Fork = 4,
    Signal = 5,
    Wait = 6,
}

impl Event {
    fn decode(value: u64) -> Option<Self> {
        const EVENTS: [Event; 7] = [
            Event::Draw, Event::Copy, Event::Clear, Event::Dispatch,
            Event::Fork, Event::Signal, Event::Wait,
        ];
        EVENTS.get(value as usize).copied()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub(crate) enum Route {
    OrdinaryDcb = 0,
    FinalDcb = 1,
    Acb = 2,
}

impl Route {
    const ALL: [Self; 3] = [Self::OrdinaryDcb, Self::FinalDcb, Self::Acb];

    fn name(self) -> &'static str {
        match self {
            Self::OrdinaryDcb => "ordinary_dcb",
            Self::FinalDcb => "final_dcb",
            Self::Acb => "acb",
        }
    }

    fn matches_queue(self, queue: u32) -> bool {
        (queue == crate::gpu::GFX) == (self != Self::Acb)
    }

    fn decode(value: u64) -> Option<Self> {
        Self::ALL.get(value as usize).copied()
    }
}

/// Opaque capture ticket. Its numeric value carries no ordering information.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Token(u64);

/// Class 1 command-buffer identity and game arguments. The event position is a
/// byte cursor. Copy and clear arguments are source address, destination
/// address, source dwords, and destination dwords. Draw arguments are bit,
/// constants pointer, context, and section. Fork uses context, encoder, slot
/// pointer, and flags. Signal and wait use label, value, mask, and width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Recording {
    pub epoch: u64,
    pub event: Event,
    pub object: u64,
    pub generation: u64,
    pub producer: u64,
    pub frame: u32,
    // Draw activation, or the checked title caller frame for a copy.
    pub invocation: u64,
    pub cursor: u64,
    pub site: u64,
    pub caller: u32,
    pub args: [u64; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    pub queue: u32,
    pub sequence: u64,
    pub original: u32,
    pub ordinal: u32,
    pub base: u64,
    pub words: u32,
}

impl Entry {
    fn bytes(self) -> Option<Range<u64>> {
        let end = self.base.checked_add(u64::from(self.words) * 4)?;
        (self.base != 0 && self.base & 3 == 0 && self.base < end).then_some(self.base..end)
    }
}

/// Comparable only within an epoch and one accepted queue domain.
/// n is the port's queue sequence. s is the byte offset in the game buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Key {
    epoch: u64,
    route: Route,
    entry: Entry,
    position: u32,
}

impl Key {
    pub(super) fn epoch(self) -> u64 { self.epoch }
    pub(crate) fn n(self) -> u64 { self.entry.sequence }
    pub(crate) fn s(self) -> u32 { self.position }
    pub(crate) fn entry(self) -> Entry { self.entry }
    pub(crate) fn route(self) -> Route { self.route }

    pub(crate) fn earlier_than(self, other: Self) -> bool {
        self.epoch == other.epoch && self.entry.queue == other.entry.queue
            && (self.n(), self.entry.ordinal, self.s()) < (other.n(), other.entry.ordinal, other.s())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Receipt {
    token: Token,
    pub recording: Recording,
    pub key: Key,
}

impl Receipt {
    pub(crate) fn token(self) -> Token { self.token }

    pub(super) fn cull_destination(self) -> Option<super::readers::cull::Destination> {
        let [args, indices, mapping, root] = self.recording.args;
        (self.recording.event == Event::Dispatch && root != 0).then_some(
            super::readers::cull::Destination { args, indices, mapping },
        )
    }
}

pub(super) fn memory_usage() -> super::memory::Usage {
    BOOK.get().map_or_else(Default::default, Book::memory_usage)
}

pub(crate) fn note_joined(token: Token) {
    if let Some(book) = BOOK.get() { book.joined(token); }
}

pub(crate) fn recording(token: Token) -> Option<Recording> {
    BOOK.get()?.recording(token)
}

pub(crate) fn receipt(token: Token) -> Option<Receipt> {
    BOOK.get()?.receipt(token)
}

/// Visits non-draw receipts for one capture. The caller can cache candidates
/// at seal. Traversal order is storage order and carries no GPU ordering.
pub(crate) fn visit_writers(epoch: u64, mut visit: impl FnMut(Receipt)) {
    visit_recordings(epoch, false, |_, receipt| {
        if let Some(receipt) = receipt { visit(receipt); }
    });
}

/// Visits all draw recordings when `draws` is set, or copies and
/// order markers otherwise. An absent receipt leaves the position unbound.
pub(crate) fn visit_recordings(
    epoch: u64, draws: bool, mut visit: impl FnMut(Recording, Option<Receipt>),
) {
    if let Some(book) = BOOK.get() {
        book.visit(epoch, draws, |token| {
            if let Some(recording) = book.recording(token) {
                visit(recording, book.receipt(token));
            }
        });
    }
}

pub(super) fn accepted_position(epoch: u64, object: u64, generation: u64, offset: u64) -> Option<Key> {
    if book::ticket_epoch(generation) != epoch { return None; }
    let book = BOOK.get()?;
    book.position_at_offset(object, generation, offset)
}

pub(crate) fn capture_has_loss(epoch: u64) -> bool {
    BOOK.get().is_none_or(|book| book.loss.load(Acquire) >= epoch)
}

/// A retained accepted entry. Consumers must match the current execution
/// identity before using a recorded event from it.
#[derive(Clone, Copy)]
pub(in crate::gpu) struct Accepted {
    entry: Entry,
    generation: u64,
}

impl Accepted {
    pub(super) fn occurrence(self, ordinal: u32, start: u64, replay: bool) -> Option<Self> {
        (!replay && ordinal == self.entry.ordinal && start == self.entry.base).then_some(self)
    }

    pub(in crate::gpu) fn receipt(self, token: Token) -> Option<Receipt> {
        let receipt = receipt(token)?;
        (receipt.recording.generation == self.generation && receipt.key.entry() == self.entry)
            .then_some(receipt)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CopySlice {
    pub key: Key,
    pub destination: u64,
    pub source: u64,
    pub bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResolveError {
    Gap,
    Ambiguous,
    Full,
}

/// A copy and its proved byte extent. Extent and staging lifetime are
/// supplied by the reader from the title's copy arguments and lifetime proof.
#[derive(Clone, Copy)]
pub(crate) struct CopyRange {
    pub key: Key,
    pub destination: u64,
    pub source: u64,
    pub bytes: u64,
}

/// A matched signal and wait whose label lifetime has been proved by the
/// caller. The receipt arguments are label, value, mask, and access width.
#[derive(Clone, Copy)]
pub(crate) struct QueueEdge {
    signal: Key,
    wait: Key,
}

impl QueueEdge {
    pub(crate) fn from_proved_label(signal: Receipt, wait: Receipt) -> Option<Self> {
        let [label, value, _, width] = signal.recording.args;
        let [wait_label, reference, mask, wait_width] = wait.recording.args;
        (signal.recording.event == Event::Signal && wait.recording.event == Event::Wait
            && signal.key.epoch == wait.key.epoch && signal.recording.frame == wait.recording.frame
            && signal.key.entry.queue != wait.key.entry.queue
            && label != 0 && label == wait_label && width >= wait_width
            && match wait_width { 4 => mask == u64::from(u32::MAX) && value <= mask, 8 => mask == u64::MAX, _ => false }
            && value == reference)
            .then_some(Self { signal: signal.key, wait: wait.key })
    }

    fn orders(self, left: Key, right: Key) -> bool {
        left.earlier_than(self.signal) && self.wait.earlier_than(right)
    }
}

/// Resolve each destination interval with the greatest strictly earlier
/// covering writer. An unordered overlapping writer blocks the interval.
/// The caller supplies the complete set of potentially overlapping writes.
/// Use the returned prefix of output only on success.
pub(crate) fn resolve_copies(
    draw: Key, destination: Range<u64>, copies: &[CopyRange], edges: &[QueueEdge],
    output: &mut [CopySlice],
) -> Result<usize, ResolveError> {
    let before = |left: Key, right: Key| {
        left.earlier_than(right) || edges.iter().any(|edge| edge.orders(left, right))
    };
    if destination.start >= destination.end { return Err(ResolveError::Gap); }
    let mut cursor = destination.start;
    let mut used = 0;
    while cursor < destination.end {
        let mut end = destination.end;
        let mut latest: Option<&CopyRange> = None;
        for copy in copies {
            let stop = copy.destination.checked_add(copy.bytes).ok_or(ResolveError::Gap)?;
            if copy.destination >= end || stop <= cursor || copy.bytes == 0
                || before(draw, copy.key)
            {
                continue;
            }
            if !before(copy.key, draw) {
                return Err(ResolveError::Ambiguous);
            }
            if copy.destination > cursor {
                end = copy.destination;
                continue;
            }
            end = end.min(stop);
            if let Some(prior) = latest {
                if before(copy.key, prior.key) {
                    continue;
                }
                if !before(prior.key, copy.key) {
                    continue;
                }
            }
            latest = Some(copy);
        }
        let latest = latest.ok_or(ResolveError::Gap)?;
        for copy in copies {
            if std::ptr::eq(copy, latest) || copy.bytes == 0 || copy.destination > cursor
                || copy.destination.checked_add(copy.bytes).is_none_or(|stop| stop <= cursor) || !before(copy.key, draw)
            {
                continue;
            }
            if !before(copy.key, latest.key) { return Err(ResolveError::Ambiguous); }
        }
        let slot = output.get_mut(used).ok_or(ResolveError::Full)?;
        *slot = CopySlice {
            key: latest.key,
            destination: cursor,
            source: latest.source.checked_add(cursor - latest.destination).ok_or(ResolveError::Gap)?,
            bytes: end - cursor,
        };
        used += 1;
        cursor = end;
    }
    Ok(used)
}
