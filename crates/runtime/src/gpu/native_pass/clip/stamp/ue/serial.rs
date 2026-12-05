//! The game-order receipt of a graphics submit: the title's own words, in the title's own order.
//!
//! The submit handlers (`agcdriver.rs`) pass the words of the call they were given (`GameCall`: the packet of
//! `sceAgcDriverSubmitDcb`, or the address and size arrays of `sceAgcDriverSubmitMultiDcbs`). `stamp::prepare` reads
//! them again with checked reads, once (`build`): their entries with a base and a size must equal the buffers the
//! submit took, a nonzero flags byte is refused, and at most `ENTRIES_MAX` entries are read. Each entry gets a
//! `GameId` from the game's own order and nothing the host decides:
//!
//! * In one call, entry `k` follows the entry before it in the array (the handler takes them in array order, and the
//!   queue runs one submission's entries in that order).
//! * Across calls, a call follows the last entry of the previous call of the same producer on the same thread. A
//!   call returns only after it was enqueued, on the console and here alike, so one producer's calls are in the
//!   order the title made them. The chain (`CHAIN`) is per thread, keyed by the producer (`span::producer`: the
//!   fiber's lifetime, or the thread's), cleared by a fiber switch (`switch`, from `fiber.rs`) and by any call that
//!   could not be read, and it carries a nonce (the thread's lifetime serial and a generation that a switch bumps),
//!   so no two calls ever share an id.
//!
//! The order proof is the graphics queue's tail: for every armed graphics submission, `stamp::apply` records the
//! entry the queue ran last (`note`, under the queue lock, before any refusal), whether or not the submission was
//! folded. `order` compares the game's predecessor of a call with that tail: it must name the same entry, in the
//! next sequence (a sequence gap is an entry the engine enqueued without an apply, replay's), and a producer's first
//! call is a `Start` only while the tail was never written this epoch. The host's own apply order is never an edge.
//! Everything unproven refuses by name (`ue_serial_unread`, `_words_differ`, `_no_edge`, `_crossed`, `_flags`,
//! `SequenceGap`).
//!
//! Cost: with the stamp off none of this runs (`prepare` and `apply` return before it; the fiber hooks reach
//! `switch` only with the lifetimes active). Armed: one bounded checked read of the call's words and a few
//! thread-local words per call, a handful of relaxed words per apply, in the queue lock the apply already holds.

use super::*;
use crate::gpu::native_pass::span;
use crate::mem::{MAP_GEN, copy_checked_walk};

/// The words of one graphics submit call, as the title passed them. `Copy`, no read: the handler only keeps the two
/// or three words it was given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GameCall {
    /// No game words (a fixture, a replay, a caller that has none).
    None,
    /// `sceAgcDriverSubmitDcb`: `packet` points at {u64 addr, u32 dwords, u8 flags}.
    Packet { packet: u64 },
    /// `sceAgcDriverSubmitMultiDcbs`: `count` addresses at `addrs` and `count` dword counts at `sizes`.
    Array { addrs: u64, sizes: u64, count: u32 },
}

/// One entry of one call, by the game's own words: the thread and its chain generation (the nonce), the call's
/// number within the thread, and the entry's position in the title's array.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::gpu) struct GameId {
    thread: u64,
    generation: u64,
    call: u64,
    index: u32,
}

#[cfg(test)]
impl GameId {
    pub(in crate::gpu) fn test(call: u64, index: u32) -> Self { Self { thread: 1, generation: 0, call, index } }
}

/// Why a call has no receipt. Each is a UE cause with its own counter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Unproved {
    /// No game words, unreadable words, more entries than the record holds, or no producer.
    Unread,
    /// The words read again are not the buffers the submit took.
    WordsDiffer,
    /// The flags byte of the packet is not zero (its meaning is not traced).
    Flags,
}

impl Unproved {
    pub(in crate::gpu) fn cause(self) -> Cause {
        match self {
            Unproved::Unread => Cause::SerialUnread,
            Unproved::WordsDiffer => Cause::SerialWordsDiffer,
            Unproved::Flags => Cause::SerialFlags,
        }
    }
}

/// The receipt of one call: its entries (accepted, in array order) with the title's array index of each, and the
/// call's predecessor, the last entry of the producer's previous call (`None`: this producer has no earlier call
/// in the chain).
#[derive(Clone, Copy)]
pub(in crate::gpu) struct Receipt {
    thread: u64,
    generation: u64,
    call: u64,
    pred: Option<GameId>,
    count: u8,
    index: [u8; ENTRIES_MAX],
}

pub(in crate::gpu) type Built = Result<Receipt, Unproved>;

/// What SW and UE ask of one entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Step {
    pub id: GameId,
    /// The game's predecessor of the entry: the entry before it in the array, or the call's for the first.
    pub pred: Option<GameId>,
    /// The call's predecessor (the first entry's), whichever entry this is.
    pub call_pred: Option<GameId>,
}

impl Receipt {
    pub(in crate::gpu) fn count(&self) -> usize { self.count as usize }

    fn id(&self, ordinal: usize) -> GameId {
        GameId { thread: self.thread, generation: self.generation, call: self.call, index: u32::from(self.index[ordinal]) }
    }

    pub(in crate::gpu) fn step(&self, ordinal: usize) -> Result<Step, Unproved> {
        probe();
        if ordinal >= self.count() { return Err(Unproved::WordsDiffer); }
        Ok(Step {
            id: self.id(ordinal),
            pred: match ordinal.checked_sub(1) { Some(before) => Some(self.id(before)), None => self.pred },
            call_pred: self.pred,
        })
    }

    /// The last entry of the call, with its accepted ordinal.
    pub(in crate::gpu) fn last(&self) -> Option<(u32, GameId)> {
        let last = self.count().checked_sub(1)?;
        Some((last as u32, self.id(last)))
    }
}

// ---------------------------------------------------------------------------
// The chain of one thread

#[derive(Clone, Copy)]
struct Chain {
    epoch: u64,
    producer: u64,
    /// The thread's lifetime serial (0: not taken yet).
    thread: u64,
    /// Bumped by each fiber switch on this thread.
    generation: u64,
    /// The thread's calls so far, never reset: with the thread and the generation it makes every id unique.
    call: u64,
    last: Option<GameId>,
}

impl Chain {
    const NEW: Chain = Chain { epoch: 0, producer: 0, thread: 0, generation: 0, call: 0, last: None };
}

thread_local! {
    static CHAIN: Cell<Chain> = const { Cell::new(Chain::NEW) };
    /// The receipt of the submit being prepared, while SW's prepare runs (`with_receipt`).
    static RECEIPT: Cell<Option<Built>> = const { Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    static SEAM_PRODUCER: Cell<Option<Option<u64>>> = const { Cell::new(None) };
    static TOUCHED: Cell<usize> = const { Cell::new(0) };
}

/// Tests count what the feed does on this thread (the off paths must do none).
#[inline]
fn probe() {
    #[cfg(test)]
    TOUCHED.set(TOUCHED.get() + 1);
}

#[cfg(test)]
pub(in crate::gpu) fn touched() -> usize { TOUCHED.get() }

#[cfg(test)]
pub(in crate::gpu) fn reset_touched() { TOUCHED.set(0); }

/// Tests: the producer of this thread (`Some(None)`: the title's fiber has no lifetime), instead of `span::producer`.
#[cfg(test)]
pub(in crate::gpu) fn seam_producer(producer: Option<Option<u64>>) { SEAM_PRODUCER.set(producer); }

/// Tests: the thread's chain, as (generation, calls so far, last entry).
#[cfg(test)]
pub(in crate::gpu) fn chain_state() -> (u64, u64, Option<GameId>) {
    let chain = CHAIN.get();
    (chain.generation, chain.call, chain.last)
}

fn producer() -> Option<u64> {
    #[cfg(test)]
    if let Some(seam) = SEAM_PRODUCER.get() { return seam; }
    span::producer()
}

/// A fiber was switched in or out on this thread (`fiber.rs`, only with the lifetimes active): the chain of calls
/// ends, and the generation is part of every id from here on.
pub(crate) fn switch() {
    probe();
    let _ = CHAIN.try_with(|cell| {
        let mut chain = cell.get();
        chain.generation = chain.generation.wrapping_add(1);
        chain.last = None;
        cell.set(chain);
    });
}

/// The words of the call and the chain, read once at `stamp::prepare`. A call that cannot be proven ends the
/// producer's chain: its entries run, and the next call's predecessor is not known.
pub(in crate::gpu) fn build(epoch: u64, call: GameCall, buffers: &[(u64, u32)]) -> Built {
    probe();
    let Some(producer) = producer() else {
        end_chain();
        return Err(Unproved::Unread);
    };
    match words(call, buffers) {
        Ok((index, count)) => chain(epoch, producer, index, count),
        Err(unproved) => {
            end_chain();
            Err(unproved)
        }
    }
}

fn end_chain() {
    let _ = CHAIN.try_with(|cell| {
        let mut chain = cell.get();
        chain.last = None;
        cell.set(chain);
    });
}

/// The entries of the call with a base and a size, each with its array index; they must be `buffers`.
fn words(call: GameCall, buffers: &[(u64, u32)]) -> Result<([u8; ENTRIES_MAX], usize), Unproved> {
    if buffers.is_empty() || buffers.len() > ENTRIES_MAX { return Err(Unproved::Unread); }
    let map_gen = MAP_GEN.load(Acquire);
    let mut index = [0u8; ENTRIES_MAX];
    match call {
        GameCall::None => return Err(Unproved::Unread),
        GameCall::Packet { packet } => {
            let mut raw = [0u8; 13];
            copy_checked_walk(packet, &mut raw, map_gen).map_err(|_| Unproved::Unread)?;
            let base = u64::from_le_bytes(raw[..8].try_into().unwrap());
            let words = u32::from_le_bytes(raw[8..12].try_into().unwrap());
            if raw[12] != 0 { return Err(Unproved::Flags); }
            if buffers != [(base, words)] { return Err(Unproved::WordsDiffer); }
        }
        GameCall::Array { addrs, sizes, count } => {
            let count = count as usize;
            if count == 0 || count > ENTRIES_MAX { return Err(Unproved::Unread); }
            let (mut bases, mut dwords) = ([0u8; 8 * ENTRIES_MAX], [0u8; 4 * ENTRIES_MAX]);
            copy_checked_walk(addrs, &mut bases[..8 * count], map_gen).map_err(|_| Unproved::Unread)?;
            copy_checked_walk(sizes, &mut dwords[..4 * count], map_gen).map_err(|_| Unproved::Unread)?;
            let mut taken = 0;
            for at in 0..count {
                let base = u64::from_le_bytes(bases[8 * at..8 * at + 8].try_into().unwrap());
                let words = u32::from_le_bytes(dwords[4 * at..4 * at + 4].try_into().unwrap());
                // The handler drops an entry with no base or no size.
                if base == 0 || words == 0 { continue; }
                if buffers.get(taken) != Some(&(base, words)) { return Err(Unproved::WordsDiffer); }
                index[taken] = at as u8;
                taken += 1;
            }
            if taken != buffers.len() { return Err(Unproved::WordsDiffer); }
        }
    }
    // One mapping for the words and the buffers they name.
    if MAP_GEN.load(Acquire) != map_gen { return Err(Unproved::Unread); }
    Ok((index, buffers.len()))
}

/// The call's place in its producer's chain.
fn chain(epoch: u64, producer: u64, index: [u8; ENTRIES_MAX], count: usize) -> Built {
    CHAIN.try_with(|cell| {
        let mut chain = cell.get();
        if chain.epoch != epoch || chain.producer != producer {
            chain.epoch = epoch;
            chain.producer = producer;
            chain.last = None;
        }
        if chain.thread == 0 { chain.thread = span::serial(); }
        chain.call = chain.call.wrapping_add(1);
        let receipt = Receipt {
            thread: chain.thread, generation: chain.generation, call: chain.call, pred: chain.last,
            count: count as u8, index,
        };
        chain.last = receipt.last().map(|(_, id)| id);
        cell.set(chain);
        receipt
    }).map_err(|_| Unproved::Unread)
}

/// SW's prepare asks the receipt of the entry it is reading (`step`), while this runs.
pub(in crate::gpu) fn with_receipt<R>(built: &Built, run: impl FnOnce() -> R) -> R {
    let previous = RECEIPT.replace(Some(*built));
    let result = run();
    RECEIPT.set(previous);
    result
}

/// The receipt of the accepted entry `ordinal` of the submit being prepared.
pub(in crate::gpu) fn step(ordinal: usize) -> Result<Step, Unproved> {
    probe();
    RECEIPT.get().ok_or(Unproved::Unread)?.and_then(|receipt| receipt.step(ordinal))
}

// ---------------------------------------------------------------------------
// The queue's tail and the order proof

/// The entry the graphics queue ran last in this epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Tail {
    /// Any entry was written since the arm.
    pub written: bool,
    pub sequence: u64,
    /// The accepted ordinal of the entry in its submission.
    pub ordinal: u32,
    /// The game's id of the entry; none for an entry of a call that was not proven (or no call).
    pub game: Option<GameId>,
}

impl Tail {
    pub(in crate::gpu) const UNWRITTEN: Tail = Tail { written: false, sequence: 0, ordinal: 0, game: None };
    /// An entry was run that no game id names: no edge proves anything against it.
    pub(in crate::gpu) const UNKNOWN: Tail = Tail { written: true, sequence: 0, ordinal: 0, game: None };
}

// Written by `advance_with` and read by it, only from `stamp::apply`, under the graphics queue's lock: relaxed words
// are enough (the lock orders them), and there is no lock of its own.
static TAIL_EPOCH: AtomicU64 = AtomicU64::new(0);
static TAIL_SEQUENCE: AtomicU64 = AtomicU64::new(0);
static TAIL_ORDINAL: AtomicU64 = AtomicU64::new(0);
static TAIL_GAME: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// The arm: nothing written to the tail yet.
pub(in crate::gpu) fn reset() {
    TAIL_EPOCH.store(0, Relaxed);
}

fn read_tail(epoch: u64) -> Tail {
    if epoch == 0 || TAIL_EPOCH.load(Relaxed) != epoch { return Tail::UNWRITTEN; }
    let [present, thread, generation, call, index] = std::array::from_fn(|at| TAIL_GAME[at].load(Relaxed));
    Tail {
        written: true,
        sequence: TAIL_SEQUENCE.load(Relaxed),
        ordinal: TAIL_ORDINAL.load(Relaxed) as u32,
        game: (present != 0).then_some(GameId { thread, generation, call, index: index as u32 }),
    }
}

/// The tail before this entry, and then the entry itself: `sequence` is the last entry of the submission, `last` its
/// ordinal and game id (none: the call was not proven, or there is none).
pub(in crate::gpu) fn advance_with(epoch: u64, sequence: u64, last: Option<(u32, GameId)>) -> Tail {
    probe();
    let old = read_tail(epoch);
    let (ordinal, game) = match last {
        Some((ordinal, game)) => (ordinal, Some(game)),
        None => (0, None),
    };
    TAIL_EPOCH.store(epoch, Relaxed);
    TAIL_SEQUENCE.store(sequence, Relaxed);
    TAIL_ORDINAL.store(u64::from(ordinal), Relaxed);
    let words = match game {
        Some(game) => [1, game.thread, game.generation, game.call, u64::from(game.index)],
        None => [0; 5],
    };
    for (cell, word) in TAIL_GAME.iter().zip(words) { cell.store(word, Relaxed); }
    old
}

/// `stamp::apply`: every armed graphics submission is the queue's tail, before any refusal. A submission prepared
/// with another epoch, or with no receipt, is the tail with no game id. Returns the tail before it.
pub(in crate::gpu) fn note(epoch: u64, sequence: u64, prepared: &super::super::Prepared) -> Tail {
    if prepared.queue != crate::gpu::GFX { return Tail::UNKNOWN; }
    let last = if prepared.epoch == epoch { prepared.ue.borrow().last_game() } else { None };
    advance_with(epoch, sequence, last)
}

#[cfg(test)]
pub(in crate::gpu) fn peek_tail() -> Tail {
    let epoch = TAIL_EPOCH.load(Relaxed);
    read_tail(epoch)
}

/// Where a call's first entry stands in the queue.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Link {
    /// The producer's first call, and the queue has run nothing in this epoch.
    Start,
    /// The entry the queue ran last, which the game names.
    After(Position),
}

/// The order proof of a call's first entry, shared by UE (`game_edge`) and SW (`chain_order`): the game's
/// predecessor `pred` must be what the queue ran last (`tail`), and `sequence` the one after it.
pub(in crate::gpu) fn order(tail: Tail, pred: Option<GameId>, sequence: u64) -> Verdict<Link> {
    probe();
    match pred {
        // A first call is a Start only while the queue ran nothing: after that this producer's call has no edge to
        // what ran before it, whoever that was.
        None if !tail.written => Ok(Link::Start),
        None => Err(Cause::SerialNoEdge.into()),
        Some(pred) => {
            if !tail.written || tail.game != Some(pred) { return Err(Cause::SerialCrossed.into()); }
            // Entries between that the engine enqueued with no apply (replay's) are no part of the game's order.
            if tail.sequence.checked_add(1) != Some(sequence) { return Err(StampRefusal::SequenceGap.into()); }
            Ok(Link::After(Position { queue: crate::gpu::GFX, submission: tail.sequence, ordinal: tail.ordinal }))
        }
    }
}

/// UE's game edge of the entry at `position`.
pub(in crate::gpu) fn edge(built: &Built, tail: Tail, position: Position) -> Verdict<Predecessor> {
    let receipt = built.as_ref().map_err(|unproved| unproved.cause())?;
    let step = receipt.step(position.ordinal as usize).map_err(Unproved::cause)?;
    if position.ordinal != 0 {
        // The call's own order: the entry before it in the array, in this submission.
        return Ok(Predecessor::GameSerial(Position { ordinal: position.ordinal - 1, ..position }));
    }
    Ok(match order(tail, step.call_pred, position.submission)? {
        Link::Start => Predecessor::Start,
        Link::After(previous) => Predecessor::GameSerial(previous),
    })
}

/// SW counts the cause UE names for a refusal of the order (UE does for its own entries), and refuses the entry as
/// the unmapped one.
pub(in crate::gpu) fn count(epoch: u64, refusal: Refusal) -> StampRefusal {
    if let Refusal::Ue(cause) = refusal { record_cause(epoch, cause); }
    refusal.stamp()
}

#[cfg(test)]
mod tests;
