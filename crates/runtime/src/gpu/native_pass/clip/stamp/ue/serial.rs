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
use std::sync::atomic::{Ordering::AcqRel, fence};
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
    /// The first submit of a job's group has no proven link to the job before it (`Handoff` names the link).
    Handoff(Handoff),
}

impl Unproved {
    pub(in crate::gpu) fn cause(self) -> Cause {
        match self {
            Unproved::Unread => Cause::SerialUnread,
            Unproved::WordsDiffer => Cause::SerialWordsDiffer,
            Unproved::Flags => Cause::SerialFlags,
            Unproved::Handoff(_) => Cause::SerialHandoff,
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
    /// Where `pred` came from (the counters of a refusal of the order name it).
    origin: Origin,
}

/// Where a call's predecessor came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Origin {
    /// The producer's previous call.
    Chain,
    /// A later call of a job's group (the group's own first call took the link).
    InGroup,
    /// The first call of a job's group at kick index 0: the frame's first job has no link.
    FrameFirst,
    /// The first call of a job's group at kick index > 0: the previous job's last call.
    Linked,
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
    /// The job group this thread is inside (H2 .. H3). Cleared by a fiber switch, with the chain.
    group: Option<Group>,
}

impl Chain {
    const NEW: Chain = Chain { epoch: 0, producer: 0, thread: 0, generation: 0, call: 0, last: None, group: None };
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
        chain.group = None;
        cell.set(chain);
    });
}

/// The words of the call and the chain, read once at `stamp::prepare`. A call that cannot be proven ends the
/// producer's chain: its entries run, and the next call's predecessor is not known.
pub(in crate::gpu) fn build(epoch: u64, call: GameCall, buffers: &[(u64, u32)]) -> Built {
    probe();
    let Some(producer) = producer() else {
        bump(NONE_PRODUCER);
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
        // A call that ran unproven inside a group spends the group's one-shot link: the tail is not what the link names.
        if let Some(group) = &mut chain.group {
            group.first_taken = true;
            bump(C3_IN_GROUP);
        }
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

/// The call's place in its producer's chain. The first call of a job's group takes the link to the job before it
/// (`first_pred`), once, and only while the group's producer and the chain's generation still match.
fn chain(epoch: u64, producer: u64, index: [u8; ENTRIES_MAX], count: usize) -> Built {
    CHAIN.try_with(|cell| -> Built {
        let mut chain = cell.get();
        if chain.epoch != epoch || chain.producer != producer {
            chain.epoch = epoch;
            chain.producer = producer;
            chain.last = None;
            chain.group = chain.group.filter(|group| group.epoch == epoch && group.producer == producer);
        }
        if chain.thread == 0 { chain.thread = span::serial(); }
        let mut pred = chain.last;
        let mut origin = Origin::Chain;
        if let Some(mut group) = chain.group {
            origin = Origin::InGroup;
            if group.epoch == epoch && group.producer == producer && group.generation == chain.generation {
                bump_idx(group.idx);
                if !group.first_taken {
                    group.first_taken = true;
                    match first_pred(epoch, &group) {
                        Ok(link) => {
                            pred = link;
                            origin = if group.idx == 0 { Origin::FrameFirst } else { Origin::Linked };
                        }
                        Err(why) => {
                            bump(HANDOFF + why as usize);
                            chain.last = None;
                            chain.group = Some(group);
                            cell.set(chain);
                            return Err(Unproved::Handoff(why));
                        }
                    }
                    chain.group = Some(group);
                }
            }
        }
        chain.call = chain.call.wrapping_add(1);
        let receipt = Receipt {
            thread: chain.thread, generation: chain.generation, call: chain.call, pred,
            count: count as u8, index, origin,
        };
        chain.last = receipt.last().map(|(_, id)| id);
        cell.set(chain);
        Ok(receipt)
    }).unwrap_or(Err(Unproved::Unread))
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
    reset_jobs();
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
    let link = order(tail, step.call_pred, position.submission);
    if let Err(Refusal::Ue(Cause::SerialNoEdge)) = &link {
        bump(match receipt.origin {
            Origin::FrameFirst => NO_EDGE_FRAME_FIRST,
            Origin::InGroup | Origin::Linked => NO_EDGE_IN_GROUP,
            Origin::Chain => NO_EDGE_CHAIN,
        });
    }
    Ok(match link? {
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

// ---------------------------------------------------------------------------
// The cross-job edge: the kick of job N, the group of job N, and the first submit of job N
//
// The title queues each SubmitJob with a handle `h` and the handle of the job before it as the wait (kind 0, "equal 0":
// job N starts only after job N-1 returned). Three hooks (`readers/submit_sites.rs`) watch it:
//
// * H1 (`kick_queued`) records the kick in a ring: the group G, the params block P, the index idx in P's handle
//   vector, own = vector[idx], prev = vector[idx-1], and the frame word. The descriptor must say the same
//   (D+0x98 = own, D+0xa8 = prev or 0 at idx 0, wait value 0 and kind 0).
// * H2 (`group_start`) finds exactly one open record for G, starts the group on this thread and resets the chain.
// * H3 (`group_end`) closes the record with the last submit of the group, or poisons it.
//
// The group's first submit takes the last submit of record (P, idx-1, own = prev, frame word) as its predecessor, and
// the order proof (`order`) still decides: the queue must have run exactly that entry last, in the next sequence.
// Nothing here is the host's order, and everything unproven refuses `ue_serial_handoff` by cause.

/// The handle vector of a params block has 16 slots and the kick does not check its index.
pub(in crate::gpu) const JOB_SLOTS: i32 = 16;
const RING: usize = 16;

/// Why a group's first submit has no proven link. Each is one name under `ue_serial_handoff`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(in crate::gpu) enum Handoff {
    /// idx is outside the handle vector (the kick has no bounds check).
    Idx = 1,
    /// The descriptor, the vector and G disagree (handle, wait, null words).
    Link,
    /// The Mode word of G, or the path the closure was entered by, disagrees.
    Mode,
    /// The frame words of the kick and of the group start differ.
    Frame,
    /// No record of a kick for G.
    NoKick,
    /// Two records for G.
    TwoKicks,
    /// The record of G is not open.
    NotOpen,
    /// A slot of the ring was being written, or changed while it was read.
    Busy,
    /// No record for (P, idx-1, own = prev, frame word).
    PrevMissing,
    /// Two records for (P, idx-1, own = prev, frame word).
    PrevTwo,
    /// The previous job's group has not closed.
    PrevOpen,
    /// The previous job's group submitted nothing.
    PrevEmpty,
    /// The previous job's group closed without a proven last submit.
    PrevPoisoned,
}

impl Handoff {
    const ALL: [Handoff; 13] = [
        Handoff::Idx, Handoff::Link, Handoff::Mode, Handoff::Frame, Handoff::NoKick, Handoff::TwoKicks,
        Handoff::NotOpen, Handoff::Busy, Handoff::PrevMissing, Handoff::PrevTwo, Handoff::PrevOpen,
        Handoff::PrevEmpty, Handoff::PrevPoisoned,
    ];

    fn name(self) -> &'static str {
        match self {
            Handoff::Idx => "idx",
            Handoff::Link => "link",
            Handoff::Mode => "mode",
            Handoff::Frame => "frame",
            Handoff::NoKick => "no_kick",
            Handoff::TwoKicks => "two_kicks",
            Handoff::NotOpen => "not_open",
            Handoff::Busy => "busy",
            Handoff::PrevMissing => "prev_missing",
            Handoff::PrevTwo => "prev_two",
            Handoff::PrevOpen => "prev_open",
            Handoff::PrevEmpty => "prev_empty",
            Handoff::PrevPoisoned => "prev_poisoned",
        }
    }

    fn from_code(code: u64) -> Option<Handoff> {
        Handoff::ALL.into_iter().find(|why| *why as u64 == code)
    }
}

/// The job group of a thread, from H2 to H3.
#[derive(Clone, Copy)]
struct Group {
    epoch: u64,
    g: u64,
    producer: u64,
    /// The chain's generation after H2 reset it. A switch bumps the chain's, and clears the group too.
    generation: u64,
    /// The one-shot: the first submit of the group takes the link, no later one does.
    first_taken: bool,
    idx: i32,
    p: u64,
    prev: u64,
    frame: u32,
    /// The refusal the first submit makes (the kick or the start did not prove the link).
    bad: Option<Handoff>,
}

// The record states of a slot.
const FREE: u64 = 0;
const OPEN: u64 = 1;
const STARTED: u64 = 2;
const CLOSED: u64 = 3;
const EMPTY: u64 = 4;
const POISONED: u64 = 5;

const W_G: usize = 0;
const W_P: usize = 1;
const W_IDX: usize = 2;
const W_OWN: usize = 3;
const W_PREV: usize = 4;
const W_FRAME: usize = 5;
const W_AUX: usize = 6;
const W_STATE: usize = 7;
const W_LAST: usize = 8;
const WORDS: usize = W_LAST + 5;

/// One record. `seq` is the slot's own sequence word: the stamp epoch in the high half, a version in the middle, and
/// the low bit set while a writer holds the slot. A reader takes it before and after its reads; a busy or changed
/// slot is a refusal, never a wait.
struct Slot {
    seq: AtomicU64,
    words: [AtomicU64; WORDS],
}

impl Slot {
    const NEW: Slot = Slot { seq: AtomicU64::new(0), words: [const { AtomicU64::new(0) }; WORDS] };
}

static KICKS: [Slot; RING] = [Slot::NEW; RING];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Kick {
    g: u64,
    p: u64,
    idx: i32,
    own: u64,
    prev: u64,
    frame: u32,
    mode: u32,
    aux: u32,
    state: u64,
    bad: Option<Handoff>,
    last: Option<GameId>,
}

impl Kick {
    const FREE: Kick = Kick {
        g: 0, p: 0, idx: 0, own: 0, prev: 0, frame: 0, mode: 0, aux: 0, state: FREE, bad: None, last: None,
    };

    fn words(&self) -> [u64; WORDS] {
        let mut words = [0; WORDS];
        words[W_G] = self.g;
        words[W_P] = self.p;
        words[W_IDX] = u64::from(self.idx as u32);
        words[W_OWN] = self.own;
        words[W_PREV] = self.prev;
        words[W_FRAME] = u64::from(self.frame) | u64::from(self.mode) << 32;
        words[W_AUX] = u64::from(self.aux);
        words[W_STATE] = self.state | (self.bad.map_or(0, |why| why as u64) << 8);
        if let Some(last) = self.last {
            words[W_LAST..].copy_from_slice(&[1, last.thread, last.generation, last.call, u64::from(last.index)]);
        }
        words
    }

    fn from_words(words: &[u64; WORDS]) -> Kick {
        Kick {
            g: words[W_G],
            p: words[W_P],
            idx: words[W_IDX] as u32 as i32,
            own: words[W_OWN],
            prev: words[W_PREV],
            frame: words[W_FRAME] as u32,
            mode: (words[W_FRAME] >> 32) as u32,
            aux: words[W_AUX] as u32,
            state: words[W_STATE] & 0xff,
            bad: Handoff::from_code(words[W_STATE] >> 8),
            last: (words[W_LAST] != 0).then(|| GameId {
                thread: words[W_LAST + 1], generation: words[W_LAST + 2], call: words[W_LAST + 3],
                index: words[W_LAST + 4] as u32,
            }),
        }
    }

    fn terminal(&self) -> bool { matches!(self.state, CLOSED | EMPTY | POISONED) }
}

const fn tag(epoch: u64) -> u64 { epoch << 32 }

/// The ring as read: each slot's sequence word, and its record (none: free, or another epoch's).
type Ring = [(u64, Option<Kick>); RING];

/// Reads every slot with its sequence word checked before and after. A busy or changed slot refuses the scan.
fn scan(epoch: u64) -> Result<Ring, Handoff> {
    let mut ring = [(0, None); RING];
    for (slot, out) in KICKS.iter().zip(&mut ring) {
        let before = slot.seq.load(Acquire);
        if before & 1 != 0 { return Err(Handoff::Busy); }
        if before & !0xffff_ffff != tag(epoch) {
            *out = (before, None);
            continue;
        }
        let words: [u64; WORDS] = std::array::from_fn(|at| slot.words[at].load(Relaxed));
        fence(Acquire);
        if slot.seq.load(Relaxed) != before { return Err(Handoff::Busy); }
        let kick = Kick::from_words(&words);
        *out = (before, (kick.state != FREE).then_some(kick));
    }
    Ok(ring)
}

/// Writes the record of slot `at` if the slot is still as `scan` saw it (`before`); a slot that changed is busy.
fn store(epoch: u64, at: usize, before: u64, kick: &Kick) -> Result<(), Handoff> {
    let slot = &KICKS[at];
    if before & 1 != 0 || slot.seq.compare_exchange(before, before | 1, Acquire, Relaxed).is_err() {
        return Err(Handoff::Busy);
    }
    fence(Release);
    for (cell, word) in slot.words.iter().zip(kick.words()) { cell.store(word, Relaxed); }
    let version = ((before >> 1) & 0x7fff_ffff).wrapping_add(1) & 0x7fff_ffff;
    slot.seq.store(tag(epoch) | version << 1, Release);
    Ok(())
}

// ---- the counters (armed only; the arm clears them)

const KICK_COUNT: usize = 0;
const FRAMES: usize = 1;
const KICKS_FRAME_MAX: usize = 2;
const KICKS_FRAME_NOW: usize = 3;
const IDX_MAX: usize = 4;
const IDX0_OVERLAP: usize = 5;
const KICK_RING_FULL: usize = 6;
const KICK_BUSY: usize = 7;
const GROUPS_JOB: usize = 8;
const GROUPS_DIRECT: usize = 9;
const MODE_DISAGREE: usize = 10;
const GFX_NEGATIVE_IN_GROUP: usize = 11;
const C3_IN_GROUP: usize = 12;
const NONE_PRODUCER: usize = 13;
const NO_EDGE_FRAME_FIRST: usize = 14;
const NO_EDGE_IN_GROUP: usize = 15;
const NO_EDGE_CHAIN: usize = 16;
const EMPTY_GROUPS: usize = 17;
const POISONED_GROUPS: usize = 18;
const CLOSE_MISSED: usize = 19;
const SUBMITS_IDX: usize = 20;
const HANDOFF: usize = SUBMITS_IDX + JOB_SLOTS as usize - 1;
const COUNTS: usize = HANDOFF + 14;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

const COUNT_NAMES: [&str; HANDOFF] = {
    let mut names = [""; HANDOFF];
    names[KICK_COUNT] = "ue_serial_kicks";
    names[FRAMES] = "ue_serial_frames";
    names[KICKS_FRAME_MAX] = "ue_serial_kicks_frame_max";
    names[KICKS_FRAME_NOW] = "ue_serial_kicks_frame_now";
    names[IDX_MAX] = "ue_serial_idx_max";
    names[IDX0_OVERLAP] = "ue_serial_idx0_other_open";
    names[KICK_RING_FULL] = "ue_serial_kick_ring_full";
    names[KICK_BUSY] = "ue_serial_kick_busy";
    names[GROUPS_JOB] = "ue_serial_groups_job";
    names[GROUPS_DIRECT] = "ue_serial_groups_direct";
    names[MODE_DISAGREE] = "ue_serial_mode_disagree";
    names[GFX_NEGATIVE_IN_GROUP] = "ue_serial_gfx_negative_in_group";
    names[C3_IN_GROUP] = "ue_serial_c3_clears_in_group";
    names[NONE_PRODUCER] = "ue_serial_producer_none";
    names[NO_EDGE_FRAME_FIRST] = "ue_serial_no_edge_frame_first";
    names[NO_EDGE_IN_GROUP] = "ue_serial_no_edge_in_group";
    names[NO_EDGE_CHAIN] = "ue_serial_no_edge_chain";
    names[EMPTY_GROUPS] = "ue_serial_groups_empty";
    names[POISONED_GROUPS] = "ue_serial_groups_poisoned";
    names[CLOSE_MISSED] = "ue_serial_close_missed";
    names
};

/// `ue_serial_submits_idx<N>`: the submit calls made inside the group of the kick with index N. A Spot pass DCB cannot
/// be named from the stamp's own state at the submit (the Spot capture keys its passes by the encoder's bind serial,
/// which the call does not carry), so this counts every submit call by kick index, not the Spot ones.
const IDX_NAMES: [&str; JOB_SLOTS as usize] = [
    "ue_serial_submits_idx0", "ue_serial_submits_idx1", "ue_serial_submits_idx2", "ue_serial_submits_idx3",
    "ue_serial_submits_idx4", "ue_serial_submits_idx5", "ue_serial_submits_idx6", "ue_serial_submits_idx7",
    "ue_serial_submits_idx8", "ue_serial_submits_idx9", "ue_serial_submits_idx10", "ue_serial_submits_idx11",
    "ue_serial_submits_idx12", "ue_serial_submits_idx13", "ue_serial_submits_idx14", "ue_serial_submits_idx15",
];

const HANDOFF_NAMES: [&str; 13] = [
    "ue_serial_handoff_idx", "ue_serial_handoff_link", "ue_serial_handoff_mode", "ue_serial_handoff_frame",
    "ue_serial_handoff_no_kick", "ue_serial_handoff_two_kicks", "ue_serial_handoff_not_open",
    "ue_serial_handoff_busy", "ue_serial_handoff_prev_missing", "ue_serial_handoff_prev_two",
    "ue_serial_handoff_prev_open", "ue_serial_handoff_prev_empty", "ue_serial_handoff_prev_poisoned",
];

fn bump(counter: usize) { COUNT[counter].fetch_add(1, Relaxed); }

fn bump_idx(idx: i32) {
    // idx 16 and beyond (the kick has no bounds check) land in the last bucket.
    bump(SUBMITS_IDX + idx.clamp(0, JOB_SLOTS - 1) as usize);
}

fn reset_jobs() {
    for slot in &KICKS { slot.seq.store(0, Relaxed); }
    for counter in &COUNT { counter.store(0, Relaxed); }
}

/// The counters, appended to the CLIP_STAMP row after the UE ones.
pub(in crate::gpu) fn append_counters(out: &mut String) {
    use std::fmt::Write as _;
    for (at, name) in COUNT_NAMES.iter().enumerate() {
        let mut count = COUNT[at].load(Relaxed);
        if at == KICKS_FRAME_MAX { count = count.max(COUNT[KICKS_FRAME_NOW].load(Relaxed)); }
        if !name.is_empty() { let _ = write!(out, " {name}={count}"); }
    }
    for (at, name) in IDX_NAMES.iter().enumerate() {
        let _ = write!(out, " {name}={}", COUNT[SUBMITS_IDX + at].load(Relaxed));
    }
    for (at, name) in HANDOFF_NAMES.iter().enumerate() {
        let _ = write!(out, " {name}={}", COUNT[HANDOFF + 1 + at].load(Relaxed));
    }
}

#[cfg(test)]
pub(in crate::gpu) fn count_named(name: &str) -> u64 {
    if let Some(at) = COUNT_NAMES.iter().position(|n| *n == name) { return COUNT[at].load(Relaxed); }
    if let Some(at) = IDX_NAMES.iter().position(|n| *n == name) { return COUNT[SUBMITS_IDX + at].load(Relaxed); }
    HANDOFF_NAMES.iter().position(|n| *n == name).map_or(u64::MAX, |at| COUNT[HANDOFF + 1 + at].load(Relaxed))
}

// ---- H1: the kick

/// The words H1 read at the kick (`readers/submit_sites.rs`). `own` and `prev` are the vector's words at idx and
/// idx-1 (0 where idx is out of the vector or there is no previous one).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu) struct KickWords {
    pub g: u64,
    pub p: u64,
    pub idx: i32,
    pub own: u64,
    pub prev: u64,
    /// The descriptor's words: D+0x88 (G), D+0x98 (h), D+0xa8 (the wait's object), D+0xb0 (its value), D+0xb8 (its kind).
    pub d_g: u64,
    pub d_h: u64,
    pub d_prev: u64,
    pub d_value: u64,
    pub d_kind: u32,
    /// G+0 (Mode), G+4 (the renderer's frame word) and G+8.
    pub mode: u32,
    pub frame: u32,
    pub aux: u32,
}

/// The link the kick itself proves: the descriptor names the handle and the wait the vector holds.
fn kick_link(words: &KickWords) -> Option<Handoff> {
    if words.idx < 0 || words.idx >= JOB_SLOTS { return Some(Handoff::Idx); }
    let prev = if words.idx == 0 { 0 } else { words.prev };
    let linked = words.g != 0 && words.d_g == words.g && words.own != 0 && words.d_h == words.own
        && (words.idx == 0 || prev != 0) && words.d_prev == prev && words.d_value == 0 && words.d_kind == 0;
    (!linked).then_some(Handoff::Link)
}

/// H1: a SubmitJob was queued. Records it, and at kick 0 retires the records the frame before left.
pub(in crate::gpu) fn kick_queued(epoch: u64, words: &KickWords) {
    probe();
    bump(KICK_COUNT);
    COUNT[IDX_MAX].fetch_max(words.idx.max(0) as u64, Relaxed);
    if words.idx == 0 {
        // The frame's first kick: the frame before it is over, whatever its length was.
        let done = COUNT[KICKS_FRAME_NOW].swap(1, Relaxed);
        COUNT[KICKS_FRAME_MAX].fetch_max(done, Relaxed);
        bump(FRAMES);
    } else {
        bump(KICKS_FRAME_NOW);
    }
    let Ok(ring) = scan(epoch) else { return bump(KICK_BUSY) };
    let mut retired = [false; RING];
    if words.idx == 0 {
        let mut other_open = false;
        for (at, (_, kick)) in ring.iter().enumerate() {
            let Some(kick) = kick else { continue };
            if kick.p == words.p || (kick.terminal() && kick.frame != words.frame) {
                retired[at] = true;
            } else if matches!(kick.state, OPEN | STARTED) {
                other_open = true;
            }
        }
        if other_open { bump(IDX0_OVERLAP); }
        for (at, retire) in retired.iter().enumerate() {
            if *retire && store(epoch, at, ring[at].0, &Kick::FREE).is_err() { return bump(KICK_BUSY); }
        }
    }
    let free = ring.iter().enumerate().position(|(at, (_, kick))| kick.is_none() || retired[at]);
    let Some(at) = free else { return bump(KICK_RING_FULL) };
    // A retired slot has a new sequence word now; the claim follows it.
    let before = if retired[at] { KICKS[at].seq.load(Acquire) } else { ring[at].0 };
    let kick = Kick {
        g: words.g, p: words.p, idx: words.idx, own: words.own, prev: words.prev, frame: words.frame,
        mode: words.mode, aux: words.aux, state: OPEN, bad: kick_link(words), last: None,
    };
    if store(epoch, at, before, &kick).is_err() { bump(KICK_BUSY); }
}

// ---- H2 and H3: the group

/// The words H2 read at the group start. `job`: the closure was entered by the scheduler's job runner (not by the
/// kick's own jump, which is the direct mode).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu) struct StartWords {
    pub g: u64,
    pub job: bool,
    pub mode: u32,
    pub frame: u32,
    pub aux: u32,
}

/// H2: the group of `g` starts on this thread. Direct mode (the kick's own producer) has no record and no group: the
/// producer's chain applies as it did.
pub(in crate::gpu) fn group_start(epoch: u64, words: &StartWords) {
    probe();
    let Some(producer) = producer() else { return };
    if !words.job {
        bump(GROUPS_DIRECT);
        // A record that is open for this G contradicts the path: counted, and the chain stays what it was.
        if let Ok(ring) = scan(epoch)
            && ring.iter().any(|(_, kick)| kick.is_some_and(|k| k.g == words.g && k.state == OPEN && k.frame == words.frame))
        {
            bump(MODE_DISAGREE);
        }
        return;
    }
    bump(GROUPS_JOB);
    let mut group = Group {
        epoch, g: words.g, producer, generation: 0, first_taken: false, idx: 0, p: 0, prev: 0, frame: words.frame,
        bad: None,
    };
    match scan(epoch) {
        Err(why) => group.bad = Some(why),
        Ok(ring) => {
            let mut found = ring.iter().enumerate().filter(|(_, (_, kick))| kick.is_some_and(|k| k.g == words.g));
            match (found.next(), found.next()) {
                (None, _) => group.bad = Some(Handoff::NoKick),
                (Some(_), Some(_)) => group.bad = Some(Handoff::TwoKicks),
                (Some((at, &(before, Some(kick)))), None) => {
                    group.idx = kick.idx;
                    group.p = kick.p;
                    group.prev = kick.prev;
                    group.frame = kick.frame;
                    group.bad = if kick.state != OPEN {
                        Some(Handoff::NotOpen)
                    } else if kick.mode != words.mode {
                        Some(Handoff::Mode)
                    } else if kick.frame != words.frame || kick.aux != words.aux {
                        Some(Handoff::Frame)
                    } else {
                        kick.bad
                    };
                    if group.bad.is_none()
                        && let Err(why) = store(epoch, at, before, &Kick { state: STARTED, ..kick })
                    {
                        group.bad = Some(why);
                    }
                }
                (Some(_), None) => group.bad = Some(Handoff::NoKick),
            }
        }
    }
    let _ = CHAIN.try_with(|cell| {
        let mut chain = cell.get();
        // The chain starts over for the group: the generation is part of every id from here on.
        chain.generation = chain.generation.wrapping_add(1);
        chain.last = None;
        chain.epoch = epoch;
        chain.producer = producer;
        group.generation = chain.generation;
        chain.group = Some(group);
        cell.set(chain);
    });
}

/// H3: the group of `g` ends (every path of the closure reaches it). Closes the record with the group's last submit
/// when the producer and the generation are the ones H2 saw; poisons it otherwise.
pub(in crate::gpu) fn group_end(epoch: u64, g: u64, job: bool) {
    probe();
    if !job { return; }
    let producer = producer();
    let Ok((group, last, generation)) = CHAIN.try_with(|cell| {
        let mut chain = cell.get();
        let group = chain.group.take();
        cell.set(chain);
        (group, chain.last, chain.generation)
    }) else { return };
    let valid = group.filter(|group| {
        group.epoch == epoch && group.g == g && Some(group.producer) == producer && group.generation == generation
    });
    // A group that is gone (a switch cleared it) or no longer ours ended while the chain was cleared under it.
    if valid.is_none() { bump(C3_IN_GROUP); }
    if group.is_some_and(|group| group.bad.is_some()) { return; }
    let Ok(ring) = scan(epoch) else { return bump(CLOSE_MISSED) };
    let mut found = ring.iter().enumerate().filter(|(_, (_, kick))| kick.is_some_and(|k| k.g == g));
    let (Some((at, &(before, Some(kick)))), None) = (found.next(), found.next()) else { return bump(CLOSE_MISSED) };
    if kick.state != STARTED { return bump(CLOSE_MISSED); }
    let (state, last) = match valid {
        Some(group) if !group.first_taken => (EMPTY, None),
        Some(_) if last.is_some() => (CLOSED, last),
        _ => (POISONED, None),
    };
    match state {
        EMPTY => bump(EMPTY_GROUPS),
        POISONED => bump(POISONED_GROUPS),
        _ => {}
    }
    if store(epoch, at, before, &Kick { state, last, ..kick }).is_err() { bump(CLOSE_MISSED); }
}

/// The predecessor the first submit of a group takes: none at the frame's first job (the order proof refuses it unless
/// the queue ran nothing), otherwise the last submit of the previous job's closed record.
fn first_pred(epoch: u64, group: &Group) -> Result<Option<GameId>, Handoff> {
    if let Some(why) = group.bad { return Err(why); }
    if group.idx == 0 { return Ok(None); }
    let ring = scan(epoch)?;
    let mut found = ring.iter().filter_map(|(_, kick)| {
        kick.filter(|k| k.p == group.p && k.idx == group.idx - 1 && k.own == group.prev && k.frame == group.frame)
    });
    let before = found.next().ok_or(Handoff::PrevMissing)?;
    if found.next().is_some() { return Err(Handoff::PrevTwo); }
    match before.state {
        CLOSED => before.last.map(Some).ok_or(Handoff::PrevPoisoned),
        EMPTY => Err(Handoff::PrevEmpty),
        POISONED => Err(Handoff::PrevPoisoned),
        _ => Err(Handoff::PrevOpen),
    }
}

/// A graphics submit call returned an error to the title (`agcdriver.rs`); counted if it ran inside a job's group.
pub(in crate::gpu) fn submit_failed() {
    probe();
    if CHAIN.try_with(|cell| cell.get().group.is_some()).unwrap_or(false) { bump(GFX_NEGATIVE_IN_GROUP); }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod job_tests;
