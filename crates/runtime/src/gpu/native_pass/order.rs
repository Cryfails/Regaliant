//! Title recording positions and the exact port entry that accepted them.

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}};

mod book;
use book::{Book, BOOK};

static EPOCH: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn epoch() -> u64 {
    EPOCH.load(Relaxed)
}

pub(super) fn install() {
    BOOK.get_or_init(Book::new);
}

pub(super) fn arm(epoch: u64) {
    if let Some(book) = BOOK.get() {
        book.arm(epoch);
        EPOCH.store(epoch, Release);
        super::handover::set_order_init(true);
        super::span::GATE.fetch_or(super::span::ORDER_WALKS, Release);
    }
}

pub(super) fn stop() {
    EPOCH.store(0, Release);
    super::handover::set_order_init(false);
    super::span::GATE.fetch_and(!super::span::ORDER_WALKS, Release);
}

pub(super) fn end(epoch: u64) {
    if EPOCH.compare_exchange(epoch, 0, Release, Relaxed).is_ok() {
        super::handover::set_order_init(false);
        super::span::GATE.fetch_and(!super::span::ORDER_WALKS, Release);
    }
}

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
/// byte cursor. Argument layout depends on the event's title site.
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
    if let Some(book) = BOOK.get() {
        book.writers.visit(epoch, |id| {
            if let Some(receipt) = book.receipt(Token(id)) {
                visit(receipt);
            }
        });
    }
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


use std::cell::Cell;
use crate::mem::{MAP_GEN, copy_checked_walk};
use super::cost::reader::{self, Phase, PhaseTimer};

pub(super) fn checked<const N: usize>(at: u64) -> Option<[u8; N]> {
    let mut bytes = [0; N];
    reader::note_read(N, false);
    copy_checked_walk(at, &mut bytes, MAP_GEN.load(Acquire)).ok()?;
    Some(bytes)
}

pub(super) fn word(at: u64) -> Option<u64> {
    checked(at).map(u64::from_le_bytes)
}

pub(super) fn frame() -> Option<u32> {
    let renderer = word(crate::jobidle::image_base().checked_add(0x2f65f58)?)?;
    (renderer != 0).then_some(())?;
    checked(renderer.checked_add(0xc)?).map(u32::from_le_bytes)
}

pub(super) fn lose(epoch: u64) {
    if let Some(book) = BOOK.get() { book.drop_event(epoch); }
}

pub(crate) fn construct(epoch: u64, object: u64, base: u64, end: u64) {
    let _timer = PhaseTimer::start(Phase::OrderInit, epoch);
    if BOOK.get().and_then(|book| book.construct(epoch, object, base, end, MAP_GEN.load(Acquire))).is_none() {
        lose(epoch);
    }
}

pub(crate) fn invalidate(object: u64) {
    let epoch = self::epoch();
    if epoch != 0 && let Some(book) = BOOK.get() {
        book.invalidate(epoch, object);
    }
}

pub(super) fn generation(epoch: u64, object: u64) -> Option<(u64, u64, u64)> {
    BOOK.get()?.current(epoch, object)
}

pub(super) fn record(recording: Recording, width: u32) -> Option<Token> {
    let token = BOOK.get()?.append(recording, width);
    if token.is_none() { lose(recording.epoch); }
    token
}

#[derive(Clone, Copy)]
struct DrawScope {
    generation: u64,
    object: u64,
    frame: u32,
    invocation: u64,
    section: u64,
    context: u64,
    constants: u64,
}

#[derive(Clone, Copy)]
struct Walk {
    producer: u64,
    stack: u64,
    scope: Option<DrawScope>,
}

struct Walks {
    epoch: u64,
    slots: [Option<Walk>; 8],
}

thread_local! {
    static WALKS: std::cell::RefCell<Walks> = const {
        std::cell::RefCell::new(Walks { epoch: 0, slots: [None; 8] })
    };
}

pub(super) fn enter_walk(epoch: u64, stack: u64, section: u64, context: u64, relevant: bool) {
    let _timer = PhaseTimer::start(Phase::OrderWalk, epoch);
    let Some(producer) = super::span::producer() else { lose(epoch); return; };
    let scope = relevant.then(|| {
        let object = word(word(context)?)?;
        let (generation, _, _) = generation(epoch, object)?;
        Some(DrawScope {
            generation, object, frame: frame()?, section, context,
            invocation: super::span::serial(),
            constants: word(context.checked_add(0x100)?)?,
        })
    }).flatten();
    if relevant && scope.is_none() { lose(epoch); }
    WALKS.with_borrow_mut(|walks| {
        if walks.epoch != epoch {
            *walks = Walks { epoch, slots: [None; 8] };
        }
        // The stack grows down. A new entry at the same or larger stack
        // address also discards scopes that unwound without their exit.
        let mut next = None;
        for slot in &mut walks.slots {
            if slot.is_some_and(|walk| walk.producer == producer && walk.stack <= stack) {
                if slot.is_some_and(|walk| walk.scope.is_some()) { lose(epoch); }
                *slot = None;
            }
            if slot.is_none() && next.is_none() { next = Some(slot); }
        }
        if let Some(slot) = next {
            *slot = Some(Walk { producer, stack, scope });
        } else {
            lose(epoch);
            for slot in &mut walks.slots {
                if slot.is_some_and(|walk| walk.producer == producer) { *slot = None; }
            }
        }
    });
}

pub(super) fn leave_walk(epoch: u64, stack: u64) {
    let Some(producer) = super::span::producer() else { return; };
    WALKS.with_borrow_mut(|walks| {
        if walks.epoch != epoch { return; }
        for slot in &mut walks.slots {
            if slot.is_some_and(|walk| walk.producer == producer && walk.stack <= stack) {
                if slot.is_some_and(|walk| walk.stack < stack && walk.scope.is_some()) { lose(epoch); }
                *slot = None;
            }
        }
    });
}

pub(super) fn cancel_walks(epoch: u64, producer: u64) {
    let _ = WALKS.try_with(|walks| {
        let mut walks = walks.borrow_mut();
        if walks.epoch != epoch { return; }
        for slot in &mut walks.slots {
            if slot.is_some_and(|walk| walk.producer == producer) {
                if slot.is_some_and(|walk| walk.scope.is_some()) { lose(epoch); }
                *slot = None;
            }
        }
    });
}

pub(super) fn draw(epoch: u64, object: u64, producer: u64, cursor: u64, bit: u16) -> Option<Token> {
    let scope = WALKS.with_borrow(|walks| {
        if walks.epoch != epoch { return None; }
        walks.slots.iter().flatten().filter(|walk| walk.producer == producer)
            .min_by_key(|walk| walk.stack)?.scope
    })?;
    let _timer = PhaseTimer::start(Phase::OrderDraw, epoch);
    if scope.object != object || generation(epoch, object).map(|(id, _, _)| id) != Some(scope.generation) {
        lose(epoch);
        return None;
    }
    record(Recording {
        epoch, event: Event::Draw, object, generation: scope.generation, producer,
        frame: scope.frame, invocation: scope.invocation, cursor, site: 0xad8f11, caller: 0,
        args: [u64::from(bit), scope.constants, scope.context, scope.section],
    }, 20)
}

#[derive(Clone, Copy)]
pub(crate) struct Attempt {
    epoch: u64,
    generation: u64,
    route: Route,
    queue: u32,
    producer: u64,
    packet: u64,
    base: u64,
    words: u32,
}

thread_local! {
    static PENDING: Cell<Option<Attempt>> = const { Cell::new(None) };
}

pub(super) fn submit_route(epoch: u64, route: Route, object: u64, packet: u64) -> Option<()> {
    let book = BOOK.get()?;
    if let Some(stale) = PENDING.replace(None).filter(|a| a.epoch == epoch) {
        book.reject(epoch, stale.route);
    }
    let Some((generation, base, end)) = book.current(epoch, object) else {
        book.reject(epoch, route);
        lose(epoch);
        return None;
    };
    book.close(epoch, generation, route)?;
    // The title's DCB and ACB adapters use begin and the upward cursor.
    let attempt = (|| {
        let mapping = book.mapping(generation)?;
        if !super::span::mapping_unchanged(mapping, object..object.checked_add(0x18)?)
            || !super::span::mapping_unchanged(mapping, base..end)
        {
            return None;
        }
        let queue = match route {
            Route::Acb => {
                let id = i32::from_le_bytes(checked(object.checked_add(0xb0)?)?);
                let id = u32::try_from(id).ok()?;
                0x20 + (id % 7) * 8
            }
            _ => crate::gpu::GFX,
        };
        let cb = checked::<24>(object)?;
        let field = |i| u64::from_le_bytes(cb[i..i + 8].try_into().unwrap());
        let cursor = field(16);
        if field(0) != base || field(8) != end || cursor > end || cursor & 3 != 0 {
            return None;
        }
        let words = u32::try_from(cursor.checked_sub(base)? / 4).ok()?;
        if words == 0 || words > 0xfffff { return None; }
        Some(Attempt { epoch, generation, route, queue, producer: super::span::producer()?, packet, base, words })
    })();
    if let Some(attempt) = attempt {
        PENDING.set(Some(attempt));
    } else {
        book.reject(epoch, route);
    }
    attempt.map(|_| ())
}

impl Attempt {
    fn matches(self, epoch: u64, queue: u32, packet: u64, base: u64, words: u32) -> bool {
        self.epoch == epoch && self.queue == queue
            && (self.packet, self.base, self.words) == (packet, base, words)
    }

    fn calls(self) -> Option<()> {
        let image = crate::jobidle::image_base();
        let inner = match self.route { Route::Acb => 0x1d0a0e0, _ => 0x1d09fff };
        let outer = match self.route {
            Route::OrdinaryDcb => 0x911cc5, Route::FinalDcb => 0x911dc2, Route::Acb => 0xa1892c,
        };
        (word(self.packet.checked_sub(8)?)? == image.checked_add(inner)?
            && word(self.packet.checked_add(40)?)? == image.checked_add(outer)?)
            .then_some(())
    }
}

pub(crate) fn take_attempt(queue: u32, packet: u64, base: u64, words: u32) -> Option<Attempt> {
    let epoch = self::epoch();
    if epoch == 0 { return None; }
    let attempt = PENDING.replace(None)?;
    if attempt.matches(epoch, queue, packet, base, words)
        && super::span::producer() == Some(attempt.producer)
        && attempt.calls().is_some()
    {
        return Some(attempt);
    }
    if attempt.epoch == epoch {
        BOOK.get()?.reject(epoch, attempt.route);
        lose(epoch);
    }
    None
}

pub(super) fn accept(
    attempt: Attempt, queue: u32, sequence: u64, buffers: &[(u64, u32)],
) -> Option<Accepted> {
    let _timer = PhaseTimer::start(Phase::SealOrder, attempt.epoch);
    let book = BOOK.get()?;
    let accepted = if queue == attempt.queue && buffers == [(attempt.base, attempt.words)] {
        book.accept(attempt.generation, attempt.route, Entry {
            queue, sequence, original: 0, ordinal: 0, base: attempt.base, words: attempt.words,
        })
    } else {
        None
    };
    if accepted.is_none() {
        book.reject(attempt.epoch, attempt.route);
        lose(attempt.epoch);
    }
    accepted
}

/// Equals waits come from the imported game's arguments and successful
/// emit return. The return is a cursor witness, with its extent from the API.
pub(crate) fn wait(epoch: u64, object: u64, cursor: u64, label: u64, value: u64, mask: u64, wide: bool) {
    let _timer = PhaseTimer::start(Phase::OrderWait, epoch);
    let width = if wide { 8 } else { 4 };
    let bytes = if wide { 36 } else { 28 };
    let mask = if wide { mask } else { mask & u64::from(u32::MAX) };
    if let Some((generation, _, _)) = generation(epoch, object) {
        let Some(producer) = super::span::producer() else { lose(epoch); return; };
        let Some(frame) = frame() else { lose(epoch); return; };
        record(Recording {
            epoch, event: Event::Wait, object, generation, producer, frame,
            invocation: 0, cursor, site: 0, caller: 0, args: [label, value, mask, width],
        }, bytes);
    }
}

pub(super) fn render(epoch: u64, label: &str, out: &mut String) {
    if let Some(book) = BOOK.get() { book.render(epoch, label, out); }
}
