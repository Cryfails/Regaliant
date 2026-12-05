//! Captures title scopes and binds exact HLE submit occasions.

use super::*;

static EPOCH: AtomicU64 = AtomicU64::new(0);
static SEAL_DROPS: AtomicU64 = AtomicU64::new(0);
/// The epoch whose command-buffer lives the book takes receipts of without the readers: the whole-pass native window's
/// (`arm_constructions`). 0 off. `EPOCH` and the walk gate stay off: only the library's own cb init at its existing hook
/// writes the book (the receipt of each life is the generation the Spot capture reads).
static CONSTRUCT_EPOCH: AtomicU64 = AtomicU64::new(0);
/// The receipts made on the construction-only path this window, and the time they took (nanoseconds).
static CBINIT_RECEIPTS: AtomicU64 = AtomicU64::new(0);
static CBINIT_NS: AtomicU64 = AtomicU64::new(0);

pub(in crate::gpu::native_pass) fn seal_dropped(epoch: u64) -> u64 {
    let count = SEAL_DROPS.load(Relaxed);
    if count >> 32 == epoch { u64::from(count as u32) } else { 0 }
}

#[inline]
pub(crate) fn epoch() -> u64 {
    EPOCH.load(Relaxed)
}

pub(in crate::gpu::native_pass) fn install() {
    BOOK.get_or_init(Book::new);
}

pub(in crate::gpu::native_pass) fn arm(epoch: u64) {
    if let Some(book) = BOOK.get() {
        CBINIT_RECEIPTS.store(0, Relaxed);
        CBINIT_NS.store(0, Relaxed);
        book.arm(epoch);
        SEAL_DROPS.store(epoch << 32, Relaxed);
        EPOCH.store(epoch, Release);
        super::super::handover::set_order_init(true);
        super::super::span::GATE.fetch_or(super::super::span::ORDER_WALKS, Release);
    }
}

/// Arms the book for the library's cb-init receipts only: no `EPOCH`, no walk gate, no reader. One relaxed load at the
/// hook when off. A command buffer initialised before this call has no receipt of this epoch (it refuses until its next
/// init: strict).
pub(in crate::gpu::native_pass) fn arm_constructions(epoch: u64) {
    if let Some(book) = BOOK.get() {
        CBINIT_RECEIPTS.store(0, Relaxed);
        CBINIT_NS.store(0, Relaxed);
        book.arm(epoch);
        CONSTRUCT_EPOCH.store(epoch, Release);
        super::super::handover::set_order_init(true);
    }
}

/// The epoch the cb-init hook takes receipts for when no order window is armed (0: none).
#[inline]
pub(crate) fn construction_epoch() -> u64 {
    CONSTRUCT_EPOCH.load(Acquire)
}

/// A cb init's receipt on the construction-only path, counted and timed. Never waits: the book's own inserts are the
/// lock-free ones `construct` makes.
pub(crate) fn construct_counted(epoch: u64, object: u64, base: u64, end: u64) {
    let started = std::time::Instant::now();
    let held = BOOK.get().is_some_and(|book| book.construct(epoch, object, base, end, MAP_GEN.load(Acquire)).is_some());
    if held { CBINIT_RECEIPTS.fetch_add(1, Relaxed); } else { lose(epoch); }
    CBINIT_NS.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
}

/// The receipts and microseconds of the construction-only path since the last `arm_constructions`.
pub(in crate::gpu::native_pass) fn cbinit_cost() -> (u64, u64) {
    (CBINIT_RECEIPTS.load(Relaxed), CBINIT_NS.load(Relaxed) / 1000)
}

pub(in crate::gpu::native_pass) fn stop() {
    CONSTRUCT_EPOCH.store(0, Release);
    EPOCH.store(0, Release);
    super::super::handover::set_order_init(false);
    super::super::span::GATE.fetch_and(!super::super::span::ORDER_WALKS, Release);
}

pub(in crate::gpu::native_pass) fn end(epoch: u64) {
    if CONSTRUCT_EPOCH.compare_exchange(epoch, 0, Release, Relaxed).is_ok() {
        super::super::handover::set_order_init(false);
    }
    if EPOCH.compare_exchange(epoch, 0, Release, Relaxed).is_ok() {
        super::super::handover::set_order_init(false);
        super::super::span::GATE.fetch_and(!super::super::span::ORDER_WALKS, Release);
    }
}

use std::cell::Cell;
use crate::mem::{MAP_GEN, copy_checked_walk};
use super::super::cost::reader::{self, Phase, PhaseTimer};

pub(in crate::gpu::native_pass) fn checked<const N: usize>(at: u64) -> Option<[u8; N]> {
    let mut bytes = [0; N];
    reader::note_read(N, false);
    copy_checked_walk(at, &mut bytes, MAP_GEN.load(Acquire)).ok()?;
    Some(bytes)
}

pub(in crate::gpu::native_pass) fn word(at: u64) -> Option<u64> {
    checked(at).map(u64::from_le_bytes)
}

pub(in crate::gpu::native_pass) fn frame() -> Option<u32> {
    let renderer = word(crate::jobidle::image_base().checked_add(0x2f65f58)?)?;
    (renderer != 0).then_some(())?;
    checked(renderer.checked_add(0xc)?).map(u32::from_le_bytes)
}

pub(in crate::gpu::native_pass) fn lose(epoch: u64) {
    if let Some(book) = BOOK.get() { book.drop_event(epoch); }
}

pub(crate) fn construct(epoch: u64, object: u64, base: u64, end: u64) {
    let _timer = PhaseTimer::start(Phase::OrderInit, epoch);
    if BOOK.get().and_then(|book| book.construct(epoch, object, base, end, MAP_GEN.load(Acquire))).is_none() {
        lose(epoch);
    }
}

pub(crate) fn invalidate(object: u64) {
    // (A grow ends the life in a construction-only window too: else the Spot capture would keep a moved cb's identity.)
    let epoch = match self::epoch() { 0 => construction_epoch(), epoch => epoch };
    if epoch != 0 && let Some(book) = BOOK.get() {
        book.invalidate(epoch, object);
    }
}

pub(in crate::gpu::native_pass) fn generation(epoch: u64, object: u64) -> Option<(u64, u64, u64)> {
    BOOK.get()?.current(epoch, object)
}

pub(in crate::gpu::native_pass) fn record(recording: Recording, width: u32) -> Option<Token> {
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

pub(in crate::gpu::native_pass) fn enter_walk(epoch: u64, stack: u64, section: u64, context: u64, relevant: bool) {
    let _timer = PhaseTimer::start(Phase::OrderWalk, epoch);
    let Some(producer) = super::super::span::producer() else { lose(epoch); return; };
    let scope = relevant.then(|| {
        let object = word(word(context)?)?;
        let (generation, _, _) = generation(epoch, object)?;
        Some(DrawScope {
            generation, object, frame: frame()?, section, context,
            invocation: super::super::span::serial(),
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

pub(in crate::gpu::native_pass) fn leave_walk(epoch: u64, stack: u64) {
    let Some(producer) = super::super::span::producer() else { return; };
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

pub(in crate::gpu::native_pass) fn cancel_walks(epoch: u64, producer: u64) {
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

pub(in crate::gpu::native_pass) fn draw(epoch: u64, object: u64, producer: u64, cursor: u64, bit: u16) -> Option<Token> {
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
    reader: Option<super::super::readers::Lifetime>,
}

thread_local! {
    static PENDING: Cell<Option<Attempt>> = const { Cell::new(None) };
}

pub(in crate::gpu::native_pass) fn submit_route(
    epoch: u64, route: Route, object: u64, packet: u64, encoder: u64,
) -> Option<()> {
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
        if !super::super::span::mapping_unchanged(mapping, object..object.checked_add(0x18)?)
            || !super::super::span::mapping_unchanged(mapping, base..end)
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
        // Keep the exact reader generation alongside the order generation.
        // Neither an address reuse nor a newer field version can replace it.
        let reader = super::super::readers::submit_lifetime(epoch, encoder, object);
        Some(Attempt { epoch, generation, route, queue, producer: super::super::span::producer()?, packet, base, words, reader })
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
    let _timer = PhaseTimer::start(Phase::OrderImport, epoch);
    if attempt.matches(epoch, queue, packet, base, words)
        && super::super::span::producer() == Some(attempt.producer)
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

pub(in crate::gpu::native_pass) fn accept(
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
    drop(_timer);
    if accepted.is_some() {
        if let Some(reader) = attempt.reader {
            let _timer = PhaseTimer::start(Phase::Retire, reader.epoch);
            super::super::readers::retire(reader);
        }
    } else {
        let _ = SEAL_DROPS.fetch_update(Relaxed, Relaxed, |count| {
            (count >> 32 == attempt.epoch && count as u32 != u32::MAX).then(|| count + 1)
        });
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
        let Some(producer) = super::super::span::producer() else { lose(epoch); return; };
        let Some(frame) = frame() else { lose(epoch); return; };
        record(Recording {
            epoch, event: Event::Wait, object, generation, producer, frame,
            invocation: 0, cursor, site: 0, caller: 0, args: [label, value, mask, width],
        }, bytes);
    }
}

pub(in crate::gpu::native_pass) fn render(epoch: u64, label: &str, out: &mut String) {
    if let Some(book) = BOOK.get() { book.render(epoch, label, out); }
}
