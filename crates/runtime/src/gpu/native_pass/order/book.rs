//! Fixed storage for a capture. All writer claims are bounded and nonwaiting.

use std::sync::OnceLock;

use super::*;

pub(super) static BOOK: OnceLock<Book> = OnceLock::new();
const SHARDS: usize = 16;
const SHARD_SHIFT: u32 = 24;
const INDEX_MASK: u64 = (1 << SHARD_SHIFT) - 1;
const DRAW: u64 = 1 << 63;
const WRITING: u64 = 1 << 63;
const CLOSED: u64 = 1 << 31;
const BUFFER_SLOTS: usize = 32768;
const WRITER_SLOTS: usize = 32768;
const DRAW_SLOTS: usize = 262144;
const OBJECT_SLOTS: usize = 32768;
const OBJECT_PROBES: usize = 12;

fn shard(value: u64) -> usize {
    ((value ^ (value >> 12)).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 60) as usize
}

pub(super) fn ticket_epoch(ticket: u64) -> u64 { (ticket & !DRAW) >> 32 }

fn slot_index(ticket: u64, size: usize) -> Option<usize> {
    let index = (ticket & INDEX_MASK).checked_sub(1)? as usize;
    let shard = ((ticket >> SHARD_SHIFT) as usize) & (SHARDS - 1);
    (index < size).then_some(shard * size + index)
}

#[derive(Default)]
#[repr(align(64))]
struct TicketCounter(AtomicU64);

struct Tickets {
    next: [TicketCounter; SHARDS],
    per_shard: usize,
}

impl Tickets {
    fn new(capacity: usize) -> Self {
        Self { next: Default::default(), per_shard: capacity / SHARDS }
    }

    fn arm(&self, epoch: u64) {
        for next in &self.next { next.0.store(epoch << 32, Release); }
    }

    fn reserve(&self, epoch: u64, shard: usize) -> Option<u64> {
        let next = self.next[shard].0.fetch_update(Relaxed, Relaxed, |word| {
            (word >> 32 == epoch && (word as u32 as usize) < self.per_shard).then_some(word + 1)
        }).ok()?;
        Some((next | ((shard as u64) << SHARD_SHIFT)) + 1)
    }

    fn visit(&self, epoch: u64, mut visit: impl FnMut(u64)) {
        for (shard, next) in self.next.iter().enumerate() {
            let next = next.0.load(Acquire);
            if next >> 32 != epoch { continue; }
            let base = epoch << 32 | (shard as u64) << SHARD_SHIFT;
            for index in 1..=(next as u32 as usize).min(self.per_shard) {
                visit(base | index as u64);
            }
        }
    }
}

struct Record<const N: usize> {
    ticket: AtomicU64,
    words: [AtomicU64; N],
}

impl<const N: usize> Default for Record<N> {
    fn default() -> Self {
        Self { ticket: AtomicU64::new(0), words: [const { AtomicU64::new(0) }; N] }
    }
}

impl<const N: usize> Record<N> {
    fn publish(&self, ticket: u64, words: [u64; N], init: impl FnOnce()) -> Option<bool> {
        let old = self.ticket.load(Relaxed);
        if old >= ticket { return None; }
        // A stale callback can outlive an arm. Never overwrite its unfinished
        // publication, and never let it publish over a later arm's record.
        self.ticket.compare_exchange(old, ticket | WRITING, Acquire, Relaxed).ok()?;
        init();
        for (word, value) in self.words.iter().zip(words) {
            word.store(value, Release);
        }
        self.ticket.store(ticket, Release);
        Some(old == 0)
    }

    fn get(&self, ticket: u64) -> Option<[u64; N]> {
        if self.ticket.load(Acquire) != ticket { return None; }
        let words = self.words.each_ref().map(|word| word.load(Acquire));
        (self.ticket.load(Acquire) == ticket).then_some(words)
    }
}

#[derive(Default)]
struct Buffer {
    geometry: Record<4>,
    state: AtomicU64,
    published: AtomicU64,
    position: AtomicU64,
    route: Record<1>,
    accepted: Record<3>,
    repeated: AtomicU64,
    refused: AtomicU64,
}

#[derive(Default)]
struct Occurrence {
    value: Record<10>,
    joined: AtomicU64,
}

struct Log {
    tickets: Tickets,
    records: Box<[Occurrence]>,
    occupied: AtomicU64,
}

impl Log {
    fn new(capacity: usize) -> Self {
        Self { tickets: Tickets::new(capacity), records: slots(capacity), occupied: AtomicU64::new(0) }
    }

    fn get(&self, ticket: u64) -> Option<&Occurrence> {
        self.records.get(slot_index(ticket, self.tickets.per_shard)?)
    }

    fn visit(&self, epoch: u64, visit: impl FnMut(u64)) {
        self.tickets.visit(epoch, visit);
    }
}

#[derive(Default)]
struct Object {
    address: AtomicU64,
    generation: AtomicU64,
}

pub(super) struct Book {
    objects: Box<[Object]>,
    buffer_tickets: Tickets,
    buffers: Box<[Buffer]>,
    occupied: AtomicU64,
    writers: Log,
    draws: Log,
    pub(super) loss: AtomicU64,
    dropped: AtomicU64,
    rejected: [AtomicU64; 3],
    repeated: [AtomicU64; 3],
}

fn slots<T: Default>(capacity: usize) -> Box<[T]> {
    (0..capacity).map(|_| T::default()).collect()
}

impl Book {
    pub(super) fn new() -> Self {
        Self::with_limits(BUFFER_SLOTS, WRITER_SLOTS, DRAW_SLOTS, OBJECT_SLOTS)
    }

    fn with_limits(buffers: usize, writers: usize, draws: usize, objects: usize) -> Self {
        Self {
            objects: slots(objects),
            buffer_tickets: Tickets::new(buffers),
            buffers: slots(buffers),
            occupied: AtomicU64::new(0),
            writers: Log::new(writers),
            draws: Log::new(draws),
            loss: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            rejected: Default::default(),
            repeated: Default::default(),
        }
    }

    pub(super) fn memory_usage(&self) -> super::super::memory::Usage {
        let entries = [&self.occupied, &self.draws.occupied, &self.writers.occupied]
            .into_iter().map(|counter| counter.load(Relaxed) as usize).sum();
        let bytes = size_of_val(self) + size_of_val(&*self.objects) + size_of_val(&*self.buffers)
            + size_of_val(&*self.writers.records) + size_of_val(&*self.draws.records);
        super::super::memory::Usage::new(entries, bytes)
    }

    pub(super) fn arm(&self, epoch: u64) {
        self.buffer_tickets.arm(epoch);
        self.writers.tickets.arm(epoch);
        self.draws.tickets.arm(epoch);
        self.dropped.store(epoch << 32, Relaxed);
        for count in self.rejected.iter().chain(self.repeated.iter()) {
            count.store(epoch << 32, Relaxed);
        }
    }

    pub(super) fn drop_event(&self, epoch: u64) {
        self.loss.fetch_max(epoch, Relaxed);
        increment(&self.dropped, epoch);
    }

    fn object(&self, address: u64, claim: bool) -> Option<&Object> {
        if address == 0 { return None; }
        let mask = self.objects.len() - 1;
        let first = (address ^ (address >> 19)).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 15;
        for step in 0..OBJECT_PROBES {
            let object = &self.objects[(first as usize + step) & mask];
            let stored = object.address.load(Acquire);
            if stored == address { return Some(object); }
            if stored == 0 {
                if !claim { return None; }
                match object.address.compare_exchange(0, address, Acquire, Relaxed) {
                    Ok(_) => return Some(object),
                    Err(other) if other == address => return Some(object),
                    Err(_) => {}
                }
            }
        }
        None
    }

    fn buffer(&self, generation: u64) -> Option<&Buffer> {
        self.buffers.get(slot_index(generation, self.buffer_tickets.per_shard)?)
    }

    pub(super) fn construct(&self, epoch: u64, address: u64, base: u64, end: u64, mapping: u64) -> Option<()> {
        let object = self.object(address, true)?;
        // Invalidate the previous life even if the arena cannot hold this one.
        let old = object.generation.load(Acquire);
        if ticket_epoch(old) > epoch { return None; }
        object.generation.compare_exchange(old, 0, Release, Relaxed).ok()?;
        if base == 0 || (address | base | end) & 3 != 0 || end <= base || end - base > 1 << 30 {
            return None;
        }
        let generation = self.buffer_tickets.reserve(epoch, shard(address))?;
        let buffer = self.buffer(generation)?;
        let vacant = buffer.geometry.publish(generation, [address, base, end, mapping], || {
            buffer.state.store(epoch << 32, Relaxed);
            buffer.published.store(epoch << 32, Relaxed);
            buffer.position.store(epoch << 32, Relaxed);
        })?;
        if vacant { self.occupied.fetch_add(1, Relaxed); }
        object.generation.compare_exchange(0, generation, Release, Relaxed).ok()?;
        Some(())
    }

    pub(super) fn current(&self, epoch: u64, address: u64) -> Option<(u64, u64, u64)> {
        let generation = self.object(address, false)?.generation.load(Acquire);
        if ticket_epoch(generation) != epoch { return None; }
        let [object, base, end, _] = self.buffer(generation)?.geometry.get(generation)?;
        (object == address).then_some((generation, base, end))
    }

    pub(super) fn mapping(&self, generation: u64) -> Option<u64> {
        self.buffer(generation)?.geometry.get(generation).map(|words| words[3])
    }

    pub(super) fn invalidate(&self, epoch: u64, address: u64) {
        if let Some(object) = self.object(address, false) {
            let old = object.generation.load(Acquire);
            if ticket_epoch(old) == epoch {
                let _ = object.generation.compare_exchange(old, 0, Release, Relaxed);
                self.drop_event(epoch);
            }
        }
    }

    pub(super) fn append(&self, event: Recording, width: u32) -> Option<Token> {
        let Recording { epoch, object, generation, event: kind, producer, frame, invocation, cursor, site, caller, args } = event;
        let buffer = self.buffer(generation)?;
        let [address, base, end, _] = buffer.geometry.get(generation)?;
        let stop = cursor.checked_add(u64::from(width))?;
        if address != object || cursor < base || stop > end || cursor & 3 != 0 {
            return None;
        }
        // The CAS establishes that this append preceded the submit cut.
        // No two recorders contend unless they write the same live buffer.
        let state = buffer.state.load(Acquire);
        if state >> 31 != epoch << 1 { return None; }
        let next = state.checked_add(1)?;
        if next & CLOSED != 0 { return None; }
        buffer.state.compare_exchange(state, next, Release, Relaxed).ok()?;
        let previous = buffer.position.load(Acquire);
        if previous >> 32 != epoch || cursor - base < u64::from(previous as u32) {
            return None;
        }
        let position = epoch << 32 | (stop - base);
        buffer.position.compare_exchange(previous, position, Release, Relaxed).ok()?;
        let draw = kind == Event::Draw;
        let log = if draw { &self.draws } else { &self.writers };
        let ticket = log.tickets.reserve(epoch, shard(object))?;
        let [a, b, c, d] = args;
        let header = u64::from(frame) << 32 | u64::from(width) << 8 | kind as u64;
        let sites = u64::from(caller) << 32 | u64::from(site as u32);
        let vacant = log.get(ticket)?.value.publish(
            ticket, [generation, producer, invocation, cursor, header, sites, a, b, c, d], || {},
        )?;
        if vacant { log.occupied.fetch_add(1, Relaxed); }
        buffer.published.compare_exchange(state, next, Release, Relaxed).ok()?;
        Some(Token(ticket | if draw { DRAW } else { 0 }))
    }

    pub(super) fn close(&self, epoch: u64, generation: u64, route: Route) -> Option<()> {
        let buffer = self.buffer(generation)?;
        let state = buffer.state.load(Acquire);
        if state >> 32 != epoch { return None; }
        if state & CLOSED != 0 {
            buffer.repeated.fetch_max(generation, Relaxed);
            increment(&self.repeated[route as usize], epoch);
            return None;
        }
        if buffer.state.compare_exchange(state, state | CLOSED, Acquire, Relaxed).is_err() {
            self.drop_event(epoch);
            return None;
        }
        buffer.route.publish(generation, [route as u64], || {})?;
        if buffer.published.load(Acquire) != state {
            buffer.refused.fetch_max(generation, Relaxed);
            self.reject(epoch, route);
            self.drop_event(epoch);
            return None;
        }
        Some(())
    }

    pub(super) fn reject(&self, epoch: u64, route: Route) {
        increment(&self.rejected[route as usize], epoch);
    }

    pub(super) fn accept(&self, generation: u64, route: Route, entry: Entry) -> Option<Accepted> {
        let epoch = ticket_epoch(generation);
        let buffer = self.buffer(generation)?;
        let [address, base, end, _] = buffer.geometry.get(generation)?;
        let range = entry.bytes()?;
        let expected = buffer.state.load(Acquire) & !CLOSED;
        if buffer.refused.load(Acquire) >= generation || buffer.published.load(Acquire) != expected
            || !route.matches_queue(entry.queue) || entry.sequence == 0
            || entry.original != 0 || entry.ordinal != 0
            || range.start != base || range.end > end
            || self.current(epoch, address)?.0 != generation
            || buffer.route.get(generation)? != [route as u64]
        {
            return None;
        }
        buffer.accepted.publish(generation, [
            entry.sequence, u64::from(entry.queue), u64::from(entry.words),
        ], || {})?;
        Some(Accepted { entry, generation })
    }

    fn read_occurrence(&self, token: Token) -> Option<(Recording, u32)> {
        let ticket = token.0 & !DRAW;
        let log = if token.0 & DRAW != 0 { &self.draws } else { &self.writers };
        let [generation, producer, invocation, cursor, header, site, a, b, c, d] =
            log.get(ticket)?.value.get(ticket)?;
        let [object, _, _, _] = self.buffer(generation)?.geometry.get(generation)?;
        let event = Event::decode(header & 0xff)?;
        let frame = (header >> 32) as u32;
        let width = (header as u32) >> 8;
        Some((Recording {
            epoch: ticket_epoch(ticket), event, object, generation,
            producer, frame, invocation, cursor, site: u64::from(site as u32), caller: (site >> 32) as u32, args: [a, b, c, d],
        }, width))
    }

    pub(super) fn visit(&self, epoch: u64, draws: bool, mut visit: impl FnMut(Token)) {
        let (log, flag) = if draws { (&self.draws, DRAW) } else { (&self.writers, 0) };
        log.visit(epoch, |ticket| visit(Token(ticket | flag)));
    }

    pub(super) fn recording(&self, token: Token) -> Option<Recording> {
        self.read_occurrence(token).map(|(record, _)| record)
    }

    pub(super) fn receipt(&self, token: Token) -> Option<Receipt> {
        let (recording, width) = self.read_occurrence(token)?;
        let key = self.position(recording.object, recording.generation, recording.cursor, width)?;
        Some(Receipt { token, recording, key })
    }

    pub(super) fn position_at_offset(&self, object: u64, generation: u64, offset: u64) -> Option<Key> {
        let [_, base, _, _] = self.buffer(generation)?.geometry.get(generation)?;
        self.position(object, generation, base.checked_add(offset)?, 0)
    }

    fn position(&self, expected: u64, generation: u64, cursor: u64, width: u32) -> Option<Key> {
        let buffer = self.buffer(generation)?;
        let [object, base, _, _] = buffer.geometry.get(generation)?;
        let [route] = buffer.route.get(generation)?;
        let [sequence, queue, words] = buffer.accepted.get(generation)?;
        let entry = Entry { queue: queue as u32, sequence, original: 0, ordinal: 0, base, words: words as u32 };
        let range = entry.bytes()?;
        let position = u32::try_from(cursor.checked_sub(base)?).ok()?;
        if object != expected || !range.contains(&cursor) || cursor & 3 != 0
            || cursor.checked_add(u64::from(width))? > range.end
        {
            return None;
        }
        Some(Key { epoch: ticket_epoch(generation), route: Route::decode(route)?, entry, position })
    }

    pub(super) fn joined(&self, token: Token) {
        let ticket = token.0 & !DRAW;
        let log = if token.0 & DRAW != 0 { &self.draws } else { &self.writers };
        if let Some(slot) = log.get(ticket) {
            if slot.value.ticket.load(Acquire) == ticket {
                slot.joined.fetch_max(ticket, Relaxed);
            }
        }
    }

    pub(super) fn render(&self, epoch: u64, label: &str, out: &mut String) {
        use std::fmt::Write;
        let mut counts = [[[0u64; 7]; 2]; 4];
        for (kind, log) in [&self.writers, &self.draws].into_iter().enumerate() {
            log.visit(epoch, |ticket| {
                let token = Token(ticket | if kind == 1 { DRAW } else { 0 });
                let Some(recording) = self.recording(token) else { return };
                if kind == 0 && !matches!(recording.event, Event::Copy | Event::Clear) { return; }
                let Some(buffer) = self.buffer(recording.generation) else { return };
                let route = buffer.route.get(recording.generation).map_or(3, |[route]| route as usize);
                let [recorded, keyed, accepted, joined, repeated, rejected, ambiguous] = &mut counts[route][kind];
                *recorded += 1;
                if buffer.accepted.get(recording.generation).is_some() {
                    *keyed += 1;
                    if self.receipt(token).is_some() {
                        *accepted += 1;
                        if log.get(ticket).is_some_and(|slot| slot.joined.load(Relaxed) == ticket) {
                            *joined += 1;
                        }
                    } else {
                        *ambiguous += 1;
                    }
                } else if route == 3 {
                    *ambiguous += 1;
                } else {
                    *rejected += 1;
                }
                *repeated += u64::from(buffer.repeated.load(Relaxed) == recording.generation);
            });
        }
        for (route, tallies) in counts.into_iter().enumerate() {
            let name = Route::ALL.get(route).map_or("unbound", |route| route.name());
            for (kind, [recorded, keyed, accepted, joined, repeated, rejected, ambiguous]) in ["copy", "draw"].into_iter().zip(tallies) {
                let _ = writeln!(out, "NPASS ORDER label={label} route={name} kind={kind} recorded={recorded} keyed={keyed} accepted={accepted} joined={joined} repeated={repeated} rejected={rejected} ambiguous={ambiguous}");
            }
            if route < Route::ALL.len() {
                let rejected = count(&self.rejected[route], epoch);
                let repeated = count(&self.repeated[route], epoch);
                let _ = writeln!(out, "NPASS ORDER_SUBMIT label={label} route={name} rejected={rejected} repeated={repeated}");
            }
        }
        let dropped = count(&self.dropped, epoch);
        let _ = writeln!(out, "NPASS ORDER_LOSS label={label} dropped={dropped} scope=armed_window");
    }
}

fn increment(cell: &AtomicU64, epoch: u64) {
    let _ = cell.fetch_update(Relaxed, Relaxed, |prior| {
        (prior >> 32 == epoch && prior as u32 != u32::MAX).then(|| prior + 1)
    });
}

fn count(cell: &AtomicU64, epoch: u64) -> u32 {
    let value = cell.load(Relaxed);
    if value >> 32 == epoch { value as u32 } else { 0 }
}


#[cfg(test)]
pub(in crate::gpu::native_pass) fn accepted_fixture(offset: u32) -> Receipt {
    let book = Book::with_limits(64, 64, 64, 64);
    let (epoch, object, base) = (7, 0x20000, 0x40000);
    book.arm(epoch);
    book.construct(epoch, object, base, base + 0x100, 0).unwrap();
    let generation = book.current(epoch, object).unwrap().0;
    let token = book.append(Recording {
        epoch, event: Event::Draw, object, generation, producer: 1, frame: 3,
        invocation: 1, cursor: base + u64::from(offset), site: 0, caller: 0, args: [0; 4],
    }, 20).unwrap();
    book.close(epoch, generation, Route::OrdinaryDcb).unwrap();
    book.accept(generation, Route::OrdinaryDcb, Entry {
        queue: crate::gpu::GFX, sequence: 20, original: 0, ordinal: 0, base, words: 64,
    }).unwrap();
    book.receipt(token).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    const EPOCH: u64 = 7;
    const OBJECT: u64 = 0x20000;
    const BASE: u64 = 0x40000;

    fn book() -> Book {
        let book = Book::with_limits(64, 64, 64, 64);
        book.arm(EPOCH);
        book
    }

    fn event(book: &Book, object: u64, producer: u64, cursor: u64, event: Event) -> Recording {
        let generation = book.current(EPOCH, object).unwrap().0;
        Recording {
            epoch: EPOCH, event, object, generation, producer, frame: 3,
            invocation: 9, cursor, site: 0, caller: 0, args: [0; 4],
        }
    }

    fn entry(queue: u32, sequence: u64, base: u64) -> Entry {
        Entry { queue, sequence, original: 0, ordinal: 0, base, words: 64 }
    }

    fn copy(key: Key, dest: u64, src: u64, bytes: u64) -> CopyRange {
        CopyRange { key, destination: dest, source: src, bytes }
    }

    #[test]
    fn fork_preserves_one_buffer_order_between_producers() {
        let book = book();
        book.construct(EPOCH, OBJECT, BASE, BASE + 0x1000, 0).unwrap();
        let first = book.append(event(&book, OBJECT, 1, BASE + 4, Event::Copy), 20).unwrap();
        book.append(event(&book, OBJECT, 1, BASE + 28, Event::Fork), 0).unwrap();
        let draw = book.append(event(&book, OBJECT, 2, BASE + 32, Event::Draw), 20).unwrap();
        let later = book.append(event(&book, OBJECT, 2, BASE + 64, Event::Copy), 20).unwrap();
        let generation = book.current(EPOCH, OBJECT).unwrap().0;
        book.close(EPOCH, generation, Route::OrdinaryDcb).unwrap();
        let accepted = book.accept(generation, Route::OrdinaryDcb, entry(crate::gpu::GFX, 11, BASE)).unwrap();

        let first = book.receipt(first).unwrap().key;
        let draw = book.receipt(draw).unwrap();
        let later = book.receipt(later).unwrap().key;
        assert_eq!(draw.recording.producer, 2);
        assert_eq!((draw.key.n(), draw.key.s(), draw.key.route()), (11, 32, Route::OrdinaryDcb));
        assert!(first.earlier_than(draw.key) && draw.key.earlier_than(later));
        assert!(accepted.occurrence(0, BASE, false).is_some());
        assert!(accepted.occurrence(0, BASE, true).is_none());
        assert!(accepted.occurrence(0, BASE + 4, false).is_none());
        assert!(accepted.occurrence(1, BASE, false).is_none());
        let mut out = [CopySlice { key: first, destination: 0, source: 0, bytes: 0 }; 3];
        assert_eq!(resolve_copies(draw.key, 100..108, &[copy(later, 100, 500, 8), copy(first, 100, 700, 8)], &[], &mut out), Ok(1));
        assert_eq!(out[0].source, 700);
    }

    #[test]
    fn same_address_reuse_rejection_and_retry_are_distinct() {
        let book = book();
        book.construct(EPOCH, OBJECT, BASE, BASE + 0x1000, 0).unwrap();
        let old = book.append(event(&book, OBJECT, 1, BASE + 4, Event::Draw), 20).unwrap();
        let prior = book.current(EPOCH, OBJECT).unwrap().0;
        book.close(EPOCH, prior, Route::OrdinaryDcb).unwrap();
        assert!(book.accept(prior, Route::OrdinaryDcb, entry(crate::gpu::GFX, 8, BASE + 4)).is_none());
        assert!(book.receipt(old).is_none());
        assert!(book.close(EPOCH, prior, Route::OrdinaryDcb).is_none());

        book.construct(EPOCH, OBJECT, BASE, BASE + 0x1000, 0).unwrap();
        let fresh = book.append(event(&book, OBJECT, 1, BASE + 4, Event::Draw), 20).unwrap();
        assert_ne!(book.recording(old).unwrap().generation, book.recording(fresh).unwrap().generation);
        let generation = book.current(EPOCH, OBJECT).unwrap().0;
        book.close(EPOCH, generation, Route::FinalDcb).unwrap();
        assert!(book.accept(prior, Route::OrdinaryDcb, entry(crate::gpu::GFX, 8, BASE)).is_none());
        assert!(book.accept(generation, Route::FinalDcb, entry(crate::gpu::GFX, 9, BASE)).is_some());
        assert!(book.receipt(old).is_none());
        assert!(book.accept(generation, Route::FinalDcb, entry(crate::gpu::GFX, 10, BASE)).is_none());

        book.construct(EPOCH, OBJECT, BASE, BASE + 0x1000, 0).unwrap();
        assert_eq!(book.receipt(fresh).unwrap().key.route(), Route::FinalDcb);
        assert_eq!(book.receipt(fresh).unwrap().key.n(), 9);
    }

    #[test]
    fn bounds_wrong_queue_and_stale_epoch_fail_closed() {
        let book = book();
        book.construct(EPOCH, OBJECT, BASE, BASE + 0x1000, 0).unwrap();
        let live = event(&book, OBJECT, 1, BASE + 250, Event::Draw);
        assert!(book.append(live, 20).is_none()); // unaligned
        let token = book.append(Recording { cursor: BASE + 248, ..live }, 20).unwrap();
        book.close(EPOCH, live.generation, Route::Acb).unwrap();
        assert!(book.append(Recording { cursor: BASE + 4, ..live }, 20).is_none());
        assert!(book.accept(live.generation, Route::Acb, entry(crate::gpu::GFX, 1, BASE)).is_none());
        book.accept(live.generation, Route::Acb, entry(0x30, 1, BASE)).unwrap();
        assert!(book.receipt(token).is_none()); // complete command must fit
        book.arm(EPOCH + 1);
        book.construct(EPOCH + 1, OBJECT, BASE, BASE + 0x1000, 0).unwrap();
        assert!(book.append(live, 20).is_none());
    }

    fn key(queue: u32, position: u32) -> Key {
        Key {
            epoch: EPOCH, entry: entry(queue, 11, BASE), position,
            route: if queue == crate::gpu::GFX { Route::FinalDcb } else { Route::Acb },
        }
    }

    #[test]
    fn a_rewind_or_an_unpublished_event_refuses_the_entire_cut() {
        let book = book();
        book.construct(EPOCH, OBJECT, BASE, BASE + 0x1000, 0).unwrap();
        let first = event(&book, OBJECT, 1, BASE + 24, Event::Draw);
        let token = book.append(first, 20).unwrap();
        assert!(book.append(Recording { cursor: BASE + 20, ..first }, 20).is_none());
        assert!(book.close(EPOCH, first.generation, Route::OrdinaryDcb).is_none());
        let buffer = book.buffer(first.generation).unwrap();
        // Simulate the delayed publication catching up after the close.
        buffer.published.store((EPOCH << 32) | 2, Release);
        assert!(book.accept(first.generation, Route::OrdinaryDcb, entry(crate::gpu::GFX, 1, BASE)).is_none());
        assert!(book.receipt(token).is_none());
    }

    #[test]
    fn partial_overwrites_are_resolved_by_byte_range() {
        let queue = crate::gpu::GFX;
        let first = key(queue, 4);
        let later = key(queue, 12);
        let draw = key(queue, 20);
        let mut out = [CopySlice { key: first, destination: 0, source: 0, bytes: 0 }; 3];
        let copies = [copy(first, 100, 500, 16), copy(later, 104, 700, 8)];
        assert_eq!(resolve_copies(draw, 100..116, &copies, &[], &mut out), Ok(3));
        assert_eq!(out.map(|part| (part.destination, part.source, part.bytes)),
            [(100, 500, 4), (104, 700, 8), (112, 512, 4)]);
        assert_eq!(resolve_copies(draw, 99..116, &copies, &[], &mut out), Err(ResolveError::Gap));
        assert_eq!(resolve_copies(draw, 100..116, &copies, &[], &mut out[..2]), Err(ResolveError::Full));
    }

    #[test]
    fn cross_queue_order_requires_the_matching_label_edge() {
        let book = book();
        book.construct(EPOCH, OBJECT, BASE, BASE + 0x1000, 0).unwrap();
        let cf = book.append(event(&book, OBJECT, 1, BASE + 4, Event::Copy), 20).unwrap();
        let signal = book.append(Recording { args: [0x8000, 1, u64::MAX, 8], ..event(&book, OBJECT, 1, BASE + 32, Event::Signal) }, 24).unwrap();
        let generation = book.current(EPOCH, OBJECT).unwrap().0;
        book.close(EPOCH, generation, Route::Acb).unwrap();
        book.accept(generation, Route::Acb, entry(0x20, 11, BASE)).unwrap();

        book.construct(EPOCH, OBJECT + 8, BASE + 0x1000, BASE + 0x2000, 0).unwrap();
        let object = OBJECT + 8;
        let wait = book.append(Recording { args: [0x8000, 1, u64::from(u32::MAX), 4], ..event(&book, object, 2, BASE + 0x1010, Event::Wait) }, 28).unwrap();
        let draw = book.append(event(&book, object, 2, BASE + 0x1040, Event::Draw), 20).unwrap();
        let generation = book.current(EPOCH, object).unwrap().0;
        book.close(EPOCH, generation, Route::FinalDcb).unwrap();
        book.accept(generation, Route::FinalDcb, entry(crate::gpu::GFX, 11, BASE + 0x1000)).unwrap();

        let from = book.receipt(cf).unwrap().key;
        let draw = book.receipt(draw).unwrap().key;
        let signal = book.receipt(signal).unwrap();
        let wait = book.receipt(wait).unwrap();
        let edge = QueueEdge::from_proved_label(signal, wait).unwrap();
        let copies = [copy(from, 100, 500, 4)];
        let mut out = [CopySlice { key: from, destination: 0, source: 0, bytes: 0 }];
        assert!(!from.earlier_than(draw));
        assert_eq!(resolve_copies(draw, 100..104, &copies, &[], &mut out), Err(ResolveError::Ambiguous));
        assert_eq!(resolve_copies(draw, 100..104, &copies, &[edge], &mut out), Ok(1));
        assert_eq!(out[0].source, 500);
        let unmatched = Receipt { recording: Recording { args: [0x9000, 1, u64::MAX, 8], ..signal.recording }, ..signal };
        assert!(QueueEdge::from_proved_label(unmatched, wait).is_none());
    }
}
