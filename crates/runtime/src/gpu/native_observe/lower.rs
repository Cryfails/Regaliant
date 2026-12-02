use super::{code, detail, emit, scope, words, Scope, Tag, U};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

mod lifetime;
pub(in crate::gpu) use lifetime::{AttemptToken, SubmissionLease, bounded_submit_event, capacity_rows, init_submissions, packet_event, provision, queue_rows, snapshot_stop, submission_footprint};
const INPUT_LIMIT: usize = 64;
pub(super) const DESCRIPTOR_CAPACITY: usize = lifetime::DESCRIPTORS;

#[derive(Clone, Copy)]
pub(crate) struct SubmitEntry {
    pub(crate) base: u64,
    pub(crate) dw: u32,
    pub(crate) accepted: u64,
    seal: Option<super::span::Lease>,
}

impl SubmitEntry {
    const EMPTY: Self = Self { base: 0, dw: 0, accepted: U, seal: None };

    pub(crate) fn prepare(base: u64, dw: u32, accepted: u64) -> Self {
        let seal = if accepted == U { None } else { super::span::seal_submission(base, u64::from(dw) * 4) };
        Self { base, dw, accepted, seal }
    }
}

// Only this bounded prefix is observer storage. The renderer receives every accepted buffer.
pub(crate) struct SubmitEntries {
    data: [SubmitEntry; 64],
    len: usize,
    rejected: u64,
    truncated: bool,
}

impl SubmitEntries {
    pub(crate) fn new() -> Self {
        Self { data: [SubmitEntry::EMPTY; INPUT_LIMIT], len: 0, rejected: 0, truncated: false }
    }

    pub(crate) fn push(&mut self, entry: SubmitEntry) {
        self.rejected += u64::from(entry.accepted == U);
        if let Some(slot) = self.data.get_mut(self.len) {
            *slot = entry;
            self.len += 1;
        } else {
            if !self.truncated { super::definition_overflow(); }
            self.truncated = true;
        }
    }

    pub(crate) fn info(&self, api: u64) -> SubmitInfo<'_> {
        SubmitInfo { api, entries: self.entries(), truncated: self.truncated, rejected: self.rejected }
    }

    pub(crate) fn entries(&self) -> &[SubmitEntry] { &self.data[..self.len] }
}

#[derive(Clone, Copy)]
pub(crate) struct SubmitInfo<'a> {
    pub(crate) api: u64,
    pub(crate) rejected: u64,
    pub(crate) truncated: bool,
    pub(crate) entries: &'a [SubmitEntry],
}

#[derive(Clone, Copy)]
pub(in crate::gpu) struct Incoming {
    queue: u64,
    submission: u64,
    original_ordinal: u64,
    accepted_ordinal: u64,
    base: u64,
    bytes: u64,
    graphics_sequence: u64,
    seal: Option<super::span::Lease>,
}

impl Incoming {
    const EMPTY: Self = Self {
        queue: U, submission: U, original_ordinal: U, accepted_ordinal: U,
        base: U, bytes: U, graphics_sequence: U, seal: None,
    };
}

pub(in crate::gpu) fn submit_rows(queue: u32, index: u64, info: SubmitInfo<'_>, stamp: &super::SubmitStamp) {
    for (original, entry) in info.entries.iter().enumerate() {
        let disposition = if entry.accepted == U { code::disposition::REJECTED } else { code::disposition::ACCEPTED };
        stamp.row([queue.into(), index, original as u64, entry.accepted, entry.base, entry.dw.into(), info.api, disposition]);
    }
}

pub(crate) fn empty_submit(queue: u32, api: u64, disposition: u64) {
    if super::capture(super::group::LOWER) && disposition == code::disposition::REJECTED { bounded_submit_event(queue, 1); }
    if super::history(super::group::LOWER) && detail() {
        emit(Tag::Submit, 0, [queue.into(), U, U, U, U, U, api, disposition]);
    }
}

#[inline]
pub(in crate::gpu) fn graphics_sequence_at_enqueue() -> u64 {
    if super::enabled(super::group::LOWER) && crate::gpu::flightrec::measurement_on() {
        crate::gpu::flightrec::accepted_sequence()
    } else {
        U
    }
}

#[derive(Clone, Copy)]
pub(in crate::gpu) struct Origin {
    queue: u64,
    submit: u64,
    ordinal: u64,
    graphics_sequence: u64,
    shared_packet_sequence: Option<u64>,
    shared_epoch: u32,
    incoming: Option<Incoming>,
    demand: usize,
    enqueue_epoch: u32,
    seen_epoch: u32,
    invocation: u64,
    effective_bytes: u64,
    effective_start: u64,
    base: u64,
    root: u64,
    parent_packet: u64,
}

thread_local! {
    static ORIGIN: Cell<Option<Origin>> = const { Cell::new(None) };
    static SEQUENCE: Cell<u64> = const { Cell::new(0) };
}

static INVOCATIONS: AtomicU64 = AtomicU64::new(1);

pub(in crate::gpu) struct Invocation {
    previous: Option<Origin>,
    sequence: u64,
    _scope: Scope,
}

impl Drop for Invocation {
    fn drop(&mut self) {
        ORIGIN.with(|o| o.set(self.previous));
        SEQUENCE.with(|s| s.set(self.sequence));
    }
}

impl Origin {
    pub(in crate::gpu) fn queue(self) -> u64 { self.queue }

    pub(in crate::gpu) fn current() -> Option<Self> {
        ORIGIN.with(Cell::get)
    }

    pub(super) fn execution_flip(self) -> u64 {
        self.shared_packet_sequence.unwrap_or_else(Self::live_sequence)
    }

    pub(super) fn resolve_member(self, va: u64, bytes: u64) -> (u64, u64) {
        use super::population::{CARRY_IN_UNKNOWN, OPERANDS_UNVERIFIED};
        let Some(incoming) = self.incoming else { return (0, CARRY_IN_UNKNOWN); };
        let Some((end, extent)) = va.checked_add(bytes).zip(self.base.checked_add(self.effective_bytes)) else {
            return (0, 6);
        };
        if bytes == 0 || va < self.effective_start || end > extent || self.queue != incoming.queue
            || self.submit != incoming.submission || self.ordinal != incoming.accepted_ordinal
        {
            return (0, 6);
        }
        let Some(index) = incoming.seal else { return (0, 1); };
        let resolved = index.resolve(va, bytes);
        // The indexed span establishes candidate ownership. The execution
        // operand comparison is a separate source of proof.
        (u64::from(resolved.family), if resolved.reason == 0 { OPERANDS_UNVERIFIED } else { u64::from(resolved.reason) })
    }

    pub(in crate::gpu) fn pin(self) -> Option<SubmissionLease> { SubmissionLease::from_owned_origin(self.demand) }

    pub(in crate::gpu) fn member_source(self) -> (usize, u64, u64, u32) {
        let sequence = self.shared_packet_sequence.unwrap_or_else(Self::live_sequence);
        let epoch = if self.shared_epoch != 0 { self.shared_epoch } else { super::DETAIL_RECORD.load(Relaxed) };
        (self.demand, self.queue, sequence, epoch)
    }

    pub(in crate::gpu) fn missing_source() -> (usize, u64, u64, u32) {
        (lifetime::NO_DEMAND, U - 1, Self::live_sequence(), super::DETAIL_RECORD.load(Relaxed))
    }

    fn live_sequence() -> u64 {
        let raw = crate::gpu::flightrec::accepted_clock();
        if raw & 1 != 0 { U } else { raw / 2 }
    }

    pub(in crate::gpu) fn submission(queue: u32, lease: Option<&SubmissionLease>, incoming: Option<Incoming>, base: u64, dwords: u32, start: u64) -> Invocation {
        let (demand, enqueue_epoch, submit) = lease.map_or((lifetime::NO_DEMAND, 0, U), SubmissionLease::identity);
        Self {
            queue: queue.into(), submit, demand, enqueue_epoch, seen_epoch: 0,
            ordinal: incoming.map_or(U, |d| d.accepted_ordinal),
            graphics_sequence: incoming.map_or(U, |d| d.graphics_sequence),
            shared_packet_sequence: None, shared_epoch: 0, incoming, invocation: U, effective_bytes: 0,
            effective_start: start, base, root: 0, parent_packet: 0,
        }.invoke(base, u64::from(dwords) * 4, start, 0, 0)
    }

    pub(in crate::gpu) fn indirect(self, base: u64, dwords: u32, packet: u64) -> Invocation {
        self.invoke(base, u64::from(dwords) * 4, base, packet, packet)
    }

    fn packet_sequence(self) -> u64 {
        if self.queue == u64::from(crate::gpu::GFX) && crate::gpu::flightrec::measurement_on() {
            self.shared_packet_sequence.unwrap_or_else(crate::gpu::flightrec::accepted_sequence)
        } else {
            U
        }
    }

    pub(in crate::gpu) fn for_share(mut self) -> Self {
        self.shared_packet_sequence = Some(Self::live_sequence());
        self.shared_epoch = super::DETAIL_RECORD.load(Relaxed);
        self
    }

    pub(in crate::gpu) fn share(self, from: u64, to: u64, run: u64, part: usize) -> Invocation {
        let invocation = self.invoke(from, to.saturating_sub(from), from, self.root, self.parent_packet);
        let derived = Self::current().unwrap();
        if derived.root != 0 {
            words(derived.root, code::words::SHARE, &[self.root, self.base, run, part as u64]);
        }
        invocation
    }

    fn invoke(mut self, base: u64, bytes: u64, start: u64, parent: u64, parent_packet: u64) -> Invocation {
        self.seen_epoch = 0;
        self.base = base;
        self.parent_packet = parent_packet;
        self.invocation = INVOCATIONS.fetch_add(1, Relaxed);
        self.effective_bytes = bytes;
        self.effective_start = start;
        self.root = 0;
        if let Some(incoming) = self.incoming.filter(|d| detail() && d.queue == self.queue) {
            self.root = emit(Tag::Root, parent, [self.queue, self.submit, self.ordinal, self.base, self.effective_bytes, self.invocation, U, self.parent_packet]);
            if self.root != 0 {
                words(self.root, code::words::ORIGIN, &[
                    incoming.base, self.effective_start, self.graphics_sequence, incoming.original_ordinal, incoming.bytes,
                ]);
            }
        }
        Invocation {
            previous: ORIGIN.with(|o| o.replace(Some(self))),
            sequence: SEQUENCE.with(|s| s.replace(0)),
            _scope: scope(self.root),
        }
    }
}

pub(in crate::gpu) fn packet(va: u64, dw: u64, header: u64, kind: u64) -> u64 {
    let epoch = super::DETAIL_RECORD.load(Relaxed);
    if epoch != 0 {
        ORIGIN.with(|cell| {
            if let Some(mut origin) = cell.get() {
                if origin.seen_epoch != epoch {
                    origin.seen_epoch = epoch;
                    cell.set(Some(origin));
                    if origin.enqueue_epoch != epoch { packet_event(origin.queue as u32, if origin.incoming.is_some() { 6 } else { 7 }); }
                }
            }
        });
    }
    if !detail() && super::current() == 0 {
        return 0;
    }
    let origin = Origin::current();
    let (root, offset) = origin.map_or((0, U), |o| (o.root, va.checked_sub(o.base).unwrap_or(U)));
    let sequence = SEQUENCE.with(|s| {
        let next = s.get().saturating_add(1);
        s.set(next);
        next
    });
    let packet_sequence = origin.map_or(U, Origin::packet_sequence);
    let packet = emit(Tag::Packet, root, [va, offset, dw, header, U, packet_sequence, kind, sequence]);
    if root == 0 && packet != 0 {
        emit(Tag::Gap, packet, [code::gap::ROOT, va, kind, U, U, va, dw.saturating_mul(4), U]);
    }
    packet
}

pub(in crate::gpu) fn packet_disposition(parent: u64, kind: u64, disposition: u64) {
    if parent != 0 {
        emit(Tag::Outcome, parent, [kind, disposition, U, U, U, U, U, U]);
    }
}

/// Store the operands actually requested by the decoder, in read order.
/// The packet and index are kept even when the same operand is read twice.
pub(in crate::gpu) struct Operands {
    parent: u64,
    pending: Cell<[u64; 5]>,
    used: Cell<usize>,
    first: Cell<u64>,
    definition: Cell<u64>,
}

impl Operands {
    pub(in crate::gpu) fn new(parent: u64) -> Self {
        Self { parent, pending: Cell::new([U; 5]), used: Cell::new(0), first: Cell::new(0), definition: Cell::new(0) }
    }

    pub(in crate::gpu) fn read(&self, index: u64, value: u32) -> u32 {
        if self.parent != 0 {
            let mut pending = self.pending.get();
            let used = self.used.get();
            pending[used] = ((index & 0xffff_ffff) << 32) | u64::from(value);
            self.pending.set(pending);
            self.used.set(used + 1);
            if used == 4 {
                self.flush();
            }
        }
        value
    }

    fn flush(&self) {
        let used = self.used.replace(0);
        if used == 0 {
            return;
        }
        let _excluded = super::timing::exclude();
        let first = self.first.get();
        let pending = self.pending.replace([U; 5]);
        let mut row = [U; 8];
        row[..3].copy_from_slice(&[code::words::OPERANDS, first, used as u64]);
        row[3..].copy_from_slice(&pending);
        let parent = if first == 0 { self.parent } else { self.definition.get() };
        if parent != 0 {
            let id = emit(Tag::Words, parent, row);
            if first == 0 {
                self.definition.set(id);
            }
        }
        self.first.set(first + used as u64);
    }
}

impl Drop for Operands {
    fn drop(&mut self) {
        self.flush();
    }
}

#[cfg(test)]
mod origin_tests {
    use super::*;

    #[test]
    fn retained_submission_copy_keeps_original_identity_after_dequeue() {
        init_submissions();
        let entries = [
            SubmitEntry::EMPTY,
            SubmitEntry::prepare(0x20000, 96, 0),
        ];
        let lease = SubmissionLease::capture(0x50, 802, 101, Some(SubmitInfo { api: 0, entries: &entries, rejected: 1, truncated: false }), 1).unwrap();
        let held = lease.clone();
        drop(lease);
        assert!(held.incoming(0, 0x20004, 96).is_none());
        let incoming = held.incoming(0, 0x20000, 96).unwrap();
        assert_eq!((incoming.queue, incoming.submission, incoming.original_ordinal), (0x50, 802, 1));
        assert_eq!((incoming.accepted_ordinal, incoming.base, incoming.bytes, incoming.graphics_sequence), (0, 0x20000, 384, 101));
    }
}
