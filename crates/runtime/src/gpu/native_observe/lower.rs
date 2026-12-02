use super::{code, detail, emit, scope, words, Scope, Tag, U};
use std::cell::{Cell, UnsafeCell};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};

#[derive(Clone, Copy)]
pub(crate) struct SubmitEntry {
    pub(crate) base: u64,
    pub(crate) dw: u32,
    pub(crate) accepted: u64,
}

// Only this bounded prefix is observer storage. The renderer receives every accepted buffer.
pub(crate) struct SubmitEntries {
    data: [SubmitEntry; 64],
    len: usize,
}

impl SubmitEntries {
    pub(crate) fn new() -> Self {
        Self { data: [SubmitEntry { base: 0, dw: 0, accepted: U }; 64], len: 0 }
    }

    pub(crate) fn push(&mut self, entry: SubmitEntry) {
        if let Some(slot) = self.data.get_mut(self.len) {
            *slot = entry;
            self.len += 1;
        } else {
            super::definition_overflow();
        }
    }

    pub(crate) fn entries(&self) -> &[SubmitEntry] { &self.data[..self.len] }
}

#[derive(Clone, Copy)]
pub(crate) struct SubmitInfo<'a> {
    pub(crate) api: u64,
    pub(crate) entries: &'a [SubmitEntry],
}

pub(super) const SUBMISSION_SLOTS: usize = 512;
const MAX_BUFFERS: usize = 64;

#[derive(Clone, Copy)]
pub(in crate::gpu) struct Incoming {
    queue: u64,
    submission: u64,
    original_ordinal: u64,
    accepted_ordinal: u64,
    base: u64,
    bytes: u64,
    graphics_sequence: u64,
}

impl Incoming {
    const EMPTY: Self = Self {
        queue: U, submission: U, original_ordinal: U, accepted_ordinal: U,
        base: U, bytes: U, graphics_sequence: U,
    };
}

struct SubmissionSlot {
    refs: AtomicUsize,
    buffers: UnsafeCell<[Incoming; MAX_BUFFERS]>,
}

// Claim and reuse pair through refs. Data is immutable while any lease exists.
unsafe impl Sync for SubmissionSlot {}

struct Submissions {
    slots: Box<[SubmissionSlot]>,
    drops: AtomicU64,
}

static SUBMISSIONS: OnceLock<Submissions> = OnceLock::new();

pub(super) fn init_submissions() {
    SUBMISSIONS.get_or_init(|| Submissions {
        slots: (0..SUBMISSION_SLOTS).map(|_| SubmissionSlot {
            refs: AtomicUsize::new(0), buffers: UnsafeCell::new([Incoming::EMPTY; MAX_BUFFERS]),
        }).collect(),
        drops: AtomicU64::new(0),
    });
}

pub(super) fn submission_footprint() -> [u64; 3] {
    [
        SUBMISSION_SLOTS as u64,
        (SUBMISSION_SLOTS * std::mem::size_of::<SubmissionSlot>()) as u64,
        SUBMISSIONS.get().map_or(0, |s| s.drops.load(Relaxed)),
    ]
}

pub(in crate::gpu) struct SubmissionLease(&'static SubmissionSlot);

impl Clone for SubmissionLease {
    fn clone(&self) -> Self {
        self.0.refs.fetch_add(1, Relaxed);
        Self(self.0)
    }
}

impl Drop for SubmissionLease {
    fn drop(&mut self) {
        self.0.refs.fetch_sub(1, Release);
    }
}

impl SubmissionLease {
    pub(in crate::gpu) fn capture(queue: u32, submission: u64, sequence: u64, info: Option<SubmitInfo<'_>>, count: usize) -> Option<Self> {
        let s = SUBMISSIONS.get()?;
        let Some(info) = info.filter(|_| count <= MAX_BUFFERS && count != 0) else {
            if count != 0 {
                s.drops.fetch_add(1, Relaxed);
            }
            return None;
        };
        let index = (submission.wrapping_add(u64::from(queue).wrapping_mul(131)) as usize) % s.slots.len();
        let slot = &s.slots[index];
        if slot.refs.compare_exchange(0, 1, Acquire, Relaxed).is_err() {
            s.drops.fetch_add(1, Relaxed);
            return None;
        }
        let lease = Self(slot);
        let dest = unsafe { &mut *slot.buffers.get() };
        dest[..count].fill(Incoming::EMPTY);
        for (original, e) in info.entries.iter().enumerate().filter(|(_, e)| e.accepted != U) {
            let Some(d) = dest[..count].get_mut(e.accepted as usize).filter(|d| d.submission == U) else {
                s.drops.fetch_add(1, Relaxed);
                return None;
            };
            *d = Incoming {
                queue: queue.into(), submission, original_ordinal: original as u64, accepted_ordinal: e.accepted,
                base: e.base, bytes: u64::from(e.dw) * 4, graphics_sequence: sequence,
            };
        }
        if dest[..count].iter().any(|d| d.submission == U) {
            s.drops.fetch_add(1, Relaxed);
            return None;
        }
        Some(lease)
    }

    pub(in crate::gpu) fn incoming(&self, ordinal: usize, base: u64, dw: u32) -> Option<Incoming> {
        let packets = unsafe { &*self.0.buffers.get() };
        packets.get(ordinal).copied().filter(|d| {
            d.accepted_ordinal == ordinal as u64 && d.base == base && d.bytes == u64::from(dw) * 4
        })
    }
}

pub(in crate::gpu) fn submit_rows(queue: u32, index: u64, info: SubmitInfo<'_>, stamp: &super::SubmitStamp) {
    for (original, entry) in info.entries.iter().enumerate() {
        let disposition = if entry.accepted == U { code::disposition::REJECTED } else { code::disposition::ACCEPTED };
        stamp.row([queue.into(), index, original as u64, entry.accepted, entry.base, entry.dw.into(), info.api, disposition]);
    }
}

pub(crate) fn empty_submit(queue: u32, api: u64, disposition: u64) {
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
    shared_clock: Option<u64>,
    incoming: Option<Incoming>,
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

    pub(super) fn resolve_member(self, _va: u64, _bytes: u64) -> (u64, u64) {
        (0, if self.incoming.is_some() { 1 } else { super::population::CARRY_IN_UNKNOWN })
    }

    pub(in crate::gpu) fn current() -> Option<Self> {
        ORIGIN.with(Cell::get)
    }

    pub(in crate::gpu) fn submission(queue: u32, incoming: Option<Incoming>, base: u64, dwords: u32, start: u64) -> Invocation {
        Self {
            queue: queue.into(), submit: incoming.map_or(U, |d| d.submission),
            ordinal: incoming.map_or(U, |d| d.accepted_ordinal),
            graphics_sequence: incoming.map_or(U, |d| d.graphics_sequence),
            shared_packet_sequence: None, shared_clock: None, incoming, invocation: U, effective_bytes: 0,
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
        let raw = crate::gpu::flightrec::accepted_clock();
        self.shared_packet_sequence = Some(if self.queue == u64::from(crate::gpu::GFX) { raw / 2 } else { U });
        self.shared_clock = Some(raw);
        self
    }

    pub(super) fn shared_clock(self) -> Option<u64> {
        self.shared_clock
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
            SubmitEntry { base: 0, dw: 0, accepted: U },
            SubmitEntry { base: 0x20000, dw: 96, accepted: 0 },
        ];
        let lease = SubmissionLease::capture(0x50, 802, 101, Some(SubmitInfo { api: 0, entries: &entries }), 1).unwrap();
        let held = lease.clone();
        drop(lease);
        assert!(held.incoming(0, 0x20004, 96).is_none());
        let incoming = held.incoming(0, 0x20000, 96).unwrap();
        assert_eq!((incoming.queue, incoming.submission, incoming.original_ordinal), (0x50, 802, 1));
        assert_eq!((incoming.accepted_ordinal, incoming.base, incoming.bytes, incoming.graphics_sequence), (0, 0x20000, 384, 101));
    }
}
