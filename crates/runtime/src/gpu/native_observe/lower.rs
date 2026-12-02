use super::{code, detail, emit, scope, words, Scope, Tag, U};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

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
    if super::history(super::group::LOWER) && crate::gpu::flightrec::measurement_on() {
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
    original: u64,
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

    pub(in crate::gpu) fn submission(queue: u32, submit: u64, graphics_sequence: u64, ordinal: usize, base: u64, dwords: u32, start: u64) -> Invocation {
        Self {
            queue: queue.into(), submit, ordinal: ordinal as u64, graphics_sequence,
            shared_packet_sequence: None, original: base, base, root: 0, parent_packet: 0,
        }
            .invoke(base, u64::from(dwords) * 4, start, 0, 0)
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
        self.shared_packet_sequence = Some(self.packet_sequence());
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
        self.base = base;
        self.parent_packet = parent_packet;
        self.root = 0;
        if detail() {
            let invocation = INVOCATIONS.fetch_add(1, Relaxed);
            self.root = emit(Tag::Root, parent, [self.queue, self.submit, self.ordinal, base, bytes, invocation, U, parent_packet]);
            if self.root != 0 {
                words(self.root, code::words::ORIGIN, &[self.original, start, self.graphics_sequence]);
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
