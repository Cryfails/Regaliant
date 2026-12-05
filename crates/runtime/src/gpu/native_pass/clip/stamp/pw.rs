//! A queue's wait veto is independent of CP recording state and of ticket storage.

use std::fmt::Write as _;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed},
};

use parking_lot::{Mutex, RwLock};

use super::{EPOCH, Past, StampCell, StampRefusal, count_draw, sw};
use crate::hle::libs::agc_cmd::op;

pub(in crate::gpu) const CAPACITY: usize = 64;
const FIELD_NAMES: [&str; 10] = [
    "pw_wait_linked",
    "pw_unlinked",
    "pw_ticket_full",
    "pw_retried",
    "pw_order_proven",
    "pw_cause_promise",
    "pw_cause_missed_counter",
    "pw_cause_skip_replay",
    "pw_cause_held_settling",
    "pw_cause_unknown",
];

#[derive(Clone, Copy)]
pub(in crate::gpu) enum Cause {
    Promise,
    MissedCounter,
    SkipReplay,
    HeldSettling,
    Unknown,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu) struct Dependency {
    epoch: u64,
    waits: u64,
    lost: bool,
}

impl Dependency {
    fn unknown(epoch: u64) -> Self {
        Self {
            epoch,
            waits: 0,
            lost: true,
        }
    }

    pub(in crate::gpu) fn past(self, epoch: u64) -> Past {
        let dependency = if self.epoch == epoch {
            self
        } else {
            Self::unknown(epoch)
        };
        if dependency.lost || dependency.waits != 0 {
            Past::Dependency(dependency)
        } else {
            Past::No
        }
    }
}

pub(in crate::gpu) fn unknown(epoch: u64) -> Past {
    Dependency::unknown(epoch).past(epoch)
}

#[derive(Default)]
pub(in crate::gpu) struct Timeline(Dependency);

impl Timeline {
    pub(in crate::gpu) fn start_submission(&mut self, epoch: u64, first: bool) {
        if !live(epoch) || self.0.epoch == epoch {
            return;
        }
        self.0 = if first {
            Dependency {
                epoch,
                ..Dependency::default()
            }
        } else {
            Dependency::unknown(epoch)
        };
    }

    pub(in crate::gpu) fn dependency(&self, epoch: u64) -> Dependency {
        if self.0.epoch == epoch {
            self.0
        } else {
            Dependency::unknown(epoch)
        }
    }

    fn needs_boundary(&self, epoch: u64) -> bool {
        let dependency = self.dependency(epoch);
        dependency.lost || dependency.waits != 0
    }

    fn advance(&mut self, epoch: u64, waits: u64, lost: bool) {
        self.0 = self.dependency(epoch);
        self.0.lost |= lost;
        match self.0.waits.checked_add(waits) {
            Some(total) if total <= CAPACITY as u64 => self.0.waits = total,
            _ => self.0.lost = true,
        }
        if self.0.lost {
            publish_unknown_writes(epoch);
        }
    }
}

/// Source hook for a nonblocking native completion boundary at a new in-order
/// position. It must cover this entire prefix and its lost work, if any.
fn completed_boundary(_epoch: u64, _queue: u32, _submission: u64, _dependency: Dependency) -> bool {
    false
}

pub(in crate::gpu) fn advance_boundary(
    epoch: u64,
    queue: u32,
    submission: u64,
    timeline: &mut Timeline,
) {
    if !live(epoch) || !timeline.needs_boundary(epoch) {
        return;
    }
    if completed_boundary(epoch, queue, submission, timeline.dependency(epoch)) && live(epoch) {
        timeline.0 = Dependency {
            epoch,
            ..Dependency::default()
        };
    }
}

pub(in crate::gpu) fn active_epoch() -> u64 {
    EPOCH.load(Acquire)
}
fn live(epoch: u64) -> bool {
    epoch != 0 && active_epoch() == epoch
}

// This marker does not depend on a queue's reservation, handoff or reporting storage.
static UNKNOWN_WRITES: AtomicU64 = AtomicU64::new(0);

pub(super) fn reset_before_arm() {
    UNKNOWN_WRITES.store(0, Relaxed);
}

fn publish_unknown_writes(epoch: u64) {
    if live(epoch) {
        UNKNOWN_WRITES.fetch_max(epoch, AcqRel);
    }
}

pub(in crate::gpu) fn unknown_writes(epoch: u64) -> bool {
    live(epoch) && UNKNOWN_WRITES.load(Acquire) == epoch
}

#[derive(Clone)]
pub(in crate::gpu) struct RunPrefix {
    start: Dependency,
    span: Range<u64>,
    waits: Option<Arc<[u64]>>,
}

impl RunPrefix {
    pub(in crate::gpu) fn past(&self, epoch: u64, draw: u64) -> Past {
        if !live(epoch) {
            return unknown(epoch);
        }
        let Some(waits) = &self.waits else {
            return unknown(epoch);
        };
        if self.start.epoch != epoch || !self.span.contains(&draw) {
            return unknown(epoch);
        }
        probe(Work::Scan);
        let waits = waits.partition_point(|&wait| wait <= draw) as u64;
        let Some(waits) = self.start.waits.checked_add(waits) else {
            return unknown(epoch);
        };
        Dependency {
            waits,
            ..self.start
        }
        .past(epoch)
    }
}

static RUNS: [Mutex<Option<(u64, RunPrefix)>>; CAPACITY] =
    [const { parking_lot::const_mutex(None) }; CAPACITY];

pub(in crate::gpu) fn publish_run(
    epoch: u64,
    timeline: &mut Timeline,
    run: u64,
    span: Range<u64>,
    waits: &Arc<[u64]>,
    complete: bool,
) {
    if !live(epoch) {
        return;
    }
    let complete = complete && waits.len() <= CAPACITY;
    let prefix = RunPrefix {
        start: timeline.dependency(epoch),
        span,
        waits: complete.then(|| Arc::clone(waits)),
    };
    let published = if let Some(mut slot) = RUNS[run as usize % CAPACITY].try_lock() {
        if !live(epoch) {
            return;
        }
        *slot = Some((run, prefix));
        true
    } else {
        false
    };
    // The planner releases the immutable ordered wait positions with the run. The
    // originating CP must keep their veto even when the run is dropped or rewound.
    timeline.advance(epoch, waits.len() as u64, !complete || !published);
}

pub(in crate::gpu) fn run_prefix(epoch: u64, run: u64) -> Option<RunPrefix> {
    if !live(epoch) {
        return None;
    }
    let prefix = RUNS[run as usize % CAPACITY].try_lock().and_then(|slot| {
        let (id, prefix) = slot.as_ref()?;
        (*id == run && prefix.start.epoch == epoch).then(|| prefix.clone())
    });
    if prefix.is_none() {
        publish_unknown_writes(epoch);
    }
    prefix
}

/// Packet owner supplies complete, immutable game-order coverage of a parallel run.
pub(in crate::gpu) fn sealed_parallel_prefix(
    epoch: u64,
    _run: u64,
    _span: Range<u64>,
    _waits: &[u64],
) -> bool {
    if !live(epoch) {
        return false;
    }
    false
}

/// The native source binds the executed wait to its sealed position on the queue.
fn capture_wait(_epoch: u64, _at: u64) -> bool {
    false
}

pub(in crate::gpu) fn record_wait(timeline: &mut Timeline, at: u64, settling: bool) -> u64 {
    let epoch = active_epoch();
    if epoch == 0 {
        return 0;
    }
    if !settling || timeline.0.epoch != epoch {
        timeline.advance(epoch, 1, false);
        if settling || !live(epoch) || !capture_wait(epoch, at) {
            timeline.advance(epoch, 0, true);
        }
    }
    epoch
}

/// The native source registers a version before a writer is queued and retires it
/// from the pending set only after all its bytes, including deferred stores, are visible.
pub(in crate::gpu) fn record_writer(epoch: u64, _at: u64, _opcode: u32) {
    if !live(epoch) {
        return;
    }
}

pub(in crate::gpu) fn record_cause(epoch: u64, cause: impl FnOnce() -> Cause) {
    if let Some(storage) = storage(epoch) {
        storage.bump(5 + cause() as usize);
    }
}

/// An armed lifecycle owns these allocations. Callbacks hold their original
/// epoch's storage, so a late callback cannot increment a new epoch's fields.
struct EpochStorage {
    epoch: u64,
    queues: Box<[(u32, QueueStorage)]>,
    counts: [AtomicU64; FIELD_NAMES.len()],
}

struct QueueStorage {
    submitted_at_arm: u64,
    tickets: Tickets,
}

static STORAGE: RwLock<Option<Arc<EpochStorage>>> = parking_lot::const_rwlock(None);

pub(in crate::gpu) fn publish_epoch(epoch: u64, queues: impl FnOnce() -> Vec<(u32, u64)>) {
    if !live(epoch) {
        return;
    }
    probe(Work::Allocation);
    let mut queues = queues();
    queues.sort_unstable_by(|left, right| left.0.cmp(&right.0).then(right.1.cmp(&left.1)));
    queues.dedup_by_key(|entry| entry.0);
    let queues = queues
        .into_iter()
        .map(|(id, submitted_at_arm)| {
            (
                id,
                QueueStorage {
                    submitted_at_arm,
                    tickets: Tickets::default(),
                },
            )
        })
        .collect();
    let storage = Arc::new(EpochStorage {
        epoch,
        queues,
        counts: Default::default(),
    });
    if let Some(mut slot) = STORAGE.try_write()
        && live(epoch)
    {
        *slot = Some(storage);
    }
}

fn storage(epoch: u64) -> Option<Arc<EpochStorage>> {
    if !live(epoch) {
        return None;
    }
    STORAGE
        .try_read()?
        .as_ref()
        .filter(|storage| storage.epoch == epoch)
        .cloned()
}

impl EpochStorage {
    fn queue_state(&self, id: u32) -> Option<&QueueStorage> {
        let index = self
            .queues
            .binary_search_by_key(&id, |&(queue, _)| queue)
            .ok()?;
        Some(&self.queues[index].1)
    }

    fn queue(&self, id: u32) -> Option<&Tickets> {
        Some(&self.queue_state(id)?.tickets)
    }

    fn bump(&self, index: usize) {
        if !live(self.epoch) {
            return;
        }
        probe(Work::Counter);
        self.counts[index].fetch_add(1, Relaxed);
    }
}

pub(in crate::gpu) fn clean_queue_start(epoch: u64, queue: u32, submission: u64) -> bool {
    submission == 1
        && storage(epoch).is_some_and(|state| {
            state
                .queue_state(queue)
                .is_some_and(|queue| queue.submitted_at_arm == 0)
        })
}

pub(in crate::gpu) fn queue_id(epoch: u64, name: &str) -> Option<u32> {
    if !live(epoch) {
        return None;
    }
    if name == "gpu-gfx" {
        return Some(crate::gpu::GFX);
    }
    u32::from_str_radix(name.strip_prefix("gpu-acb0x")?, 16).ok()
}

#[cfg(test)]
pub(in crate::gpu) fn arm_fixture(epoch: u64) {
    super::arm(epoch, true);
    publish_epoch(epoch, || vec![(crate::gpu::GFX, 0)]);
}

pub(in crate::gpu) fn render_fields(out: &mut String, epoch: u64) {
    if epoch == 0 {
        return;
    }
    // The report renders after stop. Keep the ended epoch's counters until the next arm.
    let storage = STORAGE.read();
    let storage = storage.as_ref().filter(|storage| storage.epoch == epoch);
    for (index, name) in FIELD_NAMES.into_iter().enumerate() {
        let count = storage
            .as_ref()
            .map_or(0, |storage| storage.counts[index].load(Relaxed));
        let _ = write!(out, " {name}={count}");
    }
}

/// A packet position is supplied by the native execution source. The logical
/// member persists across rewind, while the attempt and packet ordinal do not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Execution {
    pub epoch: u64,
    pub queue: u32,
    pub submission: u64,
    pub entry: u32,
    pub entry_execution: u64,
    pub ordinal: u64,
    pub attempt: u64,
}

impl Execution {
    fn precedes(self, next: Self) -> bool {
        self.epoch == next.epoch
            && self.queue == next.queue
            && (self.submission, self.ordinal) < (next.submission, next.ordinal)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct IndirectEdge {
    pub caller: Execution,
    pub call_packet: Range<u64>,
    pub call_words: [u32; 4],
    pub target: Range<u64>,
    pub invocation: u64,
    pub mapping: u64,
    pub content: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct PacketIdentity<'a> {
    pub execution: Execution,
    pub packet: Range<u64>,
    pub mapping: u64,
    pub content: u64,
    /// Immutable identity of the full invocation path in the sealed source.
    pub path: u64,
    pub callers: &'a [IndirectEdge],
}

impl PacketIdentity<'_> {
    fn valid_path(&self) -> bool {
        if self.callers.len() > super::MAX_DEPTH as usize {
            return false;
        }
        let mut outer: Option<&IndirectEdge> = None;
        for edge in self.callers {
            let [_, lo, hi, control] = edge.call_words;
            let base = address(lo & !3, hi);
            let Some(end) = base.checked_add(4 * u64::from(control & 0xf_ffff)) else {
                return false;
            };
            if operands(&edge.call_words) != Some(op::INDIRECT_BUFFER)
                || edge.call_packet.end.checked_sub(edge.call_packet.start) != Some(16)
                || edge.target != (base..end)
                || edge.invocation == 0
                || !edge.caller.precedes(self.execution)
                || outer.is_some_and(|parent| {
                    !parent.caller.precedes(edge.caller)
                        || !contained(&parent.target, &edge.call_packet)
                })
            {
                return false;
            }
            outer = Some(edge);
        }
        outer.is_none_or(|edge| contained(&edge.target, &self.packet))
    }

    fn contains_words(&self, words: &[u32]) -> bool {
        self.packet.end.checked_sub(self.packet.start) == Some(words.len() as u64 * 4)
            && self.packet.start % 4 == 0
            && self.valid_path()
    }
}

fn contained(outer: &Range<u64>, inner: &Range<u64>) -> bool {
    outer.start <= inner.start && inner.start < inner.end && inner.end <= outer.end
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Draw {
    pub execution: Execution,
    pub logical: u64,
    pub at: u64,
    pub end: u64,
    pub mapping: u64,
    pub content: u64,
    pub path: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Ticket {
    draw: Draw,
    dependency: Dependency,
    serial: u64,
}

#[derive(Default)]
struct Tickets(Mutex<TicketSlots>);

struct TicketSlots {
    serial: u64,
    slots: [Option<Ticket>; CAPACITY],
}

impl Default for TicketSlots {
    fn default() -> Self {
        Self {
            serial: 0,
            slots: [None; CAPACITY],
        }
    }
}

impl Tickets {
    fn reserve(&self, draw: Draw, dependency: Dependency) -> Option<Ticket> {
        probe(Work::Reservation);
        let mut bank = self.0.try_lock()?;
        probe(Work::Scan);
        let index = bank.slots.iter().position(Option::is_none)?;
        bank.serial = bank.serial.checked_add(1)?;
        let ticket = Ticket {
            draw,
            dependency,
            serial: bank.serial,
        };
        bank.slots[index] = Some(ticket);
        Some(ticket)
    }

    fn take(&self, ticket: Ticket) -> bool {
        probe(Work::Slot);
        let Some(mut bank) = self.0.try_lock() else {
            return false;
        };
        probe(Work::Scan);
        let Some(slot) = bank.slots.iter_mut().find(|slot| **slot == Some(ticket)) else {
            return false;
        };
        *slot = None;
        true
    }
}

/// Called by the packet owner when a recording reaches a vetoed logical member.
/// The packet owner carries the refusal whether or not a ticket could be linked.
pub(in crate::gpu) fn link_member(
    epoch: u64,
    dependency: Dependency,
    draw: impl FnOnce() -> Draw,
) -> Option<Ticket> {
    if !live(epoch) || dependency.epoch != epoch || dependency.lost || dependency.waits == 0 {
        return None;
    }
    let Some(storage) = storage(epoch) else {
        publish_unknown_writes(epoch);
        return None;
    };
    let draw = draw();
    if draw.execution.epoch != epoch {
        return None;
    }
    match storage
        .queue(draw.execution.queue)
        .and_then(|queue| queue.reserve(draw, dependency))
    {
        Some(ticket) => {
            storage.bump(0);
            Some(ticket)
        }
        None => {
            storage.bump(2);
            publish_unknown_writes(epoch);
            None
        }
    }
}

/// The packet owner calls this in place of the counted lookup for a provisional
/// PW member, and carries the result even when the pool could not supply a ticket.
pub(in crate::gpu) fn begin_member(
    epoch: u64,
    cell: &StampCell,
    past: Past,
    draw: impl FnOnce() -> Draw,
) -> Option<(StampRefusal, Option<Ticket>)> {
    if !live(epoch) {
        return None;
    }
    let refusal = past.refusal()?;
    if cell.walk.get().is_none() {
        return Some((StampRefusal::Unapplied, None));
    }
    let ticket = if let Past::Dependency(dependency) = past {
        link_member(epoch, dependency, draw)
    } else {
        None
    };
    Some((refusal, ticket))
}

struct Predicate {
    address: u64,
    bytes: u8,
    mask: u64,
    reference: u64,
    function: u8,
}

fn operands(words: &[u32]) -> Option<u32> {
    let &header = words.first()?;
    if header >> 30 != 3 || header & 1 != 0 || ((header >> 16) & 0x3fff) as usize + 2 != words.len()
    {
        return None;
    }
    Some((header >> 8) & 0xff)
}

fn address(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

fn decode_wait(words: &[u32]) -> Option<Predicate> {
    probe(Work::Decode);
    let (control, address, bytes, reference, mask) = match (operands(words)?, words) {
        (op::WAIT_REG_MEM, &[_, c, lo, hi, r, m, _]) => {
            (c, address(lo, hi), 4, u64::from(r), u64::from(m))
        }
        (op::WAIT_REG_MEM64, &[_, c, lo, hi, r0, r1, m0, m1, _]) => {
            (c, address(lo, hi), 8, address(r0, r1), address(m0, m1))
        }
        _ => return None,
    };
    if control & !0x17 != 0
        || control & 0x10 == 0
        || control & 7 == 7
        || address % u64::from(bytes) != 0
    {
        return None;
    }
    Some(Predicate {
        address,
        bytes,
        mask,
        reference,
        function: (control & 7) as u8,
    })
}

fn decode_writer(words: &[u32]) -> Option<(u64, u8, u64)> {
    probe(Work::Decode);
    if operands(words)? != op::WRITE_DATA {
        return None;
    }
    let &[_, control, lo, hi, ref data @ ..] = words else {
        return None;
    };
    // Only full dword stores with a supported memory destination are modeled.
    if control & !0x0011_0f00 != 0 || !matches!((control >> 8) & 0xf, 1 | 2 | 5) {
        return None;
    }
    let (bytes, value) = match (control & 0x10000, data) {
        (_, &[value]) | (0x10000, &[_, value]) => (4, u64::from(value)),
        (0, &[lo, hi]) => (8, address(lo, hi)),
        _ => return None,
    };
    Some((address(lo, hi), bytes, value))
}

impl Predicate {
    fn passes(&self, value: u64) -> bool {
        let value = value & self.mask;
        let reference = self.reference & self.mask;
        match self.function {
            0 => true,
            1 => value < reference,
            2 => value <= reference,
            3 => value == reference,
            4 => value != reference,
            5 => value >= reference,
            6 => value > reference,
            _ => false,
        }
    }
}

pub(in crate::gpu) struct WaitReceipt<'a> {
    pub wait: PacketIdentity<'a>,
    pub checked_wait: PacketIdentity<'a>,
    pub wait_words: &'a [u32],
    pub writer: PacketIdentity<'a>,
    pub checked_writer: PacketIdentity<'a>,
    pub writer_words: &'a [u32],
    pub release_order: (u64, u64, u64),
    pub release_version: u64,
    pub visible_version: u64,
}

/// The source supplies this only while it holds protection through actual issue
/// for the exact packets and all indirect edges, their mapping/content generations,
/// the complete overlapping write history and the walk's governing memory.
pub(in crate::gpu) trait IssueReceipt {
    fn draw(&self) -> &PacketIdentity<'_>;
    fn waits(&self) -> &[WaitReceipt<'_>];
    fn read_label(&self, address: u64, bytes: &mut [u8]) -> bool;
}

fn prove(ticket: Ticket, receipt: &dyn IssueReceipt) -> bool {
    let draw = receipt.draw();
    if draw.execution != ticket.draw.execution
        || draw.packet != (ticket.draw.at..ticket.draw.end)
        || draw.mapping != ticket.draw.mapping
        || draw.content != ticket.draw.content
        || draw.path != ticket.draw.path
        || !draw.valid_path()
        || receipt.waits().len() as u64 != ticket.dependency.waits
        || receipt.waits().len() > CAPACITY
    {
        return false;
    }
    let mut previous_wait: Option<Execution> = None;
    let mut previous_order: Option<(u64, u64)> = None;
    for evidence in receipt.waits() {
        let (writer_order, wait_order, draw_order) = evidence.release_order;
        let (writer, wait) = (evidence.writer.execution, evidence.wait.execution);
        if !(writer_order < wait_order && wait_order < draw_order)
            || writer.epoch != draw.execution.epoch
            || !wait.precedes(draw.execution)
            || (writer.queue == wait.queue && !writer.precedes(wait))
            || previous_wait.is_some_and(|earlier| !earlier.precedes(wait))
            || previous_order.is_some_and(|(earlier_wait, same_draw)| {
                earlier_wait >= wait_order || same_draw != draw_order
            })
            || evidence.release_version == 0
            || evidence.release_version != evidence.visible_version
            || evidence.wait != evidence.checked_wait
            || evidence.writer != evidence.checked_writer
            || !evidence.wait.contains_words(evidence.wait_words)
            || !evidence.writer.contains_words(evidence.writer_words)
        {
            return false;
        }
        previous_wait = Some(wait);
        previous_order = Some((wait_order, draw_order));
        let Some(predicate) = decode_wait(evidence.wait_words) else {
            return false;
        };
        let Some((dest, bytes, value)) = decode_writer(evidence.writer_words) else {
            return false;
        };
        if dest != predicate.address || bytes != predicate.bytes {
            return false;
        }
        let mut label = [0; 8];
        probe(Work::CheckedCopy);
        if !receipt.read_label(dest, &mut label[..usize::from(bytes)])
            || u64::from_le_bytes(label) != value
            || !predicate.passes(value)
        {
            return false;
        }
    }
    true
}

/// The completion source calls the continuation once with a nonblocking receipt.
/// It covers the exact prefix (including the ordering that released each wait),
/// all predecessor effects and fresh reads, holding protection during the call.
trait ReceiptSource {
    fn with_receipt<R>(
        &self,
        ticket: Ticket,
        cell: &StampCell,
        issue: impl FnOnce(&dyn IssueReceipt) -> R,
    ) -> Option<R>;
}

struct NativeSource;

impl ReceiptSource for NativeSource {
    fn with_receipt<R>(
        &self,
        _ticket: Ticket,
        _cell: &StampCell,
        _issue: impl FnOnce(&dyn IssueReceipt) -> R,
    ) -> Option<R> {
        None
    }
}

fn unlinked(storage: &EpochStorage, ticket: Option<Ticket>, past: Past) {
    if ticket.is_none() && matches!(past, Past::Wait | Past::Dependency(_) | Past::HeldRun) {
        storage.bump(1);
    }
}

/// Packet owner uses its logical member's flag for both real issue and held
/// commit. A discarded attempt releases storage without finalizing the member.
pub(in crate::gpu) fn settle_ticket(
    epoch: u64,
    ticket: Option<Ticket>,
    committed: bool,
    finalized: &AtomicBool,
    refusal: StampRefusal,
    member: impl FnOnce() -> (bool, Option<u8>),
) {
    if !live(epoch) {
        return;
    }
    let state = storage(epoch);
    if let Some(ticket) = ticket.filter(|ticket| ticket.draw.execution.epoch == epoch)
        && !state
            .as_ref()
            .and_then(|s| s.queue(ticket.draw.execution.queue))
            .is_some_and(|q| q.take(ticket))
    {
        publish_unknown_writes(epoch);
    }
    if committed && !finalized.swap(true, AcqRel) && live(epoch) {
        if ticket.is_none()
            && let Some(storage) = state
        {
            storage.bump(1);
        }
        count_draw(epoch, Err(refusal), sw::GatePasses::default(), member, || false);
    }
}

/// Only the real, unconsumed issue route calls this. None means this callback
/// lost finalization and must not issue. The callback executes inside the
/// receipt's protection when order is proven.
pub(in crate::gpu) fn retry_before_issue<R>(
    epoch: u64,
    draw: impl FnOnce() -> Draw,
    dependency: Dependency,
    cell: &StampCell,
    past: Past,
    ticket: Option<Ticket>,
    finalized: &AtomicBool,
    real_unconsumed_issue: impl FnOnce() -> bool,
    member: impl FnOnce() -> (bool, Option<u8>),
    issue: impl FnOnce(Result<u8, StampRefusal>) -> R,
) -> Option<R> {
    retry_with(
        &NativeSource,
        epoch,
        draw,
        dependency,
        cell,
        past,
        ticket,
        finalized,
        real_unconsumed_issue,
        member,
        issue,
    )
}

fn retry_with<R>(
    source: &impl ReceiptSource,
    epoch: u64,
    draw: impl FnOnce() -> Draw,
    dependency: Dependency,
    cell: &StampCell,
    past: Past,
    ticket: Option<Ticket>,
    finalized: &AtomicBool,
    real_unconsumed_issue: impl FnOnce() -> bool,
    member: impl FnOnce() -> (bool, Option<u8>),
    issue: impl FnOnce(Result<u8, StampRefusal>) -> R,
) -> Option<R> {
    if !live(epoch) || !real_unconsumed_issue() {
        return None;
    }
    let draw = draw();
    if draw.execution.epoch != epoch
        || finalized
            .compare_exchange(false, true, AcqRel, Acquire)
            .is_err()
    {
        return None;
    }
    let storage = storage(epoch);
    if let Some(s) = &storage {
        unlinked(s, ticket, past);
    }
    let exact = ticket.filter(|ticket| ticket.draw == draw && ticket.dependency == dependency);
    let claimed = past == Past::Dependency(dependency)
        && exact.is_some_and(|ticket| {
            storage
                .as_ref()
                .and_then(|s| s.queue(ticket.draw.execution.queue))
                .is_some_and(|q| q.take(ticket))
        });
    if ticket.is_some() && !claimed {
        publish_unknown_writes(epoch);
    }
    let mut finish = Some(|result, gates| {
        if live(epoch) {
            count_draw(epoch, result, gates, member, || cell.claim_next_wall(draw.at));
        }
        issue(result)
    });
    if claimed
        && let Some(ticket) = exact
        && let Some(storage) = &storage
    {
        storage.bump(3);
        if cell.walk.get().is_some() && !dependency.lost && !unknown_writes(epoch) {
            probe(Work::Completion);
            let issued = source.with_receipt(ticket, cell, |receipt| {
                if !live(epoch) || !prove(ticket, receipt) || !live(epoch) {
                    return None;
                }
                storage.bump(4);
                let mut gates = sw::GatePasses::default();
                let result = fresh_stamp(cell, draw.at, &mut gates);
                let result = if live(epoch) { result } else { Err(StampRefusal::PastWait) };
                Some(finish.take().expect("one issue")(result, gates))
            });
            if let Some(Some(issued)) = issued {
                return Some(issued);
            }
        }
    }
    Some(finish.take().expect("one issue")(
        cell.lookup::<false>(draw.at, true, past),
        sw::GatePasses::default(),
    ))
}

fn fresh_stamp(cell: &StampCell, at: u64, gates: &mut sw::GatePasses) -> Result<u8, StampRefusal> {
    let walk = cell.walk.get().ok_or(StampRefusal::Unapplied)?;
    cell.verdict(cell.checked.load(Acquire))?;
    *gates = walk.passed_gates(at);
    if let Some(stream) = &walk.stream {
        let failed = stream.failed.load(Acquire);
        if failed != u64::MAX && failed >> 8 <= at {
            return Err(StampRefusal::from_code((failed & 0xff) as u32)
                .unwrap_or(StampRefusal::StreamChanged));
        }
    }
    cell.recheck_now()?;
    cell.credit_at(at)
}

#[derive(Clone, Copy)]
enum Work {
    Reservation,
    Decode,
    Scan,
    Allocation,
    Slot,
    Completion,
    Counter,
    CheckedCopy,
}

#[cfg(test)]
thread_local! {
    static PROBES: std::cell::Cell<[u64; 8]> = const { std::cell::Cell::new([0; 8]) };
}

#[inline]
fn probe(_work: Work) {
    #[cfg(test)]
    PROBES.with(|probes| {
        let mut counts = probes.get();
        counts[_work as usize] += 1;
        probes.set(counts);
    });
}

#[cfg(test)]
mod tests {
    use super::super::{Origin, Parts, Region, Stream, Sums, Val, WalkStamp, indirect, reach};
    use super::*;

    const E: u64 = 253;
    const LABEL: u64 = 0x1000;
    const DRAW: u64 = 0x2000;
    const WAIT_WORDS: [u32; 7] = [0xc005_3c00, 0x13, LABEL as u32, 0, 0x21, 0xf, 0];
    const WRITER_WORDS: [u32; 5] = [0xc003_3700, 0x500, LABEL as u32, 0, 0x31];

    fn execution(ordinal: u64) -> Execution {
        Execution {
            epoch: E,
            queue: 0,
            submission: 1,
            entry: 0,
            entry_execution: 1,
            ordinal,
            attempt: 1,
        }
    }

    fn draw() -> Draw {
        Draw {
            execution: execution(3),
            logical: 1,
            at: DRAW,
            end: DRAW + 20,
            mapping: 1,
            content: 2,
            path: 0,
        }
    }

    fn packet(execution: Execution, packet: Range<u64>) -> PacketIdentity<'static> {
        PacketIdentity {
            execution,
            packet,
            mapping: 1,
            content: 2,
            path: 0,
            callers: &[],
        }
    }

    fn dependency(waits: u64) -> Dependency {
        Dependency {
            epoch: E,
            waits,
            lost: false,
        }
    }

    struct Protected<'a> {
        draw: PacketIdentity<'a>,
        waits: [WaitReceipt<'a>; 1],
        label: Option<u32>,
        ready: bool,
    }

    impl IssueReceipt for Protected<'_> {
        fn draw(&self) -> &PacketIdentity<'_> {
            &self.draw
        }
        fn waits(&self) -> &[WaitReceipt<'_>] {
            &self.waits
        }
        fn read_label(&self, address: u64, bytes: &mut [u8]) -> bool {
            let Some(label) = self.label else {
                return false;
            };
            if address != LABEL || bytes.len() != 4 {
                return false;
            }
            bytes.copy_from_slice(&label.to_le_bytes());
            true
        }
    }

    impl ReceiptSource for Protected<'_> {
        fn with_receipt<R>(
            &self,
            _ticket: Ticket,
            _cell: &StampCell,
            issue: impl FnOnce(&dyn IssueReceipt) -> R,
        ) -> Option<R> {
            self.ready.then(|| issue(self))
        }
    }

    fn evidence() -> Protected<'static> {
        Protected {
            draw: packet(execution(3), DRAW..DRAW + 20),
            waits: [WaitReceipt {
                wait: packet(execution(2), 0x1200..0x121c),
                checked_wait: packet(execution(2), 0x1200..0x121c),
                wait_words: &WAIT_WORDS,
                writer: packet(execution(1), 0x1100..0x1114),
                checked_writer: packet(execution(1), 0x1100..0x1114),
                writer_words: &WRITER_WORDS,
                release_order: (1, 2, 3),
                release_version: 4,
                visible_version: 4,
            }],
            label: Some(0x31),
            ready: true,
        }
    }

    fn ticket() -> Ticket {
        Ticket {
            draw: draw(),
            dependency: dependency(1),
            serial: 1,
        }
    }

    #[test]
    fn native_pass_pw_writer_must_precede_the_wait_it_releases() {
        let mut receipt = evidence();
        assert!(
            prove(ticket(), &receipt),
            "a full native receipt and true masked predicate prove order"
        );
        receipt.waits[0].writer.execution.ordinal = 3;
        receipt.waits[0].checked_writer.execution.ordinal = 3;
        assert!(
            !prove(ticket(), &receipt),
            "a visible writer ordered after its wait cannot release it"
        );
        receipt.waits[0].writer.execution.queue = 1;
        receipt.waits[0].checked_writer.execution.queue = 1;
        receipt.waits[0].release_order = (3, 2, 4);
        assert!(
            !prove(ticket(), &receipt),
            "cross-queue release must also be acyclic"
        );
    }

    #[test]
    fn native_pass_pw_predicate_and_width_come_from_sealed_words() {
        let mut receipt = evidence();
        let mut wait = WAIT_WORDS;
        wait[5] = 0xff;
        receipt.waits[0].wait_words = &wait;
        assert!(
            !prove(ticket(), &receipt),
            "the full mask makes the predicate false"
        );
        let wide = [0xc007_9300, 0x13, LABEL as u32, 0, 0x21, 0, 0xf, 0, 0];
        receipt.waits[0].wait_words = &wide;
        receipt.waits[0].wait.packet.end += 8;
        receipt.waits[0].checked_wait.packet.end += 8;
        assert!(
            !prove(ticket(), &receipt),
            "a 32-bit write cannot release the 64-bit fixture"
        );
    }

    #[test]
    fn native_pass_pw_requires_the_release_version_and_complete_label() {
        let mut receipt = evidence();
        receipt.waits[0].visible_version += 1;
        assert!(
            !prove(ticket(), &receipt),
            "write then restore creates a different version"
        );
        receipt.waits[0].visible_version -= 1;
        receipt.label = None;
        assert!(
            !prove(ticket(), &receipt),
            "a promise or deferred host callback supplies no read"
        );
        receipt.label = Some(0x31);
        receipt.waits[0].checked_wait.content += 1;
        assert!(
            !prove(ticket(), &receipt),
            "the wait packet changed after sealing"
        );
        receipt.waits[0].checked_wait.content -= 1;
        receipt.waits[0].checked_writer.content += 1;
        assert!(
            !prove(ticket(), &receipt),
            "the writer packet changed after sealing"
        );
        receipt.waits[0].checked_writer.content -= 1;
        receipt.draw.content += 1;
        assert!(
            !prove(ticket(), &receipt),
            "identical-address reuse is a different draw"
        );
        receipt.draw.content -= 1;
        receipt.draw.path += 1;
        assert!(
            !prove(ticket(), &receipt),
            "a replaced indirect path is a different draw"
        );
        receipt.draw.path -= 1;
        receipt.draw.execution.attempt += 1;
        assert!(
            !prove(ticket(), &receipt),
            "rewind cannot reuse the previous execution's ticket"
        );
        receipt.draw.execution.attempt -= 1;
        assert!(
            !prove(
                Ticket {
                    dependency: dependency(2),
                    ..ticket()
                },
                &receipt
            ),
            "proof of the newer wait cannot clear an older wait"
        );
    }

    fn armed_memory(test: impl FnOnce(u64)) {
        crate::mem::np12_unarmed_fixture(|base, _| {
            struct Stop;
            impl Drop for Stop {
                fn drop(&mut self) {
                    reach::install(None);
                    super::super::stop();
                }
            }
            let _stop = Stop;
            super::super::arm(E, true);
            let _ = UNKNOWN_WRITES.compare_exchange(E, 0, AcqRel, Acquire);
            publish_epoch(E, || vec![(0, 0)]);
            reach::install_all_zero();
            test(base);
        });
    }

    fn armed(test: impl FnOnce()) {
        armed_memory(|_| test());
    }

    fn put_word(address: u64, word: u32) {
        unsafe {
            (address as *mut u32).write_unaligned(word);
        }
    }

    fn stamp_fixture(base: u64, word: u32, default: bool, stream: bool) -> (StampCell, Draw) {
        let words = [word, 0xc003_2500, 0, 0, 0, 0];
        let end = base + 24;
        for (i, word) in words.into_iter().enumerate() {
            put_word(base + i as u64 * 4, word);
        }
        let mut sums = Sums::new(base, end);
        sums.add(base, &words);
        let at = base + 4;
        let stream = stream.then(|| {
            let region = Arc::new(Region::new(
                base,
                end,
                sums,
                Parts {
                    draws: vec![at],
                    ..Parts::default()
                },
            ));
            Arc::new(Stream::new(region, 1, None, 1, 0, None))
        });
        let cell = StampCell::default();
        let packet = base + 0x40;
        let table = base + 0x80;
        let header = [
            crate::hle::libs::agc::pm4_hdr(op::LOAD_CONTEXT_REG_INDEX, 3, false),
            table as u32,
            (table >> 32) as u32,
            1,
        ];
        for (index, word) in header.into_iter().enumerate() {
            put_word(packet + index as u64 * 4, word);
        }
        put_word(table, 0x204);
        put_word(table + 4, word);
        let block = indirect::read_block(packet, header, base..end, &mut Vec::new()).unwrap();
        cell.set(WalkStamp {
            start: if default {
                Val::Default
            } else {
                Val::Word(word, Origin::Packet(base), 1)
            },
            effects: Box::new([]),
            blocks: Box::new([Arc::new(block)]),
            early: Box::new([]),
            inside: Box::new([(base, word)]),
            stream,
            facts: None,
            span: base..end,
            oldest: None,
            early_done: AtomicBool::new(false),
            inside_done: Default::default(),
            ue: None,
        });
        (cell, Draw { at, end, ..draw() })
    }

    #[test]
    fn native_pass_pw_real_issue_proves_order_before_the_existing_stamp_wall() {
        armed_memory(|base| {
            let cases = [
                (false, true, 1 << 26, None, Ok(1)),
                (
                    false,
                    true,
                    1 << 26,
                    Some((0, 2 << 26)),
                    Err(StampRefusal::GoverningChanged),
                ),
                (
                    false,
                    true,
                    1 << 26,
                    Some((8, 1)),
                    Err(StampRefusal::StreamChanged),
                ),
                (
                    false,
                    true,
                    1 << 26,
                    Some((0x84, 0)),
                    Err(StampRefusal::PairChangedAtUse),
                ),
                (
                    false,
                    false,
                    1 << 26,
                    None,
                    Err(StampRefusal::ShaderWriteUnknown),
                ),
                (
                    false,
                    true,
                    (1 << 26) | (1 << 22),
                    None,
                    Err(StampRefusal::Bit22),
                ),
                (true, true, 1 << 26, None, Err(StampRefusal::Default)),
            ];
            for (default, stream, word, change, expected) in cases {
                let (cell, draw) = stamp_fixture(base, word, default, stream);
                let mut receipt = evidence();
                receipt.draw.packet = draw.at..draw.end;
                if let Some((offset, word)) = change {
                    put_word(base + offset, word);
                }
                let past = dependency(1).past(E);
                let provisional = begin_member(E, &cell, past, || draw).unwrap();
                assert_eq!(provisional.0, StampRefusal::PastWait);
                let finalized = AtomicBool::new(false);
                let actual = retry_with(
                    &receipt,
                    E,
                    || draw,
                    dependency(1),
                    &cell,
                    past,
                    provisional.1,
                    &finalized,
                    || true,
                    || (true, Some(1)),
                    |result| result,
                );
                assert_eq!(actual, Some(expected));
            }
            let state = storage(E).unwrap();
            assert_eq!(state.counts[0].load(Relaxed), cases.len() as u64);
            assert_eq!(state.counts[3].load(Relaxed), cases.len() as u64);
            assert_eq!(state.counts[4].load(Relaxed), cases.len() as u64);
            let (ordinary, draw) = stamp_fixture(base, 1 << 26, false, true);
            assert!(
                begin_member(E, &ordinary, Past::No, || panic!("ordinary draw reserved")).is_none()
            );
            assert_eq!(ordinary.at(draw.at), Ok(1));
        });
    }

    #[test]
    fn native_pass_pw_pending_host_write_stays_on_the_old_route() {
        armed_memory(|base| {
            let (cell, draw) = stamp_fixture(base, 1 << 26, false, true);
            let mut receipt = evidence();
            receipt.draw.packet = draw.at..draw.end;
            receipt.ready = false;
            let past = dependency(1).past(E);
            let (_, ticket) = begin_member(E, &cell, past, || draw).unwrap();
            let finalized = AtomicBool::new(false);
            let result = retry_with(
                &receipt,
                E,
                || draw,
                dependency(1),
                &cell,
                past,
                ticket,
                &finalized,
                || true,
                || (true, Some(1)),
                |result| result,
            );
            assert_eq!(result, Some(Err(StampRefusal::PastWait)));
            let state = storage(E).unwrap();
            assert_eq!(state.counts[3].load(Relaxed), 1);
            assert_eq!(state.counts[4].load(Relaxed), 0);
            assert!(finalized.load(Acquire));
        });
    }

    #[test]
    fn native_pass_pw_parallel_prefix_is_published_in_game_order() {
        armed(|| {
            let mut timeline = Timeline::default();
            timeline.start_submission(E, true);
            let waits = Arc::from([0x1020, 0x1040]);
            publish_run(E, &mut timeline, 1, 0x1000..0x1100, &waits, true);
            let prefix = run_prefix(E, 1).unwrap();
            assert_eq!(prefix.past(E, 0x1010), Past::No);
            assert_eq!(prefix.past(E, 0x1030), dependency(1).past(E));
            assert_eq!(prefix.past(E, 0x1050), dependency(2).past(E));
            assert_eq!(timeline.dependency(E).past(E), dependency(2).past(E));
            assert!(run_prefix(E + 1, 1).is_none());
            publish_run(E, &mut timeline, 2, 0x1000..0x1100, &waits, false);
            assert_eq!(run_prefix(E, 2).unwrap().past(E, 0x1010), unknown(E));
        });
    }

    #[test]
    fn native_pass_pw_ticket_65_and_contention_leave_unknown_writes() {
        armed(|| {
            let tickets: Vec<_> = (0..CAPACITY)
                .map(|_| link_member(E, dependency(1), draw).unwrap())
                .collect();
            assert!(link_member(E, dependency(1), draw).is_none());
            assert!(unknown_writes(E));
            let state = storage(E).unwrap();
            let queue = state.queue(0).unwrap();
            let lock = queue.0.lock();
            assert!(link_member(E, dependency(1), draw).is_none());
            assert_eq!(state.counts[2].load(Relaxed), 2);
            drop(lock);
            let finalized = AtomicBool::new(false);
            settle_ticket(
                E,
                Some(tickets[0]),
                false,
                &finalized,
                StampRefusal::PastWait,
                || panic!("drop counted"),
            );
            assert!(!finalized.load(Relaxed));
            assert!(link_member(E, dependency(1), draw).is_some());
        });
    }

    #[test]
    fn native_pass_pw_stale_and_duplicate_callbacks_do_no_member_work() {
        armed(|| {
            let member = AtomicBool::new(false);
            let counter = || (true, Some(1));
            let cell = StampCell::default();
            let result = std::cell::Cell::new(0);
            let issue = |stamp| {
                assert_eq!(stamp, Err(StampRefusal::Unapplied));
                result.set(result.get() + 1);
            };
            let stale = retry_before_issue(
                E + 1,
                || panic!("stale key built"),
                dependency(1),
                &cell,
                dependency(1).past(E),
                None,
                &member,
                || true,
                counter,
                issue,
            );
            assert_eq!(stale, None);
            let retained = retry_before_issue(
                E,
                || panic!("retained key built"),
                dependency(1),
                &cell,
                dependency(1).past(E),
                None,
                &member,
                || false,
                counter,
                issue,
            );
            assert_eq!(retained, None);
            let first = retry_before_issue(
                E,
                draw,
                dependency(1),
                &cell,
                dependency(1).past(E),
                None,
                &member,
                || true,
                counter,
                issue,
            );
            assert_eq!(first, Some(()));
            let duplicate = retry_before_issue(
                E,
                draw,
                dependency(1),
                &cell,
                dependency(1).past(E),
                None,
                &member,
                || true,
                counter,
                issue,
            );
            assert_eq!(duplicate, None);
            settle_ticket(E, None, true, &member, StampRefusal::PastWait, || {
                panic!("duplicate counted")
            });
            assert_eq!(result.get(), 1);
        });
    }

    #[test]
    fn native_pass_pw_stamp_off_does_no_work() {
        armed_memory(|base| {
            let (cell, draw) = stamp_fixture(base, 1 << 26, false, true);
            let mut receipt = evidence();
            receipt.draw.packet = draw.at..draw.end;
            let load = || {
                let mut timeline = Timeline::default();
                let epoch = active_epoch();
                publish_epoch(epoch, || vec![(0, 0)]);
                timeline.start_submission(epoch, true);
                let ticket = link_member(epoch, dependency(1), || draw);
                let finalized = AtomicBool::new(false);
                let _ = retry_with(
                    &receipt,
                    epoch,
                    || draw,
                    dependency(1),
                    &cell,
                    dependency(1).past(E),
                    ticket,
                    &finalized,
                    || true,
                    || (true, Some(1)),
                    |_| (),
                );
                record_wait(&mut timeline, 0x1200, false);
                record_writer(epoch, 0x1100, op::WRITE_DATA);
                record_cause(epoch, || Cause::Promise);
                settle_ticket(
                    epoch,
                    ticket,
                    false,
                    &finalized,
                    StampRefusal::PastWait,
                    || panic!("drop counted"),
                );
                let _ = run_prefix(epoch, 17);
            };
            PROBES.set([0; 8]);
            load();
            assert!(
                PROBES.get().into_iter().all(|count| count > 0),
                "{:?}",
                PROBES.get()
            );
            super::super::stop();
            PROBES.set([0; 8]);
            load();
            publish_epoch(E, || panic!("off allocated"));
            assert_eq!(
                PROBES.get(),
                [0; 8],
                "off must not reserve, decode, copy, scan, allocate, access slots, query or count"
            );
        });
    }
}
