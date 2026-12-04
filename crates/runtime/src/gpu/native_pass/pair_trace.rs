//! One reset setter's Context block. These observations never supply a value
//! or an admission decision, including when the observed endpoints agree.

use std::cell::RefCell;
use std::fmt::Write as _;
use std::ops::Range;
use std::sync::{Arc, atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}}};

use parking_lot::Mutex;

use crate::gpu::flightrec;
use crate::hle::libs::{agc::pm4_hdr, agc_cmd::op};
use crate::mem::{MAP_GEN, copy_checked_walk};

const PAIRS: usize = 32;
const OWNERS: usize = 256;
const HISTORY: usize = 256;
const REVISIONS: usize = 24;
const HEADER: u32 = pm4_hdr(op::LOAD_CONTEXT_REG_INDEX, 3, false);

static EPOCH: AtomicU64 = AtomicU64::new(0);
static PACKET: AtomicU64 = AtomicU64::new(0);
// A quick, conservative rejection for unrelated Context reads. Confirm
// intersection with the exact recorded ranges only after acquiring TRACE.
static PAIR_BEGIN: AtomicU64 = AtomicU64::new(u64::MAX);
static PAIR_END: AtomicU64 = AtomicU64::new(0);
// Upper half is the epoch. A late callback cannot charge the next arm.
static DROPPED: AtomicU64 = AtomicU64::new(0);
static TRACE: Mutex<Option<Trace>> = Mutex::new(None);

#[inline]
pub(crate) fn epoch() -> u64 { EPOCH.load(Acquire) }

fn dropped(epoch: u64) {
    let _ = DROPPED.fetch_update(Relaxed, Relaxed, |v|
        (v >> 32 == epoch && v as u32 != u32::MAX).then(|| v + 1));
}

fn update<T>(epoch: u64, f: impl FnOnce(&mut Trace) -> T) -> Option<T> {
    if self::epoch() != epoch { return None; }
    let Some(mut trace) = TRACE.try_lock() else {
        dropped(epoch);
        return None;
    };
    trace.as_mut().filter(|trace| trace.epoch == epoch && self::epoch() == epoch).map(f)
}

pub(super) fn arm(epoch: u64) {
    *TRACE.lock() = Some(Trace::new(epoch));
    PACKET.store(0, Relaxed);
    PAIR_BEGIN.store(u64::MAX, Relaxed);
    PAIR_END.store(0, Relaxed);
    DROPPED.store(epoch << 32, Relaxed);
    EPOCH.store(epoch, Release);
    super::handover::set_pair_init(true);
}

pub(super) fn stop() {
    EPOCH.store(0, Release);
    super::handover::set_pair_init(false);
}

fn range(start: u64, bytes: u64) -> Option<Range<u64>> {
    extent(start, bytes).filter(|range| range.start & 3 == 0)
}

fn extent(start: u64, bytes: u64) -> Option<Range<u64>> {
    (start != 0).then_some(start..start.checked_add(bytes)?)
}

fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end && a.start < a.end && b.start < b.end
}

fn publish_range(revision: Revision) {
    if let Some(range) = revision.bytes_range().filter(|r| !r.is_empty()) {
        PAIR_BEGIN.fetch_min(range.start, Relaxed);
        PAIR_END.fetch_max(range.end, Release);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Owner {
    object: u64,
    begin: u64,
    end: u64,
    generation: u64,
    constructed: u64,
    mapping: u64,
}

impl Owner {
    fn contains(self, range: &Range<u64>) -> bool {
        self.begin <= range.start && range.end <= self.end
    }

    fn storage(self) -> Range<u64> { self.begin..self.end }

    fn affected(self, object: u64, extent: &Range<u64>) -> bool {
        self.object == object || overlaps(&self.storage(), extent)
            || range(self.object, 32).is_some_and(|metadata| overlaps(&metadata, extent))
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Edit {
    Open { owner: u64, address: u64, count: u32 },
    Address(u64),
    Count { before: Option<u32>, after: u32 },
}

impl Edit {
    fn name(self) -> &'static str {
        match self {
            Self::Open { .. } => "open",
            Self::Address(_) => "address",
            Self::Count { before: None, .. } => "count_set",
            Self::Count { before: Some(_), .. } => "append_count",
        }
    }

    fn destination(self, packet: u64) -> Option<Range<u64>> {
        let (offset, bytes) = match self {
            Self::Open { .. } => (0, 16),
            Self::Address(_) => (4, 8),
            Self::Count { .. } => (12, 4),
        };
        extent(packet.checked_add(offset)?, bytes)
    }

    fn referenced_pairs(self) -> Option<(u64, Range<u64>)> {
        let Self::Open { address, count, owner } = self else { return None };
        Some((owner, extent(address, u64::from(count) * 8)?))
    }
}

#[derive(Clone, Copy)]
struct Receipt {
    packet: u64,
    producer: Option<u64>,
    tick: u64,
    edit: Edit,
}

#[derive(Clone, Copy)]
struct Revision {
    receipt: Receipt,
    address: u64,
    count: u32,
    version: usize,
    bytes: Option<[u64; PAIRS]>,
    allocation: Option<(u64, u32)>,
}

impl Revision {
    fn apply(previous: Option<Self>, receipt: Receipt, command: Owner, version: usize) -> Option<Self> {
        let (address, count) = match receipt.edit {
            Edit::Open { owner, address, count } if previous.is_none() && owner == command.object => (address, count),
            Edit::Address(address) => (address, previous?.count),
            Edit::Count { before, after } => {
                let previous = previous?;
                if before.is_some_and(|before| before != previous.count) { return None; }
                (previous.address, after)
            }
            _ => return None,
        };
        Some(Self { receipt, address, count, version, bytes: None, allocation: None })
    }

    fn bytes_range(self) -> Option<Range<u64>> { range(self.address, u64::from(self.count) * 8) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Key { sequence: u64, ordinal: usize, offset: u64 }

#[derive(Clone, Copy, Debug)]
enum Role { Main, Helper, Replay, ReplayHelper }

struct Execution {
    role: Role,
    started: u64,
    last_pair: u64,
    revision: usize,
    header: u32,
    address: u64,
    count: u32,
    differences: Option<u32>,
    bytes: [u64; PAIRS],
}

struct Reuse {
    reason: &'static str,
    tick: u64,
    after_release: bool,
    object: u64,
    start: u64,
    end: u64,
}

struct Watch {
    packet: u64,
    encoder: u64,
    setter_word: u32,
    setter_index: u32,
    producer: u64,
    command: Owner,
    data: Owner,
    allocation: u64,
    capacity: u32,
    revisions: [Option<Revision>; REVISIONS],
    revision_count: usize,
    key: Option<Key>,
    accepted_version: usize,
    frame_replay: bool,
    retained_drop: Option<u64>,
    release: Option<u64>,
    reuse: Option<Reuse>,
    first: Option<Execution>,
    last: Option<Execution>,
    reads: [u64; 4],
    read_pairs: u64,
    compared_pairs: u64,
    different: u64,
    invalid: Option<&'static str>,
}

impl Watch {
    fn latest(&self) -> Revision { self.revisions[self.revision_count - 1].unwrap() }

    fn touches(&self, extent: &Range<u64>) -> bool {
        overlaps(extent, &(self.packet..self.packet + 16))
            || self.revisions.iter().flatten().any(|r| r.bytes_range().is_some_and(|r| overlaps(extent, &r)))
    }

    fn reuse(&mut self, reason: &'static str, object: u64, bytes: Range<u64>) {
        self.reuse.get_or_insert_with(|| Reuse {
            reason, tick: flightrec::now(), after_release: self.release.is_some(),
            object, start: bytes.start, end: bytes.end,
        });
    }
}

struct Trace {
    epoch: u64,
    serial: u64,
    owners: [Option<Owner>; OWNERS],
    next_owner: usize,
    history: [Option<Receipt>; HISTORY],
    next_receipt: usize,
    history_evicted: u64,
    owner_evicted: u64,
    setter_hits: u64,
    setter_refused: u64,
    last_refusal: &'static str,
    edit_hits: [u64; 4],
    grow_hits: u64,
    map_hits: u64,
    unknown_reads: u64,
    nested_reads: u64,
    cross_queue_reads: u64,
    alias_reads: u64,
    producer_ticks: u64,
    execution_ticks: u64,
    watch: Option<Watch>,
    lease: Option<Arc<Lease>>,
}

impl Trace {
    fn new(epoch: u64) -> Self {
        Self {
            epoch, serial: 0, owners: [None; OWNERS], next_owner: 0,
            history: [None; HISTORY], next_receipt: 0, history_evicted: 0, owner_evicted: 0,
            setter_hits: 0, setter_refused: 0, last_refusal: "none", edit_hits: [0; 4], grow_hits: 0,
            map_hits: 0, unknown_reads: 0, nested_reads: 0, cross_queue_reads: 0,
            alias_reads: 0, producer_ticks: 0, execution_ticks: 0, watch: None,
            lease: Some(Arc::new(Lease { epoch, packet: 0, version: 0,
                key: Key { sequence: 0, ordinal: 0, offset: 0 } })),
        }
    }

    fn construct(&mut self, object: u64, begin: u64, end: u64) {
        self.serial += 1;
        let owner = Owner { object, begin, end, generation: self.serial,
            constructed: flightrec::now(), mapping: MAP_GEN.load(Acquire) };
        self.invalidate(object, "construct", owner.storage());
        if self.watch.is_some() { return; }
        if object == 0 || begin == 0 || begin >= end || (object | begin | end) & 3 != 0 { return; }
        self.owner_evicted += u64::from(self.owners[self.next_owner].replace(owner).is_some());
        self.next_owner = (self.next_owner + 1) % OWNERS;
    }

    fn invalidate(&mut self, object: u64, reason: &'static str, extent: Range<u64>) {
        if let Some(watch) = &mut self.watch {
            if watch.command.affected(object, &extent) || watch.data.affected(object, &extent) {
                watch.reuse(reason, object, extent);
            }
        } else {
            for entry in &mut self.owners {
                if entry.is_some_and(|owner| owner.affected(object, &extent)) {
                    *entry = None;
                }
            }
        }
    }

    fn edit(&mut self, receipt: Receipt) {
        let start = receipt.tick;
        self.edit_hits[match receipt.edit {
            Edit::Open { .. } => 0, Edit::Address(_) => 1,
            Edit::Count { before: None, .. } => 2, Edit::Count { before: Some(_), .. } => 3,
        }] += 1;
        if let Some(watch) = &mut self.watch {
            if watch.packet == receipt.packet {
                watch.revise(receipt);
            } else if let Some(extent) = receipt.edit.destination(receipt.packet)
                && watch.touches(&extent)
            {
                watch.reuse("command_write_alias", receipt.packet, extent);
            } else if let Some((owner, extent)) = receipt.edit.referenced_pairs()
                && watch.touches(&extent)
            {
                watch.reuse("pair_reference", owner, extent);
            }
        } else {
            self.history_evicted += u64::from(self.history[self.next_receipt].replace(receipt).is_some());
            self.next_receipt = (self.next_receipt + 1) % HISTORY;
        }
        self.producer_ticks += flightrec::now().saturating_sub(start);
    }

    fn select(&self, encoder: u64, memory: Setter, producer: u64,
        read: impl FnOnce(u64, Owner, Revision) -> Result<[u64; PAIRS], &'static str>,
    ) -> Result<Watch, &'static str> {
        let owner = |object, bounds: (u64, u64)| {
            self.owners.iter().flatten().copied().find(|o| o.object == object
                && (o.begin, o.end) == bounds)
        };
        let command = owner(memory.cb, memory.command).ok_or("command_generation")?;
        let data = owner(memory.data_cb, memory.data).ok_or("pair_generation")?;
        let packet = memory.recorder.packet;
        let packet_range = range(packet, 16).filter(|r| command.contains(r) && r.end <= memory.cursor)
            .ok_or("command_bounds")?;
        let history = self.history[self.next_receipt..].iter().chain(&self.history[..self.next_receipt])
            .flatten().copied().filter(|r| r.packet == packet).rev();
        let mut receipts = [None; REVISIONS];
        let mut revision_count = 0;
        for receipt in history {
            if revision_count == REVISIONS { return Err("revision_cap"); }
            if receipt.tick < command.constructed { return Err("stale_command_receipt"); }
            if receipt.producer != Some(producer) { return Err("producer_order"); }
            receipts[revision_count] = Some(receipt);
            revision_count += 1;
            if matches!(receipt.edit, Edit::Open { .. }) { break; }
        }
        let mut receipts = receipts[..revision_count].iter().rev().flatten().copied().peekable();
        if !receipts.peek().is_some_and(|r| matches!(r.edit, Edit::Open { count: 0, .. })) {
            return Err("missing_open");
        }
        let mut revisions = [None; REVISIONS];
        let mut previous = None;
        for (i, receipt) in receipts.enumerate() {
            previous = Some(Revision::apply(previous, receipt, command, i + 1).ok_or("receipt_gap")?);
            revisions[i] = previous;
        }
        let revision = revisions[revision_count - 1].as_mut().unwrap();
        if revision.receipt.tick < data.constructed { return Err("stale_pair_receipt"); }
        let count = revision.count;
        if count as usize > PAIRS { return Err("pair_cap"); }
        if count == 0 || !matches!(revision.receipt.edit, Edit::Count { before: Some(before), after }
            if before.checked_add(1) == Some(after)) { return Err("missing_reset_append"); }
        let pairs = memory.recorder.pair_range(*revision, data, memory.down)?;
        if overlaps(&packet_range, &pairs) { return Err("command_pair_alias"); }
        let bytes = read(packet, data, *revision)?;
        let index = count as usize - 1;
        if bytes[index] as u32 & 0xffff != 0x204 || (bytes[index] >> 32) as u32 != memory.word {
            return Err("setter_pair");
        }
        revision.bytes = Some(bytes);
        revision.allocation = Some((memory.recorder.allocation, memory.recorder.capacity));
        Ok(Watch {
            packet, encoder, setter_word: memory.word, setter_index: index as u32, producer,
            command, data, allocation: memory.recorder.allocation, capacity: memory.recorder.capacity,
            revisions, revision_count,
            key: None, accepted_version: 0, frame_replay: false, retained_drop: None, release: None, reuse: None,
            first: None, last: None, reads: [0; 4], read_pairs: 0, compared_pairs: 0, different: 0, invalid: None,
        })
    }
}

fn checked<const N: usize>(address: u64, mapping: u64) -> Option<[u8; N]> {
    let mut bytes = [0; N];
    copy_checked_walk(address, &mut bytes, mapping).ok()?;
    Some(bytes)
}

fn dword(bytes: &[u8], at: usize) -> u32 { u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) }
fn qword(bytes: &[u8], at: usize) -> u64 { u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()) }

struct Setter {
    word: u32,
    cb: u64,
    command: (u64, u64),
    cursor: u64,
    data_cb: u64,
    data: (u64, u64),
    down: u64,
    recorder: Recorder,
}

struct Recorder {
    packet: u64,
    allocation: u64,
    capacity: u32,
    used: u32,
}

impl Recorder {
    fn read(cb: u64, mapping: u64) -> Option<Self> {
        // Context recorder at CB+1f8. A packet can begin at the
        // current cursor inside the recorder's allocation.
        let state = checked::<0x38>(cb.checked_add(0x218)?, mapping)?;
        let capacity = dword(&state, 0x34);
        Some(Self {
            packet: qword(&state, 0), allocation: qword(&state, 8), capacity,
            used: capacity.checked_sub(dword(&state, 0x24))?,
        })
    }

    fn pair_range(&self, revision: Revision, owner: Owner, down: u64) -> Result<Range<u64>, &'static str> {
        if revision.count as usize > PAIRS { return Err("pair_cap"); }
        let offset = self.used.checked_sub(revision.count).ok_or("partial_allocation")?;
        let allocation = range(self.allocation, u64::from(self.capacity) * 8)
            .filter(|extent| extent.start >= down && owner.contains(extent)).ok_or("allocation_bounds")?;
        revision.bytes_range().filter(|r| r.end <= allocation.end
            && allocation.start.checked_add(u64::from(offset) * 8) == Some(r.start)).ok_or("partial_allocation")
    }
}

impl Setter {
    fn read(encoder: u64, mapping: u64) -> Option<Self> {
        let cb = u64::from_le_bytes(checked(encoder, mapping)?);
        let word = u32::from_le_bytes(checked(encoder.checked_add(0xfc)?, mapping)?);
        if !super::clip::word_matches(super::clip::Event::Reset, Some(word)) { return None; }
        let command = checked::<24>(cb, mapping)?;
        let data_cb = u64::from_le_bytes(checked(cb.checked_add(0x200)?, mapping)?);
        let data = checked::<32>(data_cb, mapping)?;
        Some(Self {
            word, cb, command: (qword(&command, 0), qword(&command, 8)), cursor: qword(&command, 16),
            data_cb, data: (qword(&data, 0), qword(&data, 8)), down: qword(&data, 24),
            recorder: Recorder::read(cb, mapping)?,
        })
    }
}

fn snapshot(packet: u64, owner: Owner, revision: Revision, mapping: u64) -> Result<[u64; PAIRS], &'static str> {
    let count = revision.count as usize;
    if count > PAIRS { return Err("pair_cap"); }
    let pair = revision.bytes_range().filter(|r| owner.contains(r)).ok_or("pair_bounds")?;
    if overlaps(&(packet..packet + 16), &pair) { return Err("command_pair_alias"); }
    let header = checked::<16>(packet, mapping).ok_or("unreadable_header")?;
    if dword(&header, 0) != HEADER || qword(&header, 4) != revision.address || dword(&header, 12) != revision.count {
        return Err("header_changed");
    }
    let mut bytes = [0; PAIRS * 8];
    if count != 0 {
        copy_checked_walk(pair.start, &mut bytes[..count * 8], mapping).map_err(|_| "unreadable_pairs")?;
    }
    Ok(std::array::from_fn(|i| qword(&bytes, i * 8)))
}

impl Watch {
    fn current_pairs(&self, revision: &mut Revision) -> Result<(), &'static str> {
        let mapping = MAP_GEN.load(Acquire);
        let field = self.command.object.checked_add(0x200).ok_or("recorder_unreadable")?;
        let data_cb = u64::from_le_bytes(checked(field, mapping).ok_or("recorder_unreadable")?);
        if data_cb != self.data.object { return Err("data_owner_changed"); }
        let data = checked::<32>(data_cb, mapping).ok_or("recorder_unreadable")?;
        if (qword(&data, 0), qword(&data, 8)) != (self.data.begin, self.data.end) {
            return Err("data_owner_changed");
        }
        let recorder = Recorder::read(self.command.object, mapping).ok_or("recorder_unreadable")?;
        if recorder.packet != self.packet { return Err("packet_owner_changed"); }
        recorder.pair_range(*revision, self.data, qword(&data, 24))?;
        revision.bytes = Some(snapshot(self.packet, self.data, *revision, mapping)?);
        revision.allocation = Some((recorder.allocation, recorder.capacity));
        Ok(())
    }

    fn revise(&mut self, receipt: Receipt) {
        if matches!(receipt.edit, Edit::Open { .. }) {
            self.reuse(receipt.edit.name(), self.command.object, self.packet..self.packet + 16);
        } else if self.key.is_some() {
            self.invalid.get_or_insert("post_accept_edit");
        }
        if self.revision_count == REVISIONS { self.invalid.get_or_insert("revision_cap"); return; }
        if receipt.producer != Some(self.producer) { self.invalid.get_or_insert("producer_changed"); }
        let previous = (!matches!(receipt.edit, Edit::Open { .. })).then(|| self.latest());
        let Some(mut revision) = Revision::apply(previous, receipt, self.command, self.revision_count + 1) else {
            self.invalid.get_or_insert("receipt_gap");
            return;
        };
        if let Some(extent) = revision.bytes_range().filter(|extent| !self.data.contains(extent)) {
            self.reuse("pair_range_outside_owner", self.data.object, extent);
        }
        // An address patch can precede the refill's first write. Keep its
        // actual range, but take bytes only after the count update completes.
        if matches!(receipt.edit, Edit::Count { .. }) && self.reuse.is_none()
            && let Err(reason) = self.current_pairs(&mut revision)
        {
            self.invalid.get_or_insert(reason);
        }
        publish_range(revision);
        self.revisions[self.revision_count] = Some(revision);
        self.revision_count += 1;
    }
}

pub(crate) fn construct(object: u64, begin: u64, end: u64) {
    let epoch = epoch();
    if epoch != 0 { update(epoch, |trace| trace.construct(object, begin, end)); }
}

pub(crate) fn grow(object: u64) {
    let epoch = epoch();
    if epoch != 0 {
        update(epoch, |trace| {
            trace.grow_hits += 1;
            trace.invalidate(object, "grow", 0..0);
        });
    }
}

pub(super) fn mapping(start: u64, end: u64) {
    let epoch = epoch();
    if epoch != 0 {
        update(epoch, |trace| {
            trace.map_hits += 1;
            trace.invalidate(0, "mapping", start..end);
        });
    }
}

pub(crate) fn edited(packet: u64, edit: Edit) {
    let epoch = epoch();
    if epoch != 0 && packet != 0 {
        let watched = PACKET.load(Acquire);
        if watched != 0 && packet != watched {
            if !edit.destination(packet).is_some_and(|range| possibly_aliases(watched, &range))
                && !edit.referenced_pairs().is_some_and(|(_, range)| possibly_aliases(watched, &range))
            {
                return;
            }
        }
        let receipt = Receipt { packet, edit, producer: super::span::producer(), tick: flightrec::now() };
        update(epoch, |trace| trace.edit(receipt));
    }
}

pub(super) fn reset_setter(epoch: u64, encoder: u64) {
    update(epoch, |trace| {
        trace.setter_hits += 1;
        if trace.watch.is_some() { return; }
        let start = flightrec::now();
        let mapping = MAP_GEN.load(Acquire);
        let selected = super::span::producer().ok_or("missing_producer").and_then(|producer| {
            let setter = Setter::read(encoder, mapping).ok_or("setter_unreadable")?;
            trace.select(encoder, setter, producer, |packet, owner, revision| snapshot(packet, owner, revision, mapping))
        });
        match selected {
            Ok(watch) => {
                for revision in watch.revisions.iter().flatten() { publish_range(*revision); }
                PACKET.store(watch.packet, Release);
                trace.watch = Some(watch);
            }
            Err(reason) => {
                trace.setter_refused += 1;
                trace.last_refusal = reason;
            }
        }
        trace.producer_ticks += flightrec::now().saturating_sub(start);
    });
}

/// Held by the queue item, retained rewind item, and each parallel run that
/// may still read this entry. Queue completion alone is not a release.
pub(in crate::gpu) struct Lease {
    epoch: u64,
    packet: u64,
    version: usize,
    key: Key,
}

pub(in crate::gpu) fn prepare(queue: u32, buffers: &[(u64, u32)]) -> Option<Arc<Lease>> {
    let epoch = epoch();
    if epoch == 0 || queue != crate::gpu::GFX { return None; }
    let packet = PACKET.load(Acquire);
    if packet == 0 { return None; }
    let target = packet..packet + 16;
    let mut hits = buffers.iter().enumerate().filter_map(|(ordinal, &(base, words))| {
        let extent = extent(base, u64::from(words) * 4)?;
        overlaps(&target, &extent).then_some((ordinal, extent))
    });
    let (ordinal, entry) = hits.next()?;
    if hits.next().is_some() || entry.start & 3 != 0 || entry.start > packet || entry.end < target.end {
        update(epoch, |trace| {
            if let Some(watch) = &mut trace.watch { watch.invalid.get_or_insert("ambiguous_entry"); }
        });
        return None;
    }
    update(epoch, |trace| {
        let watch = trace.watch.as_mut()?;
        if watch.key.is_some() {
            watch.reuse("resubmitted", watch.command.object, target);
            return None;
        }
        let Some(mut lease) = trace.lease.take() else {
            watch.invalid.get_or_insert("submit_in_flight");
            return None;
        };
        let fields = Arc::get_mut(&mut lease)?;
        fields.packet = packet;
        fields.version = watch.latest().version;
        fields.key = Key { sequence: 0, ordinal, offset: packet - entry.start };
        Some(lease)
    })?
}

impl Lease {
    /// Constant-size metadata only. Called at the queue's sequence assignment.
    pub(in crate::gpu) fn accept(lease: &mut Arc<Self>, sequence: u64, frame_replay: bool) {
        let Some(lease) = Arc::get_mut(lease) else { return };
        let key = Key { sequence, ..lease.key };
        let accepted = update(lease.epoch, |trace| {
            let Some(watch) = &mut trace.watch else { return false };
            if watch.packet != lease.packet { return false; }
            if watch.key.is_some() {
                watch.reuse("resubmitted", watch.command.object, watch.packet..watch.packet + 16);
                return false;
            }
            if watch.latest().version != lease.version {
                watch.invalid.get_or_insert("edit_during_submit");
                return false;
            }
            watch.key = Some(key);
            watch.accepted_version = lease.version;
            watch.frame_replay = frame_replay;
            true
        });
        if accepted == Some(true) { lease.key = key; }
    }

    pub(in crate::gpu) fn enter(lease: &Arc<Self>, ordinal: usize, replay: bool) -> Option<Scope> {
        (lease.key.sequence != 0 && lease.key.ordinal == ordinal && epoch() == lease.epoch)
            .then(|| Scope::enter(ScopeValue::Entry(Origin {
                lease: Arc::clone(lease), role: if replay { Role::Replay } else { Role::Main },
            })))
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        if self.key.sequence == 0 || epoch() != self.epoch { return; }
        update(self.epoch, |trace| {
            let Some(watch) = &mut trace.watch else { return };
            if watch.key == Some(self.key) {
                let tick = flightrec::now();
                watch.retained_drop = Some(tick);
                if watch.first.is_some() && watch.reuse.is_none() && !watch.frame_replay {
                    watch.release = Some(tick);
                }
            }
        });
    }
}

#[derive(Clone)]
pub(in crate::gpu) struct Origin { lease: Arc<Lease>, role: Role }

impl Origin {
    pub(in crate::gpu) fn current() -> Option<Self> {
        if epoch() == 0 { return None; }
        CURRENT.with(|current| match &*current.borrow() {
            Some(ScopeValue::Entry(origin)) => Some(origin.clone()),
            _ => None,
        })
    }

    pub(in crate::gpu) fn helper(&self) -> Option<Scope> {
        if self.lease.epoch != epoch() { return None; }
        let role = match self.role { Role::Replay | Role::ReplayHelper => Role::ReplayHelper, _ => Role::Helper };
        Some(Scope::enter(ScopeValue::Entry(Self { role, lease: Arc::clone(&self.lease) })))
    }
}

enum ScopeValue { Entry(Origin), Nested }
thread_local! { static CURRENT: RefCell<Option<ScopeValue>> = const { RefCell::new(None) }; }

pub(in crate::gpu) struct Scope(Option<ScopeValue>);

impl Scope {
    fn enter(value: ScopeValue) -> Self { Self(CURRENT.with(|current| current.replace(Some(value)))) }

    pub(in crate::gpu) fn nested() -> Option<Self> {
        (epoch() != 0).then(|| Self::enter(ScopeValue::Nested))
    }
}

impl Drop for Scope {
    fn drop(&mut self) { CURRENT.with(|current| current.replace(self.0.take())); }
}

/// Observe the result of the real loads. No guest bytes are fetched here.
pub(in crate::gpu) struct Read {
    epoch: u64,
    key: Key,
    expected: Option<[u64; PAIRS]>,
    result: Execution,
}

fn possibly_aliases(watched: u64, extent: &Range<u64>) -> bool {
    let end = PAIR_END.load(Acquire);
    overlaps(extent, &(PAIR_BEGIN.load(Relaxed)..end)) || overlaps(extent, &(watched..watched + 16))
}

impl Read {
    pub(in crate::gpu) fn begin(packet: u64, header: u32, address: u64, count: u32, compute: bool) -> Option<Self> {
        let epoch = epoch();
        if epoch == 0 { return None; }
        let watched = PACKET.load(Acquire);
        if watched == 0 { return None; }
        if packet != watched {
            let extent = extent(address, u64::from(count) * 8)?;
            if !possibly_aliases(watched, &extent) { return None; }
        }
        CURRENT.with(|current| {
            let current = current.borrow();
            update(epoch, |trace| {
                let watch = trace.watch.as_mut()?;
                if packet != watch.packet {
                    if extent(address, u64::from(count) * 8).is_some_and(|r| watch.touches(&r)) {
                        trace.alias_reads += 1;
                        if compute { trace.cross_queue_reads += 1; }
                        if matches!(*current, Some(ScopeValue::Nested)) { trace.nested_reads += 1; }
                        watch.reuse("pair_read_alias", packet, address..address + u64::from(count) * 8);
                    }
                    return None;
                }
                let Some(ScopeValue::Entry(origin)) = &*current else {
                    trace.unknown_reads += 1;
                    if compute { trace.cross_queue_reads += 1; }
                    if matches!(*current, Some(ScopeValue::Nested)) { trace.nested_reads += 1; }
                    watch.reuse("unbound_read", packet, packet..packet + 16);
                    return None;
                };
                if origin.lease.epoch != epoch || watch.key != Some(origin.lease.key) || compute {
                    trace.unknown_reads += 1;
                    if compute { trace.cross_queue_reads += 1; }
                    return None;
                }
                if count == 0 || count as usize > PAIRS {
                    watch.invalid.get_or_insert("execution_pair_cap");
                    return None;
                }
                let revision = watch.revisions[watch.accepted_version - 1]?;
                let expected = (revision.address == address && revision.count == count && header == HEADER)
                    .then_some(revision.bytes).flatten();
                if expected.is_none() { watch.invalid.get_or_insert("execution_header_or_bytes"); }
                Some(Self {
                    epoch, key: origin.lease.key, expected,
                    result: Execution {
                        role: origin.role, started: flightrec::now(), last_pair: 0,
                        revision: revision.version, header, address, count, differences: expected.map(|_| 0),
                        bytes: [0; PAIRS],
                    },
                })
            })?
        })
    }

    pub(in crate::gpu) fn pair(&mut self, i: usize, offset: u32, word: u32) {
        if i + 1 == self.result.count as usize { self.result.last_pair = flightrec::now(); }
        let pair = (u64::from(word) << 32) | u64::from(offset);
        self.result.bytes[i] = pair;
        if let (Some(expected), Some(different)) = (&self.expected, &mut self.result.differences) {
            *different += u32::from(pair != expected[i]);
        }
    }

    pub(in crate::gpu) fn unreadable(self) {
        update(self.epoch, |trace| {
            if let Some(watch) = &mut trace.watch { watch.invalid.get_or_insert("execution_unreadable"); }
        });
    }

    pub(in crate::gpu) fn finish(self) {
        update(self.epoch, |trace| {
            let Some(watch) = trace.watch.as_mut().filter(|watch| watch.key == Some(self.key)) else { return };
            trace.execution_ticks += self.result.last_pair.saturating_sub(self.result.started);
            watch.reads[self.result.role as usize] += 1;
            watch.read_pairs += u64::from(self.result.count);
            if let Some(different) = self.result.differences {
                watch.compared_pairs += u64::from(self.result.count);
                watch.different += u64::from(different);
            }
            if watch.first.as_ref().is_none_or(|first| self.result.last_pair < first.last_pair) {
                let first = watch.first.replace(self.result);
                if watch.last.is_none() { watch.last = first; }
            } else if watch.last.as_ref().is_none_or(|last| self.result.last_pair >= last.last_pair) {
                watch.last = Some(self.result);
            }
        });
    }
}

fn words(out: &mut String, bytes: Option<&[u64; PAIRS]>, count: u32) {
    let Some(bytes) = bytes else { let _ = write!(out, "-"); return; };
    for (i, pair) in bytes[..count as usize].iter().enumerate() {
        let separator = if i == 0 { "" } else { "," };
        let _ = write!(out, "{separator}{:08x}:{:08x}", *pair as u32, pair >> 32);
    }
}

pub(super) fn render(out: &mut String, label: &str, view: Option<u32>, epoch: u64) {
    let state = TRACE.lock();
    let Some(trace) = state.as_ref().filter(|trace| trace.epoch == epoch) else { return };
    let view = view.map_or_else(|| "-".to_owned(), |view| view.to_string());
    let [opens, addresses, sets, adds] = trace.edit_hits;
    let dropped = DROPPED.load(Relaxed) as u32;
    let _ = writeln!(out, "NPASS PAIR_LIFETIME label={label} view={view} epoch={epoch} setter=reset_903871 hits={} refused={} last_refusal={} first_block={} open={opens} address={addresses} count_set={sets} append_count={adds} grow={} map={} dropped={dropped} history_evicted={} owner_evicted={} raw_reads={} nested_reads={} cross_queue_reads={} alias_reads={} producer_ticks={} execution_window_ticks={} tick_hz={} unproved=raw_writes,physical_aliases,planner_reads,external_frame_replay",
        trace.setter_hits, trace.setter_refused, trace.last_refusal, u8::from(trace.watch.is_some()), trace.grow_hits, trace.map_hits,
        trace.history_evicted, trace.owner_evicted, trace.unknown_reads, trace.nested_reads, trace.cross_queue_reads,
        trace.alias_reads, trace.producer_ticks, trace.execution_ticks, flightrec::frequency_hz());
    let Some(watch) = &trace.watch else { return };
    let [main, helper, replay, replay_helper] = watch.reads;
    let (sequence, ordinal, offset) = watch.key.map_or((0, "-".into(), "-".into()), |key|
        (key.sequence, key.ordinal.to_string(), format!("{:#x}", key.offset)));
    let release = if dropped != 0 { "loss".into() }
        else if let Some(tick) = watch.release { tick.to_string() }
        else if watch.frame_replay { "frame_replay_unknown".into() }
        else if watch.reuse.is_some() { "reuse_before_release".into() }
        else if watch.key.is_none() { "no_accepted_entry".into() }
        else if watch.first.is_none() { "no_execution".into() }
        else { "still_retained".into() };
    let retained_drop = watch.retained_drop.map_or_else(|| "-".into(), |tick| tick.to_string());
    let _ = writeln!(out, "NPASS PAIR_BLOCK encoder={:#x} setter_word={:#x} setter_index={} producer={} packet={:#x} command_cb={:#x} command_begin={:#x} command_end={:#x} command_gen={} command_map={} data_cb={:#x} data_begin={:#x} data_end={:#x} data_gen={} data_map={} allocation={:#x} capacity={} sequence={sequence} ordinal={ordinal} offset={offset} accepted_revision={} main={main} helper={helper} replay={replay} replay_helper={replay_helper} pairs={} compared={} unknown_pairs={} different={} retained_drop={retained_drop} release={release} frame_replay={} invalid={}",
        watch.encoder, watch.setter_word, watch.setter_index, watch.producer, watch.packet,
        watch.command.object, watch.command.begin, watch.command.end, watch.command.generation, watch.command.mapping,
        watch.data.object, watch.data.begin, watch.data.end, watch.data.generation, watch.data.mapping,
        watch.allocation, watch.capacity, watch.accepted_version, watch.read_pairs, watch.compared_pairs,
        watch.read_pairs - watch.compared_pairs, watch.different,
        u8::from(watch.frame_replay), watch.invalid.unwrap_or("none"));
    for revision in watch.revisions.iter().flatten() {
        let (allocation, capacity) = revision.allocation.map_or_else(|| ("-".to_owned(), "-".to_owned()),
            |(address, count)| (format!("{address:#x}"), count.to_string()));
        let _ = write!(out, "NPASS PAIR_REV revision={} tick={} edit={} address={:#x} count={} allocation={allocation} capacity={capacity} bytes=",
            revision.version, revision.receipt.tick, revision.receipt.edit.name(), revision.address, revision.count);
        words(out, revision.bytes.as_ref(), revision.count);
        out.push('\n');
    }
    for (edge, read) in [("first", &watch.first), ("last", &watch.last)] {
        if let Some(read) = read.as_ref().or(watch.first.as_ref()) {
            let different = read.differences.map_or_else(|| "-".into(), |n| n.to_string());
            let _ = write!(out, "NPASS PAIR_READ edge={edge} role={:?} start={} last_pair={} revision={} header={:#x} address={:#x} count={} different={different} bytes=",
                read.role, read.started, read.last_pair, read.revision, read.header, read.address, read.count);
            words(out, Some(&read.bytes), read.count);
            out.push('\n');
        }
    }
    if let Some(reuse) = &watch.reuse {
        let _ = writeln!(out, "NPASS PAIR_REUSE reason={} tick={} after_release={} object={:#x} begin={:#x} end={:#x}",
            reuse.reason, reuse.tick, u8::from(reuse.after_release), reuse.object, reuse.start, reuse.end);
    } else {
        let _ = writeln!(out, "NPASS PAIR_REUSE reason=unobserved");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ARM: u64 = 73;
    const COMMAND: u64 = 0x1000;
    const PACKET_ADDR: u64 = 0x1020;
    const PAIR_ADDRESS: u64 = 0x2818;
    const PRODUCER: u64 = 2;
    const WORD: u32 = 0x0400_0000;
    static TEST: Mutex<()> = Mutex::new(());

    fn fixture(count: u32) -> (Trace, Setter) {
        let mut trace = Trace::new(ARM);
        trace.construct(0x9000, 0x1000, 0x2000);
        trace.construct(0xa000, 0x2000, 0x3000);
        for edit in [Edit::Open { owner: 0x9000, address: 0x2808, count: 0 },
            Edit::Address(PAIR_ADDRESS), Edit::Count { before: Some(0), after: count }]
        {
            trace.edit(Receipt { packet: PACKET_ADDR, producer: Some(PRODUCER), tick: flightrec::now(), edit });
        }
        let setter = Setter {
            word: WORD, cb: 0x9000, command: (0x1000, 0x2000), cursor: 0x10a0,
            data_cb: 0xa000, data: (0x2000, 0x3000), down: 0x2800,
            recorder: Recorder { packet: PACKET_ADDR, allocation: 0x2800, capacity: 40, used: 4 },
        };
        (trace, setter)
    }

    fn selected() -> Watch {
        let (trace, setter) = fixture(1);
        trace.select(0x7000, setter, PRODUCER, |_, _, revision| {
            assert_eq!(revision.bytes_range(), Some(PAIR_ADDRESS..PAIR_ADDRESS + 8));
            let mut bytes = [0; PAIRS];
            bytes[0] = (u64::from(WORD) << 32) | 0x204;
            Ok(bytes)
        }).ok().unwrap()
    }

    fn session(run: impl FnOnce()) {
        let _serial = TEST.lock();
        arm(ARM);
        struct Stop;
        impl Drop for Stop { fn drop(&mut self) { stop(); } }
        let _stop = Stop;
        let watch = selected();
        publish_range(watch.latest());
        update(ARM, |trace| trace.watch = Some(watch));
        PACKET.store(PACKET_ADDR, Release);
        run();
    }

    fn accept() -> Arc<Lease> {
        let mut lease = prepare(crate::gpu::GFX, &[(0x3000, 2), (COMMAND, 64)]).unwrap();
        Lease::accept(&mut lease, 17, false);
        assert_eq!(lease.key, Key { sequence: 17, ordinal: 1, offset: 0x20 });
        lease
    }

    fn sample(word: u32) {
        let mut sample = Read::begin(PACKET_ADDR, HEADER, PAIR_ADDRESS, 1, false).unwrap();
        sample.pair(0, 0x204, word);
        sample.finish();
    }

    fn inspect<T>(f: impl FnOnce(&Watch) -> T) -> T {
        update(ARM, |trace| f(trace.watch.as_ref().unwrap())).unwrap()
    }

    #[test]
    fn pair_trace_partial_allocation_receipts_and_cap() {
        let watch = selected();
        assert_eq!(watch.revision_count, 3);
        assert_eq!(watch.revisions[0].unwrap().address, 0x2808);
        assert_eq!(watch.revisions[1].unwrap().count, 0);
        assert_eq!(watch.latest().bytes.unwrap()[0], (u64::from(WORD) << 32) | 0x204);
        let (trace, setter) = fixture(PAIRS as u32 + 1);
        assert_eq!(trace.select(0x7000, setter, PRODUCER, |_, _, _| panic!("cap must precede read")).err(), Some("pair_cap"));
    }

    #[test]
    fn pair_trace_queue_completion_is_not_release() {
        session(|| {
            let lease = accept();
            let retained = Arc::clone(&lease);
            {
                let _scope = Lease::enter(&lease, 1, false).unwrap();
                sample(WORD);
            }
            drop(lease);
            assert!(inspect(|watch| watch.retained_drop.is_none() && watch.release.is_none()));
            drop(retained);
            assert!(inspect(|watch| watch.retained_drop.is_some() && watch.release == watch.retained_drop));
            {
                let _nested = Scope::nested().unwrap();
                assert!(Read::begin(0x9080, HEADER, PAIR_ADDRESS, 1, false).is_none());
            }
            assert!(inspect(|watch| watch.reuse.as_ref().is_some_and(|reuse|
                reuse.reason == "pair_read_alias" && reuse.after_release)));
        });
    }

    #[test]
    fn pair_trace_replay_helper_and_reuse_before_release() {
        session(|| {
            let lease = accept();
            {
                let _scope = Lease::enter(&lease, 1, false).unwrap();
                sample(WORD);
            }
            let helper = {
                let _scope = Lease::enter(&lease, 1, true).unwrap();
                sample(WORD);
                Origin::current().unwrap()
            };
            drop(lease);
            assert!(inspect(|watch| watch.release.is_none()));
            {
                let _scope = helper.helper().unwrap();
                sample(0);
            }
            construct(0xa000, 0x2000, 0x3000);
            drop(helper);
            inspect(|watch| {
                assert_eq!(watch.reads, [1, 0, 1, 1]);
                assert_eq!(watch.compared_pairs, 3);
                assert_eq!(watch.first.as_ref().unwrap().differences, Some(0));
                assert_eq!(watch.last.as_ref().unwrap().differences, Some(1));
                assert_eq!(watch.reuse.as_ref().unwrap().reason, "construct");
                assert!(!watch.reuse.as_ref().unwrap().after_release);
                assert!(watch.retained_drop.is_some());
                assert!(watch.release.is_none());
            });
        });
    }

    #[test]
    fn pair_trace_off_does_not_record_work() {
        let _serial = TEST.lock();
        arm(ARM);
        stop();
        construct(0x9000, 0x1000, 0x2000);
        edited(PACKET_ADDR, Edit::Address(PAIR_ADDRESS));
        assert!(prepare(crate::gpu::GFX, &[(COMMAND, 64)]).is_none());
        assert!(Read::begin(PACKET_ADDR, HEADER, PAIR_ADDRESS, 1, false).is_none());
        assert!(Origin::current().is_none());
        let guard = TRACE.lock();
        let trace = guard.as_ref().unwrap();
        assert_eq!(trace.next_owner, 0);
        assert_eq!(trace.edit_hits, [0; 4]);
        assert!(trace.watch.is_none());
    }
}
