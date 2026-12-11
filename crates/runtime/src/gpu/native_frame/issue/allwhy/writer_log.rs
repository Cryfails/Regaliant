//! Typed replay evidence in the existing refused-write interval index.
#![allow(dead_code)] // The draw/image producers and sealed consumers land in subsequent pieces.

use super::{At, GuestRange, SpanSource, WriteSpan, WriterIndex, Writes};
use super::super::seam::Unrun;
use std::collections::{BTreeMap, BTreeSet};
use std::mem::size_of;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

const FRAME_BUDGET: usize = 16 * 1024 * 1024;
// Includes the compact span and conservative headroom for interval-tree node growth.
const EXECUTED_INTERVAL_CHARGE: usize = 1024;
const RESOLVER_MARK_CHARGE: usize = 256;
const OWNER_NODE_CHARGE: usize = 256;
const INDEX_ENTRY_SCRATCH: usize = 128;
const SCRATCH_HEADROOM: usize = 64 * 1024;
static NEXT_FRAME: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct WriterPrefix {
    frame: u64,
    cutoff: u64,
}

impl From<WriterPrefix> for rdna::seal::WriterRead {
    fn from(prefix: WriterPrefix) -> Self {
        Self { frame: prefix.frame, position: prefix.cutoff }
    }
}

impl WriterPrefix {
    pub(crate) fn frame(self) -> u64 { self.frame }
    pub(crate) fn read_position(self) -> u64 { self.cutoff }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct WriteVersion {
    pub frame: u64,
    pub position: u64,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct WriterOwner {
    pub at: At,
    pub opcode: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Predication {
    Unconditional,
    Unproved,
    Unknown,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Home {
    Arena,
    Resident,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ImageVersion {
    pub incarnation: u64,
    pub aspect: u32,
    pub mip: u32,
    pub layer: u32,
    pub home: Home,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Resource {
    Buffer,
    Image(ImageVersion),
    LegacyImage,
    /// A device-selected output with no proved backing or resident view.
    Unknown,
}

impl Resource {
    fn visible_in(self, read: Self) -> bool {
        let arena = |resource| {
            matches!(
                resource,
                Self::Buffer
                    | Self::Image(ImageVersion {
                        home: Home::Arena,
                        ..
                    })
            )
        };
        self == Self::Unknown || (arena(self) && arena(read)) || self == read
    }
}

/// `Masked` holds sorted, disjoint nonempty byte runs within the envelope, in guest addresses.
/// Borrow the proof at publication so its owned copy is charged before entering the log.
#[derive(Clone, Debug)]
pub(crate) enum Extent<'a> {
    Exact(Range<u64>),
    Masked {
        envelope: Range<u64>,
        runs: &'a [Range<u64>],
    },
    Unresolved(Range<u64>),
    Conservative {
        envelope: Range<u64>,
        reason: &'static str,
    },
}

impl Extent<'_> {
    pub(crate) fn exact(range: GuestRange) -> Option<Self> {
        let end = range.base.checked_add(range.len)?;
        (range.base < end).then_some(Self::Exact(range.base..end))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Strength {
    Definite,
    May,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Origin {
    pub prefix: WriterPrefix,
    pub read: ReadVersion,
    pub source: GuestRange,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Effect {
    UnrunNote {
        refused_ordinal: usize,
        legacy_cmd: u64,
    },
    Executed(Strength),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ExecutedWrite {
    pub owner: Option<WriterOwner>,
    pub strength: Strength,
    pub resource: Resource,
    pub predication: Predication,
    pub origin: Option<Origin>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Recording {
    Reserved,
    QueuedCp,
    Recorded(usize),
    Cancelled,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FenceState {
    Pending,
    Complete,
    Failed,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Reservation {
    frame: u64,
    record: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Executed {
    version: WriteVersion,
    owner: Option<usize>,
    resource: Resource,
    effect: Effect,
    recording: Recording,
    predication: Predication,
    origin: Option<Origin>,
    mask: Option<Range<usize>>,
    reach_unproved: Option<&'static str>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Refused {
    version: WriteVersion,
    owner: Option<usize>,
    effect: Effect,
    resource: Resource,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct RefusedWrite {
    pub version: WriteVersion,
    pub owner: Option<WriterOwner>,
    pub effect: Effect,
    pub resource: Resource,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Unrecorded {
    NoWriter,
    UnknownOwner,
    PendingRecord,
    PendingFence,
    FailedFence,
    OtherHome,
    OtherVersion,
    StaleFrame,
    Budget,
}

impl Unrecorded {
    pub(crate) fn reason(self) -> &'static str {
        match self {
            Self::NoWriter => "writer_unrecorded",
            Self::UnknownOwner => "writer_owner_unrecorded",
            Self::PendingRecord => "writer_record_pending",
            Self::PendingFence => "writer_fence_pending",
            Self::FailedFence => "writer_fence_failed",
            Self::OtherHome => "writer_home_unproved",
            Self::OtherVersion => "writer_version_unproved",
            Self::StaleFrame => "writer_frame_mismatch",
            Self::Budget => "writer_log_budget",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ReadVersion {
    Ordered(Resource),
    Exact(Resource, WriteVersion),
    Saved(Resource),
    CpuMirror(Resource),
}

impl ReadVersion {
    fn home(self) -> Resource {
        match self {
            Self::Ordered(home)
            | Self::Exact(home, _)
            | Self::Saved(home)
            | Self::CpuMirror(home) => home,
        }
    }

    fn accepts(self, version: WriteVersion) -> bool {
        match self {
            Self::Ordered(_) => true,
            Self::Exact(_, required) => required == version,
            Self::Saved(_) | Self::CpuMirror(_) => false,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Producer {
    pub owner: Option<WriterOwner>,
    pub version: WriteVersion,
    pub resource: Resource,
    pub predication: Predication,
    pub origin: Option<Origin>,
    pub reach_unproved: Option<&'static str>,
    pub uncertainty: Option<Unrecorded>,
    pub fence_epoch: Option<usize>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Attribution<'a> {
    Known(WriterOwner, WriteVersion),
    // The explicit base is None for the frame-start or otherwise unknown byte version.
    Candidates {
        base: Option<Producer>,
        later: &'a [Producer],
    },
    Unrecorded(Unrecorded),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct WriterPiece<'a> {
    pub bytes: Range<u64>,
    pub result: Attribution<'a>,
    // Includes the physical producer's write home, predication and any source prefix.
    pub base: Option<Producer>,
    pub refused: &'a [RefusedWrite],
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Execution {
    frame: u64,
    next: u64,
    first_omitted: Option<u64>,
    budget: usize,
    append_budget: usize,
    charged: usize,
    // A refused note's ordinal is its slot. Its extent is already in the legacy interval entry.
    notes: Vec<Refused>,
    executed: Vec<Executed>,
    owners: Vec<WriterOwner>,
    owner_index: BTreeMap<WriterOwner, usize>,
    last_owner: Option<usize>,
    masks: Vec<Range<u64>>,
    fences: Vec<FenceState>,
    resolver_reads: BTreeMap<(u32, u64), WriterPrefix>,
    queued_start: Option<usize>,
}

impl Execution {
    fn new(budget: usize) -> Self {
        let frame = NEXT_FRAME.fetch_add(1, Ordering::Relaxed);
        Self {
            frame,
            next: 0,
            first_omitted: None,
            budget,
            append_budget: budget - SCRATCH_HEADROOM.min(budget / 3),
            charged: size_of::<Self>(),
            notes: Vec::new(),
            executed: Vec::new(),
            owners: Vec::new(),
            owner_index: BTreeMap::new(),
            last_owner: None,
            masks: Vec::new(),
            fences: Vec::new(),
            resolver_reads: BTreeMap::new(),
            queued_start: None,
        }
    }

    fn position(&mut self) -> WriteVersion {
        let position = self.next;
        self.next += 1;
        WriteVersion {
            frame: self.frame,
            position,
        }
    }

    fn omit(&mut self, position: u64) {
        self.first_omitted = Some(self.first_omitted.map_or(position, |old| old.min(position)));
    }

    fn charge(&mut self, bytes: usize) -> bool {
        charge(&mut self.charged, self.append_budget, bytes)
    }

    fn intern_owner(&mut self, owner: Option<WriterOwner>) -> Result<Option<usize>, Unrecorded> {
        let Some(owner) = owner else {
            return Ok(None);
        };
        if let Some(id) = self.last_owner.filter(|&id| self.owners[id] == owner) {
            return Ok(Some(id));
        }
        let id = if let Some(&id) = self.owner_index.get(&owner) {
            id
        } else {
            if !self.charge(OWNER_NODE_CHARGE)
                || !reserve(&mut self.owners, 1, &mut self.charged, self.append_budget)
            {
                return Err(Unrecorded::Budget);
            }
            let id = self.owners.len();
            self.owners.push(owner);
            self.owner_index.insert(owner, id);
            id
        };
        self.last_owner = Some(id);
        Ok(Some(id))
    }

    fn refused_write(&self, ordinal: usize) -> RefusedWrite {
        let note = self.notes[ordinal];
        RefusedWrite {
            version: note.version,
            owner: note.owner.map(|id| self.owners[id]),
            effect: note.effect,
            resource: note.resource,
        }
    }

    pub(super) fn note(
        &mut self,
        ordinal: usize,
        cmd: u64,
        image: bool,
        owner: Option<WriterOwner>,
    ) {
        let version = self.position();
        if self.first_omitted.is_some() {
            return;
        }
        if !reserve(&mut self.notes, 1, &mut self.charged, self.append_budget) {
            self.omit(version.position);
            return;
        }
        let Ok(owner) = self.intern_owner(owner) else {
            self.omit(version.position);
            return;
        };
        debug_assert_eq!(ordinal, self.notes.len());
        self.notes.push(Refused {
            version,
            owner,
            effect: Effect::UnrunNote {
                refused_ordinal: ordinal,
                legacy_cmd: cmd,
            },
            resource: if image {
                Resource::LegacyImage
            } else {
                Resource::Buffer
            },
        });
    }

    fn finish_record(&mut self, record: usize, success: bool) {
        let write = &self.executed[record];
        if !matches!(write.recording, Recording::Reserved | Recording::QueuedCp) {
            return;
        }
        if !success {
            self.executed[record].recording = Recording::Cancelled;
            return;
        }
        if self.fences.last() != Some(&FenceState::Pending) {
            debug_assert!(self.fences.len() < self.fences.capacity());
            self.fences.push(FenceState::Pending);
        }
        self.executed[record].recording = Recording::Recorded(self.fences.len() - 1);
    }

    fn producer(&self, write: &Executed, read: ReadVersion) -> Producer {
        let uncertainty = match write.recording {
            Recording::Reserved | Recording::QueuedCp => Some(Unrecorded::PendingRecord),
            Recording::Recorded(fence) => match self.fences[fence] {
                FenceState::Pending => Some(Unrecorded::PendingFence),
                FenceState::Failed => Some(Unrecorded::FailedFence),
                FenceState::Complete if !write.resource.visible_in(read.home()) => {
                    Some(Unrecorded::OtherHome)
                }
                FenceState::Complete if !read.accepts(write.version) => {
                    Some(Unrecorded::OtherVersion)
                }
                FenceState::Complete if write.owner.is_none() => Some(Unrecorded::UnknownOwner),
                FenceState::Complete => None,
            },
            Recording::Cancelled => unreachable!("cancelled reservations do not reach attribution"),
        };
        Producer {
            owner: write.owner.map(|id| self.owners[id]),
            version: write.version,
            resource: write.resource,
            predication: write.predication,
            origin: write.origin,
            reach_unproved: write.reach_unproved,
            uncertainty,
            fence_epoch: match write.recording {
                Recording::Recorded(epoch) => Some(epoch),
                _ => None,
            },
        }
    }
}

fn charge(used: &mut usize, budget: usize, bytes: usize) -> bool {
    if bytes > budget.saturating_sub(*used) {
        return false;
    }
    *used += bytes;
    true
}

fn reserve<T>(entries: &mut Vec<T>, additional: usize, used: &mut usize, budget: usize) -> bool {
    let needed = entries.len().saturating_add(additional);
    if needed <= entries.capacity() {
        return true;
    }
    let old = entries.capacity();
    let available = budget.saturating_sub(*used) / size_of::<T>();
    if needed - old > available {
        return false;
    }
    let capacity = needed.max(
        old.saturating_mul(2)
            .max(4)
            .min(old.saturating_add(available)),
    );
    let bytes = (capacity - old) * size_of::<T>();
    *used += bytes;
    if entries.try_reserve_exact(capacity - entries.len()).is_ok() {
        return true;
    }
    *used -= bytes;
    false
}

impl WriterIndex {
    pub(super) fn enable_execution(&mut self) {
        debug_assert_eq!(self.log_len, 0);
        self.execution = Some(Box::new(Execution::new(FRAME_BUDGET)));
    }

    pub(super) fn take_prefix(&mut self) -> Option<WriterPrefix> {
        let execution = self.execution.as_mut()?;
        let version = execution.position();
        Some(WriterPrefix {
            frame: version.frame,
            cutoff: version.position,
        })
    }

    pub(super) fn mark_resolver_read(&mut self, at: At) {
        let Some(prefix) = self.take_prefix() else {
            return;
        };
        let execution = self.execution.as_mut().unwrap();
        if execution.first_omitted.is_some() {
            return;
        }
        let key = (at.queue, at.seq);
        if execution.resolver_reads.contains_key(&key) || execution.charge(RESOLVER_MARK_CHARGE) {
            execution.resolver_reads.insert(key, prefix);
        } else {
            execution.omit(prefix.cutoff);
        }
    }

    pub(super) fn resolver_read(&self, queue: u32, seq: u64) -> Result<WriterPrefix, Unrecorded> {
        let execution = self.execution.as_ref().ok_or(Unrecorded::StaleFrame)?;
        execution.resolver_reads.get(&(queue, seq)).copied().ok_or(
            if execution.first_omitted.is_some() {
                Unrecorded::Budget
            } else {
                Unrecorded::NoWriter
            },
        )
    }

    pub(super) fn reserve_write(
        &mut self,
        extent: Extent<'_>,
        write: ExecutedWrite,
        queued_cp: bool,
    ) -> Option<Reservation> {
        let execution = self.execution.as_mut()?;
        let (range, runs, strength, reach_unproved) = match extent {
            Extent::Exact(range) => (range, None, write.strength, None),
            Extent::Unresolved(range) => (range, None, Strength::May, Some("writer_store_reach_unproved")),
            Extent::Conservative { envelope, reason } => (envelope, None, Strength::May, Some(reason)),
            Extent::Masked { envelope, runs } => {
                if runs.is_empty() {
                    return None;
                }
                let valid = runs
                    .iter()
                    .all(|r| !r.is_empty() && envelope.start <= r.start && r.end <= envelope.end)
                    && runs.windows(2).all(|w| w[0].end <= w[1].start);
                if !valid {
                    let position = execution.position().position;
                    execution.omit(position);
                    return None;
                }
                (envelope, Some(runs), write.strength, None)
            }
        };
        if range.is_empty() {
            return None;
        }
        let version = execution.position();
        if execution.first_omitted.is_some() {
            return None;
        }
        let possible_new_fences = execution.executed.len() + 1 - execution.fences.len();
        if !execution.charge(EXECUTED_INTERVAL_CHARGE)
            || !reserve(
                &mut execution.executed,
                1,
                &mut execution.charged,
                execution.append_budget,
            )
            || !reserve(
                &mut execution.masks,
                runs.map_or(0, |runs| runs.len()),
                &mut execution.charged,
                execution.append_budget,
            )
            || !reserve(
                &mut execution.fences,
                possible_new_fences,
                &mut execution.charged,
                execution.append_budget,
            )
        {
            execution.omit(version.position);
            return None;
        }
        let Ok(owner) = execution.intern_owner(write.owner) else {
            execution.omit(version.position);
            return None;
        };
        let mask = runs.map(|runs| {
            let start = execution.masks.len();
            execution.masks.extend_from_slice(runs);
            start..execution.masks.len()
        });
        let record = execution.executed.len();
        let recording = if queued_cp {
            execution.queued_start.get_or_insert(record);
            Recording::QueuedCp
        } else {
            Recording::Reserved
        };
        execution.executed.push(Executed {
            version,
            owner,
            resource: write.resource,
            effect: Effect::Executed(strength),
            recording,
            predication: write.predication,
            origin: write.origin,
            mask,
            reach_unproved,
        });
        self.update(WriteSpan {
            start: range.start,
            end: range.end,
            source: SpanSource::Executed(record),
        });
        Some(Reservation {
            frame: version.frame,
            record,
        })
    }

    pub(super) fn finish_write(&mut self, reservation: Reservation, success: bool) {
        if let Some(execution) = self
            .execution
            .as_mut()
            .filter(|e| e.frame == reservation.frame)
        {
            execution.finish_record(reservation.record, success);
        }
    }

    pub(super) fn finish_cp_batch(&mut self, success: bool) {
        let Some(execution) = self.execution.as_mut() else {
            return;
        };
        let Some(start) = execution.queued_start.take() else {
            return;
        };
        for index in start..execution.executed.len() {
            if execution.executed[index].recording == Recording::QueuedCp {
                execution.finish_record(index, success);
            }
        }
    }

    fn writer_fence(&mut self, success: bool) {
        if let Some(state) = self
            .execution
            .as_mut()
            .and_then(|execution| execution.fences.last_mut())
            && *state == FenceState::Pending
        {
            *state = if success {
                FenceState::Complete
            } else {
                FenceState::Failed
            };
        }
    }

    /// Stream coalesced results for a held frame/prefix. The callback runs under the index's
    /// shared lock and must neither re-enter it nor retain scratch. The caller still needs its
    /// own source synchronization/value-version proof before consuming a seal decision.
    pub(super) fn visit_attribution(
        &self,
        prefix: WriterPrefix,
        bytes: Range<u64>,
        read: ReadVersion,
        visit: impl FnMut(WriterPiece<'_>),
    ) -> Result<(), Unrecorded> {
        if bytes.is_empty() {
            return Ok(());
        }
        let execution = self
            .execution
            .as_ref()
            .filter(|e| e.frame == prefix.frame)
            .ok_or(Unrecorded::StaleFrame)?;
        if execution
            .first_omitted
            .is_some_and(|position| position < prefix.cutoff)
        {
            return Err(Unrecorded::Budget);
        }
        let mut sweep = Sweep::new(execution, bytes.clone(), read);
        for block in self.blocks(bytes.start, bytes.end) {
            for span in block {
                // Buckets hold append order, including both source forms. With an
                // untruncated prefix the first omitted note is also past the cutoff.
                let (version, event) = match span.source {
                    SpanSource::Legacy { ordinal, .. } => {
                        let Some(note) = execution.notes.get(ordinal) else {
                            break;
                        };
                        (note.version, EventKey::Refused(ordinal))
                    }
                    SpanSource::Executed(record) => (
                        execution.executed[record].version,
                        EventKey::Executed(record),
                    ),
                };
                if version.position >= prefix.cutoff {
                    break;
                }
                if span.start >= span.end || span.end <= bytes.start || span.start >= bytes.end {
                    continue;
                }
                if let EventKey::Executed(record) = event {
                    let write = &execution.executed[record];
                    if write.recording == Recording::Cancelled
                        || matches!(read, ReadVersion::Saved(_))
                    {
                        continue;
                    }
                    if let Some(mask) = &write.mask {
                        let mask = &execution.masks[mask.clone()];
                        let first = mask.partition_point(|run| run.end <= bytes.start);
                        let mut joined: Option<Range<u64>> = None;
                        for run in mask[first..].iter().take_while(|run| run.start < bytes.end) {
                            if let Some(prior) =
                                joined.as_mut().filter(|prior| prior.end == run.start)
                            {
                                prior.end = run.end;
                            } else if let Some(prior) = joined.replace(run.clone()) {
                                sweep.add(prior, event)?;
                            }
                        }
                        if let Some(prior) = joined {
                            sweep.add(prior, event)?;
                        }
                        continue;
                    }
                }
                sweep.add(span.start..span.end, event)?;
            }
        }
        sweep.run(visit)
    }
}

/// A small policy-selected attachment for the recorder's existing submit/wait boundary.
pub(crate) trait WriterFence: Default + Send + 'static {
    fn attach(&mut self, index: &super::Frame);
    fn detach(&mut self);
    fn finish(&mut self, success: bool);
    fn command(&mut self, _: Option<WriterOwner>, _: Predication, _: &Unrun) {}
    fn writer_log(&self) -> Option<&WriterFences> { None }
}

impl WriterFence for () {
    #[inline(always)]
    fn attach(&mut self, _: &super::Frame) {}
    #[inline(always)]
    fn detach(&mut self) {}
    #[inline(always)]
    fn finish(&mut self, _: bool) {}
}

#[derive(Default)]
pub(crate) struct WriterFences {
    index: Option<Writes>,
    command: Option<(WriterOwner, Predication)>,
}

impl WriterFence for WriterFences {
    fn attach(&mut self, frame: &super::Frame) {
        self.index = Some(frame.writes.clone());
    }
    fn detach(&mut self) {
        self.index = None;
        self.command = None;
    }
    fn finish(&mut self, success: bool) {
        if let Some(index) = &self.index {
            index.write().writer_fence(success);
        }
    }

    fn command(&mut self, owner: Option<WriterOwner>, predication: Predication, unrun: &Unrun) {
        self.command = owner.map(|owner| (owner, predication));
        if let (Some(index), Some(owner)) = (&self.index, owner) {
            index.write().import_unrun(&unrun.log, Some(owner));
        }
    }

    fn writer_log(&self) -> Option<&WriterFences> {
        self.index.as_ref().map(|_| self)
    }
}

/// Summarize the versions of a consumer's actual byte reads. Keep exact pieces
/// separate so mixed ownership never turns into a fabricated single writer.
#[derive(Debug, Default)]
pub(crate) struct ReadWriters {
    pub known: Vec<rdna::seal::WriterInput>,
    pub refusal: Option<&'static str>,
    pub tainted: Option<rdna::seal::WriterInput>,
    /// The bytes of the ranges no executed command wrote: the game's own memory (see `what_if::game_memory`).
    pub game: super::what_if::game_memory::Tally,
}

impl ReadWriters {
    pub(crate) fn query(view: &super::WriterView, ranges: &[GuestRange], run: rdna::seal::Run) -> Self {
        let mut result = Self::default();
        for range in ranges {
            let Some(end) = range.base.checked_add(range.len).filter(|end| *end > range.base) else {
                result.refusal.get_or_insert("writer_unrecorded");
                continue;
            };
            let read = range.base..end;
            let queried = view.visit_attribution(range.base..end, ReadVersion::Ordered(Resource::Buffer), |piece| {
                result.game.piece(&read, &piece.bytes, &piece.result);
                let input = |owner: WriterOwner, version: WriteVersion| rdna::seal::WriterInput {
                    writer: rdna::seal::Occurrence {
                        command: owner.at.cmd(), version: version.position, generation: version.frame,
                    },
                    bytes: piece.bytes.clone(),
                    fence_epoch: version.frame,
                    run,
                };
                if result.tainted.is_none() {
                    result.tainted = piece.refused.iter().rev()
                        .find_map(|note| note.owner.map(|owner| input(owner, note.version)));
                }
                match piece.result {
                    Attribution::Known(owner, version) => result.known.push(input(owner, version)),
                    Attribution::Candidates { base, later } => {
                        result.refusal = Some("writer_ambiguous");
                        if result.tainted.is_none() {
                            result.tainted = later.iter().rev().chain(base.iter())
                                .find_map(|producer| producer.owner.map(|owner| input(owner, producer.version)));
                        }
                    }
                    Attribution::Unrecorded(_) => {
                        result.refusal.get_or_insert("writer_unrecorded");
                    }
                }
            });
            if queried.is_err() {
                result.refusal.get_or_insert("writer_unrecorded");
            }
        }
        if result.known.is_empty() && result.refusal.is_none() {
            result.refusal = Some("writer_unrecorded");
        }
        result
    }
}

/// One post-record publication batch under the replay scheduler's world borrow.
/// It uses the same reservations, clock, budget and recorder generation as CP writes.
pub(crate) struct RecordedWrites<'a> {
    index: parking_lot::RwLockWriteGuard<'a, WriterIndex>,
    owner: Option<WriterOwner>,
    predication: Predication,
    unknown: bool,
}

impl WriterFences {
    pub(crate) fn read_view(&self, unrun: &Unrun) -> Option<super::WriterView> {
        let index = self.index.as_ref()?;
        super::WriterView::capture(index, &unrun.log, self.command.map(|(owner, _)| owner))
    }

    /// Hold the command-time prefix before touching the read operand. The
    /// existing index excludes cancelled writes and checks the recorder fence.
    pub(crate) fn image_source(
        &self, range: GuestRange, read: ReadVersion,
    ) -> Result<(WriterOwner, WriteVersion, u64), &'static str> {
        self.image_source_counted(range, read, &mut super::what_if::game_memory::Tally::default())
    }

    /// `image_source` that also adds the bytes of the read no executed command wrote (the game's own memory) to `game`.
    pub(crate) fn image_source_counted(
        &self, range: GuestRange, read: ReadVersion, game: &mut super::what_if::game_memory::Tally,
    ) -> Result<(WriterOwner, WriteVersion, u64), &'static str> {
        let end = range.base.checked_add(range.len).ok_or("writer_unrecorded")?;
        if range.base == end {
            return Err("writer_unrecorded");
        }
        let mut index = self.index.as_ref().ok_or("writer_unrecorded")?.write();
        let prefix = index.take_prefix().ok_or("writer_unrecorded")?;
        let mut result = None;
        let mut unrecorded = false;
        let mut ambiguous = false;
        let mut fragmented = false;
        let span = range.base..end;
        index.visit_attribution(prefix, range.base..end, read, |piece| {
            game.piece(&span, &piece.bytes, &piece.result);
            match piece.result {
                Attribution::Known(owner, version) => {
                    if let Some(previous) = result.replace((owner, version)) {
                        fragmented |= previous != (owner, version);
                    }
                }
                Attribution::Candidates { .. } => ambiguous = true,
                Attribution::Unrecorded(_) => unrecorded = true,
            }
        }).map_err(Unrecorded::reason)?;
        if ambiguous {
            return Err("writer_ambiguous");
        }
        if unrecorded {
            return Err("writer_unrecorded");
        }
        // This operand is registered as one version over the full range.
        if fragmented {
            return Err("writer_multiple_versions");
        }
        let (owner, version) = result.ok_or("writer_unrecorded")?;
        Ok((owner, version, prefix.cutoff))
    }

    pub(crate) fn recorded(&self, unrun: Option<&Unrun>) -> Option<RecordedWrites<'_>> {
        let mut index = self.index.as_ref()?.write();
        let (owner, predication) = self.command.map_or((None, Predication::Unknown), |(at, p)| (Some(at), p));
        if let Some(unrun) = unrun {
            index.import_unrun(&unrun.log, owner);
        }
        index.execution.as_ref().filter(|execution| execution.first_omitted.is_none())?;
        Some(RecordedWrites { index, owner, predication, unknown: false })
    }
}

impl RecordedWrites<'_> {
    pub(crate) fn active(&self) -> bool {
        self.index.execution.as_ref().is_some_and(|execution| execution.first_omitted.is_none())
    }

    pub(crate) fn unconditionally_launched(&self) -> bool {
        self.predication == Predication::Unconditional
    }

    pub(crate) fn prefix(&mut self) -> WriterPrefix {
        self.index.take_prefix().expect("active WhatIf recorder")
    }

    pub(crate) fn push(&mut self, extent: Extent<'_>, strength: Strength, resource: Resource, origin: Option<Origin>) {
        let write = ExecutedWrite { owner: self.owner, strength, resource, predication: self.predication, origin };
        if let Some(reservation) = self.index.reserve_write(extent, write, false) {
            self.index.finish_write(reservation, true);
        }
    }

    pub(crate) fn buffer(&mut self, range: GuestRange, strength: Strength, origin: Option<Origin>) {
        if let Some(extent) = Extent::exact(range) {
            self.push(extent, strength, Resource::Buffer, origin);
        }
    }

    pub(crate) fn unknown(&mut self) {
        if !self.unknown {
            self.unknown = true;
            self.push(Extent::Unresolved(0..super::super::super::ranges::GUEST_END), Strength::May, Resource::Unknown, None);
        }
    }

    pub(crate) fn may_buffers(&mut self, mut ranges: Vec<GuestRange>) {
        ranges.retain(|r| r.len != 0);
        ranges.sort_unstable_by_key(|r| r.base);
        let mut ranges = ranges.into_iter();
        let Some(mut merged) = ranges.next() else { return };
        for range in ranges {
            if range.base <= merged.base.saturating_add(merged.len) {
                merged.len = merged.len.max(range.base.saturating_sub(merged.base).saturating_add(range.len));
            } else {
                self.buffer(merged, Strength::May, None);
                merged = range;
            }
        }
        self.buffer(merged, Strength::May, None);
    }
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
enum EventKey {
    Refused(usize),
    Executed(usize),
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
struct Edge {
    at: u64,
    start: bool,
    event: EventKey,
}

struct Sweep<'a> {
    execution: &'a Execution,
    bytes: Range<u64>,
    read: ReadVersion,
    charged: usize,
    events: Vec<Edge>,
}

#[derive(Default, Eq, PartialEq)]
struct ActiveResult {
    base: Option<Producer>,
    later: Vec<Producer>,
    notes: Vec<RefusedWrite>,
}

impl ActiveResult {
    fn emit(&self, bytes: Range<u64>, visit: &mut impl FnMut(WriterPiece<'_>)) {
        let result = if self.later.is_empty() {
            match self.base {
                Some(base) if base.uncertainty.is_none() => {
                    Attribution::Known(base.owner.unwrap(), base.version)
                }
                Some(base) => Attribution::Unrecorded(base.uncertainty.unwrap()),
                None => Attribution::Unrecorded(Unrecorded::NoWriter),
            }
        } else {
            Attribution::Candidates {
                base: self.base,
                later: &self.later,
            }
        };
        visit(WriterPiece {
            bytes,
            result,
            base: self.base,
            refused: &self.notes,
        });
    }
}

impl<'a> Sweep<'a> {
    fn new(execution: &'a Execution, bytes: Range<u64>, read: ReadVersion) -> Self {
        Self {
            execution,
            read,
            bytes,
            charged: execution.charged,
            events: Vec::new(),
        }
    }

    fn add(&mut self, range: Range<u64>, event: EventKey) -> Result<(), Unrecorded> {
        let start = range.start.max(self.bytes.start);
        let end = range.end.min(self.bytes.end);
        if start >= end {
            return Ok(());
        }
        // The active ordered sets hold at most one entry for each pair of edges.
        if !charge(
            &mut self.charged,
            self.execution.budget,
            INDEX_ENTRY_SCRATCH,
        ) || !reserve(
            &mut self.events,
            2,
            &mut self.charged,
            self.execution.budget,
        ) {
            return Err(Unrecorded::Budget);
        }
        self.events.push(Edge {
            at: start,
            start: true,
            event,
        });
        self.events.push(Edge {
            at: end,
            start: false,
            event,
        });
        Ok(())
    }

    fn run(mut self, mut visit: impl FnMut(WriterPiece<'_>)) -> Result<(), Unrecorded> {
        self.events.sort_unstable();
        let capacity = self.events.len() / 2;
        // Reserve both streaming result slots before emitting any piece.
        let mut previous = self.result_slot(capacity).map_err(|_| Unrecorded::Budget)?;
        let mut current = self.result_slot(capacity).map_err(|_| Unrecorded::Budget)?;
        let mut definite = BTreeSet::new();
        let mut may = BTreeSet::new();
        let mut notes = BTreeSet::new();
        let mut edges = self.events.into_iter().peekable();
        let mut point = self.bytes.start;
        let mut run_start = point;
        while point < self.bytes.end {
            let prior_base = definite.last().copied();
            let mut notes_changed = false;
            let mut highest_may_change = None;
            while let Some(edge) = edges.next_if(|edge| edge.at == point) {
                let (id, set) = match edge.event {
                    EventKey::Refused(i) => {
                        notes_changed = true;
                        (i, &mut notes)
                    }
                    EventKey::Executed(i) => {
                        let write = &self.execution.executed[i];
                        let set = if write.effect == Effect::Executed(Strength::Definite)
                            && write.resource.visible_in(self.read.home())
                        {
                            &mut definite
                        } else {
                            highest_may_change =
                                Some(highest_may_change.map_or(i, |max: usize| max.max(i)));
                            &mut may
                        };
                        (i, set)
                    }
                };
                if edge.start {
                    set.insert(id);
                } else {
                    set.remove(&id);
                }
            }
            let base = definite.last().copied();
            let changed = prior_base != base
                || notes_changed
                || highest_may_change.is_some_and(|i| base.is_none_or(|base| i > base));
            if point == self.bytes.start || changed {
                current.base = base.map(|i| {
                    self.execution
                        .producer(&self.execution.executed[i], self.read)
                });
                current.later.clear();
                current
                    .later
                    .extend(may.range(base.map_or(0, |i| i + 1)..).map(|&i| {
                        self.execution
                            .producer(&self.execution.executed[i], self.read)
                    }));
                current.notes.clear();
                current
                    .notes
                    .extend(notes.iter().map(|&i| self.execution.refused_write(i)));
                if point == self.bytes.start || current != previous {
                    if point != self.bytes.start {
                        previous.emit(run_start..point, &mut visit);
                    }
                    std::mem::swap(&mut previous, &mut current);
                    run_start = point;
                }
            }
            point = edges.peek().map_or(self.bytes.end, |edge| edge.at);
        }
        previous.emit(run_start..self.bytes.end, &mut visit);
        Ok(())
    }

    fn result_slot(&mut self, capacity: usize) -> Result<ActiveResult, Unrecorded> {
        let mut slot = ActiveResult::default();
        if reserve(
            &mut slot.later,
            capacity,
            &mut self.charged,
            self.execution.budget,
        ) && reserve(
            &mut slot.notes,
            capacity,
            &mut self.charged,
            self.execution.budget,
        ) {
            Ok(slot)
        } else {
            Err(Unrecorded::Budget)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::issue::seam::Unrun;

    fn index(budget: usize) -> WriterIndex {
        WriterIndex {
            execution: Some(Box::new(Execution::new(budget))),
            ..WriterIndex::default()
        }
    }

    fn owner(queue: u32, seq: u64) -> WriterOwner {
        WriterOwner {
            at: At {
                queue,
                submit: 2,
                packet: 0x1720,
                seq,
            },
            opcode: 0x50,
        }
    }

    fn reserve(
        index: &mut WriterIndex,
        range: Range<u64>,
        owner: Option<WriterOwner>,
        strength: Strength,
        queued: bool,
    ) -> Reservation {
        index
            .reserve_write(
                Extent::Exact(range),
                ExecutedWrite {
                    owner,
                    strength,
                    resource: Resource::Buffer,
                    predication: Predication::Unconditional,
                    origin: None,
                },
                queued,
            )
            .unwrap()
    }

    fn write(index: &mut WriterIndex, range: Range<u64>, owner: WriterOwner) {
        let slot = reserve(index, range, Some(owner), Strength::Definite, false);
        index.finish_write(slot, true);
    }

    fn owners(
        index: &WriterIndex,
        view: WriterPrefix,
        range: Range<u64>,
    ) -> Vec<(Range<u64>, Result<WriterOwner, Unrecorded>)> {
        let mut found = Vec::new();
        index
            .visit_attribution(
                view,
                range,
                ReadVersion::Ordered(Resource::Buffer),
                |part| {
                    let writer = match part.result {
                        Attribution::Known(owner, _) => Ok(owner),
                        Attribution::Unrecorded(reason) => Err(reason),
                        Attribution::Candidates { .. } => panic!("unexpected MAY write"),
                    };
                    found.push((part.bytes, writer));
                },
            )
            .unwrap();
        found
    }

    #[test]
    fn writer_log_refused_then_executed_keeps_the_old_refusal_and_finds_the_fill() {
        // The old index saw only A over B's actual bytes. Preserve that refused-only answer
        // for strict and prove the physical producer separately over the same middle bytes.
        let (a, b, c) = (owner(32, 7), owner(1, 7), owner(2, 7));
        let mut unrun = Unrun::default();
        unrun.cmd = a.at.cmd();
        let whole = GuestRange { base: 0, len: 16 };
        let middle = GuestRange { base: 4, len: 8 };
        unrun.note(whole);
        let roots = unrun.roots(whole);
        let earliest = unrun.writer(middle);
        let mut index = index(FRAME_BUDGET);
        index.import_unrun(&unrun.log, Some(a));
        let before_fill = index.take_prefix().unwrap();
        write(&mut index, 4..12, b);
        index.writer_fence(true);
        let after_fill = index.take_prefix().unwrap();
        assert_eq!(
            owners(&index, before_fill, 4..12),
            [(4..12, Err(Unrecorded::NoWriter))]
        );
        assert_eq!(owners(&index, after_fill, 4..12), [(4..12, Ok(b))]);
        assert_eq!(index.before(1, 0, 16, false), [a.at.cmd()]);
        assert_eq!(unrun.roots(whole), roots);
        assert_eq!(unrun.writer(middle), earliest);

        // A refusal after an executed write and a tainted execution with its own note.
        unrun.cmd = c.at.cmd();
        unrun.note_image(middle);
        index.import_unrun(&unrun.log, Some(c));
        write(&mut index, 8..12, c);
        unrun.note(GuestRange { base: 8, len: 4 });
        index.import_unrun(&unrun.log, Some(c));
        unrun.cmd = Unrun::NO_CMD;
        unrun.note(GuestRange { base: 9, len: 3 });
        index.import_unrun(&unrun.log, None);
        index.writer_fence(true);
        let view = index.take_prefix().unwrap();
        assert_eq!(index.before(2, 4, 12, false), [a.at.cmd()]);
        assert_eq!(index.before(2, 4, 12, true), [c.at.cmd(), a.at.cmd()]);
        assert!(index.before(4, 9, 12, true).contains(&Unrun::NO_CMD));
        index
            .visit_attribution(
                view,
                9..12,
                ReadVersion::Ordered(Resource::Buffer),
                |part| {
                    assert!(matches!(part.result, Attribution::Known(current, _) if current == c));
                    assert_eq!(
                        part.refused
                            .iter()
                            .map(|entry| entry.owner)
                            .collect::<Vec<_>>(),
                        [Some(a), Some(c), Some(c), None]
                    );
                },
            )
            .unwrap();
    }

    #[test]
    fn writer_log_overlap_gaps_and_frozen_prefix() {
        let mut index = index(FRAME_BUDGET);
        let a = owner(8, 50);
        let b = owner(0, 2);
        write(&mut index, 2..18, a);
        let original = index.take_prefix().unwrap();
        write(&mut index, 6..14, b);
        let after = index.take_prefix().unwrap();
        assert_eq!(
            owners(&index, original, 8..10),
            [(8..10, Err(Unrecorded::PendingFence))]
        );
        index.writer_fence(true);
        assert_eq!(
            owners(&index, original, 0..20),
            [
                (0..2, Err(Unrecorded::NoWriter)),
                (2..18, Ok(a)),
                (18..20, Err(Unrecorded::NoWriter))
            ]
        );
        assert_eq!(
            owners(&index, after, 2..18),
            [(2..6, Ok(a)), (6..14, Ok(b)), (14..18, Ok(a))]
        );
        assert_eq!(
            owners(&index, after, 18..20),
            [(18..20, Err(Unrecorded::NoWriter))]
        );
        assert!(owners(&index, after, 14..14).is_empty());
        assert!(Extent::exact(GuestRange { base: 0, len: 0 }).is_none());
        assert!(
            Extent::exact(GuestRange {
                base: u64::MAX - 3,
                len: 4
            })
            .is_none()
        );
    }

    #[test]
    fn writer_log_may_masks_and_unknown_writer_are_ordered() {
        let mut index = index(FRAME_BUDGET);
        let (a, b, c, d) = (owner(8, 2), owner(1, 2), owner(4, 7), owner(0, 7));
        write(&mut index, 0..16, a);
        let first_may = reserve(&mut index, 6..10, Some(b), Strength::May, false);
        index.finish_write(first_may, true);
        let second_may = reserve(&mut index, 8..12, Some(c), Strength::May, false);
        index.finish_write(second_may, true);
        let unidentified = reserve(&mut index, 12..14, None, Strength::Definite, false);
        index.finish_write(unidentified, true);
        index.writer_fence(true);
        let view = index.take_prefix().unwrap();
        let mut candidates = Vec::new();
        index
            .visit_attribution(
                view,
                8..12,
                ReadVersion::Ordered(Resource::Buffer),
                |part| {
                    let Attribution::Candidates {
                        base: Some(base),
                        later,
                    } = part.result
                    else {
                        panic!("expected candidates");
                    };
                    assert_eq!(base.owner, Some(a));
                    candidates.push((
                        part.bytes,
                        later
                            .iter()
                            .map(|producer| producer.owner.unwrap())
                            .collect::<Vec<_>>(),
                    ));
                },
            )
            .unwrap();
        assert_eq!(candidates, [(8..10, vec![b, c]), (10..12, vec![c])]);
        assert_eq!(
            owners(&index, view, 12..14),
            [(12..14, Err(Unrecorded::UnknownOwner))]
        );
        let mask = [8..9, 11..12];
        let exact = index
            .reserve_write(
                Extent::Masked {
                    envelope: 8..12,
                    runs: &mask,
                },
                ExecutedWrite {
                    owner: Some(d),
                    strength: Strength::Definite,
                    resource: Resource::Buffer,
                    predication: Predication::Unproved,
                    origin: None,
                },
                false,
            )
            .unwrap();
        index.finish_write(exact, true);
        index.writer_fence(true);
        let view = index.take_prefix().unwrap();
        assert_eq!(owners(&index, view, 8..9), [(8..9, Ok(d))]);
        assert_eq!(owners(&index, view, 11..12), [(11..12, Ok(d))]);
        let mut ambiguous = 0;
        index
            .visit_attribution(
                view,
                9..11,
                ReadVersion::Ordered(Resource::Buffer),
                |part| {
                    assert!(matches!(part.result, Attribution::Candidates { .. }));
                    ambiguous += 1;
                },
            )
            .unwrap();
        assert_eq!(ambiguous, 2);
    }

    #[test]
    fn writer_log_batch_completion_cancellation_and_fence_failure() {
        let mut index = index(FRAME_BUDGET);
        let (a, b, c, d) = (owner(12, 7), owner(1, 7), owner(12, 1), owner(0, 7));
        write(&mut index, 0..8, a);
        index.writer_fence(true);
        reserve(&mut index, 0..4, Some(b), Strength::Definite, true);
        reserve(&mut index, 4..8, Some(c), Strength::Definite, true);
        let held = index.take_prefix().unwrap();
        assert_eq!(
            owners(&index, held, 0..4),
            [(0..4, Err(Unrecorded::PendingRecord))]
        );
        index.finish_cp_batch(true);
        assert_eq!(
            owners(&index, held, 0..4),
            [(0..4, Err(Unrecorded::PendingFence))]
        );
        index.writer_fence(true);
        assert_eq!(owners(&index, held, 0..8), [(0..4, Ok(b)), (4..8, Ok(c))]);

        reserve(&mut index, 0..4, None, Strength::Definite, true);
        let before_cancel = index.take_prefix().unwrap();
        assert_eq!(
            owners(&index, before_cancel, 0..4),
            [(0..4, Err(Unrecorded::PendingRecord))]
        );
        index.finish_cp_batch(false);
        index.import_unrun(&[(0, 4, Unrun::NO_CMD, false)], None);
        assert_eq!(owners(&index, before_cancel, 0..4), [(0..4, Ok(b))]);
        assert_eq!(index.before(1, 0, 4, true), [Unrun::NO_CMD]);

        write(&mut index, 0..4, d);
        index.writer_fence(false);
        let failed = index.take_prefix().unwrap();
        index.writer_fence(true); // A later empty fence does not retroactively complete it.
        assert_eq!(
            owners(&index, failed, 0..8),
            [(0..4, Err(Unrecorded::FailedFence)), (4..8, Ok(c))]
        );
        assert_eq!(owners(&index, held, 0..4), [(0..4, Ok(b))]);
    }

    #[test]
    fn writer_log_frame_budget_and_query_budget_keep_old_prefixes() {
        // A third of the budget is the query headroom. A query reserves its edges and
        // two result slots there, and a producer carries its fence epoch.
        let mut first = index(6600);
        let a = owner(19, 0);
        write(&mut first, 0..4, a);
        first.writer_fence(true);
        let old = first.take_prefix().unwrap();
        let record = ExecutedWrite {
            owner: Some(a),
            strength: Strength::Definite,
            resource: Resource::Buffer,
            predication: Predication::Unconditional,
            origin: None,
        };
        while first
            .reserve_write(Extent::Exact(8..12), record, false)
            .is_some()
        {}
        let new = first.take_prefix().unwrap();
        assert_eq!(
            first.visit_attribution(
                new,
                0..4,
                ReadVersion::Ordered(Resource::Buffer),
                |_| panic!("truncated result")
            ),
            Err(Unrecorded::Budget)
        );
        assert_eq!(owners(&first, old, 0..4), [(0..4, Ok(a))]);
        first.import_unrun(&[(4, 8, Unrun::NO_CMD, false)], None);
        assert_eq!(first.before(1, 4, 8, false), [Unrun::NO_CMD]);
        let actual = first.execution.as_ref().unwrap();
        assert!(actual.charged <= actual.budget);

        let mut second = index(FRAME_BUDGET);
        let start = second.take_prefix().unwrap();
        assert_eq!(
            second.visit_attribution(
                old,
                0..4,
                ReadVersion::Ordered(Resource::Buffer),
                |_| panic!("stale frame")
            ),
            Err(Unrecorded::StaleFrame)
        );
        assert_eq!(
            owners(&second, start, 0..4),
            [(0..4, Err(Unrecorded::NoWriter))]
        );
        write(&mut second, 0..4, a);
        second.writer_fence(true);
        let overwritten = second.take_prefix().unwrap();
        second
            .visit_attribution(
                overwritten,
                0..4,
                ReadVersion::Saved(Resource::Buffer),
                |part| {
                    assert_eq!(part.result, Attribution::Unrecorded(Unrecorded::NoWriter));
                },
            )
            .unwrap();
        let typed = second.execution.as_mut().unwrap();
        typed.budget = typed.charged + INDEX_ENTRY_SCRATCH - 1;
        assert_eq!(
            second.visit_attribution(
                overwritten,
                0..4,
                ReadVersion::Ordered(Resource::Buffer),
                |_| panic!("scratch budget")
            ),
            Err(Unrecorded::Budget)
        );
    }

    #[test]
    fn writer_log_deferred_resolver_view_has_its_own_cutoff() {
        use super::super::{CollectWithWhatIf, ReplayDiagnostics};
        let mut collected = CollectWithWhatIf::start(&Default::default(), 4);
        let frame = CollectWithWhatIf::collecting(&mut collected);
        let (first, resolver, last) = (owner(8, 1), owner(9, 2), owner(2, 0));
        let mut unrun = Unrun::default();
        unrun.cmd = first.at.cmd();
        let range = GuestRange { base: 0x10, len: 4 };
        unrun.note(range);
        frame.import_writer_notes(&unrun, Some(first));
        assert!(
            frame
                .start(resolver.at, resolver.opcode)
                .overlapping_writers(range, false)
                .is_empty()
        );
        write(&mut frame.writes.write(), 0x10..0x14, first);
        frame
            .start(resolver.at, resolver.opcode)
            .mark_resolver_writer_read(&unrun, resolver);
        write(&mut frame.writes.write(), 0x10..0x14, last);
        frame.writes.write().writer_fence(true);
        let deferred = frame
            .resolver_writer_view(resolver.at.queue, resolver.at.seq, unrun.log.len())
            .unwrap();
        assert_eq!(deferred.frame(), 4);
        deferred
            .visit_attribution(0x10..0x14, ReadVersion::Ordered(Resource::Buffer), |part| {
                assert!(matches!(part.result, Attribution::Known(owner, _) if owner == first));
                assert_eq!(part.refused[0].owner, Some(first));
            })
            .unwrap();
        frame.checkpoint_writers::<super::super::what_if::On>(&unrun.log);
        assert_eq!(
            frame
                .start(resolver.at, resolver.opcode)
                .overlapping_writers(range, false),
            [first.at.cmd()]
        );
    }

    #[test]
    fn writer_log_off_and_collect_keep_legacy_book_and_compact_span() {
        use super::super::{Collect, CollectWithWhatIf, ReplayDiagnostics, StrictCensus};
        use crate::gpu::native_frame::images::NoDiag;
        assert_eq!(size_of::<<NoDiag as ReplayDiagnostics>::WriterFence>(), 0);
        assert_eq!(
            size_of::<<StrictCensus as ReplayDiagnostics>::WriterFence>(),
            0
        );
        assert_eq!(size_of::<<Collect as ReplayDiagnostics>::WriterFence>(), 0);
        #[allow(dead_code)]
        struct LegacySpan {
            start: u64,
            end: u64,
            position: usize,
            cmd: u64,
            image: bool,
        }
        assert_eq!(
            size_of::<super::super::WriteSpan>(),
            size_of::<LegacySpan>()
        );
        let mut off = Collect::start(&Default::default(), 9);
        let mut on = CollectWithWhatIf::start(&Default::default(), 9);
        let off = Collect::collecting(&mut off);
        let on = CollectWithWhatIf::collecting(&mut on);
        let log = [
            (4, 16, 1, false),
            (4, 16, 2, true),
            (10, 10, 3, false),
            (10, 14, Unrun::NO_CMD, false),
        ];
        off.update_writes(&log);
        on.checkpoint_writers::<super::super::what_if::On>(&log);
        assert!(off.writes.read().execution.is_none());
        assert_eq!(off.prefix_writers(3, 4, 16), on.prefix_writers(3, 4, 16));
        assert_eq!(
            off.stage_writer_view().attribution(4..16),
            on.stage_writer_view().attribution(4..16)
        );
    }
}
