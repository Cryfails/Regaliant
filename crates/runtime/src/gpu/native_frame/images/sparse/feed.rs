//! The change feed of sparse residency (DRAFT-B, piece prtb4feed): the game's own map and unmap calls become the binds of a sparse image.
//!
//! Native standard: Vulkan sparse residency as the spec defines it, driven by the game's own map and unmap calls. Residency of a texel is the
//! game's map state, as the kernel keeps it (`mem` mapping table, `MAP_GEN`, `CHANGES`); a unit of a sparse image is resident when its guest
//! bytes are mapped and non-resident when they are unmapped inside a PRT aperture (`ps5::PRT_APERTURES`, `sceKernelSetPrtAperture`). The feed
//! turns a change of that state into the binds Vulkan needs (`vkQueueBindSparse`, Vulkan spec "Sparse Resources", "Binding Resource Memory": a
//! bind to memory makes the region resident, a bind with a null memory handle makes it non-resident), and nothing else: no value is computed (a
//! read of a non-resident region is the device's, `residencyNonResidentStrict`), nothing is read back from the GPU, no shader or per-fetch check
//! is made.
//!
//! Rules (each by the draft's text):
//! - A change is applied at the first game submission the reader takes after it ([`SparseLane::submission`], called at the start of a
//!   submission); the game sees completion only through the engine's labels, so an unmap after a label wait comes after the reads it waited for.
//! - One atomic load per submission when the map did not change (`FeedGate::moved`: `MAP_GEN` against the generation last seen; no lock, no
//!   allocation). With no sparse image registered a moved map is ignored (no lock either).
//! - When it moved: one read lock of the change log (`mem::sparse_poll_changes_since`), the ranges merged, and for each sparse image a range meets (a
//!   `BTreeMap` by base; aliased images may share a base and spans may overlap) one query of the image's non-resident spans and one diff of its
//!   units against the residency last bound. A map makes a unit resident (a page of the pool, [`Pages::place`], bound; its texels come by the
//!   upload path at the next read, which is told by [`ImageChange::mapped`]); an unmap makes it non-resident (an unbind, first in the list; the
//!   pool takes its pages back after the unbind's value has passed: prtb3bind).
//! - The change log is a ring (`mem::CHANGES_KEEP`); when it no longer reaches back, every sparse image is queried again in full and the note
//!   `prt_change_log_overflow` is counted ([`FeedNotes::overflow`]). A resident depth part keeps its existing contents when the snapshot proves
//!   the same writer-protected backing for its data and metadata.
//! - A query that gives a unit no bind can have (a map edge that cuts a unit, `prt_bind_granularity`) or a pool that is full
//!   (`prt_page_pool_full`) leaves the image's recorded residency as it was and names it in [`FeedOut::refused`]: its fallback is the caller's
//!   (route C), never a guess here, and the next change that meets the image asks again.
//! - Replay: the save gives the frame-start state (the host's `non_resident_spans` from the save's `nonres` lines) and the changes made between
//!   the hold and the frame's end as ranges only (`mapchg`), not the state after them. A sparse image keeps its frame-start residency; the units a
//!   `mapchg` range meets are counted once ([`Feed::replay_changes`], note `prt_replay_map_change`), never bound or unbound.
//!
//! Per-frame cost: per submission two atomic loads (`MAP_GEN`, the registered-image count; no lock). Per map change that meets a sparse image:
//! the log's read lock once per poll, one walk of the mappings under `MEM` per query (`mem::unmapped_runs`, once per image met), one `units`
//! walk and a diff of its units, and one bind list per changed image (prtb3bind batches them into `vkQueueBindSparse`). GPU work: the bind
//! itself. The affected registrations and ranges are marked until live recording serves the poll. Existing map proof lookups check one pending bit
//! when no poll is active. Replay: counted once at the first submission after the images exist, nothing per draw.

#![allow(dead_code)]

use super::super::name;
use super::{BindList, MapEvent, PageRef, Part, Residency, SparseBinds, SparseId};
use crate::gpu::native_frame::compute::GuestRange;
use ash::vk;
use parking_lot::Mutex;
use rdna::seal::{Evaluation, EvaluationPolicy, Input, Occurrence, Off, Provenance, RowKey, Run};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

#[path = "feed_replay.rs"]
mod replay;
pub(in crate::gpu::native_frame) use replay::{ReplayPlanes, observe_saved_map_changes};

#[cfg(test)]
pub(crate) use replay::fiximgc_witnesses;

/// The kernel's map change log as the feed reads it: the generation now (one atomic load) and the changes since a generation.
pub trait MapLog {
    /// `mem::MAP_GEN` now.
    fn generation(&self) -> u64;
    /// The generation the changes end at and the changes after `generation`, oldest first (`mem::changes_since`); None when the ring no longer reaches back.
    fn changes_since(&self, generation: u64) -> Option<(u64, Vec<MapEvent>)>;
    /// The submission poll may have been idle through a larger burst than a snapshot.
    fn poll_changes_since(&self, generation: u64) -> Option<(u64, Vec<MapEvent>)> {
        self.changes_since(generation)
    }
    fn direct_backing(&self, _range: (u64, u64)) -> Option<crate::mem::DirectBacking> { None }
    fn direct_runs(&self, _generation: u64, _ranges: &[(u64, u64)]) -> Option<Vec<crate::mem::BackingRun>> { None }
}

/// The process's own log: `mem::MAP_GEN` and `mem::changes_since`.
pub struct KernelLog;

/// A replay can identify the save's hold generation. The hold does not
/// identify lifetime/exposure of a direct allocation or later map ordering.
#[derive(Default)]
pub(in crate::gpu::native_frame) struct SavedHold(pub u64);

impl MapLog for SavedHold {
    fn generation(&self) -> u64 {
        self.0
    }

    fn changes_since(&self, generation: u64) -> Option<(u64, Vec<MapEvent>)> {
        (generation == self.0).then(|| (generation, Vec::new()))
    }
}

impl MapLog for KernelLog {
    fn generation(&self) -> u64 {
        crate::mem::MAP_GEN.load(Ordering::Acquire)
    }
    fn changes_since(&self, generation: u64) -> Option<(u64, Vec<MapEvent>)> {
        crate::mem::changes_since(generation).map(|(now, v)| (now, v.into_iter().map(|(map_gen, start, end)| MapEvent { map_gen, start, end }).collect()))
    }
    fn poll_changes_since(&self, generation: u64) -> Option<(u64, Vec<MapEvent>)> {
        crate::mem::sparse_poll_changes_since(generation).map(|(now, v)| (now, v.into_iter().map(|(map_gen, start, end)| MapEvent { map_gen, start, end }).collect()))
    }
    fn direct_backing(&self, (start, end): (u64, u64)) -> Option<crate::mem::DirectBacking> {
        crate::mem::direct_backing(start, end)
    }
    fn direct_runs(&self, generation: u64, ranges: &[(u64, u64)]) -> Option<Vec<crate::mem::BackingRun>> {
        // Some(empty) means the kernel knows no current direct runs. Do
        // not fall back to independent lookups on a changed generation.
        Some(crate::mem::direct_backing_runs(generation, ranges).unwrap_or_default())
    }
}

/// The residency units of one sparse image, from its guest layout (made by prtb2make over the image's layout and `FormatSparse`).
pub trait UnitMap {
    /// Every unit of the image with its residency, given the non-resident spans inside the image's guest span (sorted, disjoint, cut to it). Err: a
    /// name of the draft (`prt_bind_granularity`, `prt_sparse_single_miptail`): the spans cut a unit or a tail that Vulkan cannot bind in part.
    fn units(&self, nonres: &[(u64, u64)]) -> Result<Vec<(Part, Residency)>, &'static str>;
    /// The guest bytes of a unit, as one contiguous [start, end) (a level of a layer, a block of one, or a layer's mip tail); None for a part that has none.
    fn extent(&self, part: Part) -> Option<(u64, u64)>;
    /// The guest bytes of the same part in a second plane, for a part that holds two aspects (a depth and stencil image under one shared entry: the
    /// stencil plane's bytes of the unit). None for every other part.
    fn second_extent(&self, _part: Part) -> Option<(u64, u64)> {
        None
    }
    /// The residency of each array layer's tail inside the image's one shared tail region (`SINGLE_MIPTAIL`), from the same spans as [`UnitMap::units`]; None
    /// for an image with no shared tail. The region's own part is bound whole, so a layer's map change that leaves the region as it was is only here.
    fn tail_layers(&self, _nonres: &[(u64, u64)]) -> Option<Vec<Residency>> {
        None
    }
    /// Whether the layers' tails in a shared tail region (of any plane the image has) are not all in one state under `nonres`.
    fn tail_layers_split(&self, nonres: &[(u64, u64)]) -> bool {
        self.tail_layers(nonres).as_deref().is_some_and(super::units::shared_tail_differs)
    }
}

/// The engine's page pool, as the feed asks it for the pages of a unit that became resident (prtb3bind owns the chunks).
pub trait Pages {
    /// The pages for `part` of `image`. Err: a name (`prt_page_pool_full`).
    fn place(&mut self, image: SparseId, part: Part) -> Result<PageRef, &'static str>;
}

/// Where the feed takes pages and queues binds.
pub trait Binder: Pages + SparseBinds {}
impl<T: Pages + SparseBinds> Binder for T {}

/// The binder of a lane that has none: no pages, nothing queued.
struct NoBinder;

impl Pages for NoBinder {
    fn place(&mut self, _image: SparseId, _part: Part) -> Result<PageRef, &'static str> {
        Err(name::PRT_SPARSE_UNSUPPORTED)
    }
}

impl SparseBinds for NoBinder {
    fn queue(&mut self, _image: vk::Image, _list: BindList) -> u64 {
        0
    }
    fn try_queue(&mut self, _image: vk::Image, _list: BindList) -> Result<u64, &'static str> {
        Err(name::PRT_SPARSE_UNSUPPORTED)
    }
}

/// One sparse image the feed follows: its guest span `base..end`, its Vulkan handle, its units and the residency last bound.
struct FeedImage {
    id: SparseId,
    image: vk::Image,
    base: u64,
    end: u64,
    /// Every guest range the image's parts lie in, sorted: the first plane's `base..end` and, for a depth and stencil image, the stencil plane's.
    planes: Vec<(u64, u64)>,
    map: Box<dyn UnitMap + Send>,
    state: BTreeMap<Part, Residency>,
    /// The state of each layer's tail in a shared tail region that the engine follows per layer (`Feed::register_tail_layers`); None: not followed, so a
    /// map change that makes the layers' tails differ is refused (`prt_sparse_single_miptail`) as the one region cannot give them one state.
    tails: Option<Vec<Residency>>,
    depth: Option<BTreeMap<Part, UnitBacking>>,
    htile: Option<(u64, u64)>,
    /// What the polls proved of the planes since registration (`snapshot_map_ready`).
    witness: MapWitness,
}

/// Every change after `known_from` up to the gate's `seen` was read by a complete poll; `last_met` is the latest one that met a plane (0: none).
/// A registration starts it at `gen_before_query`, an overflowed poll at its generation: its size does not depend on unrelated publications.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct MapWitness {
    known_from: u64,
    last_met: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct UnitBacking {
    pub primary: Option<crate::mem::DirectBacking>,
    pub stencil: Option<crate::mem::DirectBacking>,
    pub htile: Option<crate::mem::DirectBacking>,
}

impl UnitBacking {
    fn of(backing: &dyn Fn((u64, u64)) -> Option<crate::mem::DirectBacking>, map: &dyn UnitMap, part: Part, htile: Option<crate::mem::DirectBacking>) -> Self {
        Self {
            primary: map.extent(part).and_then(backing),
            stencil: map.second_extent(part).and_then(backing),
            htile,
        }
    }

    fn protected(
        runs: &[crate::mem::BackingRun], map: &dyn UnitMap, part: Part, htile: Option<crate::mem::DirectBacking>,
    ) -> Option<Self> {
        let backing = |(lo, hi)| find_protected_backing(runs, lo, hi);
        let primary = Some(backing(map.extent(part)?)?);
        let stencil = match map.second_extent(part) {
            Some(range) => Some(backing(range)?),
            None => None,
        };
        Some(Self { primary, stencil, htile })
    }
}

pub(super) fn find_backing(runs: &[crate::mem::BackingRun], lo: u64, hi: u64) -> Option<crate::mem::DirectBacking> {
    let begin = runs.partition_point(|run| run.end() <= lo);
    let first = runs.get(begin)?;
    let start = first.covering(lo, hi.min(first.end()))?;
    let mut end = first.end();
    for run in runs[begin + 1..].iter().take_while(|r| r.guest < hi) {
        if run.guest != end || run.backing.lifetime != start.lifetime || run.backing.exposure != start.exposure
            || run.backing.physical != start.physical + end - lo {
            return None;
        }
        end = run.end();
    }
    (end >= hi).then_some(crate::mem::DirectBacking { len: hi - lo, ..start })
}

/// A complete direct backing whose current map has exposed no external writer.
pub(super) fn find_protected_backing(runs: &[crate::mem::BackingRun], lo: u64, hi: u64) -> Option<crate::mem::DirectBacking> {
    let first = runs.partition_point(|run| run.end() <= lo);
    let candidates = &runs[first..];
    if lo >= hi || crate::mem::has_writable_import_alias(lo, hi)
        || candidates.iter().take_while(|r| r.guest < hi).any(|r| !r.writer_protected)
    {
        return None;
    }
    find_backing(candidates, lo, hi)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DepthChange {
    pub part: Part,
    pub old: UnitBacking,
    pub incoming: UnitBacking,
    pub metadata_replaced: bool,
}

/// What one poll did to one image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageChange {
    pub id: SparseId,
    pub image: vk::Image,
    /// Units that became resident (bound to pages): their texels come by the upload path at the next read.
    pub mapped: Vec<Part>,
    /// Units that became non-resident (unbound): their pages return to the pool after `bind_value` has passed.
    pub unmapped: Vec<Part>,
    /// The layers of a followed shared tail region (`Feed::register_tail_layers`) whose own tail state moved, with the new state. No bind: the region is
    /// bound as it was, so these layers' tail texels are read again from the arena (zero under what the game unmapped), as for a mapped unit.
    pub tails: Vec<(u32, Residency)>,
    /// The value `SparseBinds::queue` gave for this image's list.
    pub bind_value: u64,
    pub(super) depth: Vec<DepthChange>,
    pub(super) generation: u64,
    pub(in crate::gpu::native_frame) depth_tracked: bool,
    pub(super) refusal: Option<&'static str>,
}

/// What one poll did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FeedOut {
    pub changes: Vec<ImageChange>,
    /// Images (or units of them) left as they were, with the name: `prt_bind_granularity` (a map edge cuts a unit), `prt_sparse_single_miptail`,
    /// `prt_page_pool_full`.
    pub refused: Vec<(SparseId, &'static str)>,
    /// The changes of the log this poll read (every merged range as an event), kept only while a dense image (route C) is followed: its layers are
    /// zeroed or read again by `NativeImages::dense_apply` from the same log. An overflowed log gives one event over the whole address space.
    pub events: Vec<MapEvent>,
}

/// The counted notes of the feed (`take_notes` hands them over and clears them).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FeedNotes {
    /// `prt_change_log_overflow`: polls whose log no longer reached back (every sparse image queried again).
    pub overflow: u64,
    /// `prt_replay_map_change`: units of sparse images a replay `mapchg` range meets (counted once each).
    pub replay_units: u64,
    /// Images queried (a change met them, or an overflow).
    pub requeries: u64,
    /// Bind lists queued.
    pub binds: u64,
}

/// Candidate registrations and guest ranges of one poll, from discovery through recording.
struct PendingPoll {
    sparse: Vec<(SparseId, vk::Image)>,
    ranges: Vec<(u64, u64)>,
}

#[derive(Default)]
struct PendingPolls {
    last: u64,
    active: BTreeMap<u64, PendingPoll>,
}

/// Owned by the live submission through depth restore, payload take, and map work recording.
/// The serial is independent of the log cursor, which can rewind on registration.
pub(in crate::gpu::native_frame) struct MapPublication {
    gate: Arc<FeedGate>,
    serial: u64,
}

impl Drop for MapPublication {
    fn drop(&mut self) {
        let mut polls = self.gate.polls.lock();
        polls.active.remove(&self.serial);
        self.gate.poll_pending.store(!polls.active.is_empty(), Ordering::Release);
    }
}

/// Submission's fast cursor check and the active publications of affected ranges.
#[derive(Default)]
pub struct FeedGate {
    seen: AtomicU64,
    images: AtomicUsize,
    depth_images: AtomicUsize,
    poll_pending: AtomicBool,
    polls: Mutex<PendingPolls>,
}

impl FeedGate {
    /// Whether the map moved since the feed last looked and there is an image (sparse or dense) to look at: two atomic loads, no lock, no allocation.
    pub fn moved(&self, log: &dyn MapLog) -> bool {
        let now = log.generation();
        now != self.seen.load(Ordering::Relaxed) && self.images.load(Ordering::Acquire) != 0
    }

    fn begin(self: &Arc<Self>, poll: PendingPoll) -> Option<MapPublication> {
        if poll.sparse.is_empty() && poll.ranges.is_empty() {
            return None;
        }
        let mut polls = self.polls.lock();
        let serial = polls.last.checked_add(1).expect("sparse poll serial exhausted");
        polls.last = serial;
        polls.active.insert(serial, poll);
        self.poll_pending.store(true, Ordering::Release);
        Some(MapPublication { gate: self.clone(), serial })
    }

    /// Call under the feed lock when using the feed's cursor or witnesses. The
    /// same feed lock serializes publishing a mark and advancing that cursor.
    fn pending_over(&self, owner: Option<(SparseId, vk::Image)>, (lo, hi): (u64, u64)) -> bool {
        if !self.poll_pending.load(Ordering::Acquire) {
            return false;
        }
        self.polls.lock().active.values().any(|poll| {
            owner.is_some_and(|owner| poll.sparse.contains(&owner))
                || (lo < hi && poll.ranges.get(poll.ranges.partition_point(|r| r.1 <= lo)).is_some_and(|r| r.0 < hi))
        })
    }
}

/// A short fingerprint of a replay frame's `mapchg` lines (they are the same slice for a whole replay).
fn lines_hash(changes: &[(u64, u64, u64)]) -> u64 {
    changes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, c| [c.0, c.1, c.2].iter().fold(h, |h, &w| (h ^ w).wrapping_mul(0x0100_0000_01b3)))
}

/// Sorted, disjoint ranges from `(start, end)` pairs (empty ones dropped, touching and overlapping ones joined).
fn merged_ranges(pairs: impl Iterator<Item = (u64, u64)>) -> Vec<(u64, u64)> {
    let mut ranges: Vec<(u64, u64)> = pairs.filter(|r| r.0 < r.1).collect();
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for r in ranges {
        match merged.last_mut() {
            Some(l) if r.0 <= l.1 => l.1 = l.1.max(r.1),
            _ => merged.push(r),
        }
    }
    merged
}

/// Whether `event` meets any of the sorted, disjoint `ranges` (`(start, end)`): one binary search.
pub(super) fn meets_ranges(ranges: &[(u64, u64)], event: &MapEvent) -> bool {
    let first = ranges.partition_point(|r| r.1 <= event.start);
    ranges.get(first).is_some_and(|r| r.0 < event.end)
}

/// The feed: the sparse images it follows and the generation it has seen.
pub struct Feed {
    gate: Arc<FeedGate>,
    /// The dense images (route C) followed by their guest base: they take no binds from the feed, only the events (`FeedOut::events`). One entry
    /// per registration (an image made again at the same base is registered again before the old one is let go): the guest ranges the image's
    /// parts occupy (its layers, its stencil plane, its HTILE), sorted and disjoint.
    dense: BTreeMap<u64, Vec<Vec<(u64, u64)>>>,
    /// The union of every dense registration's ranges, sorted and disjoint: an event is handed over only if it meets one of them.
    dense_ranges: Vec<(u64, u64)>,
    /// By guest base and id (aliased images may share a base).
    images: BTreeMap<(u64, SparseId), FeedImage>,
    /// The second plane of an image (its stencil plane): its guest base and id, to the plane's end and the key of the image in `images`.
    planes: BTreeMap<(u64, SparseId), (u64, (u64, SparseId))>,
    /// The longest guest span of any image: a range meets only images that start within it below the range.
    max_len: u64,
    notes: FeedNotes,
    /// Registrations and removals so far: a replay count is not made twice for the same images and the same `mapchg` lines.
    epoch: u64,
    replay_done: Option<(u64, u64)>,
    /// What [`Feed::map_current_over`] last read: the generation the feed had seen, the generation its read ended at, and the changes between as sorted,
    /// disjoint ranges. Several checks in one stretch of recording ask the same question of the same log; one walk answers them all.
    unpolled: Mutex<Option<(u64, u64, Vec<(u64, u64)>)>>,
}

impl Default for Feed {
    fn default() -> Self {
        Feed::new()
    }
}

impl Feed {
    pub fn new() -> Feed {
        Feed { gate: Arc::new(FeedGate::default()), dense: BTreeMap::new(), dense_ranges: Vec::new(), images: BTreeMap::new(), planes: BTreeMap::new(), max_len: 0, notes: FeedNotes::default(), epoch: 0, replay_done: None, unpolled: Mutex::new(None) }
    }

    /// The lock-free side the submission path checks first.
    pub fn gate(&self) -> Arc<FeedGate> {
        self.gate.clone()
    }

    pub fn image_count(&self) -> usize {
        self.images.len()
    }

    /// Whether the map changes the feed has not polled yet leave the image `id` at `span` (base, end) as its record has it: no change after the
    /// feed's last poll meets any plane the image was registered with (the span itself when the feed does not follow the image). With nothing
    /// unpolled this is the gate's answer, two atomic loads. Otherwise one read of the log's changes since the poll (at most
    /// `mem::SPARSE_CHANGES_KEEP`), kept for the next question about the same two generations.
    /// False when the log no longer reaches back, or moved again while it was read: a record is not taken for current on a guess.
    /// The submission poll still owns the binds: this only says whether the record could differ over this image, never changes it.
    pub(in crate::gpu::native_frame::images) fn map_current_over(&self, log: &dyn MapLog, id: SparseId, span: (u64, u64)) -> bool {
        if self.gate.poll_pending.load(Ordering::Acquire) {
            let owner = self.images.get(&(span.0, id)).map(|img| (img.id, img.image));
            if self.gate.pending_over(owner, span) {
                return false;
            }
        }
        if !self.gate.moved(log) {
            return true;
        }
        let planes = self.images.get(&(span.0, id)).map_or(std::slice::from_ref(&span), |img| img.planes.as_slice());
        self.current_over(log, planes)
    }

    /// [`Feed::map_current_over`] for a dense image (route C, owner G391): the feed follows it by its base and hands its events to
    /// `NativeImages::dense_apply`, and it has no sparse id. True when no change after the feed's last poll meets `span` (the image's whole guest span),
    /// so the non-resident spans its layers were made to match (`Dense::spans`) still stand. With nothing unpolled: the gate's answer, two atomic
    /// loads. False when the log no longer reaches back, or moved again while it was read.
    pub(in crate::gpu::native_frame::images) fn dense_map_current_over(&self, log: &dyn MapLog, span: (u64, u64)) -> bool {
        if self.gate.pending_over(None, span) {
            return false;
        }
        if !self.gate.moved(log) {
            return true;
        }
        self.current_over(log, std::slice::from_ref(&span))
    }

    /// The read of the log both questions share: whether no change since the poll meets any of `planes`. The caller has seen the gate move.
    fn current_over(&self, log: &dyn MapLog, planes: &[(u64, u64)]) -> bool {
        let seen = self.gate.seen.load(Ordering::Relaxed);
        let now = log.generation();
        let meets = |changes: &[(u64, u64)]| {
            planes.iter().any(|&(lo, hi)| {
                let first = changes.partition_point(|c| c.1 <= lo);
                changes.get(first).is_some_and(|c| c.0 < hi)
            })
        };
        let mut memo = self.unpolled.lock();
        if let Some((from, through, changes)) = memo.as_ref()
            && (*from, *through) == (seen, now)
        {
            return !meets(changes);
        }
        let Some((through, events)) = log.poll_changes_since(seen) else {
            *memo = None;
            return false;
        };
        let changes = merged_ranges(events.iter().map(|e| (e.start, e.end)));
        let current = !meets(&changes) && log.generation() == through;
        *memo = (through == now).then_some((seen, through, changes));
        current
    }

    /// Compare only the map changes that can affect a source already proved complete.
    /// Live calls hold the image lock across the proof and copy, and the feed
    /// publishes queued bind/refill work under that same lock.
    pub(in crate::gpu::native_frame::images) fn snapshot_map_ready(
        &self, log: &dyn MapLog, range: (u64, u64), owner: Option<(SparseId, vk::Image)>,
        written_since: Option<u64>,
    ) -> Result<(), &'static str> {
        let (base, end) = range;
        let registered = match owner {
            Some((id, image)) => self.images.get(&(base, id)).is_some_and(|entry| {
                entry.image == image && entry.planes.as_slice() == [range]
            }),
            None => self.dense.contains_key(&base),
        };
        if !registered {
            return Err("prt_feed_owner");
        }
        if self.gate.pending_over(owner, range) {
            return Err("prt_remap");
        }
        let Some(since) = written_since else {
            return if self.gate.moved(log) { Err("prt_remap") } else { Ok(()) };
        };
        let seen = self.gate.seen.load(Ordering::Relaxed);
        let now = log.generation();
        if since > now {
            return Err("prt_write_remapped");
        }
        let from = since.min(seen);
        if from == now {
            return Ok(());
        }
        // A followed image's witness answers (since, seen] whatever the number of unrelated publications; only changes after `seen` come from the log.
        let witness = owner.and_then(|(id, _)| self.images.get(&(base, id))).map(|entry| entry.witness);
        if let Some(w) = witness.filter(|w| since <= seen && seen <= now && w.known_from <= since) {
            if w.last_met > since {
                return Err("prt_write_remapped");
            }
            if seen == now {
                return Ok(());
            }
            let (through, events) = log.poll_changes_since(seen).ok_or("prt_map_history")?;
            // Every change after `seen` is after `since` too.
            if events.iter().any(|event| event.start < end && base < event.end) {
                return Err("prt_write_remapped");
            }
            return if log.generation() != through { Err("prt_remap") } else { Ok(()) };
        }
        // The submission poll's exact history: a source older than the short window is still answered, and a lost history is not a remap.
        let unknown = if since <= seen { "prt_map_history" } else { "prt_remap" };
        let (through, events) = log.poll_changes_since(from).ok_or(unknown)?;
        let latest = events.iter().rev().find(|event| event.start < end && base < event.end);
        match latest {
            Some(event) if event.map_gen > since => Err("prt_write_remapped"),
            Some(_) => Err("prt_remap"),
            None if log.generation() != through => Err("prt_remap"),
            None => Ok(()),
        }
    }

    /// Follows a sparse image made with the residency `state` (the units as the creation bound them) over the guest bytes `base..end`.
    /// `gen_before_query` is `log.generation()` read BEFORE the creation asked for the non-resident spans: a change after it is applied by the
    /// next poll (a change the query already saw gives no diff).
    pub fn register(&mut self, id: SparseId, image: vk::Image, base: u64, end: u64, map: Box<dyn UnitMap + Send>, state: Vec<(Part, Residency)>, gen_before_query: u64) {
        self.register_planes(id, image, &[(base, end)], map, state, gen_before_query);
    }

    /// [`Feed::register`] for an image whose parts lie in more than one guest range (a depth image and its stencil plane, which the game keeps in memory of its
    /// own): `planes[0]` is the image's own span (its key), the rest are met by their own ranges and bring the same image to the query. The planes are disjoint
    /// (the image's creation names an image whose planes overlap by `prt_bind_granularity`), so the non-resident spans of all of them, sorted, are one list
    /// for the image's [`UnitMap::units`].
    pub fn register_planes(&mut self, id: SparseId, image: vk::Image, planes: &[(u64, u64)], map: Box<dyn UnitMap + Send>, state: Vec<(Part, Residency)>, gen_before_query: u64) {
        if (self.images.is_empty() && self.dense.is_empty()) || gen_before_query < self.gate.seen.load(Ordering::Relaxed) {
            self.gate.seen.store(gen_before_query, Ordering::Relaxed);
        }
        let (base, end) = planes[0];
        let key = (base, id);
        for &(b, e) in &planes[1..] {
            self.max_len = self.max_len.max(e.saturating_sub(b));
            self.planes.insert((b, id), (e, key));
        }
        self.max_len = self.max_len.max(end.saturating_sub(base));
        let mut sorted = planes.to_vec();
        sorted.sort_unstable();
        self.images.insert(key, FeedImage { id, image, base, end, planes: sorted, map, state: state.into_iter().collect(), tails: None, depth: None, htile: None, witness: MapWitness { known_from: gen_before_query, last_met: 0 } });
        self.epoch += 1;
        self.store_count();
    }

    /// Has the feed follow the layers of a shared tail region (`SINGLE_MIPTAIL`) of the image registered at `base`: `tails` is each layer's tail state as
    /// the creation read it (`units::shared_tail_layers`, the same spans and generation as the registration). A later change of one layer's state, with
    /// the region itself unchanged, is an [`ImageChange::tails`] entry; without this the image refuses such a change. Only an image whose texels come
    /// from the arena alone should be followed: a layer the game unmaps keeps its place in the bound region, so a write of the GPU into it would not be
    /// discarded as the game's is.
    pub fn register_tail_layers(&mut self, base: u64, id: SparseId, tails: Vec<Residency>) {
        if let Some(img) = self.images.get_mut(&(base, id)) {
            img.tails = Some(tails);
        }
    }

    pub(super) fn register_depth(&mut self, log: &dyn MapLog, base: u64, id: SparseId, generation: u64, htile: Option<(u64, u64)>) {
        let Some(img) = self.images.get_mut(&(base, id)) else { return };
        img.htile = htile;
        let runs = log.direct_runs(generation, &img.planes);
        let backing = |(lo, hi)| match &runs {
            Some(runs) => find_backing(runs, lo, hi),
            None => log.direct_backing((lo, hi)),
        };
        let meta = htile.and_then(backing);
        let mut keys: BTreeMap<_, _> = img.state.iter().filter(|(part, state)| {
            !matches!(part, Part::Meta(_)) && **state == Residency::Resident
        }).map(|(&part, _)| (part, UnitBacking::of(&backing, img.map.as_ref(), part, meta))).collect();
        if log.generation() != generation {
            keys.clear();
        }
        if img.depth.replace(keys).is_none() {
            self.gate.depth_images.fetch_add(1, Ordering::Release);
        }
    }

    /// Follows a dense image (route C) made at guest `base` whose parts lie in `ranges` (`(start, end)`: its layers, its stencil plane, its HTILE; any
    /// order, empty ones dropped): its layers are kept in step with the game's map by `NativeImages::dense_apply` from the events of the same log
    /// (`FeedOut::events`), and a poll hands it only the events that meet one of the ranges. `gen_before_query`: as for [`Feed::register`].
    pub fn register_dense_planes(&mut self, base: u64, ranges: &[(u64, u64)], gen_before_query: u64) {
        if (self.images.is_empty() && self.dense.is_empty()) || gen_before_query < self.gate.seen.load(Ordering::Relaxed) {
            self.gate.seen.store(gen_before_query, Ordering::Relaxed);
        }
        self.dense.entry(base).or_default().push(merged_ranges(ranges.iter().copied()));
        self.dense_changed();
    }

    /// [`Feed::register_dense_planes`] for an image whose ranges the caller does not know: it is handed every event (the whole address space). Only
    /// for a caller with no image behind it (a test double); the store names the ranges.
    pub fn register_dense(&mut self, base: u64, gen_before_query: u64) {
        self.register_dense_planes(base, &[(0, u64::MAX)], gen_before_query);
    }

    /// Stops following a dense image of guest `base` made with `ranges` (made again, or retired): the registration with exactly these ranges goes, so
    /// an image made again at the same base keeps its own. No such registration: nothing goes (more events than needed are handed over, never fewer).
    pub fn unregister_dense_planes(&mut self, base: u64, ranges: &[(u64, u64)]) {
        let ranges = merged_ranges(ranges.iter().copied());
        if let Some(list) = self.dense.get_mut(&base) {
            if let Some(at) = list.iter().position(|r| *r == ranges) {
                list.remove(at);
            }
            if list.is_empty() {
                self.dense.remove(&base);
            }
        }
        self.dense_changed();
    }

    /// [`Feed::unregister_dense_planes`] for a [`Feed::register_dense`] registration.
    pub fn unregister_dense(&mut self, base: u64) {
        self.unregister_dense_planes(base, &[(0, u64::MAX)]);
    }

    /// The registrations changed: the union of their ranges and the gate's count are made again (once per image made or buried).
    fn dense_changed(&mut self) {
        self.dense_ranges = merged_ranges(self.dense.values().flatten().flatten().copied());
        self.store_count();
    }

    fn store_count(&self) {
        let dense: usize = self.dense.values().map(Vec::len).sum();
        self.gate.images.store(self.images.len() + dense, Ordering::Release);
    }

    /// Stops following an image (it was destroyed or reshaped).
    pub fn unregister(&mut self, id: SparseId) {
        self.images.retain(|_, i| {
            if i.id != id { return true }
            if i.depth.is_some() { self.gate.depth_images.fetch_sub(1, Ordering::Release); }
            false
        });
        self.planes.retain(|k, _| k.1 != id);
        self.max_len = self.images.values().flat_map(|i| i.planes.iter()).map(|p| p.1.saturating_sub(p.0)).max().unwrap_or(0);
        self.epoch += 1;
        self.store_count();
    }

    pub fn take_notes(&mut self) -> FeedNotes {
        std::mem::take(&mut self.notes)
    }

    /// The images whose span meets any of the sorted, disjoint `ranges`, in guest order.
    fn meeting(&self, ranges: &[(u64, u64)]) -> Vec<(u64, SparseId)> {
        let mut keys: Vec<(u64, SparseId)> = ranges
            .iter()
            .flat_map(|&(lo, hi)| {
                let from = (lo.saturating_sub(self.max_len), SparseId(0));
                self.images.range(from..(hi, SparseId(0))).filter(move |(_, i)| i.end > lo && i.base < hi).map(|(&k, _)| k)
            })
            .collect();
        // The images whose second plane (a stencil plane) a range meets.
        for &(lo, hi) in ranges {
            let from = (lo.saturating_sub(self.max_len), SparseId(0));
            keys.extend(self.planes.range(from..(hi, SparseId(0))).filter(|(k, v)| v.0 > lo && k.0 < hi).map(|(_, v)| v.1));
        }
        keys.sort_unstable();
        keys.dedup();
        keys
    }

    /// One game submission's look at the change log (live). Quiet when the generation did not move: one `log.generation()`, nothing else.
    /// `nonres` answers the non-resident spans inside a guest range (`Arena::non_resident_spans`).
    pub fn poll(&mut self, log: &dyn MapLog, nonres: &dyn Fn(GuestRange) -> Vec<(u64, u64)>, io: &mut dyn Binder) -> FeedOut {
        self.poll_before_bind(log, nonres, io, &mut |_| {})
    }

    fn poll_before_bind(&mut self, log: &dyn MapLog, nonres: &dyn Fn(GuestRange) -> Vec<(u64, u64)>, io: &mut dyn Binder, before: &mut dyn FnMut(&ImageChange)) -> FeedOut {
        self.poll_with_publication(log, nonres, io, before).0
    }

    fn poll_with_publication(
        &mut self, log: &dyn MapLog, nonres: &dyn Fn(GuestRange) -> Vec<(u64, u64)>,
        io: &mut dyn Binder, before: &mut dyn FnMut(&ImageChange),
    ) -> (FeedOut, Option<MapPublication>) {
        let mut out = FeedOut::default();
        let now = log.generation();
        let seen = self.gate.seen.load(Ordering::Relaxed);
        if now == seen {
            return (out, None);
        }
        if self.images.is_empty() && self.dense.is_empty() {
            self.gate.seen.store(now, Ordering::Relaxed);
            return (out, None);
        }
        let (to, events, complete) = match log.poll_changes_since(seen) {
            Some((to, events)) => (to, events, true),
            None => (now, vec![MapEvent { map_gen: now, start: 0, end: u64::MAX }], false),
        };
        let ranges = merged_ranges(events.iter().map(|e| (e.start, e.end)));
        let keys = if complete { self.meeting(&ranges) } else { self.images.keys().copied().collect() };
        let dense_events: Vec<_> = events.iter().filter(|e| {
            if complete { meets_ranges(&self.dense_ranges, e) } else { !self.dense.is_empty() }
        }).copied().collect();

        // Mark the complete registrations before updating any witness, querying
        // a binder, or advancing the cursor. This also covers work with no bind.
        let sparse = keys.iter().map(|k| {
            let img = &self.images[k];
            (img.id, img.image)
        }).collect();
        let sparse_ranges = keys.iter().flat_map(|k| {
            let img = &self.images[k];
            img.planes.iter().copied().chain(img.htile)
        });
        let dense_ranges = Some(&self.dense).filter(|_| !dense_events.is_empty()).into_iter()
            .flat_map(|dense| dense.values()).flatten()
            .filter(|registration| dense_events.iter().any(|event| event.start < event.end && meets_ranges(registration, event)))
            .flatten().copied();
        let publication = self.gate.begin(PendingPoll {
            sparse, ranges: merged_ranges(sparse_ranges.chain(dense_ranges)),
        });
        if !complete {
            self.notes.overflow += 1;
        }
        out.events = dense_events;
        for k in &keys {
            let img = self.images.get_mut(k).expect("a key just found");
            if complete {
                // The latest change meeting a data plane is the witness this
                // feed already publishes to readers of stored contents.
                if let Some(event) = events.iter().rev().find(|e| {
                    e.start < e.end && img.planes.iter().any(|&(lo, hi)| e.start < hi && lo < e.end)
                }) {
                    img.witness.last_met = img.witness.last_met.max(event.map_gen);
                }
            } else {
                img.witness = MapWitness { known_from: to, last_met: 0 };
            }
        }
        for k in keys {
            let img = self.images.get_mut(&k).expect("a key just found");
            self.notes.requeries += 1;
            if let Some(c) = requery(img, nonres, io, &mut out, log, to, &ranges, complete, before) {
                self.notes.binds += 1;
                out.changes.push(c);
            }
        }
        self.gate.seen.store(to, Ordering::Relaxed);
        (out, publication)
    }

    /// Replay: counts the units of the sparse images the save's `mapchg` ranges `(generation, start, end)` meet (note `prt_replay_map_change`).
    /// Residency is the frame-start state and is never changed: the save gives the ranges, not the state after them. Counted once for one set of
    /// images and one set of lines (a second call with the same lines and images returns 0); returns the units counted now.
    pub fn replay_changes(&mut self, changes: &[(u64, u64, u64)]) -> u64 {
        self.replay_changes_with::<Off>(changes, &mut (), Run::Fixture)
    }

    #[inline]
    fn replay_changes_with<P: EvaluationPolicy>(
        &mut self, changes: &[(u64, u64, u64)], batch: &mut P::Batch, run: Run,
    ) -> u64 {
        let mut ready = census_input::<P>(batch, CENSUS_EMPTY_ROW, run, self.epoch, 0, None);
        if !take_replay_feed_ready(&mut ready, changes, &self.images) {
            return 0;
        }
        drop(ready);
        let done = (self.epoch, lines_hash(changes));
        let mut fresh = census_input::<P>(batch, CENSUS_DEDUP_ROW, run, self.epoch, done.1, None);
        if !take_replay_feed_fresh(&mut fresh, &mut self.replay_done, done) {
            return 0;
        }
        drop(fresh);
        let ranges = merged_ranges(changes.iter().map(|c| (c.1, c.2)));
        let mut counted = 0u64;
        for k in self.meeting(&ranges) {
            let img = &self.images[&k];
            for &part in img.state.keys() {
                let primary = img.map.extent(part);
                let mut evaluation = census_input::<P>(batch, CENSUS_PRIMARY_ROW, run, self.epoch, done.1, primary);
                let hit = take_replay_unit_hit(&mut evaluation, &ranges, primary, &mut counted);
                drop(evaluation);
                if !hit {
                    let second = img.map.second_extent(part);
                    let mut evaluation = census_input::<P>(batch, CENSUS_SECONDARY_ROW, run, self.epoch, done.1, second);
                    take_replay_unit_hit(&mut evaluation, &ranges, second, &mut counted);
                }
            }
        }
        self.notes.replay_units += counted;
        counted
    }
}

const CENSUS_EMPTY_ROW: RowKey<'static> = RowKey {
    family: "wifimg", owner: "images/sparse/feed.rs::replay_changes",
    check: "census:range_images_empty", part: "-", prerequisite: "no map change lines or no followed images",
};
const CENSUS_DEDUP_ROW: RowKey<'static> = RowKey {
    check: "census:dedup", prerequisite: "same epoch and saved line tuple", ..CENSUS_EMPTY_ROW
};
const CENSUS_PRIMARY_ROW: RowKey<'static> = RowKey {
    check: "census:primary_unit_extent", prerequisite: "followed unit and changed range", ..CENSUS_EMPTY_ROW
};
const CENSUS_SECONDARY_ROW: RowKey<'static> = RowKey {
    check: "census:secondary_unit_extent", prerequisite: "primary unit extent does not meet change", ..CENSUS_EMPTY_ROW
};

#[inline(always)]
fn census_input<'a, P: EvaluationPolicy>(
    batch: &'a mut P::Batch, row: RowKey<'static>, run: Run, epoch: u64, hash: u64, extent: Option<(u64, u64)>,
) -> Evaluation<'a, P> {
    Evaluation::begin(batch, || {
        let premise = row == CENSUS_EMPTY_ROW || row == CENSUS_DEDUP_ROW;
        let class = if premise { "feed_state" } else if extent.is_some() { "declared_interval" } else { "no_interval" };
        let provenance = match run {
            Run::Replay { .. } => Provenance::Exact { facts: if premise {
                "saved mapchg lines and the replay feed registration epoch and census key"
            } else {
                "registered sparse image unit extent against the replay's merged saved mapchg ranges"
            } },
            Run::Fixture if premise => Provenance::Premise {
                missing: "saved map change lines at the feed call",
                preserved: "native feed registration epoch and previous census key",
            },
            Run::Fixture => Provenance::Varied {
                domain: "UnitMap optional extent and sorted disjoint nonempty map change intervals",
                representative: "unit without an extent or with a known interval against the exact coalesced ranges",
                preserved: "unit identity, registration epoch and primary-before-secondary order",
            },
        };
        Input {
            row, scenario: "saved_feed", class, run, provenance,
            occurrence: Occurrence { command: extent.map_or(u64::MAX, |(start, _)| start), version: hash, generation: epoch },
            device_offer: 0, specialization: "sparse range census",
        }
    })
}

#[inline(always)]
fn decide_replay_feed_ready<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, changes: &[(u64, u64, u64)], images: &BTreeMap<(u64, SparseId), FeedImage>,
) -> bool {
    if changes.is_empty() {
        return rdna::decide!(P, evaluation, "image.sparse.census.ready.no_lines", false);
    }
    if images.is_empty() {
        return rdna::decide!(P, evaluation, "image.sparse.census.ready.no_images", false);
    }
    rdna::decide!(P, evaluation, "image.sparse.census.ready.followed", true)
}

#[inline(always)]
fn take_replay_feed_ready<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, changes: &[(u64, u64, u64)], images: &BTreeMap<(u64, SparseId), FeedImage>,
) -> bool {
    let ready = decide_replay_feed_ready(evaluation, changes, images);
    rdna::consume_decision!(P, evaluation, "image.sparse.census.ready.consume", ready)
}

#[inline(always)]
fn decide_replay_feed_fresh<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, previous: Option<(u64, u64)>, key: (u64, u64),
) -> bool {
    if previous == Some(key) {
        return rdna::decide!(P, evaluation, "image.sparse.census.fresh.repeated", false);
    }
    rdna::decide!(P, evaluation, "image.sparse.census.fresh.new_key", true)
}

#[inline(always)]
fn take_replay_feed_fresh<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, previous: &mut Option<(u64, u64)>, key: (u64, u64),
) -> bool {
    let fresh = decide_replay_feed_fresh(evaluation, *previous, key);
    if fresh {
        *previous = Some(key);
    }
    rdna::consume_decision!(P, evaluation, "image.sparse.census.fresh.consume", fresh)
}

#[inline(always)]
fn decide_replay_unit_hit<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, ranges: &[(u64, u64)], extent: Option<(u64, u64)>,
) -> bool {
    let Some((start, end)) = extent else {
        return rdna::decide!(P, evaluation, "image.sparse.census.extent.absent", false);
    };
    // These ranges are sorted and disjoint. Once an interval ends strictly
    // after start, its start is the earliest remaining start.
    let Some(range) = ranges.get(ranges.partition_point(|r| r.1 <= start)) else {
        return rdna::decide!(P, evaluation, "image.sparse.census.extent.after", false);
    };
    if range.0 < end {
        return rdna::decide!(P, evaluation, "image.sparse.census.extent.meets", true);
    }
    rdna::decide!(P, evaluation, "image.sparse.census.extent.before", false)
}

#[inline(always)]
fn take_replay_unit_hit<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, ranges: &[(u64, u64)], extent: Option<(u64, u64)>, counted: &mut u64,
) -> bool {
    let hit = decide_replay_unit_hit(evaluation, ranges, extent);
    if hit {
        *counted += 1;
    }
    rdna::consume_decision!(P, evaluation, "image.sparse.census.extent.consume", hit)
}

/// Asks one image for its units again and queues the binds the difference needs: unbinds first, then binds, each in unit order. None: nothing changed
/// (or nothing could be bound: the refusals are in `out`).
fn requery(
    img: &mut FeedImage, nonres: &dyn Fn(GuestRange) -> Vec<(u64, u64)>, io: &mut dyn Binder, out: &mut FeedOut,
    log: &dyn MapLog, generation: u64, ranges: &[(u64, u64)], complete: bool, before: &mut dyn FnMut(&ImageChange),
) -> Option<ImageChange> {
    let mut spans: Vec<(u64, u64)> = Vec::new();
    for &(b, e) in &img.planes {
        spans.extend(nonres(GuestRange { base: b, len: e - b }));
    }
    let tails_now = img.tails.as_ref().and_then(|_| img.map.tail_layers(&spans));
    let plan = if let Some(before) = &img.tails {
        match &tails_now {
            Some(now) if now.len() == before.len() && !now.is_empty() && img.state.len() == 1 => {
                let region = super::units::followed_tail(now);
                if img.state.contains_key(&region.0) { Ok(vec![region]) } else { Err(name::PRT_BIND_GRANULARITY) }
            }
            _ => Err(name::PRT_BIND_GRANULARITY),
        }
    } else if img.map.tail_layers_split(&spans) {
        Err(name::PRT_SPARSE_SINGLE_MIPTAIL)
    } else {
        img.map.units(&spans)
    };
    let units = match plan {
        Ok(u) => u,
        Err(n) => {
            out.refused.push((img.id, n));
            if let Some(depth) = &mut img.depth {
                depth.clear();
                // The guest change cut an indivisible Vulkan unit. Report
                // this as an unserved change even though no bind took place.
                return Some(ImageChange { id: img.id, image: img.image, mapped: Vec::new(), unmapped: Vec::new(), tails: Vec::new(),
                    bind_value: 0, depth: Vec::new(), generation, depth_tracked: true, refusal: Some(n) });
            }
            return None;
        }
    };
    let mut depth_changed = Vec::new();
    let mut changed: Vec<(Part, Residency)> = Vec::new();
    let mut replaced = Vec::new();
    let touched = |(lo, hi)| ranges.get(ranges.partition_point(|r| r.1 <= lo)).is_some_and(|r| r.0 < hi);
    let meta_touched = img.htile.is_some_and(touched);
    let runs = img.depth.as_ref().and_then(|_| log.direct_runs(generation, &img.planes));
    let backing = |(lo, hi)| match &runs {
        Some(runs) => find_backing(runs, lo, hi),
        None => log.direct_backing((lo, hi)),
    };
    let htile = img.htile.and_then(backing);
    let protected_htile = if complete {
        None
    } else {
        img.htile.zip(runs.as_deref()).and_then(|((lo, hi), runs)| find_protected_backing(runs, lo, hi))
    };
    let metadata_proven = img.htile.is_none() || protected_htile.is_some();
    for (part, state) in units {
        let old_state = img.state.get(&part).copied();
        let residency = old_state != Some(state);
        if residency { changed.push((part, state)) }
        if matches!(part, Part::Meta(_)) { continue }
        if let Some(depth) = &img.depth {
            if !residency && (state != Residency::Resident || !(meta_touched || img.map.extent(part).is_some_and(touched) || img.map.second_extent(part).is_some_and(touched))) {
                continue;
            }
            let previous = depth.get(&part).copied();
            let mut incoming = if state == Residency::Resident { UnitBacking::of(&backing, img.map.as_ref(), part, htile) } else { UnitBacking::default() };
            let retained = !complete && !residency && metadata_proven && previous.is_some()
                && runs.as_deref().and_then(|runs| UnitBacking::protected(runs, img.map.as_ref(), part, protected_htile)) == previous;
            if log.generation() != generation {
                incoming = UnitBacking::default();
            } else if retained {
                // The sparse page and its guest backing survived. Keep the
                // current native contents and the existing ledger state.
                continue;
            }
            // Lost map events cannot prove the order of a departing writer.
            let old = if complete { previous.unwrap_or_default() } else { UnitBacking::default() };
            // Even with both ends resident, the original bytes need not
            // belong to the direct allocation currently behind this address.
            let metadata_replaced = meta_touched && (old.htile != incoming.htile || old.htile.is_none());
            if residency || old != incoming || old == UnitBacking::default() || metadata_replaced {
                if !residency { replaced.push(part) }
                depth_changed.push(DepthChange { part, old, incoming, metadata_replaced });
            }
        }
    }
    // The layers of a followed shared tail whose own state moved: no bind, their texels are read again (a registration with no earlier state of the
    // layers' count names every layer).
    let tail_moves = match (&img.tails, &tails_now) {
        (Some(before), Some(now)) => super::units::shared_tail_changes(before, now),
        _ => Vec::new(),
    };
    if changed.is_empty() && replaced.is_empty() && tail_moves.is_empty() {
        return None;
    }
    changed.sort_unstable_by_key(|c| c.0);
    let mut list = BindList::default();
    let (mut mapped, mut unmapped) = (Vec::new(), Vec::new());
    let mut allocation_refusal = None;
    for &(part, _) in changed.iter().filter(|c| c.1 == Residency::NonResident) {
        list.unbind(part);
        unmapped.push(part);
    }
    for &(part, _) in changed.iter().filter(|c| c.1 == Residency::Resident) {
        match io.place(img.id, part) {
            Ok(pages) => {
                list.bind(part, pages);
                mapped.push(part);
            }
            Err(n) => {
                out.refused.push((img.id, n));
                allocation_refusal = Some(n);
            }
        }
    }
    // An unallocated shared region cannot accept layer uploads or advance their receipts.
    if img.tails.is_some() && allocation_refusal.is_some() {
        return None;
    }
    if list.is_empty() && replaced.is_empty() && tail_moves.is_empty() && (img.depth.is_none() || allocation_refusal.is_none()) {
        return None;
    }
    mapped.extend(replaced);
    depth_changed.retain(|c| mapped.contains(&c.part) || unmapped.contains(&c.part));
    let refusal = img.depth.as_ref().and(allocation_refusal);
    let mut change = ImageChange { id: img.id, image: img.image, mapped, unmapped, tails: tail_moves, bind_value: 0, depth: depth_changed,
        generation, depth_tracked: img.depth.is_some(), refusal };
    if !change.depth.is_empty() && change.refusal.is_none() {
        before(&change);
    }
    // A list the binder refuses leaves the image's recorded residency as it was (the binder returns the pages it was given) and is named; the next
    // change that meets the image asks again.
    let result = if list.is_empty() { Ok(0) } else { io.try_queue(img.image, list) };
    match result {
        Ok(bind_value) => {
            for &p in &change.unmapped {
                img.state.insert(p, Residency::NonResident);
            }
            for &p in &change.mapped {
                img.state.insert(p, Residency::Resident);
            }
            if img.tails.is_some() {
                img.tails = tails_now;
            }
            if let Some(depth) = &mut img.depth {
                for c in &change.depth {
                    if change.unmapped.contains(&c.part) {
                        depth.remove(&c.part);
                    } else {
                        depth.insert(c.part, c.incoming);
                    }
                }
            }
            change.bind_value = bind_value;
            Some(change)
        }
        Err(n) => {
            out.refused.push((img.id, n));
            if change.depth_tracked {
                change.refusal = Some(n);
                Some(change)
            } else {
                None
            }
        }
    }
}

/// The non-resident spans of `r` in the process's own memory: the unmapped runs (`unmapped(lo, hi)`: `mem::unmapped_runs`) inside the PRT
/// apertures (`apertures`: `(base, size)`, size 0 = not set; `ps5::prt_apertures`), cut to `r`, sorted, disjoint. The unmapped pages of an aperture
/// are the non-resident ones (`sceKernelSetPrtAperture`); an unmapped page outside every aperture is no PRT page and is not named here. No aperture
/// meets `r`: empty, and `unmapped` (the mapping table's lock) is not asked.
pub fn live_non_resident_spans(r: GuestRange, apertures: &[(u64, u64); 3], unmapped: &dyn Fn(u64, u64) -> Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    let end = r.base.saturating_add(r.len);
    let mut out: Vec<(u64, u64)> = Vec::new();
    for &(b, n) in apertures {
        if n == 0 {
            continue;
        }
        let (lo, hi) = (b.max(r.base), b.saturating_add(n).min(end));
        if lo < hi {
            out.extend(unmapped(lo, hi));
        }
    }
    // (Apertures may overlap: the same pages are then asked twice; join them.)
    merged_ranges(out.into_iter())
}

/// Whether any byte of `r` lies inside one of the PRT apertures (`apertures`: `(base, size)`, size 0 = not set; `ps5::prt_apertures`). Only the pages of an
/// aperture can be non-resident (`live_non_resident_spans`), so an image over none of them can never gain a non-resident byte, whatever the game unmaps;
/// an image over one can (the late unmap). Pure: no lock, no walk of the mappings. An empty range holds no byte.
pub fn in_prt_aperture(r: GuestRange, apertures: &[(u64, u64); 3]) -> bool {
    let end = r.base.saturating_add(r.len);
    apertures.iter().any(|&(b, n)| n != 0 && b.max(r.base) < b.saturating_add(n).min(end))
}

/// What a lane of the live engine owns: the feed behind its own lock, the lock-free gate in front of it and the binder (set by the sparse path
/// when the device offers sparse residency; without one no image is registered).
pub struct SparseLane {
    gate: Arc<FeedGate>,
    inner: Mutex<LaneInner>,
}

struct LaneInner {
    feed: Feed,
    io: Option<Box<dyn Binder + Send>>,
}

impl Default for SparseLane {
    fn default() -> Self {
        SparseLane::new()
    }
}

impl SparseLane {
    pub(in crate::gpu::native_frame) fn replay_census<P: EvaluationPolicy>(
        &self, changes: &[(u64, u64, u64)], batch: &mut P::Batch, run: Run,
    ) -> u64 {
        self.inner.lock().feed.replay_changes_with::<P>(changes, batch, run)
    }

    pub(in crate::gpu::native_frame) fn depth_changes_pending(&self, log: &dyn MapLog) -> bool {
        self.gate.moved(log) && self.gate.depth_images.load(Ordering::Acquire) != 0
    }
    pub fn new() -> SparseLane {
        SparseLane::from_feed(Feed::new())
    }

    /// A lane over a feed that already follows images (its gate becomes the lane's).
    pub fn from_feed(feed: Feed) -> SparseLane {
        SparseLane { gate: feed.gate(), inner: Mutex::new(LaneInner { feed, io: None }) }
    }

    /// The binder (the page pool and the bind queue), once the device has one.
    pub fn set_binder(&self, io: Box<dyn Binder + Send>) {
        self.inner.lock().io = Some(io);
    }

    /// Runs `f` on the feed and the binder with the lane's lock held (to register or remove an image).
    pub fn with<R>(&self, f: impl FnOnce(&mut Feed, Option<&mut Box<dyn Binder + Send>>) -> R) -> R {
        let mut g = self.inner.lock();
        let g = &mut *g;
        f(&mut g.feed, g.io.as_mut())
    }

    /// The start of a game submission. `follow_log`: the residency is the game's map as the kernel keeps it (live); false for a replay, whose residency
    /// is the save's frame-start state. `replay`: the save's `mapchg` ranges (empty live). Returns what was bound, with the notes counted.
    /// Nothing moved and nothing to count: two atomic loads and a slice test, no lock.
    pub fn submission(&self, log: &dyn MapLog, follow_log: bool, replay: &[(u64, u64, u64)], nonres: &dyn Fn(GuestRange) -> Vec<(u64, u64)>) -> Option<(FeedOut, FeedNotes)> {
        self.submission_with_publication(log, follow_log, replay, nonres, &mut |_| {})
            .map(|(out, notes, _publication)| (out, notes))
    }

    pub(in crate::gpu::native_frame) fn submission_with_publication(
        &self, log: &dyn MapLog, follow_log: bool, replay: &[(u64, u64, u64)], nonres: &dyn Fn(GuestRange) -> Vec<(u64, u64)>,
        before: &mut dyn FnMut(&ImageChange),
    ) -> Option<(FeedOut, FeedNotes, Option<MapPublication>)> {
        let moved = follow_log && self.gate.moved(log);
        if !moved && (replay.is_empty() || self.gate.images.load(Ordering::Acquire) == 0) {
            return None;
        }
        let mut g = self.inner.lock();
        let g = &mut *g;
        let (out, publication) = if moved {
            // With no binder (a device that offers no sparse images) only the dense images are followed: nothing is bound.
            match g.io.as_deref_mut() {
                Some(io) => g.feed.poll_with_publication(log, nonres, io, before),
                None => g.feed.poll_with_publication(log, nonres, &mut NoBinder, before),
            }
        } else {
            (FeedOut::default(), None)
        };
        g.feed.replay_changes(replay);
        let notes = g.feed.take_notes();
        Some((out, notes, publication))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::super::{Tail, Unit};
    use super::*;
    use ash::vk::Handle;
    use std::cell::{Cell, RefCell};
    use std::collections::VecDeque;

    const BASE: u64 = 0x10_0000_0000;
    const SLOT: u64 = 0x1_0000;

    fn unit(layer: u32) -> Part {
        Part::Unit(Unit { layer, level: 0, block: None, slab: 0 })
    }

    /// An image of `n` slots, one unit per slot at `base + layer * SLOT`: a slot is non-resident when wholly inside a span, resident when wholly outside
    /// every span, and a span that cuts it is `prt_bind_granularity`.
    struct Slots {
        base: u64,
        n: u32,
    }
    impl UnitMap for Slots {
        fn units(&self, nonres: &[(u64, u64)]) -> Result<Vec<(Part, Residency)>, &'static str> {
            let mut v = Vec::new();
            for l in 0..self.n {
                let (s, e) = (self.base + l as u64 * SLOT, self.base + (l as u64 + 1) * SLOT);
                let covered: u64 = nonres.iter().map(|&(a, b)| b.min(e).saturating_sub(a.max(s))).sum();
                match covered {
                    0 => v.push((unit(l), Residency::Resident)),
                    c if c == SLOT => v.push((unit(l), Residency::NonResident)),
                    _ => return Err(name::PRT_BIND_GRANULARITY),
                }
            }
            Ok(v)
        }
        fn extent(&self, part: Part) -> Option<(u64, u64)> {
            match part {
                Part::Unit(u) if u.layer < self.n => Some((self.base + u.layer as u64 * SLOT, self.base + (u.layer as u64 + 1) * SLOT)),
                _ => None,
            }
        }
    }

    /// The kernel log of a test: a ring of `keep` changes; the calls counted.
    struct Log {
        gen_now: Cell<u64>,
        ring: RefCell<VecDeque<MapEvent>>,
        keep: usize,
        gen_calls: Cell<u32>,
        since_calls: Cell<u32>,
    }
    impl Log {
        fn new(keep: usize) -> Log {
            Log { gen_now: Cell::new(0), ring: RefCell::new(VecDeque::new()), keep, gen_calls: Cell::new(0), since_calls: Cell::new(0) }
        }
        fn change(&self, start: u64, end: u64) {
            let g = self.gen_now.get() + 1;
            self.gen_now.set(g);
            let mut r = self.ring.borrow_mut();
            if r.len() >= self.keep {
                r.pop_front();
            }
            r.push_back(MapEvent { map_gen: g, start, end });
        }
    }
    impl MapLog for Log {
        fn generation(&self) -> u64 {
            self.gen_calls.set(self.gen_calls.get() + 1);
            self.gen_now.get()
        }
        fn changes_since(&self, generation: u64) -> Option<(u64, Vec<MapEvent>)> {
            self.since_calls.set(self.since_calls.get() + 1);
            let now = self.gen_now.get();
            let r = self.ring.borrow();
            if now == generation {
                return Some((now, vec![]));
            }
            if r.front().is_none_or(|e| e.map_gen > generation + 1) {
                return None;
            }
            Some((now, r.iter().filter(|e| e.map_gen > generation).copied().collect()))
        }
    }

    /// The pool and the bind queue of a test: every call recorded; `full` makes the pool refuse.
    #[derive(Default)]
    struct Rec {
        placed: Vec<(SparseId, Part)>,
        lists: Vec<(vk::Image, BindList)>,
        full: bool,
        /// The binder refuses every list by this name (`try_queue`).
        refuse: Option<&'static str>,
    }
    impl Pages for Rec {
        fn place(&mut self, image: SparseId, part: Part) -> Result<PageRef, &'static str> {
            if self.full {
                return Err(name::PRT_PAGE_POOL_FULL);
            }
            self.placed.push((image, part));
            Ok(PageRef { chunk: 0, offset: self.placed.len() as u64 * SLOT })
        }
    }
    impl SparseBinds for Rec {
        fn queue(&mut self, image: vk::Image, list: BindList) -> u64 {
            self.lists.push((image, list));
            self.lists.len() as u64
        }
        fn try_queue(&mut self, image: vk::Image, list: BindList) -> Result<u64, &'static str> {
            match self.refuse {
                Some(n) => Err(n),
                None => Ok(self.queue(image, list)),
            }
        }
    }

    /// The unmapped spans of the test's memory, as the arena answers them (cut to the range); the questions counted.
    struct Mem(RefCell<Vec<(u64, u64)>>, Cell<u32>);
    impl Mem {
        fn new(spans: &[(u64, u64)]) -> Mem {
            Mem(RefCell::new(spans.to_vec()), Cell::new(0))
        }
        fn answer(&self) -> impl Fn(GuestRange) -> Vec<(u64, u64)> + '_ {
            move |r| {
                self.1.set(self.1.get() + 1);
                crate::gpu::native_frame::issue::arena::non_resident_spans_of(&self.0.borrow(), r)
            }
        }
    }

    fn slot(i: u64) -> (u64, u64) {
        (BASE + i * SLOT, BASE + (i + 1) * SLOT)
    }

    fn all_resident(n: u32) -> Vec<(Part, Residency)> {
        (0..n).map(|l| (unit(l), Residency::Resident)).collect()
    }

    pub(in crate::gpu::native_frame) fn wifimg_fence_feed_witnesses(witnesses: &mut crate::gpu::native_frame::issue::allwhy::what_if::wifimg::fence::Witnesses) {
        replay::tests::backing_witnesses(witnesses);
    }

    pub(crate) fn feed_census_batch() -> rdna::seal::WitnessBatch {
        struct PairedExtents;
        impl UnitMap for PairedExtents {
            fn units(&self, _: &[(u64, u64)]) -> Result<Vec<(Part, Residency)>, &'static str> {
                panic!("saved census must preserve residency")
            }
            fn extent(&self, part: Part) -> Option<(u64, u64)> {
                match part {
                    Part::Unit(u) if u.layer < 3 => Some(slot(u64::from(u.layer))),
                    _ => None,
                }
            }
            fn second_extent(&self, part: Part) -> Option<(u64, u64)> {
                match part {
                    Part::Unit(u) if u.layer != 0 => Some(slot(6 + u64::from(u.layer))),
                    _ => None,
                }
            }
        }

        fn register(feed: &mut Feed) {
            feed.register_planes(
                SparseId(1), vk::Image::from_raw(1),
                &[(slot(0).0, slot(2).1), (slot(7).0, slot(9).1)],
                Box::new(PairedExtents), all_resident(4), 1,
            );
        }
        let mut batch = rdna::seal::WitnessBatch::default();
        let (_images, replay) = super::super::host::tests::replay_images(true);
        let observed = replay.lane;
        let mut control = Feed::new();
        let check = |control: &mut Feed, batch: &mut rdna::seal::WitnessBatch, lines: &[_], want| {
            assert_eq!(observed.replay_census::<rdna::seal::On>(lines, batch, Run::Fixture), want);
            assert_eq!(control.replay_changes(lines), want);
        };
        let one = [(2, slot(1).0, slot(1).1)];
        check(&mut control, &mut batch, &[], 0);
        check(&mut control, &mut batch, &one, 0);
        observed.with(|feed, _| register(feed));
        register(&mut control);
        check(&mut control, &mut batch, &[], 0);
        check(&mut control, &mut batch, &one, 1);
        check(&mut control, &mut batch, &one, 0);
        // Adjacent intervals miss, partial intervals hit, and only a primary
        // miss permits the secondary test. These ranges end before layers
        // whose extents sort after both changes.
        let two = [
            (2, slot(1).0, slot(1).1), (3, slot(8).0 + 7, slot(8).1 - 7),
        ];
        check(&mut control, &mut batch, &two, 2);
        // A primary hit and a secondary hit on the same part count once.
        let both = [
            (2, slot(1).0, slot(1).1), (3, slot(7).0, slot(7).1),
        ];
        check(&mut control, &mut batch, &both, 1);
        let later_stencil = [(2, slot(1).0, slot(1).1), (3, slot(9).0, slot(9).1)];
        check(&mut control, &mut batch, &later_stencil, 2);
        // With the identical lines, re-registering changes just the epoch.
        observed.with(|feed, _| register(feed));
        register(&mut control);
        check(&mut control, &mut batch, &later_stencil, 2);
        check(&mut control, &mut batch, &later_stencil, 0);
        let all = [(4, slot(0).0, slot(9).1)];
        check(&mut control, &mut batch, &all, 4);
        assert_eq!(observed.with(|feed, _| feed.take_notes()).replay_units, 12);
        assert_eq!(control.take_notes().replay_units, 12);
        batch
    }

    #[test]
    fn wifimg_fiximgk_feed_domains() {
        let _device = crate::mem::test_state::DEVICE.lock();
        use crate::seal_audit::{AuditMode, Proofs, catalogues, verify};
        // The census fixture reads the device context, which another test used to start: with a narrow filter this one ran alone and panicked
        // "Vulkan not initialized". It starts the context itself and is skipped on a machine with no Vulkan device (as `fixrsparse2_strict_keeps...`).
        if let Err(e) = crate::gpu::vk::init() {
            eprintln!("wifimg_fiximgk_feed_domains skipped: no Vulkan device ({e})");
            return;
        }
        let catalogue = catalogues::Catalogue::in_tree(catalogues::runtime_path(), "wifimg").unwrap();
        let keys = [CENSUS_EMPTY_ROW, CENSUS_DEDUP_ROW, CENSUS_PRIMARY_ROW, CENSUS_SECONDARY_ROW];
        let rows: Vec<_> = catalogue.catalogue_rows().unwrap().into_iter()
            .filter(|row| keys.contains(&row.key)).collect();
        let entries: Vec<_> = catalogue.entries().unwrap().into_iter()
            .filter(|entry| keys.contains(&entry.row)).collect();
        assert_eq!(rows.len(), keys.len());
        assert_eq!(entries.len(), 13);
        let batch = feed_census_batch();
        let audit = verify(rows, &entries, [&batch], AuditMode::UNIT, &Proofs::default()).unwrap();
        assert_eq!(audit.gap_rows(), 0, "{}", audit.report());
    }

    #[test]
    fn depthslice7_feed_keeps_incoming_identity_when_residency_is_unchanged() {
        use crate::mem::DirectBacking;
        struct BackingLog(Log, RefCell<BTreeMap<u64, DirectBacking>>);
        impl MapLog for BackingLog {
            fn generation(&self) -> u64 { self.0.generation() }
            fn changes_since(&self, g: u64) -> Option<(u64, Vec<MapEvent>)> { self.0.changes_since(g) }
            fn direct_backing(&self, (base, _): (u64, u64)) -> Option<DirectBacking> { self.1.borrow().get(&base).copied() }
        }
        let z0 = DirectBacking { physical: 0x20000, len: SLOT, lifetime: 4, exposure: 1 };
        let z1 = DirectBacking { physical: 0x30000, len: SLOT, lifetime: 5, exposure: 1 };
        let log = BackingLog(Log::new(4), RefCell::new(BTreeMap::from([(BASE, z0), (BASE + SLOT, z1)])));
        let mut f = Feed::new();
        let id = SparseId(1);
        f.register(id, vk::Image::from_raw(7), BASE, BASE + 2 * SLOT, Box::new(Slots { base: BASE, n: 2 }), all_resident(2), 0);
        f.register_depth(&log, BASE, id, 0, None);
        let mem = Mem::new(&[]);
        let mut binder = Rec::default();
        log.0.change(BASE + 10 * SLOT, BASE + 11 * SLOT);
        assert!(f.poll(&log, &mem.answer(), &mut binder).changes.is_empty());
        let replacement = DirectBacking { physical: 0x40000, lifetime: 6, ..z0 };
        log.1.borrow_mut().insert(BASE, replacement);
        log.0.change(BASE, BASE + SLOT);
        let mut saved = Vec::new();
        let out = f.poll_before_bind(&log, &mem.answer(), &mut binder, &mut |c| saved.extend(c.depth.iter().copied()));
        assert_eq!(out.changes.len(), 1);
        assert_eq!(out.changes[0].mapped, [unit(0)]);
        assert_eq!(out.changes[0].bind_value, 0);
        assert_eq!(saved[0].old.primary, Some(z0));
        assert_eq!(saved[0].incoming.primary, Some(replacement));
        assert!(binder.lists.is_empty());
        mem.0.borrow_mut().push(slot(0));
        log.1.borrow_mut().remove(&BASE);
        log.0.change(BASE, BASE + SLOT);
        let out = f.poll_before_bind(&log, &mem.answer(), &mut binder, &mut |c| {
            assert_eq!(c.bind_value, 0);
            assert_eq!(c.unmapped, [unit(0)]);
            assert_eq!(c.depth[0].old.primary, Some(replacement));
        });
        assert_eq!(out.changes[0].bind_value, 1);
        assert_eq!(binder.lists.len(), 1);
    }

    /// A feed with one pool image of 4 slots, slot 2 unmapped, registered at generation 0 over a fresh log.
    fn pool(img: u64) -> (Feed, Log, Mem, Rec) {
        let mut f = Feed::new();
        let mut state = all_resident(4);
        state[2].1 = Residency::NonResident;
        f.register(SparseId(1), vk::Image::from_raw(img), BASE, BASE + 4 * SLOT, Box::new(Slots { base: BASE, n: 4 }), state, 0);
        (f, Log::new(8), Mem::new(&[slot(2)]), Rec::default())
    }

    #[test]
    fn n23sp1c_sparse_mark_precedes_the_bind_and_survives_payload_take() {
        let (mut feed, log, mem, mut binder) = pool(7);
        let gate = feed.gate();
        let span = (BASE, BASE + 4 * SLOT);
        let owner = (SparseId(1), vk::Image::from_raw(7));
        let disjoint = slot(8);
        feed.register_dense_planes(disjoint.0, &[disjoint], 0);
        let sparse_data = mem.answer();
        mem.0.borrow_mut().clear();
        log.change(slot(2).0, slot(2).1);

        let (out, publication) = feed.poll_with_publication(&log, &|range| {
            assert_eq!(gate.seen.load(Ordering::Relaxed), 0);
            assert!(gate.pending_over(Some(owner), span));
            assert!(!gate.pending_over(None, disjoint));
            sparse_data(range)
        }, &mut binder, &mut |_| {});
        let publication = publication.expect("map change marked");
        assert_eq!(binder.lists.len(), 1);
        assert_eq!(out.changes[0].mapped, [unit(2)]);
        assert_eq!(gate.seen.load(Ordering::Relaxed), 1);

        let pending = super::super::host::PendingMaps::default();
        pending.push(out.events, out.changes);
        let work = pending.take();
        assert_eq!(work.changes.len(), 1);
        assert!(!pending.waiting());
        assert!(!feed.map_current_over(&log, owner.0, span));
        assert_eq!(feed.snapshot_map_ready(&log, span, Some(owner), Some(1)), Err("prt_remap"));
        assert!(feed.dense_map_current_over(&log, disjoint), "a disjoint draw's lookup is still current");
        drop(publication);

        assert!(feed.map_current_over(&log, owner.0, span));
        assert!(feed.dense_map_current_over(&log, disjoint));
    }

    #[test]
    fn n23sp1c_sparse_later_mark_survives_same_base_replacement_and_older_retirement() {
        let (mut feed, log, mem, mut binder) = pool(7);
        let span = (BASE, BASE + 4 * SLOT);
        log.change(slot(2).0, slot(2).1);
        let (_, first) = feed.poll_with_publication(&log, &mem.answer(), &mut binder, &mut |_| {});
        let first = first.unwrap();

        feed.unregister(SparseId(1));
        let replacement = SparseId(2);
        feed.register(replacement, vk::Image::from_raw(8), span.0, span.1,
            Box::new(Slots { base: BASE, n: 4 }), all_resident(4), 0);
        let (_, second) = feed.poll_with_publication(&log, &mem.answer(), &mut binder, &mut |_| {});
        let second = second.unwrap();
        assert_ne!(first.serial, second.serial, "registration rewound the cursor");
        drop(first);
        assert!(!feed.map_current_over(&log, replacement, span));
        drop(second);
        assert!(feed.map_current_over(&log, replacement, span));
    }

    #[test]
    fn n23sp1c_sparse_overflow_marks_sparse_and_dense_registrations() {
        let (mut feed, _, mem, mut binder) = pool(7);
        let sparse = (BASE, BASE + 4 * SLOT);
        let dense = slot(8);
        let unrelated = slot(12);
        feed.register_dense_planes(dense.0, &[dense], 0);
        let log = Log::new(1);
        log.change(unrelated.0, unrelated.1);
        log.change(unrelated.0, unrelated.1);

        let (out, publication) = feed.poll_with_publication(&log, &mem.answer(), &mut binder, &mut |_| {});
        let publication = publication.unwrap();
        assert_eq!(out.events, [MapEvent { map_gen: 2, start: 0, end: u64::MAX }]);
        assert!(out.changes.is_empty());
        assert!(!feed.map_current_over(&log, SparseId(1), sparse));
        assert!(!feed.dense_map_current_over(&log, dense));
        assert!(feed.dense_map_current_over(&log, unrelated));
        assert_eq!(feed.take_notes().overflow, 1);
        drop(publication);
        assert!(feed.map_current_over(&log, SparseId(1), sparse));
        assert!(feed.dense_map_current_over(&log, dense));
    }

    #[test]
    fn a_record_is_current_over_an_image_unless_a_change_meets_its_span() {
        let (mut feed, log, mem, mut io) = pool(7);
        let (id, span) = (SparseId(1), (BASE, BASE + 4 * SLOT));
        assert!(feed.map_current_over(&log, id, span), "nothing moved: the gate answers");
        assert_eq!(log.since_calls.get(), 0, "and the log is not read");
        // A change of other memory: the gate moved, the image's record did not.
        log.change(BASE + 10 * SLOT, BASE + 11 * SLOT);
        assert!(feed.gate().moved(&log));
        assert!(feed.map_current_over(&log, id, span));
        // Touching the span at either end, and an empty range inside it, meet no byte.
        log.change(BASE - SLOT, BASE);
        log.change(BASE + 4 * SLOT, BASE + 5 * SLOT);
        log.change(BASE + SLOT, BASE + SLOT);
        assert!(feed.map_current_over(&log, id, span), "edges and an empty range");
        // One byte inside.
        log.change(BASE + 3 * SLOT + 8, BASE + 3 * SLOT + 9);
        assert!(!feed.map_current_over(&log, id, span));
        // The poll takes the changes in: current again, and the gate agrees.
        feed.poll(&log, &mem.answer(), &mut io);
        assert!(!feed.gate().moved(&log));
        assert!(feed.map_current_over(&log, id, span));
    }

    #[test]
    fn current_over_reads_the_log_once_for_one_stretch_and_not_on_a_guess() {
        let (feed, log, _, _) = pool(7);
        let (id, span) = (SparseId(1), (BASE, BASE + 4 * SLOT));
        log.change(BASE + 10 * SLOT, BASE + 11 * SLOT);
        for _ in 0..5 {
            assert!(feed.map_current_over(&log, id, span));
        }
        assert_eq!(log.since_calls.get(), 1, "five questions of one generation, one read");
        log.change(BASE + SLOT, BASE + 2 * SLOT);
        assert!(!feed.map_current_over(&log, id, span), "a new generation is read again");
        assert_eq!(log.since_calls.get(), 2);
        // The ring no longer reaches back: the history is lost, so the record is not taken for current.
        let (feed, _, _, _) = pool(8);
        let small = Log::new(1);
        for k in 0..3 {
            small.change(BASE + (10 + k) * SLOT, BASE + (11 + k) * SLOT);
        }
        assert!(feed.gate().moved(&small));
        assert!(!feed.map_current_over(&small, id, span), "history lost");
    }

    #[test]
    fn current_over_follows_every_plane_of_the_image_and_a_span_for_an_image_it_does_not() {
        let mut feed = Feed::new();
        let id = SparseId(3);
        let planes = [(BASE, BASE + 2 * SLOT), (BASE + 20 * SLOT, BASE + 22 * SLOT)];
        feed.register_planes(id, vk::Image::from_raw(5), &planes, Box::new(Slots { base: BASE, n: 2 }), all_resident(2), 0);
        let log = Log::new(8);
        log.change(BASE + 21 * SLOT, BASE + 21 * SLOT + 4);
        assert!(!feed.map_current_over(&log, id, planes[0]), "a change in the second plane meets the image");
        // An id the feed does not follow is asked by the span given.
        assert!(feed.map_current_over(&log, SparseId(9), (BASE + 8 * SLOT, BASE + 9 * SLOT)));
        assert!(!feed.map_current_over(&log, SparseId(9), (BASE + 20 * SLOT, BASE + 21 * SLOT + 8)));
    }

    /// N22-KC (K7): a dense image (route C) has no sparse id, and its record (`Dense::spans`) is current over its span by the same rule: no change after
    /// the feed's last poll meets the span. Must change nothing: a sparse image's question is the shared walk, so its answers stand beside it.
    #[test]
    fn n22kc_a_dense_record_is_current_over_its_span_unless_a_change_meets_it() {
        let mut feed = Feed::new();
        feed.register_dense(BASE, 0);
        let log = Log::new(8);
        let span = (BASE, BASE + 4 * SLOT);
        assert!(feed.dense_map_current_over(&log, span), "nothing moved: the gate answers");
        assert_eq!(log.since_calls.get(), 0, "and the log is not read");
        // A change of other memory: the gate moved, the image's record did not. Edges and an empty range meet no byte.
        log.change(BASE + 10 * SLOT, BASE + 11 * SLOT);
        log.change(BASE - SLOT, BASE);
        log.change(BASE + 4 * SLOT, BASE + 5 * SLOT);
        log.change(BASE + SLOT, BASE + SLOT);
        assert!(feed.gate().moved(&log));
        assert!(feed.dense_map_current_over(&log, span));
        // Asked again in the same stretch: one read of the log, shared with the sparse question.
        assert!(feed.dense_map_current_over(&log, span));
        assert_eq!(log.since_calls.get(), 1);
        // One byte inside the span: not current.
        log.change(BASE + 3 * SLOT + 8, BASE + 3 * SLOT + 9);
        assert!(!feed.dense_map_current_over(&log, span));
        // The ring that no longer reaches back is not a current record either.
        let mut other = Feed::new();
        other.register_dense(BASE, 0);
        let small = Log::new(1);
        for k in 0..3 {
            small.change(BASE + (10 + k) * SLOT, BASE + (11 + k) * SLOT);
        }
        assert!(other.gate().moved(&small));
        assert!(!other.dense_map_current_over(&small, span), "history lost");
        // A feed that follows no image says current: nothing is looked at (the gate's own rule).
        let empty = Feed::new();
        log.change(BASE, BASE + 1);
        assert!(empty.dense_map_current_over(&log, span));
        // Must change nothing: the sparse question over the same kind of log still answers as before.
        let (sparse, slog, _, _) = pool(7);
        assert!(sparse.map_current_over(&slog, SparseId(1), (BASE, BASE + 4 * SLOT)));
        slog.change(BASE + 3 * SLOT + 8, BASE + 3 * SLOT + 9);
        assert!(!sparse.map_current_over(&slog, SparseId(1), (BASE, BASE + 4 * SLOT)));
    }

    #[test]
    fn compare_snapshot_maps_only_block_the_current_source() {
        let (mut feed, log, mem, mut io) = pool(7);
        let range = (BASE, BASE + 4 * SLOT);
        let owner = Some((SparseId(1), vk::Image::from_raw(7)));
        let check = |feed: &Feed, since| feed.snapshot_map_ready(&log, range, owner, since);

        assert_eq!(check(&feed, Some(0)), Ok(()));
        assert_eq!(log.since_calls.get(), 0);
        log.change(range.1, range.1 + SLOT);
        assert!(feed.gate().moved(&log), "the old global gate refuses an adjacent map");
        assert_eq!(check(&feed, Some(0)), Ok(()));
        assert_eq!(check(&feed, None), Err("prt_remap"));
        assert_eq!(feed.snapshot_map_ready(&log, range, Some((SparseId(1), vk::Image::from_raw(8))), Some(0)), Err("prt_feed_owner"));

        log.change(range.1 - 1, range.1 + SLOT);
        assert_eq!(check(&feed, Some(0)), Err("prt_write_remapped"));
        assert_eq!(check(&feed, Some(2)), Err("prt_remap"));
        feed.poll(&log, &mem.answer(), &mut io);
        assert_eq!(check(&feed, Some(0)), Err("prt_write_remapped"));
        assert_eq!(check(&feed, Some(2)), Ok(()));

        for _ in 0..9 {
            log.change(range.1, range.1 + SLOT);
        }
        assert_eq!(check(&feed, Some(2)), Err("prt_map_history"));
        assert_eq!(check(&feed, Some(11)), Err("prt_remap"));
    }

    #[test]
    fn compare_snapshot_maps_read_the_exact_poll_history_past_the_short_window() {
        // The kernel keeps a short window for `changes_since` and a longer exact one for the poll.
        struct Short<'a>(&'a Log);
        impl MapLog for Short<'_> {
            fn generation(&self) -> u64 { self.0.generation() }
            fn changes_since(&self, _: u64) -> Option<(u64, Vec<MapEvent>)> { None }
            fn poll_changes_since(&self, g: u64) -> Option<(u64, Vec<MapEvent>)> { self.0.changes_since(g) }
        }
        let (feed, log, _, _) = pool(7);
        let range = (BASE, BASE + 4 * SLOT);
        let owner = Some((SparseId(1), vk::Image::from_raw(7)));
        let short = Short(&log);
        for _ in 0..3 {
            log.change(range.1, range.1 + SLOT);
        }
        assert_eq!(feed.snapshot_map_ready(&short, range, owner, Some(0)), Ok(()));
        log.change(range.1 - 1, range.1 + SLOT);
        assert_eq!(feed.snapshot_map_ready(&short, range, owner, Some(0)), Err("prt_write_remapped"));
        for _ in 0..8 {
            log.change(range.1, range.1 + SLOT);
        }
        assert_eq!(feed.snapshot_map_ready(&short, range, owner, Some(0)), Err("prt_map_history"));
    }

    #[test]
    fn compare_snapshot_witness_outlasts_unrelated_publications_and_fails_closed_on_gaps() {
        let (mut feed, log, mem, mut io) = pool(7);
        let range = (BASE, BASE + 4 * SLOT);
        let owner = Some((SparseId(1), vk::Image::from_raw(7)));
        let check = |feed: &Feed, since| feed.snapshot_map_ready(&log, range, owner, Some(since));
        let far = |feed: &mut Feed, io: &mut Rec, n: usize, poll: bool| {
            for _ in 0..n {
                log.change(BASE + 10 * SLOT, BASE + 11 * SLOT);
                if poll {
                    feed.poll(&log, &mem.answer(), io);
                }
            }
        };
        // Twenty unrelated publications, each polled, outlast the eight-entry ring.
        far(&mut feed, &mut io, 20, true);
        assert_eq!(check(&feed, 0), Ok(()));
        // A change of the source is refused while pending and after the ring forgot it.
        log.change(slot(3).0, slot(3).1);
        assert_eq!(check(&feed, 0), Err("prt_write_remapped"));
        feed.poll(&log, &mem.answer(), &mut io);
        far(&mut feed, &mut io, 20, true);
        assert_eq!(check(&feed, 0), Err("prt_write_remapped"));
        assert_eq!(check(&feed, 21), Ok(()));
        // A poll that lost the log restarts the witness.
        far(&mut feed, &mut io, 9, false);
        feed.poll(&log, &mem.answer(), &mut io);
        assert_eq!(feed.take_notes().overflow, 1);
        assert_eq!(check(&feed, 21), Err("prt_map_history"));
        assert_eq!(check(&feed, 50), Ok(()));
        // A registration again (a reused allocation) starts a witness of its own.
        let mut state = all_resident(4);
        state[2].1 = Residency::NonResident;
        feed.register(SparseId(1), vk::Image::from_raw(7), BASE, BASE + 4 * SLOT, Box::new(Slots { base: BASE, n: 4 }), state, 50);
        far(&mut feed, &mut io, 20, true);
        assert_eq!(check(&feed, 49), Err("prt_map_history"));
        assert_eq!(check(&feed, 50), Ok(()));
    }

    /// The game maps a slot and then unmaps it: a bind list, then an unbind list; a poll that holds both kinds puts the unbinds first.
    #[test]
    fn map_then_unmap_of_one_slot_gives_a_bind_then_an_unbind_list() {
        let (mut f, log, mem, mut io) = pool(7);
        // The game maps slot 2.
        mem.0.borrow_mut().clear();
        log.change(slot(2).0, slot(2).1);
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert_eq!(out.changes.len(), 1);
        let c = &out.changes[0];
        assert_eq!((c.id, c.image, c.mapped.clone(), c.unmapped.clone(), c.bind_value), (SparseId(1), vk::Image::from_raw(7), vec![unit(2)], vec![], 1));
        assert_eq!(io.lists[0].1 .0, vec![(unit(2), Some(PageRef { chunk: 0, offset: SLOT }))]);
        assert_eq!(io.placed, vec![(SparseId(1), unit(2))]);
        // The game unmaps it again.
        *mem.0.borrow_mut() = vec![slot(2)];
        log.change(slot(2).0, slot(2).1);
        let out = f.poll(&log, &mem.answer(), &mut io);
        let c = &out.changes[0];
        assert_eq!((c.mapped.clone(), c.unmapped.clone(), c.bind_value), (vec![], vec![unit(2)], 2));
        assert_eq!(io.lists[1].1 .0, vec![(unit(2), None)]);
        assert_eq!(io.placed.len(), 1, "an unbind takes no page");
        assert!(out.refused.is_empty());
        // Two changes in one gap: slots 0 and 3 unmapped, slot 2 mapped again: one list, the unbinds first.
        *mem.0.borrow_mut() = vec![slot(0), slot(3)];
        log.change(slot(0).0, slot(0).1);
        log.change(slot(2).0, slot(3).1);
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert_eq!(out.changes.len(), 1, "one image, one list for the two changes");
        assert_eq!((out.changes[0].mapped.clone(), out.changes[0].unmapped.clone()), (vec![unit(2)], vec![unit(0), unit(3)]));
        assert_eq!(io.lists[2].1 .0.iter().map(|b| (b.0, b.1.is_some())).collect::<Vec<_>>(), vec![(unit(0), false), (unit(3), false), (unit(2), true)]);
        // Must change nothing: a change that leaves every unit as it is binds nothing.
        log.change(slot(1).0, slot(1).1);
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert_eq!((out, io.lists.len()), (FeedOut::default(), 3));
    }

    /// Must change nothing: a change outside every sparse image (below, above and touching its edges) asks nothing, binds nothing and moves the generation on.
    #[test]
    fn a_change_outside_every_sparse_image_asks_and_binds_nothing() {
        let (mut f, log, mem, mut io) = pool(7);
        log.change(BASE - 0x2000, BASE); // ends where the image starts: half open, no meeting
        log.change(BASE + 4 * SLOT, BASE + 4 * SLOT + 0x1000); // starts where it ends
        log.change(0x1000, 0x2000);
        log.change(BASE + 0x100_0000, BASE + 0x100_1000);
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert_eq!((out, mem.1.get(), io.lists.len(), io.placed.len()), (FeedOut::default(), 0, 0, 0));
        assert_eq!(f.gate().seen.load(Ordering::Relaxed), 4);
        assert_eq!(f.take_notes(), FeedNotes::default());
        // and a change that touches it by one byte does ask
        log.change(BASE + 4 * SLOT - 1, BASE + 4 * SLOT + 1);
        f.poll(&log, &mem.answer(), &mut io);
        assert_eq!(mem.1.get(), 1);
    }

    /// Several images: only those a change meets are asked, aliased images (one base) both, and a range wider than everything meets all.
    #[test]
    fn only_the_images_a_change_meets_are_asked() {
        let mut f = Feed::new();
        let far = 0x20_0000_0000u64;
        f.register(SparseId(1), vk::Image::from_raw(1), BASE, BASE + 4 * SLOT, Box::new(Slots { base: BASE, n: 4 }), all_resident(4), 0);
        f.register(SparseId(2), vk::Image::from_raw(2), BASE, BASE + 2 * SLOT, Box::new(Slots { base: BASE, n: 2 }), all_resident(2), 0); // aliases the first
        f.register(SparseId(3), vk::Image::from_raw(3), far, far + 2 * SLOT, Box::new(Slots { base: far, n: 2 }), all_resident(2), 0);
        let (log, mem, mut io) = (Log::new(8), Mem::new(&[]), Rec::default());
        log.change(BASE + SLOT, BASE + SLOT + 1);
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert_eq!(mem.1.get(), 2, "the two images at BASE, not the far one");
        assert_eq!(out.changes.len(), 0, "nothing differs: still resident");
        log.change(0, u64::MAX);
        f.poll(&log, &mem.answer(), &mut io);
        assert_eq!(mem.1.get(), 5, "a range over everything meets all three");
    }

    /// The ring no longer reaches back: every sparse image is queried in full, the note is counted, and the diff is applied.
    #[test]
    fn a_log_overflow_asks_every_image_again_and_counts_the_note() {
        let (mut f, log, mem, mut io) = pool(7);
        let other = 0x30_0000_0000u64;
        f.register(SparseId(2), vk::Image::from_raw(9), other, other + 2 * SLOT, Box::new(Slots { base: other, n: 2 }), all_resident(2), 0);
        let log = Log { keep: 2, ..log };
        mem.0.borrow_mut().clear(); // slot 2 of the first image was mapped, in changes the ring lost
        for k in 0..5 {
            log.change(0x1000 * k, 0x1000 * k + 0x1000);
        }
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert_eq!(mem.1.get(), 2, "both images asked in full");
        assert_eq!(out.changes.len(), 1);
        assert_eq!((out.changes[0].id, out.changes[0].mapped.clone()), (SparseId(1), vec![unit(2)]));
        let n = f.take_notes();
        assert_eq!((n.overflow, n.requeries, n.binds), (1, 2, 1));
        assert_eq!(f.take_notes(), FeedNotes::default(), "taken once");
        // the generation moved on: the next poll is quiet
        f.poll(&log, &mem.answer(), &mut io);
        assert_eq!(mem.1.get(), 2);
        // Must change nothing: a ring that still reaches back is no overflow.
        log.change(slot(0).0, slot(0).1);
        f.poll(&log, &mem.answer(), &mut io);
        assert_eq!(f.take_notes().overflow, 0);
    }

    /// Must change nothing: the generation did not move, so one `generation()` call and nothing else; a gate with no image ignores a moved map.
    #[test]
    fn sparse_overflow_keeps_only_protected_resident_depth_backing() {
        use crate::mem::{BackingRun, DirectBacking};

        struct SnapshotLog(Log, RefCell<Vec<BackingRun>>);
        impl MapLog for SnapshotLog {
            fn generation(&self) -> u64 {
                self.0.generation()
            }

            fn changes_since(&self, generation: u64) -> Option<(u64, Vec<MapEvent>)> {
                self.0.changes_since(generation)
            }

            fn direct_runs(&self, generation: u64, _: &[(u64, u64)]) -> Option<Vec<BackingRun>> {
                (generation == self.generation()).then(|| self.1.borrow().clone())
            }
        }

        let runs = (0..4).map(|layer| {
            let (guest, _) = slot(layer);
            BackingRun {
                guest,
                writer_protected: true,
                backing: DirectBacking { physical: SLOT * layer, len: SLOT, lifetime: layer + 1, exposure: 1 },
            }
        }).collect();
        let log = SnapshotLog(Log::new(1), RefCell::new(runs));
        let mut feed = Feed::new();
        let id = SparseId(1);
        feed.register(id, vk::Image::from_raw(7), BASE, slot(3).1, Box::new(Slots { base: BASE, n: 4 }), all_resident(4), 0);
        feed.register_depth(&log, BASE, id, 0, None);
        let original = log.1.borrow()[0].backing;
        {
            let mut runs = log.1.borrow_mut();
            runs[1].backing.lifetime += 4;
            runs[2].writer_protected = false;
            runs.pop();
        }
        log.0.change(slot(1).0, slot(3).1);
        log.0.change(0x1000, 0x2000); // drops the first event
        let mem = Mem::new(&[slot(3)]);
        let mut io = Rec::default();
        let out = feed.poll(&log, &mem.answer(), &mut io);
        assert_eq!(feed.take_notes().overflow, 1);
        assert_eq!(out.changes.len(), 1);
        let change = &out.changes[0];
        assert_eq!(change.mapped, [unit(1), unit(2)]);
        assert_eq!(change.unmapped, [unit(3)]);
        assert!(change.depth.iter().all(|change| change.old == UnitBacking::default()));
        assert_eq!(feed.images[&(BASE, id)].depth.as_ref().unwrap()[&unit(0)].primary, Some(original));
        assert_eq!(io.lists[0].1.0, [(unit(3), None)]);
        assert!(feed.poll(&log, &mem.answer(), &mut io).changes.is_empty());
    }

    #[test]
    fn sparse_overflow_proof_requires_every_backing_fragment() {
        use crate::mem::{BackingRun, DirectBacking};
        let run = BackingRun {
            guest: BASE,
            backing: DirectBacking { physical: SLOT, len: SLOT, lifetime: 1, exposure: 2 },
            writer_protected: true,
        };
        let next = BackingRun {
            guest: BASE + SLOT,
            backing: DirectBacking { physical: 2 * SLOT, ..run.backing },
            ..run
        };
        let end = BASE + 2 * SLOT;
        assert_eq!(find_protected_backing(&[run, next], BASE, end), Some(DirectBacking { len: 2 * SLOT, ..run.backing }));
        assert_eq!(find_protected_backing(&[run, BackingRun { writer_protected: false, ..next }], BASE, end), None);
        assert_eq!(find_protected_backing(&[run], BASE, end), None);
    }

    #[test]
    fn an_unmoved_map_costs_one_load_and_no_lock() {
        let (mut f, log, mem, mut io) = pool(7);
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert_eq!((out, log.gen_calls.get(), log.since_calls.get(), mem.1.get(), io.lists.len()), (FeedOut::default(), 1, 0, 0, 0));
        let empty = Feed::new();
        log.change(0x1000, 0x2000);
        assert!(!empty.gate().moved(&log), "no sparse image: nothing to follow");
        assert!(f.gate().moved(&log));
        // the lane with nothing registered never asks for the changes
        let lane = SparseLane::new();
        let before = log.since_calls.get();
        assert!(lane.submission(&log, true, &[], &mem.answer()).is_none());
        assert!(lane.submission(&log, true, &[(1, 0, 0x1000)], &mem.answer()).is_none());
        assert_eq!(log.since_calls.get(), before);
        // a poll with no image only moves the generation on
        let mut e = Feed::new();
        assert_eq!(e.poll(&log, &mem.answer(), &mut io), FeedOut::default());
        assert_eq!((log.since_calls.get(), e.gate().seen.load(Ordering::Relaxed)), (before, 1));
    }

    /// A map edge that cuts a unit, and a pool that is full: the image keeps its recorded residency, the name is returned, nothing is bound; a later
    /// change that meets it asks again and succeeds.
    #[test]
    fn a_cut_unit_and_a_full_pool_leave_the_image_as_it_was_and_are_named() {
        let (mut f, log, mem, mut io) = pool(7);
        *mem.0.borrow_mut() = vec![(slot(2).0, slot(2).0 + 0x1000)]; // the span covers only the first page of slot 2
        log.change(slot(2).0, slot(2).1);
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert_eq!((out.changes.len(), out.refused.clone(), io.lists.len()), (0, vec![(SparseId(1), name::PRT_BIND_GRANULARITY)], 0));
        // slot 2 fully mapped now, but the pool is full
        mem.0.borrow_mut().clear();
        io.full = true;
        log.change(slot(2).0, slot(2).1);
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert_eq!((out.changes.len(), out.refused.clone(), io.lists.len()), (0, vec![(SparseId(1), name::PRT_PAGE_POOL_FULL)], 0));
        // the pool has room: the next change that meets the image binds it
        io.full = false;
        log.change(slot(2).0, slot(2).0 + 1);
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert_eq!((out.changes[0].mapped.clone(), out.refused.len()), (vec![unit(2)], 0));
        // unmaps go whether or not the pool is full; the binds that fail are named, one each, and the unmapped units stay unbound
        io.full = true;
        *mem.0.borrow_mut() = vec![slot(0), slot(1), slot(3)];
        log.change(BASE, BASE + 4 * SLOT);
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert_eq!(out.changes[0].unmapped, vec![unit(0), unit(1), unit(3)]);
        mem.0.borrow_mut().clear();
        log.change(BASE, BASE + 4 * SLOT);
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert_eq!((out.changes.len(), out.refused.len()), (0, 3));
        io.full = false;
        log.change(BASE, BASE + 4 * SLOT);
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert_eq!(out.changes[0].mapped, vec![unit(0), unit(1), unit(3)]);
    }

    /// An image of `n` layers whose tails share one `SINGLE_MIPTAIL` region: one part, `Tail(0)`, resident while any layer's slot (at `base + layer * SLOT`)
    /// holds a mapped byte; the layers' own states are `tail_layers`.
    struct SharedTail {
        base: u64,
        n: u32,
    }
    impl SharedTail {
        fn layers(&self, nonres: &[(u64, u64)]) -> Vec<Residency> {
            (0..self.n).map(|l| {
                let (s, e) = (self.base + l as u64 * SLOT, self.base + (l as u64 + 1) * SLOT);
                let covered: u64 = nonres.iter().map(|&(a, b)| b.min(e).saturating_sub(a.max(s))).sum();
                if covered == SLOT { Residency::NonResident } else { Residency::Resident }
            }).collect()
        }
    }
    impl UnitMap for SharedTail {
        fn units(&self, nonres: &[(u64, u64)]) -> Result<Vec<(Part, Residency)>, &'static str> {
            let held = if self.layers(nonres).contains(&Residency::Resident) { Residency::Resident } else { Residency::NonResident };
            Ok(vec![(Part::Tail(Tail { layer: 0 }), held)])
        }
        fn extent(&self, part: Part) -> Option<(u64, u64)> {
            matches!(part, Part::Tail(_)).then_some((self.base, self.base + self.n as u64 * SLOT))
        }
        fn tail_layers(&self, nonres: &[(u64, u64)]) -> Option<Vec<Residency>> {
            Some(self.layers(nonres))
        }
    }

    fn shared_tail(n: u32, followed: bool) -> (Feed, Log, Mem, Rec) {
        let mut f = Feed::new();
        let region = vec![(Part::Tail(Tail { layer: 0 }), Residency::Resident)];
        f.register(SparseId(1), vk::Image::from_raw(1), BASE, BASE + n as u64 * SLOT, Box::new(SharedTail { base: BASE, n }), region, 0);
        if followed {
            f.register_tail_layers(BASE, SparseId(1), vec![Residency::Resident; n as usize]);
        }
        (f, Log::new(8), Mem::new(&[]), Rec::default())
    }

    /// A shared tail region is bound whole: a layer's map change that leaves the region as it was is no bind, but the layer is reported (its texels are read
    /// again), and the region's own change is a bind and a report of every layer that moved.
    #[test]
    fn a_followed_shared_tail_reports_each_layer_that_moves_without_a_bind() {
        let (res, non) = (Residency::Resident, Residency::NonResident);
        let region = Part::Tail(Tail { layer: 0 });
        let (mut f, log, mem, mut io) = shared_tail(4, true);
        // Nothing moved: still every layer mapped.
        log.change(BASE, BASE + 4 * SLOT);
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert_eq!((out.changes.len(), out.refused.len(), io.lists.len()), (0, 0, 0));
        // Layers 2 and 3 unmapped: the region keeps memory for layers 0 and 1, so there is no bind, and the two layers are named.
        *mem.0.borrow_mut() = vec![(slot(2).0, slot(3).1)];
        log.change(slot(2).0, slot(3).1);
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert_eq!((out.changes.len(), out.refused.len(), io.lists.len()), (1, 0, 0));
        let c = &out.changes[0];
        assert_eq!((c.mapped.clone(), c.unmapped.clone(), c.tails.clone(), c.bind_value), (vec![], vec![], vec![(2, non), (3, non)], 0));
        // The same map seen again is no change.
        log.change(slot(2).0, slot(3).1);
        assert_eq!(f.poll(&log, &mem.answer(), &mut io).changes.len(), 0);
        // Layer 3 mapped again: only it moves.
        *mem.0.borrow_mut() = vec![slot(2)];
        log.change(slot(3).0, slot(3).1);
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert_eq!((out.changes[0].tails.clone(), io.lists.len()), (vec![(3, res)], 0));
        // Every layer unmapped: the region is unbound and every layer that held a mapped byte moves.
        *mem.0.borrow_mut() = vec![(BASE, BASE + 4 * SLOT)];
        log.change(BASE, BASE + 4 * SLOT);
        let out = f.poll(&log, &mem.answer(), &mut io);
        let c = &out.changes[0];
        assert_eq!((c.unmapped.clone(), c.tails.clone(), io.lists.len()), (vec![region], vec![(0, non), (1, non), (3, non)], 1));
        // One layer mapped again: the region is bound again, and the layer is named with it.
        *mem.0.borrow_mut() = vec![(BASE, BASE + SLOT), (slot(2).0, slot(3).1)];
        log.change(BASE, BASE + 4 * SLOT);
        let out = f.poll(&log, &mem.answer(), &mut io);
        let c = &out.changes[0];
        assert_eq!((c.mapped.clone(), c.tails.clone(), io.lists.len(), out.refused.len()), (vec![region], vec![(1, res)], 2, 0));
    }

    #[test]
    fn n23sp1c_sparse_tail_change_keeps_a_mark_without_a_bind() {
        let (mut feed, log, mem, mut binder) = shared_tail(4, true);
        let span = (BASE, BASE + 4 * SLOT);
        *mem.0.borrow_mut() = vec![slot(2)];
        log.change(slot(2).0, slot(2).1);
        let (out, publication) = feed.poll_with_publication(&log, &mem.answer(), &mut binder, &mut |_| {});
        let publication = publication.unwrap();
        assert_eq!(out.changes[0].tails, [(2, Residency::NonResident)]);
        assert!(binder.lists.is_empty());
        assert!(!feed.map_current_over(&log, SparseId(1), span));
        drop(publication);
        assert!(feed.map_current_over(&log, SparseId(1), span));
    }

    /// An image whose shared tail layers are not followed cannot hold layers in different states: the change is refused by name and nothing is bound.
    #[test]
    fn an_unfollowed_shared_tail_refuses_layers_that_differ() {
        let (mut f, log, mem, mut io) = shared_tail(4, false);
        *mem.0.borrow_mut() = vec![(slot(2).0, slot(3).1)];
        log.change(slot(2).0, slot(3).1);
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert_eq!((out.changes.len(), out.refused.clone(), io.lists.len()), (0, vec![(SparseId(1), name::PRT_SPARSE_SINGLE_MIPTAIL)], 0));
        // The layers that agree are no refusal: every layer unmapped is the region's own unbind.
        *mem.0.borrow_mut() = vec![(BASE, BASE + 4 * SLOT)];
        log.change(BASE, BASE + 4 * SLOT);
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert_eq!((out.changes[0].unmapped.clone(), out.changes[0].tails.clone(), out.refused.len(), io.lists.len()), (vec![Part::Tail(Tail { layer: 0 })], vec![], 0, 1));
    }

    /// Replay: the units a `mapchg` range meets are counted once and never bound; a range outside, an empty list and a second call count nothing; a
    /// newly registered image is counted for the same lines.
    #[test]
    fn a_replay_map_change_over_a_pool_counts_the_units_it_meets_and_binds_none() {
        let (mut f, _log, _mem, io) = pool(7);
        // slots 1 and 2 are met by the first line, slot 2 again by the second: two units
        let lines = [(8u64, slot(1).0 + 0x800, slot(2).0 + 0x10), (9, slot(2).0 + 0x20, slot(2).0 + 0x30)];
        assert_eq!(f.replay_changes(&lines), 2);
        assert_eq!(f.take_notes().replay_units, 2);
        assert_eq!(f.replay_changes(&lines), 0, "counted once for the same images and lines");
        assert_eq!(f.replay_changes(&[]), 0);
        // outside, and touching the edge only: nothing (and a different set of lines of the same length is not mistaken for the first)
        assert_eq!(f.replay_changes(&[(10, 0x1000, 0x2000), (11, slot(3).1, slot(3).1 + 0x100)]), 0);
        assert_eq!(f.take_notes(), FeedNotes::default());
        // the whole pool: its four units, the non-resident one too; residency is untouched and nothing is bound
        let before: Vec<_> = f.images.values().next().unwrap().state.iter().map(|(p, r)| (*p, *r)).collect();
        assert_eq!(f.replay_changes(&[(12, BASE, BASE + 4 * SLOT)]), 4);
        assert_eq!(f.take_notes().replay_units, 4);
        let after: Vec<_> = f.images.values().next().unwrap().state.iter().map(|(p, r)| (*p, *r)).collect();
        assert_eq!(before, after, "the frame-start residency is kept");
        assert!(io.lists.is_empty() && io.placed.is_empty());
        // another image registered later is counted for the same lines
        f.register(SparseId(5), vk::Image::from_raw(5), BASE + 8 * SLOT, BASE + 9 * SLOT, Box::new(Slots { base: BASE + 8 * SLOT, n: 1 }), all_resident(1), 0);
        assert_eq!(f.replay_changes(&[(12, BASE, BASE + 9 * SLOT)]), 5);
        // a part with no extent (a tail here, `Slots` makes units only) is met but not counted
        assert_eq!(Slots { base: BASE, n: 4 }.extent(Part::Tail(Tail { layer: 0 })), None);
    }

    /// Unregistering stops following: nothing is asked, the gate sees no image.
    #[test]
    fn an_unregistered_image_is_not_followed() {
        let (mut f, log, mem, mut io) = pool(7);
        f.unregister(SparseId(1));
        assert_eq!((f.image_count(), f.max_len), (0, 0));
        log.change(slot(2).0, slot(2).1);
        assert!(!f.gate().moved(&log));
        assert_eq!(f.poll(&log, &mem.answer(), &mut io), FeedOut::default());
        assert_eq!(mem.1.get(), 0);
    }

    /// A registration keeps the generation read BEFORE its query: a change between the two is applied by the next poll (a change the query had
    /// already seen gives no diff).
    #[test]
    fn a_registration_keeps_the_generation_read_before_its_query() {
        let log = Log::new(8);
        let mem = Mem::new(&[]);
        let mut f = Feed::new();
        let g0 = log.generation();
        // the creation's query saw slot 2 non-resident; the game mapped it after the generation was read
        let mut state = all_resident(4);
        state[2].1 = Residency::NonResident;
        f.register(SparseId(1), vk::Image::from_raw(1), BASE, BASE + 4 * SLOT, Box::new(Slots { base: BASE, n: 4 }), state, g0);
        log.change(slot(2).0, slot(2).1);
        let mut io = Rec::default();
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert_eq!(out.changes[0].mapped, vec![unit(2)]);
        // a second image registered with a generation older than the one seen pulls the generation back; the replayed change gives no diff
        let far = 0x40_0000_0000u64;
        f.register(SparseId(2), vk::Image::from_raw(2), far, far + SLOT, Box::new(Slots { base: far, n: 1 }), all_resident(1), 0);
        assert_eq!(f.gate().seen.load(Ordering::Relaxed), 0);
        let before = io.lists.len();
        f.poll(&log, &mem.answer(), &mut io);
        assert_eq!(io.lists.len(), before, "the first image is already as the game's map says");
    }

    /// The lane: live polls bind, a replay (no log following) never binds and counts, nothing moved is `None`.
    #[test]
    fn the_lane_binds_live_and_only_counts_in_replay() {
        let (f, log, mem, io) = pool(7);
        let lane = SparseLane::from_feed(f);
        lane.set_binder(Box::new(io));
        assert!(lane.submission(&log, true, &[], &mem.answer()).is_none(), "nothing moved");
        mem.0.borrow_mut().clear();
        log.change(slot(2).0, slot(2).1);
        let (out, notes) = lane.submission(&log, true, &[], &mem.answer()).unwrap();
        assert_eq!((out.changes.len(), notes.binds), (1, 1));
        // replay: the map log moved again but is not followed; the lines are counted once
        *mem.0.borrow_mut() = vec![slot(2)];
        log.change(slot(2).0, slot(2).1);
        let asked = mem.1.get();
        let lines = [(1u64, slot(0).0, slot(0).1 + 1)];
        let (out, notes) = lane.submission(&log, false, &lines, &mem.answer()).unwrap();
        assert_eq!((out, notes.replay_units, notes.binds, mem.1.get()), (FeedOut::default(), 2, 0, asked));
        assert_eq!(lane.submission(&log, false, &lines, &mem.answer()).unwrap().1, FeedNotes::default());
        assert!(lane.submission(&log, false, &[], &mem.answer()).is_none());
    }

    /// Live non-resident spans: the unmapped pages inside the apertures, cut to the range; nothing outside an aperture; no aperture asks no lock.
    #[test]
    fn live_non_resident_spans_are_the_unmapped_pages_inside_the_apertures() {
        // memory is mapped only at 0x2000..0x3000 and 0x8000..0x9000
        let gaps = |lo: u64, hi: u64| -> Vec<(u64, u64)> {
            let mut out = Vec::new();
            let mut at = lo;
            for &(s, e) in &[(0x2000u64, 0x3000u64), (0x8000, 0x9000)] {
                if e <= at || s >= hi {
                    continue;
                }
                if s > at {
                    out.push((at, s));
                }
                at = e.max(at);
            }
            if at < hi {
                out.push((at, hi));
            }
            out
        };
        let asked = Cell::new(0);
        let counted = |lo: u64, hi: u64| {
            asked.set(asked.get() + 1);
            gaps(lo, hi)
        };
        let r = |base, len| GuestRange { base, len };
        // no aperture: empty, nothing asked
        assert!(live_non_resident_spans(r(0, 0x10000), &[(0, 0); 3], &counted).is_empty());
        assert_eq!(asked.get(), 0);
        // one aperture 0x1000..0xA000: the unmapped runs inside it
        let ap = [(0x1000, 0x9000), (0, 0), (0, 0)];
        assert_eq!(live_non_resident_spans(r(0, 0x10000), &ap, &counted), vec![(0x1000, 0x2000), (0x3000, 0x8000), (0x9000, 0xA000)]);
        // cut to the range, from inside the aperture
        assert_eq!(live_non_resident_spans(r(0x1800, 0x2000), &ap, &counted), vec![(0x1800, 0x2000), (0x3000, 0x3800)]);
        assert_eq!(live_non_resident_spans(r(0x3800, 0x1000), &ap, &counted), vec![(0x3800, 0x4800)]);
        // a range outside the aperture: nothing, nothing asked
        let n = asked.get();
        assert!(live_non_resident_spans(r(0xB000, 0x1000), &ap, &counted).is_empty() && live_non_resident_spans(r(0, 0x1000), &ap, &counted).is_empty());
        assert_eq!(asked.get(), n);
        // two apertures that overlap and one that touches them: joined
        let ap2 = [(0x1000, 0x4000), (0x3000, 0x3000), (0x5000, 0x1000)];
        assert_eq!(live_non_resident_spans(r(0, 0x10000), &ap2, &counted), vec![(0x1000, 0x2000), (0x3000, 0x6000)]);
        // an empty range, and one at the top of the address space
        assert!(live_non_resident_spans(r(0x3000, 0), &ap, &counted).is_empty());
        assert!(live_non_resident_spans(r(u64::MAX - 8, 100), &ap, &counted).is_empty());
    }

    /// A binder that refuses the list (the pages were taken, the list was not queued): the image's recorded residency stays as it was, the refusal is
    /// named, and the next change that meets the image asks again and binds.
    #[test]
    fn a_refused_list_leaves_the_recorded_residency_and_names_the_refusal() {
        let (mut f, log, mem, mut io) = pool(7);
        mem.0.borrow_mut().clear();
        log.change(slot(2).0, slot(2).1);
        io.refuse = Some(name::PRT_SPARSE_UNSUPPORTED);
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert!(out.changes.is_empty());
        assert_eq!(out.refused, vec![(SparseId(1), name::PRT_SPARSE_UNSUPPORTED)]);
        assert!(io.lists.is_empty(), "nothing was queued");
        // The binder works again; any change that meets the image asks again, and the map the game made is bound now.
        io.refuse = None;
        log.change(slot(0).0, slot(0).1);
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert_eq!(out.changes.len(), 1);
        assert_eq!((out.changes[0].mapped.clone(), out.changes[0].unmapped.clone()), (vec![unit(2)], vec![]));
        assert!(out.refused.is_empty());
    }

    /// A dense image (route C) is followed by its base: the gate counts it, a poll hands its events out, an overflowed log hands out the whole address
    /// space, and a feed with no dense image hands out none. Must change nothing: a sparse image alone gets no events.
    #[test]
    fn a_dense_image_gets_the_events_of_the_log_and_an_overflow_gives_the_whole_space() {
        let mut f = Feed::new();
        let (log, mem, mut io) = (Log::new(2), Mem::new(&[]), Rec::default());
        let gate = f.gate();
        assert!(!gate.moved(&log));
        log.change(BASE, BASE + SLOT);
        assert!(!gate.moved(&log), "no image, nothing to look at");
        f.register_dense(BASE, 0);
        f.register_dense(BASE, 0);
        assert!(gate.moved(&log), "a dense image is looked at");
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert_eq!(out.events, vec![MapEvent { map_gen: 1, start: BASE, end: BASE + SLOT }]);
        assert!(out.changes.is_empty() && out.refused.is_empty() && io.lists.is_empty());
        // A log that no longer reaches back.
        for i in 0..4 {
            log.change(BASE + i, BASE + i + 1);
        }
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert_eq!(out.events, vec![MapEvent { map_gen: log.gen_now.get(), start: 0, end: u64::MAX }]);
        assert_eq!(f.take_notes().overflow, 1);
        // Two registrations, two removals.
        f.unregister_dense(BASE);
        log.change(BASE, BASE + 1);
        assert!(gate.moved(&log), "one dense registration is left");
        f.unregister_dense(BASE);
        assert!(!gate.moved(&log));
        // A sparse image alone: the events are not kept.
        let (mut f, log, mem, mut io) = pool(7);
        log.change(slot(2).0, slot(2).1);
        assert!(f.poll(&log, &mem.answer(), &mut io).events.is_empty());
    }
    /// A dense image followed by its ranges is handed only the events that meet them. An event outside every dense range: no events (no work).
    /// One inside, one that starts below and reaches in, one that spans the image: handed over. An overflowed log gives the whole space whatever the
    /// ranges. Must change nothing: an event that meets is handed over whole and in log order; a sparse image alone gets none.
    #[test]
    fn a_dense_image_is_handed_only_the_events_that_meet_its_ranges() {
        let mut f = Feed::new();
        let (log, mem, mut io) = (Log::new(8), Mem::new(&[]), Rec::default());
        let gate = f.gate();
        // The image's layers, and a second plane (a stencil plane) elsewhere.
        f.register_dense_planes(BASE, &[(BASE + SLOT, BASE + 3 * SLOT), (BASE + 8 * SLOT, BASE + 9 * SLOT)], 0);
        // Outside every range: below, between, above, and touching an end.
        for (s, e) in [(BASE, BASE + SLOT), (BASE + 3 * SLOT, BASE + 4 * SLOT), (BASE + 9 * SLOT, BASE + 10 * SLOT), (BASE + 5 * SLOT, BASE + 6 * SLOT)] {
            log.change(s, e);
        }
        assert!(gate.moved(&log), "the gate still moves: the generation is read");
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert!(out.events.is_empty() && out.changes.is_empty() && out.refused.is_empty() && io.lists.is_empty(), "no work for an unrelated map change");
        // Inside, reaching in from below, reaching out above, spanning the image, inside the second plane.
        let inside = [(BASE + 2 * SLOT, BASE + 2 * SLOT + 1), (BASE, BASE + SLOT + 1), (BASE + 3 * SLOT - 1, BASE + 4 * SLOT), (BASE, BASE + 10 * SLOT), (BASE + 8 * SLOT + 5, BASE + 8 * SLOT + 6)];
        let outside = (BASE + 4 * SLOT, BASE + 5 * SLOT);
        for (i, &(s, e)) in inside.iter().enumerate() {
            log.change(s, e);
            if i == 2 {
                log.change(outside.0, outside.1);
            }
        }
        let out = f.poll(&log, &mem.answer(), &mut io);
        let got: Vec<(u64, u64)> = out.events.iter().map(|e| (e.start, e.end)).collect();
        assert_eq!(got, inside.to_vec(), "every event that meets a range, in log order, and none of the others");
        // The image let go: nothing is followed, no events.
        f.unregister_dense_planes(BASE, &[(BASE + SLOT, BASE + 3 * SLOT), (BASE + 8 * SLOT, BASE + 9 * SLOT)]);
        log.change(BASE + SLOT, BASE + 2 * SLOT);
        assert!(!gate.moved(&log));
        // An overflowed log hands over the whole address space, whatever the ranges.
        f.register_dense_planes(BASE, &[(BASE + SLOT, BASE + 2 * SLOT)], log.gen_now.get());
        for i in 0..12 {
            log.change(BASE + 20 * SLOT + i, BASE + 20 * SLOT + i + 1);
        }
        let out = f.poll(&log, &mem.answer(), &mut io);
        assert_eq!(out.events, vec![MapEvent { map_gen: log.gen_now.get(), start: 0, end: u64::MAX }]);
        // A sparse image alone: no events kept.
        let (mut f, log, mem, mut io) = pool(7);
        log.change(slot(2).0, slot(2).1);
        assert!(f.poll(&log, &mem.answer(), &mut io).events.is_empty());
    }

    /// An image made again at the same base is registered before the old one is let go: the old one's removal takes its own ranges, the new one keeps
    /// its own. A removal that names ranges no registration has takes nothing (more events, never fewer).
    #[test]
    fn a_dense_image_made_again_keeps_its_own_ranges() {
        let mut f = Feed::new();
        let (log, mem, mut io) = (Log::new(8), Mem::new(&[]), Rec::default());
        let (old, new) = ([(BASE, BASE + SLOT)], [(BASE + 4 * SLOT, BASE + 5 * SLOT)]);
        f.register_dense_planes(BASE, &old, 0);
        f.register_dense_planes(BASE, &new, 0);
        f.unregister_dense_planes(BASE, &old);
        log.change(BASE, BASE + 1);
        assert!(f.poll(&log, &mem.answer(), &mut io).events.is_empty(), "the old image's memory is no longer followed");
        log.change(BASE + 4 * SLOT, BASE + 4 * SLOT + 1);
        assert_eq!(f.poll(&log, &mem.answer(), &mut io).events.len(), 1, "the new image's memory is");
        f.unregister_dense_planes(BASE, &[(BASE + 9 * SLOT, BASE + 10 * SLOT)]);
        log.change(BASE + 4 * SLOT, BASE + 4 * SLOT + 1);
        assert_eq!(f.poll(&log, &mem.answer(), &mut io).events.len(), 1, "a removal of ranges nobody registered takes nothing");
        f.unregister_dense_planes(BASE, &new);
        log.change(BASE, BASE + 1);
        assert!(!f.gate().moved(&log), "nothing is followed any more");
    }

    /// `meets_ranges` is the one test of an event against sorted, disjoint ranges: the same answer as testing every range one by one.
    #[test]
    fn an_event_meets_ranges_as_the_plain_test_says() {
        let ranges = [(10u64, 20u64), (30, 31), (40, 50)];
        for start in 0..60u64 {
            for end in start..61 {
                let event = MapEvent { map_gen: 1, start, end };
                let plain = ranges.iter().any(|r| start < r.1 && r.0 < end);
                assert_eq!(meets_ranges(&ranges, &event), plain, "event {start}..{end}");
            }
        }
        assert!(!meets_ranges(&[], &MapEvent { map_gen: 1, start: 0, end: u64::MAX }));
    }
}
