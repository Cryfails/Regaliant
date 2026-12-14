//! What the image store does with the game's map changes (DRAFT-B, piece prtb7join): the change feed's polls (`feed`, at the start of a game submission)
//! leave their work in [`PendingMaps`]; the store takes it at its next texture fetch, which has the recorder the copies are recorded into.
//!
//! - A dense image (route C): `dense_apply` zeroes the layers the change left wholly unmapped and reads again the layers it mapped or cut.
//! - A sparse image (route B): the binds were queued by the feed. The units that became resident have no texels yet (`ImageChange::mapped`): the levels they
//!   hold are read again from the arena and copied into the image, so the texels are there at their next read. The units that became non-resident need
//!   nothing (the device gives their value, `residencyNonResidentStrict`; the data stays in memory the pool takes back). The image's residency record, its
//!   upload mask and the layers it marks as holding the device's value (`Entry::device_value`) follow the change.
//!
//! A multisampled sparse image (piece prtb8msaa) is written by the engine's kernel, never by a buffer-image copy (Vulkan, `vkCmdCopyBufferToImage`: "dstImage must
//! have a sample count equal to VK_SAMPLE_COUNT_1_BIT"): the layers its newly resident units lie in are detiled into fragment planes (`upload_layers_masked`) and
//! written by one `msaa_image_store` dispatch a layer (`msaa_store_layers`); a write to a unit that is still non-resident is discarded by the device. A depth
//! image or a device without multisampled storage images has no kernel: the layers keep what they held and the refusal's name is the image's hole.
//!
//! Per-frame cost: one relaxed atomic load per texture fetch while the engine follows any image (`PendingMaps::waiting`); nothing else unless the game
//! mapped or unmapped inside a followed image: then one `non_resident_spans` query per layer set and one host staging buffer and one copy call per changed
//! image. A combined image stages each remapped stencil level from its own guest layout and mask, in the same buffer and copy call. Per draw and dispatch:
//! nothing more.

use crate::gpu::native_frame::issue::allwhy::what_if::wifimg::{Visits, fence::{self as wf, CheckResult, Predicate}};
use super::make;
use super::dense::{check_copy_depth_range, check_map_copy_queue, copy_aspect, copy_of, take_map_copy_queue};
use rdna::seal::{Evaluation, EvaluationPolicy, Off, RowKey};
use super::feed::ImageChange;
use super::host::{MapWork, PendingMaps, StencilGuest};
use super::units::{self, LevelMask};
use super::{FormatSparse, Part, Residency};
use crate::gpu::native_frame::images::*;
use std::collections::{BTreeMap, BTreeSet, HashMap};

#[cfg(test)]
fn observe_remap_layout(
    v: &mut Visits, base: u64, (levels, layers): (u32, u32), result: Result<(), &'static str>,
    which: Option<DsPlane>, held_plane: impl FnOnce(DsPlane) -> Result<depth_layout::PlaneLayout, &'static str>,
) {
    v.native_check(wf::REMAP_LAYOUT, 0, Predicate::Result(CheckResult::RemapLayout, result), Some(base), result.err());
    let domain = match which {
        None => Some(wf::Domain::RemapColour),
        Some(_) if result.is_ok() => Some(wf::Domain::RemapLayout { matching_layout_possible: true }),
        Some(which) => match held_plane(which) {
            Err(_) => Some(wf::Domain::RemapLayout { matching_layout_possible: false }),
            Ok(plane) => plane.remap_reference_layout().ok().filter(|candidate| {
                plane.check_map_layout(which, base, candidate, levels, layers).is_ok()
            }).map(|_| wf::Domain::RemapLayout { matching_layout_possible: true }),
        },
    };
    if let Some(domain) = domain {
        v.native_check(wf::REMAP_LAYOUT, 0, Predicate::Domain(domain), Some(base), None);
    } else {
        wf::residual(v, wf::REMAP_LAYOUT, "matching_native_layout_candidate_unavailable", Some(base));
    }
}

pub(super) const REMAP_QUEUE_ROW: RowKey<'static> = RowKey {
    family: "wifimg", owner: "images/sparse/remap.rs::sparse_remap", check: "image.sparse.remap_copies", part: "0",
    prerequisite: "resolved layouts and aspects of mapped regions",
};

const MAP_WORK_ROW: RowKey<'static> = RowKey {
    owner: "images/sparse/remap.rs::apply_map_work", check: "image.sparse.map_work",
    prerequisite: "attached feed and pending work", ..REMAP_QUEUE_ROW
};
const REMAP_INCARNATION_ROW: RowKey<'static> = RowKey {
    check: "image.sparse.map_apply", part: "2",
    prerequisite: "change matches active sparse image and current incarnation", ..REMAP_QUEUE_ROW
};

const REMAP_LAYOUT_ROW: RowKey<'static> = RowKey {
    check: "image.sparse.remap_layout", prerequisite: "active image and remapped sparse units", ..REMAP_QUEUE_ROW
};

#[inline(always)]
fn remap_stencil_layout(e: &Entry, rec: &make::SparseRecord, ch: &ImageChange) -> Result<(), &'static str> {
    e.checked_plane(DsPlane::Stencil, ch.image, (0, rec.levels), (0, rec.layers))?;
    let stencil = rec.stencil.as_deref().ok_or(DsPlane::Stencil.layout_error())?;
    if ch.mapped.iter().any(|&p| stencil_part(p, stencil.split.is_some()).is_some()) {
        e.check_map_plane(ch.image, stencil.base, &stencil.layout, vk::ImageAspectFlags::STENCIL, rec.levels, rec.layers)?;
    }
    Ok(())
}

#[inline(always)]
fn remap_primary_layout(
    e: &Entry, rec: &make::SparseRecord, ch: &ImageChange, base: u64, layout: &NativeLayout,
    aspect: vk::ImageAspectFlags, stencil_only: bool,
) -> Result<(), &'static str> {
    if stencil_only {
        // The remap doesn't read depth storage but must use the registered geometry.
        e.checked_plane(DsPlane::Depth, ch.image, (0, rec.levels), (0, rec.layers))
            .and_then(|p| p.check_map_layout(DsPlane::Depth, base, layout, rec.levels, rec.layers))
    } else {
        e.check_map_plane(ch.image, base, layout, aspect, rec.levels, rec.layers)
    }
}

#[inline(always)]
fn decide_remap_layout<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, primary: Result<(), &'static str>, combined: bool,
    e: &Entry, rec: &make::SparseRecord, ch: &ImageChange,
) -> Result<(), &'static str> {
    if let Err(why) = primary {
        return rdna::decide!(P, evaluation, "image.map.remap_layout.primary", Err(why));
    }
    if combined && let Err(why) = remap_stencil_layout(e, rec, ch) {
        return rdna::decide!(P, evaluation, "image.map.remap_layout.stencil", Err(why));
    }
    rdna::decide!(P, evaluation, "image.map.remap_layout.checked", Ok(()))
}

#[inline(always)]
fn take_remap_layout<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, primary: Result<(), &'static str>, combined: bool,
    e: &Entry, rec: &make::SparseRecord, ch: &ImageChange,
) -> Result<(), &'static str> {
    let result = decide_remap_layout(evaluation, primary, combined, e, rec, ch);
    rdna::consume_decision!(P, evaluation, "image.map.remap_layout.consume", result)
}

const DENSE_PHASE_ROW: RowKey<'static> = RowKey {
    owner: "images/sparse/remap.rs::apply_map_work", part: "0", prerequisite: "pending dense events",
    check: "image.sparse.map_apply", ..MAP_WORK_ROW
};
const SPARSE_PHASE_ROW: RowKey<'static> = RowKey {
    part: "1", prerequisite: "dense work completes before sparse work", ..DENSE_PHASE_ROW
};
const DEPTH_PHASE_ROW: RowKey<'static> = RowKey {
    owner: "images/sparse/remap.rs::sparse_remap", part: "3", prerequisite: "tracked depth aspect", ..DENSE_PHASE_ROW
};

enum MapPhase<'a> {
    Dense(&'a [super::MapEvent]),
    Sparse(&'a [ImageChange]),
    Depth(u64, &'a ImageChange),
}

/// The most images one apply's summary names as not current (the rest are counted).
pub const NOT_CURRENT_NAMED: usize = 8;

/// What one apply of the game's owed map work did, for the live engine's line (`NativeImages::map_work` leaves it, `take_map_applied` takes it).
/// `dense_met` is the dense images a change met (`dense::Applied::images`), whether or not their copies finished.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MapApplied {
    /// The events and the sparse images' changes the apply took (0 and 0: no work was owed).
    pub events: u32,
    pub changes: u32,
    pub dense_met: u32,
    pub zeroed: u32,
    pub refilled: u32,
    /// The images whose phase did not finish, each refused by its own name and retired: their next bind takes them again. The first
    /// `NOT_CURRENT_NAMED` are named, `not_current_total` counts all.
    pub not_current: Vec<u64>,
    pub not_current_total: u32,
    /// The error that stopped a phase: the first one of the dense phase, else of the sparse phase.
    pub failed: Option<&'static str>,
}

impl MapApplied {
    /// The text the live line adds: what was met, what failed, and the images left not current.
    pub fn text(&self) -> String {
        let mut text = format!("dense_met={} zeroed={} refilled={} ok={}", self.dense_met, self.zeroed, self.refilled, self.failed.is_none());
        if let Some(why) = self.failed {
            text.push_str(&format!(" failed={why}"));
        }
        if self.not_current_total != 0 {
            let named = self.not_current.iter().map(|b| format!("{b:#x}")).collect::<Vec<_>>().join(",");
            text.push_str(&format!(" not_current={} [{named}]", self.not_current_total));
        }
        text
    }
}

thread_local! {
    // The summary of the last apply on this thread. `map_work` begins it at each apply, so a reader never finds an older apply's.
    static LAST_APPLIED: std::cell::RefCell<MapApplied> = std::cell::RefCell::new(MapApplied::default());
}

fn begin_map_applied() {
    LAST_APPLIED.with_borrow_mut(|summary| *summary = MapApplied::default());
}

fn note_map_work(events: usize, changes: usize) {
    LAST_APPLIED.with_borrow_mut(|summary| {
        summary.events = u32::try_from(events).unwrap_or(u32::MAX);
        summary.changes = u32::try_from(changes).unwrap_or(u32::MAX);
    });
}

/// What the dense phase did (`dense_apply`, also when one of its jobs failed). A call adds to the summary.
pub(super) fn note_dense_applied(done: super::dense::Applied) {
    LAST_APPLIED.with_borrow_mut(|summary| {
        summary.dense_met = summary.dense_met.saturating_add(done.images);
        summary.zeroed = summary.zeroed.saturating_add(done.zeroed);
        summary.refilled = summary.refilled.saturating_add(done.refilled);
    });
}

/// An image whose phase did not finish was refused and retired (`refuse_unfinished`).
pub(super) fn note_not_current(base: u64) {
    LAST_APPLIED.with_borrow_mut(|summary| {
        summary.not_current_total = summary.not_current_total.saturating_add(1);
        if summary.not_current.len() < NOT_CURRENT_NAMED && !summary.not_current.contains(&base) {
            summary.not_current.push(base);
        }
    });
}

fn note_map_failed(why: Option<&'static str>) {
    LAST_APPLIED.with_borrow_mut(|summary| summary.failed = why);
}

/// A copy of the summary of the last apply on this thread, left for `take_map_applied`.
pub fn peek_map_applied() -> MapApplied {
    LAST_APPLIED.with_borrow(|summary| summary.clone())
}

/// Takes the summary of the last apply on this thread (`MapApplied::default()` when none was made since the last take).
pub fn take_map_applied() -> MapApplied {
    LAST_APPLIED.with_borrow_mut(std::mem::take)
}

#[inline(always)]
fn decide_pending_map_work<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, pending: Option<&PendingMaps>,
) -> Option<MapWork> {
    let Some(pending) = pending else {
        return rdna::decide!(P, evaluation, "image.map.pending.detached", None);
    };
    if !pending.waiting() {
        return rdna::decide!(P, evaluation, "image.map.pending.idle", None);
    }
    rdna::decide!(P, evaluation, "image.map.pending.taken", Some(pending.take()))
}

#[inline(always)]
fn take_pending_map_work<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, pending: Option<&PendingMaps>,
) -> Option<MapWork> {
    let work = decide_pending_map_work(evaluation, pending);
    rdna::consume_decision!(P, evaluation, "image.map.pending.consume", work)
}

#[inline]
fn decide_sparse_incarnation<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, change: &ImageChange,
    find: impl FnOnce() -> Option<(u64, &'a Entry)>, live_records: &'a make::State,
) -> Option<(u64, &'a Entry, &'a make::SparseRecord)> {
    let Some((base, entry)) = find() else {
        return rdna::decide!(P, evaluation, "image.map.incarnation.retired", None);
    };
    let Some(record) = live_records.records.get(&change.id) else {
        return rdna::decide!(P, evaluation, "image.map.incarnation.record_missing", None);
    };
    if entry.aspect == vk::ImageAspectFlags::COLOR && entry.image != change.image {
        return rdna::decide!(P, evaluation, "image.map.incarnation.stale_color", None);
    }
    rdna::decide!(P, evaluation, "image.map.incarnation.current", Some((base, entry, record)))
}

#[inline]
fn take_sparse_incarnation<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, change: &ImageChange, find: impl FnOnce() -> Option<(u64, &'a Entry)>,
    sparse: &'a make::State,
) -> Option<(u64, &'a Entry, &'a make::SparseRecord)> {
    let matched = decide_sparse_incarnation(evaluation, change, find, sparse);
    rdna::consume_decision!(P, evaluation, "image.map.incarnation.consume", matched)
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// D calls this before replacing the sparse image or releasing its binds.
    /// The refusal belongs to this exact image and queued no state change.
    pub(in crate::gpu::native_frame::images) fn late_dense_migration(
        &self, base: u64, change: &ImageChange, map: &super::dense::MigrationMap<'_>,
    ) -> Result<Vec<super::dense::MigrationUnit>, &'static str> {
        let why = change.refusal.unwrap_or(name::PRT_BIND_GRANULARITY);
        if change.refusal != Some(name::PRT_BIND_GRANULARITY) || change.bind_value != 0
            || !change.mapped.is_empty() || !change.unmapped.is_empty() || !change.tails.is_empty()
            || change.generation != map.generation
        {
            return Err(why);
        }
        let entry = self.active.surfaces.get(&base)
            .filter(|entry| entry.sparse == Some(change.id) && entry.image == change.image)
            .ok_or(why)?;
        let record = self.sparse.record(change.id)
            .filter(|record| record.image == entry.image && record.layers == entry.layers && record.levels == entry.levels)
            .ok_or(why)?;
        let planes = super::host::ImagePlanes {
            primary: super::host::ImageUnits {
                layout: entry.layout.as_ref().map_err(|err| err.name())?.clone(),
                base,
                levels: entry.levels,
                layers: entry.layers,
                fs: record.fs,
            },
            stencil: record.stencil.as_deref().cloned(),
            meta: record.extra.meta,
        };
        map.plan(why, record, &planes)
    }

    #[inline(always)]
    fn apply_map_phase(
        &mut self, io: &mut Io<'_>, row: RowKey<'static>, phase: MapPhase<'_>,
    ) -> Result<(), &'static str> {
        if D::WHAT_IF {
            let mut input = None;
            self.contents.ledger.diagnostics.what_if(|v| {
                input = v.image_input(row, row.prerequisite);
            });
            if let Some(mut input) = input {
                input.class = "map_phase";
                let mut batch = rdna::seal::WitnessBatch::default();
                let applied = self.take_map_phase(
                    &mut Evaluation::<rdna::seal::On>::begin(&mut batch, || input), io, phase,
                );
                self.contents.ledger.diagnostics.what_if(|v| v.push_image_batch(batch));
                return applied;
            }
        }
        self.take_map_phase(&mut Evaluation::<Off>::off(), io, phase)
    }

    #[inline(always)]
    fn decide_map_phase<P: EvaluationPolicy>(
        &mut self, evaluation: &mut Evaluation<'_, P>, io: &mut Io<'_>, phase: MapPhase<'_>,
    ) -> Result<(), &'static str> {
        let applied = match phase {
            MapPhase::Dense(events) => self.dense_apply(io, events).map(|_| ()),
            MapPhase::Sparse(changes) => self.sparse_remap(io, changes),
            MapPhase::Depth(base, change) => self.remap_depth(io, base, change),
        };
        match applied {
            Ok(()) => rdna::decide!(P, evaluation, "image.map.phase.applied", Ok(())),
            Err(why) => rdna::decide!(P, evaluation, "image.map.phase.refused", Err(why)),
        }
    }

    #[inline(always)]
    fn take_map_phase<P: EvaluationPolicy>(
        &mut self, evaluation: &mut Evaluation<'_, P>, io: &mut Io<'_>, phase: MapPhase<'_>,
    ) -> Result<(), &'static str> {
        let applied = self.decide_map_phase(evaluation, io, phase);
        rdna::consume_decision!(P, evaluation, "image.map.phase.consume", applied)
    }

    /// Takes the work the change feed left and applies it (`dense_apply`, `sparse_remap`). Nothing waits: one relaxed atomic load. Called with the
    /// recorder of the fetch that follows the game's map change.
    ///
    /// The whole call is one map-work scope (`Recorder::side_scope_begin`): a depth or stencil copy that the recorder's queue family cannot record
    /// goes to a graphics side batch the recorder opens (`submit::side`), ordered between the queue's batches; the side batch closes with the scope.
    pub(in crate::gpu::native_frame::images) fn apply_map_work(&mut self, io: &mut Io<'_>) -> Result<(), &'static str> {
        io.rec.side_scope_begin();
        let applied = self.apply_map_work_scoped(io);
        let closed = io.rec.side_scope_end();
        applied.and(closed)
    }

    fn apply_map_work_scoped(&mut self, io: &mut Io<'_>) -> Result<(), &'static str> {
        use crate::gpu::native_frame::issue::allwhy::what_if::wifimg as w;
        begin_map_applied();
        let pending = self.sparse.pending.clone();
        let work = w::with_image_evaluation(&self.contents.ledger.diagnostics, MAP_WORK_ROW,
            MAP_WORK_ROW.prerequisite, |evaluation| take_pending_map_work(evaluation, pending.as_deref()),
            || take_pending_map_work(&mut Evaluation::<Off>::off(), pending.as_deref()));
        let Some(work) = work else { return Ok(()) };
        note_map_work(work.events.len(), work.changes.len());
        self.invalidate_remapped_lends(&work.events, &work.changes);
        // Each phase runs on its own part of the work. An error in one leaves the other applied (the dense phase's events and the sparse phase's changes
        // name different images), and each phase marks the images it did not finish as not current in their own records (`refuse_unfinished`: refused by
        // name and retired, so the next bind takes them again), never a store-wide flag. The first error is the apply's.
        let dense = self.apply_map_phase(io, DENSE_PHASE_ROW, MapPhase::Dense(&work.events));
        let sparse = self.apply_map_phase(io, SPARSE_PHASE_ROW, MapPhase::Sparse(&work.changes));
        let result = dense.and(sparse);
        note_map_failed(result.err());
        result
    }

    /// The units of `changes` that became resident are read again from the arena and copied into their image; every change updates the image's record.
    ///
    /// An error that stops the call (the staging buffer or the recorder) leaves the change it stopped at and every later one unapplied: the image of each
    /// is refused by its own name and retired (`refuse_unfinished`), so its next bind takes it again from the arena. A change that fails on its own is
    /// refused the same way inside the loop and the call goes on.
    pub(in crate::gpu::native_frame::images) fn sparse_remap(&mut self, io: &mut Io<'_>, changes: &[ImageChange]) -> Result<(), &'static str> {
        let mut reached = 0;
        let result = self.sparse_remap_from(io, changes, &mut reached);
        if let Err(why) = result {
            let mut seen = BTreeSet::new();
            for ch in &changes[reached.min(changes.len())..] {
                let image = self.active.surfaces.iter().find(|(_, e)| e.sparse == Some(ch.id)).map(|(base, _)| *base);
                if let Some(base) = image.filter(|base| seen.insert(*base)) {
                    self.refuse_unfinished(io, base, why, || (ch.generation, ch.generation));
                }
            }
        }
        result
    }

    /// `sparse_remap`'s loop; `reached` is the index of the change it is at (the one it stopped at, on an error).
    fn sparse_remap_from(&mut self, io: &mut Io<'_>, changes: &[ImageChange], reached: &mut usize) -> Result<(), &'static str> {
        use crate::gpu::native_frame::issue::allwhy::what_if::wifimg as w;
        self.depth_bindings.depth_moves.finish(changes);
        for (index, ch) in changes.iter().enumerate() {
            *reached = index;
            let generations = || (ch.generation, ch.generation);
            let find = || self.active.surfaces.iter().find(|(_, e)| e.sparse == Some(ch.id)).map(|(base, e)| (*base, e));
            let matched = w::with_image_evaluation(&self.contents.ledger.diagnostics, REMAP_INCARNATION_ROW,
                REMAP_INCARNATION_ROW.prerequisite, |evaluation| take_sparse_incarnation(evaluation, ch, find, &self.sparse),
                || take_sparse_incarnation(&mut Evaluation::<Off>::off(), ch, find, &self.sparse));
            let Some((base, e, rec)) = matched else { continue };
            let color = e.aspect == vk::ImageAspectFlags::COLOR;
            let mut mapped = mapped_layers(&rec.fs, rec.levels, rec.layers, ch.mapped.iter().copied());
            // A layer of the shared tail whose own state moved has its tail levels read again from the arena, as a mapped unit's: the region stayed bound,
            // so the texels the layer left in it (or the zero it now reads) are not the game's until they are copied.
            add_tail_layers(&mut mapped, &rec.fs, rec.levels, rec.layers, &ch.tails);
            // Rebinding backing does not transfer texels into newly resident
            // units. Revoke the affected cells before a fallible upload.
            if color {
                let mut cells = part_cells(&rec.fs, rec.levels, rec.layers, ch.mapped.iter().copied());
                let first = units::tail_first(&rec.fs, rec.levels);
                for &(layer, _) in &ch.tails {
                    cells.extend((first..rec.levels).map(|level| (layer, level)));
                }
                for (layer, level) in cells {
                    self.contents.ledger.unprove_cell(&(base, level, layer));
                }
            }
            let aspect = copy_aspect(e.format, e.aspect);
            if DsPlane::of_aspect(aspect).is_some() && ch.depth_tracked {
                let restored = self.apply_map_phase(io, DEPTH_PHASE_ROW, MapPhase::Depth(base, ch));
                if let Err(why) = restored {
                    self.refuse_map_copy(io, base, why, generations);
                }
                continue;
            }
            let layout = match &e.layout {
                Ok(l) => l.clone(),
                Err(why) => {
                    self.contents.ledger.diagnostics.what_if(|v| {
                        // sparse_try requires Ok(Plan::layout), and creation
                        // copies that layout into the entry assigned the ID.
                        // Rebuilds assign a new ID and carry moves the whole
                        // entry. No remap input can repair this invariant.
                        v.native_check(wf::REMAP_LAYOUT, 0, Predicate::Missing("registered_sparse_entry_missing_creation_layout"), Some(base), Some(why.name()));
                        wf::residual(v, wf::REMAP_COPIES, "actual_regions_of_missing_native_layout", Some(base));
                    });
                    if DsPlane::of_aspect(aspect).is_some() {
                        self.refuse_map_copy(io, base, why.name(), generations);
                    }
                    continue;
                }
            };
            let combined = aspect == vk::ImageAspectFlags::DEPTH && e.aspect.contains(vk::ImageAspectFlags::STENCIL);
            let stencil_check = || remap_stencil_layout(e, rec, ch);
            let mut changed = ch.mapped.iter().chain(&ch.unmapped).peekable();
            let stencil_only = combined && rec.extra.stencil.is_some() && changed.peek().is_some()
                && changed.all(|p| matches!(p, Part::Stencil(_) | Part::StencilTail(_)));
            let primary_check = remap_primary_layout(e, rec, ch, base, &layout, aspect, stencil_only);
            let independent_stencil = (D::ENABLED && combined && primary_check.is_err()).then(&stencil_check);
            let layout_check = w::with_image_evaluation(&self.contents.ledger.diagnostics, REMAP_LAYOUT_ROW,
                REMAP_LAYOUT_ROW.prerequisite,
                |evaluation| take_remap_layout(evaluation, primary_check, combined, e, rec, ch),
                || take_remap_layout(&mut Evaluation::<Off>::off(), primary_check, combined, e, rec, ch));
            if let Err(why) = layout_check {
                if let Some(Err(stencil)) = independent_stencil {
                    self.observe_map_failure(base, Some(vk::ImageAspectFlags::STENCIL), stencil, generations);
                }
                self.refuse_map_copy(io, base, why, generations);
                continue;
            }
            let rec = self.sparse.records.get_mut(&ch.id).expect("live sparse record");
            // The record follows the change: the unmapped first, then the mapped, as the feed listed them.
            let at: HashMap<Part, usize> = rec.units.iter().enumerate().map(|(i, u)| (u.0, i)).collect();
            for (parts, r) in [(&ch.unmapped, Residency::NonResident), (&ch.mapped, Residency::Resident)] {
                for p in parts {
                    if let Some(&i) = at.get(p) {
                        rec.units[i].1 = r;
                    }
                }
            }
            rec.mask = LevelMask::of_planes(&rec.units, rec.layers, rec.levels, &rec.fs, &rec.extra);
            let (layers, levels, fs, view, mask) = (rec.layers, rec.levels, rec.fs, rec.view, &rec.mask);
            // The layers that hold the device's value for a non-resident region follow the arena (a read of one is counted `prt_nonresident_device_value`).
            let all: BTreeSet<u32> = (0..layers).collect();
            let dv = device_value_layers(0, base, layers, &layout, view.as_ref(), &all, io.arena);
            if color {
                let (cleared, revoked) = unbound_cells(&fs, levels, layers, ch.unmapped.iter().copied(), mask);
                for (layer, level) in revoked {
                    self.contents.ledger.unprove_cell(&(base, level, layer));
                }
                for (layer, level) in cleared {
                    self.contents.ledger.initialize_cell((base, level, layer));
                }
            }
            let per_layer = mapped;
            let mut upload = RemapUpload::default();
            // A multisampled image whose bytes the kernels cannot write: nothing is read for it.
            let refused = if layout.msaa.is_some() { msaaimg::store_refusal(&self.active.surfaces[&base]) } else { None };
            if let Some(why) = refused {
                if !per_layer.is_empty() {
                    upload.primary_names.insert(why.to_string());
                }
            } else {
                stage_layers(&per_layer, base, &layout, io.arena, mask, &mut upload.bytes, &mut upload.primary, &mut upload.primary_names);
            }
            let primary_bytes = upload.bytes.len();
            let stencil_base = rec.stencil.as_deref().map(|s| {
                upload.stage_stencil(s, &ch.mapped, &per_layer, layers, io.arena, mask);
                s.base
            });
            let format = self.active.surfaces[&base].format;
            if let Err(why) = check_copy_depth_range(format, aspect, &upload.bytes[..primary_bytes], &|| self.transfer_caps()) {
                self.refuse_map_copy(io, base, why, generations);
                continue;
            }
            let Some(e) = self.active.surfaces.get_mut(&base) else { continue };
            e.device_value = dv;
            // Name each unread plane at its own guest base.
            let area = Some(Area { surface: base, x: 0, y: 0, w: e.width, h: e.height });
            for (names, addr) in [(&mut upload.primary_names, base), (&mut upload.stencil_names, stencil_base.unwrap_or(base))] {
                for name in std::mem::take(names) {
                    io.holes.hole(Hole { name, addr, at: None, area, detail: None, span: None });
                }
            }
            if upload.primary.is_empty() && upload.stencil.is_empty() {
                continue;
            }
            if layout.msaa.is_some() {
                let addr = self.msaa_stage(&upload.bytes)?;
                self.msaa_store_layers(io, base, &msaaimg::fills_of(&upload.primary, addr))?;
                if let Some(why) = io.rec.failed() {
                    return Err(why);
                }
                if color {
                    self.record_remapped_color_cells(base, &upload.primary, io.rec.recording());
                }
                continue;
            }
            let graphics = io.rec.graphics_for(aspect);
            let copies = w::with_image_evaluation(&self.contents.ledger.diagnostics, REMAP_QUEUE_ROW,
                REMAP_QUEUE_ROW.prerequisite, |evaluation| upload.copies_with(evaluation, aspect, graphics),
                || upload.copies(aspect, graphics));
            let mut copies = match copies {
                Ok(copies) => copies,
                Err(why) => {
                    self.refuse_map_copy(io, base, why, generations);
                    continue;
                }
            };
            let mut whole_cells = Vec::new();
            if color {
                // The upload path stages levels. A level may also hold
                // resident blocks written by the GPU before the remap.
                // Record only the newly mapped blocks, or the tail levels
                // actually named by this event. Leave the other blocks intact.
                let rec = &self.sparse.records[&ch.id];
                let planned = color_remap_copies(rec, ch, format, &upload.primary);
                let (copy_regions, full) = match planned {
                    Ok(plan) => plan,
                    Err(why) => {
                        self.refuse_map_copy(io, base, why, generations);
                        continue;
                    }
                };
                if copy_regions.is_empty() {
                    continue;
                }
                if copy_regions.len() != full.len() && !io.rec.graphics_work() {
                    self.refuse_map_copy(io, base, name::PRT_BIND_GRANULARITY, generations);
                    continue;
                }
                copies = copy_regions;
                whole_cells = full;
            }
            let image = e.image;
            let image_aspects = e.aspect;
            let c = self.device();
            let size = upload.bytes.len();
            let (buffer, memory, ptr) = c.host_buffer(size as u64, vk::BufferUsageFlags::TRANSFER_SRC).map_err(|err| {
                crate::warn!("native images: sparse remap staging {size} bytes: {err}");
                name::IMAGE_UPLOAD
            })?;
            unsafe { std::ptr::copy_nonoverlapping(upload.bytes.as_ptr(), ptr, size) };
            self.hold(super::super::memstat::Kind::Upload, buffer, memory, size as u64);
            io.rec.image_use(image, image_aspects, Use::TransferDst);
            let cmd = io.rec.cmd();
            if let Some(why) = io.rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(name::IMAGE_UPLOAD)) {
                return Err(why);
            }
            unsafe { c.device.cmd_copy_buffer_to_image(cmd, buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &copies) };
            if color {
                self.record_remapped_color_cells(base, &whole_cells, io.rec.recording());
            }
        }
        Ok(())
    }

    fn record_remapped_color_cells(&mut self, base: u64, regions: &[Region], recording: u64) {
        let Some(e) = self.active.surfaces.get(&base) else { return };
        for r in regions {
            if r.width == (e.width >> r.mip).max(1) && r.height == (e.height >> r.mip).max(1) && r.depth == (e.depth >> r.mip).max(1) {
                self.contents.ledger.initialize_cell((base, r.mip, r.layer));
                self.contents.ledger.color_producer(base, (r.mip, r.mip), (r.layer, 1), ColorStore::Transfer { recording });
            }
        }
    }
}

fn color_remap_copies(
    record: &make::SparseRecord, change: &ImageChange, format: vk::Format, staged: &[Region],
) -> Result<(Vec<vk::BufferImageCopy>, Vec<Region>), &'static str> {
    use super::units::Place;
    let mut blocks = BTreeMap::<_, BTreeMap<_, _>>::new();
    let mut tails = BTreeSet::new();
    for &part in &change.mapped {
        match part {
            Part::Unit(unit) => {
                let Some(Place::Blocks { offset, extent, .. }) = record.place(part) else {
                    return Err(name::PRT_BIND_GRANULARITY);
                };
                blocks.entry((unit.layer, unit.level)).or_default().insert(offset, extent);
            }
            Part::Tail(_) if record.fs.single_miptail() => tails.extend(0..record.layers),
            Part::Tail(tail) => { tails.insert(tail.layer); }
            _ => {}
        }
    }
    tails.extend(change.tails.iter().map(|&(layer, _)| layer));
    let first_tail = units::tail_first(&record.fs, record.levels);
    let format = crate::gpu::native_frame::images::format_table::color(format).ok_or(name::PRT_BIND_GRANULARITY)?;
    let block = format.block;
    let mut copies = Vec::new();
    let mut whole = Vec::new();
    for &stage in staged {
        if stage.mip >= first_tail && tails.contains(&stage.layer) {
            copies.push(copy_of(&stage, vk::ImageAspectFlags::COLOR));
            whole.push(stage);
        }
        let Some(parts) = blocks.get(&(stage.layer, stage.mip)) else { continue; };
        let mip_extent = [stage.width, stage.height, stage.depth];
        let tile_size = record.fs.granularity;
        if !tile_size.contains(&0)
            && parts.values().all(|extent| (0..3).all(|axis| extent[axis] <= tile_size[axis]))
            && record.geom.get(stage.mip as usize).is_some_and(|g| mip_extent == [g.texel_w, g.texel_h, g.depth])
            && parts.len() as u128 == (0..3).map(|axis| u128::from(mip_extent[axis].div_ceil(tile_size[axis]))).product::<u128>()
        {
            // The validated, distinct device blocks cover the level. Issue
            // one bulk copy and restore the original full-level proof.
            copies.push(copy_of(&stage, vk::ImageAspectFlags::COLOR));
            whole.push(stage);
            continue;
        }
        for (&offset, &extent) in parts {
            if offset == [0; 3] && extent == [stage.width, stage.height, stage.depth] {
                copies.push(copy_of(&stage, vk::ImageAspectFlags::COLOR));
                whole.push(stage);
                continue;
            }
            // Staging is a packed PC image. Use the native transfer's row
            // and slice pitch and select the offset in format-block units.
            let [x, y, z] = offset;
            let rows = stage.height.div_ceil(block.height);
            let columns = stage.width.div_ceil(block.width);
            let fits = offset.into_iter().zip(extent).zip([stage.width, stage.height, stage.depth])
                .all(|((start, count), limit)| start.checked_add(count).is_some_and(|end| count > 0 && end <= limit));
            if !fits || x % block.width != 0 || y % block.height != 0 {
                return Err(name::PRT_BIND_GRANULARITY);
            }
            let element = (u64::from(z) * u64::from(rows) + u64::from(y / block.height))
                * u64::from(columns) + u64::from(x / block.width);
            copies.push(copy_of(&stage, vk::ImageAspectFlags::COLOR)
                .buffer_offset(stage.buffer_offset + element * u64::from(block.bytes))
                .buffer_row_length(columns * block.width).buffer_image_height(rows * block.height)
                .image_offset(vk::Offset3D { x: x as i32, y: y as i32, z: z as i32 })
                .image_extent(vk::Extent3D { width: extent[0], height: extent[1], depth: extent[2] }));
        }
    }
    Ok((copies, whole))
}

/// Convert the parts that mapped stencil into the parts of its own layout.
fn stencil_part(part: Part, split: bool) -> Option<Part> {
    match (part, split) {
        (Part::Unit(_) | Part::Tail(_), false) => Some(part),
        (Part::Stencil(u), true) => Some(Part::Unit(u)),
        (Part::StencilTail(t), true) => Some(Part::Tail(t)),
        _ => None,
    }
}

type MappedLayers = BTreeMap<u32, (u32, u32)>;

fn part_layers(fs: &FormatSparse, layers: u32, part: Part) -> std::ops::Range<u32> {
    let layer = match part {
        Part::Unit(u) => u.layer,
        Part::Tail(_) if fs.single_miptail() => return 0..layers,
        Part::Tail(t) => t.layer,
        Part::Stencil(_) | Part::StencilTail(_) | Part::Meta(_) => return 0..0,
    };
    layer..layer.saturating_add(1).min(layers)
}

fn part_cells(fs: &FormatSparse, levels: u32, layers: u32, parts: impl IntoIterator<Item = Part>) -> BTreeSet<(u32, u32)> {
    let mut cells = BTreeSet::new();
    for part in parts {
        let (first, last) = units::part_levels(fs, levels, part);
        for layer in part_layers(fs, layers, part) {
            cells.extend((first..=last.min(levels.saturating_sub(1))).map(|level| (layer, level)));
        }
    }
    cells
}

fn mapped_layers(fs: &FormatSparse, levels: u32, layers: u32, mapped: impl IntoIterator<Item = Part>) -> MappedLayers {
    let mut per_layer = MappedLayers::new();
    for part in mapped {
        let (first, last) = units::part_levels(fs, levels, part);
        for layer in part_layers(fs, layers, part) {
            let range = per_layer.entry(layer).or_insert((first, last));
            range.0 = range.0.min(first);
            range.1 = range.1.max(last);
        }
    }
    per_layer
}

/// Adds to `per_layer` the tail levels of the layers of `tails` (`ImageChange::tails`: layers of a shared tail region whose own state moved, the region
/// itself not rebound). A layer outside the image, or an image with no tail levels, adds nothing.
fn add_tail_layers(per_layer: &mut MappedLayers, fs: &FormatSparse, levels: u32, layers: u32, tails: &[(u32, Residency)]) {
    let (first, last) = units::part_levels(fs, levels, Part::Tail(super::Tail { layer: 0 }));
    if tails.is_empty() || first >= levels {
        return;
    }
    for &(layer, _) in tails.iter().filter(|t| t.0 < layers) {
        let range = per_layer.entry(layer).or_insert((first, last));
        range.0 = range.0.min(first);
        range.1 = range.1.max(last);
    }
}

/// The (layer, level) cells newly unbound units `unmapped` held, split by the mask after the change: a level with no resident unit left reads the
/// device's value everywhere (`initialize_cell`, first list); a level that stays partly resident lost the texels of the unbound blocks, so what
/// recorded writes covered of it no longer holds (`unprove_cell`, second list).
fn unbound_cells(fs: &FormatSparse, levels: u32, layers: u32, unmapped: impl IntoIterator<Item = Part>, mask: &LevelMask) -> (Vec<(u32, u32)>, Vec<(u32, u32)>) {
    let (mut cleared, mut revoked) = (Vec::new(), Vec::new());
    for (layer, level) in part_cells(fs, levels, layers, unmapped) {
        if mask.resident(layer, level) { revoked.push((layer, level)) } else { cleared.push((layer, level)) }
    }
    (cleared, revoked)
}

fn stage_layers(
    per_layer: &MappedLayers, base: u64, layout: &NativeLayout, arena: &dyn Arena, mask: &LevelMask,
    bytes: &mut Vec<u8>, regions: &mut Vec<Region>, names: &mut BTreeSet<String>,
) {
    for (&layer, &(first, last)) in per_layer {
        let (mut lo, mut hi) = (u64::MAX, 0);
        for mip in first..=last {
            if let Some((off, len)) = units::level_range(layout, mip) {
                lo = lo.min(off);
                hi = hi.max(off + len);
            }
        }
        if lo < hi {
            let view = ViewFill { lo, hi, base_level: first, last_level: last };
            upload_layers_masked(layer, base, layer + 1, layout, Some(&view), arena, Some(mask), names, bytes, regions);
        }
    }
}

#[derive(Default)]
struct RemapUpload {
    bytes: Vec<u8>,
    primary: Vec<Region>,
    stencil: Vec<Region>,
    primary_names: BTreeSet<String>,
    stencil_names: BTreeSet<String>,
}

impl RemapUpload {
    fn stage_stencil(
        &mut self, guest: &StencilGuest, mapped: &[Part], primary: &MappedLayers,
        layers: u32, arena: &dyn Arena, mask: &LevelMask,
    ) {
        let split = guest.split.map(|fs| {
            mapped_layers(&fs, guest.layout.mips.len() as u32, layers, mapped.iter().filter_map(|&p| stencil_part(p, true)))
        });
        stage_layers(split.as_ref().unwrap_or(primary), guest.base, &guest.layout, arena, mask.stencil_mask(),
            &mut self.bytes, &mut self.stencil, &mut self.stencil_names);
    }

    fn copy_aspects(&self, primary: vk::ImageAspectFlags) -> vk::ImageAspectFlags {
        let mut aspects = if self.primary.is_empty() { vk::ImageAspectFlags::empty() } else { primary };
        if !self.stencil.is_empty() {
            aspects |= vk::ImageAspectFlags::STENCIL;
        }
        aspects
    }

    fn copies(&self, primary: vk::ImageAspectFlags, graphics_queue: bool) -> Result<Vec<vk::BufferImageCopy>, &'static str> {
        self.copies_with(&mut Evaluation::<Off>::off(), primary, graphics_queue)
    }

    fn copies_with<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>,
        primary: vk::ImageAspectFlags, graphics_queue: bool,
    ) -> Result<Vec<vk::BufferImageCopy>, &'static str> {
        take_map_copy_queue(evaluation, self.copy_aspects(primary), graphics_queue)?;
        // Vulkan VUID-VkBufferImageCopy-aspectMask-09103: "The aspectMask member
        // of imageSubresource must only have a single bit set".
        Ok(self.primary.iter().map(|r| copy_of(r, primary))
            .chain(self.stencil.iter().map(|r| copy_of(r, vk::ImageAspectFlags::STENCIL)))
            .collect())
    }
}


#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::gpu::native_frame::images::sparse::{Tail, Unit};
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    use crate::gpu::native_frame::submit::family::graphics_for_slot;

    #[test]
    fn remap_copies_only_the_new_block_and_uses_edge_extent() {
        let fs = FormatSparse {
            granularity: [128, 64, 1], flags: vk::SparseImageFormatFlags::empty(),
            first_tail_lod: 1, tail_size: 0, tail_offset: 0, tail_stride: 0,
        };
        let part = |x| Part::Unit(Unit { layer: 0, level: 0, slab: 0, block: Some((x, 0)) });
        let units = vec![(part(0), Residency::Resident), (part(1), Residency::Resident)];
        let image = vk::Image::null();
        let record = make::SparseRecord {
            image, fs, levels: 1, layers: 1, block_bytes: 65536, memory_type_bits: 1, compressed: false, block_mode: true,
            geom: super::super::bindcheck::levels_of_image([200, 64, 1], 1, false),
            mask: LevelMask::of(&units, 1, 1, &fs), units, extra: Default::default(), stencil: None, view: None,
        };
        let change = ImageChange {
            id: super::super::SparseId(1), image, mapped: vec![part(1)], unmapped: Vec::new(), tails: Vec::new(),
            bind_value: 1, depth: Vec::new(), generation: 1, depth_tracked: false, refusal: None,
        };
        let mip = Region { mip: 0, layer: 0, buffer_offset: 256, width: 200, height: 64, depth: 1 };
        let (copies, whole) = color_remap_copies(&record, &change, vk::Format::R16G16B16A16_SFLOAT, &[mip]).unwrap();
        assert!(whole.is_empty());
        assert_eq!(copies.len(), 1);
        assert_eq!(copies[0].image_offset.x, 128);
        assert_eq!(copies[0].image_extent.width, 72);
        assert_eq!(copies[0].buffer_offset, 256 + 128 * 8);
        assert_eq!(copies[0].buffer_row_length, 200);
        let both = ImageChange { mapped: vec![part(1), part(0)], ..change };
        let (copies, whole) = color_remap_copies(&record, &both, vk::Format::R16G16B16A16_SFLOAT, &[mip]).unwrap();
        assert_eq!(whole, [mip]);
        assert_eq!(copies.len(), 1);
        assert_eq!(copies[0].image_extent.width, 200);
    }

    #[test]
    fn unbinding_a_block_of_a_still_resident_level_revokes_its_cover() {
        let fs = FormatSparse { granularity: [128, 64, 1], flags: ash::vk::SparseImageFormatFlags::empty(), first_tail_lod: 1, tail_size: 0, tail_offset: 0, tail_stride: 0 };
        let block = |bx| Part::Unit(Unit { layer: 0, level: 0, block: Some((bx, 0)), slab: 0 });
        // One of two blocks unbound: the level stays resident (ANY unit), so its cover is revoked, never kept.
        let units = [(block(0), Residency::Resident), (block(1), Residency::NonResident)];
        let mask = LevelMask::of(&units, 1, 1, &fs);
        assert_eq!(unbound_cells(&fs, 1, 1, [block(1)], &mask), (vec![], vec![(0, 0)]));
        // Both unbound: the level reads the device's value.
        let units = [(block(0), Residency::NonResident), (block(1), Residency::NonResident)];
        let mask = LevelMask::of(&units, 1, 1, &fs);
        assert_eq!(unbound_cells(&fs, 1, 1, [block(0), block(1)], &mask), (vec![(0, 0)], vec![]));
        // Nothing unbound: nothing changes.
        assert_eq!(unbound_cells(&fs, 1, 1, std::iter::empty::<Part>(), &mask), (vec![], vec![]));
    }

    pub(in crate::gpu::native_frame) fn wifimg_fence_layout_proof_checks_the_held_layer_count_and_layout(witnesses: &mut wf::Witnesses) {
        let base = 0x20_0000;
        let desc = SurfaceDesc { sw_mode: 24, format: 56, width: 256, height: 128,
            levels: 1, slices: 3, linear_pitch: None };
        let layout = NativeLayout::for_game(&desc).unwrap();
        let proof = depth_layout::PlaneLayout::from_native(base, desc, &layout, 1);
        let rebuilt = proof.remap_reference_layout().unwrap();
        assert!(proof.check_map_layout(DsPlane::Depth, base, &rebuilt, 1, 3).is_ok());
        let mut visits = Visits::default();
        for layers in [0, 1, 2, 3, 4, 17, u32::MAX] {
            let result = proof.check_map_layout(DsPlane::Depth, base, &layout, 1, layers);
            assert_eq!(result.is_ok(), layers == 3);
            observe_remap_layout(&mut visits, base, (1, layers), result, Some(DsPlane::Depth), |_| Ok(proof));
        }
        witnesses.record(wf::REMAP_LAYOUT, &visits);
        let wrong = NativeLayout::for_game(&SurfaceDesc { width: 257, ..desc }).unwrap();
        assert!(proof.check_map_layout(DsPlane::Depth, base, &wrong, 1, 3).is_err());
        assert_eq!(proof.check_map_layout(DsPlane::Depth, base + 256, &layout, 1, 3),
            Err(DsPlane::Depth.layout_error()));
        assert!(proof.check_map_layout(DsPlane::Depth, base, &layout, 1, 3).is_ok());
    }

    // Fake handles exercise ownership and ledger transitions only. Device copies are
    // checked separately by the depth plane round-trip tests.
    fn lent_plane_fixture(sparse_pair: bool, resident: bool)
        -> (std::mem::ManuallyDrop<NativeImages>, TargetSpec, DepthLayout, DepthLayout)
    {
        use ash::vk::Handle;
        use crate::gpu::native_frame::images::tests::refill::entry;
        let base = 0x40_0000;
        let mut regs = Regs::new();
        for (addr, value) in [
            (0x2801C, 127 | 127 << 16), (0x28040, 3 | 24 << 4 | 1 << 29),
            (0x28044, 1 << 29), (0x28ABC, 1 << 18), (0x28014, 0x8000),
            (0x28048, (base >> 8) as u32), (0x28050, (base >> 8) as u32),
        ] {
            regs.ctx[((addr - 0x28000) / 4) as usize] = value;
        }
        let t = depth_target_spec(&regs).unwrap();
        let proof = DepthLayout::for_target(&t, Some(&htile_bind(&regs, &t)), None).unwrap();
        regs.ctx[5] += 0x100;
        let other = DepthLayout::for_target(&t, Some(&htile_bind(&regs, &t)), None).unwrap();
        let layout = NativeLayout::for_game(&target_desc(&t, true).unwrap()).unwrap();
        let mut store = std::mem::ManuallyDrop::new(NativeImages::new());
        store.refills.transfer_caps = Some(TransferCaps::of_device(true));
        let mut depth = entry(base, layout.clone(), t.format, Made::Depth, 1, 1);
        depth.depth_layout = Some(proof);
        let mut colour = entry(base, layout.clone(), vk::Format::R32_SFLOAT, Made::Texture, 1, 1);
        colour.native_made = true;
        for (handle, e) in [(1, &mut depth), (2, &mut colour)] {
            e.image = vk::Image::from_raw(handle);
            if !sparse_pair { continue; }
            let fs = FormatSparse { granularity: [128, 128, 1], flags: vk::SparseImageFormatFlags::empty(),
                first_tail_lod: 1, tail_size: 0, tail_offset: 0, tail_stride: 0 };
            let state = if resident || handle == 1 { Residency::Resident } else { Residency::NonResident };
            let parts = vec![(Part::Unit(Unit { level: 0, layer: 0, slab: 0, block: Some((0, 0)) }), state)];
            let id = store.sparse.next_id();
            e.sparse = Some(id);
            store.sparse.insert(id, make::SparseRecord {
                image: e.image, fs, block_bytes: 65536, memory_type_bits: 1, levels: 1, layers: 1,
                compressed: false, block_mode: false, geom: units::LevelGeom::of(&layout), extra: Default::default(),
                stencil: None, mask: LevelMask::of(&parts, 1, 1, &fs), units: parts, view: None,
            });
        }
        store.surf_insert(base, colour);
        store.lend_depth(base, depth);
        (store, t, proof, other)
    }

    #[test]
    fn sparse_depth_lend_rebind_preserves_taint_and_htile_identity() {
        for sparse_pair in [false, true] {
            let (mut s, t, proof, other) = lent_plane_fixture(sparse_pair, true);
            s.contents.ledger.refuse_levels(t.base, 0, 0, (0, 1));
            assert_eq!(s.preflight_imports(&t, other), Err(name::TARGET_DEPTH_STORAGE_CHANGED));
            assert_eq!(s.preflight_imports(&t, proof), Ok(()));
            let colour = s.take_surface(t.base).unwrap();
            assert!(s.restore_lent(t.base));
            assert_eq!(s.active.surfaces[&t.base].format, vk::Format::D32_SFLOAT);
            assert!(s.contents.ledger.refused.contains(&(t.base, 0, 0)));
            assert!(s.relend(t.base));
            s.surf_insert(t.base, colour);
            assert_eq!(s.preflight_imports(&t, proof), Ok(()));
            assert!(s.contents.ledger.refused.contains(&(t.base, 0, 0)));
        }
        let (s, t, proof, _) = lent_plane_fixture(true, false);
        assert_eq!(s.preflight_imports(&t, proof), Err(name::TARGET_DEPTH_STORAGE_CHANGED));
    }

    #[test]
    fn sparse_depth_lend_drops_before_changed_pages_are_applied() {
        use ash::vk::Handle;
        for which in [0, 1, 2] {
            let (mut s, t, proof, _) = lent_plane_fixture(true, true);
            let pending = Arc::new(PendingMaps::default());
            s.sparse.pending = Some(pending.clone());
            let meta = proof.htile_range().unwrap();
            let event = super::super::MapEvent { map_gen: 9, start: meta.base, end: meta.base + 4 };
            let change = ImageChange {
                id: super::super::SparseId(which), image: vk::Image::from_raw(u64::from(which) + 1),
                mapped: vec![], unmapped: vec![Part::Unit(Unit { level: 0, layer: 0, slab: 0, block: Some((0, 0)) })],
                tails: vec![], bind_value: 1, depth: vec![], generation: 9, depth_tracked: which == 0, refusal: None,
            };
            s.invalidate_remapped_lends(&[super::super::MapEvent {
                start: meta.base + meta.len, end: meta.base + meta.len + 4, ..event
            }], &[]);
            assert_eq!(s.preflight_imports(&t, proof), Ok(()));
            if which == 2 { pending.push(vec![event], vec![]); } else { pending.push(vec![], vec![change]); }
            assert_eq!(s.preflight_imports(&t, proof), Err(name::TARGET_DEPTH_STORAGE_CHANGED));
            let work = pending.take();
            s.invalidate_remapped_lends(&work.events, &work.changes);
            assert!(s.depth_bindings.lent.is_empty());
            assert_eq!(s.preflight_imports(&t, proof), Err(name::TARGET_DEPTH_STORAGE_CHANGED));
        }
    }

    // Fake handles exercise the admission and return path without creating GPU images.
    fn sparse_stencil_lend_fixture(stencil_resident: bool)
        -> (std::mem::ManuallyDrop<NativeImages>, TargetSpec, DepthLayout)
    {
        use ash::vk::Handle as _;
        use crate::gpu::native_frame::images::tests::refill::entry;

        let base = 0x40_0000;
        let stencil_base = 0x44_0000;
        let sinfo = 1 | 24 << 4 | 1 << 29;
        let mut regs = Regs::new();
        for (addr, value) in [
            (0x2801c, 127 | 127 << 16), (0x28040, 3 | 24 << 4 | 1 << 29),
            (0x28044, sinfo), (0x28abc, 1 << 18), (0x28014, 0x8000),
            (0x28048, (base >> 8) as u32), (0x28050, (base >> 8) as u32),
            (0x2804c, (stencil_base >> 8) as u32), (0x28054, (stencil_base >> 8) as u32),
        ] {
            regs.ctx[((addr - 0x28000) / 4) as usize] = value;
        }
        let t = depth_target_spec(&regs).unwrap();
        let stencil_range = stencil_bytes(&t, sinfo, t.stencil_base).unwrap();
        let proof = DepthLayout::for_target(&t, Some(&htile_bind(&regs, &t)), Some(stencil_range)).unwrap();
        let layout = NativeLayout::for_game(&target_desc(&t, true).unwrap()).unwrap();
        let stencil_layout = proof.stencil.unwrap().remap_reference_layout().unwrap();
        let mut store = std::mem::ManuallyDrop::new(NativeImages::new());
        store.refills.transfer_caps = Some(TransferCaps::of_device(true));
        let mut depth = entry(base, layout.clone(), t.format, Made::Depth, 1, 1);
        depth.aspect |= vk::ImageAspectFlags::STENCIL;
        depth.depth_layout = Some(proof);
        depth.stencil = Some((stencil_range.base, stencil_range.len));
        depth.stencil_sw_mode = t.stencil_sw_mode;
        let mut colour = entry(base, layout.clone(), vk::Format::R32_SFLOAT, Made::Texture, 1, 1);
        colour.native_made = true;
        let mut stencil = entry(stencil_base, stencil_layout.clone(), vk::Format::R8_UINT, Made::Texture, 1, 1);
        stencil.native_made = true;
        let depth_fs = FormatSparse { granularity: [128, 128, 1], flags: vk::SparseImageFormatFlags::empty(),
            first_tail_lod: 1, tail_size: 0, tail_offset: 0, tail_stride: 0 };
        let stencil_fs = FormatSparse { granularity: [256, 256, 1], ..depth_fs };
        let registered = StencilGuest { layout: stencil_layout, base: stencil_base, split: Some(stencil_fs) };
        for (handle, plane_base, e, fs, other) in [
            (1, base, &mut depth, depth_fs, Some(&registered)),
            (2, base, &mut colour, depth_fs, None),
            (3, stencil_base, &mut stencil, stencil_fs, None),
        ] {
            e.image = vk::Image::from_raw(handle);
            let layout = e.layout.as_ref().unwrap();
            let stencil = other.map(|s| units::StencilIn { layout: &s.layout, base: s.base, split: s.split.as_ref() });
            let mut parts = units::units_of_planes(layout, plane_base, 1, 1, &[], &fs, stencil, None).unwrap();
            if handle == 3 && !stencil_resident {
                parts[0].1 = Residency::NonResident;
            }
            let id = store.sparse.next_id();
            e.sparse = Some(id);
            store.sparse.insert(id, make::SparseRecord {
                image: e.image, fs, block_bytes: 65536, memory_type_bits: 1, levels: 1, layers: 1,
                compressed: false, block_mode: false, geom: units::LevelGeom::of(layout),
                extra: Default::default(), stencil: other.cloned().map(Box::new),
                mask: LevelMask::of(&parts, 1, 1, &fs), units: parts, view: None,
            });
        }
        store.surf_insert(base, colour);
        store.surf_insert(stencil_base, stencil);
        store.lend_depth(base, depth);
        (store, t, proof)
    }

    #[test]
    fn sparse_depth_lend_keeps_combined_image_with_resident_plain_stencil_copy() {
        let (mut s, t, proof) = sparse_stencil_lend_fixture(true);
        assert_eq!(s.preflight_imports(&t, proof), Ok(()));
        let colour = s.take_surface(t.base).unwrap();
        assert!(s.restore_lent(t.base));
        assert_eq!(s.active.surfaces[&t.base].format, vk::Format::D32_SFLOAT_S8_UINT);
        assert!(s.relend(t.base));
        s.surf_insert(t.base, colour);
        assert_eq!(s.preflight_imports(&t, proof), Ok(()));

        let (s, t, proof) = sparse_stencil_lend_fixture(false);
        assert_eq!(s.preflight_imports(&t, proof), Err(name::TARGET_DEPTH_STORAGE_CHANGED));
    }

    #[test]
    fn sparse_depth_lend_carries_only_unchanged_backing_between_frames() {
        use crate::gpu::native_frame::images::ledger::homes::Home;

        let clean = FrameStart { frame: 1, changed: Arc::default(), prev: PrevWrites::default(), memory: Arc::default() };
        let (mut s, t, proof) = sparse_stencil_lend_fixture(true);
        assert_eq!(s.preflight_imports(&t, proof), Ok(()));
        s.carry_lends(&clean);
        assert_eq!(s.preflight_imports(&t, proof), Ok(()));
        let stencil = proof.stencil.unwrap().range();
        let pending = Arc::new(PendingMaps::default());
        s.sparse.pending = Some(pending.clone());
        pending.push(vec![super::super::MapEvent {
            map_gen: 9, start: stencil.base, end: stencil.base + 4,
        }], vec![]);
        assert_eq!(s.preflight_imports(&t, proof), Err(name::TARGET_DEPTH_STORAGE_CHANGED));
        let work = pending.take();
        s.invalidate_remapped_lends(&work.events, &work.changes);
        assert!(s.depth_bindings.lent.is_empty());

        for changed in [t.base, t.stencil_base, proof.htile_range().unwrap().base] {
            let (mut s, t, proof) = sparse_stencil_lend_fixture(true);
            let frame = FrameStart { changed: Arc::new([changed & !0xffff].into_iter().collect()), ..clean.clone() };
            s.carry_lends(&frame);
            assert_eq!(s.preflight_imports(&t, proof), Err(name::TARGET_DEPTH_STORAGE_CHANGED));
        }

        let (mut s, t, proof) = sparse_stencil_lend_fixture(true);
        s.contents.ledger.homes.put(stencil.base, stencil.base + 4, Home::Unknown(hole::READ_BEFORE_WRITE), 4);
        s.carry_lends(&clean);
        assert_eq!(s.preflight_imports(&t, proof), Err(name::TARGET_DEPTH_STORAGE_CHANGED));
    }

    #[test]
    fn sparse_depth_lend_direct_depth_map_notification_revokes_the_lend() {
        use ash::vk::Handle as _;
        use crate::gpu::native_frame::issue::seam::fakes::{HoleList, NoteRecorder};

        let (mut s, t, proof) = sparse_stencil_lend_fixture(true);
        let borrowed = vk::Image::from_raw(1);
        let id = *s.sparse.records.iter().find(|(_, record)| record.image == borrowed).unwrap().0;
        let arena = OneRun { base: t.base, bytes: vec![], save_holes: vec![] };
        let mut rec = NoteRecorder::default();
        let mut holes = HoleList::default();
        let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        let other = ImageChange {
            id: super::super::SparseId(u32::MAX), image: vk::Image::from_raw(100), mapped: vec![], unmapped: vec![], tails: vec![],
            bind_value: 0, depth: vec![], generation: 9, depth_tracked: true, refusal: Some(name::PRT_BIND_GRANULARITY),
        };
        s.apply_sparse_depth(&mut io, &[other.clone()]);
        assert_eq!(s.preflight_imports(&t, proof), Ok(()));
        s.apply_sparse_depth(&mut io, &[ImageChange { id, image: borrowed, ..other }]);
        assert!(s.depth_bindings.lent.is_empty());
        assert_eq!(s.preflight_imports(&t, proof), Err(name::TARGET_DEPTH_STORAGE_CHANGED));
    }

    #[test]
    fn sparse_depth_lend_combined_rejects_overwritten_or_remapped_stencil() {
        use crate::gpu::native_frame::images::ledger::homes::Home;

        let (mut s, t, proof) = sparse_stencil_lend_fixture(true);
        let stencil = proof.stencil.unwrap().range();
        s.contents.ledger.homes.put(stencil.base, stencil.base + 4, Home::Arena, 4);
        assert_eq!(s.preflight_imports(&t, proof), Err(name::TARGET_DEPTH_STORAGE_CHANGED));

        let (mut s, t, proof) = sparse_stencil_lend_fixture(true);
        let entry = &s.active.surfaces[&t.stencil_base];
        let change = ImageChange {
            id: entry.sparse.unwrap(), image: entry.image, mapped: vec![], unmapped: vec![], tails: vec![],
            bind_value: 1, depth: vec![], generation: 9, depth_tracked: false, refusal: None,
        };
        s.invalidate_remapped_lends(&[], &[change]);
        assert!(s.depth_bindings.lent.is_empty());
        assert_eq!(s.preflight_imports(&t, proof), Err(name::TARGET_DEPTH_STORAGE_CHANGED));
    }

    pub(crate) fn map_work_batch() -> rdna::seal::WitnessBatch {
        use ash::vk::Handle;
        use rdna::seal::{Input, Occurrence, On, Provenance, Run, WitnessBatch};
        let mut batch = WitnessBatch::default();
        let input = |row: RowKey<'static>, class, version| Input {
            row, class, scenario: "map_work_domain", run: Run::Fixture,
            occurrence: Occurrence { command: 0, version, generation: 7 },
            provenance: Provenance::Premise { missing: row.prerequisite,
                preserved: "the real pending feed or the active store and its sparse incarnation records" },
            device_offer: 0, specialization: "native map feed work",
        };
        let feed = PendingMaps::default();
        let event = super::super::MapEvent { map_gen: 7, start: 0x10000, end: 0x20000 };
        for (version, has_feed, has_work) in [(0, false, false), (1, true, false), (2, true, true), (3, true, false)] {
            if has_work {
                feed.push(vec![event], vec![]);
            }
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(MAP_WORK_ROW, "pending_feed", version));
            let work = take_pending_map_work(&mut evaluation, has_feed.then_some(&feed));
            assert_eq!(work.map(|work| work.events), has_work.then_some(vec![event]));
            assert!(!feed.waiting());
        }

        let base = 0x30_0000;
        let layout = NativeLayout::for_game(&SurfaceDesc {
            sw_mode: 24, format: 56, width: 128, height: 128, levels: 1, slices: 1, linear_pitch: None,
        }).unwrap();
        let id = super::super::SparseId(7);
        let image = vk::Image::from_raw(1234);
        let mut e = super::super::super::alias::tests::entry(base, layout.clone(), 1, 1, Made::Texture);
        e.sparse = Some(id);
        e.image = image;
        let mut change = ImageChange {
            id, image, mapped: vec![], unmapped: vec![], tails: vec![], bind_value: 0, depth: vec![], generation: 7,
            depth_tracked: false, refusal: None,
        };
        let fs = FormatSparse { granularity: [128, 128, 1], flags: vk::SparseImageFormatFlags::empty(),
            first_tail_lod: 1, tail_size: 0, tail_offset: 0, tail_stride: 0 };
        let mut state = make::State::default();
        let record = make::SparseRecord {
            image, fs, block_bytes: 65536, memory_type_bits: 1, levels: 1, layers: 1, compressed: false,
            block_mode: false, geom: units::LevelGeom::of(&layout), extra: Default::default(), stencil: None, units: vec![],
            mask: units::LevelMask::of(&[], 1, 1, &fs), view: None,
        };
        let mut surfaces = BTreeMap::new();
        let mut entry = Some(e);
        let mut record = Some(record);
        for (version, found) in [(0, false), (1, false), (2, false), (3, true)] {
            match version {
                1 => { surfaces.insert(base, entry.take().unwrap()); }
                2 => { state.insert(id, record.take().unwrap()); change.image = vk::Image::from_raw(1235); }
                3 => { change.image = image; }
                _ => {}
            }
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(REMAP_INCARNATION_ROW, "image_incarnation", version));
            let find = || surfaces.iter().find(|(_, e)| e.sparse == Some(change.id)).map(|(base, e)| (*base, e));
            let chosen = take_sparse_incarnation(&mut evaluation, &change, find, &state);
            assert_eq!(chosen.map(|(base, e, record)| (base, e.image, record.image)), found.then_some((base, image, image)));
        }
        batch
    }

    pub(crate) fn remap_layout_batch() -> rdna::seal::WitnessBatch {
        use ash::vk::Handle;
        use rdna::seal::{Input, Occurrence, On, Provenance, Run, WitnessBatch};
        let mut batch = WitnessBatch::default();
        let base = 0x20_0000;
        let stencil_base = 0x40_0000;
        let desc = SurfaceDesc { sw_mode: 24, format: 22, width: 128, height: 128, levels: 1, slices: 1, linear_pitch: None };
        let sten = SurfaceDesc { format: 1, ..desc };
        let layout = NativeLayout::for_game(&desc).unwrap();
        let stencil = NativeLayout::for_game(&sten).unwrap();
        let image = vk::Image::from_raw(5);
        let id = super::super::SparseId(3);
        let depth = vk::ImageAspectFlags::DEPTH;
        let color = vk::ImageAspectFlags::COLOR;
        let st = vk::ImageAspectFlags::STENCIL;
        let mut e = super::super::super::alias::tests::entry(base, layout.clone(), 1, 1, Made::Depth);
        e.image = image;
        e.aspect = depth | st;
        e.format = vk::Format::D32_SFLOAT_S8_UINT;
        e.sparse = Some(id);
        e.depth_layout = Some(DepthLayout {
            depth: Some(depth_layout::PlaneLayout::from_native(base, desc, &layout, 1)),
            stencil: Some(depth_layout::PlaneLayout::from_native(stencil_base, sten, &stencil, 1)),
            conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact,
        });
        e.stencil = Some((stencil_base, stencil.slice_size));
        let fs = FormatSparse { granularity: [128, 128, 1], flags: vk::SparseImageFormatFlags::empty(),
            first_tail_lod: 1, tail_size: 0, tail_offset: 0, tail_stride: 0 };
        let mut rec = make::SparseRecord {
            image, fs, block_bytes: 65536, memory_type_bits: 1, levels: 1, layers: 1, compressed: false,
            block_mode: false, geom: units::LevelGeom::of(&layout), extra: Default::default(), stencil: None,
            units: vec![], mask: units::LevelMask::of(&[], 1, 1, &fs), view: None,
        };
        let change = |image| ImageChange {
            id, image, mapped: vec![Part::Unit(Unit { layer: 0, level: 0, block: None, slab: 0 })],
            unmapped: vec![], tails: vec![], bind_value: 1, depth: vec![], generation: 7, depth_tracked: false, refusal: None,
        };
        for (version, aspect, combined, held_image, present, expected) in [
            (0, color, false, image, false, Ok(())),
            (1, depth, true, vk::Image::from_raw(6), true, Err(DsPlane::Depth.layout_error())),
            (2, depth, true, image, false, Err(DsPlane::Stencil.layout_error())),
            (3, depth, true, image, true, Ok(())),
        ] {
            rec.stencil = present.then(|| Box::new(StencilGuest { layout: stencil.clone(), base: stencil_base, split: None }));
            let ch = change(held_image);
            let primary = remap_primary_layout(&e, &rec, &ch, base, &layout, aspect, false);
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || Input {
                row: REMAP_LAYOUT_ROW, scenario: "remap_layout_domain", class: "native_planes", run: Run::Fixture,
                occurrence: Occurrence { command: base, version, generation: ch.generation },
                provenance: Provenance::Varied {
                    domain: "registered image/plane identity and optional shared or split stencil backing",
                    representative: "matching geometry, changed image incarnation, absent required plane",
                    preserved: "unchanged layout, levels and layer interval of the native remap",
                }, device_offer: 0, specialization: "sparse remap layout",
            });
            assert_eq!(take_remap_layout(&mut evaluation, primary, combined, &e, &rec, &ch), expected);
        }
        batch
    }

    pub(crate) fn map_phase_batches() -> Vec<rdna::seal::WitnessBatch> {
        use ash::vk::Handle;
        use crate::gpu::native_frame::issue::seam::fakes::{HoleList, NoteRecorder};
        use crate::gpu::vk::test_failure::{Call, with_failures};
        use std::sync::Arc;

        let _device = crate::mem::test_state::DEVICE.lock();
        crate::gpu::vk::init().expect("Vulkan for the real map transfer allocation path");
        let mut store = NativeImages::<WithImageWhatIf<NoDiag>>::with_diagnostics();
        store.contents.ledger.diagnostics.what_if(|visits| visits.staging_fixture());
        let pending = Arc::new(PendingMaps::default());
        store.sparse.pending = Some(pending.clone());
        const BASE: u64 = 0x30_0000;
        let desc = SurfaceDesc { sw_mode: 24, format: 56, width: 128, height: 128, levels: 1, slices: 1, linear_pitch: None };
        let layout = NativeLayout::for_game(&desc).unwrap();
        let end = BASE + layout.slice_size;
        let arena = OneRun { base: BASE, bytes: vec![0x7f; layout.slice_size as usize], save_holes: vec![] };
        let mut rec = NoteRecorder::default();
        let mut holes = HoleList::default();
        let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        let event = super::super::MapEvent { map_gen: 7, start: BASE, end };
        let fresh = || {
            let mut e = super::super::super::alias::tests::entry(BASE, layout.clone(), 1, 1, Made::Texture);
            e.width = desc.width;
            e.height = desc.height;
            e
        };
        let mut e = fresh();
        e.dense = Some(super::super::dense::Dense {
            fallback: name::PRT_SPARSE_UNSUPPORTED, base: BASE, slice: layout.slice_size, layers: 1, lo: 0,
            hi: layout.slice_size, view: None, mips: 0..1, spans: vec![(BASE, end)], depth_runs: None,
        });
        store.active.surfaces.insert(BASE, e);
        let fault = Call::HostBuffer(vk::BufferUsageFlags::TRANSFER_SRC);
        pending.push(vec![event], vec![]);
        assert_eq!(with_failures(&[fault], || store.apply_map_work(&mut io)), Err(name::IMAGE_UPLOAD));
        // The image whose job did not finish is not current: it is refused by its own name and retired, not left with the spans the lost work
        // would have replaced. The summary names it.
        assert!(!store.active.surfaces.contains_key(&BASE));
        let summary = take_map_applied();
        assert_eq!((summary.dense_met, summary.not_current, summary.failed), (1, vec![BASE], Some(name::IMAGE_UPLOAD)));
        assert!(!pending.waiting());

        let id = super::super::SparseId(3);
        let image = vk::Image::from_raw(5);
        let part = Part::Unit(Unit { layer: 0, level: 0, block: None, slab: 0 });
        let fs = FormatSparse { granularity: [128, 128, 1], flags: vk::SparseImageFormatFlags::empty(),
            first_tail_lod: 1, tail_size: 0, tail_offset: 0, tail_stride: 0 };
        let sparse_entry = || {
            let mut e = fresh();
            e.sparse = Some(id);
            e.image = image;
            e
        };
        let sparse_record = || make::SparseRecord {
            image, fs, block_bytes: 65536, memory_type_bits: 1, levels: 1, layers: 1, compressed: false,
            block_mode: false, geom: units::LevelGeom::of(&layout), extra: Default::default(), stencil: None,
            units: vec![(part, Residency::NonResident)], mask: units::LevelMask::of(&[], 1, 1, &fs), view: None,
        };
        store.active.surfaces.insert(BASE, sparse_entry());
        store.sparse.insert(id, sparse_record());
        let mut change = ImageChange {
            id, image, mapped: vec![part], unmapped: vec![], tails: vec![], bind_value: 7, depth: vec![], generation: 7,
            depth_tracked: false, refusal: None,
        };
        pending.push(vec![event], vec![change.clone()]);
        assert_eq!(with_failures(&[fault], || store.apply_map_work(&mut io)), Err(name::IMAGE_UPLOAD));
        // The change the staging stopped at is refused the same way: its image is retired and named, and the next apply starts from a new one.
        assert!(!store.active.surfaces.contains_key(&BASE));
        let summary = take_map_applied();
        assert_eq!((summary.dense_met, summary.not_current, summary.failed), (0, vec![BASE], Some(name::IMAGE_UPLOAD)));
        store.sparse.take(id);
        store.active.surfaces.insert(BASE, sparse_entry());
        store.sparse.insert(id, sparse_record());
        change.mapped.clear();
        change.unmapped.push(part);
        pending.push(vec![event], vec![change.clone()]);
        assert_eq!(store.apply_map_work(&mut io), Ok(()));
        assert!(!pending.waiting());

        let depth = store.active.surfaces.get_mut(&BASE).unwrap();
        depth.aspect = vk::ImageAspectFlags::DEPTH;
        depth.format = vk::Format::D32_SFLOAT;
        change.depth_tracked = true;
        // Keep the real generation stable, as a successful live feed would.
        change.generation = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
        assert_eq!(store.apply_map_phase(&mut io, DEPTH_PHASE_ROW, MapPhase::Depth(BASE, &change)), Ok(()));
        // Supply a refusal made available by the feed. The real depth-remap
        // consumer takes it before any Vulkan transfer can run.
        change.refusal = Some(name::PRT_BIND_GRANULARITY);
        assert_eq!(store.apply_map_phase(&mut io, DEPTH_PHASE_ROW, MapPhase::Depth(BASE, &change)),
            Err(name::PRT_BIND_GRANULARITY));

        store.active.surfaces.clear();
        store.sparse.take(id);
        let visits = store.contents.ledger.diagnostics.what_if_visits().unwrap();
        let mut batches = visits.take_image_batches();
        batches.push(visits.take_sealed());
        batches
    }

    #[test]
    fn wifimg_fiximgk_map_work_domains() {
        use crate::seal_audit::{AuditMode, Proofs, catalogues, verify};
        let catalogue = catalogues::Catalogue::in_tree(catalogues::runtime_path(), "wifimg").unwrap();
        let keys = [MAP_WORK_ROW, REMAP_INCARNATION_ROW];
        let rows: Vec<_> = catalogue.catalogue_rows().unwrap().into_iter()
            .filter(|row| keys.contains(&row.key)).collect();
        let entries: Vec<_> = catalogue.entries().unwrap().into_iter()
            .filter(|entry| keys.contains(&entry.row)).collect();
        assert_eq!(rows.len(), keys.len());
        assert_eq!(entries.len(), 7);
        let batch = map_work_batch();
        let audit = verify(rows, &entries, [&batch], AuditMode::UNIT, &Proofs::default()).unwrap();
        assert_eq!(audit.gap_rows(), 0, "{}", audit.report());
    }

    pub(crate) fn map_queue_batch() -> rdna::seal::WitnessBatch {
        use rdna::seal::{Input, Occurrence, On, Provenance, Run, WitnessBatch};
        let mut batch = WitnessBatch::default();
        let color = vk::ImageAspectFlags::COLOR;
        let depth = vk::ImageAspectFlags::DEPTH;
        let stencil = vk::ImageAspectFlags::STENCIL;
        let region = Region { buffer_offset: 0, mip: 0, layer: 0, width: 8, height: 8, depth: 1 };
        let queue_domain = "copy aspects plus both possible graphics-capability values of the consuming transfer queue";
        for graphics in [false, true] {
            for (aspects, class) in [(color, "color"), (depth, "depth"), (stencil, "stencil"), (depth | stencil, "depth_stencil")] {
                // vkCmdCopyBufferToImage's legal per-region aspects are
                // single-plane; sparse may aggregate depth plus stencil.
                let expected = if graphics || aspects == color { Ok(()) } else { Err(name::IMAGE_MAP_DEPTH_STENCIL_COPY_QUEUE) };
                let input = |row, provenance| Input {
                    row, class, scenario: "map_queue_domain", run: Run::Fixture, provenance,
                    occurrence: Occurrence { command: u64::from(aspects.as_raw()), version: graphics as u64, generation: 1 },
                    device_offer: graphics as u64, specialization: "native map copy queue",
                };
                if aspects == color {
                    let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(super::super::dense::DENSE_QUEUE_ROW,
                        Provenance::Premise { missing: "a nonempty queue-bound dense transfer", preserved: queue_domain }));
                    assert_eq!(take_map_copy_queue(&mut evaluation, aspects, graphics), expected);
                }
                let primary = if aspects.intersects(color) { color } else { depth };
                let upload = RemapUpload {
                    primary: if aspects.intersects(color | depth) { vec![region] } else { vec![] },
                    stencil: if aspects.intersects(stencil) { vec![region] } else { vec![] },
                    ..Default::default()
                };
                assert_eq!(upload.copy_aspects(primary), aspects);
                let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(REMAP_QUEUE_ROW,
                    Provenance::Varied { domain: queue_domain, representative: class, preserved: "actual staged region aspects and ordering" }));
                let got = upload.copies_with(&mut evaluation, primary, graphics);
                assert_eq!(got.as_ref().map(|_| ()).map_err(|&why| why), expected);
                if let Ok(copies) = got {
                    assert_eq!(copies.iter().fold(vk::ImageAspectFlags::empty(), |mask, c| mask | c.image_subresource.aspect_mask), aspects);
                    assert!(copies.iter().all(|copy| copy.image_subresource.aspect_mask.as_raw().count_ones() == 1));
                }
                assert_eq!(upload.copies(primary, graphics).as_ref().map(|_| ()).map_err(|&why| why), expected);
            }
        }
        assert!(RemapUpload::default().copies(depth, false).unwrap().is_empty());
        batch
    }

    const QUEUE_PREMISE: &str = "A changed layer reached a dense buffer-to-image copy after native plane validation.";
    const QUEUE_CLASSES: &[(&str, &str)] = &[("map_queue_domain", "color")];

    fn prove_dense_color_queue(classes: &[(&str, &str)], premise: &str) -> bool {
        classes == QUEUE_CLASSES && premise == QUEUE_PREMISE
            && [false, true].into_iter().all(|graphics|
                    check_map_copy_queue(vk::ImageAspectFlags::COLOR, graphics).is_ok())
    }

    pub(crate) const QUEUE_PROOFS: &[crate::seal_audit::DomainProof<'static>] = &[crate::seal_audit::DomainProof {
        row: super::super::dense::DENSE_QUEUE_ROW, direction: crate::seal_audit::Direction::PassesForAll,
        predicate: "image.map.copy_queue", branch: "image.map.copy_queue.allowed",
        source: "Vulkan VUID-vkCmdCopyBufferToImage-commandBuffer-07739, VkBufferImageCopy-aspectMask-09103 and native recorder queue offer",
        premises: QUEUE_PREMISE, classes: QUEUE_CLASSES,
        exclusion: "The nonempty copy list implies changed layers. Tracked depth leaves by the depth-specific route. A changed untracked depth/stencil plane fails Entry::checked_plane before forming any copies. Color is the only remaining native aspect, which this queue predicate never refuses.",
        test: "wifimg_fiximgk_map_queue_domains", executable: prove_dense_color_queue, earlier_stop: None, stop_inputs: &[],
    }];

    #[test]
    fn wifimg_fiximgk_map_queue_domains() {
        use crate::seal_audit::{AuditMode, Proofs, catalogues, verify};
        let catalogue = catalogues::Catalogue::in_tree(catalogues::runtime_path(), "wifimg").unwrap();
        let keys = [REMAP_QUEUE_ROW, super::super::dense::DENSE_QUEUE_ROW];
        let rows: Vec<_> = catalogue.catalogue_rows().unwrap().into_iter()
            .filter(|row| keys.contains(&row.key)).collect();
        let entries: Vec<_> = catalogue.entries().unwrap().into_iter()
            .filter(|entry| keys.contains(&entry.row)).collect();
        assert_eq!(rows.len(), keys.len());
        assert_eq!(entries.len(), 8);
        let batch = map_queue_batch();
        let audit = verify(rows, &entries, [&batch], AuditMode::UNIT, &Proofs { domains: QUEUE_PROOFS, ..Proofs::default() }).unwrap();
        assert_eq!(audit.gap_rows(), 0, "{}", audit.report());
    }

    #[test]
    fn depthslice6_sparse_remap_stages_split_and_shared_aspects_in_separate_regions() {
        const BASE: u64 = 0x8_0000;
        let depth = NativeLayout::for_game(&SurfaceDesc {
            sw_mode: 24, format: 56, width: 64, height: 64, levels: 1, slices: 2, linear_pitch: None,
        }).unwrap();
        let stencil = NativeLayout::for_game(&SurfaceDesc {
            sw_mode: 27, format: 1, width: 64, height: 64, levels: 1, slices: 2, linear_pitch: None,
        }).unwrap();
        let stencil_base = BASE + depth.size(2);
        let mut bytes = 0.25f32.to_le_bytes().repeat(depth.size(2) as usize / 4);
        bytes.extend(vec![17; stencil.slice_size as usize]);
        bytes.extend(vec![73; stencil.slice_size as usize]);
        let arena = OneRun { base: BASE, bytes, save_holes: Vec::new() };
        let fs = FormatSparse {
            granularity: [128, 128, 1], flags: vk::SparseImageFormatFlags::empty(), first_tail_lod: 1,
            tail_size: 0, tail_offset: 0, tail_stride: 0,
        };
        let tail_fs = FormatSparse { first_tail_lod: 0, tail_size: 65536, tail_stride: 65536, ..fs };
        let single = FormatSparse { flags: vk::SparseImageFormatFlags::SINGLE_MIPTAIL, ..tail_fs };
        let u0 = Unit { layer: 0, level: 0, block: Some((0, 0)), slab: 0 };
        let u1 = Unit { layer: 1, ..u0 };
        let meta = Part::Meta(Tail { layer: 0 });
        let ds = vk::ImageAspectFlags::DEPTH;
        let st = vk::ImageAspectFlags::STENCIL;
        let report = [
            vk::QueueFamilyProperties { queue_flags: vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER, ..Default::default() },
            vk::QueueFamilyProperties { queue_flags: vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE, ..Default::default() },
            vk::QueueFamilyProperties { queue_flags: vk::QueueFlags::TRANSFER, ..Default::default() },
        ];
        let graphics = graphics_for_slot(&report, 0, 1, Some(0));
        for (primary_fs, split, mapped, want) in [
            (fs, None, vec![Part::Unit(u0), meta], vec![(ds, 0), (st, 0)]),
            (tail_fs, None, vec![Part::Tail(Tail { layer: 1 })], vec![(ds, 1), (st, 1)]),
            (single, None, vec![Part::Tail(Tail { layer: 0 })], vec![(ds, 0), (ds, 1), (st, 0), (st, 1)]),
            (fs, Some(fs), vec![Part::Unit(u0), Part::Stencil(u1)], vec![(ds, 0), (st, 1)]),
            (fs, Some(fs), vec![Part::Unit(u1)], vec![(ds, 1)]),
            (fs, Some(fs), vec![Part::Stencil(u1)], vec![(st, 1)]),
            (fs, Some(tail_fs), vec![Part::StencilTail(Tail { layer: 1 })], vec![(st, 1)]),
            (fs, Some(single), vec![Part::StencilTail(Tail { layer: 0 })], vec![(st, 0), (st, 1)]),
            (fs, Some(fs), vec![meta], vec![]),
        ] {
            let units = mapped.iter().map(|&p| (p, Residency::Resident)).collect::<Vec<_>>();
            let extra = units::Aspects { stencil: split.map(|fs| units::PlaneGeom {
                aspect: st.as_raw(), fs, levels: units::LevelGeom::of(&stencil), block_mode: false,
            }), meta: None };
            let mask = LevelMask::of_planes(&units, 2, 1, &primary_fs, &extra);
            let primary = mapped_layers(&primary_fs, 1, 2, mapped.iter().copied());
            let mut upload = RemapUpload::default();
            stage_layers(&primary, BASE, &depth, &arena, &mask, &mut upload.bytes, &mut upload.primary, &mut upload.primary_names);
            let guest = StencilGuest { layout: stencil.clone(), base: stencil_base, split };
            upload.stage_stencil(&guest, &mapped, &primary, 2, &arena, &mask);

            let copies = upload.copies(ds, graphics).unwrap();
            assert!(upload.primary_names.is_empty() && upload.stencil_names.is_empty());
            assert_eq!(copies.len(), want.len());
            for family in [0, 2] {
                let graphics = graphics_for_slot(&report, 1, 1, Some(family));
                if want.is_empty() {
                    assert!(upload.copies(ds, graphics).unwrap().is_empty());
                } else {
                    assert_eq!(upload.copies(ds, graphics).unwrap_err(), "image_map_depth_stencil_copy_queue");
                }
            }
            for (copy, (aspect, layer)) in copies.iter().zip(want) {
                let sub = copy.image_subresource;
                assert_eq!((sub.aspect_mask, sub.base_array_layer, sub.mip_level, sub.layer_count), (aspect, layer, 0, 1));
                assert_eq!((copy.image_extent.width, copy.image_extent.height, copy.image_extent.depth), (64, 64, 1));
                let start = copy.buffer_offset as usize;
                if aspect == ds {
                    assert!(upload.bytes[start..start + 64 * 64 * 4].chunks_exact(4).all(|v| v == 0.25f32.to_le_bytes()));
                } else {
                    let value = if layer == 0 { 17 } else { 73 };
                    assert!(upload.bytes[start..start + 64 * 64].iter().all(|&v| v == value));
                }
            }
        }
    }

    #[test]
    fn depthslice_sparse_remap_keeps_color_and_guards_a_standalone_stencil_copy() {
        let upload = RemapUpload {
            primary: vec![Region { mip: 0, layer: 1, buffer_offset: 4, width: 4, height: 4, depth: 1 }],
            ..Default::default()
        };
        let color = vk::ImageAspectFlags::COLOR;
        let stencil = vk::ImageAspectFlags::STENCIL;
        for graphics in [false, true] {
            let copies = upload.copies(color, graphics).unwrap();
            assert_eq!(copies.len(), 1);
            assert_eq!(copies[0].image_subresource.aspect_mask, color);
            assert_eq!(copies[0].image_subresource.base_array_layer, 1);
            assert_eq!(copies[0].buffer_offset, 4);
        }
        assert_eq!(upload.copies(stencil, false).unwrap_err(), "image_map_depth_stencil_copy_queue");
        assert_eq!(upload.copies(stencil, true).unwrap()[0].image_subresource.aspect_mask, stencil);
    }

    /// The summary an apply leaves: what was taken, what the dense phase met (also from a failed job), the images left not current (the first
    /// `NOT_CURRENT_NAMED` named, each once, all counted), the error; `begin` clears it and a take empties it.
    #[test]
    fn wq_the_map_applied_summary_counts_what_was_met_and_names_the_images_not_current() {
        use super::super::dense::Applied;
        begin_map_applied();
        assert_eq!(take_map_applied(), MapApplied::default(), "nothing was applied");
        note_map_work(3, 2);
        note_dense_applied(Applied { images: 2, zeroed: 1, refilled: 4 });
        note_dense_applied(Applied { images: 1, zeroed: 1, refilled: 4 });
        let many = NOT_CURRENT_NAMED as u64 + 3;
        for n in 1..=many {
            note_not_current(0x1000 * n);
        }
        note_not_current(0x1000);
        note_map_failed(Some(name::IMAGE_UPLOAD));
        let summary = take_map_applied();
        assert_eq!((summary.events, summary.changes, summary.dense_met, summary.zeroed, summary.refilled), (3, 2, 3, 2, 8));
        assert_eq!(summary.not_current_total as u64, many + 1, "every image is counted, the repeated one too");
        assert_eq!(summary.not_current, (1..=NOT_CURRENT_NAMED as u64).map(|n| 0x1000 * n).collect::<Vec<_>>(), "the first ones are named, each once");
        let text = summary.text();
        assert!(text.starts_with(&format!("dense_met=3 zeroed=2 refilled=8 ok=false failed={} not_current={} [0x1000,0x2000,", name::IMAGE_UPLOAD, many + 1)), "{text}");
        assert_eq!(take_map_applied(), MapApplied::default(), "a take empties it");
        note_not_current(0x9000);
        begin_map_applied();
        assert_eq!(take_map_applied(), MapApplied::default(), "an apply begins with a clean summary");
        // An apply that finished says so, and names nobody.
        note_map_work(1, 0);
        note_map_failed(None);
        assert_eq!(take_map_applied().text(), "dense_met=0 zeroed=0 refilled=0 ok=true");
    }

    /// An error in the dense phase leaves the sparse phase applied (each phase runs on its own work). The dense image whose job did not finish is refused by
    /// its own name and retired (its next bind makes it again from the arena), named in the summary, and the apply's error is the dense phase's. The sparse
    /// image the game unmapped a unit of is not touched: its record follows the change.
    #[test]
    fn wq_a_failed_dense_phase_leaves_the_sparse_phase_applied_and_names_the_dense_image() {
        use ash::vk::Handle;
        use crate::gpu::native_frame::issue::seam::fakes::{HoleList, NoteRecorder};
        use crate::gpu::vk::test_failure::{Call, with_failures};
        use std::sync::Arc;

        let _device = crate::mem::test_state::DEVICE.lock();
        crate::gpu::vk::init().expect("Vulkan for the real map transfer allocation path");
        let mut store = NativeImages::<WithImageWhatIf<NoDiag>>::with_diagnostics();
        store.contents.ledger.diagnostics.what_if(|visits| visits.staging_fixture());
        let pending = Arc::new(PendingMaps::default());
        store.sparse.pending = Some(pending.clone());
        const DENSE: u64 = 0x30_0000;
        let desc = SurfaceDesc { sw_mode: 24, format: 56, width: 128, height: 128, levels: 1, slices: 1, linear_pitch: None };
        let layout = NativeLayout::for_game(&desc).unwrap();
        let (dense_end, sparse_base) = (DENSE + layout.slice_size, DENSE + layout.slice_size);
        let arena = OneRun { base: DENSE, bytes: vec![0x7f; 2 * layout.slice_size as usize], save_holes: vec![] };
        let mut rec = NoteRecorder::default();
        let mut holes = HoleList::default();
        let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        let entry_at = |base: u64| {
            let mut e = super::super::super::alias::tests::entry(base, layout.clone(), 1, 1, Made::Texture);
            e.width = desc.width;
            e.height = desc.height;
            e
        };
        let mut dense = entry_at(DENSE);
        dense.dense = Some(super::super::dense::Dense {
            fallback: name::PRT_SPARSE_UNSUPPORTED, base: DENSE, slice: layout.slice_size, layers: 1, lo: 0,
            hi: layout.slice_size, view: None, mips: 0..1, spans: vec![(DENSE, dense_end)], depth_runs: None,
        });
        store.active.surfaces.insert(DENSE, dense);
        let id = super::super::SparseId(3);
        let image = vk::Image::from_raw(5);
        let part = Part::Unit(Unit { layer: 0, level: 0, block: None, slab: 0 });
        let fs = FormatSparse { granularity: [128, 128, 1], flags: vk::SparseImageFormatFlags::empty(),
            first_tail_lod: 1, tail_size: 0, tail_offset: 0, tail_stride: 0 };
        let mut sparse = entry_at(sparse_base);
        sparse.sparse = Some(id);
        sparse.image = image;
        store.active.surfaces.insert(sparse_base, sparse);
        store.sparse.insert(id, make::SparseRecord {
            image, fs, block_bytes: 65536, memory_type_bits: 1, levels: 1, layers: 1, compressed: false,
            block_mode: false, geom: units::LevelGeom::of(&layout), extra: Default::default(), stencil: None,
            units: vec![(part, Residency::Resident)], mask: units::LevelMask::of(&[], 1, 1, &fs), view: None,
        });
        let event = super::super::MapEvent { map_gen: 7, start: DENSE, end: dense_end };
        let change = ImageChange {
            id, image, mapped: vec![], unmapped: vec![part], tails: vec![], bind_value: 7, depth: vec![], generation: 7,
            depth_tracked: false, refusal: None,
        };
        pending.push(vec![event], vec![change]);
        let fault = Call::HostBuffer(vk::BufferUsageFlags::TRANSFER_SRC);
        assert_eq!(with_failures(&[fault], || store.apply_map_work(&mut io)), Err(name::IMAGE_UPLOAD));
        assert!(!store.active.surfaces.contains_key(&DENSE), "the dense image whose job did not finish is retired by its own name");
        assert!(store.active.surfaces.contains_key(&sparse_base), "the sparse image is not touched");
        assert!(matches!(store.sparse.records[&id].units[0].1, Residency::NonResident), "the sparse phase was applied");
        let summary = take_map_applied();
        assert_eq!((summary.events, summary.changes, summary.dense_met), (1, 1, 1));
        assert_eq!((summary.not_current.clone(), summary.failed), (vec![DENSE], Some(name::IMAGE_UPLOAD)));
        assert!(summary.text().contains("not_current=1 [0x300000]"), "{}", summary.text());
        assert!(!pending.waiting());
        store.active.surfaces.clear();
        store.sparse.take(id);
    }
}
