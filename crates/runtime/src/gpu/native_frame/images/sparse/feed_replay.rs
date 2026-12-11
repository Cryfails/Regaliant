//! Saved map evidence for WhatIf. This path only reports predicates: no guest mappings or Vulkan bindings are changed.

use crate::gpu::native_frame::{
    compute::GuestRange,
    file_host::{Meta, Save},
    issue::allwhy::what_if::{
        On, Policy, Scope,
        wifimg::{
            Rule,
            fence::{self as wf, MapCase, MapChecks, Predicate},
        },
    },
    savefmt::{MapPlane, PlaneChange},
};
use crate::mem::{self, BackingMapping, MapChange, MapOperation, MapRec, VmaKind};
use ash::vk;
use rdna::seal::{Evaluation, Input, Occurrence, Off, Provenance, RowKey, Run};
use std::{cell::{Cell, RefCell}, collections::{BTreeMap, BTreeSet}, sync::Arc};

use super::{Feed, UnitMap};
use super::super::{Part, Residency, SparseId};

#[path = "feed_replay/saved_planes.rs"]
mod saved_planes;
use saved_planes::{CommandJoin, PlaneSource, Residual, SavedPlaneIndex, SavedPlaneKey};

type Span = (u64, u64);

const BACKING_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg",
    owner: "images/sparse/feed_replay.rs::backing_checks",
    check: "image.sparse.replay_backing",
    part: "0|1|2|3|4|5",
    prerequisite: "generation, clipped range, plane and direct backing",
};

const ALIAS_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg",
    owner: "images/sparse/feed_replay.rs::alias_checks",
    check: "image.sparse.replay_alias",
    part: "0|1|2|3|4|5",
    prerequisite: "physical overlap of distinct guest planes",
};

const RESIDENCY_ROW: RowKey<'static> = RowKey {
    family: "wifimg",
    owner: "images/sparse/feed_replay.rs::residency_checks",
    check: "image.sparse.replay_residency",
    part: "0|1|2|3|4",
    prerequisite: "full, empty or mixed residency of a sparse unit",
};

const DENSE_ROW: RowKey<'static> = RowKey {
    family: "wifimg",
    owner: "images/sparse/feed_replay.rs::dense_checks",
    check: "image.sparse.replay_dense_layer",
    part: "0|1|2|3|4|5",
    prerequisite: "whether a held dense layer needs zeroing or refill",
};

#[cfg(test)]
#[path = "feed_replay/fiximgc_witnesses.rs"]
pub(crate) mod fiximgc_witnesses;

#[derive(Default)]
struct MapEvidence {
    run: Option<Run>,
    ordinal: Cell<u64>,
}

impl MapEvidence {
    fn exact<'a>(&self, scope: &'a mut Scope, row: RowKey<'static>, generation: u64, facts: &'static str) -> Option<Evaluation<'a, On>> {
        let run = self.run?;
        let ordinal = self.ordinal.get();
        self.ordinal.set(ordinal.checked_add(1).expect("map evidence sequence exhausted"));
        Some(Evaluation::<On>::begin(On::seal_batch(scope), || Input {
            row, scenario: "map_replay", class: "captured_mapping_operands",
            occurrence: Occurrence { command: generation, version: ordinal, generation },
            run, provenance: Provenance::Exact { facts }, device_offer: 0,
            specialization: "kernel map and allocation predicates",
        }))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Plane {
    start: u64,
    end: u64,
    image: u64,
    aspect: u32,
}

#[derive(Default)]
pub(in crate::gpu::native_frame) struct ReplayPlanes {
    // A frame-start carried plane is known to exist before each event in the frame.
    // A replay-created plane has an unknown point on the guest's map clock until
    // its declaration can be joined to a captured registration.
    by_start: BTreeMap<u64, BTreeMap<Plane, bool>>,
    max_len: u64,
    residency: BTreeMap<u64, Vec<Vec<Span>>>,
    dense: BTreeMap<u64, super::super::dense::Dense>,
    copy_samples: BTreeMap<u64, u32>,
    // Only images the replay actually made sparse can enter the feed census.
    // The plane index above also contains candidates with unproved lifetimes.
    census: RefCell<Feed>,
}

impl ReplayPlanes {
    fn register(
        &mut self,
        image: u64,
        aspect: vk::ImageAspectFlags,
        range: GuestRange,
        carried: bool,
    ) {
        if let Some(end) = range
            .base
            .checked_add(range.len)
            .filter(|&end| end > range.base)
        {
            self.max_len = self.max_len.max(range.len);
            let plane = Plane {
                start: range.base,
                end,
                image,
                aspect: aspect.as_raw(),
            };
            let known_at_start = self
                .by_start
                .entry(range.base)
                .or_default()
                .entry(plane)
                .or_default();
            *known_at_start |= carried;
        }
    }

    pub(in crate::gpu::native_frame::images) fn register_image(
        &mut self,
        image: u64,
        aspect: vk::ImageAspectFlags,
        primary: GuestRange,
        stencil: Option<GuestRange>,
        htile: Option<GuestRange>,
    ) {
        self.register_image_at(image, aspect, primary, stencil, htile, false);
    }

    fn register_image_at(
        &mut self,
        image: u64,
        aspect: vk::ImageAspectFlags,
        primary: GuestRange,
        stencil: Option<GuestRange>,
        htile: Option<GuestRange>,
        carried: bool,
    ) {
        let primary_aspect = if aspect.contains(vk::ImageAspectFlags::DEPTH) {
            vk::ImageAspectFlags::DEPTH
        } else {
            aspect
        };
        self.register(image, primary_aspect, primary, carried);
        if let Some(stencil) = stencil {
            self.register(image, vk::ImageAspectFlags::STENCIL, stencil, carried);
        }
        if let Some(htile) = htile {
            self.register(image, vk::ImageAspectFlags::METADATA, htile, carried);
        }
    }

    pub(in crate::gpu::native_frame::images) fn register_carried(
        &mut self,
        base: u64,
        entry: &crate::gpu::native_frame::images::Entry,
    ) {
        if let Some((base_in_guest, len)) = entry.range {
            let range = |(base, len)| GuestRange { base, len };
            self.register_image_at(
                base,
                entry.aspect,
                range((base_in_guest, len)),
                entry.stencil.map(range),
                entry.metadata_range().map(range),
                true,
            );
        }
        if entry.sparse.is_some() || entry.dense.is_some() {
            self.register_copy_samples(base, entry.samples);
        }
        if let Some(dense) = &entry.dense {
            self.register_dense(dense);
        }
    }

    pub(in crate::gpu::native_frame::images) fn register_copy_samples(
        &mut self,
        base: u64,
        samples: u32,
    ) {
        self.copy_samples.insert(base, samples);
    }

    pub(in crate::gpu::native_frame::images) fn register_units(
        &mut self,
        base: u64,
        ranges: impl Iterator<Item = Vec<Span>>,
    ) {
        self.residency
            .entry(base)
            .or_default()
            .extend(ranges.filter(|parts| !parts.is_empty()));
    }

    pub(in crate::gpu::native_frame::images) fn register_dense(
        &mut self,
        dense: &super::super::dense::Dense,
    ) {
        self.dense.insert(dense.base, dense.clone());
    }

    pub(in crate::gpu::native_frame::images::sparse) fn register_feed(
        &mut self, id: SparseId, image: vk::Image, primary: GuestRange, extra: [Option<GuestRange>; 2],
        map: Box<dyn UnitMap + Send>, units: &[(Part, Residency)],
    ) {
        let spans: Vec<_> = std::iter::once(primary).chain(extra.into_iter().flatten())
            .map(|range| (range.base, range.base + range.len)).collect();
        // The saved feed never follows the kernel log, so its live cursor starts at zero.
        self.census.get_mut().register_planes(id, image, &spans, map, units.to_vec(), 0);
    }

    pub(in crate::gpu::native_frame::images::sparse) fn unregister_feed(&mut self, id: SparseId) {
        self.census.get_mut().unregister(id);
    }

    fn count_feed_changes(&self, meta: &Meta, frame: usize, run: Run, scope: &mut Scope) -> u64 {
        self.census.borrow_mut().replay_changes_with::<On>(&meta.mapchg[frame], On::seal_batch(scope), run)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mapping {
    Unknown {
        generation: u64,
        prot: Option<u32>,
    },
    Gap,
    Mapped {
        kind: VmaKind,
        prot: u32,
        physical: Option<u64>,
    },
}

impl Mapping {
    fn unknown(self) -> Option<u64> {
        match self {
            Self::Unknown { generation, .. } => Some(generation),
            _ => None,
        }
    }

    fn shifted(self, offset: u64) -> Self {
        match self {
            Self::Mapped {
                kind,
                prot,
                physical,
            } => Self::Mapped {
                kind,
                prot,
                physical: physical.and_then(|base| base.checked_add(offset)),
            },
            _ => self,
        }
    }

    fn from_row(row: &MapRec) -> Self {
        VmaKind::from_code(row.kind).map_or(
            Self::Unknown {
                generation: 0,
                prot: None,
            },
            |kind| Self::Mapped {
                kind,
                prot: row.prot,
                physical: (kind == VmaKind::Direct).then_some(row.phys),
            },
        )
    }

    fn with_prot(self, prot: u32) -> Self {
        match self {
            Self::Mapped { kind, physical, .. } if kind != VmaKind::Reserved => Self::Mapped {
                kind,
                prot,
                physical,
            },
            Self::Unknown { generation, .. } => Self::Unknown {
                generation,
                prot: Some(prot),
            },
            _ => self,
        }
    }

    fn nonresident(self) -> bool {
        matches!(
            self,
            Self::Gap
                | Self::Mapped {
                    kind: VmaKind::Reserved,
                    ..
                }
                | Self::Mapped { prot: 0, .. }
                | Self::Unknown { prot: Some(0), .. }
        )
    }

    fn residency_unknown(self) -> bool {
        matches!(
            self,
            Self::Unknown {
                prot: None | Some(1..=u32::MAX),
                ..
            }
        )
    }

    fn compatible_with(self, observed: Self, offset: u64) -> bool {
        match (self, observed) {
            (Self::Unknown { prot: None, .. }, _) => true,
            (
                Self::Unknown { .. },
                Self::Gap
                | Self::Mapped {
                    kind: VmaKind::Reserved,
                    ..
                },
            ) => true,
            (
                Self::Unknown {
                    prot: Some(expected),
                    ..
                },
                Self::Mapped { prot, .. },
            ) => expected == prot,
            _ => self.shifted(offset) == observed,
        }
    }

    fn physical(self, len: u64) -> Option<Span> {
        match self {
            Self::Mapped {
                kind: VmaKind::Direct,
                physical: Some(start),
                ..
            } => Some((start, start.checked_add(len)?)),
            _ => None,
        }
    }

    fn physical_is_known(self, len: u64) -> bool {
        match self {
            Self::Unknown { .. } => false,
            Self::Mapped { kind: VmaKind::Direct, .. } => self.physical(len).is_some(),
            Self::Mapped { .. } | Self::Gap => true,
        }
    }

    fn backing(self, end: u64) -> Option<BackingMapping> {
        match self {
            Self::Mapped {
                kind,
                prot,
                physical,
            } => Some(BackingMapping {
                kind,
                prot,
                physical,
                end,
            }),
            Self::Gap => None,
            Self::Unknown { .. } => unreachable!("the unknown mapping has its own partition"),
        }
    }
}

/// With no complete hold, even a gap in the table remains unknown. An explicit
/// map or unmap can prove an interval again, independent of preceding events.
#[derive(Clone)]
struct MappingTable {
    rows: BTreeMap<u64, (u64, Mapping)>,
    absent: Mapping,
}

impl MappingTable {
    fn from_hold(rows: Option<&[MapRec]>) -> Self {
        let empty = BTreeMap::new();
        match rows {
            Some(rows) => Self {
                rows: rows
                    .iter()
                    .map(|r| (r.start, (r.end(), Mapping::from_row(r))))
                    .collect(),
                absent: Mapping::Gap,
            },
            None => Self {
                rows: empty,
                absent: Mapping::Unknown {
                    generation: 0,
                    prot: None,
                },
            },
        }
    }

    fn at(&self, start: u64, limit: u64) -> (u64, Mapping) {
        if let Some((&base, &(end, mapping))) = self
            .rows
            .range(..=start)
            .next_back()
            .filter(|(_, (end, _))| start < *end)
        {
            return (end.min(limit), mapping.shifted(start - base));
        }
        let end = self
            .rows
            .range((std::ops::Bound::Excluded(start), std::ops::Bound::Unbounded))
            .next()
            .map_or(limit, |(&next, _)| next.min(limit));
        (end, self.absent)
    }

    fn segments(&self, (mut start, end): Span) -> impl Iterator<Item = (Span, Mapping)> + '_ {
        std::iter::from_fn(move || {
            if start >= end {
                return None;
            }
            let (next, mapping) = self.at(start, end);
            let segment = ((start, next), mapping);
            start = next;
            Some(segment)
        })
    }

    fn split_at(&mut self, at: u64) {
        if let Some((&base, &(end, mapping))) = self
            .rows
            .range(..at)
            .next_back()
            .filter(|(_, (end, _))| at < *end)
        {
            self.rows.insert(base, (at, mapping));
            self.rows.insert(at, (end, mapping.shifted(at - base)));
        }
    }

    fn cover(&mut self, start: u64, end: u64, mapping: Mapping) {
        self.split_at(start);
        self.split_at(end);
        let remove: Vec<_> = self.rows.range(start..end).map(|(&base, _)| base).collect();
        for base in remove {
            self.rows.remove(&base);
        }
        if mapping != self.absent {
            self.rows.insert(start, (end, mapping));
        }
    }

    fn apply(&mut self, change: MapChange) {
        let MapChange {
            start,
            end,
            operation,
            ..
        } = change;
        match operation {
            None => self.cover(
                start,
                end,
                Mapping::Unknown {
                    generation: change.generation,
                    prot: None,
                },
            ),
            Some(MapOperation::Map {
                kind,
                prot,
                physical,
            }) => self.cover(
                start,
                end,
                Mapping::Mapped {
                    kind,
                    prot,
                    physical,
                },
            ),
            Some(MapOperation::Unmap) => self.cover(start, end, Mapping::Gap),
            Some(MapOperation::Protect { prot, end }) => {
                let protected: Vec<_> = self
                    .segments((start, end))
                    .map(|(span, mapping)| (span, mapping.with_prot(prot)))
                    .collect();
                for ((start, end), mapping) in protected {
                    self.cover(start, end, mapping);
                }
            }
            Some(MapOperation::HostWrite | MapOperation::ProtectBegin) => (),
        }
    }

    /// Compare the entire table, including gaps, against independent hold
    /// evidence. Only the bits still unknown after applying the log are free.
    fn agrees_with(&self, exact: &Self) -> bool {
        self.segments((0, u64::MAX))
            .all(|((start, end), expected)| {
                exact
                    .segments((start, end))
                    .all(|((lo, _), observed)| expected.compatible_with(observed, lo - start))
            })
    }
}

#[derive(Default)]
struct MapCounts {
    replay_units: u64,
    exact: usize,
    domain: usize,
    passes: usize,
    fails: usize,
    depends: usize,
    cross_checked: usize,
    conflicts: usize,
    planes: BTreeMap<SavedPlaneKey, SavedPlaneCounts>,
    unindexed_events: usize,
    extent_matches: usize,
    command_extents: usize,
    command_joins: CommandJoinCounts,
    registration_absences: Vec<crate::seal_audit::AbsentInputProof<'static>>,
    residuals: BTreeMap<Residual, usize>,
    input_gaps: BTreeMap<Residual, usize>,
}

#[derive(Default, Debug, PartialEq, Eq)]
struct CommandJoinCounts {
    exact: BTreeMap<SavedPlaneKey, usize>,
    depends: BTreeMap<Residual, usize>,
    residual: BTreeMap<Residual, usize>,
}

impl CommandJoinCounts {
    fn note(&mut self, join: CommandJoin) {
        match join {
            CommandJoin::Exact(lifetime) => *self.exact.entry(lifetime).or_default() += 1,
            CommandJoin::Depends(reason) => *self.depends.entry(reason).or_default() += 1,
            CommandJoin::Residual(reason) => *self.residual.entry(reason).or_default() += 1,
        }
    }
}

#[derive(Default, Debug, PartialEq, Eq)]
struct SavedPlaneCounts {
    exact: usize,
    depends: usize,
    residual: usize,
}

fn record_case(
    scope: &mut Scope,
    rule: Rule,
    generation: u64,
    range: Span,
    plane: Option<Plane>,
    predicate: Predicate,
    backing: Option<u64>,
    reason: Option<&'static str>,
) {
    for (part, value) in [
        Some(generation),
        Some(range.0),
        Some(range.1),
        plane.map(|p| p.image),
        plane.map(|p| u64::from(p.aspect)),
        backing,
    ]
    .into_iter()
    .enumerate()
    {
        if value.is_some() {
            scope.native_image_ring(None, rule, part as u8, predicate, value, reason);
        }
    }
}

fn check_backing(
    range: Span,
    mapping: impl FnMut(u64) -> Option<BackingMapping>,
    allocated: bool,
    evaluation: Option<Evaluation<'_, On>>,
) -> wf::MapDecision {
    let check = if let Some(mut evaluation) = evaluation {
        // Saves omit allocation lifetime/exposure. Only a known rejection
        // before that lookup consumes an exactly observed mapping decision.
        let asked_allocation = Cell::new(false);
        mem::check_direct_backing(&mut evaluation, range.0, range.1, mapping, |_, _| {
            asked_allocation.set(true);
            allocated.then_some((1, 0))
        }, |_| !asked_allocation.get())
    } else {
        mem::check_direct_backing(&mut Evaluation::<Off>::off(), range.0, range.1, mapping,
            |_, _| allocated.then_some((1, 0)), |_| true)
    };
    wf::backing_decision(check)
}

fn alias_decision(first: &[Span], second: &[Span]) -> wf::MapDecision {
    let check = mem::direct_physical_alias(
        first.iter().copied(),
        || second.iter().copied().map(|span| ((), span)),
    );
    wf::alias_decision(check)
}

/// A passing completion requires a nonzero-protection Direct run at every
/// byte, one affine physical offset across all segments, and one allocation
/// lifetime/exposure across that run. A known Direct segment pins the only
/// possible base; with no known segment any fitting base is equivalent.
/// If that completion fails, all completions fail. If it succeeds, a gap in
/// an opaque segment or an unproved allocation supplies the failing class.
/// This partitions the predicate's boolean result, independent of the number
/// of VMAs or allocation boundaries omitted by an older save.
fn backing_checks(
    table: &MappingTable,
    change: MapChange,
    range: Span,
    plane: Option<Plane>,
    evidence: &MapEvidence,
    scope: &mut Scope,
) -> bool {
    let opaque = table
        .segments(range)
        .any(|(_, mapping)| mapping.unknown().is_some());
    let first_direct = table
        .segments(range)
        .find_map(|((lo, hi), mapping)| mapping.physical(hi - lo).map(|(start, _)| (lo, start)));
    let base = first_direct.map_or(Some(0), |(lo, start)| start.checked_sub(lo - range.0));
    let completion = |at| {
        let (end, mapping) = table.at(at, range.1);
        match mapping {
            Mapping::Unknown { prot, .. } => Some(BackingMapping {
                kind: VmaKind::Direct,
                prot: prot.unwrap_or(mem::PROT_GPU_READ),
                physical: base.and_then(|base| base.checked_add(at - range.0)),
                end,
            }),
            known => known.backing(end),
        }
    };
    let witnessed_mapping = table.segments(range).all(|((lo, hi), mapping)| mapping.physical_is_known(hi - lo));
    let evaluation = if !witnessed_mapping { None } else {
        evidence.exact(scope, BACKING_ROW, change.generation, "saved map hold and replayed map operations")
    };
    let best = check_backing(range, completion, true, evaluation);
    let depends = best.reason().is_none();
    let (predicate, reason) = if opaque || depends {
        let mut checks = MapChecks::default();
        checks.add(best);
        if depends {
            checks.add(check_backing(range, completion, false, None));
            if opaque {
                checks.add(check_backing(
                    range,
                    |at| {
                        let (end, mapping) = table.at(at, range.1);
                        if mapping.unknown().is_some() {
                            None
                        } else {
                            mapping.backing(end)
                        }
                    },
                    false, None,
                ));
            }
        }
        let missing = if opaque {
            wf::MAP_LOG_RESIDUAL
        } else {
            "saved_direct_allocation_lifetime"
        };
        (
            Predicate::ReplayDomain(wf::REPLAY_BACKING, checks),
            Some(missing),
        )
    } else {
        (Predicate::ReplayDecision(best), best.reason())
    };
    let observed_base = first_direct
        .filter(|&(lo, _)| lo == range.0)
        .map(|(_, physical)| physical);
    record_case(
        scope,
        wf::REPLAY_BACKING,
        change.generation,
        range,
        plane,
        predicate,
        observed_base,
        reason,
    );
    depends
}

fn intersect(a: Span, b: Span) -> Option<Span> {
    let (lo, hi) = (a.0.max(b.0), a.1.min(b.1));
    (lo < hi).then_some((lo, hi))
}

fn physical_runs(table: &MappingTable, range: Span) -> Vec<Span> {
    table
        .segments(range)
        .filter_map(|((lo, hi), m)| m.physical(hi - lo))
        .collect()
}

/// The direct-backing predicate cannot distinguish offsets of otherwise
/// identical mappings. Retain the candidate identities for any clipped
/// frame-start backing that the range can keep or can map again.
fn note_frame_start_backings(
    table: &MappingTable,
    history: &ResidencyDomain,
    change: MapChange,
    range: Span,
    plane: Option<Plane>,
    scope: &mut Scope,
) {
    for (span, before) in history.anchor.segments(range) {
        if before.physical(span.1 - span.0).is_none() {
            continue;
        }
        for ((lo, hi), after) in table.segments(span) {
            let Mapping::Unknown { prot, .. } = after else {
                continue;
            };
            let before = before.shifted(lo - span.0);
            let mapping = prot.map_or(before, |prot| before.with_prot(prot));
            let mut checks = MapChecks::default();
            checks.add(check_backing((lo, hi), |_| mapping.backing(hi), true, None));
            checks.add(check_backing((lo, hi), |_| mapping.backing(hi), false, None));
            record_case(
                scope,
                wf::REPLAY_BACKING,
                change.generation,
                (lo, hi),
                plane,
                Predicate::ReplayDomain(wf::REPLAY_BACKING, checks),
                mapping.physical(hi - lo).map(|p| p.0),
                Some("candidate_frame_start_backing"),
            );
        }
    }
}

/// Partition candidate offsets by their actual physical overlap with each
/// partner. The two classes cover offsets that land in a partner and offsets
/// that miss it (including no direct mapping). An unchanged legacy result
/// may retain aliasing already present at the hold.
fn alias_checks(
    table: &MappingTable,
    history: &ResidencyDomain,
    change: MapChange,
    plane: Plane,
    other: Plane,
    evidence: &MapEvidence,
    scope: &mut Scope,
) -> bool {
    let Some(subject) = intersect((plane.start, plane.end), (change.start, change.end)) else {
        return false;
    };
    let partner = (other.start, other.end);
    let subject_runs = physical_runs(table, subject);
    let other_runs = physical_runs(table, partner);
    let unknown = |range| {
        table
            .segments(range)
            .filter_map(|(_, m)| m.unknown())
            .collect::<BTreeSet<_>>()
    };
    let subject_unknown = unknown(subject);
    let partner_unknown = unknown(partner);
    if subject_unknown.is_empty() && partner_unknown.is_empty() {
        let both_known = [subject, partner].into_iter().all(|range| table.segments(range)
            .all(|((lo, hi), mapping)| mapping.physical_is_known(hi - lo)));
        let decision = match if both_known {
            evidence.exact(scope, ALIAS_ROW, change.generation, "saved current physical runs for both registered plane spans")
        } else { None } {
            Some(mut evaluation) => wf::alias_decision(mem::check_direct_physical_alias(&mut evaluation,
                subject_runs.iter().copied(), || other_runs.iter().copied().map(|span| ((), span)))),
            None => alias_decision(&subject_runs, &other_runs),
        };
        record_case(
            scope,
            wf::REPLAY_ALIAS,
            change.generation,
            subject,
            Some(plane),
            Predicate::ReplayDecision(decision),
            Some(other.image),
            decision.reason(),
        );
        return false;
    }
    let mut domain = MapChecks::default();
    domain.add(alias_decision(&subject_runs, &other_runs));

    // Each surviving mapped partner has its own actual range. An opaque
    // replacement can target that backing, wherever its physical start was.
    if !subject_unknown.is_empty() {
        for &candidate in &other_runs {
            let decision = alias_decision(&[candidate], &other_runs);
            domain.add(decision);
            let mut candidate_result = MapChecks::default();
            candidate_result.add(decision);
            record_case(
                scope,
                wf::REPLAY_ALIAS,
                change.generation,
                subject,
                Some(plane),
                Predicate::ReplayDomain(wf::REPLAY_ALIAS, candidate_result),
                Some(candidate.0),
                Some("candidate_physical_backing_of_partner_plane"),
            );
        }
    }
    if !partner_unknown.is_empty() {
        for &candidate in &subject_runs {
            domain.add(alias_decision(&subject_runs, &[candidate]));
        }
    }
    if !subject_unknown.is_empty() && !partner_unknown.is_empty() {
        let initial_first = physical_runs(&history.anchor, subject);
        let initial_second = physical_runs(&history.anchor, partner);
        domain.add(alias_decision(&initial_first, &initial_second));
        // Two distinct updates may name the same backing. One affine
        // direct mapping cannot make two disjoint offsets within it alias.
        let independent = subject_unknown
            .iter()
            .any(|first| partner_unknown.iter().any(|second| first != second))
            || history
                .changes
                .iter()
                .filter(|change| change.operation.is_none())
                .any(|change| {
                    let change_range = (change.start, change.end);
                    intersect(change_range, subject) != intersect(change_range, partner)
                        && (intersect(change_range, subject).is_none()
                            || intersect(change_range, partner).is_none())
                });
        if independent || intersect(subject, partner).is_some() {
            domain.add(alias_decision(&[(0, 1)], &[(0, 1)]));
        }
    }
    record_case(
        scope,
        wf::REPLAY_ALIAS,
        change.generation,
        subject,
        Some(plane),
        Predicate::ReplayDomain(wf::REPLAY_ALIAS, domain),
        Some(other.image),
        Some(wf::MAP_LOG_RESIDUAL),
    );
    domain.depends()
}

/// Availability orders absent/reserved, inaccessible, accessible. Mapping
/// replaces a range; protection leaves absent/reserved bytes absent. Those
/// transfers are monotone, so applying every opaque event as an unmap or as
/// an accessible map gives the two attainable extrema of every residency
/// check. Neither extreme invents a physical address for the backing audit.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Availability {
    Absent,
    Inaccessible,
    Accessible,
}

impl Availability {
    const ALL: [Self; 3] = [Self::Absent, Self::Inaccessible, Self::Accessible];

    fn of(mapping: Mapping) -> Option<Self> {
        match mapping {
            Mapping::Unknown { .. } => None,
            Mapping::Gap
            | Mapping::Mapped {
                kind: VmaKind::Reserved,
                ..
            } => Some(Self::Absent),
            Mapping::Mapped { prot: 0, .. } => Some(Self::Inaccessible),
            Mapping::Mapped { .. } => Some(Self::Accessible),
        }
    }

    fn protected(self, prot: u32) -> Self {
        if self == Self::Absent {
            Self::Absent
        } else if prot == 0 {
            Self::Inaccessible
        } else {
            Self::Accessible
        }
    }
}

struct ResidencyDomain {
    anchor: MappingTable,
    least: MappingTable,
    most: MappingTable,
    unchanged: MappingTable,
    changes: Vec<MapChange>,
}

impl ResidencyDomain {
    fn new(hold: Option<&[MapRec]>) -> Self {
        let anchor = MappingTable::from_hold(hold);
        let mut least = anchor.clone();
        let mut most = anchor.clone();
        if hold.is_none() {
            least.absent = Mapping::Gap;
            most.absent = Mapping::Gap;
            most.cover(
                crate::mem::GUEST_BASE,
                crate::mem::GUEST_END,
                Mapping::Mapped {
                    kind: VmaKind::Flexible,
                    prot: crate::mem::PROT_GPU_READ,
                    physical: None,
                },
            );
        }
        let unchanged = anchor.clone();
        Self {
            anchor,
            least,
            most,
            unchanged,
            changes: Vec::new(),
        }
    }

    fn apply(&mut self, event: MapChange) {
        self.changes.push(event);
        let least = event.operation.or(Some(MapOperation::Unmap));
        let most = event.operation.or(Some(MapOperation::Map {
            kind: VmaKind::Flexible,
            prot: crate::mem::PROT_GPU_READ,
            physical: None,
        }));
        self.least.apply(MapChange {
            operation: least,
            ..event
        });
        self.most.apply(MapChange {
            operation: most,
            ..event
        });
        self.unchanged.apply(MapChange {
            operation: event.operation.or(Some(MapOperation::HostWrite)),
            ..event
        });
    }

    /// When the two extrema are coherent and different, any cut must
    /// separate two positions. Test a representative at every held mapping
    /// boundary and logged range edge. Between these edges the input states
    /// and every transfer are identical. Checking pairs therefore covers the
    /// mixed class without enumerating complete page assignments.
    fn cut_pair(&self, ranges: &[Span]) -> Option<(u64, u64)> {
        let mut candidates = BTreeSet::new();
        for &range in ranges {
            candidates.extend(self.anchor.segments(range).map(|((lo, _), _)| lo));
            for change in &self.changes {
                let end = match change.operation {
                    Some(MapOperation::Protect { end, .. }) => end,
                    _ => change.end,
                };
                candidates.extend(
                    [change.start, end]
                        .into_iter()
                        .filter(|&point| range.0 < point && point < range.1),
                );
            }
        }
        let points: Vec<_> = candidates.into_iter().collect();
        for (i, &lo) in points.iter().enumerate() {
            for &hi in &points[i + 1..] {
                if let Some(pair) = self.cut_between(lo, hi) {
                    return Some(pair);
                }
            }
        }
        None
    }

    fn cut_between(&self, lo: u64, hi: u64) -> Option<(u64, u64)> {
        use Availability as A;
        let mut states = 0u16;
        let initial = |at| A::of(self.anchor.at(at, at + 1).1);
        let pair_bit = |left: A, right: A| 1 << (left as u16 * 3 + right as u16);
        for a in A::ALL {
            for b in A::ALL {
                if initial(lo).is_none_or(|known| a == known)
                    && initial(hi).is_none_or(|known| b == known)
                {
                    states |= pair_bit(a, b);
                }
            }
        }
        for change in &self.changes {
            let affects = |at| change.start <= at && at < change.end;
            let (left, right) = (affects(lo), affects(hi));
            if !left && !right {
                continue;
            }
            let mut next = 0;
            for a in A::ALL {
                for b in A::ALL {
                    if states & pair_bit(a, b) == 0 {
                        continue;
                    }
                    let mut via = |new_a, new_b| next |= pair_bit(new_a, new_b);
                    let mut replace =
                        |value| via(if left { value } else { a }, if right { value } else { b });
                    match change.operation {
                        None => {
                            for value in A::ALL {
                                replace(value);
                            }
                            via(a, b);
                            for prot in [0, crate::mem::PROT_GPU_READ] {
                                via(
                                    if left { a.protected(prot) } else { a },
                                    if right { b.protected(prot) } else { b },
                                );
                            }
                        }
                        Some(
                            MapOperation::Unmap
                            | MapOperation::Map {
                                kind: VmaKind::Reserved,
                                ..
                            },
                        ) => replace(A::Absent),
                        Some(MapOperation::Map { prot, .. }) => replace(if prot == 0 {
                            A::Inaccessible
                        } else {
                            A::Accessible
                        }),
                        Some(MapOperation::Protect { prot, end }) => {
                            via(
                                if left && lo < end {
                                    a.protected(prot)
                                } else {
                                    a
                                },
                                if right && hi < end {
                                    b.protected(prot)
                                } else {
                                    b
                                },
                            );
                        }
                        Some(MapOperation::ProtectBegin | MapOperation::HostWrite) => via(a, b),
                    }
                }
            }
            states = next;
        }
        for a in [A::Absent, A::Inaccessible] {
            if states & pair_bit(a, A::Accessible) != 0 {
                return Some((lo, hi));
            }
            if states & pair_bit(A::Accessible, a) != 0 {
                return Some((hi, lo));
            }
        }
        None
    }
}

fn nonresident_in(table: &MappingTable, ranges: &[Span]) -> Vec<Span> {
    super::merged_ranges(
        ranges
            .iter()
            .flat_map(|&range| table.segments(range))
            .filter_map(|(segment, mapping)| mapping.nonresident().then_some(segment)),
    )
}

fn residency_checks(
    table: &MappingTable,
    history: &ResidencyDomain,
    change: MapChange,
    apertures: &[Span],
    plane: Plane,
    ranges: &[Span],
    evidence: &MapEvidence,
    scope: &mut Scope,
) {
    // live_non_resident_spans asks about only the parts inside a PRT aperture.
    let within = super::merged_ranges(
        ranges
            .iter()
            .flat_map(|&range| apertures.iter().filter_map(move |&a| intersect(a, range))),
    );
    let range = ranges[0];
    let unknown = within.iter().any(|&r| {
        table
            .segments(r)
            .any(|(_, mapping)| mapping.unknown().is_some())
    });
    if !unknown {
        let spans = nonresident_in(table, &within);
        let decision = match evidence.exact(scope, RESIDENCY_ROW, change.generation, "known residency of captured unit ranges") {
            Some(mut evaluation) => wf::residency_decision(super::super::units::evaluate_state_of(
                &mut evaluation, &spans, 0, ranges,
            )),
            None => wf::replay_residency(&spans, ranges),
        };
        record_case(
            scope,
            wf::REPLAY_RESIDENCY,
            change.generation,
            range,
            Some(plane),
            Predicate::ReplayDecision(decision),
            None,
            decision.reason(),
        );
        return;
    }
    let mut domain = MapChecks::default();
    let least = wf::replay_residency(&nonresident_in(&history.least, &within), ranges);
    let most = wf::replay_residency(&nonresident_in(&history.most, &within), ranges);
    domain.add(least);
    domain.add(most);
    if least.case() == MapCase::NonResident
        && most.case() == MapCase::Resident
        && let Some((unmapped, _mapped)) = history.cut_pair(&within)
    {
        // Project the two reachable byte states onto state_of's mixed class.
        // Its branch reads only whether each class is present anywhere.
        domain.add(wf::replay_residency(&[(unmapped, unmapped + 1)], ranges));
    }
    record_case(
        scope,
        wf::REPLAY_RESIDENCY,
        change.generation,
        range,
        Some(plane),
        Predicate::ReplayDomain(wf::REPLAY_RESIDENCY, domain),
        None,
        Some(wf::MAP_LOG_RESIDUAL),
    );
}

struct DenseBefore {
    layer: u32,
    range: Span,
    within: Vec<Span>,
    known: Option<Vec<Span>>,
    witnesses: [Vec<Span>; 3],
}

fn dense_before(
    table: &MappingTable,
    history: &ResidencyDomain,
    event: Span,
    apertures: &[Span],
    dense: &BTreeMap<u64, super::super::dense::Dense>,
) -> BTreeMap<u64, Vec<DenseBefore>> {
    dense
        .iter()
        .filter_map(|(&image, dense)| {
            let full = dense.range();
            if intersect((full.base, full.base.saturating_add(full.len)), event).is_none() {
                return None;
            }
            let layers = (0..dense.layers)
                .filter_map(|layer| {
                    let range = dense.interval(layer);
                    intersect(range, event)?;
                    let within =
                        super::merged_ranges(apertures.iter().filter_map(|&a| intersect(a, range)));
                    let known = (!within
                        .iter()
                        .any(|&span| table.segments(span).any(|(_, m)| m.residency_unknown())))
                    .then(|| nonresident_in(table, &within));
                    let witnesses = [&history.least, &history.most, &history.unchanged]
                        .map(|view| nonresident_in(view, &within));
                    Some(DenseBefore {
                        layer,
                        range,
                        within,
                        known,
                        witnesses,
                    })
                })
                .collect();
            Some((image, layers))
        })
        .collect()
}

fn dense_checks(
    table: &MappingTable,
    history: &ResidencyDomain,
    change: MapChange,
    plane: Plane,
    before: &[DenseBefore],
    evidence: &MapEvidence,
    scope: &mut Scope,
) {
    for DenseBefore {
        layer,
        range,
        within,
        known,
        witnesses,
    } in before
    {
        let after = (!within
            .iter()
            .any(|&span| table.segments(span).any(|(_, m)| m.residency_unknown())))
        .then(|| nonresident_in(table, within));
        let (predicate, reason) = if let (Some(before), Some(after)) = (known, &after) {
            let decision = match evidence.exact(scope, DENSE_ROW, change.generation, "known before and after captured dense layer spans") {
                Some(mut evaluation) => wf::dense_decision(super::super::dense::evaluate_layer_action(
                    &mut evaluation, before, after, *range,
                )),
                None => wf::replay_dense(before, after, *range),
            };
            (Predicate::ReplayDecision(decision), decision.reason())
        } else {
            let mut checks = MapChecks::default();
            for (before, view) in
                witnesses
                    .iter()
                    .zip([&history.least, &history.most, &history.unchanged])
            {
                let before = known.as_ref().unwrap_or(before);
                let after = after
                    .clone()
                    .unwrap_or_else(|| nonresident_in(view, within));
                checks.add(wf::replay_dense(before, &after, *range));
            }
            if after.is_none() && change.operation.is_none() {
                // An opaque event may preserve the current guest map, even
                // when its earlier state was itself unrecorded.
                let before = known.as_ref().unwrap_or(&witnesses[0]);
                checks.add(wf::replay_dense(before, before, *range));
            }
            if after.is_none()
                && let Some(before) = known
                && (before.is_empty() || before == &[*range])
                && let Some((unmapped, _)) = history.cut_pair(within)
            {
                checks.add(wf::replay_dense(
                    before,
                    &[(unmapped, unmapped + 1)],
                    *range,
                ));
            }
            if checks.depends()
                || (known.is_some()
                    && after.is_none()
                    && known
                        .as_ref()
                        .is_some_and(|before| before.is_empty() || before == &[*range]))
            {
                (
                    Predicate::ReplayDomain(wf::REPLAY_DENSE, checks),
                    Some(wf::MAP_LOG_RESIDUAL),
                )
            } else {
                // Comparing equality of two already opaque/mixed states
                // needs their correlated old and new byte spans.
                (
                    Predicate::Missing("saved_dense_layer_previous_residency"),
                    Some(wf::MAP_LOG_RESIDUAL),
                )
            }
        };
        record_case(
            scope,
            wf::REPLAY_DENSE,
            change.generation,
            *range,
            Some(plane),
            predicate,
            Some(u64::from(*layer)),
            reason,
        );
    }
}

fn observe_map_changes(
    changes: &[MapChange],
    hold: Option<&[MapRec]>,
    exact_holds: &BTreeMap<u64, Vec<MapRec>>,
    apertures: &[Span],
    registrations: &[MapPlane],
    planes: &ReplayPlanes,
    saved: &SavedPlaneIndex,
    scope: &mut Scope,
) -> MapCounts {
    let mut counts = MapCounts { input_gaps: saved.gaps.clone(), ..MapCounts::default() };
    let mut holds_at_address = BTreeMap::new();
    for hold in registrations.iter().filter(|row| row.change == PlaneChange::Hold) {
        *holds_at_address.entry((hold.image, hold.aspect, hold.start)).or_insert(0usize) += 1;
    }
    let chronology = saved_planes::lifetimes(registrations, |observation| {
        // At the hold the maps and guest layout evidence share a clock.
        if observation.change == PlaneChange::Hold
            && holds_at_address.get(&(observation.image, observation.aspect, observation.start)) == Some(&1)
        {
            saved.hold_plane(observation)
        } else {
            None
        }
    });
    let mut by_address = BTreeMap::<_, Vec<_>>::new();
    for &lifetime in &chronology {
        by_address.entry(lifetime.key.address()).or_default().push(lifetime);
    }
    for &evidence in &saved.planes {
        if matches!(evidence.key.source, PlaneSource::Command { .. }) {
            counts.command_extents += usize::from(evidence.key.end.is_some());
            let at_address = by_address.get(&evidence.key.address()).map_or(&[][..], Vec::as_slice);
            let join = saved_planes::join_command(evidence, saved.clock, at_address);
            if let Some(proof) = saved.run.and_then(|run| join.absence(evidence, run)) {
                counts.registration_absences.push(proof);
            }
            counts.command_joins.note(join);
        }
    }
    if changes.is_empty() {
        return counts;
    }
    let mut table = MappingTable::from_hold(hold);
    let mut history = ResidencyDomain::new(hold);
    let map_evidence = MapEvidence { run: saved.run, ..MapEvidence::default() };
    let candidates: Vec<_> = planes.by_start.values().flatten()
        .filter(|(plane, _)| !by_address.contains_key(&(plane.image, plane.aspect, plane.start)))
        .map(|(&plane, &carried)| (plane, carried))
        .collect();
    // A joined command uses the chronology's existing plane checks. For an
    // undeclared plane, keep the conditional map-event overlap diagnostics.
    let saved_candidates: Vec<_> = saved.planes.iter()
        .filter(|p| !by_address.contains_key(&p.key.address()))
        .collect();
    for &change in changes {
        let event = (change.start, change.end);
        let dense_before = dense_before(&table, &history, event, apertures, &planes.dense);
        table.apply(change);
        history.apply(change);
        if let Some(hold) = exact_holds.get(&change.generation) {
            let exact = MappingTable::from_hold(Some(hold));
            counts.cross_checked += 1;
            if !table.agrees_with(&exact) {
                counts.conflicts += 1;
                record_case(
                    scope,
                    wf::REPLAY_BACKING,
                    change.generation,
                    event,
                    None,
                    Predicate::Missing("saved_native_map_hold_cross_check_failed"),
                    None,
                    None,
                );
            }
            table = exact;
            history = ResidencyDomain::new(Some(hold));
        }
        let domain = table.segments(event).any(|(_, m)| m.unknown().is_some());
        let event_checks = backing_checks(&table, change, event, None, &map_evidence, scope);
        if domain {
            note_frame_start_backings(&table, &history, change, event, None, scope);
            counts.domain += 1;
            if event_checks {
                counts.depends += 1
            } else {
                counts.fails += 1
            }
        } else {
            counts.exact += 1;
        }
        let mut checked_units = BTreeSet::new();
        let active_lifetimes: Vec<_> = chronology.iter()
            .filter(|lifetime| lifetime.possibly_contains(change.generation))
            .collect();
        let active: Vec<_> = active_lifetimes.iter()
            .filter(|lifetime| lifetime.contains(change.generation))
            .filter_map(|lifetime| lifetime.key.plane().map(|plane| (lifetime.key, plane)))
            .chain(candidates.iter().filter(|(_, carried)| *carried).map(|&(plane, _)| {
                (SavedPlaneKey::replay(plane), plane)
            }))
            .collect();
        let mut variant_counts = BTreeMap::<u64, usize>::new();
        for (_, plane) in &active {
            if plane.start == plane.image {
                *variant_counts.entry(plane.image).or_default() += 1;
            }
        }
        let distinct_geometry =
            |plane: Plane| variant_counts.get(&plane.image).copied().unwrap_or(0) <= 1;
        let mut indexed_event = false;
        let mut matched_extent = false;
        for lifetime in active_lifetimes {
            let key = lifetime.key;
            if key.possibly_touches(event) {
                if key.end.is_none() {
                    note_plane_residual(&mut counts, key, Residual::PlaneIdentity, scope);
                } else if !lifetime.contains(change.generation) {
                    matched_extent = true;
                    note_plane_residual(&mut counts, key, Residual::RetiredVariant, scope);
                }
            }
        }
        for &(plane, _) in candidates.iter().filter(|(_, carried)| !carried) {
            let key = SavedPlaneKey::replay(plane);
            if key.possibly_touches(event) {
                matched_extent = true;
                note_unjoined_plane(&mut counts, key, change.generation, scope);
            }
        }
        for evidence in &saved_candidates {
            let key = evidence.key;
            if !key.possibly_touches(event) {
                continue;
            }
            if let Some(reason) = evidence.missing {
                note_plane_residual(&mut counts, key, reason, scope);
            } else {
                // The extent intersects exactly. Membership is conditional
                // on where the registration and retirement fall on the map
                // clock. Within the frame these two orders cover all cases:
                // the event is outside the lifetime, or inside its interval.
                matched_extent = true;
                note_unjoined_plane(&mut counts, key, change.generation, scope);
            }
        }
        for &(key, plane) in &active {
            let Some(range) = intersect(event, (plane.start, plane.end)) else {
                continue;
            };
            indexed_event = true;
            matched_extent = true;
            let mut depends =
                backing_checks(&table, change, (plane.start, plane.end), Some(plane), &map_evidence, scope);
            if domain {
                note_frame_start_backings(&table, &history, change, range, Some(plane), scope);
            }
            for &(_, other) in &active {
                if other != plane {
                    depends |= alias_checks(&table, &history, change, plane, other, &map_evidence, scope);
                }
            }
            if distinct_geometry(plane)
                && planes.copy_samples.get(&plane.image) == Some(&1)
                && plane.aspect != vk::ImageAspectFlags::METADATA.as_raw()
                && table
                    .segments(range)
                    .any(|(_, m)| m.unknown().is_some() || !m.nonresident())
            {
                // Only report the upload branch conditional on remapping.
                // The saved map's generation supplies no consuming queue.
                let aspect = vk::ImageAspectFlags::from_raw(plane.aspect);
                for (graphics, class) in [(false, "transfer_without_graphics"), (true, "graphics")] {
                    let result = super::super::dense::check_map_copy_queue(aspect, graphics);
                    scope.image_shadows.partition(rdna::seal::PartitionVisit {
                        row: super::super::remap::REMAP_QUEUE_ROW, class,
                        kind: if result.is_ok() { "allowed" } else { "depth_stencil_requires_graphics" },
                    });
                }
            }
            let ambiguous_geometry = !distinct_geometry(plane)
                && apertures.iter().any(|&a| intersect(a, range).is_some());
            let mut missing_geometry = ambiguous_geometry;
            if ambiguous_geometry {
                record_case(
                    scope,
                    wf::REPLAY_RESIDENCY,
                    change.generation,
                    range,
                    Some(plane),
                    Predicate::Missing("saved_native_sparse_variant_geometry"),
                    None,
                    None,
                );
            } else if checked_units.insert(plane.image) {
                if let Some(dense) = dense_before.get(&plane.image) {
                    dense_checks(&table, &history, change, plane, dense, &map_evidence, scope);
                } else if let Some(units) = planes.residency.get(&plane.image) {
                    for unit in units
                        .iter()
                        .filter(|unit| unit.iter().any(|&span| intersect(span, event).is_some()))
                    {
                        residency_checks(&table, &history, change, apertures, plane, unit, &map_evidence, scope);
                    }
                } else if apertures.iter().any(|&a| intersect(a, range).is_some()) {
                    missing_geometry = true;
                    record_case(
                        scope,
                        wf::REPLAY_RESIDENCY,
                        change.generation,
                        range,
                        Some(plane),
                        Predicate::Missing("saved_native_sparse_unit_geometry"),
                        None,
                        None,
                    );
                }
            }
            if missing_geometry {
                counts.planes.entry(key).or_default().residual += 1;
                *counts.residuals.entry(Residual::SparseUnits).or_default() += 1;
            } else if depends || domain {
                counts.planes.entry(key).or_default().depends += 1;
            } else {
                counts.planes.entry(key).or_default().exact += 1;
            }
        }
        counts.unindexed_events += usize::from(!indexed_event);
        counts.extent_matches += usize::from(matched_extent);
        if !matched_extent {
            *counts.input_gaps.entry(Residual::PlaneIdentity).or_default() += 1;
        }
        if domain {
            *counts.input_gaps.entry(Residual::MapOperation).or_default() += 1;
        }
        if event_checks {
            *counts.input_gaps.entry(Residual::Allocation).or_default() += 1;
        }
    }
    counts
}

fn note_unjoined_plane(counts: &mut MapCounts, key: SavedPlaneKey, generation: u64, scope: &mut Scope) {
    if saved_planes::clock_depends(generation) {
        let row = counts.planes.entry(key).or_default();
        if row.depends == 0 {
            // This is a conditional overlap in the census. No production
            // backing visit can witness it until the clock is joined.
            scope.native_image_ring(None, wf::REPLAY_BACKING, 3, Predicate::Missing(Residual::ClockJoin.name()), Some(key.image), None);
        }
        row.depends += 1;
        *counts.input_gaps.entry(Residual::ClockJoin).or_default() += 1;
    } else {
        note_plane_residual(counts, key, Residual::ClockJoin, scope);
    }
}

fn note_plane_residual(counts: &mut MapCounts, key: SavedPlaneKey, reason: Residual, scope: &mut Scope) {
    let row = counts.planes.entry(key).or_default();
    // One diagnostic row per plane and residual class. The census keeps the
    // number of event comparisons, including repeated changes of a range.
    if row.residual == 0 {
        scope.native_image_ring(None, wf::REPLAY_BACKING, 3, Predicate::Missing(reason.name()), Some(key.image), None);
    }
    row.residual += 1;
    *counts.residuals.entry(reason).or_default() += 1;
}

pub(in crate::gpu::native_frame) fn observe_saved_map_changes(
    save: &Arc<Save>,
    frame: usize,
    planes: &ReplayPlanes,
    scope: &mut Scope,
) {
    let counts = observe_saved_frame(save, frame, planes, scope);
    if counts.replay_units != 0 {
        crate::info!("{} frame={frame} units={}", super::name::PRT_REPLAY_MAP_CHANGE, counts.replay_units);
    }
    if counts.exact + counts.domain == 0 && counts.command_joins == CommandJoinCounts::default()
        && counts.input_gaps.is_empty()
    {
        return;
    }
    let joins = &counts.command_joins;
    let all = counts.planes.values().fold(SavedPlaneCounts::default(), |mut all, plane| {
        all.exact += plane.exact;
        all.depends += plane.depends;
        all.residual += plane.residual;
        all
    });
    crate::info!(
        "wifimg saved planes frame={frame} events={} exact={} DEPENDS={} residual={} command_extents={} command_exact={} command_DEPENDS={} command_residual={} joined_lifetimes={}",
        counts.exact + counts.domain, all.exact, all.depends, all.residual, counts.command_extents,
        joins.exact.values().sum::<usize>(), joins.depends.values().sum::<usize>(),
        joins.residual.values().sum::<usize>(), joins.exact.len(),
    );
    for (outcome, classes) in [
        ("command_DEPENDS", &joins.depends),
        ("command_residual", &joins.residual),
        ("plane_residual", &counts.residuals),
        ("input_gap", &counts.input_gaps),
    ] {
        // Report every missing-byte class, with a saved address/word example
        // when provided, without a separate log line for each command.
        let mut by_name = BTreeMap::new();
        for (&reason, &count) in classes {
            let (total, _) = by_name.entry(reason.name()).or_insert((0usize, reason));
            *total += count;
        }
        for (name, (count, example)) in by_name {
            crate::info!("wifimg saved planes frame={frame} {outcome} class={name} count={count} missing={}", example.evidence());
        }
    }
    let mut absent = BTreeMap::new();
    for proof in &counts.registration_absences {
        let (count, _) = absent.entry(proof.operand).or_insert((0u64, proof));
        *count += 1;
    }
    for (missing, (count, example)) in absent {
        crate::info!("wifimg absent input frame={frame} count={count} check={} command={:#x} variant={} missing={missing:?} source={:?}",
            example.row.check, example.consumer.command, example.consumer.version, example.reference);
    }
}

fn observe_saved_frame(
    save: &Arc<Save>,
    frame: usize,
    planes: &ReplayPlanes,
    scope: &mut Scope,
) -> MapCounts {
    let changes = &save.meta.map_changes[frame];
    let needed: BTreeSet<_> = changes.iter().map(|e| e.generation).collect();
    let mut exact = BTreeMap::new();
    for (i, meta) in save.meta.maps.iter().enumerate() {
        if let Some(meta) = meta
            && needed.contains(&meta.gen0)
            && !exact.contains_key(&meta.gen0)
            && let Ok(Some(rows)) = save.maps(i)
        {
            exact.insert(meta.gen0, rows);
        }
    }
    let hold = (!changes.is_empty()).then(|| save.maps(frame).ok().flatten()).flatten();
    let ranges: Vec<_> = save.meta.prt[frame]
        .iter()
        .map(|&(_, base, size)| (base, base + size))
        .collect();
    let gen0 = save.meta.maps[frame].as_ref().map_or(0, |meta| meta.gen0);
    let saved = SavedPlaneIndex::read(save, frame, gen0);
    let run = saved.run.expect("saved plane scan has a replay identity");
    let replay_units = planes.count_feed_changes(&save.meta, frame, run, scope);
    let mut counts = observe_map_changes(
        changes,
        hold.as_deref(),
        &exact,
        &ranges,
        &save.meta.map_planes[frame],
        planes,
        &saved,
        scope,
    );
    counts.replay_units = replay_units;
    counts
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::gpu::native_frame::issue::allwhy::what_if::Outcome;
    use crate::mem::{PAGE, PROT_GPU_READ};

    const BASE: u64 = crate::mem::GUEST_BASE;
    const OTHER: u64 = BASE + 8 * PAGE;

    #[test]
    fn wifimg_fiximgk2_replay_feed_records_consumed_decisions() {
        use super::super::super::Unit;
        use rdna::seal::{InputKind, Outcome};

        struct PairedPlane;
        impl UnitMap for PairedPlane {
            fn units(&self, _: &[Span]) -> Result<Vec<(Part, Residency)>, &'static str> {
                panic!("the replay feed does not requery residency");
            }
            fn extent(&self, _: Part) -> Option<Span> { Some((BASE, BASE + PAGE)) }
            fn second_extent(&self, _: Part) -> Option<Span> { Some((OTHER, OTHER + PAGE)) }
        }

        let meta = Meta::parse(&format!(
            "format=NFSAVE1\nscreen=test\nexe=test.exe\nframes=2\nframe.0.flip=2\nframe.1.flip=3\nmapchg.1.0=7 {OTHER:x} {:x}\n",
            OTHER + PAGE,
        )).unwrap();
        let mut planes = ReplayPlanes::default();
        let mut scope = Scope::default();
        let run = Run::Replay { capture: 7 };
        assert_eq!(planes.count_feed_changes(&meta, 0, run, &mut scope), 0);
        assert_eq!(planes.count_feed_changes(&meta, 1, run, &mut scope), 0);

        let id = SparseId(3);
        planes.register_feed(id, vk::Image::null(), GuestRange { base: BASE, len: PAGE },
            [Some(GuestRange { base: OTHER, len: PAGE }), None], Box::new(PairedPlane),
            &[(Part::Unit(Unit { layer: 0, level: 0, block: None, slab: 0 }), Residency::NonResident)]);
        assert_eq!(planes.count_feed_changes(&meta, 1, run, &mut scope), 1);
        assert_eq!(planes.count_feed_changes(&meta, 1, run, &mut scope), 0);
        planes.unregister_feed(id);
        assert_eq!(planes.count_feed_changes(&meta, 1, run, &mut scope), 0);

        let got: Vec<_> = scope.image_witness_batches().flat_map(rdna::seal::WitnessBatch::events)
            .map(|(witness, _, input)| {
                assert_eq!(input.run, run);
                assert_eq!(input.provenance.kind(), InputKind::Exact);
                (input.row.check, witness.branch(), witness.outcome(), input.occurrence.generation)
            }).collect();
        assert_eq!(got, [
            ("census:range_images_empty", "image.sparse.census.ready.no_lines", Outcome::Fail, 0),
            ("census:range_images_empty", "image.sparse.census.ready.no_images", Outcome::Fail, 0),
            ("census:range_images_empty", "image.sparse.census.ready.followed", Outcome::Pass, 1),
            ("census:dedup", "image.sparse.census.fresh.new_key", Outcome::Pass, 1),
            ("census:primary_unit_extent", "image.sparse.census.extent.before", Outcome::Fail, 1),
            ("census:secondary_unit_extent", "image.sparse.census.extent.meets", Outcome::Pass, 1),
            ("census:range_images_empty", "image.sparse.census.ready.followed", Outcome::Pass, 1),
            ("census:dedup", "image.sparse.census.fresh.repeated", Outcome::Fail, 1),
            ("census:range_images_empty", "image.sparse.census.ready.no_images", Outcome::Fail, 2),
        ]);
        assert_eq!(std::mem::size_of::<rdna::seal::Evaluation<'static, Off>>(), 0);
    }

    fn row(start: u64, size: u64, kind: VmaKind, physical: u64) -> MapRec {
        MapRec {
            start,
            size,
            phys: physical,
            prot: PROT_GPU_READ,
            mtype: 0,
            kind: kind.code(),
            flags: 0,
        }
    }

    fn change(generation: u64, start: u64, end: u64, operation: Option<MapOperation>) -> MapChange {
        MapChange {
            generation,
            start,
            end,
            operation,
        }
    }

    fn direct(physical: u64) -> Option<MapOperation> {
        Some(MapOperation::Map {
            kind: VmaKind::Direct,
            prot: PROT_GPU_READ,
            physical: Some(physical),
        })
    }

    fn plane(base: u64, len: u64, generation: u64, change: PlaneChange) -> MapPlane {
        MapPlane {
            generation,
            image: base,
            aspect: vk::ImageAspectFlags::COLOR.as_raw(),
            start: base,
            end: Some(base + len),
            change,
        }
    }

    fn domain(outcome: Outcome) -> Option<wf::Domain> {
        match outcome {
            Outcome::ImageFenceDomain(domain) => Some(domain),
            _ => None,
        }
    }

    #[test]
    fn production_backing_uses_kernel_map_and_lifetime() {
        let mut mem = mem::MemState::for_test();
        let mapping = |start, phys| mem::Vma {
            start,
            size: PAGE,
            phys,
            kind: VmaKind::Direct,
            prot: PROT_GPU_READ,
            mtype: 0,
            name: String::new(),
            slots: 0,
            off: 0,
            born: 0,
        };
        mem.vmas.insert(BASE, mapping(BASE, 0));
        mem.vmas.insert(BASE + PAGE, mapping(BASE + PAGE, PAGE));
        mem.dmem
            .insert(0, mem::DmemBlock::test_image_allocation(PAGE, 1, 0));
        mem.dmem
            .insert(PAGE, mem::DmemBlock::test_image_allocation(PAGE, 1, 0));

        let check = |mem: &mem::MemState, end, expected| {
            let check = mem.direct_backing_with(&mut Evaluation::<Off>::off(), BASE, end);
            let decision = wf::backing_decision(check);
            assert_eq!(decision.case(), expected);
        };
        let end = BASE + 2 * PAGE;
        check(&mem, end, MapCase::Direct);
        mem.dmem
            .insert(PAGE, mem::DmemBlock::test_image_allocation(PAGE, 2, 0));
        check(&mem, end, MapCase::AllocationLifetime);
        mem.dmem
            .insert(PAGE, mem::DmemBlock::test_image_allocation(PAGE, 1, 1));
        check(&mem, end, MapCase::AllocationLifetime);
        check(&mem, BASE + PAGE, MapCase::Direct);
        mem.dmem.remove(&PAGE);
        check(&mem, end, MapCase::AllocationLifetime);
        mem.vmas.get_mut(&(BASE + PAGE)).unwrap().phys = 2 * PAGE;
        check(&mem, end, MapCase::Discontinuous);
        mem.vmas.remove(&(BASE + PAGE));
        check(&mem, end, MapCase::Unmapped);
        check(&mem, BASE, MapCase::EmptyRange);
        for (kind, case) in [
            (VmaKind::Reserved, MapCase::Reserved),
            (VmaKind::Flexible, MapCase::Flexible),
            (VmaKind::Module, MapCase::Module),
            (VmaKind::Internal, MapCase::Internal),
        ] {
            mem.vmas.get_mut(&BASE).unwrap().kind = kind;
            check(&mem, BASE + PAGE, case);
        }
        let first = mem.vmas.get_mut(&BASE).unwrap();
        first.kind = VmaKind::Direct;
        first.prot = 0;
        check(&mem, BASE + PAGE, MapCase::Inaccessible);
        let first = mem.vmas.get_mut(&BASE).unwrap();
        first.prot = PROT_GPU_READ;
        first.phys = u64::MAX;
        check(&mem, BASE + PAGE, MapCase::Overflow);
    }

    #[test]
    fn production_alias_uses_half_open_physical_ranges() {
        for (first, second, expected) in [
            (&[][..], &[(PAGE, 2 * PAGE)][..], MapCase::Disjoint),
            (&[(0, PAGE)][..], &[(PAGE, 2 * PAGE)][..], MapCase::Disjoint),
            (
                &[(0, PAGE)][..],
                &[(PAGE - 1, 2 * PAGE)][..],
                MapCase::Aliased,
            ),
            (
                &[(PAGE, 2 * PAGE), (3 * PAGE, 4 * PAGE)][..],
                &[(3 * PAGE, 4 * PAGE)][..],
                MapCase::Aliased,
            ),
        ] {
            assert_eq!(alias_decision(first, second).case(), expected);
        }
    }

    #[test]
    fn wifimg_seal_discards_unknown_backing_lifetime() {
        let evidence = MapEvidence { run: Some(Run::Fixture), ..MapEvidence::default() };
        let mut scope = Scope::default();
        let evaluation = evidence.exact(&mut scope, BACKING_ROW, 1, "fixture known virtual map");
        let known = Some(BackingMapping { kind: VmaKind::Direct, prot: PROT_GPU_READ, physical: Some(0), end: PAGE });
        assert_eq!(check_backing((0, PAGE), |_| known, true, evaluation).case(), MapCase::Direct);
        assert_eq!(On::seal_batch(&mut scope).events().count(), 0);

        let evaluation = evidence.exact(&mut scope, BACKING_ROW, 1, "fixture known unmapped span");
        assert_eq!(check_backing((0, PAGE), |_| None, true, evaluation).case(), MapCase::Unmapped);
        let events: Vec<_> = On::seal_batch(&mut scope).events().collect();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].0.branch(), "image.map.backing.unmapped");
        assert_eq!(events[0].0.outcome(), rdna::seal::Outcome::Fail);
    }

    pub(in crate::gpu::native_frame::images::sparse::feed) fn backing_witnesses(
        _: &mut wf::Witnesses,
    ) {
        let start = [
            row(BASE, 2 * PAGE, VmaKind::Direct, 0),
            row(OTHER, PAGE, VmaKind::Direct, 4 * PAGE),
        ];
        let observations = [
            plane(BASE, 2 * PAGE, 6, PlaneChange::Hold),
            plane(OTHER, PAGE, 6, PlaneChange::Hold),
        ];
        let mut planes = ReplayPlanes::default();
        planes.register_units(BASE, std::iter::once(vec![(BASE, BASE + 2 * PAGE)]));
        let changes = [
            change(7, BASE, BASE + 2 * PAGE, None), // homogeneous alternatives, either whole unit
            change(8, BASE, BASE + PAGE, None),     // another result can cut the unit
            change(9, BASE, BASE + 2 * PAGE, direct(4 * PAGE)), // overlaps the other plane
            change(10, BASE, BASE + PAGE, Some(MapOperation::Unmap)), // cuts the now known unit
            change(11, BASE, BASE + 2 * PAGE, direct(0)), // disjoint again
            change(12, BASE, BASE + PAGE, Some(MapOperation::HostWrite)), // same dense layer
        ];
        let apertures = [(BASE, BASE + 2 * PAGE)];
        let mut scope = Scope::default();
        let unchanged = observe_map_changes(&[], Some(&start), &BTreeMap::new(), &apertures,
            &observations, &planes, &SavedPlaneIndex::default(), &mut scope);
        assert_eq!(
            unchanged.exact + unchanged.domain + unchanged.passes + unchanged.fails + unchanged.depends
                + unchanged.cross_checked + unchanged.conflicts + unchanged.unindexed_events
                + unchanged.extent_matches + unchanged.command_extents,
            0,
        );
        assert!(unchanged.planes.is_empty() && unchanged.input_gaps.is_empty() && unchanged.residuals.is_empty());
        assert!(unchanged.registration_absences.is_empty());
        assert_eq!(unchanged.command_joins, CommandJoinCounts::default());
        assert!(scope.fence_outcomes(wf::REPLAY_BACKING).is_empty());
        let counts = observe_map_changes(
            &changes,
            Some(&start),
            &BTreeMap::new(),
            &apertures,
            &observations,
            &planes,
            &SavedPlaneIndex::default(),
            &mut scope,
        );
        assert_eq!((counts.exact, counts.domain, counts.depends), (4, 2, 2));
        for rule in [wf::REPLAY_BACKING, wf::REPLAY_ALIAS, wf::REPLAY_RESIDENCY] {
            let outcomes = scope.fence_outcomes(rule);
            assert!(
                rule == wf::REPLAY_BACKING
                    || outcomes.contains(&Outcome::Exact(true))
                        && outcomes.contains(&Outcome::Exact(false))
            );
            assert!(
                outcomes
                    .iter()
                    .any(|&o| domain(o).is_some_and(|d| d.depends()))
            );
        }
        let dense = super::super::super::dense::Dense {
            fallback: "fixture",
            base: BASE,
            slice: 2 * PAGE,
            layers: 1,
            lo: 0,
            hi: 2 * PAGE,
            view: None,
            mips: 0..1,
            spans: Vec::new(),
            depth_runs: None,
        };
        let mut dense_planes = ReplayPlanes::default();
        dense_planes.register_dense(&dense);
        let mut dense_scope = Scope::default();
        observe_map_changes(
            &changes,
            Some(&start),
            &BTreeMap::new(),
            &apertures,
            &observations,
            &dense_planes,
            &SavedPlaneIndex::default(),
            &mut dense_scope,
        );
        let dense_outcomes = dense_scope.fence_outcomes(wf::REPLAY_DENSE);
        assert!(
            dense_outcomes.contains(&Outcome::Exact(true))
                && dense_outcomes.contains(&Outcome::Exact(false))
        );
        assert!(
            dense_outcomes
                .iter()
                .any(|&o| domain(o).is_some_and(|d| d.depends()))
        );
        let outcomes = scope.fence_records(wf::REPLAY_RESIDENCY);
        assert!(outcomes.iter().any(|&(part, value, outcome, _)| part == 0
            && value == Some(7)
            && domain(outcome).is_some_and(|d| !d.depends() && !d.fails_for_all())));
        assert!(outcomes.iter().any(|&(part, value, outcome, why)| part == 0
            && value == Some(8)
            && domain(outcome).is_some_and(|d| d.depends())
            && why == Some(wf::MAP_LOG_RESIDUAL)));
        assert!(scope.fence_records(wf::REPLAY_ALIAS).iter().any(
            |&(part, value, outcome, _)| part == 5
                && value == Some(4 * PAGE)
                && domain(outcome).is_some_and(|d| d.fails_for_all())
        ));
        assert!(scope.fence_records(wf::REPLAY_ALIAS).iter().any(
            |&(part, value, outcome, _)| part == 5
                && value == Some(OTHER)
                && domain(outcome).is_some_and(|d| d.depends())
        ));
    }

    #[test]
    fn same_predicates_cover_every_map_result_without_counting_an_unrelated_plane() {
        backing_witnesses(&mut wf::Witnesses::default());
        let mut scope = Scope::default();
        let hold = [row(BASE, PAGE, VmaKind::Direct, 0)];
        let changes = [
            change(8, BASE, BASE + PAGE, None),
            change(9, BASE, BASE + PAGE, direct(0)),
            change(10, BASE, BASE + PAGE, Some(MapOperation::HostWrite)),
            change(11, BASE, BASE + PAGE, Some(MapOperation::ProtectBegin)),
            change(
                12,
                BASE,
                BASE + PAGE,
                Some(MapOperation::Protect {
                    prot: 0,
                    end: BASE + PAGE,
                }),
            ),
            change(13, BASE, BASE + PAGE, Some(MapOperation::Unmap)),
        ];
        let registrations = [
            plane(BASE, PAGE, 8, PlaneChange::Register),
            plane(BASE, PAGE, 11, PlaneChange::Retire),
            plane(OTHER, PAGE, 1, PlaneChange::Hold),
        ];
        let exact = BTreeMap::from([
            (8, hold.to_vec()),
            (12, vec![MapRec { prot: 0, ..hold[0] }]),
        ]);
        let counts = observe_map_changes(
            &changes,
            Some(&hold),
            &exact,
            &[],
            &registrations,
            &ReplayPlanes::default(),
            &SavedPlaneIndex::default(),
            &mut scope,
        );
        assert_eq!(
            (counts.exact, counts.cross_checked, counts.conflicts),
            (6, 2, 0)
        );
        assert_eq!(counts.unindexed_events, 3);
        assert_eq!(counts.planes.len(), 1);
        let observed = scope.fence_records(wf::REPLAY_BACKING);
        assert_eq!(
            observed.iter().filter(|visit| visit.0 == 3).count(),
            3,
            "presence starts after generation 8 and ends after generation 11"
        );
        assert!(
            observed
                .iter()
                .filter(|visit| visit.0 == 3)
                .all(|visit| visit.1 == Some(BASE))
        );

        let disagreement = BTreeMap::from([(9, vec![row(BASE, PAGE, VmaKind::Direct, 7 * PAGE)])]);
        let counts = observe_map_changes(
            &changes[1..2],
            Some(&hold),
            &disagreement,
            &[],
            &[],
            &ReplayPlanes::default(),
            &SavedPlaneIndex::default(),
            &mut Scope::default(),
        );
        assert_eq!((counts.cross_checked, counts.conflicts), (1, 1));
    }

    #[test]
    fn dense_residency_uses_the_preceding_event_and_keeps_a_repeated_unmap_unchanged() {
        let mut planes = ReplayPlanes::default();
        planes.register_dense(&super::super::super::dense::Dense {
            fallback: "fixture",
            base: BASE,
            slice: PAGE,
            layers: 1,
            lo: 0,
            hi: PAGE,
            view: None,
            mips: 0..1,
            spans: Vec::new(),
            depth_runs: None,
        });
        let changes = [
            change(1, BASE, BASE + PAGE, Some(MapOperation::Unmap)),
            change(2, BASE, BASE + PAGE, Some(MapOperation::Unmap)),
        ];
        let mut scope = Scope::default();
        observe_map_changes(
            &changes,
            Some(&[row(BASE, PAGE, VmaKind::Direct, 0)]),
            &BTreeMap::new(),
            &[(BASE, BASE + PAGE)],
            &[plane(BASE, PAGE, 0, PlaneChange::Hold)],
            &planes,
            &SavedPlaneIndex::default(),
            &mut scope,
        );
        let generations: Vec<_> = scope
            .fence_records(wf::REPLAY_DENSE)
            .into_iter()
            .filter(|(part, ..)| *part == 0)
            .map(|(_, generation, outcome, _)| (generation, outcome))
            .collect();
        assert_eq!(
            generations,
            [
                (Some(1), Outcome::Exact(false)),
                (Some(2), Outcome::Exact(true))
            ]
        );
    }

    #[test]
    fn a_known_protection_change_restricts_the_legacy_backing_domain() {
        let changes = [
            change(1, BASE, BASE + PAGE, None),
            change(
                2,
                BASE,
                BASE + PAGE,
                Some(MapOperation::Protect {
                    prot: 0,
                    end: BASE + PAGE,
                }),
            ),
        ];
        let mut scope = Scope::default();
        let counts = observe_map_changes(
            &changes,
            Some(&[]),
            &BTreeMap::new(),
            &[],
            &[],
            &ReplayPlanes::default(),
            &SavedPlaneIndex::default(),
            &mut scope,
        );
        assert_eq!((counts.domain, counts.depends, counts.fails), (2, 1, 1));
        assert!(scope.fence_records(wf::REPLAY_BACKING).iter().any(
            |&(part, value, outcome, _)| {
                part == 0
                    && value == Some(2)
                    && domain(outcome).is_some_and(|domain| domain.fails_for_all())
            }
        ));
    }

    #[test]
    fn map_predicates_cover_fixed_cuts_and_aperture_misses() {
        let rows = [
            row(BASE, PAGE, VmaKind::Direct, 0),
            row(BASE + PAGE, PAGE, VmaKind::Reserved, 0),
        ];
        let event = change(2, BASE + 2 * PAGE, BASE + 3 * PAGE, None);
        let mut planes = ReplayPlanes::default();
        planes.register_units(BASE, std::iter::once(vec![(BASE, BASE + 3 * PAGE)]));
        let plane = plane(BASE, 3 * PAGE, 1, PlaneChange::Hold);
        let mut scope = Scope::default();
        observe_map_changes(
            &[event],
            Some(&rows),
            &BTreeMap::new(),
            &[(BASE, BASE + 3 * PAGE)],
            &[plane],
            &planes,
            &SavedPlaneIndex::default(),
            &mut scope,
        );
        assert!(
            scope
                .fence_outcomes(wf::REPLAY_RESIDENCY)
                .iter()
                .any(|&o| domain(o).is_some_and(|d| d.fails_for_all()))
        );
        let mut scope = Scope::default();
        observe_map_changes(
            &[event],
            Some(&rows),
            &BTreeMap::new(),
            &[],
            &[plane],
            &planes,
            &SavedPlaneIndex::default(),
            &mut scope,
        );
        assert!(
            scope
                .fence_outcomes(wf::REPLAY_RESIDENCY)
                .iter()
                .all(|&o| o == Outcome::Exact(true))
        );
    }

    #[test]
    fn map_planes_at_one_address_use_their_own_registration_and_extent() {
        let hold = [row(BASE, PAGE, VmaKind::Reserved, 0)];
        let observations = [
            plane(BASE, PAGE, 1, PlaneChange::Hold),
            plane(BASE, PAGE, 3, PlaneChange::Retire),
            plane(BASE, 2 * PAGE, 3, PlaneChange::Register),
        ];
        let events = [
            change(2, BASE, BASE + PAGE, Some(MapOperation::HostWrite)),
            change(
                3,
                BASE + PAGE,
                BASE + 2 * PAGE,
                Some(MapOperation::HostWrite),
            ),
            change(
                4,
                BASE + PAGE,
                BASE + 2 * PAGE,
                Some(MapOperation::HostWrite),
            ),
        ];
        let counts = observe_map_changes(
            &events,
            Some(&hold),
            &BTreeMap::new(),
            &[],
            &observations,
            &ReplayPlanes::default(),
            &SavedPlaneIndex::default(),
            &mut Scope::default(),
        );
        assert_eq!(counts.unindexed_events, 1);
        assert_eq!(counts.planes.len(), 2);
        for (key, result) in counts.planes {
            assert_eq!(key.start, BASE);
            assert_eq!(
                key.end,
                Some(BASE + if key.generation == 1 { PAGE } else { 2 * PAGE })
            );
            assert_eq!(
                result,
                SavedPlaneCounts {
                    exact: 1,
                    depends: 0,
                    residual: 0
                }
            );
        }
    }

    #[test]
    fn command_layout_join_counts_the_proven_lifetime_and_names_each_shortfall() {
        use saved_planes::PlaneEvidence;

        let occurrence = |seq, start, end, missing| PlaneEvidence {
            key: SavedPlaneKey { generation: 2, source: PlaneSource::Command { queue: 5, seq, ordinal: 0 },
                image: start, aspect: vk::ImageAspectFlags::COLOR.as_raw(), start, end },
            missing,
        };
        let fixed = BASE;
        let late = fixed + 2 * PAGE;
        let unbounded = late + 2 * PAGE;
        let unbounded_late = unbounded + 2 * PAGE;
        let reused = unbounded_late + 2 * PAGE;
        let absent = reused + 2 * PAGE;
        let unknown = Residual::ContextWord(0x28ec0);
        let mut saved = SavedPlaneIndex::default();
        saved.clock = Some((2, 5));
        saved.planes = vec![
            occurrence(1, fixed, Some(fixed + PAGE), None),
            occurrence(2, late, Some(late + PAGE), None),
            occurrence(3, unbounded, Some(unbounded + PAGE), None),
            occurrence(4, unbounded_late, Some(unbounded_late + PAGE), None),
            occurrence(5, reused, Some(reused + PAGE), None),
            occurrence(6, fixed, Some(fixed + 3 * PAGE), None),
            occurrence(7, absent, Some(absent + PAGE), None),
            occurrence(8, fixed, None, Some(unknown)),
        ];
        let mut open = plane(unbounded, PAGE, 2, PlaneChange::Hold);
        open.end = None;
        let mut open_late = plane(unbounded_late, PAGE, 2, PlaneChange::Register);
        open_late.end = None;
        let registered = [
            plane(fixed, PAGE, 2, PlaneChange::Hold),
            plane(fixed, 2 * PAGE, 2, PlaneChange::Hold), // same base, unequal extent
            open,
            plane(reused, PAGE, 2, PlaneChange::Hold),
            open_late,
            plane(reused, PAGE, 3, PlaneChange::Retire),
            plane(reused, PAGE, 3, PlaneChange::Register), // equal extent, new lifetime
            plane(late, PAGE, 5, PlaneChange::Register),
        ];
        let compare = |saved: &SavedPlaneIndex| {
            observe_map_changes(&[], None, &BTreeMap::new(), &[], &registered,
                &ReplayPlanes::default(), saved, &mut Scope::default()).command_joins
        };
        let result = compare(&saved);
        let key = SavedPlaneKey { generation: 2, source: PlaneSource::Chronology(0),
            image: fixed, aspect: vk::ImageAspectFlags::COLOR.as_raw(), start: fixed, end: Some(fixed + PAGE) };
        assert_eq!(result.exact, [(key, 1)].into());
        assert_eq!(result.depends, [(Residual::ClockJoin, 1), (Residual::RegistrationExtent, 1),
            (Residual::RegistrationExtentAndClock, 1), (Residual::RegistrationVariant, 1)].into());
        assert_eq!(result.residual, [(Residual::RegistrationMismatch, 1), (Residual::RegistrationAbsent, 1), (unknown, 1)].into());
        assert!(result.depends.keys().chain(result.residual.keys()).all(|reason| !reason.evidence().is_empty()));

        // A change outside the command's identity does not alter the join.
        let change = [change(4, absent + PAGE, absent + 2 * PAGE, None)];
        let with_event = observe_map_changes(&change, None, &BTreeMap::new(), &[], &registered,
            &ReplayPlanes::default(), &saved, &mut Scope::default());
        assert_eq!(with_event.command_joins, result);

        // Legacy trace with no clock window and a post-retirement window.
        saved.clock = None;
        let legacy = compare(&saved);
        assert!(legacy.exact.is_empty());
        assert_eq!(legacy.depends[&Residual::ClockJoin], 2);
        saved.clock = Some((4, 5));
        let newer = compare(&saved);
        assert!(newer.exact.keys().any(|key| key.start == reused && key.generation == 3));
    }

    #[test]
    fn map_domain_reads_the_real_4_2_capture_without_replaying() {
        use std::io::Write;
        let Some(path) = std::env::var_os("NFSAVE_MAP_DOMAIN_CAPTURE") else {
            return;
        };
        let save = Arc::new(Save::open(std::path::Path::new(&path)).unwrap());
        crate::hle::kernel::time::init_fixture_once(4_000_000_000);
        let mut report = Vec::new();
        let mut total = MapCounts::default();
        for frame in 0..save.meta.frames {
            let stats = observe_saved_frame(
                &save,
                frame,
                &ReplayPlanes::default(),
                &mut Scope::default(),
            );
            total.exact += stats.exact;
            total.domain += stats.domain;
            total.passes += stats.passes;
            total.fails += stats.fails;
            total.depends += stats.depends;
            total.cross_checked += stats.cross_checked;
            total.conflicts += stats.conflicts;
            total.unindexed_events += stats.unindexed_events;
            total.extent_matches += stats.extent_matches;
            total.command_extents += stats.command_extents;
            for (source, target) in [(stats.residuals, &mut total.residuals), (stats.input_gaps, &mut total.input_gaps)] {
                for (reason, count) in source {
                    *target.entry(reason).or_default() += count;
                }
            }
            for (key, result) in stats.planes {
                writeln!(report,
                    "4-2 plane frame={frame} hold={} source={:?} image={:#x} aspect={:#x} start={:#x} end={:?} exact={} DEPENDS={} residual={}",
                    key.generation, key.source, key.image, key.aspect, key.start, key.end,
                    result.exact, result.depends, result.residual).unwrap();
                let aggregate = total.planes.entry(key).or_default();
                aggregate.exact += result.exact;
                aggregate.depends += result.depends;
                aggregate.residual += result.residual;
            }
            writeln!(report, "4-2 census frame={frame} command-extents={} extent-matches={}", stats.command_extents, stats.extent_matches).unwrap();
            std::io::stdout().lock().write_all(&report).unwrap();
            report.clear();
        }
        assert!(
            !total.planes.is_empty(),
            "the save supplied no plane identities"
        );
        let totals = total
            .planes
            .values()
            .fold(SavedPlaneCounts::default(), |mut sum, plane| {
                sum.exact += plane.exact;
                sum.depends += plane.depends;
                sum.residual += plane.residual;
                sum
            });
        writeln!(
            report,
            "4-2 map events: exact={} domain={} FAILS-FOR-ALL={} PASSES-FOR-ALL={} DEPENDS={} cross-checked={} conflicts={} unindexed={} extent-matches={}",
            total.exact,
            total.domain,
            total.fails,
            total.passes,
            total.depends,
            total.cross_checked,
            total.conflicts,
            total.unindexed_events,
            total.extent_matches
        ).unwrap();
        writeln!(
            report,
            "4-2 plane observations: identities={} exact={} DEPENDS={} residual={} command-extents={}",
            total.planes.len(),
            totals.exact,
            totals.depends,
            totals.residual,
            total.command_extents
        )
        .unwrap();
        for (kind, counts) in [("residual", total.residuals), ("input-gap", total.input_gaps)] {
            for (reason, count) in counts {
                writeln!(report, "4-2 {kind}: class={} count={count} evidence={}", reason.name(), reason.evidence()).unwrap();
            }
        }
        if save.meta.format == "NFSAVE3" {
            assert_eq!((total.exact, total.domain, total.cross_checked), (3, 45, 3));
            assert!(totals.residual > 0, "legacy hold gaps must be named");
            assert!(total.command_extents > 0, "the saved commands supplied no guest plane extents");
        }
        assert_eq!(total.passes + total.fails + total.depends, total.domain);
        assert_eq!(total.conflicts, 0);
        std::io::stdout().lock().write_all(&report).unwrap();
    }
}
