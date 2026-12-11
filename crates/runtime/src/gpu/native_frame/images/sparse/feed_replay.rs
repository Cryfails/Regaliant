//! Saved map evidence for WhatIf. This path only reports predicates: no guest mappings or Vulkan bindings are changed.

use crate::gpu::native_frame::{
    compute::GuestRange,
    file_host::Save,
    issue::allwhy::what_if::{
        Scope,
        wifimg::{
            Rule,
            fence::{self as wf, MapCase, MapChecks, Predicate},
        },
    },
    savefmt::{MapPlane, PlaneChange},
};
use crate::mem::{MapChange, MapOperation, MapRec, VmaKind};
use ash::vk;
use std::collections::{BTreeMap, BTreeSet};

type Span = (u64, u64);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Plane {
    start: u64,
    end: u64,
    image: u64,
    aspect: u32,
}

impl Plane {
    fn matches(self, captured: MapPlane) -> bool {
        self.start == captured.start
            && self.image == captured.image
            && self.aspect == captured.aspect
            && captured.end.is_none_or(|end| self.end == end)
    }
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

    fn operand(self) -> Option<(VmaKind, u32, Option<u64>)> {
        match self {
            Self::Mapped {
                kind,
                prot,
                physical,
            } => Some((kind, prot, physical)),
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

#[derive(Default, Debug, PartialEq, Eq)]
struct MapCounts {
    exact: usize,
    domain: usize,
    passes: usize,
    fails: usize,
    depends: usize,
    cross_checked: usize,
    conflicts: usize,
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

fn backing_domain(len: u64, protection: Option<u32>) -> MapChecks {
    let mut domain = MapChecks::default();
    domain.add(wf::replay_backing(None, len));
    for kind in [
        VmaKind::Reserved,
        VmaKind::Flexible,
        VmaKind::Module,
        VmaKind::Internal,
    ] {
        domain.add(wf::replay_backing(
            Some((kind, protection.unwrap_or(crate::mem::PROT_GPU_READ), None)),
            len,
        ));
    }
    let alternatives = [0, crate::mem::PROT_GPU_READ];
    let protections = protection.as_slice();
    for &prot in if protections.is_empty() {
        &alternatives[..]
    } else {
        protections
    } {
        domain.add(wf::replay_backing(
            Some((VmaKind::Direct, prot, Some(0))),
            len,
        ));
    }
    domain
}

/// The event's backing obligation is the conjunction of its clipped runs.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum EventBacking {
    AllPass,
    Depends,
    AllFail,
}

fn backing_checks(
    table: &MappingTable,
    change: MapChange,
    range: Span,
    plane: Option<Plane>,
    scope: &mut Scope,
) -> EventBacking {
    let mut checks = EventBacking::AllPass;
    for (segment, mapping) in table.segments(range) {
        let len = segment.1 - segment.0;
        if let Mapping::Unknown { prot, .. } = mapping {
            // mem::map accepts every VmaKind; direct may have either zero or
            // nonzero protection. Every physical offset with these facts is
            // equivalent for this predicate. Alias identity is checked separately.
            let domain = backing_domain(len, prot);
            let availability = if domain.fails_for_all() {
                EventBacking::AllFail
            } else if domain.depends() {
                EventBacking::Depends
            } else {
                EventBacking::AllPass
            };
            checks = checks.max(availability);
            record_case(
                scope,
                wf::REPLAY_BACKING,
                change.generation,
                segment,
                plane,
                Predicate::ReplayDomain(wf::REPLAY_BACKING, domain),
                None,
                Some(wf::MAP_LOG_RESIDUAL),
            );
        } else {
            let decision = wf::replay_backing(mapping.operand(), len);
            if decision.reason().is_some() {
                checks = EventBacking::AllFail;
            }
            record_case(
                scope,
                wf::REPLAY_BACKING,
                change.generation,
                segment,
                plane,
                Predicate::ReplayDecision(decision),
                mapping.physical(len).map(|p| p.0),
                decision.reason(),
            );
        }
    }
    checks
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
            checks.add(wf::replay_backing(mapping.operand(), hi - lo));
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
    scope: &mut Scope,
) {
    let Some(subject) = intersect((plane.start, plane.end), (change.start, change.end)) else {
        return;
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
    let decision = wf::replay_alias(&subject_runs, &other_runs);
    if subject_unknown.is_empty() && partner_unknown.is_empty() {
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
        return;
    }
    let mut domain = MapChecks::default();
    domain.add(decision);

    // Each surviving mapped partner has its own actual range. An opaque
    // replacement can target that backing, wherever its physical start was.
    if !subject_unknown.is_empty() {
        for &candidate in &other_runs {
            let decision = wf::replay_alias(&[candidate], &other_runs);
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
            domain.add(wf::replay_alias(&subject_runs, &[candidate]));
        }
    }
    if !subject_unknown.is_empty() && !partner_unknown.is_empty() {
        let initial_first = physical_runs(&history.anchor, subject);
        let initial_second = physical_runs(&history.anchor, partner);
        domain.add(wf::replay_alias(&initial_first, &initial_second));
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
            domain.add(wf::replay_alias(&[(0, 1)], &[(0, 1)]));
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
        let decision = wf::replay_residency(&nonresident_in(table, &within), ranges);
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
            let decision = wf::replay_dense(before, after, *range);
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
    scope: &mut Scope,
) -> MapCounts {
    let mut table = MappingTable::from_hold(hold);
    let mut history = ResidencyDomain::new(hold);
    let mut counts = MapCounts::default();
    let mut candidates: BTreeMap<Plane, bool> = planes
        .by_start
        .values()
        .flatten()
        .map(|(&plane, &carried)| (plane, carried))
        .collect();
    for observation in registrations {
        if let Some(end) = observation.end {
            candidates
                .entry(Plane {
                    start: observation.start,
                    end,
                    image: observation.image,
                    aspect: observation.aspect,
                })
                .or_default();
        }
    }
    // A base-only observation attaches only when it names one candidate
    // shape. Extents always come from a captured span or a native layout.
    let mut by_plane = BTreeMap::<Plane, Vec<MapPlane>>::new();
    for &observation in registrations {
        let mut matching = candidates
            .keys()
            .filter(|&&plane| plane.matches(observation));
        if let Some(&plane) = matching.next()
            && matching.next().is_none()
        {
            by_plane.entry(plane).or_default().push(observation);
        }
    }
    let at = |p: Plane, carried: bool, generation: u64| -> Option<bool> {
        let Some(records) = by_plane.get(&p) else {
            return carried.then_some(true);
        };
        let has_hold = records
            .iter()
            .any(|record| record.change == PlaneChange::Hold);
        let mut present =
            usize::from(!has_hold && (carried || records[0].change == PlaneChange::Retire));
        for obs in records {
            // A registration carrying generation N follows publication N.
            // Multiple old cache entries can hold the exact same guest
            // extent. Retiring one removes only that observation.
            if obs.generation < generation {
                match obs.change {
                    PlaneChange::Retire => present = present.saturating_sub(1),
                    PlaneChange::Hold | PlaneChange::Register => present += 1,
                }
            }
        }
        Some(present != 0)
    };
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
        let event_checks = backing_checks(&table, change, event, None, scope);
        if domain {
            note_frame_start_backings(&table, &history, change, event, None, scope);
            counts.domain += 1;
            match event_checks {
                EventBacking::AllPass => counts.passes += 1,
                EventBacking::AllFail => counts.fails += 1,
                EventBacking::Depends => counts.depends += 1,
            }
        } else {
            counts.exact += 1;
        }
        let mut checked_units = BTreeSet::new();
        let active: Vec<_> = candidates
            .iter()
            .filter_map(|(&plane, &carried)| {
                let status = at(plane, carried, change.generation);
                (status != Some(false)).then_some((plane, status.is_some()))
            })
            .collect();
        for &(plane, exact_registration) in &active {
            let Some(range) = intersect(event, (plane.start, plane.end)) else {
                continue;
            };
            if !exact_registration {
                record_case(
                    scope,
                    wf::REPLAY_BACKING,
                    change.generation,
                    range,
                    Some(plane),
                    Predicate::Missing("saved_native_plane_registration_generation"),
                    None,
                    None,
                );
            }
            backing_checks(&table, change, range, Some(plane), scope);
            if domain {
                note_frame_start_backings(&table, &history, change, range, Some(plane), scope);
            }
            for &(other, _) in &active {
                if other != plane {
                    alias_checks(&table, &history, change, plane, other, scope);
                }
            }
            if planes.copy_samples.get(&plane.image) == Some(&1)
                && plane.aspect != vk::ImageAspectFlags::METADATA.as_raw()
                && table
                    .segments(range)
                    .any(|(_, m)| m.unknown().is_some() || !m.nonresident())
            {
                // Only report the upload branch conditional on remapping.
                // The saved map's generation supplies no consuming queue.
                let aspect = vk::ImageAspectFlags::from_raw(plane.aspect);
                let domain = super::super::remap::replay_copy_queues(aspect);
                scope.native_image_ring(
                    None,
                    wf::REMAP_COPIES,
                    0,
                    Predicate::Domain(domain),
                    Some(plane.image),
                    Some("saved_native_map_remap_consuming_queue"),
                );
            }
            if checked_units.insert(plane.image) {
                if let Some(dense) = dense_before.get(&plane.image) {
                    dense_checks(&table, &history, change, plane, dense, scope);
                } else if let Some(units) = planes.residency.get(&plane.image) {
                    for unit in units
                        .iter()
                        .filter(|unit| unit.iter().any(|&span| intersect(span, event).is_some()))
                    {
                        residency_checks(&table, &history, change, apertures, plane, unit, scope);
                    }
                } else if apertures.iter().any(|&a| intersect(a, range).is_some()) {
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
        }
    }
    counts
}

pub(in crate::gpu::native_frame) fn observe_saved_map_changes(
    save: &Save,
    frame: usize,
    planes: &ReplayPlanes,
    scope: &mut Scope,
) {
    observe_saved_frame(save, frame, planes, scope);
}

fn observe_saved_frame(
    save: &Save,
    frame: usize,
    planes: &ReplayPlanes,
    scope: &mut Scope,
) -> MapCounts {
    let Some(changes) = save
        .meta
        .map_changes
        .get(frame)
        .filter(|changes| !changes.is_empty())
    else {
        return MapCounts::default();
    };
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
    let hold = save.maps(frame).ok().flatten();
    let ranges: Vec<_> = save.meta.prt[frame]
        .iter()
        .map(|&(_, base, size)| (base, base + size))
        .collect();
    observe_map_changes(
        changes,
        hold.as_deref(),
        &exact,
        &ranges,
        &save.meta.map_planes[frame],
        planes,
        scope,
    )
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::gpu::native_frame::issue::allwhy::what_if::Outcome;
    use crate::mem::{PAGE, PROT_GPU_READ};

    const BASE: u64 = crate::mem::GUEST_BASE;
    const OTHER: u64 = BASE + 8 * PAGE;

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

    pub(in crate::gpu::native_frame::images::sparse::feed) fn backing_witnesses(
        witnesses: &mut wf::Witnesses,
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
        assert_eq!(
            observe_map_changes(
                &[],
                Some(&start),
                &BTreeMap::new(),
                &apertures,
                &observations,
                &planes,
                &mut scope
            ),
            MapCounts::default()
        );
        assert!(scope.fence_outcomes(wf::REPLAY_BACKING).is_empty());
        let counts = observe_map_changes(
            &changes,
            Some(&start),
            &BTreeMap::new(),
            &apertures,
            &observations,
            &planes,
            &mut scope,
        );
        assert_eq!((counts.exact, counts.domain, counts.depends), (4, 2, 2));
        for rule in [wf::REPLAY_BACKING, wf::REPLAY_ALIAS, wf::REPLAY_RESIDENCY] {
            let outcomes = scope.fence_outcomes(rule);
            assert!(
                outcomes.contains(&Outcome::Exact(true))
                    && outcomes.contains(&Outcome::Exact(false))
            );
            assert!(
                outcomes
                    .iter()
                    .any(|&o| domain(o).is_some_and(|d| d.depends()))
            );
            witnesses.record_scope(rule, &scope);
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
        witnesses.record_scope(wf::REPLAY_DENSE, &dense_scope);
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
            &mut scope,
        );
        assert_eq!(
            counts,
            MapCounts {
                exact: 6,
                cross_checked: 2,
                ..MapCounts::default()
            }
        );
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
    fn map_domain_reads_the_real_4_2_capture_without_replaying() {
        let Some(path) = std::env::var_os("NFSAVE_MAP_DOMAIN_CAPTURE") else {
            return;
        };
        let save = Save::open(std::path::Path::new(&path)).unwrap();
        assert_eq!(save.meta.format, "NFSAVE3");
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
        }
        println!(
            "4-2 map events: exact={} domain={} FAILS-FOR-ALL={} PASSES-FOR-ALL={} DEPENDS={} cross-checked={} conflicts={}",
            total.exact,
            total.domain,
            total.fails,
            total.passes,
            total.depends,
            total.cross_checked,
            total.conflicts
        );
        assert_eq!((total.exact, total.domain, total.cross_checked), (3, 45, 3));
        assert_eq!(total.passes + total.fails + total.depends, total.domain);
        assert_eq!(total.conflicts, 0);
    }
}
