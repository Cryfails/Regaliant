//! Replay-only visits for resolver, picture batches, residency and refill.

use super::{Rule, Visits};
use crate::mem::{AliasBranch, AliasMarker, BackingBranch, BackingMarker};
use crate::gpu::native_frame::issue::allwhy::what_if::Outcome;

macro_rules! rules {
    ($($name:ident: $id:literal, $source:literal;)*) => {
        $(pub(crate) const $name: Rule = Rule { id: $id, reason: "-", source: $source };)*
        #[cfg(test)]
        const OWNED: &[Rule] = &[$($name),*];
    };
}

rules! {
    REFILL_NEWER: "image.refill.gpu_written_newer", "Arena::gpu_written_newer and image ledger layer stamp";
    REFILL_ROUTE: "image.refill.cpu_or_gpu_route", "Arena::gpu_written and refill::Route";
    REFILL_SYNC: "image.refill.sync_requirement", "guestsync::guest_sync_refusal_of and guest_sync_owed_of";
    ALIAS_PENDING: "image.alias.nontexture_pending", "Entry::pending and alias::apply_marks";
    STENCIL_SPAN: "image.sparse.stencil_span", "AMD AddrLib Gfx10Lib::ComputeSurfaceInfoMacroTiled and StencilPlane";
    SPARSE_HOST: "image.sparse.host", "sparse::make::State::host and verdict";
    STENCIL_GEOMETRY: "image.sparse.stencil_geometry", "Vulkan VkSparseImageMemoryRequirements.formatProperties and native StencilPlane";
    CARRY_UNITS: "image.sparse.carry_units", "sparse::make::carry_units and State::carry";
    DEPTH_FEED: "image.sparse.register_depth_feed", "sparse::feed::register_depth and DepthLayout";
    REPLAY_BACKING: "image.sparse.replay_backing", "mem::observe_direct_backing, MemState::direct_lifetime and savefmt::MapsMeta.gen0";
    REPLAY_ALIAS: "image.sparse.replay_alias", "mem::direct_physical_alias as used by MemState::map";
    REPLAY_RESIDENCY: "image.sparse.replay_residency", "mem::unmapped_runs and sparse::units::state_of";
    REPLAY_DENSE: "image.sparse.replay_dense_layer", "dense::layer_action and saved frame-start residency";
    REMAP_LAYOUT: "image.sparse.remap_layout", "NativeLayout and PlaneLayout::check_map_layout";
    REMAP_COPIES: "image.sparse.remap_copies", "Vulkan VUID-vkCmdCopyBufferToImage-commandBuffer-07739 and VUID-VkBufferImageCopy-aspectMask-09103";
    DENSE_DEPTH: "image.sparse.dense_depth_route", "sparse::depth_remap::depth_meets, depth and stencil layout";
    DENSE_QUEUE: "image.sparse.dense_copy_queue", "Vulkan VUID-vkCmdCopyBufferToImage-commandBuffer-07739 and native graphics-queue route";
    DENSE_MSAA: "image.sparse.dense_msaa", "Vulkan shaderStorageImageMultisample and native msaaimg::store_refusal";
    HTILE_FILL: "image.depth.pending_htile_fill", "depth_layout::PlaneLayout::raw_metadata and metaclear::Pending::find";
    SINGLE_SAMPLE_INGEST: "image.depth.single_sample_ingest", "sparse::depth_remap::ingest_incoming and per-region refusals";
    REFUSED_REGIONS: "image.sparse.apply_refused_regions", "DepthContents and sparse::depth_remap::apply_incoming";
    TABLE_NOTE: "image.fence.table_note", "ring::TableNote and diagnostic (queue, sequence) identity";
    TABLE_FORM: "image.fence.table_index_or_mask", "rdna::translate::ring table gate index/mask encodings";
    FOLD_DUPLICATE: "image.fence.fold_duplicate", "ring::read_holes_with diagnostic (queue, sequence, code, key) identity";
    WRITER_PREFIX: "image.fence.writer_prefix", "resolve::Mark and command-time Unrun log";
    OBSERVED_SLOT: "image.fence.observed_stencil_or_colour_slot", "rdna::translate::ring USE_IMAGE and resolver slot mark";
    GLOBAL_TAINT: "image.fence.global_taint", "resolve::strict_check_into earliest actual failed USE sequence";
    PICTURE_JOBS: "image.fence.picture_jobs", "resolve::record_picture_batches and native descriptor ring job limit";
    PICTURE_BEGIN: "image.fence.picture_batch_begin", "prtpics::descriptor::Ring::begin_batch pending fence";
    PICTURE_RECORD: "image.fence.picture_batch_record", "resolve::Resolver::record_pictures actual return";
    PICTURE_WAIT: "image.fence.picture_intermediate_wait", "Vulkan vkWaitForFences and native VkRecorder::submit_wait";
    PICTURE_ENTRIES: "image.fence.picture_batch_entries", "rdna::translate::ring USE ABI and prtpics::descriptor::Ring::drain_after_fence";
}

pub(crate) const MAP_LOG_RESIDUAL: &str = "kernel map log records generation and range only, mem.rs";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MapCase {
    Direct, Unmapped, Reserved, Inaccessible, Flexible, Module, Internal, Overflow,
    Disjoint, Aliased, Resident, NonResident, Mixed, DenseKept, DenseZeroed, DenseRefilled,
    EmptyRange, Discontinuous, AllocationLifetime,
}

impl MapCase {
    const ALL: &[Self] = &[
        Self::Direct, Self::Unmapped, Self::Reserved, Self::Inaccessible, Self::Flexible, Self::Module, Self::Internal,
        Self::Overflow, Self::Disjoint, Self::Aliased, Self::Resident, Self::NonResident, Self::Mixed,
        Self::DenseKept, Self::DenseZeroed, Self::DenseRefilled, Self::EmptyRange, Self::Discontinuous,
        Self::AllocationLifetime,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Direct => "direct_accessible",
            Self::Unmapped => "unmapped",
            Self::Reserved => "reserved",
            Self::Inaccessible => "direct_no_access",
            Self::Flexible => "flexible",
            Self::Module => "module",
            Self::Internal => "internal",
            Self::Overflow => "backing_offset_overflow",
            Self::EmptyRange => "empty_backing_extent",
            Self::Discontinuous => "direct_physical_discontinuity",
            Self::AllocationLifetime => "direct_allocation_lifetime_unproven",
            Self::Disjoint => "no_cross_plane_physical_overlap",
            Self::Aliased => "cross_plane_physical_overlap",
            Self::Resident => "whole_unit_resident",
            Self::NonResident => "whole_unit_nonresident",
            Self::Mixed => "prt_bind_granularity",
            Self::DenseKept => "dense_layer_unchanged",
            Self::DenseZeroed => "dense_layer_needs_zero",
            Self::DenseRefilled => "dense_layer_needs_refill",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MapBranch {
    Backing(BackingMarker),
    Alias(AliasMarker),
    UnitCoherent,
    UnitCut,
    DenseStable,
    DenseChanged,
}

#[derive(Clone, Copy)]
pub(crate) struct MapDecision {
    rule: Rule,
    branch: Option<MapBranch>,
    pass: bool,
    case: MapCase,
}

impl MapDecision {
    pub(crate) fn case(self) -> MapCase { self.case }
    pub(crate) fn reason(self) -> Option<&'static str> { (!self.pass).then_some(self.case.name()) }
}

/// Convert the production predicate's result to the image audit's vocabulary.
pub(crate) fn backing_decision(check: crate::mem::DirectBackingCheck, marker: Option<BackingMarker>) -> MapDecision {
    use crate::mem::{DirectBackingRefusal as Refusal, VmaKind};
    let case = match check.result() {
        Ok(_) => {
            return MapDecision { rule: REPLAY_BACKING, branch: marker.map(MapBranch::Backing), pass: true, case: MapCase::Direct };
        }
        Err(Refusal::Unmapped) => MapCase::Unmapped,
        Err(Refusal::Inaccessible) => MapCase::Inaccessible,
        Err(Refusal::Overflow) => MapCase::Overflow,
        Err(Refusal::OtherKind(VmaKind::Reserved)) => MapCase::Reserved,
        Err(Refusal::OtherKind(VmaKind::Flexible)) => MapCase::Flexible,
        Err(Refusal::OtherKind(VmaKind::Module)) => MapCase::Module,
        Err(Refusal::OtherKind(VmaKind::Internal)) => MapCase::Internal,
        Err(Refusal::OtherKind(VmaKind::Direct)) => unreachable!("direct is the admitted kind"),
        Err(Refusal::EmptyRange) => MapCase::EmptyRange,
        Err(Refusal::Discontinuous) => MapCase::Discontinuous,
        Err(Refusal::AllocationLifetime) => MapCase::AllocationLifetime,
    };
    MapDecision { rule: REPLAY_BACKING, branch: marker.map(MapBranch::Backing), pass: false, case }
}

pub(crate) fn alias_decision(check: crate::mem::DirectPhysicalAlias<()>, marker: Option<AliasMarker>) -> MapDecision {
    if check.existing().is_some() {
        MapDecision { rule: REPLAY_ALIAS, branch: marker.map(MapBranch::Alias), pass: false, case: MapCase::Aliased }
    } else {
        MapDecision { rule: REPLAY_ALIAS, branch: marker.map(MapBranch::Alias), pass: true, case: MapCase::Disjoint }
    }
}

pub(crate) fn replay_residency(nonres: &[(u64, u64)], ranges: &[(u64, u64)]) -> MapDecision {
    use crate::gpu::native_frame::images::sparse::{Residency, units::state_of};
    match state_of(nonres, 0, ranges) {
        None => MapDecision { rule: REPLAY_RESIDENCY, branch: Some(MapBranch::UnitCut), pass: false, case: MapCase::Mixed },
        Some(residency) => MapDecision { rule: REPLAY_RESIDENCY, branch: Some(MapBranch::UnitCoherent), pass: true,
            case: if residency == Residency::Resident { MapCase::Resident } else { MapCase::NonResident } },
    }
}

pub(crate) fn replay_dense(was: &[(u64, u64)], now: &[(u64, u64)], range: (u64, u64)) -> MapDecision {
    use crate::gpu::native_frame::images::sparse::dense::{Action, layer_action};
    let case = match layer_action(was, now, range) {
        None => return MapDecision { rule: REPLAY_DENSE, branch: Some(MapBranch::DenseStable), pass: true, case: MapCase::DenseKept },
        Some(Action::Zero) => MapCase::DenseZeroed,
        Some(Action::Refill) => MapCase::DenseRefilled,
    };
    MapDecision { rule: REPLAY_DENSE, branch: Some(MapBranch::DenseChanged), pass: false, case }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct MapChecks {
    rule: Option<Rule>,
    passes: u32,
    fails: u32,
}

impl MapChecks {
    pub(crate) fn add(&mut self, decision: MapDecision) {
        assert_eq!(*self.rule.get_or_insert(decision.rule), decision.rule);
        let mask = 1 << decision.case as u32;
        if decision.pass { self.passes |= mask; } else { self.fails |= mask; }
    }

    pub(crate) fn depends(self) -> bool { self.passes != 0 && self.fails != 0 }
    pub(crate) fn fails_for_all(self) -> bool { self.passes == 0 && self.fails != 0 }
    pub(crate) fn passes_for_all(self) -> bool { self.passes != 0 && self.fails == 0 }

    fn names(bits: u32) -> String {
        let names = MapCase::ALL.iter().filter(|&&case| bits & (1 << case as u32) != 0).map(|&case| case.name());
        if bits == 0 { "empty".to_owned() } else { names.collect::<Vec<_>>().join(",") }
    }
}

/// A partition of only the missing operand, with the compared value held fixed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Domain {
    MapResults(MapChecks),
    /// All subsets of the applicable COLOR, DEPTH and STENCIL bits.
    CopyAspects { graphics_queue: bool, pass_bits: u8 },
    /// A known copy aspect mask; both recorder queue types are possible.
    CopyQueues { aspects: u32, pass_bits: u8 },
    /// The index is known and the command's note did not supply its entry count.
    TableCount { index: u32 },
    /// The note gives the count and the table gate supplies a u32 index.
    TableIndex { count: u32 },
    /// Each bit in the u64 is independently a null table entry.
    TableMask,
    /// `read_holes_with` keys by queue, sequence, normalized code and value.
    FoldIdentity { empty_prefix: bool },
    /// Only compatible reports can advance to the guest-plane check.
    StencilRequirement { guest_plane: bool },
    /// Missing layout with a known registered plane. The native plane check
    /// partitions candidates by exact shape and backing equivalence.
    RemapLayout { matching_layout_possible: bool },
    /// Colour has no DB-plane identity check once a native layout is present.
    RemapColour,
}

impl Domain {
    pub(in crate::gpu::native_frame) fn depends(self) -> bool {
        self.class() == "DEPENDS"
    }

    pub(in crate::gpu::native_frame) fn fails_for_all(self) -> bool {
        self.class() == "FAILS-FOR-ALL"
    }

    fn class(self) -> &'static str {
        match self {
            Self::MapResults(checks) if checks.passes_for_all() => "PASSES-FOR-ALL",
            Self::MapResults(checks) if checks.fails_for_all() => "FAILS-FOR-ALL",
            Self::CopyAspects { pass_bits: 0xff, .. } | Self::CopyQueues { pass_bits: 3, .. } | Self::FoldIdentity { empty_prefix: true } | Self::RemapColour => "PASSES-FOR-ALL",
            Self::CopyAspects { pass_bits: 0, .. } | Self::CopyQueues { pass_bits: 0, .. }
            | Self::TableCount { index: u32::MAX } | Self::TableIndex { count: 0 }
            | Self::StencilRequirement { guest_plane: false }
            | Self::RemapLayout { matching_layout_possible: false } => "FAILS-FOR-ALL",
            _ => "DEPENDS",
        }
    }

    pub(in super::super) fn template(self, reason: &str) -> String {
        let partition = match self {
            Self::MapResults(checks) => format!("domain=guest_map_results pass={} fail={}", MapChecks::names(checks.passes), MapChecks::names(checks.fails)),
            Self::CopyAspects { graphics_queue, pass_bits } =>
                format!("domain=COLOR|DEPTH|STENCIL_subsets pass_bits={pass_bits:#x} fail_bits={:#x} graphics_queue={graphics_queue}", !pass_bits),
            Self::CopyQueues { aspects, pass_bits } =>
                format!("domain=non_graphics,graphics aspects={aspects:#x} pass_bits={pass_bits:#x} fail_bits={:#x} failing_case=depth_stencil_copy_requires_graphics", 3 ^ pass_bits),
            Self::TableCount { index: u32::MAX } => "domain=u32 field=count pass=empty fail=all".to_owned(),
            Self::TableCount { index } => format!("domain=u32 field=count index={index} pass={}..=4294967295 fail=0..={index}", index + 1),
            Self::TableIndex { count: 0 } => "domain=u32 field=index pass=empty fail=all".to_owned(),
            Self::TableIndex { count } => format!("domain=u32 field=index count={count} pass=0..{} fail={count}..=4294967295", count - 1),
            Self::TableMask => "domain=u64 field=entry_mask pass=1..=18446744073709551615 fail=0".to_owned(),
            Self::FoldIdentity { empty_prefix: true } => "domain=queue,seq,code,key pass=all fail=empty prefix=empty".to_owned(),
            Self::FoldIdentity { empty_prefix: false } =>
                "domain=queue,seq,code,key pass=identity_absent_from_ring_prefix fail=identity_present_in_ring_prefix".to_owned(),
            Self::StencilRequirement { guest_plane: false } =>
                "domain=combined_image_sparse_requirements pass=empty fail=all guest_stencil_layout=unavailable".to_owned(),
            Self::StencilRequirement { guest_plane: true } =>
                "domain=combined_image_sparse_requirements pass=nonzero_granularity,format_offer_match,one_shared_or_unique_depth_and_stencil,at_most_one_metadata fail=any_condition_false guard=guest_stencil_layout_known".to_owned(),
            Self::RemapLayout { matching_layout_possible: false } =>
                "domain=native_layout_candidates pass=empty fail=all held_plane_check=failed".to_owned(),
            Self::RemapLayout { matching_layout_possible: true } =>
                "domain=native_layout_candidates pass=non_repacked_thin_layout,matching_base,dimensions,swizzle,element_width,pitch,stride,samples,levels,layers fail=any_condition_false guard=registered_plane_and_copy_route".to_owned(),
            Self::RemapColour => "domain=native_layout_candidates pass=all fail=empty guard=colour_without_db_plane".to_owned(),
        };
        format!("mode=OVER-VALUES outcome={} {partition} coverage=exact_partition reason={reason}", self.class())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NativeKind {
    Predicate,
    Decisive(MapBranch, bool),
    ShadowDomain,
}

/// Captures provenance independently of the outcome printed for this visit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::issue::allwhy::what_if) struct NativePredicate(Rule, NativeKind);

impl NativePredicate {
    pub(in crate::gpu::native_frame::issue::allwhy::what_if) fn branch_suffix(self) -> &'static str {
        match self.1 {
            NativeKind::ShadowDomain => " native_kind=shadow_domain",
            NativeKind::Decisive(MapBranch::Backing(marker), _) => match marker.branch() {
                BackingBranch::Direct => " native_branch=direct_backing native_outcome=pass",
                BackingBranch::EmptyRange => " native_branch=empty_backing_extent native_outcome=fail",
                BackingBranch::MissingMapping => " native_branch=missing_mapping native_outcome=fail",
                BackingBranch::OtherKind => " native_branch=non_direct_mapping native_outcome=fail",
                BackingBranch::Inaccessible => " native_branch=inaccessible_mapping native_outcome=fail",
                BackingBranch::MissingOffset => " native_branch=missing_physical_offset native_outcome=fail",
                BackingBranch::OffsetOverflow => " native_branch=physical_offset_overflow native_outcome=fail",
                BackingBranch::Discontinuous => " native_branch=discontinuous_backing native_outcome=fail",
                BackingBranch::MissingBase => " native_branch=missing_physical_base native_outcome=fail",
                BackingBranch::EndOverflow => " native_branch=physical_end_overflow native_outcome=fail",
                BackingBranch::AllocationLifetime => " native_branch=allocation_lifetime native_outcome=fail",
            },
            NativeKind::Decisive(MapBranch::Alias(marker), _) => match marker.branch() {
                AliasBranch::Disjoint => " native_branch=disjoint_backings native_outcome=pass",
                AliasBranch::Overlap => " native_branch=overlapping_backings native_outcome=fail",
            },
            NativeKind::Decisive(MapBranch::UnitCoherent, true) => " native_branch=coherent_unit native_outcome=pass",
            NativeKind::Decisive(MapBranch::UnitCut, false) => " native_branch=cut_unit native_outcome=fail",
            NativeKind::Decisive(MapBranch::DenseStable, true) => " native_branch=dense_layer_unchanged native_outcome=pass",
            NativeKind::Decisive(MapBranch::DenseChanged, false) => " native_branch=dense_layer_changed native_outcome=fail",
            _ => "",
        }
    }

    pub(super) fn is_decision(self) -> bool {
        self.1 != NativeKind::ShadowDomain
    }
}

/// Operations whose real native result must be reported as an exact observation.
#[derive(Clone, Copy)]
pub(crate) enum CheckResult {
    StencilRequirements,
    RemapLayout,
    RemapCopies,
    PictureBegin,
    PictureRecord,
    PictureWait,
}

/// Producer facts. No variant accepts a precomputed WhatIf outcome.
#[derive(Clone, Copy)]
pub(crate) enum Predicate {
    Missing(&'static str),
    Outside(&'static str),
    Domain(Domain),
    StencilModes(u64),
    StencilLayout(Option<u64>, bool),
    Result(CheckResult, Result<(), &'static str>),
    TableNote { index: u32, count: Option<u32> },
    TableIndex { index: u32, count: u32 },
    TableMask(u64),
    FoldInsertion(bool),
    ResolverPrefix { writer: bool, unknown: u64 },
    ResolverSlot { unproven: bool },
    ResolverTaint { failed: bool },
    Pictures { jobs: usize, limit: usize },
    PictureLayout { result: Result<(), &'static str>, after_wait: bool },
    PictureRecordLayout(Result<(), &'static str>),
    PictureDispatched(bool),
    PictureEntry { code: u32, tainted: bool },
    PictureCapacity { overflow: bool },
    ArenaCoverage { newer: bool },
    ArenaRoute { device: bool },
    SyncRefusal { refusal: Option<&'static str>, proof: &'static str },
    SyncOwed { owed: bool, proof: &'static str },
    AliasPending { texture: bool },
    SparseHost(Result<(), &'static str>),
    CarryOverlap(usize),
    DepthRegistration(Result<(), &'static str>),
    DepthIntersection(bool),
    DenseCopyQueue { result: Result<(), &'static str>, range_proven: bool },
    DenseMsaa(Option<&'static str>),
    HtileFill { present: bool, proof: &'static str },
    Ingest { refusal: Option<&'static str>, specimen: &'static str },
    RefusedRegion(Option<&'static str>),
    ReplayDecision(MapDecision),
    ReplayDomain(Rule, MapChecks),
}

impl Predicate {
    fn rule(self) -> Option<Rule> {
        Some(match self {
            Self::Missing(_) | Self::Outside(_) => return None,
            Self::Domain(domain) => match domain {
                Domain::MapResults(_) => return None,
                Domain::CopyAspects { .. } | Domain::CopyQueues { .. } => REMAP_COPIES,
                Domain::TableCount { .. } | Domain::TableIndex { .. } | Domain::TableMask => TABLE_FORM,
                Domain::FoldIdentity { .. } => FOLD_DUPLICATE,
                Domain::StencilRequirement { .. } => STENCIL_GEOMETRY,
                Domain::RemapLayout { .. } | Domain::RemapColour => REMAP_LAYOUT,
            },
            Self::Result(check, _) => match check {
                CheckResult::StencilRequirements => STENCIL_GEOMETRY,
                CheckResult::RemapLayout => REMAP_LAYOUT,
                CheckResult::RemapCopies => REMAP_COPIES,
                CheckResult::PictureBegin => PICTURE_BEGIN,
                CheckResult::PictureRecord => PICTURE_RECORD,
                CheckResult::PictureWait => PICTURE_WAIT,
            },
            Self::StencilModes(_) | Self::StencilLayout(..) => STENCIL_SPAN,
            Self::TableNote { .. } => TABLE_NOTE,
            Self::TableIndex { .. } | Self::TableMask(_) => TABLE_FORM,
            Self::FoldInsertion(_) => FOLD_DUPLICATE,
            Self::ResolverPrefix { .. } => WRITER_PREFIX,
            Self::ResolverSlot { .. } => OBSERVED_SLOT,
            Self::ResolverTaint { .. } => GLOBAL_TAINT,
            Self::Pictures { .. } => PICTURE_JOBS,
            Self::PictureLayout { after_wait: false, .. } => PICTURE_BEGIN,
            Self::PictureLayout { after_wait: true, .. } => PICTURE_WAIT,
            Self::PictureRecordLayout(_) | Self::PictureDispatched(_) => PICTURE_RECORD,
            Self::PictureEntry { .. } | Self::PictureCapacity { .. } => PICTURE_ENTRIES,
            Self::ArenaCoverage { .. } => REFILL_NEWER,
            Self::ArenaRoute { .. } => REFILL_ROUTE,
            Self::SyncRefusal { .. } | Self::SyncOwed { .. } => REFILL_SYNC,
            Self::AliasPending { .. } => ALIAS_PENDING,
            Self::SparseHost(_) => SPARSE_HOST,
            Self::CarryOverlap(_) => CARRY_UNITS,
            Self::DepthRegistration(_) => DEPTH_FEED,
            Self::DepthIntersection(_) => DENSE_DEPTH,
            Self::DenseCopyQueue { .. } => DENSE_QUEUE,
            Self::DenseMsaa(_) => DENSE_MSAA,
            Self::HtileFill { .. } => HTILE_FILL,
            Self::Ingest { .. } => SINGLE_SAMPLE_INGEST,
            Self::RefusedRegion(_) => REFUSED_REGIONS,
            Self::ReplayDecision(decision) => decision.rule,
            Self::ReplayDomain(_, checks) => return checks.rule,
        })
    }

    pub(super) fn visit(self, origin: super::Origin, rule: Rule, part: u8,
        value: Option<u64>, reason: Option<&'static str>,
    ) -> super::Visit {
        use crate::gpu::native_frame::ring::{USE_KEYMISS_WORDS, table_index_fits};
        use rdna::translate::ring::{USE_BUFFER, USE_IMAGE, USE_LOAD};
        // Residuals and inapplicable branches cannot satisfy pass/fail coverage.
        // All other predicate results must belong to their declared rule.
        let native_kind = match self {
            Self::Missing(_) | Self::Outside(_) => None,
            Self::ReplayDecision(decision) => Some(match decision.branch {
                Some(branch) => NativeKind::Decisive(branch, decision.pass),
                None => NativeKind::Predicate,
            }),
            Self::ReplayDomain(declared, _) if declared != rule => None,
            Self::ReplayDomain(_, _) | Self::Domain(_) | Self::StencilModes(_) => Some(NativeKind::ShadowDomain),
            _ => Some(NativeKind::Predicate),
        };
        let native = native_kind
            .filter(|_| self.rule().is_none_or(|expected| expected == rule))
            .map(|kind| NativePredicate(rule, kind));
        let mut reason = reason;
        let outcome = match self {
            Self::Missing(input) => Outcome::Unresolved(input),
            Self::Outside(cause) => Outcome::NotApplicable(cause),
            Self::Domain(domain) => Outcome::ImageFenceDomain(domain),
            Self::StencilModes(pass_bits) => Outcome::Finite { encodings: 32, pass_bits },
            Self::StencilLayout(Some(_), _) => Outcome::Exact(true),
            Self::StencilLayout(None, true) => Outcome::Exact(false),
            Self::StencilLayout(None, false) => Outcome::Unresolved("stencil_plane_guest_base"),
            Self::Result(_, result) => Outcome::Exact(result.is_ok()),
            Self::TableNote { index, count } => match count {
                Some(count) => assumed(table_index_fits(index, count), "matching_command_table_note"),
                None => Outcome::Unresolved("matching_command_table_note_and_count"),
            },
            Self::TableIndex { index, count } => Outcome::Exact(table_index_fits(index, count)),
            Self::TableMask(mask) => Outcome::Exact(mask != 0),
            Self::FoldInsertion(first) => Outcome::Exact(first),
            Self::ResolverPrefix { writer, unknown } => tainted(!writer && unknown == 0, "fenced_buffer_use_and_command_time_writer_prefix"),
            Self::ResolverSlot { unproven } => tainted(!unproven, "use_image_equals_fenced_binding_and_slot"),
            Self::ResolverTaint { failed } => tainted(!failed, "fenced_uses_and_command_time_marks"),
            Self::Pictures { jobs, limit } => assumed(jobs != 0 && (1..=crate::gpu::native_frame::resolve::MAX_JOBS).contains(&limit),
                "resolver_selected_picture_route"),
            Self::PictureLayout { result, after_wait } => assumed(result.is_ok(),
                if after_wait { "intermediate_picture_fence_completed" } else { "prior_picture_batch_has_fenced" }),
            Self::PictureRecordLayout(result) => assumed(result.is_ok(), "picture_batch_available_for_encoding"),
            Self::PictureDispatched(dispatched) => Outcome::Exact(dispatched),
            Self::PictureEntry { code, tainted: observed } => {
                let known = matches!(code, USE_BUFFER | USE_IMAGE | USE_LOAD | USE_KEYMISS_WORDS)
                    || code == rdna::kernels::USE_POINTER_CANONICAL;
                if !known { reason = Some("picture_resolver_use_code_unknown"); }
                if observed { tainted(known, "picture_entry_equals_fenced_resolver_output") } else { Outcome::Exact(known) }
            }
            Self::PictureCapacity { overflow } => tainted(!overflow, "fenced_picture_ring_with_unrecorded_entries"),
            Self::ArenaCoverage { newer } => tainted(newer, "arena_write_coverage_at_image_layer_stamp"),
            Self::ArenaRoute { device } => tainted(device, "arena_source_equals_command_time_writer"),
            Self::SyncRefusal { refusal, proof } => tainted(refusal.is_none(), proof),
            Self::SyncOwed { owed, proof } => tainted(owed, proof),
            Self::AliasPending { texture } => assumed(!texture, "alias_cells_invalidated"),
            Self::SparseHost(route) => assumed(route.is_ok(), "sparse_binder_attached"),
            Self::CarryOverlap(matches) => assumed(matches != 0, "prior_sparse_image_identity"),
            Self::DepthRegistration(result) => assumed(result.is_ok(), "scoped_sparse_feed_attached"),
            Self::DepthIntersection(meets) => assumed(meets, "tracked_depth_plane_identity"),
            Self::DenseCopyQueue { result, range_proven: true } => Outcome::Exact(result.is_ok()),
            Self::DenseCopyQueue { result, range_proven: false } => assumed(result.is_ok(), "depth_copy_bytes_in_range"),
            Self::DenseMsaa(refusal) => assumed(refusal.is_none(), "msaa_fragment_layout_available"),
            Self::HtileFill { present, proof } => tainted(present, proof),
            Self::Ingest { refusal, specimen } => tainted(refusal.is_none(), specimen),
            Self::RefusedRegion(refusal) => tainted(refusal.is_none(), "recorded_incoming_regions_and_refusals"),
            Self::ReplayDecision(decision) => Outcome::Exact(decision.pass),
            Self::ReplayDomain(_, domain) => Outcome::ImageFenceDomain(Domain::MapResults(domain)),
        };
        let native = native.map(|marker| {
            if matches!(outcome, Outcome::ImageFenceDomain(_) | Outcome::Finite { .. }) {
                NativePredicate(marker.0, NativeKind::ShadowDomain)
            } else {
                marker
            }
        });
        super::Visit { origin, rule, part, outcome, value, reason, predicate: None, native }
    }
}

pub(crate) fn residual(visits: &mut Visits, rule: Rule, input: &'static str, value: Option<u64>) {
    visits.native_check(rule, 0, Predicate::Missing(input), value, None);
}

pub(crate) fn tainted(pass: bool, specimen: &'static str) -> Outcome {
    Outcome::ImageFenceTainted { pass, specimen }
}

pub(crate) fn assumed(pass: bool, proof: &'static str) -> Outcome {
    Outcome::Assumed { pass, proof }
}

#[cfg(test)]
impl Visits {
    pub(crate) fn fence_outcomes(&self, rule: Rule) -> Vec<Outcome> {
        self.items.iter().filter(|visit| visit.rule == rule).map(|visit| visit.outcome).collect()
    }

    pub(crate) fn fence_records(&self, rule: Rule) -> Vec<(u8, Option<u64>, Outcome)> {
        self.items.iter().filter(|visit| visit.rule == rule).map(|visit| (visit.part, visit.value, visit.outcome)).collect()
    }
}

#[cfg(test)]
impl super::Scope {
    pub(crate) fn fence_outcomes(&self, rule: Rule) -> Vec<Outcome> {
        self.image_visits.iter().filter(|visit| visit.rule == rule).map(|visit| visit.outcome).collect()
    }

    pub(crate) fn fence_records(&self, rule: Rule) -> Vec<(u8, Option<u64>, Outcome, Option<&'static str>)> {
        self.image_visits.iter().filter(|visit| visit.rule == rule)
            .map(|visit| (visit.part, visit.value, visit.outcome, visit.reason)).collect()
    }

    pub(crate) fn fence_part_outcomes(&self, rule: Rule, part: u8) -> Vec<Outcome> {
        self.image_visits.iter().filter(|visit| visit.rule == rule && visit.part == part).map(|visit| visit.outcome).collect()
    }
}

#[cfg(test)]
#[derive(Default)]
pub(in crate::gpu::native_frame) struct Witnesses(std::collections::BTreeMap<&'static str, Witness>);

#[cfg(test)]
#[derive(Default)]
struct Witness {
    modes: std::collections::BTreeSet<char>,
    cases: std::collections::BTreeSet<(char, bool)>,
}

#[cfg(test)]
impl Witnesses {
    pub(in crate::gpu::native_frame) fn record(&mut self, rule: Rule, visits: &Visits) {
        self.record_visits(rule, &visits.items);
    }

    pub(in crate::gpu::native_frame) fn record_scope(&mut self, rule: Rule, scope: &super::Scope) {
        self.record_visits(rule, &scope.image_visits);
    }

    fn record_visits(&mut self, rule: Rule, visits: &[super::Visit]) {
        let record = self.0.entry(rule.id).or_default();
        for visit in visits.iter().filter(|visit| visit.rule == rule) {
            if matches!(visit.outcome, Outcome::Unresolved(_) | Outcome::NotApplicable(_)) {
                continue;
            }
            assert!(visit.native.is_some_and(|mark| mark.0 == visit.rule), "{}: scripted, unmarked or misattributed witness {visit:?}", rule.id);
            let (mode, pass) = match visit.outcome {
                Outcome::Exact(pass) => ('E', pass),
                Outcome::Assumed { pass, .. } => ('P', pass),
                Outcome::ImageFenceTainted { pass, .. } => ('T', pass),
                Outcome::ImageFenceDomain(_) | Outcome::Finite { .. } => {
                    assert_eq!(visit.native.unwrap().1, NativeKind::ShadowDomain);
                    record.modes.insert('V');
                    continue;
                }
                _ => continue,
            };
            let kind = visit.native.unwrap().1;
            let witnessed = match (rule, kind) {
                (REPLAY_BACKING, NativeKind::Decisive(MapBranch::Backing(marker), outcome)) =>
                    marker.pass() == pass && outcome == pass && (marker.branch() == BackingBranch::Direct) == pass,
                (REPLAY_ALIAS, NativeKind::Decisive(MapBranch::Alias(marker), outcome)) =>
                    marker.pass() == pass && outcome == pass && (marker.branch() == AliasBranch::Disjoint) == pass,
                (REPLAY_RESIDENCY, NativeKind::Decisive(branch, outcome)) =>
                    outcome == pass && branch == if pass { MapBranch::UnitCoherent } else { MapBranch::UnitCut },
                (REPLAY_DENSE, NativeKind::Decisive(branch, outcome)) =>
                    outcome == pass && branch == if pass { MapBranch::DenseStable } else { MapBranch::DenseChanged },
                (REPLAY_BACKING | REPLAY_ALIAS | REPLAY_RESIDENCY | REPLAY_DENSE, _) => false,
                (_, NativeKind::Predicate) => true,
                _ => false,
            };
            assert!(witnessed, "{}: witness did not reach the deciding branch", rule.id);
            record.modes.insert(mode);
            record.cases.insert((mode, pass));
        }
    }
}

#[cfg(test)]
#[test]
#[should_panic(expected = "scripted, unmarked or misattributed witness")]
fn witness_rejects_scripted_outcomes() {
    let mut visits = Visits::default();
    visits.check(PICTURE_WAIT, 0, Outcome::Exact(true), None, None);
    Witnesses::default().record(PICTURE_WAIT, &visits);
}

#[cfg(test)]
#[test]
#[should_panic(expected = "scripted, unmarked or misattributed witness")]
fn witness_rejects_outcomes_from_another_rule() {
    let mut visits = Visits::default();
    visits.native_check(REMAP_LAYOUT, 0, Predicate::TableMask(1), None, None);
    Witnesses::default().record(REMAP_LAYOUT, &visits);
}

#[cfg(test)]
#[test]
#[should_panic(expected = "witness did not reach the deciding branch")]
fn witness_rejects_a_branch_name_assigned_after_the_memory_check() {
    let check = crate::mem::direct_physical_alias(
        [(0, 8)].into_iter(),
        || [((), (8, 16))].into_iter(),
    );
    let mut visits = Visits::default();
    visits.native_check(REPLAY_ALIAS, 0, Predicate::ReplayDecision(alias_decision(check, None)),
        None, Some("disjoint_backings"));
    Witnesses::default().record(REPLAY_ALIAS, &visits);
}

#[cfg(test)]
#[test]
fn shadow_memory_partitions_count_as_domain_evaluations_only() {
    let mut marker = None;
    let check = crate::mem::observe_direct_physical_alias(
        [(0, 8)].into_iter(),
        || [((), (8, 16))].into_iter(),
        |branch| marker = Some(branch),
    );
    let mut checks = MapChecks::default();
    checks.add(alias_decision(check, marker));
    let mut visits = Visits::default();
    visits.native_check(REPLAY_ALIAS, 0, Predicate::ReplayDomain(REPLAY_ALIAS, checks), None, None);
    let marker = visits.items[0].native.unwrap();
    assert_eq!(marker.1, NativeKind::ShadowDomain);
    let mut witnesses = Witnesses::default();
    witnesses.record(REPLAY_ALIAS, &visits);
    let record = &witnesses.0[REPLAY_ALIAS.id];
    assert!(record.modes.contains(&'V'));
    assert!(record.cases.is_empty());
}

#[cfg(test)]
#[test]
fn wifimg_fence_witness_audit() {
    use crate::gpu::native_frame::{images, prtpics, resolve, ring};
    let mut witnesses = Witnesses::default();
    ring::tests::wifimg_fence_table_proof_and_folds_keep_queue_identity(&mut witnesses);
    resolve::tests::the_strict_check_names_the_cpus_own_hole_and_taints_after_the_first(&mut witnesses);
    prtpics::descriptor::tests::wifimg_fence_wait_and_overflow_witnesses(&mut witnesses);
    images::wifimg_fence_witnesses(&mut witnesses);

    let owned: std::collections::BTreeSet<_> = OWNED.iter().map(|rule| rule.id).collect();
    assert_eq!(owned.len(), 32);
    let mut missing = Vec::new();
    let mut found = std::collections::BTreeSet::new();
    for line in super::CATALOGUE.lines().skip(1) {
        let fields: Vec<_> = line.split('\t').collect();
        if !owned.contains(fields[1]) { continue; }
        let id = fields[1];
        let mode = fields[4].chars().next().unwrap_or('?');
        if !found.insert(id) { missing.push(format!("{id}: duplicate catalogue row")); }
        let witness = witnesses.0.get(id);
        if !witness.is_some_and(|w| fields[4].len() == 1 && w.modes.contains(&mode)) {
            missing.push(format!("{id}: missing {mode} evaluation"));
        }
        let fixture_mode = if mode == 'V' { 'E' } else { mode };
        if !witness.is_some_and(|w| w.cases.contains(&(fixture_mode, true))) { missing.push(format!("{id}: missing pass witness")); }
        if !witness.is_some_and(|w| w.cases.contains(&(fixture_mode, false))) { missing.push(format!("{id}: missing fail witness")); }
    }
    for id in owned.difference(&found) { missing.push(format!("{id}: missing catalogue row")); }
    assert!(missing.is_empty(), "wifimg native predicate witness audit:\n{}", missing.join("\n"));
}
