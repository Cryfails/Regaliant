//! Draw-family rules from allwhy6-plan.md, Implicit skips and coverage closure.
//! These visits carry scoped evidence and never grant a native proof.

pub(in crate::gpu::native_frame) mod indirect;
pub(in crate::gpu::native_frame) mod stage_t;
pub(in crate::gpu::native_frame) mod attach_t;
pub(in crate::gpu::native_frame) mod writer_set_t;

use super::{At, Blocker, Check, GuestRange, Outcome, Rule, Scope, Unrun};
use crate::gpu::native_frame::issue::seam::{BookRef, UnrunBook};
use rdna::kernels::{DrawArgField, DrawArgWitness};
use rdna::seal::{Evaluation, Input, Occurrence, On, Provenance, RowKey};
use crate::gpu::native_frame::draw::{DrawBranch, DrawGate, ProductionCheck, survey::SurveyPredicate};
use std::collections::HashMap;

pub(crate) const REGISTERS: &str = "AMD Mesa gfx103.json; AGC register writers and CLEAR_STATE";
pub(crate) const INERT_DEPTH_SETUP: DrawRule = DrawRule::new(
    "draw.inert_depth_setup", "-", "Vulkan VkImageViewCreateInfo; native image-store admission",
);
pub(crate) const RESOLVE_EXTENT_ROW: RowKey<'static> = RowKey {
    family: "wifdraw",
    owner: "draw/survey.rs::record_resolve_extent => draw.rs::resolve_framebuffer_extent",
    check: "draw.resolve.recording_extent",
    part: "0",
    prerequisite: "zero-origin decoded resolve against the reported width and height limits before recording",
};

const ATTACHMENT_CELL_ROW: RowKey<'static> = RowKey {
    family: "wifdraw", owner: "images/attachment.rs::holes", check: "draw.attachment.cell_contents",
    part: "predicate part", prerequisite: "valid colour attachment cell and area",
};

pub(crate) const PACKET: &str = "AMD PAL gfx9_plus_merged_f32_pfp_pm4_packets.h; AGC private draw decoder";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct DrawRule {
    pub(super) id: &'static str,
    pub(super) reason: &'static str,
    pub(super) source: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct RuleId(u32);

#[derive(Default)]
pub(super) struct RuleTable {
    ids: HashMap<DrawRule, RuleId>,
    rules: Vec<DrawRule>,
}

impl RuleTable {
    pub(super) fn intern(&mut self, rule: DrawRule) -> RuleId {
        *self.ids.entry(rule).or_insert_with(|| {
            let id = RuleId(self.rules.len() as u32);
            self.rules.push(rule);
            id
        })
    }

    pub(super) fn get(&self, rule: RuleId) -> DrawRule {
        self.rules[rule.0 as usize]
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(super) struct GuardId(u32);

#[derive(Default)]
pub(super) struct GuardTable {
    ids: HashMap<(&'static str, GuardId), GuardId>,
    clauses: Vec<(&'static str, GuardId)>,
}

impl GuardTable {
    pub(super) fn conjoin(&mut self, outer: &'static str, inner: GuardId) -> GuardId {
        *self.ids.entry((outer, inner)).or_insert_with(|| {
            self.clauses.push((outer, inner));
            GuardId(self.clauses.len() as u32)
        })
    }

    pub(super) fn terms(&self, mut id: GuardId) -> impl Iterator<Item = &'static str> + '_ {
        std::iter::from_fn(move || {
            let (term, next) = *self.clauses.get(id.0.checked_sub(1)? as usize)?;
            id = next;
            Some(term)
        })
    }
}

impl DrawRule {
    pub(crate) const fn new(id: &'static str, reason: &'static str, source: &'static str) -> Self {
        Self { id, reason, source }
    }

    pub(crate) fn id(self) -> &'static str { self.id }
    pub(crate) fn reason(self) -> &'static str { self.reason }
}

/// Closed partitions with every other operand retained. No generated address is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Domain {
    /// The encoded location names no SGPR (zero) or one of the legal words.
    ZeroOrRange { first: u32, last: u32 },
    /// Byte stride is at least one record and is a multiple of four.
    Stride { min: u32 },
    /// Every possible execution-time count word selects a prefix.
    IndirectSelection { max: Option<u32> },
    /// For every unknown value of the two correlated endpoints from the same view word.
    OrderedEndpoints { max: u32 },
    /// The same known max applies to the sum of two independent u32 operands.
    IndexEnd { max: Option<u32>, offset: Option<u32>, count: Option<u32> },
    /// Resolver draw records exempt zero indices, even when firstIndex is out of bounds.
    IndirectIndexEnd { limit: u32, first: Option<u32>, count: Option<u32> },
    /// NUM_SAMPLES and NUM_FRAGMENTS are distinct fields in the same word.
    EqualSampleCounts { sample_max: u8, fragment_max: u8 },
    /// CB/DB base is a 40-bit encoded address in 256-byte units.
    PlaneBase { lo: Option<u32>, hi: Option<u8>, low_mask: u32 },
    EnumSubset { feasible: u64, pass: u64 },
    /// A u32 image-table byte offset divided by the 32-byte descriptor size.
    TableIndex { entries: u32 },
    /// Initial depth/stencil contents have a hole and the writer's cover is absent.
    DepthWriterCover,
    /// An unknown nonempty write may be anywhere the guest memory map permits.
    WriterOverlap { read: Option<(u64, u64)> },
    WriterRead { feasible: u8, pass: u8 },
}

/// The consumer of an ordered writer range. Each role has its own audit row
/// part even when it shares the same production overlap predicate.
#[derive(Clone, Copy, Debug)]
pub(crate) enum WriterRead {
    DirectIndex,
    InstanceIds,
    StageInput,
    ShaderBuffer,
    IndirectArgs,
    IndirectCount,
    IndirectIndex,
    DepthOverwriteFetch,
    TextureMemory,
    TableEntryMemory,
}

impl WriterRead {
    pub(crate) const fn class(self) -> &'static str {
        match self {
            Self::DirectIndex => "direct_index",
            Self::InstanceIds => "instance_ids",
            Self::StageInput => "stage_input",
            Self::ShaderBuffer => "shader_buffer",
            Self::IndirectArgs => "indirect_args",
            Self::IndirectCount => "indirect_count",
            Self::IndirectIndex => "indirect_index",
            Self::DepthOverwriteFetch => "depth_overwrite_fetch",
            Self::TextureMemory => "texture_memory",
            Self::TableEntryMemory => "table_entry_memory",
        }
    }

    const fn row(self) -> RowKey<'static> {
        let (rule, _) = self.rule();
        let prerequisite = match self {
            Self::TextureMemory | Self::TableEntryMemory => "sampled texture memory and image-table slot memory",
            _ => "direct indices, instance IDs, stage input words, shader buffers, indirect arguments, count and indices",
        };
        RowKey { family: "wifdraw", owner: "draw.rs::writer_range_decision", check: rule.id, part: "reader", prerequisite }
    }

    pub(crate) const fn rule(self) -> (DrawRule, u8) {
        let (id, part) = match self {
            Self::DirectIndex => ("draw.writer.buffer_read", 0),
            Self::InstanceIds => ("draw.writer.buffer_read", 1),
            Self::StageInput => ("draw.writer.buffer_read", 2),
            Self::ShaderBuffer => ("draw.writer.buffer_read", 3),
            Self::IndirectArgs => ("draw.writer.buffer_read", 4),
            Self::IndirectCount => ("draw.writer.buffer_read", 5),
            Self::IndirectIndex => ("draw.writer.buffer_read", 6),
            Self::DepthOverwriteFetch => ("draw.writer.buffer_read", 7),
            Self::TextureMemory => ("draw.writer.texture_memory", 0),
            Self::TableEntryMemory => ("draw.writer.texture_memory", 1),
        };
        (DrawRule::new(id, "-", "Unrun::covers / covers_memory; FileHost::valid and guest bounds"), part)
    }
}

const TEXTURE_VIEW_ROW: RowKey<'static> = RowKey {
    family: "wifdraw", owner: "draw.rs::texture_writer_contents", check: "draw.writer.texture_view",
    part: "reader", prerequisite: "sampled, storage and table-entry view contents",
};
pub(crate) const TEXTURE_WRITER_VIEW: DrawRule = DrawRule::new(
    "draw.writer.texture_view", "-", "ImageStore::unproven_contents_why / unproven_contents; ordered image ledger",
);
pub(crate) const TEXTURE_WRITER_TAINT: DrawRule = DrawRule::new(
    "draw.writer.texture_taint", "-", "UnrunBook::image_taint_roots; ordered image taint book",
);
pub(crate) const UNKNOWN_WRITER_READ: DrawRule = DrawRule::new(
    "draw.writer.unknown_read", "-", "Unrun::unknown; ordered writer book",
);

const WRITER_CLASSES: [&str; 4] = ["buffer_overlap", "buffer_disjoint", "image_overlap", "image_disjoint"];
const MISSING_WRITER_PARTITION: &str = "missing_writer_destination_partition";

const KNOWN_WRITER_CLASSES: [&str; 4] = [
    "known_writer_buffer_overlap", "known_writer_buffer_disjoint",
    "known_writer_image_overlap", "known_writer_image_disjoint",
];

pub(crate) fn readable_writer_classes(readable: u8) -> impl Iterator<Item = &'static str> {
    WRITER_CLASSES.into_iter().enumerate().filter_map(move |(i, name)| (readable & (1 << i) != 0).then_some(name))
}

impl Domain {
    pub(super) fn report(self, reason: &str) -> String {
        let (result, relation) = match self {
            Self::ZeroOrRange { first, last } => ("DEPENDS", format!("domain=u32 pass=(word==0)||(word in {first}..={last}) fail=(word!=0)&&(word outside {first}..={last})")),
            Self::Stride { min } => ("DEPENDS", format!("domain=u32 pass=(word>={min})&&(word%4==0) fail=(word<{min})||(word%4!=0)")),
            Self::IndirectSelection { max } => {
                let limit = max.unwrap_or(u32::MAX);
                (if limit == 0 { "FAILS-FOR-ALL" } else { "DEPENDS" },
                    format!("domain=count_word:u32 selected=min(count_word,{}) pass=selected>0 fail=selected==0",
                        max.map_or_else(|| "declared_count:u32".to_owned(), |max| max.to_string())))
            }
            Self::OrderedEndpoints { max } => ("DEPENDS", format!("domain=first,last:0..={max} pass=last>=first fail=last<first")),
            Self::IndexEnd { max, offset, count } => {
                let field = |word: Option<u32>| word.map_or_else(|| "u32".to_owned(), |word| word.to_string());
                (if self.fails_for_all() { "FAILS-FOR-ALL" } else if self.passes_for_all() { "PASSES-FOR-ALL" } else { "DEPENDS" },
                    format!("domain=max:{},offset:{},count:{} pass=u64(offset)+u64(count)<=max fail=u64(offset)+u64(count)>max", field(max), field(offset), field(count)))
            }
            Self::IndirectIndexEnd { limit, first, count } => {
                let field = |word: Option<u32>| word.map_or_else(|| "u32".to_owned(), |word| word.to_string());
                (if self.passes_for_all() { "PASSES-FOR-ALL" } else if self.fails_for_all() { "FAILS-FOR-ALL" } else { "DEPENDS" },
                    format!("domain=firstIndex:{},indexCount:{} pass=(indexCount==0)||(u64(firstIndex)+u64(indexCount)<={limit}) fail=(indexCount!=0)&&(u64(firstIndex)+u64(indexCount)>{limit})", field(first), field(count)))
            }
            Self::EqualSampleCounts { sample_max, fragment_max } => ("DEPENDS", format!("domain=log_samples:0..={sample_max},log_fragments:0..={fragment_max} pass=log_samples==log_fragments fail=log_samples!=log_fragments")),
            Self::PlaneBase { lo, hi, low_mask } => {
                let lo = lo.map_or_else(|| "u32".to_owned(), |n| n.to_string());
                let hi = hi.map_or_else(|| "u8".to_owned(), |n| n.to_string());
                (if self.fails_for_all() { "FAILS-FOR-ALL" } else if self.passes_for_all() { "PASSES-FOR-ALL" } else { "DEPENDS" },
                    format!("domain=encoded_low:{lo},encoded_high:{hi} pass=((lo|hi)!=0)&&((lo&{low_mask:#x})==0) fail=((lo|hi)==0)||((lo&{low_mask:#x})!=0)"))
            }
            Self::TableIndex { entries } => {
                let max = u32::MAX >> 5;
                let outcome = if entries == 0 { "FAILS-FOR-ALL" } else { "DEPENDS" };
                (outcome, format!("domain=table_slot:0..={max} pass=slot<{entries} fail=slot>={entries}"))
            }
            Self::DepthWriterCover => ("DEPENDS", "domain=producer_cover:bool pass=overwrites_same_plane_layers_and_rectangle fail=uncovered_read".to_owned()),
            Self::WriterOverlap { read } => {
                let (lo, hi) = (crate::mem::GUEST_BASE, crate::mem::GUEST_END);
                match read {
                    Some((start, end)) => ("DEPENDS", format!("domain={lo:#x}<=first<last<={hi:#x} read={start:#x}..{end:#x} pass=disjoint fail=overlap")),
                    None => ("DEPENDS", format!("domain={lo:#x}<=first<last<={hi:#x} pass=destination_disjoint_from_dependent_read fail=destination_overlaps_dependent_read")),
                }
            }
            Self::WriterRead { feasible, pass } => {
                let (lo, hi) = (crate::mem::GUEST_BASE, crate::mem::GUEST_END);
                let outcome = if self.passes_for_all() { "PASSES-FOR-ALL" } else if self.fails_for_all() { "FAILS-FOR-ALL" } else { "DEPENDS" };
                (outcome, format!("domain={lo:#x}<=first<last<={hi:#x} writer_classes=buffer_overlap,buffer_disjoint,image_overlap,image_disjoint feasible_bits={feasible:#x} pass_bits={pass:#x}"))
            }
            Self::EnumSubset { feasible, pass } => {
                let fail = feasible & !pass;
                (if self.fails_for_all() { "FAILS-FOR-ALL" } else if self.passes_for_all() { "PASSES-FOR-ALL" } else { "DEPENDS" },
                    format!("domain=encoded_subset feasible_bits={feasible:#x} pass_bits={pass:#x} fail_bits={fail:#x}"))
            }
        };
        format!("mode=OVER-VALUES outcome={result} {relation} coverage=exact_partition reason={reason}")
    }

    // The resolver always accepts count zero. In the remaining class, the
    // wide sum is monotonic in both operands, so its extrema bound the whole
    // remaining u32 domain. Only concrete inputs count as audit witnesses.
    fn fails_for_all(self) -> bool {
        matches!(self, Self::IndexEnd { max: Some(max), offset, count }
            if u64::from(offset.unwrap_or(0)) + u64::from(count.unwrap_or(0)) > u64::from(max))
            || matches!(self, Self::IndexEnd { max: None, offset: Some(offset), count: Some(count) }
                if u64::from(offset) + u64::from(count) > u64::from(u32::MAX))
            || matches!(self, Self::IndirectIndexEnd { limit, first, count: Some(count) }
                if !rdna::kernels::draw_arg_index_end(first.unwrap_or(0), count, limit).passed())
            || matches!(self, Self::PlaneBase { lo: Some(lo), low_mask, .. } if lo & low_mask != 0)
            || matches!(self, Self::PlaneBase { lo: Some(0), hi: Some(0), .. })
            || matches!(self, Self::TableIndex { entries: 0 } | Self::IndirectSelection { max: Some(0) } | Self::EnumSubset { pass: 0, .. })
            || matches!(self, Self::WriterRead { pass: 0, .. })
    }

    fn passes_for_all(self) -> bool {
        matches!(self, Self::IndexEnd { max, offset, count }
            if u64::from(offset.unwrap_or(u32::MAX)) + u64::from(count.unwrap_or(u32::MAX)) <= u64::from(max.unwrap_or(0)))
            || matches!(self, Self::IndirectIndexEnd { limit, first, count }
                if rdna::kernels::draw_arg_index_end(first.unwrap_or(u32::MAX), count.unwrap_or(u32::MAX), limit).passed())
            || matches!(self, Self::PlaneBase { lo, hi, low_mask }
                if lo.map_or(low_mask == 0, |lo| lo & low_mask == 0) && (lo.unwrap_or(0) != 0 || hi.unwrap_or(0) != 0))
            || matches!(self, Self::EnumSubset { feasible, pass } if feasible == pass)
            || matches!(self, Self::WriterRead { feasible, pass } if feasible == pass)
    }

    pub(super) fn category(self, conditional: bool) -> Option<u8> {
        if self.passes_for_all() { None } else if self.fails_for_all() { Some(if conditional { 2 } else { 1 }) } else { Some(4) }
    }
}

/// Ordinals are packet-relative. A gap shares one set of predicates for every ordinal in
/// the gap. A missing packet count has the full u32 domain and an applicability guard.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct RecordSet {
    first: u32,
    end: Option<u32>,
    execution: RecordExecution,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum RecordExecution {
    Selected,
    NotSelected,
    Unknown,
}

impl RecordSet {
    pub(super) fn not_selected(self) -> bool { self.execution == RecordExecution::NotSelected }

    pub(super) fn write_to(self, out: &mut String) {
        use std::fmt::Write;
        match self.end {
            Some(end) if end - self.first == 1 => { let _ = write!(out, " record={}", self.first); }
            Some(end) => { let _ = write!(out, " records={}..{end}", self.first); }
            None => { let _ = write!(out, " records={}..declared_count", self.first); }
        }
        out.push_str(match self.execution {
            RecordExecution::Selected => " execution=SELECTED",
            RecordExecution::NotSelected => " execution=NOT-EXECUTED",
            RecordExecution::Unknown => " execution=COUNT-UNKNOWN",
        });
    }
}

#[derive(Clone, Copy, Debug)]
struct ProductionClasses {
    gate: DrawGate,
    pass: bool,
    fail: bool,
}

impl ProductionClasses {
    fn collect(branches: impl IntoIterator<Item = DrawBranch>) -> Option<Self> {
        let mut classes = None;
        for branch in branches {
            let (gate, pass) = match branch {
                DrawBranch::Accepted(gate) => (gate, true),
                DrawBranch::Refused(gate, _) => (gate, false),
            };
            let classes = classes.get_or_insert(Self { gate, pass: false, fail: false });
            if classes.gate != gate {
                return None;
            }
            classes.pass |= pass;
            classes.fail |= !pass;
        }
        classes
    }
}

/// A concrete edge of a production decision. A reported result or a
/// partition of its inputs cannot establish either edge.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Edge { Pass, Fail }

#[derive(Clone, Copy, Debug)]
struct Branch {
    site: &'static std::panic::Location<'static>,
    edge: Edge,
}

/// Only a typed result from a production predicate can carry this marker.
mod native {
    use super::{Branch, Edge, DrawBranch, DrawRule, ProductionClasses, Rule, SurveyPredicate};
    use crate::gpu::native_frame::images::predicate::{ImageBranch, ImagePredicate};
    use crate::gpu::offer::ImageExtentCheck;

    #[derive(Clone, Copy, Debug)]
    enum Proof {
        Branch(DrawBranch),
        Decision(Branch),
        Partition(ProductionClasses),
        Legacy(bool),
        Image { passed: bool, branch: ImageBranch },
    }

    #[derive(Clone, Copy, Debug)]
    pub(in super::super) struct NativePredicate {
        rule: &'static str,
        proof: Proof,
    }

    impl NativePredicate {
        pub(super) fn deciding(rule: &'static str, branch: Branch) -> Self {
            Self { rule, proof: Proof::Decision(branch) }
        }

        pub(super) fn decision_branch(self) -> Option<Branch> {
            if let Proof::Decision(branch) = self.proof { Some(branch) } else { None }
        }

        pub(in super::super) fn write_branch(self, out: &mut String) {
            use std::fmt::Write as _;
            if let Some(branch) = self.decision_branch() {
                let file = branch.site.file().rsplit_once("native_frame").map_or(branch.site.file(), |(_, file)| {
                    file.trim_start_matches(['/', '\\'])
                });
                let edge = if branch.edge == Edge::Pass { "pass" } else { "fail" };
                let _ = write!(out, " predicate_site={file}:{}:{} predicate_branch={edge}", branch.site.line(), branch.site.column());
            }
        }

        pub(super) fn survey(check: SurveyPredicate) -> Self {
            Self::from_branch(check.rule().id, check.branch())
        }

        pub(super) fn from_branch(rule: &'static str, branch: DrawBranch) -> Self {
            Self { rule, proof: Proof::Branch(branch) }
        }

        pub(super) fn partition(rule: DrawRule, classes: ProductionClasses) -> Self {
            Self { rule: rule.id, proof: Proof::Partition(classes) }
        }

        #[cfg(test)]
        pub(super) fn classes(self) -> Option<ProductionClasses> {
            if let Proof::Partition(classes) = self.proof { Some(classes) } else { None }
        }

        pub(super) fn target_extent(check: ImageExtentCheck) -> Self {
            Self { rule: "draw.target.creation_extent_offer", proof: Proof::Legacy(check.passed()) }
        }

        pub(super) fn image(check: ImagePredicate) -> Self {
            Self { rule: check.id(), proof: Proof::Image { passed: check.passed(), branch: check.branch() } }
        }

        #[cfg(test)]
        pub(super) fn image_branch(self) -> Option<ImageBranch> {
            if let Proof::Image { branch, .. } = self.proof { Some(branch) } else { None }
        }

        pub(super) fn id(self) -> &'static str { self.rule }
        pub(super) fn passed(self) -> bool {
            match self.proof {
                Proof::Legacy(pass) | Proof::Image { passed: pass, .. } => pass,
                Proof::Decision(branch) => branch.edge == Edge::Pass,
                Proof::Branch(branch) => matches!(branch, DrawBranch::Accepted(_)),
                Proof::Partition(classes) => classes.pass,
            }
        }
        pub(super) fn branch(self) -> Option<DrawBranch> {
            if let Proof::Branch(branch) = self.proof { Some(branch) } else { None }
        }

        pub(super) fn agrees(self, rule: DrawRule) -> bool {
            self.rule == rule.id
        }
    }
}

pub(super) use native::NativePredicate;

/// One registered missing-input obligation: the row, its class and the operand
/// that the failing arm of the named stop predicate leaves unproduced.
#[derive(Clone, Copy)]
pub(crate) struct AbsentOperand {
    pub(crate) row: RowKey<'static>,
    pub(crate) class: &'static str,
    pub(crate) operand: &'static str,
    pub(crate) stop: &'static str,
}

impl AbsentOperand {
    pub(crate) const SCENARIO: &'static str = "absent_input";

    pub(crate) fn input(self, at: At, run: rdna::seal::Run, specialization: &'static str) -> Input {
        Input {
            row: self.row, scenario: Self::SCENARIO, class: self.class,
            occurrence: Occurrence { command: at.cmd(), version: at.seq, generation: 0 },
            run, provenance: Provenance::Absent { operand: self.operand, stop: self.stop, bytes: None },
            device_offer: 0, specialization,
        }
    }
}

pub(crate) struct Visit<'a> {
    pub(crate) at: At,
    pub(crate) scope: &'a mut Scope,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct CarryCheck {
    pub(crate) key: (u64, u32, u32),
    /// Active is 0. Parked entries are numbered by their slot at this base.
    pub(crate) incarnation: usize,
    pub(crate) verdict: Result<(), &'static str>,
    /// The named refusal when the previous frame's write log gave no single producer of the cell.
    pub(crate) writer: Option<&'static str>,
}

#[cfg(test)]
pub(crate) fn test_records(scope: &Scope, at: At, id: &str) -> Vec<(u32, Option<u32>, Outcome, Option<u64>)> {
    scope.checks.get(&at).into_iter().flatten().filter_map(|check| {
        let Rule::DrawCoverage(rule) = check.rule else { return None };
        let records = check.records?;
        (scope.draw_rules.get(rule).id == id).then_some((records.first, records.end, check.outcome, check.value))
    }).collect()
}

/// How many checks of the command carry this named refusal as their unresolved outcome.
#[cfg(test)]
pub(crate) fn test_named_refusals(scope: &Scope, at: At, name: &str) -> usize {
    scope.checks.get(&at).into_iter().flatten()
        .filter(|check| check.reason == Some(name) && matches!(check.outcome, Outcome::Unresolved(n) if n == name)).count()
}

/// The first-contents plane lines of the command (`draw.target.initial_contents` named with a plane in its source): the
/// rule's source, reason, outcome, part and value.
#[cfg(test)]
pub(crate) fn test_plane_lines(scope: &Scope, at: At) -> Vec<(&'static str, &'static str, Outcome, u8, Option<u64>)> {
    scope.checks.get(&at).into_iter().flatten().filter_map(|check| {
        let (id, reason, source) = check.rule.metadata_with_draw(&scope.draw_rules);
        (id == "draw.target.initial_contents" && source.starts_with("first contents of "))
            .then(|| (source, reason, check.outcome, check.part, check.value))
    }).collect()
}

/// sealed_draw lines keep a count, the first occurrence and at most SEAL_EVENT_SAMPLES full lines per
/// (check, part, class, branch, outcome); every drop is a named line (fixm4mem3).
pub(super) type SealedDrawCap = crate::seal_audit::replay::LineCap<(&'static str, &'static str, &'static str, &'static str, rdna::seal::Outcome)>;

pub(super) fn sealed_draw_cap() -> SealedDrawCap {
    crate::seal_audit::replay::LineCap::new("sealed_draw")
}

pub(super) fn report_sealed_draw_cap(cap: &SealedDrawCap, text: &mut String) {
    cap.report(text, |(check, part, class, branch, outcome)| format!("{check}/{part}/{class}/{branch}/{outcome:?}"));
}

#[cfg(test)]
pub(super) fn report_sealed_draw(batch: &rdna::seal::WitnessBatch, text: &mut String) {
    let mut cap = sealed_draw_cap();
    report_sealed_draw_capped(&mut cap, batch, text);
    report_sealed_draw_cap(&cap, text);
}

pub(super) fn report_sealed_draw_capped(cap: &mut SealedDrawCap, batch: &rdna::seal::WitnessBatch, text: &mut String) {
    use std::fmt::Write;
    for (event, evaluation, input) in batch.events().filter(|(_, _, input)| input.row.family == "wifdraw") {
        if !cap.admit((input.row.check, input.row.part, input.class, event.branch(), event.outcome()), input.occurrence.command, input.run) {
            continue;
        }
        let (file, line, column) = event.site();
        let crate_path = file.find("crates/").or_else(|| file.find("crates\\"))
            .map(|index| &file[index..]).unwrap_or("<crate path unavailable>");
        let _ = writeln!(text,
            "sealed_draw={} owner={:?} part={:?} prerequisite={:?} scenario={} class={} kind={:?} command={} version={} generation={} offer={} specialization={} evaluation={} predicate={} branch={} outcome={:?} consumer={} site={}:{}:{}",
            input.row.check, input.row.owner, input.row.part, input.row.prerequisite, input.scenario, input.class,
            input.provenance.kind(), input.occurrence.command, input.occurrence.version, input.occurrence.generation,
            input.device_offer, input.specialization, evaluation, event.predicate(), event.branch(), event.outcome(),
            event.consumption(), crate_path, line, column);
    }
}

#[cfg(test)]
pub(crate) use crate::gpu::native_frame::draw::tests::witness_draw::fixdrawsc::{
    batches as fixdrawsc_batches, domains as fixdrawsc_domains, retirements as fixdrawsc_retirements,
    absent_resolve_stops as fixm3b2_absent_resolve_stops, ABSENT_RESOLVE_AT as FIXM3B2_ABSENT_RESOLVE_AT,
    absent_program_stops as fixm3b2b_absent_program_stops,
};
#[cfg(test)]
pub(crate) use crate::gpu::native_frame::draw::tests::witness_draw::fixm3b1b::{
    clean_inputs_writers as fixm3b1b_clean_inputs_writers, refused_writer_set as fixm3b1b_refused_writer_set,
};
#[cfg(test)]
pub(crate) use crate::gpu::native_frame::draw::tests::witness_fixdrawsa::domains as fixdrawsa_domains;
#[cfg(test)]
pub(crate) use crate::gpu::native_frame::draw::tests::witness_draw::pops_domains as draw_pops_domains;

#[cfg(test)]
thread_local! {
    static UNIT_EXPECTED: std::cell::RefCell<Vec<Input>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Fixtures that need independent T instances leave them here for the audit.
#[cfg(test)]
pub(crate) fn push_unit_expected(inputs: Vec<Input>) {
    UNIT_EXPECTED.with(|held| held.borrow_mut().extend(inputs));
}

#[cfg(test)]
pub(crate) fn take_unit_expected() -> Vec<Input> {
    UNIT_EXPECTED.with(|held| std::mem::take(&mut *held.borrow_mut()))
}

#[cfg(test)]
pub(crate) fn seal_unit_batches() -> Vec<rdna::seal::WitnessBatch> {
    crate::gpu::native_pass::direct::device::enable_tool();
    let mut batches = crate::gpu::native_frame::draw::tests::witness_survey::resolve_seal_fixtures();
    batches.extend(writer_seal_fixtures());
    batches.push(crate::gpu::native_frame::draw::tests::seal_exact_draw_guards_fixture());
    batches.push(crate::gpu::native_frame::draw::tests::seal_draw_recording_guards_fixture());
    batches.push(crate::gpu::native_frame::draw::tests::seal_fixed_draw_state_fixture());
    batches.extend(crate::gpu::native_frame::draw::tests::seal_decoded_draw_state_fixture());
    batches.push(crate::gpu::native_frame::draw::tests::seal_indirect_saved_version_fixture());
    batches.push(crate::gpu::native_frame::draw::tests::seal_draw_geometry_state_fixture());
    batches.push(crate::gpu::native_frame::draw::tests::seal_raster_assembly_fixture());
    batches.push(crate::gpu::native_frame::draw::tests::seal_depth_and_draw_state_inputs_fixture());
    batches.push(crate::gpu::native_frame::draw::tests::seal_storage_and_instance_table_fixture());
    batches.push(crate::gpu::native_frame::draw::seal_ordered_writer_states_fixture());
    batches.push(crate::gpu::native_frame::targets::seal_attachment_selection_fixture());
    batches.push(crate::gpu::native_frame::draw::color_pass::seal_color_load_fixtures());
    batches.push(crate::gpu::native_frame::images::seal_target_fields_fixture());
    batches.push(crate::gpu::native_frame::draw::survey::seal_packet_partition_fixtures());
    batches.push(crate::gpu::native_frame::targets::seal_resolve_forms_fixture());
    batches.push(crate::gpu::native_frame::draw::survey::seal_argument_fixtures());
    batches.extend(indirect::draw_indirect_versioned_fixtures());
    batches.push(crate::gpu::native_frame::images::witness_targets::seal_plane_base_fixtures());
    batches.push(crate::gpu::native_frame::images::witness_targets::seal_completed_depth_fixture());
    batches.push(crate::gpu::native_frame::images::witness_targets::seal_attachment_cell_fixture());
    batches.push(crate::gpu::native_frame::images::witness_targets::seal_target_format_fixture());
    batches.push(crate::gpu::native_frame::images::witness_targets::seal_color_clear_deferral_fixture());
    batches.push(crate::gpu::native_frame::images::witness_targets::seal_texture_view_fixture());
    batches.push(crate::gpu::native_frame::targets::seal_reserved_bit_fixtures());
    batches.push(crate::gpu::native_frame::targets::seal_pops_fixtures());
    batches.push(crate::gpu::native_frame::draw::vgt::seal_fixtures());
    batches
}

#[cfg(test)]
fn writer_seal_fixtures() -> Vec<rdna::seal::WitnessBatch> {
    use crate::gpu::native_frame::draw::writer_range;
    use crate::mem::{GUEST_BASE, GUEST_END};

    fn run<const TEXTURE: bool>(reader: WriterRead, read: GuestRange, mut book: Unrun, blocked: bool, cases: Option<(u8, u8)>) -> rdna::seal::WitnessBatch {
        use rdna::seal::Outcome as SealedOutcome;

        let at = At { queue: 0, submit: 1, seq: 2, packet: 0x20 };
        let mut scope = Scope::seal_fixture();
        book.run_all = true;
        let book = UnrunBook::replay(&mut book);
        let mut visit = Visit { at, scope: &mut scope };
        assert_eq!(writer_range::<true, TEXTURE>(&book, reader, read, Some(&mut visit)), blocked);
        let batch = scope.take_sealed();
        let mut events = batch.events().filter(|(_, _, input)| input.row == reader.row());
        let (actual, _, input) = events.next().expect("native read consumed the decision");
        assert_eq!(input.class, reader.class());
        assert_eq!(input.scenario, "ordered_writer_book");
        assert_eq!(actual.outcome(), if blocked { SealedOutcome::Fail } else { SealedOutcome::Pass });
        let alternatives: Vec<_> = events.collect();
        if let Some((feasible, passed)) = cases {
            let expected: Vec<_> = WRITER_CLASSES.into_iter().enumerate().filter_map(|(i, label)| {
                (feasible & (1 << i) != 0).then_some((i, label, passed & (1 << i) != 0))
            }).collect();
            assert_eq!(alternatives.len(), expected.len());
            for ((decision, _, input), (class, label, pass)) in alternatives.into_iter().zip(expected) {
                assert!(input.scenario == label || input.scenario == KNOWN_WRITER_CLASSES[class]);
                assert_eq!(input.class, reader.class());
                assert_eq!(decision.predicate(), actual.predicate());
                assert_eq!(decision.outcome(), if pass { SealedOutcome::Pass } else { SealedOutcome::Fail });
                assert_eq!(decision.branch(), if pass { "draw.writer.range.readable" } else { "draw.writer.range.blocked" });
            }
        } else {
            assert!(alternatives.is_empty());
        }
        batch
    }

    fn readings<const TEXTURE: bool>(reader: WriterRead, batches: &mut Vec<rdna::seal::WitnessBatch>) {
        let read = GuestRange { base: GUEST_BASE + 8, len: 8 };
        let mut missing = Unrun::default();
        missing.raise("unknown_destination");
        let mut overlap = Unrun::default();
        overlap.note(read);
        let mut known = missing.clone();
        known.note(read);
        batches.extend([
            run::<TEXTURE>(reader, read, Unrun::default(), false, None),
            run::<TEXTURE>(reader, read, overlap, true, None),
            run::<TEXTURE>(reader, read, missing.clone(), true, Some((0b1111, if TEXTURE { 0b1110 } else { 0b1010 }))),
            run::<TEXTURE>(reader, read, known, true, Some((0b1111, 0))),
            run::<TEXTURE>(reader, GuestRange { base: GUEST_BASE, len: GUEST_END - GUEST_BASE }, missing.clone(), true,
                Some((0b0101, if TEXTURE { 0b0100 } else { 0 }))),
            run::<TEXTURE>(reader, GuestRange { len: 0, ..read }, missing.clone(), true, Some((0b1010, 0b1010))),
            run::<TEXTURE>(reader, GuestRange { base: GUEST_END, len: 1 }, missing, true, Some((0b1010, 0b1010))),
        ]);
    }

    let mut batches = Vec::new();
    for reader in [WriterRead::DirectIndex, WriterRead::InstanceIds, WriterRead::StageInput, WriterRead::ShaderBuffer,
        WriterRead::IndirectArgs, WriterRead::IndirectCount, WriterRead::IndirectIndex, WriterRead::DepthOverwriteFetch] {
        readings::<false>(reader, &mut batches);
    }
    for reader in [WriterRead::TextureMemory, WriterRead::TableEntryMemory] {
        readings::<true>(reader, &mut batches);
    }
    for (class, outcome) in [
        ("buffer_overlap", rdna::seal::Outcome::Fail),
        ("image_overlap", rdna::seal::Outcome::Fail),
        ("buffer_disjoint", rdna::seal::Outcome::Pass),
        ("image_disjoint", rdna::seal::Outcome::Pass),
    ] {
        assert!(batches.iter().flat_map(|batch| batch.events()).any(|(event, _, input)| {
            input.row.check == "draw.range.writer" && input.class == class
                && event.outcome() == outcome
        }), "{class}");
    }
    batches
}

#[cfg(test)]
pub(crate) fn test_record_execution(scope: &Scope, at: At, id: &str) -> Vec<(u32, Option<u32>, RecordExecution)> {
    scope.checks.get(&at).into_iter().flatten().filter_map(|check| {
        let Rule::DrawCoverage(rule) = check.rule else { return None };
        let records = check.records?;
        (scope.draw_rules.get(rule).id == id).then_some((records.first, records.end, records.execution))
    }).collect()
}

#[cfg(test)]
pub(crate) fn test_draw_surveys(scope: &Scope) -> &[rdna::seal::SurveyVisit] {
    scope.draw_shadows.surveys()
}

#[cfg(test)]
pub(crate) fn test_checks(scope: &Scope, at: At, id: &str) -> Vec<(u8, Outcome, Option<u64>)> {
    scope.checks.get(&at).into_iter().flatten().filter_map(|check| {
        (check.rule.metadata_with_draw(&scope.draw_rules).0 == id).then_some((check.part, check.outcome, check.value))
    }).collect()
}

#[cfg(test)]
pub(crate) fn test_native_outcomes(scope: &Scope, at: At, id: &str) -> Vec<(u8, bool)> {
    scope.checks.get(&at).into_iter().flatten().filter_map(|check| {
        let native = check.native.filter(|native| {
            native.id() == id && (native.branch().is_some() || native.decision_branch().is_some())
        })?;
        let pass = match check.outcome {
            Outcome::Exact(pass) | Outcome::Selector { taken: pass, .. } => pass,
            _ => return None,
        };
        assert_eq!(native.passed(), pass);
        Some((check.part, pass))
    }).collect()
}

pub(super) const CARRY: DrawRule = DrawRule::new(
    "draw.attachment.carried_cover", "-", "Vulkan VkAttachmentLoadOp; retained image incarnation and ordered next-frame writes",
);

#[derive(Clone, Copy)]
pub(crate) enum DecisionForm {
    Exact,
    Selector(&'static str),
    Tainted(&'static str),
}

/// Return the boolean that controls the native branch, with optional evidence
/// attributed to that exact call site in the shared predicate.
#[track_caller]
#[inline]
pub(crate) fn decide<const REPORT: bool>(
    visit: Option<&mut Visit<'_>>, rule: DrawRule, part: u8, pass: bool,
    value: Option<u64>, reason: Option<&'static str>, form: DecisionForm,
) -> bool {
    if REPORT && let Some(visit) = visit {
        visit.branch(rule, part, if pass { Edge::Pass } else { Edge::Fail }, value, reason, form);
    }
    pass
}

impl Visit<'_> {
    pub(crate) fn resolve_extent_evaluation(&mut self, limits: (u32, u32)) -> Option<Evaluation<'_, On>> {
        self.evaluation(
            RESOLVE_EXTENT_ROW, "observed", "reported_framebuffer_limits",
            Provenance::Exact { facts: "decoded CB resolve and reported framebuffer width and height" },
            (u64::from(limits.0) << 32) | u64::from(limits.1), "fixed_color_resolve",
        )
    }

    pub(crate) fn settled_attachment_evaluation(&mut self) -> Option<Evaluation<'_, On>> {
        self.evaluation(ATTACHMENT_CELL_ROW, "assume_completion", "held_attachment_cell",
            Provenance::Premise { missing: "pending store completion", preserved: "actual cell, coverage, layer, extent and area" },
            0, "settled_color_attachment")
    }

    pub(crate) fn report_settled_attachment(&mut self, rule: DrawRule, part: u8, layer: u32, reason: Option<&'static str>) {
        let pass = reason.is_none();
        self.scope.draw_shadows.estimate(rdna::seal::Estimate {
            row: ATTACHMENT_CELL_ROW,
            outcome: if pass { rdna::seal::Outcome::Pass } else { rdna::seal::Outcome::Fail },
            premises: "attachment_store_settled",
        });
        self.named(rule, part, Outcome::Assumed { pass, proof: "attachment_store_settled" },
            Some(u64::from(layer)), reason.unwrap_or(rule.reason()));
    }

    pub(crate) fn resolve_field_evaluation(&mut self, rule: DrawRule, scenario: &'static str, class: &'static str) -> Option<Evaluation<'_, On>> {
        let prerequisite = match rule.id() {
            "draw.resolve.source_samples" => "CB resolve source fragments",
            "draw.resolve.source_fragments_match" => "CB resolve source samples and fragments",
            "draw.resolve.pair_form" => "resolved geometry and split constraint part",
            _ => return None,
        };
        let row = RowKey { family: "wifdraw", owner: "targets.rs::what_if_resolve", check: rule.id(), part: "predicate part", prerequisite };
        self.evaluation(row, scenario, class, Provenance::Varied {
            domain: "CB fragment count, EQAA fields or an independent fixed resolve constraint",
            representative: class,
            preserved: "CB resolve route and all available dependent fields",
        }, 0, "fixed_color_resolve")
    }

    pub(crate) fn pops_field_evaluation(&mut self, rule: DrawRule, class: &'static str) -> Option<Evaluation<'_, On>> {
        let prerequisite = match rule.id() {
            "draw.pops.overlap_samples" => "ordered pixel shader enabled",
            _ => return None,
        };
        let row = RowKey { family: "wifdraw", owner: "targets.rs::pops_checks", check: rule.id(), part: "0", prerequisite };
        self.evaluation(row, "unknown_shader_control_field", class, Provenance::Varied {
            domain: "DB_SHADER_CONTROL: three sample bits",
            representative: class, preserved: "the enabled ordered path when required",
        }, 0, "pixel_order")
    }

    pub(crate) fn pops_interlock_evaluation(&mut self, offered: bool) -> Option<Evaluation<'_, On>> {
        let row = RowKey { family: "wifdraw", owner: "targets.rs::PopsRequest::resolve",
            check: "draw.pops.interlock_offer", part: "0", prerequisite: "geometry route needs fragment ordering",
        };
        self.evaluation(row, "required_order", "reported_interlock_offer", Provenance::Exact {
            facts: "required pixel order and device fragment interlock feature",
        }, u64::from(offered), "pixel_order")
    }

    pub(crate) fn packet_field_evaluation(&mut self, rule: DrawRule, part: u8, scenario: &'static str, class: &'static str) -> Option<Evaluation<'_, On>> {
        let (owner, prerequisite, part) = match (rule.id(), part) {
            ("draw.packet.zero_work", 0) => ("draw/survey.rs::what_if_zero => draw.rs::zero_draw_count_check", "selected geometry opcode and packet count", "predicate part"),
            ("draw.index.max_size", 0) => ("draw/survey.rs::what_if_prefix => draw.rs::index_end_fits_check", "direct indexed packet max/count/offset", "predicate part"),
            ("draw.indirect.sgpr_word", 0) => ("draw/survey.rs::what_if_indirect => draw.rs::indirect_sgpr_check", "indirect form; base vertex or start-instance location; base vertex location", "0"),
            ("draw.indirect.sgpr_word", 1) => ("draw/survey.rs::what_if_indirect => draw.rs::indirect_sgpr_check", "indirect form; base vertex or start-instance location; start instance location", "1"),
            ("draw.indirect.multi_flags", 0) => ("draw/survey.rs::what_if_indirect => draw.rs::clear_packet_bits_check", "multi indirect; each active flags term; DRAW_INDEX_LOC", "0"),
            ("draw.indirect.multi_flags", 1) => ("draw/survey.rs::what_if_indirect => draw.rs::clear_packet_bits_check", "multi indirect; each active flags term; START_INDEX_ENABLE", "1"),
            ("draw.indirect.multi_flags", 2) => ("draw/survey.rs::what_if_indirect => draw.rs::clear_packet_bits_check", "multi indirect; each active flags term; DRAW_INDEX_ENABLE", "2"),
            ("draw.indirect.multi_flags", 3) => ("draw/survey.rs::what_if_indirect => draw.rs::clear_packet_bits_check", "multi indirect; each active flags term; USE_VGPRS", "3"),
            ("draw.indirect.count_address_alignment", 0) => ("draw/survey.rs::what_if_indirect => draw.rs::clear_packet_bits_check", "COUNT_INDIRECT_ENABLE", "predicate part"),
            ("draw.indirect.max_draw_count", 0) => ("draw/survey.rs::what_if_indirect => draw.rs::indirect_count_fits_check", "multi count and actual device limit", "predicate part"),
            ("draw.indirect.stride", 0) => ("draw/survey.rs::what_if_indirect => draw.rs::indirect_stride_ok_check", "multi count greater than one", "predicate part"),
            _ => return None,
        };
        let row = RowKey { family: "wifdraw", owner, check: rule.id(), part, prerequisite };
        self.evaluation(row, scenario, class, Provenance::Varied {
            domain: "unsigned packet values grouped by the production comparison",
            representative: class, preserved: "packet form and all available dependent fields",
        }, 0, "native_packet_admission")
    }

    pub(crate) fn target_field_evaluation(&mut self, rule: DrawRule, slot: Option<u32>, prerequisite: &'static str, class: &'static str) -> Option<Evaluation<'_, On>> {
        const SLOTS: [&str; 8] = ["slot0", "slot1", "slot2", "slot3", "slot4", "slot5", "slot6", "slot7"];
        let scenario = match slot { Some(slot) => *SLOTS.get(slot as usize)?, None => "depth" };
        let row = RowKey { family: "wifdraw", owner: "images/target_spec.rs::target_requirement", check: rule.id(),
            part: "slot or depth part 8", prerequisite };
        self.evaluation(row, scenario, class, Provenance::Varied {
            domain: "target register field's supported and refused classes",
            representative: class, preserved: "bound plane and all known related register fields",
        }, 0, "target_description")
    }

    pub(crate) fn color_load_evaluation(&mut self, part: u8, class: &'static str) -> Option<Evaluation<'_, On>> {
        const PARTS: [&str; 16] = ["needed_slot0", "needed_slot1", "needed_slot2", "needed_slot3",
            "needed_slot4", "needed_slot5", "needed_slot6", "needed_slot7", "preferred_slot0", "preferred_slot1",
            "preferred_slot2", "preferred_slot3", "preferred_slot4", "preferred_slot5", "preferred_slot6", "preferred_slot7"];
        let row = RowKey { family: "wifdraw", owner: "draw/color_pass.rs::Plan::open", check: "draw.color_pass.load_contents",
            part: "predicate part", prerequisite: "LOAD of bound slot and proved geometry" };
        self.evaluation(row, *PARTS.get(part as usize)?, class, Provenance::Premise {
            missing: "ordered writer coverage for the attachment cell", preserved: "bound view and all actual layers and render area",
        }, 0, "color_pass_load")
    }

    pub(crate) fn color_hole_evaluation(&mut self, slot: u8) -> Option<Evaluation<'_, On>> {
        const SLOTS: [&str; 8] = ["slot0", "slot1", "slot2", "slot3", "slot4", "slot5", "slot6", "slot7"];
        let row = RowKey { family: "wifdraw", owner: "draw/color_pass.rs::name_holes", check: "draw.color_pass.hole_dedup",
            part: "predicate part", prerequisite: "concrete attachment hole" };
        self.evaluation(row, *SLOTS.get(slot as usize)?, "named_hole", Provenance::Exact {
            facts: "concrete attachment hole address and reason in the draw's name set",
        }, 0, "color_pass_hole")
    }

    pub(crate) fn attachment_selection_evaluation(&mut self, rule: DrawRule, slot: u8, case: u8) -> Option<Evaluation<'_, On>> {
        const SLOTS: [&str; 8] = ["slot0", "slot1", "slot2", "slot3", "slot4", "slot5", "slot6", "slot7"];
        const CASES: [&str; 32] = [
            "case0", "case1", "case2", "case3", "case4", "case5", "case6", "case7",
            "case8", "case9", "case10", "case11", "case12", "case13", "case14", "case15",
            "case16", "case17", "case18", "case19", "case20", "case21", "case22", "case23",
            "case24", "case25", "case26", "case27", "case28", "case29", "case30", "case31",
        ];
        let (prerequisite, scenario, domain) = match rule.id() {
            "draw.color.slot_selected" => ("raster colour mode, masks and pixel exports", *SLOTS.get(slot as usize)?,
                "nonempty color mask, nonzero format, and pixel export"),
            "draw.depth.attachment_selected" => ("selected depth/stencil aspect with reads or writes", "depth_stencil",
                "presence of each plane, each test enable, and depth bounds"),
            _ => return None,
        };
        let row = RowKey { family: "wifdraw", owner: "targets.rs::what_if_targets", check: rule.id(),
            part: "predicate part", prerequisite };
        let class = *CASES.get(case as usize)?;
        self.evaluation(row, scenario, class, Provenance::Varied {
            domain, representative: class, preserved: "known input values and the applicable attachment slot",
        }, 0, "native_target_selection")
    }

    pub(crate) fn pops_delivery_evaluation(&mut self) -> Option<Evaluation<'_, On>> {
        let row = RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_bound_program => targets.rs::pops_delivery_check",
            check: "draw.program.pixel_interlock_delivery", part: "predicate part", prerequisite: "shader requires POPS register delivery" };
        self.evaluation(row, "missing_pixel_control", "required_pops_bits", Provenance::Premise {
            missing: "PA_SC_SHADER_CONTROL delivery bits",
            preserved: "actual stored shader's required collision input mask and selected pixel stage",
        }, 0, "pixel_interlock_delivery")
    }

    pub(crate) fn draw_delivery_evaluation(&mut self, check: &str) -> Option<Evaluation<'_, On>> {
        let (row, missing) = match check {
            "draw.instances.proof" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::what_if_prefix => draw.rs::instance_count_proof", check: "draw.instances.proof", part: "predicate part",
                    prerequisite: "admitted draw opcode and count delivery" },
                "NUM_INSTANCES packet or seed",
            ),
            "draw.indirect.set_base" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::what_if_indirect => draw.rs::indirect_base_proof", check: "draw.indirect.set_base", part: "predicate part",
                    prerequisite: "indirect SET_BASE delivery" },
                "SET_BASE delivery to the graphics queue",
            ),
            _ => return None,
        };
        self.evaluation(row, "missing_delivery", "command_state", Provenance::Premise {
            missing, preserved: "actual draw opcode, queue and command occurrence",
        }, 0, "draw_packet_delivery")
    }

    pub(crate) fn packet_range_evaluation(&mut self, check: &str, class: &'static str) -> Option<Evaluation<'_, On>> {
        self.varied_draw_evaluation(check, class, 0)
    }

    pub(crate) fn varied_draw_evaluation(&mut self, check: &str, class: &'static str, offer: u64) -> Option<Evaluation<'_, On>> {
        let (row, domain) = match check {
            "draw.geometry.cb_mode" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::what_if_prefix => targets.rs::geometry_mode_check", check: "draw.geometry.cb_mode",
                    part: "predicate part", prerequisite: "CB_COLOR_CONTROL.MODE!=3" },
                "three MODE bits excluding CB_RESOLVE",
            ),
            "draw.color_route" => (
                RowKey { family: "wifdraw", owner: "draw.rs::what_if_route", check: "draw.color_route",
                    part: "0", prerequisite: "draw route selection" },
                "three CB_COLOR_CONTROL.MODE bits",
            ),
            "draw.index.guest_base_alignment" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::what_if_index_range => draw.rs::range_offset_aligned_check", check: "draw.index.guest_base_alignment",
                    part: "predicate part", prerequisite: "indexed geometry and supported width" },
                "all guest base addresses and the actual index element size",
            ),
            "draw.range.device_alignment" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_range/what_if_range => draw.rs::range_offset_aligned_check", check: "draw.range.device_alignment",
                    part: "predicate part", prerequisite: "range and known alignment" },
                "placed buffer offset with the actual Vulkan alignment",
            ),
            "draw.indirect.byte_address" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::what_if_indirect => draw.rs::indirect_start_check", check: "draw.indirect.byte_address",
                    part: "predicate part", prerequisite: "indirect base plus unsigned offset" },
                "u32 data offset below or above the u64 addition boundary at the actual SET_BASE",
            ),
            "draw.index.byte_address" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::what_if_index_range => draw.rs::index_start_check", check: "draw.index.byte_address",
                    part: "predicate part", prerequisite: "nonzero indexed count and known width" },
                "joint aligned index base and u32 offset at widths two and four",
            ),
            "draw.state.topology" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::topology", check: "draw.state.topology", part: "occurrence", prerequisite: "draw state descendant with proved register and route inputs" },
                "all 64 PRIM_TYPE encodings with the known geometry route",
            ),
            "draw.program.pixel_tests_declaration" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_bound_program => draw.rs::stored_tests_match_check", check: "draw.program.pixel_tests_declaration", part: "predicate part", prerequisite: "bound pixel and memory-write fact" },
                "both shader memory-write values with known DB_SHADER_CONTROL and device offer",
            ),
            "draw.index.type" => (
                RowKey { family: "wifdraw", owner: "draw.rs::what_if_geometry", check: "draw.index.type", part: "0",
                    prerequisite: "indexed geometry" },
                "all four VGT_INDEX_TYPE.MODE encodings after index selection",
            ),
            "draw.program.pixel_storage_order" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_bound_program => draw.rs::pixel_storage_admission", check: "draw.program.pixel_storage_order", part: "predicate part", prerequisite: "pixel writes a storage image" },
                "both memory-write states partition the missing pixel-stage order",
            ),
            _ => return None,
        };
        self.evaluation(row, "missing_operand", class, Provenance::Varied {
            domain, representative: class, preserved: "actual packet form, operands known at this command, and alignment",
        }, offer, "draw_packet_range")
    }

    pub(crate) fn target_format_evaluation(&mut self, rule: DrawRule, part: u8, class: &'static str) -> Option<Evaluation<'_, On>> {
        const PARTS: [&str; 9] = ["slot0", "slot1", "slot2", "slot3", "slot4", "slot5", "slot6", "slot7", "depth"];
        let scenario = *PARTS.get(part as usize)?;
        let (row, domain) = match rule.id() {
            "draw.target.bound" => (
                RowKey { family: "wifdraw", owner: "images/target_spec.rs::what_if_target_spec", check: "draw.target.bound", part: "predicate part",
                    prerequisite: "CB/DB register selector" },
                "color format [4:0] or depth format [1:0] jointly with stencil format bit 0",
            ),
            "draw.color.bind_format" => (
                RowKey { family: "wifdraw", owner: "images/target_spec.rs::mapped_color_format", check: "draw.color.bind_format", part: "predicate part",
                    prerequisite: "active CB format, number type and swap" },
                "nonzero color format [4:0], number type [2:0] and swap [1:0] share CB_COLORn_INFO",
            ),
            "draw.depth.bind_format" => (
                RowKey { family: "wifdraw", owner: "images/target_spec.rs::mapped_depth_format", check: "draw.depth.bind_format", part: "predicate part",
                    prerequisite: "active DB format and stencil form" },
                "active depth format [1:0] jointly with stencil format bit 0",
            ),
            _ => return None,
        };
        self.evaluation(row, scenario, class, Provenance::Varied {
            domain, representative: class, preserved: "actual slot or depth route and any known format operands",
        }, 0, "target_register_format")
    }

    pub(crate) fn exact_guard_evaluation(&mut self, rule: &str, offer: u64, input_class: Option<&'static str>) -> Option<Evaluation<'_, On>> {
        let (row, class, facts) = match rule {
            "draw.stage.empty_buffer" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_stage_items => draw.rs::DrawLane::empty_buffer", check: "draw.stage.empty_buffer",
                    part: "vertex or pixel/resource occurrence", prerequisite: "applicable resource item" },
                input_class?, "bound buffer item with no byte in range and the device's null-descriptor offer",
            ),
            "draw.stage.image_storage_stage" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_stage_items => draw.rs::storage_stage_supported_check", check: "draw.stage.image_storage_stage",
                    part: "vertex or pixel/resource occurrence", prerequisite: "applicable resource item" },
                input_class?, "vertex stage with a storage image binding",
            ),
            "draw.stage.image_table_extent" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_stage_items => draw.rs::StageIo::table_extent_admission", check: "draw.stage.image_table_extent",
                    part: "vertex or pixel/resource occurrence", prerequisite: "applicable resource item" },
                input_class?, "bindless table with an entry count",
            ),
            "draw.packet.required_words" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::what_if_prefix => draw.rs::draw_packet_body", check: "draw.packet.required_words", part: "predicate part",
                    prerequisite: "selected geometry opcode and original payload span" },
                input_class?, "selected AMD PAL packet opcode and payload span",
            ),
            "draw.indirect.count_feature" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::what_if_indirect => draw.rs::indirect_count_offer", check: "draw.indirect.count_feature", part: "predicate part",
                    prerequisite: "COUNT_INDIRECT_ENABLE and actual offer" },
                "indirect_count_offer", "drawIndirectCount feature from the device report",
            ),
            "draw.indirect.first_instance_offer" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::what_if_indirect => draw.rs::indirect_first_instance_offered_check", check: "draw.indirect.first_instance_offer", part: "predicate part",
                    prerequisite: "nonzero indirect work and actual offer" },
                "indirect_instance_offer", "drawIndirectFirstInstance feature from the device report",
            ),
            "draw.state.attachless_extent" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_stages => draw.rs::framebuffer_fits_check", check: "draw.state.attachless_extent", part: "occurrence",
                    prerequisite: "decoded draw targets" },
                "framebuffer_extent", "decoded attachless extent and framebuffer limits from the device report",
            ),
            "draw.state.sample_shading_offer" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_stages => draw.rs::sample_shading_check", check: "draw.state.sample_shading_offer", part: "occurrence",
                    prerequisite: "decoded draw targets" },
                "sample_shading_offer", "pixel sample rate and sampleRateShading feature from the device report",
            ),
            "draw.state.scissors" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_stages => draw.rs::scissors_empty_check", check: "draw.state.scissors", part: "occurrence",
                    prerequisite: "decoded draw targets" },
                "scissors", "decoded clip rectangles for all active viewports",
            ),
            "draw.program.resolver_capacity" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_bound_program => draw.rs::resolver_jobs_fit_check", check: "draw.program.resolver_capacity", part: "predicate part",
                    prerequisite: "stage bindings and draw form" },
                "resolver_jobs", "native job count and resolver capacity",
            ),
            "draw.program.resolver_available" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_bound_program => draw.rs::resolver_ring_present_check", check: "draw.program.resolver_available", part: "predicate part",
                    prerequisite: "nonzero resolver jobs" },
                "resolver_ring", "native resolver ring address after nonzero job count",
            ),
            "draw.program.pixel_interlock_declaration" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_bound_program => draw.rs::stored_pops_match_check", check: "draw.program.pixel_interlock_declaration", part: "predicate part",
                    prerequisite: "bound pixel and interlock form" },
                "pops_declaration", "actual stored shader and native pixel ordering form",
            ),
            "draw.state.clamp_range" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::clamp_range_fits_check", check: "draw.state.clamp_range", part: "occurrence",
                    prerequisite: "draw state descendant with proved register and route inputs" },
                "clamp_range", "actual depth representation and decoded clamp range",
            ),
            "draw.state.logic_mixed_slots" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::logic_slots_compatible_check", check: "draw.state.logic_mixed_slots", part: "occurrence",
                    prerequisite: "draw state descendant with proved register and route inputs" },
                "logic_slots", "actual selected blend slots and which consume the logic operation",
            ),
            "draw.state.logic_blend" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::blend_disabled_check", check: "draw.state.logic_blend", part: "occurrence",
                    prerequisite: "draw state descendant with proved register and route inputs" },
                input_class?, "actual blend enable in a selected logic-operation slot",
            ),
            "draw.color_pass.preferred_area" => (
                RowKey { family: "wifdraw", owner: "draw/color_pass.rs::Plan::open", check: "draw.color_pass.preferred_area",
                    part: "predicate part", prerequisite: "preferred and needed areas plus slot loads" },
                input_class?, "actual candidate render areas and ordered coverage holes of all attachment loads",
            ),
            "draw.state.sample_mask" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::sample_mask", check: "draw.state.sample_mask", part: "occurrence",
                    prerequisite: "draw state descendant with proved register and route inputs" },
                "same_mask", "decoded PA_SC_AA_MASK words for all four pixel positions",
            ),
            "draw.state.alpha_to_coverage" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::alpha_to_coverage", check: "draw.state.alpha_to_coverage", part: "occurrence",
                    prerequisite: "draw state descendant with proved register and route inputs" },
                "alpha_dither", "decoded DB_ALPHA_TO_MASK enable and dither pattern",
            ),
            "draw.state.shader_control" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::shader_control", check: "draw.state.shader_control", part: "occurrence",
                    prerequisite: "draw state descendant with proved register and route inputs" },
                "pixel_shader_control", "decoded DB_SHADER_CONTROL coverage export control",
            ),
            "draw.state.depth_bounds" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::depth_bounds", check: "draw.state.depth_bounds", part: "occurrence",
                    prerequisite: "draw state descendant with proved register and route inputs" },
                "depth_bounds", "decoded depth bound enable and its two f32 endpoints",
            ),
            "draw.state.line_mode" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::line_mode", check: "draw.state.line_mode", part: "occurrence",
                    prerequisite: "draw state descendant with proved register and route inputs" },
                input_class?, "actual raster primitive and decoded line rasterization control",
            ),
            "draw.state.line_width" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::line_width", check: "draw.state.line_width", part: "occurrence",
                    prerequisite: "draw state descendant with proved register and route inputs" },
                input_class?, "actual raster primitive and fixed-point PA_SU_LINE_CNTL width",
            ),
            "draw.state.logic_operation" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::logic_operation", check: "draw.state.logic_operation", part: "occurrence",
                    prerequisite: "draw state descendant with proved register and route inputs" },
                "rop3", "decoded ROP3 for the actual color mode",
            ),
            "draw.state.logic_format" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::logic_format", check: "draw.state.logic_format", part: "occurrence",
                    prerequisite: "draw state descendant with proved register and route inputs" },
                input_class?, "actual held color format of an active ROP3 slot",
            ),
            "draw.state.polygon" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::polygon_mode", check: "draw.state.polygon", part: "occurrence",
                    prerequisite: "draw state descendant with proved register and route inputs" },
                "polygon", "actual decoded draw registers and selected geometry or attachment facts",
            ),
            "draw.state.point_size" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::points", check: "draw.state.point_size", part: "occurrence",
                    prerequisite: "draw state descendant with proved register and route inputs" },
                "point_size", "actual decoded draw registers and selected geometry or attachment facts",
            ),
            "draw.state.vertex_outputs" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::vertex_outputs", check: "draw.state.vertex_outputs", part: "occurrence",
                    prerequisite: "draw state descendant with proved register and route inputs" },
                "vertex_outputs", "actual decoded draw registers and selected geometry or attachment facts",
            ),
            "draw.state.depth_bias" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::depth_bias", check: "draw.state.depth_bias", part: "occurrence",
                    prerequisite: "draw state descendant with proved register and route inputs" },
                "depth_bias", "actual decoded draw registers and selected geometry or attachment facts",
            ),
            "draw.state.viewport" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::viewport", check: "draw.state.viewport", part: "occurrence",
                    prerequisite: "draw state descendant with proved register and route inputs" },
                input_class?, "actual decoded draw registers and selected geometry or attachment facts",
            ),
            "draw.state.clip_volume" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::clip_volume", check: "draw.state.clip_volume", part: "occurrence",
                    prerequisite: "draw state descendant with proved register and route inputs" },
                "clip_volume", "actual decoded draw registers and selected geometry or attachment facts",
            ),
            "draw.state.viewport_clamp" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::viewport_clamp", check: "draw.state.viewport_clamp", part: "occurrence",
                    prerequisite: "draw state descendant with proved register and route inputs" },
                input_class?, "actual decoded draw registers and selected geometry or attachment facts",
            ),
            "draw.state.topology" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::topology", check: "draw.state.topology", part: "occurrence", prerequisite: "draw state descendant with proved register and route inputs" },
                "known_state", "actual native decoded draw state or bound pixel program",
            ),
            "draw.program.pixel_tests_declaration" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_bound_program => draw.rs::stored_tests_match_check", check: "draw.program.pixel_tests_declaration", part: "predicate part", prerequisite: "bound pixel and memory-write fact" },
                "known_state", "actual native decoded draw state or bound pixel program",
            ),
            "draw.state.assembly" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::assembly", check: "draw.state.assembly", part: "occurrence",
                    prerequisite: "draw state descendant with proved register and route inputs" },
                "assembly", "actual decoded target aspects, primitive form and raster registers",
            ),
            "draw.state.stencil" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::stencil", check: "draw.state.stencil", part: "occurrence",
                    prerequisite: "draw state descendant with proved register and route inputs" },
                "stencil_faces", "actual decoded target aspects, primitive form and raster registers",
            ),
            "draw.state.raster_registers" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_draw_state => draw.rs::state_predicate::raster_registers_ms", check: "draw.state.raster_registers", part: "occurrence",
                    prerequisite: "draw state descendant with proved register and route inputs" },
                "raster_registers", "actual decoded target aspects, primitive form and raster registers",
            ),
            "draw.target.color_clear_deferred" => (
                RowKey { family: "wifdraw", owner: "images/target_spec.rs::bind_color_with", check: "draw.target.color_clear_deferred",
                    part: "color slot or depth plane", prerequisite: "applicable target bind descendant" },
                input_class?, "actual full bound target extent, tracked metadata fill layers and ordered refill debt",
            ),
            "draw.stage.instance_table" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_stages => draw.rs::instance_id_table_admission", check: "draw.stage.instance_table", part: "occurrence", prerequisite: "index2 instance table" },
                "instance_table", "actual vertex stage form, private instance table and device offer",
            ),
            "draw.program.pixel_storage_order" => (
                RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_bound_program => draw.rs::pixel_storage_admission", check: "draw.program.pixel_storage_order", part: "predicate part", prerequisite: "pixel writes a storage image" },
                "storage_state", "actual bound pixel storage writes and depth or stencil comparisons",
            ),
            _ => return None,
        };
        self.evaluation(row, "native_guard", class, Provenance::Exact { facts }, offer, "native_draw_guard")
    }

    pub(crate) fn draw_opcode_evaluation(&mut self) -> Option<Evaluation<'_, On>> {
        let row = RowKey { family: "wifdraw", owner: "draw/survey.rs::what_if_prefix => draw.rs::draw_opcode_supported_check",
            check: "draw.packet.opcode", part: "predicate part", prerequisite: "identified draw command" };
        self.evaluation(row, "decoded_packet", "actual_opcode", Provenance::Exact {
            facts: "opcode of the draw command entering native packet admission",
        }, 0, "native_draw_packet")
    }

    pub(crate) fn restart_word_evaluation(&mut self, width: u64, class: &'static str) -> Option<Evaluation<'_, On>> {
        let row = RowKey { family: "wifdraw", owner: "draw.rs::restart_index_ok", check: "draw.index.restart",
            part: "index width (2 or 4)", prerequisite: "indexed nonzero draw with restart and admitted primitive" };
        let scenario = match width { 2 => "u16", 4 => "u32", _ => return None };
        self.evaluation(row, scenario, class, Provenance::Varied {
            domain: "the full restart register word, equal to or different from the fixed sentinel",
            representative: class, preserved: "index width and admitted indexed restart route",
        }, 0, "fixed_restart_index")
    }

    pub(crate) fn depth_writer_evaluation(&mut self, stencil: bool, class: &'static str) -> Option<Evaluation<'_, On>> {
        let scenario = if stencil { "stencil_plane" } else { "depth_plane" };
        let row = RowKey { family: "wifdraw", owner: "draw/survey.rs::observe_depth_load => draw.rs::depth_plane_load_proved_check",
            check: "draw.depth.load_contents", part: "predicate part", prerequisite: "bound read aspect, rectangle and no covering clear" };
        self.evaluation(row, scenario, class, Provenance::Premise {
            missing: "coverage from the refused earlier writer",
            preserved: "actual image, depth or stencil plane, view slices, and requested render rectangle",
        }, 0, "depth_stencil_load")
    }

    pub(crate) fn texture_view_evaluation(&mut self, reader: u8) -> Option<Evaluation<'_, On>> {
        let class = ["sampled", "storage", "table_entry"].get(reader as usize)?;
        self.evaluation(TEXTURE_VIEW_ROW, "held_view", class, Provenance::Exact {
            facts: "actual held view, reachable levels and layers, and ordered native image contents",
        }, 0, "draw_texture_view")
    }

    pub(crate) fn report_table_view_after_missing_writer(&mut self, missing: Option<&'static str>) {
        const PROOF: &str = "missing_writer_destination_leaves_table_memory_readable";
        let pass = missing.is_none();
        self.scope.draw_shadows.estimate(rdna::seal::Estimate {
            row: TEXTURE_VIEW_ROW,
            outcome: if pass { rdna::seal::Outcome::Pass } else { rdna::seal::Outcome::Fail },
            premises: PROOF,
        });
        self.named(TEXTURE_WRITER_VIEW, 2, Outcome::Assumed { pass, proof: PROOF }, None,
            missing.unwrap_or("table_view_contents_proved"));
    }

    pub(crate) fn ordered_writer_state_evaluation(&mut self, rule: DrawRule, part: u8) -> Option<Evaluation<'_, On>> {
        let (owner, prerequisite, part_key, class) = match (rule.id(), part) {
            ("draw.writer.texture_taint", 0) => ("draw.rs::texture_writer_taint", "sampled and storage image-base taint roots", "reader", "sampled"),
            ("draw.writer.texture_taint", 1) => ("draw.rs::texture_writer_taint", "sampled and storage image-base taint roots", "reader", "storage"),
            ("draw.writer.unknown_read", 0) => ("draw.rs::unrun_findings", "draw-wide taint from a writer with an unknown destination", "0", "draw"),
            _ => return None,
        };
        let row = RowKey { family: "wifdraw", owner, check: rule.id(), part: part_key, prerequisite };
        self.evaluation(row, "ordered_writer_state", class, Provenance::Exact {
            facts: "current command's ordered writer book",
        }, 0, "draw_writer_state")
    }

    pub(crate) fn completed_depth_evaluation(&mut self) -> Option<Evaluation<'_, On>> {
        let row = RowKey {
            family: "wifdraw", owner: "images/target_spec.rs::bind_depth_with", check: INERT_DEPTH_SETUP.id(),
            part: "1", prerequisite: "prepared depth view admitted to compression tracking and refill",
        };
        self.evaluation(row, "prepared_depth_view", "completed_native_binding", Provenance::Exact {
            facts: "native depth view and result of its ordered refill",
        }, 0, "inert_depth_binding")
    }

    pub(crate) fn reserved_bits_evaluation(&mut self, rule: DrawRule, slot: u32, selection: &'static str, class: &'static str) -> Option<Evaluation<'_, On>> {
        const SLOTS: [&str; 8] = ["slot0", "slot1", "slot2", "slot3", "slot4", "slot5", "slot6", "slot7"];
        let (prerequisite, part, slot) = match selection {
            "color_slot_bound" => ("bound colour slot", "slot", *SLOTS.get(slot as usize)?),
            "color_slot_bound&&DCC_ENABLE=1" => ("bound colour slot and DCC", "slot", *SLOTS.get(slot as usize)?),
            "depth_target_bound" => ("depth attachment", "0", "depth"),
            "DB_Z_INFO.FORMAT!=0" => ("depth plane", "0", "depth"),
            "DB_STENCIL_INFO.FORMAT=1" => ("stencil plane", "0", "depth"),
            "depth_target_bound&&TILE_SURFACE_ENABLE=1" => ("depth attachment and HTILE", "0", "depth"),
            _ => return None,
        };
        let row = RowKey { family: "wifdraw", owner: "targets/reserved_bits.rs::observe_rows", check: rule.id(), part, prerequisite };
        self.evaluation(row, slot, class, Provenance::Varied {
            domain: "zero and nonzero projections onto the reserved field mask",
            representative: class,
            preserved: selection,
        }, 0, "bound_target_register")
    }

    pub(crate) fn plane_base_evaluation(
        &mut self, rule: DrawRule, slot: u8, scenario: &'static str, class: &'static str,
    ) -> Option<Evaluation<'_, On>> {
        const COLOR_SCENARIOS: [[&str; 3]; 8] = [
            ["slot0.alignment_256_or_deferred", "slot0.alignment_4k", "slot0.alignment_64k"],
            ["slot1.alignment_256_or_deferred", "slot1.alignment_4k", "slot1.alignment_64k"],
            ["slot2.alignment_256_or_deferred", "slot2.alignment_4k", "slot2.alignment_64k"],
            ["slot3.alignment_256_or_deferred", "slot3.alignment_4k", "slot3.alignment_64k"],
            ["slot4.alignment_256_or_deferred", "slot4.alignment_4k", "slot4.alignment_64k"],
            ["slot5.alignment_256_or_deferred", "slot5.alignment_4k", "slot5.alignment_64k"],
            ["slot6.alignment_256_or_deferred", "slot6.alignment_4k", "slot6.alignment_64k"],
            ["slot7.alignment_256_or_deferred", "slot7.alignment_4k", "slot7.alignment_64k"],
        ];
        let (owner, prerequisite, scenario) = match rule.id() {
            "draw.depth.base" => ("images/depthproof.rs::observe_bases", "enabled Z plane", scenario),
            "draw.stencil.base" => ("images/depthproof.rs::observe_bases", "enabled stencil plane", scenario),
            "draw.color.base" | "draw.color.dcc_base" => {
                let align = match scenario {
                    "alignment_256_or_deferred" => 0,
                    "alignment_4k" => 1,
                    "alignment_64k" => 2,
                    _ => return None,
                };
                let gate = if rule.id() == "draw.color.base" { "enabled colour plane" } else { "active DCC plane" };
                ("images/colorproof.rs::observe_bases", gate, COLOR_SCENARIOS.get(slot as usize)?[align])
            }
            _ => return None,
        };
        let row = RowKey {
            family: "wifdraw", owner, check: rule.id(), part: "predicate part", prerequisite,
        };
        self.evaluation(row, scenario, class, Provenance::Varied {
            domain: "gfx103 base words and SW_MODE alignment classes",
            representative: class,
            preserved: "enabled plane and all known base and swizzle fields",
        }, 0, "enabled_target_plane")
    }

    pub(crate) fn writer_range_evaluation(
        &mut self, reader: WriterRead, form: DecisionForm, representative: Option<&'static str>,
    ) -> Option<Evaluation<'_, On>> {
        let (scenario, provenance) = match form {
            DecisionForm::Exact => ("ordered_writer_book", Provenance::Exact { facts: "command-ordered book and native read interval" }),
            DecisionForm::Tainted(MISSING_WRITER_PARTITION) => {
                let representative = representative?;
                (representative, Provenance::Varied {
                    domain: "nonempty guest byte destinations by writer kind and relation to the read",
                    representative,
                    preserved: "read interval and ordered known writers",
                })
            }
            _ => return None,
        };
        let range_row = if let DecisionForm::Tainted(MISSING_WRITER_PARTITION) = form
            && !matches!(reader, WriterRead::TextureMemory | WriterRead::TableEntryMemory)
        {
            let class = representative?;
            Some(Input {
                row: RowKey {
                    family: "wifdraw",
                    owner: "draw/survey.rs::observe_writers/what_if_range => issue/seam.rs::Unrun::writer_coverage",
                    check: "draw.range.writer",
                    part: "predicate part",
                    prerequisite: "reader range and ordered writer evidence",
                },
                scenario: "assumed_writer_destination",
                class,
                occurrence: Occurrence { command: self.at.cmd(), version: self.at.seq, generation: 0 },
                run: self.scope.sealed_run?,
                provenance: Provenance::Premise {
                    missing: "guest destination of the refused writer",
                    preserved: "native read interval, known overlaps and earlier command order",
                },
                device_offer: 0,
                specialization: "ordered_guest_writer",
            })
        } else {
            None
        };
        let evaluation = self.evaluation(reader.row(), scenario, reader.class(), provenance, 0, "ordered_guest_writer")?;
        Some(if let Some(input) = range_row { evaluation.with_related_inputs(vec![input]) } else { evaluation })
    }

    /// The missing-input obligation a native stop of this command carries as a
    /// related input. It names the operand left unproduced by the stop's failing arm.
    pub(crate) fn absent_input(&self, absent: AbsentOperand, specialization: &'static str) -> Option<Input> {
        Some(absent.input(self.at, self.scope.sealed_run?, specialization))
    }

    pub(crate) fn evaluation(
        &mut self, row: RowKey<'static>, scenario: &'static str, class: &'static str, provenance: Provenance,
        device_offer: u64, specialization: &'static str,
    ) -> Option<Evaluation<'_, On>> {
        self.resource_evaluation(row, scenario, class, provenance, 0, device_offer, specialization)
    }

    pub(crate) fn resource_evaluation(
        &mut self, row: RowKey<'static>, scenario: &'static str, class: &'static str, provenance: Provenance,
        generation: u64, device_offer: u64, specialization: &'static str,
    ) -> Option<Evaluation<'_, On>> {
        let run = self.scope.sealed_run?;
        let at = self.at;
        Some(Evaluation::begin(&mut self.scope.sealed, || Input {
            row, scenario, class, occurrence: Occurrence { command: at.cmd(), version: at.seq, generation },
            run, provenance, device_offer, specialization,
        }))
    }

    /// A target bind can consume other sealed decisions before it returns.
    /// Give its outstanding evaluation a separate batch so nested decisions keep
    /// their original inputs and consumers without borrowing the outer batch.
    pub(crate) fn with_target_evaluation<T, I>(
        &mut self, row: RowKey<'static>, scenario: &'static str, class: &'static str,
        provenance: Provenance, generation: u64, device_offer: u64,
        input: I,
        on: impl FnOnce(&mut Evaluation<'_, On>, &mut Self, I) -> T,
        off: impl FnOnce(&mut Self, I) -> T,
    ) -> T {
        let Some(run) = self.scope.sealed_run else { return off(self, input); };
        let at = self.at;
        let index = self.scope.target_sealed.iter().position(|(held, _)| *held == row).unwrap_or_else(|| {
            self.scope.target_sealed.push((row, Some(rdna::seal::WitnessBatch::default())));
            self.scope.target_sealed.len() - 1
        });
        let mut batch = self.scope.target_sealed[index].1.take().expect("one active evaluation per target rule");
        let result = {
            let mut evaluation = Evaluation::begin(&mut batch, || Input {
                row, scenario, class, occurrence: Occurrence { command: at.cmd(), version: at.seq, generation },
                run, provenance, device_offer, specialization: "draw_target",
            });
            on(&mut evaluation, self, input)
        };
        self.scope.target_sealed[index].1 = Some(batch);
        result
    }

    pub(crate) fn replay_target_evaluation(&mut self, row: RowKey<'static>, scenario: &'static str,
        class: &'static str, generation: u64, device_offer: u64, facts: &'static str,
    ) -> Option<Evaluation<'_, On>> {
        if !matches!(self.scope.sealed_run, Some(rdna::seal::Run::Replay { .. })) { return None; }
        self.resource_evaluation(row, scenario, class, Provenance::Exact { facts }, generation, device_offer, "draw_target")
    }

    /// Record the selected edge at the call site of the shared predicate.
    #[track_caller]
    pub(crate) fn branch(&mut self, rule: DrawRule, part: u8, edge: Edge, value: Option<u64>, reason: Option<&'static str>, form: DecisionForm) {
        let id = self.scope.draw_rules.intern(rule);
        self.branch_for(Rule::DrawCoverage(id), part, edge, value, reason, form);
    }

    #[track_caller]
    pub(crate) fn branch_for(&mut self, rule: Rule, part: u8, edge: Edge, value: Option<u64>, reason: Option<&'static str>, form: DecisionForm) {
        let id = rule.metadata_with_draw(&self.scope.draw_rules).0;
        let branch = Branch { site: std::panic::Location::caller(), edge };
        self.record_decision(rule, part, value, reason, form, NativePredicate::deciding(id, branch));
    }

    pub(crate) fn writer_coverage(&mut self, rule: DrawRule, unknown: Option<&'static str>) {
        for rule in [rule, UNKNOWN_DESTINATION] {
            self.named(rule, 0, Outcome::Exact(unknown.is_none()), None, unknown.unwrap_or(rule.reason()));
        }
    }

    pub(crate) fn record_survey_visit(&mut self, row: RowKey<'static>, operand: &'static str) {
        self.scope.draw_shadows.survey(rdna::seal::SurveyVisit { row, operand });
    }

    pub(crate) fn check(&mut self, rule: DrawRule, part: u8, outcome: Outcome, value: Option<u64>) {
        let id = self.scope.draw_rules.intern(rule);
        self.scope.check(self.at, Rule::DrawCoverage(id), part, outcome, value);
    }

    pub(crate) fn named(&mut self, rule: DrawRule, part: u8, outcome: Outcome, value: Option<u64>, reason: &'static str) {
        let id = self.scope.draw_rules.intern(rule);
        self.scope.named(self.at, Rule::DrawCoverage(id), part, outcome, value, Some(reason));
    }

    pub(crate) fn result<T>(&mut self, rule: DrawRule, part: u8, result: &Result<T, &'static str>, value: Option<u64>) {
        self.named(rule, part, Outcome::Exact(result.is_ok()), value, result.as_ref().err().copied().unwrap_or(rule.reason));
    }

    pub(crate) fn vgt_field_report(&mut self, rule: Rule, part: u8, name: &'static str, value: u64, pass: bool) {
        self.scope.named(self.at, rule, part, Outcome::Exact(pass), Some(value), Some(name));
    }

    pub(crate) fn vgt_field_partition(&mut self, rule: Rule, part: u8, name: &'static str, outcome: Outcome) {
        self.scope.named(self.at, rule, part, outcome, None, Some(name));
    }

    pub(crate) fn vgt_evaluation(&mut self, rule: Rule, part: u8, scenario: &'static str, class: &'static str) -> Option<Evaluation<'_, On>> {
        type VgtRows = (Vec<RowKey<'static>>, Vec<RowKey<'static>>);
        static ROWS: std::sync::OnceLock<VgtRows> = std::sync::OnceLock::new();
        let (initiator, vgt) = ROWS.get_or_init(|| {
            let mut initiator = Vec::new();
            let mut vgt = Vec::new();
            for line in include_str!("../catalogue/wifdraw.tsv").lines().skip(1) {
                let columns: Vec<_> = line.split('\t').collect();
                let [owner, check, prerequisite, "V", _, part, _] = columns.as_slice() else { continue };
                if !owner.starts_with("draw/vgt.rs::") { continue; }
                let rows = match *check {
                    "draw.initiator.field" => &mut initiator,
                    "draw.vgt.field" => &mut vgt,
                    _ => continue,
                };
                assert_eq!(part.parse::<usize>().ok(), Some(rows.len()));
                rows.push(RowKey { family: "wifdraw", owner, check, part, prerequisite });
            }
            (initiator, vgt)
        });
        let row = match rule {
            Rule::DrawInitiator => *initiator.get(part as usize)?,
            Rule::DrawVgtState => *vgt.get(part as usize)?,
            _ => return None,
        };
        self.vgt_varied(row, scenario, class)
    }

    pub(crate) fn vgt_output_evaluation(&mut self, scenario: &'static str, class: &'static str) -> Option<Evaluation<'_, On>> {
        let row = RowKey {
            family: "wifdraw", owner: "draw/vgt.rs::out_prim_class => draw/vgt.rs::predicate::output_primitive_check",
            check: "draw.vgt.output_primitive", part: "0", prerequisite: "geometry and primitive in 1..=7 or 17",
        };
        self.vgt_varied(row, scenario, class)
    }

    fn vgt_varied(&mut self, row: RowKey<'static>, scenario: &'static str, class: &'static str) -> Option<Evaluation<'_, On>> {
        self.evaluation(row, scenario, class, Provenance::Varied {
            domain: "equal and differing values on the selected register mask",
            representative: class,
            preserved: "packet form and applicable register or primitive class",
        }, 0, "draw_geometry_register")
    }

    pub(in crate::gpu::native_frame) fn survey(
        &mut self, check: SurveyPredicate, part: u8, value: Option<u64>, reason: Option<&'static str>,
        selector_route: Option<&'static str>,
    ) {
        let rule = check.rule();
        let native = NativePredicate::survey(check);
        if let Some(route) = selector_route {
            let rule = Rule::DrawCoverage(self.scope.draw_rules.intern(rule));
            self.scope.checks.entry(self.at).or_default().push(Check {
            range_guard: None, assumption: None, site: None, range_native: None, predicate: None, translation_native: None, compute_native: None, image_native: None, native_copy_predicate: false,
            #[cfg(test)]
            native_predicate: false,
                rule, part, records: None, native: Some(native), value, reason,
                outcome: Outcome::Selector { taken: native.passed(), route },
                guard: Default::default(), blockers: Vec::new(),
            });
        } else {
            self.marked(rule, part, value, reason.unwrap_or(rule.reason), native, None);
        }
    }

    pub(in crate::gpu::native_frame) fn survey_estimate(
        &mut self, row: RowKey<'static>, rule: DrawRule, part: u8, value: Option<u64>,
        reason: Option<&'static str>, passed: bool,
    ) {
        self.scope.draw_shadows.estimate(rdna::seal::Estimate {
            row,
            outcome: if passed { rdna::seal::Outcome::Pass } else { rdna::seal::Outcome::Fail },
            premises: "survey evaluation outside the native draw's adopted decision",
        });
        self.named(rule, part, Outcome::Unresolved("survey_estimate"), value, reason.unwrap_or(rule.reason));
    }

    pub(in crate::gpu::native_frame) fn output_primitive(
        &mut self, rule: DrawRule, output: u32, check: ProductionCheck<bool>,
    ) {
        self.marked(rule, 0, Some(u64::from(output)), rule.reason,
            NativePredicate::from_branch(rule.id, check.branch.expect("VGT output was observed")), None);
    }

    pub(crate) fn target_extent(&mut self, rule: DrawRule, part: u8, value: Option<u64>, check: crate::gpu::offer::ImageExtentCheck) {
        self.marked(rule, part, value, rule.reason, NativePredicate::target_extent(check), None);
    }

    pub(crate) fn image_predicate(&mut self, rule: DrawRule, part: u8, value: Option<u64>, reason: &'static str,
        check: crate::gpu::native_frame::images::predicate::ImagePredicate) {
        self.marked(rule, part, value, reason, NativePredicate::image(check), None);
    }

    pub(crate) fn image_selector(&mut self, rule: DrawRule, part: u8, value: Option<u64>, route: &'static str,
        check: crate::gpu::native_frame::images::predicate::ImagePredicate) {
        let native = NativePredicate::image(check);
        assert!(native.agrees(rule));
        let rule = Rule::DrawCoverage(self.scope.draw_rules.intern(rule));
        self.scope.checks.entry(self.at).or_default().push(Check {
            range_guard: None, assumption: None, site: None, range_native: None, predicate: None, translation_native: None, compute_native: None, image_native: None, native_copy_predicate: false,
            #[cfg(test)]
            native_predicate: false,
            rule, part, records: None, native: Some(native), value, reason: None,
            outcome: Outcome::Selector { taken: native.passed(), route },
            guard: Default::default(), blockers: Vec::new(),
        });
    }

    pub(crate) fn argument_evaluation(&mut self, field: DrawArgField, class: &'static str) -> Option<Evaluation<'_, On>> {
        let (predicate, check, prerequisite) = match field {
            DrawArgField::Vertex => ("draw/survey.rs::visit_indirect_record => rdna/kernels.rs::draw_arg_zero",
                "draw.indirect.record_vertex_word", "firstVertex/vertexOffset is zero"),
            DrawArgField::Instance => ("draw/survey.rs::visit_indirect_record => rdna/kernels.rs::draw_arg_zero",
                "draw.indirect.record_instance_word", "firstInstance is zero when no slot is named"),
            DrawArgField::IndexEnd => ("draw/survey.rs::visit_indirect_record => rdna/kernels.rs::draw_arg_index",
                "draw.indirect.record_index_end", "zero indexCount or 64-bit firstIndex+indexCount within index buffer"),
        };
        let row = RowKey {
            family: "wifdraw", owner: predicate, check, part: "record ordinal or symbolic remainder", prerequisite,
        };
        self.evaluation(row, "missing_indirect_argument", class, Provenance::Varied {
            domain: "zero and nonzero argument words or indexed span within and outside the bound",
            representative: class,
            preserved: "indexed form, slot requirement, known captured words and index capacity",
        }, 0, "draw_argument_cpu_evaluation")
    }

    pub(crate) fn argument_check(&mut self, rule: DrawRule, value: u64, check: DrawArgWitness, tainted: bool) {
        let outcome = if tainted {
            Outcome::DrawTainted { pass: check.passed(), evidence: "saved_argument_word_before_refused_writer" }
        } else {
            Outcome::Exact(check.passed())
        };
        self.check(rule, 0, outcome, Some(value));
    }

    fn marked(&mut self, rule: DrawRule, part: u8, value: Option<u64>, reason: &'static str, native: NativePredicate, stand_in: Option<&'static str>) {
        assert!(native.agrees(rule));
        let rule = Rule::DrawCoverage(self.scope.draw_rules.intern(rule));
        self.record_marked(rule, part, value, reason, native, stand_in);
    }

    fn record_marked(&mut self, rule: Rule, part: u8, value: Option<u64>, reason: &'static str, native: NativePredicate, stand_in: Option<&'static str>) {
        let form = stand_in.map_or(DecisionForm::Exact, DecisionForm::Tainted);
        self.record_decision(rule, part, value, Some(reason), form, native);
    }

    fn record_decision(&mut self, rule: Rule, part: u8, value: Option<u64>, reason: Option<&'static str>, form: DecisionForm, native: NativePredicate) {
        let passed = native.passed();
        let outcome = match form {
            DecisionForm::Exact => Outcome::Exact(passed),
            DecisionForm::Selector(route) => Outcome::Selector { taken: passed, route },
            DecisionForm::Tainted(evidence) => Outcome::DrawTainted { pass: passed, evidence },
        };
        self.scope.checks.entry(self.at).or_default().push(Check {
            range_guard: None, assumption: None, site: None, range_native: None, predicate: None, translation_native: None, compute_native: None, image_native: None, native_copy_predicate: false,
            #[cfg(test)]
            native_predicate: false,
            rule, part, records: None, native: Some(native), outcome, value, reason,
            guard: Default::default(), blockers: Vec::new(),
        });
    }

    pub(in crate::gpu::native_frame) fn production_partition(
        &mut self, rule: DrawRule, part: u8, outcome: Outcome, value: Option<u64>,
        branches: impl IntoIterator<Item = DrawBranch>,
    ) {
        let Some(classes) = ProductionClasses::collect(branches) else {
            self.check(rule, part, Outcome::Unresolved("production_partition_branches_unavailable"), value);
            return;
        };
        let id = Rule::DrawCoverage(self.scope.draw_rules.intern(rule));
        self.scope.checks.entry(self.at).or_default().push(Check {
            range_guard: None, assumption: None, site: None, range_native: None, predicate: None, translation_native: None, compute_native: None, image_native: None, native_copy_predicate: false,
            #[cfg(test)]
            native_predicate: false,
            rule: id, part, records: None, native: Some(NativePredicate::partition(rule, classes)),
            outcome, value, reason: Some(rule.reason), guard: Default::default(), blockers: Vec::new(),
        });
    }

    pub(in crate::gpu::native_frame) fn table_index_partition(
        &mut self, rule: DrawRule, part: u8, res: u64, entries: u32, reason: &'static str,
        below: Option<DrawBranch>, at_or_above: DrawBranch,
    ) {
        use crate::gpu::native_frame::draw::DrawGate::ImageTableIndex;
        if below != (entries != 0).then_some(DrawBranch::Accepted(ImageTableIndex))
            || at_or_above != DrawBranch::Refused(ImageTableIndex, reason)
        {
            self.named(rule, part, Outcome::Unresolved("image_table_bounds_partition_changed"), Some(res), reason);
            return;
        }
        self.production_partition(rule, part, Outcome::DrawDomain(Domain::TableIndex { entries }),
            Some(res), below.into_iter().chain([at_or_above]));
    }

    pub(crate) fn guarded(&mut self, guard: &'static str, visit: impl FnOnce(&mut Visit<'_>)) {
        self.scope.guarded(self.at, guard, |scope| visit(&mut Visit { at: self.at, scope }));
    }

    pub(crate) fn with_tainted_inputs(&mut self, evidence: &'static str, evaluate: impl FnOnce(&mut Visit<'_>)) {
        let start = self.scope.checks.get(&self.at).map_or(0, Vec::len);
        evaluate(self);
        if let Some(checks) = self.scope.checks.get_mut(&self.at) {
            for check in &mut checks[start..] {
                if let Outcome::Exact(pass) | Outcome::Selector { taken: pass, .. } = check.outcome {
                    check.outcome = Outcome::DrawTainted { pass, evidence };
                }
            }
        }
    }

    pub(crate) fn assuming(&mut self, proof: &'static str, evaluate: impl FnOnce(&mut Visit<'_>)) {
        let start = self.scope.checks.get(&self.at).map_or(0, Vec::len);
        self.guarded(proof, evaluate);
        if let Some(checks) = self.scope.checks.get_mut(&self.at) {
            for check in &mut checks[start..] {
                if let Outcome::Exact(pass) | Outcome::Selector { taken: pass, .. } = check.outcome {
                    check.outcome = Outcome::Assumed { pass, proof };
                }
            }
        }
    }

    pub(crate) fn indirect_records(&mut self, first: u32, end: Option<u32>, execution: RecordExecution, evaluate: impl FnOnce(&mut Visit<'_>)) {
        let start = self.scope.checks.get(&self.at).map_or(0, Vec::len);
        evaluate(self);
        if let Some(checks) = self.scope.checks.get_mut(&self.at) {
            for check in &mut checks[start..] {
                check.records = Some(RecordSet { first, end, execution });
            }
        }
    }

    pub(crate) fn writer(&mut self, rule: DrawRule, part: u8, range: GuestRange, book: BookRef<'_>, reason: &'static str, epoch: u64) {
        let BookRef::Plain(book) = book else {
            self.check(rule, part, Outcome::NotApplicable("no_replay_writer_book"), None);
            return;
        };
        let covered = book.covers(range);
        let mut blockers = Vec::new();
        if covered {
            let end = range.base.saturating_add(range.len);
            for &(lo, hi, writer, _) in &book.log {
                let base = range.base.max(lo);
                let lim = end.min(hi);
                if base < lim {
                    blockers.push(Blocker { source: "unrun_writer", writer: (writer != Unrun::NO_CMD).then_some(writer), base, len: lim - base, epoch });
                }
            }
            for &writer in &book.unknown_cmds {
                blockers.push(Blocker { source: "writer_extent_unknown", writer: Some(writer), base: range.base, len: range.len, epoch });
            }
            if book.unknown > book.unknown_cmds.len() as u64 {
                blockers.push(Blocker { source: "writer_log_incomplete", writer: None, base: range.base, len: range.len, epoch });
            }
        }
        let symbolic_only = book.unknown > 0 && !book.covers_known(range);
        if symbolic_only {
            let read = (range.base, range.base.saturating_add(range.len));
            // The writer interval is nonempty and lies within the guest
            // domain. Use one byte inside the read for the overlap class,
            // and one outside for the disjoint class, when each exists.
            // Known intervals are disjoint here; their presence cannot
            // change this query. Multiple unknown writers fail iff any meets
            // the read, so assigning each to the same class covers both edges.
            let lo = crate::mem::GUEST_BASE;
            let hi = crate::mem::GUEST_END;
            let overlap = (read.0.max(lo) < read.1.min(hi)).then(|| read.0.max(lo));
            let disjoint = if read.0 >= read.1 || lo < read.0 || lo >= read.1 {
                Some(lo)
            } else {
                (read.1 < hi).then_some(read.1)
            };
            if overlap.is_some() || disjoint.is_some() {
                self.check(rule, part, Outcome::DrawDomain(Domain::WriterOverlap { read: Some(read) }), Some(range.base));
            }
            self.scope.checks.get_mut(&self.at).unwrap().last_mut().unwrap().blockers = blockers.clone();
        }
        let rule = Rule::DrawCoverage(self.scope.draw_rules.intern(rule));
        self.scope.checks.entry(self.at).or_default().push(Check {
            range_guard: None, assumption: None, site: None, range_native: None, predicate: None, translation_native: None, compute_native: None, image_native: None, native_copy_predicate: false,
            #[cfg(test)]
            native_predicate: false,
            rule, part, records: None, native: None,
            outcome: if symbolic_only { Outcome::DrawTainted { pass: !covered, evidence: "unbounded_writer_in_conservative_book" } }
                else { Outcome::Exact(!covered) },
            value: Some(range.base), reason: Some(reason), guard: Default::default(), blockers,
        });
    }

    pub(crate) fn missing_writer<const TEXTURE_MEMORY: bool>(&mut self, reader: WriterRead, read: GuestRange, book: &Unrun) -> u8 {
        use crate::gpu::native_frame::draw::{WriterRangeBook, writer_range_decision};
        use crate::mem::{GUEST_BASE, GUEST_END};

        // FileHost::valid bounds any nonempty destination to [GUEST_BASE, GUEST_END).
        // Relative to the actual read interval, every destination overlaps or
        // is disjoint. A single byte in the intersection or its complement
        // represents each feasible class: both predicates look only for an
        // overlap, and only buffer-like reads include image spans. Those are
        // the two writer kinds in Unrun::note / note_image. Multiple missing
        // writers combine by OR; a pass requires every destination to miss.
        let start = read.base.max(GUEST_BASE);
        let end = read.base.saturating_add(read.len).min(GUEST_END);
        let overlap = (start < end).then_some(start);
        let disjoint = if overlap.is_none() || start > GUEST_BASE {
            Some(GUEST_BASE)
        } else {
            (end < GUEST_END).then_some(end)
        };

        // A known run-all span (or a known device-ranged writer for texture
        // memory) dominates every hypothetical destination. Use the production
        // known-writer check before considering only the missing input.
        let known = if TEXTURE_MEMORY { book.covers_memory_known(read) } else { book.covers_known(read) };
        let mut feasible = 0;
        let mut pass = 0;
        for (class, (label, base)) in WRITER_CLASSES.into_iter().zip([overlap, disjoint, overlap, disjoint]).enumerate() {
            let Some(base) = base else { continue };
            let bit = 1 << class;
            feasible |= bit;

            let mut representative = Unrun::default();
            let probe = if known {
                WriterRangeBook::Known(book)
            } else {
                if class < 2 { representative.ranges.add(base, base + 1); }
                else { representative.images.add(base, base + 1); }
                WriterRangeBook::Ordered(BookRef::Plain(&representative))
            };
            // No speculative writes are inserted in the real replay book.
            // The edge is diagnostic; only the real input carries exact evidence.
            if !writer_range_decision::<true, TEXTURE_MEMORY>(
                probe, reader, read,
                Some((self, DecisionForm::Tainted(MISSING_WRITER_PARTITION), Some(if known { KNOWN_WRITER_CLASSES[class] } else { label }))),
            ) {
                pass |= bit;
            }
        }
        let (rule, part) = reader.rule();
        self.named(rule, part, Outcome::DrawDomain(Domain::WriterRead { feasible, pass }), Some(read.base),
            if known { "known_run_all_writer_blocks_every_destination" } else { "guest_destination_overlap_by_writer_kind" });
        pass
    }
}

const UNKNOWN_DESTINATION: DrawRule = DrawRule::new(
    "draw.refused_writer_unbounded_destination", "-", "guest memory map; command-ordered native Unrun range and image ledger",
);

/// Report the ranges appended by a refusal. Only the engine branch that
/// records a bounded or unbounded destination may supply a witness.
#[derive(Clone, Copy)]
pub(crate) struct WriterMark {
    log: usize,
    unknown: u64,
}

impl WriterMark {
    pub(crate) fn before(book: &UnrunBook<'_>) -> Option<Self> {
        let BookRef::Plain(book) = book.book()? else { return None };
        Some(Self { log: book.log.len(), unknown: book.unknown })
    }

    pub(crate) fn visit(self, visit: &mut Visit<'_>, rule: DrawRule, book: &UnrunBook<'_>, epoch: u64, cause: &'static str) {
        let Some(BookRef::Plain(book)) = book.book() else { return };
        let mut blockers = Vec::new();
        for &(base, end, writer, image) in &book.log[self.log..] {
            blockers.push(Blocker {
                source: if image { "refused_image_writer" } else { "refused_buffer_writer" },
                writer: (writer != Unrun::NO_CMD).then_some(writer),
                base,
                len: end.saturating_sub(base),
                epoch,
            });
        }
        let count = blockers.len() as u64;
        let rule = Rule::DrawCoverage(visit.scope.draw_rules.intern(rule));
        let checks = visit.scope.checks.entry(visit.at).or_default();
        let unbounded = book.unknown > self.unknown;
        if let Some(coverage) = checks.iter_mut().rev().find(|check| check.rule == rule && check.value.is_none()) {
            coverage.value = Some(count);
            coverage.blockers = blockers;
        } else {
            checks.push(Check {
            range_guard: None, assumption: None, site: None, range_native: None, predicate: None, translation_native: None, compute_native: None, image_native: None, native_copy_predicate: false,
            #[cfg(test)]
            native_predicate: false,
                rule, part: 0, records: None, native: None, outcome: Outcome::Exact(!unbounded), value: Some(count),
                reason: Some(cause), guard: Default::default(), blockers,
            });
        }
        if unbounded {
            let rule = Rule::DrawCoverage(visit.scope.draw_rules.intern(UNKNOWN_DESTINATION));
            visit.scope.checks.entry(visit.at).or_default().push(Check {
            range_guard: None, assumption: None, site: None, range_native: None, predicate: None, translation_native: None, compute_native: None, image_native: None, native_copy_predicate: false,
            #[cfg(test)]
            native_predicate: false,
                rule, part: 0, records: None, native: None, outcome: Outcome::Unresolved("unknown_destination_reads_evaluated_at_consumers"),
                value: None, reason: Some(cause), guard: Default::default(), blockers: vec![Blocker {
                    source: "refused_writer_destination_envelope",
                    writer: (book.cmd != Unrun::NO_CMD).then_some(book.cmd),
                    base: crate::mem::GUEST_BASE, len: crate::mem::GUEST_END - crate::mem::GUEST_BASE, epoch,
                }],
            });
        }
    }
}

pub(crate) fn mask(word: Option<u32>, checked_bits: u32, expected: u32) -> Outcome {
    word.map_or(Outcome::MaskEqual { mask: checked_bits, expected }, |value| Outcome::Exact(value & checked_bits == expected))
}

/// For a mask-equality predicate, bits outside the mask are irrelevant and
/// every unequal word differs in at least one checked bit. The caller proves
/// that those are the only inputs the production decision inspects.
pub(crate) fn partition_mask(mask: u32, expected: u32, permits: impl Fn(u32) -> bool) -> Outcome {
    if !permits(expected) || (0..32).any(|bit| mask & (1 << bit) != 0 && permits(expected ^ (1 << bit))) {
        return Outcome::Unresolved("native_predicate_disagrees_with_mask_partition");
    }
    Outcome::MaskEqual { mask, expected }
}

/// At most 64 encodings. Enumerating encoded values includes named reserved cases.
pub(crate) fn field(word: Option<u32>, encodings: u8, pass: impl Fn(u32) -> bool) -> Outcome {
    word.map_or_else(|| {
        let pass_bits = (0..u32::from(encodings)).filter(|&value| pass(value)).fold(0, |bits, value| bits | (1 << value));
        Outcome::Finite { encodings, pass_bits }
    }, |value| Outcome::Exact(pass(value)))
}

pub(crate) fn field_subset(feasible: u64, pass: impl Fn(u32) -> bool) -> Outcome {
    debug_assert_ne!(feasible, 0);
    let pass = (0..64).filter(|&n| feasible & (1 << n) != 0 && pass(n)).fold(0, |bits, n| bits | (1 << n));
    Outcome::DrawDomain(Domain::EnumSubset { feasible, pass })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::{images, regs::{Regs, Space}};

    const CATALOGUE: &str = include_str!("../catalogue/wifdraw.tsv");

    use std::collections::BTreeMap;

    fn survey_owner(owner: &str) -> bool {
        matches!(owner.split("::").next(), Some("draw/survey.rs" | "draw/vgt.rs"))
    }

    #[derive(Clone, Default)]
    struct Witnesses {
        pairs: BTreeMap<(&'static str, u8), [Option<String>; 2]>,
        predicates: BTreeMap<&'static str, &'static str>,
        invalid: BTreeMap<(&'static str, &'static str), String>,
        scopes: usize,
        decisions: BTreeMap<(&'static str, u8, &'static std::panic::Location<'static>), u8>,
        image: BTreeMap<
            (&'static str, Option<u8>, &'static std::panic::Location<'static>),
            [std::collections::BTreeSet<&'static str>; 2],
        >,
    }

    fn checked_branch(
        check: &Check, rule: &'static str, predicate: &str,
    ) -> Result<Option<bool>, &'static str> {
        use Outcome::*;
        if matches!(check.outcome, NotApplicable(_) | Unresolved(_)) {
            return Ok(None);
        }
        let native = check.native.ok_or("missing decisive production marker")?;
        if native.id() != rule {
            return Err("marker is tied to a different rule");
        }
        if let Some(classes) = native.classes() {
            if !DrawBranch::Accepted(classes.gate).identifies(predicate) {
                return Err("partition uses the wrong production predicate");
            }
            let outcomes = match check.outcome {
                MaskEqual { mask, .. } => (true, mask != 0),
                Interval { pass_through } => (true, pass_through != u32::MAX),
                Finite { encodings, pass_bits } => {
                    let all = u64::MAX >> (64 - u32::from(encodings));
                    (pass_bits != 0, pass_bits != all)
                }
                DrawDomain(domain) => (!domain.fails_for_all(), !domain.passes_for_all()),
                ZeroDepends => (true, true),
                _ => return Err("partition cannot certify a concrete outcome"),
            };
            if outcomes != (classes.pass, classes.fail) {
                return Err("production branches do not cover the reported outcomes");
            }
            return Ok(None);
        }
        let branch = native.branch().ok_or("encoding visit lacks a deciding branch")?;
        if !branch.identifies(predicate) {
            return Err("marker is tied to the wrong production predicate");
        }
        let (pass, concrete) = match check.outcome {
            Exact(pass) | Selector { taken: pass, .. } => (pass, true),
            Assumed { pass, .. } | DrawTainted { pass, .. } => (pass, false),
            _ => return Err("symbolic outcome lacks a production partition"),
        };
        if pass != matches!(branch, DrawBranch::Accepted(_)) {
            return Err("claimed outcome differs from the production branch");
        }
        Ok(concrete.then_some(pass))
    }

    fn is_production_image_predicate(file: &str) -> bool {
        let path = file.replace('\\', "/");
        let Some((_, name)) = path.rsplit_once("/native_frame/images/") else { return false };
        matches!(name, "attachment.rs" | "colorproof.rs" | "create.rs" | "depthproof.rs" | "ledger.rs"
            | "planes.rs" | "refill.rs" | "target_spec.rs")
    }

    fn decision_file<'a>(owner: &'a str, id: &str) -> Option<&'a str> {
        let (file, _) = owner.split_once("::")?;
        match file {
            "draw.rs" | "draw/color_pass.rs" | "regvalid.rs" | "targets.rs" | "targets/reserved_bits.rs" => Some(file),
            "images/target_spec.rs" if id == INERT_DEPTH_SETUP.id => Some(file),
            _ => None,
        }
    }

    fn shared_parts(id: &str, part: &str) -> Vec<u8> {
        if let Ok(part) = part.parse() {
            return vec![part];
        }
        match (id, part) {
            ("draw.index.restart", _) => vec![2, 4],
            ("draw.resolve.pair_form", _) => (0..=7).collect(),
            ("draw.inert_depth_setup" | "draw.resolve.target_view" | "draw.writer.texture_memory" | "draw.writer.texture_taint", _) => vec![0, 1],
            ("draw.writer.buffer_read", _) => (0..=7).collect(),
            ("draw.writer.texture_view", _) => vec![0, 1, 2],
            ("draw.resolve.recording", _) => vec![0, 1, 2],
            ("draw.target.native_binding", _) => (0..=8).collect(),
            ("draw.color.slot_selected" | "draw.color_pass.attachment_use" | "draw.color_pass.hole_dedup"
                | "draw.color_pass.diagnostic_load", _) | (_, "slot") => (0..=7).collect(),
            ("draw.depth.attachment_form" | "draw.depth.attachment_selected", _) => vec![8],
            // LOAD parts encode the colour slot plus bit 3 for the preferred area.
            ("draw.color_pass.load_contents", _) => (0..=15).collect(),
            _ => vec![0],
        }
    }

    impl Witnesses {
        fn for_survey() -> Self {
            let mut book = Self::default();
            for line in CATALOGUE.lines().skip(1) {
                let mut columns = line.split('\t');
                let owner = columns.next().unwrap();
                let id = columns.next().unwrap();
                if survey_owner(owner) && columns.last() == Some("visit") {
                    let (_, predicate) = owner.split_once(" => ").expect("survey rule needs a production predicate");
                    if let Some(previous) = book.predicates.insert(id, predicate) {
                        assert_eq!(previous, predicate, "{id}");
                    }
                }
            }
            book
        }

        fn insert_image(&mut self, id: &'static str, part: u8, pass: bool,
            branch: crate::gpu::native_frame::images::predicate::ImageBranch,
        ) {
            if is_production_image_predicate(branch.site.file()) {
                for occurrence in [None, Some(part)] {
                    self.image.entry((id, occurrence, branch.site)).or_default()[usize::from(!pass)].insert(branch.arm);
                }
            }
        }

        fn observe(&mut self, scope: &Scope, native_inputs: bool) {
            self.scopes += 1;
            for (at, checks) in &scope.checks {
                for (ordinal, check) in checks.iter().enumerate() {
                    let id = check.rule.metadata_with_draw(&scope.draw_rules).0;
                    let witness = || format!("w{}:q{}:s{}:seq{}:p{:#x}:{}", self.scopes, at.queue, at.submit, at.seq, at.packet, ordinal);
                    if let Some(predicate) = self.predicates.get(id) {
                        match checked_branch(check, id, predicate) {
                            Ok(Some(pass)) => {
                                self.pairs.entry((id, check.part)).or_default()[usize::from(!pass)].get_or_insert_with(witness);
                            }
                            Ok(None) => {}
                            Err(problem) => {
                                self.invalid.entry((id, problem)).or_insert_with(witness);
                            }
                        }
                    } else if let Some(native) = check.native
                        && let Outcome::Exact(pass) | Outcome::Selector { taken: pass, .. } = check.outcome
                        && native.classes().is_none()
                    {
                        assert_eq!((id, pass), (native.id(), native.passed()));
                        if native_inputs && check.guard == Default::default()
                            && let Some(branch) = native.decision_branch()
                        {
                            assert_eq!(branch.edge, if pass { Edge::Pass } else { Edge::Fail });
                            *self.decisions.entry((id, check.part, branch.site)).or_default() |= if pass { 1 } else { 2 };
                        }
                        if let Some(branch) = native.image_branch() {
                            self.insert_image(id, check.part, pass, branch);
                        } else {
                            self.pairs.entry((id, check.part)).or_default()[usize::from(!pass)].get_or_insert_with(witness);
                        }
                    }
                }
            }
        }

        fn witnesses(&self, id: &str, part: &str) -> [Option<&str>; 2] {
            let numeric_part = part.parse::<u8>().ok();
            let mut found = [None, None];
            for ((name, part), pair) in &self.pairs {
                if *name != id || numeric_part.is_some_and(|want| want != *part) { continue; }
                for (slot, witness) in found.iter_mut().zip(pair) {
                    if slot.is_none() { *slot = witness.as_deref(); }
                }
            }
            found
        }

        fn missing(&self, catalogue: &str, include: impl Fn(&str) -> bool) -> Vec<String> {
            let mut errors = Vec::new();
            for (i, line) in catalogue.lines().enumerate().skip(1) {
                let row = i + 1;
                let cols: Vec<_> = line.split('\t').collect();
                let [owner, id, rationale, modes, authority, part, status] = cols.as_slice() else {
                    errors.push(format!("{row}: invalid catalogue row"));
                    continue;
                };
                if !include(owner) { continue; }
                match *status {
                    "census only" => continue,
                    "residual" if !id.is_empty() && !rationale.is_empty() && !authority.is_empty() => continue,
                    "visit" => {
                        if modes.is_empty() || modes.split('/').any(|mode| !matches!(mode, "E" | "P" | "T" | "V" | "G")) {
                            errors.push(format!("{row}: {id} [{part}] missing evaluation mode"));
                        }
                    }
                    _ => {
                        errors.push(format!("{row}: {id} [{part}] missing named disposition or residual reason"));
                        continue;
                    }
                }
                if let Some(file) = decision_file(owner, id) {
                    let missing: Vec<u8> = shared_parts(id, part).into_iter().filter(|part| {
                        !self.decisions.iter().any(|(&(found, observed, site), &edges)| {
                            let source = site.file().replace('\\', "/");
                            found == *id && *part == observed && edges == 3
                                && source.ends_with(&format!("/native_frame/{file}"))
                        })
                    }).collect();
                    if !missing.is_empty() {
                        errors.push(format!("{row}: {owner} {id} {missing:?} missing opposite branches of the same production predicate"));
                    }
                } else {
                    let numeric_part = part.parse::<u8>().ok();
                    let image = self.image.iter().filter(|((found, p, _), _)| *found == *id && *p == numeric_part)
                        .map(|(_, [pass, fail])| match (pass.is_empty(), fail.is_empty(), pass.is_disjoint(fail)) {
                            (false, false, true) => 3,
                            (false, _, _) => 1,
                            (_, false, _) => 2,
                            _ => 0,
                        }).max().unwrap_or(0);
                    let mut support = image;
                    if !images::witness_targets::owns(owner) {
                        let [pass, fail] = self.witnesses(id, part);
                        support |= u8::from(pass.is_some()) | (u8::from(fail.is_some()) << 1);
                    }
                    if support != 3 {
                        let needs = ["pass and fail", "fail", "pass"][support as usize];
                        errors.push(format!("{row}: {owner} {id} [{part}] missing native {needs} witness"));
                    }
                }
                if survey_owner(owner) {
                    for ((rule, issue), witness) in &self.invalid {
                        if *rule == *id {
                            errors.push(format!("{row}: {owner} {id} [{part}] {issue} at {witness}"));
                        }
                    }
                }
            }
            errors
        }
    }

    #[test]
    fn draw_catalogue_fixture_producers() {
        // This test needs the same shader-object device as the native recorder.
        // Other unit tests may already have initialized a plain Vulkan device.
        let path = concat!(module_path!(), "::draw_catalogue_fixture_producers");
        let (_, path) = path.split_once("::").unwrap();
        const CHILD: &str = "DS_DRAW_WITNESS_CHILD";
        if std::env::var(CHILD).as_deref() != Ok(path) {
            let child = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", path, "--nocapture", "--test-threads=1"])
                .env(CHILD, path).output().unwrap();
            let out = String::from_utf8_lossy(&child.stdout);
            assert!(child.status.success() && out.contains("running 1 test"),
                "{path} failed:\n{out}\n{}", String::from_utf8_lossy(&child.stderr));
            return;
        }

        use crate::gpu::native_frame::draw;
        // Target fixtures initialize Vulkan before the native recorder is
        // constructed. Request the shader-object device first in this child.
        crate::gpu::native_pass::direct::device::enable_tool();
        images::what_if_target_extent_witnesses(&mut |_| {});
        images::witness_targets::collect(&mut |_| {});
        draw::vgt::what_if_vgt_witnesses(&mut |_| {});
        draw::tests::what_if_indirect_witnesses(&mut |_| {});
        draw::tests::witness_survey::collect(&mut |_| {});
        let _ = crate::gpu::native_frame::regs::regvalid::seal_fixtures();
        let fixture_failures = draw::tests::witness_draw::collect(&mut |_| {});
        assert!(fixture_failures.is_empty(), "draw witness fixtures failed: {fixture_failures:?}");
    }

    #[test]
    fn draw_witness_audit_rejects_scripted_outcomes_and_observed_mode() {
        let mut scope = Scope::default();
        let at = At { queue: 0, submit: 0, seq: 0, packet: 0 };
        let rule = DrawRule::new("draw.indirect.record_vertex_word", "-", PACKET);
        let mut visit = Visit { at, scope: &mut scope };
        visit.check(rule, 0, Outcome::Exact(true), Some(0));
        visit.check(rule, 0, Outcome::Exact(false), Some(1));
        visit.check(rule, 0, Outcome::MaskEqual { mask: u32::MAX, expected: 0 }, None);
        visit.check(rule, 0, Outcome::Assumed { pass: true, proof: "partition_only" }, None);
        for taken in [true, false] {
            visit.check(rule, 0, Outcome::Selector { taken, route: "scripted" }, None);
        }
        let mut witnesses = Witnesses::default();
        witnesses.observe(&scope, true);
        let row = "header\nfixture\tdraw.indirect.record_vertex_word\tindexed\tobserved\tAMD PAL\t0\tvisit";
        let errors = witnesses.missing(row, |_| true);
        assert_eq!(errors.len(), 2);
        assert!(errors[0].contains("missing evaluation mode"));
        assert!(errors[1].contains("missing native pass and fail witness"));
    }

    #[test]
    fn survey_audit_rejects_absent_wrong_and_partition_only_markers() {
        use crate::gpu::native_frame::draw::DrawGate;
        let rule = DrawRule::new("draw.stage.empty_buffer", "buffer_empty", "Vulkan nullDescriptor");
        let expected = DrawGate::EmptyBuffer;
        let encoding_only = DrawGate::Production("test::encoding_only");
        let at = At { queue: 0, submit: 1, seq: 2, packet: 3 };
        let mut scope = Scope::default();
        let mut visit = Visit { at, scope: &mut scope };
        visit.check(rule, 0, Outcome::Exact(true), None);
        visit.production_partition(rule, 0, Outcome::ZeroDepends, None,
            [DrawBranch::Accepted(expected), DrawBranch::Refused(expected, "buffer_empty")]);
        let checks = &mut scope.checks.get_mut(&at).unwrap();
        let predicate = DrawBranch::Accepted(expected).predicate();
        assert_eq!(checked_branch(&checks[0], rule.id, predicate), Err("missing decisive production marker"));
        assert_eq!(checked_branch(&checks[1], rule.id, predicate), Ok(None));
        checks[0].native = Some(NativePredicate::from_branch(rule.id, DrawBranch::Accepted(encoding_only)));
        assert_eq!(checked_branch(&checks[0], rule.id, predicate), Err("marker is tied to the wrong production predicate"));
        checks[0].native = Some(NativePredicate::from_branch(rule.id, DrawBranch::Refused(expected, "buffer_empty")));
        assert_eq!(checked_branch(&checks[0], rule.id, predicate), Err("claimed outcome differs from the production branch"));
        checks[0].outcome = Outcome::Exact(false);
        assert_eq!(checked_branch(&checks[0], rule.id, predicate), Ok(Some(false)));
    }

    #[test]
    fn target_audit_pairs_opposite_arms_of_one_production_decision() {
        let mut regs = Regs::new();
        let mut witnesses = Witnesses::default();
        let at = At { queue: 0, submit: 0, seq: 0, packet: 0 };
        let catalogue = "header\nimages/target_spec.rs::what_if_target_spec\tdraw.target.bound\tCB/DB selector\tV\tAMD gfx103\tpart\tvisit";
        let probe = |witnesses: &mut Witnesses, regs: &Regs, slot| {
            let mut scope = Scope::default();
            images::what_if_target_spec(regs, slot, &mut Visit { at, scope: &mut scope });
            witnesses.observe(&scope, false);
        };
        probe(&mut witnesses, &Regs::unwritten(), Some(0));
        assert_eq!(witnesses.missing(catalogue, |_| true).len(), 1, "an encoding partition cannot act as a concrete visit");
        regs.set(Space::Ctx, (0x28c70 - 0x28000) / 4, 10 << 2);
        probe(&mut witnesses, &regs, Some(0));
        probe(&mut witnesses, &regs, None);
        assert_eq!(witnesses.missing(catalogue, |_| true).len(), 1, "a depth decision cannot supply a color decision's missing arm");
        regs.set(Space::Ctx, (0x28c70 - 0x28000) / 4, 0);
        probe(&mut witnesses, &regs, Some(0));
        assert!(witnesses.missing(catalogue, |_| true).is_empty());
    }

    #[test]
    fn draw_witness_audit_rejects_partition_reports_and_split_sites() {
        let mut scope = Scope::default();
        let at = At { queue: 0, submit: 0, seq: 0, packet: 0 };
        let rule = UNKNOWN_DESTINATION;
        let mut visit = Visit { at, scope: &mut scope };
        visit.check(rule, 0, Outcome::Finite { encodings: 2, pass_bits: 1 }, None);
        visit.branch(rule, 0, Edge::Pass, None, None, DecisionForm::Exact);
        visit.branch(rule, 0, Edge::Fail, None, None, DecisionForm::Exact);
        let mut witnesses = Witnesses::default();
        witnesses.observe(&scope, false);
        assert!(witnesses.decisions.is_empty());
        witnesses.observe(&scope, true);
        assert_eq!(witnesses.decisions.len(), 2);
        let row = "header\ndraw.rs::draw_with\tdraw.refused_writer_unbounded_destination\tdraw\tP\tledger\t0\tvisit";
        let errors = witnesses.missing(row, |_| true);
        assert_eq!(errors.len(), 1);
        assert!(errors[0].contains("missing opposite branches of the same production predicate"));
    }

    #[test]
    fn survey_audit_rejects_stamped_indirect_selection() {
        let rule = DrawRule::new("draw.indirect.versioned_records", "-", PACKET);
        let at = At { queue: 0, submit: 1, seq: 2, packet: 3 };
        let mut scope = Scope::default();
        let mut witnesses = Witnesses::for_survey();
        let predicate = witnesses.predicates[rule.id];
        let stamp = DrawGate::Production(predicate);
        let mut visit = Visit { at, scope: &mut scope };
        for taken in [true, false] {
            visit.check(rule, 0, Outcome::Selector { taken, route: "selected_indirect_records" }, None);
        }
        let checks = scope.checks.get_mut(&at).unwrap();
        checks[0].native = Some(NativePredicate::from_branch(rule.id, DrawBranch::Accepted(stamp)));
        checks[1].native = Some(NativePredicate::from_branch(rule.id, DrawBranch::Refused(stamp, "indirect_no_selected_record")));

        witnesses.observe(&scope, false);
        assert_eq!(witnesses.witnesses(rule.id, "0"), [None, None]);
        assert!(witnesses.invalid.contains_key(&(rule.id, "marker is tied to the wrong production predicate")));
    }

    #[test]
    fn draw_witness_audit_rejects_bind_and_writer_reports() {
        const TARGET_NATIVE_BIND: DrawRule = DrawRule::new("draw.target.native_binding", "-", "fixture");
        const REFUSED_WRITERS: DrawRule = DrawRule::new("draw.refused_writer_set", "-", "fixture");
        let mut scope = Scope::default();
        let at = At { queue: 0, submit: 0, seq: 0, packet: 0 };
        let mut visit = Visit { at, scope: &mut scope };
        for bind_result in [Ok(()), Err("fixture_bind_refusal")] {
            visit.result(TARGET_NATIVE_BIND, 0, &bind_result, None);
            visit.result(INERT_DEPTH_SETUP, 1, &bind_result, None);
            // The draw caller could even tag both discarded results at the
            // same site. Only the image-store admission site can count.
            let edge = if bind_result.is_ok() { Edge::Pass } else { Edge::Fail };
            visit.branch(INERT_DEPTH_SETUP, 1, edge, None, bind_result.err(), DecisionForm::Exact);
        }
        let mut ledger = Unrun::default();
        let mut book = UnrunBook::replay(&mut ledger);
        for unknown in [false, true] {
            let mark = WriterMark::before(&book).unwrap();
            if unknown { book.raise("fixture_unknown_writer"); }
            mark.visit(&mut visit, REFUSED_WRITERS, &book, 0, "fixture_refusal");
            // Even both outcomes from this report site are inadmissible.
            visit.writer_coverage(REFUSED_WRITERS, unknown.then_some("fixture_unknown_writer"));
        }
        let mut witnesses = Witnesses::default();
        witnesses.observe(&scope, true);
        let rows = "header\n\
            draw.rs::prepare_group\tdraw.target.native_binding\tdraw\tE\tVulkan\t0\tvisit\n\
            images/target_spec.rs::bind_depth_with\tdraw.inert_depth_setup\tdraw\tE\tVulkan\t1\tvisit\n\
            draw.rs::draw_with\tdraw.refused_writer_set\tdraw\tP\tledger\t0\tvisit\n\
            draw.rs::draw_with\tdraw.refused_writer_unbounded_destination\tdraw\tP\tledger\t0\tvisit";
        let missing = witnesses.missing(rows, |_| true);
        assert_eq!(missing.len(), 4);
        assert!(missing.iter().any(|gap| gap.contains("draw.inert_depth_setup [1]")));
    }

    #[test]
    fn target_type_partition_matches_real_views_including_the_interior_encoding() {
        let mut regs = Regs::unwritten();
        let at = At { queue: 0, submit: 0, seq: 1, packet: 0 };
        let rows = |regs: &Regs| {
            let mut scope = Scope::default();
            images::what_if_target_spec(regs, Some(0), &mut Visit { at, scope: &mut scope });
            scope
        };
        // fixm4tgt: an unmapped format (0x1a) is a proved native stop before the view, so the view rows after it are the research pass's
        // `earlier_target_predicate_refused`, never a partition.
        regs.set(Space::Ctx, (0x28c70 - 0x28000) / 4, 0x1a << 2);
        let stopped = rows(&regs);
        let record = stopped.checks[&at].iter().find(|c| matches!(c.rule, Rule::DrawCoverage(rule) if stopped.draw_rules.get(rule).id == "draw.color.resource_type")).unwrap();
        assert_eq!(record.outcome, Outcome::Unresolved("earlier_target_predicate_refused"));
        // A bound, mapped colour format (8_8_8_8 UNORM) while RESOURCE_TYPE itself has no write.
        regs.set(Space::Ctx, (0x28c70 - 0x28000) / 4, 10 << 2);
        let scope = rows(&regs);
        let checks = &scope.checks[&at];
        let record = checks.iter().find(|c| matches!(c.rule, Rule::DrawCoverage(rule) if scope.draw_rules.get(rule).id == "draw.color.resource_type")).unwrap();
        let Outcome::Finite { encodings: 4, pass_bits } = record.outcome else { panic!("{:?}", record.outcome) };
        for resource in 0..4 {
            assert_eq!(pass_bits & (1 << resource) != 0, images::color_target_view(0, 0, 0, resource << 24).is_ok());
        }
        // RESOURCE_TYPE 0, 1 and 2 pass (2 is a volume since covcb2t2r2a, 19ccee6f6); 3 names no image type.
        assert_eq!(pass_bits, 0b0111);
        for check in checks {
            if let Rule::DrawCoverage(rule) = check.rule {
                let rule = scope.draw_rules.get(rule);
                assert!(CATALOGUE.lines().any(|line| line.split('\t').nth(1) == Some(rule.id)), "{}", rule.id);
            }
        }
    }

    #[test]
    fn exact_domains_keep_the_real_boundaries_and_known_operands() {
        let stride = Domain::Stride { min: 20 };
        assert!(stride.report("stride").contains("fail=(word<20)||(word%4!=0)"));
        for word in [0, 1, 16, 19, 20, 21, 24, 0x5555_5555, 0xaaaa_aaaa, u32::MAX - 3, u32::MAX] {
            let is_error = word < 20 || word % 4 != 0;
            assert_eq!(crate::gpu::native_frame::draw::indirect_stride_ok(word, 20), !is_error);
        }
        let limit = Domain::IndexEnd { max: Some(0xffff_fff0), offset: Some(0xffff_ffef), count: None };
        assert_eq!(limit.category(false), Some(4));
        assert!(limit.report("end").contains("offset:4294967279,count:u32"));
        assert_eq!(Domain::IndexEnd { max: None, offset: Some(u32::MAX), count: Some(1) }.category(false), Some(1));
        assert_eq!(Domain::IndexEnd { max: Some(u32::MAX), offset: Some(0), count: None }.category(false), None);
        let slice = Domain::OrderedEndpoints { max: 8191 };
        assert!(slice.report("view").contains("fail=last<first"));
        for first in [0, 1, 4096, 8191] {
            for last in 0..=8191 {
                assert_eq!(images::color_target_view(first | (last << 13), 0, 0, 0).is_ok(), last >= first);
            }
        }
    }

    #[test]
    fn nested_applicability_keeps_every_prerequisite() {
        let at = At { queue: 0, submit: 2, seq: 3, packet: 4 };
        let mut scope = Scope::default();
        let mut visit = Visit { at, scope: &mut scope };
        visit.guarded("geometry", |visit| visit.guarded("nonzero_work", |visit| {
            let rule = DrawRule::new("draw.packet.zero_work", "-", PACKET);
            visit.check(rule, 0, Outcome::Exact(true), None);
        }));
        assert_eq!(scope.guards.terms(scope.checks[&at][0].guard).collect::<Vec<_>>(), ["geometry", "nonzero_work"]);
    }

    #[test]
    fn unselected_record_checks_are_visible_without_counting_as_command_refusals() {
        let mut scope = Scope::default();
        let at = At { queue: 0, submit: 0, seq: 1, packet: 0 };
        let rule = DrawRule::new("draw.indirect.record_index_end", "draw_indirect_index_range", PACKET);
        let mut visit = Visit { at, scope: &mut scope };
        visit.indirect_records(275, Some(276), RecordExecution::NotSelected, |visit| {
            visit.argument_check(rule, 1, rdna::kernels::draw_arg_index_end(1, 1, 1), false);
        });
        let mut report = String::new();
        let mut totals = super::super::Summary::default();
        scope.report(0, &mut report, &mut totals);
        let unselected = report.lines().find(|line| line.contains("record=275 execution=NOT-EXECUTED")).unwrap();
        assert!(!unselected.contains("native_predicate="));
        assert!(report.contains("outcome=FAIL reason=draw_indirect_index_range"));
        assert!(!totals.reasons.contains_key("draw_indirect_index_range"));
    }

    #[test]
    fn refused_writer_occurrence_keeps_new_ranges_and_unknown_extent() {
        let at = At { queue: 2, submit: 4, seq: 12, packet: 0 };
        let rule = DrawRule::new("draw.refused_writer_set", "-", "command-ordered native Unrun range and image ledger");
        let mut book = Unrun::default();
        book.cmd = 11;
        book.note(GuestRange { base: 0x1000, len: 8 });
        for epoch in [7, 8] {
            let mut book = UnrunBook::replay(&mut book);
            let mark = WriterMark::before(&book).unwrap();
            let mut scope = Scope::default();
            let mut visit = Visit { at, scope: &mut scope };
            book.note_image(GuestRange { base: 0x1004, len: 8 });
            if epoch == 8 { book.raise("destination_not_known"); }
            mark.visit(&mut visit, rule, &book, epoch, "fixture_refusal");
            let checks = &scope.checks[&at];
            let check = &checks[0];
            assert_eq!(checks.len(), if epoch == 7 { 1 } else { 2 });
            assert_eq!(check.value, Some(1));
            assert_eq!(check.blockers, [Blocker {
                source: "refused_image_writer", writer: Some(11), base: 0x1004, len: 8, epoch,
            }]);
            assert_eq!(check.outcome, Outcome::Exact(epoch == 7));
            assert!(check.native.is_none());
            if epoch == 8 {
                let bound = &checks[1];
                assert_eq!(bound.outcome, Outcome::Unresolved("unknown_destination_reads_evaluated_at_consumers"));
                assert!(bound.native.is_none());
                assert_eq!((bound.blockers[0].base, bound.blockers[0].len, bound.blockers[0].writer),
                    (crate::mem::GUEST_BASE, crate::mem::GUEST_END - crate::mem::GUEST_BASE, Some(11)));
            }
        }
    }

    #[test]
    fn indirect_array_domain_keeps_zero_and_known_wide_operands() {
        let check = |first, count, limit, expected| {
            let domain = Domain::IndirectIndexEnd { first, count, limit };
            assert_eq!(domain.category(false), expected);
        };
        check(None, Some(0), 0, None);
        check(None, Some(1), 0, Some(1));
        check(Some(0x2bd9_078e), Some(1), 0x2bd9_078e, Some(1));
        check(Some(0x2bd9_078e), None, 0x2bd9_078e, Some(4));
        check(Some(u32::MAX), Some(1), u32::MAX, Some(1));
        check(Some(u32::MAX - 1), Some(1), u32::MAX, None);
        check(None, None, u32::MAX, Some(4));
    }
}
