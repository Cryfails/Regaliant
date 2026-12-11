//! Draw-family rules from allwhy6-plan.md, Implicit skips and coverage closure.
//! These visits carry scoped evidence and never grant a native proof.

use super::{At, Blocker, Check, GuestRange, Outcome, Rule, Scope, Unrun};
use crate::gpu::native_frame::issue::seam::{BookRef, UnrunBook};
use rdna::kernels::{DrawArgField, DrawArgWitness};
use crate::gpu::native_frame::draw::vgt::VgtFieldCheck;
use std::collections::HashMap;

pub(crate) const REGISTERS: &str = "AMD Mesa gfx103.json; AGC register writers and CLEAR_STATE";
pub(crate) const INERT_DEPTH_SETUP: DrawRule = DrawRule::new(
    "draw.inert_depth_setup", "-", "Vulkan VkImageViewCreateInfo; native image-store admission",
);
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
    ResolveImages,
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
    TextureMemory,
    TableEntryMemory,
}

impl WriterRead {
    pub(crate) const fn rule(self) -> (DrawRule, u8) {
        let (id, part) = match self {
            Self::DirectIndex => ("draw.writer.buffer_read", 0),
            Self::InstanceIds => ("draw.writer.buffer_read", 1),
            Self::StageInput => ("draw.writer.buffer_read", 2),
            Self::ShaderBuffer => ("draw.writer.buffer_read", 3),
            Self::IndirectArgs => ("draw.writer.buffer_read", 4),
            Self::IndirectCount => ("draw.writer.buffer_read", 5),
            Self::IndirectIndex => ("draw.writer.buffer_read", 6),
            Self::TextureMemory => ("draw.writer.texture_memory", 0),
            Self::TableEntryMemory => ("draw.writer.texture_memory", 1),
        };
        (DrawRule::new(id, "-", "Unrun::covers / covers_memory; FileHost::valid and guest bounds"), part)
    }
}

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
            Self::ResolveImages => ("DEPENDS", "domain=native_image_identity pass=distinct fail=same_image".to_owned()),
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

    fn fails_for_all(self) -> bool {
        matches!(self, Self::IndexEnd { max: Some(max), offset, count }
            if u64::from(offset.unwrap_or(0)) + u64::from(count.unwrap_or(0)) > u64::from(max))
            || matches!(self, Self::IndexEnd { max: None, offset: Some(offset), count: Some(count) }
                if u64::from(offset) + u64::from(count) > u64::from(u32::MAX))
            || matches!(self, Self::IndirectIndexEnd { limit, first, count: Some(count) }
                if count != 0 && u64::from(first.unwrap_or(0)) + u64::from(count) > u64::from(limit))
            || matches!(self, Self::PlaneBase { lo: Some(lo), low_mask, .. } if lo & low_mask != 0)
            || matches!(self, Self::PlaneBase { lo: Some(0), hi: Some(0), .. })
            || matches!(self, Self::TableIndex { entries: 0 } | Self::IndirectSelection { max: Some(0) } | Self::EnumSubset { pass: 0, .. })
            || matches!(self, Self::WriterRead { pass: 0, .. })
    }

    fn passes_for_all(self) -> bool {
        matches!(self, Self::IndexEnd { max, offset, count }
            if u64::from(offset.unwrap_or(u32::MAX)) + u64::from(count.unwrap_or(u32::MAX)) <= u64::from(max.unwrap_or(0)))
            || matches!(self, Self::IndirectIndexEnd { limit, first, count }
                if count == Some(0) || u64::from(first.unwrap_or(u32::MAX)) + u64::from(count.unwrap_or(u32::MAX)) <= u64::from(limit))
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
    use super::{Branch, DrawArgField, DrawArgWitness, DrawRule, Edge, Rule, VgtFieldCheck};
    use crate::gpu::offer::ImageExtentCheck;

    #[derive(Clone, Copy, Debug)]
    pub(in super::super) struct NativePredicate {
        rule: &'static str,
        passed: bool,
        branch: Option<Branch>,
    }

    impl NativePredicate {
        pub(super) fn deciding(rule: &'static str, branch: Branch) -> Self {
            Self { rule, passed: branch.edge == Edge::Pass, branch: Some(branch) }
        }

        pub(super) fn branch(self) -> Option<Branch> { self.branch }

        pub(in super::super) fn write_branch(self, out: &mut String) {
            use std::fmt::Write as _;
            if let Some(branch) = self.branch {
                let file = branch.site.file().rsplit_once("native_frame").map_or(branch.site.file(), |(_, file)| {
                    file.trim_start_matches(['/', '\\'])
                });
                let edge = if branch.edge == Edge::Pass { "pass" } else { "fail" };
                let _ = write!(out, " predicate_site={file}:{}:{} predicate_branch={edge}", branch.site.line(), branch.site.column());
            }
        }

        pub(super) fn argument(check: DrawArgWitness) -> Self {
            let rule = match check.field() {
                DrawArgField::Vertex => "draw.indirect.record_vertex_word",
                DrawArgField::Instance => "draw.indirect.record_instance_word",
                DrawArgField::IndexEnd => "draw.indirect.record_index_end",
            };
            Self { rule, passed: check.passed(), branch: None }
        }

        pub(super) fn vgt(check: VgtFieldCheck) -> Self {
            let rule = match check.rule() {
                Rule::DrawVgtState => "draw.vgt.field",
                Rule::DrawInitiator => "draw.initiator.field",
                _ => unreachable!("not a VGT field rule"),
            };
            Self { rule, passed: check.passed(), branch: None }
        }

        pub(super) fn target_extent(check: ImageExtentCheck) -> Self {
            Self { rule: "draw.target.creation_extent_offer", passed: check.passed(), branch: None }
        }

        pub(super) fn id(self) -> &'static str { self.rule }
        pub(super) fn passed(self) -> bool { self.passed }

        pub(super) fn agrees(self, rule: DrawRule) -> bool {
            self.rule == rule.id
        }
    }
}

pub(super) use native::NativePredicate;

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
}

#[cfg(test)]
pub(crate) fn test_records(scope: &Scope, at: At, id: &str) -> Vec<(u32, Option<u32>, Outcome, Option<u64>)> {
    scope.checks.get(&at).into_iter().flatten().filter_map(|check| {
        let Rule::DrawCoverage(rule) = check.rule else { return None };
        let records = check.records?;
        (scope.draw_rules.get(rule).id == id).then_some((records.first, records.end, check.outcome, check.value))
    }).collect()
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
pub(crate) fn test_checks(scope: &Scope, at: At, id: &str) -> Vec<(u8, Outcome, Option<u64>)> {
    scope.checks.get(&at).into_iter().flatten().filter_map(|check| {
        (check.rule.metadata(&scope.draw_rules).0 == id).then_some((check.part, check.outcome, check.value))
    }).collect()
}

#[cfg(test)]
pub(crate) fn test_native_outcomes(scope: &Scope, at: At, id: &str) -> Vec<(u8, bool)> {
    scope.checks.get(&at).into_iter().flatten().filter_map(|check| {
        let native = check.native.filter(|native| native.id() == id && native.branch().is_some())?;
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
    /// Record the selected edge at the call site of the shared predicate.
    #[track_caller]
    pub(crate) fn branch(&mut self, rule: DrawRule, part: u8, edge: Edge, value: Option<u64>, reason: Option<&'static str>, form: DecisionForm) {
        let id = self.scope.draw_rules.intern(rule);
        self.branch_for(Rule::DrawCoverage(id), part, edge, value, reason, form);
    }

    #[track_caller]
    pub(crate) fn branch_for(&mut self, rule: Rule, part: u8, edge: Edge, value: Option<u64>, reason: Option<&'static str>, form: DecisionForm) {
        let id = rule.metadata(&self.scope.draw_rules).0;
        let branch = Branch { site: std::panic::Location::caller(), edge };
        self.record_decision(rule, part, value, reason, form, NativePredicate::deciding(id, branch));
    }

    #[track_caller]
    pub(crate) fn writer_coverage(&mut self, rule: DrawRule, edge: Edge, cause: Option<&'static str>) {
        self.branch(rule, 0, edge, None, cause, DecisionForm::Exact);
        self.branch(UNKNOWN_DESTINATION, 0, edge, None, cause, DecisionForm::Exact);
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

    pub(crate) fn vgt_field(&mut self, check: VgtFieldCheck, operand: u64) {
        let native = NativePredicate::vgt(check);
        self.record_marked(check.rule(), check.part(), Some(operand), check.reason(), native, None);
    }

    pub(crate) fn target_extent(&mut self, rule: DrawRule, part: u8, value: Option<u64>, check: crate::gpu::offer::ImageExtentCheck) {
        self.marked(rule, part, value, rule.reason, NativePredicate::target_extent(check), None);
    }

    pub(crate) fn argument_check(&mut self, rule: DrawRule, value: u64, check: DrawArgWitness, tainted: bool) {
        let native = NativePredicate::argument(check);
        let stand_in = tainted.then_some("saved_argument_word_before_refused_writer");
        self.marked(rule, 0, Some(value), rule.reason, native, stand_in);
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
            rule, part, records: None, native: Some(native), outcome, value, reason,
            guard: Default::default(), blockers: Vec::new(),
        });
    }

    pub(crate) fn guarded(&mut self, guard: &'static str, visit: impl FnOnce(&mut Visit<'_>)) {
        self.scope.guarded(self.at, guard, |scope| visit(&mut Visit { at: self.at, scope }));
    }

    pub(crate) fn with_tainted_inputs(&mut self, evidence: &'static str, evaluate: impl FnOnce(&mut Visit<'_>)) {
        let start = self.scope.checks.get(&self.at).map_or(0, Vec::len);
        evaluate(self);
        if let Some(checks) = self.scope.checks.get_mut(&self.at) {
            for check in &mut checks[start..] {
                if let Outcome::Exact(pass) = check.outcome {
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
                if let Outcome::Exact(pass) = check.outcome {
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
        let rule = Rule::DrawCoverage(self.scope.draw_rules.intern(rule));
        let checks = self.scope.checks.entry(self.at).or_default();
        checks.push(Check {
            rule, part, records: None, native: None, outcome: Outcome::Exact(!covered), value: Some(range.base), reason: Some(reason), guard: Default::default(), blockers,
        });
    }

    pub(crate) fn missing_writer<const TEXTURE_MEMORY: bool>(&mut self, reader: WriterRead, read: GuestRange, book: &Unrun) {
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
                Some((self, DecisionForm::Tainted(MISSING_WRITER_PARTITION), Some(label))),
            ) {
                pass |= bit;
            }
        }
        let (rule, part) = reader.rule();
        self.named(rule, part, Outcome::DrawDomain(Domain::WriterRead { feasible, pass }), Some(read.base),
            if known { "known_run_all_writer_blocks_every_destination" } else { "guest_destination_overlap_by_writer_kind" });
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
        if let Some(coverage) = checks.iter_mut().rev().find(|check| check.rule == rule && check.native.is_some()) {
            coverage.value = Some(count);
            coverage.blockers = blockers;
        } else {
            checks.push(Check {
                rule, part: 0, records: None, native: None, outcome: Outcome::Exact(!unbounded), value: Some(count),
                reason: Some(cause), guard: Default::default(), blockers,
            });
        }
        if unbounded {
            let rule = Rule::DrawCoverage(visit.scope.draw_rules.intern(UNKNOWN_DESTINATION));
            visit.scope.checks.entry(visit.at).or_default().push(Check {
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

    #[derive(Default)]
    struct Witnesses {
        legacy: std::collections::BTreeMap<(&'static str, u8), u8>,
        decisions: std::collections::BTreeMap<(&'static str, u8, &'static std::panic::Location<'static>), u8>,
        writer_partitions: std::collections::BTreeSet<(&'static str, u8, &'static std::panic::Location<'static>)>,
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
            ("draw.resolve.target_view" | "draw.writer.texture_memory" | "draw.writer.texture_taint", _) => vec![0, 1],
            ("draw.writer.buffer_read", _) => (0..=6).collect(),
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
        fn observe(&mut self, scope: &Scope, native_inputs: bool) {
            for check in scope.checks.values().flatten() {
                let Some(native) = check.native else { continue };
                let (id, _, _) = check.rule.metadata(&scope.draw_rules);
                let pass = match check.outcome {
                    Outcome::Exact(pass) | Outcome::Selector { taken: pass, .. } => pass,
                    _ => continue, // only concrete inputs establish both sides of a rule
                };
                assert_eq!((id, pass), (native.id(), native.passed()));
                let bit = if pass { 1 } else { 2 };
                *self.legacy.entry((id, check.part)).or_default() |= bit;
                if native_inputs && check.guard == Default::default() && let Some(branch) = native.branch() {
                    assert_eq!(branch.edge, if pass { Edge::Pass } else { Edge::Fail });
                    *self.decisions.entry((id, check.part, branch.site)).or_default() |= bit;
                }
            }
            if native_inputs {
                for checks in scope.checks.values() {
                    for (end, report) in checks.iter().enumerate() {
                        let Outcome::DrawDomain(Domain::WriterRead { feasible, pass }) = report.outcome else { continue };
                        let count = feasible.count_ones() as usize;
                        let Some(start) = end.checked_sub(count) else { continue };
                        let Some(actual) = start.checked_sub(1).and_then(|i| checks.get(i)) else { continue };
                        let report_key = (report.rule, report.part, report.value);
                        let Some(branch) = actual.native.and_then(NativePredicate::branch) else { continue };
                        if feasible == 0 || feasible & !0b1111 != 0 || pass & !feasible != 0
                            || (actual.rule, actual.part, actual.value) != report_key
                            || branch.edge != Edge::Fail || actual.outcome != Outcome::Exact(false)
                            || actual.guard != Default::default() || report.guard != Default::default()
                        {
                            continue;
                        }
                        let (id, _, _) = report.rule.metadata(&scope.draw_rules);
                        let complete = WRITER_CLASSES.into_iter().enumerate()
                            .filter(|(class, _)| feasible & (1 << class) != 0)
                            .zip(&checks[start..end])
                            .all(|((class, label), leaf)| {
                                let passed = pass & (1 << class) != 0;
                                (leaf.rule, leaf.part, leaf.value) == report_key
                                    && leaf.guard == Default::default()
                                    && leaf.reason == Some(label)
                                    && leaf.outcome == Outcome::DrawTainted { pass: passed, evidence: MISSING_WRITER_PARTITION }
                                    && leaf.native.is_some_and(|native| native.id() == id && native.branch().is_some_and(|edge| {
                                        edge.site == branch.site && (edge.edge == Edge::Pass) == passed
                                    }))
                            });
                        if complete {
                            self.writer_partitions.insert((id, report.part, branch.site));
                        }
                    }
                }
            }
        }

        fn missing(&self, catalogue: &str) -> Vec<String> {
            let mut errors = Vec::new();
            for (i, line) in catalogue.lines().enumerate().skip(1) {
                let row = i + 1;
                let cols: Vec<_> = line.split('\t').collect();
                let [owner, id, rationale, modes, authority, part, status] = cols.as_slice() else {
                    errors.push(format!("{row}: invalid catalogue row"));
                    continue;
                };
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
                                && (!matches!(*id, "draw.writer.buffer_read" | "draw.writer.texture_memory")
                                    || self.writer_partitions.contains(&(found, observed, site)))
                        })
                    }).collect();
                    if !missing.is_empty() {
                        errors.push(format!("{row}: {owner} {id} {missing:?} missing opposite branches of the same production predicate"));
                    }
                } else {
                    let numeric_part = part.parse::<u8>().ok();
                    let pass = self.legacy.iter().filter(|((found, p), _)| *found == *id && numeric_part.is_none_or(|want| want == *p))
                        .fold(0, |bits, (_, supported)| bits | supported);
                    if pass != 3 {
                        let needs = ["pass and fail", "fail", "pass"][pass as usize];
                        errors.push(format!("{row}: {owner} {id} [{part}] missing native {needs} witness"));
                    }
                }
            }
            errors
        }
    }

    #[test]
    fn draw_catalogue_requires_native_pass_and_fail_witnesses() {
        // This test needs the same shader-object device as the native recorder.
        // Other unit tests may already have initialized a plain Vulkan device.
        let path = concat!(module_path!(), "::draw_catalogue_requires_native_pass_and_fail_witnesses");
        let (_, path) = path.split_once("::").unwrap();
        const CHILD: &str = "DS_DRAW_WITNESS_CHILD";
        if std::env::var(CHILD).as_deref() != Ok(path) {
            use std::io::Write as _;
            let child = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", path, "--nocapture", "--test-threads=1"])
                .env(CHILD, path).output().unwrap();
            let out = String::from_utf8_lossy(&child.stdout);
            for line in out.lines().filter(|line| line.contains("catalogue witness gaps")) {
                writeln!(std::io::stdout().lock(), "{line}").unwrap();
            }
            assert!(child.status.success() && out.contains("running 1 test"),
                "{path} failed:\n{out}\n{}", String::from_utf8_lossy(&child.stderr));
            return;
        }

        use crate::gpu::native_frame::{draw, regs::regvalid};
        let mut witnesses = Witnesses::default();
        // Older shares also run draw commands through fake stores and recorders.
        // Their observations cannot establish a recorder or store decision in this share.
        let mut legacy = |scope: &Scope| witnesses.observe(scope, false);
        draw::vgt::what_if_vgt_witnesses(&mut legacy);
        draw::tests::what_if_indirect_witnesses(&mut legacy);
        images::what_if_target_extent_witnesses(&mut legacy);
        let mut native = |scope: &Scope| witnesses.observe(scope, true);
        regvalid::what_if_register_witnesses(&mut native);
        let fixture_failures = draw::tests::witness_draw::collect(&mut native);
        let missing = witnesses.missing(CATALOGUE);
        let mut shares: std::collections::BTreeMap<_, Vec<_>> = Default::default();
        for gap in missing {
            let owner = gap.split_once(": ").and_then(|(_, text)| text.split_once("::")).map(|(owner, _)| owner);
            let share = match owner {
                Some("images/target_spec.rs") if gap.contains(INERT_DEPTH_SETUP.id) => "wifdraw4c",
                Some("draw/survey.rs" | "draw/vgt.rs") => "wifdraw4a",
                Some("images/target_spec.rs" | "images/attachment.rs" | "images/colorproof.rs"
                    | "images/depthproof.rs" | "images/refill.rs" | "images/planes.rs") => "wifdraw4b",
                Some("draw.rs" | "draw/color_pass.rs" | "regvalid.rs" | "targets.rs" | "targets/reserved_bits.rs") => "wifdraw4c",
                _ => "unassigned",
            };
            shares.entry(share).or_default().push(gap);
        }
        for share in ["wifdraw4a", "wifdraw4b", "wifdraw4c", "unassigned"] {
            let gaps = shares.get(share).map_or(&[][..], Vec::as_slice);
            println!("{share}: {} catalogue witness gaps", gaps.len());
            for gap in gaps {
                println!("{gap}");
            }
        }
        // Each piece closes its registered share. Add the other shares to this
        // assertion when their witness producers are registered by the join.
        for share in ["wifdraw4c", "unassigned"] {
            assert!(!shares.contains_key(share), "{share} has missing native draw witnesses");
        }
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
        visit.check(rule, 0, Outcome::Selector { taken: true, route: "fixture" }, None);
        visit.check(rule, 0, Outcome::Selector { taken: false, route: "fixture" }, None);
        let mut witnesses = Witnesses::default();
        witnesses.observe(&scope, true);
        let row = "header\nfixture\tdraw.indirect.record_vertex_word\tindexed\tobserved\tAMD PAL\t0\tvisit";
        let errors = witnesses.missing(row);
        assert_eq!(errors.len(), 2);
        assert!(errors[0].contains("missing evaluation mode"));
        assert!(errors[1].contains("missing native pass and fail witness"));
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
        let errors = witnesses.missing(row);
        assert_eq!(errors.len(), 1);
        assert!(errors[0].contains("missing opposite branches of the same production predicate"));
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
            // Even a pair of counters tagged at one report site is inadmissible.
            let edge = if unknown { Edge::Fail } else { Edge::Pass };
            visit.writer_coverage(REFUSED_WRITERS, edge, None);
        }
        let mut witnesses = Witnesses::default();
        witnesses.observe(&scope, true);
        let rows = "header\n\
            draw.rs::prepare_group\tdraw.target.native_binding\tdraw\tE\tVulkan\t0\tvisit\n\
            images/target_spec.rs::bind_depth_with\tdraw.inert_depth_setup\tdraw\tE\tVulkan\t1\tvisit\n\
            draw.rs::draw_with\tdraw.refused_writer_set\tdraw\tP\tledger\t0\tvisit\n\
            draw.rs::draw_with\tdraw.refused_writer_unbounded_destination\tdraw\tP\tledger\t0\tvisit";
        let missing = witnesses.missing(rows);
        assert_eq!(missing.len(), 4);
        assert!(missing.iter().any(|gap| gap.contains("draw.inert_depth_setup [1]")));
    }

    #[test]
    fn draw_missing_writer_partition_uses_each_range_predicate() {
        use crate::gpu::native_frame::draw::{WriterRangeBook, writer_range_decision};
        use crate::mem::{GUEST_BASE, GUEST_END};
        let read = GuestRange { base: GUEST_BASE + 8, len: 8 };
        let whole = GuestRange { base: GUEST_BASE, len: GUEST_END - GUEST_BASE };
        let empty = GuestRange { len: 0, ..read };
        let outside = GuestRange { base: GUEST_END, len: 1 };
        let mut book = Unrun { run_all: true, ..Unrun::default() };
        book.raise("unknown_destination");

        fn check<const TEXTURE: bool>(book: &Unrun, read: GuestRange, feasible: u8, pass: u8) {
            let reader = if TEXTURE { WriterRead::TextureMemory } else { WriterRead::ShaderBuffer };
            let mut scope = Scope::default();
            let at = At { queue: 0, submit: 0, seq: 0, packet: 0 };
            let mut visit = Visit { at, scope: &mut scope };
            assert!(writer_range_decision::<true, TEXTURE>(WriterRangeBook::Ordered(BookRef::Plain(book)), reader, read,
                Some((&mut visit, DecisionForm::Exact, None))));
            visit.missing_writer::<TEXTURE>(reader, read, book);
            let checks = &scope.checks[&at];
            let report = checks.last().unwrap();
            assert_eq!(report.outcome, Outcome::DrawDomain(Domain::WriterRead { feasible, pass }));
            assert!(report.native.is_none());
            let decision = checks[0].native.unwrap().branch().unwrap().site;
            let leaves = &checks[1..checks.len() - 1];
            let outcomes: Vec<_> = WRITER_CLASSES.into_iter().enumerate()
                .filter(|(i, _)| feasible & (1 << i) != 0).map(|(i, label)| (label, pass & (1 << i) != 0)).collect();
            assert_eq!(leaves.len(), outcomes.len());
            for (leaf, (label, pass)) in leaves.iter().zip(outcomes) {
                let branch = leaf.native.unwrap().branch().unwrap();
                assert_eq!(branch.site, decision);
                assert_eq!(branch.edge, if pass { Edge::Pass } else { Edge::Fail });
                assert_eq!(leaf.outcome, Outcome::DrawTainted { pass, evidence: MISSING_WRITER_PARTITION });
                assert_eq!(leaf.reason, Some(label));
            }
            let mut witnesses = Witnesses::default();
            witnesses.observe(&scope, true);
            assert_eq!(witnesses.writer_partitions.len(), 1);
            assert_eq!(witnesses.decisions.values().copied().collect::<Vec<_>>(), [2], "a hypothetical pass cannot count as a real pass");
            scope.checks.get_mut(&at).unwrap().remove(1);
            let mut incomplete = Witnesses::default();
            incomplete.observe(&scope, true);
            assert!(incomplete.writer_partitions.is_empty());
        }

        check::<false>(&book, read, 0b1111, 0b1010);
        check::<true>(&book, read, 0b1111, 0b1110);
        check::<false>(&book, whole, 0b0101, 0);
        check::<true>(&book, whole, 0b0101, 0b0100);
        for read in [empty, outside] {
            check::<false>(&book, read, 0b1010, 0b1010);
            check::<true>(&book, read, 0b1010, 0b1010);
        }

        let mut image = book.clone();
        image.note_image(read);
        check::<false>(&image, read, 0b1111, 0);
        check::<true>(&image, read, 0b1111, 0b1110);

        let mut memory = book.clone();
        memory.note(read);
        check::<false>(&memory, read, 0b1111, 0);
        check::<true>(&memory, read, 0b1111, 0);
        book.device_ranged("real_device_writer");
        check::<false>(&book, read, 0b1111, 0b1010);
        check::<true>(&book, read, 0b1111, 0);
    }

    #[test]
    fn target_type_partition_matches_real_views_including_the_interior_encoding() {
        let mut regs = Regs::unwritten();
        // A bound colour format while RESOURCE_TYPE itself has no write.
        regs.set(Space::Ctx, (0x28c70 - 0x28000) / 4, 0x1a << 2);
        let at = At { queue: 0, submit: 0, seq: 1, packet: 0 };
        let mut scope = Scope::default();
        images::what_if_target_spec(&regs, Some(0), &mut Visit { at, scope: &mut scope });
        let checks = &scope.checks[&at];
        let record = checks.iter().find(|c| matches!(c.rule, Rule::DrawCoverage(rule) if scope.draw_rules.get(rule).id == "draw.color.resource_type")).unwrap();
        let Outcome::Finite { encodings: 4, pass_bits } = record.outcome else { panic!("{:?}", record.outcome) };
        for resource in 0..4 {
            assert_eq!(pass_bits & (1 << resource) != 0, images::color_target_view(0, 0, resource << 24).is_ok());
        }
        assert_eq!(pass_bits, 0b1011);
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
                assert_eq!(images::color_target_view(first | (last << 13), 0, 0).is_ok(), last >= first);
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
        assert!(report.contains("record=275 execution=NOT-EXECUTED native_predicate=yes"));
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
