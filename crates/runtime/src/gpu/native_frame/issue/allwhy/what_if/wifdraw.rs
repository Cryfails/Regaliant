//! Draw-family rules from allwhy6-plan.md, Implicit skips and coverage closure.
//! These visits carry scoped evidence and never grant a native proof.

use super::{At, Blocker, Check, GuestRange, Outcome, Rule, Scope, Unrun};
use crate::gpu::native_frame::{issue::seam::{BookRef, UnrunBook}, regs::regvalid::RegisterDelivery};
use rdna::kernels::{DrawArgField, DrawArgWitness};
use crate::gpu::native_frame::draw::vgt::VgtFieldCheck;
use std::collections::HashMap;

pub(crate) const REGISTERS: &str = "AMD Mesa gfx103.json; AGC register writers and CLEAR_STATE";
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
    /// An unknown nonempty write may be anywhere the guest memory map permits.
    WriterOverlap { read: Option<(u64, u64)> },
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
            Self::ResolveImages => ("DEPENDS", "domain=native_image_identity pass=distinct fail=same_image".to_owned()),
            Self::WriterOverlap { read } => {
                let (lo, hi) = (crate::mem::GUEST_BASE, crate::mem::GUEST_END);
                let outcome = if self.passes_for_all() { "PASSES-FOR-ALL" } else if self.fails_for_all() { "FAILS-FOR-ALL" } else { "DEPENDS" };
                match read {
                    Some((start, end)) => (outcome, format!("domain={lo:#x}<=first<last<={hi:#x} read={start:#x}..{end:#x} pass=(last<={start:#x})||(first>={end:#x}) fail=(last>{start:#x})&&(first<{end:#x})")),
                    None => (outcome, format!("domain={lo:#x}<=first<last<={hi:#x} pass=destination_disjoint_from_dependent_read fail=destination_overlaps_dependent_read")),
                }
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
            || matches!(self, Self::WriterOverlap { read: Some((start, end)) } if start <= crate::mem::GUEST_BASE && end >= crate::mem::GUEST_END)
    }

    fn passes_for_all(self) -> bool {
        matches!(self, Self::IndexEnd { max, offset, count }
            if u64::from(offset.unwrap_or(u32::MAX)) + u64::from(count.unwrap_or(u32::MAX)) <= u64::from(max.unwrap_or(0)))
            || matches!(self, Self::IndirectIndexEnd { limit, first, count }
                if count == Some(0) || u64::from(first.unwrap_or(u32::MAX)) + u64::from(count.unwrap_or(u32::MAX)) <= u64::from(limit))
            || matches!(self, Self::PlaneBase { lo, hi, low_mask }
                if lo.map_or(low_mask == 0, |lo| lo & low_mask == 0) && (lo.unwrap_or(0) != 0 || hi.unwrap_or(0) != 0))
            || matches!(self, Self::EnumSubset { feasible, pass } if feasible == pass)
            || matches!(self, Self::WriterOverlap { read: Some((start, end)) }
                if start >= end || end <= crate::mem::GUEST_BASE || start >= crate::mem::GUEST_END)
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
}

impl RecordSet {
    pub(super) fn write_to(self, out: &mut String) {
        use std::fmt::Write;
        match self.end {
            Some(end) if end - self.first == 1 => { let _ = write!(out, " record={}", self.first); }
            Some(end) => { let _ = write!(out, " records={}..{end}", self.first); }
            None => { let _ = write!(out, " records={}..declared_count", self.first); }
        }
    }
}

/// Only a typed result from a production predicate can carry this marker.
mod native {
    use super::{DrawArgField, DrawArgWitness, DrawRule, RegisterDelivery, Rule, VgtFieldCheck};
    use crate::gpu::native_frame::images::predicate::{ImageBranch, ImagePredicate};

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    pub(in super::super) struct NativePredicate {
        rule: &'static str,
        passed: bool,
        branch: Option<ImageBranch>,
    }

    impl NativePredicate {
        pub(super) fn register(check: RegisterDelivery) -> Self {
            Self { rule: check.id(), passed: check.passed(), branch: None }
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

        pub(super) fn image(check: ImagePredicate) -> Self {
            Self { rule: check.id(), passed: check.passed(), branch: Some(check.branch()) }
        }

        #[cfg(test)]
        pub(super) fn branch(self) -> Option<ImageBranch> { self.branch }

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
    #[cfg(test)]
    native: NativePredicate,
}

impl CarryCheck {
    pub(crate) fn from_image_predicate(key: (u64, u32, u32), incarnation: usize, verdict: Result<(), &'static str>,
        predicate: crate::gpu::native_frame::images::predicate::ImagePredicate) -> Self {
        debug_assert_eq!((predicate.id(), predicate.passed()), (CARRY.id, verdict.is_ok()));
        Self { key, incarnation, verdict, #[cfg(test)] native: NativePredicate::image(predicate) }
    }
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
pub(crate) fn test_checks(scope: &Scope, at: At, id: &str) -> Vec<(u8, Outcome, Option<u64>)> {
    scope.checks.get(&at).into_iter().flatten().filter_map(|check| {
        let Rule::DrawCoverage(rule) = check.rule else { return None };
        (scope.draw_rules.get(rule).id == id).then_some((check.part, check.outcome, check.value))
    }).collect()
}

pub(super) const CARRY: DrawRule = DrawRule::new(
    "draw.attachment.carried_cover", "-", "Vulkan VkAttachmentLoadOp; retained image incarnation and ordered next-frame writes",
);

impl Visit<'_> {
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

    pub(crate) fn register_delivery(&mut self, check: RegisterDelivery, part: u8, value: Option<u64>, reason: &'static str) {
        let native = NativePredicate::register(check);
        let rule = DrawRule::new(native.id(), native.id(), REGISTERS);
        self.marked(rule, part, value, reason, native, None);
    }

    pub(crate) fn vgt_field(&mut self, check: VgtFieldCheck, operand: u64) {
        let native = NativePredicate::vgt(check);
        self.record_marked(check.rule(), check.part(), Some(operand), check.reason(), native, None);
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
            rule, part, records: None, native: Some(native), value, reason: None,
            outcome: Outcome::Selector { taken: native.passed(), route },
            guard: Default::default(), blockers: Vec::new(),
        });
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
        let outcome = match stand_in {
            Some(evidence) => Outcome::DrawTainted { pass: native.passed(), evidence },
            None => Outcome::Exact(native.passed()),
        };
        self.scope.checks.entry(self.at).or_default().push(Check {
            rule, part, records: None, native: Some(native), outcome, value, reason: Some(reason),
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

    pub(crate) fn indirect_records(&mut self, first: u32, end: Option<u32>, evaluate: impl FnOnce(&mut Visit<'_>)) {
        let start = self.scope.checks.get(&self.at).map_or(0, Vec::len);
        evaluate(self);
        if let Some(checks) = self.scope.checks.get_mut(&self.at) {
            for check in &mut checks[start..] {
                check.records = Some(RecordSet { first, end });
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
        if book.unknown > 0 && !book.covers_known(range) {
            let read = (range.base, range.base.saturating_add(range.len));
            checks.push(Check {
                rule, part, records: None, native: None, outcome: Outcome::DrawDomain(Domain::WriterOverlap { read: Some(read) }),
                value: Some(range.base), reason: Some(reason), guard: Default::default(), blockers: blockers.clone(),
            });
        }
        checks.push(Check {
            rule, part, records: None, native: None, outcome: Outcome::Exact(!covered), value: Some(range.base), reason: Some(reason), guard: Default::default(), blockers,
        });
    }
}

const UNKNOWN_DESTINATION: DrawRule = DrawRule::new(
    "draw.refused_writer_unbounded_destination", "-", "guest memory map; command-ordered native Unrun range and image ledger",
);

/// Keep declared ranges and bound any unknown remainder by the guest memory map.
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
        let rule = Rule::DrawCoverage(visit.scope.draw_rules.intern(rule));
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
        let unknown = book.unknown > self.unknown;
        let count = blockers.len() as u64;
        visit.scope.checks.entry(visit.at).or_default().push(Check {
            rule, part: 0, records: None, native: None, outcome: Outcome::Exact(!unknown), value: Some(count),
            reason: Some(cause), guard: Default::default(), blockers,
        });
        if unknown {
            let rule = Rule::DrawCoverage(visit.scope.draw_rules.intern(UNKNOWN_DESTINATION));
            visit.scope.checks.entry(visit.at).or_default().push(Check {
                rule, part: 0, records: None, native: None, outcome: Outcome::DrawDomain(Domain::WriterOverlap { read: None }),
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

    #[derive(Clone, Default)]
    struct Witnesses {
        legacy: std::collections::BTreeMap<(&'static str, u8), u8>,
        image: std::collections::BTreeMap<
            (&'static str, Option<u8>, &'static std::panic::Location<'static>),
            [std::collections::BTreeSet<&'static str>; 2],
        >,
    }

    fn is_production_image_predicate(file: &str) -> bool {
        let path = file.replace('\\', "/");
        let Some((_, name)) = path.rsplit_once("/native_frame/images/") else { return false };
        matches!(name, "attachment.rs" | "colorproof.rs" | "create.rs" | "depthproof.rs" | "ledger.rs"
            | "planes.rs" | "refill.rs" | "target_spec.rs")
    }

    impl Witnesses {
        fn insert(&mut self, native: NativePredicate, part: u8) {
            let pass = native.passed();
            let id = native.id();
            if let Some(branch) = native.branch() {
                if is_production_image_predicate(branch.site.file()) {
                    for occurrence in [None, Some(part)] {
                        self.image.entry((id, occurrence, branch.site)).or_default()[usize::from(!pass)].insert(branch.arm);
                    }
                }
            } else {
                *self.legacy.entry((id, part)).or_default() |= if pass { 1 } else { 2 };
            }
        }

        fn observe(&mut self, scope: &Scope) {
            for carry in &scope.draw_carry {
                let passed = carry.verdict.is_ok();
                assert_eq!((carry.native.id(), carry.native.passed()), (CARRY.id, passed));
                self.insert(carry.native, 0);
            }
            for check in scope.checks.values().flatten() {
                let Some(native) = check.native else { continue };
                let (id, _, _) = check.rule.metadata(&scope.draw_rules);
                let pass = match check.outcome {
                    Outcome::Exact(pass) | Outcome::Selector { taken: pass, .. } => pass,
                    _ => continue, // only concrete inputs establish both sides of a rule
                };
                assert_eq!((id, pass), (native.id(), native.passed()));
                self.insert(native, check.part);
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
                let numeric_part = part.parse::<u8>().ok();
                let matches = |found, p| found == *id && numeric_part.is_none_or(|want| want == p);
                let image = self.image.iter().filter(|((found, p, _), _)| *found == *id && *p == numeric_part)
                    .map(|(_, [pass, fail])| match (pass.is_empty(), fail.is_empty(), pass.is_disjoint(fail)) {
                        (false, false, true) => 3,
                        (false, _, _) => 1,
                        (_, false, _) => 2,
                        _ => 0,
                    }).max().unwrap_or(0);
                let pass = if images::witness_targets::owns(owner) {
                    image
                } else {
                    self.legacy.iter().filter(|((found, p), _)| matches(*found, *p))
                        .fold(image, |bits, (_, supported)| bits | supported)
                };
                if pass != 3 {
                    let needs = ["pass and fail", "fail", "pass"][pass as usize];
                    errors.push(format!("{row}: {owner} {id} [{part}] missing native {needs} witness"));
                }
            }
            errors
        }
    }

    fn target_witnesses() -> &'static Witnesses {
        static TARGET: std::sync::OnceLock<Witnesses> = std::sync::OnceLock::new();
        TARGET.get_or_init(|| {
            let mut witnesses = Witnesses::default();
            let mut collect = |scope: &Scope| witnesses.observe(scope);
            images::what_if_target_extent_witnesses(&mut collect);
            images::witness_targets::collect(&mut collect);
            witnesses
        })
    }

    fn lane(gap: &str) -> &'static str {
        let owner = gap.split_once(": ").and_then(|(_, row)| row.split_whitespace().next()).unwrap_or("");
        if images::witness_targets::owns(owner) {
            return "wifdraw4b";
        }
        match owner.split_once("::").map(|(file, _)| file) {
            Some("draw/survey.rs" | "draw/vgt.rs") => "wifdraw4a",
            Some("draw.rs" | "draw/color_pass.rs" | "targets.rs" | "targets/reserved_bits.rs") => "wifdraw4c",
            _ => "unassigned",
        }
    }

    #[test]
    fn draw_catalogue_requires_native_pass_and_fail_witnesses() {
        use crate::gpu::native_frame::{draw, regs::regvalid};
        let mut witnesses = target_witnesses().clone();
        let mut collect = |scope: &Scope| witnesses.observe(scope);
        regvalid::what_if_register_witnesses(&mut collect);
        draw::vgt::what_if_vgt_witnesses(&mut collect);
        draw::tests::what_if_indirect_witnesses(&mut collect);
        let missing = witnesses.missing(CATALOGUE);
        let mut groups: std::collections::BTreeMap<_, Vec<_>> = [
            ("wifdraw4b", Vec::new()),
            ("wifdraw4a", Vec::new()),
            ("wifdraw4c", Vec::new()),
            ("unassigned", Vec::new()),
        ].into_iter().collect();
        {

            for gap in &missing {
                groups.entry(lane(gap)).or_default().push(gap.as_str());
            }
            let report = groups.into_iter().map(|(group, rows)| {
                format!("{group}: {} catalogue witness gaps\n{}", rows.len(), rows.join("\n"))
            }).collect::<Vec<_>>().join("\n");
            use std::io::Write;
            writeln!(std::io::stderr().lock(), "{report}").unwrap();
            assert!(missing.is_empty(), "{} catalogue witness gaps", missing.len());
        }
    }

    #[test]
    fn draw_target_catalogue_has_native_pass_and_fail_witnesses() {
        let owned = CATALOGUE.lines().skip(1).filter(|line| {
            line.split_once('\t').is_some_and(|(owner, _)| images::witness_targets::owns(owner))
        });
        let rows = std::iter::once("header").chain(owned).collect::<Vec<_>>().join("\n");
        let missing = target_witnesses().missing(&rows);
        use std::io::Write;
        writeln!(std::io::stderr().lock(), "wifdraw4b: {} catalogue witness gaps", missing.len()).unwrap();
        assert!(missing.is_empty(), "{}", missing.join("\n"));
    }

    #[test]
    fn draw_witness_audit_rejects_scripted_outcomes_and_observed_mode() {
        let mut scope = Scope::default();
        let at = At { queue: 0, submit: 0, seq: 0, packet: 0 };
        let rule = DrawRule::new("draw.indirect.record_vertex_word", "-", PACKET);
        let mut visit = Visit { at, scope: &mut scope };
        visit.check(rule, 0, Outcome::Exact(true), Some(0));
        visit.check(rule, 0, Outcome::Exact(false), Some(1));
        visit.check(rule, 0, Outcome::Selector { taken: true, route: "scripted" }, Some(0));
        visit.check(rule, 0, Outcome::Selector { taken: false, route: "scripted" }, Some(1));
        let mut witnesses = Witnesses::default();
        witnesses.observe(&scope);
        let row = "header\nfixture\tdraw.indirect.record_vertex_word\tindexed\tobserved\tAMD PAL\t0\tvisit";
        let errors = witnesses.missing(row);
        assert_eq!(errors.len(), 2);
        assert!(errors[0].contains("missing evaluation mode"));
        assert!(errors[1].contains("missing native pass and fail witness"));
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
            witnesses.observe(&scope);
        };
        probe(&mut witnesses, &Regs::unwritten(), Some(0));
        assert_eq!(witnesses.missing(catalogue).len(), 1, "an encoding partition cannot act as a concrete visit");
        regs.set(Space::Ctx, (0x28c70 - 0x28000) / 4, 10 << 2);
        probe(&mut witnesses, &regs, Some(0));
        probe(&mut witnesses, &regs, None);
        assert_eq!(witnesses.missing(catalogue).len(), 1, "a depth decision cannot supply a color decision's missing arm");
        regs.set(Space::Ctx, (0x28c70 - 0x28000) / 4, 0);
        probe(&mut witnesses, &regs, Some(0));
        assert!(witnesses.missing(catalogue).is_empty());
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
            if epoch == 8 {
                let bound = &checks[1];
                assert_eq!(bound.outcome, Outcome::DrawDomain(Domain::WriterOverlap { read: None }));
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
