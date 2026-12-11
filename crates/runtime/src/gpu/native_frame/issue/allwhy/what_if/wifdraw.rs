//! Draw-family rules from allwhy6-plan.md, Implicit skips and coverage closure.
//! These visits carry scoped evidence and never grant a native proof.

use super::{At, Blocker, Check, GuestRange, Outcome, Rule, Scope, Unrun};
use crate::gpu::native_frame::issue::seam::{BookRef, UnrunBook};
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
}

/// Closed partitions with every other operand retained. No generated address is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Domain {
    /// The encoded location names no SGPR (zero) or one of the legal words.
    ZeroOrRange { first: u32, last: u32 },
    /// Byte stride is at least one record and is a multiple of four.
    Stride { min: u32 },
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
}

impl Domain {
    pub(super) fn report(self, reason: &str) -> String {
        let (result, relation) = match self {
            Self::ZeroOrRange { first, last } => ("DEPENDS", format!("domain=u32 pass=(word==0)||(word in {first}..={last}) fail=(word!=0)&&(word outside {first}..={last})")),
            Self::Stride { min } => ("DEPENDS", format!("domain=u32 pass=(word>={min})&&(word%4==0) fail=(word<{min})||(word%4!=0)")),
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
            || matches!(self, Self::EnumSubset { pass: 0, .. })
    }

    fn passes_for_all(self) -> bool {
        matches!(self, Self::IndexEnd { max, offset, count }
            if u64::from(offset.unwrap_or(u32::MAX)) + u64::from(count.unwrap_or(u32::MAX)) <= u64::from(max.unwrap_or(0)))
            || matches!(self, Self::IndirectIndexEnd { limit, first, count }
                if count == Some(0) || u64::from(first.unwrap_or(u32::MAX)) + u64::from(count.unwrap_or(u32::MAX)) <= u64::from(limit))
            || matches!(self, Self::PlaneBase { lo, hi, low_mask }
                if lo.map_or(low_mask == 0, |lo| lo & low_mask == 0) && (lo.unwrap_or(0) != 0 || hi.unwrap_or(0) != 0))
            || matches!(self, Self::EnumSubset { feasible, pass } if feasible == pass)
    }

    pub(super) fn category(self, conditional: bool) -> Option<u8> {
        if self.passes_for_all() { None } else if self.fails_for_all() { Some(if conditional { 2 } else { 1 }) } else { Some(4) }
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

    pub(crate) fn guarded(&mut self, guard: &'static str, visit: impl FnOnce(&mut Visit<'_>)) {
        self.scope.guarded(self.at, guard, |scope| visit(&mut Visit { at: self.at, scope }));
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
        self.scope.checks.entry(self.at).or_default().push(Check {
            rule, part, outcome: Outcome::Exact(!covered), value: Some(range.base), reason: Some(reason), guard: Default::default(), blockers,
        });
    }
}

/// Record only the writes attributed by the canonical refusal path. No writer
/// result is available when that path can only raise an unknown extent.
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
        let outcome = if book.unknown > self.unknown {
            Outcome::Unresolved("refused_writer_destination_or_extent_missing")
        } else {
            Outcome::Exact(true)
        };
        visit.scope.checks.entry(visit.at).or_default().push(Check {
            rule, part: 0, outcome, value: Some(blockers.len() as u64),
            reason: Some(cause), guard: Default::default(), blockers,
        });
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
            let [check] = &scope.checks[&at][..] else { panic!("expected one refused writer set") };
            assert_eq!(check.value, Some(1));
            assert_eq!(check.blockers, [Blocker {
                source: "refused_image_writer", writer: Some(11), base: 0x1004, len: 8, epoch,
            }]);
            assert_eq!(check.outcome, if epoch == 7 { Outcome::Exact(true) } else {
                Outcome::Unresolved("refused_writer_destination_or_extent_missing")
            });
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
