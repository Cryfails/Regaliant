//! Register predicates shared by the stage decoder and its private replay view.

use super::super::msaa;
use super::super::regs::Space;
use super::{
    Choice, DeviceFacts, PS_PGM_LO, Pin, Plan, Refuse, Regs, ResKind, StageKind, StageObject,
    VGT_STAGES_LEGACY, VGT_STAGES_PRIMGEN_EN, code_changed, failed,
};
use crate::gpu::native_frame::issue::allwhy::what_if::{
    Outcome, wiftrans::Check, wiftrans_stage as site,
};
use rdna::translate::SampleMode;

#[derive(Clone, Copy, Debug)]
pub struct StagePredicateVisit {
    outcome: Outcome,
    rules: &'static [Check],
    site: Option<site::Site>,
    branch: Option<(&'static str, &'static str, bool)>,
}

impl StagePredicateVisit {
    #[inline]
    pub(crate) fn passes(self) -> bool {
        matches!(self.outcome, Outcome::Exact(true))
    }

    pub(crate) fn outcome(self) -> Outcome {
        self.outcome
    }

    pub(super) fn new(outcome: Outcome, rules: &'static [Check]) -> Self {
        Self { outcome, rules, site: None, branch: None }
    }

    #[inline]
    fn with_site(mut self, site: site::Site) -> Self {
        self.site = Some(site);
        self
    }

    pub(crate) fn rules(self) -> impl Iterator<Item = Check> {
        self.rules.iter().copied().chain(self.site.map(Check::Site))
    }

    pub(crate) fn certifies(self, check: Check, outcome: Outcome) -> bool {
        outcome == self.outcome && self.rules().any(|rule| rule == check)
    }

    pub(crate) fn decisive_branch(self) -> Option<(&'static str, &'static str, bool)> {
        self.branch
    }

    #[inline]
    fn with_branch(mut self, predicate: &'static str, pass: &'static str, fail: &'static str) -> Self {
        let taken = self.passes();
        self.branch = Some((predicate, if taken { pass } else { fail }, taken));
        self
    }
}

macro_rules! visit {
    ($pass:expr; $($check:expr),+ $(,)?) => {
        StagePredicateVisit::new(Outcome::Exact($pass), &[$($check),+])
    };
}

/// Keep the deciding Result match common to the production caller and
/// replay. Neither a refusal at a prerequisite nor a projected input
/// encoding is a witness to this branch.
#[inline]
pub(super) fn result<T, E>(
    result: Result<T, E>,
    rule: site::Site,
) -> (Result<T, E>, StagePredicateVisit) {
    let pass = match result {
        Ok(_) => true,
        Err(_) => false,
    };
    let visit = match rule {
        site::PRE_FACTS => visit!(pass; Check::Resources)
            .with_branch("stage_resource_result", "resources_resolved", "resources_refused"),
        site::POST_PAYLOAD => visit!(pass; Check::StagePayload)
            .with_branch("stage_payload_result", "payload_resolved", "payload_refused"),
        _ => StagePredicateVisit::new(Outcome::Exact(pass), &[]),
    };
    (result, visit.with_site(rule))
}

#[inline]
pub(super) fn optional<T>(value: Option<T>, rule: site::Site) -> (Option<T>, StagePredicateVisit) {
    let pass = match value {
        Some(_) => true,
        None => false,
    };
    (value, StagePredicateVisit::new(Outcome::Exact(pass), &[])
        .with_site(rule))
}

#[inline]
pub(super) fn object_lookup<T>(value: Option<T>) -> (Option<T>, StagePredicateVisit, StagePredicateVisit) {
    let (value, lookup) = optional(value, site::PROGRAM_OBJECT);
    let skip = visit!(!lookup.passes(); Check::Site(site::PROGRAM_OBJECT_EXIT));
    (value, lookup, skip)
}

#[inline]
pub(super) fn output<T, E>(result: Result<T, E>) -> (Result<T, E>, StagePredicateVisit) {
    let visit = visit!(result.is_ok(); Check::Translation);
    (result, visit)
}

#[inline]
pub(super) fn offer<T, E>(result: Result<T, E>) -> (Result<T, E>, StagePredicateVisit) {
    let visit = visit!(result.is_ok(); Check::Offer);
    (result, visit)
}

#[inline]
pub(super) fn initial_spec<T, E>(result: Result<T, E>, vertex: bool) -> (Result<T, E>, StagePredicateVisit) {
    let visit = if vertex {
        visit!(result.is_ok(); Check::StageSpec, Check::Site(site::PRE_VERTEX_SPEC))
    } else {
        visit!(result.is_ok(); Check::StageSpec, Check::Site(site::PRE_PIXEL_SPEC))
    };
    (result, visit)
}

#[inline]
pub(super) fn program_bytes<T, E>(result: Result<T, E>) -> (Result<T, E>, StagePredicateVisit) {
    let visit = visit!(result.is_ok(); Check::ProgramBytes, Check::Site(site::PRE_PROGRAM));
    (result, visit)
}

#[inline]
pub(super) fn format(plan: &super::Planned) -> (Result<&super::translate::fmtplan::FormatPlan, &'static str>, StagePredicateVisit) {
    let result = plan.fmt.as_deref().map_err(|name| *name);
    (result, visit!(result.is_ok(); Check::FormatPlan, Check::Site(site::PROGRAM_FORMAT)))
}

#[inline]
pub(super) fn empty_table(stood: &[super::StandIn]) -> StagePredicateVisit {
    visit!(stood.iter().any(|s| s.hole == super::cs_refusal::IMAGE_TABLE_EXTENT);
        Check::Site(site::PRE_TABLE_EXTENT))
}

#[inline]
pub(super) fn pops(word: u32, offered: bool) -> (Result<super::targets::PopsForm, &'static str>, StagePredicateVisit) {
    result(super::targets::pops_form(word, offered), site::PS_POPS)
}

#[inline]
pub(super) fn pops_precedence(insts: &[rdna::Inst], spec: &super::Spec, fallback: Refuse) -> (Refuse, StagePredicateVisit) {
    let alternative = super::translate::pops::delivery_mask(insts, spec)
        .err().as_deref().and_then(super::pops_translation_refusal);
    let visit = visit!(alternative.is_some(); Check::Site(site::PRE_POPS));
    (alternative.unwrap_or(fallback), visit)
}

#[inline]
pub(super) fn legacy(stages: u32) -> StagePredicateVisit {
    visit!(stages & (VGT_STAGES_LEGACY | VGT_STAGES_PRIMGEN_EN) == VGT_STAGES_PRIMGEN_EN;
        Check::LegacyStage, Check::Site(site::VERTEX_LEGACY), Check::Site(site::LEGACY_EXIT))
}

#[inline]
pub(super) fn program_proof(regs: &Regs, lo: u32) -> StagePredicateVisit {
    let pass = regs.proven(Space::Sh, lo) && regs.proven(Space::Sh, lo + 1);
    if lo == PS_PGM_LO {
        visit!(pass; Check::ProgramAddress, Check::Site(site::PROGRAM_ADDRESS_PROOF),
            Check::Site(site::PROGRAM_ADDRESS_EXIT), Check::Site(site::SURVEY_PS_ADDR), Check::Site(site::SURVEY_PS_ADDR_EXIT))
    } else {
        visit!(pass; Check::ProgramAddress, Check::Site(site::PROGRAM_ADDRESS_PROOF), Check::Site(site::PROGRAM_ADDRESS_EXIT))
    }
}

#[inline]
pub(super) fn survey_sample_applies(per_sample: Option<bool>) -> StagePredicateVisit {
    visit!(per_sample != Some(false); Check::Site(site::SURVEY_SAMPLE_APPLIES))
}

#[inline]
pub(super) fn survey_barycentric(barycentric: bool) -> StagePredicateVisit {
    visit!(!barycentric; Check::Site(site::SURVEY_BARYCENTRIC))
}

#[inline]
pub(super) fn survey_wrap<const OBSERVE: bool>(word: u32, reserved: u32) -> Option<StagePredicateVisit> {
    if !input_bits(word, reserved).passes() || !input_offset(word).passes() {
        return None;
    }
    let pass = input_wrap(false, super::pixel_input_wrap(word) != 0).passes();
    let visit = visit!(pass; Check::Site(site::SURVEY_WRAP_INPUT));
    Some(if OBSERVE {
        visit.with_branch("survey_pixel_wrap", "wrap_supported", "wrap_unoffered")
    } else {
        visit
    })
}

#[inline]
pub(super) fn mrt_class(word: u32) -> (u8, StagePredicateVisit) {
    // gfx103 CB_COLOR_INFO.NUMBER_TYPE is a three-bit field. UINT and SINT
    // require their own shader output type; the other forms share the float
    // output class selected by pixel_spec.
    let (class, route) = match (word >> 8) & 7 {
        4 => (2, "uint"),
        5 => (1, "sint"),
        _ => (0, "float"),
    };
    (class, StagePredicateVisit::new(
        Outcome::Disposition { route, encodings: None },
        &[Check::Site(site::PS_MRT_CLASS)],
    ))
}

#[inline]
pub(super) fn context_proof(regs: &Regs, addr: u32) -> StagePredicateVisit {
    let pass = regs.proven_addr(addr);
    if addr == super::PA_CL_VS_OUT_CNTL {
        visit!(pass; Check::Site(site::PROGRAM_VS_OUT_PROOF))
    } else {
        visit!(pass; Check::Site(site::SURVEY_REG_PROOF))
    }
}

#[inline]
pub(super) fn user_count_proof(regs: &Regs, rsrc: u32) -> StagePredicateVisit {
    visit!(regs.proven(Space::Sh, rsrc); Check::Site(site::PROGRAM_USER_COUNT_PROOF), Check::Site(site::PROGRAM_USER_COUNT_EXIT))
}

#[inline]
pub(super) fn user_word(regs: &Regs, sgpr: u32) -> StagePredicateVisit {
    visit!(regs.proven(Space::Sh, sgpr); Check::UserSgpr)
}

#[inline]
pub(super) fn user_words(regs: &Regs, base: u32, count: u16) -> StagePredicateVisit {
    visit!((base..base + u32::from(count)).all(|reg| user_word(regs, reg).passes());
        Check::Site(site::PROGRAM_USER_WORDS_PROOF), Check::Site(site::PROGRAM_USER_WORDS_EXIT))
}

#[inline]
pub(super) fn pixel_enable(address: u64) -> StagePredicateVisit {
    visit!(address != 0; Check::StageEnable, Check::Site(site::PROGRAM_PIXEL_DISABLED),
        Check::Site(site::PROGRAM_PIXEL_EXIT), Check::Site(site::SURVEY_PS_DISABLE), Check::Site(site::SURVEY_PS_DISABLE_EXIT))
}

#[inline]
pub(super) fn registration(object: StageObject) -> (Option<&'static str>, StagePredicateVisit) {
    let hole = registration_hole(object);
    (
        hole,
        visit!(hole.is_none(); Check::Registration, Check::Site(site::PROGRAM_OBJECT_HOLE))
            .with_branch("stage_registration", "registration_accepted", "registration_refused"),
    )
}

#[inline]
pub(super) fn registration_hole(object: StageObject) -> Option<&'static str> {
    match object {
        StageObject::Hole(name) => {
            #[cfg(test)]
            super::translation_checks::observe(super::translation_checks::Decision::Registration, false);
            Some(name)
        }
        StageObject::Absent | StageObject::Found { .. } => {
            #[cfg(test)]
            super::translation_checks::observe(super::translation_checks::Decision::Registration, true);
            None
        }
    }
}

#[inline]
pub(super) fn program_stable(
    seen: Option<(u64, u64)>,
    hash: u64,
    frame: u64,
) -> StagePredicateVisit {
    visit!(!code_changed(seen, hash, frame); Check::CodeChanged, Check::Site(site::PROGRAM_CHANGED))
}

#[inline]
pub(super) fn analysis(plan: &Plan) -> StagePredicateVisit {
    visit!(plan.errors.is_empty(); Check::Plan, Check::Site(site::MAKE_PLAN_ERRORS),
        Check::Site(site::MAKE_PLAN_ERROR_EXIT), Check::Site(site::PROGRAM_PLAN),
        Check::Site(site::PROGRAM_PLAN_EXIT), Check::Site(site::PRE_PLAN))
}

#[inline]
pub(super) fn vertex_output(
    insts: &[rdna::Inst],
    word: u32,
    device: &DeviceFacts,
) -> (Result<Option<u32>, Refuse>, StagePredicateVisit) {
    use rdna::translate::posexport::{Layout, spec_word};
    let result = spec_word(insts, word)
        .map(|word| {
            let layout = Layout::of(word);
            layout.check()?;
            // The two base Z planes already consume clip-distance budget.
            layout.check_offer(&device.vs_out, 2)?;
            Ok(word)
        })
        .transpose()
        .map_err(failed);
    let decision = visit!(result.is_ok(); Check::VertexOutput, Check::Site(site::PROGRAM_VS_OUT), Check::Site(site::PRE_VS_OUTPUT));
    (result, decision)
}

#[inline]
pub(super) fn program_extent(words: &[u32]) -> (Result<usize, &'static str>, StagePredicateVisit) {
    let extent = super::program_extent(words);
    (
        extent,
        visit!(extent.is_ok(); Check::Site(site::PROGRAM_DECODE), Check::Site(site::PROGRAM_DECODE_EXIT)),
    )
}

#[inline]
pub(super) fn buffers(plan: &Plan) -> StagePredicateVisit {
    visit!(plan.resources.iter().any(|r| r.kind == ResKind::Buffer); Check::Site(site::MAKE_PLAN_BUFFER))
}

#[inline]
pub(super) fn images(plan: &Plan) -> StagePredicateVisit {
    visit!(plan.resources.iter().any(|r| matches!(r.kind, ResKind::Image | ResKind::ImageTable));
        Check::Site(site::MAKE_PLAN_IMAGE), Check::Site(site::MAKE_PLAN_NO_IMAGE))
}

#[inline]
pub(super) fn table_layouts(
    table_images: &[(usize, rdna::translate::MimgFacts)],
) -> StagePredicateVisit {
    visit!(!table_images.is_empty(); Check::Site(site::MAKE_PLAN_NO_TABLE), Check::Site(site::MAKE_PLAN_LAYOUTS))
}

#[inline]
pub(super) fn image_table(kind: ResKind) -> StagePredicateVisit {
    visit!(kind == ResKind::ImageTable; Check::Site(site::MAKE_PLAN_TABLE))
}

#[inline]
pub(super) fn formats(formats: u64) -> StagePredicateVisit {
    visit!(formats != 0; Check::Site(site::MAKE_PLAN_FORMATS))
}

#[inline]
pub(super) fn fragment(kind: StageKind) -> StagePredicateVisit {
    visit!(kind == StageKind::Fragment; Check::Site(site::PRE_FRAGMENT))
}

#[inline]
pub(super) fn vertex(kind: StageKind) -> StagePredicateVisit {
    visit!(kind == StageKind::Vertex; Check::Site(site::PRE_KIND))
}

#[inline]
pub(super) fn finish_kind(kind: StageKind) -> StagePredicateVisit {
    visit!(kind == StageKind::Vertex; Check::Site(site::PRE_FINISH_KIND))
}

#[inline]
pub(super) fn atomic(inst: &rdna::Inst) -> StagePredicateVisit {
    visit!(inst.name().is_some_and(|name| name.starts_with("buffer_atomic_") || name.starts_with("global_atomic_"));
        Check::Site(site::TRANSLATED_ATOMIC))
}

#[inline]
pub(super) fn pin(pin: &Pin, mask: u32, word: u32) -> StagePredicateVisit {
    visit!(word & mask == pin.want & mask; Check::Pin)
}

#[inline]
pub(super) fn choice(choice: &Choice, value: u32) -> StagePredicateVisit {
    visit!(choice.values.contains(&value); Check::Choice)
}

#[inline]
pub(super) fn interface(
    regs: &Regs,
    pins: &[Pin],
    choices: &[Choice],
    free: &[(u32, u32)],
    vertex: bool,
) -> (Option<&'static str>, StagePredicateVisit) {
    let refusal = super::iface_refusal_free(regs, pins, choices, free);
    let visit = if vertex {
        visit!(refusal.is_none(); Check::Site(site::VS_IFACE), Check::Site(site::VS_IFACE_EXIT))
    } else {
        visit!(refusal.is_none(); Check::Site(site::PS_IFACE), Check::Site(site::PS_IFACE_EXIT))
    };
    (refusal, visit)
}

#[inline]
pub(super) fn sample_position(baryc: u32) -> StagePredicateVisit {
    visit!((baryc >> 16) & 3 == 2;
        Check::SamplePosition, Check::Site(site::PIXEL_POS), Check::Site(site::PS_POS_EXIT))
}

#[inline]
fn per_sample(mode: SampleMode) -> StagePredicateVisit {
    visit!(mode == SampleMode::PerSample;
        Check::SampleMode, Check::Site(site::SURVEY_SAMPLE), Check::Site(site::PS_SAMPLE))
}

#[inline]
pub(super) fn pixel_mode(regs: &Regs, input: u32) -> (SampleMode, StagePredicateVisit) {
    let mode = msaa::pixel_mode(regs, input);
    (mode, per_sample(mode))
}

pub(super) fn sample_mode_fields(aa: u32, iter: u32) -> StagePredicateVisit {
    per_sample(msaa::pixel_mode_fields(aa, || iter, 0))
}

#[inline]
pub(super) fn sample_coverage(input_addr: u32) -> StagePredicateVisit {
    visit!(input_addr & (1 << 14) == 0;
        Check::SampleCoverage, Check::Site(site::PIXEL_COVERAGE), Check::Site(site::PS_COVERAGE_EXIT))
}

#[inline]
pub(super) fn input_count(count: u32) -> StagePredicateVisit {
    visit!(count <= 32;
        Check::InputCount, Check::Site(site::PIXEL_COUNT), Check::Site(site::PS_COUNT_EXIT),
        Check::Site(site::SURVEY_INPUT_COUNT), Check::Site(site::SURVEY_COUNT_EXIT))
}

#[inline]
pub(super) fn export_format(col: u32, slot: u32) -> StagePredicateVisit {
    visit!((col >> (4 * slot)) & 15 <= 9;
        Check::ExportFormat, Check::Site(site::PIXEL_EXPORT))
}

/// The first unsupported slot refuses the word. Acceptance requires all
/// eight SPI_SHADER_COL_FORMAT fields to pass (Mesa gfx103 register table).
#[inline]
pub(super) fn export_formats_refused<const OBSERVE: bool>(
    col: u32, mut observe: impl FnMut(u8, StagePredicateVisit, Option<u64>),
) -> bool {
    let mut state = ();
    let mut evaluation = rdna::seal::Evaluation::<rdna::seal::Off>::begin(&mut state, || unreachable!());
    adopt_export_formats::<OBSERVE, _>(&mut evaluation, col, &mut observe).is_some()
}

#[inline]
fn check_export_formats<const OBSERVE: bool, P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, col: u32,
    mut observe: impl FnMut(u8, StagePredicateVisit, Option<u64>),
) -> Option<u8> {
    let report = |slot, pass| {
        let visit = visit!(pass; Check::ExportFormat, Check::Site(site::PIXEL_EXPORT), Check::Site(site::PS_EXPORT_EXIT));
        (slot, visit, Some(u64::from(col)))
    };
    for slot in 0..8 {
        if !export_format(col, slot).passes() {
            if OBSERVE {
                let (part, visit, value) = report(slot as u8, false);
                observe(part, visit, value);
            }
            return match slot {
                0 => rdna::decide!(P, evaluation, "translation.stage.mrt.refused_0", Some(0)),
                1 => rdna::decide!(P, evaluation, "translation.stage.mrt.refused_1", Some(1)),
                2 => rdna::decide!(P, evaluation, "translation.stage.mrt.refused_2", Some(2)),
                3 => rdna::decide!(P, evaluation, "translation.stage.mrt.refused_3", Some(3)),
                4 => rdna::decide!(P, evaluation, "translation.stage.mrt.refused_4", Some(4)),
                5 => rdna::decide!(P, evaluation, "translation.stage.mrt.refused_5", Some(5)),
                6 => rdna::decide!(P, evaluation, "translation.stage.mrt.refused_6", Some(6)),
                7 => rdna::decide!(P, evaluation, "translation.stage.mrt.refused_7", Some(7)),
                _ => unreachable!(),
            };
        }
    }
    if OBSERVE {
        let (part, visit, value) = report(0, true);
        observe(part, visit, value);
    }
    rdna::decide!(P, evaluation, "translation.stage.mrt.accepted", None)
}

#[inline]
pub(super) fn adopt_export_formats<const OBSERVE: bool, P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, col: u32,
    observe: impl FnMut(u8, StagePredicateVisit, Option<u64>),
) -> Option<u8> {
    let result = check_export_formats::<OBSERVE, P>(evaluation, col, observe);
    rdna::consume_decision!(P, evaluation, "translation.stage.mrt.consume", result)
}

#[inline]
pub(super) fn input_enable(enable: u32, address: u32) -> StagePredicateVisit {
    visit!(enable == address;
        Check::InputEnable, Check::Site(site::PIXEL_ENABLE), Check::Site(site::PS_ENABLE_EXIT))
}

#[inline]
pub(super) fn input_bits(word: u32, reserved: u32) -> StagePredicateVisit {
    visit!(word & reserved == 0;
        Check::InputBits, Check::Site(site::PIXEL_CONTROL), Check::Site(site::PS_CONTROL_EXIT))
}

#[inline]
pub(super) fn input_offset(control: u32) -> StagePredicateVisit {
    let offset = control & 63;
    visit!(offset < 32 || offset == 32 && control & (1 << 10) == 0;
        Check::InputOffset, Check::Site(site::PIXEL_OFFSET), Check::Site(site::PS_OFFSET_EXIT))
}

#[inline]
pub(super) fn input_wrap(barycentric: bool, needs_wrap: bool) -> StagePredicateVisit {
    visit!(barycentric || !needs_wrap;
        Check::InputWrap, Check::Site(site::PIXEL_WRAP), Check::Site(site::PS_WRAP_EXIT))
}
