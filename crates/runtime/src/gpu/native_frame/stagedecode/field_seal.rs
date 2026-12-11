//! Native stage field decisions shared by normal stage decoding and replay.

use super::{VGT_STAGES_LEGACY, VGT_STAGES_PRIMGEN_EN};
use super::super::regs::Space;
use crate::gpu::native_frame::compute::At;
use rdna::{seal::{Evaluation, EvaluationPolicy}, translate::SampleMode};

#[derive(Clone, Copy)]
pub(super) enum Field<'a> {
    VertexLegacy(u32),
    PixelEnable(u64),
    Pin { word: u32, mask: u32, want: u32 },
    Choice { accepted: &'a [u32], value: u32 },
    SampleMode(SampleMode),
    SamplePosition(u32),
    SampleCoverage(u32),
    InputEnable(u32, u32),
    InputCount(u32),
    InputBits(u32, u32),
    InputOffset(u32),
    InputWrap { barycentric: bool, needed: bool },
    PlanErrors(&'a super::Plan),
    PlanBuffers(&'a super::Plan),
    PlanImages(&'a super::Plan),
    PlanLayouts(&'a [(usize, rdna::translate::MimgFacts)]),
    PlanTable(super::ResKind),
    PlanFormats(u64),
    ProgramHalves { regs: &'a super::Regs, lo: u32 },
    UserCount { regs: &'a super::Regs, rsrc: u32 },
    UserWord { regs: &'a super::Regs, reg: u32 },
    UserBlock { regs: &'a super::Regs, base: u32, count: u16 },
    SurveySample(Option<bool>),
    SurveyBarycentric(bool),
    StageVertex(super::StageKind),
    StageFragment(super::StageKind),
    FinishVertex(super::StageKind),
    ProgramStable { seen: Option<(u64, u64)>, hash: u64, frame: u64 },
    EmptyTable(&'a [super::StandIn]),
}

#[inline(always)]
fn check_field<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, field: Field<'_>) -> bool {
    match field {
        Field::VertexLegacy(stages) => {
            if stages & (VGT_STAGES_LEGACY | VGT_STAGES_PRIMGEN_EN) == VGT_STAGES_PRIMGEN_EN {
                return rdna::decide!(P, evaluation, "translation.field.vertex_legacy.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.vertex_legacy.fail", false)
        }
        Field::PixelEnable(address) => {
            if address != 0 {
                return rdna::decide!(P, evaluation, "translation.field.pixel_enable.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.pixel_enable.fail", false)
        }
        Field::Pin { word, mask, want } => {
            if word & mask == want & mask {
                return rdna::decide!(P, evaluation, "translation.field.pin.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.pin.fail", false)
        }
        Field::Choice { accepted, value } => {
            if accepted.contains(&value) {
                return rdna::decide!(P, evaluation, "translation.field.choice.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.choice.fail", false)
        }
        Field::SampleMode(mode) => {
            if mode == SampleMode::PerSample {
                return rdna::decide!(P, evaluation, "translation.field.sample_mode.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.sample_mode.fail", false)
        }
        Field::SamplePosition(baryc) => {
            if (baryc >> 16) & 3 == 2 {
                return rdna::decide!(P, evaluation, "translation.field.sample_position.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.sample_position.fail", false)
        }
        Field::SampleCoverage(input) => {
            if input & (1 << 14) == 0 {
                return rdna::decide!(P, evaluation, "translation.field.sample_coverage.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.sample_coverage.fail", false)
        }
        Field::InputEnable(enable, address) => {
            if enable == address {
                return rdna::decide!(P, evaluation, "translation.field.input_enable.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.input_enable.fail", false)
        }
        Field::InputCount(count) => {
            if count <= 32 {
                return rdna::decide!(P, evaluation, "translation.field.input_count.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.input_count.fail", false)
        }
        Field::InputBits(word, reserved) => {
            if word & reserved == 0 {
                return rdna::decide!(P, evaluation, "translation.field.input_bits.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.input_bits.fail", false)
        }
        Field::InputOffset(control) => {
            let offset = control & 63;
            if offset < 32 || offset == 32 && control & (1 << 10) == 0 {
                return rdna::decide!(P, evaluation, "translation.field.input_offset.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.input_offset.fail", false)
        }
        Field::InputWrap { barycentric, needed } => {
            if barycentric || !needed {
                return rdna::decide!(P, evaluation, "translation.field.input_wrap.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.input_wrap.fail", false)
        }
        Field::PlanErrors(plan) => {
            if plan.errors.is_empty() {
                return rdna::decide!(P, evaluation, "translation.field.plan.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.plan.fail", false)
        }
        Field::PlanBuffers(plan) => {
            if plan.resources.iter().any(|r| r.kind == super::ResKind::Buffer) {
                return rdna::decide!(P, evaluation, "translation.field.plan_buffers.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.plan_buffers.fail", false)
        }
        Field::PlanImages(plan) => {
            if plan.resources.iter().any(|r| matches!(r.kind, super::ResKind::Image | super::ResKind::ImageTable)) {
                return rdna::decide!(P, evaluation, "translation.field.plan_images.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.plan_images.fail", false)
        }
        Field::PlanLayouts(table_images) => {
            if !table_images.is_empty() {
                return rdna::decide!(P, evaluation, "translation.field.plan_layouts.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.plan_layouts.fail", false)
        }
        Field::PlanTable(kind) => {
            if kind == super::ResKind::ImageTable {
                return rdna::decide!(P, evaluation, "translation.field.plan_table.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.plan_table.fail", false)
        }
        Field::PlanFormats(formats) => {
            if formats != 0 {
                return rdna::decide!(P, evaluation, "translation.field.plan_formats.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.plan_formats.fail", false)
        }
        Field::ProgramHalves { regs, lo } => {
            if regs.proven(Space::Sh, lo) && regs.proven(Space::Sh, lo + 1) {
                return rdna::decide!(P, evaluation, "translation.field.program_halves.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.program_halves.fail", false)
        }
        Field::UserCount { regs, rsrc } => {
            if regs.proven(Space::Sh, rsrc) {
                return rdna::decide!(P, evaluation, "translation.field.user_count.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.user_count.fail", false)
        }
        Field::UserWord { regs, reg } => {
            if regs.proven(Space::Sh, reg) {
                return rdna::decide!(P, evaluation, "translation.field.user_word.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.user_word.fail", false)
        }
        Field::UserBlock { regs, base, count } => {
            if (base..base + u32::from(count)).all(|reg| regs.proven(Space::Sh, reg)) {
                return rdna::decide!(P, evaluation, "translation.field.user_block.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.user_block.fail", false)
        }
        Field::SurveySample(per_sample) => {
            if per_sample != Some(false) {
                return rdna::decide!(P, evaluation, "translation.field.survey_sample.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.survey_sample.fail", false)
        }
        Field::SurveyBarycentric(barycentric) => {
            if !barycentric {
                return rdna::decide!(P, evaluation, "translation.field.survey_barycentric.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.survey_barycentric.fail", false)
        }
        Field::StageVertex(kind) => {
            if kind == super::StageKind::Vertex {
                return rdna::decide!(P, evaluation, "translation.field.stage_vertex.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.stage_vertex.fail", false)
        }
        Field::StageFragment(kind) => {
            if kind == super::StageKind::Fragment {
                return rdna::decide!(P, evaluation, "translation.field.stage_fragment.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.stage_fragment.fail", false)
        }
        Field::FinishVertex(kind) => {
            if kind == super::StageKind::Vertex {
                return rdna::decide!(P, evaluation, "translation.field.finish_vertex.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.finish_vertex.fail", false)
        }
        Field::ProgramStable { seen, hash, frame } => {
            if !super::code_changed(seen, hash, frame) {
                return rdna::decide!(P, evaluation, "translation.field.program_stable.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.program_stable.fail", false)
        }
        Field::EmptyTable(stood) => {
            if stood.iter().any(|stand| stand.hole == super::cs_refusal::IMAGE_TABLE_EXTENT) {
                return rdna::decide!(P, evaluation, "translation.field.empty_table.pass", true);
            }
            rdna::decide!(P, evaluation, "translation.field.empty_table.fail", false)
        }
    }
}

#[inline(always)]
pub(super) fn adopt_field<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, field: Field<'_>) -> bool {
    let result = check_field(evaluation, field);
    rdna::consume_decision!(P, evaluation, "translation.field.consume", result)
}

#[inline(always)]
pub(super) fn native_field(field: Field<'_>) -> bool {
    adopt_field(&mut Evaluation::off(), field)
}

type FieldRow = (&'static str, &'static str, &'static str, bool);

impl Field<'_> {
    fn catalogue(self) -> (&'static str, &'static [FieldRow]) {
        match self {
            Self::VertexLegacy(..) => ("legacy-stage enable bits and PRIMGEN_EN", &[
                ("vertex_spec", "stage.vertex.legacy", "applicable stage or decoded packet", true),
                ("vertex_spec", "site.4a41153498a7.1", "reader or stage operands available, or the named proof/value domain", true),
                ("vertex_spec", "site.66ec0bdb564b.1", "reached reader or stage decision under the named prerequisites", false),
            ]),
            Self::PixelEnable(..) => ("zero and nonzero decoded program addresses", &[
                ("observe_unprepared", "site.33a0b824ce44.1", "reached reader or stage decision under the named prerequisites", false),
                ("observe_unprepared", "site.107b9798a078.2", "reached reader or stage decision under the named prerequisites", false),
                ("observe_stage_registers", "stage.pixel.enable", "raster draw with pixel stage candidate", true),
                ("observe_stage_registers", "site.1bf537ab6850.1", "reached reader or stage decision under the named prerequisites", false),
                ("observe_stage_registers", "site.6ef8caf1382c.2", "reached reader or stage decision under the named prerequisites", false),
            ]),
            Self::Pin { .. } => ("masked equality and non-equality against each effective folded pin", &[
                ("observe_stage_registers", "stage.interface.pin", "active stage and per-sample mode", true),
            ]),
            Self::Choice { .. } => ("each value of the folded field mask", &[
                ("observe_stage_registers", "stage.interface.choice", "active stage", true),
            ]),
            Self::SampleMode(..) => ("all raster and iteration encodings and both coverage-bit values", &[
                ("pixel_spec_with", "stage.pixel.sample_mode", "applicable stage or decoded packet", true),
                ("pixel_spec_with", "site.d661de2999b5.1", "reached reader or stage decision under the named prerequisites", true),
            ]),
            Self::SamplePosition(..) => ("all four POS_FLOAT_LOCATION encodings on the per-sample route", &[
                ("pixel_spec_with", "stage.pixel.sample_position", "applicable stage or decoded packet", true),
                ("pixel_spec_with", "site.7002fa6227ce.1", "reader or stage operands available, or the named proof/value domain", true),
                ("pixel_spec_with", "site.292cb97c3e04.1", "reached reader or stage decision under the named prerequisites", true),
            ]),
            Self::SampleCoverage(..) => ("both SAMPLE_COVERAGE values on the per-sample route", &[
                ("pixel_spec_with", "stage.pixel.sample_coverage", "applicable stage or decoded packet", true),
                ("pixel_spec_with", "site.8398f5eb52ac.1", "reader or stage operands available, or the named proof/value domain", true),
                ("pixel_spec_with", "site.c419b43ebd47.1", "reached reader or stage decision under the named prerequisites", true),
            ]),
            Self::InputEnable(..) => ("full-word equality versus a differing bit", &[
                ("pixel_spec_with", "stage.pixel.input_enable", "applicable stage or decoded packet", true),
                ("pixel_spec_with", "site.4d092eec2244.1", "reader or stage operands available, or the named proof/value domain", true),
                ("pixel_spec_with", "site.0cd1bb63ccc3.1", "reached reader or stage decision under the named prerequisites", true),
            ]),
            Self::InputCount(..) => ("all 64 NUM_INTERP encodings", &[
                ("observe_stage_registers", "site.302200e8c317.1", "reached reader or stage decision under the named prerequisites", true),
                ("observe_stage_registers", "site.6ef8caf1382c.3", "reached reader or stage decision under the named prerequisites", true),
                ("pixel_spec_with", "stage.pixel.input_count", "applicable stage or decoded packet", true),
                ("pixel_spec_with", "site.ca53407c26c5.1", "reader or stage operands available, or the named proof/value domain", true),
                ("pixel_spec_with", "site.e892b4b39b54.1", "reached reader or stage decision under the named prerequisites", true),
            ]),
            Self::InputBits(..) => ("none or at least one bit in the reserved mask", &[
                ("pixel_spec_with", "stage.pixel.input_bits", "applicable stage or decoded packet", true),
                ("pixel_spec_with", "site.b18165fec6c5.1", "reader or stage operands available, or the named proof/value domain", true),
                ("pixel_spec_with", "site.f30ea49aa576.1", "reached reader or stage decision under the named prerequisites", true),
            ]),
            Self::InputOffset(..) => ("all 64 OFFSET encodings at both FLAT_SHADE values", &[
                ("pixel_spec_with", "stage.pixel.input_offset", "applicable stage or decoded packet", true),
                ("pixel_spec_with", "site.0a65e2fa520a.1", "reader or stage operands available, or the named proof/value domain", true),
                ("pixel_spec_with", "site.e33ec101c200.1", "reached reader or stage decision under the named prerequisites", true),
            ]),
            Self::InputWrap { .. } => ("available or unavailable barycentrics and zero or nonzero native wrap", &[
                ("pixel_spec_with", "stage.pixel.input_wrap", "applicable stage or decoded packet", true),
                ("pixel_spec_with", "site.36a0bdc41c29.1", "reader or stage operands available, or the named proof/value domain", true),
                ("pixel_spec_with", "site.3e7c7c092487.1", "reached reader or stage decision under the named prerequisites", true),
            ]),
            Self::PlanErrors(..) => ("native analysis result for the program and user register count", &[
                ("stage_pre", "site.0888d137f07f.1", "reached reader or stage decision under the named prerequisites", false),
                ("observe_unprepared", "site.41ae13868221.1", "reached reader or stage decision under the named prerequisites", false),
                ("observe_unprepared", "site.107b9798a078.6", "reached reader or stage decision under the named prerequisites", false),
                ("make_plan", "stage.plan", "program and user SGPR count", true),
                ("make_plan", "site.a328b60732e3.1", "reached reader or stage decision under the named prerequisites", false),
                ("make_plan", "site.1dc1b6550a45.3", "reached reader or stage decision under the named prerequisites", false),
            ]),
            Self::PlanBuffers(..) => ("native plan resource kinds", &[
                ("make_plan", "site.cc16e4cd942b.1", "reached reader or stage decision under the named prerequisites", false),
            ]),
            Self::PlanImages(..) => ("native plan resource kinds", &[
                ("make_plan", "site.f6a96e4e43ce.1", "reached reader or stage decision under the named prerequisites", false),
                ("make_plan", "site.1dc1b6550a45.1", "reached reader or stage decision under the named prerequisites", false),
            ]),
            Self::PlanLayouts(..) => ("native MIMG table facts", &[
                ("make_plan", "site.dfe0db6c2345.1", "reached reader or stage decision under the named prerequisites", false),
                ("make_plan", "site.1dc1b6550a45.2", "reached reader or stage decision under the named prerequisites", false),
            ]),
            Self::PlanTable(..) => ("native plan resource kind and table facts", &[
                ("make_plan", "site.2c6dcbcf3097.1", "reached reader or stage decision under the named prerequisites", false),
            ]),
            Self::PlanFormats(..) => ("the native formatted-resource mask", &[
                ("make_plan", "site.62daf0982e2b.1", "reached reader or stage decision under the named prerequisites", false),
            ]),
            Self::ProgramHalves { .. } => ("proof bits for the low and high program address registers", &[
                ("observe_unprepared", "stage.program.address", "stage applicable", true),
                ("observe_unprepared", "site.107b9798a078.1", "reached reader or stage decision under the named prerequisites", false),
                ("observe_stage_registers", "site.46c0302eea49.1", "reached reader or stage decision under the named prerequisites", false),
                ("observe_stage_registers", "site.6ef8caf1382c.1", "reached reader or stage decision under the named prerequisites", false),
            ]),
            Self::UserCount { .. } => ("proof of the stage resource register naming USER_SGPR", &[
                ("observe_unprepared", "site.107b9798a078.5", "reached reader or stage decision under the named prerequisites", false),
            ]),
            Self::UserWord { .. } => ("an individual proof bit in the declared user SGPR block", &[]),
            Self::UserBlock { .. } => ("proof bits of the declared contiguous user SGPR block", &[
                ("observe_unprepared", "site.107b9798a078.7", "reached reader or stage decision under the named prerequisites", false),
            ]),
            Self::SurveySample(..) => ("all three observed sample mode proof states", &[
                ("observe_stage_registers", "site.1ca5613b7342.1", "reached reader or stage decision under the named prerequisites", false),
            ]),
            Self::SurveyBarycentric(..) => ("current device's barycentrics offer", &[
                ("observe_stage_registers", "site.ce30bf9c8bab.1", "reached reader or stage decision under the named prerequisites", false),
            ]),
            Self::StageVertex(..) => ("native vertex and fragment stages", &[
                ("stage_pre", "site.67fafe0f3920.1", "reached reader or stage decision under the named prerequisites", false),
            ]),
            Self::StageFragment(..) => ("native vertex and fragment stages", &[
                ("stage_pre", "site.aec204626de5.1", "reached reader or stage decision under the named prerequisites", false),
            ]),
            Self::FinishVertex(..) => ("native vertex and fragment stages", &[
                ("stage_pre", "site.a3fd7853eda3.1", "reached reader or stage decision under the named prerequisites", false),
            ]),
            Self::ProgramStable { .. } => ("current program digest and first-seen frame boundary", &[
                ("observe_unprepared", "site.1d55d6b1bb0e.1", "reached reader or stage decision under the named prerequisites", false),
            ]),
            Self::EmptyTable(..) => ("stand-in list from the native image table resolver", &[
                ("stage_pre", "site.b4d263650b42.1", "reached reader or stage decision under the named prerequisites", false),
            ]),
        }
    }
}

pub(super) fn trial_field(
    batch: &mut rdna::seal::WitnessBatch, run: rdna::seal::Run, at: At,
    field: Field<'_>, varied: bool,
) -> bool {
    use rdna::seal::{Input, Occurrence, On, Provenance, RowKey};
    let (domain, rows) = field.catalogue();
    let mut adopted = None;
    for &(owner, check, prerequisite, requires_variation) in rows {
        if varied != requires_variation
            || matches!(check, "site.46c0302eea49.1" | "site.6ef8caf1382c.1")
                && matches!(field, Field::ProgramHalves { lo, .. } if lo != super::PS_PGM_LO)
        {
            continue;
        }
        let owner = match owner {
            "observe_stage_registers" => "crates/runtime/src/gpu/native_frame/stagedecode.rs::observe_stage_registers",
            "pixel_spec_with" => "crates/runtime/src/gpu/native_frame/stagedecode.rs::pixel_spec_with",
            "make_plan" => "crates/runtime/src/gpu/native_frame/stagedecode.rs::make_plan",
            "observe_unprepared" => "crates/runtime/src/gpu/native_frame/stagedecode.rs::observe_unprepared",
            "stage_pre" => "crates/runtime/src/gpu/native_frame/stagedecode.rs::stage_pre",
            "vertex_spec" => "crates/runtime/src/gpu/native_frame/stagedecode.rs::vertex_spec",
            _ => unreachable!("unregistered stage field owner"),
        };
        let mut evaluation = Evaluation::<On>::begin(batch, || Input {
            row: RowKey { family: "wiftrans", owner, check, part: "0", prerequisite },
            scenario: "stage_field", class: "native_guard", run,
            occurrence: Occurrence { command: at.cmd(), version: at.submit, generation: at.packet },
            provenance: if varied {
                Provenance::Varied {
                    domain, representative: "stage field representative",
                    preserved: "stage, known register bits and current device offer",
                }
            } else {
                Provenance::Exact { facts: domain }
            },
            device_offer: 0, specialization: "stage_field",
        });
        let result = adopt_field(&mut evaluation, field);
        debug_assert!(adopted.is_none_or(|previous| previous == result));
        adopted = Some(result);
    }
    adopted.unwrap_or_else(|| native_field(field))
}

pub(super) fn replay_field(
    scope: &mut crate::gpu::native_frame::issue::allwhy::what_if::Scope,
    at: At, field: Field<'_>, varied: bool,
) -> bool {
    use crate::gpu::native_frame::issue::allwhy::what_if::{On, Policy};
    match scope.shader_checks.seal_run() {
        Some(run) => trial_field(On::seal_batch(scope), run, at, field, varied),
        None => native_field(field),
    }
}

pub(super) const FIRST_FRAME_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::observe_unprepared",
    check: "stage.program.changed", part: "0", prerequisite: "versioned code",
};

pub(super) const FIRST_FRAME_PREMISE: &str = "the stored program was first seen in this frame";

#[cfg(test)]
pub(super) fn first_frame_trial(
    batch: &mut rdna::seal::WitnessBatch, run: rdna::seal::Run, at: At,
    previous: u64, hash: u64, frame: u64,
) -> bool {
    use rdna::seal::{Input, Occurrence, On, Provenance};
    let mut evaluation = Evaluation::<On>::begin(batch, || Input {
        row: FIRST_FRAME_ROW, scenario: "same_frame",
        class: if previous == hash { "same_digest" } else { "changed_digest" }, run,
        occurrence: Occurrence { command: at.cmd(), version: at.submit, generation: at.packet },
        provenance: Provenance::Premise {
            missing: FIRST_FRAME_PREMISE,
            preserved: "old and current program digests and the current frame",
        },
        device_offer: 0, specialization: "stage_program_version",
    });
    let mut book = super::Book { frame, ..super::Book::default() };
    let addr = 0x100;
    book.note_code(addr, previous).unwrap();
    book.note_code_with(addr, hash, &mut evaluation).is_ok()
}
