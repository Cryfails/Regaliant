//! Native stage results adopted by the stage decoder and its replay consumer.

use super::{Arc, Code, Facts, Lookup, Pin, Choice, Planned, Refuse, Regs, ResSpec, SgprBlock, Spec, StageObject, targets::PopsForm};
use rdna::translate::{MimgFacts, fmtplan::FormatPlan};
use crate::gpu::native_frame::{compute::At, issue::allwhy::what_if::{On, Policy, Scope}};
use rdna::seal::{Evaluation, EvaluationPolicy, Input, Occurrence, Provenance, RowKey, Run, WitnessBatch};

#[inline(always)]
pub(super) fn adopt_interface<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, regs: &Regs, pins: &[Pin], choices: &[Choice], free: &[(u32, u32)]) -> Option<&'static str> {
    let result = super::decide_interface(evaluation, regs, pins, choices, free);
    rdna::consume_decision!(P, evaluation, "translation.stage.interface.consume", result)
}

#[inline(always)]
fn check_registration<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, object: StageObject) -> Option<&'static str> {
    match object {
        StageObject::Hole(name) => rdna::decide!(P, evaluation, "translation.stage.registration.refused", Some(name)),
        StageObject::Absent | StageObject::Found { .. } => rdna::decide!(P, evaluation, "translation.stage.registration.accepted", None),
    }
}

#[inline(always)]
pub(super) fn adopt_registration<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, object: StageObject) -> Option<&'static str> {
    let result = check_registration(evaluation, object);
    rdna::consume_decision!(P, evaluation, "translation.stage.registration.consume", result)
}

#[inline(always)]
fn check_object<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, objects: &dyn super::StageObjects, addr: u64,
    extra: Option<&dyn super::Arena>,
) -> Option<(StageObject, Lookup)> {
    let object = match extra {
        Some(extra) => objects.inspect_replay(addr, extra),
        None => objects.inspect(addr),
    };
    match object {
        Some(object) => rdna::decide!(P, evaluation, "translation.stage.object.available", Some(object)),
        None => rdna::decide!(P, evaluation, "translation.stage.object.unavailable", None),
    }
}

#[inline(always)]
pub(super) fn adopt_object<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, objects: &dyn super::StageObjects, addr: u64,
    extra: Option<&dyn super::Arena>,
) -> Option<(StageObject, Lookup)> {
    let result = check_object(evaluation, objects, addr, extra);
    rdna::consume_decision!(P, evaluation, "translation.stage.object.consume", result)
}

#[inline(always)]
fn check_program<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, result: Result<Arc<Code>, Refuse>) -> Result<Arc<Code>, Refuse> {
    match result {
        Ok(code) => rdna::decide!(P, evaluation, "translation.stage.program.decoded", Ok(code)),
        Err(reason) => rdna::decide!(P, evaluation, "translation.stage.program.refused", Err(reason)),
    }
}

#[inline(always)]
pub(super) fn adopt_program<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, result: Result<Arc<Code>, Refuse>) -> Result<Arc<Code>, Refuse> {
    let result = check_program(evaluation, result);
    rdna::consume_decision!(P, evaluation, "translation.stage.program.consume", result)
}

#[inline(always)]
pub(super) fn adopt_pops_form<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, word: u32, interlock: bool) -> Result<PopsForm, &'static str> {
    let result = super::targets::decide_pops_form(evaluation, word, interlock);
    rdna::consume_decision!(P, evaluation, "translation.stage.pops_form.consume", result)
}

#[inline(always)]
fn check_mrt_class<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, info: u32) -> u8 {
    match (info >> 8) & 7 {
        4 => rdna::decide!(P, evaluation, "translation.stage.mrt_class.uint", 2),
        5 => rdna::decide!(P, evaluation, "translation.stage.mrt_class.route_sint", 1),
        _ => rdna::decide!(P, evaluation, "translation.stage.mrt_class.float", 0),
    }
}

#[inline(always)]
pub(super) fn adopt_mrt_class<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, info: u32) -> u8 {
    let result = check_mrt_class(evaluation, info);
    rdna::consume_decision!(P, evaluation, "translation.stage.mrt_class.consume", result)
}

#[inline(always)]
fn check_format<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, plan: &'a Planned) -> Result<&'a FormatPlan, &'static str> {
    match plan.fmt.as_deref().map_err(|name| *name) {
        Ok(value) => rdna::decide!(P, evaluation, "translation.stage.format.accepted", Ok(value)),
        Err(reason) => rdna::decide!(P, evaluation, "translation.stage.format.refused", Err(reason)),
    }
}

#[inline(always)]
pub(super) fn adopt_format<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, plan: &'a Planned) -> Result<&'a FormatPlan, &'static str> {
    let result = check_format(evaluation, plan);
    rdna::consume_decision!(P, evaluation, "translation.stage.format.consume", result)
}

#[inline(always)]
fn check_format_plan<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, insts: &[rdna::Inst], plan: &super::Plan, vertex: bool,
) -> Result<FormatPlan, &'static str> {
    match rdna::translate::fmtplan::format_plan(insts, plan, vertex) {
        Ok(format) => rdna::decide!(P, evaluation, "translation.stage.make_format.accepted", Ok(format)),
        Err(reason) => rdna::decide!(P, evaluation, "translation.stage.make_format.refused", Err(reason)),
    }
}

#[inline(always)]
pub(super) fn adopt_format_plan<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, insts: &[rdna::Inst], plan: &super::Plan, vertex: bool,
) -> Result<FormatPlan, &'static str> {
    let result = check_format_plan(evaluation, insts, plan, vertex);
    rdna::consume_decision!(P, evaluation, "translation.stage.make_format.consume", result)
}

#[inline(always)]
fn check_payload<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, resolved: Result<SgprBlock, Refuse>) -> Result<SgprBlock, Refuse> {
    match resolved {
        Ok(value) => rdna::decide!(P, evaluation, "translation.stage.payload.accepted", Ok(value)),
        Err(reason) => rdna::decide!(P, evaluation, "translation.stage.payload.refused", Err(reason)),
    }
}

#[inline(always)]
pub(super) fn adopt_payload<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, resolved: Result<SgprBlock, Refuse>,
    select: impl FnOnce(&Result<SgprBlock, Refuse>) -> (Option<Result<SgprBlock, Refuse>>, bool),
) -> (Result<SgprBlock, Refuse>, bool) {
    let result = check_payload(evaluation, resolved);
    let (replacement, exact) = select(&result);
    if let Some(replacement) = replacement {
        return (replacement, true);
    }
    if P::SEALED_EVALUATION && !exact {
        return (result, false);
    }
    (consume_payload(evaluation, result), false)
}

#[inline(always)]
fn consume_payload<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, result: Result<SgprBlock, Refuse>,
) -> Result<SgprBlock, Refuse> {
    rdna::consume_decision!(P, evaluation, "translation.stage.payload.consume", result)
}

#[inline(always)]
fn check_resource_spec<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, planned: &Planned, facts: &Facts, spec: &mut Spec) -> Result<(), &'static str> {
    match super::native_specs(planned, facts, spec) {
        Ok(value) => rdna::decide!(P, evaluation, "translation.stage.resource_spec.accepted", Ok(value)),
        Err(reason) => rdna::decide!(P, evaluation, "translation.stage.resource_spec.refused", Err(reason)),
    }
}

#[inline(always)]
pub(super) fn adopt_resource_spec<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, planned: &Planned, facts: &Facts, spec: &mut Spec) -> Result<(), &'static str> {
    let result = check_resource_spec(evaluation, planned, facts, spec);
    rdna::consume_decision!(P, evaluation, "translation.stage.resource_spec.consume", result)
}

#[inline(always)]
fn check_image_form<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, resources: &mut [ResSpec], images: &[(usize, MimgFacts)], compared: u64, watch: impl super::Watch) -> Result<(), &'static str> {
    match super::one_form_images_watched(resources, images, compared, watch) {
        Ok(value) => rdna::decide!(P, evaluation, "translation.stage.image_form.accepted", Ok(value)),
        Err(reason) => rdna::decide!(P, evaluation, "translation.stage.image_form.refused", Err(reason)),
    }
}

#[inline(always)]
pub(super) fn adopt_image_form<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, resources: &mut [ResSpec], images: &[(usize, MimgFacts)], compared: u64) -> Result<(), &'static str> {
    adopt_image_form_with(evaluation, resources, images, compared, ())
}

#[inline(always)]
pub(super) fn adopt_image_form_with<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, resources: &mut [ResSpec], images: &[(usize, MimgFacts)], compared: u64, watch: impl super::Watch) -> Result<(), &'static str> {
    let result = check_image_form(evaluation, resources, images, compared, watch);
    rdna::consume_decision!(P, evaluation, "translation.stage.image_form.consume", result)
}

#[inline(always)]
fn check_survey_mode<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, regs: &Regs) -> Option<bool> {
    use super::super::msaa;
    let mode = match regs.proven_addr(0x28be0).then(|| msaa::log2_samples(regs)) {
        Some(Ok(0) | Err(_)) => Some(false),
        Some(Ok(_)) => regs.proven_addr(0x28804).then(|| (super::targets::ctx(regs, 0x28804) >> 4) & 7 != 0),
        None => None,
    };
    match mode {
        Some(true) => rdna::decide!(P, evaluation, "translation.stage.survey_mode.per_sample", Some(true)),
        Some(false) => rdna::decide!(P, evaluation, "translation.stage.survey_mode.single", Some(false)),
        None => rdna::decide!(P, evaluation, "translation.stage.survey_mode.unproved", None),
    }
}

#[inline(always)]
pub(super) fn adopt_survey_mode<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, regs: &Regs) -> Option<bool> {
    let result = check_survey_mode(evaluation, regs);
    rdna::consume_decision!(P, evaluation, "translation.stage.survey_mode.consume", result)
}

#[inline(always)]
fn check_survey_wrap<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, word: u32, reserved: u32) -> Option<u32> {
    use super::field_seal::{Field, native_field};
    let word = (native_field(Field::InputBits(word, reserved)) && native_field(Field::InputOffset(word))).then_some(word);
    match word {
        Some(word) => rdna::decide!(P, evaluation, "translation.stage.survey_wrap.valid", Some(word)),
        None => rdna::decide!(P, evaluation, "translation.stage.survey_wrap.invalid", None),
    }
}

#[inline(always)]
pub(super) fn adopt_survey_wrap<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, word: u32, reserved: u32) -> Option<u32> {
    let result = check_survey_wrap(evaluation, word, reserved);
    rdna::consume_decision!(P, evaluation, "translation.stage.survey_wrap.consume", result)
}

#[inline(always)]
fn check_decode_cache<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, cache: &'a super::HashMap<u64, Arc<Code>>, hash: u64, words: &[u32]) -> Option<&'a Arc<Code>> {
    match cache.get(&hash).filter(|known| known.words == words) {
        Some(code) => rdna::decide!(P, evaluation, "translation.stage.decode_cache.hit", Some(code)),
        None => rdna::decide!(P, evaluation, "translation.stage.decode_cache.miss", None),
    }
}

#[inline(always)]
pub(super) fn adopt_decode_cache<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, cache: &'a super::HashMap<u64, Arc<Code>>, hash: u64, words: &[u32]) -> Option<&'a Arc<Code>> {
    let result = check_decode_cache(evaluation, cache, hash, words);
    rdna::consume_decision!(P, evaluation, "translation.stage.decode_cache.consume", result)
}

pub(super) fn scenario<R>(
    batch: &mut WitnessBatch, run: Run, at: At, row: RowKey<'static>, provenance: Provenance,
    adopt: impl FnOnce(&mut Evaluation<'_, On>) -> R,
) -> R {
    let mut evaluation = Evaluation::<On>::begin(batch, || Input {
        row, scenario: "stage_native_result", class: "deciding_result", run,
        occurrence: Occurrence { command: at.cmd(), version: at.submit, generation: at.packet },
        provenance, device_offer: 0, specialization: "stage_decision",
    });
    adopt(&mut evaluation)
}

pub(super) fn replay<R>(
    scope: &mut Scope, at: At, varied: bool, keys: &[RowKey<'static>],
    mut adopt: impl FnMut(&mut Evaluation<'_, On>) -> R,
    off: impl FnOnce() -> R,
) -> R {
    let Some(run) = scope.shader_checks.seal_run() else { return off(); };
    let mut result = None;
    let batch = On::seal_batch(scope);
    for &key in keys {
        let provenance = if varied {
            Provenance::Varied {
                domain: "native stage operands under the row's stated prerequisite",
                representative: "the replay's covering stage operand representative",
                preserved: "held shader bytes, register fields and current device offer",
            }
        } else {
            Provenance::Exact { facts: "command-time native stage operands" }
        };
        result = Some(scenario(batch, run, at, key, provenance, &mut adopt));
    }
    result.unwrap_or_else(off)
}

pub(super) fn replay_one<R>(
    scope: &mut Scope, at: At, key: RowKey<'static>,
    adopt: impl FnOnce(&mut Evaluation<'_, On>) -> R,
) -> Option<R> {
    let run = scope.shader_checks.seal_run()?;
    Some(scenario(On::seal_batch(scope), run, at, key,
        Provenance::Exact { facts: "command-time native stage operands" }, adopt))
}

pub(super) const INTERFACE_E: &[RowKey<'static>] = &[
    RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::vertex_spec", check: "site.4c6266e028f1.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
    RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::vertex_spec", check: "site.c95f8de7e236.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
    RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::pixel_spec_with", check: "site.37346a6d50c8.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
];

pub(super) const REGISTRATION_E: &[RowKey<'static>] = &[
    RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::observe_unprepared", check: "stage.program.registration", part: "0", prerequisite: "both program address halves proved" },
    RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::observe_unprepared", check: "site.7b82e1ea889f.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
];

pub(super) const OBJECT_E: &[RowKey<'static>] = &[
    RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::observe_unprepared", check: "site.db38f6822cc3.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
    RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::observe_unprepared", check: "site.107b9798a078.3", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
];

pub(super) const PROGRAM_E: &[RowKey<'static>] = &[
    RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::stage_pre", check: "site.0ad7a1c40140.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
    RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::observe_unprepared", check: "site.aab03c0340d9.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
    RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::observe_unprepared", check: "site.107b9798a078.4", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
];

pub(super) const VERTEX_OUTPUT_V: &[RowKey<'static>] = &[
    RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::stage_pre", check: "stage.vertex.output", part: "0", prerequisite: "known vertex program and output-control register" },
];
pub(super) const VERTEX_OUTPUT_E: &[RowKey<'static>] = &[
    RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::stage_pre", check: "site.a5aeb80fe119.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
    RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::observe_unprepared", check: "site.2eb979c4be29.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
];

pub(super) const POPS_FORM_V: &[RowKey<'static>] = &[
    RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::pixel_spec_with", check: "site.c94506ca2482.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
];

pub(super) const MRT_CLASS_E: &[RowKey<'static>] = &[
    RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::pixel_spec_with", check: "site.7f9e0e3a691a.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
];

const MRT_SLOTS: [&str; 8] = ["slot_0", "slot_1", "slot_2", "slot_3", "slot_4", "slot_5", "slot_6", "slot_7"];

pub(super) fn mrt_class_trial(
    batch: &mut WitnessBatch, run: Run, at: At, slot: u8, info: u32,
) -> u8 {
    let mut evaluation = Evaluation::<On>::begin(batch, || Input {
        row: MRT_CLASS_E[0], scenario: "stage_native_result", class: MRT_SLOTS[usize::from(slot)], run,
        occurrence: Occurrence { command: at.cmd(), version: at.submit, generation: at.packet },
        provenance: Provenance::Exact { facts: "CB_COLOR_INFO for the selected MRT slot" },
        device_offer: 0, specialization: "pixel_mrt_class",
    });
    adopt_mrt_class(&mut evaluation, info)
}

pub(super) fn replay_mrt_class(scope: &mut Scope, at: At, slot: u8, info: u32) -> u8 {
    match scope.shader_checks.seal_run() {
        Some(run) => mrt_class_trial(On::seal_batch(scope), run, at, slot, info),
        None => super::native_mrt_class(info),
    }
}

pub(super) const FORMAT_E: &[RowKey<'static>] = &[
    RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::observe_unprepared", check: "site.8fb6a63f63b4.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
];

pub(super) const FORMAT_V: &[RowKey<'static>] = &[
    RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::make_plan", check: "stage.plan.format", part: "0", prerequisite: "known plan; format resource use" },
];

pub(super) const PAYLOAD_E: &[RowKey<'static>] = &[
    RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::stage_post", check: "site.011f09ed1c94.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
];

pub(super) const RESOURCE_SPEC_E: &[RowKey<'static>] = &[
    RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::stage_pre", check: "site.d5f72c6890f1.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
];

pub(super) const IMAGE_FORM_E: &[RowKey<'static>] = &[
    RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::stage_pre", check: "site.d7bfeb832f9f.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
];

pub(super) const SURVEY_MODE_V: &[RowKey<'static>] = &[
    RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::observe_stage_registers", check: "site.75aa0ca0eaba.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
];

pub(super) const SURVEY_WRAP_E: &[RowKey<'static>] = &[
    RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::observe_stage_registers", check: "site.5e6155cb608f.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
];

pub(super) const DECODE_CACHE_E: &[RowKey<'static>] = &[
    RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::observe_unprepared", check: "site.2b49ed1e7fe5.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
];
