//! The native SPIR-V result consumed by stage preparation and replay trials.

use super::{compute::At, Output, Plan, Spec};
use crate::gpu::offer_modes::Modes;
use rdna::{Inst, translate::what_if::Visit};
use rdna::seal::{Evaluation, EvaluationPolicy, Input, Occurrence, On, Provenance, RowKey, Run, WitnessBatch};

#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame) struct Inputs<'a> {
    pub modes: &'a Modes,
    pub code: &'a [Inst],
    pub plan: &'a Plan,
    pub spec: &'a Spec,
}

#[inline(always)]
fn check_lowering<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, lower: impl FnOnce() -> Result<Output, String>,
    branch: impl FnOnce(&'static str),
) -> Result<Output, String> {
    match lower() {
        Ok(module) => {
            branch("translation.stage.lowering.module");
            rdna::decide!(P, evaluation, "translation.stage.lowering.module", Ok(module))
        }
        Err(reason) => {
            branch("translation.stage.lowering.refusal");
            rdna::decide!(P, evaluation, "translation.stage.lowering.refusal", Err(reason))
        }
    }
}

#[inline(always)]
pub(in crate::gpu::native_frame) fn adopt_lowering<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, inputs: Inputs<'_>, replay: Option<impl FnMut(Visit)>,
    branch: impl FnOnce(&'static str),
) -> Result<Output, String> {
    let Inputs { modes, code, plan, spec } = inputs;
    adopt_lowering_with(evaluation, || match replay {
        Some(visit) => modes.translate_replay_observed(code, plan, spec, visit),
        None => modes.translate(code, plan, spec),
    }, branch)
}

#[inline(always)]
pub(super) fn adopt_lowering_with<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, lower: impl FnOnce() -> Result<Output, String>,
    branch: impl FnOnce(&'static str),
) -> Result<Output, String> {
    let result = check_lowering(evaluation, lower, branch);
    rdna::consume_decision!(P, evaluation, "translation.stage.lowering.consume", result)
}

pub(super) fn observed_lowering(
    batch: &mut WitnessBatch, run: Run, at: At, inputs: Inputs<'_>, replay: impl FnMut(Visit),
) -> Result<Output, String> {
    let mut evaluation = Evaluation::<On>::begin(batch, || Input {
        row: RowKey {
            family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::stage_post",
            check: "shader.translation.output", part: "0", prerequisite: "proved stage specialization and resource forms",
        },
        scenario: "stage_specialization", class: "native_lowering", run,
        occurrence: Occurrence { command: at.cmd(), version: at.submit, generation: at.packet },
        provenance: Provenance::Premise {
            missing: "the native stage selects this proved register specialization",
            preserved: "program bytes, resource forms, device offer and stage",
        },
        device_offer: 0, specialization: "native_stage_lowering",
    });
    adopt_lowering(&mut evaluation, inputs, Some(replay), |_| {})
}
