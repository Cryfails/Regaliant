//! The native stage's offered-module admission and its replay witness.

use super::{Plan, Refuse, StageKind, failed, offer_refusal};
use crate::gpu::{native_frame::compute::At, offer::Offer};
use rdna::seal::{Evaluation, EvaluationPolicy, Input, Occurrence, Off, On, Provenance, RowKey, Run, WitnessBatch};
use std::hash::{Hash, Hasher};

const ROW: RowKey<'static> = RowKey {
    family: "wiftrans",
    owner: "crates/runtime/src/gpu/native_frame/stagedecode.rs::translation",
    check: "shader.translation.device_offer",
    part: "0",
    prerequisite: "emitted module",
};

#[inline]
fn check_offer<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, spirv: &[u32], stage: StageKind, plan: &Plan,
    shader: Option<&Offer>, physical: impl FnOnce() -> Option<&'a Offer>,
) -> Result<(), Refuse> {
    if let Some(refused) = shader.and_then(|offer| offer_refusal(offer, spirv)) {
        return rdna::decide!(P, evaluation, "translation.stage.offer.capability_refusal", Err(refused));
    }
    if let Some(name) = physical().and_then(|offer| offer.stage_stores_refusal(
        stage == StageKind::Vertex, stage == StageKind::Fragment,
        plan.resources.iter().any(|resource| resource.written),
    )) {
        return rdna::decide!(P, evaluation, "translation.stage.offer.storage_refusal", Err(failed(name)));
    }
    rdna::decide!(P, evaluation, "translation.stage.offer.accept", Ok(()))
}

#[inline]
fn adopt_offer<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, spirv: &[u32], stage: StageKind, plan: &Plan,
    shader: Option<&Offer>, physical: impl FnOnce() -> Option<&'a Offer>,
) -> Result<(), Refuse> {
    let result = check_offer(evaluation, spirv, stage, plan, shader, physical);
    rdna::consume_decision!(P, evaluation, "translation.stage.offer.consume", result)
}

#[inline]
pub(super) fn off<'a>(
    spirv: &[u32], stage: StageKind, plan: &Plan,
    shader: Option<&Offer>, physical: impl FnOnce() -> Option<&'a Offer>,
) -> Result<(), Refuse> {
    let mut state = ();
    let mut evaluation = Evaluation::<Off>::begin(&mut state, || unreachable!());
    adopt_offer(&mut evaluation, spirv, stage, plan, shader, physical)
}

pub(super) fn observed(
    spirv: &[u32], stage: StageKind, plan: &Plan, shader: &Offer, physical: &Offer,
    batch: &mut WitnessBatch, run: Run, at: At,
) -> Result<(), Refuse> {
    let mut evaluation = Evaluation::<On>::begin(batch, || {
        let mut offer = std::collections::hash_map::DefaultHasher::new();
        shader.shader_capability_key().hash(&mut offer);
        physical.stage_stores_refusal(true, false, true).hash(&mut offer);
        physical.stage_stores_refusal(false, true, true).hash(&mut offer);
        Input {
            row: ROW, scenario: "translated_module", class: "module_and_device_report",
            occurrence: Occurrence { command: at.cmd(), version: at.submit, generation: at.packet },
            run, provenance: Provenance::Exact { facts: "emitted SPIR-V, native analysis and enabled Vulkan offer" },
            device_offer: offer.finish(),
            specialization: match stage { StageKind::Vertex => "vertex", StageKind::Fragment => "fragment", StageKind::Compute => "compute", StageKind::MeshGs(_) => "mesh_gs", StageKind::TessEval => "tess_eval" },
        }
    });
    adopt_offer(&mut evaluation, spirv, stage, plan, Some(shader), || Some(physical))
}

#[cfg(test)]
pub(crate) fn device_offer_seal_fixtures() -> WitnessBatch {
    use crate::gpu::offer::Report;
    use rdna::translate::{ResSpec, SgFrame, Spec, translate_for_stage};

    // A native raw-buffer store (RDNA2 ISA Table 99, BUFFER_STORE_DWORD).
    let code = rdna::decode_native_program(&[(0x38 << 26) | (28 << 18), 0x8000_0000, 0xbf81_0000]).unwrap();
    let plan = rdna::analysis::analyze_native(&code, 4, 0, &Default::default());
    assert!(plan.resources.iter().any(|resource| resource.written));
    let mut batch = WitnessBatch::default();
    for stage in [StageKind::Vertex, StageKind::Fragment, StageKind::Compute] {
        let spec = Spec {
            stage, user_sgprs: 4, cs_local_size: [1; 3],
            resources: vec![ResSpec::Buffer { format: 0, dst_sel: 0xfac }],
            ..super::common_spec_of(&super::DeviceFacts::default(), stage)
        };
        let module = translate_for_stage(&code, &plan, &spec, SgFrame::Exact32, 32, false).unwrap().spirv;
        for (capability, stores) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut report = Report::everything();
            report.features.shader_int64 = capability;
            report.features.vertex_pipeline_stores_and_atomics = stores;
            report.features.fragment_stores_and_atomics = stores;
            let offer = Offer::from_report(report);
            let at = At { queue: 0, submit: 0, seq: 1, packet: 0 };
            let result = observed(&module, stage, &plan, &offer, &offer, &mut batch, Run::Fixture, at);
            let want = if !capability { Some("capability_not_offered(Int64)") }
                else if !stores && stage != StageKind::Compute { Some("stage_stores_not_offered") } else { None };
            assert_eq!(result.err().map(|r| r.detail), want);
            assert_eq!(off(&module, stage, &plan, Some(&offer), || Some(&offer)).err().map(|r| r.detail), want);
        }
    }
    batch
}

#[cfg(test)]
#[test]
fn shader_device_offer_seal() {
    let batch = device_offer_seal_fixtures();
    let catalogue = crate::seal_audit::catalogues::Catalogue::in_tree(crate::seal_audit::catalogues::runtime_path(), "wiftrans").unwrap();
    let rows = catalogue.catalogue_rows().unwrap().into_iter().filter(|row| row.key == ROW);
    let bindings: Vec<_> = catalogue.entries().unwrap().into_iter().filter(|entry| entry.row == ROW).collect();
    assert_eq!(bindings.len(), 3);
    let audit = crate::seal_audit::verify(rows, &bindings, [&batch], crate::seal_audit::AuditMode::UNIT, &Default::default()).unwrap();
    assert_eq!(audit.gap_rows(), 0, "{}", audit.report());
}
