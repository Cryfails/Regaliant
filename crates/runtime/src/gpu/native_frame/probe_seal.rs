//! Read a private invocation's marker after the probe fence.

use super::compute::At;
use rdna::seal::{Evaluation, EvaluationPolicy, Input, Occurrence, On, Provenance, RowKey, Run, WitnessBatch};

fn check_probe_slot<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, hits: u32, value: u32,
) -> Option<u32> {
    // The private SPIR-V writes the observed value only when the selected
    // instruction actually executes (RDNA translate's private probe ABI).
    if hits == 0 {
        return rdna::decide!(P, evaluation, "translation.probe.slot.skipped", None);
    }
    rdna::decide!(P, evaluation, "translation.probe.slot.reached", Some(value))
}

pub(super) fn adopt_probe_slot<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, hits: u32, value: u32,
) -> Option<u32> {
    let result = check_probe_slot(evaluation, hits, value);
    rdna::consume_decision!(P, evaluation, "translation.probe.slot.consume", result)
}

pub(super) fn observed_probe_slot(batch: &mut WitnessBatch, run: Run, at: At, hits: u32, value: u32) -> Option<u32> {
    let mut evaluation = Evaluation::<On>::begin(batch, || Input {
        row: RowKey {
            family: "wiftrans",
            owner: "crates/runtime/src/gpu/native_frame/issue/allwhy/what_if/shader_probe.rs::dispatch",
            check: "shader.probe", part: "0",
            prerequisite: "missing indirect count and proved private shader envelope",
        },
        scenario: "private_dispatch_launch", class: "fenced_invocation", run,
        occurrence: Occurrence { command: at.cmd(), version: at.submit, generation: at.packet },
        provenance: Provenance::Varied {
            domain: "bounded indirect count candidates and reached or skipped selected instruction",
            representative: "private fenced invocation",
            preserved: "dispatch specialization and held operands",
        },
        device_offer: 0, specialization: "private_compute_probe",
    });
    adopt_probe_slot(&mut evaluation, hits, value)
}
