//! Captured translation operands and the corresponding sealed return arms.

use crate::gpu::native_frame::compute::At;
use crate::gpu::native_frame::issue::seam::GraphicsKey;
use crate::gpu::native_frame::stagedecode::StageTranslationConsumer;
use rdna::seal::{
    Estimate, Evaluation, Input, Occurrence, On, Outcome, PartitionVisit, Provenance, Run, Shadows,
    SurveyVisit, WitnessBatch, registry,
};
use rdna::translate::what_if::{NativeEmissionMode, Verdict, Visit};
use rdna::translate::{self, emission_seal::TranslationDecision};
use std::{
    collections::{HashMap, HashSet},
    fmt::Write,
    hash::{DefaultHasher, Hash, Hasher},
    sync::OnceLock,
};

fn entries() -> &'static HashMap<&'static str, Vec<registry::Entry<'static>>> {
    static ENTRIES: OnceLock<HashMap<&'static str, Vec<registry::Entry<'static>>>> =
        OnceLock::new();
    ENTRIES.get_or_init(|| {
        let mut by_check = HashMap::<_, Vec<_>>::new();
        for entry in registry::parse("wiftrans", include_str!("../catalogue/wiftrans.seal.tsv"))
            .expect("the build checked the translation crosswalk")
        {
            by_check.entry(entry.row.check).or_default().push(entry);
        }
        by_check
    })
}

fn owned_entry(check: &str) -> Option<&'static registry::Entry<'static>> {
    entries().get(check)?.iter().find(|entry| {
        let predicate = entry.binding.predicate;
        predicate.starts_with("pops.")
            || predicate.starts_with("lod.")
            || predicate.starts_with("emit.")
    })
}

#[derive(Default)]
pub(super) struct ShadowReports {
    seen: HashSet<(&'static str, &'static str, Option<bool>)>,
    values: Shadows,
}

impl ShadowReports {
    pub(super) fn record(&mut self, visit: Visit) -> bool {
        let Some(entry) = owned_entry(visit.site.id) else {
            return false;
        };
        match visit.verdict {
            Verdict::NativeEmission(check) => match check.mode() {
                NativeEmissionMode::AssumeProof { pass, proof, .. } => {
                    let premises = check
                        .prerequisites()
                        .into_iter()
                        .flatten()
                        .last()
                        .unwrap_or(proof);
                    if self.seen.insert((visit.site.id, premises, Some(pass))) {
                        let outcome = if pass { Outcome::Pass } else { Outcome::Fail };
                        self.values.estimate(Estimate {
                            row: entry.row,
                            outcome,
                            premises,
                        });
                    }
                }
                NativeEmissionMode::Encodings { domain, .. } => {
                    self.partition(entry, domain.fields);
                }
            },
            Verdict::Projected(domain) => self.partition(entry, domain.fields),
            Verdict::NotApplicable(_) | Verdict::Residual(_) => return false,
            _ => {
                let operand = "diagnostic visit to the shader operand";
                if self.seen.insert((visit.site.id, operand, None)) {
                    self.values.survey(SurveyVisit {
                        row: entry.row,
                        operand,
                    });
                }
            }
        }
        true
    }

    fn partition(&mut self, entry: &registry::Entry<'static>, class: &'static str) {
        if self.seen.insert((entry.row.check, class, None)) {
            self.values.partition(PartitionVisit {
                row: entry.row,
                class,
                kind: "encoding",
            });
        }
    }

    pub(super) fn report(&self, text: &mut String) {
        for visit in self.values.surveys() {
            let _ = writeln!(
                text,
                "shader_survey={} operand={:?}",
                visit.row.check, visit.operand
            );
        }
        for visit in self.values.estimates() {
            let _ = writeln!(
                text,
                "shader_estimate={} outcome={:?} premises={:?}",
                visit.row.check, visit.outcome, visit.premises
            );
        }
        for visit in self.values.partitions() {
            let _ = writeln!(
                text,
                "shader_partition={} kind={} class={:?}",
                visit.row.check, visit.kind, visit.class
            );
        }
    }
}

fn observed(
    capture: Option<u64>,
    at: At,
    part: u8,
    check: &str,
    version: u64,
    device_offer: u64,
    specialization: &'static str,
) -> Input {
    let row = entries()
        .get(check)
        .expect("the translation check has a seal crosswalk entry")[0]
        .row;
    Input {
        row,
        scenario: "captured",
        class: match part {
            0 => "vertex",
            1 => "pixel",
            2 => "compute",
            _ => "stage",
        },
        occurrence: Occurrence {
            command: at.cmd(),
            version,
            generation: at.submit,
        },
        run: capture.map_or(Run::Fixture, |capture| Run::Replay { capture }),
        provenance: Provenance::Exact {
            facts: "captured native shader and selected specialization",
        },
        device_offer,
        specialization,
    }
}

pub(crate) fn delivery(
    scope: &mut super::Scope,
    at: At,
    key: &GraphicsKey,
    shader: ash::vk::ShaderEXT,
    required: u32,
    control: u32,
) -> Result<(), &'static str> {
    let Some(program) = key.pixel else {
        return translate::pops::check_delivery(required, control);
    };
    let capture = scope.sealed_capture;
    let offer = crate::gpu::offer_modes::current().digest_bits();
    let mut batch = WitnessBatch::default();
    let mut evaluation = Evaluation::<On>::begin(&mut batch, || {
        observed(
            capture,
            at,
            1,
            "site.f41b53c0c61c.1",
            u64::from(required) << 32 | u64::from(control),
            offer,
            "draw's adopted native POPS requirement and PA_SC_SHADER_CONTROL",
        )
    });
    let result = translate::pops::check_delivery_evaluated(&mut evaluation, required, control);
    drop(evaluation);
    scope.sealed_translations.push(Adopted {
        program,
        specialization: digest((key, shader, required, offer)),
        result: digest(result),
        batch,
    });
    result
}

/// A translation and its receipts are moved together. A consumer cannot
/// publish the receipts against a different program, spec, or result.
pub(crate) struct Candidate {
    program: u64,
    specialization: u64,
    result: translate::R<translate::Output>,
    batch: WitnessBatch,
}

pub(crate) struct Adopted {
    program: u64,
    specialization: u64,
    result: u64,
    batch: WitnessBatch,
}

fn digest(value: impl Hash) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

impl Candidate {
    /// The native stage consumer validates successful modules before adopting
    /// them. An exact lowering refusal is itself the adopted result.
    pub(crate) fn adopt<E>(
        self,
        _: StageTranslationConsumer,
        adopted: &mut Vec<Adopted>,
        accept: impl FnOnce(&translate::Output) -> Result<(), E>,
    ) -> Result<translate::R<translate::Output>, E> {
        if let Ok(output) = &self.result {
            accept(output)?;
        }
        if self.batch.events().next().is_some() {
            let result = digest(&self.result);
            adopted.push(Adopted {
                program: self.program,
                specialization: self.specialization,
                result,
                batch: self.batch,
            });
        }
        Ok(self.result)
    }
}

pub(crate) fn lower(
    capture: Option<u64>,
    at: At,
    part: u8,
    program: u64,
    code: &[rdna::Inst],
    plan: &rdna::analysis::Plan,
    spec: &translate::Spec,
    specialization: &'static str,
) -> Candidate {
    use translate::what_if::pops_checks::{LOD_OFFSET, LOD_TABLE_WRITES};
    let modes = crate::gpu::offer_modes::current();
    let flags = match spec.stage {
        translate::Stage::Vertex => ash::vk::ShaderStageFlags::VERTEX,
        translate::Stage::Fragment => ash::vk::ShaderStageFlags::FRAGMENT,
        translate::Stage::Compute => ash::vk::ShaderStageFlags::COMPUTE,
    };
    let offer = modes.digest_bits();
    let frame = modes.frame(flags);
    let lanes = modes.stage_lanes(flags);
    let mut batch = WitnessBatch::default();
    let result = translate::emission_seal::translate(
        code,
        plan,
        spec,
        frame,
        lanes,
        modes.pops_memory_model,
        &mut batch,
        |decision| {
            let (check, version) = match decision {
                TranslationDecision::AdmitLodTable(index) => (LOD_TABLE_WRITES.id, index as u64),
                TranslationDecision::LodTableOffset {
                    instruction_pc,
                    load_pc,
                } => (
                    LOD_OFFSET.id,
                    u64::from(instruction_pc) << 32 | u64::from(load_pc),
                ),
                TranslationDecision::Emission { row, operand, .. }
                | TranslationDecision::Pops { row, operand, .. } => (row, operand),
            };
            observed(capture, at, part, check, version, offer, specialization)
        },
    );
    Candidate {
        program,
        specialization: digest((spec, offer, frame, lanes)),
        result,
        batch,
    }
}

pub(super) fn report_adopted(adopted: &Adopted, text: &mut String) {
    let identity = (adopted.program, adopted.specialization, adopted.result);
    report_batch(&adopted.batch, text, Some(identity));
}

pub(super) fn report(batch: &WitnessBatch, text: &mut String) {
    report_batch(batch, text, None);
}

fn report_batch(batch: &WitnessBatch, text: &mut String, identity: Option<(u64, u64, u64)>) {
    for (witness, sequence, input) in batch.events() {
        if input.row.family == "wiftrans"
            && entries().get(input.row.check).is_some_and(|entries| {
                entries
                    .iter()
                    .any(|entry| entry.row == input.row && entry.binding.branch == witness.branch())
            })
        {
            let _ = write!(
                text,
                "sealed_check={} part={} command={} operand_version={} evaluation={} kind={} branch={} outcome={:?}",
                input.row.check,
                input.class,
                input.occurrence.command,
                input.occurrence.version,
                sequence,
                input.provenance.kind().code(),
                witness.branch(),
                witness.outcome()
            );
            if let Some((program, specialization, result)) = identity {
                let _ = write!(
                    text,
                    " program={program:016x} specialization={specialization:016x} result={result:016x}"
                );
            }
            text.push('\n');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::{
        compute::content_hash,
        stagedecode::{DeviceFacts, common_spec_of, stage_translation_fixture_consumer},
    };

    #[test]
    fn translation_seal_delivery_binds_the_selected_program_and_named_result() {
        let required = translate::pops::WAVE_DELIVERY;
        let shader = ash::vk::ShaderEXT::default();
        let key = GraphicsKey {
            vertex: 5,
            pixel: Some(9),
            instance_slot: None,
            key: Some(11),
            rt: None,
        };
        let at = At {
            queue: 0,
            submit: 4,
            packet: 0,
            seq: 3,
        };
        let mut scope = super::super::Scope::default();
        for (control, branch) in [(0, "pops.delivery.fail"), (required, "pops.delivery.pass")] {
            let result = delivery(&mut scope, at, &key, shader, required, control);
            assert_eq!(result, translate::pops::check_delivery(required, control));
            let adopted = scope.sealed_translations.last().unwrap();
            assert_eq!((adopted.program, adopted.result), (9, digest(result)));
            assert!(
                adopted
                    .batch
                    .events()
                    .any(|(receipt, _, _)| receipt.branch() == branch)
            );
        }
        let unselected = GraphicsKey { pixel: None, ..key };
        assert!(delivery(&mut scope, at, &unselected, shader, required, required).is_ok());
        assert_eq!(scope.sealed_translations.len(), 2);
    }

    #[test]
    fn translation_seal_drops_probes_and_preserves_adopted_result_identity() {
        let words = [0xbf81_0000];
        let code = rdna::decode_native_program(&words).unwrap();
        let program = content_hash(&words);
        let plan = rdna::analysis::analyze_native(&code, 0, 0, &Default::default());
        let spec = common_spec_of(&DeviceFacts::default(), translate::Stage::Compute);
        let at = At {
            queue: 0,
            submit: 4,
            packet: 0,
            seq: 3,
        };
        let evaluate = |spec: &translate::Spec| {
            lower(
                Some(1),
                at,
                2,
                program,
                &code,
                &plan,
                spec,
                "fixture stage specialization",
            )
        };
        let mut receipts = Vec::new();

        let probe = evaluate(&spec);
        assert!(
            probe.batch.events().next().is_some(),
            "production predicates ran in the probe"
        );
        drop(probe);
        assert!(receipts.is_empty(), "dropping a probe publishes no receipt");

        let rejected =
            evaluate(&spec).adopt(stage_translation_fixture_consumer(), &mut receipts, |_| {
                Err("device rejected the module")
            });
        assert_eq!(rejected.err(), Some("device rejected the module"));
        assert!(
            receipts.is_empty(),
            "discarding the module also discards the receipts"
        );

        let accepted = evaluate(&spec)
            .adopt(stage_translation_fixture_consumer(), &mut receipts, |_| {
                Ok::<(), &str>(())
            })
            .unwrap();
        let strict = crate::gpu::offer_modes::current().translate(&code, &plan, &spec);
        assert_eq!(
            accepted.as_ref().unwrap().spirv,
            strict.as_ref().unwrap().spirv
        );
        assert_eq!(receipts[0].program, program);
        assert_eq!(receipts[0].result, digest(&strict));
        assert!(
            receipts[0]
                .batch
                .events()
                .all(|(_, _, input)| input.occurrence.command == at.cmd())
        );

        let other = translate::Spec {
            bindless: true,
            batched: true,
            ..spec
        };
        let refused = evaluate(&other)
            .adopt(
                stage_translation_fixture_consumer(),
                &mut receipts,
                |_| -> Result<(), &str> { panic!("a named lowering refusal has no Vulkan module") },
            )
            .unwrap();
        assert_eq!(
            refused.as_ref().err().map(String::as_str),
            Some("layout_fixed_unsupported:batched")
        );
        assert_eq!(receipts.len(), 2);
        assert_ne!(receipts[1].specialization, receipts[0].specialization);
        assert_eq!(receipts[1].result, digest(&refused));
        assert!(
            receipts[1]
                .batch
                .events()
                .any(|(event, _, _)| event.branch() == "emit.fixed_batched.fail")
        );
    }
}
