//! Captured translation operands and the corresponding sealed return arms.

use crate::gpu::native_frame::compute::At;
use rdna::seal::{
    Estimate, Input, Occurrence, Outcome, PartitionVisit, Provenance, Run, Shadows, SurveyVisit,
    WitnessBatch, registry,
};
use rdna::translate::what_if::{NativeEmissionMode, Verdict, Visit};
use rdna::translate::{self, emission_seal::TranslationDecision};
use std::{
    collections::{HashMap, HashSet},
    fmt::Write,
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

pub(super) fn observed(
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

pub(crate) fn translate<const REPLAY: bool>(
    capture: Option<u64>,
    at: At,
    part: u8,
    batch: &mut WitnessBatch,
    code: &[rdna::Inst],
    plan: &rdna::analysis::Plan,
    spec: &translate::Spec,
    specialization: &'static str,
    visit: impl FnMut(translate::what_if::Visit),
) -> translate::R<translate::Output> {
    use translate::what_if::pops_checks::{LOD_OFFSET, LOD_TABLE_WRITES};
    let modes = crate::gpu::offer_modes::current();
    let flags = match spec.stage {
        translate::Stage::Vertex => ash::vk::ShaderStageFlags::VERTEX,
        translate::Stage::Fragment => ash::vk::ShaderStageFlags::FRAGMENT,
        translate::Stage::Compute => ash::vk::ShaderStageFlags::COMPUTE,
    };
    let offer = modes.digest_bits();
    translate::emission_seal::translate_observed::<REPLAY>(
        code,
        plan,
        spec,
        modes.frame(flags),
        modes.stage_lanes(flags),
        modes.pops_memory_model,
        batch,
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
                TranslationDecision::Emission { row, operand }
                | TranslationDecision::Pops { row, operand } => (row, operand),
            };
            observed(capture, at, part, check, version, offer, specialization)
        },
        visit,
    )
}

pub(super) fn report(batch: &WitnessBatch, text: &mut String) {
    for (witness, sequence, input) in batch.events() {
        if input.row.family == "wiftrans"
            && entries().get(input.row.check).is_some_and(|entries| {
                entries
                    .iter()
                    .any(|entry| entry.row == input.row && entry.binding.branch == witness.branch())
            })
        {
            let _ = writeln!(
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
        }
    }
}
