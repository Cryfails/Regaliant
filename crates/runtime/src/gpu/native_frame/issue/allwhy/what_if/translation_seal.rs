//! Captured translation operands and the corresponding sealed return arms.

use crate::gpu::native_frame::compute::{At, ComputeId, ComputeLookup};
use crate::gpu::native_frame::issue::seam::{GfxStage, GraphicsKey, GraphicsProgram, ShaderStore};
use ash::vk;
use rdna::seal::{
    Estimate, Evaluation, Input, Occurrence, On, Outcome, PartitionVisit, Provenance, Run, Shadows,
    SurveyVisit, WitnessBatch, registry,
};
use rdna::translate::what_if::{NativeEmissionMode, Verdict, Visit};
use rdna::translate::{self, emission_seal::TranslationDecision};
pub(crate) mod stored;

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
            || predicate.starts_with("translation.input.")
            || predicate.starts_with("position.")
            || predicate.starts_with("float.")
            || predicate.starts_with("format.")
            || predicate.starts_with("decoder.")
            || predicate.starts_with("semantic.")
            || predicate == "draw.program.pixel_interlock_delivery"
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
                self.survey(entry.row);

            }
        }
        true
    }

    pub(super) fn record_named_input(&mut self, group: &str, refusal: &str) -> bool {
        let check = format!("{group}:{refusal}");
        let Some(entry) = owned_entry(&check).filter(|entry|
            entry.proof == "seal_audit::tests::translator_input_seals") else { return false };
        self.survey(entry.row);
        true
    }

    fn survey(&mut self, row: rdna::seal::RowKey<'static>) {
        let operand = "diagnostic visit to the shader operand";
        if self.seen.insert((row.check, operand, None)) {
            self.values.survey(SurveyVisit { row, operand });
        }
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
    class: &'static str,
    check: &str,
    version: u64,
    device_offer: u64,
    specialization: &'static str,
) -> Input {
    let row = owned_entry(check).expect("the translation check has a seal crosswalk entry").row;
    Input {
        row,
        scenario: "captured",
        class,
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
            if required & !control == 0 { "enabled" } else { "disabled" },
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
        stage: translate::Stage::Fragment,
        specialization: digest((key, shader, required, offer)),
        result: digest(result),
        refusal: result.err(),
        batch,
        stored: None,
    });
    result
}

/// A native translation result and the branches reached while producing it.
/// A replay survey may drop the candidate but cannot publish it.
pub(crate) struct Candidate {
    pending: Pending,
    result: translate::R<translate::Output>,
}

struct Pending {
    program: u64,
    stage: translate::Stage,
    specialization: u64,
    batch: WitnessBatch,
}

pub(crate) struct Adopted {
    program: u64,
    stage: translate::Stage,
    specialization: u64,
    result: u64,
    refusal: Option<&'static str>,
    batch: WitnessBatch,
    stored: Option<stored::Receipt>,
}

fn digest(value: impl Hash) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

pub(crate) struct Refused(Adopted);

impl Refused {
    pub(crate) fn publish(mut self, name: &'static str, scope: &mut super::Scope) {
        self.0.refusal = Some(name);
        scope.sealed_translations.push(self.0);
    }
}

impl Pending {
    fn evidence(self, result: u64) -> Adopted {
        Adopted {
            program: self.program,
            stage: self.stage,
            specialization: self.specialization,
            result,
            refusal: None,
            batch: self.batch,
            stored: None,
        }
    }
}

#[cfg(test)]
impl Candidate {
    fn confirm_refusal(self, expected: &str) -> Option<Refused> {
        let Err(reason) = &self.result else { return None };
        if reason != expected {
            return None;
        }
        let result = digest(&self.result);
        Some(Refused(self.pending.evidence(result)))
    }

    fn confirm_module(self, expected: u64) -> Result<Adopted, &'static str> {
        let Ok(output) = &self.result else { return Err("selected_translation_no_longer_lowers") };
        if module_identity(&output.spirv) != expected {
            return Err("selected_translation_words_differ");
        }
        Ok(self.pending.evidence(expected))
    }
}

pub(crate) fn module_identity(spirv: &[u32]) -> u64 {
    use crate::gpu::native_pass::direct::store::words_hash;
    words_hash(&crate::gpu::spirv_code::module_code_for_objects(spirv))
}

pub(crate) fn lower(
    capture: Option<u64>,
    at: At,
    program: u64,
    code: &[rdna::Inst],
    plan: &rdna::analysis::Plan,
    spec: &translate::Spec,
    specialization: &'static str,
) -> Candidate {
    let (pending, result) = capture_lowering(program, code, plan, spec, |decision, offer| {
        let (check, version, class) = operand(decision, code, plan);
        observed(capture, at, class, check, version, offer, specialization)
    });
    Candidate { pending, result }
}

impl Candidate {
    pub(crate) fn into_stage_result<E>(
        self, accept: impl FnOnce(&translate::Output) -> Result<(), E>,
    ) -> (Result<translate::R<translate::Output>, E>, Option<Refused>) {
        match self.result {
            Ok(output) => match accept(&output) {
                Ok(()) => (Ok(Ok(output)), None),
                Err(reason) => {
                    let origin = self.pending.evidence(module_identity(&output.spirv));
                    (Err(reason), Some(Refused(origin)))
                }
            },
            Err(error) => {
                let origin = self.pending.evidence(digest(&error));
                (Ok(Err(error)), Some(Refused(origin)))
            }
        }
    }
}

pub(crate) fn lower_in_process(
    program: u64, code: &[rdna::Inst], plan: &rdna::analysis::Plan, spec: &translate::Spec,
) -> (Adopted, translate::R<translate::Output>) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_FORM: AtomicU64 = AtomicU64::new(0);
    // The worker creates the specialization before a draw adopts it. Keep its
    // origin on the evaluation and report the consuming draw separately.
    let run = Run::Replay { capture: NEXT_FORM.fetch_add(1, Ordering::Relaxed) };
    let (pending, result) = capture_lowering(program, code, plan, spec, |decision, offer| {
        let (check, version, class) = operand(decision, code, plan);
        Input { run, ..canonical_input(class, check, version, offer, "native form lowering") }
    });
    let identity = result.as_ref().map(|output| module_identity(&output.spirv))
        .unwrap_or_else(|error| digest(error));
    (pending.evidence(identity), result)
}

fn canonical_input(
    class: &'static str, check: &str, version: u64, device_offer: u64, specialization: &'static str,
) -> Input {
    let row = owned_entry(check).expect("native lowering has a seal crosswalk entry").row;
    Input {
        row, scenario: "captured", class,
        occurrence: Occurrence { command: 0, version, generation: 0 },
        run: Run::Fixture,
        provenance: Provenance::Exact { facts: "canonical lowering operands" },
        device_offer, specialization,
    }
}

fn capture_lowering(
    program: u64, code: &[rdna::Inst], plan: &rdna::analysis::Plan, spec: &translate::Spec,
    input: impl FnMut(TranslationDecision, u64) -> Input,
) -> (Pending, translate::R<translate::Output>) {
    let mut input = input;
    let modes = crate::gpu::offer_modes::current();
    let flags = match spec.stage {
        translate::Stage::Vertex => vk::ShaderStageFlags::VERTEX,
        translate::Stage::Fragment => vk::ShaderStageFlags::FRAGMENT,
        translate::Stage::Compute => vk::ShaderStageFlags::COMPUTE,
    };
    let offer = modes.digest_bits();
    let frame = modes.frame(flags);
    let lanes = modes.stage_lanes(flags);
    let mut batch = WitnessBatch::default();
    let result = translate::emission_seal::translate_inputs::<false>(
        code,
        plan,
        spec,
        frame,
        lanes,
        modes.pops_memory_model,
        &mut batch,
        true,
        |decision| Some(input(decision, offer)),
        crate::seal_audit::translation_replay::related_input,
        |_| {},
    );
    (Pending {
        program,
        stage: spec.stage,
        specialization: digest((spec, offer, frame, lanes)),
        batch,
    }, result)
}

pub(super) fn operand(
    decision: TranslationDecision, code: &[rdna::Inst], plan: &rdna::analysis::Plan,
) -> (&'static str, u64, &'static str) {
    use translate::what_if::pops_checks::{LOD_OFFSET, LOD_TABLE_WRITES};
    match decision {
        TranslationDecision::AdmitLodTable(index) => (
            LOD_TABLE_WRITES.id, index as u64,
            if plan.resources[index].written { "written-table" } else { "sampled-table" },
        ),
        TranslationDecision::LodTableOffset { instruction_pc, load_pc } => (
            LOD_OFFSET.id,
            u64::from(instruction_pc) << 32 | u64::from(load_pc),
            lod_class(code, load_pc),
        ),
        TranslationDecision::Emission { row, operand, class } => (row, operand, class.unwrap_or("premise")),
        TranslationDecision::Pops { row, operand, class } => (row, operand, class),
    }
}

pub(super) fn lod_class(code: &[rdna::Inst], load_pc: u32) -> &'static str {
    // AMD RDNA2 ISA §13.2 SMEM. The native ImageTable plan supplies a
    // scalar load that deposited eight consecutive descriptor words.
    match code.binary_search_by_key(&load_pc, |inst| inst.pc).ok()
        .and_then(|index| code[index].base_name()) {
        Some("s_load_dwordx8") => "s_load",
        Some("s_buffer_load_dwordx8" | "s_buffer_load_dwordx16") => "s_buffer_load",
        _ => "unclassified-smem",
    }
}

#[derive(Default)]
pub(super) struct Selections {
    // Loaded objects are retained for the session, including second forms.
    // Retrying on a new frame gives an unavailable input a new opportunity.
    attempts: HashMap<SelectedIdentity, Selection>,
    reused: Vec<(At, At, translate::Stage, u64)>,
    carried: Vec<(At, std::sync::Arc<Adopted>)>,
    stops: Vec<Stop>,
    substitutes: Vec<(At, translate::Stage, &'static str)>,
}

struct Stop {
    at: At,
    stage: translate::Stage,
    name: &'static str,
    origin: Result<std::sync::Arc<Adopted>, &'static str>,
}

impl Stop {
    fn missing_receipts(&self) -> bool {
        self.name == stored::ABSENT
            || self.origin.as_ref().is_err_and(|reason| *reason == stored::ABSENT || self.stage != translate::Stage::Compute)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum SelectedIdentity {
    Graphics(GraphicsKey, translate::Stage, vk::ShaderEXT, Option<usize>),
    Compute(ComputeId, vk::ShaderEXT),
}

impl SelectedIdentity {
    fn stage(self) -> translate::Stage {
        match self {
            Self::Graphics(_, stage, _, _) => stage,
            Self::Compute(..) => translate::Stage::Compute,
        }
    }
}

struct Selection {
    at: At,
    result: Result<u64, &'static str>,
}

impl Selections {
    pub(super) fn report(&self, text: &mut String) {
        for (at, adopted) in &self.carried {
            report_at(adopted, Some(*at), text);
        }
        for stop @ Stop { at, stage, name, origin } in &self.stops {
            let _ = writeln!(text, "shader_seal_stop command={} stage={stage:?} refusal={name}", at.cmd());
            match origin {
                Ok(adopted) => report_at(adopted, Some(*at), text),
                Err(reason) => {
                    if stop.missing_receipts() && *name != stored::ABSENT {
                        let _ = writeln!(text, "shader_seal_stop command={} stage={stage:?} refusal={}", at.cmd(), stored::ABSENT);
                    }
                    let _ = writeln!(text, "shader_seal_gap command={} stage={stage:?} reason={reason}", at.cmd());
                }
            }
        }
        for (at, stage, reason) in &self.substitutes {
            let _ = writeln!(text, "shader_seal_substitute command={} stage={stage:?} provenance=substitute reason={reason}", at.cmd());
        }
        for &(at, origin, stage, module) in &self.reused {
            let _ = writeln!(text, "shader_seal_reuse command={} origin={} stage={stage:?} result={module:016x}",
                at.cmd(), origin.cmd());
        }
    }

    pub(super) fn feed_replay(&self, audit: &mut crate::seal_audit::replay::Frame<'_>, text: &mut String) {
        for (at, adopted) in &self.carried {
            adopted.feed_replay(audit, Some(*at), text);
        }
        for stop in &self.stops {
            if let Ok(adopted) = &stop.origin {
                adopted.feed_replay(audit, Some(stop.at), text);
            }
            if stop.missing_receipts() {
                let origin = stop.origin.as_ref().err().copied().unwrap_or(stop.name);
                audit.finding("selected_shader_origin", None, stop.at.cmd(), stored::ABSENT,
                    format_args!("stage={:?} refusal={:?} origin={origin:?}", stop.stage, stop.name), text);
            }
        }
    }
}

impl Adopted {
    pub(super) fn feed_replay(
        &self, audit: &mut crate::seal_audit::replay::Frame<'_>, at: Option<At>, text: &mut String,
    ) {
        // Imported store projections have a separate receipt report. They do
        // not have the in-process authority of an original sealed batch.
        if self.stored.is_some() {
            return;
        }
        let selected = crate::seal_audit::replay::TranslationUse {
            command: at.as_ref().map(At::cmd), stage: self.stage, program: self.program,
            specialization: self.specialization, result: Some(self.result),
        };
        audit.batch("selected_native_lowering", &self.batch, |_| Some(selected), text);
    }
}

pub(crate) fn bound_graphics(
    scope: &mut super::Scope, at: At, store: &dyn ShaderStore, key: &GraphicsKey, program: &GraphicsProgram,
    stage: GfxStage, shader: vk::ShaderEXT, substitute: bool,
) {
    let stage_kind = match stage { GfxStage::Vertex => translate::Stage::Vertex, GfxStage::Pixel => translate::Stage::Fragment };
    let form = (stage == GfxStage::Pixel && program.form.is_some()).then(|| std::ptr::from_ref(program) as usize);
    let identity = SelectedIdentity::Graphics(*key, stage_kind, shader, form);
    if substitute {
        substituted(scope, at, stage_kind, "draw_stand_in");
        return;
    }
    selected(scope, at, identity, || {
        if form.is_some() {
            let origin = store.what_if_form_origin(program).ok_or(stored::ABSENT)?;
            return Ok(origin);
        }
        store.what_if_bound_graphics(key, stage, shader)
    });
}

pub(crate) fn refused_form(
    scope: &mut super::Scope, at: At, store: &dyn ShaderStore,
    key: &crate::gpu::native_frame::forms::FormKey, name: &'static str,
) {
    let origin = store.what_if_form_refusal(key).ok_or(stored::ABSENT);
    scope.translation_selections.stops.push(Stop {
        at, stage: translate::Stage::Fragment, name, origin,
    });
}

pub(crate) fn admitted_compute(
    scope: &mut super::Scope, at: At, store: &dyn ShaderStore, id: &ComputeId,
    lookup: ComputeLookup<'_>, substitute: Option<&'static str>, shader: vk::ShaderEXT,
) {
    if let Some(reason) = substitute {
        substituted(scope, at, translate::Stage::Compute, reason);
        return;
    }
    let identity = SelectedIdentity::Compute(*id, shader);
    selected(scope, at, identity, || {
        store.what_if_bound_compute(id, lookup, shader)
    });
}

fn substituted(scope: &mut super::Scope, at: At, stage: translate::Stage, reason: &'static str) {
    scope.translation_selections.substitutes.push((at, stage, reason));
    scope.translation_selections.stops.push(Stop {
        at, stage, name: stored::ABSENT, origin: Err(stored::ABSENT),
    });
}

pub(crate) fn stopped_compute(
    scope: &mut super::Scope, at: At, store: &dyn ShaderStore, id: &ComputeId, name: &'static str,
    bound: Option<(ComputeLookup<'_>, vk::ShaderEXT)>,
    mut selector: impl FnMut() -> Option<u64>,
) {
    let origin = if let Some((lookup, shader)) = bound {
        store.what_if_bound_compute(id, lookup, shader)
    } else {
        store.what_if_stopped_compute(id, name, &mut selector).unwrap_or(Err(stored::ABSENT))
    };
    scope.translation_selections.stops.push(Stop { at, stage: translate::Stage::Compute, name, origin });
}

pub(crate) fn stopped_graphics(
    scope: &mut super::Scope, at: At, store: &dyn ShaderStore, key: &GraphicsKey,
    name: &'static str, substitute: bool,
) {
    let receipts = if substitute { None } else { store.what_if_stopped_graphics(key, name) };
    let receipts = receipts.unwrap_or([Err(stored::ABSENT), Err(stored::ABSENT)]);
    for (stage, origin) in [translate::Stage::Vertex, translate::Stage::Fragment].into_iter().zip(receipts) {
        if stage == translate::Stage::Vertex || key.pixel.is_some() {
            if substitute {
                scope.translation_selections.substitutes.push((at, stage, "draw_stand_in"));
            }
            scope.translation_selections.stops.push(Stop { at, stage, name, origin });
        }
    }
}

fn selected(
    scope: &mut super::Scope, at: At, identity: SelectedIdentity,
    check: impl FnOnce() -> Result<std::sync::Arc<Adopted>, &'static str>,
) {
    use std::collections::hash_map::Entry;
    match scope.translation_selections.attempts.entry(identity) {
        Entry::Occupied(previous) => {
            let previous = previous.get();
            match previous.result {
                Ok(module) => scope.translation_selections.reused.push((at, previous.at, identity.stage(), module)),
                Err(name) => scope.translation_selections.stops.push(Stop {
                    at, stage: identity.stage(), name, origin: Err(name),
                }),
            }
        }
        Entry::Vacant(slot) => {
            let result = match check() {
                Ok(adopted) => {
                    let module = adopted.result;
                    scope.translation_selections.carried.push((at, adopted));
                    Ok(module)
                }
                Err(name) => {
                    scope.translation_selections.stops.push(Stop { at, stage: identity.stage(), name, origin: Err(name) });
                    Err(name)
                }
            };
            slot.insert(Selection { at, result });
        }
    }
}

pub(super) fn report_adopted(adopted: &Adopted, text: &mut String) {
    report_batch(&adopted.batch, text, Some(adopted), None);
}

fn report_at(adopted: &Adopted, at: Option<At>, text: &mut String) {
    if let Some(receipt) = &adopted.stored {
        receipt.report(at.expect("a stored receipt is reported only when adopted"), text);
    } else {
        report_batch(&adopted.batch, text, Some(adopted), at);
    }
}

pub(super) fn report(batch: &WitnessBatch, text: &mut String) {
    report_batch(batch, text, None, None);
}

fn report_batch(batch: &WitnessBatch, text: &mut String, identity: Option<&Adopted>, at: Option<At>) {
    for (witness, sequence, input) in batch.events() {
        if input.row.family != "wiftrans" {
            continue;
        }
        let Some(bindings) = entries().get(input.row.check) else { continue };
        let admitted = match identity {
            Some(_) => crate::seal_audit::admits_captured(witness, input, bindings),
            None => owned_entry(input.row.check).is_none()
                && bindings.iter().any(|entry| entry.row == input.row && entry.binding.branch == witness.branch()),
        };
        if admitted {
            let _ = write!(
                text,
                "sealed_check={} part={} class={} command={} operand_version={} evaluation={} kind={} branch={} outcome={:?}",
                input.row.check, input.row.part, input.class,
                at.as_ref().map_or(input.occurrence.command, At::cmd),
                input.occurrence.version,
                sequence,
                input.provenance.kind().code(),
                witness.branch(),
                witness.outcome()
            );
            if let Some(adopted) = identity {
                let _ = write!(
                    text,
                    " stage={:?} program={:016x} specialization={:016x} result={:016x}",
                    adopted.stage, adopted.program, adopted.specialization, adopted.result,
                );
                if let Some(refusal) = adopted.refusal {
                    let _ = write!(text, " refusal={refusal}");
                }
            }
            text.push('\n');
        } else if identity.is_some() {
            let _ = writeln!(text, "shader_seal_gap command={} check={} class={} branch={} reason=unregistered_operand_or_branch",
                input.occurrence.command, input.row.check, input.class, witness.branch());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::{
        compute::{ComputeSpec, ComputeStore, CsProgram, content_hash},
        forms,
        stagedecode::{DeviceFacts, common_spec_of},
    };
    use ash::vk::Handle;

    fn at() -> At {
        At { queue: 0, submit: 4, packet: 0, seq: 3 }
    }

    struct ArtifactStore {
        selected: vk::ShaderEXT,
        program: u64,
        module: u64,
        identity: stored::Identity,
        receipt: Option<Vec<u8>>,
    }

    impl ArtifactStore {
        fn native(words: &[u32], spec: translate::Spec, selected: vk::ShaderEXT) -> Self {
            let program = content_hash(words);
            let strict = crate::gpu::shaders::translate_native_code_unkept(words, program, spec.clone())
                .expect("the production store lowering accepts the fixture");
            let mut receipt = None;
            let original = stored::translate(words, program, spec.clone(), &mut receipt).unwrap();
            assert_eq!(original.out.spirv, strict.out.spirv);
            let module = module_identity(&original.out.spirv);
            let identity = stored::Identity::new(4, program, spec.stage, &spec.to_words(), module);
            let receipt = Some(stored::encode(identity, &receipt.unwrap()).unwrap());
            Self { selected, program, module, identity, receipt }
        }

        fn lookup(&self) -> Result<std::sync::Arc<Adopted>, &'static str> {
            stored::decode(self.receipt.as_deref().ok_or(stored::ABSENT)?, self.identity)
                .map(std::sync::Arc::new)
        }
    }

    impl ComputeStore for ArtifactStore {
        fn compute(&self, _: &ComputeId) -> Result<CsProgram, &'static str> {
            unreachable!("the fixture calls the consumer with an already selected object")
        }
    }

    impl ShaderStore for ArtifactStore {
        fn graphics(&self, _: &GraphicsKey) -> Result<std::sync::Arc<GraphicsProgram>, &'static str> {
            unreachable!("the fixture calls the consumer with an already selected object")
        }

        fn what_if_bound_graphics(&self, key: &GraphicsKey, stage: GfxStage, shader: vk::ShaderEXT) -> Result<std::sync::Arc<Adopted>, &'static str> {
            if stage == GfxStage::Vertex && key.vertex == self.program && shader == self.selected {
                self.lookup()
            } else {
                Err("selected_graphics_artifact_unavailable")
            }
        }

        fn what_if_stopped_graphics(&self, key: &GraphicsKey, _: &'static str) -> Option<[Result<std::sync::Arc<Adopted>, &'static str>; 2]> {
            (key.vertex == self.program).then(|| [self.lookup(), Err(stored::ABSENT)])
        }

        fn what_if_bound_compute(&self, id: &ComputeId, lookup: ComputeLookup<'_>, shader: vk::ShaderEXT) -> Result<std::sync::Arc<Adopted>, &'static str> {
            if matches!(lookup, ComputeLookup::Id) && id.cs.get() == self.program && shader == self.selected {
                self.lookup()
            } else {
                Err("selected_compute_artifact_unavailable")
            }
        }
    }

    #[test]
    fn translation_seal_delivery_binds_the_selected_program_and_typed_control() {
        let required = translate::pops::WAVE_DELIVERY;
        let shader = vk::ShaderEXT::default();
        let key = GraphicsKey { vertex: 5, pixel: Some(9), instance_slot: None, key: Some(11), rt: None };
        let mut scope = super::super::Scope::default();
        for (control, branch, class) in [
            (0, "draw.program.pixel_interlock_delivery.unavailable", "disabled"),
            (required, "draw.program.pixel_interlock_delivery.delivered", "enabled"),
            (required | (1 << 15), "draw.program.pixel_interlock_delivery.delivered", "enabled"),
        ] {
            let result = delivery(&mut scope, at(), &key, shader, required, control);
            assert_eq!(result, translate::pops::check_delivery(required, control));
            let adopted = scope.sealed_translations.last().unwrap();
            assert_eq!((adopted.program, adopted.result), (9, digest(result)));
            let (witness, _, input) = adopted.batch.events().next().unwrap();
            assert_eq!((witness.branch(), input.class), (branch, class));
            let entries = &entries()[input.row.check];
            assert!(crate::seal_audit::admits_captured(witness, input, entries));
            let mut wrong = input.clone();
            wrong.class = "pixel";
            assert!(!crate::seal_audit::admits_captured(witness, &wrong, entries));
            wrong.class = if class == "enabled" { "disabled" } else { "enabled" };
            assert!(!crate::seal_audit::admits_captured(witness, &wrong, entries));
        }
        let unselected = GraphicsKey { pixel: None, ..key };
        assert!(delivery(&mut scope, at(), &unselected, shader, required, required).is_ok());
        assert_eq!(scope.sealed_translations.len(), 3);
    }

    #[test]
    fn translation_seal_graphics_uses_the_bound_module_and_drops_plain_candidates() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let words = [0xf800_08cf, 0x0302_0100, 0xbf81_0000]; // exp pos0 done, then end
        let code = rdna::decode_native_program(&words).unwrap();
        let plain = common_spec_of(&DeviceFacts::default(), translate::Stage::Vertex);
        let plan = rdna::analysis::analyze_native(&code, plain.user_sgprs, plain.user_base, &Default::default());
        let selected = translate::Spec { bindless: true, ..plain.clone() };
        let shader = vk::ShaderEXT::from_raw(1);
        let store = ArtifactStore::native(&words, selected, shader);
        let mut scope = super::super::Scope::default();
        let probe = lower(Some(1), at(), store.program, &code, &plan, &plain, "plain/abandoned");
        assert!(probe.pending.batch.events().next().is_some());
        assert_eq!(probe.confirm_module(store.module).err(), Some("selected_translation_words_differ"));
        assert!(scope.sealed_translations.is_empty());

        let key = GraphicsKey { vertex: store.program, pixel: None, instance_slot: None, key: None, rt: None };
        let graphics = forms::tests::base();
        bound_graphics(&mut scope, at(), &store, &key, &graphics, GfxStage::Vertex, vk::ShaderEXT::from_raw(99), false);
        assert!(scope.translation_selections.carried.is_empty());
        bound_graphics(&mut scope, at(), &store, &key, &graphics, GfxStage::Vertex, shader, true);
        assert!(scope.translation_selections.carried.is_empty());
        bound_graphics(&mut scope, at(), &store, &key, &graphics, GfxStage::Vertex, shader, false);
        let (_, adopted) = &scope.translation_selections.carried[0];
        assert_eq!((adopted.program, adopted.stage, adopted.result), (store.program, translate::Stage::Vertex, store.module));
        assert!(adopted.batch.events().next().is_none(), "reading a receipt cannot mint a seal");
        let next = At {seq: 4, ..at()};
        bound_graphics(&mut scope, next, &store, &key, &graphics, GfxStage::Vertex, shader, false);
        assert_eq!(scope.translation_selections.reused, [(next, at(), translate::Stage::Vertex, store.module)]);
        assert_eq!(scope.translation_selections.carried.len(), 1);
        let mut report = String::new();
        scope.translation_selections.report(&mut report);
        assert!(report.contains("class=fixed-single"));
        assert!(report.contains("origin=store:0000000000000004"));
        assert!(report.contains("provenance=substitute"));
    }

    #[test]
    fn translation_seal_named_absence_and_invalid_record_do_not_relower() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let words = [0xf800_08cf, 0x0302_0100, 0xbf81_0000];
        let spec = common_spec_of(&DeviceFacts::default(), translate::Stage::Vertex);
        let shader = vk::ShaderEXT::from_raw(1);
        let mut store = ArtifactStore::native(&words, spec, shader);
        let key = GraphicsKey { vertex: store.program, pixel: None, instance_slot: None, key: None, rt: None };
        let graphics = forms::tests::base();
        let mut scope = super::super::Scope::default();
        let bytes = store.receipt.take().unwrap();
        bound_graphics(&mut scope, at(), &store, &key, &graphics, GfxStage::Vertex, shader, false);
        bound_graphics(&mut scope, At { seq: 4, ..at() }, &store, &key, &graphics, GfxStage::Vertex, shader, false);
        assert!(scope.translation_selections.carried.is_empty());
        let mut report = String::new();
        scope.translation_selections.report(&mut report);
        assert_eq!(report.matches("refusal=lowering_receipts_absent").count(), 2);
        assert!(!report.contains("sealed_check="));

        let id = store.identity;
        for different in [
            stored::Identity { id: id.id ^ 1, ..id }, stored::Identity { program: id.program ^ 1, ..id },
            stored::Identity { spec: id.spec ^ 1, ..id }, stored::Identity { module: id.module ^ 1, ..id },
            stored::Identity { offer: id.offer ^ 1, ..id }, stored::Identity { stage: translate::Stage::Compute, ..id },
        ] {
            assert_eq!(stored::decode(&bytes, different).err(), Some(stored::DIFFERENT));
        }
        assert_eq!(stored::decode(&bytes[..bytes.len()-1], id).err(), Some(stored::INVALID));
        let mut corrupt = bytes;
        corrupt[1] ^= 1;
        assert_eq!(stored::decode(&corrupt, id).err(), Some(stored::INVALID));
    }

    #[test]
    fn translation_seal_graphics_stop_reports_each_stage_without_a_carried_receipt() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let spec = common_spec_of(&DeviceFacts::default(), translate::Stage::Vertex);
        let words = [0xf800_08cf, 0x0302_0100, 0xbf81_0000];
        let store = ArtifactStore::native(&words, spec, vk::ShaderEXT::from_raw(1));
        let key = GraphicsKey { vertex: store.program, pixel: Some(7), instance_slot: None, key: None, rt: None };
        let refusal = "recipe_unavailable";
        for (key, substitute, missing, carried) in [
            (key, false, &["Fragment"][..], true),
            (GraphicsKey { vertex: 0, ..key }, false, &["Vertex", "Fragment"][..], false),
            (key, true, &["Vertex", "Fragment"][..], false),
            (GraphicsKey { pixel: None, ..key }, false, &[][..], true),
        ] {
            let mut scope = super::super::Scope::default();
            stopped_graphics(&mut scope, at(), &store, &key, refusal, substitute);
            let mut report = String::new();
            scope.translation_selections.report(&mut report);
            assert_eq!(report.matches("refusal=lowering_receipts_absent").count(), missing.len(), "{report}");
            let mut collected = String::new();
            let mut audit = crate::seal_audit::replay::Frame::new(crate::seal_audit::replay::registry().unwrap(), &[]);
            scope.translation_selections.feed_replay(&mut audit, &mut collected);
            assert_eq!(collected.matches("seal_runtime_gap=lowering_receipts_absent").count(), missing.len(), "{collected}");
            assert!(!collected.contains("seal_event="), "stored projections are separate: {collected}");
            for stage in missing {
                assert!(report.contains(&format!("stage={stage} refusal=lowering_receipts_absent")), "{report}");
                assert!(collected.contains(&format!("stage={stage}")), "{collected}");
            }
            assert_eq!(report.contains("sealed_check="), carried, "{report}");
            assert_eq!(report.contains("provenance=substitute"), substitute);
            assert!(report.contains(refusal));
        }

        let mut scope = super::super::Scope::default();
        let form = forms::FormKey { vertex: key.vertex, pixel: 7, instance_slot: None, shared: None,
            rt: None, classes: 0, dual: false };
        refused_form(&mut scope, at(), &store, &form, "form_refused");
        let mut report = String::new();
        scope.translation_selections.report(&mut report);
        assert!(report.contains("stage=Fragment refusal=lowering_receipts_absent"), "{report}");
    }

    #[test]
    fn translation_seal_named_failure_requires_the_stopping_consumer() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let words = [0xbf81_0000];
        let code = rdna::decode_native_program(&words).unwrap();
        let plan = rdna::analysis::analyze_native(&code, 0, 0, &Default::default());
        let spec = translate::Spec { bindless: true, batched: true,
            ..common_spec_of(&DeviceFacts::default(), translate::Stage::Compute) };
        let evaluate = || lower(Some(1), at(), content_hash(&words), &code, &plan, &spec, "stopping specialization");
        let expected = crate::gpu::offer_modes::current().translate(&code, &plan, &spec).err().unwrap();
        assert_eq!(expected, "layout_fixed_unsupported:batched");
        assert!(evaluate().confirm_refusal("some other result").is_none());

        let mut scope = super::super::Scope::default();
        let abandoned = evaluate().confirm_refusal(&expected).unwrap();
        drop(abandoned);
        assert!(scope.sealed_translations.is_empty());
        evaluate().confirm_refusal(&expected).unwrap().publish("translate_failed", &mut scope);
        let adopted = scope.sealed_translations.last().unwrap();
        assert_eq!(adopted.refusal, Some("translate_failed"));
        assert!(adopted.batch.events().any(|(event, _, input)|
            event.branch() == "emit.fixed_batched.fail" && input.class == "fixed-batched"));
    }

    #[test]
    fn translation_seal_admitted_compute_keeps_every_native_lod_origin() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        use super::super::pops_checks::{lod_program, lod_words};
        for (load, class, scalar_buffer) in [
            ("s_load_dwordx8", "s_load", false),
            ("s_buffer_load_dwordx8", "s_buffer_load", true),
            ("s_buffer_load_dwordx16", "s_buffer_load", true),
        ] {
            let words = lod_words(load, None);
            let (_, _, spec) = lod_program(scalar_buffer, false);
            let shader = vk::ShaderEXT::from_raw(7);
            let store = ArtifactStore::native(&words, spec.clone(), shader);
            let id = ComputeId { cs: std::num::NonZeroU64::new(store.program).unwrap(),
                spec: ComputeSpec { wave64: spec.wave64 } };
            let mut scope = super::super::Scope::default();
            admitted_compute(&mut scope, at(), &store, &id, ComputeLookup::Id, None, vk::ShaderEXT::from_raw(9));
            assert!(scope.translation_selections.carried.is_empty());
            let header = crate::gpu::native_frame::compute::DispatchHeader { rsrc2: 0, local: [1, 1, 1] };
            admitted_compute(&mut scope, at(), &store, &id, ComputeLookup::Header(&header), None, shader);
            assert!(scope.translation_selections.carried.is_empty());

            let mut scope = super::super::Scope::default();
            admitted_compute(&mut scope, at(), &store, &id, ComputeLookup::Id, Some("lax_program"), shader);
            assert!(scope.translation_selections.carried.is_empty());
            admitted_compute(&mut scope, at(), &store, &id, ComputeLookup::Id, None, shader);
            let (_, adopted) = &scope.translation_selections.carried[0];
            assert_eq!((adopted.stage, adopted.result), (translate::Stage::Compute, store.module));
            let mut report = String::new();
            scope.translation_selections.report(&mut report);
            assert!(report.lines().any(|line| line.contains("branch=lod.table_offset.pass")
                && line.contains(&format!("class={class}"))), "{load}: {report}");
            assert!(report.lines().any(|line| line.contains("branch=lod.table_write.pass")
                && line.contains("class=sampled-table")));
            assert!(report.contains("provenance=substitute reason=lax_program"));

            let without_lod = ArtifactStore::native(&words, translate::Spec { lod_stats: false, ..spec }, shader);
            let mut scope = super::super::Scope::default();
            admitted_compute(&mut scope, at(), &without_lod, &id, ComputeLookup::Id, None, shader);
            let mut report = String::new();
            scope.translation_selections.report(&mut report);
            assert!(!report.contains("branch=lod.table_offset"));
        }
    }
}
