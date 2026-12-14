//! Captured translation operands and the corresponding sealed return arms.

use crate::gpu::native_frame::compute::{At, ComputeId, ComputeLookup};
use crate::gpu::native_frame::issue::seam::{GfxStage, GraphicsKey, GraphicsProgram, ShaderStore};
use crate::gpu::native_frame::receipt_selection::{self, GraphicsCache, Lookup, ReceiptOrigin};
use crate::seal_audit::replay::LineCap;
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

pub(crate) struct Refused {
    program: u64,
    stage: translate::Stage,
    origin: Option<Adopted>,
}

impl Adopted {
    pub(crate) fn identity(&self) -> (u64, translate::Stage, u64, u64) {
        (self.program, self.stage, self.specialization, self.result)
    }
}

impl Refused {
    fn lowered(origin: Adopted) -> Self {
        Self { program: origin.program, stage: origin.stage, origin: Some(origin) }
    }

    pub(crate) fn unproved(program: u64, stage: translate::Stage) -> Self {
        Self { program, stage, origin: None }
    }

    pub(crate) fn publish(mut self, at: At, name: &'static str, scope: &mut super::Scope) {
        if let Some(origin) = &mut self.origin {
            origin.refusal = Some(name);
        }
        stopped(scope, at, Lookup::TranslatedStop {
            stage: self.stage, program: self.program, origin: self.origin,
        }, name);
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
        Some(Refused::lowered(self.pending.evidence(result)))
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
                    (Err(reason), Some(Refused::lowered(origin)))
                }
            },
            Err(error) => {
                let origin = self.pending.evidence(digest(&error));
                (Ok(Err(error)), Some(Refused::lowered(origin)))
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
        translate::Stage::MeshGs(_) => vk::ShaderStageFlags::MESH_EXT,
        translate::Stage::TessEval => vk::ShaderStageFlags::TESSELLATION_EVALUATION,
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
    graphics: GraphicsCache,
    decisions: WitnessBatch,
    // Holding the receipts keeps their addresses unique for this scope.
    adopted_at: HashMap<usize, At>,
    reused: Vec<(At, At, translate::Stage, u64)>,
    carried: Vec<(At, std::sync::Arc<Adopted>)>,
    /// First carries already folded: held only so their addresses stay unique in `adopted_at`.
    kept: Vec<std::sync::Arc<Adopted>>,
    stops: Vec<Stop>,
    substitutes: Vec<(At, translate::Stage, &'static str)>,
}

struct Stop {
    at: At,
    stage: translate::Stage,
    name: Option<&'static str>,
    origin: ReceiptOrigin,
}

impl Stop {
    fn missing_receipts(&self) -> bool {
        self.origin.is_err()
    }
}

/// The selections' report, folded per command (fixm4mem3): each section keeps its own lines, in order,
/// with a count, the first occurrence and at most SEAL_EVENT_SAMPLES full lines per key; every drop is a
/// named line. A first carry's adopted lines keep their own cap, as before; a stop's adopted lines share
/// one cap, since a stop repeats per command.
pub(super) struct SelectionReport {
    decisions: String,
    decision_cap: LineCap<(&'static str, &'static str, &'static str, rdna::seal::Outcome, &'static str)>,
    carried: String,
    stops: String,
    stop_cap: LineCap<(String, &'static str, &'static str)>,
    stop_batches: SealedCheckCap,
    substitutes: String,
    substitute_cap: LineCap<(String, &'static str)>,
    reused: String,
    reuse_cap: LineCap<(String, u64, u64)>,
}

impl Default for SelectionReport {
    fn default() -> Self {
        Self {
            decisions: String::new(), decision_cap: LineCap::new("shader_seal_selection"),
            carried: String::new(), stops: String::new(), stop_cap: LineCap::new("shader_seal_stop"),
            stop_batches: sealed_check_cap(), substitutes: String::new(), substitute_cap: LineCap::new("shader_seal_substitute"),
            reused: String::new(), reuse_cap: LineCap::new("shader_seal_reuse"),
        }
    }
}

impl SelectionReport {
    pub(super) fn report(&self, text: &mut String) {
        text.push_str(&self.decisions);
        self.decision_cap.report(text, |(check, class, branch, outcome, selection)| format!("{check}/{class}/{branch}/{outcome:?}/{selection}"));
        text.push_str(&self.carried);
        text.push_str(&self.stops);
        self.stop_cap.report(text, |(stage, refusal, cause)| format!("{stage}/{refusal}/{cause}"));
        report_sealed_check_cap(&self.stop_batches, text);
        text.push_str(&self.substitutes);
        self.substitute_cap.report(text, |(stage, reason)| format!("{stage}/{reason}"));
        text.push_str(&self.reused);
        self.reuse_cap.report(text, |(stage, origin, module)| format!("{stage}/{origin}/{module:016x}"));
    }

    pub(super) fn held_text(&self) -> usize {
        self.decisions.capacity() + self.carried.capacity() + self.stops.capacity() + self.substitutes.capacity() + self.reused.capacity()
    }
}

impl Selections {
    #[cfg(test)]
    pub(super) fn report(&self, text: &mut String) {
        let mut out = SelectionReport::default();
        self.fold_into(None, &mut out, &mut String::new());
        out.report(text);
    }

    #[cfg(test)]
    pub(super) fn feed_replay(&self, audit: &mut crate::seal_audit::replay::Frame<'_>, text: &mut String) {
        self.fold_into(Some(audit), &mut SelectionReport::default(), text);
    }

    /// Everything selected since the last fold: the audit takes its adopted batches and stops, and the
    /// report sections take their lines. `drain` then drops it.
    pub(super) fn fold_into(
        &self, mut audit: Option<&mut crate::seal_audit::replay::Frame<'_>>, out: &mut SelectionReport, audit_text: &mut String,
    ) {
        // The receipt-lookup decisions are catalogue events of the row's own provider: the audit takes them with the adopted batches and stops
        // (without this the row reports as an unwitnessed gap although both branches were evaluated).
        if let Some(audit) = audit.as_deref_mut() {
            audit.batch("native_reader_or_stage", &self.decisions, |_| None, audit_text);
        }
        for (event, sequence, input) in self.decisions.events() {
            if !crate::seal_audit::admits_captured(event, input, &entries()[receipt_selection::CHECK]) {
                if out.decision_cap.admit((input.row.check, input.class, "unregistered_receipt_lookup", event.outcome(), input.specialization),
                    input.occurrence.command, input.run)
                {
                    let _ = writeln!(out.decisions, "shader_seal_gap command={} reason=unregistered_receipt_lookup", input.occurrence.command);
                }
                continue;
            }
            if !out.decision_cap.admit((input.row.check, input.class, event.branch(), event.outcome(), input.specialization),
                input.occurrence.command, input.run)
            {
                continue;
            }
            let _ = writeln!(out.decisions,
                "sealed_check={} part=0 class={} command={} operand_version={} evaluation={sequence} kind=E branch={} outcome={:?} selection={:?}",
                input.row.check, input.class, input.occurrence.command, input.occurrence.version,
                event.branch(), event.outcome(), input.specialization);
        }
        for (at, adopted) in &self.carried {
            if let Some(audit) = audit.as_deref_mut() {
                adopted.feed_replay(audit, Some(*at), audit_text);
            }
            report_at(adopted, Some(*at), &mut out.carried, None);
        }
        for Stop { at, stage, name, origin } in &self.stops {
            if let Some(audit) = audit.as_deref_mut() {
                match origin {
                    Ok(adopted) => adopted.feed_replay(audit, Some(*at), audit_text),
                    Err(missing) => audit.finding("selected_shader_origin", None, at.cmd(), missing.name,
                        format_args!("stage={stage:?} refusal={:?} origin={:?}", name.unwrap_or(missing.name), missing.cause), audit_text),
                }
            }
            if let Some(name) = name
                && out.stop_cap.admit_line((format!("{stage:?}"), name, "-"), at.cmd(), None)
            {
                let _ = writeln!(out.stops, "shader_seal_stop command={} stage={stage:?} refusal={name}", at.cmd());
            }
            match origin {
                Ok(adopted) => report_at(adopted, Some(*at), &mut out.stops, Some(&mut out.stop_batches)),
                Err(missing) => {
                    if out.stop_cap.admit_line((format!("{stage:?}"), missing.name, missing.cause), at.cmd(), None) {
                        let _ = writeln!(out.stops, "shader_seal_stop command={} stage={stage:?} refusal={} cause={}",
                            at.cmd(), missing.name, missing.cause);
                    }
                }
            }
        }
        for (at, stage, reason) in &self.substitutes {
            if out.substitute_cap.admit_line((format!("{stage:?}"), reason), at.cmd(), None) {
                let _ = writeln!(out.substitutes, "shader_seal_substitute command={} stage={stage:?} provenance=substitute reason={reason}", at.cmd());
            }
        }
        for &(at, origin, stage, module) in &self.reused {
            if out.reuse_cap.admit_line((format!("{stage:?}"), origin.cmd(), module), at.cmd(), None) {
                let _ = writeln!(out.reused, "shader_seal_reuse command={} origin={} stage={stage:?} result={module:016x}",
                    at.cmd(), origin.cmd());
            }
        }
    }

    /// Drop what `fold_into` took. A first carry's receipt stays alive (only its handle), so its address
    /// keeps naming it in `adopted_at` for the rest of the frame.
    pub(super) fn drain(&mut self) {
        drop(self.decisions.take_committed());
        self.kept.extend(self.carried.drain(..).map(|(_, adopted)| adopted));
        self.stops.clear();
        self.substitutes.clear();
        self.reused.clear();
    }

    /// Held size: (decision events, bytes of the decisions and the per-command lists).
    pub(super) fn held(&self) -> (usize, usize) {
        use std::mem::size_of;
        let (events, bytes) = self.decisions.held();
        (events, bytes + self.carried.capacity() * size_of::<(At, std::sync::Arc<Adopted>)>()
            + self.stops.capacity() * size_of::<Stop>() + self.substitutes.capacity() * size_of::<(At, translate::Stage, &str)>()
            + self.reused.capacity() * size_of::<(At, At, translate::Stage, u64)>()
            + self.kept.capacity() * size_of::<std::sync::Arc<Adopted>>())
    }
}

impl Adopted {
    /// Held size of its sealed batch: (events, bytes).
    pub(super) fn held(&self) -> (usize, usize) {
        self.batch.held()
    }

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

fn adopted_origin(
    scope: &mut super::Scope, at: At, request: Lookup<'_>,
) -> ReceiptOrigin {
    let (version, specialization) = request.identity();
    let row = entries()[receipt_selection::CHECK][0].row;
    let run = scope.sealed_capture.map_or(Run::Fixture, |capture| Run::Replay { capture });
    let selections = &mut scope.translation_selections;
    let mut eval = Evaluation::<On>::begin(&mut selections.decisions, || Input {
        row,
        scenario: "captured",
        class: "selected-receipt",
        occurrence: Occurrence { command: at.cmd(), version, generation: at.submit },
        run,
        provenance: Provenance::Exact { facts: "native selection at its bind, admission or named stop" },
        device_offer: crate::gpu::offer_modes::current().digest_bits(),
        specialization,
    });
    receipt_selection::adopt(&mut eval, request, &mut selections.graphics)
}

pub(crate) fn adopted_graphics(
    scope: &mut super::Scope, at: At, store: &dyn ShaderStore, key: &GraphicsKey,
    program: &GraphicsProgram, pixel: Option<vk::ShaderEXT>, substitute: bool,
) {
    bound_graphics(scope, at, store, key, program, GfxStage::Vertex, program.vertex, substitute);
    if let Some(shader) = pixel {
        bound_graphics(scope, at, store, key, program, GfxStage::Pixel, shader, substitute);
    }
}

fn bound_graphics(
    scope: &mut super::Scope, at: At, store: &dyn ShaderStore, key: &GraphicsKey, program: &GraphicsProgram,
    stage: GfxStage, shader: vk::ShaderEXT, substitute: bool,
) {
    if substitute {
        let stage = match stage { GfxStage::Vertex => translate::Stage::Vertex, GfxStage::Pixel => translate::Stage::Fragment };
        substituted(scope, at, stage, Some(shader), "draw_stand_in", None);
    } else {
        selected(scope, at, Lookup::GraphicsBound { store, key, program, stage, shader });
    }
}

pub(crate) fn refused_form(
    scope: &mut super::Scope, at: At, store: &dyn ShaderStore,
    key: &crate::gpu::native_frame::forms::FormKey, name: &'static str, substitute: bool,
) {
    if substitute {
        substituted(scope, at, translate::Stage::Fragment, None, "draw_stand_in", Some(name));
    } else {
        stopped(scope, at, Lookup::FormStop { store, key, name }, name);
    }
}

pub(crate) fn admitted_compute(
    scope: &mut super::Scope, at: At, store: &dyn ShaderStore, id: &ComputeId,
    form: ComputeLookup<'_>, substitute: Option<&'static str>, shader: vk::ShaderEXT,
) {
    if let Some(reason) = substitute {
        substituted(scope, at, translate::Stage::Compute, Some(shader), reason, None);
    } else {
        selected(scope, at, Lookup::ComputeBound { store, id, form, shader });
    }
}

fn substituted(
    scope: &mut super::Scope, at: At, stage: translate::Stage, shader: Option<vk::ShaderEXT>,
    reason: &'static str, name: Option<&'static str>,
) {
    let origin = adopted_origin(scope, at, Lookup::Substitute { stage, shader, reason });
    scope.translation_selections.substitutes.push((at, stage, reason));
    scope.translation_selections.stops.push(Stop { at, stage, name, origin });
}

pub(crate) fn stopped_compute(
    scope: &mut super::Scope, at: At, store: &dyn ShaderStore, id: &ComputeId, name: &'static str,
    lookup_name: &'static str, selector: Option<u64>,
) {
    stopped(scope, at, Lookup::ComputeStop { store, id, name, lookup_name, selector }, name);
}

pub(crate) fn stopped_selected_compute(
    scope: &mut super::Scope, at: At, store: &dyn ShaderStore, id: &ComputeId, name: &'static str,
    form: ComputeLookup<'_>, shader: vk::ShaderEXT, substitute: Option<&'static str>,
) {
    if let Some(reason) = substitute {
        substituted(scope, at, translate::Stage::Compute, Some(shader), reason, Some(name));
    } else {
        stopped(scope, at, Lookup::ComputeBound { store, id, form, shader }, name);
    }
}

pub(crate) fn stopped_selected_graphics(
    scope: &mut super::Scope, at: At, store: &dyn ShaderStore, key: &GraphicsKey,
    program: &GraphicsProgram, pixel: Option<vk::ShaderEXT>, name: &'static str, substitute: bool,
) {
    for (stage, shader) in [(GfxStage::Vertex, Some(program.vertex)), (GfxStage::Pixel, pixel)] {
        if let Some(shader) = shader {
            let request = Lookup::GraphicsBound { store, key, stage, program, shader };
            if substitute {
                substituted(scope, at, request.stage(), Some(shader), "draw_stand_in", Some(name));
            } else {
                stopped(scope, at, request, name);
            }
        }
    }
}

pub(crate) fn stopped_graphics_key(
    scope: &mut super::Scope, at: At, vertex: u64, pixel: Option<u64>, slot: Option<u8>, name: &'static str,
) {
    for (stage, program) in [(translate::Stage::Vertex, Some(vertex)), (translate::Stage::Fragment, pixel)] {
        if let Some(program) = program {
            stopped(scope, at, Lookup::GraphicsKeyStop { stage, program, slot, cause: name }, name);
        }
    }
}

pub(crate) fn stopped_graphics(
    scope: &mut super::Scope, at: At, store: &dyn ShaderStore, key: &GraphicsKey,
    name: &'static str, substitute: bool,
) {
    for stage in [Some(GfxStage::Vertex), key.pixel.map(|_| GfxStage::Pixel)].into_iter().flatten() {
        let request = Lookup::GraphicsStop { store, key, stage, name };
        if substitute {
            substituted(scope, at, request.stage(), None, "draw_stand_in", Some(name));
        } else {
            stopped(scope, at, request, name);
        }
    }
}

fn stopped(
    scope: &mut super::Scope, at: At, request: Lookup<'_>, name: &'static str,
) {
    let stage = request.stage();
    let origin = adopted_origin(scope, at, request);
    let stage = origin.as_ref().map_or(stage, |record| record.stage);
    scope.translation_selections.stops.push(Stop { at, stage, name: Some(name), origin });
}

fn selected(scope: &mut super::Scope, at: At, request: Lookup<'_>) {
    use std::collections::hash_map::Entry;
    let stage = request.stage();
    let origin = adopted_origin(scope, at, request);
    let selections = &mut scope.translation_selections;
    match origin {
        Ok(adopted) => {
            match selections.adopted_at.entry(std::sync::Arc::as_ptr(&adopted) as usize) {
                Entry::Occupied(entry) => selections.reused.push((at, *entry.get(), adopted.stage, adopted.result)),
                Entry::Vacant(entry) => {
                    entry.insert(at);
                    selections.carried.push((at, adopted));
                }
            }
        }
        origin @ Err(_) => selections.stops.push(Stop { at, stage, name: None, origin }),
    }
}

pub(super) type SealedCheckCap = LineCap<(&'static str, &'static str, &'static str, &'static str, rdna::seal::Outcome)>;

pub(super) fn sealed_check_cap() -> SealedCheckCap {
    LineCap::new("sealed_check")
}

pub(super) fn report_sealed_check_cap(cap: &SealedCheckCap, text: &mut String) {
    cap.report(text, |(check, part, class, branch, outcome)| format!("{check}/{part}/{class}/{branch}/{outcome:?}"));
}

pub(super) fn report_adopted(adopted: &Adopted, text: &mut String) {
    let mut cap = sealed_check_cap();
    report_batch(&adopted.batch, text, Some(adopted), None, &mut cap);
    report_sealed_check_cap(&cap, text);
}

/// An adopted receipt's lines: under its own cap (a first carry), or under a shared one (a stop repeats per command).
fn report_at(adopted: &Adopted, at: Option<At>, text: &mut String, shared: Option<&mut SealedCheckCap>) {
    if let Some(receipt) = &adopted.stored {
        receipt.report(at.expect("a stored receipt is reported only when adopted"), text);
    } else if let Some(cap) = shared {
        report_batch(&adopted.batch, text, Some(adopted), at, cap);
    } else {
        let mut cap = sealed_check_cap();
        report_batch(&adopted.batch, text, Some(adopted), at, &mut cap);
        report_sealed_check_cap(&cap, text);
    }
}

#[cfg(test)]
pub(super) fn report(batch: &WitnessBatch, text: &mut String) {
    let mut cap = sealed_check_cap();
    report_capped(&mut cap, batch, text);
    report_sealed_check_cap(&cap, text);
}

/// The frame batch's sealed_check lines under the frame's running cap (fixm4mem3: folded per command).
pub(super) fn report_capped(cap: &mut SealedCheckCap, batch: &WitnessBatch, text: &mut String) {
    report_batch(batch, text, None, None, cap);
}

fn report_batch(batch: &WitnessBatch, text: &mut String, identity: Option<&Adopted>, at: Option<At>, cap: &mut SealedCheckCap) {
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
            let command = at.as_ref().map_or(input.occurrence.command, At::cmd);
            if !cap.admit((input.row.check, input.row.part, input.class, witness.branch(), witness.outcome()), command, input.run) {
                continue;
            }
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
pub(crate) use tests::{receipt_lookup_fixtures, test_lowering_receipt};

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

    pub(crate) fn test_lowering_receipt(
        words: &[u32], spec: translate::Spec, shader: vk::ShaderEXT,
    ) -> (u64, std::sync::Arc<Adopted>) {
        let store = ArtifactStore::native(words, spec, shader);
        (store.program, store.lookup().unwrap())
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

        fn what_if_stopped_graphics(&self, key: &GraphicsKey, stage: GfxStage, _: &'static str) -> Result<std::sync::Arc<Adopted>, &'static str> {
            if stage == GfxStage::Vertex && key.vertex == self.program {
                self.lookup()
            } else {
                Err(stored::ABSENT)
            }
        }

        fn what_if_form_origin(&self, program: &GraphicsProgram) -> Option<std::sync::Arc<Adopted>> {
            (program.pixel == Some(self.selected) && self.identity.stage == translate::Stage::Fragment)
                .then(|| self.lookup().ok()).flatten()
        }

        fn what_if_form_refusal(&self, key: &forms::FormKey, name: &'static str) -> Option<std::sync::Arc<Adopted>> {
            (key.pixel == self.program && self.identity.stage == translate::Stage::Fragment && name == "form_refused")
                .then(|| self.lookup().ok()).flatten()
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
        assert_eq!(report.matches("branch=shader.receipt.lookup.absent").count(), 2);
        assert!(!report.contains("origin=store:"));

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
            // The receipt-lookup decisions are the only catalogue events here (fixm6t feeds them under the row's own provider); stored projections are separate.
            assert!(collected.lines().filter(|l| l.starts_with("seal_event=")).all(|l| l.contains("receipt_selection.rs::lookup")), "stored projections are separate: {collected}");
            for stage in missing {
                assert!(report.contains(&format!("stage={stage} refusal=lowering_receipts_absent")), "{report}");
                assert!(collected.contains(&format!("stage={stage}")), "{collected}");
            }
            assert_eq!(report.contains("origin=store:"), carried, "{report}");
            assert_eq!(report.matches("branch=shader.receipt.lookup.absent").count(), missing.len());
            assert_eq!(report.contains("provenance=substitute"), substitute);
            assert!(report.contains(refusal));
        }

        let mut scope = super::super::Scope::default();
        let form = forms::FormKey { vertex: key.vertex, pixel: 7, instance_slot: None, shared: None,
            rt: None, classes: 0, dual: false, out: Default::default(), generated: false, pa: Default::default(), swz: [0; 8], kinds: 0, fold: None };
        refused_form(&mut scope, at(), &store, &form, "form_refused", false);
        let mut report = String::new();
        scope.translation_selections.report(&mut report);
        assert!(report.contains("stage=Fragment refusal=lowering_receipts_absent"), "{report}");

        let mut scope = super::super::Scope::default();
        stopped_graphics_key(&mut scope, at(), key.vertex, key.pixel, Some(3), "key_unformed");
        let mut report = String::new();
        scope.translation_selections.report(&mut report);
        assert_eq!(report.matches("branch=shader.receipt.lookup.absent").count(), 2);
        assert_eq!(report.matches("refusal=key_unformed").count(), 2);
        assert!(!report.contains("origin=store:"));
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
        evaluate().confirm_refusal(&expected).unwrap().publish(at(), "translate_failed", &mut scope);
        let decided = scope.translation_selections.stops.last().unwrap();
        let adopted = decided.origin.as_ref().ok().unwrap();
        assert_eq!(adopted.refusal, Some("translate_failed"));
        assert_eq!(scope.translation_selections.decisions.events().next().unwrap().0.branch(),
            "shader.receipt.lookup.present");
        assert!(adopted.batch.events().any(|(event, _, input)|
            event.branch() == "emit.fixed_batched.fail" && input.class == "fixed-batched"));
    }

    pub(crate) fn receipt_lookup_fixtures() -> WitnessBatch {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let words = [0xbf81_0000];
        let code = rdna::decode_native_program(&words).unwrap();
        let plan = rdna::analysis::analyze_native(&code, 0, 0, &Default::default());
        let spec = translate::Spec { batched: true, bindless: true,
            ..common_spec_of(&DeviceFacts::default(), translate::Stage::Compute) };
        let program = content_hash(&words);
        let candidate = lower(None, at(), program, &code, &plan, &spec, "real stopping translation");
        let mut scope = super::super::Scope::default();
        candidate.confirm_refusal("layout_fixed_unsupported:batched").unwrap()
            .publish(at(), "translate_failed", &mut scope);
        Refused::unproved(program, translate::Stage::Compute).publish(
            At { seq: at().seq + 1, ..at() }, "translate_failed", &mut scope);
        scope.translation_selections.decisions
    }

    #[test]
    fn translation_seal_receipt_lookup_audit() {
        use crate::seal_audit::{AuditMode, Proofs, catalogues, verify};

        let batch = receipt_lookup_fixtures();
        assert_eq!(batch.events().map(|(event, _, _)| event.branch()).collect::<Vec<_>>(),
            ["shader.receipt.lookup.present", "shader.receipt.lookup.absent"]);

        let rows = catalogues::parse("wiftrans", include_str!("../catalogue/wiftrans.tsv")).unwrap();
        let row = rows.into_iter().find(|row| row.key.check == receipt_selection::CHECK).unwrap();
        let audit = verify([row], &entries()[receipt_selection::CHECK], [&batch], AuditMode::UNIT, &Proofs::default()).unwrap();
        assert_eq!(audit.gap_rows(), 0, "{}", audit.report());
        use std::io::Write as _;
        std::io::stdout().lock().write_all(audit.report().as_bytes()).unwrap();

        // Off uses the same return value and has no evaluation state.
        let mut off = Evaluation::<rdna::seal::Off>::off();
        let origin = receipt_selection::adopt(&mut off, Lookup::TranslatedStop {
            stage: translate::Stage::Compute, program: content_hash(&[0xbf81_0000]), origin: None,
        }, &mut GraphicsCache::default());
        assert_eq!(origin.err().unwrap().name, stored::ABSENT);
        assert_eq!(std::mem::size_of_val(&off), 0);
    }

    #[test]
    fn translation_seal_second_form_uses_the_actual_fragment_and_stop() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let spec = common_spec_of(&DeviceFacts::default(), translate::Stage::Fragment);
        let words = [0xbf81_0000];
        let shader = vk::ShaderEXT::from_raw(7);
        let store = ArtifactStore::native(&words, spec.clone(), shader);
        let key = GraphicsKey { vertex: 1, pixel: Some(store.program), instance_slot: None, key: None, rt: None };
        let form = forms::FormKey { vertex: key.vertex, pixel: store.program, instance_slot: None, shared: None,
            rt: None, classes: 0, dual: false, out: Default::default(), generated: false, pa: Default::default(), swz: [0; 8], kinds: 0, fold: None };
        let mut graphics = (*forms::tests::base()).clone();
        graphics.pixel = Some(shader);
        graphics.form = Some(forms::MrtMap::of(&spec.mrt, 0));
        let mut scope = super::super::Scope::default();
        let wrong = vk::ShaderEXT::from_raw(8);
        bound_graphics(&mut scope, at(), &store, &key, &graphics, GfxStage::Pixel, wrong, false);
        bound_graphics(&mut scope, at(), &store, &key, &graphics, GfxStage::Pixel, shader, false);
        assert_eq!(scope.translation_selections.carried[0].1.result, store.module);
        refused_form(&mut scope, at(), &store, &form, "form_refused", false);
        refused_form(&mut scope, at(), &store, &form, forms::refusal::PENDING, false);
        stopped_selected_graphics(&mut scope, at(), &store, &key, &graphics, Some(shader), "before_bind", false);
        let selections = &scope.translation_selections;
        assert_eq!(selections.decisions.events().map(|(event, _, _)| event.outcome()).collect::<Vec<_>>(),
            [Outcome::Fail, Outcome::Pass, Outcome::Pass, Outcome::Fail, Outcome::Fail, Outcome::Pass]);
        assert_eq!(selections.stops.last().unwrap().origin.as_ref().ok().unwrap().result, store.module);
    }

    #[test]
    fn translation_seal_compute_named_stops_and_substitutes_consume_a_lookup() {
        use crate::gpu::native_frame::compute::refusal;

        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let spec = common_spec_of(&DeviceFacts::default(), translate::Stage::Compute);
        let shader = vk::ShaderEXT::from_raw(7);
        let store = ArtifactStore::native(&[0xbf81_0000], spec.clone(), shader);
        let id = ComputeId { cs: std::num::NonZeroU64::new(store.program).unwrap(),
            spec: ComputeSpec { wave64: spec.wave64 } };
        let mut scope = super::super::Scope::default();
        stopped_compute(&mut scope, at(), &store, &id, refusal::STORE_HEADER_UNMATCHED,
            refusal::STORE_HEADER_UNMATCHED, None);
        stopped_compute(&mut scope, at(), &store, &id, refusal::STORE_SPEC_UNMATCHED,
            refusal::STORE_SPEC_UNMATCHED, Some(7));
        stopped_selected_compute(&mut scope, at(), &store, &id, "selected_stop", ComputeLookup::Id, shader, None);
        for reason in ["lax_program", "table_probe_shader", "image_table_empty", "compute_resource_substitute"] {
            admitted_compute(&mut scope, at(), &store, &id, ComputeLookup::Id, Some(reason), shader);
        }
        let selections = &scope.translation_selections;
        assert_eq!(selections.decisions.events().map(|(event, _, _)| event.outcome()).collect::<Vec<_>>(),
            [Outcome::Fail, Outcome::Fail, Outcome::Pass, Outcome::Fail, Outcome::Fail, Outcome::Fail, Outcome::Fail]);
        assert_eq!(selections.stops[2].origin.as_ref().ok().unwrap().result, store.module);
        assert_eq!(selections.substitutes.len(), 4);
        assert!(selections.carried.is_empty());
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
