//! Stage and translation check IDs. Rule operands come from the command-time view.

use super::{Outcome, Rule, Scope};
use crate::gpu::native_frame::{compute::{At, Lookup}, stagedecode::StageObject};
use rdna::translate::Spec;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt::Write,
    sync::Arc,
};

const CATALOGUE: &str = include_str!("../catalogue/wiftrans.tsv");

pub(super) fn indirect_start_domain(start: [Option<u32>; 3]) -> Outcome {
    use crate::gpu::native_frame::compute::indirect_start;

    // VkDispatchIndirectCommand contains only counts. The native check reads
    // START solely as an all-zero test. Preserve every known axis. Zero in
    // every unknown axis represents the first class; if it passes, setting
    // any one unknown axis to 1 represents every remaining completion.
    let zero = start.map(Option::unwrap_or_default);
    let pass = indirect_start(zero).is_ok();
    match (pass, start.iter().position(Option::is_none)) {
        (true, Some(axis)) => {
            let mut nonzero = zero;
            nonzero[axis] = 1;
            Outcome::InterfaceDomain {
                success_possible: true,
                failure_possible: indirect_start(nonzero).is_err(),
            }
        }
        _ => Outcome::Exact(pass),
    }
}

#[test]
fn indirect_start_partition_runs_the_native_check_for_every_axis_class() {
    use crate::gpu::native_frame::compute::{indirect_start, refusal};
    let classes = [None, Some(0), Some(1), Some(u32::MAX)];
    for x in classes {
        for y in classes {
            for z in classes {
                let start = [x, y, z];
                let known_nonzero = start.iter().flatten().any(|&word| word != 0);
                let expected = if known_nonzero {
                    Outcome::Exact(false)
                } else if start.contains(&None) {
                    Outcome::InterfaceDomain { success_possible: true, failure_possible: true }
                } else {
                    Outcome::Exact(true)
                };
                assert_eq!(indirect_start_domain(start), expected, "{start:?}");
                if let [Some(x), Some(y), Some(z)] = start {
                    assert_eq!(indirect_start([x, y, z]), if known_nonzero {
                        Err(refusal::INDIRECT_DISPATCH_START_OFFSET)
                    } else {
                        Ok(())
                    });
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Check {
    Route,
    StageEnable,
    LegacyStage,
    Pin,
    Choice,
    SampleMode,
    SamplePosition,
    SampleCoverage,
    InputEnable,
    ExportFormat,
    InputCount,
    InputBits,
    InputOffset,
    InputWrap,
    ProgramAddress,
    Registration,
    ProgramBytes,
    CodeChanged,
    VertexOutput,
    Plan,
    FormatPlan,
    UserSgpr,
    StageSpec,
    Resources,
    TranslationInputs,
    Instruction,
    Translation,
    Offer,
    StagePayload,
    Probe,
    ReaderNoop,
    ReaderSkip,
    ReaderLoadLayout,
    ReaderLoadIndex,
    ReaderLoadCount,
    ReaderControl,
    StreamTail,
    Site(super::wiftrans_stage::Site),
    Rdna(&'static rdna::translate::what_if::Site),
}

impl Check {
    pub(in crate::gpu::native_frame) fn metadata(self) -> (&'static str, &'static str, &'static str) {
        use Check::*;
        let (id, source) = match self {
            Site(site) => (site.id, site.source),
            Rdna(site) => return (site.id, site.refusal, site.source),
            Route => (
                "stage.route",
                "Mesa gfx103 CB_COLOR_CONTROL.MODE; targets::cb_mode",
            ),
            StageEnable => (
                "stage.pixel.enable",
                "AMD gc_10_3_0_sh_mask SPI_SHADER_PGM_HI_PS.MEM_BASE; stagedecode::pixel_addr",
            ),
            LegacyStage => (
                "stage.vertex.legacy",
                "Mesa gfx103 VGT_SHADER_STAGES_EN; stagedecode::vertex_legacy_stages",
            ),
            Pin => (
                "stage.interface.pin",
                "Primary field sources in stagedecode::FIELDS; stagedecode::pin_refused",
            ),
            Choice => (
                "stage.interface.choice",
                "Primary field sources in stagedecode::FIELDS; stagedecode::choice_refused",
            ),
            SampleMode => (
                "stage.pixel.sample_mode",
                "Mesa gfx103 PA_SC_AA_CONFIG.MSAA_NUM_SAMPLES, DB_EQAA.PS_ITER_SAMPLES; msaa::pixel_mode",
            ),
            SamplePosition => (
                "stage.pixel.sample_position",
                "RADV radv_emit_rasterization_samples; SPI_BARYC_CNTL.POS_FLOAT_LOCATION",
            ),
            SampleCoverage => (
                "stage.pixel.sample_coverage",
                "AMD RDNA2 ISA PS input VGPRs; LLPC sample coverage",
            ),
            InputEnable => (
                "stage.pixel.input_enable",
                "Mesa gfx103 SPI_PS_INPUT_ENA, SPI_PS_INPUT_ADDR; stagedecode::pixel_spec_with",
            ),
            ExportFormat => (
                "stage.pixel.export_format",
                "Mesa gfx103 SPI_SHADER_COL_FORMAT; stagedecode::pixel_export_bad",
            ),
            InputCount => (
                "stage.pixel.input_count",
                "Mesa gfx103 SPI_PS_IN_CONTROL.NUM_INTERP; stagedecode::pixel_input_count",
            ),
            InputBits => (
                "stage.pixel.input_bits",
                "Primary field sources in stagedecode::FIELDS; SPI_PS_INPUT_CNTL",
            ),
            InputOffset => (
                "stage.pixel.input_offset",
                "RADV offset_to_ps_input; stagedecode::pixel_input_offset_bad",
            ),
            InputWrap => (
                "stage.pixel.input_wrap",
                "Mesa gfx103 SPI_PS_INPUT_CNTL.CYL_WRAP; VK_KHR_fragment_shader_barycentric",
            ),
            ProgramAddress => (
                "stage.program.address",
                "AMD gc_10_3_0_sh_mask SPI_SHADER_PGM_HI_*.MEM_BASE; stagedecode::program_addr",
            ),
            Registration => (
                "stage.program.registration",
                "AGC sceAgcCreateShader and the saved header; stagedecode::register",
            ),
            ProgramBytes => (
                "stage.program.bytes",
                "Saved AGC program extent; stagedecode::program_words and RDNA2 instruction encoding",
            ),
            CodeChanged => (
                "stage.program.changed",
                "stagedecode::Book and code_changed",
            ),
            VertexOutput => (
                "stage.vertex.output",
                "Mesa gfx103 PA_CL_VS_OUT_CNTL and reported Vulkan features; stagedecode::vs_out_spec",
            ),
            Plan => (
                "stage.plan",
                "RDNA2 ISA instruction operands and resource forms; stagedecode::make_plan",
            ),
            FormatPlan => (
                "stage.plan.format",
                "AMD RDNA2 ISA buffer forms; translate::fmtplan::format_plan",
            ),
            UserSgpr => (
                "stage.user_sgpr",
                "AMD RDNA2 ISA §3.12.2; stagedecode::stage_user and command-time register proof",
            ),
            StageSpec => (
                "stage.spec",
                "stagedecode::vertex_spec and pixel_spec_with; Mesa gfx103",
            ),
            Resources => (
                "stage.resources",
                "stagedecode::facts, native_specs and one_form_images; RDNA2 ISA §8",
            ),
            TranslationInputs => (
                "shader.translation.inputs",
                "allwhy6-plan.md, field domains; rdna::translate::translate_with",
            ),
            Instruction => (
                "shader.translation.instruction",
                "RDNA2 ISA, instruction encodings; rdna::translate::translate_one",
            ),
            Translation => (
                "shader.translation.output",
                "rdna::translate and offer_modes::Modes::translate",
            ),
            Offer => (
                "shader.translation.device_offer",
                "Vulkan enabled features and limits; Offer::module_missing",
            ),
            StagePayload => ("stage.payload", "stagedecode::stage_post and translated"),
            Probe => (
                "shader.probe",
                "allwhy6-plan.md, One walk, bounded GPU work; Vulkan enabled features and limits",
            ),
            ReaderNoop => ("reader.noop", "AMD PAL PM4 packet headers; reader::walk"),
            ReaderSkip => (
                "reader.packet.skip",
                "AMD PAL PM4 packet forms and AGC private packets; reader::replay_reader_skip",
            ),
            ReaderLoadLayout => (
                "reader.load.layout",
                "AGC set_regs_indirect; reader::load_packet",
            ),
            ReaderLoadIndex => (
                "reader.load.index",
                "AMD PAL PM4 LOAD_*_REG_INDEX; AGC set_regs_indirect",
            ),
            ReaderLoadCount => (
                "reader.load.count",
                "AGC set_regs_indirect offset/value pairs",
            ),
            ReaderControl => (
                "reader.control",
                "AMD PAL PM4 COND_EXEC and INDIRECT_BUFFER; AGC BRANCH",
            ),
            StreamTail => (
                "stream_tail",
                "AMD PAL PM4_PFP_TYPE_3_HEADER and CmdUtil::BuildNop; recorded command extent",
            ),
        };
        (id, "-", source)
    }
}

pub(crate) fn record(
    scope: &mut Scope,
    at: At,
    check: Check,
    part: u8,
    outcome: Outcome,
    value: Option<u64>,
    reason: &'static str,
) {
    if matches!(check, Check::TranslationInputs | Check::Instruction)
        && !matches!(outcome, Outcome::Unresolved(_) | Outcome::NotApplicable(_))
        && scope.translation_shadows.record_named_input(check.metadata().0, reason)
    {
        return;
    }
    scope.named(
        at,
        Rule::WifTrans(check),
        part,
        outcome,
        value,
        Some(reason),
    );
}

pub(crate) fn record_reader(
    scope: &mut Scope,
    at: At,
    visit: crate::gpu::native_frame::reader::ReaderPredicateVisit,
) {
    let (check, outcome, operand, reason) = visit.evidence();
    record(scope, at, check, 0, outcome, Some(operand), reason);
    if !crate::gpu::native_frame::reader::fixtrreadb::is_reader_shadow(check) {
        scope
            .checks
            .get_mut(&at)
            .unwrap()
            .last_mut()
            .unwrap()
            .translation_native = Some(super::TranslationPredicate::Reader(visit));
    }
    if let Check::Site(site) = check
        && let Some(proof) = super::wiftrans_stage::missing_reader_proof(site, outcome)
    {
        record(
            scope,
            at,
            check,
            0,
            Outcome::Assumed {
                pass: !proof.1,
                proof: proof.0,
            },
            Some(operand),
            "-",
        );
    }
}

pub(crate) fn record_stage(
    scope: &mut Scope,
    at: At,
    part: u8,
    visit: crate::gpu::native_frame::stagedecode::StagePredicateVisit,
    value: Option<u64>,
    reason: &'static str,
) {
    for check in visit.rules() {
        record(
            scope,
            at,
            check,
            part,
            visit.outcome(),
            value,
            reason,
        );
        if !stage_seal_owns(check.metadata().0) {
            scope.checks.get_mut(&at).unwrap().last_mut().unwrap().translation_native =
                Some(super::TranslationPredicate::Stage(visit));
        }
    }
}

fn stage_seal_owns(id: &str) -> bool {
    matches!(id,
        "shader.probe" | "shader.translation.output" | "site.011f09ed1c94.1" | "site.0888d137f07f.1" | "site.0a65e2fa520a.1"
        | "site.0ad7a1c40140.1" | "site.0cd1bb63ccc3.1" | "site.107b9798a078.1" | "site.107b9798a078.2" | "site.107b9798a078.3"
        | "site.107b9798a078.4" | "site.107b9798a078.5" | "site.107b9798a078.6" | "site.107b9798a078.7" | "site.1bf537ab6850.1"
        | "site.1ca5613b7342.1" | "site.1d55d6b1bb0e.1" | "site.1dc1b6550a45.1" | "site.1dc1b6550a45.2" | "site.1dc1b6550a45.3"
        | "site.292cb97c3e04.1" | "site.2b49ed1e7fe5.1" | "site.2c6dcbcf3097.1" | "site.2eb979c4be29.1" | "site.302200e8c317.1"
        | "site.33a0b824ce44.1" | "site.36a0bdc41c29.1" | "site.37346a6d50c8.1" | "site.3e7c7c092487.1" | "site.41ae13868221.1"
        | "site.46c0302eea49.1" | "site.4a41153498a7.1" | "site.4c6266e028f1.1" | "site.4d092eec2244.1" | "site.5e6155cb608f.1"
        | "site.62daf0982e2b.1" | "site.66ec0bdb564b.1" | "site.67fafe0f3920.1" | "site.6ef8caf1382c.1" | "site.6ef8caf1382c.2"
        | "site.6ef8caf1382c.3" | "site.7002fa6227ce.1" | "site.75aa0ca0eaba.1" | "site.7b82e1ea889f.1" | "site.7f9e0e3a691a.1"
        | "site.8398f5eb52ac.1" | "site.8fb6a63f63b4.1" | "site.a328b60732e3.1" | "site.a3fd7853eda3.1" | "site.a5aeb80fe119.1"
        | "site.aab03c0340d9.1" | "site.aec204626de5.1" | "site.b18165fec6c5.1" | "site.b4d263650b42.1" | "site.c419b43ebd47.1"
        | "site.c94506ca2482.1" | "site.c95f8de7e236.1" | "site.ca53407c26c5.1" | "site.cc16e4cd942b.1" | "site.ce30bf9c8bab.1"
        | "site.d5f72c6890f1.1" | "site.d661de2999b5.1" | "site.d7bfeb832f9f.1" | "site.db38f6822cc3.1" | "site.dfe0db6c2345.1"
        | "site.e33ec101c200.1" | "site.e892b4b39b54.1" | "site.f30ea49aa576.1" | "site.f6a96e4e43ce.1" | "stage.interface.choice"
        | "stage.interface.pin" | "stage.pixel.enable" | "stage.pixel.input_bits" | "stage.pixel.input_count" | "stage.pixel.input_enable"
        | "stage.pixel.input_offset" | "stage.pixel.input_wrap" | "stage.pixel.sample_coverage" | "stage.pixel.sample_mode" | "stage.pixel.sample_position"
        | "stage.plan" | "stage.plan.format" | "stage.program.address" | "stage.program.changed" | "stage.program.registration"
        | "stage.route" | "stage.vertex.legacy" | "stage.vertex.output" | "stage.spec" | "stage.pixel.export_format"
        | "shader.translation.device_offer" | "site.675ad07e1f12.1"
        | "stage.user_sgpr" | "site.c049fb21eae8.1" | "site.5a348f3303c8.1" | "site.cfad549d555e.1"
        | "site.41880da2d790.1" | "site.76344439782b.1" | "site.60755f488d84.1" | "site.ba3a5a28ad92.1"
        | "site.8a05363d59c6.1" | "site.497449ba4551.1" | "site.e0b6c2d747d7.1" | "site.57c7242be640.1"
        | "site.da28c560f34c.1" | "site.8c015950d919.1"
    )
}

/// Quantify exactly the field consumed by the predicate. `known` is a proved
/// projection from the register, never an unproved register-file default.
pub(crate) fn finite(known: Option<u32>, encodings: u8, passes: impl Fn(u32) -> bool) -> Outcome {
    if let Some(value) = known {
        return Outcome::Exact(passes(value));
    }
    let pass_bits = (0..encodings)
        .filter(|&n| passes(u32::from(n)))
        .fold(0, |bits, n| bits | (1u64 << n));
    Outcome::Finite {
        encodings,
        pass_bits,
    }
}

pub(super) type ShaderSealCap = crate::seal_audit::replay::LineCap<(&'static str, &'static str, rdna::seal::Outcome, &'static str)>;

pub(super) fn shader_seal_cap() -> ShaderSealCap {
    crate::seal_audit::replay::LineCap::new("shader_seal")
}

#[cfg(test)]
pub(super) fn report_sealed(batch: &rdna::seal::WitnessBatch, text: &mut String) {
    let mut cap = shader_seal_cap();
    report_sealed_capped(&mut cap, batch, text);
    report_shader_seal_cap(&cap, text);
}

/// One batch's shader_seal lines under the frame's running cap (fixm4mem3: folded per command).
pub(super) fn report_sealed_capped(cap: &mut ShaderSealCap, batch: &rdna::seal::WitnessBatch, text: &mut String) {
    for (event, sequence, input) in batch.events().filter(|(_, _, input)| input.row.family == "wiftrans") {
        if !cap.admit((input.row.check, event.branch(), event.outcome(), input.class), input.occurrence.command, input.run) {
            continue;
        }
        let _ = writeln!(text,
            "shader_seal check={} branch={} outcome={:?} class={} kind={} command={} version={} generation={:#x} offer={:#x} sequence={} scenario={}",
            input.row.check, event.branch(), event.outcome(), input.class, input.provenance.kind().code(),
            input.occurrence.command, input.occurrence.version, input.occurrence.generation, input.device_offer, sequence, input.scenario);
    }
}

pub(super) fn report_shader_seal_cap(cap: &ShaderSealCap, text: &mut String) {
    cap.report(text, |(check, branch, outcome, class)| format!("{check}/{branch}/{outcome:?}/{class}"));
}

pub(super) fn coverage(visits: &BTreeSet<(&'static str, &'static str)>, text: &mut String) {
    let mut registered = BTreeSet::new();
    let mut source_only = BTreeSet::new();
    let mut residuals = 0;
    for line in CATALOGUE.lines().skip(1) {
        let fields = line.split('\t').collect::<Vec<_>>();
        if fields[5] == "visitor" || fields[5] == "disposition" || fields[5].starts_with("static:") || fields[5].starts_with("decision:") {
            registered.insert(fields[1]);
        } else if fields[5] == "sealed" {
            source_only.insert(fields[1]);
        } else if let Some(reason) = fields[5].strip_prefix("live-only:") {
            registered.insert(fields[1]);
            let _ = writeln!(text, "shader_catalogue_scope={} outcome=LIVE-ONLY reason={reason}", fields[1]);
        } else if let Some(reason) = fields[5].strip_prefix("residual:") {
            registered.insert(fields[1]);
            residuals += 1;
            let _ = writeln!(
                text,
                "shader_catalogue_residual={} reason={reason}",
                fields[1]
            );
        } else {
            source_only.insert(fields[1]);
        }
    }
    let mut matched = BTreeSet::new();
    let mut unregistered = 0;
    for &(id, reason) in visits {
        if let Some(&id) = registered.get(id) {
            matched.insert(id);
        } else if let Some(&key) = registered.get(format!("{id}:{reason}").as_str()) {
            matched.insert(key);
        } else if !source_only.contains(id) {
            unregistered += 1;
            let _ = writeln!(text, "shader_coverage_unknown_rule={id} reason={reason}");
        }
    }
    let _ = writeln!(
        text,
        "shader_catalogue visitor_ids={} visited_ids={} uninstantiated_ids={} visited_unregistered={} source_sites_without_instance_audit={} named_residuals={residuals}",
        registered.len(),
        matched.len(),
        registered.len() - matched.len(),
        unregistered,
        source_only.len(),
    );
}

#[derive(Default)]
pub(crate) struct ShaderChecks {
    run: Option<rdna::seal::Run>,
    pub(in crate::gpu::native_frame) held_compute: Option<Result<crate::gpu::native_frame::issue::sched::held_compute::HeldComputeHeaders, &'static str>>,
    by_hash: HashMap<(u64, TranslationRoute), Vec<Cached>>,
    plan_domains: HashMap<(u64, u16), Vec<PlanDomain>>,
    headers: HashMap<(u64, Option<u32>), HeaderInspection>,
    detail: BTreeMap<(At, u8), Vec<Arc<str>>>,
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub(crate) enum TranslationRoute {
    Graphics,
    GraphicsExactOffer,
    StoredComputeLod,
    ComputeLowering,
}

struct HeaderInspection {
    version: (u64, usize, u64),
    object: (StageObject, Lookup),
}

struct PlanDomain {
    words: Box<[u32]>,
    plan: u64,
    format: u64,
}

struct Cached {
    words: Box<[u32]>,
    spec: Spec,
    translated: Arc<Translation>,
}

pub(crate) struct Translation {
    pub translated: bool,
    pub offer: Option<Result<(), &'static str>>,
    pub detail: Vec<Arc<str>>,
    pub visits: [Option<crate::gpu::native_frame::stagedecode::StagePredicateVisit>; 3],
    pub emission: Vec<rdna::translate::what_if::Visit>,
}

pub(crate) fn graphics_header(
    scope: &mut Scope, addr: u64, sub: Option<u32>, version: Option<(u64, usize, u64)>,
    inspect: impl FnOnce(&mut rdna::seal::WitnessBatch) -> Option<(StageObject, Lookup)>,
) -> Option<(StageObject, Lookup)> {
    let batch = &mut scope.sealed;
    scope.shader_checks.header(addr, sub, version, || inspect(batch))
}

pub(crate) fn graphics_translation(
    scope: &mut Scope, route: TranslationRoute, hash: u64, words: &[u32], spec: Spec,
    build: impl FnOnce(&Spec, &mut rdna::seal::WitnessBatch, &mut crate::seal_audit::translation_replay::Capture) -> Translation,
) -> Arc<Translation> {
    let batch = &mut scope.sealed;
    let capture = &mut scope.translation_seal;
    scope.shader_checks.translation(route, hash, words, spec, |spec| build(spec, batch, capture))
}

pub(crate) fn graphics_plan_domain(
    scope: &mut Scope, hash: u64, words: &[u32], base: u16,
    evaluate: impl FnOnce(&mut rdna::seal::WitnessBatch) -> (u64, u64),
) -> (u64, u64) {
    let batch = &mut scope.sealed;
    scope.shader_checks.plan_domain(hash, words, base, || evaluate(batch))
}

impl ShaderChecks {
    pub(crate) fn start_sealed_replay(&mut self) {
        use std::sync::atomic::{AtomicU64, Ordering};
        static CAPTURE: AtomicU64 = AtomicU64::new(1);
        self.run = Some(rdna::seal::Run::Replay { capture: CAPTURE.fetch_add(1, Ordering::Relaxed) });
    }

    pub(crate) fn seal_run(&self) -> Option<rdna::seal::Run> {
        self.run
    }
    pub(crate) fn header(
        &mut self,
        addr: u64,
        sub: Option<u32>,
        version: Option<(u64, usize, u64)>,
        inspect: impl FnOnce() -> Option<(StageObject, Lookup)>,
    ) -> Option<(StageObject, Lookup)> {
        let Some(version) = version else { return inspect() };
        let key = (addr, sub);
        if let Some(entry) = self.headers.get(&key).filter(|entry| entry.version == version) {
            return Some(entry.object);
        }
        let result = inspect()?;
        // Missing metadata can become available during the walk. Retain only
        // a positively identified object, for this exact submission version.
        if matches!(result, (StageObject::Found { slot_check: Ok(_), .. }, Lookup::Registered { .. })) {
            self.headers.insert(key, HeaderInspection { version, object: result });
        }
        Some(result)
    }

    pub(crate) fn plan_domain(
        &mut self,
        hash: u64,
        words: &[u32],
        base: u16,
        evaluate: impl FnOnce() -> (u64, u64),
    ) -> (u64, u64) {
        let entries = self.plan_domains.entry((hash, base)).or_default();
        if let Some(entry) = entries.iter().find(|entry| *entry.words == *words) {
            return (entry.plan, entry.format);
        }
        let (plan, format) = evaluate();
        entries.push(PlanDomain {
            words: words.into(),
            plan,
            format,
        });
        (plan, format)
    }

    pub(crate) fn translation(
        &mut self,
        route: TranslationRoute,
        hash: u64,
        words: &[u32],
        spec: Spec,
        build: impl FnOnce(&Spec) -> Translation,
    ) -> Arc<Translation> {
        // Stored LOD and full compute lowering retain different events even
        // when their program and specialization are identical.
        let entries = self.by_hash.entry((hash, route)).or_default();
        if let Some(entry) = entries
            .iter()
            .find(|entry| *entry.words == *words && entry.spec == spec)
        {
            return entry.translated.clone();
        }
        let translated = Arc::new(build(&spec));
        entries.push(Cached {
            words: words.into(),
            spec,
            translated: translated.clone(),
        });
        translated
    }

    pub(crate) fn detail(&mut self, at: At, stage: u8, detail: &[Arc<str>]) {
        if !detail.is_empty() {
            self.detail
                .entry((at, stage))
                .or_default()
                .extend_from_slice(detail);
        }
    }

    pub(super) fn report(self, text: &mut String) {
        for ((at, stage), details) in self.detail {
            for detail in details {
                let _ = writeln!(
                    text,
                    "shader_translation_detail={} stage={stage} detail={detail:?}",
                    super::Command(at)
                );
            }
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::wiftrans_stage as sites;
    use super::*;
    use crate::gpu::native_frame::{
        SparseHost,
        effects::{Host, Words},
        issue::allwhy::{CollectWithWhatIf, Frame},
        reader::{CommandCtx, CommandHook, Reader},
        savefmt::RegSeed,
    };
    use crate::hle::libs::agc_cmd::{DS_MAGIC, op, pop};
    use std::sync::Mutex;

    struct Capture(Arc<Mutex<Scope>>);

    impl CommandHook for Capture {
        fn command(&mut self, _: &CommandCtx<'_>) {}
        fn what_if_packet(
            &mut self,
            at: At,
            opcode: u32,
            header: u32,
            words: u64,
            predicated: bool,
        ) {
            self.0
                .lock()
                .unwrap()
                .packet(at, opcode, header, words, predicated);
        }
        fn what_if_packet_end(
            &mut self,
            at: At,
            flow: crate::gpu::native_frame::reader::Flow,
            private_opcode: Option<u32>,
        ) {
            self.0.lock().unwrap().packet_end(at, flow, private_opcode);
        }
        fn what_if_tail(&mut self, at: At, end: Option<u128>, reason: &'static str) {
            self.0.lock().unwrap().tail(at, end, reason);
        }
        fn what_if_reader(
            &mut self,
            at: At,
            check: Check,
            outcome: Outcome,
            operand: Option<u64>,
            reason: &'static str,
        ) {
            record(
                &mut self.0.lock().unwrap(),
                at,
                check,
                0,
                outcome,
                operand,
                reason,
            );
        }

        fn what_if_reader_predicate(
            &mut self,
            at: At,
            visit: crate::gpu::native_frame::reader::ReaderPredicateVisit,
        ) {
            record_reader(&mut self.0.lock().unwrap(), at, visit);
        }

        fn with_what_if_reader_batch(&mut self, evaluate: &mut dyn FnMut(&mut rdna::seal::WitnessBatch, rdna::seal::Run)) {
            evaluate(&mut self.0.lock().unwrap().sealed, rdna::seal::Run::Fixture);
        }

        fn with_what_if_reader_seal(&mut self, evaluate: &mut dyn FnMut(&mut rdna::seal::WitnessBatch, rdna::seal::Run)) {
            self.with_what_if_reader_batch(evaluate);
        }
    }

    fn read(words: &[u32], dwords: u32, limit: u64) -> String {
        read_fixture(words, dwords, limit, &[])
    }

    fn read_fixture(words: &[u32], dwords: u32, limit: u64, data: &[(u64, &[u32])]) -> String {
        read_with_proof(words, dwords, limit, data, None, None)
    }

    struct ReadProof {
        memory: SparseHost,
        hidden: Option<u64>,
        invalid_span: Option<(u64, u64)>,
        view_base: u64,
        view: Vec<u32>,
        saved_words: Vec<u32>,
        rewind: RewindFixture,
        rewind_reads: std::sync::atomic::AtomicUsize,
    }

    #[derive(Clone, Copy)]
    enum RewindFixture {
        Unchanged,
        CpuWroteValid,
        UnprovedWait,
    }

    impl Host for ReadProof {
        fn valid(&self, a: u64, n: u64) -> bool {
            self.invalid_span != Some((a, n)) && self.memory.valid(a, n)
        }
        fn mapped(&self, a: u64, n: u64) -> bool {
            self.memory.mapped(a, n)
        }
        fn view(&self, a: u64, n: u64) -> Option<Words> {
            let first = usize::try_from(a.checked_sub(self.view_base)? / 4).ok()?;
            let len = usize::try_from(n).ok()?;
            let slice = self.view.get(first..first.checked_add(len)?)?;
            Some(Words::new(slice.as_ptr().cast(), slice.len()))
        }
        fn check_read(&self, a: u64, _: u64, _: &'static str) -> bool {
            self.hidden != Some(a)
                && !(a == self.view_base + 4 && matches!(self.rewind, RewindFixture::UnprovedWait))
        }
        fn what_if_command_word(&self, a: u64) -> Result<(u32, bool), &'static str> {
            let first = usize::try_from(a.checked_sub(self.view_base).ok_or("command_word_source_unavailable")? / 4).unwrap();
            self.saved_words.get(first).map(|&word| (word, self.hidden == Some(a))).ok_or("command_word_source_unavailable")
        }
        fn rd32(&self, a: u64) -> u32 {
            assert_ne!(Some(a), self.hidden, "unproved CPU read");
            if a == self.view_base + 4
                && matches!(self.rewind, RewindFixture::CpuWroteValid)
                && self
                    .rewind_reads
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                    > 0
            {
                return 1 << 31;
            }
            self.memory.rd32(a)
        }
        fn rd64(&self, a: u64) -> u64 {
            assert_ne!(Some(a), self.hidden, "unproved CPU read");
            self.memory.rd64(a)
        }
        fn wr32(&self, a: u64, v: u32) {
            self.memory.wr32(a, v);
        }
        fn wr64(&self, a: u64, v: u64) {
            self.memory.wr64(a, v);
        }
        fn copy(&self, dst: u64, src: u64, n: u64) {
            self.memory.copy(dst, src, n);
        }
        fn clock(&self) -> u64 {
            self.memory.clock()
        }
        fn shutting_down(&self) -> bool {
            false
        }
        fn eop(&self, _: u32) {
            unreachable!("reader fixture does not signal interrupts")
        }
        fn flip(&self, _: i32, _: i32, _: i64) -> Result<crate::gpu::native_frame::FlipInfo, i32> {
            unreachable!("reader fixture does not flip")
        }
        fn display_busy(&self, _: i32, _: i32) -> bool {
            false
        }
        fn note_flip(&self) -> u64 {
            unreachable!("reader fixture does not flip")
        }
        fn pause(&self, _: u32) {}
        fn wait_budget(&self) -> std::time::Duration {
            std::time::Duration::ZERO
        }
    }

    fn read_with_proof(
        words: &[u32],
        dwords: u32,
        limit: u64,
        data: &[(u64, &[u32])],
        hidden: Option<u64>,
        invalid_span: Option<(u64, u64)>,
    ) -> String {
        read_with_fixture(
            words,
            dwords,
            limit,
            data,
            hidden,
            invalid_span,
            RewindFixture::Unchanged,
        )
    }

    fn read_with_fixture(
        words: &[u32],
        dwords: u32,
        limit: u64,
        data: &[(u64, &[u32])],
        hidden: Option<u64>,
        invalid_span: Option<(u64, u64)>,
        rewind: RewindFixture,
    ) -> String {
        let base = 0x1000;
        let run_host = || {
            let memory = SparseHost::new();
            memory.put(base, words);
            for &(addr, payload) in data {
                memory.put(addr, payload);
            }
            memory.set_limits(limit, limit);
            let view = if dwords > crate::gpu::native_frame::reader::FETCH_DWORDS {
                words.to_vec()
            } else {
                Vec::new()
            };
            Arc::new(ReadProof {
                memory,
                hidden,
                invalid_span,
                view_base: base,
                view,
                saved_words: words.to_vec(),
                rewind,
                rewind_reads: Default::default(),
            })
        };
        let mut plain = Reader::new("reader-control", 0, true, run_host(), Default::default());
        let evidence = Arc::new(Mutex::new(Scope::default()));
        let mut reader = Reader::<CollectWithWhatIf>::with_diagnostics(
            "wiftrans-reader",
            0,
            true,
            run_host(),
            Default::default(),
        );
        reader.hook = Some(Box::new(Capture(evidence.clone())));
        reader.run(base, dwords);
        plain.run(base, dwords);
        let state: RegSeed = reader.state();
        assert_eq!(state, plain.state());
        assert_eq!(reader.stops, plain.stops);
        assert_eq!(reader.counts.packets, plain.counts.packets);
        let mut text = String::new();
        let mut totals = super::super::Summary::default();
        let mut scope = std::mem::take(&mut *evidence.lock().unwrap());
        super::super::witness_audit::collect(&scope);
        scope.canonical(&Frame::new(0));
        scope.report(0, &mut text, &mut totals);
        text
    }

    fn outcome<'a>(report: &'a str, site: sites::Site) -> &'a str {
        let row = report
            .lines()
            .find(|line| line.starts_with(&format!("check={} ", site.id)))
            .unwrap_or_else(|| panic!("missing {} in {report}", site.id));
        let template = row.split_whitespace().nth(3).unwrap();
        report
            .lines()
            .find_map(|line| {
                line.strip_prefix(template)
                    .and_then(|line| line.strip_prefix(' '))
            })
            .unwrap_or_else(|| panic!("missing {template} in {report}"))
    }

    fn check(report: &str, site: sites::Site, pass: bool) {
        let label = if pass {
            "outcome=PASS "
        } else {
            "outcome=FAIL "
        };
        assert!(
            outcome(report, site).contains(label),
            "{}",
            outcome(report, site)
        );
    }

    fn whole(words: &[u32]) -> String {
        read(words, words.len() as u32, 0x2000)
    }

    fn packet(opcode: u32, payload: u32) -> u32 {
        3 << 30 | ((payload - 1) << 16) | opcode << 8
    }

    pub(crate) fn audit_reader_fixtures() {
        real_reader_names_suffix_after_filler_and_does_not_invent_a_packet();
        // An identified malformed header consumes the suffix and refuses;
        // a REWIND stop leaves a complete held packet in the suffix.
        whole(&[1 << 30]);
        whole(&[packet(op::REWIND, 1), 0, packet(op::NOP, 1), 0]);
        real_reader_marks_only_the_unreadable_chain_or_truncated_buffer_range();
        register_load_visits_all_index_encodings_and_the_zero_pair_noop();
        reader_source_sites_share_packet_and_register_guards();
        reader_source_sites_preserve_event_forms_and_indirect_buffer_routes();
        reader_source_sites_bound_address_and_length_without_inventing_commands();
        reader_payload_route_and_structural_exits_link_to_the_canonical_packet();
        reader_proof_losses_keep_ranges_and_do_not_read_hidden_words();
        reader_routes_cover_register_control_context_shadow_and_packet_forms();
        reader_branches_keep_the_exact_masked_domain_and_rare_interior_witness();

        read(&[], 0, 0x2000);
        let rewind = [packet(op::REWIND, 1), 1 << 31, packet(op::NOP, 1), 0];
        read_with_proof(&rewind, 4, 0x2000, &[], Some(0x1008), Some((0x1000, 16)));
        read_with_proof(&rewind, 4, 0x2000, &[], Some(0x100c), Some((0x1000, 16)));
        read_with_proof(&rewind, 4, 0x2000, &[], Some(0x1000), None);
        read_with_proof(
            &[packet(op::NOP, 4), 0],
            2,
            0x2000,
            &[],
            None,
            Some((0x1000, 20)),
        );
        for rewind in [RewindFixture::CpuWroteValid, RewindFixture::UnprovedWait] {
            read_with_fixture(
                &[packet(op::REWIND, 1), 0],
                2,
                0x2000,
                &[],
                None,
                None,
                rewind,
            );
        }
        read_with_proof(
            &[packet(op::SET_SH_REG, 2), 1, 777, 2 << 30],
            4,
            0x2000,
            &[],
            None,
            Some((0x1000, 16)),
        );
        let mut mapped_pairs = vec![2 << 30; 520];
        mapped_pairs[..4].copy_from_slice(&[packet(op::LOAD_SH_REG_INDEX, 3), 0x1640, 0, 1]);
        mapped_pairs[400] = 0;
        mapped_pairs[401] = 123;
        whole(&mapped_pairs);

        // A legal zero-length call and a deep call nest use the same PM4
        // descriptor shape. The fixture does not set Reader internals.
        let ib = |target, count| [packet(op::INDIRECT_BUFFER, 3), target, 0, count];
        whole(&ib(0x1100, 0));
        let chain: Vec<_> = (0..32).map(|i| ib(0x1120 + i * 0x20, 4)).collect();
        let buffers: Vec<_> = chain
            .iter()
            .enumerate()
            .map(|(i, words)| (0x1100 + i as u64 * 0x20, &words[..]))
            .collect();
        read_fixture(&ib(0x1100, 4), 4, 0x2000, &buffers);
        read_with_proof(
            &ib(0x1100, 1 << 20 | 1),
            4,
            0x2000,
            &[(0x1100, &[2 << 30])],
            Some(0x1100),
            None,
        );
        read(&ib(0x4000, 1), 4, 0x2000);

        // ALWAYS, register address zero, no write; both layouts are PM4.
        whole(&[packet(op::WAIT_REG_MEM, 6), 0, 0, 0, 0, 0, 0]);
        whole(&[packet(op::WAIT_REG_MEM64, 8), 0, 0, 0, 0, 0, 0, 0, 0]);
        whole(&[
            packet(op::NOP, 4),
            DS_MAGIC,
            pop::WAIT_SAFE_FOR_RENDERING,
            0,
            0,
        ]);
        // The reader's shared size gate has no short draw/dispatch branch.
        // Those opcodes check their own lengths after the shared gate.
        use crate::gpu::native_frame::{pm4_min::payload_fits, reader::draw_or_dispatch};
        for opcode in 0..=u32::from(u8::MAX) {
            if draw_or_dispatch(opcode) {
                assert!(payload_fits(opcode, 1));
            }
        }
        whole(&[packet(op::SET_UCONFIG_REG_INDEX, 2), 3 << 28, 1]);
        whole(&[packet(op::SET_UCONFIG_REG_INDEX, 2), 3 << 28 | 0xffff, 1]);
        for payload in [6, 7] {
            let mut draw = vec![
                packet(op::NOP, payload + 2),
                DS_MAGIC,
                pop::DRAW_INDEX_MULTI_INSTANCED,
            ];
            draw.resize((payload + 3) as usize, 0);
            whole(&draw);
        }
        read_fixture(
            &[
                packet(op::SET_PREDICATION, 4),
                1 << 16,
                0x1800,
                0,
                4,
                packet(op::SET_SH_REG, 2) | 1,
                1,
                778,
            ],
            8,
            0x2000,
            &[(0x1800, &[1])],
        );
        versioned_reader_table();
    }

    fn versioned_reader_table() {
        use crate::gpu::native_frame::{
            reader::CpuPages,
            savefmt::{CPUV_PAGE, CpuVer},
        };
        let host = SparseHost::new();
        host.set_limits(0x4000, 0x4000);
        host.put(0x1000, &[packet(op::LOAD_SH_REG_INDEX, 3), 0x2000, 0, 1]);
        host.put(0x2000, &[2, 123]);
        let mut bytes = vec![0; CPUV_PAGE];
        bytes[..4].copy_from_slice(&2u32.to_le_bytes());
        bytes[4..8].copy_from_slice(&456u32.to_le_bytes());
        let pages = CpuPages::new(
            Arc::new(vec![CpuVer {
                page: 0x2000,
                first_sub: 0,
                last_sub: 0,
                bytes,
            }]),
            &[("cpu_rewrote_between_reads".into(), 0x2000)],
            HashMap::from([((0, 0), 0)]),
        )
        .expect("recorded CPU page version");
        let evidence = Arc::new(Mutex::new(Scope::default()));
        let mut reader = Reader::<CollectWithWhatIf>::with_diagnostics(
            "versioned-register-table",
            0,
            true,
            Arc::new(host),
            Default::default(),
        );
        reader.cpu_pages = Some(Arc::new(pages));
        reader.hook = Some(Box::new(Capture(evidence.clone())));
        reader.run(0x1000, 4);
        assert_eq!(reader.regs.sh[2], 456);
        super::super::witness_audit::collect(&evidence.lock().unwrap());
    }

    #[test]
    fn real_reader_names_suffix_after_filler_and_does_not_invent_a_packet() {
        let out = read(&[2 << 30, 1 << 30, 0, 0], 4, 0x2000);
        assert!(out.contains("bytes=[0x1004,0x1010)"), "{out}");
        assert!(
            out.contains(crate::gpu::native_frame::name::STOP_BAD_HEADER),
            "{out}"
        );
        assert!(out.contains("type2_filler"), "{out}");
        assert!(!out.contains("bytes=[0x1000,0x1010)"), "{out}");
        assert_eq!(out.matches("shader_seal check=stream_tail ").count(), 1, "{out}");
        assert!(out.contains("shader_seal check=stream_tail branch=translation.reader.extent.undefined outcome=Route(\"undefined\")"), "{out}");
        let unchanged = read(&[2 << 30, 0xffff_1000], 2, 0x2000);
        assert!(!unchanged.contains("stream_tail="), "{unchanged}");
        assert!(!unchanged.contains("check=stream_tail "), "{unchanged}");
    }

    #[test]
    fn real_reader_marks_only_the_unreadable_chain_or_truncated_buffer_range() {
        let chain = read(
            &[packet(op::INDIRECT_BUFFER, 3), 0x4000, 0, 1 << 20 | 7],
            4,
            0x2000,
        );
        assert!(chain.contains("bytes=[0x4000,0x401c)"), "{chain}");
        assert!(
            chain.contains(crate::gpu::native_frame::name::STOP_INDIRECT_UNREADABLE),
            "{chain}"
        );
        let truncated = read(&[packet(op::NOP, 4), 0], 2, 0x2000);
        assert!(truncated.contains("bytes=[0x1000,0x1008)"), "{truncated}");
        assert!(
            truncated.contains(crate::gpu::native_frame::name::PACKET_PAST_RANGE_END),
            "{truncated}"
        );
        let unmapped = read(&[0, 0, 0], 3, 0x1008);
        assert!(unmapped.contains("bytes=[0x1000,0x100c)"), "{unmapped}");
    }

    #[test]
    fn register_load_visits_all_index_encodings_and_the_zero_pair_noop() {
        for index in 0..4 {
            let out = read(&[packet(op::LOAD_SH_REG_INDEX, 3), index, 0, 0], 4, 0x2000);
            assert!(out.contains("reader.load.layout"), "{out}");
            assert!(out.contains("reader.load.index"), "{out}");
            assert_eq!(out.contains("empty_register_load"), index == 0, "{out}");
            assert!(!out.contains("stream_tail="), "{out}");
        }
        let incomplete = read(&[packet(op::LOAD_SH_REG_INDEX, 3)], 1, 0x2000);
        assert!(incomplete.contains("reader.load.index"), "{incomplete}");
        assert!(
            incomplete.contains("domain=0..3 pass_bits=0x1 fail_bits=0xe"),
            "{incomplete}"
        );
        assert!(incomplete.contains("bytes=[0x1000,0x1004)"), "{incomplete}");
        assert!(!incomplete.contains("reader_flow="), "{incomplete}");
    }

    #[test]
    fn reader_source_sites_share_packet_and_register_guards() {
        for (size, fits) in [(1, false), (2, false), (3, true), (4, true)] {
            let mut words = vec![packet(op::SET_BASE, size), 5, 0, 0, 0];
            words.truncate(size as usize + 1);
            check(&whole(&words), sites::PACKET_SIZE, fits);
        }
        for (op, site, high) in [
            (op::SET_CONTEXT_REG, sites::CONTEXT_RESERVED, 16),
            (op::SET_SH_REG, sites::SH_RESERVED, 23),
            (op::SET_SH_REG_INDEX, sites::SH_RESERVED, 23),
            (op::SET_UCONFIG_REG, sites::UCONFIG_RESERVED, 16),
            (op::SET_UCONFIG_REG_INDEX, sites::UCONFIG_INDEX_RESERVED, 16),
        ] {
            check(&whole(&[packet(op, 2), 1, 777]), site, true);
            let high_bits = if op == op::SET_UCONFIG_REG_INDEX {
                12
            } else {
                32 - high
            };
            for bit in high..high + high_bits {
                check(&whole(&[packet(op, 2), 1 << bit | 1, 777]), site, false);
            }
        }
        let short = whole(&[packet(op::NOP, 2), DS_MAGIC, pop::BRANCH]);
        check(&short, sites::PRIVATE_SIZE, false);
        for size in [1, 2, 4] {
            let mut words = vec![packet(op::LOAD_SH_REG_INDEX, size)];
            words.resize(size as usize + 1, 0);
            check(&whole(&words), sites::LOAD_SIZE, false);
        }
        for index in 0..4 {
            let out = whole(&[packet(op::LOAD_SH_REG_INDEX, 3), index, 0, 0]);
            check(&out, sites::LOAD_SIZE, true);
            check(&out, sites::LOAD_FLAGS, index == 0);
            if index == 0 {
                assert!(outcome(&out, sites::LOAD_PAIRS).contains("taken=true"));
            }
        }
        let cmd = [packet(op::LOAD_SH_REG_INDEX, 3), 0x1800, 0, 1];
        for (offset, pass) in [(0x3ff, true), (0x400, false)] {
            let out = read_fixture(&cmd, 4, 0x2000, &[(0x1800, &[offset, 123])]);
            assert!(outcome(&out, sites::LOAD_PAIRS).contains("taken=false"));
            check(&out, sites::LOAD_MAPPED, true);
            check(&out, sites::LOAD_VISIBLE, true);
            check(&out, sites::LOAD_REG_RANGE, pass);
        }
        let missing = read(&cmd, 4, 0x1804);
        check(&missing, sites::LOAD_MAPPED, false);
        assert!(
            outcome(&missing, sites::LOAD_REG_RANGE)
                .contains("domain=1xu16 pass=all_offsets<=1023")
        );
        let mut pairs = [0, 123].repeat(64);
        let large = [packet(op::LOAD_SH_REG_INDEX, 3), 0x1800, 0, 64];
        let check_table = |pairs: &[u32]| read_fixture(&large, 4, 0x2000, &[(0x1800, pairs)]);
        check(&check_table(&pairs), sites::LOAD_REG_RANGE, true);
        pairs[2 * 47] = 0x400;
        check(&check_table(&pairs), sites::LOAD_REG_RANGE, false);
    }

    #[test]
    fn reader_source_sites_preserve_event_forms_and_indirect_buffer_routes() {
        // PAL EVENT_WRITE: index 1 and ZPASS_DONE (0x15).
        let event = 1 << 8 | 0x15;
        check(
            &whole(&[packet(op::EVENT_WRITE, 1), event]),
            sites::EVENT_ADDRESS_SIZE,
            false,
        );
        for low in 0..8 {
            let out = whole(&[packet(op::EVENT_WRITE, 3), event, low, 1 << 16]);
            check(&out, sites::EVENT_ADDRESS_SIZE, true);
            check(&out, sites::EVENT_ADDRESS_HIGH, false);
            check(&out, sites::EVENT_ADDRESS_LOW, low == 0);
        }
        check(
            &whole(&[packet(op::EVENT_WRITE, 3), event, 0, 0xffff]),
            sites::EVENT_ADDRESS_HIGH,
            true,
        );

        let ib = |control| [packet(op::INDIRECT_BUFFER, 3), 0x1800, 0, control];
        for vmid in 0..16 {
            check(&whole(&ib(vmid << 24)), sites::IB_VMID, vmid == 0);
        }
        check(&whole(&ib(1 << 30)), sites::IB_RESUME, false);
        let empty = whole(&ib(0));
        check(&empty, sites::IB_RESUME, true);
        assert!(outcome(&empty, sites::IB_CHAIN).contains("taken=false"));
        assert!(outcome(&empty, sites::NESTED_SIZE).contains("taken=true"));

        let filler = [2 << 30];
        let chained = read_fixture(&ib(1 << 20 | 1), 4, 0x2000, &[(0x1800, &filler)]);
        assert!(outcome(&chained, sites::IB_CHAIN).contains("taken=true"));
        check(&chained, sites::WALK_CHAIN_MAPPED, true);
        check(
            &read(&ib(1 << 20 | 1), 4, 0x1800),
            sites::WALK_CHAIN_MAPPED,
            false,
        );
        let called = read_fixture(&ib(1), 4, 0x2000, &[(0x1800, &filler)]);
        assert!(outcome(&called, sites::NESTED_SIZE).contains("taken=false"));
        check(&called, sites::NESTED_DEPTH, true);
        let recursive = read_fixture(&ib(4), 4, 0x2000, &[(0x1800, &ib(4))]);
        assert!(
            recursive.contains("outcome=FAIL reason=indirect_buffer_nesting_too_deep"),
            "{recursive}"
        );
    }

    #[test]
    fn reader_source_sites_bound_address_and_length_without_inventing_commands() {
        assert!(outcome(&read(&[], 0, 0x2000), sites::WALK_SIZE).contains("taken=true"));
        let unmapped = read(&[0, 0, 0], 3, 0x1008);
        check(&unmapped, sites::WALK_MAPPED, false);
        assert!(unmapped.contains("bytes=[0x1000,0x100c)"));

        for kind in 0..4 {
            let header = kind << 30;
            let out = whole(&[header, 0]);
            check(&out, sites::WALK_MAPPED, true);
            check(&out, sites::WALK_HEADER_VALID, true);
            check(&out, sites::WALK_HEADER_TYPE, kind != 1);
        }
        let normal = whole(&[packet(op::NOP, 1), 0]);
        assert!(outcome(&normal, sites::WALK_NOP).contains("taken=false"));
        check(&normal, sites::WALK_IN_RANGE, true);
        check(&normal, sites::WALK_PACKET_VALID, true);
        assert!(!normal.contains("stream_tail="));
        assert!(normal.contains("shader_seal check=stream_tail branch=translation.reader.extent.fits outcome=Pass"), "{normal}");
        assert!(outcome(&whole(&[0xffff_1000]), sites::WALK_NOP).contains("taken=true"));
        let truncated = [packet(op::NOP, 4), 0];
        for (limit, valid) in [(0x1008, false), (0x2000, true)] {
            let out = read(&truncated, 2, limit);
            check(&out, sites::WALK_IN_RANGE, false);
            assert!(out.contains("shader_seal check=stream_tail branch=translation.reader.extent.truncated outcome=Fail"), "{out}");
            check(&out, sites::WALK_OVERRUN_VALID, valid);
            assert!(out.contains("bytes=[0x1000,0x1008)"));
            assert!(!out.contains("reader_flow="));
        }
    }

    #[test]
    fn reader_payload_route_and_structural_exits_link_to_the_canonical_packet() {
        let filler = 2 << 30;
        let mut words = vec![filler; 513];
        words[0..3].copy_from_slice(&[packet(op::SET_SH_REG, 2), 1, 777]);
        let report = whole(&words);
        assert!(outcome(&report, sites::WALK_VIEW_ROUTE).contains("taken=true"));
        assert!(outcome(&report, sites::WALK_VIEW_INDEX).contains("outcome=DEPENDS"));
        assert!(report.lines().any(|line| {
            line.starts_with(&format!("shader_seal check={} ", sites::WALK_VIEW_INDEX.id))
                && line.contains("branch=translation.reader.payload_index.in_range outcome=Pass")
        }));
        assert!(outcome(&report, sites::WALK_FETCH_ROUTE).contains("taken=false"));
        assert!(outcome(&report, sites::WALK_FLOW).contains("outcome=DISPOSITION route=next_packet"));
        assert!(report.lines().any(|line| line.contains("packet=0x1000 id=") && line.contains(" opcode=")));

        // A copied buffer reads the same packet arguments from its saved prefix.
        let report = whole(&words[..3]);
        assert!(outcome(&report, sites::WALK_VIEW_ROUTE).contains("taken=false"));
        assert!(outcome(&report, sites::WALK_FETCH_INDEX).contains("taken=false"));
        assert!(outcome(&report, sites::WALK_FETCH_ROUTE).contains("taken=true"));
        assert!(outcome(&report, sites::PACKET_SH_WRITE).contains("taken=true"));
        assert!(outcome(&report, sites::PACKET_RESTORE_CONTEXT).contains("outcome=PASSES-FOR-ALL"));
        let short = whole(&[packet(op::SET_BASE, 1), 0]);
        assert!(outcome(&short, sites::PACKET_SHORT_RETURN).contains("taken=true"));
        assert!(outcome(&short, sites::PACKET_SHORT_OTHER).contains("taken=true"));
        let type1 = whole(&[1 << 30]);
        assert!(outcome(&type1, sites::WALK_TYPE1_BREAK).contains("taken=true"));
        assert!(type1.contains("bytes=[0x1000,0x1004)"));
    }

    #[test]
    fn reader_proof_losses_keep_ranges_and_do_not_read_hidden_words() {
        let load = [packet(op::LOAD_SH_REG_INDEX, 3), 0x1800, 0, 1];
        let cond = [packet(op::COND_EXEC, 4), 0x1800, 0, 0, 0];
        let branch = [
            packet(op::NOP, 15),
            DS_MAGIC,
            pop::BRANCH,
            3 << 8,
            0x1800,
            0,
            u32::MAX,
            u32::MAX,
            3,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        for (words, site) in [
            (&load[..], sites::LOAD_VISIBLE),
            (&cond[..], sites::COND_VISIBLE),
            (&branch[..], sites::BRANCH_VISIBLE),
        ] {
            let data: [(u64, &[u32]); 1] = [(0x1800, &[3, 0])];
            for hidden in [None, Some(0x1800)] {
                let out = read_with_proof(words, words.len() as u32, 0x2000, &data, hidden, None);
                check(&out, site, hidden.is_none());
            }
        }
        let cmd = [packet(op::NOP, 1), 0];
        let missing_header = read_with_proof(&cmd, 2, 0x2000, &[], None, Some((0x1000, 4)));
        check(&missing_header, sites::WALK_HEADER_VALID, false);
        assert!(missing_header.contains("bytes=[0x1000,0x1008)"));
        let missing_payload = read_with_proof(&cmd, 2, 0x2000, &[], None, Some((0x1000, 8)));
        check(&missing_payload, sites::WALK_PACKET_VALID, false);
        assert!(missing_payload.contains("bytes=[0x1000,0x1008)"));
    }

    #[test]
    fn reader_routes_cover_register_control_context_shadow_and_packet_forms() {
        let cmd = |op, data: &[u32]| {
            let mut words = vec![packet(op, data.len() as u32)];
            words.extend_from_slice(data);
            whole(&words)
        };
        let agc = |op, data: &[u32]| {
            let mut words = vec![DS_MAGIC, op];
            words.extend_from_slice(data);
            cmd(crate::hle::libs::agc_cmd::op::NOP, &words)
        };
        let taken = |out: &str, site, expect| {
            assert_eq!(
                outcome(out, site).contains("taken=true"),
                expect,
                "{}",
                outcome(out, site)
            );
        };
        taken(&cmd(op::NOP, &[0]), sites::PRIVATE_MARKER, false);
        taken(&agc(pop::ACB_RESET, &[0]), sites::PRIVATE_MARKER, true);
        for index in 0..16 {
            let out = cmd(op::SET_UCONFIG_REG_INDEX, &[index << 28, 1]);
            check(&out, sites::UCONFIG_INDEX, matches!(index, 0 | 2 | 3));
        }
        for (offset, valid) in [(0x03ff, true), (0x0400, false)] {
            check(
                &cmd(op::SET_SH_REG_INDEX, &[1 << 28 | offset, 1]),
                sites::SH_RUN,
                valid,
            );
        }
        for (offset, valid) in [(0x3fff, true), (0x4000, false)] {
            check(
                &cmd(op::SET_UCONFIG_REG_INDEX, &[1 << 28 | offset, 1]),
                sites::UCONFIG_INDEX_RUN,
                valid,
            );
        }
        for load in [0, 1 << 1, 1 << 15, 1 << 16, 1 << 24, 0x101_8002] {
            let out = cmd(op::CONTEXT_CONTROL, &[load, 0]);
            check(&out, sites::CONTEXT_SHADOW, load == 0);
            taken(&out, sites::CONTEXT_LOAD_CTX, load & (1 << 1) != 0);
            taken(
                &out,
                sites::CONTEXT_LOAD_SH,
                load & (1 << 16 | 1 << 24) != 0,
            );
            taken(&out, sites::CONTEXT_LOAD_UC, load & (1 << 15) != 0);
        }

        for event in 0..64 {
            let out = cmd(op::EVENT_WRITE, &[event]);
            let occlusion = matches!(event, 0x15 | 0x38..=0x3a);
            taken(&out, sites::EVENT_OCCLUSION, occlusion);
            if !occlusion {
                taken(&out, sites::EVENT_PIPELINE, event == 0x1e);
                if event != 0x1e {
                    taken(&out, sites::EVENT_STREAMOUT, matches!(event, 1..=3 | 0x20));
                }
            }
        }
        for index in 0..16 {
            check(
                &cmd(op::EVENT_WRITE, &[index << 8]),
                sites::EVENT_INDEX,
                matches!(index, 0 | 4),
            );
        }
        taken(
            &cmd(op::EVENT_WRITE, &[0x15]),
            sites::EVENT_ADDRESS_FORM,
            false,
        );
        taken(
            &cmd(op::EVENT_WRITE, &[1 << 8 | 0x15, 0, 0]),
            sites::EVENT_ADDRESS_FORM,
            true,
        );

        for shader_type in 0..2 {
            for index in 0..16 {
                for low in 0..8 {
                    let out = whole(&[packet(op::SET_BASE, 3) | shader_type << 1, index, low, 0]);
                    let data = index == 5 && low == 0;
                    let args = low == 0 && (index == 1 || index == 2 && shader_type == 1);
                    taken(&out, sites::BASE_DATA, data);
                    if !data {
                        check(&out, sites::BASE_ARGS, args);
                    }
                    if args {
                        taken(&out, sites::BASE_COMPUTE, shader_type == 1);
                    }
                }
            }
        }
        for source in 0..4 {
            for sas in 0..2 {
                let control = source << 29;
                let out = cmd(op::DMA_DATA, &[control, 0, 0, 0, 0, sas << 26]);
                check(&out, sites::DMA_SOURCE, !(source == 1 && sas == 1));
            }
        }
        taken(&cmd(op::REWIND, &[1 << 31]), sites::REWIND_VALID, true);
        taken(&cmd(op::REWIND, &[0]), sites::REWIND_VALID, false);
        check(&agc(pop::LOD_STATS, &[0; 3]), sites::LOD_SIZE, false);
        check(&agc(pop::LOD_STATS, &[0; 5]), sites::LOD_SIZE, false);
        let nil = agc(pop::LOD_STATS, &[0; 4]);
        check(&nil, sites::LOD_SIZE, true);
        taken(&nil, sites::LOD_BUFFER, false);
        let active = agc(pop::LOD_STATS, &[0x1800, 0, 1, 0]);
        taken(&active, sites::LOD_BUFFER, true);
        check(&active, sites::LOD_ROUTE, false);
        taken(&agc(pop::PUSH_MARKER, &[1, 0]), sites::PUSH_MARKER, true);
        taken(&agc(pop::SET_MARKER, &[1, 0]), sites::PUSH_MARKER, false);
    }

    #[test]
    fn reader_branches_keep_the_exact_masked_domain_and_rare_interior_witness() {
        let rare = 0xa123_4567_89ab_cdefu64;
        let branch = |func: u32, mode: u32, reserved: u32, pass_size: u32| {
            [
                packet(op::NOP, 15),
                DS_MAGIC,
                pop::BRANCH,
                func << 8 | mode | reserved,
                0x1800,
                0,
                u32::MAX,
                u32::MAX,
                rare as u32,
                (rare >> 32) as u32,
                0x1900,
                0,
                pass_size,
                0,
                0,
                0,
            ]
        };
        for func in 0..8 {
            for mode in 0..4 {
                let out = whole(&branch(func, mode, 0, 0));
                check(&out, sites::PRIVATE_SIZE, true);
                check(&out, sites::BRANCH_FIELDS, func < 7 && mode < 2);
            }
        }
        check(
            &whole(&branch(4, 0, 1 << 11, 0)),
            sites::BRANCH_RESERVED,
            false,
        );
        for actual in [0, rare, u64::MAX] {
            let word = [actual as u32, (actual >> 32) as u32];
            let filler = [2 << 30];
            for mode in 0..2 {
                let out = read_fixture(
                    &branch(4, mode, 0, 1),
                    16,
                    0x2000,
                    &[(0x1800, &word), (0x1900, &filler)],
                );
                check(&out, sites::BRANCH_RESERVED, true);
                check(&out, sites::BRANCH_MAPPED, true);
                check(&out, sites::BRANCH_VISIBLE, true);
                assert_eq!(
                    outcome(&out, sites::BRANCH_COMPARE).contains("taken=false"),
                    actual == rare
                );
                assert_eq!(
                    outcome(&out, sites::BRANCH_CHAIN).contains("taken=true"),
                    mode == 1
                );
                if mode == 1 {
                    check(&out, sites::BRANCH_CHAIN_TARGET, actual != rare);
                } else {
                    assert_eq!(
                        outcome(&out, sites::BRANCH_CALL_TARGET).contains("taken=false"),
                        actual == rare
                    );
                }
            }
        }
        let missing = read(&branch(4, 1, 0, 1), 16, 0x1800);
        check(&missing, sites::BRANCH_MAPPED, false);
        assert!(outcome(&missing, sites::BRANCH_COMPARE).contains("outcome=DEPENDS"));
        assert!(
            outcome(&missing, sites::BRANCH_CHAIN_TARGET)
                .contains("pass_routes=0x2 fail_routes=0x1")
        );

        let cond = [packet(op::COND_EXEC, 4), 0x1800, 0, 0, 0];
        for word in [0, 1, 0x8000_0000] {
            let out = read_fixture(&cond, 5, 0x2000, &[(0x1800, &[word])]);
            check(&out, sites::COND_MAPPED, true);
            check(&out, sites::COND_VISIBLE, true);
            assert_eq!(
                outcome(&out, sites::COND_WORD).contains("taken=true"),
                word == 0
            );
        }
        let missing = read(&cond, 5, 0x1800);
        check(&missing, sites::COND_MAPPED, false);
        assert!(outcome(&missing, sites::COND_WORD).contains("coverage=exact_partition"));
    }

    #[test]
    fn translation_cache_distinguishes_route_words_and_spec() {
        use crate::gpu::native_frame::stagedecode::{DeviceFacts, common_spec_of};
        let mut cache = ShaderChecks::default();
        let spec = common_spec_of(&DeviceFacts::default(), rdna::translate::Stage::Vertex);
        let result = |translated| Translation {
            translated,
            emission: Vec::new(),
            offer: None,
            detail: Vec::new(),
            visits: [None; 3],
        };
        assert!(
            cache
                .translation(TranslationRoute::Graphics, 7, &[1], spec.clone(), |_| result(true))
                .translated
        );
        assert!(
            !cache
                .translation(TranslationRoute::Graphics, 7, &[2], spec.clone(), |_| result(false))
                .translated
        );
        let mut new_spec = spec.clone();
        new_spec.user_sgprs += 1;
        assert!(
            !cache
                .translation(TranslationRoute::Graphics, 7, &[1], new_spec, |_| result(false))
                .translated
        );
        assert!(
            cache
                .translation(TranslationRoute::Graphics, 7, &[1], spec, |_| panic!("full identity matched"))
                .translated
        );
        let compute = common_spec_of(&DeviceFacts::default(), rdna::translate::Stage::Compute);
        assert!(cache.translation(TranslationRoute::StoredComputeLod, 8, &[1], compute.clone(), |_| result(true)).translated);
        assert!(!cache.translation(TranslationRoute::ComputeLowering, 8, &[1], compute, |_| result(false)).translated);
    }
}
