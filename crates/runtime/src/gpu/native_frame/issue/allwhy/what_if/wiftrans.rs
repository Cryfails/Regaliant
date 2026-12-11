//! Stage and translation check IDs. Rule operands come from the command-time view.

use super::{Outcome, Rule, Scope};
use crate::gpu::native_frame::compute::At;
use rdna::translate::Spec;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt::Write,
    sync::Arc,
};

const CATALOGUE: &str = include_str!("../catalogue/wiftrans.tsv");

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
    Rdna(&'static rdna::translate::what_if::Site),
}

impl Check {
    pub(super) fn metadata(self) -> (&'static str, &'static str, &'static str) {
        use Check::*;
        let (id, source) = match self {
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
    scope.named(
        at,
        Rule::WifTrans(check),
        part,
        outcome,
        value,
        Some(reason),
    );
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

pub(super) fn coverage(visits: &BTreeSet<(&'static str, &'static str)>, text: &mut String) {
    let mut registered = BTreeSet::new();
    let mut source_only = BTreeSet::new();
    for line in CATALOGUE.lines().skip(1) {
        let fields = line.split('\t').collect::<Vec<_>>();
        if fields[5] == "visitor" {
            registered.insert(fields[1]);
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
        "shader_catalogue visitor_ids={} visited_ids={} uninstantiated_ids={} visited_unregistered={} source_sites_without_instance_audit={}",
        registered.len(),
        matched.len(),
        registered.len() - matched.len(),
        unregistered,
        source_only.len(),
    );
}

#[derive(Default)]
pub(crate) struct ShaderChecks {
    by_hash: HashMap<u64, Vec<Cached>>,
    detail: BTreeMap<(At, u8), Vec<Arc<str>>>,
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
    pub lowering: Vec<rdna::translate::what_if::Visit>,
}

impl ShaderChecks {
    pub(crate) fn translation(
        &mut self,
        hash: u64,
        words: &[u32],
        spec: Spec,
        build: impl FnOnce(&Spec) -> Translation,
    ) -> Arc<Translation> {
        let entries = self.by_hash.entry(hash).or_default();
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
mod tests {
    use super::*;
    use crate::gpu::native_frame::{
        SparseHost,
        issue::allwhy::{CollectWithWhatIf, Frame},
        reader::{CommandCtx, CommandHook, Reader},
    };
    use crate::hle::libs::agc_cmd::op;
    use std::sync::Mutex;

    struct Capture(Arc<Mutex<Scope>>);

    impl CommandHook for Capture {
        fn command(&mut self, _: &CommandCtx<'_>) {}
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
    }

    fn read(words: &[u32], dwords: u32, limit: u64) -> String {
        let base = 0x1000;
        let host = Arc::new(SparseHost::new());
        host.put(base, words);
        host.set_limits(limit, limit);
        let evidence = Arc::new(Mutex::new(Scope::default()));
        let mut reader = Reader::<CollectWithWhatIf>::with_diagnostics(
            "wiftrans-reader",
            0,
            true,
            host,
            Default::default(),
        );
        reader.hook = Some(Box::new(Capture(evidence.clone())));
        reader.run(base, dwords);
        let mut text = String::new();
        let mut totals = super::super::Summary::default();
        let mut scope = std::mem::take(&mut *evidence.lock().unwrap());
        scope.canonical(&Frame::new(0));
        scope.report(0, &mut text, &mut totals);
        text
    }

    fn packet(opcode: u32, payload: u32) -> u32 {
        3 << 30 | ((payload - 1) << 16) | opcode << 8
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
        let unchanged = read(&[2 << 30, 0xffff_1000], 2, 0x2000);
        assert!(!unchanged.contains("stream_tail="), "{unchanged}");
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
    }

    #[test]
    fn translation_cache_does_not_reuse_a_matching_hash_for_different_words_or_spec() {
        use crate::gpu::native_frame::stagedecode::{DeviceFacts, common_spec_of};
        let mut cache = ShaderChecks::default();
        let spec = common_spec_of(&DeviceFacts::default(), rdna::translate::Stage::Vertex);
        let result = |translated| Translation {
            translated,
            offer: None,
            detail: Vec::new(),
            lowering: Vec::new(),
        };
        assert!(
            cache
                .translation(7, &[1], spec.clone(), |_| result(true))
                .translated
        );
        assert!(
            !cache
                .translation(7, &[2], spec.clone(), |_| result(false))
                .translated
        );
        let mut new_spec = spec.clone();
        new_spec.user_sgprs += 1;
        assert!(
            !cache
                .translation(7, &[1], new_spec, |_| result(false))
                .translated
        );
        assert!(
            cache
                .translation(7, &[1], spec, |_| panic!("full identity matched"))
                .translated
        );
    }
}
