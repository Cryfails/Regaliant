//! Legal instruction and register inputs for the translator's native seals.

use crate::seal_audit::{Direction, DomainProof};
use std::collections::BTreeMap;
use super::pops_checks::{lod_program, ordered_words_for, protocol_spec};
use rdna::seal::{Evaluation, Input, InputKind, Occurrence, On, Outcome, Provenance, Run, WitnessBatch};
use crate::gpu::{
    native_frame::stagedecode::{DeviceFacts, common_spec_of},
    offer_modes::Modes,
};
use rdna::analysis::{self, Plan, ResKind, Seeds};
use rdna::seal::registry::Entry;
use rdna::tables::{self, Table};
use rdna::translate::{
    self, ImageDim, NumClass, PsInput, ResSpec, SgFrame, Spec, Stage,
    emission_seal::{self, TranslationDecision},
    floatmode::{FloatMode, HwReg},
    posexport::{self, Layout, Offer},
    semantic,
};

const END: u32 = 0xbf81_0000;
const SCENARIO: &str = "native-shader-inputs";
pub(crate) const TEST: &str = "seal_audit::tests::translator_input_seals";
const CROSSWALK: &str = include_str!("../catalogue/wiftrans.seal.tsv");

#[derive(Clone, Copy)]
struct Target {
    producer: &'static str,
    row: &'static str,
    class: &'static str,
    operand: Option<u64>,
    outcome: Option<Outcome>,
}

fn at(row: &'static str, class: &'static str) -> Target {
    Target { producer: row, row, class, operand: None, outcome: None }
}

impl Target {
    fn operand(self, operand: u64) -> Self {
        Self { operand: Some(operand), ..self }
    }

    fn alias(self, row: &'static str) -> Self {
        Self { row, ..self }
    }

    fn expects(self, outcome: Outcome) -> Self {
        Self { outcome: Some(outcome), ..self }
    }

    fn matches(self, producer: &str, operand: u64) -> bool {
        self.producer == producer && self.operand.is_none_or(|value| value == operand)
    }
}

struct Trials<'a> {
    entries: BTreeMap<&'static str, &'a Entry<'static>>,
    batch: WitnessBatch,
    next: u64,
}

impl<'a> Trials<'a> {
    fn new(entries: &'a [Entry<'static>]) -> Self {
        Self {
            entries: entries.iter().filter(|entry| entry.proof == TEST)
                .map(|entry| (entry.row.check, entry)).collect(),
            batch: WitnessBatch::default(),
            next: 0,
        }
    }

    fn input(
        entries: &BTreeMap<&'static str, &'a Entry<'static>>, command: u64, offer: u64,
        target: Target, operand: u64,
    ) -> Input {
        let entry = entries[target.row];
        let provenance = match entry.kind {
            InputKind::Premise => Provenance::Premise {
                missing: target.class,
                preserved: entry.row.prerequisite,
            },
            InputKind::Varied => Provenance::Varied {
                domain: entry.source,
                representative: target.class,
                preserved: entry.row.prerequisite,
            },
            _ => unreachable!("these rows prescribe P or V"),
        };
        Input {
            row: entry.row,
            scenario: SCENARIO,
            class: target.class,
            occurrence: Occurrence { command, version: operand, generation: 0 },
            run: Run::Fixture,
            provenance,
            device_offer: offer,
            specialization: "native translator fixture",
        }
    }

    fn begin(&mut self) -> u64 {
        self.next += 1;
        self.next
    }

    fn verify_reached(&mut self, batch: WitnessBatch, targets: &[Target], label: impl std::fmt::Debug) {
        for target in targets {
            assert!(batch.events().any(|(witness, _, input)| input.row.check == target.row
                && input.class == target.class && target.outcome.is_none_or(|outcome| outcome == witness.outcome())
                && target.operand.is_none_or(|operand| input.occurrence.version == operand)),
                "{} {}: no adopted native branch for {label:?}", target.row, target.class);
        }
        self.batch.append(batch);
    }

    fn lower(
        &mut self, code: &[rdna::Inst], plan: &Plan, spec: &Spec, device: &Modes, targets: &[Target],
    ) {
        let command = self.begin();
        let mut batch = WitnessBatch::default();
        let before = translate::translate_for_stage(
            code, plan, spec, SgFrame::Exact32, 32, device.pops_memory_model,
        );
        let entries = &self.entries;
        let offer = device.digest_bits();
        let after = emission_seal::translate_inputs::<false>(
            code, plan, spec, SgFrame::Exact32, 32, device.pops_memory_model, &mut batch, false,
            |decision| match decision {
                TranslationDecision::Emission { row, operand, .. } => targets.iter()
                    .find(|target| target.matches(row, operand))
                    .map(|target| Self::input(entries, command, offer, *target, operand)),
                _ => None,
            },
            |input| {
                let operand = input.occurrence.version;
                let primary = targets.iter().find(|target| target.row == input.row.check
                    && target.operand.is_none_or(|value| value == operand)).unwrap();
                targets.iter().filter(|target| target.row != primary.row && target.matches(primary.producer, operand))
                    .map(|target| Self::input(entries, command, offer, *target, operand)).collect()
            },
            |_| {},
        );
        assert_eq!(before.as_ref().map(|out| (&out.spirv, &out.warnings)),
            after.as_ref().map(|out| (&out.spirv, &out.warnings)), "{code:?}");
        self.verify_reached(batch, targets, (&after.as_ref().err(), code));
    }

    fn words(&mut self, words: &[u32], spec: &Spec, targets: &[Target]) {
        let code = rdna::decode_native_program(words).unwrap();
        let plan = analysis::analyze_native(&code, spec.user_sgprs, spec.user_base, &Seeds::default());
        self.lower(&code, &plan, spec, &Modes::NONE, targets);
    }

    fn standalone<R: PartialEq + std::fmt::Debug>(
        &mut self, target: Target, offer: u64, plain: R,
        run: impl FnOnce(&mut WitnessBatch, &mut dyn FnMut(&'static str, u64) -> Option<Input>) -> R,
    ) {
        let command = self.begin();
        let mut batch = WitnessBatch::default();
        let traced = run(&mut batch, &mut |producer, operand| {
            target.matches(producer, operand).then(|| Self::input(&self.entries, command, offer, target, operand))
        });
        assert_eq!(plain, traced);
        self.verify_reached(batch, &[target], plain);
    }

    fn evaluated<R: PartialEq + std::fmt::Debug>(
        &mut self, target: Target, plain: R, run: impl FnOnce(&mut Evaluation<'_, On>) -> R,
    ) {
        self.standalone(target, 0, plain, |batch, input| {
            let mut evaluation = Evaluation::begin(batch, || input(target.producer, 0).unwrap());
            run(&mut evaluation)
        });
    }
}

fn op(table: Table, name: &str) -> u32 {
    u32::from(table.iter().find(|(_, entry)| entry.split('/').next() == Some(name)).unwrap().0)
}

fn sop1(name: &str, dst: u32, src: u32) -> u32 {
    0xbe80_0000 | dst << 16 | op(tables::SOP1, name) << 8 | src
}

fn sopk(name: &str, sgpr: u32, imm: u16) -> u32 {
    0xb000_0000 | op(tables::SOPK, name) << 23 | sgpr << 16 | u32::from(imm)
}

fn sopp(name: &str, imm: u16) -> u32 {
    0xbf80_0000 | op(tables::SOPP, name) << 16 | u32::from(imm)
}

fn vop1(name: &str, dst: u32, src: u32) -> u32 {
    0x7e00_0000 | dst << 17 | op(tables::VOP1, name) << 9 | src
}

fn mubuf(name: &str, address_bits: u32, extra: u32) -> [u32; 2] {
    // RDNA2 ISA §13.6 MUBUF. s[0:3] carries the V#; OFFSET and SOFFSET
    // are zero. v[0:1] carry index/offset when their enable bits are set.
    [0xe000_0000 | op(tables::MUBUF, name) << 18 | address_bits, 4 << 8 | 128 << 24 | extra]
}

fn spec(stage: Stage) -> Spec {
    common_spec_of(&DeviceFacts::default(), stage)
}

fn decoder_cases(trials: &mut Trials) {
    const FIRST: &str = "site.9e36f12e0ee0.1";
    const EXTRA: &str = "site.eb22d84f459b.1";
    const FORMAT: &str = "site.814f55aa562a.1";
    const PREFIX: &str = "shader.translation.instruction:-";
    let smem = [0xf400_0000 | 2 << 6, u32::from(rdna::OP_NULL) << 25];
    let mimg = [0xf080_0108, 0];
    let mimg_nsa = [mimg[0] | 2, mimg[1], 0x0302_0100];
    let vop3 = [0xd400_0000 | op(tables::VOP3, "v_mad_f32") << 16, 256 | 257 << 9 | 258 << 18];
    let vop3p = [0xcc00_0000 | op(tables::VOP3P, "v_pk_add_f16") << 16, 256 | 257 << 9];
    let sop2 = 0x8000_0000 | op(tables::SOP2, "s_add_u32") << 23 | 129 << 8 | 128;
    let sopc = 0xbf00_0000 | op(tables::SOPC, "s_cmp_eq_u32") << 16 | 129 << 8 | 128;
    let vop2 = op(tables::VOP2, "v_add_f32") << 25 | 256;
    let vopc = 0x7c00_0000 | op(tables::VOPC, "v_cmp_eq_u32") << 17 | 128;
    for (class, words) in [
        ("sop1", &[sop1("s_mov_b32", 2, 128)][..]),
        ("sop2", &[sop2]), ("sopc", &[sopc]),
        ("sopk", &[sopk("s_movk_i32", 2, 0)]), ("sopp", &[sopp("s_nop", 0)]),
        ("vop1", &[vop1("v_mov_b32", 2, 128)]), ("vop2", &[vop2]), ("vopc", &[vopc]),
        ("vop3", &vop3), ("vop3p", &vop3p), ("smem", &smem), ("vintrp", &[0xc800_0000]),
        ("ds", &[0xd8d8_0000, 0]), ("mubuf", &mubuf("buffer_load_dword", 0, 0)),
        ("mtbuf", &[0xe800_0000 | 0x16 << 19, 128 << 24]), ("mimg", &mimg),
        ("exp", &[0xf800_08cf, 0x0302_0100]),
        ("flat", &[0xdc30_0000, 0x007f_0000]), ("scratch", &[0xdc30_4000, 0x007f_0000]),
        ("global", &[0xdc30_8000, 0x007f_0000]),
    ] {
        assert!(rdna::decode(words, 0).unwrap().base_name().is_some(), "{class}");
        trials.standalone(at(FORMAT, class), 0, rdna::visit_native_program(words, |_| {}).map_err(|err| err.0),
            |batch, input| rdna::visit_native_program_sealed(words, |_| {}, batch, input).map_err(|err| err.0));
    }
    for (class, words) in [
        ("fixed-word", &smem[..]),
        ("literal", &[sop1("s_mov_b32", 2, 255), 0x1234][..]),
        ("literal", &[vop3[0], 255 | 257 << 9 | 258 << 18, 0x3f80_0000]),
        ("sdwa", &[vop1("v_mov_b32", 2, 249), 0x0606_0001]),
        ("dpp8", &[vop1("v_mov_b32", 2, 233), 0xfac6_8801]),
        ("dpp8", &[vop1("v_mov_b32", 2, 234), 0xfac6_8801]),
        ("dpp16", &[vop1("v_mov_b32", 2, 250), 0xff00_0011]),
        ("mimg-nsa", &mimg_nsa),
    ] {
        for len in [words.len(), words.len() - 1] {
            let prefix = &words[..len];
            assert_eq!(rdna::decode(prefix, 0).is_ok(), len == words.len(), "{class}");
            trials.standalone(at(EXTRA, class), 0, rdna::visit_native_program(prefix, |_| {}).map_err(|err| err.0),
                |batch, input| rdna::visit_native_program_sealed(prefix, |_| {}, batch, input).map_err(|err| err.0));
        }
    }
    for (row, class, words) in [
        (FIRST, "first", &[END][..]), (FIRST, "continuation", &[sopp("s_nop", 0), END]),
        (PREFIX, "complete-prefix", &[END]), (PREFIX, "empty-prefix", &[]),
        (PREFIX, "truncated-instruction", &smem[..1]),
    ] {
        let target = if row == FIRST { at(row, class).operand(u64::from(class == "continuation")) } else { at(row, class) };
        trials.standalone(target, 0, rdna::visit_native_program(words, |_| {}).map_err(|err| err.0),
            |batch, input| rdna::visit_native_program_sealed(words, |_| {}, batch, input).map_err(|err| err.0));
    }
}

const MISC: u32 = 1 << 21;
const CC0: u32 = 1 << 22;
const CC1: u32 = 1 << 23;
const POINT: u32 = 1 << 16;
const LAYER: u32 = 1 << 18;
const VIEWPORT: u32 = 1 << 19;
const SLOT_NAMES: [&str; 11] = [
    "distance-0", "distance-1", "distance-2", "distance-3",
    "distance-4", "distance-5", "distance-6", "distance-7",
    "point-size", "layer", "viewport",
];

fn vertex_words(target: u32, en: u32, compressed: bool) -> [u32; 5] {
    // RDNA2 ISA Table 106. POS0 uses all four 32-bit components. The
    // second EXP supplies the remaining vector and marks the last export.
    [0xf800_00cf, 0x0302_0100, 0xf800_0800 | target << 4 | u32::from(compressed) << 10 | en,
        0x0302_0100, END]
}

fn position_cases(trials: &mut Trials) {
    for (word, class) in [(0, "no-distances"), (CC0 | 1, "vectors-enabled"), (1, "vector-disabled")] {
        let layout = Layout::of(word);
        trials.evaluated(at("site.301fe9b4930c.1", class), layout.check(),
            |evaluation| layout.check_evaluated(evaluation));
    }
    let good = Offer {
        clip_distance: true, cull_distance: true, output_layer: true, output_viewport_index: true,
        multi_viewport: true, viewport_index_layer_ext: true, max_clip: 8, max_cull: 8,
        max_combined: 8, max_viewports: 16, max_framebuffer_layers: 16,
    };
    let layout = Layout::of(MISC | CC0 | POINT | LAYER | VIEWPORT | 1 | 1 << 9);
    for (row, change) in [
        ("site.906e5da653c8.1", (|offer: &mut Offer| offer.clip_distance = false) as fn(&mut Offer)),
        ("site.0d27375d91a3.1", |offer| offer.cull_distance = false),
        ("site.7c0715457389.1", |offer| offer.output_layer = false),
        ("site.5adf44166e64.1", |offer| offer.output_viewport_index = false),
        ("site.1ada4d437ceb.1", |offer| offer.viewport_index_layer_ext = false),
        ("site.25a1c0c1f4a6.1", |offer| offer.multi_viewport = false),
    ] {
        for enabled in [false, true] {
            let mut report = good;
            if !enabled {
                change(&mut report);
            }
            let device = DeviceFacts { vs_out: report, ..DeviceFacts::default() };
            let class = if enabled { "offered" } else { "unoffered" };
            trials.standalone(at(row, class), u64::from(enabled), layout.check_offer(&device.vs_out, 2),
                |batch, input| layout.check_offer_sealed(&device.vs_out, 2, batch, input));
        }
    }
    for (row, required, set) in [
        ("site.3533311820a4.1", 3, (|offer: &mut Offer, limit| offer.max_clip = limit) as fn(&mut Offer, u32)),
        ("site.e78b15ea2b5f.1", 1, |offer, limit| offer.max_cull = limit),
        ("site.0e6c92a6630c.1", 4, |offer, limit| offer.max_combined = limit),
        ("site.6f9a5ba6fa86.1", 16, |offer, limit| offer.max_viewports = limit),
    ] {
        for (limit, class) in [(required - 1, "over-limit"), (required, "at-limit"), (required + 1, "under-limit")] {
            let mut report = good;
            set(&mut report, limit);
            let device = DeviceFacts { vs_out: report, ..DeviceFacts::default() };
            trials.standalone(at(row, class), u64::from(limit), layout.check_offer(&device.vs_out, 2),
                |batch, input| layout.check_offer_sealed(&device.vs_out, 2, batch, input));
        }
    }

    let mut vs = spec(Stage::Vertex);
    vs.vs_out = Some(MISC | POINT);
    for (packed, mask, class) in [(false, 15, "dword"), (true, 3, "packed-halves"), (true, 12, "packed-halves"), (true, 15, "packed-halves")] {
        trials.words(&vertex_words(13, mask, packed), &vs, &[at("site.4d4f2f99cbe6.1", class)]);
    }
    for (layout, target, class) in [
        (MISC | POINT, 13, "misc"), (CC0 | 1, 13, "distance-vector-0"),
        (CC1 | 1 << 4, 13, "distance-vector-1"), (MISC | POINT, 14, "unassigned"),
    ] {
        vs.vs_out = Some(layout);
        trials.words(&vertex_words(target, 15, false), &vs, &[at("site.dcbed3d88a89.1", class)]);
    }
    for (slot, class) in SLOT_NAMES.into_iter().enumerate() {
        let (layouts, channel) = match slot {
            0..=7 => {
                let enable = if slot < 4 { CC0 } else { CC1 };
                ([enable | 1 << slot, enable | 1 << (8 + slot)], slot % 4)
            }
            8 => ([MISC | POINT; 2], 0),
            9 => ([MISC | LAYER; 2], 2),
            10 => ([MISC | VIEWPORT; 2], 2),
            _ => unreachable!(),
        };
        for layout in layouts {
            vs.vs_out = Some(layout);
            for enable in 1..16 {
                let outcome = if enable & (1 << channel) != 0 { Outcome::Pass } else { Outcome::Fail };
                trials.words(&vertex_words(13, enable, false), &vs,
                    &[at("site.ea6acfba2747.1", class).operand(8 << 4 | slot as u64).expects(outcome),
                      at("site.fccd5fc08883.1", class).operand(slot as u64).expects(outcome)]);
            }
        }
    }
}

fn semantics_cases(trials: &mut Trials) {
    for (outputs, inputs, class) in [
        (&[4][..], &[4][..], "provided"), (&[][..], &[15][..], "padded"),
        (&[][..], &[][..], "empty"), (&[][..], &[14][..], "missing"),
    ] {
        trials.evaluated(at("site.1346dacb0345.1", class), semantic::check(outputs, inputs),
            |evaluation| semantic::check_evaluated(evaluation, outputs, inputs));
    }
    for (halves, class) in ["full-precision", "fp16-low", "fp16-high", "fp16-both"].into_iter().enumerate() {
        for (flat, custom) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let inputs = [4 | (halves as u32) << 20 | flat << 22 | custom << 24];
            trials.standalone(at("site.b1c693ad404f.1", class), 0,
                semantic::ps_inputs(&inputs).map(|items| items.len()),
                |batch, input| semantic::ps_inputs_sealed(&inputs, batch, input).map(|items| items.len()));
        }
    }
    for semantic in 0..=255 {
        let class = if semantic < 28 { "location-in-range" } else { "location-over-limit" };
        trials.standalone(at("site.2c71667dc1a5.1", class), 0,
            semantic::ps_inputs(&[semantic]).map(|items| items.len()),
            |batch, input| semantic::ps_inputs_sealed(&[semantic], batch, input).map(|items| items.len()));
    }
}

fn mode_cases(trials: &mut Trials) {
    let mut cs = spec(Stage::Compute);
    for offset in 0..32 {
        for size in 1..=32 - offset {
            let field = HwReg { id: 1, offset, size }.encode().unwrap();
            let class = if size == 32 { "whole-word" } else if offset + size == 32 { "ends-at-bit-31" } else { "slice" };
            cs.float_mode = FloatMode::from_word(0);
            let get = sopk("s_getreg_b32", 3, field);
            let immediate = sopk("s_setreg_imm32_b32", 0, field);
            let register = sopk("s_setreg_b32", 2, field);
            trials.words(&[sop1("s_mov_b32", 2, 128), get, immediate, 0, immediate, 1, register, END],
                &cs, &[
                    at("site.eecd2fc6cd24.1", class),
                    at("site.9619b36131ae.1", class),
                    at("site.9619b36131ae.1", class).alias("site.c8087e113c04.1"),
                    at("site.59e493d3c599.1", class),
                    at("site.7c46683b6c23.1", class),
                    at("site.b13581babd3f.1", "immediate-unchanged").operand(8),
                    at("site.b13581babd3f.1", "immediate-changed").operand(16),
                    at("site.b13581babd3f.1", "dynamic-source").operand(24),
                ]);
        }
    }
    for bits in 0u8..=15 {
        cs.float_mode = FloatMode::from_word(u32::from(bits) | u32::from(bits) << 4);
        for (name, class) in [("s_round_mode", "round"), ("s_denorm_mode", "denorm")] {
            for value in 0..=15 {
                trials.words(&[sopp(name, value), END], &cs, &[at("site.be0134524897.1", class)]);
            }
        }
    }
    // RDNA2 ISA Table 4. Group by first unrepresentable Vulkan control
    // in the production order: round, denorm, IEEE, and then FP16_OVFL.
    for word in 0..1u32 << 11 {
        let class = if [word & 3, word >> 2 & 3].iter().any(|bits| matches!(bits, 1 | 2)) {
            "directed-rounding"
        } else if [word >> 4 & 3, word >> 6 & 3].iter().any(|bits| matches!(bits, 1 | 2)) {
            "partial-denorm"
        } else if word & 1 << 9 != 0 {
            "ieee"
        } else if word & 1 << 10 != 0 {
            "fp16-overflow"
        } else {
            "expressible"
        };
        cs.float_mode = FloatMode::from_word(word);
        trials.words(&[END], &cs, &[at("site.536a3704d5af.1", class)]);
    }
    cs.float_mode = FloatMode::from_word(0x30);
    trials.words(&[vop1("v_mov_b32", 2, 128), END], &cs,
        &[at("site.0edb7a09bfe8.1", "preserve-without-flushing-op")]);
    let mad = [0xd400_0000 | op(tables::VOP3, "v_mad_f32") << 16, 256 | 257 << 9 | 258 << 18];
    for (words, class) in [
        (&mad[..], "mad"), (&[vop1("v_rcp_f32", 2, 256)][..], "rcp"), (&[vop1("v_rsq_f32", 2, 256)][..], "rsq"),
    ] {
        let words = [words, &[END]].concat();
        for preserve in [false, true] {
            cs.float_mode = FloatMode::from_word(if preserve { 0x30 } else { 0 });
            trials.words(&words, &cs,
                &[at("site.0edb7a09bfe8.1", if preserve { class } else { "flush-with-flushing-op" })]);
        }
    }
}


const EMPTY: &str = "site.28840bfa027b.1";
const ADDRESSES: &str = "site.934480649bdc.1";
const ADDRESSES_NAMED: &str = "shader.translation.inputs:translation_gpu_resolved_addresses";
const RESOURCE: &str = "site.552e444f6206.1";
const RESOURCE_NAMED: &str = "shader.translation.inputs:translation_gpu_resolved_resource";
const RING: &str = "shader.translation.inputs:translation_ring_batched";
const RESULT: &str = "shader.translation.inputs:-";
const RAW_BUFFER: ResSpec = ResSpec::Buffer { format: 0, dst_sel: 0 };
const NATIVE_BUFFER: ResSpec = ResSpec::Buffer { format: translate::FORMAT_NATIVE, dst_sel: 0 };
const GLOBAL: &[u32] = &[0xf408_0c00, 0xfa00_0008, 0xdc30_800c, 0x0130_0001, END];

fn format_cases(trials: &mut Trials) {
    const LDS: &str = "site.d554ee53d352.1";
    const D16: &str = "site.8ed4ffe3f79b.1";
    const FORM: &str = "shader.translation.inputs:translation_format_plan";
    let mut vs = Spec { user_sgprs: 4, resources: vec![NATIVE_BUFFER], ..spec(Stage::Vertex) };
    let load = mubuf("buffer_load_format_xyzw", 1 << 13, 0);
    let d16 = mubuf("buffer_load_format_d16_x", 1 << 13, 0);
    for (words, flags, format) in [
        (load, "vgpr", "formatted-vgpr"),
        ([load[0] | 1 << 16, load[1]], "lds", "lds"),
        ([load[0], load[1] | 1 << 23], "tfe", "tfe"),
        (d16, "vgpr", "d16"),
    ] {
        let mut targets = vec![at(LDS, flags), at(LDS, flags).alias("shader.translation.inputs:buffer_format_lds_tfe_unsupported"),
            at(FORM, format)];
        if flags == "vgpr" {
            let width = if words == d16 { "d16" } else { "dword" };
            targets.extend([at(D16, width), at(D16, width).alias("shader.translation.inputs:buffer_format_d16_unsupported")]);
        }
        trials.words(&[words[0], words[1], END], &vs, &targets);
    }
    let raw = mubuf("buffer_load_dword", 0, 0);
    trials.words(&[raw[0], raw[1], END], &vs, &[at(FORM, "no-formatted-resource")]);
    for (offen, bindless, addresses, class) in [
        (false, false, false, "static"),
        (true, false, false, "dynamic-without-address"),
        (true, true, true, "dynamic-addressed"),
    ] {
        vs.bindless = bindless;
        vs.addresses = addresses;
        let word = load[0] | u32::from(offen) << 12;
        // A fragment access cannot become an attribute, even without OFFEN.
        let ps = Spec { stage: Stage::Fragment, ..vs.clone() };
        trials.words(&[word, load[1], END], &ps,
            &[at("site.97a4e4c01101.1", class).alias("shader.translation.inputs:texel_offset_not_element")]);
    }
    for (limit, bindless, addresses, class) in [
        (32, false, false, "fits"),
        (0, false, false, "over-without-address"),
        (0, true, true, "over-addressed"),
    ] {
        vs.vertex_input_limit = Some(limit);
        vs.bindless = bindless;
        vs.addresses = addresses;
        // The engine's vertex-stage prologue supplies the vertex ID in v5
        // and the instance ID in v8. Either reaches the attribute allocator.
        for hardware_id in [5, 8] {
            let words = [load[0], load[1] | hardware_id, END];
            trials.words(&words, &vs,
                &[at("site.25ffe33735fe.1", class).alias("shader.translation.inputs:vertex_input_over_limit")]);
        }
    }
}

fn resource_cases(trials: &mut Trials) {
    let cs = spec(Stage::Compute);
    let load = mubuf("buffer_load_dword", 0, 0);
    let store = mubuf("buffer_store_dword", 0, 0);
    let mut buf = Spec { user_sgprs: 8, resources: vec![RAW_BUFFER], ..cs.clone() };
    // A native SMEM load at index zero and a native MUBUF at resource zero.
    let code = [0xf400_0000 | 6 << 6 | 2, u32::from(rdna::OP_NULL) << 25, load[0], load[1], END];
    for (gpu_loads, gpu_res, addresses, class) in [
        (0, 0, false, "no-gpu-inputs"),
        (1, 0, true, "gpu-load-addressed"), (0, 1, true, "gpu-resource-addressed"),
        (1, 1, true, "both-addressed"),
        (1, 0, false, "gpu-load-no-address"), (0, 1, false, "gpu-resource-no-address"),
        (1, 1, false, "both-no-address"),
    ] {
        buf.gpu_loads = gpu_loads;
        buf.gpu_res = gpu_res;
        buf.addresses = addresses;
        trials.words(&code, &buf, &[at(ADDRESSES, class), at(ADDRESSES, class).alias(ADDRESSES_NAMED)]);
    }
    buf.gpu_loads = 0;
    buf.addresses = true;
    for (words, gpu_res, class) in [
        (load, 0, "not-gpu-resolved"), (load, 1, "read-only-buffer"), (store, 1, "written-buffer"),
    ] {
        buf.gpu_res = gpu_res;
        trials.words(&[words[0], words[1], END], &buf, &[at(RESOURCE, class).alias(RESOURCE_NAMED)]);
    }
    let global = Spec { addresses: true, resources: vec![ResSpec::Global], ..cs.clone() };
    trials.words(GLOBAL, &Spec { gpu_res: 1, ..global.clone() }, &[at(RESOURCE, "non-buffer").alias(RESOURCE_NAMED)]);
    for (seg, class) in [(0, "flat"), (1, "scratch"), (2, "global")] {
        let words = [GLOBAL[0], GLOBAL[1], 0xdc30_000c | seg << 14, GLOBAL[3], END];
        trials.words(&words, &global,
            &[at("site.b96d22d31596.1", class).alias("shader.translation.instruction:translation_flat_scratch_unsupported")]);
    }
    for (lds, class) in [(false, "global-vgpr"), (true, "global-lds")] {
        let words = [GLOBAL[0], GLOBAL[1], GLOBAL[2] | u32::from(lds) << 13, GLOBAL[3], END];
        let target = at("site.18f14f4b193c.1", class);
        trials.words(&words, &global,
            &[target, target.alias("shader.translation.instruction:translation_global_lds_unsupported")]);
    }

    let sample = [0xf080_0108, 0, END];
    let mut ps = Spec { user_sgprs: 12, ..spec(Stage::Fragment) };
    let code = rdna::decode_native_program(&sample).unwrap();
    let plan = analysis::analyze_native(&code, ps.user_sgprs, ps.user_base, &Seeds::default());
    let image_index = plan.resources.iter().position(|resource| resource.kind == ResKind::Image).unwrap();
    let make = |class| ResSpec::Image { dim: ImageDim::D3OrD2, class, depth: false };
    ps.resources = plan.resources.iter().map(|resource| match resource.kind {
        ResKind::Image => make(NumClass::Float),
        ResKind::Sampler => ResSpec::Sampler,
        kind => panic!("unexpected image sample operand: {kind:?}"),
    }).collect();
    for (class, name) in [(NumClass::Float,"float"),(NumClass::Sint,"sint"),(NumClass::Uint,"uint"),(NumClass::Any,"any")] {
        ps.resources[image_index] = make(class);
        trials.lower(&code, &plan, &ps, &Modes::NONE, &[
            at("site.a6e25b9f7e42.1", name),
            at("site.b126851277fc.1", "direct-view").operand(image_index as u64),
        ]);
    }
    ps.resources.truncate(image_index);
    trials.lower(&code, &plan, &ps, &Modes::NONE,
        &[at("site.b126851277fc.1", "missing-direct-view").operand(image_index as u64)]);

    for scalar_buffer in [false, true] {
        let (code, plan, mut table) = lod_program(scalar_buffer, false);
        table.lod_stats = false;
        let index = plan.resources.iter().position(|resource| resource.kind == ResKind::ImageTable).unwrap();
        for (bindless, class, name) in [
            (false, NumClass::Float, "push-float"), (false, NumClass::Sint, "push-sint"),
            (false, NumClass::Uint, "push-uint"), (false, NumClass::Any, "push-any"),
            (true, NumClass::Float, "fixed-float"), (true, NumClass::Sint, "fixed-sint"),
            (true, NumClass::Uint, "fixed-uint"), (true, NumClass::Any, "fixed-any"),
        ] {
            table.bindless = bindless;
            table.addresses = bindless;
            table.resources[index] = ResSpec::Image { dim: ImageDim::D2, class, depth: false };
            trials.lower(&code, &plan, &table, &Modes::NONE, &[
                at("site.991d33a4b47b.1", name),
                at("site.b126851277fc.1", "table-view").operand(index as u64),
            ]);
        }
        table.resources.truncate(index);
        trials.lower(&code, &plan, &table, &Modes::NONE,
            &[at("site.b126851277fc.1", "missing-table-view").operand(index as u64)]);
    }
}

fn fixed_layout_cases(trials: &mut Trials) {
    let cs = spec(Stage::Compute);
    trials.words(&[END], &cs, &[at(EMPTY, "nonempty"),
        at(EMPTY, "nonempty").alias("shader.translation.inputs:translation_empty_program"), at(RESULT, "accepted")]);
    for (bindless, batched, class) in [
        (false, false, "push-single"), (false, true, "push-batched"),
        (true, false, "fixed-single"), (true, true, "fixed-batched"),
    ] {
        trials.words(&[END], &Spec { bindless, batched, ..cs.clone() },
            &[at("site.23647b584865.1", class).alias("shader.translation.inputs:layout_fixed_unsupported:batched")]);
    }
    for (bindless, addresses, batched, words, class) in [
        (false, true, false, GLOBAL, "ring-off-single"),
        (false, true, true, GLOBAL, "ring-off-batched"),
        (true, true, false, GLOBAL, "ring-on-single"),
        (true, true, true, GLOBAL, "ring-on-batched"),
    ] {
        trials.words(words, &Spec { bindless, addresses, batched, resources: vec![ResSpec::Global], ..cs.clone() },
            &[at("site.634f1f72f5be.1", class).alias(RING)]);
    }

    let fixed = Spec { bindless: true, addresses: true, ..cs.clone() };
    let rows = [
        ("shader.translation.inputs:layout_fixed_unsupported:gds", "gds"),
        ("shader.translation.inputs:layout_fixed_unsupported:marks", "marks"),
        ("shader.translation.inputs:layout_fixed_unsupported:debug", "debug"),
        ("shader.translation.inputs:layout_fixed_unsupported:buffer_descriptor", "buffer_descriptor"),
    ];
    for (row, _) in rows {
        trials.words(&[END], &fixed, &[at(row, "clear")]);
    }
    // GDS-enabled DS_READ_B32. The native fixed layout has no GDS binding.
    let gds = [0xd800_0000 | op(tables::DS, "ds_read_b32") << 18 | 1 << 17, 0, END];
    trials.words(&gds, &fixed, &[at(rows[0].0, rows[0].1)]);
    let store = mubuf("buffer_store_dword", 0, 0);
    trials.words(&[store[0], store[1], END], &Spec {
        write_marks: true, user_sgprs: 4, resources: vec![RAW_BUFFER], ..fixed.clone()
    }, &[at(rows[1].0, rows[1].1)]);
    trials.words(&[END], &Spec { dump: Some((0, [0; 3])), ..fixed.clone() },
        &[at(rows[2].0, rows[2].1), at(RESULT, "refused")]);
    let load = mubuf("buffer_load_dword", 0, 0);
    trials.words(&[load[0], load[1], END], &Spec {
        addresses: false, user_sgprs: 4, resources: vec![RAW_BUFFER], ..fixed
    }, &[at(rows[3].0, rows[3].1)]);
}

fn pixel_cases(trials: &mut Trials) {
    const MEMORY: &str = "shader.translation.inputs:pops_memory_visibility_unoffered";
    const ORDER: &str = "shader.translation.inputs:pops_wait_sequence_unmatched";
    const PREPARE: &str = "shader.translation.inputs:translation_pops_sequence";
    let plain = spec(Stage::Fragment);
    let end = rdna::decode_native_program(&[END]).unwrap();
    for offered in [false, true] {
        let report = Modes { pops_memory_model: offered, ..Modes::NONE };
        trials.lower(&end, &Plan::default(), &plain, &report, &[
            at(PREPARE, "without-pops"),
            at("site.dd1d8de148e6.1", "no-region").alias(ORDER),
            at("site.1433541d80c2.1", if offered { "no-ordering-offered" } else { "no-ordering-unoffered" }).alias(MEMORY),
        ]);
    }
    let mut memory = ordered_words_for(true, 5);
    memory.splice(17..=17, [0xe070_2000, 0x8000_0100]);
    let code = rdna::decode_native_program(&memory).unwrap();
    let mut ps = Spec { user_sgprs: 4, ..protocol_spec(true) };
    let plan = analysis::analyze_native(&code, ps.user_sgprs, ps.user_base, &Seeds::default());
    ps.resources = vec![RAW_BUFFER; plan.resources.len()];
    for offered in [false, true] {
        let report = Modes { pixel_interlock: true, pops_memory_model: offered, ..Modes::NONE };
        trials.lower(&code, &plan, &ps, &report, &[
            at(PREPARE, "ordered-pops"), at("site.dd1d8de148e6.1", "ordered-memory").alias(ORDER),
            at("site.1433541d80c2.1", if offered { "ordered-memory-offered" } else { "ordered-memory-unoffered" }).alias(MEMORY),
        ]);
    }
    trials.lower(&code, &plan, &Spec { pops_interlock: false, ..ps.clone() }, &Modes::NONE,
        &[at(PREPARE, "unsupported-pops-delivery")]);
    let mut cached = ordered_words_for(true, 5);
    cached.splice(17..=17, [0xf400_0000 | 20 << 6, u32::from(rdna::OP_NULL) << 25]);
    let code = rdna::decode_native_program(&cached).unwrap();
    ps.resources.clear();
    let plan = analysis::analyze_native(&code, ps.user_sgprs, ps.user_base, &Seeds::default());
    assert!(plan.inst_load.contains_key(&(17 * 4)));
    trials.lower(&code, &plan, &ps, &Modes::NONE, &[at("site.dd1d8de148e6.1", "cached-memory").alias(ORDER)]);

    const WRAP: &str = "shader.translation.inputs:cyl_wrap_unoffered";
    let interp = [0xc816_0702, 0xc822_0700, 0xc82e_0701, 0xc85a_0802, 0xc828_0200, 0xc829_0201,
        0xc826_0c02, 0xc832_0c00, 0xf800_180f, 0x160b_0805, END];
    for barycentric in [false, true] {
        let device = DeviceFacts { barycentric, ..DeviceFacts::default() };
        let mut pixel = common_spec_of(&device, Stage::Fragment);
        pixel.barycentric = device.barycentric;
        pixel.ps_inputs = [(0, false), (1, true), (1, true), (2, true)].into_iter()
            .map(|(param, flat)| PsInput { param, flat, default: None }).collect();
        for mask in 0..16 {
            pixel.ps_words.cyl_wrap = vec![mask, 0, 0, 0];
            let class = if mask == 0 { "pixel-without-wrap" } else if barycentric {
                "wrapped-with-offer"
            } else {
                "wrapped-without-offer"
            };
            trials.words(&interp, &pixel, &[at("site.546915d43042.1", class).alias(WRAP)]);
        }
    }
    trials.words(&[END], &spec(Stage::Compute), &[at("site.546915d43042.1", "non-pixel").alias(WRAP)]);
}

const HWREG_CLASSES: &[(&str, &str)] = &[
    (SCENARIO, "slice"), (SCENARIO, "ends-at-bit-31"), (SCENARIO, "whole-word"),
];
const FIRST_WORD: &[(&str, &str)] = &[(SCENARIO, "first"), (SCENARIO, "continuation")];
const ENCODINGS: &[(&str, &str)] = &[
    (SCENARIO, "sop1"), (SCENARIO, "sop2"), (SCENARIO, "sopc"), (SCENARIO, "sopk"), (SCENARIO, "sopp"),
    (SCENARIO, "vop1"), (SCENARIO, "vop2"), (SCENARIO, "vopc"), (SCENARIO, "vop3"), (SCENARIO, "vop3p"),
    (SCENARIO, "smem"), (SCENARIO, "vintrp"), (SCENARIO, "ds"), (SCENARIO, "mubuf"), (SCENARIO, "mtbuf"),
    (SCENARIO, "mimg"), (SCENARIO, "exp"), (SCENARIO, "flat"), (SCENARIO, "scratch"), (SCENARIO, "global"),
];
const NONEMPTY: &[(&str, &str)] = &[(SCENARIO, "nonempty")];
const HWREG_PREMISE: &str = "RDNA2 SOPK MODE is a 32-bit register and the requested field is contained within it";
const ENCODING_PREMISE: &str = "RDNA2 instruction words use only defined ENCODING tags";
const FIRST_PREMISE: &str = "walk_program enters the decoder only for a dword index within the captured slice";
const EMPTY_PREMISE: &str = "a shader program contains at least its terminating instruction";

fn one_sided(classes: &[(&str, &str)], premise: &str) -> bool {
    match premise {
        HWREG_PREMISE => classes == HWREG_CLASSES && (0..32u8).all(|offset| (1..=32u8).all(|size| {
            let hw = HwReg { id: 1, offset, size };
            let wire = hw.encode().unwrap();
            let decoded = HwReg::decode(wire);
            let valid = u16::from(offset) + u16::from(size) <= 32;
            decoded.id == 1 && decoded.offset == offset && decoded.size == size
                && decoded.mask().is_some() == valid
        })),
        FIRST_PREMISE => classes == FIRST_WORD
            && rdna::visit_native_program(&[], |_| panic!("decoder visited an empty extent")).is_ok()
            && rdna::visit_native_program(&[END], |instruction| assert_eq!(instruction.pc, 0)).is_ok(),
        ENCODING_PREMISE => classes == ENCODINGS
            && rdna::decode_native_program(&[END]).is_ok(),
        EMPTY_PREMISE => classes == NONEMPTY
            && rdna::decode_native_program(&[END]).is_ok_and(|program| !program.is_empty())
            && translate::translate_for_stage(&[], &Plan::default(), &spec(Stage::Compute),
                SgFrame::Exact32, 32, false).err().as_deref() == Some("empty program"),
        _ => false,
    }
}

pub(crate) fn fixtures() -> (WitnessBatch, Vec<DomainProof<'static>>) {
    let entries = rdna::seal::registry::parse("wiftrans", CROSSWALK).unwrap();
    let mut trials = Trials::new(&entries);
    decoder_cases(&mut trials);
    position_cases(&mut trials);
    semantics_cases(&mut trials);
    mode_cases(&mut trials);
    resource_cases(&mut trials);
    format_cases(&mut trials);
    fixed_layout_cases(&mut trials);
    pixel_cases(&mut trials);
    let mut domains = Vec::new();
    for (rows, premises, classes, exclusion) in [
        (&["site.eecd2fc6cd24.1", "site.59e493d3c599.1", "site.7c46683b6c23.1", "site.9619b36131ae.1", "site.c8087e113c04.1"][..],
            HWREG_PREMISE, HWREG_CLASSES, "offset + size > 32 would read or write bits outside MODE"),
        (&["site.814f55aa562a.1"][..], ENCODING_PREMISE, ENCODINGS, "an undefined ENCODING tag is not a legal instruction"),
        (&["site.9e36f12e0ee0.1"][..], FIRST_PREMISE, FIRST_WORD, "the walker stops at its bound before requesting a first dword"),
        (&[EMPTY, "shader.translation.inputs:translation_empty_program"][..],
            EMPTY_PREMISE, NONEMPTY, "the empty decoded slice contains neither a payload nor a shader terminator"),
    ] {
        for check in rows {
            let entry = trials.entries[check];
            domains.push(DomainProof {
                row: entry.row, direction: Direction::PassesForAll,
                predicate: entry.binding.predicate, branch: entry.binding.branch, source: entry.source,
                premises, classes, exclusion, test: TEST, executable: one_sided,
                earlier_stop: None, stop_inputs: &[],
            });
        }
    }
    (trials.batch, domains)
}

