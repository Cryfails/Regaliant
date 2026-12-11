use super::*;
use crate::gpu::native_frame::stagedecode::{DeviceFacts, common_spec_of};
use rdna::analysis::{Plan, ResKind, Seeds};
use rdna::seal::registry::Entry;
use rdna::tables::{self, Table};
use rdna::translate::{self, SgFrame, Spec, Stage};
use std::collections::{BTreeMap, BTreeSet};

const END: u32 = 0xbf81_0000;
const CROSSWALK: &str = include_str!("../gpu/native_frame/issue/allwhy/catalogue/wiftrans.seal.tsv");

pub(super) fn entries() -> Vec<Entry<'static>> {
    rdna::seal::registry::parse("wiftrans", CROSSWALK).unwrap().into_iter()
        .filter(|row| row.proof == "seal_audit::tests::translation_seal_domains")
        .collect()
}

fn fixture(row: RowKey<'static>, scenario: &'static str, class: &'static str, operand: u64) -> Input {
    let provenance = if scenario == "native-resource-analysis" {
        Provenance::Premise { missing: class, preserved: "decoded instruction and companion operands" }
    } else {
        Provenance::Varied {
            domain: scenario,
            representative: class,
            preserved: "unchanged operands and preceding native guards",
        }
    };
    Input {
        row, scenario, class, occurrence: Occurrence { command: 0, version: operand, generation: 0 },
        run: Run::Fixture, provenance, device_offer: 0, specialization: scenario,
    }
}

struct Fixtures {
    rows: BTreeMap<&'static str, RowKey<'static>>,
    evidence: Vec<WitnessBatch>,
    sizing: Vec<(&'static str, RowKey<'static>)>,
}

impl Fixtures {
    fn input(&self, check: &str, scenario: &'static str, class: &'static str, operand: u64) -> Input {
        fixture(self.rows[check], scenario, class, operand)
    }

    fn outcome(&mut self, batch: WitnessBatch, check: &str, expected: Outcome) {
        let observed: Vec<_> = batch.events().filter(|(_, _, input)| input.row.check == check)
            .map(|(witness, _, _)| witness.outcome()).collect();
        assert!(!observed.is_empty(), "{check}: no consumed branch");
        assert!(observed.iter().all(|&outcome| outcome == expected), "{check}: {observed:?}");
        self.evidence.push(batch);
    }

    fn sizing(&mut self) {
        use crate::gpu::native_frame::compute::vgpr_allocation_refusal;
        use crate::gpu::native_pass::direct::store::compute::admit_vgpr_sizing;

        let mut seen = BTreeSet::new();
        rdna::translate::what_if::vgpr_sizing_inputs(|words| {
            let mut batch = WitnessBatch::default();
            let inputs = self.sizing.iter().map(|&(predicate, row)| (
                predicate, fixture(row, "decoded-sizing", "decoded-forms", 0),
            )).collect();
            let native = rdna::vgprs::vgpr_extent_bounded_words(words).map_err(|r| r.name);
            let field = rdna::vgprs::FIELD_MASK;
            let expected = vgpr_allocation_refusal(field, field, native, false);
            {
                let mut evaluation = rdna::seal::Evaluation::begin_routed(&mut batch, inputs);
                assert_eq!(admit_vgpr_sizing(words, field, field, false, &mut evaluation), expected);
            }
            let mut useful = false;
            for (witness, _, input) in batch.events() {
                useful |= seen.insert((input.row.check, witness.branch()));
            }
            if useful {
                self.evidence.push(batch);
            }
        });
    }

    fn analysis(&mut self, words: &[u32], users: u16, check: &'static str, class: &'static str,
        operand: u64, expected: Outcome,
    ) {
        let mut batch = WitnessBatch::default();
        let code = rdna::decode_native_program(words).unwrap();
        let plan = rdna::analysis::analyze_native_sealed(&code, users, 0, &Seeds::default(), &mut batch, |at, id| {
            (id == check && at == operand).then(|| self.input(check, "native-resource-analysis", class, at))
        });
        let native = rdna::analysis::analyze_native(&code, users, 0, &Seeds::default());
        assert_eq!(format!("{plan:?}"), format!("{native:?}"), "{words:x?}");
        self.outcome(batch, check, expected);
    }

    fn analysis_cases(&mut self) {
        const BASE: &str = "site.2f1b0ac324d6.1";
        const ORIGIN: &str = "site.9c65531c8d76.1";
        const DESCRIPTOR: &str = "site.d4dd13900d5c.1";
        use Outcome::{Fail, Pass};
        // Table 73. All scalar load widths and SBASE selectors, with a
        // missing, known and NULL SOFFSET. The guard reads address provenance.
        for width in 0..5 {
            for base in (0..128).step_by(2) {
                for soffset in [u32::from(rdna::OP_NULL), 40, 42] {
                    let [lo, hi] = smem(width, 64, base, soffset, 4);
                    let (class, result) = if base < 32 { ("user-pair", Pass) } else { ("unknown-pair", Fail) };
                    self.analysis(&[0xbea8_0381, lo, hi, END], 32, BASE, class, 4, result);
                }
            }
        }
        let [p0, p1] = smem(1, 4, 0, u32::from(rdna::OP_NULL), 0);
        let [l0, l1] = smem(0, 8, 4, u32::from(rdna::OP_NULL), 0);
        self.analysis(&[p0, p1, l0, l1, END], 2, BASE, "loaded-pair", 8, Pass);

        let low = sop2("s_add_u32", 4, 0, 255);
        let high = sop2("s_addc_u32", 5, 1, 128);
        for offset in [-0x100000, -4, -1, 0, 1, 3, 4, 7, 8, 0xfffff] {
            for bias in [0, u32::MAX - 8, u32::MAX - 7, u32::MAX - 3, u32::MAX] {
                let [lo, hi] = smem(3, 8, 4, 2, offset);
                let (class, result) = if offset < 4 {
                    ("zero-aligned-offset", Pass)
                } else if u64::from(bias) + u64::from(offset as u32 & !3) > u64::from(u32::MAX) {
                    ("overflow", Fail)
                } else {
                    ("in-bounds", Pass)
                };
                self.analysis(&[low, bias, high, lo, hi, END], 3, ORIGIN, class, 12, result);
            }
        }
        let mimg = [0xf000_0108, 4 << 8];
        let mubuf = [0xe050_2000, 0x8000_0100];
        for (words, width) in [(mubuf, 4), (mimg, 8)] {
            for users in 0..=width {
                let (class, result) = if users == width { ("resolved", Pass) } else { ("unknown", Fail) };
                self.analysis(&[words[0], words[1], END], users, DESCRIPTOR, class, 0, result);
            }
        }
        let [lo, hi] = smem(2, 8, 0, 2, 0);
        let [buffer_lo, buffer_hi] = smem(10, 8, 0, 2, 0);
        let table = [lo, hi, buffer_lo, buffer_hi, mimg[0], mimg[1] | 2 << 16, END];
        let code = rdna::decode_native_program(&table).unwrap();
        let plan = rdna::analysis::analyze_native(&code, 3, 0, &Seeds::default());
        let target = plan.resources.iter().position(|resource| resource.kind == ResKind::Image).unwrap();
        self.analysis(&table, 3, DESCRIPTOR, "unresolved-table", target as u64, Fail);
    }

    fn lowering(&mut self, words: &[u32], spec: &Spec, frame: SgFrame, lanes: u32,
        check: &'static str, pc: Option<u32>, class: &'static str, expected: Outcome,
    ) {
        let mut batch = WitnessBatch::default();
        let code = rdna::decode_native_program(words).unwrap();
        let plan = rdna::analysis::analyze_native(&code, spec.user_sgprs, spec.user_base, &Seeds::default());
        let result = translate::translate_lowering_sealed::<true>(
            &code, &plan, spec, frame, lanes, true, &mut batch,
            |id, at| (id == check && at == pc).then(|| self.input(id, "native-lowering", class, at.map_or(u64::MAX, u64::from))),
            |_| Vec::new(), |_| {},
        );
        let native = translate::what_if::translate_for_replay(&code, &plan, spec, frame, lanes, true);
        assert_eq!(result.as_ref().map(|o| (&o.spirv, &o.warnings)),
            native.as_ref().map(|o| (&o.spirv, &o.warnings)), "{words:x?}");
        assert!(batch.events().any(|(_, _, input)| input.row.check == check),
            "{check} {class} {words:x?}: {:?}", result.as_ref().map(|out| &out.warnings));
        self.outcome(batch, check, expected);
    }

    fn lowering_cases(&mut self) {
        use Outcome::{Fail, Pass};
        const READ: u32 = 0xd760_0004;
        const MOV: u32 = 0x7e02_0280;
        let pixel = common_spec_of(&DeviceFacts::default(), Stage::Fragment);

        // RDNA2 DPP16 Table 91. Test every control and keep its native route.
        for control in 0..512 {
            let class = match control {
                0..=0xff => "quad",
                0x101..=0x10f => "shift_left",
                0x111..=0x11f => "shift_right",
                0x121..=0x12f => "rotate_right",
                0x140 => "mirror",
                0x141 => "half_mirror",
                0x150..=0x15f => "share",
                0x160..=0x16f => "xor",
                _ => "reserved",
            };
            let result = if class == "reserved" { Fail } else { Pass };
            self.lowering(&[0x7e02_02fa, 0xff00_0011 | control << 8, END], &pixel, SgFrame::Exact32, 32,
                "site.d00edc223d43.1", Some(0), class, result);
        }

        let mut mode = pixel.clone();
        mode.float_mode = translate::floatmode::FloatMode::from_word(0xf0);
        for selector in 0..64 {
            for field in [0, 1 << 6, 1 << 11, 0xf800] {
                let words = [sopk("s_getreg_b32", 2, field | selector), END];
                if selector == 25 {
                    // PACKER is classified by POPS prepare, before the retained SOPK body.
                    let code = rdna::decode_native_program(&words).unwrap();
                    let mut batch = WitnessBatch::default();
                    let result = translate::translate_lowering_sealed::<true>(
                        &code, &Plan::default(), &mode, SgFrame::Exact32, 32, true, &mut batch,
                        |id, pc| (id == "site.8b6b9642277d.1" && pc == Some(0))
                            .then(|| self.input(id, "native-lowering", "unmodeled", 0)),
                        |_| Vec::new(), |_| {},
                    );
                    let native = translate::what_if::translate_for_replay(
                        &code, &Plan::default(), &mode, SgFrame::Exact32, 32, true,
                    );
                    assert_eq!(result.err().expect("PACKER refusal"), native.err().expect("native PACKER refusal"));
                    assert!(batch.events().next().is_none());
                } else {
                    let class = if selector == 1 { "mode" } else { "unmodeled" };
                    let result = if selector == 1 { Pass } else { Fail };
                    self.lowering(&words, &mode, SgFrame::Exact32, 32,
                        "site.8b6b9642277d.1", Some(0), class, result);
                }
            }
        }
        for word in [0xbf8d_0000, 0xbf8d_0001, 0xbf8d_ffff] {
            self.lowering(&[word, END], &pixel, SgFrame::Exact32, 32, "site.bed5f3f65497.1", Some(0), "named-fallback", Fail);
        }
        self.lowering(&[0x7e01_fe80, END], &pixel, SgFrame::Exact32, 32, "site.bed5f3f65497.1", Some(0), "unknown-fallback", Fail);

        for stage in [Stage::Fragment, Stage::Compute, Stage::Vertex] {
            let mut spec = common_spec_of(&DeviceFacts::default(), stage);
            spec.cs_local_size = [64, 1, 1];
            for name in ["s_sendmsg", "s_sendmsghalt"] {
                for imm in [0, 2, 3, 4, 5, 6, 8, 9, 0x19, 0x109, 0xffff] {
                    let (class, result) = match (name, stage, imm) {
                        ("s_sendmsghalt", _, _) => ("sendmsghalt", Fail),
                        ("s_sendmsg", Stage::Vertex, 9) => ("vertex-allocation", Pass),
                        _ => ("other-sendmsg", Fail),
                    };
                    self.lowering(&[sopp(name, imm), END], &spec, SgFrame::Exact32, 32, "site.8d4738075c6a.1", Some(0), class, result);
                }
            }
            self.lowering(&[sopk("s_movk_i32", 29, 0x1234), END], &spec, SgFrame::Exact32, 32,
                "site.b4443994dcb0.1", Some(0), "retained-sopk", Pass);
        }
        let (words, release) = pops_program();
        let mut ordered = pixel.clone();
        ordered.cs_rsrc2 = translate::RSRC2_LOAD_COLLISION_WAVEID;
        ordered.pops_interlock = true;
        self.lowering(&words, &ordered, SgFrame::Exact32, 32, "site.8d4738075c6a.1", Some(release), "pixel-ordered", Pass);
        self.lowering(&words, &ordered, SgFrame::Exact32, 32, "site.3adae1972142.1", Some(release), "prepared-release", Pass);
        self.lowering(&words, &ordered, SgFrame::Exact32, 32, "site.b4443994dcb0.1", Some(release - 4), "retained-sopk", Pass);

        let mut wave = pixel.clone();
        wave.wave64 = true;
        for lanes in [16, 32, 48, 64, 128, 256] {
            let frame = SgFrame::for_size(lanes);
            let (class, result) = if matches!(frame, SgFrame::Refused(_)) { ("refused-frame", Fail) } else { ("admitted-frame", Pass) };
            for select in [4, 128, 159, 160, 191, 192, 193, 208] {
                let words = [READ, 273 | select << 9, END];
                self.lowering(&words, &wave, frame, lanes, "site.d63de71c4f83.1", Some(0), class, result);
            }
        }
        let words = [READ, 273 | 128 << 9, END];
        for frame in [SgFrame::Exact32, SgFrame::for_size(16)] {
            let (class, result) = if matches!(frame, SgFrame::Refused(_)) { ("prior-frame-refusal", Pass) } else { ("frame-needs-warning", Fail) };
            self.lowering(&words, &wave, frame, 0, "site.788213c52898.1", Some(0), class, result);
            self.lowering(&words, &wave, frame, 32, "site.fd890757d1bf.1", Some(0), class, result);
        }
        for flags in 0..8 {
            wave.per_lane = flags & 1 != 0;
            wave.lane_votes = flags & 2 != 0;
            wave.lockstep_off = flags & 4 != 0;
            for frame in [SgFrame::Exact32, SgFrame::Wide(64), SgFrame::Wide(128), SgFrame::for_size(16)] {
                let (class, result) = if frame == SgFrame::Exact32 { ("exact-frame", Pass) }
                    else if flags == 0 { ("nonexact-no-mode", Pass) } else { ("nonexact-mode", Fail) };
                self.lowering(&[MOV, END], &wave, frame, 32, "site.13ea251592b8.1", None, class, result);
            }
        }
    }
}

fn op(table: Table, name: &str) -> u32 {
    u32::from(table.iter().find(|(_, mnemonic)| mnemonic.split('/').next() == Some(name)).unwrap().0)
}
fn sop1(name: &str, dst: u32, src: u32) -> u32 {
    0xbe80_0000 | dst << 16 | op(tables::SOP1, name) << 8 | src
}
fn sop2(name: &str, dst: u32, src0: u32, src1: u32) -> u32 {
    0x8000_0000 | op(tables::SOP2, name) << 23 | dst << 16 | src1 << 8 | src0
}
fn sopk(name: &str, dst: u32, imm: u32) -> u32 {
    0xb000_0000 | op(tables::SOPK, name) << 23 | dst << 16 | imm
}
fn sopp(name: &str, imm: u32) -> u32 {
    0xbf80_0000 | op(tables::SOPP, name) << 16 | imm
}
fn sopc(name: &str, src0: u32, src1: u32) -> u32 {
    0xbf00_0000 | op(tables::SOPC, name) << 16 | src1 << 8 | src0
}
fn smem(op: u32, dest: u32, base: u32, soffset: u32, imm: i32) -> [u32; 2] {
    [0xf400_0000 | op << 18 | dest << 6 | base / 2, soffset << 25 | (imm as u32 & 0x1f_ffff)]
}

fn pops_program() -> (Vec<u32>, u32) {
    // RDNA2 collision wave ID, PACKER register and ordered pixel release.
    // The native POPS recognizer consumes the overlap guard and polling loop.
    let words = vec![
        sop1("s_mov_b32", 30, 130),
        sopc("s_bitcmp1_b32", 1, 159), sopp("s_cbranch_scc0", 14),
        sop2("s_bfe_u32", 10, 1, 255), 0x2001c, sop2("s_lshl1_add_u32", 10, 10, 129),
        sopk("s_setreg_b32", 10, 25 | 2 << 11),
        sop2("s_bfe_u32", 11, 1, 255), 0xa0010,
        sop2("s_nand_b32", 12, 1, 255), 0x3ff, sop2("s_add_i32", 11, 11, 12),
        sop2("s_add_i32", 13, 239, 12), sopc("s_cmp_lt_u32", 11, 13),
        sopp("s_cbranch_scc1", 2), sopp("s_sleep", 0xffff), sopp("s_branch", 0xfffb),
        sopk("s_movk_i32", 29, 0x1234), sopp("s_sendmsg", 7), sop1("s_mov_b32", 31, 131), END,
    ];
    (words, 18 * 4)
}

fn sizing_proof(classes: &[(&str, &str)], check: &str) -> bool {
    if classes != [("decoded-sizing", "decoded-forms")] {
        return false;
    }
    if matches!(check, "site.3d99c27cb0e9.1" | "site.3d26b2ab649d.1") {
        return relative_store_domain();
    }
    rdna::translate::what_if::vgpr_uniform_opcode(check)
}

fn relative_store_domain() -> bool {
    // RDNA2 ISA §12.8: the relative VOP1 forms have explicit bases.
    // The store uses bounded sizing; relative instructions take that arm
    // before the ordinary signature check. The unbounded API still refuses.
    let mut relative = 0;
    let mut ordinary = 0;
    for &(op, name) in tables::VOP1 {
        let words = [0x7e02_0100 | u32::from(op) << 9, END];
        let bounded = rdna::vgprs::vgpr_extent_bounded_words(&words);
        let fixed = rdna::vgprs::vgpr_extent_words(&words);
        match name.split('/').next().unwrap() {
            "v_movreld_b32" | "v_movrels_b32" | "v_movrelsd_b32" | "v_movrelsd_2_b32" | "v_swaprel_b32" => {
                if !bounded.is_ok_and(|extent| extent.relative)
                    || !fixed.is_err_and(|refusal| refusal.name == rdna::vgprs::DYNAMIC)
                {
                    return false;
                }
                relative += 1;
            }
            _ => {
                if bounded.map(|extent| extent.fixed) != fixed {
                    return false;
                }
                ordinary += 1;
            }
        }
    }
    relative > 0 && ordinary > 0
}

fn release_proof(classes: &[(&str, &str)], premise: &str) -> bool {
    if classes != [("native-lowering", "prepared-release")] || premise != "unique separate release from native POPS prepare" {
        return false;
    }
    let mut spec = common_spec_of(&DeviceFacts::default(), Stage::Fragment);
    spec.pops_interlock = true;
    spec.cs_rsrc2 = translate::RSRC2_LOAD_COLLISION_WAVEID;
    let (words, release) = pops_program();
    let duplicate = {
        let mut duplicate = words.clone();
        duplicate.insert(release as usize / 4, sopp("s_sendmsg", 7));
        duplicate
    };
    let accepts = |words: &[u32]| {
        let code = rdna::decode_native_program(words).unwrap();
        translate::what_if::translate_for_replay(&code, &Plan::default(), &spec, SgFrame::Exact32, 32, true).is_ok()
    };
    accepts(&words) && !accepts(&duplicate)
}

fn packer_proof(classes: &[(&str, &str)], premise: &str) -> bool {
    if classes != [("native-lowering", "retained-sopk")] || premise != "native POPS prepare strips packer uses before SOPK emission" {
        return false;
    }
    let spec = common_spec_of(&DeviceFacts::default(), Stage::Fragment);
    let accepts = |word| {
        let code = rdna::decode_native_program(&[word, END]).unwrap();
        translate::what_if::translate_for_replay(&code, &Plan::default(), &spec, SgFrame::Exact32, 32, true).is_ok()
    };
    accepts(sopk("s_movk_i32", 29, 0x1234)) && !accepts(sopk("s_setreg_b32", 29, 25 | 2 << 11))
}

fn unsupported_proof(classes: &[(&str, &str)], premise: &str) -> bool {
    classes == [("native-lowering", "named-fallback"), ("native-lowering", "unknown-fallback")]
        && premise == "native ALU fallback always issues an unsupported warning"
        && [0xbf8d_0000, 0x7e01_fe80].iter().all(|&word| {
            let spec = common_spec_of(&DeviceFacts::default(), Stage::Fragment);
            let code = rdna::decode_native_program(&[word, END]).unwrap();
            translate::what_if::translate_for_replay(&code, &Plan::default(), &spec, SgFrame::Exact32, 32, true)
                .is_ok_and(|out| out.warnings.iter().any(|warning| warning.starts_with("0x0: unsupported ")))
        })
}

pub(super) fn domains<'a>(entries: &'a [Entry<'static>]) -> Vec<DomainProof<'a>> {
    const SIZE_CLASSES: &[(&str, &str)] = &[("decoded-sizing", "decoded-forms")];
    let mut groups: BTreeMap<RowKey<'static>, Vec<&Entry<'static>>> = BTreeMap::new();
    for entry in entries {
        groups.entry(entry.row).or_default().push(entry);
    }
    groups.values().filter_map(|entries| {
        let entry = entries[0];
        if entries.iter().any(|other| other.binding.outcome != entry.binding.outcome) {
            return None;
        }
        let (premises, classes, exclusion, executable): (_, _, _, fn(&[(&str, &str)], &str) -> bool) =
            match entry.binding.predicate {
                "alu.ordered_release" => (
                    "unique separate release from native POPS prepare", &[("native-lowering", "prepared-release")][..],
                    "wrong or duplicate SENDMSG stops at native prepare; combined END lowers separately", release_proof,
                ),
                "alu.retained_sopk" => (
                    "native POPS prepare strips packer uses before SOPK emission", &[("native-lowering", "retained-sopk")][..],
                    "packer HWREG uses outside the proved removed poll are refused before SOPK emission", packer_proof,
                ),
                "alu.unsupported" => (
                    "native ALU fallback always issues an unsupported warning",
                    &[("native-lowering", "named-fallback"), ("native-lowering", "unknown-fallback")][..],
                    "ALU cases with an admitted emitter never reach the fallback", unsupported_proof,
                ),
                "vgpr.relative_sig" | "vgpr.relative_extent" => (entry.row.check, SIZE_CLASSES,
                    "the store uses bounded sizing and handles M0-relative forms before ordinary VALU signatures", sizing_proof),
                _ => (entry.row.check, SIZE_CLASSES,
                    "reserved encodings or earlier native guards stop outside this opcode-width domain", sizing_proof),
            };
        Some(DomainProof {
            row: entry.row, direction: if entry.binding.outcome == ExpectedOutcome::Pass { Direction::PassesForAll } else { Direction::FailsForAll },
            predicate: entry.binding.predicate, branch: entry.binding.branch, source: entry.source,
            premises, classes, exclusion, test: entry.proof, executable, earlier_stop: None, stop_inputs: &[],
        })
    }).collect()
}

fn fixtures(entries: &[Entry<'static>]) -> Fixtures {
    Fixtures {
        rows: entries.iter().map(|entry| (entry.row.check, entry.row)).collect(),
        evidence: Vec::new(),
        sizing: entries.iter().filter(|entry| entry.binding.consumption == "vgpr.sizing.consume")
            .map(|entry| (entry.binding.predicate, entry.row))
            .collect::<BTreeMap<_, _>>().into_iter().collect(),
    }
}

pub(super) fn collect_sizing(entries: &[Entry<'static>]) -> Vec<WitnessBatch> {
    let mut cases = fixtures(entries);
    cases.sizing();
    cases.evidence
}

pub(super) fn collect_other(entries: &[Entry<'static>]) -> Vec<WitnessBatch> {
    let mut cases = fixtures(entries);
    cases.analysis_cases();
    cases.lowering_cases();
    cases.evidence
}
