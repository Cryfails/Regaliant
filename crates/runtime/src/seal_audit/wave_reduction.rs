use super::{Direction, DomainProof, Entry, Input, Occurrence, Provenance, Run, WitnessBatch};
use crate::gpu::native_frame::stagedecode::{DeviceFacts, common_spec_of};
use rdna::seal::{Evaluation, InputKind, On};
use rdna::translate::{SgFrame, Stage, translate_for_stage, translate_with_wave_witness};

const SCENARIO: &str = "prepared-wave64-fragment";
const SOURCE: &str = "crates/rdna/src/translate/waveor.rs::";
const JOIN: usize = 13;
const CND: usize = 1;
const DPP: usize = 3;
const PERM: usize = 11;
const READ: usize = 14;

// AMD RDNA2 ISA §§6.9, 6.10, 12.12: an EXEC save, four DPP16 row
// shifts, a cross-row permute, an OR, then a V_READLANE at lane 31.
pub(super) const REDUCTION: [u32; 17] = [
    0xbeea_287e,
    0xd501_0011,
    0x01aa_1880,
    0x3822_22fa,
    0xff01_1111,
    0x3822_22fa,
    0xff01_1211,
    0x3822_22fa,
    0xff01_1411,
    0x3822_22fa,
    0xff01_1811,
    0xd778_1010,
    0x0305_8311,
    0x3822_2111,
    0xd760_0004,
    0x0001_3f11,
    0xbf81_0000,
];

// V_MOVRELD has an M0-relative destination so the use-def walk cannot
// name the written VGPR. Its allocation is supplied to both translators.
const OPAQUE_WRITER: u32 = 0x7e22_8511;

fn operand(word: u32, shift: u32, bits: u32, value: u32) -> u32 {
    (word & !(((1 << bits) - 1) << shift)) | (value << shift)
}

fn fixture(predicate: &str, class: &str) -> Vec<u32> {
    let mut words = REDUCTION.to_vec();
    match (predicate, class) {
        ("wave.chain", "proof")
        | (
            "wave.join.writer" | "wave.perm.writer" | "wave.dpp.writer" | "wave.cnd.writer",
            "writer",
        )
        | ("wave.join.op", "vop2-register-or")
        | ("wave.join.sources", "vgpr")
        | ("wave.join.in_place", "src0-in-place")
        | ("wave.perm.shape", "other-row")
        | ("wave.perm.value_live", "before-permute")
        | ("wave.dpp.extension", "dpp16")
        | ("wave.dpp.shape", "same-register")
        | ("wave.dpp.control", "row-shr1" | "row-shr2" | "row-shr4" | "row-shr8")
        | ("wave.dpp.masks", "unique-all-enabled")
        | ("wave.cnd.base", "zero-and-vgpr")
        | ("wave.cnd.modifiers", "none")
        | ("wave.cnd.mask_operand", "vop3-even")
        | ("wave.cnd.exec", "all-enabled")
        | ("wave.cnd.fact", "reached-cndmask")
        | ("wave.cnd.saved", "saved")
        | ("wave.cnd.containment", "within-launch") => {}
        ("wave.chain", "missing-proof") | ("wave.join.writer", "no-writer") => {
            words[READ + 1] = 0x0001_3f12;
        }
        ("wave.join.writer", "opaque-writer") => words.insert(READ, OPAQUE_WRITER),
        ("wave.join.op", "vop2-register-other") => words[JOIN] += 1 << 25,
        ("wave.join.op", "vop2-inline-or" | "vop2-inline-other") => {
            words[JOIN] = operand(words[JOIN], 0, 9, 128);
            if class == "vop2-inline-other" {
                words[JOIN] += 1 << 25;
            }
        }
        ("wave.join.op", "vop2-literal-or" | "vop2-literal-other") => {
            words[JOIN] = operand(words[JOIN], 0, 9, 255);
            if class == "vop2-literal-other" {
                words[JOIN] += 1 << 25;
            }
            words.insert(READ, 0);
        }
        ("wave.join.op", "vop3") => {
            words.splice(JOIN..READ, [0xd51c_0011, 0x0002_2111]);
        }
        ("wave.join.op", "dpp16" | "dpp8" | "dpp8fi" | "sdwa") => {
            let (src, extension) = match class {
                "dpp16" => (250, 0xff00_e411),
                "dpp8" => (233, 0xfac6_8811),
                "dpp8fi" => (234, 0xfac6_8811),
                "sdwa" => (249, 0x0606_0611),
                _ => unreachable!(),
            };
            words[JOIN] = operand(words[JOIN], 0, 9, src);
            words.insert(READ, extension);
        }
        ("wave.join.sources", "scalar") => words[JOIN] = operand(words[JOIN], 0, 9, 0),
        ("wave.join.sources", "literal") => {
            words[JOIN] = operand(words[JOIN], 0, 9, 255);
            words.insert(READ, 0);
        }
        ("wave.join.in_place", "both-in-place") => words[JOIN] = operand(words[JOIN], 9, 8, 17),
        ("wave.join.in_place", "src1-in-place") => words[JOIN] = 0x3822_2310,
        ("wave.join.in_place", "neither-in-place") => words[JOIN] = operand(words[JOIN], 0, 9, 272),
        ("wave.perm.writer", "no-writer") => words[JOIN] = operand(words[JOIN], 9, 8, 18),
        ("wave.perm.writer", "opaque-writer") => words.insert(JOIN, OPAQUE_WRITER),
        ("wave.perm.shape", "same-row") => words[PERM] -= 1 << 16,
        ("wave.perm.shape", "wrong-source") => {
            words[PERM + 1] = operand(words[PERM + 1], 0, 9, 272)
        }
        ("wave.perm.shape", "first-selector") => {
            words[PERM + 1] = operand(words[PERM + 1], 9, 9, 192)
        }
        ("wave.perm.shape", "second-selector") => {
            words[PERM + 1] = operand(words[PERM + 1], 18, 9, 192)
        }
        ("wave.perm.value_live", "after-permute") => words.insert(JOIN, 0x7e22_0311),
        ("wave.dpp.writer", "no-writer") => {
            words.drain(CND..DPP + 2);
        }
        ("wave.dpp.writer", "opaque-writer") => words.insert(PERM, OPAQUE_WRITER),
        ("wave.dpp.extension", "plain") => {
            words.splice(DPP..DPP + 2, [0x3822_2311]);
        }
        ("wave.dpp.shape", "other-op") => words[DPP] += 1 << 25,
        ("wave.dpp.shape", "other-src0") => words[DPP + 1] = operand(words[DPP + 1], 0, 8, 16),
        ("wave.dpp.shape", "other-src1") => words[DPP] = operand(words[DPP], 9, 8, 16),
        ("wave.dpp.control", "other-control") => {
            words[DPP + 1] = operand(words[DPP + 1], 8, 9, 0x113)
        }
        ("wave.dpp.masks", "duplicate") => words[DPP + 1] = operand(words[DPP + 1], 8, 9, 0x112),
        ("wave.dpp.masks", "row-mask") => words[DPP + 1] = operand(words[DPP + 1], 28, 4, 14),
        ("wave.dpp.masks", "bank-mask") => words[DPP + 1] = operand(words[DPP + 1], 24, 4, 14),
        ("wave.dpp.masks", "modifiers") => words[DPP + 1] |= 1 << 20,
        ("wave.cnd.writer", "no-writer") => {
            words.drain(CND..DPP);
        }
        ("wave.cnd.writer", "opaque-writer") => words.insert(DPP, OPAQUE_WRITER),
        ("wave.cnd.base", "other-src0") => words[CND + 1] = operand(words[CND + 1], 0, 9, 129),
        ("wave.cnd.base", "other-src1") => words[CND + 1] = operand(words[CND + 1], 9, 9, 128),
        ("wave.cnd.base", "other-op") => {
            words.splice(CND..DPP, [0x7e22_0311]);
        }
        ("wave.cnd.modifiers", "abs") => words[CND] |= 1 << 8,
        ("wave.cnd.modifiers", "neg") => words[CND + 1] |= 1 << 29,
        ("wave.cnd.modifiers", "omod") => words[CND + 1] |= 1 << 27,
        ("wave.cnd.modifiers", "clamp") => words[CND] |= 1 << 15,
        ("wave.cnd.extension", "vop2-inline-zero") | ("wave.cnd.mask_operand", "vop2-implicit") => {
            words.splice(CND..DPP, [0x0222_1880]);
        }
        ("wave.cnd.mask_operand", "vop3-odd") => words[CND + 1] |= 1 << 18,
        ("wave.cnd.mask_operand", "vop3-high") => {
            words[CND + 1] = operand(words[CND + 1], 18, 9, 128)
        }
        ("wave.cnd.exec", "not-all-enabled") => words[0] = 0xbf80_0000,
        ("wave.cnd.saved", "no-saved") => words[0] = 0xbefe_04c1,
        ("wave.cnd.containment", "unproved-mask") => {
            words[CND + 1] = operand(words[CND + 1], 18, 9, 20)
        }
        ("wave.cnd.containment", "unproved-save") => {
            // Set EXEC to the unknown pair s[20:21] before the saveexec,
            // then CNDMASK uses the saved pair itself. Only the second
            // term of the containment check lacks its proof.
            words.insert(0, 0xbefe_0414);
        }
        _ => panic!("no fixture for {predicate}/{class}"),
    }
    words
}

// Derive the denominator from the decoded instruction forms and use-def
// alternatives above, before iterating registered obligations.
const DOMAINS: &[(&str, &[&str])] = &[
    ("wave.chain", &["proof", "missing-proof"]),
    (
        "wave.join.writer",
        &["writer", "no-writer", "opaque-writer"],
    ),
    (
        "wave.join.op",
        &[
            "vop2-register-or",
            "vop2-register-other",
            "vop2-inline-or",
            "vop2-inline-other",
            "vop2-literal-or",
            "vop2-literal-other",
            "vop3",
            "dpp16",
            "dpp8",
            "dpp8fi",
            "sdwa",
        ],
    ),
    ("wave.join.sources", &["vgpr", "scalar", "literal"]),
    (
        "wave.join.in_place",
        &[
            "src0-in-place",
            "both-in-place",
            "src1-in-place",
            "neither-in-place",
        ],
    ),
    (
        "wave.perm.writer",
        &["writer", "no-writer", "opaque-writer"],
    ),
    (
        "wave.perm.shape",
        &[
            "other-row",
            "same-row",
            "wrong-source",
            "first-selector",
            "second-selector",
        ],
    ),
    ("wave.perm.value_live", &["before-permute", "after-permute"]),
    ("wave.dpp.writer", &["writer", "no-writer", "opaque-writer"]),
    ("wave.dpp.extension", &["dpp16", "plain"]),
    (
        "wave.dpp.shape",
        &["same-register", "other-op", "other-src0", "other-src1"],
    ),
    (
        "wave.dpp.control",
        &[
            "row-shr1",
            "other-control",
            "row-shr2",
            "row-shr4",
            "row-shr8",
        ],
    ),
    (
        "wave.dpp.masks",
        &[
            "unique-all-enabled",
            "duplicate",
            "row-mask",
            "bank-mask",
            "modifiers",
        ],
    ),
    ("wave.cnd.writer", &["writer", "no-writer", "opaque-writer"]),
    (
        "wave.cnd.base",
        &["zero-and-vgpr", "other-src0", "other-src1", "other-op"],
    ),
    (
        "wave.cnd.modifiers",
        &["none", "abs", "neg", "omod", "clamp"],
    ),
    ("wave.cnd.extension", &["vop2-inline-zero"]),
    (
        "wave.cnd.mask_operand",
        &["vop3-even", "vop3-odd", "vop2-implicit", "vop3-high"],
    ),
    ("wave.cnd.exec", &["all-enabled", "not-all-enabled"]),
    ("wave.cnd.fact", &["reached-cndmask"]),
    ("wave.cnd.saved", &["saved", "no-saved"]),
    (
        "wave.cnd.containment",
        &["within-launch", "unproved-mask", "unproved-save"],
    ),
];

fn registered_domain(entries: &[Entry<'static>]) {
    use std::collections::BTreeSet;
    let required: BTreeSet<_> = DOMAINS
        .iter()
        .flat_map(|&(predicate, classes)| classes.iter().map(move |&class| (predicate, class)))
        .collect();
    let actual: BTreeSet<_> = entries
        .iter()
        .map(|entry| (entry.binding.predicate, entry.class))
        .collect();
    assert_eq!(actual, required, "wave reduction domain registration");
    assert_eq!(
        entries.len(),
        required.len(),
        "duplicate wave reduction classes"
    );
}

pub(super) fn collect(entries: &[Entry<'static>]) -> WitnessBatch {
    registered_domain(entries);
    let mut batch = WitnessBatch::default();
    let mut spec = common_spec_of(&DeviceFacts::default(), Stage::Fragment);
    spec.wave64 = true;
    spec.lane_guards = true;
    spec.vgprs = Some(rdna::vgprs::Allocation::of_field(7, true));
    for entry in entries {
        let predicate = entry.binding.predicate;
        let class = entry.class;
        let words = fixture(predicate, class);
        let code = rdna::decode_native_program(&words).unwrap();
        let pc = code
            .iter()
            .find(|ins| {
                ins.const_lane_op()
                    .is_some_and(|(write, _, lane)| !write && lane == 31)
            })
            .unwrap()
            .pc;
        let plan = rdna::analysis::analyze(&code, spec.user_sgprs, spec.user_base);
        let provenance = match entry.kind {
            InputKind::Premise => Provenance::Premise {
                missing: "reachable lane read and its same-block use-def and EXEC facts",
                preserved: "wave64 fragment stage and Exact32 frame with decoded instructions",
            },
            InputKind::Varied => Provenance::Varied {
                domain: predicate,
                representative: class,
                preserved: "wave64 fragment, Exact32 frame, same reduction and inputs outside the named field or form",
            },
            _ => panic!("unexpected wave proof kind"),
        };
        let input = Input {
            row: entry.row,
            scenario: SCENARIO,
            class,
            occurrence: Occurrence {
                command: u64::from(pc),
                version: 0,
                generation: 0,
            },
            run: Run::Fixture,
            provenance,
            device_offer: 32,
            specialization: "fragment-wave64-exact32",
        };
        let off = translate_for_stage(&code, &plan, &spec, SgFrame::Exact32, 32, false)
            .map(|output| (output.spirv, output.warnings));
        let on = {
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input);
            translate_with_wave_witness(
                &code,
                &plan,
                &spec,
                SgFrame::Exact32,
                32,
                false,
                pc,
                &mut evaluation,
            )
            .map(|output| (output.spirv, output.warnings))
        };
        assert_eq!(off, on, "{predicate}/{class}");
    }
    batch
}

const EXTENSION_PREMISES: &str = "reached VOP2 CNDMASK with decoded SRC0=128";
const FACT_PREMISES: &str = "same analyzed CNDMASK PC reached and included in exec_all";
const EXTENSION_CLASSES: &[(&str, &str)] = &[(SCENARIO, "vop2-inline-zero")];
const FACT_CLASSES: &[(&str, &str)] = &[(SCENARIO, "reached-cndmask")];

fn prove_extension(classes: &[(&str, &str)], premises: &str) -> bool {
    classes == EXTENSION_CLASSES
        && premises == EXTENSION_PREMISES
        && (0..256).all(|src1| {
            let i = rdna::decode(&[0x0222_0080 | src1 << 9], 0).unwrap();
            i.enc == rdna::Enc::Vop2
                && i.base_name() == Some("v_cndmask_b32")
                && i.src(0) == 128
                && i.ext == rdna::Ext::None
        })
}

fn prove_fact(classes: &[(&str, &str)], premises: &str) -> bool {
    classes == FACT_CLASSES && premises == FACT_PREMISES && fact_reached(&REDUCTION) && {
        let mut unreachable = REDUCTION.to_vec();
        // S_BRANCH jumps from PC 0 to the final S_ENDPGM.
        unreachable.insert(0, 0xbf82_0010);
        !fact_reached(&unreachable)
    }
}

fn fact_reached(words: &[u32]) -> bool {
    let code = rdna::decode_native_program(words).unwrap();
    let pc = code
        .iter()
        .find(|ins| {
            ins.const_lane_op()
                .is_some_and(|(write, _, lane)| !write && lane == 31)
        })
        .unwrap()
        .pc;
    let mut spec = common_spec_of(&DeviceFacts::default(), Stage::Fragment);
    spec.wave64 = true;
    let plan = rdna::analysis::analyze(&code, spec.user_sgprs, spec.user_base);
    let mut batch = WitnessBatch::default();
    let input = Input {
        row: rdna::seal::RowKey {
            family: "wiftrans",
            owner: "crates/rdna/src/translate/waveor.rs::chain_why",
            check: "site.74b991acfeb4.1",
            part: "0",
            prerequisite: "analyzed CNDMASK in all-lanes EXEC fact set",
        },
        scenario: SCENARIO,
        class: "reached-cndmask",
        occurrence: Occurrence {
            command: u64::from(pc),
            version: 0,
            generation: 0,
        },
        run: Run::Fixture,
        provenance: Provenance::Varied {
            domain: "wave.cnd.fact",
            representative: "same reached PC versus unreachable PC",
            preserved: FACT_PREMISES,
        },
        device_offer: 32,
        specialization: "fragment-wave64-exact32",
    };
    {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input);
        let _ = translate_with_wave_witness(
            &code,
            &plan,
            &spec,
            SgFrame::Exact32,
            32,
            false,
            pc,
            &mut evaluation,
        );
    }
    batch
        .events()
        .any(|(event, _, _)| event.branch() == "wave.cnd.fact.accept")
}

pub(super) fn proofs(entries: &[Entry<'static>]) -> Vec<DomainProof<'static>> {
    entries.iter().filter_map(|entry| {
        type Proof = fn(&[(&str, &str)], &str) -> bool;
        let (premises, classes, exclusion, executable): (_, _, _, Proof) = match entry.binding.predicate {
            "wave.cnd.extension" => (
                EXTENSION_PREMISES, EXTENSION_CLASSES,
                "For VOP2, SRC0 alone selects the extension. Inline zero 128 cannot select DPP16, DPP8, DPP8FI or SDWA.",
                prove_extension,
            ),
            "wave.cnd.fact" => (
                FACT_PREMISES, FACT_CLASSES,
                "The reached-block walk records both entries at that same CNDMASK PC. An unreached block cannot establish exec_all.",
                prove_fact,
            ),
            _ => return None,
        };
        Some(DomainProof {
            row: entry.row,
            direction: Direction::PassesForAll,
            predicate: entry.binding.predicate,
            branch: entry.binding.branch,
            source: entry.source,
            premises,
            classes,
            exclusion,
            test: "seal_audit::tests::wave_reduction_domains",
            executable,
            earlier_stop: None,
            stop_inputs: &[],
        })
    }).collect()
}

pub(super) fn owns(owner: &str) -> bool {
    owner.starts_with(SOURCE)
}
