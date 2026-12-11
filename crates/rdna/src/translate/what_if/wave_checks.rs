//! Replay evaluations for the wave, POPS and VGPR predicates.

use super::{Bounded, Masked, Projection, Site, Verdict, Visit};
use crate::translate::{Output, SgFrame, Spec, Stage, alu, pops, semantic, sgframe, wlane};
use crate::{Enc, Inst, vgprs};
use std::sync::OnceLock;

/// Created at a native decision boundary, separately from projected results.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct NativePredicate {
    pass: bool,
    assumption: Option<&'static str>,
    structure: Option<&'static str>,
    branch: Option<&'static str>,
}

impl NativePredicate {
    #[inline]
    pub(crate) fn evaluated(pass: bool) -> Self {
        Self {
            pass,
            assumption: None,
            structure: None,
            branch: None,
        }
    }

    #[inline]
    pub(crate) fn with_proof(pass: bool, assumption: &'static str) -> Self {
        Self {
            pass,
            assumption: Some(assumption),
            structure: None,
            branch: None,
        }
    }

    pub(crate) fn structure(pass: bool, assumption: &'static str, structure: &'static str) -> Self {
        Self {
            pass,
            assumption: Some(assumption),
            structure: Some(structure),
            branch: None,
        }
    }

    pub(crate) fn at_branch(branch: &'static str, pass: bool) -> Self {
        Self { branch: Some(branch), ..Self::evaluated(pass) }
    }

    pub fn branch(self) -> Option<&'static str> {
        self.branch
    }

    #[inline]
    pub fn passed(self) -> bool {
        self.pass
    }

    pub fn assumption(self) -> Option<&'static str> {
        self.assumption
    }

    pub fn program_structure(self) -> Option<&'static str> {
        self.structure
    }

    fn under(mut self, assumption: &'static str) -> Self {
        self.assumption = Some(assumption);
        self
    }
}

/// The largest opcode field is the 10-bit VOP3 OP field. Bit `n` denotes
/// opcode `n`. A bit in neither set denotes a different encoding, a prior
/// refusal or a form for which this particular sizing rule is inapplicable.
pub type OpcodeSet = [u64; 16];

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct OpcodeDomain {
    pub format: &'static str,
    pub path: &'static str,
    pub held: &'static str,
    pub encodings: u16,
    pub pass: OpcodeSet,
    pub fail: OpcodeSet,
}

pub(crate) const fn vgpr_site(
    id: &'static str,
    refusal: &'static str,
    source: &'static str,
) -> Site {
    Site {
        id,
        refusal,
        source,
        stand_in: "V",
    }
}

pub(crate) fn pops_proof(site: &Site) -> Option<&'static str> {
    Some(match site.id {
        "site.f8a4d4d749ce.2" => {
            "fragment_special_uses_start_a_guarded_poll_or_have_packer_write_and_poll"
        }
        "site.2e72e34d19f5.1" => "poll_has_an_overlap_guard_reading_the_wave_slot",
        "site.6be303bbd1c4.1" => {
            "reachable_special_use_is_the_matched_release_or_inside_the_removed_poll"
        }
        "site.52485a408e39.1" => "reachable_read_avoids_live_collision_inputs_and_poll_scratch",
        "site.e1196cd6ae2c.1" => "live_collision_or_ordered_path_has_a_proven_successor",
        "site.45d5046d41f6.1" => "branch_outside_removed_poll_has_decoded_direct_successors",
        "site.785eb2f9315a.3" => "forward_path_enters_ordered_body_before_interlock_begins",
        "site.785eb2f9315a.5" => "release_has_open_interlock_and_drained_memory_or_combined_end",
        "site.785eb2f9315a.6" => "ordered_body_has_no_cross_lane_operation",
        "site.785eb2f9315a.7" => "reachable_end_has_released_interlock",
        "site.785eb2f9315a.8" => "each_reachable_nonterminal_instruction_has_all_edges",
        "site.785eb2f9315a.9" => "incoming_edges_to_a_join_agree_on_interlock_phase",
        "site.785eb2f9315a.10" => "forward_path_reaches_an_end_after_release",
        _ => return None,
    })
}

pub(crate) fn wave_proof(site: &Site) -> Option<&'static str> {
    Some(match site.id {
        "site.18003d14704d.1" => "lane_read_value_has_a_known_writer_in_the_same_block",
        "site.c9759c66094b.1" => "other_join_operand_has_a_known_writer_in_the_same_block",
        "site.6fde1446353b.1" => "join_source_is_not_rewritten_after_the_permute",
        "site.36999bdcd440.1" => {
            "permuted_value_has_four_consecutive_shift_writers_in_the_same_block"
        }
        "site.be05482ad7e0.1" => "initial_shift_source_has_a_known_writer_in_the_same_block",
        "site.94c254342e61.1" => "exec_contains_all_lanes_at_each_definition_in_the_reduction",
        "site.74b991acfeb4.1" => "reachable_cndmask_has_a_mask_fact",
        "site.0d47f9a6739e.1" => "all_lanes_exec_was_saved_by_the_cndmask",
        "site.5fd18ca8ab23.1" => "cndmask_is_inside_saved_exec_and_saved_exec_is_inside_launch",
        _ => return None,
    })
}

pub(crate) fn passes_for_all(fields: &'static str) -> Verdict {
    one_class(fields, true)
}

fn one_class(fields: &'static str, pass: bool) -> Verdict {
    Verdict::Projected(Projection {
        fields,
        encodings: 1,
        applicable_bits: 1,
        pass_bits: u64::from(pass),
    })
}

/// OP positions and widths follow AMD RDNA2 ISA §§13.3–13.8. An
/// opcode with no name, one intercepted by an earlier guard, or one routed
/// to a different width rule has no bit set in either outcome. The proof
/// for projecting OP is the input read set of each shared sizing rule:
///
/// * VALU signature reads the encoding and decoded OP name (and for a
///   VOP3 compare, the OP's encoding family). Operand selectors, extension
///   and modifier bits reach later checks; wave size is no input.
/// * VINTRP holds a known mnemonic. The ISA defines OP 0, 1, 2; OP 3 is
///   rejected by the earlier unknown mnemonic check. VSRC, ATTR_CHAN,
///   ATTR and VDST are not read by this predicate.
/// * DS width and form read tokens in the OP name. A form has reached
///   classification after the GDS-only/SRC2/conditional-exchange checks
///   and the special fixed-width forms. Register fields can cause a
///   separate out-of-file refusal; they cannot change a width or form.
/// * The VMEM word-count rules read only OP tokens. Atomic, formatted,
///   sub-dword and dword routes have disjoint prerequisites. Registers,
///   LDS, GLC, OFFEN/IDXEN, TFE and SADDR enter after the sizing rules.
/// * MIMG modifier uses the OP suffix sequence before DIM/DMASK, NSA,
///   TFE and D16 are read as predicates. LWE/A16 and earlier OP tokens
///   can bypass the site, so the sweep holds their guards admitted.
///   Only the RDNA2 OP suffixes before any CD/G16 refusal reach it.
#[derive(Clone, Copy)]
struct OpcodeFormat {
    enc: Enc,
    name: &'static str,
    encodings: u16,
    words: fn(u32) -> [u32; 2],
}

impl OpcodeFormat {
    fn assumption(self) -> &'static str {
        match self.enc {
            Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p => {
                "decoded encoding and OP name; reached signature route; source kinds, extensions, modifier bits and wave size are outside its read set"
            }
            Enc::Vintrp => {
                "known RDNA2 OP (0,1,2); VSRC/ATTR/ATTR_CHAN/VDST do not select this rule"
            }
            Enc::Ds => {
                "reached DS OP-token route with prior spans admitted; register names, offsets and the GDS bit do not select a width or form"
            }
            Enc::Mimg => {
                "known sampler OP, LWE=A16=0, reached suffix before CD/G16; all DIM/DMASK/NSA/D16/TFE/register classes share the same suffix"
            }
            _ => {
                "known VMEM OP and reached width route; address, data, flags and register fields are checked after OP sizing"
            }
        }
    }

    /// Representatives of operand and modifier classes around the projected
    /// OP decision. The read-set proof above factors independent fields.
    /// Reserved OP values still go through the native decoder and sizing.
    fn samples(self, op: u16, mut visit: impl FnMut([u32; 5])) {
        let [lo, hi] = (self.words)(u32::from(op));
        visit([lo, hi, 0, 0, 0]);
        match self.enc {
            Enc::Vop1 | Enc::Vop2 | Enc::Vopc => {
                // Scalar register, special register, inline constant,
                // literal, DPP8/FI, SDWA SGPR/VGPR and DPP16, then VGPR.
                for (src, ext) in [
                    (1, 0),
                    (126, 0),
                    (193, 0),
                    (255, 0xaa55_aa55),
                    (233, 0x00fa_c688),
                    (234, 0x00fa_c688),
                    (249, 0x0006_0604),
                    (249, 0x8086_0604),
                    (250, 0xff01_1104),
                    (256, 0),
                    (511, 0),
                ] {
                    visit([lo & !0x1ff | src, ext, 0, 0, 0]);
                }
            }
            Enc::Vop3 | Enc::Vop3p => {
                for src in [1, 126, 193, 255, 256, 511] {
                    for shift in [0, 9, 18] {
                        let other_regs = 0x0402_0100 & !(0x1ff << shift);
                        visit([lo, other_regs | src << shift, 0xaa55_aa55, 0, 0]);
                        visit([
                            lo | 0xff01,
                            other_regs | src << shift | 0xf800_0000,
                            0xaa55_aa55,
                            0,
                            0,
                        ]);
                    }
                }
            }
            Enc::Vintrp => {
                for channel in 0..4 {
                    visit([lo | 1 | channel << 8 | 32 << 10 | 255 << 18, hi, 0, 0, 0]);
                }
            }
            Enc::Ds => {
                visit([lo | 0x0000_ff01, 0xfdfc_fbfa, 0, 0, 0]);
                visit([lo | 0x0002_ff01, 0xfdfc_fbfa, 0, 0, 0]);
            }
            Enc::Mubuf | Enc::Mtbuf => {
                for address in 0..4 {
                    let flags = (address << 12) | (1 << 14);
                    visit([lo | flags, hi | 0x8080_fdfc, 0, 0, 0]);
                    if self.enc == Enc::Mubuf {
                        visit([lo | flags | 1 << 16, hi | 0x0000_0604, 0, 0, 0]);
                    }
                }
            }
            Enc::Flat | Enc::Global | Enc::Scratch => {
                for saddr in [4, 125, 127] {
                    for flags in [0, 1 << 13, 1 << 16, (1 << 13) | (1 << 16)] {
                        visit([lo | flags, hi | 0xfd00_fcfa | saddr << 16, 0, 0, 0]);
                    }
                }
            }
            Enc::Mimg => {
                let base = lo & !0xf3e;
                for dim in 0..8 {
                    for mask in [0, 1, 3, 7, 15] {
                        visit([base | dim << 3 | mask << 8, hi | 0x0000_0804, 0, 0, 0]);
                    }
                }
                for nsa in 0..4 {
                    for (lwe, a16) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        visit([
                            lo | nsa << 1 | lwe << 17 | 1 << 16,
                            hi | a16 << 30 | 1 << 31 | 0x0000_0804,
                            0x0c0b_0a09,
                            0x100f_0e0d,
                            0x1413_1211,
                        ]);
                    }
                }
            }
            _ => unreachable!("only VGPR opcode formats are projected"),
        }
    }
}

const FORMATS: &[OpcodeFormat] = &[
    OpcodeFormat {
        enc: Enc::Vop1,
        name: "VOP1.OP",
        encodings: 256,
        words: |op| [0x7e00_0080 | op << 9, 0],
    },
    OpcodeFormat {
        enc: Enc::Vop2,
        name: "VOP2.OP",
        encodings: 64,
        words: |op| [op << 25 | 0x80, 0],
    },
    OpcodeFormat {
        enc: Enc::Vopc,
        name: "VOPC.OP",
        encodings: 256,
        words: |op| [0x7c00_0080 | op << 17, 0],
    },
    OpcodeFormat {
        enc: Enc::Vop3,
        name: "VOP3.OP",
        encodings: 1024,
        words: |op| [0xd400_0000 | op << 16, 0],
    },
    OpcodeFormat {
        enc: Enc::Vop3p,
        name: "VOP3P.OP",
        encodings: 128,
        words: |op| [0xcc00_0000 | op << 16, 0],
    },
    OpcodeFormat {
        enc: Enc::Vintrp,
        name: "VINTRP.OP",
        encodings: 4,
        words: |op| [0xc800_0000 | op << 16, 0],
    },
    OpcodeFormat {
        enc: Enc::Ds,
        name: "DS.OP",
        encodings: 256,
        words: |op| [0xd800_0000 | op << 18, 0],
    },
    OpcodeFormat {
        enc: Enc::Mubuf,
        name: "MUBUF.OP",
        encodings: 256,
        words: |op| [0xe000_0000 | op << 18, 0],
    },
    OpcodeFormat {
        enc: Enc::Mtbuf,
        name: "MTBUF.OP",
        encodings: 16,
        words: |op| [0xe800_0000 | (op & 7) << 16, (op >> 3) << 21],
    },
    OpcodeFormat {
        enc: Enc::Mimg,
        name: "MIMG.OP",
        encodings: 256,
        words: |op| [0xf000_0108 | (op & 127) << 18 | op >> 7, 0],
    },
    OpcodeFormat {
        enc: Enc::Flat,
        name: "FLAT.OP",
        encodings: 128,
        words: |op| [0xdc00_0000 | op << 18, 0],
    },
    OpcodeFormat {
        enc: Enc::Global,
        name: "GLOBAL.OP",
        encodings: 128,
        words: |op| [0xdc00_8000 | op << 18, 0],
    },
    OpcodeFormat {
        enc: Enc::Scratch,
        name: "SCRATCH.OP",
        encodings: 128,
        words: |op| [0xdc00_4000 | op << 18, 0],
    },
];

type Domains = Vec<(Enc, Vec<(&'static Site, OpcodeDomain)>)>;

fn domains() -> &'static Domains {
    static DOMAINS: OnceLock<Domains> = OnceLock::new();
    DOMAINS.get_or_init(|| {
        FORMATS
            .iter()
            .map(|&format| {
                let mut rows: Vec<(&Site, OpcodeDomain)> = Vec::new();
                for op in 0..format.encodings {
                    format.samples(op, |words| {
                        let Ok(i) = crate::decode(&words, 0) else {
                            return;
                        };
                        if i.enc != format.enc || i.op != op {
                            return;
                        }
                        vgprs::observe_opcode(&i, |site, path, result| {
                            let at = rows
                                .iter()
                                .position(|(s, domain)| *s == site && domain.path == path)
                                .unwrap_or_else(|| {
                                    rows.push((
                                        site,
                                        OpcodeDomain {
                                            format: format.name,
                                            path,
                                            encodings: format.encodings,
                                            held: format.assumption(),
                                            pass: [0; 16],
                                            fail: [0; 16],
                                        },
                                    ));
                                    rows.len() - 1
                                });
                            let domain = &mut rows[at].1;
                            let bits = if result.passed() {
                                &mut domain.pass
                            } else {
                                &mut domain.fail
                            };
                            bits[usize::from(op / 64)] |= 1 << (op % 64);
                        });
                    });
                }
                (format.enc, rows)
            })
            .collect()
    })
}

pub(crate) fn vgpr_opcodes(code: &[Inst], mut visit: impl FnMut(Visit)) {
    let encodings = code.iter().fold(0u32, |bits, i| bits | (1 << i.enc as u32));
    for (enc, rows) in domains() {
        if encodings & (1 << *enc as u32) == 0 {
            continue;
        }
        for (site, domain) in rows {
            visit(Visit {
                site,
                operand: None,
                verdict: Verdict::Opcodes(domain),
            });
        }
    }
}

const SEMANTIC_SOURCE: &str =
    "Game AGC shader semantic arrays, recorded as P004; Vulkan Interfaces, Interface Matching";
const INPUT_HALVES: &Site = &vgpr_site(
    "site.b1c693ad404f.1",
    semantic::INPUT_CONTROL,
    SEMANTIC_SOURCE,
);
const INPUT_LOCATION: &Site = &vgpr_site(
    "site.2c71667dc1a5.1",
    semantic::OVER_LOCATIONS,
    SEMANTIC_SOURCE,
);
const INPUT_MATCH: &Site = &Site {
    id: "site.1346dacb0345.1",
    refusal: semantic::ABSENT,
    source: SEMANTIC_SOURCE,
    stand_in: "P",
};

const MESSAGE: &Site = &vgpr_site(
    "site.8d4738075c6a.1",
    "unsupported_s_sendmsg",
    "AMD RDNA2 ISA §12.5.1 Send Message, complete SOPP SIMM16 field and the game's NGG/pixel stages",
);

pub(in crate::translate) const ORDERED_MESSAGE: &Site = &vgpr_site(
    "site.3adae1972142.1",
    pops::COLLISION_STATE,
    "AMD RDNA2 ISA §12.5.1 MSG_ORDERED_PS_DONE; native POPS prepare release uniqueness",
);
pub(in crate::translate) const PACKER_MODE: &Site = &vgpr_site(
    "site.b4443994dcb0.1",
    pops::COLLISION_STATE,
    "AMD RDNA2 ISA §5.8, §§12.2 and 13.1.2 SOPK HWREG; native POPS prepare retained body",
);
const UNSUPPORTED_ALU: &Site = &vgpr_site(
    "site.bed5f3f65497.1",
    "rdna_alu_unsupported",
    "AMD RDNA2 ISA §§13.1 and 13.3 scalar and vector ALU encodings; alu::unsupported",
);
const WITHIN_32: &Site = &vgpr_site(
    "site.788213c52898.1",
    wlane::WITHIN_32_WARNING,
    "AMD RDNA2 ISA §12.12 V_READLANE_B32; Vulkan Shader Execution, Subgroup Size",
);
const OUTSIDE_EXCHANGE: &Site = &vgpr_site(
    "site.fd890757d1bf.1",
    wlane::UNEXCHANGED,
    "AMD RDNA2 ISA §12.12 V_READLANE_B32; Vulkan Shader Execution, Subgroup Size",
);
const FRAME_SITE: &Site = &vgpr_site(
    "site.d63de71c4f83.1",
    "rdna_cross_lane_frame_refused",
    "Vulkan Shader Execution, Subgroup Size; SPIR-V OpGroupNonUniformBallot",
);
const LANE_MODE: &Site = &vgpr_site(
    "site.13ea251592b8.1",
    sgframe::refusal::LANE_MODE_NEEDS_32,
    "Vulkan Shader Execution, Subgroup Size; native translate::sgframe lane-mode contract",
);

const POPS_PREREQUISITE: &str =
    "native POPS prepare succeeded and this instruction reaches ALU emission";

pub(in crate::translate) fn pops_alu(
    code: &[Inst],
    stage: Stage,
    prepared: Option<Option<pops::Region>>,
    mut visit: impl FnMut(Visit),
) {
    for (index, i) in code.iter().enumerate() {
        let ordered = i.enc == Enc::Sopp
            && i.op == 16
            && alu::message_route(stage, false, i.simm16()) == alu::MessageRoute::Ordered;
        let site = if ordered {
            ORDERED_MESSAGE
        } else if i.enc == Enc::Sopk {
            PACKER_MODE
        } else {
            continue;
        };
        let operand = Some(u64::from(i.pc));
        let Some(region) = prepared else {
            visit(Visit {
                site,
                operand,
                verdict: Verdict::Residual("pops_alu_prepare_refused"),
            });
            continue;
        };
        if region.is_some_and(|r| r.removes(index)) {
            visit(Visit {
                site,
                operand,
                verdict: Verdict::NotApplicable("removed_pops_poll"),
            });
            continue;
        }
        let (pass, proof) = if ordered {
            // prepare treats the exact ordered SENDMSG as a special use,
            // identifies its unique release, and checks that it follows
            // the removed poll. A combined END uses a separate emitter.
            (
                alu::ordered_message_allowed(true, || region.is_some_and(|r| r.is_release(i.pc))),
                "strict admitted SOPP ordered SENDMSG is the sole release; combined END has a separate emitter",
            )
        } else {
            // With no region prepare found no packer access. With a
            // region all packer accesses are inside the removed poll;
            // the single release is SOPP and cannot be a packer SOPK.
            (
                alu::hwreg_allowed(true, i),
                "strict admitted SOPK: no POPS special use or retained outside the removed poll; release is SOPP",
            )
        };
        visit(Visit {
            site,
            operand,
            verdict: Verdict::Native(NativePredicate::structure(pass, POPS_PREREQUISITE, proof)),
        });
        if pass {
            visit(Visit {
                site,
                operand,
                verdict: passes_for_all(proof),
            });
        }
    }
}

fn alu_encoding(enc: Enc) -> bool {
    matches!(
        enc,
        Enc::Sop1
            | Enc::Sop2
            | Enc::Sopk
            | Enc::Sopc
            | Enc::Sopp
            | Enc::Vop1
            | Enc::Vop2
            | Enc::Vopc
            | Enc::Vop3
            | Enc::Vop3p
    )
}

fn warning_pc(message: &str) -> Option<u32> {
    let (first, _) = message.split_once(": ")?;
    u32::from_str_radix(first.strip_prefix("0x")?, 16).ok()
}

/// Use the completed native translation already made by the replay survey.
/// A caught warning witnesses the exact emitter. A pure predicate that
/// can be reached by several lowerings reports its answer under the named
/// route assumption when the warning does not prove which path was taken.
/// A failed/missing translation does not establish absence of warnings.
pub fn lowering_warnings(
    code: &[Inst],
    spec: &Spec,
    frame: SgFrame,
    lanes: u32,
    output: Option<&Output>,
    mut visit: impl FnMut(Visit),
) {
    let Some(output) = output else {
        return lowering_unavailable(code, "native_translation_incomplete", visit);
    };
    let mut emit = |site, pc: Option<u32>, verdict| {
        visit(Visit {
            site,
            operand: pc.map(u64::from),
            verdict,
        })
    };
    let detected = |site: &Site, pass| Verdict::Native(NativePredicate::at_branch(site.id, pass));
    let assumed = |pass, proof| Verdict::Native(NativePredicate::with_proof(pass, proof));
    let frame_ok = frame.refusal().is_none();
    let lane_route = if matches!(frame, SgFrame::Wide(_)) && !output.sg_waves {
        None // wave_read_lane uses the guest window before the fallback
    } else {
        Some(wlane::lane_read(
            spec.wave64,
            output.sg_waves,
            spec.stage == Stage::Compute,
            lanes,
        ))
    };
    let mut framed_reads = crate::HashSet::default();
    let mut framed_forms = crate::HashSet::default();
    for warning in &output.warnings {
        if let Some(name) = frame.refusal() {
            if let Some(local) = warning
                .strip_prefix(name)
                .and_then(|s| s.strip_prefix(": "))
            {
                if let Some(form) = local.strip_suffix(sgframe::FRAME_WARNING) {
                    let pc = warning_pc(local);
                    emit(FRAME_SITE, pc, detected(FRAME_SITE, false));
                    framed_forms.insert(pc);
                    if form.ends_with(": a lane read") {
                        framed_reads.insert(pc);
                    }
                    continue;
                }
            }
        }
        if warning.ends_with(wlane::WITHIN_32_WARNING) {
            let pc = warning_pc(warning);
            emit(WITHIN_32, pc, detected(WITHIN_32, false));
            continue;
        }
        for name in [wlane::UNEXCHANGED, wlane::OVER_64] {
            if let Some(local) = warning
                .strip_prefix(name)
                .and_then(|s| s.strip_prefix(": "))
            {
                if local
                    .split_once(": ")
                    .is_some_and(|(_, detail)| detail.starts_with(wlane::UNEXCHANGED_WARNING))
                {
                    let pc = warning_pc(local);
                    emit(OUTSIDE_EXCHANGE, pc, detected(OUTSIDE_EXCHANGE, false));
                }
            }
        }
        if warning.contains(": unsupported ") {
            if let Some(pc) = warning_pc(warning) {
                if let Ok(index) = code.binary_search_by_key(&pc, |i| i.pc) {
                    let i = &code[index];
                    if alu_encoding(i.enc) && *warning == alu::unsupported_message(i) {
                        emit(UNSUPPORTED_ALU, Some(pc), detected(UNSUPPORTED_ALU, false));
                        emit(
                            UNSUPPORTED_ALU,
                            Some(pc),
                            one_class(
                                "all callers of alu::unsupported: a decoded scalar/vector ALU with a name or unknown opcode; body always emits a warning",
                                false,
                            ),
                        );
                    }
                }
            }
        }
    }
    for i in code {
        let pc = Some(i.pc);
        let name = i.base_name();
        if (crate::cross_lane(i)
            || matches!(
                name,
                Some("v_writelane_b32" | "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32")
            ))
            && !framed_forms.contains(&pc)
        {
            let verdict = if frame_ok {
                assumed(true, "instruction reaches guest subgroup frame_site")
            } else {
                Verdict::NotApplicable(
                    "completed lowering emitted no refused frame warning at this PC",
                )
            };
            emit(FRAME_SITE, pc, verdict);
        }
        if name == Some("v_readlane_b32") {
            // Wide frames, the workgroup exchange, spill, atomic and
            // reduction routes can all bypass unexchanged_read. A
            // suppressed warning on a refused frame is already reported
            // by frame_site. S1's constant/register form changes the lane
            // selected, and does not change either warning predicate.
            let site = match lane_route {
                Some(wlane::LaneRead::Within32) => WITHIN_32,
                Some(wlane::LaneRead::Refused(_)) => OUTSIDE_EXCHANGE,
                _ => continue,
            };
            if framed_reads.contains(&pc) {
                let verdict = if spec.stage == Stage::Compute {
                    assumed(true, "framed lane read outside the workgroup exchange")
                } else {
                    detected(site, true)
                };
                emit(site, pc, verdict);
            }
        }
    }
    // An admitted Appends has one leader per recognized aggregation;
    // an empty leader set returns Err or Appends::default in translate_with.
    let mode_ok = frame == SgFrame::Exact32
        || sgframe::lane_mode(output.sg_waves, output.sg_appends != 0, spec).is_none();
    emit(LANE_MODE, None, detected(LANE_MODE, mode_ok));
}

pub fn lowering_unavailable(code: &[Inst], reason: &'static str, visit: impl FnMut(Visit)) {
    lowering_unreached(code, Verdict::Residual(reason), visit);
}

pub fn lowering_skipped(code: &[Inst], reason: &'static str, visit: impl FnMut(Visit)) {
    lowering_unreached(code, Verdict::NotApplicable(reason), visit);
}

fn lowering_unreached(code: &[Inst], verdict: Verdict, mut visit: impl FnMut(Visit)) {
    let has = |test: fn(&Inst) -> bool| code.iter().any(test);
    for (site, possible) in [
        (UNSUPPORTED_ALU, has(|i| alu_encoding(i.enc))),
        (WITHIN_32, has(|i| i.base_name() == Some("v_readlane_b32"))),
        (
            OUTSIDE_EXCHANGE,
            has(|i| i.base_name() == Some("v_readlane_b32")),
        ),
        (FRAME_SITE, !code.is_empty()),
        (LANE_MODE, !code.is_empty()),
    ] {
        if possible {
            visit(Visit {
                site,
                operand: None,
                verdict,
            });
        }
    }
}

pub(crate) fn send_messages(code: &[Inst], stage: Stage, mut visit: impl FnMut(Visit)) {
    for i in code
        .iter()
        .filter(|i| i.enc == Enc::Sopp && matches!(i.op, 16 | 17))
    {
        let halt = i.op == 17;
        visit(Visit {
            site: MESSAGE,
            operand: Some(u64::from(i.pc)),
            verdict: Verdict::Native(alu::message_check(stage, halt, i.simm16())),
        });
        let domain = match (stage, halt) {
            (Stage::Vertex, false) => Some(9),
            (Stage::Fragment, false) => Some(7),
            _ => None,
        };
        let fields = "SOPP.SIMM16 bits 15:0 with instruction and stage held";
        let verdict = if let Some(expected) = domain {
            Verdict::Masked(Masked {
                fields,
                variable: 0xffff,
                mask: 0xffff,
                expected,
            })
        } else {
            Verdict::Projected(Projection {
                fields: "one exact class, all SOPP.SIMM16 0..65535 with SENDMSGHALT or compute stage",
                encodings: 1,
                applicable_bits: 1,
                pass_bits: 0,
            })
        };
        visit(Visit {
            site: MESSAGE,
            operand: Some(u64::from(i.pc)),
            verdict,
        });
    }
}

pub fn semantic_inputs(
    outputs: Option<&[u32]>,
    inputs: Option<&[u32]>,
    mut visit: impl FnMut(Visit),
) {
    let mut halves = Projection {
        fields: "AGC pixel semantic word bits 21:20 (FP16 halves)",
        encodings: 4,
        applicable_bits: 0,
        pass_bits: 0,
    };
    for value in 0..4 {
        halves.observe(
            value,
            Some(semantic::input_control(u32::from(value) << 20).passed()),
        );
    }
    let location = Bounded {
        fields: "AGC semantic word bits 7:0 (semantic); native Location(s)=s",
        max: u8::MAX.into(),
        pass_through: u32::from(
            (0..=u8::MAX)
                .rev()
                .find(|&s| semantic::semantic_location(s).is_some())
                .unwrap(),
        ),
    };
    visit(Visit {
        site: INPUT_HALVES,
        operand: None,
        verdict: Verdict::Projected(halves),
    });
    visit(Visit {
        site: INPUT_LOCATION,
        operand: None,
        verdict: Verdict::Bounded(location),
    });
    let Some(inputs) = inputs else {
        visit(Visit {
            site: INPUT_MATCH,
            operand: None,
            verdict: Verdict::Residual("pixel_semantic_array_bytes_unavailable"),
        });
        return;
    };
    let have = outputs.map(semantic::output_semantics);
    let mut preceding_inputs_admitted = true;
    for (slot, &word) in inputs.iter().enumerate() {
        let mut check = |site, result| {
            visit(Visit {
                site,
                operand: Some((slot as u64) << 32 | u64::from(word)),
                verdict: Verdict::Native(result),
            })
        };
        let halves = semantic::input_control(word);
        let location = semantic::location_check(word as u8);
        check(
            INPUT_HALVES,
            if preceding_inputs_admitted {
                halves
            } else {
                halves.under("preceding_pixel_inputs_admitted")
            },
        );
        preceding_inputs_admitted &= halves.passed();
        check(
            INPUT_LOCATION,
            if preceding_inputs_admitted {
                location
            } else {
                location.under("preceding_pixel_inputs_and_current_control_admitted")
            },
        );
        preceding_inputs_admitted &= location.passed();
        if let Some(have) = &have {
            check(INPUT_MATCH, semantic::input_has_output(have, word));
        }
    }
    if have.is_none() && !inputs.is_empty() {
        visit(Visit {
            site: INPUT_MATCH,
            operand: None,
            verdict: Verdict::Residual("vertex_semantic_array_bytes_unavailable"),
        });
    }
}

#[cfg(test)]
pub(crate) mod witnesses {
    use super::*;
    use std::collections::BTreeMap;

    #[derive(Default)]
    struct Witness {
        pass: bool,
        fail: bool,
        one_class: Option<bool>,
    }

    #[derive(Default)]
    pub(crate) struct Audit(BTreeMap<&'static str, Witness>);

    impl Audit {
        pub(crate) fn visit(&mut self, row: Visit) {
            match row.verdict {
                Verdict::Native(result) => self.predicate(row.site, result),
                Verdict::Projected(domain)
                    if domain.encodings == 1 && domain.applicable_bits == 1 =>
                {
                    assert!(!domain.fields.is_empty());
                    self.0.entry(row.site.id).or_default().one_class = Some(domain.pass_bits == 1);
                }
                _ => {}
            }
        }

        pub(crate) fn predicate(&mut self, site: &Site, result: NativePredicate) {
            let witnessed = self.0.entry(site.id).or_default();
            witnessed.pass |= result.passed();
            witnessed.fail |= !result.passed();
        }

        pub(crate) fn require_both(&self, sites: &[&Site]) {
            let missing: Vec<_> = sites
                .iter()
                .filter_map(|site| {
                    let (pass, fail) = self
                        .0
                        .get(site.id)
                        .map_or((false, false), |w| (w.pass, w.fail));
                    (!(pass && fail)).then_some((site.id, pass, fail))
                })
                .collect();
            assert!(
                missing.is_empty(),
                "Missing native witnesses (check_id, pass, fail): {missing:?}"
            );
        }

        pub(crate) fn require_one_sided(&self, sites: &[&Site], pass: bool) {
            for site in sites {
                let witness = self
                    .0
                    .get(site.id)
                    .unwrap_or_else(|| panic!("No native witness for {}", site.id));
                assert_eq!(
                    (witness.pass, witness.fail, witness.one_class),
                    (pass, !pass, Some(pass)),
                    "{}",
                    site.id
                );
            }
        }
    }

    #[test]
    fn vgpr_opcode_domains_cover_the_native_sizing_routes() {
        let one_sided_ids = [
            "site.ab02181e8cd7.1",
            "site.ab02181e8cd7.2",
            "site.79b8bda6975c.1",
            "site.0ac46615da12.1",
            "site.81385fb5b887.1",
            "site.90abde098a42.1",
            "site.5e0dc25434ee.1",
            "site.5e0dc25434ee.2",
            "site.90abde098a42.2",
            "site.c897b02be7d6.1",
        ];
        let mut seen = std::collections::BTreeSet::new();
        for (format, (enc, rows)) in FORMATS.iter().zip(domains()) {
            assert_eq!(format.enc, *enc);
            for (site, domain) in rows {
                assert!(!domain.held.is_empty());
                for (&pass, &fail) in domain.pass.iter().zip(&domain.fail) {
                    assert_eq!(pass & fail, 0, "{} {}", site.id, domain.format);
                }
                if one_sided_ids.contains(&site.id) {
                    seen.insert(site.id);
                    assert!(domain.pass.iter().any(|&word| word != 0));
                    assert_eq!(domain.fail, [0; 16], "{} {}", site.id, domain.format);
                }
            }
            for op in 0..format.encodings {
                format.samples(op, |words| {
                    let i = crate::decode(&words, 0).unwrap();
                    // VOP2 encodings 62 and 63 select VOPC and VOP1.
                    if i.enc != *enc {
                        assert_eq!(*enc, Enc::Vop2);
                        assert!(op >= 62);
                        return;
                    }
                    assert_eq!(i.op, op);
                    let code = [i];
                    let native = vgprs::vgpr_extent_bounded(&code).err().map(|r| r.name);
                    let mut first = None;
                    vgprs::what_if_bounded(&code, |row| {
                        if first.is_none() && row.verdict.exact_result() == Some(false) {
                            first = Some(row.site.refusal);
                        }
                    });
                    assert_eq!(native, first, "{words:x?}");
                    vgprs::observe_opcode(&i, |site, path, result| {
                        let (_, domain) = rows
                            .iter()
                            .find(|(s, d)| *s == site && d.path == path)
                            .unwrap();
                        let word = usize::from(op / 64);
                        let bit = 1 << (op % 64);
                        assert_ne!(
                            if result.passed() {
                                domain.pass[word]
                            } else {
                                domain.fail[word]
                            } & bit,
                            0
                        );
                    });
                });
            }
        }
        assert_eq!(seen, one_sided_ids.into_iter().collect());

        // VINTRP Table 93 defines 0-2. Reserved OP=3 is refused
        // before this rule. Keep the actual decoder's first refusal.
        let reserved = crate::decode(&[0xc803_0000], 0).unwrap();
        assert_eq!(
            vgprs::vgpr_extent_bounded(&[reserved]).unwrap_err().name,
            "vgpr_unknown_opcode"
        );
        vgprs::observe_opcode(&reserved, |site, _, _| {
            panic!("reserved VINTRP entered {}", site.id)
        });
        let control = crate::decode(&[0xc800_0000 | 2 << 18 | 1], 0).unwrap();
        let before = vgprs::vgpr_extent_bounded(&[control]).unwrap();
        vgprs::what_if_opcodes(&[control], |_| {});
        assert_eq!(vgprs::vgpr_extent_bounded(&[control]).unwrap(), before);
    }

    #[test]
    fn replay_warning_rows_match_native_lowering() {
        use crate::translate::{
            tests::{cs_spec, ps_spec},
            translate_for_stage,
        };

        // V_READLANE_B32: AMD RDNA2 ISA §12.12. S1 is a scalar
        // register or inline selector, masking to the guest wave size.
        const END: u32 = 0xbf81_0000;
        const MOV: u32 = 0x7e02_0280;
        let summarize = |words: &[u32], spec: &Spec, frame, lanes| {
            let code = crate::decode_native_program(words).unwrap();
            let plan = crate::analysis::analyze(&code, spec.user_sgprs, spec.user_base);
            let before = translate_for_stage(&code, &plan, spec, frame, lanes, false).unwrap();
            let mut rows = Vec::new();
            lowering_warnings(&code, spec, frame, lanes, Some(&before), |r| rows.push(r));
            (before, rows)
        };
        let exact = |rows: &[Visit], site| {
            rows.iter()
                .find(|r| r.site == site)
                .and_then(|r| r.verdict.exact_result())
        };
        let mut audit = Audit::default();
        for stage in [Stage::Vertex, Stage::Fragment, Stage::Compute] {
            for wave64 in [false, true] {
                for s1 in [4, 128, 159, 160, 191, 192, 193] {
                    let mut spec = if stage == Stage::Compute {
                        cs_spec([64, 1, 1])
                    } else {
                        ps_spec(&[])
                    };
                    spec.stage = stage;
                    spec.wave64 = wave64;
                    let words = [0xd760_0004, 273 | s1 << 9, END];
                    for (lanes, frame) in [
                        (0, SgFrame::Exact32),
                        (32, SgFrame::Exact32),
                        (64, SgFrame::Wide(64)),
                        (128, SgFrame::Wide(128)),
                        (16, SgFrame::for_size(16)),
                        (48, SgFrame::for_size(48)),
                        (256, SgFrame::for_size(256)),
                    ] {
                        let (out, rows) = summarize(&words, &spec, frame, lanes);
                        let warning = |s: &str| out.warnings.iter().any(|w| w.contains(s));
                        assert_eq!(exact(&rows, FRAME_SITE), Some(frame.refusal().is_none()));
                        assert_eq!(
                            exact(&rows, WITHIN_32) == Some(false),
                            warning(wlane::WITHIN_32_WARNING),
                        );
                        assert_eq!(
                            exact(&rows, OUTSIDE_EXCHANGE) == Some(false),
                            warning(wlane::UNEXCHANGED_WARNING),
                        );
                        assert_eq!(exact(&rows, LANE_MODE), Some(true));
                        for row in rows {
                            audit.visit(row);
                        }
                    }
                }
            }
        }
        let mut spec = ps_spec(&[]);
        spec.wave64 = true;
        // The public translator can be given a refused frame independently
        // of the optional size argument. The frame warning suppresses
        // the fallback warning in both of its routes.
        let (_, rows) = summarize(
            &[0xd760_0004, 273 | 4 << 9, END],
            &spec,
            SgFrame::for_size(16),
            0,
        );
        assert_eq!(exact(&rows, WITHIN_32), Some(true));
        for row in rows {
            audit.visit(row);
        }
        // Force the unexchanged >64 route without a wide window, as
        // translate_for_stage permits when the caller supplies the frame.
        let (out, rows) = summarize(
            &[0xd760_0004, 273 | 4 << 9, END],
            &spec,
            SgFrame::Exact32,
            128,
        );
        assert!(out.warnings.iter().any(|w| w.starts_with(wlane::OVER_64)));
        assert_eq!(exact(&rows, OUTSIDE_EXCHANGE), Some(false));
        for row in rows {
            audit.visit(row);
        }

        // Proof classes for the stage predicate: Exact32 always admits;
        // otherwise the source mode priority selects waves, appends, per
        // lane, votes, lockstep-off or no mode. The last three are native
        // Spec supplied flags. sg_waves and sg_appends are taken from the
        // completed native output, and their recognition has its own tests.
        for flags in 0..8 {
            spec.per_lane = flags & 1 != 0;
            spec.lane_votes = flags & 2 != 0;
            spec.lockstep_off = flags & 4 != 0;
            for frame in [
                SgFrame::Exact32,
                SgFrame::Wide(64),
                SgFrame::Wide(128),
                SgFrame::for_size(16),
            ] {
                let (out, rows) = summarize(&[MOV, END], &spec, frame, frame.lanes());
                assert_eq!(
                    exact(&rows, LANE_MODE),
                    Some(flags == 0 || frame == SgFrame::Exact32)
                );
                assert_eq!(
                    exact(&rows, LANE_MODE),
                    Some(
                        !out.warnings
                            .iter()
                            .any(|w| w.starts_with(sgframe::refusal::LANE_MODE_NEEDS_32))
                    )
                );
                assert_eq!(exact(&rows, FRAME_SITE), None);
                for row in rows {
                    audit.visit(row);
                }
            }
        }
        for (waves, appends, mode) in [
            (true, true, "subgroup waves"),
            (false, true, "subgroup appends"),
        ] {
            assert_eq!(sgframe::lane_mode(waves, appends, &spec), Some(mode));
        }
        audit.require_both(&[FRAME_SITE, LANE_MODE, WITHIN_32, OUTSIDE_EXCHANGE]);

        // Distinct scalar and vector fallback call sites, both of which
        // are unconditional warnings once the emitter calls unsupported.
        let mut fallback = Audit::default();
        let spec = ps_spec(&[]);
        for word in [
            0xbf8d_0001,
            0x7c00_0000 | 0xa8 << 17 | 256,
            0x7e00_0000 | 0xff << 9 | 128,
        ] {
            let (out, rows) = summarize(&[word, END], &spec, SgFrame::Exact32, 32);
            assert_eq!(
                exact(&rows, UNSUPPORTED_ALU),
                Some(false),
                "{word:#x}: {:?}",
                out.warnings
            );
            for row in rows {
                fallback.visit(row);
            }
        }
        fallback.require_one_sided(&[UNSUPPORTED_ALU], false);
        let words = [MOV, END];
        let (before, rows) = summarize(&words, &spec, SgFrame::Exact32, 32);
        let (after, _) = summarize(&words, &spec, SgFrame::Exact32, 32);
        assert_eq!(before.spirv, after.spirv);
        assert!(rows.iter().all(|r| r.site != UNSUPPORTED_ALU));
        let mut unavailable = Vec::new();
        lowering_unavailable(
            &crate::decode_native_program(&words).unwrap(),
            "test_unavailable",
            |r| unavailable.push(r),
        );
        assert!(
            unavailable
                .iter()
                .all(|r| matches!(r.verdict, Verdict::Residual("test_unavailable")))
        );
    }

    #[test]
    fn semantic_encoding_and_interface_witnesses() {
        let mut audit = Audit::default();
        for encoded in 0..=u8::MAX {
            for halves in 0..4 {
                let word = u32::from(encoded) | halves << 20;
                assert_eq!(
                    semantic::ps_inputs(&[word]).err(),
                    if halves != 0 {
                        Some(semantic::INPUT_CONTROL)
                    } else if encoded >= 28 {
                        Some(semantic::OVER_LOCATIONS)
                    } else {
                        None
                    },
                    "{word:#x}",
                );
                for outputs in [vec![], vec![u32::from(encoded)]] {
                    let matched = !outputs.is_empty() || (15..=21).contains(&encoded);
                    assert_eq!(semantic::check(&outputs, &[word]).is_ok(), matched);
                    semantic_inputs(Some(&outputs), Some(&[word]), |row| audit.visit(row));
                }
            }
        }
        audit.require_both(&[INPUT_HALVES, INPUT_LOCATION, INPUT_MATCH]);
        let control = [5 | 1 << 22 | 2 << 28];
        let before = semantic::ps_inputs(&control).unwrap();
        semantic_inputs(Some(&[5]), Some(&control), |_| {});
        assert_eq!(semantic::ps_inputs(&control).unwrap(), before);
    }

    #[test]
    fn message_encodings_match_native_selection() {
        use crate::translate::{tests::ps_spec, translate};
        let mut audit = Audit::default();
        for stage in [Stage::Vertex, Stage::Fragment, Stage::Compute] {
            for halt in [false, true] {
                for imm in 0..=u16::MAX {
                    let pass = !halt
                        && (stage == Stage::Vertex && imm == 9
                            || stage == Stage::Fragment && imm == 7);
                    assert_eq!(
                        alu::message_check(stage, halt, imm).passed(),
                        pass,
                        "{stage:?}/{halt}/{imm:#x}"
                    );
                }
            }
        }
        let mut spec = ps_spec(&[]);
        spec.stage = Stage::Vertex;
        let compile = |word| {
            let code = crate::decode_program(&[word, 0xbf81_0000]).unwrap();
            let plan = crate::analysis::analyze(&code, 0, 0);
            (translate(&code, &plan, &spec).unwrap(), code)
        };
        let (nop, _) = compile(0xbf80_0000);
        let (accepted, code) = compile(0xbf90_0009);
        assert_eq!(accepted.spirv, nop.spirv);
        assert!(accepted.warnings.is_empty());
        send_messages(&code, spec.stage, |row| audit.visit(row));
        let (refused, code) = compile(0xbf90_0109);
        assert!(refused.warnings.iter().any(|w| w.contains("unsupported s_sendmsg message_gs_alloc_req_with_operand_bits")));
        send_messages(&code, spec.stage, |row| audit.visit(row));
        audit.require_both(&[MESSAGE]);
    }
}
