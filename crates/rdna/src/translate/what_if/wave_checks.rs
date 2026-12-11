//! Replay evaluations for the wave, POPS and VGPR predicates.

use super::{Bounded, Masked, Projection, Site, Verdict, Visit};
use crate::translate::{Stage, alu, semantic};
use crate::{Enc, Inst, vgprs};
use std::sync::OnceLock;

/// Created at a native decision boundary, separately from projected results.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct NativePredicate {
    pass: bool,
    assumption: Option<&'static str>,
    structure: Option<&'static str>,
}

impl NativePredicate {
    #[inline]
    pub(crate) fn evaluated(pass: bool) -> Self {
        Self {
            pass,
            assumption: None,
            structure: None,
        }
    }

    #[inline]
    pub(crate) fn with_proof(pass: bool, assumption: &'static str) -> Self {
        Self {
            pass,
            assumption: Some(assumption),
            structure: None,
        }
    }

    pub(crate) fn structure(pass: bool, assumption: &'static str, structure: &'static str) -> Self {
        Self {
            pass,
            assumption: Some(assumption),
            structure: Some(structure),
        }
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

/// The OP positions and widths follow the AMD RDNA2 ISA sections 13.3–13.8.
/// MIMG and MTBUF split OP across two ranges. All other inputs in these CPU
/// proof fixtures stay fixed: registers at the start of their files, no
/// extensions, and an enabled channel for MIMG so DMASK does not gate sizing.
#[derive(Clone, Copy)]
struct OpcodeFormat {
    enc: Enc,
    name: &'static str,
    encodings: u16,
    words: fn(u32) -> [u32; 2],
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
    DOMAINS.get_or_init(|| FORMATS.iter().map(|format| {
        let mut rows: Vec<(&Site, OpcodeDomain)> = Vec::new();
        for op in 0..format.encodings {
            let words = (format.words)(u32::from(op));
            let Ok(i) = crate::decode(&words, 0) else { continue };
            if i.enc != format.enc || i.op != op {
                continue;
            }
            vgprs::observe_opcode(&i, |site, path, result| {
                let at = rows.iter().position(|(s, domain)| *s == site && domain.path == path)
                    .unwrap_or_else(|| {
                        rows.push((site, OpcodeDomain {
                            format: format.name, path, encodings: format.encodings,
                            held: if format.enc == Enc::Mimg { "registers at origin, DMASK=1, DIM=2D, no extensions" }
                            else { "registers at origin, no extension or optional modifier bits" },
                            pass: [0; 16], fail: [0; 16],
                        }));
                        rows.len() - 1
                    });
                let domain = &mut rows[at].1;
                let bits = if result.passed() { &mut domain.pass } else { &mut domain.fail };
                bits[usize::from(op / 64)] |= 1 << (op % 64);
            });
        }
        (format.enc, rows)
    }).collect())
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
    pub(crate) struct Audit(BTreeMap<&'static str, (bool, bool)>);

    impl Audit {
        pub(crate) fn visit(&mut self, row: Visit) {
            if let Verdict::Native(result) = row.verdict {
                self.predicate(row.site, result);
            }
        }

        pub(crate) fn predicate(&mut self, site: &Site, result: NativePredicate) {
            let (pass, fail) = self.0.entry(site.id).or_default();
            *pass |= result.passed();
            *fail |= !result.passed();
        }

        pub(crate) fn require_both(self, sites: &[&Site]) {
            let missing: Vec<_> = sites
                .iter()
                .filter_map(|site| {
                    let (pass, fail) = self.0.get(site.id).copied().unwrap_or_default();
                    (!(pass && fail)).then_some((site.id, pass, fail))
                })
                .collect();
            assert!(
                missing.is_empty(),
                "Missing native witnesses (check_id, pass, fail): {missing:?}"
            );
        }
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
