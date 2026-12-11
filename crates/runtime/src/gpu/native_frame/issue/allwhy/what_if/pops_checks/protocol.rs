use super::{input, ordered_words, protocol_spec, varied};
use rdna::seal::{Evaluation, Input, InputKind, Off, Provenance, WitnessBatch, registry};
use rdna::tables::{SOP1, SOPC, SOPK, SOPP, Table};
use rdna::translate::what_if::Site;
use rdna::translate::{RSRC2_TRAP_PRESENT, Spec, Stage, pops};
use rspirv::{
    dr::Builder,
    spirv::{FunctionControl, Op},
};
use std::collections::HashSet;

const END: u32 = 0xbf81_0000;
const BODY: usize = 17;
const RELEASE: usize = 18;

fn opcode(table: Table, name: &str) -> u32 {
    u32::from(
        table
            .iter()
            .find(|(_, entry)| entry.split('/').next() == Some(name))
            .unwrap()
            .0,
    )
}

fn sopp(name: &str, immediate: u16) -> u32 {
    0xbf80_0000 | opcode(SOPP, name) << 16 | u32::from(immediate)
}

fn move_to(dst: u32, src: u32) -> u32 {
    0xbe80_0000 | dst << 16 | opcode(SOP1, "s_mov_b32") << 8 | src
}

fn replace(words: &[u32], index: usize, word: u32) -> Vec<u32> {
    let mut result = words.to_vec();
    result[index] = word;
    result
}

struct Fixtures<'a> {
    entries: &'a [registry::Entry<'static>],
    batch: &'a mut WitnessBatch,
    supplied: HashSet<(Vec<u32>, Spec)>,
    case: u64,
}

fn operand_input(
    entries: &[registry::Entry<'static>],
    site: &'static Site,
    class: &'static str,
    case: u64,
    operand: u64,
) -> Input {
    let entry = entries
        .iter()
        .find(|entry| entry.row.check == site.id)
        .unwrap_or_else(|| panic!("unregistered POPS predicate {}", site.id));
    let proof = match entry.kind {
        InputKind::Premise => Provenance::Premise {
            missing: entry.row.prerequisite,
            preserved: "decoded program or declared interlock module and selected stage offer",
        },
        InputKind::Varied => varied(
            entry.source,
            class,
            "decoded instruction or register and the other protocol operands",
        ),
        kind => panic!("unexpected POPS input kind {kind:?}"),
    };
    let mut input = input(entry.row, entry.scenario, class, case, proof);
    input.occurrence.version = operand;
    input
}

impl Fixtures<'_> {
    fn run(&mut self, words: &[u32], spec: &Spec) {
        if !self.supplied.insert((words.to_vec(), spec.clone())) {
            return;
        }
        let code = rdna::decode_native_program(words).unwrap();
        let expected = pops::delivery_mask(&code, spec);
        let case = self.case;
        self.case += 1;
        let actual = pops::delivery_mask_traced(&code, spec, self.batch, |site, operand, class| {
            operand_input(self.entries, site, class, case, operand)
        });
        assert_eq!(actual, expected);
    }

    fn interlock(&mut self, ops: &[Op]) {
        let mut builder = Builder::new();
        let void = builder.type_void();
        let function = builder.type_function(void, []);
        builder
            .begin_function(void, None, FunctionControl::NONE, function)
            .unwrap();
        builder.begin_block(None).unwrap();
        for &op in ops {
            if op == Op::BeginInvocationInterlockEXT {
                builder.begin_invocation_interlock_ext().unwrap();
            } else {
                builder.end_invocation_interlock_ext().unwrap();
            }
        }
        builder.ret().unwrap();
        builder.end_function().unwrap();
        let mut module = builder.module();
        let mut strict = module.clone();
        let case = self.case;
        self.case += 1;
        let actual = pops::mark_ordered_traced(&mut module, self.batch, |site, operand, class| {
            operand_input(self.entries, site, class, case, operand)
        });
        let expected = pops::mark_ordered_module(&mut Evaluation::<Off>::off(), &mut strict);
        assert_eq!(actual, expected);
        use rspirv::binary::Assemble;
        assert_eq!(module.assemble(), strict.assemble());
    }
}

pub(super) fn fixtures(batch: &mut WitnessBatch, entries: &[registry::Entry<'static>]) {
    let mut fixtures = Fixtures {
        entries,
        batch,
        supplied: HashSet::new(),
        case: 0,
    };
    let begin = Op::BeginInvocationInterlockEXT;
    let end = Op::EndInvocationInterlockEXT;
    for ops in [
        &[begin, end][..],
        &[end],
        &[begin, begin],
        &[begin, end, begin],
        &[begin, end, end],
        &[],
        &[begin],
    ] {
        fixtures.interlock(ops);
    }

    let good = ordered_words(false);
    let combined = ordered_words(true);
    let packer = 0xb000_0000 | opcode(SOPK, "s_setreg_b32") << 23 | 10 << 16 | 25 | (2 << 11);
    let setpc = 0xbe80_0000 | opcode(SOP1, "s_setpc_b64") << 8 | 20;
    let nop = sopp("s_nop", 0);
    for wave64 in [false, true] {
        let spec = protocol_spec(wave64);
        fixtures.run(&good, &spec);
        fixtures.run(&combined, &spec);
        for stage in [Stage::Vertex, Stage::Fragment, Stage::Compute] {
            let other = Spec {
                stage,
                ..spec.clone()
            };
            fixtures.run(&[END], &other);
            fixtures.run(&good, &other);
            fixtures.run(&[packer, END], &other);
        }

        // RDNA2 ISA §12.5, §13.1.5: each SOPP message form is
        // represented on both sides of the low-nibble and exact-seven tests.
        for name in ["s_sendmsg", "s_sendmsghalt"] {
            for immediate in [0, 7, 0x17, u16::MAX] {
                fixtures.run(&[sopp(name, immediate), END], &spec);
            }
        }
        fixtures.run(&[move_to(10, 239), END], &spec);
        fixtures.run(&[packer, move_to(10, 239), END], &spec);

        let bad_compare = 0xbf00_0000 | opcode(SOPC, "s_cmp_lt_i32") << 16 | 13 << 8 | 11;
        let bad_packer =
            0xb000_0000 | opcode(SOPK, "s_setreg_b32") << 23 | 10 << 16 | 25 | (1 << 11);
        for (index, word) in [
            (13, bad_compare),
            (6, bad_packer),
            (RELEASE, nop),
            (RELEASE + 1, sopp("s_sendmsg", 7)),
            (BODY, move_to(28, 239)),
            (0, move_to(1, 128)),
            (BODY, move_to(28, 10)),
            (0, setpc),
            (0, sopp("s_branch", (BODY - 1) as u16)),
        ] {
            fixtures.run(&replace(&good, index, word), &spec);
        }
        for immediate in [1, 0x101, u16::MAX] {
            fixtures.run(
                &replace(
                    &combined,
                    RELEASE,
                    sopp("s_endpgm_ordered_ps_done", immediate),
                ),
                &spec,
            );
        }
        for other in [
            Spec {
                cs_rsrc2: 0,
                ..spec.clone()
            },
            Spec {
                pops_interlock: false,
                ..spec.clone()
            },
            Spec {
                force_dispatcher: true,
                ..spec.clone()
            },
            Spec {
                dump: Some((0, [0; 3])),
                ..spec.clone()
            },
        ] {
            fixtures.run(&good, &other);
        }
        fixtures.run(&[move_to(20, 1), END], &spec);
        fixtures.run(&[move_to(1, 128), setpc, END], &spec);
        fixtures.run(&[setpc, END], &spec);

        // EXP.VM, presence of the trap handler and before/after release.
        for position in [BODY, RELEASE + 1] {
            let mut trapped = good.clone();
            trapped.splice(position..position, [sopp("s_trap", 0)]);
            for trap_present in [false, true] {
                let mut variant = spec.clone();
                if trap_present {
                    variant.cs_rsrc2 |= RSRC2_TRAP_PRESENT;
                }
                fixtures.run(&trapped, &variant);
            }
            for valid_mask in [false, true] {
                let mut export = good.clone();
                export.splice(
                    position..position,
                    [0xf800_0001 | u32::from(valid_mask) << 12, 0],
                );
                fixtures.run(&export, &spec);
            }
        }

        let mut cross_lane = good.clone();
        cross_lane.splice(BODY..=BODY, [0xd760_0004, 0x0001_3f11]);
        fixtures.run(&cross_lane, &spec);
        let mut pending_store = good.clone();
        pending_store.splice(BODY..=BODY, [0xe070_2000, 0x8000_0100]);
        fixtures.run(&pending_store, &spec);
        fixtures.run(
            &[&[sopp("s_cbranch_scc1", 1), END], good.as_slice()].concat(),
            &spec,
        );
        fixtures.run(&good[..RELEASE + 1], &spec);
        let mut equal_join = good.clone();
        equal_join.splice(RELEASE + 1..RELEASE + 1, [sopp("s_cbranch_execz", 1), nop]);
        fixtures.run(&equal_join, &spec);
        fixtures.run(
            &[&[sopp("s_cbranch_scc1", RELEASE as u16)], good.as_slice()].concat(),
            &spec,
        );
    }
}
