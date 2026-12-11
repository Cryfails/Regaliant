use super::{CROSSWALK, input, ordered_words, protocol_spec, varied};
use rdna::seal::{Evaluation, InputKind, On, Provenance, WitnessBatch, registry};
use rdna::tables::{SOP1, SOPC, SOPK, SOPP, Table};
use rdna::translate::{RSRC2_TRAP_PRESENT, Spec, Stage, pops};
use rspirv::{
    dr::Builder,
    spirv::{FunctionControl, Op},
};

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
    entries: Vec<registry::Entry<'static>>,
    batch: &'a mut WitnessBatch,
    case: u64,
}

impl Fixtures<'_> {
    fn run(&mut self, predicate: &str, class: &str, words: &[u32], spec: &Spec) {
        let code = rdna::decode_native_program(words).unwrap();
        let expected = pops::delivery_mask(&code, spec);
        self.evaluate(predicate, class, |evaluation| {
            assert_eq!(
                pops::delivery_mask_evaluated(evaluation, &code, spec),
                expected
            );
        });
    }

    fn evaluate(
        &mut self,
        predicate: &str,
        class: &str,
        test: impl FnOnce(&mut Evaluation<'_, On>),
    ) {
        let entry = self
            .entries
            .iter()
            .find(|entry| entry.binding.predicate == predicate && entry.class == class)
            .unwrap_or_else(|| panic!("unregistered POPS fixture {predicate} / {class}"));
        let proof = match entry.kind {
            InputKind::Premise => Provenance::Premise {
                missing: "the supplied shader or module form is selected",
                preserved: "native decode, ordered protocol, stage and resource layout except the named input",
            },
            InputKind::Varied => varied(
                entry.source,
                entry.class,
                "the other instructions and pixel specialization",
            ),
            kind => panic!("unexpected POPS input kind {kind:?}"),
        };
        let case = self.case;
        self.case += 1;
        let mut evaluation = Evaluation::<On>::begin(self.batch, || {
            input(entry.row, entry.scenario, entry.class, case, proof)
        });
        test(&mut evaluation);
        drop(evaluation);
        let branch = entry.binding.branch;
        assert!(
            self.batch.events().any(|(event, _, seen)| {
                seen.row == entry.row && seen.occurrence.command == case && event.branch() == branch
            }),
            "{predicate} did not reach {branch} for {class}"
        );
    }

    fn interlock(&mut self, predicate: &str, class: &str, ops: &[Op]) {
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
        self.evaluate(predicate, class, |evaluation| {
            let _ = pops::mark_ordered_module(evaluation, &mut module);
        });
    }
}

pub(super) fn fixtures(batch: &mut WitnessBatch) {
    let mut fixtures = Fixtures {
        entries: registry::parse("wiftrans", CROSSWALK).unwrap(),
        batch,
        case: 0,
    };
    let begin = Op::BeginInvocationInterlockEXT;
    let end = Op::EndInvocationInterlockEXT;
    for (class, ops) in [
        ("begin-in-zero-or-end-in-one", &[begin, end][..]),
        ("interlock-operation-in-other-phase", &[end][..]),
        ("interlock-operation-in-other-phase", &[begin, begin][..]),
        (
            "interlock-operation-in-other-phase",
            &[begin, end, begin][..],
        ),
        ("interlock-operation-in-other-phase", &[begin, end, end][..]),
    ] {
        fixtures.interlock("pops.interlock_order", class, ops);
    }
    for (class, ops) in [
        ("completed-release", &[begin, end][..]),
        ("no-begin-or-no-end", &[][..]),
        ("no-begin-or-no-end", &[begin][..]),
    ] {
        fixtures.interlock("pops.interlock_complete", class, ops);
    }

    let good = ordered_words(false);
    let combined = ordered_words(true);
    let packer = 0xb000_0000 | opcode(SOPK, "s_setreg_b32") << 23 | 10 << 16 | 25 | (2 << 11);
    let setpc = 0xbe80_0000 | opcode(SOP1, "s_setpc_b64") << 8 | 20;
    let nop = sopp("s_nop", 0);
    for wave64 in [false, true] {
        let spec = protocol_spec(wave64);
        for (predicate, class) in [
            ("pops.message", "ordinary-or-exact-sendmsg-seven"),
            ("pops.exit_operand", "ordinary-or-fragment-exit-operand"),
            ("pops.protocol_stage", "fragment-special-use"),
            ("pops.protocol", "guard-or-both-packer-and-poll"),
            ("pops.protocol_start", "guard-found"),
            ("pops.wait_shape", "recognized-poll"),
            ("pops.wave_slot_present", "wave-slot-present"),
            ("pops.interlock_offer", "offered"),
            ("pops.release_present", "release-found"),
            ("pops.release_shape", "unique-release-after-body"),
            ("pops.release_immediate", "sendmsg-or-zero-combined-end"),
            ("pops.stray_instruction", "ordinary-outside-poll"),
            ("pops.initialized_wave", "live-unclobbered-wave"),
            ("pops.safe_read", "read-disjoint"),
            ("pops.read_successor", "decoded-edges"),
            ("pops.direct_flow", "direct-native-translation"),
            ("pops.boundary_edges", "decoded-edges"),
            ("pops.forward_edge", "legal-forward-edge"),
            ("pops.early_termination", "no-early-termination"),
            (
                "pops.release_phase",
                "inside-region-combined-end-or-drained",
            ),
            ("pops.no_cross_lane", "ordinary-interlocked-instruction"),
            ("pops.end_phase", "terminal-after-release"),
            ("pops.next_edge", "required-edges-present"),
        ] {
            fixtures.run(predicate, class, &good, &spec);
            fixtures.run(predicate, class, &combined, &spec);
        }
        for stage in [Stage::Vertex, Stage::Compute] {
            let other = Spec {
                stage,
                ..spec.clone()
            };
            fixtures.run(
                "pops.exit_operand",
                "exit-operand-outside-fragment",
                &good,
                &other,
            );
            fixtures.run(
                "pops.protocol_stage",
                "vertex-or-compute-special-use",
                &[packer, END],
                &other,
            );
        }
        for word in [sopp("s_sendmsg", 0x17), sopp("s_sendmsghalt", 7)] {
            fixtures.run(
                "pops.message",
                "ordered-end-message-unsupported-encoding",
                &[word, END],
                &spec,
            );
        }
        for words in [&[packer, END][..], &[move_to(10, 239), END][..]] {
            fixtures.run(
                "pops.protocol",
                "no-guard-without-packer-poll-pair",
                words,
                &spec,
            );
        }
        fixtures.run(
            "pops.protocol_start",
            "no-overlap-guard",
            &[packer, move_to(10, 239), END],
            &spec,
        );
        let bad_compare = 0xbf00_0000 | opcode(SOPC, "s_cmp_lt_i32") << 16 | 13 << 8 | 11;
        let bad_packer =
            0xb000_0000 | opcode(SOPK, "s_setreg_b32") << 23 | 10 << 16 | 25 | (1 << 11);
        for (predicate, class, index, word) in [
            ("pops.wait_shape", "unmatched-poll", 13, bad_compare),
            (
                "pops.wait_shape",
                "unmodeled-collision-state",
                6,
                bad_packer,
            ),
            ("pops.release_present", "no-release", RELEASE, nop),
            (
                "pops.release_shape",
                "premature-duplicate-or-unadmitted-release",
                RELEASE + 1,
                sopp("s_sendmsg", 7),
            ),
            (
                "pops.stray_instruction",
                "poll-or-packer-outside-poll",
                BODY,
                move_to(28, 239),
            ),
            (
                "pops.initialized_wave",
                "wave-lost-or-clobbered",
                0,
                move_to(1, 128),
            ),
            (
                "pops.safe_read",
                "reads-live-poll-scratch",
                BODY,
                move_to(28, 10),
            ),
            ("pops.boundary_edges", "unknown-successors", 0, setpc),
            (
                "pops.forward_edge",
                "bad-shape-or-back-edge",
                0,
                sopp("s_branch", (BODY - 1) as u16),
            ),
        ] {
            fixtures.run(predicate, class, &replace(&good, index, word), &spec);
        }
        for immediate in [1, 0x101, u16::MAX] {
            fixtures.run(
                "pops.release_immediate",
                "combined-end-nonzero-simm16",
                &replace(
                    &combined,
                    RELEASE,
                    sopp("s_endpgm_ordered_ps_done", immediate),
                ),
                &spec,
            );
        }
        for (predicate, class, other) in [
            (
                "pops.wave_slot_present",
                "wave-slot-disabled",
                Spec {
                    cs_rsrc2: 0,
                    ..spec.clone()
                },
            ),
            (
                "pops.interlock_offer",
                "unoffered",
                Spec {
                    pops_interlock: false,
                    ..spec.clone()
                },
            ),
            (
                "pops.direct_flow",
                "dispatcher-probe-or-dump",
                Spec {
                    force_dispatcher: true,
                    ..spec.clone()
                },
            ),
        ] {
            fixtures.run(predicate, class, &good, &other);
        }
        fixtures.run(
            "pops.safe_read",
            "reads-live-collision-input",
            &[move_to(20, 1), END],
            &spec,
        );
        fixtures.run(
            "pops.read_successor",
            "no-edges-and-no-live-input-outside-region",
            &[move_to(1, 128), setpc, END],
            &spec,
        );
        fixtures.run(
            "pops.read_successor",
            "unknown-edges-live-input-outside-region",
            &[setpc, END],
            &spec,
        );
        fixtures.run(
            "pops.early_termination",
            "terminates-before-release",
            &replace(&good, BODY, sopp("s_trap", 0)),
            &Spec {
                cs_rsrc2: spec.cs_rsrc2 | RSRC2_TRAP_PRESENT,
                ..spec.clone()
            },
        );

        let mut cross_lane = good.clone();
        cross_lane.splice(BODY..=BODY, [0xd760_0004, 0x0001_3f11]);
        fixtures.run(
            "pops.no_cross_lane",
            "cross-lane-interlocked-instruction",
            &cross_lane,
            &spec,
        );

        let mut pending_store = good.clone();
        pending_store.splice(BODY..=BODY, [0xe070_2000, 0x8000_0100]);
        fixtures.run(
            "pops.release_phase",
            "unadmitted-release-phase-or-counters",
            &pending_store,
            &spec,
        );

        let premature_end = [&[sopp("s_cbranch_scc1", 1), END], good.as_slice()].concat();
        fixtures.run(
            "pops.end_phase",
            "terminal-before-release",
            &premature_end,
            &spec,
        );
        fixtures.run(
            "pops.next_edge",
            "missing-edge",
            &good[..RELEASE + 1],
            &spec,
        );

        let mut equal_join = good.clone();
        equal_join.splice(RELEASE + 1..RELEASE + 1, [sopp("s_cbranch_execz", 1), nop]);
        fixtures.run("pops.join_phase", "phase-agreement", &equal_join, &spec);
        let conflicting_join =
            [&[sopp("s_cbranch_scc1", RELEASE as u16)], good.as_slice()].concat();
        fixtures.run(
            "pops.join_phase",
            "phase-conflict",
            &conflicting_join,
            &spec,
        );
    }
}
