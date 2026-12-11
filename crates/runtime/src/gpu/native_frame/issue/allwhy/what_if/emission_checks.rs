//! Inputs for the shared audit of the native shader emitter.

use super::pops_checks::{lod_program, ordered_words_for, protocol_spec};
use crate::gpu::native_frame::stagedecode::{DeviceFacts, common_spec_of};
use rdna::analysis::{Plan, ResKind, Seeds};
use rdna::seal::{
    Evaluation, Input, InputKind, Occurrence, On, Provenance, Run, WitnessBatch, registry,
};
use rdna::tables::{MUBUF, SOP1, SOP2, SOPC, SOPP, Table, VOP3, VOPC};
use rdna::translate::emission_seal::{self, TranslationDecision};
use rdna::translate::{
    self, ImageDim, NumClass, PsInput, ResSpec, SgFrame, Spec, Stage, TestsDeclare,
};

mod domains;

const CROSSWALK: &str = include_str!("../catalogue/wiftrans.seal.tsv");
const END: u32 = 0xbf81_0000;

struct Fixtures {
    entries: Vec<registry::Entry<'static>>,
    batch: WitnessBatch,
    command: u64,
}

impl Fixtures {
    fn new() -> Self {
        Self {
            entries: registry::parse("wiftrans", CROSSWALK).unwrap(),
            batch: WitnessBatch::default(),
            command: 0,
        }
    }

    fn run(
        &mut self,
        code: &[rdna::Inst],
        plan: &Plan,
        spec: &Spec,
        memory_model: bool,
        premise: &'static str,
        refused: &[&str],
    ) {
        use translate::what_if::pops_checks::{LOD_OFFSET, LOD_TABLE_WRITES};
        let command = self.command;
        self.command += 1;
        let before =
            translate::translate_for_stage(code, plan, spec, SgFrame::Exact32, 32, memory_model);
        let after = emission_seal::translate(
            code,
            plan,
            spec,
            SgFrame::Exact32,
            32,
            memory_model,
            &mut self.batch,
            |decision| {
                let (check, version) = match decision {
                    TranslationDecision::AdmitLodTable(index) => {
                        (LOD_TABLE_WRITES.id, index as u64)
                    }
                    TranslationDecision::LodTableOffset {
                        instruction_pc,
                        load_pc,
                    } => (
                        LOD_OFFSET.id,
                        u64::from(instruction_pc) << 32 | u64::from(load_pc),
                    ),
                    TranslationDecision::Emission { row, operand }
                    | TranslationDecision::Pops { row, operand } => (row, operand),
                };
                let entry = self
                    .entries
                    .iter()
                    .find(|entry| entry.row.check == check)
                    .unwrap();
                let emission = entry.binding.predicate.starts_with("emit.");
                let class = if refused.contains(&entry.binding.predicate) {
                    "refused"
                } else {
                    "admitted"
                };
                let provenance = match (emission, entry.kind) {
                    (true, InputKind::Premise) => Provenance::Premise {
                        missing: premise,
                        preserved: entry.row.prerequisite,
                    },
                    (true, InputKind::Varied) => Provenance::Varied {
                        domain: entry.source,
                        representative: class,
                        preserved: premise,
                    },
                    _ => Provenance::Exact {
                        facts: "native fixture operand at the table consumer",
                    },
                };
                Input {
                    row: entry.row,
                    scenario: if emission { "specialized" } else { "fixture" },
                    class,
                    occurrence: Occurrence {
                        command,
                        version,
                        generation: 0,
                    },
                    run: Run::Fixture,
                    provenance,
                    device_offer: u64::from(memory_model),
                    specialization: premise,
                }
            },
        );
        match (before, after) {
            (Ok(before), Ok(after)) => {
                assert_eq!(before.spirv, after.spirv, "{premise}");
                assert_eq!(before.warnings, after.warnings, "{premise}");
                assert_eq!(
                    before.pops_delivery_mask, after.pops_delivery_mask,
                    "{premise}"
                );
                assert_eq!(before.pad_needed, after.pad_needed, "{premise}");
            }
            (Err(before), Err(after)) => assert_eq!(before, after, "{premise}"),
            (before, after) => panic!("{premise}: {:?} != {:?}", before.err(), after.err()),
        }
    }

    fn words(&mut self, words: &[u32], spec: &Spec, premise: &'static str, refused: &[&str]) {
        let code = rdna::decode_native_program(words).unwrap();
        let plan = analyze(&code, spec);
        self.run(&code, &plan, spec, false, premise, refused);
    }
}

fn analyze(code: &[rdna::Inst], spec: &Spec) -> Plan {
    rdna::analysis::analyze_native(code, spec.user_sgprs, spec.user_base, &Seeds::default())
}

fn spec(stage: Stage) -> Spec {
    let mut spec = common_spec_of(&DeviceFacts::default(), stage);
    spec.cs_local_size = [64, 1, 1];
    spec.wave64 = true;
    spec.user_sgprs = 8;
    spec
}

fn op(table: Table, name: &str) -> u32 {
    u32::from(
        table
            .iter()
            .find(|(_, n)| n.split('/').next() == Some(name))
            .unwrap()
            .0,
    )
}

fn sop1(name: &str, dst: u32, src: u32) -> u32 {
    0xbe80_0000 | dst << 16 | op(SOP1, name) << 8 | src
}

fn sopp(name: &str, displacement: u16) -> u32 {
    0xbf80_0000 | op(SOPP, name) << 16 | u32::from(displacement)
}

fn vop3(opcode: u32, dst: u32, a: u32, b: u32) -> [u32; 2] {
    [0xd400_0000 | opcode << 16 | dst, a | b << 9]
}

fn preflight(fixture: &mut Fixtures) {
    let cs = spec(Stage::Compute);
    for (bindless, batched, dump, refused) in [
        (false, false, None, &[][..]),
        (true, false, None, &[][..]),
        (true, true, None, &["emit.fixed_batched"][..]),
        (true, false, Some((0, [0; 3])), &["emit.fixed_inputs"][..]),
    ] {
        fixture.words(
            &[END],
            &Spec {
                bindless,
                batched,
                dump,
                ..cs.clone()
            },
            "selected compute binding and batch form",
            refused,
        );
    }

    let global = [
        0xf408_0c00,
        0xfa00_0008,
        0x7e02_0280,
        0xdc30_800c,
        0x0130_0001,
        END,
    ];
    let code = rdna::decode_native_program(&global).unwrap();
    let global_spec = Spec {
        addresses: true,
        resources: vec![ResSpec::Global],
        ..cs.clone()
    };
    let plan = analyze(&code, &global_spec);
    fixture.run(
        &code,
        &plan,
        &global_spec,
        false,
        "captured global load specialization",
        &[],
    );
    fixture.run(
        &code,
        &plan,
        &Spec {
            gpu_res: 1,
            ..global_spec.clone()
        },
        false,
        "GPU-resolved slot names a global descriptor",
        &["emit.resolved_resource"],
    );
    let mut unbounded = plan.clone();
    unbounded.resources[0].proven_extent = None;
    fixture.run(
        &code,
        &unbounded,
        &Spec {
            bindless: true,
            batched: true,
            ..global_spec.clone()
        },
        false,
        "batched global load has a named refusal ring",
        &["emit.ring_batched"],
    );
    for segment in 0..4 {
        let mut words = global;
        words[3] = 0xdc30_000c | segment << 14;
        // Raw decode keeps the reserved encoding so the production guard can
        // exercise the refusal before the supported-family branch.
        let code = rdna::decode_program(&words).unwrap();
        fixture.run(
            &code,
            &analyze(&code, &global_spec),
            &global_spec,
            false,
            "RDNA2 ISA Table 102 FLAT SEG encoding",
            if segment < 2 {
                &["emit.flat_segment"]
            } else {
                &[]
            },
        );
    }

    let ps = spec(Stage::Fragment);
    for declaration in [
        TestsDeclare::Nothing,
        TestsDeclare::EarlyFragmentTests,
        TestsDeclare::EarlyAndLateFragmentTests,
    ] {
        for depth in [false, true] {
            let words = if depth {
                &[0xf800_0081, 0, END][..]
            } else {
                &[END][..]
            };
            fixture.words(
                words,
                &Spec {
                    tests_declare: declaration,
                    ..ps.clone()
                },
                "pixel depth export and declared tests mode",
                if depth && declaration != TestsDeclare::Nothing {
                    &["emit.early_depth"]
                } else {
                    &[]
                },
            );
        }
    }
    for location in 0..32 {
        fixture.words(
            &[END],
            &Spec {
                batched: true,
                ps_inputs: vec![PsInput {
                    param: location,
                    flat: false,
                    default: None,
                }],
                ..ps.clone()
            },
            "batch fragment varying location",
            if u32::from(location) == translate::BATCH_VARYING {
                &["emit.batch_input"]
            } else {
                &[]
            },
        );
    }
    for barycentric in [false, true] {
        for mask in 0..16 {
            let mut wrapped = ps.clone();
            wrapped.barycentric = barycentric;
            wrapped.ps_inputs.push(PsInput {
                param: 0,
                flat: false,
                default: None,
            });
            wrapped.ps_words.cyl_wrap.push(mask);
            fixture.words(
                &[END],
                &wrapped,
                "CYL_WRAP channels and barycentric device offer",
                if mask != 0 && !barycentric {
                    &["emit.cyl_wrap"]
                } else {
                    &[]
                },
            );
        }
    }
    for lane_pad in [false, true] {
        fixture.words(
            &[0x7e10_0501, END],
            &Spec {
                cs_local_size: [33, 1, 1],
                wave64: false,
                lane_identity: true,
                lane_pad,
                ..cs.clone()
            },
            "partial workgroup with a subgroup read",
            if lane_pad {
                &[]
            } else {
                &["emit.partial_subgroup"]
            },
        );
    }
    fixture.words(
        &[END],
        &Spec {
            sg_waves: true,
            ..cs
        },
        "requested waves outside wave-mask mode",
        &["emit.wave_fallback"],
    );
}

fn resource_forms(fixture: &mut Fixtures) {
    let sample = rdna::decode_native_program(&[0xf080_0108, 0, END]).unwrap();
    for class in [
        NumClass::Float,
        NumClass::Sint,
        NumClass::Uint,
        NumClass::Any,
    ] {
        let mut spec = Spec {
            user_sgprs: 12,
            ..spec(Stage::Fragment)
        };
        let plan = analyze(&sample, &spec);
        spec.resources = vec![
            ResSpec::Image {
                dim: ImageDim::D2,
                class,
                depth: false
            };
            plan.resources.len()
        ];
        fixture.run(
            &sample,
            &plan,
            &spec,
            false,
            "image sampled with the selected numerical class",
            if class == NumClass::Any {
                &["emit.image_class", "emit.image_sample_type"]
            } else {
                &[]
            },
        );
    }

    for scalar_buffer in [false, true] {
        let (code, plan, base) = lod_program(scalar_buffer, false);
        let table = plan
            .resources
            .iter()
            .position(|resource| resource.kind == ResKind::ImageTable)
            .unwrap();
        let mut no_load = plan.clone();
        no_load.resources[table].table = None;
        for bindless in [false, true] {
            let mut spec = Spec {
                bindless,
                addresses: bindless,
                lod_stats: false,
                ..base.clone()
            };
            fixture.run(
                &code,
                &plan,
                &spec,
                false,
                "image table and its scalar load",
                &[],
            );
            fixture.run(
                &code,
                &no_load,
                &spec,
                false,
                "image table declaration with unproved scalar load",
                &[if bindless {
                    "emit.table_load_fixed"
                } else {
                    "emit.table_load_push"
                }],
            );
            spec.resources[table] = ResSpec::Image {
                dim: ImageDim::D3OrD2,
                class: NumClass::Float,
                depth: false,
            };
            fixture.run(
                &code,
                &plan,
                &spec,
                false,
                "image table can select 3D or 2D at runtime",
                &["emit.table_dimension"],
            );
        }
    }

    let load = 0xe000_0000 | op(MUBUF, "buffer_load_format_xyzw") << 18 | 1 << 13;
    for offen in [0, 1 << 12] {
        let code =
            rdna::decode_native_program(&[load | offen, 5 | 4 << 8 | 128 << 24, END]).unwrap();
        let mut spec = Spec {
            user_sgprs: 4,
            ..spec(Stage::Vertex)
        };
        let plan = analyze(&code, &spec);
        spec.resources = vec![
            ResSpec::Buffer {
                format: translate::FORMAT_NATIVE,
                dst_sel: 0xfac
            };
            plan.resources.len()
        ];
        for limit in [0, 32] {
            spec.vertex_input_limit = Some(limit);
            fixture.run(
                &code,
                &plan,
                &spec,
                false,
                "formatted vertex load at the device input limit",
                &[if offen != 0 {
                    "emit.texel_offset"
                } else {
                    "emit.vertex_limit"
                }],
            );
        }
        spec.bindless = true;
        spec.addresses = true;
        fixture.run(
            &code,
            &plan,
            &spec,
            false,
            "formatted vertex load with raw address fallback",
            &[],
        );
    }

    let mut words = ordered_words_for(true, 5);
    words.splice(17..=17, [0xe070_2000, 0x8000_0100]);
    let code = rdna::decode_native_program(&words).unwrap();
    let mut spec = Spec {
        user_sgprs: 4,
        ..protocol_spec(true)
    };
    let plan = analyze(&code, &spec);
    spec.resources = vec![
        ResSpec::Buffer {
            format: 0,
            dst_sel: 0
        };
        plan.resources.len()
    ];
    for memory_model in [false, true] {
        fixture.run(
            &code,
            &plan,
            &spec,
            memory_model,
            "ordered pixel storage and Vulkan memory-model offer",
            if memory_model {
                &[]
            } else {
                &["emit.pops_memory"]
            },
        );
    }
    let mut cached_load = plan.clone();
    cached_load.inst_load.insert(17 * 4, 0);
    fixture.run(
        &code,
        &cached_load,
        &spec,
        true,
        "ordered pixel storage with a cached load in the interlock",
        &["emit.pops_order"],
    );
}

fn append_forms(fixture: &mut Fixtures) {
    let count = op(VOP3, "v_bcnt_u32_b32");
    let exec = sop1("s_mov_b64", 126, 16);
    let ballot = vop3(op(VOPC, "v_cmp_lg_u32"), 2, 128, 256 + 15);
    let compare = vop3(op(VOPC, "v_cmp_eq_u32"), 16, 128, 256);
    let atomic = [
        0xe000_0000 | op(MUBUF, "buffer_atomic_add") << 18 | 1 << 13 | 1 << 14,
        20 << 8 | 1 << 16 | 128 << 24,
    ];
    let read = vop3(op(VOP3, "v_readlane_b32_e64"), 24, 256 + 20, 128);
    let tail = [
        vop3(count, 20, 3, 128),
        vop3(count, 20, 2, 256 + 20),
        atomic,
        read,
    ]
    .concat();
    let and = [0x8000_0000 | op(SOP2, "s_and_b64") << 23 | 16 << 16 | 129 << 8 | 126];
    let jump = [sopp("s_branch", 0)];
    let make =
        |prefix: &[u32], election: &[u32], gap: &[u32], write, tail: &[u32], suffix: &[u32]| {
            [prefix, election, gap, &[write], tail, suffix, &[END]].concat()
        };
    let cs = Spec {
        sg_appends: true,
        resources: vec![ResSpec::Buffer {
            format: 0,
            dst_sel: 0xfac,
        }],
        ..spec(Stage::Compute)
    };
    let normal = make(&ballot, &and, &[], exec, &tail, &[]);
    let by_index = make(&ballot, &compare, &[], exec, &tail, &[]);
    fixture.words(
        &normal,
        &cs,
        "wave64 paired ballot and EXEC-and-one election",
        &[],
    );
    fixture.words(
        &by_index,
        &cs,
        "wave64 paired ballot and lane-index election",
        &[],
    );
    fixture.words(
        &normal,
        &Spec {
            wave64: false,
            ..cs.clone()
        },
        "wave32 rejects a paired counter",
        &[
            "emit.append_pair",
            "emit.append_attempt",
            "emit.append_fallback",
        ],
    );
    fixture.words(
        &normal,
        &Spec {
            stage: Stage::Fragment,
            ..cs.clone()
        },
        "append specialization where compute is required",
        &[
            "emit.append_stage",
            "emit.append_attempt",
            "emit.append_fallback",
        ],
    );
    fixture.words(
        &[END],
        &cs,
        "append request on a program with no append",
        &[
            "emit.append_present",
            "emit.append_attempt",
            "emit.append_fallback",
        ],
    );
    fixture.words(
        &by_index,
        &Spec {
            sg_appends: false,
            lockstep_off: true,
            ..cs.clone()
        },
        "lane election goes to the declared per-lane fallback",
        &["emit.election_fallback"],
    );

    let scalar_read = [0xbf00_0000 | op(SOPC, "s_cmp_eq_u32") << 16 | 128 << 8 | 24];
    for (words, predicate) in [
        (
            make(&ballot, &and, &[], exec, &tail[..tail.len() - 2], &[]),
            "emit.append_uniform_result",
        ),
        (
            make(&ballot, &and, &[], sopp("s_nop", 0), &tail, &[]),
            "emit.append_exec_write",
        ),
        (
            make(&ballot, &and, &[], sop1("s_mov_b64", 126, 129), &tail, &[]),
            "emit.append_exec_copy",
        ),
        (
            make(&ballot, &and, &[], sop1("s_mov_b64", 126, 18), &tail, &[]),
            "emit.append_election_write",
        ),
        (
            make(
                &ballot,
                &[sop1("s_mov_b64", 16, 129)],
                &[],
                exec,
                &tail,
                &[],
            ),
            "emit.append_election_form",
        ),
        (
            make(&ballot, &and, &jump, exec, &tail, &[]),
            "emit.append_and_block",
        ),
        (
            make(&ballot, &compare, &jump, exec, &tail, &[]),
            "emit.append_compare_block",
        ),
        (
            make(&[sop1("s_mov_b64", 2, 129)], &and, &[], exec, &tail, &[]),
            "emit.append_ballot_uses",
        ),
        (
            make(
                &[ballot.as_slice(), &jump].concat(),
                &and,
                &[],
                exec,
                &tail,
                &[],
            ),
            "emit.append_ballot_block",
        ),
        (
            make(&ballot, &and, &[], exec, &tail, &scalar_read),
            "emit.append_lane_result",
        ),
    ] {
        fixture.words(
            &words,
            &cs,
            "selected native append form with one altered input",
            &[predicate, "emit.append_attempt", "emit.append_fallback"],
        );
    }
}

fn instruction_forms(fixture: &mut Fixtures) {
    let cs = spec(Stage::Compute);
    for (opcode, name) in SOPP
        .iter()
        .copied()
        .filter(|(_, name)| *name == "s_branch" || name.starts_with("s_cbranch_"))
    {
        let accepted = matches!(
            name,
            "s_branch"
                | "s_cbranch_scc0"
                | "s_cbranch_scc1"
                | "s_cbranch_vccz"
                | "s_cbranch_vccnz"
                | "s_cbranch_execz"
                | "s_cbranch_execnz"
        );
        fixture.words(
            &[0xbf80_0001 | u32::from(opcode) << 16, sopp("s_nop", 0), END],
            &cs,
            "named SOPP direct-branch encoding",
            if accepted { &[] } else { &["emit.sopp_branch"] },
        );
    }
    for operand in [
        0, 127, 128, 192, 193, 208, 209, 232, 233, 234, 240, 248, 249, 250, 251, 252, 253, 254, 255,
    ] {
        let words = if operand == 255 {
            vec![sop1("s_mov_b32", 8, operand), 0, END]
        } else {
            vec![sop1("s_mov_b32", 8, operand), END]
        };
        fixture.words(
            &words,
            &cs,
            "RDNA2 scalar source selector",
            if (209..=234).contains(&operand) || matches!(operand, 249 | 250 | 254) {
                &["emit.supported_operand"]
            } else {
                &[]
            },
        );
    }
}

fn wave_cases(fixture: &mut Fixtures) {
    let varying_vcc = 0x7c00_0000 | op(VOPC, "v_cmp_eq_u32") << 17 | 128;
    // Encode the selector at bits 25:18 as read by rdna::decode.
    let ds = |name| {
        let words = [0xd800_0000 | op(rdna::tables::DS, name) << 18, 5 << 24];
        assert_eq!(rdna::decode(&words, 0).unwrap().name(), Some(name));
        words
    };
    let read = ds("ds_read_b32");
    let exchange = ds("ds_swizzle_b32");
    let mut cs = Spec {
        cs_rsrc2: 1 << 15,
        ..spec(Stage::Compute)
    };
    for lockstep_off in [false, true] {
        cs.lockstep_off = lockstep_off;
        let words = [
            &[varying_vcc, sopp("s_cbranch_vccz", 4)][..],
            &read,
            &exchange,
            &[END],
        ]
        .concat();
        fixture.words(
            &words,
            &cs,
            "workgroup LDS order under a varying VCC branch",
            if lockstep_off {
                &["emit.lds_order"]
            } else {
                &[]
            },
        );
        fixture.words(
            &words,
            &Spec {
                lane_identity: true,
                ..cs.clone()
            },
            "native swizzle with lane identity under a varying VCC branch",
            if lockstep_off {
                &["emit.lds_order", "emit.lane_exchange"]
            } else {
                &[]
            },
        );
    }
    cs.lockstep_off = false;
    let scc = 0xbf00_0000 | op(SOPC, "s_cmp_eq_u32") << 16 | 128 << 8 | u32::from(rdna::OP_VCC_LO);
    for from_previous_block in [false, true] {
        let mut words = vec![varying_vcc, scc];
        if from_previous_block {
            words.push(sopp("s_branch", 0));
        }
        words.extend([sopp("s_cbranch_scc1", 2), read[0], read[1], END]);
        fixture.words(
            &words,
            &cs,
            "lockstep SCC with a varying VCC definition",
            if from_previous_block {
                &["emit.scc_definition"]
            } else {
                &[]
            },
        );
    }
    for stage in [Stage::Compute, Stage::Fragment] {
        fixture.words(
            &[0x7e10_0501, END],
            &spec(stage),
            "wave64 first-lane read on a 32-lane offered subgroup",
            if stage == Stage::Fragment {
                &["emit.first_lane"]
            } else {
                &[]
            },
        );
    }

    let duplicate_position = 0xf800_00d1;
    fixture.words(
        &[duplicate_position, 0, duplicate_position, 0, END],
        &spec(Stage::Vertex),
        "two additional position exports produce the same named warning",
        &["emit.warn_unique"],
    );
}

fn builder_cases(fixture: &mut Fixtures) {
    let load = 0xe000_0000 | op(MUBUF, "buffer_load_dwordx4") << 18 | 1 << 12;
    let store = 0xe000_0000 | op(MUBUF, "buffer_store_dwordx4") << 18 | 1 << 13;
    let words = [
        0xf408_0200,
        0xfa00_0000,
        0xbf8c_0000,
        load,
        2 << 16 | 3 << 8 | 128 << 24,
        0xbf8c_0f70,
        store,
        2 << 16 | 3 << 8 | 128 << 24,
        END,
    ];
    let code = rdna::decode_native_program(&words).unwrap();
    let mut cs = Spec {
        user_sgprs: 2,
        ..spec(Stage::Compute)
    };
    let plan = analyze(&code, &cs);
    cs.resources = vec![
        ResSpec::Buffer {
            format: 0,
            dst_sel: 0xfac
        };
        plan.resources.len()
    ];
    for (sgpr_ubo, addresses) in [(3, true), (0, true), (1, false)] {
        fixture.run(
            &code,
            &plan,
            &Spec {
                sgpr_ubo,
                addresses,
                batched: true,
                ..cs.clone()
            },
            false,
            "native batched SGPR prologue and resource reads",
            &[],
        );
    }
    fixture.run(
        &code,
        &plan,
        &Spec {
            write_marks: true,
            addresses: true,
            ..cs.clone()
        },
        false,
        "multiword buffer stores with per-dword marks",
        &[],
    );

    let sample = rdna::decode_native_program(&[0xf080_0108, 0, END]).unwrap();
    let mut ps = Spec {
        user_sgprs: 12,
        ..spec(Stage::Fragment)
    };
    let plan = analyze(&sample, &ps);
    ps.resources = plan
        .resources
        .iter()
        .map(|resource| match resource.kind {
            ResKind::Image => ResSpec::Image {
                dim: ImageDim::D2,
                class: NumClass::Float,
                depth: false,
            },
            ResKind::Sampler => ResSpec::Sampler,
            kind => panic!("unexpected sample resource {kind:?}"),
        })
        .collect();
    for bindless in [false, true] {
        fixture.run(
            &sample,
            &plan,
            &Spec {
                bindless,
                addresses: bindless,
                ..ps.clone()
            },
            false,
            "native sampler declaration and corresponding image operand",
            &[],
        );
    }
}

fn host_options(fixture: &mut Fixtures) {
    use emission_seal::HostOption::*;
    for (option, check, default) in [
        (WaveMask, "site.399a3252f471.1", true),
        (SubgroupWave, "site.d0f52e53ff19.1", false),
        (LockstepExclusion, "site.eb88492a4681.1", false),
    ] {
        for (value, address, expected) in [
            (None, 0x40, default),
            (Some(""), 0x40, false),
            (Some("0"), 0, false),
            (Some("xyz, 0x40"), 0x40, true),
            (Some("0x40"), 0x41, false),
            (Some("0x20;0x40"), 0x40, !matches!(option, WaveMask)),
        ] {
            let class = if value.is_some() {
                "admitted"
            } else {
                "refused"
            };
            let entry = fixture
                .entries
                .iter()
                .find(|row| row.row.check == check && row.class == class)
                .unwrap();
            let command = fixture.command;
            fixture.command += 1;
            let mut evaluation = Evaluation::<On>::begin(&mut fixture.batch, || Input {
                row: entry.row,
                scenario: entry.scenario,
                class,
                occurrence: Occurrence {
                    command,
                    version: address,
                    generation: 0,
                },
                run: Run::Fixture,
                provenance: Provenance::Premise {
                    missing: "process option present or default as supplied by its provider",
                    preserved: "native wave-mode address selector and separator grammar",
                },
                device_offer: 0,
                specialization: "native diagnostic wave option",
            });
            assert_eq!(
                emission_seal::host_option(&mut evaluation, option, value, address),
                expected
            );
        }
    }
}

pub(crate) fn fixtures() -> (WitnessBatch, Vec<crate::seal_audit::DomainProof<'static>>) {
    let mut fixture = Fixtures::new();
    preflight(&mut fixture);
    resource_forms(&mut fixture);
    append_forms(&mut fixture);
    instruction_forms(&mut fixture);
    wave_cases(&mut fixture);
    builder_cases(&mut fixture);
    host_options(&mut fixture);
    (fixture.batch, domains::proofs(&fixture.entries))
}

#[test]
fn fixtrem2_sealed_rows_have_no_gaps() {
    use crate::seal_audit::{AuditMode, Proofs, Row, verify};
    use rdna::seal::RowKey;
    use std::collections::BTreeSet;
    use std::io::Write as _;

    let mut entries = registry::parse("wiftrans", CROSSWALK).unwrap();
    entries.retain(|entry| {
        matches!(
            entry.binding.production.file,
            "crates/rdna/src/translate/emission_seal.rs"
                | "crates/rdna/src/translate/pops.rs"
                | "crates/rdna/src/translate/pops/decisions.rs"
                | "crates/rdna/src/translate/lodfeed.rs"
        )
    });
    let keys: BTreeSet<_> = entries.iter().map(|entry| entry.row).collect();
    let rows: Vec<_> = include_str!("../catalogue/wiftrans.tsv")
        .lines()
        .skip(1)
        .filter_map(|line| {
            let mut fields = line.split('\t');
            let key = RowKey {
                family: "wiftrans",
                owner: fields.next()?,
                check: fields.next()?,
                part: "0",
                prerequisite: fields.next()?,
            };
            let row = Row {
                key,
                kinds: fields.next()?,
                source: fields.next()?,
            };
            keys.contains(&key).then_some(row)
        })
        .collect();
    assert_eq!(rows.len(), 101);
    let (pops_batch, pops_domains) = super::pops_checks::fixtures();
    let (emission_batch, mut domains) = fixtures();
    domains.extend(pops_domains);
    let audit = verify(
        rows,
        &entries,
        [&pops_batch, &emission_batch],
        AuditMode::UNIT,
        &Proofs {
            domains: &domains,
            ..Proofs::default()
        },
    )
    .unwrap();
    std::io::stdout()
        .lock()
        .write_all(audit.report().as_bytes())
        .unwrap();
    assert_eq!(audit.gap_rows(), 0, "uncovered fixtrem2 rows");
}
