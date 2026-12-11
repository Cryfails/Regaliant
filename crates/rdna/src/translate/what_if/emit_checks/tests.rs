use super::*;
use crate::analysis::{self, ResKind};
use crate::tables::{MUBUF, SOP1, SOP2, SOPC, SOPP, Table, VOP3, VOPC};
use crate::translate::{
    ImageDim, ResSpec, T, TestsDeclare,
    tests::{cs_spec, ps_spec},
};
use std::collections::{BTreeMap, BTreeSet};

const END: u32 = 0xbf81_0000;
const CATALOGUE: &str =
    include_str!("../../../../../runtime/src/gpu/native_frame/issue/allwhy/catalogue/wiftrans.tsv");
const RULES: &str = include_str!("../emit_checks.rs");

#[derive(Default)]
struct Witnesses {
    by_site: BTreeMap<&'static str, u8>,
    fixture: &'static str,
    invalid: BTreeSet<(&'static str, &'static str)>,
}

impl Witnesses {
    fn see(&mut self, row: Visit) {
        if !row.site.id.starts_with("site.") || matches!(row.verdict, Verdict::Residual(_)) {
            return;
        }
        let Verdict::NativeEmission(checked) = row.verdict else {
            self.invalid.insert((row.site.id, self.fixture));
            return;
        };
        let decision = checked.decision();
        let Some(production_pass) = decision.production_pass() else {
            return;
        };
        let pass = match checked.mode() {
            NativeEmissionMode::AssumeProof { pass, proof, .. } => {
                assert!(!proof.is_empty());
                pass
            }
            NativeEmissionMode::Encodings {
                actual_pass,
                domain,
            } => {
                assert_ne!(domain.applicable_bits, 0);
                assert_eq!(domain.pass_bits & !domain.applicable_bits, 0);
                actual_pass
            }
        };
        if decision.predicate != row.site.id || production_pass != pass {
            self.invalid.insert((row.site.id, self.fixture));
            return;
        }
        *self.by_site.entry(decision.predicate).or_default() |= if production_pass { 1 } else { 2 };
    }

    fn missing(&self, expected: BTreeSet<&'static str>) -> Vec<(&'static str, &'static str)> {
        expected.into_iter()
            .filter_map(|id| match self.by_site.get(id) {
                Some(3) => None,
                Some(1) => Some((id, "fail")),
                Some(2) => Some((id, "pass")),
                _ => Some((id, "pass and fail")),
            })
            .collect()
    }
}

fn op(table: Table, name: &str) -> u32 {
    u32::from(
        table
            .iter()
            .find(|(_, n)| n.split('/').next() == Some(name))
            .unwrap_or_else(|| panic!("missing opcode {name}"))
            .0,
    )
}

fn sop1(name: &str, dst: u32, src: u32) -> u32 {
    0xbe80_0000 | (dst << 16) | (op(SOP1, name) << 8) | src
}

fn sop2(name: &str, dst: u32, src0: u32, src1: u32) -> u32 {
    0x8000_0000 | op(SOP2, name) << 23 | dst << 16 | src1 << 8 | src0
}

fn sopp(name: &str, displacement: u16) -> u32 {
    0xbf80_0000 | op(SOPP, name) << 16 | u32::from(displacement)
}

fn vop3(opcode: u32, dst: u32, a: u32, b: u32) -> [u32; 2] {
    [0xd400_0000 | (opcode << 16) | dst, a | (b << 9)]
}

fn decode(words: &[u32]) -> Vec<Inst> {
    crate::decode_native_program(words).unwrap()
}

fn plan(code: &[Inst], spec: &Spec) -> Plan {
    analysis::analyze(code, spec.user_sgprs, spec.user_base)
}

fn compare_translation(
    code: &[Inst],
    plan: &Plan,
    spec: &Spec,
    offer_memory: bool,
    found: &mut Witnesses,
) {
    let baseline =
        translate::translate_for_stage(code, plan, spec, SgFrame::Exact32, 32, offer_memory);
    let diagnostic = emission(
        code,
        plan,
        spec,
        SgFrame::Exact32,
        32,
        offer_memory,
        |row| found.see(row),
    );
    match (baseline, diagnostic) {
        (Ok(before), Ok(after)) => {
            assert_eq!(before.spirv, after.spirv, "{}", found.fixture);
            let bindings = |out: &Output| {
                out.bindings
                    .iter()
                    .map(|b| (b.binding, b.kind))
                    .collect::<Vec<_>>()
            };
            assert_eq!(bindings(&before), bindings(&after), "{}", found.fixture);
            assert_eq!(before.warnings, after.warnings, "{}", found.fixture);
        }
        (Err(before), Err(after)) => assert_eq!(before, after, "{}", found.fixture),
        (a, b) => panic!(
            "translation result changed in {}: {:?}, {:?}",
            found.fixture,
            a.err(),
            b.err()
        ),
    }
}

fn translation_fixtures(found: &mut Witnesses) {
    found.fixture = "translation_fixtures";
    let compute = cs_spec([64, 1, 1]);
    let end = decode(&[END]);
    let empty_plan = Plan::default();
    compare_translation(&end, &empty_plan, &compute, false, found);
    let mut spec = compute.clone();
    spec.bindless = true;
    compare_translation(&end, &empty_plan, &spec, false, found);
    spec.batched = true;
    compare_translation(&end, &empty_plan, &spec, false, found);
    spec.batched = false;
    spec.dump = Some((0, [0; 3]));
    compare_translation(&end, &empty_plan, &spec, false, found);

    let global = [
        0xf408_0c00,
        0xfa00_0008,
        0x7e02_0280,
        0xdc30_800c,
        0x0130_0001,
        END,
    ];
    let global = decode(&global);
    spec = compute.clone();
    spec.addresses = true;
    let resources = plan(&global, &spec);
    spec.resources = vec![ResSpec::Global];
    compare_translation(&global, &resources, &spec, false, found);
    spec.gpu_res = 1;
    compare_translation(&global, &resources, &spec, false, found);
    spec.gpu_res = 0;
    spec.bindless = true;
    spec.addresses = false;
    compare_translation(&global, &resources, &spec, false, found);
    spec.addresses = true;
    spec.batched = true;
    let mut unbounded = resources.clone();
    unbounded.resources[0].proven_extent = None;
    compare_translation(&global, &unbounded, &spec, false, found);
    spec.bindless = false;
    spec.batched = false;
    for segment in [0, 1, 2, 3] {
        let load = 0xdc30_000c | segment << 14;
        let code = crate::decode_program(&[
            0xf408_0c00,
            0xfa00_0008,
            0x7e02_0280,
            load,
            0x0130_0001,
            END,
        ])
        .unwrap();
        compare_translation(&code, &plan(&code, &spec), &spec, false, found);
    }

    let depth = decode(&[0xf800_0081, 0, END]);
    for mode in [
        TestsDeclare::Nothing,
        TestsDeclare::EarlyFragmentTests,
        TestsDeclare::EarlyAndLateFragmentTests,
    ] {
        spec = ps_spec(&[]);
        spec.tests_declare = mode;
        compare_translation(&depth, &plan(&depth, &spec), &spec, false, found);
    }
    for location in 0..32 {
        spec = ps_spec(&[(location, false)]);
        spec.batched = true;
        compare_translation(&end, &empty_plan, &spec, false, found);
    }
    for mask in 0..16 {
        spec = ps_spec(&[(0, false)]);
        spec.barycentric = false;
        spec.ps_words.cyl_wrap = vec![mask];
        compare_translation(&end, &empty_plan, &spec, false, found);
    }
    let first = decode(&[0x7e10_0501, END]);
    for pad in [false, true] {
        spec = cs_spec([33, 1, 1]);
        spec.wave64 = false;
        spec.lane_identity = true;
        spec.lane_pad = pad;
        compare_translation(&first, &empty_plan, &spec, false, found);
    }
    spec = compute.clone();
    spec.sg_waves = true;
    compare_translation(&end, &empty_plan, &spec, false, found);

    // Sample classification shares the load's actual resource plan. The
    // store examples above have no implicit sampler or texture provenance.
    let sample = decode(&[0xf080_0108, 0, END]);
    for class in [
        NumClass::Float,
        NumClass::Sint,
        NumClass::Uint,
        NumClass::Any,
    ] {
        spec = ps_spec(&[]);
        spec.user_sgprs = 12;
        let resources = plan(&sample, &spec);
        spec.resources = vec![
            ResSpec::Image {
                dim: ImageDim::D2,
                class,
                depth: false
            };
            resources.resources.len()
        ];
        compare_translation(&sample, &resources, &spec, false, found);
    }
    let table = decode(&translate::tests::table_load_code());
    spec = compute.clone();
    spec.user_sgprs = 8;
    let resources = analysis::analyze_opts(&table, 8, 0, false);
    let table_index = resources
        .resources
        .iter()
        .position(|r| r.kind == ResKind::ImageTable)
        .unwrap();
    spec.resources = resources
        .resources
        .iter()
        .map(|r| match r.kind {
            ResKind::Global => ResSpec::Global,
            ResKind::ImageTable => ResSpec::Image {
                dim: ImageDim::D2,
                class: NumClass::Float,
                depth: false,
            },
            _ => ResSpec::Buffer {
                format: 0,
                dst_sel: 0xfac,
            },
        })
        .collect();
    let mut no_load = resources.clone();
    no_load.resources[table_index].table = None;
    for bindless in [false, true] {
        spec.bindless = bindless;
        spec.addresses = bindless;
        compare_translation(&table, &resources, &spec, false, found);
        compare_translation(&table, &no_load, &spec, false, found);
    }
    spec.resources[table_index] = ResSpec::Image {
        dim: ImageDim::D3OrD2,
        class: NumClass::Float,
        depth: false,
    };
    compare_translation(&table, &resources, &spec, false, found);
    spec.batched = true;
    compare_translation(&table, &resources, &spec, false, found);

    // MUBUF with v0 as the index is a vertex attribute. An additional
    // VGPR byte offset makes the same fetch take the dynamic texel path.
    let load = 0xe000_0000 | op(MUBUF, "buffer_load_format_xyzw") << 18 | 1 << 13;
    for offen in [0, 1 << 12] {
        let code = decode(&[load | offen, 5 | 4 << 8 | 128 << 24, END]);
        spec = compute.clone();
        spec.stage = Stage::Vertex;
        spec.user_sgprs = 4;
        let plan = plan(&code, &spec);
        spec.resources = vec![
            ResSpec::Buffer {
                format: translate::FORMAT_NATIVE,
                dst_sel: 0xfac
            };
            plan.resources.len()
        ];
        for limit in [0, 32] {
            spec.vertex_input_limit = Some(limit);
            compare_translation(&code, &plan, &spec, false, found);
        }
        spec.bindless = true;
        spec.addresses = true;
        compare_translation(&code, &plan, &spec, false, found);
    }

    let (code, plan, spec, body_pc) = translate::pops::tests::emission_fixture();
    compare_translation(&code, &plan, &spec, false, found);
    compare_translation(&code, &plan, &spec, true, found);
    let mut cached_load = plan.clone();
    cached_load.inst_load.insert(body_pc, 0);
    compare_translation(&code, &cached_load, &spec, true, found);
}

type Fixture = for<'code, 'rows> fn(&mut T<'code, FixtureHook<'rows>>) -> R<()>;

struct FixtureHook<'a> {
    rows: &'a mut Witnesses,
    run: Fixture,
}

impl EmissionHook for FixtureHook<'_> {
    const ACTIVE: bool = true;
    fn visit(&mut self, row: Visit) {
        self.rows.see(row);
    }
    fn before_body(tr: &mut T<'_, Self>) -> R<()> {
        (tr.emission.run)(tr)?;
        Err("private emitter fixture finished".into())
    }
}

fn emitter_fixtures(found: &mut Witnesses) {
    found.fixture = "emitter_fixtures";
    let code = decode(&[END]);
    let plan = Plan::default();
    let mut spec = cs_spec([64, 1, 1]);
    spec.batched = true;
    spec.sgpr_ubo = 3;
    for run in [
        builder_guards as Fixture,
        subgroup_guards,
        instruction_guards,
        helper_guards,
    ] {
        let result = translate::translate_emission(
            &code,
            &plan,
            &spec,
            SgFrame::Exact32,
            32,
            true,
            false,
            FixtureHook { rows: found, run },
        );
        assert_eq!(
            result.err().as_deref(),
            Some("private emitter fixture finished")
        );
    }
    spec.force_dispatcher = true;
    let result = translate::translate_emission(
        &code,
        &plan,
        &spec,
        SgFrame::Exact32,
        32,
        true,
        false,
        FixtureHook {
            rows: found,
            run: pops_dispatcher_guard,
        },
    );
    assert_eq!(
        result.err().as_deref(),
        Some("private emitter fixture finished")
    );
}

fn builder_guards(tr: &mut T<'_, FixtureHook<'_>>) -> R<()> {
    let f = tr.b.selected_function().unwrap();
    let bi = tr.b.selected_block().unwrap();
    let base = tr.sgpr_base.unwrap();
    tr.current_label()?;
    let label = tr.b.module_mut().functions[f].blocks[bi].label.take();
    assert!(tr.current_label().is_err());
    assert!(tr.counted_loop(1, &mut |_, _| Ok(())).is_err());
    tr.b.module_mut().functions[f].blocks[bi].label = label;
    let ub = tr.sgpr_ub.take();
    assert!(tr.sgpr_data_split(91).is_err());
    tr.sgpr_ub = ub;
    tr.sgpr_base = None;
    assert!(tr.sgpr_data_split(91).is_err());
    assert!(tr.sgpr_index(base).is_err());
    tr.sgpr_base = Some(base);
    tr.sgpr_index(base)?;
    ok_builder(tr.b.select_block(None))?;
    assert!(tr.sgpr_data(91).is_err());
    assert!(tr.current_label().is_err());
    assert!(tr.counted_loop(1, &mut |_, _| Ok(())).is_err());
    ok_builder(tr.b.select_function(None))?;
    assert!(tr.start_sgpr_hoist(base).is_err());
    ok_builder(tr.b.select_function(Some(f)))?;
    ok_builder(tr.b.select_block(Some(bi)))?;
    for mutation in ["missing function", "missing offset", "valid"] {
        tr.start_sgpr_hoist(base)?;
        tr.sgpr_data(91)?;
        let hoist = tr.sgpr_hoist.as_mut().unwrap();
        match mutation {
            "missing function" => hoist.func = usize::MAX,
            "missing offset" => hoist.after = u32::MAX,
            _ => (),
        }
        assert_eq!(tr.place_sgpr_hoist().is_ok(), mutation == "valid");
    }
    assert!(tr.attach_hoisted_reads(91, base, Vec::new()).is_err());
    tr.counted_loop(1, &mut |_, _| Ok(()))?;
    Ok(())
}

fn ok_builder<T>(result: Result<T, impl std::fmt::Debug>) -> R<T> {
    result.map_err(|err| format!("fixture builder: {err:?}"))
}

fn subgroup_guards(tr: &mut T<'_, FixtureHook<'_>>) -> R<()> {
    let zero = tr.u(0);
    let yes = tr.bool_c(true);
    tr.leader = None;
    assert!(tr.subgroup_leader().is_err());
    assert!(tr.leader_read(zero).is_err());
    tr.leader = Some(tr.pc_var);
    tr.subgroup_leader()?;
    tr.leader_read(zero)?;
    tr.vote = None;
    assert!(tr.wave_ballot(yes).is_err());
    assert!(tr.wave_any(yes).is_err());
    // A valid workgroup ballot needs all three emitter variables. Their IDs
    // stand in for actual storage in this private, never-executed module.
    tr.vote = Some(tr.pc_var);
    tr.vote_ctr = Some(tr.pc_var);
    tr.local_index = Some(tr.pc_var);
    tr.wave_ballot(yes)?;
    tr.wave_any(yes)?;
    tr.sampler_res.insert(0);
    assert!(tr.bindless_sampler_array(1, false).is_err());
    assert!(tr.sampler_var(1, false).is_err());
    tr.bindless_sampler_array(0, false)?;
    tr.samplers.clear();
    tr.sampler_var(0, false)?;
    let code = decode(&[0x7e10_0501, END]);
    tr.uniformity = crate::uniform::analyze(&code);
    for uniform in [true, false] {
        tr.uniformity.uniform[0] = uniform;
        tr.exchange_site(&code[0], "fixture shuffle");
        tr.lds_order(code[0].pc, false)?;
        tr.wave_read_first(&code[0], zero)?;
    }
    tr.warn("fixture warning".into());
    tr.warn("fixture warning".into());
    Ok(())
}

fn instruction_guards(tr: &mut T<'_, FixtureHook<'_>>) -> R<()> {
    let code = decode(&[sop1("s_mov_b32", 7, 128), END]);
    for strict in [false, true] {
        tr.strict_pops = strict;
        for source in 0..512 {
            assert_eq!(
                tr.operand(&code[0], source).is_err(),
                strict
                    && (source == crate::OP_POPS_EXITING_WAVE_ID
                        || reserved_operand(&code[0], source))
            );
        }
    }
    tr.lockstep = false;
    for opcode in 0..128 {
        let branch = crate::decode(&[0xbf80_0000 | opcode << 16], 0).unwrap();
        if branch.branch_target().is_some() {
            translate::branch_cond(tr, &branch, &[])?;
        }
    }
    let scc = decode(&[
        0xbf00_0000 | op(SOPC, "s_cmp_eq_u32") << 16 | 128 << 8 | 128,
        sopp("s_cbranch_scc0", 0),
        END,
    ]);
    tr.uniformity.divergent_branches.insert(scc[1].pc);
    tr.lockstep = true;
    tr.wave_masks = false;
    tr.vote = Some(tr.pc_var);
    tr.vote_ctr = Some(tr.pc_var);
    tr.local_index = Some(tr.pc_var);
    translate::branch_cond(tr, &scc[1], &scc[..1])?;
    translate::branch_cond(tr, &scc[1], &[])?;
    let structured = decode(&[sopp("s_branch", 0), END]);
    translate::emit_body::<false, false, false, _>(tr, &structured, &mut translate::Observer(|_| {}))?;
    Ok(())
}

fn helper_guards(tr: &mut T<'_, FixtureHook<'_>>) -> R<()> {
    for class in [
        NumClass::Float,
        NumClass::Sint,
        NumClass::Uint,
        NumClass::Any,
    ] {
        let ty = image_sample_type(class, &tr.t, 0, &mut tr.emission);
        assert_eq!(ty.is_ok(), class != NumClass::Any);
    }
    let allowed = Binding {
        kind: BindingKind::SgprData,
        binding: u32::MAX,
    };
    let excluded = Binding {
        kind: BindingKind::SgprUniform,
        binding: 0,
    };
    assert!(fixed_binding(&[allowed], &mut tr.emission).is_none());
    assert!(fixed_binding(&[excluded], &mut tr.emission).is_some());
    let mut plan = fmtplan::FormatPlan::default();
    assert!(texel_access(&plan, 0, &mut tr.emission).is_err());
    plan.texels.push(fmtplan::TexelAccess {
        pc: 0,
        res: 0,
        store: false,
        class: NumClass::Float,
        comps: 1,
        idxen: false,
        offset: 0,
        dynamic: false,
        own_format: None,
    });
    texel_access(&plan, 0, &mut tr.emission)?;
    for (rule, default, separators) in [
        (MASK_ENV, true, &[','][..]),
        (SG_WAVE_ENV, false, &[',', ';'][..]),
        (LOCKSTEP_ENV, false, &[',', ';'][..]),
    ] {
        assert_eq!(
            host_selection(rule, 64, None, default, separators, &mut tr.emission),
            default
        );
        assert!(host_selection(
            rule,
            64,
            Some("0,0x40"),
            default,
            separators,
            &mut tr.emission
        ));
        assert!(!host_selection(
            rule,
            64,
            Some("0,0x41"),
            default,
            separators,
            &mut tr.emission
        ));
    }
    Ok(())
}

fn pops_dispatcher_guard(tr: &mut T<'_, FixtureHook<'_>>) -> R<()> {
    let (code, _, spec, _) = translate::pops::tests::emission_fixture();
    tr.pops_region = translate::pops::prepare(&code, &spec)?;
    assert!(tr.pops_region.is_some());
    let control = decode(&[sopp("s_branch", 0), END]);
    assert_eq!(
        translate::emit_body::<false, false, false, _>(tr, &control, &mut translate::Observer(|_| {})).err().as_deref(),
        Some(translate::pops::WAIT_SEQUENCE)
    );
    Ok(())
}

fn append_fixtures(found: &mut Witnesses) {
    found.fixture = "append_fixtures";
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
    let and = [sop2("s_and_b64", 16, 126, 129)];
    let nop = [sopp("s_nop", 0)];
    let jump = [sopp("s_branch", 0)];
    let compute = cs_spec([64, 1, 1]);
    let mut run = |words: &[u32], spec: &Spec| {
        let code = decode(words);
        let strict = translate::subgroup_appends(&code, spec).err();
        let mut visit = ReportEmission(|row| found.see(row));
        let observed = translate::subgroup_appends_with(&code, spec, &mut visit).err();
        assert_eq!(strict, observed, "{words:x?}");
    };
    let make = |prefix: &[u32],
                election: &[u32],
                gap: &[u32],
                write_exec: u32,
                tail: &[u32],
                suffix: &[u32]| {
        [prefix, election, gap, &[write_exec], tail, suffix, &[END]].concat()
    };
    let plain = make(&ballot, &and, &[], exec, &tail, &[]);
    let by_index = make(&ballot, &compare, &[], exec, &tail, &[]);
    run(&plain, &compute);
    run(&by_index, &compute);
    run(&[END], &compute);
    run(&plain, &ps_spec(&[]));
    let mut wave32 = compute.clone();
    wave32.wave64 = false;
    run(&plain, &wave32);
    run(
        &make(&ballot, &and, &[], exec, &tail[..tail.len() - 2], &[]),
        &compute,
    );
    run(&make(&ballot, &and, &[], nop[0], &tail, &[]), &compute);
    run(
        &make(&ballot, &and, &[], sop1("s_mov_b64", 126, 129), &tail, &[]),
        &compute,
    );
    run(
        &make(&ballot, &and, &[], sop1("s_mov_b64", 126, 18), &tail, &[]),
        &compute,
    );
    run(
        &make(
            &ballot,
            &[sop1("s_mov_b64", 16, 129)],
            &[],
            exec,
            &tail,
            &[],
        ),
        &compute,
    );
    run(&make(&ballot, &and, &jump, exec, &tail, &[]), &compute);
    run(&make(&ballot, &compare, &jump, exec, &tail, &[]), &compute);
    run(
        &make(&[sop1("s_mov_b64", 2, 129)], &and, &[], exec, &tail, &[]),
        &compute,
    );
    run(
        &make(
            &[ballot.as_slice(), &jump].concat(),
            &and,
            &[],
            exec,
            &tail,
            &[],
        ),
        &compute,
    );
    run(
        &make(
            &ballot,
            &and,
            &[],
            exec,
            &tail,
            &[0xbf00_0000 | op(SOPC, "s_cmp_eq_u32") << 16 | 128 << 8 | 24],
        ),
        &compute,
    );
    let len = plain.len();
    let divergent = [
        0x7c00_0000 | op(VOPC, "v_cmp_eq_u32") << 17 | 128,
        sopp("s_cbranch_vccz", (len - 1) as u16),
    ];
    run(&[divergent.as_slice(), &plain].concat(), &compute);

    let mut spec = compute.clone();
    spec.user_sgprs = 8;
    spec.sg_appends = true;
    spec.resources = vec![ResSpec::Buffer {
        format: 0,
        dst_sel: 0xfac,
    }];
    for words in [&plain[..], &by_index[..], &[END][..]] {
        let code = decode(words);
        compare_translation(&code, &plan(&code, &spec), &spec, false, found);
    }
    spec.sg_appends = false;
    spec.lockstep_off = true;
    let code = decode(&by_index);
    compare_translation(&code, &plan(&code, &spec), &spec, false, found);
    let mut append_visited = false;
    let result = emission(
        &code,
        &plan(&code, &spec),
        &spec,
        SgFrame::Exact32,
        32,
        false,
        |row| {
            if let Verdict::NativeEmission(proof) = row.verdict {
                append_visited |= row.site == &APPEND_STAGE.site
                    && proof
                        .prerequisites()
                        .contains(&Some("subgroup append lowering is selected"));
            }
        },
    );
    assert!(result.is_ok() && append_visited);
}

#[test]
fn emission_witness_audit() {
    let expected: BTreeSet<_> = ["proof!(", "field!("]
        .into_iter()
        .flat_map(|marker| RULES.split(marker).skip(1))
        .filter_map(|declaration| {
            declaration
                .split('"')
                .nth(1)
                .filter(|id| id.starts_with("site."))
        })
        .collect();
    let catalogue: BTreeSet<_> = CATALOGUE
        .lines()
        .filter_map(|line| {
            let fields: Vec<_> = line.split('\t').collect();
            if !fields[0].starts_with("crates/rdna/src/translate/mod.rs::")
                || !expected.contains(fields[1])
            {
                return None;
            }
            assert_eq!(fields[5], "visitor", "{}", fields[1]);
            assert!(matches!(fields[3], "P" | "V"), "{}", fields[1]);
            assert!(!fields[4].is_empty(), "{}", fields[1]);
            Some(fields[1])
        })
        .collect();
    assert_eq!(expected.len(), 68);
    assert_eq!(catalogue, expected);
    let mut found = Witnesses::default();
    translation_fixtures(&mut found);
    emitter_fixtures(&mut found);
    append_fixtures(&mut found);
    let missing = found.missing(expected);
    assert!(
        missing.is_empty() && found.invalid.is_empty(),
        "missing native emission witnesses {missing:#?}; unmarked witnesses {:#?}",
        found.invalid
    );
}

#[test]
fn shadow_only_early_depth_witness_fails_the_production_audit() {
    let code = decode(&[0xf800_0081, 0, END]);
    let mut spec = ps_spec(&[]);
    spec.tests_declare = TestsDeclare::EarlyFragmentTests;
    let mut found = Witnesses::default();
    let mut shadow_branches = BTreeSet::new();
    emission_inputs(&code, EmissionInputs {
        stage: spec.stage, plan: None, spec: Some(&spec), wave64: None, local: None,
        pops_memory_model: false, prefix_only: false, spec_assumption: None,
    }, |row| {
        if row.site == &EARLY_DEPTH.site && let Verdict::NativeEmission(check) = row.verdict {
            assert!(!check.decision().is_production());
            assert!(check.prerequisites()[0].is_some());
            shadow_branches.insert(check.decision().pass);
        }
        found.see(row);
    });
    assert_eq!(shadow_branches, [false, true].into_iter().collect());
    let expected = BTreeSet::from([EARLY_DEPTH.site.id]);
    assert_eq!(found.missing(expected.clone()), [(EARLY_DEPTH.site.id, "pass and fail")]);

    let plan = plan(&code, &spec);
    compare_translation(&code, &plan, &spec, false, &mut found);
    assert_eq!(found.missing(expected.clone()), [(EARLY_DEPTH.site.id, "pass")]);
    spec.tests_declare = TestsDeclare::Nothing;
    compare_translation(&code, &plan, &spec, false, &mut found);
    assert!(found.missing(expected).is_empty());
}

#[test]
fn flat_segment_domain_preserves_the_legacy_decoder_and_refuses_three_natively() {
    let spec = cs_spec([32, 1, 1]);
    for (seg, enc) in [Enc::Flat, Enc::Scratch, Enc::Global, Enc::Global]
        .into_iter()
        .enumerate()
    {
        let words = [0xdc30_000c | (seg as u32) << 14, 0x0130_0001, END];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[0].enc, enc);
        let decoded = crate::decode_native_program(&words);
        let lowered = translate::translate_for_stage(
            &code,
            &Plan::default(),
            &spec,
            SgFrame::Exact32,
            32,
            false,
        );
        let mut prefix = Vec::new();
        crate::visit_native_program(&words, |inst| prefix.push(inst.pc)).unwrap();
        assert_eq!(prefix, [0, 8]);
        let mut rows = Vec::new();
        memory_segment(&code[0], |row| rows.push(row));
        let rule = rows
            .iter()
            .find(|row| row.site == &FLAT_RESERVED.site)
            .unwrap();
        let Verdict::NativeEmission(NativeEmission(
            NativeEmissionMode::Encodings {
                actual_pass,
                domain,
            },
            _,
            _,
        )) = rule.verdict
        else {
            panic!("{rule:?}")
        };
        assert_eq!(actual_pass, seg < 3);
        if seg == 3 {
            assert_eq!(
                decoded.unwrap_err().native_refusal(),
                Some(crate::FLAT_SEGMENT_RESERVED)
            );
            assert!(
                lowered
                    .err()
                    .unwrap()
                    .starts_with(crate::FLAT_SEGMENT_RESERVED)
            );
            assert_eq!((domain.applicable_bits, domain.pass_bits), (1, 0));
        } else {
            assert_eq!(decoded.unwrap()[0].enc, enc);
            let legacy = translate::translate(&code, &Plan::default(), &spec).unwrap();
            assert_eq!(legacy.spirv, lowered.unwrap().spirv);
            assert_eq!((domain.applicable_bits, domain.pass_bits), (7, 7));
        }
    }
}

#[test]
fn vintrp_op_attribute_and_move_selector_domains_are_independent() {
    let spec = ps_spec(&[]);
    for op in 0..4 {
        for attr in 0..64 {
            let words = [0xc800_0000 | (op << 16) | (attr << 10) | (1 << 18), END];
            let code = decode(&words);
            let actual = translate::translate_for_stage(
                &code,
                &Plan::default(),
                &spec,
                SgFrame::Exact32,
                32,
                false,
            );
            let expected = if op == 3 {
                Some(VINTRP_OP.site.refusal)
            } else if attr > 32 {
                Some(VINTRP_ATTR.site.refusal)
            } else {
                None
            };
            assert_eq!(
                actual
                    .as_ref()
                    .err()
                    .and_then(|e| e.split_whitespace().next()),
                expected,
                "op {op}, attr {attr}"
            );
        }
    }
    for src in 0..256 {
        let code = decode(&[0xc802_0000 | (1 << 18) | src, END]);
        let actual = translate::translate_for_stage(
            &code,
            &Plan::default(),
            &spec,
            SgFrame::Exact32,
            32,
            false,
        );
        assert_eq!(
            actual
                .as_ref()
                .err()
                .and_then(|e| e.split_whitespace().next()),
            (src & 3 == 3).then_some(VINTRP_MOV_SRC.site.refusal),
            "VSRC {src}"
        );
    }
}

#[test]
fn image_dmask_decodes_every_gather_and_atomic_encoding() {
    for (name, one_word, two_words) in [
        ("image_atomic_add", 1, 3),
        ("image_atomic_cmpswap", 3, 15),
        ("image_atomic_fcmpswap", 3, 15),
        ("image_gather4", 0, 0),
        ("image_gather4_c", 0, 0),
    ] {
        for mask in 0u32..16 {
            let opcode = op(crate::tables::MIMG, name);
            let code = decode(&[
                0xf000_0000 | (opcode & 127) << 18 | opcode >> 7 | mask << 8,
                0,
                END,
            ]);
            let mut rows = Vec::new();
            let result = image_dmask(&code[0], name, &mut ReportEmission(|row| rows.push(row)));
            let expected = if one_word == 0 {
                if mask.is_power_of_two() {
                    Ok(())
                } else {
                    Err(GATHER_DMASK.site.refusal)
                }
            } else if mask == one_word {
                Ok(())
            } else if mask == two_words {
                Err(ATOMIC_WIDTH.site.refusal)
            } else {
                Err(ATOMIC_DMASK.site.refusal)
            };
            assert_eq!(result, expected, "{name}, DMASK={mask:#x}");
            assert!(!rows.is_empty());
            if let Err(refusal) = expected {
                let spec = cs_spec([32, 1, 1]);
                let result = translate::translate_for_stage(
                    &code,
                    &Plan::default(),
                    &spec,
                    SgFrame::Exact32,
                    32,
                    false,
                );
                assert!(result.err().unwrap().starts_with(refusal));
            }
        }
    }
    for name in [
        "image_load",
        "image_load_mip",
        "image_store",
        "image_store_mip",
        "image_sample",
        "image_get_resinfo",
        "image_get_lod",
    ] {
        for mask in 0..16 {
            let opcode = op(crate::tables::MIMG, name);
            let code = decode(&[0xf000_0000 | opcode << 18 | mask << 8, 0, END]);
            let actual = image_dmask(&code[0], name, &mut NoEmissionVisits);
            assert_eq!(actual, Ok(()), "{name}, DMASK={mask:#x}");
        }
    }
}

#[test]
fn export_target_and_enable_domains_refuse_undefined_forms() {
    let spec = ps_spec(&[]);
    for target in 0..64 {
        for packed in [false, true] {
            for en in 0..16 {
                let code = decode(&[
                    0xf800_0000 | target << 4 | u32::from(packed) << 10 | en,
                    0,
                    END,
                ]);
                let expected = if !matches!(target, 0..=9 | 12..=16 | 20 | 32..=63) {
                    Err(EXP_TARGET.site.refusal)
                } else if packed && !matches!(en, 0 | 3 | 12 | 15) {
                    Err(EXP_COMPRESSED_EN.site.refusal)
                } else if en == 0 && target != 9 {
                    Err(EXP_EMPTY_EN.site.refusal)
                } else {
                    Ok(())
                };
                let actual = export_fields(&code[0], &mut ReportEmission(|_| {}));
                assert_eq!(
                    actual, expected,
                    "target {target}, COMPR={packed}, EN={en:#x}"
                );
            }
        }
    }
    for (word, refusal) in [
        (0xf800_00af, EXP_TARGET),
        (0xf800_0401, EXP_COMPRESSED_EN),
        (0xf800_0000, EXP_EMPTY_EN),
    ] {
        let code = decode(&[word, 0, END]);
        let actual = translate::translate_for_stage(
            &code,
            &Plan::default(),
            &spec,
            SgFrame::Exact32,
            32,
            false,
        );
        assert!(actual.err().unwrap().starts_with(refusal.site.refusal));
    }
}

#[test]
fn sdwa_checks_only_the_selectors_present_in_each_instruction_form() {
    let vop1 = 0x7e00_0200 | u32::from(crate::OP_SDWA);
    let vop2 = op(crate::tables::VOP2, "v_add_f32") << 25 | u32::from(crate::OP_SDWA);
    let vopc = 0x7c00_0000 | op(VOPC, "v_cmp_eq_u32") << 17 | u32::from(crate::OP_SDWA);
    let extension = 6 << 8 | 6 << 16 | 6 << 24;
    let spec = cs_spec([32, 1, 1]);
    for (word0, enc) in [(vop1, Enc::Vop1), (vop2, Enc::Vop2), (vopc, Enc::Vopc)] {
        for (rule, shift, width) in [
            (SDWA_DST_SEL, 8, 3),
            (SDWA_DST_U, 11, 2),
            (SDWA_SRC0_SEL, 16, 3),
            (SDWA_SRC1_SEL, 24, 3),
        ] {
            let reserved = (1 << width) - 1;
            let applicable = (enc != Enc::Vopc || shift >= 16) && (enc != Enc::Vop1 || shift != 24);
            for value in 0..=reserved {
                let word1 = (extension & !(reserved << shift)) | value << shift;
                let code = decode(&[word0, word1, END]);
                let expected = (applicable && value == reserved).then_some(rule.site.refusal);
                let result = translate::translate_for_stage(
                    &code,
                    &Plan::default(),
                    &spec,
                    SgFrame::Exact32,
                    32,
                    false,
                );
                assert_eq!(
                    result
                        .as_ref()
                        .err()
                        .and_then(|e| e.split_whitespace().next()),
                    expected,
                    "{enc:?} field {} value {value}",
                    rule.site.id
                );
            }
        }
    }
}

#[test]
fn graphics_and_compute_report_three_failures_behind_the_same_first_refusal() {
    let code = decode(&[
        0xf408_0c00,
        0xfa00_0008,
        0x7e02_0280,
        0xdc30_800c,
        0x0130_0001,
        END,
    ]);
    for mut spec in [cs_spec([32, 1, 1]), ps_spec(&[])] {
        spec.addresses = true;
        spec.resources = vec![ResSpec::Global];
        let mut plan = plan(&code, &spec);
        assert_eq!(plan.resources[0].kind, ResKind::Global);
        plan.resources[0].proven_extent = None;
        let mut witness = Witnesses::default();
        compare_translation(&code, &plan, &spec, false, &mut witness);

        spec.bindless = true;
        spec.batched = true;
        spec.gpu_res = 1;
        let mut rows = Vec::new();
        let result = emission(&code, &plan, &spec, SgFrame::Exact32, 32, false, |row| {
            rows.push(row)
        });
        assert_eq!(
            result.err().as_deref(),
            Some("GPU-resolved resource 0 is not a read-only buffer")
        );
        for proof in [RESOLVED_RESOURCE, RING_BATCHED, FIXED_BATCHED] {
            let checked = rows
                .iter()
                .find_map(|row| match row.verdict {
                    Verdict::NativeEmission(check)
                        if row.site == &proof.site
                            && matches!(
                                check.mode(),
                                NativeEmissionMode::AssumeProof { pass: false, .. }
                            ) =>
                    {
                        Some(check)
                    }
                    _ => None,
                })
                .unwrap_or_else(|| {
                    panic!(
                        "{proof_name} missing for {stage:?}",
                        proof_name = proof.site.refusal,
                        stage = spec.stage
                    )
                });
            assert_eq!(
                checked.prerequisites()[0].is_some(),
                proof.site != RESOLVED_RESOURCE.site
            );
        }
    }
}

#[test]
fn shadow_fixed_binding_reaches_both_deciding_branches_behind_preflight() {
    let code = decode(&[END]);
    let global = decode(&[
        0xf408_0c00,
        0xfa00_0008,
        0x7e02_0280,
        0xdc30_800c,
        0x0130_0001,
        END,
    ]);
    let mut spec = cs_spec([32, 1, 1]);
    let plan = plan(&global, &spec);
    assert_eq!(plan.resources[0].kind, ResKind::Global);
    spec.resources.push(ResSpec::Global);
    spec.bindless = true;
    for addresses in [false, true] {
        spec.addresses = addresses;
        spec.gpu_res = u64::from(addresses);
        let mut rows = Vec::new();
        let strict =
            translate::translate_for_stage(&code, &plan, &spec, SgFrame::Exact32, 32, false);
        let observed = emission(&code, &plan, &spec, SgFrame::Exact32, 32, false, |row| {
            rows.push(row)
        });
        assert!(strict.is_err());
        assert_eq!(observed.err(), strict.err());
        assert!(rows.iter().any(|row| {
            row.site == &FIXED_BINDINGS.site
                && matches!(row.verdict, Verdict::NativeEmission(proof)
                    if proof.decision() == NativeDecision::new(FIXED_BINDINGS.site.id, addresses, true)
                    && proof.prerequisites().contains(&Some(shadow::AFTER_REFUSAL)))
        }), "{addresses}: {rows:?}");
    }
}

#[test]
fn shadow_restarts_past_a_refused_instruction_and_uses_native_hoist_state() {
    let bad = decode(&[sop1("s_mov_b32", 0, 170), 0xc803_0000, 0x7e10_0501, END]);
    let mut compute = cs_spec([64, 1, 1]);
    compute.user_sgprs = 4;
    compute.batched = true;
    compute.sgpr_ubo = 3;
    let plan = plan(&bad, &compute);
    let mut rows = Vec::new();
    let native = translate::translate_for_stage(&bad, &plan, &compute, SgFrame::Exact32, 32, false);
    let checked = emission(&bad, &plan, &compute, SgFrame::Exact32, 32, false, |row| {
        rows.push(row)
    });
    assert!(native.is_err());
    assert_eq!(checked.err(), native.err());
    for rule in [
        SGPR_HOIST_FUNCTION,
        SGPR_LOAD_BLOCK,
        SGPR_HOIST_TABLE,
        SGPR_ENTRY_BLOCK,
        SGPR_ENTRY_OFFSET,
    ] {
        assert!(
            rows.iter()
                .any(|row| matches!(row.verdict, Verdict::NativeEmission(proof)
            if proof.decision().predicate == rule.site.id && proof.decision().pass)),
            "{}: {rows:?}",
            rule.site.id
        );
    }
    assert!(
        rows.iter()
            .any(|row| matches!(row.verdict, Verdict::NativeEmission(proof)
        if proof.decision() == NativeDecision::new(SGPR_ENTRY_OFFSET.site.id, true, true)
        && proof.prerequisites().contains(&Some(shadow::AFTER_REFUSAL))))
    );

    let good = decode(&[sop1("s_mov_b32", 0, 128), 0x7e10_0501, END]);
    let mut witnesses = Witnesses::default();
    compare_translation(
        &good,
        &analysis::analyze(&good, 4, 0),
        &compute,
        false,
        &mut witnesses,
    );
}

#[test]
fn shadow_writer_partitions_visit_the_same_fixed_and_subgroup_predicates() {
    struct MissingDeclarations<'a>(&'a mut Vec<Visit>);
    impl EmissionHook for MissingDeclarations<'_> {
        const ACTIVE: bool = true;
        fn visit(&mut self, row: Visit) {
            self.0.push(row);
        }
        fn builder_inputs_missing(&self) -> bool {
            true
        }
    }
    let mut rows = Vec::new();
    let permitted = Binding {
        binding: 0,
        kind: BindingKind::Address(0),
    };
    shadow_fixed_bindings(&[permitted], &mut MissingDeclarations(&mut rows));
    shadow_partial_subgroup(true, false, &mut MissingDeclarations(&mut rows));
    for rule in [FIXED_BINDINGS, PARTIAL_SUBGROUP] {
        for pass in [true, false] {
            assert!(
                rows.iter()
                    .any(|row| matches!(row.verdict, Verdict::NativeEmission(proof)
                if proof.decision() == NativeDecision::new(rule.site.id, pass, true)
                && proof.prerequisites()[0].is_some())),
                "{} {pass}: {rows:?}",
                rule.site.id
            );
        }
    }
    // If either known operand already decides the subgroup predicate, no
    // hypothetical capability is needed. Exercise the entire Boolean domain.
    for unproven in [false, true] {
        for uses_subgroup in [false, true] {
            let mut direct = Vec::new();
            let mut hook = ReportEmission(|row| direct.push(row));
            assert_eq!(
                partial_subgroup(unproven, uses_subgroup, &mut hook),
                unproven && uses_subgroup
            );
            assert!(matches!(direct[0].verdict, Verdict::NativeEmission(proof)
                if proof.decision() == NativeDecision::new(PARTIAL_SUBGROUP.site.id, !(unproven && uses_subgroup), false)
                && proof.prerequisites()[0].is_none()));
        }
    }
}
