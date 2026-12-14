//! The game's own tessellation programs through the tessellation route's translators (rows COVVGT-0007, 0008, 0012): the domain program as a Vulkan
//! tessellation evaluation stage and the hull program, joined with a made-up first stage, as the hull pass. Research and exam only: it reads the game's
//! files, so it is ignored and runs by hand (`DS_R4_GAME` names the game folder, as `r4_probe` does). It prints `COVVGT3T` lines.

use super::*;
use rdna::translate::{tess, translate_for_stage, SgFrame, Stage as TStage};
use std::path::PathBuf;

/// `SPI_SHADER_PGM_RSRC2_GS` and `SPI_SHADER_PGM_RSRC2_HS` OC_LDS_EN (bits 18 and 7, `gfx103.json`); the HS pairs of the object (SH index 0x10B RSRC2, 0x10A RSRC1).
const GS_OC_LDS_EN: u32 = 1 << 18;
const HS_RSRC2_PAIR: u32 = 0x10B;
const HS_RSRC1_PAIR: u32 = 0x10A;
const S_SETPC_B64_S6: u32 = 0xBE80_2006;

fn bundles(dir: &Path, each: &mut dyn FnMut(&[u8])) {
    let Ok(read) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = read.filter_map(Result::ok).collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        if entry.file_type().is_ok_and(|t| t.is_dir()) {
            bundles(&path, each);
        } else if path.extension().is_some_and(|x| x == "csdr") && !path.file_stem().is_some_and(|s| s.to_string_lossy().ends_with("_trinity")) {
            if let Ok(bytes) = std::fs::read(&path) {
                each(&bytes);
            }
        }
    }
}

fn pair_value(object: &[u8], count_at: usize, field: usize, reg: u32) -> Option<u32> {
    let count = usize::from(object[count_at]);
    let at = section(object, field, 8 * count).ok()?;
    object[at].chunks_exact(8).find(|p| rd32(p, 0) == Some(reg)).map(|p| rd32(p, 4).unwrap())
}

fn words(code: &[u8]) -> Vec<u32> {
    code.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect()
}

#[test]
#[ignore = "reads the game's files, named by DS_R4_GAME"]
fn covvgt3t_real_tess_programs_translate() {
    let game = PathBuf::from(std::env::var("DS_R4_GAME").expect("DS_R4_GAME"));
    let (mut domain, mut hull): (Vec<RawStage>, Vec<RawStage>) = (Vec::new(), Vec::new());
    bundles(&game, &mut |bytes| {
        let Ok(stages) = read_bundle(bytes) else { return };
        for raw in stages {
            if raw.object.len() < 0x60 {
                continue;
            }
            match (raw.kind, raw.object[0x5a]) {
                (BUNDLE_VERTEX, 2) if pair_value(&raw.object, 0x5c, 0x20, GS_RSRC2_PAIR).is_some_and(|v| v & GS_OC_LDS_EN != 0) => domain.push(raw),
                (3, 7) => hull.push(raw),
                _ => {}
            }
        }
    });
    println!("COVVGT3T domain programs (object stage 2 with OC_LDS_EN) {} hull programs (object stage 7) {}", domain.len(), hull.len());
    assert_eq!((domain.len() > 0, hull.len() > 0), (true, true), "the game ships both halves of its tessellation set");
    let device = crate::gpu::native_frame::stagedecode::DeviceFacts::default();

    // (The domain program as the evaluation stage is proven in `covvgt4t_real_tess_set_draws_its_triangle`, through `build_program` with the store's own resource specs.)

    // The hull program joined with a made-up first stage that does nothing and jumps to s[6:7] (the game ships no first stage, `covvgt3t` plan section 0).
    let mut hulled = 0;
    for raw in &hull {
        let hs = words(&raw.code);
        let joined = tess::join_ls_hs(&[S_SETPC_B64_S6], &hs, 0).expect("the made-up first stage joins");
        let insts = rdna::decode_native_program(&joined).expect("decodes");
        let rsrc2 = pair_value(&raw.object, 0x5c, 0x20, HS_RSRC2_PAIR).expect("RSRC2_HS pair");
        let rsrc1 = pair_value(&raw.object, 0x5c, 0x20, HS_RSRC1_PAIR).expect("RSRC1_HS pair");
        let user = ((rsrc2 >> 1 & 0x1F) | (rsrc2 >> 27 & 1) << 5) as u16;
        let config = tess::ls_hs_config(pair_value(&raw.object, 0x5b, 0x18, 0x2D6).expect("VGT_LS_HS_CONFIG pair")).expect("the game's config");
        let threads = (config.patches * config.input_cp.max(config.output_cp)).max(1);
        let mut spec = crate::gpu::native_frame::stagedecode::common_spec_of(&device, TStage::Compute);
        spec.user_base = 0;
        spec.user_sgprs = tess::HULL_PREFIX_DWORDS as u16 + user + tess::HULL_BLOCK_DWORDS as u16;
        spec.cs_local_size = [threads, 1, 1];
        spec.wave64 = true;
        spec.cs_rsrc2 = tess::RSRC2_HULL | (rsrc2 >> 18 & 0x1FF) << 15;
        let plan = rdna::analysis::analyze_native(&insts, spec.user_sgprs, 0, &rdna::analysis::Seeds { tid_max: [Some(threads - 1), None, None], hull_user: Some(user as u8), rings: [None; 2], front_vgpr: None });
        let result = translate_for_stage(&insts, &plan, &spec, SgFrame::Exact32, 32, false);
        match &result {
            Ok(out) => {
                hulled += 1;
                let m = rspirv::dr::load_words(&out.spirv).expect("the module parses");
                let workgroup = m.types_global_values.iter().filter(|i| i.class.opcode == rspirv::spirv::Op::Variable && matches!(i.operands[0], rspirv::dr::Operand::StorageClass(rspirv::spirv::StorageClass::Workgroup))).count();
                println!("COVVGT3T hull program: translated, {} words, {} workgroup variables, user {user}, rsrc1 {rsrc1:#x} rsrc2 {rsrc2:#x}, threads {threads}, resources {}", out.spirv.len(), workgroup, plan.resources.len());
            }
            Err(why) => println!("COVVGT3T hull program: refused {why}; user {user}, rsrc1 {rsrc1:#x}, rsrc2 {rsrc2:#x}, resources {}, errors {:?}", plan.resources.len(), plan.errors),
        }
    }
    println!("COVVGT3T translated: hull {hulled} of {}", hull.len());
}

/// The second pass (`covvgt4t`): the game's whole tessellation set through the route's own admission and builders. It proves (1) the game ships no first
/// stage (no program of any file has `s_setpc_b64`), so the route takes the first stage from the draw; (2) the domain program is stored as the tessellation
/// evaluation form by `build_program` with the store's own resource specs (`Entry::of` seeds: its ring accesses name no resource), with no
/// `layout_fixed_unsupported`; (3) the hull program joined with a made-up first stage translates as the hull pass under the engine's ring seeds, its ring
/// reaches are proven, and its ring plan is made; and prints each result as a `COVVGT4T` line. Ignored: it reads the game's files (`DS_R4_GAME`).
#[test]
#[ignore = "reads the game's files, named by DS_R4_GAME"]
fn covvgt4t_real_tess_set_draws_its_triangle() {
    use crate::gpu::native_frame::hull;
    // The whole-game set holds bindless programs (`tool::set_bindless_records`): the evaluation stage's layout is the fixed one.
    super::super::tool::set_bindless_records(true);
    let game = PathBuf::from(std::env::var("DS_R4_GAME").expect("DS_R4_GAME"));
    let (mut domain, mut hulls): (Vec<RawStage>, Vec<RawStage>) = (Vec::new(), Vec::new());
    let (mut programs, mut with_setpc, mut undecoded) = (0u32, 0u32, 0u32);
    // The store census of the lane-range rules `covvgt4td` adds: programs with an SDWA VOP1/VOP2/VOPC instruction that selects a byte or word of a source
    // without SEXT (RDNA2 ISA 13.3.7: SRC0_SEL [18:16], SEXT [19], SRC1_SEL [26:24], SEXT [27]; sel 0..=5), and of those the ones with a global, buffer
    // or typed-buffer access: the most programs whose plans the liveness and the unknown-source select rules can change.
    let (mut sdwa_select, mut sdwa_select_addr) = (0u32, 0u32);
    bundles(&game, &mut |bytes| {
        let Ok(stages) = read_bundle(bytes) else { return };
        for raw in stages {
            programs += 1;
            match rdna::decode_program(&words(&raw.code)) {
                Ok(insts) => {
                    with_setpc += u32::from(insts.iter().any(|i| i.base_name() == Some("s_setpc_b64")));
                    let selects = insts.iter().any(|i| match i.ext {
                        rdna::Ext::Sdwa(d) if matches!(i.enc, rdna::Enc::Vop1 | rdna::Enc::Vop2 | rdna::Enc::Vopc) => {
                            let two = i.enc != rdna::Enc::Vop1;
                            (rdna::bits(d, 16, 3) <= 5 && rdna::bits(d, 19, 1) == 0) || (two && rdna::bits(d, 24, 3) <= 5 && rdna::bits(d, 27, 1) == 0)
                        }
                        _ => false,
                    });
                    if selects {
                        sdwa_select += 1;
                        sdwa_select_addr += u32::from(insts.iter().any(|i| matches!(i.enc, rdna::Enc::Global | rdna::Enc::Mubuf | rdna::Enc::Mtbuf)));
                    }
                }
                Err(_) => undecoded += 1,
            }
            if raw.object.len() < 0x60 {
                continue;
            }
            match (raw.kind, raw.object[0x5a]) {
                (BUNDLE_VERTEX, 2) if pair_value(&raw.object, 0x5c, 0x20, GS_RSRC2_PAIR).is_some_and(|v| v & GS_OC_LDS_EN != 0) => domain.push(raw),
                (3, 7) => hulls.push(raw),
                _ => {}
            }
        }
    });
    println!("COVVGT4TD census: {sdwa_select} sdwa-select programs, {sdwa_select_addr} with an address, of {programs} programs");
    println!("COVVGT4T first-stage scan: {programs} programs, {with_setpc} with s_setpc_b64, {undecoded} not decoded; domain {} hull {}", domain.len(), hulls.len());
    assert_eq!(with_setpc, 0, "the game ships no first-stage program (every first stage ends in s_setpc_b64)");
    assert!(!domain.is_empty() && !hulls.is_empty());
    let device = crate::gpu::native_frame::stagedecode::DeviceFacts::default();

    // (2) The domain program through the store's own builder.
    let mut stored = 0;
    for raw in &domain {
        let stage = Arc::new(Stage::from_raw(raw).expect("the stage parses"));
        let entry = Entry::of(stage);
        assert!(entry.stage.view.domain, "an OC_LDS_EN vertex object is a domain program");
        println!("COVVGT4T domain facts: plan_error {:?} resources {} refusal {:?}", entry.facts.plan_error, entry.facts.kinds.len(), entry.refusal());
        let resources = entry.resources.as_ref().expect("the store's resource specs are listed");
        assert_eq!(entry.forms, vec![None], "one form, no instance slot");
        for vr in resources {
            let (program, named) = build_program(&device, crate::gpu::native_frame::stagedecode::push_fits, &entry, None, vr, None, None).expect("the store builds the program");
            let spec = program.vs.key_spec().expect("the stored spec");
            assert_eq!(spec.stage, TStage::TessEval, "the stored form is the tessellation evaluation stage");
            println!("COVVGT4T domain program stored: stage {:?}, user_sgprs {}, resources {}, refusal {:?}", spec.stage, spec.user_sgprs, vr.len(), named);
            assert!(named.is_none_or(|n| n != "layout_fixed_unsupported"), "no layout_fixed_unsupported: {named:?}");
            assert_eq!(named, None, "the domain program translates as the evaluation stage under the store's resource specs");
            stored += 1;
        }
    }

    // (3) The hull program with a made-up first stage, as `hull_of` builds the pass.
    let mut planned = 0;
    for raw in &hulls {
        let rsrc2 = pair_value(&raw.object, 0x5c, 0x20, HS_RSRC2_PAIR).expect("RSRC2_HS pair");
        let rsrc1 = pair_value(&raw.object, 0x5c, 0x20, HS_RSRC1_PAIR).expect("RSRC1_HS pair");
        let config = tess::ls_hs_config(pair_value(&raw.object, 0x5b, 0x18, 0x2D6).expect("VGT_LS_HS_CONFIG pair")).expect("the game's config");
        let hs = words(&raw.code);
        let input = hull::HullIn { ls: &[S_SETPC_B64_S6], hs: &hs, hs_rsrc1: rsrc1, hs_rsrc2: rsrc2, config, wave32: false };
        let pass = hull::hull_of(&device, 1024, &input).expect("the game's hull program joins with a made-up first stage");
        let insts = rdna::decode_native_program(&pass.code).expect("decodes");
        let plan = rdna::analysis::analyze_native(&insts, pass.spec.user_sgprs, 0, &rdna::translate::spec_seeds(&pass.spec));
        let reaches = tess::ring_reaches(&plan);
        let rings = reaches.and_then(|[oc, tf]| tess::ring_plan(config, tess::Domain::Triangles, oc, tf));
        println!("COVVGT4T hull program: user {}, threads {}, resources {}, ring accesses {}, errors {:?}, reaches {reaches:?}, rings {rings:?}", pass.user, pass.threads, plan.resources.len(), plan.rings.len(), plan.errors);
        let result = translate_for_stage(&insts, &plan, &pass.spec, SgFrame::Exact32, 32, false);
        match &result {
            Ok(out) => {
                planned += 1;
                println!("COVVGT4T hull program translated: {} words, buffers only {}", out.spirv.len(), hull::buffers_only(&plan));
            }
            Err(why) => println!("COVVGT4T hull program refused: {why}"),
        }
    }
    println!("COVVGT4T tess set: domain stored {stored}, hull passes translated {planned} of {}", hulls.len());

    // (4) The draw: the game's hull and domain programs with a test first stage, through the lane's shipping recording on the device (`run_shipping_route`). The first stage is a TEST INPUT only
    // (the game ships none): it writes three control points, one per vertex id, into the LDS where the hull program reads them (`rel_patch * 48 + cp * 16`).
    use crate::gpu::native_frame::tess_draw_device_tests as gpu;
    let Some(c) = gpu::device() else { return };
    let (dom, hull_raw) = (&domain[0], &hulls[0]);
    let rsrc2 = pair_value(&hull_raw.object, 0x5c, 0x20, HS_RSRC2_PAIR).expect("RSRC2_HS pair");
    let rsrc1 = pair_value(&hull_raw.object, 0x5c, 0x20, HS_RSRC1_PAIR).expect("RSRC1_HS pair");
    let config = tess::ls_hs_config(pair_value(&hull_raw.object, 0x5b, 0x18, 0x2D6).expect("VGT_LS_HS_CONFIG pair")).expect("the game's config");
    let modes = tess::tf_modes(pair_value(&hull_raw.object, 0x5b, 0x18, 0x2DB).expect("VGT_TF_PARAM pair")).expect("the game's tessellation modes");
    let form = crate::gpu::native_frame::draw::tess_form::TessForm { modes, config, hos_min: 1.0, hos_max: 64.0, hull_wave32: false };
    let hs = words(&hull_raw.code);
    let ls = test_first_stage();
    let input = hull::HullIn { ls: &ls, hs: &hs, hs_rsrc1: rsrc1, hs_rsrc2: rsrc2, config, wave32: false };
    let pass = hull::hull_of(&device, c.limits.max_compute_work_group_invocations, &input).expect("the hull pass");
    let insts = rdna::decode_native_program(&pass.code).expect("decodes");
    let hull_plan = rdna::analysis::analyze_native(&insts, pass.spec.user_sgprs, 0, &rdna::translate::spec_seeds(&pass.spec));
    let hull_out = rdna::translate::translate(&insts, &hull_plan, &pass.spec).expect("the hull pass translates");
    // The domain program as the evaluation stage, under the store's own form.
    let view = ObjectView::parse(BUNDLE_VERTEX, &dom.object, &dom.code).expect("the object parses");
    let dws = words(&dom.code);
    let dinsts = rdna::decode_native_program(&dws).expect("decodes");
    let mut spec = crate::gpu::native_frame::stagedecode::file_tess_eval_spec(&device, view.user_sgprs, view.trap_present, false);
    spec.bindless = true;
    spec.addresses = true;
    spec.sgpr_pc = Some(rdna::translate::sgpr_pc_offset(TStage::TessEval));
    let dplan = rdna::analysis::analyze_native(&dinsts, spec.user_sgprs, spec.user_base, &rdna::translate::spec_seeds(&spec));
    for (pc, a) in &dplan.rings {
        if let Some(i) = dinsts.iter().find(|i| i.pc == *pc) { println!("COVVGT4TD domain ring access pc {pc}: ring {} store {} dwords {}: {}", a.ring, a.store, a.dwords, rdna::disasm(i)); }
    }
    for i in &dinsts { println!("COVVGT4TD domain pass {}", rdna::disasm(i)); }
    println!("COVVGT4TD domain ring reach {:?} unproven {:?} refusal {:?}", dplan.ring_reach, dplan.ring_unproven, dplan.ring_refusal);
    let tes_out = rdna::translate::translate(&dinsts, &dplan, &spec).expect("the domain program translates as the evaluation stage");
    let tes_sgpr = vec![0u32; rdna::translate::sgpr_data_dwords_bindless(&dplan) as usize + 64];
    for (pc, a) in &hull_plan.rings {
        if let Some(i) = insts.iter().find(|i| i.pc == *pc) { println!("COVVGT4T hull ring access pc {pc}: ring {} store {} dwords {}: {}", a.ring, a.store, a.dwords, rdna::disasm(i)); }
    }
    for i in &insts { println!("COVVGT4T hull pass {}", rdna::disasm(i)); }
    println!("COVVGT4T hull ring reach {:?} unproven {:?} refusal {:?}", hull_plan.ring_reach, hull_plan.ring_unproven, hull_plan.ring_refusal);
    let [h_oc, h_tf] = tess::ring_reaches(&hull_plan).expect("hull reaches");
    let [d_oc, _] = tess::ring_reaches(&dplan).expect("domain reach");
    let rings = tess::ring_plan(config, modes.domain, h_oc.max(d_oc), h_tf).expect("the ring plan");
    println!("COVVGT4T draw: hull reaches {h_oc} {h_tf}, domain reach {d_oc}, rings {rings:?}, local {} groups of {} patches", pass.local, config.patches);
    let route = gpu::RouteIn {
        hull: &pass, hull_spirv: &hull_out.spirv, hull_plan: &hull_plan, hull_user: &vec![0u32; pass.user as usize], tes_spirv: &tes_out.spirv, tes_sgpr: &tes_sgpr, form, rings,
        count: config.input_cp, instances: 1,
    };
    let (rgba, log) = gpu::run_shipping_route(c, &route).expect("the route draws");
    println!("COVVGT4T draw log: {log:?}");
    let want = gpu::reference(c, [[-0.8, -0.8, 0.0, 1.0], [0.0, -0.4, 0.0, 1.0], [0.8, 0.8, 0.0, 1.0]]);
    let (got_px, want_px) = (gpu::covered(&rgba), gpu::covered(&want));
    println!("COVVGT4T draw pixels: route {got_px} reference {want_px}, equal {}", rgba == want);
    assert!(want_px > 100, "the reference triangle covers pixels");
    assert_eq!(rgba, want, "the route's triangle is the reference triangle, pixel for pixel");
}

/// The test first stage (a TEST INPUT, never in the shipping path): vertex `t` of the group writes `(0.8 f - 0.8, 0.4 f * f - 0.8, 0, 1)` with `f` its vertex id as
/// a float, at the LDS byte `RelAutoIndex * 16` (`rel_patch * 48 + cp * 16` for 3 control points), then jumps to the hull program through s[6:7].
fn test_first_stage() -> Vec<u32> {
    let op = |table: rdna::tables::Table, name: &str| table.iter().find(|(_, x)| x.split('/').next() == Some(name)).unwrap_or_else(|| panic!("no op {name}")).0 as u32;
    let vop1 = |name: &str, vdst: u32, src: u32| 0x7E00_0000 | vdst << 17 | op(rdna::tables::VOP1, name) << 9 | src;
    let vop2 = |name: &str, vdst: u32, src0: u32, vsrc1: u32| op(rdna::tables::VOP2, name) << 25 | vdst << 17 | vsrc1 << 9 | src0;
    let lit = |v: f32| v.to_bits();
    let v = |r: u32| 256 + r;
    let ds_write_b128 = op(rdna::tables::DS, "ds_write_b128");
    vec![
        vop1("v_cvt_f32_u32", 5, v(2)),
        vop2("v_mul_f32", 6, 255, 5), lit(0.8),
        vop2("v_add_f32", 6, 255, 6), lit(-0.8),
        vop2("v_mul_f32", 7, v(5), 5),
        vop2("v_mul_f32", 7, 255, 7), lit(0.4),
        vop2("v_add_f32", 7, 255, 7), lit(-0.8),
        vop1("v_mov_b32", 8, 128),
        vop1("v_mov_b32", 9, 242),
        vop2("v_lshlrev_b32", 10, 128 + 4, 3),
        0x36 << 26 | ds_write_b128 << 18, 10 | 6 << 8,
        0xBF8C_0000,
        S_SETPC_B64_S6,
    ]
}
