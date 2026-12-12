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

    // The domain program as a tessellation evaluation stage (the one form of the program: the vertex form's spec with the stage changed).
    let mut translated = 0;
    for raw in &domain {
        let view = ObjectView::parse(BUNDLE_VERTEX, &raw.object, &raw.code).expect("the object parses as a vertex object");
        let ws = words(&raw.code);
        let insts = rdna::decode_native_program(&ws).expect("decodes");
        let mut spec = crate::gpu::native_frame::stagedecode::file_tess_eval_spec(&device, view.user_sgprs, view.trap_present, false);
        spec.bindless = true;
        spec.sgpr_pc = Some(rdna::translate::sgpr_pc_offset(TStage::TessEval));
        let plan = rdna::analysis::analyze_native(&insts, spec.user_sgprs, spec.user_base, &Default::default());
        let result = translate_for_stage(&insts, &plan, &spec, SgFrame::Exact32, 32, false);
        match &result {
            Ok(out) => {
                translated += 1;
                let m = rspirv::dr::load_words(&out.spirv).expect("the module parses");
                let model = m.entry_points[0].operands[0].clone();
                println!("COVVGT3T domain program: translated, {} words, entry {model:?}, user_sgprs {}, resources {}", out.spirv.len(), spec.user_sgprs, plan.resources.len());
            }
            Err(why) => println!("COVVGT3T domain program: refused {why}"),
        }
        // The vertex form of the same program (the stored form today) translates as it did.
        let mut vertex = spec.clone();
        vertex.stage = TStage::Vertex;
        println!("COVVGT3T domain program as vertex: {}", translate_for_stage(&insts, &plan, &vertex, SgFrame::Exact32, 32, false).map(|o| format!("{} words", o.spirv.len())).unwrap_or_else(|e| format!("refused {e}")));
    }

    // The hull program joined with a made-up first stage that does nothing and jumps to s[6:7] (the game ships no first stage, `covvgt3t` plan section 0).
    let mut hulled = 0;
    for raw in &hull {
        let hs = words(&raw.code);
        let joined = tess::join_ls_hs(&[S_SETPC_B64_S6], &hs).expect("the made-up first stage joins");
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
        let plan = rdna::analysis::analyze_native(&insts, spec.user_sgprs, 0, &rdna::analysis::Seeds { tid_max: [Some(threads - 1), None, None], hull_user: Some(user as u8) });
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
    println!("COVVGT3T translated: domain {translated} of {}, hull {hulled} of {}", domain.len(), hull.len());
}
