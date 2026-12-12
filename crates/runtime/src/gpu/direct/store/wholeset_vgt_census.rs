//! The whole-game census of the pre-raster stage sets (`VGT_SHADER_STAGES_EN`'s LS, HS, GS, DYNAMIC_HS, GS_FAST_LAUNCH and `VGT_GS_INSTANCE_CNT` rows
//! of the coverage list): which programs the game's own shader files hold for tessellation, geometry, GS instancing and mesh launch. Research only:
//! it reads the game's files, so it is ignored and runs by hand (`DS_R4_GAME` names the game folder, as `r4_probe` does).

use super::*;
use std::collections::{BTreeMap, BTreeSet};

/// Context register indices (`(byte address - 0x28000) / 4`) the census tallies: VGT_GS_INSTANCE_CNT 0x28B90, VGT_GS_MAX_VERT_OUT 0x28B38,
/// VGT_TF_PARAM 0x28B6C, VGT_LS_HS_CONFIG 0x28B58.
const CONTEXT_REGISTERS: [(u32, &str); 4] = [(0x2E4, "VGT_GS_INSTANCE_CNT"), (0x2CE, "VGT_GS_MAX_VERT_OUT"), (0x2DB, "VGT_TF_PARAM"), (0x2D6, "VGT_LS_HS_CONFIG")];
/// SPI_SHADER_PGM_RSRC2_GS (SH pair 0x8b) and its OC_LDS_EN field (AMD `gc_10_3_0_sh_mask.h`: bit 18).
const OC_LDS_EN: u32 = 0x0004_0000;

fn walk(dir: &Path, each: &mut dyn FnMut(&Path, &[u8])) {
    let Ok(read) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = read.filter_map(Result::ok).collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        if entry.file_type().is_ok_and(|t| t.is_dir()) {
            walk(&path, each);
        } else if path.extension().is_some_and(|x| x == "csdr") && !path.file_stem().is_some_and(|s| s.to_string_lossy().ends_with("_trinity")) {
            if let Ok(bytes) = std::fs::read(&path) {
                each(&path, &bytes);
            }
        }
    }
}

fn pairs(object: &[u8], count_at: usize, field: usize) -> Vec<(u32, u32)> {
    let count = usize::from(object[count_at]);
    if count == 0 {
        return Vec::new();
    }
    let Ok(at) = section(object, field, 8 * count) else { return Vec::new() };
    object[at].chunks_exact(8).map(|p| (rd32(p, 0).unwrap(), rd32(p, 4).unwrap())).collect()
}

#[test]
#[ignore = "reads the game's files, named by DS_R4_GAME"]
fn covvgt2g_census_of_pre_raster_stages() {
    let game = PathBuf::from(std::env::var("DS_R4_GAME").expect("DS_R4_GAME"));
    let cslt_dir = game.join("coredata/enginesupport/shaders/_cmn");
    let lists: Vec<(String, Vec<u8>)> = std::fs::read_dir(&cslt_dir).into_iter().flatten().filter_map(Result::ok)
        .filter(|e| e.path().extension().is_some_and(|x| x == "cslt"))
        .filter_map(|e| Some((e.file_name().to_string_lossy().into_owned(), std::fs::read(e.path()).ok()?))).collect();
    let mut by_pair = BTreeMap::<(u32, u8), (u32, u32)>::new();
    let mut seen = BTreeSet::<(u32, Vec<u8>, Vec<u8>)>::new();
    let mut registers = BTreeMap::<(&str, u8, u32), u32>::new();
    let mut oc_lds = BTreeMap::<(u8, bool), u32>::new();
    let mut bundles = 0u32;
    walk(&game, &mut |path, bytes| {
        bundles += 1;
        let Ok(stages) = read_bundle(bytes) else { return };
        for raw in &stages {
            let stage_byte = raw.object.get(0x5a).copied().unwrap_or(0xFF);
            let entry = by_pair.entry((raw.kind, stage_byte)).or_default();
            entry.0 += 1;
            if !seen.insert((raw.kind, raw.code.clone(), raw.object.clone())) {
                continue;
            }
            entry.1 += 1;
            if raw.kind == BUNDLE_COMPUTE || raw.kind == BUNDLE_PIXEL || raw.object.len() < 0x60 {
                continue;
            }
            if (raw.kind, stage_byte) != (BUNDLE_VERTEX, 2) {
                let folder = path.parent().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                let named: Vec<&str> = lists.iter().filter(|(_, b)| b.windows(folder.len()).any(|w| w == folder.as_bytes())).map(|(n, _)| n.as_str()).collect();
                println!("COVVGT2G PROGRAM bundle_stage={} object_stage={stage_byte} file={} named_by={named:?}", raw.kind,
                    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default());
            }
            for (reg, value) in pairs(&raw.object, 0x5b, 0x18) {
                if let Some(&(_, name)) = CONTEXT_REGISTERS.iter().find(|r| r.0 == reg) {
                    *registers.entry((name, stage_byte, value)).or_default() += 1;
                }
            }
            if let Some((_, rsrc2)) = pairs(&raw.object, 0x5c, 0x20).into_iter().find(|p| p.0 == GS_RSRC2_PAIR) {
                *oc_lds.entry((stage_byte, rsrc2 & OC_LDS_EN != 0)).or_default() += 1;
            }
        }
    });
    println!("COVVGT2G bundles={bundles}");
    for ((kind, stage_byte), (total, distinct)) in &by_pair {
        println!("COVVGT2G stage bundle_stage={kind} object_stage={stage_byte} programs={total} distinct={distinct}");
    }
    for ((name, stage_byte, value), n) in &registers {
        println!("COVVGT2G register {name} object_stage={stage_byte} value={value:#x} distinct_objects={n}");
    }
    for ((stage_byte, on), n) in &oc_lds {
        println!("COVVGT2G OC_LDS_EN object_stage={stage_byte} on={on} distinct_objects={n}");
    }
}
