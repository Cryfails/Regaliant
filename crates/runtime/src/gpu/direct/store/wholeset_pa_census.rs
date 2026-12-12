//! The whole-game census of the vertex stage's PA_CL_* words (the `PA_CL_VS_OUT_CNTL` kill flag and viewport index rows, the `PA_CL_VTE_CNTL`
//! window-space position formats): which programs the game's own shader files hold with each value. Research only: it reads the game's files, so
//! it is ignored and runs by hand (`DS_R4_GAME` names the game folder, as `r4_probe` and the VGT census do).

use super::*;
use std::collections::{BTreeMap, BTreeSet};

/// Context register indices (`(byte address - 0x28000) / 4`): PA_CL_CLIP_CNTL 0x28810, PA_CL_VTE_CNTL 0x28818, PA_CL_VS_OUT_CNTL 0x2881C
/// (Mesa `gfx103.json`, `register_mappings`).
const WORDS: [(u32, &str); 3] = [(0x204, "PA_CL_CLIP_CNTL"), (0x206, "PA_CL_VTE_CNTL"), (0x207, "PA_CL_VS_OUT_CNTL")];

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
fn covpa2v3_census_of_vertex_pa_words() {
    let game = PathBuf::from(std::env::var("DS_R4_GAME").expect("DS_R4_GAME"));
    let mut seen = BTreeSet::<(u32, Vec<u8>, Vec<u8>)>::new();
    let mut values = BTreeMap::<(&str, u32), u32>::new();
    let mut absent = BTreeMap::<&str, u32>::new();
    let mut features = BTreeMap::<&str, u32>::new();
    let mut programs = 0u32;
    walk(&game, &mut |_path, bytes| {
        let Ok(stages) = read_bundle(bytes) else { return };
        for raw in &stages {
            if raw.kind != BUNDLE_VERTEX || raw.object.len() < 0x60 || !seen.insert((raw.kind, raw.code.clone(), raw.object.clone())) {
                continue;
            }
            programs += 1;
            let ctx = pairs(&raw.object, 0x5b, 0x18);
            let mut word = [None::<u32>; 3];
            for (k, &(reg, name)) in WORDS.iter().enumerate() {
                match ctx.iter().find(|p| p.0 == reg) {
                    Some(&(_, v)) => {
                        word[k] = Some(v);
                        *values.entry((name, v)).or_default() += 1;
                    }
                    None => *absent.entry(name).or_default() += 1,
                }
            }
            let mut bump = |name: &'static str, on: bool| if on { *features.entry(name).or_default() += 1 };
            if let Some(o) = word[2] {
                bump("VS_OUT USE_VTX_KILL_FLAG(20)", o >> 20 & 1 != 0);
                bump("VS_OUT USE_VTX_KILL_FLAG(20)+MISC_VEC(21)", o >> 20 & 1 != 0 && o >> 21 & 1 != 0);
                bump("VS_OUT USE_VTX_VIEWPORT_INDX(19)", o >> 19 & 1 != 0);
                bump("VS_OUT USE_VTX_VIEWPORT_INDX(19)+MISC_VEC(21)", o >> 19 & 1 != 0 && o >> 21 & 1 != 0);
                bump("VS_OUT USE_VTX_RENDER_TARGET_INDX(18)+MISC_VEC(21)", o >> 18 & 1 != 0 && o >> 21 & 1 != 0);
            }
            if let Some(v) = word[1] {
                bump("VTE VTX_XY_FMT(8)", v >> 8 & 1 != 0);
                bump("VTE VTX_Z_FMT(9)", v >> 9 & 1 != 0);
                bump("VTE VTX_W0_FMT(10) clear", v >> 10 & 1 == 0);
                bump("VTE any window-space (8|9) or W0 clear", v >> 8 & 3 != 0 || v >> 10 & 1 == 0);
            }
            if let (Some(o), Some(v)) = (word[2], word[1]) {
                bump("VIEWPORT_INDX+MISC with a window-space or W0-clear VTE", o >> 19 & 1 != 0 && o >> 21 & 1 != 0 && (v >> 8 & 3 != 0 || v >> 10 & 1 == 0));
            }
        }
    });
    println!("COVPA2V3 distinct vertex programs={programs}");
    for (name, n) in &absent {
        println!("COVPA2V3 absent {name} programs={n}");
    }
    for ((name, value), n) in &values {
        println!("COVPA2V3 value {name}={value:#x} programs={n}");
    }
    for (name, n) in &features {
        println!("COVPA2V3 feature {name} programs={n}");
    }
}
