//! The whole-game census of multisample image accesses (the `texture_msaa_store_unmodeled` row of the coverage list): which programs the game's own
//! shader files hold that store to, apply an atomic to, or load from an image through a multisampled T# (MIMG `DIM` 6 = 2D_MSAA, 7 = 2D_MSAA_ARRAY;
//! AMD RDNA2 ISA, MIMG chapter, "DIM" table). Research only: it reads the game's files, so it is ignored and runs by hand (`DS_R4_GAME` names the
//! game folder, as `r4_probe` does). One program is counted once however many bundles hold it.

use super::*;
use std::collections::{BTreeMap, BTreeSet};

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

/// The census class of an image instruction name.
fn class_of(name: &str) -> &'static str {
    if name.starts_with("image_store") {
        "store"
    } else if name.starts_with("image_atomic") {
        "atomic"
    } else if name == "image_msaa_load" {
        "msaa_load"
    } else if name.starts_with("image_load") {
        "load"
    } else if name.starts_with("image_get_resinfo") {
        "resinfo"
    } else if name.starts_with("image_sample") || name.starts_with("image_gather4") || name == "image_get_lod" {
        "sample_or_gather"
    } else {
        "other_image"
    }
}

#[test]
#[ignore = "reads the game's files, named by DS_R4_GAME"]
fn covmsaast_census_of_msaa_image_ops() {
    let game = PathBuf::from(std::env::var("DS_R4_GAME").expect("DS_R4_GAME"));
    let mut seen = BTreeSet::<(u32, Vec<u8>)>::new();
    // (bundle kind, DIM, class, exact name) -> instructions, and the same -> distinct programs.
    let mut ops = BTreeMap::<(u32, u32, &'static str, &'static str), u32>::new();
    let mut progs = BTreeMap::<(u32, u32, &'static str), BTreeSet<usize>>::new();
    // Every image instruction by DIM, as the sanity line that the DIM field reads the dimensions the other counts rest on.
    let mut by_dim = BTreeMap::<u32, u64>::new();
    let mut with_msaa = BTreeSet::<usize>::new();
    let mut with_msaa_write = BTreeSet::<usize>::new();
    let (mut bundles, mut programs, mut undecodable, mut image_insts) = (0u32, 0u32, 0u32, 0u64);
    let mut next = 0usize;
    walk(&game, &mut |_path, bytes| {
        bundles += 1;
        let Ok(stages) = read_bundle(bytes) else { return };
        for raw in &stages {
            if !seen.insert((raw.kind, raw.code.clone())) {
                continue;
            }
            programs += 1;
            let id = next;
            next += 1;
            let words: Vec<u32> = raw.code.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
            let Ok(insts) = rdna::decode_native_program(&words) else {
                undecodable += 1;
                continue;
            };
            for ins in &insts {
                let Some(name) = ins.name().filter(|n| n.starts_with("image_")) else { continue };
                image_insts += 1;
                let dim = ins.mimg_dim();
                *by_dim.entry(dim).or_default() += 1;
                if dim != 6 && dim != 7 {
                    continue;
                }
                let class = class_of(name);
                *ops.entry((raw.kind, dim, class, name)).or_default() += 1;
                progs.entry((raw.kind, dim, class)).or_default().insert(id);
                with_msaa.insert(id);
                if class == "store" || class == "atomic" {
                    with_msaa_write.insert(id);
                }
            }
        }
    });
    println!("COVMSAAST bundles={bundles} distinct_programs={programs} undecodable={undecodable} image_instructions={image_insts}");
    println!("COVMSAAST programs_with_any_dim6_or_7_image_op={} programs_with_dim6_or_7_store_or_atomic={}", with_msaa.len(), with_msaa_write.len());
    for (dim, n) in &by_dim {
        println!("COVMSAAST all_image_instructions dim={dim} instructions={n}");
    }
    for ((kind, dim, class), set) in &progs {
        println!("COVMSAAST bundle_kind={kind} dim={dim} class={class} distinct_programs={}", set.len());
    }
    for ((kind, dim, class, name), n) in &ops {
        println!("COVMSAAST bundle_kind={kind} dim={dim} class={class} name={name} instructions={n}");
    }
}
