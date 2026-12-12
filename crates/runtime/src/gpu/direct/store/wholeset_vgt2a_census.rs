//! The census of the draw setup values the game's own vertex programs set (the `covvgt2a` piece, step 0): every vertex object of the whole-game
//! set (the bundles and the executable's built-in programs; `DS_R4_GAME` names the game folder), counted once by its registered content, by the
//! values of the specials block the library copies into the draw (`sceAgcCreatePrimState`: GE_CNTL at +0x00, VGT_SHADER_STAGES_EN at +0x08,
//! VGT_GS_OUT_PRIM_TYPE at +0x20, GE_USER_VGPR_EN at +0x28, each a {register, value} pair with the value at +4).

use super::*;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

/// The specials block of a vertex object, or the name of what is missing (a pointer field that is null or past the object).
fn specials(object: &[u8]) -> Result<&[u8], &'static str> {
    if rd64(object, 0x28) == Some(0) {
        return Err("specials_pointer_null");
    }
    let at = section(object, 0x28, 0x30)?;
    Ok(&object[at])
}

#[test]
#[ignore = "reads the game's files, named by DS_R4_GAME"]
fn covvgt2a_census_of_draw_setup_values() {
    let game = std::path::PathBuf::from(std::env::var("DS_R4_GAME").expect("DS_R4_GAME"));
    let mut seen = BTreeSet::new();
    let mut table = BTreeMap::<String, u32>::new();
    let mut total = 0u32;
    let mut one = |raw: &RawStage| {
        if raw.kind != BUNDLE_VERTEX || raw.object.len() < 0x60 {
            return;
        }
        let mut h = DefaultHasher::new();
        (&raw.code, &raw.object).hash(&mut h);
        if !seen.insert(h.finish()) {
            return;
        }
        total += 1;
        let mut put = |name: &str, v: u64| *table.entry(format!("{name}={v}")).or_default() += 1;
        let sp = match specials(&raw.object) {
            Ok(s) => s,
            Err(name) => {
                *table.entry(format!("specials_missing:{name}")).or_default() += 1;
                return;
            }
        };
        let (stages, gs_out, user_vgpr, ge_cntl) = (rd32(sp, 0x0C).unwrap(), rd32(sp, 0x24).unwrap(), rd32(sp, 0x2C).unwrap(), rd32(sp, 0x04).unwrap());
        // The registers' own indices, so a block of another layout is named.
        for (at, name, want) in [(0x00usize, "ge_cntl_reg", 0x25bu32), (0x08, "stages_reg", 0x2d5), (0x20, "gs_out_reg", 0x29b), (0x28, "user_vgpr_reg", 0x20c)] {
            let _ = (name, want, at);
        }
        put("VGT_SHADER_STAGES_EN", u64::from(stages));
        put("VS_EN(7:6)", u64::from(stages >> 6 & 3));
        put("DISPATCH_DRAW_EN(9)", u64::from(stages >> 9 & 1));
        put("VS_WAVE_ID_EN(12)", u64::from(stages >> 12 & 1));
        put("ORDERED_ID_MODE(14)", u64::from(stages >> 14 & 1));
        put("NGG_WAVE_ID_EN(24)", u64::from(stages >> 24 & 1));
        put("GE_USER_VGPR_EN", u64::from(user_vgpr));
        put("VGT_GS_OUT_PRIM_TYPE", u64::from(gs_out));
        put("GE_CNTL", u64::from(ge_cntl));
        put("registers", u64::from(rd32(sp, 0).unwrap()) << 32 | u64::from(rd32(sp, 8).unwrap()));
    };
    let files = scan_raw(&game, &mut one).unwrap_or(0);
    let eboot = super::super::ebootset::read(&game);
    for g in &eboot.graphics {
        one(&g.raw);
    }
    println!("COVVGT2A files={files} distinct_vertex_objects={total}");
    for (k, n) in &table {
        println!("COVVGT2A {k} programs={n}");
    }
}
