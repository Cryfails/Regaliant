//! The pure parts of lane D's image store: T# decode, target registers, upload planning. (The device part is
//! checked by `--native-replay <save> --frame i --textures`, which makes the real surfaces and reads them back.)

use super::*;
use crate::gpu::native_frame::images::refill::heldlevels::Reader;

/// The reader the tests of the never-held rule before fixlive6d model: a texture read through a T# that enables compression (the strictest reader:
/// every hole name keeps its owner of fixlive6c).
pub(super) const META_TEXTURE: Reader = Reader::Texture { meta: true };

mod dense;
mod alias_handoff;
mod unwind_drop;
mod alias_creation;
mod metastate;
mod alias_handoff3m;
mod devalias3m;
mod devalias4m;
mod msaaguest4m;
pub(super) mod stencil5m;
mod alias_handoff3;
mod alias_handoff4;
mod alias_handoff5;
mod depthslice4;
mod fixm5taint;
mod fixm5taintb;
pub(super) mod depthslice7;
mod depthslice8;
mod fixm5depth;
mod fixm5cube;
mod side;
mod fixm6dimp;
mod fixm6dimp4;
mod zreal80;
mod zd16;
mod covdbz;
mod covdbz3;
mod covdbz4;
mod covdbz4prt;
mod covdbz5prt;
mod covdbz5c;
mod covdbz6;
mod covdbz7;
mod covdbz7_dev;
mod tsharp;
mod target_spec;
pub(super) mod planes;
mod ledger;
mod upload;
mod stagingretire;
mod createinfo;
mod formats;
mod covcb2t;
mod covdesc2t6;
mod covcb2t2m;
mod covcb2t2r;
mod covcb2t2r2a;
mod covcb2t2r2b;
pub(super) mod refill;
mod fixlive6;
mod fixlive6b;
mod fixlive6c;
mod fixlive6d;
#[path = "../../issue/allwhy/what_if/wifdraw/witness_targets.rs"]
pub(in crate::gpu::native_frame) mod witness_targets;
mod fills;
mod dcckeys;
mod dcckeysb;
mod texelfree;
mod views;
mod devmsaa;
mod samplercap;
mod rewrite_order;
mod degamma;
mod prtvalue;
mod sparse_make;
mod join;
mod queue;
mod sparse_aspects;
mod sparse_volume;
mod late;
mod devsparse;
mod msaasparse;
mod joinall;
pub(super) mod store_defaults;

pub(super) fn wifimg_fence_witnesses(witnesses: &mut crate::gpu::native_frame::issue::allwhy::what_if::wifimg::fence::Witnesses) {
    refill::wifimg_fence_refill_combines_versions_and_alias_proof_without_mutation(witnesses);
    dense::wifimg_fence_dense_depth_intersection_and_msaa_storage_require_real_proofs(witnesses);
}

/// A 2D RGBA8 UNORM T#, 64x32, one mip, 64 KiB S swizzle (9), identity selectors (4 5 6 7).
fn good() -> [u32; 8] {
    let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    // Width 64: (63 & 3) in w1[31:30], (63 >> 2) in w2[11:0]; height 32: 31 in w2[27:14]; resource level 1 (w2 bit 31).
    [0x0010_0000, (56 << 20) | (3 << 30), 15 | (31 << 14) | (1 << 31), dst | (9 << 20) | (9 << 28), 0, 0, 0, 0]
}

fn with(i: usize, v: u32) -> [u32; 8] {
    let mut w = good();
    w[i] = v;
    w
}






#[test]
fn save_kinds_become_hole_names() {
    assert_eq!(hole_name_of_save_kind("gpu_image_contents"), hole::READ_BEFORE_WRITE);
    assert_eq!(hole_name_of_save_kind("target_contents"), hole::READ_BEFORE_WRITE);
    assert_eq!(hole_name_of_save_kind("texture_unmapped"), "texture_unmapped");
    assert_eq!(hole_name_of_save_kind("cpu_write_during_frame"), "cpu_write_during_frame");
}

fn set(r: &mut Regs, addr: u32, v: u32) {
    r.ctx[((addr - 0x28000) / 4) as usize] = v;
}








/// The title frame's T#s. A is a render target read as a texture with DCC on; B is the same without DCC; the 4 asset
/// words have w2 bit 31 (resource level 1). Render targets have perf_mod 7 (w5 bits 22:20), which only scales sampler
/// fields that the sampler decode refuses when nonzero.
const TITLE_A: [u32; 8] = [0x10c1_2500, 0xc470_0000, 0x021b_c3bf, 0x91b0_0fac, 0, 0x0070_0000, 0x807b_0000, 0x0010_ea7f];
const TITLE_B: [u32; 8] = [0x1102_c700, 0xc470_0000, 0x021b_c3bf, 0x91b0_0fac, 0, 0x0070_0000, 0, 0];
const TITLE_ASSETS: [[u32; 8]; 4] = [
    [0x1008_a500, 0xcb10_0000, 0x8007_c007, 0x9090_022c, 0, 0, 0, 0],
    [0x100f_1000, 0xc380_0000, 0x80ff_c0ff, 0x909a_0fac, 0, 0x0000_00a0, 0, 0],
    [0x1191_f000, 0xc820_0000, 0x83ff_c3ff, 0xd090_0fac, 0x0000_0004, 0, 0, 0],
    [0x1190_9000, 0xc820_0000, 0x81ff_c1ff, 0xd09b_0fac, 0, 0x0000_00b0, 0, 0],
];

fn with_level(mut w: [u32; 8], level: u32) -> [u32; 8] {
    w[2] = (w[2] & 0x7fff_ffff) | (level << 31);
    w
}

const S: ImageUses = ImageUses { sample: true, gather: false, fetch: false, store: false, other: false, forms: 0, array_form: false, plain_form: false, form: crate::gpu::native_frame::issue::seam::FormTag::UNSET, compared: false, prt_proven: false, prt_unproven: false, prt_tfe: false, sample_mask: 0, degamma: false, no_degamma: false, skip: false, no_skip: false, reach: crate::gpu::native_frame::issue::seam::LevelReach { known: false, whole: false, gather: false, lo: 0, hi: 0 } };
const G: ImageUses = ImageUses { sample: false, gather: true, fetch: false, store: false, other: false, forms: 0, array_form: false, plain_form: false, form: crate::gpu::native_frame::issue::seam::FormTag::UNSET, compared: false, prt_proven: false, prt_unproven: false, prt_tfe: false, sample_mask: 0, degamma: false, no_degamma: false, skip: false, no_skip: false, reach: crate::gpu::native_frame::issue::seam::LevelReach { known: false, whole: false, gather: false, lo: 0, hi: 0 } };
const F: ImageUses = ImageUses { sample: false, gather: false, fetch: true, store: false, other: false, forms: 0, array_form: false, plain_form: false, form: crate::gpu::native_frame::issue::seam::FormTag::UNSET, compared: false, prt_proven: false, prt_unproven: false, prt_tfe: false, sample_mask: 0, degamma: false, no_degamma: false, skip: false, no_skip: false, reach: crate::gpu::native_frame::issue::seam::LevelReach { known: false, whole: false, gather: false, lo: 0, hi: 0 } };
const SGF: ImageUses = ImageUses { sample: true, gather: true, fetch: true, store: false, other: false, forms: 0, array_form: false, plain_form: false, form: crate::gpu::native_frame::issue::seam::FormTag::UNSET, compared: false, prt_proven: false, prt_unproven: false, prt_tfe: false, sample_mask: 0, degamma: false, no_degamma: false, skip: false, no_skip: false, reach: crate::gpu::native_frame::issue::seam::LevelReach { known: false, whole: false, gather: false, lo: 0, hi: 0 } };

/// A T# of type `ty` and format code `fmt`, `w` x `h`, views level `base`..=`last` of a chain of `max_mip + 1` levels
/// (`max_mip` 0: the view's last level is the chain), DCC on or off, resource level `level`; identity selectors, 64 KiB S.
fn tsharp(ty: u32, fmt: u32, (w, h): (u32, u32), (base, last, max_mip): (u32, u32, u32), dcc: bool, level: u32) -> [u32; 8] {
    let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let (wm, hm) = (w - 1, h - 1);
    [
        0x0010_0000,
        (fmt << 20) | ((wm & 3) << 30),
        (wm >> 2) | (hm << 14) | (level << 31),
        dst | (base << 12) | (last << 16) | (9 << 20) | (ty << 28),
        0,
        max_mip << 4,
        if dcc { DCC_ENABLE } else { 0 },
        0,
    ]
}





// ---------------------------------------------------------------------------------------------
// The view interval: only BASE_LEVEL..=LAST_LEVEL of each layer is read (RDNA2 ISA Table 45, bits 111:108 and 115:112)
// ---------------------------------------------------------------------------------------------

/// A 2D (or array) RGBA8 T#, 256x256, `levels` mips (MAX_MIP), view `base..=last`, `layers` layers (1: type 2D).
fn view_tsharp(levels: u32, base: u32, last: u32, layers: u32) -> [u32; 8] {
    let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let ty = if layers == 1 { 9 } else { 13 };
    [0x0010_0000, (56 << 20) | (3 << 30), 63 | (255 << 14) | (1 << 31), dst | (base << 12) | (last << 16) | (9 << 20) | (ty << 28), layers - 1, (levels - 1) << 4, 0, 0]
}

/// The tiled bytes of a whole array slice: mip m filled with a pattern of (m, layer).
fn tiled_slice(layout: &NativeLayout, layer: u32) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut tiled = vec![0u8; layout.slice_size as usize];
    let mips: Vec<Vec<u8>> = layout.mips.iter().enumerate().map(|(i, m)| (0..m.width * m.height * 4).map(|k| (k as usize * 13 + i * 31 + layer as usize * 5) as u8 | 1).collect()).collect();
    for (i, lin) in mips.iter().enumerate() {
        layout.tile_mip(lin, i, 0, &mut tiled).unwrap();
    }
    (tiled, mips)
}


#[test]
fn a_texture_whose_save_holds_only_the_view_interval_fills_correctly() {
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    let s = texture_spec(&view_tsharp(6, 1, 5, 3)).unwrap();
    let layout = s.layout.as_ref().unwrap();
    let v = view_fill(&s).unwrap();
    let base = s.t.base;
    // Three layers; the save holds [base + l * slice + lo, + hi - lo) of each and nothing else (one run per layer is
    // not what a save does, so the arena below is one run of the whole texture whose unproven bytes are poisoned).
    let total = 3 * layout.slice_size as usize;
    let mut bytes = vec![0xEEu8; total];
    let mut expect: Vec<Vec<Vec<u8>>> = Vec::new();
    for l in 0..3u32 {
        let (tiled, mips) = tiled_slice(layout, l);
        let at = (l as u64 * layout.slice_size + v.lo) as usize;
        bytes[at..at + (v.hi - v.lo) as usize].copy_from_slice(&tiled[v.lo as usize..v.hi as usize]);
        expect.push(mips);
    }
    let arena = OneRun { base, bytes, save_holes: Vec::new() };
    let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
    let done = upload_layers(base, 3, layout, Some(&v), &arena, &mut names, &mut staging, &mut regions);
    assert!(names.is_empty(), "{names:?}");
    assert_eq!(done.len(), 3);
    // Mips 1 to 5 of each layer, nothing of mip 0, every byte as the game tiled it.
    assert_eq!(regions.len(), 3 * 5);
    for r in &regions {
        assert!((1..=5).contains(&r.mip), "mip {} is outside the view", r.mip);
        let want = &expect[r.layer as usize][r.mip as usize];
        assert_eq!(&staging[r.buffer_offset as usize..r.buffer_offset as usize + want.len()], want.as_slice(), "layer {} mip {}", r.layer, r.mip);
    }
    // Without the interval (the whole slice) the same save is not enough: the top mip is not saved. It reads the
    // poison or refuses; either way it is not the view's bytes, which is why the interval exists.
    let (mut names2, mut s2, mut r2) = (BTreeSet::new(), Vec::new(), Vec::new());
    upload_layers(base, 3, layout, None, &OneRun { base: base + v.lo, bytes: arena.bytes[v.lo as usize..v.hi as usize].to_vec(), save_holes: Vec::new() }, &mut names2, &mut s2, &mut r2);
    assert!(!names2.is_empty(), "the whole range is not inside the save");
}


#[test]
fn a_full_range_texture_reads_exactly_what_it_did_before() {
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    let s = texture_spec(&view_tsharp(6, 0, 5, 2)).unwrap();
    let layout = s.layout.as_ref().unwrap();
    let v = view_fill(&s).unwrap();
    assert_eq!((v.lo, v.hi), (0, layout.slice_size));
    let mut bytes = Vec::new();
    for l in 0..2 {
        bytes.extend_from_slice(&tiled_slice(layout, l).0);
    }
    let arena = OneRun { base: s.t.base, bytes, save_holes: Vec::new() };
    let (mut n1, mut s1, mut r1) = (BTreeSet::new(), Vec::new(), Vec::new());
    upload_layers(s.t.base, 2, layout, Some(&v), &arena, &mut n1, &mut s1, &mut r1);
    let (mut n2, mut s2, mut r2) = (BTreeSet::new(), Vec::new(), Vec::new());
    upload_layers(s.t.base, 2, layout, None, &arena, &mut n2, &mut s2, &mut r2);
    assert!(n1.is_empty() && n2.is_empty());
    assert_eq!((s1, r1), (s2, r2), "the interval of a full-range view is the old whole-slice read");
}


fn facts(layers: &[Layer]) -> TouchFacts<'_> {
    TouchFacts { same_spec: true, native_made: false, saved_gpu: false, layers, created_holes: false, stale: false, incomplete: false }
}


#[test]
fn layers_are_classified_by_the_save() {
    for k in ["gpu_image_contents", "target_contents", "target_dcc", "target_htile", "target_depth", "target_stencil"] {
        assert_eq!(classify_layer(Some(k), true), Layer::Gpu, "{k}");
    }
    assert_eq!(classify_layer(Some("cpu_write_during_frame"), true), Layer::Other);
    assert_eq!(classify_layer(Some("block_not_snapshotted"), false), Layer::Other);
    assert_eq!(classify_layer(None, true), Layer::Proven);
    assert_eq!(classify_layer(None, false), Layer::Gpu, "the save holds no bytes there");
}



/// The op kinds by instruction name: only a plain sample, a non-compare gather and a fetch are proven kinds.
#[test]
fn image_op_kinds_by_name() {
    // The kinds only: the forms have their own test (`round3_forms_by_name`).
    let k = |n: &str| ImageUses { forms: 0, compared: false, ..envelope::kind_of(Some(n)) };
    for n in ["image_sample", "image_sample_l", "image_sample_lz", "image_sample_b", "image_sample_cl", "image_sample_d"] {
        assert_eq!(k(n), S, "{n}");
    }
    for n in ["image_gather4", "image_gather4_l", "image_gather4_lz", "image_gather4_cl", "image_gather4_b"] {
        assert_eq!(k(n), G, "{n}");
    }
    for n in ["image_load", "image_load_mip"] {
        assert_eq!(k(n), F, "{n}");
    }
    let other = ImageUses { other: true, ..Default::default() };
    for n in ["image_store", "image_store_mip"] {
        assert_eq!(k(n), ImageUses { store: true, ..Default::default() }, "{n}");
    }
    for n in ["image_sample_c", "image_sample_c_l", "image_gather4_c", "image_gather4_c_lz", "image_load_pck", "image_load_mip_pck_sgn", "image_atomic_add", "image_get_resinfo", "image_get_lod", "image_store_pck", "image_store_mip_pck"] {
        assert_eq!(k(n), other, "{n}");
    }
    assert_eq!(envelope::kind_of(None), ImageUses { other: true, forms: envelope::F_OTHER, ..Default::default() });
    // A depth-comparison sample or gather (the modifier `c`) is a compared use; no other form is.
    for n in ["image_sample_c", "image_sample_c_l", "image_sample_c_lz", "image_gather4_c", "image_gather4_c_lz_o"] {
        assert!(envelope::kind_of(Some(n)).compared, "{n}");
    }
    for n in ["image_sample", "image_sample_cl", "image_gather4_cl", "image_load", "image_store", "image_get_lod"] {
        assert!(!envelope::kind_of(Some(n)).compared, "{n}");
    }
}

// ---------------------------------------------------------------------------------------------
// The write ledger by mip level (the one contents proof)
// ---------------------------------------------------------------------------------------------


/// The forms by instruction name.
#[test]
fn round3_forms_by_name() {
    use envelope::*;
    let f = |n: &str| envelope::kind_of(Some(n)).forms;
    assert_eq!(f("image_sample"), F_SAMPLE);
    assert_eq!((f("image_sample_l"), f("image_sample_lz")), (F_SAMPLE_L, F_SAMPLE_LZ));
    assert_eq!((f("image_store"), f("image_store_mip")), (F_STORE, F_UNLISTED));
    assert_eq!((f("image_sample_lz_o"), f("image_sample_d"), f("image_gather4_lz")), (F_SAMPLE_LZ_O, F_SAMPLE_D, F_GATHER4_LZ));
    assert_eq!((f("image_load"), f("image_load_mip")), (F_LOAD, F_LOAD_MIP));
    for n in ["image_sample_b", "image_sample_cl", "image_sample_o", "image_gather4_l", "image_gather4", "image_gather4_lz_o"] {
        assert_eq!(f(n), F_UNLISTED, "{n}");
    }
    assert_eq!((f("image_get_resinfo"), f("image_sample_c_lz"), f("image_gather4_c_lz_o")), (F_RESINFO, F_SAMPLE_C_LZ, F_GATHER4_C_LZ_O));
    for n in ["image_sample_c", "image_sample_c_l", "image_gather4_c", "image_gather4_c_lz", "image_atomic_add", "image_load_pck"] {
        assert_eq!(f(n), F_OTHER, "{n}");
    }
    // n20dc: a LOD query and a packed store have forms of their own (they read no texel, `texelfree.rs`); `image_get_lod` no longer says F_OTHER.
    assert_eq!((f("image_get_lod"), f("image_store_pck"), f("image_store_mip_pck")), (F_GET_LOD, F_STORE_PCK, F_STORE_PCK));
    for n in ["image_sample_c_lz", "image_gather4_c_lz_o", "image_get_resinfo", "image_load_pck", "image_get_lod", "image_store_pck", "image_store_mip_pck"] {
        assert!(envelope::kind_of(Some(n)).other);
    }
    let m = envelope::kind_of(Some("image_sample_l")).merge(envelope::kind_of(Some("image_load")));
    assert_eq!(m.forms, F_SAMPLE_L | F_LOAD);
}

/// A 3D T# at `base`: 256x256 and `depth` slices, 4-byte elements, one level, mode `sw`.
fn volume(base: u64, depth: u32, sw: u32) -> [u32; 8] {
    let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    // Width 256: 255 & 3 in w1[31:30], 255 >> 2 in w2[11:0]; height 256 in w2[27:14]; depth - 1 in w4[12:0].
    [(base >> 8) as u32, (56 << 20) | (3 << 30) | (base >> 40) as u32, 63 | (255 << 14) | (1 << 31), dst | (sw << 20) | (10 << 28), depth - 1, 0, 0, 0]
}


/// A 3D T# of `w` x `h` x `d` texels of gfx10 format `fmt`, mode 9, one level, at `base`.
fn volume_of(base: u64, (w, h, d): (u32, u32, u32), fmt: u32) -> [u32; 8] {
    let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let (wm, hm) = (w - 1, h - 1);
    [(base >> 8) as u32, (fmt << 20) | ((wm & 3) << 30) | (base >> 40) as u32, (wm >> 2) | (hm << 14) | (1 << 31), dst | (9 << 20) | (10 << 28), d - 1, 0, 0, 0]
}

fn thick(w: u32, h: u32, d: u32, fmt: u16) -> NativeLayout {
    NativeLayout::for_game_3d(&SurfaceDesc { sw_mode: 9, format: fmt, width: w, height: h, levels: 1, slices: d, linear_pitch: None }).unwrap()
}


#[test]
fn the_thick_layout_is_a_bijection_of_the_volume_onto_its_blocks() {
    for (size, fmt) in [((40, 23, 9), 56u16), ((320, 180, 72), 64)] {
        let l = thick(size.0, size.1, size.2, fmt);
        let e = 1u64 << l.elem_log2;
        let mut seen = vec![false; (l.slice_size / e) as usize];
        for z in 0..size.2 {
            for y in 0..size.1 {
                for x in 0..size.0 {
                    let o = l.offset_3d(x, y, z);
                    assert_eq!(o % e, 0);
                    assert!(o < l.slice_size, "{x},{y},{z}");
                    assert!(!std::mem::replace(&mut seen[(o / e) as usize], true), "{size:?}: {x},{y},{z} lands on an element another coordinate has");
                }
            }
        }
    }
}

#[test]
fn the_thick_layout_places_blocks_and_slabs_by_the_address_librarys_formula() {
    // 4-byte elements: the block is 32x32x16 (64 KiB). 40x40x20 pads to 64x64x32: blocks of a slab in row order, a slab
    // is pitch x height x block depth x 4 bytes.
    let l = thick(40, 40, 20, 56);
    assert_eq!((l.block_w, l.block_h, l.thick.as_ref().unwrap().block_d), (32, 32, 16));
    assert_eq!(l.offset_3d(0, 0, 0), 0);
    assert_eq!(l.offset_3d(32, 0, 0), 0x1_0000);
    assert_eq!(l.offset_3d(0, 32, 0), 2 * 0x1_0000);
    assert_eq!(l.offset_3d(0, 0, 16), 64 * 64 * 16 * 4);
    assert_eq!(l.offset_3d(32, 32, 16), 64 * 64 * 16 * 4 + 3 * 0x1_0000);
    // Inside a block the offset is below 64 KiB.
    assert!(l.offset_3d(31, 31, 15) < 0x1_0000);
    // 8-byte elements: 32x16x16.
    let l8 = thick(40, 40, 20, 64);
    assert_eq!((l8.block_w, l8.block_h, l8.thick.as_ref().unwrap().block_d), (32, 16, 16));
}

#[test]
fn the_thick_layout_detiles_what_it_tiled() {
    let l = thick(40, 23, 9, 56);
    let (w, h, d) = (40usize, 23usize, 9usize);
    let mut tiled = vec![0u8; l.slice_size as usize];
    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                let o = l.offset_3d(x as u32, y as u32, z as u32) as usize;
                tiled[o..o + 4].copy_from_slice(&(((z * h + y) * w + x) as u32).to_le_bytes());
            }
        }
    }
    let mut out = vec![0u8; w * h * d * 4];
    l.detile_volume_into(&tiled, &mut out);
    for (i, c) in out.chunks(4).enumerate() {
        assert_eq!(u32::from_le_bytes(c.try_into().unwrap()), i as u32);
    }
}




#[test]
fn a_fetch_reaches_the_levels_its_sampler_and_form_allow() {
    use super::envelope::{Fetch, reach_of_fetches};
    // The S# of the game's trilinear sampler: MIN_LOD 0, MAX_LOD 4095/256, MIP_FILTER linear, no bias.
    let wide = [0x0800_7492, 0x00ff_f000, 0x0af0_0000, 0x4000_0000];
    // The same with MAX_LOD 0 (word 1 bits 12 to 23 clear), and with a LOD bias of 2.0 (word 2 bits 0 to 13 = 512).
    let base_only = [wide[0], 0, wide[2], wide[3]];
    let biased = [wide[0], 0x00ff_f000, wide[2] | 512, wide[3]];
    let words = |i: usize| [Some(wide), Some(base_only), Some(biased), None].get(i).copied().flatten();
    let levels = |f: &[Fetch]| reach_of_fetches(f, words).levels(0, 5, 0);
    // A derivative or explicit LOD through the wide sampler reaches the whole view, and through the clamped one the base level only.
    assert_eq!(levels(&[Fetch::Sample(0)]), (0, 5));
    assert_eq!(levels(&[Fetch::Sample(1)]), (0, 0));
    // A `_lz` fetch asks LOD 0 plus the sampler's bias, clamped to its range.
    assert_eq!(levels(&[Fetch::SampleLz(0)]), (0, 0));
    assert_eq!(levels(&[Fetch::SampleLz(2)]), (2, 2));
    // A gather is the base level; a load or an unresolved or unreadable sampler is the whole view; one of each is the union.
    assert_eq!(levels(&[Fetch::Gather]), (0, 0));
    assert_eq!(levels(&[Fetch::Whole]), (0, 5));
    assert_eq!(levels(&[Fetch::Sample(3)]), (0, 5));
    assert_eq!(levels(&[Fetch::SampleLz(0), Fetch::Gather]), (0, 0));
    assert_eq!(levels(&[Fetch::SampleLz(0), Fetch::Whole]), (0, 5));
    // No fetch at all says nothing: the whole view.
    assert_eq!(levels(&[]), (0, 5));
}


#[test]
fn a_fill_byte_means_one_exact_clear_value_or_a_named_refusal() {
    let f = |fmt: vk::Format, b: u8| fill_clear_value(fmt, b);
    // 0x00 is zero in every colour format.
    for fmt in [vk::Format::R8G8B8A8_UNORM, vk::Format::R16G16B16A16_SFLOAT, vk::Format::R8_SNORM, vk::Format::R32_UINT, vk::Format::R32_SINT, vk::Format::B10G11R11_UFLOAT_PACK32, vk::Format::R8G8B8A8_SRGB] {
        assert!(f(fmt, 0).is_ok(), "{fmt:?}");
    }
    unsafe {
        // 0xFF: 1.0 in UNORM and SRGB, the component maximum in UINT, -1 in SINT.
        assert_eq!(f(vk::Format::R8G8B8A8_UNORM, 0xFF).unwrap().float32, [1.0; 4]);
        assert_eq!(f(vk::Format::R8G8B8A8_SRGB, 0xFF).unwrap().float32, [1.0; 4]);
        assert_eq!(f(vk::Format::R8_UINT, 0xFF).unwrap().uint32, [255; 4]);
        assert_eq!(f(vk::Format::R16G16_UINT, 0xFF).unwrap().uint32, [65535; 4]);
        assert_eq!(f(vk::Format::R32_UINT, 0xFF).unwrap().uint32, [u32::MAX; 4]);
        assert_eq!(f(vk::Format::A2B10G10R10_UINT_PACK32, 0xFF).unwrap().uint32, [1023, 1023, 1023, 3]);
        assert_eq!(f(vk::Format::R16_SINT, 0xFF).unwrap().int32, [-1; 4]);
    }
    // FLOAT and SNORM with 0xFF have no exact value; another byte is unproven; depth is not modelled.
    for fmt in [vk::Format::R16G16B16A16_SFLOAT, vk::Format::R32_SFLOAT, vk::Format::B10G11R11_UFLOAT_PACK32, vk::Format::R8G8B8A8_SNORM] {
        assert_eq!(f(fmt, 0xFF).err().unwrap(), name::FILL_CLEAR_INEXACT, "{fmt:?}");
    }
    assert_eq!(f(vk::Format::R8G8B8A8_UNORM, 0x3F).err().unwrap(), name::FILL_VALUE_UNPROVEN);
    assert_eq!(f(vk::Format::D32_SFLOAT, 0).err().unwrap(), name::FILL_FORMAT);
}




// ---------------------------------------------------------------------------------------------
// A texture the GPU wrote: the texels the save tool read back, when they are native's own spec
// ---------------------------------------------------------------------------------------------

/// The arena of a replay of saved frame 0: one run of guest memory with its save holes, and the texels read back.
struct WithTexels {
    run: crate::gpu::native_frame::issue::seam::fakes::OneRun,
    texels: Vec<SavedTexels>,
}

impl Arena for WithTexels {
    fn locate(&self, r: GuestRange) -> Result<crate::gpu::native_frame::issue::seam::BufRef, &'static str> {
        self.run.locate(r)
    }
    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.run.read(r, out)
    }
    fn save_hole(&self, r: GuestRange) -> Option<&str> {
        self.run.save_hole(r)
    }
    fn gpu_image(&self, base: u64) -> Option<&SavedTexels> {
        self.texels.iter().find(|t| t.base == base)
    }
    /// The first record at the base that `fits`, in the order the save lists them (as the replay arena does).
    fn gpu_image_where(&self, base: u64, fits: &dyn Fn(&SavedTexels) -> bool) -> Option<&SavedTexels> {
        self.texels.iter().filter(|t| t.base == base).find(|t| fits(t))
    }
}

/// The saved image of `view_tsharp(6, ..)`'s texture: 256x256 RGBA8, 6 levels, 3 layers; every byte says its level and layer.
fn saved_rgba(base: u64, vkformat: i32) -> SavedTexels {
    let mut data = Vec::new();
    for level in 0..6u32 {
        let (w, h) = ((256u32 >> level).max(1), (256u32 >> level).max(1));
        for layer in 0..3u32 {
            data.extend((0..w * h * 4).map(|k| (k as u8).wrapping_add((level * 16 + layer) as u8) | 1));
        }
    }
    SavedTexels { base, vkformat, width: 256, height: 256, layers: 3, depth: 1, levels: 6, data }
}

fn plan_of(s: &TextureSpec) -> Plan {
    Plan { base: s.t.base, format: s.format, width: s.t.width, height: s.t.height, levels: s.levels, layers: s.layers, sw_mode: s.t.sw_mode, cube: false, volume: s.dim == Dim::D3, depth: s.depth, made: Made::Texture, layout: s.layout.clone(), slice_extent: slice_extent(&s.layout, &s.desc), start_hole: None, stencil_hole: false, depth_layout: None, stencil_plane: None, view: view_fill(s), dcc_saved: false, dcc_clear: None, skip_layers: 0, samples: s.samples, locations: false }
}




#[test]
fn a_pointer_with_bits_63_to_48_set_is_no_address() {
    use crate::gpu::native_frame::guest::pointer_address;
    assert_eq!(pointer_address(0x10_089a_d900).ok(), Some(0x10_089a_d900));
    assert_eq!(pointer_address(0xFFFF_FFFF_FFFF).ok(), Some(0xFFFF_FFFF_FFFF));
    // A V# in the pair: base 0x14_f0a0_5390 and stride 4 in bits 61:48 reads as 0x4_0014_f0a0_5390.
    let why = pointer_address(0x4_0014_f0a0_5390).err().expect("refused");
    assert_eq!((why.verdict, why.addr), ("pointer_bits_63_48_undefined", Some(0x4_0014_f0a0_5390)));
    assert!(pointer_address(1 << 48).is_err() && pointer_address(0xFFFF_0000_0000_0000).is_err());
    // The canonical form (bits 63:48 all set with bit 47 set) is the address in bits 47:0.
    assert_eq!(pointer_address(0xFFFF_8000_0000_1000).ok(), Some(0x8000_0000_1000));
}



// ---- Depth and stencil planes ----

/// What the store holds of one image, as the planning rules ask.
fn held(made: Made, format: vk::Format, written: bool) -> SurfaceFacts {
    SurfaceFacts { made, format, width: 3840, height: 2160, levels: 1, layers: 1, sw_mode: 24, samples: 1, volume: false, written }
}

/// The title's depth target: D32 with stencil, 3840x2160, one layer, HTILE on, its stencil plane at 0x10c9860000.
fn title_depth() -> TargetSpec {
    TargetSpec {
        base: 0x10c7880000,
        format: vk::Format::D32_SFLOAT_S8_UINT,
        width: 3840,
        height: 2160,
        layers: 1,
        slice: 0,
        slice_count: 1,
        sw_mode: 24,
        compressed: true,
        stencil: true,
        stencil_base: 0x10c9860000,
        stencil_tiled: false,
        stencil_sw_mode: 24,
        samples: 1, mip: 0, levels: 1,
        form: ColorForm::Plain,
        conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact,
    }
}

/// A TextureSpec of a plain 2D texture of the title's size: a 32_FLOAT (the depth plane's T#) or an 8_UINT (the stencil
/// plane's), the words the census lists for gfx #34 and #59.
fn plane_tsharp(base: u64, fmt: u32) -> TextureSpec {
    let mut w = [0u32; 8];
    // w0 base 8..39, w1 base 40..47 | format 20..28 | width low 30..31, w2 width high | height | level 1, w3 dst_sel | sw_mode 24 | type 9.
    w[0] = (base >> 8) as u32;
    w[1] = ((base >> 40) as u32 & 0xff) | (fmt << 20) | (((3840 - 1) & 3) << 30);
    w[2] = ((3840 - 1) >> 2) | ((2160 - 1) << 14) | (1 << 31);
    w[3] = 4 | (5 << 3) | (6 << 6) | (7 << 9) | (24 << 20) | (9 << 28);
    texture_spec(&w).unwrap()
}

















fn fam(format: vk::Format, w: u32, h: u32) -> Family {
    Family { format, width: w, height: h, volume_depth: None, levels: 1, sw_mode: 24, repack: false, samples: 1 }
}





/// A retired surface is freed two reaps (flips) after it was retired at the earliest, and never sooner.
#[test]
fn a_retired_surface_waits_two_flips_before_it_can_be_freed() {
    assert!(!retired_long_enough(7, 7) && !retired_long_enough(7, 8) && retired_long_enough(7, 9) && retired_long_enough(0, 2));
    assert!(!retired_long_enough(u64::MAX, 0));
}

/// A surface's memory meets the ranges the game gave back when any byte of it is inside one: at every edge.
#[test]
fn a_surface_meets_a_decommitted_range_at_every_edge() {
    let gone = [(100, 200), (300, 310), (400, 500)];
    assert!(!meets_sorted(&[], 0, u64::MAX));
    // Before, touching below, inside, spanning two, touching above, after.
    assert!(!meets_sorted(&gone, 0, 100) && meets_sorted(&gone, 0, 101) && meets_sorted(&gone, 150, 160) && meets_sorted(&gone, 199, 301));
    assert!(!meets_sorted(&gone, 200, 300) && meets_sorted(&gone, 200, 301) && meets_sorted(&gone, 309, 1000) && !meets_sorted(&gone, 310, 400));
    assert!(!meets_sorted(&gone, 500, u64::MAX) && meets_sorted(&gone, 499, 500) && !meets_sorted(&gone, 250, 250));
}



#[test]
fn a_grown_image_reads_nothing_for_the_layers_a_copy_overwrites() {
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    let s = texture_spec(&view_tsharp(6, 0, 5, 3)).unwrap();
    let layout = s.layout.as_ref().unwrap();
    // The arena holds no bytes of layers 0 and 1 (the old image holds them); layer 2 is proven.
    let base = s.t.base;
    let bytes = vec![0u8; 3 * layout.slice_size as usize];
    let arena = OneRun { base: base + 2 * layout.slice_size, bytes: bytes[..layout.slice_size as usize].to_vec(), save_holes: Vec::new() };
    let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
    let done = upload_layers_from(2, base, 3, layout, None, &arena, &mut names, &mut staging, &mut regions);
    assert!(names.is_empty(), "{names:?}");
    assert_eq!(done.into_iter().collect::<Vec<_>>(), vec![0, 1, 2], "the copied layers count as done");
    assert!(regions.iter().all(|r| r.layer == 2), "nothing is detiled for layers 0 and 1");
}

#[test]
fn the_metadata_of_some_slices_is_their_share_of_the_run() {
    // Three slices of 0x10000 bytes: a target bound to slice 2 alone owns the third run.
    assert_eq!(slice_run(0x1000, 0x30000, 3, 2, 1), Some((0x1000 + 0x20000, 0x1000 + 0x30000)));
    assert_eq!(slice_run(0x1000, 0x30000, 3, 1, 2), Some((0x1000 + 0x10000, 0x1000 + 0x30000)));
    // The whole array, one slice, no slice, or a bytes count the slices do not divide: no part of it.
    assert_eq!(slice_run(0x1000, 0x30000, 3, 0, 3), None);
    assert_eq!(slice_run(0x1000, 0x10000, 1, 0, 1), None);
    assert_eq!(slice_run(0x1000, 0x30000, 3, 1, 0), None);
    assert_eq!(slice_run(0x1000, 0x30001, 3, 2, 1), None);
    assert_eq!(slice_run(0x1000, 0x30000, 3, 3, 1), None);
    let r = layers_range(full_range(vk::ImageAspectFlags::DEPTH, 1, 3), Some((2, 1)));
    assert_eq!((r.base_array_layer, r.layer_count), (2, 1));
    let r = layers_range(full_range(vk::ImageAspectFlags::DEPTH, 1, 3), None);
    assert_eq!((r.base_array_layer, r.layer_count), (0, 3));
}

#[test]
fn bytes_a_skipped_command_wrote_after_a_recorded_write_are_not_the_arenas() {
    let mut s = NativeImages::new();
    let r = GuestRange { base: 0x1000, len: 0x100 };
    ImageStore::skipped_wrote(&mut s, r, true, &[(0x1000, 0x1100)]);
    assert!(s.refills.voided.covers(0x1000, 0x1100), "the recorded bytes the skipped command overwrote");
    // A recorded write after it makes its own bytes.
    ImageStore::memory_written(&mut s, GuestRange { base: 0x1040, len: 0x10 });
    assert!(!s.refills.voided.covers(0x1000, 0x1100));
    assert!(s.refills.voided.covers(0x1000, 0x1040) && s.refills.voided.covers(0x1050, 0x1100));
    // A skipped write over memory no recorded command wrote voids nothing.
    let mut t = NativeImages::new();
    ImageStore::skipped_wrote(&mut t, r, false, &[]);
    assert!(!t.refills.voided.overlaps(0x1000, 0x1100));
}

/// A run whose bytes the GPU wrote: the arena refuses to read them, and holds them at a device place.
struct GpuWritten(crate::gpu::native_frame::issue::seam::fakes::OneRun);

impl Arena for GpuWritten {
    fn locate(&self, r: GuestRange) -> Result<crate::gpu::native_frame::issue::seam::BufRef, &'static str> {
        self.0.locate(r)
    }
    fn read(&self, _r: GuestRange, _out: &mut [u8]) -> Result<(), &'static str> {
        Err("desc_gpu_written_load")
    }
    fn save_hole(&self, r: GuestRange) -> Option<&str> {
        self.0.save_hole(r)
    }
    fn gpu_written(&self, _r: GuestRange) -> bool {
        true
    }
}









mod cover_ledger {
    use super::super::*;

    const BASE: u64 = 0x11_0000_0000;
    const E: (u32, u32) = (64, 32);

    fn unproven(l: &WriteLedger, holes: bool) -> Option<(&'static str, u32)> {
        l.unproven(BASE, 0, 0, (0, 1), holes, false)
    }

    #[test]
    fn rectangles_prove_a_level_when_together_they_are_the_level() {
        let mut l = WriteLedger::default();
        l.record_levels_must(BASE, 0, 0, (0, 1), &Must::Rect { rect: (0, 0, 64, 16), extent: E });
        assert_eq!(unproven(&l, true), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        assert!(l.is_recorded(BASE), "a partial write is still a write that touched the level");
        l.record_levels_must(BASE, 0, 0, (0, 1), &Must::Nothing);
        assert_eq!(unproven(&l, true), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        l.record_levels_must(BASE, 0, 0, (0, 1), &Must::Rect { rect: (0, 16, 64, 32), extent: E });
        assert_eq!(unproven(&l, true), None);
    }

    #[test]
    fn a_surface_the_save_proves_needs_no_write_and_loses_nothing_to_a_partial_one() {
        let mut l = WriteLedger::default();
        assert_eq!(unproven(&l, false), None);
        l.record_levels_must(BASE, 0, 0, (0, 1), &Must::Rect { rect: (0, 0, 4, 4), extent: E });
        assert_eq!(unproven(&l, false), None);
    }

    #[test]
    fn a_refused_writer_clears_only_with_the_whole_level() {
        let mut l = WriteLedger::default();
        l.record_levels(BASE, 0, 0, (0, 1));
        l.refuse_levels(BASE, 0, 0, (0, 1));
        assert_eq!(unproven(&l, false), Some((hole::READ_BEFORE_WRITE, 0)));
        l.record_levels_must(BASE, 0, 0, (0, 1), &Must::Rect { rect: (0, 0, 64, 16), extent: E });
        assert_eq!(unproven(&l, false), Some((hole::READ_BEFORE_WRITE, 0)));
        l.record_levels_must(BASE, 0, 0, (0, 1), &Must::Whole);
        assert_eq!(unproven(&l, false), None);
    }

    #[test]
    fn the_rows_of_a_parked_image_carry_its_cover() {
        let mut l = WriteLedger::default();
        l.record_levels_must(BASE, 0, 0, (0, 1), &Must::Rect { rect: (0, 0, 64, 16), extent: E });
        l.record_levels(BASE, 1, 1, (0, 1));
        let rows = l.take_rows(BASE);
        assert!(l.cover.is_empty() && !l.is_recorded(BASE));
        l.put_rows(BASE, rows);
        assert_eq!(unproven(&l, true), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        assert!(l.level_recorded(BASE, 1, (0, 1)) && !l.level_recorded(BASE, 0, (0, 1)));
    }
}

/// An arena with non-resident spans: `OneRun` plus the frame's PRT holes, read as the real arena reads them (zero bytes under a span: the device's value for a
/// non-resident region on a strict device, Vulkan `residencyNonResidentStrict`).
struct NonRes {
    run: crate::gpu::native_frame::issue::seam::fakes::OneRun,
    nonres: Vec<(u64, u64)>,
}

impl Arena for NonRes {
    fn locate(&self, r: GuestRange) -> Result<crate::gpu::native_frame::issue::seam::BufRef, &'static str> {
        self.run.locate(r)
    }
    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.run.read(r, out)
    }
    fn read_texture(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.run.read(r, out)?;
        for &(lo, hi) in &self.nonres {
            let (lo, hi) = (lo.max(r.base), hi.min(r.base + r.len));
            if lo < hi {
                out[(lo - r.base) as usize..(hi - r.base) as usize].fill(0);
            }
        }
        Ok(())
    }
    fn non_resident(&self, r: GuestRange) -> bool {
        self.nonres.iter().any(|&(lo, hi)| lo < r.base + r.len && r.base < hi)
    }
    fn save_hole(&self, r: GuestRange) -> Option<&str> {
        self.run.save_hole(r)
    }
}

/// `Arena::non_resident_spans` (piece prtb0skel): the default (found from `non_resident` alone) is the exact byte spans behind it, so it agrees with
/// `non_resident` on every range of one byte or more, and with the table cut (`non_resident_spans_of`) a saved arena answers by; over every
/// range of a small address space, for none, one, two touching, and several spans. Zero-length ranges hold no byte, so they have no span.
#[test]
fn non_resident_spans_default_agrees_with_non_resident_on_the_nonres_arena() {
    use crate::gpu::native_frame::issue::arena::{non_resident_of, non_resident_spans_by, non_resident_spans_of};
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    let sets: [&[(u64, u64)]; 5] = [&[], &[(10, 20)], &[(10, 20), (20, 30)], &[(3, 4), (9, 17), (40, 41), (62, 64)], &[(0, 64)]];
    for set in sets {
        let arena = NonRes { run: OneRun { base: 0, bytes: vec![0; 64], save_holes: Vec::new() }, nonres: set.to_vec() };
        for base in 0..70u64 {
            for len in 0..=70u64 {
                let r = GuestRange { base, len };
                let got = Arena::non_resident_spans(&arena, r);
                assert_eq!(got, non_resident_spans_by(r, &|x| Arena::non_resident(&arena, x)), "default {set:?} {base}+{len}");
                assert_eq!(got.is_empty(), len == 0 || !Arena::non_resident(&arena, r), "agrees with non_resident {set:?} {base}+{len}");
                // The table cut answers the same as the halving, merged where the table's spans touch.
                let mut cut = non_resident_spans_of(set, r);
                cut.dedup_by(|b, a| if a.1 == b.0 { a.1 = b.1; true } else { false });
                assert_eq!(got, cut, "table cut {set:?} {base}+{len}");
                if len > 0 {
                    assert_eq!(!cut.is_empty(), non_resident_of(set, r), "table cut vs non_resident_of {set:?} {base}+{len}");
                }
                assert!(got.iter().all(|s| s.0 >= base && s.1 <= base + len && s.0 < s.1) && got.windows(2).all(|w| w[0].1 < w[1].0), "inside the range, sorted, disjoint");
            }
        }
    }
    // Whole-address-space ranges do not overflow.
    let arena = NonRes { run: OneRun { base: 0, bytes: vec![0; 64], save_holes: Vec::new() }, nonres: vec![(10, 20)] };
    assert_eq!(Arena::non_resident_spans(&arena, GuestRange { base: 0, len: u64::MAX }), vec![(10, 20)]);
    assert_eq!(Arena::non_resident_spans(&arena, GuestRange { base: u64::MAX - 8, len: u64::MAX }), Vec::<(u64, u64)>::new());
}

/// Must change nothing: an arena with no non-resident span answers no spans, and the default `Arena::non_resident_spans` of the test fakes is empty.
#[test]
fn an_arena_with_no_non_resident_span_has_no_spans() {
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    let arena = NonRes { run: OneRun { base: 0, bytes: vec![0; 64], save_holes: Vec::new() }, nonres: Vec::new() };
    let plain = OneRun { base: 0, bytes: vec![0; 64], save_holes: Vec::new() };
    for (a, len) in [(0u64, 1u64), (0, 64), (5, 0), (63, 1), (u64::MAX - 8, 100)] {
        let r = GuestRange { base: a, len };
        assert!(Arena::non_resident_spans(&arena, r).is_empty() && Arena::non_resident_spans(&plain, r).is_empty());
    }
}

/// The ledger cell `Layer::DeviceValue` (a non-resident layer the image holds as the device's value, prtb5value): `classify_layer` never makes it (the image's own marks
/// do, `NativeImages::touch`); `first_touch` keeps a surface whose layer is one like a `Proven` layer where native did not write it, like a `Gpu` layer where native did, and
/// still replaces it on every other count (another spec, a hole made, a stale block, a layer the save proves next to native's own writes).
#[test]
fn a_device_value_layer_is_never_classified_and_is_kept_like_a_proven_or_gpu_layer_at_first_touch() {
    for k in [None, Some("gpu_image_contents"), Some("cpu_write_during_frame")] {
        for held in [true, false] {
            assert_ne!(classify_layer(k, held), Layer::DeviceValue);
        }
    }
    use Layer::{DeviceValue as D, Gpu, Other, Proven};
    // Native did not write it: rule 4 keeps Proven and DeviceValue layers (nothing to upload); rule 5 keeps Gpu and DeviceValue layers of a saved-GPU image.
    assert_eq!(first_touch(&facts(&[D])), Touch::Keep);
    assert_eq!(first_touch(&facts(&[Proven, D, Proven])), Touch::Keep);
    assert_eq!(first_touch(&facts(&[Gpu, D])), Touch::Replace, "Gpu next to DeviceValue is rule 5's, which needs saved_gpu");
    assert_eq!(first_touch(&TouchFacts { saved_gpu: true, ..facts(&[Gpu, D]) }), Touch::Keep);
    assert_eq!(first_touch(&TouchFacts { saved_gpu: true, incomplete: true, ..facts(&[Gpu, D]) }), Touch::KeepNamed);
    // Native wrote it: Gpu and DeviceValue layers (the save proves no byte there) keep it; a Proven or Other layer replaces it, as before.
    assert_eq!(first_touch(&TouchFacts { native_made: true, ..facts(&[D, Gpu]) }), Touch::Keep);
    assert_eq!(first_touch(&TouchFacts { native_made: true, created_holes: true, ..facts(&[D]) }), Touch::KeepNamed);
    assert_eq!(first_touch(&TouchFacts { native_made: true, ..facts(&[D, Proven]) }), Touch::Replace);
    assert_eq!(first_touch(&TouchFacts { native_made: true, ..facts(&[D, Other]) }), Touch::Replace);
    // Every other count still replaces.
    assert_eq!(first_touch(&TouchFacts { created_holes: true, ..facts(&[D]) }), Touch::Replace);
    assert_eq!(first_touch(&TouchFacts { stale: true, ..facts(&[Proven, D]) }), Touch::Replace);
    assert_eq!(first_touch(&TouchFacts { same_spec: false, ..facts(&[D]) }), Touch::Replace);
    assert_eq!(first_touch(&facts(&[Other, D])), Touch::Replace);
    // Must change nothing: the cases without it are as before.
    assert_eq!(first_touch(&facts(&[Proven])), Touch::Keep);
    assert_eq!(first_touch(&facts(&[Gpu])), Touch::Replace);
    assert_eq!(first_touch(&TouchFacts { native_made: true, ..facts(&[Gpu]) }), Touch::Keep);
    assert_eq!(first_touch(&TouchFacts { native_made: true, ..facts(&[Proven]) }), Touch::Replace);
}

#[test]
fn a_texture_with_no_non_resident_span_is_the_same_whatever_the_proof() {
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    let s = texture_spec(&view_tsharp(6, 1, 5, 2)).unwrap();
    let layout = s.layout.as_ref().unwrap();
    let base = s.t.base;
    let bytes: Vec<u8> = (0..2 * layout.slice_size as usize).map(|i| (i * 7) as u8).collect();
    let arena = NonRes { run: OneRun { base, bytes, save_holes: Vec::new() }, nonres: Vec::new() };
    let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
    let done = upload_layers_from(0, base, 2, layout, None, &arena, &mut names, &mut staging, &mut regions);
    assert!(names.is_empty() && done.len() == 2);
    // The same arena without the non-resident table reads the same bytes: the nonres arena adds nothing where no span is non-resident.
    let plain = OneRun { base, bytes: (0..2 * layout.slice_size as usize).map(|i| (i * 7) as u8).collect(), save_holes: Vec::new() };
    let (mut names2, mut staging2, mut regions2) = (BTreeSet::new(), Vec::new(), Vec::new());
    let done2 = upload_layers_from(0, base, 2, layout, None, &plain, &mut names2, &mut staging2, &mut regions2);
    assert_eq!((&names, &done, &staging, regions.iter().map(|r| (r.mip, r.layer, r.buffer_offset)).collect::<Vec<_>>()), (&names2, &done2, &staging2, regions2.iter().map(|r| (r.mip, r.layer, r.buffer_offset)).collect::<Vec<_>>()));
    // And it marks no layer: the cells an image made from it has are today's.
    assert!(device_value_layers(0, base, 2, layout, None, &done, &arena).is_empty());
}



/// `view_offer` is the device's report: `imageCubeArray` from the offer and the two `VK_EXT_image_2d_view_of_3d` features from the device creation; a
/// made-up report decides the same on any card (`view_offer_of`). Every value of the three answers gives the offer it names, none is a vendor's. Where it
/// must change nothing: a process with no device offers neither 2D view of a volume.
#[test]
fn the_view_offer_is_the_devices_report_and_a_made_up_report_decides_alike() {
    for bits in 0..8u8 {
        let (cube, sampled, storage) = (bits & 1 != 0, bits & 2 != 0, bits & 4 != 0);
        let offer = view_offer_of(cube, sampled, storage);
        assert_eq!((offer.cube_array, offer.sampled_2d_of_3d, offer.storage_2d_of_3d), (cube, sampled, storage), "{bits:03b}");
    }
    // The device's two features, through the accessor a device creation fills: each is its own descriptor kind.
    for (sampler, image) in [(false, false), (true, false), (false, true), (true, true)] {
        crate::gpu::vk::made_up_image_2d_view_of_3d(Some((sampler, image)));
        let offer = view_offer();
        assert_eq!((offer.sampled_2d_of_3d, offer.storage_2d_of_3d), (sampler, image));
    }
    crate::gpu::vk::made_up_image_2d_view_of_3d(None);
    let offer = view_offer();
    assert_eq!((offer.sampled_2d_of_3d, offer.storage_2d_of_3d), (false, false), "no device");
}

/// `view_form_built`: every pair `translate::view_need` has a view for but the volume as 2D (whose image flag is the create info's), and the pair a stage
/// agrees with its T# on; nothing Vulkan has no view for.
#[test]
fn the_views_the_engine_builds_are_the_views_vulkan_makes_but_the_volume_as_2d() {
    use rdna::translate::{ImageDim::*, ViewNeed, view_need};
    let all = [D1, D2, D3, Cube, CubeArray, D1Array, D2Array, D2Msaa, D2MsaaArray];
    for from in all {
        for to in all {
            let built = view_form_built(from, to);
            let expect = from == to || matches!(view_need(from, to), Some(ViewNeed::Plain | ViewNeed::CubeCompatible));
            assert_eq!(built, expect, "{from:?} as {to:?}");
        }
    }
    assert!(!view_form_built(D3, D2));
    assert!(view_form_built(D2, D2Array) && view_form_built(D1, D1Array) && view_form_built(D2Msaa, D2MsaaArray));
    assert!(view_form_built(D2Array, D2) && view_form_built(Cube, D2Array) && view_form_built(D2Array, CubeArray));
    assert!(!view_form_built(D2, Cube) && !view_form_built(D1, D2) && !view_form_built(D3, D2Array) && !view_form_built(D2Msaa, D2));
}
