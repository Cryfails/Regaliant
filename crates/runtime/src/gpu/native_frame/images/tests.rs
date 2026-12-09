//! The pure parts of lane D's image store: T# decode, target registers, upload planning. (The device part is
//! checked by `--native-replay <save> --frame i --textures`, which makes the real surfaces and reads them back.)

use super::*;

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
fn texture_spec_reads_the_games_words() {
    let s = texture_spec(&good()).unwrap();
    assert_eq!((s.format, s.dim, s.levels, s.layers), (vk::Format::R8G8B8A8_UNORM, Dim::D2, 1, 1));
    assert_eq!((s.t.width, s.t.height, s.t.sw_mode), (64, 32, 9));
    assert_eq!((s.base_level, s.view_levels, s.base_layer, s.view_layers), (0, 1, 0, 1));
    assert_eq!((s.swizzle.r, s.swizzle.g, s.swizzle.b, s.swizzle.a), (vk::ComponentSwizzle::R, vk::ComponentSwizzle::G, vk::ComponentSwizzle::B, vk::ComponentSwizzle::A));
    assert_eq!(s.layout.as_ref().unwrap().size(1), 64 * 1024);
}

/// A 2D T# the stage's code reads as a 2D array of slice 0 (`ImageUses::array_form`) is the one-layer 2D-array view of its layer,
/// and one the code reads in both forms in a draw is refused. A 2D-array T# and a plain read of a 2D T# are as they were.
#[test]
fn a_2d_t_sharp_read_as_a_2d_array_is_a_one_layer_array() {
    fn plain_only() -> ImageUses {
        ImageUses { store: true, plain_form: true, ..Default::default() }
    }
    let array = ImageUses { sample: true, array_form: true, ..Default::default() };
    let s = texture_spec_view(&good(), false, array, false).unwrap();
    assert_eq!((s.dim, s.layers, s.base_layer, s.view_layers, s.levels), (Dim::D2Array, 1, 0, 1, 1));
    let both = ImageUses { plain_form: true, ..array };
    assert_eq!(texture_spec_view(&good(), false, both, false).unwrap_err(), name::IMAGE_VIEW_FORMS_DIFFER);
    // A storage view of the array form is the one-layer array too (one level, the T#'s base layer), and both forms are refused there too.
    let st = texture_spec_view(&good(), false, array, true).unwrap();
    assert_eq!((st.dim, st.layers, st.base_layer, st.view_layers, st.view_levels), (Dim::D2Array, 1, 0, 1, 1));
    assert_eq!(texture_spec_view(&good(), false, both, true).unwrap_err(), name::IMAGE_VIEW_FORMS_DIFFER);
    assert_eq!(texture_spec_view(&good(), false, plain_only(), true).unwrap().dim, Dim::D2);
    // The plain form, and the default uses, are the 2D view as before.
    let plain = ImageUses { sample: true, plain_form: true, ..Default::default() };
    assert_eq!(texture_spec_view(&good(), false, plain, false).unwrap().dim, Dim::D2);
    assert_eq!(texture_spec(&good()).unwrap().dim, Dim::D2);
    // A 2D-array T# is an array with or without the flag.
    let mut a = good();
    a[3] = (a[3] & 0x0fff_ffff) | (13 << 28);
    a[4] = 3;
    let s = texture_spec_view(&a, false, array, false).unwrap();
    assert_eq!((s.dim, s.layers), (Dim::D2Array, 4));
}

#[test]
fn texture_spec_names_what_it_cannot_map() {
    let n = |w: [u32; 8]| texture_spec(&w).unwrap_err();
    assert_eq!(n(with(6, 1 << 10)), name::TEXTURE_WORDS);
    assert_eq!(n(with(7, 0x8000)), name::TEXTURE_WORDS);
    assert_eq!(n(with(5, 1)), name::TEXTURE_WORDS);
    // Type 10 is a volume now (mode 9, one level): a 64x32 one slice deep.
    let v = texture_spec(&with(3, (good()[3] & 0x0fff_ffff) | (10 << 28))).unwrap();
    assert_eq!((v.dim, v.depth, v.layers, v.levels), (Dim::D3, 1, 1, 1));
    assert_eq!(v.layout.as_ref().unwrap().slice_size, 64 * 32 * 16 * 4);
    for ty in [0u32, 1, 8, 12, 14, 15] {
        assert_eq!(n(with(3, (good()[3] & 0x0fff_ffff) | (ty << 28))), name::TEXTURE_TYPE, "type {ty}");
    }
    // A format with no Vulkan format; a selector the view cannot express (2); a base that is zero.
    assert_eq!(n(with(1, (good()[1] & !(0x1ff << 20)) | (3 << 20))), name::TEXTURE_FORMAT);
    assert_eq!(n(with(3, (good()[3] & !0xfff) | 2)), name::TEXTURE_DST_SEL);
    assert_eq!(n(with(0, 0)), name::TEXTURE_BASE);
    // Last level past the chain; last below base; more levels than 64 texels can have.
    let mut past = good();
    past[5] = 1 << 4;
    past[3] |= 3 << 16;
    assert_eq!(n(past), name::TEXTURE_MIPS);
    assert_eq!(n(with(3, (good()[3] & !(0xff << 12)) | (3 << 12) | (2 << 16))), name::TEXTURE_MIPS);
    assert_eq!(n(with(5, 9 << 4)), name::TEXTURE_MIPS);
}

#[test]
fn texture_spec_cube_array_and_mips() {
    // A cube (depth field 5 = six faces), three mips (MAX_MIP 2, last level 2).
    let mut w = good();
    w[3] = (w[3] & 0x0fff_ffff) | (11 << 28) | (2 << 16);
    w[4] = 5;
    w[5] = 2 << 4;
    let s = texture_spec(&w).unwrap();
    assert_eq!((s.dim, s.levels, s.layers, s.view_levels, s.view_layers), (Dim::Cube, 3, 6, 3, 6));
    // A cube whose layer count is not a multiple of six is not a cube.
    w[4] = 6;
    assert_eq!(texture_spec(&w).unwrap_err(), name::TEXTURE_TYPE);
    // A 2D array with a base layer: the view starts there.
    let mut a = good();
    a[3] = (a[3] & 0x0fff_ffff) | (13 << 28);
    a[4] = 7 | (2 << 16);
    let s = texture_spec(&a).unwrap();
    assert_eq!((s.dim, s.layers, s.base_layer, s.view_layers), (Dim::D2Array, 8, 2, 6));
    // An array of the game's mode 27 has a layout: the slice XOR is modelled.
    let mut x = good();
    x[3] = (x[3] & !(0x1f << 20) & 0x0fff_ffff) | (13 << 28) | (27 << 20);
    x[4] = 3;
    let s = texture_spec(&x).unwrap();
    assert_eq!(s.layout.unwrap().slice_size, 65536);
}

#[test]
fn swizzle_selectors() {
    let m = swizzle_of(0xfac).unwrap();
    assert_eq!((m.r, m.g, m.b, m.a), (vk::ComponentSwizzle::R, vk::ComponentSwizzle::G, vk::ComponentSwizzle::B, vk::ComponentSwizzle::A));
    let m = swizzle_of(0 | (1 << 3) | (7 << 6) | (4 << 9)).unwrap();
    assert_eq!((m.r, m.g, m.b, m.a), (vk::ComponentSwizzle::ZERO, vk::ComponentSwizzle::ONE, vk::ComponentSwizzle::A, vk::ComponentSwizzle::R));
    assert!(swizzle_of(2).is_none() && swizzle_of(3 << 3).is_none());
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

#[test]
fn color_target_from_cb_registers() {
    let mut r = Regs::new();
    // Slot 1: RGBA16F (format 12, float 7), base 0x10bf900000 >> 8, 3840x2160, swizzle mode 27, DCC.
    let slot = 1u32;
    set(&mut r, 0x28C60 + 0x3C * slot, 0x10bf_9000_00u64.wrapping_shr(8) as u32);
    set(&mut r, 0x28E40 + 4 * slot, 0);
    set(&mut r, 0x28C70 + 0x3C * slot, (12 << 2) | (7 << 8) | (1 << 28));
    set(&mut r, 0x28EC0 + 4 * slot, (3839 << 14) | 2159);
    set(&mut r, 0x28EE0 + 4 * slot, 27 << 14);
    let t = color_target_spec(&r, slot).unwrap();
    assert_eq!(t, TargetSpec { base: 0x10bf900000, format: vk::Format::R16G16B16A16_SFLOAT, width: 3840, height: 2160, layers: 1, slice: 0, slice_count: 1, sw_mode: 27, compressed: true, stencil: false, stencil_base: 0, stencil_tiled: false, stencil_sw_mode: 0 });
    assert_eq!(color_target_spec(&r, 0).unwrap_err(), name::TARGET_UNBOUND);
    assert_eq!(color_target_spec(&r, 8).unwrap_err(), name::TARGET_UNBOUND);
    // A format with no Vulkan format; a mip; an array.
    let info = 0x28C70 + 0x3C * slot;
    set(&mut r, info, (30 << 2) | (7 << 8));
    assert_eq!(color_target_spec(&r, slot).unwrap_err(), name::TARGET_FORMAT);
    set(&mut r, info, (12 << 2) | (7 << 8));
    set(&mut r, 0x28C6C + 0x3C * slot, 2 << 26);
    assert_eq!(color_target_spec(&r, slot).unwrap_err(), name::TARGET_VIEW);
    // A 3D surface; a view that ends before it starts.
    set(&mut r, 0x28C6C + 0x3C * slot, 0);
    set(&mut r, 0x28EE0 + 4 * slot, (27 << 14) | (2 << 24));
    assert_eq!(color_target_spec(&r, slot).unwrap_err(), name::TARGET_VIEW);
    set(&mut r, 0x28EE0 + 4 * slot, 27 << 14);
    set(&mut r, 0x28C6C + 0x3C * slot, 3 | (1 << 13));
    assert_eq!(color_target_spec(&r, slot).unwrap_err(), name::TARGET_VIEW);
}

#[test]
fn colour_target_refuses_endian_and_unproven_srgb_formats() {
    let mut r = Regs::new();
    let slot = 1u32;
    set(&mut r, 0x28C60 + 0x3C * slot, 0x10bf_9000);
    set(&mut r, 0x28EC0 + 4 * slot, (63 << 14) | 31);
    set(&mut r, 0x28EE0 + 4 * slot, 27 << 14);
    let info = 0x28C70 + 0x3C * slot;
    // ENDIAN 2 is refused whatever the format; ENDIAN 0 is as before.
    set(&mut r, info, (10 << 2) | (6 << 8) | 2);
    assert_eq!(color_target_spec(&r, slot).unwrap_err(), name::TARGET_ENDIAN);
    set(&mut r, info, (10 << 2) | (6 << 8));
    assert_eq!(color_target_spec(&r, slot).unwrap().format, vk::Format::R8G8B8A8_SRGB);
    // SRGB number type on the 8 and 8_8 formats is refused; on 8_8_8_8 it is not.
    for fmt in [1u32, 3] {
        set(&mut r, info, (fmt << 2) | (6 << 8));
        assert_eq!(color_target_spec(&r, slot).unwrap_err(), name::TARGET_FORMAT, "format {fmt}");
    }
    // The same formats with another number type are as before.
    set(&mut r, info, (1 << 2) | (4 << 8));
    assert_eq!(color_target_spec(&r, slot).unwrap().format, vk::Format::R8_UINT);
}

#[test]
fn depth_target_with_stencil_needs_the_float_z_format() {
    let mut r = Regs::new();
    set(&mut r, 0x28048, 0x10d2_9600);
    set(&mut r, 0x2801C, 1919 | (1079 << 16));
    set(&mut r, 0x28044, 1);
    // Z_32_FLOAT (3) with stencil is D32S8; Z_16 (1) with stencil is refused.
    set(&mut r, 0x28040, 0x183);
    assert_eq!(depth_target_spec(&r).unwrap().format, vk::Format::D32_SFLOAT_S8_UINT);
    set(&mut r, 0x28040, 0x181);
    assert_eq!(depth_target_spec(&r).unwrap_err(), name::TARGET_ZS_FORMAT);
    // Without stencil, Z_16 is still D16.
    set(&mut r, 0x28044, 0);
    assert_eq!(depth_target_spec(&r).unwrap().format, vk::Format::D16_UNORM);
}

#[test]
fn colour_slots_on_one_array_share_its_layers() {
    // The title's G3: slots 1 to 3 are slices 1, 2, 3 of one R32_UINT surface (CB_COLORn_VIEW = start | max << 13).
    let mut r = Regs::new();
    for slot in 1..=3u32 {
        set(&mut r, 0x28C60 + 0x3C * slot, 0x10d9_0400);
        set(&mut r, 0x28C70 + 0x3C * slot, (4 << 2) | (4 << 8));
        set(&mut r, 0x28C6C + 0x3C * slot, slot | (slot << 13));
        set(&mut r, 0x28EC0 + 4 * slot, (3839 << 14) | 2159);
        set(&mut r, 0x28EE0 + 4 * slot, 27 << 14);
    }
    for slot in 1..=3u32 {
        let t = color_target_spec(&r, slot).unwrap();
        assert_eq!((t.base, t.format, t.layers, t.slice, t.slice_count), (0x10d9040000, vk::Format::R32_UINT, 4, slot, 1), "slot {slot}");
    }
}

#[test]
fn depth_target_from_db_registers() {
    let mut r = Regs::new();
    assert_eq!(depth_target_spec(&r).unwrap_err(), name::TARGET_UNBOUND);
    // D32 float, swizzle mode 24 (bits 8:4 of 0x183), HTILE on, 1920x1080, base 0x10d2960000.
    set(&mut r, 0x28040, 0xa000_0183);
    set(&mut r, 0x28048, 0x10d2_9600u32 >> 0);
    set(&mut r, 0x28068, 0);
    set(&mut r, 0x2801C, 1919 | (1079 << 16));
    let t = depth_target_spec(&r).unwrap();
    assert_eq!((t.format, t.width, t.height, t.sw_mode, t.compressed, t.stencil), (vk::Format::D32_SFLOAT, 1920, 1080, 24, true, false));
    assert_eq!(t.stencil_base, 0, "no stencil bound: no stencil plane");
    // Stencil bound: D32 with S8, its plane at DB_STENCIL_READ_BASE (the title's 0x10c9860000 = 0x10c98600 << 8).
    set(&mut r, 0x28044, 1);
    set(&mut r, 0x2804C, 0x10c9_8600);
    assert_eq!(depth_target_spec(&r).unwrap().format, vk::Format::D32_SFLOAT_S8_UINT);
    assert_eq!(depth_target_spec(&r).unwrap().stencil_base, 0x10c9860000);
    // A slice other than the first is not modelled.
    set(&mut r, 0x28008, 1);
    assert_eq!(depth_target_spec(&r).unwrap_err(), name::TARGET_VIEW);
}

#[test]
fn detile_slice_gives_every_mip_back() {
    // 40x24 RGBA8 in 64 KiB S, three mips (inside one block so the tail rule is not involved).
    let desc = SurfaceDesc { sw_mode: 9, format: 56, width: 40, height: 24, levels: 3, slices: 1, linear_pitch: None };
    let layout = NativeLayout::for_game(&desc).unwrap();
    let mut tiled = vec![0u8; layout.slice_size as usize];
    let mips: Vec<Vec<u8>> = layout.mips.iter().enumerate().map(|(i, m)| (0..m.width * m.height * 4).map(|k| (k as usize * 7 + i * 31) as u8).collect()).collect();
    for (i, lin) in mips.iter().enumerate() {
        layout.tile_mip(lin, i, 0, &mut tiled).unwrap();
    }
    let (mut staging, mut regions) = (Vec::new(), Vec::new());
    detile_slice(&layout, &tiled, 2, &mut staging, &mut regions);
    assert_eq!(regions.len(), 3);
    for (i, r) in regions.iter().enumerate() {
        assert_eq!((r.mip, r.layer, r.width, r.height), (i as u32, 2, (40u32 >> i).max(1), (24u32 >> i).max(1)));
        assert_eq!(r.buffer_offset % 16, 0);
        let n = mips[i].len();
        assert_eq!(&staging[r.buffer_offset as usize..r.buffer_offset as usize + n], mips[i].as_slice(), "mip {i}");
    }
}

#[test]
fn compressed_hole_is_all_ones_per_block() {
    let (mut staging, mut regions) = (vec![1u8; 5], Vec::new());
    // 10x6 BC1 (8 bytes a block), two mips, layers 1 and 3.
    compressed_hole(10, 6, 2, [1u32, 3], 8, &mut staging, &mut regions);
    assert_eq!(regions.len(), 4);
    assert_eq!((regions[0].mip, regions[0].layer, regions[0].width, regions[0].height, regions[0].buffer_offset), (0, 1, 10, 6, 16));
    // Mip 0: 3x2 blocks of 8 bytes; mip 1: 5x3 texels, 2x1 blocks.
    assert_eq!(regions[1].buffer_offset, 16 + 48);
    assert_eq!(regions[2].layer, 3);
    assert!(staging[16..].iter().all(|&b| b == 0xFF));
    assert_eq!(staging.len(), 16 + 2 * (48 + 16));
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

const S: ImageUses = ImageUses { sample: true, gather: false, fetch: false, store: false, other: false, forms: 0, array_form: false, plain_form: false, compared: false, prt_proven: false, prt_unproven: false, reach: crate::gpu::native_frame::issue::seam::LevelReach { known: false, whole: false, gather: false, lo: 0, hi: 0 } };
const G: ImageUses = ImageUses { sample: false, gather: true, fetch: false, store: false, other: false, forms: 0, array_form: false, plain_form: false, compared: false, prt_proven: false, prt_unproven: false, reach: crate::gpu::native_frame::issue::seam::LevelReach { known: false, whole: false, gather: false, lo: 0, hi: 0 } };
const F: ImageUses = ImageUses { sample: false, gather: false, fetch: true, store: false, other: false, forms: 0, array_form: false, plain_form: false, compared: false, prt_proven: false, prt_unproven: false, reach: crate::gpu::native_frame::issue::seam::LevelReach { known: false, whole: false, gather: false, lo: 0, hi: 0 } };
const SGF: ImageUses = ImageUses { sample: true, gather: true, fetch: true, store: false, other: false, forms: 0, array_form: false, plain_form: false, compared: false, prt_proven: false, prt_unproven: false, reach: crate::gpu::native_frame::issue::seam::LevelReach { known: false, whole: false, gather: false, lo: 0, hi: 0 } };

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

#[test]
fn texture_spec_reads_resource_level_perf_mod_and_dcc() {
    assert_eq!(unread_field(&TITLE_A), None);
    assert_eq!(unread_field(&TITLE_B), None);
    for w in TITLE_ASSETS {
        assert_eq!(unread_field(&w), None, "{w:08x?}");
    }
    // The decode takes them whatever the resource level bit says; `dcc` is set for A only.
    assert!(texture_spec(&TITLE_A).unwrap().dcc);
    assert!(!texture_spec(&TITLE_B).unwrap().dcc);
    for w in TITLE_ASSETS {
        assert!(!texture_spec(&w).unwrap().dcc, "{w:08x?}");
    }
}

/// Where it matters: the title's run-time chain T# (resource level bit 0, perf_mod 7, 32_FLOAT, sw 9) decodes to the same
/// format, dimension, levels, view range, swizzle and layout as the same words with the bit set, for a store use.
#[test]
fn resource_level_bit_does_not_change_the_decode() {
    let store = ImageUses { store: true, forms: envelope::F_STORE, ..Default::default() };
    let chain = [0x1102_7a00, 0xc160_0000, 0x010d_c1df, 0x9098_0924, 0, 0x0070_0080, 0, 0];
    assert_eq!(chain[2] >> 31, 0);
    let (z, o) = (texture_spec_for(&chain, store).unwrap(), texture_spec_for(&with_level(chain, 1), store).unwrap());
    assert_eq!((z.format, z.dim, z.levels, z.layers), (o.format, o.dim, o.levels, o.layers));
    assert_eq!((z.base_level, z.view_levels, z.base_layer, z.view_layers), (o.base_level, o.view_levels, o.base_layer, o.view_layers));
    assert_eq!((z.swizzle.r, z.swizzle.g, z.swizzle.b, z.swizzle.a), (o.swizzle.r, o.swizzle.g, o.swizzle.b, o.swizzle.a));
    assert_eq!((z.t.width, z.t.height, z.t.sw_mode), (o.t.width, o.t.height, o.t.sw_mode));
    assert_eq!(z.layout.as_ref().map(|l| l.size(z.levels)), o.layout.as_ref().map(|l| l.size(o.levels)));
    assert_eq!(z.format, vk::Format::R32_SFLOAT);
}

/// Must change nothing: the asset T# (bit 31 = 1, 8_8_8_8_UNORM 1024x1024, 11 levels) decodes as before, and an MSAA type
/// refuses the same way with either value of the bit.
#[test]
fn resource_level_bit_changes_nothing_else() {
    let asset = TITLE_ASSETS[1];
    assert_eq!(asset[2] >> 31, 1);
    let s = texture_spec(&asset).unwrap();
    assert_eq!((s.format, s.dim, s.levels, (s.t.width, s.t.height)), (vk::Format::R8G8B8A8_UNORM, Dim::D2, 11, (1024, 1024)));
    for level in [0, 1] {
        assert_eq!(texture_spec(&tsharp(14, 56, (256, 256), (0, 0, 0), false, level)).unwrap_err(), name::TEXTURE_TYPE);
    }
}

/// Where it must change nothing: bits no source proves still refuse, and the DCC fields are read only with the
/// compression bit set and only from bit 15 of w6.
#[test]
fn texture_spec_still_refuses_unproven_bits() {
    let unread = |w: [u32; 8]| unread_field(&w).map(|f| f.0);
    // w2 bits 28, 29 (height high bits that must be zero) and 30 (reserved).
    for (bit, field) in [(28, "height_hi_gap"), (29, "height_hi_gap"), (30, "w2_bit30")] {
        assert_eq!(unread(with(2, good()[2] | (1 << bit))), Some(field), "w2 bit {bit}");
    }
    // w5 bits that are not perf_mod or LOD_HDW_CNT_EN (bit 25): the low byte (array pitch and below), bits 23, 24 and 26.
    assert_eq!(unread(with(5, 1 << 8)), Some("w5_upper"));
    assert_eq!(unread(with(5, 1 << 23)), Some("w5_upper"));
    assert_eq!(unread(with(5, 1 << 24)), Some("w5_upper"));
    assert_eq!(unread(with(5, 1 << 26)), Some("w5_upper"));
    assert_eq!(unread(with(5, 1 << 31)), Some("w5_upper"));
    assert_eq!(unread(with(5, 1)), Some("array_pitch"));
    // perf_mod alone (all 8 values) and w2 bit 31 alone are read.
    for v in 0..8u32 {
        assert_eq!(unread(with(5, v << 20)), None, "perf_mod {v}");
    }
    assert_eq!(unread(with(2, good()[2] | (1 << 31))), None);
    // LOD_HDW_CNT_EN (w5 bit 25) and COUNTER_BANK_ID (w6 bits 7:0), measured to feed no texel: read, whatever the value.
    assert_eq!(unread(with(5, 1 << 25)), None);
    for bank in 0..256u32 {
        assert_eq!(unread(with(6, bank)), None, "bank {bank}");
    }
    assert_eq!(unread(with(5, (1 << 25) | (3 << 20))), None);
    // The M2 frames' w6 values (0x5b, 0x88, 0xd7) are banks: read.
    assert!(texture_spec(&with(6, 0x5b)).is_ok());
    assert!(texture_spec(&with(5, 1 << 25)).is_ok());
    // The hardware cache hint can be any of its four values, independently of the counter bank.
    for value in 0..4 {
        assert!(texture_spec(&with(6, 0x5b | (value << 8))).is_ok());
    }
    assert_eq!(unread(with(6, 0x8000_00d7)), Some("w6"));
    // DCC fields without the compression bit: w6 above the bank and w7 refuse.
    assert_eq!(unread(with(6, 0x00f6_0000 & !DCC_ENABLE)), Some("w6"));
    assert_eq!(unread(with(7, 0x0010_ea7f)), Some("w7"));
    assert_eq!(texture_spec(&with(6, 0x45b)).unwrap_err(), name::TEXTURE_WORDS);
    // With the compression bit set: w6 bits 10-14 still refuse. The bank, cache hint and DCC fields are read.
    let mut dcc = TITLE_A;
    assert_eq!(unread(dcc), None);
    dcc[6] |= 0xff;
    assert_eq!(unread(dcc), None);
    dcc[6] = TITLE_A[6] | (1 << 8);
    assert_eq!(unread(dcc), None);
    dcc[6] = TITLE_A[6] | (1 << 14);
    assert_eq!(unread(dcc), Some("w6"));
    // w7 alone, without the compression bit in w6, refuses.
    let mut w7 = TITLE_A;
    w7[6] = 0;
    assert_eq!(unread(w7), Some("w7"));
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
fn the_view_interval_is_the_levels_between_base_and_last() {
    let s = texture_spec(&view_tsharp(6, 1, 5, 1)).unwrap();
    let layout = s.layout.as_ref().unwrap();
    let v = view_fill(&s).expect("a 2D view has an interval");
    assert_eq!((v.base_level, v.last_level), (1, 5));
    // The interval holds mip 1 (its end is the upper bound) and every smaller mip, and nothing of mip 0.
    let m1 = &layout.mips[1];
    assert_eq!(v.hi, m1.offset + ((m1.pitch as u64 * m1.padded_height as u64) << layout.elem_log2));
    assert!(v.hi < layout.slice_size && layout.mips[0].offset >= v.hi);
    assert_eq!(v.lo, 0, "the last level is in the mip tail: the tail block comes first");
    // The whole chain is the interval [0, slice) (BASE_LEVEL 0): the same bytes as before.
    let full = view_fill(&texture_spec(&view_tsharp(6, 0, 5, 1)).unwrap()).unwrap();
    assert_eq!((full.lo, full.hi), (0, layout.slice_size));
    // A view that ends above the tail starts at that mip's offset.
    let up = view_fill(&texture_spec(&view_tsharp(6, 0, 1, 1)).unwrap()).unwrap();
    assert_eq!(up.lo, layout.mips[1].offset);
    assert_eq!(up.hi, layout.slice_size);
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
fn a_gap_inside_the_view_or_a_save_hole_at_the_base_is_still_named() {
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    let s = texture_spec(&view_tsharp(6, 1, 5, 1)).unwrap();
    let layout = s.layout.as_ref().unwrap();
    let v = view_fill(&s).unwrap();
    let base = s.t.base;
    let run = |len: u64, holes: Vec<(GuestRange, String)>| OneRun { base, bytes: vec![0u8; len as usize], save_holes: holes };
    // The run stops inside the view interval: a gap, named, nothing uploaded.
    let (mut names, mut st, mut rg) = (BTreeSet::new(), Vec::new(), Vec::new());
    let done = upload_layers(base, 1, layout, Some(&v), &run(v.hi - 16, Vec::new()), &mut names, &mut st, &mut rg);
    assert!(done.is_empty() && rg.is_empty() && !names.is_empty(), "{names:?}");
    // The save names the texture as GPU written at its base, which is below the view's bytes (lo is 0 here, so a view
    // that starts above the base is the case that needs the explicit probe; use a view whose last level is 1).
    let up = texture_spec(&view_tsharp(6, 0, 1, 1)).unwrap();
    let uv = view_fill(&up).unwrap();
    assert!(uv.lo > 0);
    let ghole = vec![(GuestRange { base, len: 1 }, "gpu_image_contents".to_string())];
    let (mut names, mut st, mut rg) = (BTreeSet::new(), Vec::new(), Vec::new());
    let done = upload_layers(base, 1, up.layout.as_ref().unwrap(), Some(&uv), &run(layout.slice_size, ghole), &mut names, &mut st, &mut rg);
    assert!(done.is_empty());
    assert_eq!(names.into_iter().collect::<Vec<_>>(), vec![hole::READ_BEFORE_WRITE.to_string()]);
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

#[test]
fn a_view_outside_the_filled_levels_is_refused_by_name() {
    // The surface was made by a T# viewing levels 1 to 3: a later T# of the same base viewing 1 to 3 or 2 to 3 is
    // inside, 0 to 3 or 1 to 4 is not. The refusal is `texture_view_unfilled`; `view()` binds a VkImageView of exactly
    // base_level..=last_level, so a lookup through a T# inside the filled levels cannot reach a level outside them.
    assert!(levels_filled((1, 3), 1, 3));
    assert!(levels_filled((1, 3), 2, 3));
    assert!(!levels_filled((1, 3), 0, 3));
    assert!(!levels_filled((1, 3), 1, 4));
    assert_eq!(name::TEXTURE_VIEW_UNFILLED, "texture_view_unfilled");
    // The interval a new image counts as filled: the creating view's when the save proved what it looked up, else every level
    // (the hole pattern is everywhere, named: the contents proof answers for each level).
    assert_eq!(filled_interval(Some((1, 3)), true, false, false, 9), (1, 3));
    assert_eq!(filled_interval(Some((1, 3)), true, false, true, 9), (0, 8), "the save named a hole: the pattern is everywhere");
    assert_eq!(filled_interval(Some((1, 3)), true, true, false, 9), (0, 8), "a start hole");
    assert_eq!(filled_interval(Some((1, 3)), false, false, false, 9), (0, 8), "no layout");
    assert_eq!(filled_interval(None, true, false, false, 9), (0, 8));
    // A layout the old and the native tiling disagree on gives no interval (the whole slice is read: never trusted).
    let mut s = texture_spec(&view_tsharp(6, 1, 5, 1)).unwrap();
    s.layers = 2;
    assert!(view_fill(&s).is_none());
}

fn facts(layers: &[Layer]) -> TouchFacts<'_> {
    TouchFacts { same_spec: true, native_made: false, saved_gpu: false, layers, created_holes: false, stale: false, incomplete: false }
}

#[test]
fn first_touch_follows_the_cases() {
    use Layer::*;
    // 1. Another spec: replaced, whatever else is true.
    assert_eq!(first_touch(&TouchFacts { same_spec: false, native_made: true, ..facts(&[Gpu]) }), Touch::Replace);
    // 2. Native wrote it and the save names GPU contents (or holds no bytes) on every layer: kept; named when the drawing
    //    is not known whole (the frame had holes, or it was made with holes), else not.
    let native = |layers: &'static [Layer], created_holes, incomplete| first_touch(&TouchFacts { native_made: true, created_holes, incomplete, ..facts(layers) });
    assert_eq!(native(&[Gpu], false, false), Touch::Keep);
    assert_eq!(native(&[Gpu], true, false), Touch::KeepNamed);
    assert_eq!(native(&[Gpu], false, true), Touch::KeepNamed);
    assert_eq!(native(&[Gpu, Gpu], true, true), Touch::KeepNamed);
    // 3. Native wrote it and the save proves a layer, or names another hole there: the save wins.
    assert_eq!(native(&[Proven], false, false), Touch::Replace);
    assert_eq!(native(&[Gpu, Proven], true, true), Touch::Replace);
    assert_eq!(native(&[Other], true, true), Touch::Replace);
    // 4. Not native-written, made with no hole, no block of its range changed, every layer still proven: kept, no hole.
    assert_eq!(first_touch(&facts(&[Proven, Proven])), Touch::Keep);
    // 5. Otherwise replaced: stale, made with holes, or a layer the save no longer proves.
    assert_eq!(first_touch(&TouchFacts { stale: true, ..facts(&[Proven]) }), Touch::Replace);
    assert_eq!(first_touch(&TouchFacts { created_holes: true, ..facts(&[Proven]) }), Touch::Replace);
    assert_eq!(first_touch(&facts(&[Proven, Gpu])), Touch::Replace);
    assert_eq!(first_touch(&facts(&[])), Touch::Replace);
    // 6. Not native-written, made whole from the save's GPU texels, this frame's save names GPU contents on every layer and no block
    //    of its range changed: the device still holds those texels (kept), named when a command that did not run may have written
    //    it since. Made with holes, stale, a layer the save proves, another spec, or not made from the save's texels: replaced.
    let saved = |layers: &'static [Layer], created_holes, stale, incomplete| first_touch(&TouchFacts { saved_gpu: true, created_holes, stale, incomplete, ..facts(layers) });
    assert_eq!(saved(&[Gpu], false, false, false), Touch::Keep);
    assert_eq!(saved(&[Gpu, Gpu], false, false, true), Touch::KeepNamed);
    assert_eq!(saved(&[Gpu], true, false, false), Touch::Replace);
    assert_eq!(saved(&[Gpu], false, true, false), Touch::Replace);
    assert_eq!(saved(&[Gpu, Proven], false, false, false), Touch::Replace);
    assert_eq!(saved(&[Other], false, false, false), Touch::Replace);
    assert_eq!(first_touch(&TouchFacts { same_spec: false, saved_gpu: true, ..facts(&[Gpu]) }), Touch::Replace);
    assert_eq!(first_touch(&facts(&[Gpu])), Touch::Replace);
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

#[test]
fn a_surface_meets_the_changed_blocks_it_overlaps() {
    let changed = Arc::new(BTreeSet::from([0x20_0000u64, 0x40_0000]));
    assert!(meets_block(&changed, 0x20_0000, 16));
    assert!(meets_block(&changed, 0x1f_ff00, 0x200), "a range that starts in the block before and reaches in");
    assert!(meets_block(&changed, 0x1f_0000, 0x20_0000), "a long range");
    assert!(!meets_block(&changed, 0x1f_0000, 0x1_0000), "ends where the block starts");
    assert!(!meets_block(&changed, 0x21_0000, 0x1000));
    assert!(meets_block(&changed, 0x40_ff00, 0x100), "the last bytes of a changed block");
}

#[test]
fn the_memory_a_surface_covers_counts_every_array_slice_and_names_what_it_cannot_size() {
    use super::super::compute::GuestRange;
    // good(): one 64 KiB slice at base 0x1000_0000.
    assert_eq!(texture_bytes(&good()), Ok(GuestRange { base: 0x1000_0000, len: 64 * 1024 }));
    // Mode 27 (the game's own record), four slices: the layout models the slice XOR, the extent is four slices.
    let one = SurfaceDesc { sw_mode: 27, format: 56, width: 256, height: 256, levels: 1, slices: 1, linear_pitch: None };
    let four = SurfaceDesc { slices: 4, ..one };
    assert_eq!(NativeLayout::for_game(&four).unwrap().slice_size, NativeLayout::for_game(&one).unwrap().slice_size);
    let slice = NativeLayout::for_game(&one).unwrap().slice_size;
    assert_eq!(extent_bytes(&four), Ok(4 * slice));
    // A mode whose pattern is not proven for the console has no extent here, by the layout's own name.
    assert_eq!(extent_bytes(&SurfaceDesc { sw_mode: 25, ..one }), Err("detile_pipes_unproven"));
    // A T# that is a volume has its own sizing (`a_volume_is_sized_by_the_thick_block_of_the_address_library`): 64x32 and
    // one slice round up to 64x32x16 elements of 4 bytes.
    assert_eq!(texture_bytes(&with(3, (good()[3] & 0x0fff_ffff) | (10 << 28))), Ok(GuestRange { base: 0x1000_0000, len: 64 * 32 * 16 * 4 }));
    // A type that is no surface of either kind: the texture's own refusal.
    assert_eq!(texture_bytes(&with(3, (good()[3] & 0x0fff_ffff) | (8 << 28))), Err(name::TEXTURE_TYPE));
    // A colour target: the base and the layout of its registers' size (3840x2160 RG16F in mode 27 pads to 128x128 blocks).
    let t = TargetSpec { base: 0x10d0980000, format: vk::Format::R16G16_SFLOAT, width: 3840, height: 2160, layers: 1, slice: 0, slice_count: 1, sw_mode: 27, compressed: false, stencil: false, stencil_base: 0, stencil_tiled: false, stencil_sw_mode: 0 };
    assert_eq!(target_bytes(&t, false), Ok(GuestRange { base: 0x10d0980000, len: 3840 * 2176 * 4 }));
    // The stencil plane: one byte a texel, its own base and mode.
    let t = TargetSpec { format: vk::Format::D32_SFLOAT_S8_UINT, ..t };
    assert_eq!(stencil_bytes(&t, 27 << 4 | 1, 0x10e0000000).map(|r| r.base), Ok(0x10e0000000));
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
    for n in ["image_sample_c", "image_sample_c_l", "image_gather4_c", "image_gather4_c_lz", "image_load_pck", "image_load_mip_pck_sgn", "image_atomic_add", "image_get_resinfo", "image_get_lod"] {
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

mod ledger {
    use super::super::*;

    const PYRAMID: u64 = 0x11_027a_0000;
    const DEPTH: u64 = 0x11_0259_0000;

    /// The surface was made from the hole pattern (nothing saved proves a level), as the Hi-Z pyramid is.
    fn unproven(l: &WriteLedger, base: u64, lo: u32, hi: u32) -> Option<(&'static str, u32)> {
        l.unproven(base, lo, hi, (0, 1), true, false)
    }

    /// The chain written level by level, as the producer dispatches record it (each wrote its own level).
    fn produced(l: &mut WriteLedger, upto: u32) {
        for k in 0..=upto {
            l.record_levels(PYRAMID, k, k, (0, 1));
        }
    }

    #[test]
    fn a_nine_level_chain_written_level_by_level_is_proven_whatever_wrote_it() {
        let mut l = WriteLedger::default();
        l.record_levels(DEPTH, 0, 0, (0, 1));
        produced(&mut l, 8);
        assert_eq!(unproven(&l, PYRAMID, 0, 8), None);
        assert_eq!(unproven(&l, PYRAMID, 3, 5), None);
        assert_eq!(unproven(&l, DEPTH, 0, 0), None);
    }

    #[test]
    fn a_level_nothing_wrote_refuses_at_that_level_by_the_name_of_the_hole() {
        let mut l = WriteLedger::default();
        produced(&mut l, 0);
        assert_eq!(unproven(&l, PYRAMID, 0, 0), None);
        assert_eq!(unproven(&l, PYRAMID, 0, 8), Some((hole::IMAGE_CONTENTS_UNPROVEN, 1)));
        // Nothing recorded at all: level 0.
        assert_eq!(unproven(&WriteLedger::default(), PYRAMID, 0, 8), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
        // One level past the chain was never written.
        let mut m = WriteLedger::default();
        produced(&mut m, 8);
        assert_eq!(unproven(&m, PYRAMID, 0, 9), Some((hole::IMAGE_CONTENTS_UNPROVEN, 9)));
    }

    #[test]
    fn a_refused_writer_of_one_level_refuses_with_that_level() {
        let mut l = WriteLedger::default();
        produced(&mut l, 8);
        // A skipped dispatch that would have written level 4 after the recorded one: that level is not what ran left.
        l.refuse_levels(PYRAMID, 4, 4, (0, 1));
        assert_eq!(unproven(&l, PYRAMID, 0, 8), Some((hole::READ_BEFORE_WRITE, 4)));
        assert_eq!(unproven(&l, PYRAMID, 0, 3), None);
        assert_eq!(unproven(&l, PYRAMID, 5, 8), None);
        // A refused writer and no writer that ran: the same name, at the level.
        let mut m = WriteLedger::default();
        produced(&mut m, 3);
        m.refuse_levels(PYRAMID, 4, 4, (0, 1));
        assert_eq!(unproven(&m, PYRAMID, 0, 8), Some((hole::READ_BEFORE_WRITE, 4)));
        // A command that ran writes the level after it: what ran left is what is there.
        m.record_levels(PYRAMID, 4, 4, (0, 1));
        assert_eq!(unproven(&m, PYRAMID, 0, 4), None);
    }

    /// Where it must change nothing: a surface the save proves (no holes at its creation, not carried incomplete) is read
    /// with nothing recorded, and its own refused writer still names it; the surface-wide answers are "any level".
    #[test]
    fn a_surface_the_save_proves_is_read_and_the_surface_wide_answers_are_any_level() {
        let l = WriteLedger::default();
        assert_eq!(l.unproven(PYRAMID, 0, 8, (0, 1), false, false), None);
        assert_eq!(l.unproven(PYRAMID, 0, 8, (0, 1), false, true), Some((name::CARRY_INCOMPLETE, 0)));
        let mut r = WriteLedger::default();
        r.refuse_levels(PYRAMID, 2, 2, (0, 1));
        assert_eq!(r.unproven(PYRAMID, 0, 8, (0, 1), false, false), Some((hole::READ_BEFORE_WRITE, 2)));
        let mut l = WriteLedger::default();
        assert!(!l.is_recorded(PYRAMID));
        assert!(!l.read_needs_name(PYRAMID));
        // A refused writer and nothing recorded: the read is named once.
        l.refuse_levels(PYRAMID, 3, 3, (0, 1));
        assert!(!l.is_recorded(PYRAMID));
        assert!(l.read_needs_name(PYRAMID));
        assert!(!l.read_needs_name(PYRAMID));
        // One level recorded makes the surface recorded; a later read is not named.
        let mut m = WriteLedger::default();
        m.attempt(PYRAMID);
        m.record_levels(PYRAMID, 5, 5, (0, 1));
        assert!(m.is_recorded(PYRAMID));
        assert!(!m.read_needs_name(PYRAMID));
        // A draw's whole-surface write is level 0; a neighbour surface is not recorded by it.
        let mut d = WriteLedger::default();
        d.record_levels(DEPTH, 0, 0, (0, 1));
        assert!(d.is_recorded(DEPTH) && !d.is_recorded(PYRAMID) && !d.is_recorded(DEPTH - 1));
        assert_eq!(unproven(&d, DEPTH, 0, 0), None);
    }

    /// A level a command that ran wrote counts as filled for a view; a level neither saved nor written does not.
    #[test]
    fn a_written_level_counts_as_filled_and_an_unwritten_unsaved_level_does_not() {
        let mut l = WriteLedger::default();
        l.record_levels(PYRAMID, 1, 3, (0, 1));
        let written = |lv: u32| l.recorded.contains(&(PYRAMID, lv, 0));
        // Saved: level 0 only. Written: 1 to 3.
        assert!(levels_filled_or_written((0, 0), 0, 3, written));
        assert!(levels_filled_or_written((0, 0), 2, 3, written));
        assert!(!levels_filled_or_written((0, 0), 0, 4, written));
        assert!(!levels_filled_or_written((0, 0), 4, 5, written));
        // Where it must change nothing: with nothing written it is `levels_filled`.
        let none = |_: u32| false;
        for (f, b, e) in [((1, 3), 1, 3), ((1, 3), 2, 3), ((1, 3), 0, 3), ((1, 3), 1, 4)] {
            assert_eq!(levels_filled_or_written(f, b, e, none), levels_filled(f, b, e));
        }
    }
    /// A write of some layers proves those layers only: a layer nothing wrote is not proven by another's write, and a
    /// refused writer of one layer refuses that layer alone.
    #[test]
    fn a_write_proves_its_own_layers_and_a_layer_nothing_wrote_stays_unproven() {
        let mut l = WriteLedger::default();
        l.record_levels(DEPTH, 0, 0, (0, 4));
        let hole_of = |l: &WriteLedger, layers: (u32, u32)| l.unproven(DEPTH, 0, 0, layers, true, false);
        assert_eq!(hole_of(&l, (0, 4)), None);
        assert_eq!(hole_of(&l, (2, 1)), None);
        assert_eq!(hole_of(&l, (5, 1)), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)), "layer 5 was never written");
        assert_eq!(hole_of(&l, (3, 3)), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)), "layers 3 to 5: the last is not proven");
        // A refused writer of layer 1 names that layer alone.
        l.refuse_levels(DEPTH, 0, 0, (1, 1));
        assert_eq!(hole_of(&l, (0, 1)), None);
        assert_eq!(hole_of(&l, (1, 1)), Some((hole::READ_BEFORE_WRITE, 0)));
        assert_eq!(hole_of(&l, (2, 2)), None);
        // A write of layer 1 after it: what ran left is what is there.
        l.record_levels(DEPTH, 0, 0, (1, 1));
        assert_eq!(hole_of(&l, (0, 4)), None);
        // The surface-wide answers are any layer; a view needs every layer it names.
        assert!(l.is_recorded(DEPTH) && !l.is_recorded(DEPTH + 1));
        assert!(l.level_recorded(DEPTH, 0, (0, 4)) && !l.level_recorded(DEPTH, 0, (0, 5)) && !l.level_recorded(DEPTH, 1, (0, 1)));
        // Where it must change nothing: a surface the save proves is read at any layer with nothing recorded.
        assert_eq!(WriteLedger::default().unproven(DEPTH, 0, 0, (7, 3), false, false), None);
    }
}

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
    for n in ["image_sample_c", "image_sample_c_l", "image_gather4_c", "image_gather4_c_lz", "image_get_lod", "image_atomic_add", "image_load_pck"] {
        assert_eq!(f(n), F_OTHER, "{n}");
    }
    for n in ["image_sample_c_lz", "image_gather4_c_lz_o", "image_get_resinfo", "image_load_pck"] {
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

#[test]
fn a_volume_is_sized_by_the_thick_block_of_the_address_library() {
    use super::super::compute::GuestRange;
    // 4-byte elements, 64 KiB S: Block1K_3d is 8x8x4, grown by 2 bits each way: 32x32x16 elements = 64 KiB. 256x256 is
    // whole blocks; 4 slices round up to 16: 256 x 256 x 16 x 4 bytes.
    assert_eq!(texture_bytes(&volume(0x1000_0000, 4, 9)), Ok(GuestRange { base: 0x1000_0000, len: 256 * 256 * 16 * 4 }));
    assert_eq!(texture_bytes(&volume(0x1000_0000, 16, 9)), Ok(GuestRange { base: 0x1000_0000, len: 256 * 256 * 16 * 4 }));
    assert_eq!(texture_bytes(&volume(0x1000_0000, 17, 9)), Ok(GuestRange { base: 0x1000_0000, len: 256 * 256 * 32 * 4 }));
    // The 4 KiB S mode has the same rule but is not covered.
    assert_eq!(texture_bytes(&volume(0x1000_0000, 4, 5)), Err(name::TEXTURE_3D_MODE));
    // Every other mode, a second level and a missing base are refused by name.
    assert_eq!(texture_bytes(&volume(0x1000_0000, 4, 25)), Err(name::TEXTURE_3D_MODE));
    assert_eq!(texture_bytes(&volume(0x1000_0000, 4, 27)), Err(name::TEXTURE_3D_MODE));
    let mut two = volume(0x1000_0000, 4, 9);
    two[5] |= 1 << 4;
    assert_eq!(texture_bytes(&two), Err(name::TEXTURE_3D_MIPS));
    let mut based = volume(0x1000_0000, 4, 9);
    based[3] |= 1 << 12;
    assert_eq!(texture_bytes(&based), Err(name::TEXTURE_3D_MIPS));
    assert_eq!(texture_bytes(&volume(0, 4, 9)), Err(name::TEXTURE_BASE));
    // The read path makes a volume of the same T#, and refuses by the same names.
    let s = texture_spec(&volume(0x1000_0000, 4, 9)).unwrap();
    assert_eq!((s.dim, s.depth, s.layers, s.view_layers), (Dim::D3, 4, 1, 1));
    assert_eq!(s.layout.as_ref().unwrap().slice_size, 256 * 256 * 16 * 4);
    assert_eq!(texture_spec(&volume(0x1000_0000, 4, 5)).unwrap_err(), name::TEXTURE_3D_MODE);
    assert_eq!(texture_spec(&two).unwrap_err(), name::TEXTURE_3D_MIPS);
    assert_eq!(texture_spec(&based).unwrap_err(), name::TEXTURE_3D_MIPS);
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
fn the_thick_layout_is_sized_as_texture_3d_bytes_sizes_it() {
    // The two measured volumes of the title (40x23x9 of 4 bytes, 320x180x72 of 8 bytes), the 8x8x8 and 32x32x32 ones, and
    // one of each element size.
    for (size, fmt) in [((40, 23, 9), 56u16), ((320, 180, 72), 64), ((8, 8, 8), 56), ((32, 32, 32), 56), ((100, 37, 21), 14), ((70, 33, 17), 1), ((50, 20, 9), 77)] {
        let l = thick(size.0, size.1, size.2, fmt);
        let want = texture_bytes(&volume_of(0x1000_0000, size, fmt as u32)).unwrap();
        assert_eq!(l.slice_size, want.len, "{size:?} fmt {fmt}");
        assert_eq!(l.block_log2, 16);
    }
    // The memory gaps of the title's volumes: 0x10f5f60000, 0x10f84e0000 and 0x10faa60000 are 320x192x80 of 8 bytes
    // apart (a thin 2D array would be 0x2880000), and the 40x23x9 one is 0x20000 long (the next surface is 0x10d9040000).
    assert_eq!(thick(320, 180, 72, 64).slice_size, 0x258_0000);
    assert_eq!(0x10f5_f600_00u64 + 0x258_0000, 0x10f8_4e00_00);
    assert_eq!(0x10f8_4e00_00u64 + 0x258_0000, 0x10fa_a600_00);
    assert_eq!(thick(40, 23, 9, 56).slice_size, 0x2_0000);
    assert_eq!(0x10d9_0200_00u64 + 0x2_0000, 0x10d9_0400_00);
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
fn the_thick_layout_refuses_what_it_does_not_model() {
    let d = |sw, levels, fmt| SurfaceDesc { sw_mode: sw, format: fmt, width: 40, height: 23, levels, slices: 9, linear_pitch: None };
    assert_eq!(NativeLayout::for_game_3d(&d(5, 1, 56)).unwrap_err(), Refusal::ThickUnmodeled);
    assert_eq!(NativeLayout::for_game_3d(&d(25, 1, 56)).unwrap_err(), Refusal::ThickUnmodeled);
    assert_eq!(NativeLayout::for_game_3d(&d(9, 2, 56)).unwrap_err(), Refusal::ThickUnmodeled);
    // A block format (BC1) is refused by the T# decode before it gets here, and by the layout.
    assert_eq!(texture_spec(&volume_of(0x1000_0000, (8, 8, 8), 169)).unwrap_err(), name::TEXTURE_3D_MIPS);
    assert_eq!(NativeLayout::for_game_3d(&d(9, 1, 169)).unwrap_err(), Refusal::ThickUnmodeled);
    // Every 64 KiB S pattern of the five element sizes keeps all its bits inside the block (the gate does not fire).
    for fmt in [1u16, 14, 56, 64, 77] {
        assert!(NativeLayout::for_game_3d(&SurfaceDesc { sw_mode: 9, format: fmt, width: 33, height: 33, levels: 1, slices: 17, linear_pitch: None }).is_ok(), "{fmt}");
    }
}

#[test]
fn a_write_through_an_unmapped_mip_range_is_bounded_by_the_whole_chain_and_never_by_less() {
    use super::super::compute::GuestRange;
    // 8192x128 in the 64 KiB R_X mode (27), 4-byte elements: the view reaches level 4 of a resource whose MAX_MIP says 3.
    let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let base = 0x10f4_8600_00u64;
    let w = [(base >> 8) as u32, (56 << 20) | (3 << 30), 0x7ff | (127 << 14) | (1 << 31), dst | (27 << 20) | (9 << 28) | (4 << 16) | (1 << 12), 0, 3 << 4, 0, 0];
    assert_eq!(texture_bytes(&w), Err(name::TEXTURE_MIPS));
    let bound = texture_write_bytes(&w).unwrap();
    assert_eq!(bound.base, base);
    // No resource of this size, with any level count, covers more than the bound.
    for levels in 1..=14 {
        let mut ok = w;
        ok[3] = dst | (27 << 20) | (9 << 28);
        ok[5] = (levels - 1) << 4;
        if let Ok(r) = texture_bytes(&ok) {
            assert!(r.len <= bound.len, "levels {levels}: {} > {}", r.len, bound.len);
        }
    }
    // Where it must change nothing: a T# the exact path sizes is sized by it.
    assert_eq!(texture_write_bytes(&good()), texture_bytes(&good()));
    assert_eq!(texture_write_bytes(&good()), Ok(GuestRange { base: 0x1000_0000, len: 64 * 1024 }));
    // And one it refuses for another reason stays refused.
    assert_eq!(texture_write_bytes(&with(3, (good()[3] & 0x0fff_ffff) | (14 << 28))), Err(name::TEXTURE_TYPE));
}

#[test]
fn unproven_contents_are_named_by_what_is_known_of_the_surface() {
    // (recorded, skipped, named, created_holes, incomplete)
    let n = super::unproven_name;
    // A surface the save proves, or one a command that ran wrote, is read.
    assert_eq!(n(false, false, false, false, false), None);
    assert_eq!(n(true, false, true, true, true), None);
    assert_eq!(n(true, true, false, false, false), None);
    // A skipped writer, or the hole pattern, or an incomplete carry, and nothing that ran wrote it.
    assert_eq!(n(false, true, false, false, false), Some(hole::READ_BEFORE_WRITE));
    assert_eq!(n(false, false, true, true, false), Some(hole::READ_BEFORE_WRITE));
    assert_eq!(n(false, false, false, true, false), Some(hole::IMAGE_CONTENTS_UNPROVEN));
    assert_eq!(n(false, false, false, false, true), Some(name::CARRY_INCOMPLETE));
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
fn an_overlap_unproves_only_its_cells_and_a_recorded_write_proves_them_again() {
    use super::alias::{AliasHoles, CreatedHoles};
    const IMG: u64 = 0x4000;
    let mut l = WriteLedger::default();
    // Level 0 of the first layer meets the other surface's bytes; levels 1 to 5 and the second layer's level 0 do not.
    let alias = AliasHoles::of([(0, 0)]);
    let shared = CreatedHoles::of(false, Some(&alias));
    assert_eq!(l.unproven(IMG, 0, 5, (0, 1), shared, false), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
    assert_eq!(l.unproven(IMG, 1, 5, (0, 1), shared, false), None);
    assert_eq!(l.unproven(IMG, 0, 5, (1, 1), shared, false), None);
    // Both layers asked: the first cell is still named.
    assert_eq!(l.unproven(IMG, 0, 5, (0, 2), shared, false), Some((hole::IMAGE_CONTENTS_UNPROVEN, 0)));
    // The whole-image mark (a layout that cannot size every level) still names every level.
    assert_eq!(l.unproven(IMG, 3, 3, (0, 1), true, false), Some((hole::IMAGE_CONTENTS_UNPROVEN, 3)));
    // A command that ran wrote the cell: it is proven.
    l.record_levels(IMG, 0, 0, (0, 1));
    assert_eq!(l.unproven(IMG, 0, 5, (0, 1), shared, false), None);
    // A writer of it refused or skipped since: named by that writer.
    l.refuse_levels(IMG, 0, 0, (0, 1));
    assert_eq!(l.unproven(IMG, 0, 0, (0, 1), shared, false), Some((hole::READ_BEFORE_WRITE, 0)));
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

#[test]
fn a_fill_covers_a_surface_only_over_its_whole_footprint_and_a_later_write_cuts_it() {
    // A 64x32 RGBA8 surface in 64 KiB S (one block): its footprint is the extent the layout gives.
    let desc = SurfaceDesc { sw_mode: 9, format: 56, width: 64, height: 32, levels: 1, slices: 1, linear_pitch: None };
    let size = extent_bytes(&desc).unwrap();
    assert_eq!(size, 64 * 1024);
    let base = 0x10_d098_0000u64;
    let mut s = NativeImages::new();
    s.fills_add(base, base + size, 0);
    assert_eq!(s.fill_over(base, base + size), Some(0));
    // One 64 KiB block short of the footprint covers nothing of it.
    let mut short = NativeImages::new();
    short.fills_add(base, base + size - 64 * 1024, 0);
    assert_eq!(short.fill_over(base, base + size), None);
    // Different bytes side by side do not make one fill; equal bytes do.
    let mut two = NativeImages::new();
    two.fills_add(base, base + size / 2, 0);
    two.fills_add(base + size / 2, base + size, 0xFF);
    assert_eq!(two.fill_over(base, base + size), None);
    two.fills_add(base + size / 2, base + size, 0);
    assert_eq!(two.fill_over(base, base + size), Some(0));
    // A recorded write inside the range cuts it; a write elsewhere changes nothing.
    ImageStore::memory_written(&mut two, GuestRange { base: base + 4096, len: 4 });
    assert_eq!(two.fill_over(base, base + size), None);
    assert_eq!(two.fill_over(base, base + 4096), Some(0));
    assert_eq!(two.fill_over(base + 8192, base + size), Some(0));
    let mut far = NativeImages::new();
    far.fills_add(base, base + size, 0);
    ImageStore::memory_written(&mut far, GuestRange { base: base + 2 * size, len: 64 });
    assert_eq!(far.fill_over(base, base + size), Some(0));
    // A later fill over part of an earlier one with another byte wins there.
    far.fills_add(base, base + 4096, 0xFF);
    assert_eq!((far.fill_over(base, base + 4096), far.fill_over(base + 4096, base + size)), (Some(0xFF), Some(0)));
}

#[test]
fn modeled_slice_xor_keeps_the_surface_extent() {
    // An array of 4 slices of 3840x2160 R32_UINT in 64 KiB R_X (mode 27): the layout models the slice XOR, one slice is
    // 0x1fe0000 bytes, the stride of the game's own four fills of it, and no refusal is left to take an extent from.
    let desc = SurfaceDesc { sw_mode: 27, format: layout_format(4), width: 3840, height: 2160, levels: 1, slices: 4, linear_pitch: None };
    let layout = NativeLayout::for_game(&desc);
    assert_eq!(layout.as_ref().unwrap().slice_size, 0x1fe0000);
    assert_eq!(slice_extent(&layout, &desc), None);
    assert_eq!(extent_bytes(&desc), Ok(4 * 0x1fe0000));
    // One slice has a layout: no extent is needed from the refusal. A mode with no table keeps its own refusal.
    let one = SurfaceDesc { slices: 1, ..desc };
    assert_eq!(slice_extent(&NativeLayout::for_game(&one), &one), None);
    let unmapped = SurfaceDesc { sw_mode: 3, ..desc };
    let layout = NativeLayout::for_game(&unmapped);
    assert!(layout.is_err() && layout.as_ref().unwrap_err() != &Refusal::SliceXorUnmodeled);
    assert_eq!(slice_extent(&layout, &unmapped), None);
    // Four fills of one slice each, side by side, are one fill over the whole array.
    let mut s = NativeImages::new();
    let base = 0x10_d904_0000u64;
    for i in 0..4 {
        s.fills_add(base + i * 0x1fe0000, base + (i + 1) * 0x1fe0000, 0);
    }
    assert_eq!(s.fill_over(base, base + 4 * 0x1fe0000), Some(0));
}

#[test]
fn a_targets_metadata_is_read_from_the_registers_the_game_sets() {
    // The title's 4K RGBA16F colour target (slot 1: swizzle 27, DCC, DCC_PIPE_ALIGNED) and its HTILE-enabled 1024x512
    // depth target (DB_Z_INFO 0xa0000183, DB_HTILE_SURFACE.PIPE_ALIGNED): the sizes the game's own fills have.
    let mut r = Regs::new();
    let slot = 1u32;
    set(&mut r, 0x28C60 + 0x3C * slot, 0x10bf_9000_00u64.wrapping_shr(8) as u32);
    set(&mut r, 0x28C70 + 0x3C * slot, (12 << 2) | (7 << 8) | (1 << 28));
    set(&mut r, 0x28EC0 + 4 * slot, (3839 << 14) | 2159);
    set(&mut r, 0x28EE0 + 4 * slot, (27 << 14) | (1 << 24) | (1 << 30));
    set(&mut r, 0x28C94 + 0x3C * slot, 0x10ea_7f80_00u64.wrapping_shr(8) as u32);
    set(&mut r, 0x28C8C + 0x3C * slot, 0x1234);
    let t = color_target_spec(&r, slot).unwrap();
    let m = dcc_bind(&r, slot, &t);
    assert_eq!((m.base, m.size), (0x10ea7f8000, Ok(0x48000)));
    assert!(matches!(m.kind, MetaKind::Dcc { comp_swap: 0, words: [0x1234, 0], shared: false }));
    // A second slot on the same DCC with another image: the clear's image is not known.
    set(&mut r, 0x28C60, 0x10c1_2500_00u64.wrapping_shr(8) as u32);
    set(&mut r, 0x28C70, (12 << 2) | (7 << 8) | (1 << 28));
    set(&mut r, 0x28C94, 0x10ea_7f80_00u64.wrapping_shr(8) as u32);
    assert!(matches!(dcc_bind(&r, slot, &t).kind, MetaKind::Dcc { shared: true, .. }));
    // Without the pipe alignment bit addrlib's metadata block is `Min(64 KiB block, 12)`: 4 KiB, the pipe aligned size here.
    set(&mut r, 0x28EE0 + 4 * slot, (27 << 14) | (1 << 24));
    assert_eq!(dcc_bind(&r, slot, &t).size, Ok(0x48000));
    // A 3D resource stays unproven (the register's RESOURCE_TYPE; the swizzle mode is the target's, tested in `metaclear`).
    set(&mut r, 0x28EE0 + 4 * slot, (27 << 14) | (2 << 24) | (1 << 30));
    assert_eq!(dcc_bind(&r, slot, &t).size, Err(metaclear::name::EXTENT_UNPROVEN));

    let mut r = Regs::new();
    set(&mut r, 0x28048, 0x1102_5900);
    set(&mut r, 0x2801C, 1023 | (511 << 16));
    set(&mut r, 0x28040, 0xa000_0183);
    set(&mut r, 0x28014, 0x1102_7900);
    set(&mut r, 0x28ABC, 1 << 18);
    set(&mut r, 0x2802C, 0.5f32.to_bits());
    set(&mut r, 0x28028, 0x77);
    set(&mut r, 0x28044, 1 << 29);
    let t = depth_target_spec(&r).unwrap();
    assert!(t.compressed);
    let m = htile_bind(&r, &t);
    assert_eq!((m.base, m.size), (0x1102790000, Ok(0x8000)));
    assert!(matches!(m.kind, MetaKind::Htile { depth_bits: 0x3F00_0000, stencil_clear: 0x77, tile_stencil_disabled: true }));
    set(&mut r, 0x28ABC, 0);
    assert_eq!(htile_bind(&r, &t).size, Err(metaclear::name::EXTENT_UNPROVEN));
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
    Plan { base: s.t.base, format: s.format, width: s.t.width, height: s.t.height, levels: s.levels, layers: s.layers, sw_mode: s.t.sw_mode, cube: false, volume: s.dim == Dim::D3, depth: s.depth, made: Made::Texture, layout: s.layout.clone(), slice_extent: slice_extent(&s.layout, &s.desc), start_hole: None, stencil_hole: false, stencil_base: 0, view: view_fill(s), dcc_saved: false, dcc_clear: None, skip_layers: 0, prt_zero: false }
}

#[test]
fn saved_3d_texels_fit_only_a_3d_plan_of_the_same_depth_and_upload_as_one_region() {
    let fmt = vk::Format::R32G32_UINT;
    let vol = SavedTexels { base: 0x10_f84e_0000, vkformat: fmt.as_raw(), width: 8, height: 4, layers: 1, depth: 6, levels: 1, data: (0..8 * 4 * 6 * 8).map(|i| (i % 251) as u8).collect() };
    assert!(saved_texels_fit(&vol, fmt, 8, 4, 1, 6, 0));
    assert!(!saved_texels_fit(&vol, fmt, 8, 4, 1, 1, 0), "a 2D plan never takes a 3D save");
    assert!(!saved_texels_fit(&vol, fmt, 8, 4, 1, 5, 0), "another depth");
    assert!(!saved_texels_fit(&vol, fmt, 8, 4, 6, 6, 0), "a 3D plan has one layer");
    let (mut staging, mut regions) = (Vec::new(), Vec::new());
    upload_saved(&vol, 0..=0, &mut staging, &mut regions);
    assert_eq!(regions, vec![Region { mip: 0, layer: 0, buffer_offset: 0, width: 8, height: 4, depth: 6 }]);
    assert_eq!(staging, vol.data, "the slices go up z-major as saved");
    // Where it must change nothing: a 2D save still fits a 2D plan and uploads regions of depth 1.
    let flat = SavedTexels { depth: 1, layers: 2, data: vol.data[..8 * 4 * 2 * 8].to_vec(), ..vol };
    assert!(saved_texels_fit(&flat, fmt, 8, 4, 2, 1, 0));
    let (mut staging, mut regions) = (Vec::new(), Vec::new());
    upload_saved(&flat, 0..=0, &mut staging, &mut regions);
    assert!(regions.len() == 2 && regions.iter().all(|r| r.depth == 1), "{regions:?}");
}

#[test]
fn a_gpu_written_texture_takes_the_saved_texels_when_the_spec_matches() {
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    let s = texture_spec(&view_tsharp(6, 1, 5, 3)).unwrap();
    let layout = s.layout.as_ref().unwrap();
    let base = s.t.base;
    let holes = vec![(GuestRange { base, len: 3 * layout.slice_size }, "gpu_image_contents".to_string())];
    let arena = WithTexels { run: OneRun { base, bytes: Vec::new(), save_holes: holes.clone() }, texels: vec![saved_rgba(base, vk::Format::R8G8B8A8_UNORM.as_raw())] };
    let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
    let done = first_upload(&plan_of(&s), layout, &arena, &mut names, &mut staging, &mut regions);
    assert!(names.is_empty(), "no read_before_write, no other hole: {names:?}");
    assert_eq!(done.len(), 3);
    // The saved image holds all 6 levels of the plan: every level of each layer, the bytes the save holds, each region at
    // its own aligned offset.
    assert_eq!(regions.len(), 3 * 6);
    let saved = &arena.texels[0];
    for r in &regions {
        let (off, w, h) = saved.region(r.mip, r.layer).unwrap();
        assert_eq!((r.width, r.height), (w, h));
        assert_eq!(r.buffer_offset % STAGE_ALIGN as u64, 0);
        let n = w as usize * h as usize * 4;
        assert_eq!(&staging[r.buffer_offset as usize..r.buffer_offset as usize + n], &saved.data[off as usize..off as usize + n], "level {} layer {}", r.mip, r.layer);
    }
    assert!(regions.iter().all(|r| r.mip <= 5));
    let mut names2 = BTreeSet::new();
    let (_, range) = first_upload_range(&plan_of(&s), layout, &arena, &mut names2, &mut Vec::new(), &mut Vec::new());
    assert_eq!(range, Some((0, 5)), "the whole chain was filled");
    assert!(saved_whole(&arena, Made::Texture, false, base, s.format, s.t.width, s.t.height, s.layers, s.depth, s.levels).is_some());
    // A colour target takes the saved texels only when it has DCC.
    assert!(saved_whole(&arena, Made::Color, false, base, s.format, s.t.width, s.t.height, s.layers, s.depth, s.levels).is_none());
    // Where it must change nothing: a texture the save holds no texels for keeps the refusal, with no extra name.
    let none = WithTexels { run: OneRun { base, bytes: Vec::new(), save_holes: holes.clone() }, texels: Vec::new() };
    let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
    first_upload(&plan_of(&s), layout, &none, &mut names, &mut staging, &mut regions);
    assert_eq!(names.iter().map(String::as_str).collect::<Vec<_>>(), vec![hole::READ_BEFORE_WRITE]);
    assert!(regions.is_empty());
    // A format that is not native's own, a size, a layer count or levels that do not reach the view: today's refusal stands,
    // and the reason is named.
    let other = |f: &dyn Fn(&mut SavedTexels)| {
        let mut t = saved_rgba(base, vk::Format::R8G8B8A8_UNORM.as_raw());
        f(&mut t);
        WithTexels { run: OneRun { base, bytes: Vec::new(), save_holes: holes.clone() }, texels: vec![t] }
    };
    let cases: Vec<WithTexels> = vec![
        other(&|t| t.vkformat = vk::Format::B8G8R8A8_UNORM.as_raw()),
        other(&|t| t.width = 128),
        other(&|t| t.layers = 2),
        other(&|t| {
            t.levels = 5;
            t.data.truncate(t.data.len() / 2);
        }),
    ];
    for (i, arena) in cases.iter().enumerate() {
        let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
        let done = first_upload(&plan_of(&s), layout, arena, &mut names, &mut staging, &mut regions);
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        assert_eq!(names, vec![name::GPU_IMAGE_SAVED_SPEC_DIFFERS, hole::READ_BEFORE_WRITE], "case {i}");
        assert!(done.is_empty() && regions.is_empty(), "case {i}");
    }
}

#[test]
fn a_surface_wholly_outside_the_save_takes_the_saved_record_of_its_spec() {
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    let s = texture_spec(&view_tsharp(6, 1, 5, 3)).unwrap();
    let layout = s.layout.as_ref().unwrap();
    let base = s.t.base;
    let run = |holes: Vec<(GuestRange, String)>| OneRun { base, bytes: Vec::new(), save_holes: holes };
    let take = |arena: &WithTexels, p: &Plan| {
        let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
        let (done, range) = first_upload_range(p, layout, arena, &mut names, &mut staging, &mut regions);
        (names.into_iter().collect::<Vec<_>>(), done.len(), range, regions.len(), staging.len())
    };
    // No hole of the save at the base, every byte of the surface outside the save, the record of its spec: the record is the
    // start contents, every level and layer, no hole named.
    let fits = WithTexels { run: run(Vec::new()), texels: vec![saved_rgba(base, vk::Format::R8G8B8A8_UNORM.as_raw())] };
    let (names, done, range, regions, staged) = take(&fits, &plan_of(&s));
    assert!(names.is_empty(), "{names:?}");
    assert_eq!((done, range, regions), (3, Some((0, 5)), 18));
    assert_eq!(staged, fits.texels[0].data.len());
    // The same for a colour target the save has no DCC name for, and for any plan kind.
    let color = Plan { made: Made::Color, ..plan_of(&s) };
    assert_eq!(take(&fits, &color).0, Vec::<String>::new());
    // A base with no save hole takes the save's record when it is this spec (one gimg list per frame). A record of another spec
    // is not taken and is named gpu_image_saved_spec_differs beside arena_gap. No record keeps the named hole alone.
    let none = WithTexels { run: run(Vec::new()), texels: Vec::new() };
    assert_eq!(take(&none, &plan_of(&s)).0, vec![hole::ARENA_GAP.to_string()]);
    let mut other = saved_rgba(base, vk::Format::R8G8B8A8_UNORM.as_raw());
    other.width = 128;
    let differs = WithTexels { run: run(Vec::new()), texels: vec![other] };
    let (names, done, _, regions, _) = take(&differs, &plan_of(&s));
    assert_eq!((names, done, regions), (vec![hole::ARENA_GAP.to_string(), name::GPU_IMAGE_SAVED_SPEC_DIFFERS.to_string()], 0, 0));
    // A surface with a hole of the save's own (`texture_unmapped`) or with a start hole of its own (DCC) is not this rule's.
    let held = WithTexels { run: run(vec![(GuestRange { base, len: 3 * layout.slice_size }, "texture_unmapped".to_string())]), texels: fits.texels.clone() };
    assert_eq!(take(&held, &plan_of(&s)).0, vec!["texture_unmapped".to_string()]);
    // A base the save names `target_contents` first and `gpu_image_contents` after (a target bound and read in the frame) is the
    // same image: the record is taken whichever name is listed first.
    let named = |kinds: &[&str]| WithTexels { run: run(kinds.iter().map(|k| (GuestRange { base, len: 3 * layout.slice_size }, k.to_string())).collect()), texels: fits.texels.clone() };
    for kinds in [vec!["target_contents", "gpu_image_contents"], vec!["gpu_image_contents"], vec!["target_contents"]] {
        let arena = named(&kinds);
        assert_eq!(take(&arena, &plan_of(&s)).0, Vec::<String>::new(), "{kinds:?}");
        assert!(saved_whole(&arena, Made::Texture, false, base, s.format, s.t.width, s.t.height, s.layers, s.depth, s.levels).is_some(), "{kinds:?}");
    }
    // A record that fits only a plan of fewer levels than the view needs is not whole for the view.
    let mut short = saved_rgba(base, vk::Format::R8G8B8A8_UNORM.as_raw());
    short.levels = 5;
    short.data.truncate(short.data.len() / 2);
    let short = WithTexels { run: run(Vec::new()), texels: vec![short] };
    assert_eq!(take(&short, &plan_of(&s)).0, vec![hole::ARENA_GAP.to_string(), name::GPU_IMAGE_SAVED_SPEC_DIFFERS.to_string()]);
}

#[test]
fn a_pointer_with_bits_63_to_48_set_is_no_address() {
    use crate::gpu::native_frame::guest::pointer_address;
    assert_eq!(pointer_address(0x10_089a_d900).ok(), Some(0x10_089a_d900));
    assert_eq!(pointer_address(0xFFFF_FFFF_FFFF).ok(), Some(0xFFFF_FFFF_FFFF));
    // A V# in the pair: base 0x14_f0a0_5390 and stride 4 in bits 61:48 reads as 0x4_0014_f0a0_5390.
    let why = pointer_address(0x4_0014_f0a0_5390).err().expect("refused");
    assert_eq!((why.verdict, why.addr), ("pointer_bits_63_48_undefined", Some(0x4_0014_f0a0_5390)));
    assert!(pointer_address(1 << 48).is_err() && pointer_address(u64::MAX).is_err());
}

#[test]
fn the_view_check_asks_only_for_the_levels_the_view_reads() {
    let none = |_: u32| false;
    // Filled (0,0) like a level-0 store's image (the Hi-Z chain of 9 levels).
    // A store-only view of an unfilled level passes.
    assert_eq!(view_levels_check((0, 0), 3, 3, true, false, none, none), None);
    // A storage view that reads is one level: the base.
    assert_eq!(view_levels_check((0, 0), 3, 8, true, true, none, none), Some(name::TEXTURE_VIEW_UNFILLED));
    assert_eq!(view_levels_check((0, 0), 0, 8, true, true, none, none), None);
    // A plain read of 0..8 reaches the unfilled levels.
    assert_eq!(view_levels_check((0, 0), 0, 8, false, true, none, none), Some(name::TEXTURE_VIEW_UNFILLED));
    // A level a command that ran wrote counts.
    assert_eq!(view_levels_check((0, 0), 0, 2, false, true, |l| l > 0, none), None);
    // A refused writer of the level: the read is refused under its root name.
    assert_eq!(view_levels_check((0, 0), 0, 8, false, true, none, |l| l == 4), Some(hole::READ_BEFORE_WRITE));
    // Must change nothing: with no writer tried, a read of an unfilled level is still `texture_view_unfilled`, and
    // levels inside the filled interval pass.
    assert_eq!(view_levels_check((1, 3), 1, 3, false, true, none, none), None);
    assert_eq!(view_levels_check((1, 3), 0, 3, false, true, none, none), Some(name::TEXTURE_VIEW_UNFILLED));
}

#[test]
fn a_dcc_texture_has_no_start_hole_only_when_saved_texels_fit_whole() {
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    let s = texture_spec(&view_tsharp(6, 1, 5, 3)).unwrap();
    let base = s.t.base;
    let holes = vec![(GuestRange { base, len: 1 << 20 }, "gpu_image_contents".to_string())];
    let mk = |texels: Vec<SavedTexels>| WithTexels { run: OneRun { base, bytes: Vec::new(), save_holes: holes.clone() }, texels };
    let fits = mk(vec![saved_rgba(base, vk::Format::R8G8B8A8_UNORM.as_raw())]);
    assert!(saved_whole(&fits, Made::Texture, false, base, s.format, s.t.width, s.t.height, s.layers, s.depth, s.levels).is_some());
    // No saved texels: the hole stays.
    assert!(saved_whole(&mk(Vec::new()), Made::Texture, false, base, s.format, s.t.width, s.t.height, s.layers, s.depth, s.levels).is_none());
    // Saved levels that stop short of the plan's: not whole, the hole stays.
    let mut short = saved_rgba(base, vk::Format::R8G8B8A8_UNORM.as_raw());
    short.levels = 5;
    short.data.truncate(short.data.len() / 2);
    assert!(saved_whole(&mk(vec![short]), Made::Texture, false, base, s.format, s.t.width, s.t.height, s.layers, s.depth, s.levels).is_none());
}

// ---- Depth and stencil planes ----

/// What the store holds of one image, as the planning rules ask.
fn held(made: Made, format: vk::Format, written: bool) -> SurfaceFacts {
    SurfaceFacts { made, format, width: 3840, height: 2160, levels: 1, layers: 1, sw_mode: 24, volume: false, written }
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

#[test]
fn a_depth_bind_replaces_an_image_only_reads_made() {
    let t = title_depth();
    // The title: gfx #34 read the plane as R32 before any draw bound it, nothing wrote it.
    assert!(replaces_depth_read(&held(Made::Texture, vk::Format::R32_SFLOAT, false), &t));
    // Anything a write touched (recorded, attempted, or native work of an earlier frame) is not the save's: the depth image
    // is made from the save and takes the written image's bytes through a buffer (`holds_depth_plane` holds either way).
    assert!(!replaces_depth_read(&held(Made::Texture, vk::Format::R32_SFLOAT, true), &t));
    assert!(holds_depth_plane(&held(Made::Texture, vk::Format::R32_SFLOAT, true), &t));
    assert!(holds_depth_plane(&held(Made::Texture, vk::Format::R32_SFLOAT, false), &t));
    assert!(!holds_depth_plane(&held(Made::Color, vk::Format::R32_SFLOAT, true), &t));
    assert!(!holds_depth_plane(&SurfaceFacts { levels: 2, ..held(Made::Texture, vk::Format::R32_SFLOAT, true) }, &t));
    assert!(!holds_depth_plane(&SurfaceFacts { sw_mode: 27, ..held(Made::Texture, vk::Format::R32_SFLOAT, true) }, &t));
    // Not a read-made image, or not the depth family's colour format, or not the target's size.
    assert!(!replaces_depth_read(&held(Made::Depth, vk::Format::D32_SFLOAT, false), &t));
    assert!(!replaces_depth_read(&held(Made::Color, vk::Format::R32_SFLOAT, false), &t));
    assert!(!replaces_depth_read(&held(Made::Texture, vk::Format::R16_UNORM, false), &t));
    assert!(!replaces_depth_read(&held(Made::Texture, vk::Format::R8G8B8A8_UNORM, false), &t));
    assert!(!replaces_depth_read(&SurfaceFacts { width: 1920, ..held(Made::Texture, vk::Format::R32_SFLOAT, false) }, &t));
    // A read of more or fewer layers than the target names is replaced too: the depth image has the larger count.
    assert!(replaces_depth_read(&SurfaceFacts { layers: 80, ..held(Made::Texture, vk::Format::R32_SFLOAT, false) }, &t));
    assert!(!replaces_depth_read(&SurfaceFacts { levels: 2, ..held(Made::Texture, vk::Format::R32_SFLOAT, false) }, &t));
    assert!(!replaces_depth_read(&SurfaceFacts { sw_mode: 27, ..held(Made::Texture, vk::Format::R32_SFLOAT, false) }, &t));
    // The 16-bit family replaces for a 16-bit target only.
    let d16 = TargetSpec { format: vk::Format::D16_UNORM, ..t };
    assert!(replaces_depth_read(&held(Made::Texture, vk::Format::R16_UNORM, false), &d16));
    assert!(!replaces_depth_read(&held(Made::Texture, vk::Format::R32_SFLOAT, false), &d16));
}

#[test]
fn a_stencil_plane_image_only_reads_made_is_replaced_the_same_way() {
    let t = title_depth();
    assert!(replaces_stencil_read(&held(Made::Texture, vk::Format::R8_UINT, false), &t));
    assert!(!replaces_stencil_read(&held(Made::Texture, vk::Format::R8_UINT, true), &t), "written: not the save's");
    // A written plane image still holds the plane: its bytes are copied into the stencil aspect. The plane's own swizzle mode
    // (DB_STENCIL_INFO) must be the image's, else it is another interpretation of the memory.
    assert!(holds_stencil_plane(&held(Made::Texture, vk::Format::R8_UINT, true), &t));
    assert!(!holds_stencil_plane(&SurfaceFacts { sw_mode: 27, ..held(Made::Texture, vk::Format::R8_UINT, true) }, &t));
    assert!(!holds_stencil_plane(&SurfaceFacts { layers: 2, ..held(Made::Texture, vk::Format::R8_UINT, true) }, &t));
    assert!(!replaces_stencil_read(&held(Made::Texture, vk::Format::R8_UNORM, false), &t));
    assert!(!replaces_stencil_read(&held(Made::Color, vk::Format::R8_UINT, false), &t));
    assert!(!replaces_stencil_read(&SurfaceFacts { height: 1080, ..held(Made::Texture, vk::Format::R8_UINT, false) }, &t));
}

#[test]
fn the_planes_of_a_depth_image_are_read_through_the_depth_and_the_stencil_aspect() {
    // After the first bind (gfx #31) the image is the D32 with S8 the target made.
    let img = held(Made::Depth, vk::Format::D32_SFLOAT_S8_UINT, true);
    // gfx #34: the 32_FLOAT T# at the depth base is the depth plane.
    let depth = plane_tsharp(0x10c7880000, 22);
    assert_eq!(depth.format, vk::Format::R32_SFLOAT);
    assert!(reads_depth_plane(&img, &depth));
    assert!(!reads_depth_plane(&SurfaceFacts { sw_mode: 27, ..img }, &depth));
    // gfx #59: the 8_UINT T# at the stencil base is the stencil plane (unsigned, 8 bits, the image's size, one layer).
    let stencil = plane_tsharp(0x10c9860000, 5);
    assert_eq!(stencil.format, vk::Format::R8_UINT);
    assert!(stencil_fits(&img, &stencil, false));
    assert!(!stencil_fits(&img, &stencil, true), "a store through the stencil T# is not a read of the plane");
    assert!(!reads_depth_plane(&img, &stencil), "and the 8-bit T# is not the depth plane");
    // A T# of another size, another format or an array is not the plane.
    assert!(!stencil_fits(&SurfaceFacts { width: 1920, ..img }, &stencil, false));
    assert!(!stencil_fits(&img, &depth, false));
    // A colour image is no depth plane whatever the T# says.
    assert!(!reads_depth_plane(&held(Made::Texture, vk::Format::R32_SFLOAT, false), &depth));
}

#[test]
fn a_planes_start_holes_are_its_own_and_the_surfaces() {
    let pending: Vec<String> = [name::TARGET_HTILE, name::TARGET_STENCIL].iter().map(|s| s.to_string()).collect();
    let depth: Vec<&String> = plane_holes(&pending, false).collect();
    assert_eq!(depth, [&name::TARGET_HTILE.to_string()], "the depth plane names the HTILE, not the stencil");
    let stencil: Vec<&String> = plane_holes(&pending, true).collect();
    assert_eq!(stencil.len(), 2);
    // The reason a compressed depth target keeps `target_htile` is named, and no clear is made for it.
    assert_eq!(name::DEPTH_FAST_CLEAR_UNPROVEN, "depth_fast_clear_unproven");
    assert_eq!(name::IMAGE_PLANE_BUFFER_WRITE, "image_plane_buffer_write");
}

#[test]
fn each_plane_of_a_depth_image_is_named_once_of_its_own() {
    let mut l = WriteLedger::default();
    let (depth, stencil) = (0x10c7880000u64, 0x10c9860000u64);
    // The bind fetched the surface for writing; nothing recorded wrote it.
    l.attempt(depth);
    assert!(l.read_needs_name_of(depth, depth), "the first depth read names the holes");
    assert!(!l.read_needs_name_of(depth, depth), "once");
    assert!(l.read_needs_name_of(depth, stencil), "the stencil plane has its own, by its own base");
    assert!(!l.read_needs_name_of(depth, stencil));
    // A recorded write proves the contents: nothing to name.
    let mut l = WriteLedger::default();
    l.record_levels(depth, 0, 0, (0, 1));
    assert!(!l.read_needs_name_of(depth, stencil));
}

#[test]
fn view_min_lod_maps_every_value_the_view_can_hold() {
    // The T# decode takes any MIN_LOD (4.8 fixed point, w1 bits 19:8); the view decides.
    let mut w = good();
    w[5] = 3 << 4;
    w[3] |= 3 << 16;
    let at = |lod: u32| {
        let mut x = w;
        x[1] |= lod << 8;
        texture_spec(&x).unwrap()
    };
    assert_eq!(at(0).t.min_lod, 0);
    let s = at(0x180);
    assert_eq!((s.t.min_lod, s.view_levels), (0x180, 4));
    // Zero needs no extension; a nonzero value needs the feature and a sampled view.
    assert_eq!(view_min_lod(&at(0).t, 4, false, false), Ok(0));
    assert_eq!(view_min_lod(&at(0).t, 4, true, false), Ok(0));
    assert_eq!(view_min_lod(&s.t, 4, false, true), Ok(0x180));
    assert_eq!(view_min_lod(&s.t, 4, false, false), Err(name::TEXTURE_MIN_LOD));
    assert_eq!(view_min_lod(&s.t, 4, true, true), Err(name::TEXTURE_MIN_LOD));
    // Up to the last level's index (levels - 1) maps; past it is the Vulkan VUID's refusal. 4.8 allows up to 15.996.
    assert_eq!(view_min_lod(&at(3 * 256).t, 4, false, true), Ok(3 * 256));
    assert_eq!(view_min_lod(&at(3 * 256 + 1).t, 4, false, true), Err(name::TEXTURE_MIN_LOD_RANGE));
    assert_eq!(view_min_lod(&at(0xf00).t, 16, false, true), Ok(0xf00));
    assert_eq!(view_min_lod(&at(0xf01).t, 16, false, true), Err(name::TEXTURE_MIN_LOD_RANGE));
    assert_eq!(view_min_lod(&at(0xfff).t, 16, false, true), Err(name::TEXTURE_MIN_LOD_RANGE));
}

#[test]
fn a_store_through_a_dcc_t_sharp_voids_the_pending_metadata_fills_over_its_metadata_on_either_path() {
    // The T# of the extent test above: 3840x2160 RGBA16F, metadata 0x10ea7f8000 + 0x48000.
    let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let w = |dcc: bool| [0x0010_0000, (71 << 20) | ((3839 & 3) << 30), (3839 >> 2) | (2159 << 14), dst | (27 << 20) | (9 << 28), 0, 0, if dcc { DCC_ENABLE | DCC_PIPE_ALIGNED | (0x80 << 24) } else { 0 }, 0x0010_ea7f];
    let (lo, size) = (0x10ea_7f80_00u64, 0x48000u64);
    let filled = |others: &[(u64, u64)]| {
        let mut s = NativeImages::new();
        s.meta_filled(GuestRange { base: lo, len: size }, 0x1234_5678);
        for &(b, n) in others {
            s.meta_filled(GuestRange { base: b, len: n }, 0x1111_1111);
        }
        s
    };
    // The one rule: the T#'s metadata from its address to the end of its extent; a size the T# does not prove voids from the address on.
    let spec = texture_spec(&w(true)).unwrap();
    assert_eq!(texture_dcc_write_void(&w(true), Some(&spec)), Some((lo, lo + size)));
    assert_eq!(texture_dcc_write_void(&w(true), None), Some((lo, u64::MAX)));
    assert_eq!(texture_dcc_write_void(&w(false), None), None);
    // A store that was not recorded (`unrun_texture_write`): the fill over the metadata is gone, one just past it stays.
    let mut s = filled(&[(lo + size, 0x100)]);
    assert_eq!(s.meta.find(lo, lo + size), metaclear::Found::Whole(metaclear::MetaFill { lo, hi: lo + size, word: 0x1234_5678, index: 0 }));
    ImageStore::unrun_texture_write(&mut s, &w(true));
    assert_eq!(s.meta.find(lo, lo + size), metaclear::Found::None);
    assert_ne!(s.meta.find(lo + size, lo + size + 0x100), metaclear::Found::None);
    // Where it must change nothing: a T# without compression, and a fill below the metadata.
    let mut s = filled(&[(lo - 0x1000, 0x100)]);
    ImageStore::unrun_texture_write(&mut s, &w(false));
    assert_ne!(s.meta.find(lo, lo + size), metaclear::Found::None);
    ImageStore::unrun_texture_write(&mut s, &w(true));
    assert_ne!(s.meta.find(lo - 0x1000, lo - 0xf00), metaclear::Found::None);
}

#[test]
fn a_draw_that_was_not_recorded_voids_the_pending_metadata_fills_of_the_targets_it_would_have_written() {
    // The registers of the metadata test above: colour slot 1 (DCC 0x10ea7f8000 + 0x48000) and the HTILE depth target
    // (0x1102790000 + 0x8000).
    let mut r = Regs::new();
    let slot = 1u32;
    set(&mut r, 0x28C60 + 0x3C * slot, 0x10bf_9000_00u64.wrapping_shr(8) as u32);
    set(&mut r, 0x28C70 + 0x3C * slot, (12 << 2) | (7 << 8) | (1 << 28));
    set(&mut r, 0x28EC0 + 4 * slot, (3839 << 14) | 2159);
    set(&mut r, 0x28EE0 + 4 * slot, (27 << 14) | (1 << 24) | (1 << 30));
    set(&mut r, 0x28C94 + 0x3C * slot, 0x10ea_7f80_00u64.wrapping_shr(8) as u32);
    set(&mut r, 0x28048, 0x1102_5900);
    set(&mut r, 0x2801C, 1023 | (511 << 16));
    set(&mut r, 0x28040, 0xa000_0183);
    set(&mut r, 0x28014, 0x1102_7900);
    set(&mut r, 0x28ABC, 1 << 18);
    let (dlo, dsize, hlo, hsize) = (0x10ea_7f80_00u64, 0x48000u64, 0x11_0279_0000u64, 0x8000u64);
    // The one rule: the extent of the metadata a target that binds voids (`MetaBind::void_range`).
    assert_eq!(color_meta_write_void(&r, slot), Some((dlo, dlo + dsize)));
    assert_eq!(depth_meta_write_void(&r), Some((hlo, hlo + hsize)));
    let filled = || {
        let mut s = NativeImages::new();
        s.meta_filled(GuestRange { base: dlo, len: dsize }, 0x1234_5678);
        s.meta_filled(GuestRange { base: hlo, len: hsize }, 0x9abc_def0);
        s.meta_filled(GuestRange { base: dlo + dsize, len: 0x100 }, 0x1111_1111);
        s
    };
    // The colour target: its DCC fill is gone, the HTILE fill and a fill just past the DCC stay.
    let mut s = filled();
    ImageStore::unrun_target_write(&mut s, &r, Some(slot));
    assert_eq!(s.meta.find(dlo, dlo + dsize), metaclear::Found::None);
    assert_ne!(s.meta.find(hlo, hlo + hsize), metaclear::Found::None);
    assert_ne!(s.meta.find(dlo + dsize, dlo + dsize + 0x100), metaclear::Found::None);
    // The depth target: its HTILE fill is gone, the DCC fill stays.
    let mut s = filled();
    ImageStore::unrun_target_write(&mut s, &r, None);
    assert_eq!(s.meta.find(hlo, hlo + hsize), metaclear::Found::None);
    assert_ne!(s.meta.find(dlo, dlo + dsize), metaclear::Found::None);
    // A target whose spec the registers do not prove (a 3D view): voided from its metadata base on, as far as any fill goes (the HTILE fill lies above it).
    let mut bad = r.clone();
    set(&mut bad, 0x28EC0 + 4 * slot, (3839 << 14) | 2159 | (1 << 28));
    assert!(color_target_spec(&bad, slot).is_err());
    assert_eq!(color_meta_write_void(&bad, slot), Some((dlo, u64::MAX)));
    let mut s = filled();
    ImageStore::unrun_target_write(&mut s, &bad, Some(slot));
    assert_eq!(s.meta.find(dlo, dlo + dsize + 0x100), metaclear::Found::None);
    assert_eq!(s.meta.find(hlo, hlo + hsize), metaclear::Found::None);
    // Where it must change nothing: a slot with no target, a target without DCC or HTILE, and no pending fill.
    assert_eq!(color_meta_write_void(&r, 0), None);
    let mut plain = r.clone();
    set(&mut plain, 0x28C70 + 0x3C * slot, (12 << 2) | (7 << 8));
    set(&mut plain, 0x28040, 0x0000_0183);
    assert_eq!((color_meta_write_void(&plain, slot), depth_meta_write_void(&plain)), (None, None));
    let mut s = filled();
    ImageStore::unrun_target_write(&mut s, &plain, Some(slot));
    ImageStore::unrun_target_write(&mut s, &plain, None);
    ImageStore::unrun_target_write(&mut s, &r, Some(0));
    assert_ne!(s.meta.find(dlo, dlo + dsize), metaclear::Found::None);
    assert_ne!(s.meta.find(hlo, hlo + hsize), metaclear::Found::None);
    let mut s = NativeImages::new();
    ImageStore::unrun_target_write(&mut s, &r, Some(slot));
    assert!(s.meta.is_empty());
}

#[test]
fn the_extent_of_a_texture_dcc_is_addrlibs_for_the_allocation_the_t_sharp_describes() {
    // RGBA16F in 64 KiB R_X (27) with the DCC fields of the T#: pipe aligned (w6 bit 19), compression enable (bit 21),
    // the metadata address 0x10ea7f8000 (address bits 47:8 = 0x10ea7f80: low byte in w6 bits 31:24, the rest in w7).
    let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let words = |sw: u32, w6: u32, width: u32, height: u32| {
        let (width, height) = (width - 1, height - 1);
        [0x0010_0000, (71 << 20) | ((width & 3) << 30), (width >> 2) | (height << 14), dst | (sw << 20) | (9 << 28), 0, 0, w6 | (0x80 << 24), 0x0010_ea7f]
    };
    let w = |sw: u32, w6: u32| words(sw, w6, 3840, 2160);
    let on = DCC_ENABLE | DCC_PIPE_ALIGNED;
    let s = texture_spec(&w(27, on)).unwrap();
    assert!(s.dcc);
    // The size is the game's own: 0x48000 for this surface.
    assert_eq!(texture_dcc_meta(&s), Ok((0x10ea_7f80_00, 0x48000)));
    // Without compression the metadata words are unread bits: the T# itself is refused.
    assert_eq!(texture_spec(&w(27, 0)).unwrap_err(), name::TEXTURE_WORDS);
    // Another swizzle mode (64KB_S_X): addrlib asserts a render-target-optimized mode for DCC; refused by name.
    assert_eq!(texture_dcc_meta(&texture_spec(&w(25, on)).unwrap()), Err(metaclear::name::EXTENT_UNPROVEN));
    // Not pipe aligned: the block is Min(data block, 12) = the same 4 KiB, so the same size.
    assert_eq!(texture_dcc_meta(&texture_spec(&w(27, DCC_ENABLE)).unwrap()), Ok((0x10ea_7f80_00, 0x48000)));
    // The 4 KiB R_X mode (23) has the same metadata block.
    assert_eq!(texture_dcc_meta(&texture_spec(&w(23, on)).unwrap()).map(|m| m.1), Ok(0x48000));
    // Two levels (MAX_MIP 1, LAST_LEVEL 1): level 1 (1920x1080) adds 4 x 5 blocks of 4 KiB.
    let mut levels = w(27, on);
    levels[5] = 1 << 4;
    levels[3] |= 1 << 16;
    assert_eq!(texture_dcc_meta(&texture_spec(&levels).unwrap()), Ok((0x10ea_7f80_00, 0x48000 + 0x14000)));
    // A last level past a resource that names no chain (MAX_MIP 0) does not prove the chain.
    let mut open = w(27, on);
    open[3] |= 1 << 16;
    assert_eq!(texture_dcc_meta(&texture_spec(&open).unwrap()), Err(metaclear::name::EXTENT_UNPROVEN));
    // The game's own chain: 1920x1080 RGBA16F of four levels is 0x1d000 bytes of DCC.
    let mut chain = words(27, on, 1920, 1080);
    chain[5] = 3 << 4;
    chain[3] |= 3 << 16;
    assert_eq!(texture_dcc_meta(&texture_spec(&chain).unwrap()).map(|m| m.1), Ok(0x1d000));
    // A view that starts at a level other than 0 is not the allocation.
    let mut view = chain;
    view[3] |= 1 << 12;
    assert_eq!(texture_dcc_meta(&texture_spec(&view).unwrap()), Err(metaclear::name::EXTENT_UNPROVEN));
    // A 2D array of two slices repeats the metadata for each slice.
    let mut array = w(27, on);
    array[3] = (array[3] & 0x0fff_ffff) | (13 << 28);
    array[4] = 1;
    assert_eq!(texture_dcc_meta(&texture_spec(&array).unwrap()).map(|m| m.1), Ok(2 * 0x48000));
    // A cube is six slices of a 2D resource.
    let mut cube = words(27, on, 1024, 1024);
    cube[3] = (cube[3] & 0x0fff_ffff) | (11 << 28);
    cube[4] = 5;
    assert_eq!(texture_dcc_meta(&texture_spec(&cube).unwrap()).map(|m| m.1), Ok(6 * 2 * 0x1000 * 4));
    // A volume's DCC has its own thick block rule: not sized.
    let mut volume = words(9, on, 64, 64);
    volume[3] = (volume[3] & 0x0fff_ffff) | (10 << 28);
    volume[4] = 3;
    if let Ok(v) = texture_spec(&volume) {
        assert_eq!(texture_dcc_meta(&v), Err(metaclear::name::EXTENT_UNPROVEN));
    }
}

/// A fill of this frame over a DCC texture's metadata, whole or partial, is later than the frame start the old core's saved image is
/// of: `dcc_meta_touched` says so (so the saved record is not taken in its place); no fill, or a fill elsewhere, does not.
#[test]
fn a_fill_over_a_dcc_textures_metadata_comes_after_the_saved_image() {
    let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let (width, height) = (3840u32 - 1, 2160u32 - 1);
    let on = DCC_ENABLE | DCC_PIPE_ALIGNED;
    let words = [0x0010_0000, (71 << 20) | ((width & 3) << 30), (width >> 2) | (height << 14), dst | (27 << 20) | (9 << 28), 0, 0, on | (0x80 << 24), 0x0010_ea7f];
    let s = texture_spec(&words).unwrap();
    let mut im = NativeImages::new();
    assert!(!im.dcc_meta_touched(&s), "no fill held");
    im.meta.add(0x10ea_7000_00, 0x10ea_7100_00, 0);
    assert!(!im.dcc_meta_touched(&s), "a fill elsewhere");
    // The whole extent (0x10ea7f8000 + 0x48000) and a part of it.
    im.meta.add(0x10ea_7f80_00, 0x10ea_7f80_00 + 0x48000, 0);
    assert!(im.dcc_meta_touched(&s));
    let mut part = NativeImages::new();
    part.meta.add(0x10ea_7f80_00 + 0x1000, 0x10ea_7f80_00 + 0x2000, 0);
    assert!(part.dcc_meta_touched(&s), "a partial fill replaced part of the record too");
    // A T# without compression names no metadata.
    let mut plain = words;
    plain[6] = 0;
    plain[7] = 0;
    assert!(!im.dcc_meta_touched(&texture_spec(&plain).unwrap()));
}

#[test]
fn a_storage_view_reads_the_base_level_only() {
    // A UAV T# of one level of a four level 8192x128 RGBA16F chain whose LAST_LEVEL (4) is past the chain (MAX_MIP 3): the
    // words the game's mip-chain compute programs bind (resource level 0, perf mod 7).
    let w = [0x10f4_8600, 0xc470_0000, 0x001f_c7ff, 0x91b4_1fac, 0, 0x0070_0030, 0, 0];
    // As a sampled view the range reaches past the chain: refused by name.
    assert_eq!(texture_spec(&w).unwrap_err(), name::TEXTURE_MIPS);
    // As a storage view only BASE_LEVEL is read: one level, the chain is the T#'s four.
    let s = texture_spec_view(&w, false, ImageUses::default(), true).unwrap();
    assert_eq!((s.levels, s.base_level, s.view_levels, s.t.last_level), (4, 1, 1, 1));
    // The base level must still be inside the chain; the chain may not be longer than the size allows.
    let mut out = w;
    out[3] = (out[3] & !(0xf << 12)) | (4 << 12);
    assert_eq!(texture_spec_view(&out, false, ImageUses::default(), true).unwrap_err(), name::TEXTURE_MIPS);
    let mut long = w;
    long[5] = (long[5] & !(0xf << 4)) | (14 << 4);
    assert_eq!(texture_spec_view(&long, false, ImageUses::default(), true).unwrap_err(), name::TEXTURE_MIPS);
    // A view that reads is checked as before whether or not a storage T# of the same words is taken.
    assert_eq!(texture_spec_view(&w, false, ImageUses::default(), false).unwrap_err(), name::TEXTURE_MIPS);
}

#[test]
fn a_square_array_of_six_layers_or_more_is_cube_compatible() {
    let plan = |width: u32, height: u32, layers: u32, volume: bool, depth: u32, cube: bool| Plan {
        base: 0x1000_0000,
        format: vk::Format::D32_SFLOAT,
        width,
        height,
        levels: 1,
        layers,
        sw_mode: 0,
        cube,
        volume,
        depth,
        made: Made::Depth,
        layout: Err(Refusal::ThickUnmodeled),
        slice_extent: None,
        start_hole: None,
        stencil_hole: false,
        stencil_base: 0,
        view: None,
        dcc_saved: false,
        dcc_clear: None,
        skip_layers: 0,
        prt_zero: false,
    };
    // Vulkan: CUBE_COMPATIBLE needs a 2D image, equal width and height, six layers or more.
    assert!(cube_compatible(&plan(1024, 1024, 6, false, 1, false)));
    assert!(cube_compatible(&plan(512, 512, 12, false, 1, false)));
    assert!(!cube_compatible(&plan(1024, 1024, 5, false, 1, false)));
    assert!(!cube_compatible(&plan(1024, 512, 6, false, 1, false)));
    assert!(!cube_compatible(&plan(64, 64, 1, true, 64, false)));
    // A cube T# made it: as before.
    assert!(cube_compatible(&plan(64, 64, 6, false, 1, true)));
}

#[test]
fn a_carried_surface_is_incomplete_only_where_a_refused_or_skipped_command_may_have_written_it() {
    use super::super::issue::arena::RangeSet;
    let none = PrevWrites::default();
    let range = Some((0x10_0000u64, 0x1_0000u64));
    // Nothing refused, skipped or tainted touched it: complete, whatever else the frame had.
    assert!(!carried_incomplete(&none, 0x10_0000, range, None, false));
    // The image store's own record: a writer of it was refused.
    assert!(carried_incomplete(&none, 0x10_0000, range, None, true));
    // A skipped command that may have written anywhere: no surface is known whole.
    assert!(carried_incomplete(&PrevWrites { unknown_writer: true, ..PrevWrites::default() }, 0x10_0000, range, None, false));
    // A skipped command wrote guest memory that meets the surface (or its stencil plane), and not one next to it.
    let mut r = RangeSet::default();
    r.add(0x10_8000, 0x10_9000);
    let near = PrevWrites { ranges: Arc::new(r), ..PrevWrites::default() };
    assert!(carried_incomplete(&near, 0x10_0000, range, None, false));
    assert!(!carried_incomplete(&near, 0x20_0000, Some((0x20_0000, 0x1000)), None, false));
    assert!(carried_incomplete(&near, 0x20_0000, Some((0x20_0000, 0x1000)), Some((0x10_8800, 0x100)), false));
    // A surface with no known extent cannot be told apart from the ranges: they count when there are any.
    assert!(carried_incomplete(&near, 0x20_0000, None, None, false));
    assert!(!carried_incomplete(&none, 0x20_0000, None, None, false));
    // The replay's taint book names the surface.
    assert!(carried_incomplete(&PrevWrites { surfaces: Arc::new([0x20_0000u64].into_iter().collect()), ..PrevWrites::default() }, 0x20_0000, Some((0x20_0000, 0x1000)), None, false));
}

#[test]
fn a_whole_image_metadata_clear_drops_the_carried_name() {
    let p = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    // A carried D32 target and an HTILE clear: no names left.
    assert!(pending_after_meta_clear(&p(&[name::TARGET_HTILE, name::CARRY_INCOMPLETE]), &[name::TARGET_HTILE], true).is_empty());
    // A carried colour target and a DCC clear: no names left.
    assert!(pending_after_meta_clear(&p(&[name::TARGET_DCC, name::CARRY_INCOMPLETE]), &[name::TARGET_DCC], true).is_empty());
    // Must change nothing: a D32S8 target cleared with stencil None keeps the carried name and its stencil name.
    assert_eq!(pending_after_meta_clear(&p(&[name::TARGET_HTILE, name::TARGET_STENCIL, name::CARRY_INCOMPLETE]), &[name::TARGET_HTILE], false), p(&[name::TARGET_STENCIL, name::CARRY_INCOMPLETE]));
}

#[test]
fn a_whole_plane_one_byte_fill_is_a_stencil_clear_and_anything_less_stays_a_named_refusal() {
    let plane = (0x10c9860000u64, 0x7e9000u64);
    let whole = [(0x10c9860000u64, 0x10c9860000 + 0x870000, 0u8)];
    // Whole plane, one byte, no HTILE stencil: the stencil of every sample is that byte; the clear is of the STENCIL aspect alone.
    assert_eq!(stencil_plane_fill(&whole, plane, false), Some(0));
    let (value, aspect) = stencil_plane_clear(0x5A);
    assert_eq!((value.stencil, aspect), (0x5A, vk::ImageAspectFlags::STENCIL));
    // The image was cleared to the byte the fill still holds: the buffer write is in the image, no refusal.
    assert!(stencil_plane_in_image(&whole, plane, false, Some(0)));
    assert_eq!(stencil_plane_refusal(true, true), None);
    // No write recorded: nothing to refuse.
    assert_eq!(stencil_plane_refusal(false, false), None);
    // Must change nothing: a fill that stops short of the plane, a later write that cut the fill, a different byte, no clear
    // made, or HTILE tiles that carry stencil keep image_plane_buffer_write.
    let short = [(0x10c9860000u64, 0x10c9860000 + 0x1000, 0u8)];
    assert_eq!(stencil_plane_fill(&short, plane, false), None);
    assert!(!stencil_plane_in_image(&short, plane, false, Some(0)));
    assert!(!stencil_plane_in_image(&[], plane, false, Some(0)));
    assert!(!stencil_plane_in_image(&whole, plane, false, Some(1)));
    assert!(!stencil_plane_in_image(&whole, plane, false, None));
    assert!(!stencil_plane_in_image(&whole, plane, true, Some(0)));
    assert_eq!(stencil_plane_refusal(true, false), Some(name::IMAGE_PLANE_BUFFER_WRITE));
    // A whole-plane fill, then a partial write on the plane: the write drops the fill's proof.
    let mut s = NativeImages::new();
    s.fills_add(plane.0, plane.0 + 0x870000, 0);
    assert_eq!(stencil_plane_fill(&s.fills, plane, false), Some(0));
    ImageStore::memory_written(&mut s, GuestRange { base: plane.0 + 4096, len: 4 });
    assert_eq!(stencil_plane_fill(&s.fills, plane, false), None);
    assert!(!stencil_plane_in_image(&s.fills, plane, false, Some(0)));
}

#[test]
fn a_depth_image_takes_the_saved_depth_plane_of_its_family_and_nothing_else() {
    use vk::Format as F;
    let f32s = |w: u32, h: u32, layers: u32| SavedTexels { base: 0x10_d296_0000, vkformat: F::R32_SFLOAT.as_raw(), width: w, height: h, layers, depth: 1, levels: 1, data: (0..w * h * layers * 4).map(|i| i as u8).collect() };
    let s = f32s(8, 4, 1);
    // R32 float texels are the depth plane of D32 and of D32 with stencil; both read 4 bytes a texel as a float.
    assert!(saved_depth_fits(&s, F::D32_SFLOAT, 8, 4, 1));
    assert!(saved_depth_fits(&s, F::D32_SFLOAT_S8_UINT, 8, 4, 1));
    // Another family, extent, layer count or texel size is not taken.
    assert!(!saved_depth_fits(&s, F::D16_UNORM, 8, 4, 1));
    assert!(!saved_depth_fits(&s, F::D32_SFLOAT, 8, 8, 1));
    assert!(!saved_depth_fits(&s, F::D32_SFLOAT, 8, 4, 2));
    assert!(!saved_depth_fits(&SavedTexels { data: vec![0; 8 * 4 * 2], ..s.clone() }, F::D32_SFLOAT, 8, 4, 1));
    // A 3D save and a colour format that is not a depth class are not taken.
    assert!(!saved_depth_fits(&SavedTexels { depth: 2, ..s.clone() }, F::D32_SFLOAT, 8, 4, 1));
    assert!(!saved_depth_fits(&SavedTexels { vkformat: F::R8G8B8A8_UNORM.as_raw(), ..s.clone() }, F::D32_SFLOAT, 8, 4, 1));
    // R16 unorm is the plane of D16; an array of layers uploads one region a layer.
    let h16 = SavedTexels { vkformat: F::R16_UNORM.as_raw(), layers: 2, data: vec![7; 8 * 4 * 2 * 2], ..s.clone() };
    assert!(saved_depth_fits(&h16, F::D16_UNORM, 8, 4, 2));
    assert!(!saved_depth_fits(&h16, F::D32_SFLOAT, 8, 4, 2));
    let (mut staging, mut regions) = (Vec::new(), Vec::new());
    upload_saved(&h16, 0..=0, &mut staging, &mut regions);
    assert_eq!(regions.len(), 2);
    assert_eq!(staging.len(), 8 * 4 * 2 * 2 + (STAGE_ALIGN - (8 * 4 * 2) % STAGE_ALIGN) % STAGE_ALIGN);
    // The hole kinds that name the depth plane's frame-start contents.
    assert!(depth_hole_kind(Some("gpu_image_contents")) && depth_hole_kind(Some("target_depth")));
    assert!(!depth_hole_kind(Some("target_htile")) && !depth_hole_kind(Some("cpu_start_not_saved")) && !depth_hole_kind(None));
}

fn fam(format: vk::Format, w: u32, h: u32) -> Family {
    Family { format, width: w, height: h, volume_depth: None, levels: 1, sw_mode: 24 }
}

#[test]
fn a_refused_writer_since_the_last_recorded_write_makes_a_read_of_another_shape_unproven_not_an_alias() {
    // Recorded writers and nothing refused since: the held shape's bytes are proven, a read through another shape is the alias.
    assert!(held_recorded(true, false, false));
    assert!(held_recorded(false, true, false));
    // A refused or skipped writer wrote after them: nobody proves the bytes, so the read is a new image of unproven contents
    // (`reshape_of` with `recorded` false), named by that writer's refusal.
    assert!(!held_recorded(true, false, true));
    assert!(!held_recorded(false, true, true));
    assert!(!held_recorded(false, false, false));
}

#[test]
fn another_shape_of_one_memory_block_is_its_own_image_and_a_read_of_overwritten_memory_stays_refused() {
    let r32 = fam(vk::Format::R32_SFLOAT, 1024, 1024);
    let rgba = fam(vk::Format::R16G16B16A16_SFLOAT, 1920, 1080);
    let held = |family, wrote| HeldShape { family, stencil: false, wrote, recorded: wrote };
    let ask = |family, write| AskedShape { family, stencil: false, plane_of_held: false, write };
    // Identical addressing: no reshape. Different swizzle modes or mip chains may interpret different bytes.
    assert_eq!(reshape_of(&held(r32, true), &ask(r32, false), &[]), Reshape::Keep);
    for different in [Family { sw_mode: 27, ..r32 }, Family { levels: 3, ..r32 }] {
        assert_eq!(reshape_of(&held(r32, true), &ask(different, false), &[]), Reshape::Refuse);
        assert_eq!(reshape_of(&held(r32, false), &ask(different, false), &[]), Reshape::New { unproven: false });
    }
    // The title: an R32 array only read, then a colour write or a read of the RGBA16F shape: a new image from the save.
    assert_eq!(reshape_of(&held(r32, false), &ask(rgba, true), &[]), Reshape::New { unproven: false });
    assert_eq!(reshape_of(&held(r32, false), &ask(rgba, false), &[]), Reshape::New { unproven: false });
    // The held image was written: a write makes a new image with unproven contents, a read of the memory is refused.
    assert_eq!(reshape_of(&held(r32, true), &ask(rgba, true), &[]), Reshape::New { unproven: true });
    assert_eq!(reshape_of(&held(r32, true), &ask(rgba, false), &[]), Reshape::Refuse);
    // Every writer of the held shape was refused or skipped: a read of the memory through another shape is unproven, not refused.
    assert_eq!(reshape_of(&HeldShape { recorded: false, ..held(r32, true) }, &ask(rgba, false), &[]), Reshape::New { unproven: true });
    // The R32 image comes back when nothing wrote the memory since; it is refused for a read, and made new for a write, when something did.
    assert_eq!(reshape_of(&held(rgba, false), &ask(r32, false), &[(r32, false)]), Reshape::Restore(0));
    assert_eq!(reshape_of(&held(rgba, true), &ask(r32, false), &[(r32, false)]), Reshape::Refuse);
    assert_eq!(reshape_of(&held(rgba, false), &ask(r32, false), &[(r32, true)]), Reshape::Refuse);
    assert_eq!(reshape_of(&held(rgba, true), &ask(r32, true), &[(r32, false)]), Reshape::Replace(0));
    assert_eq!(reshape_of(&held(rgba, false), &ask(r32, true), &[(rgba, false), (r32, true)]), Reshape::Replace(1));
    // A depth image, a colour image and a volume are shapes like any other: a depth bind over a written colour image is a new
    // depth image with unproven contents; a colour write over a written depth image the same. Access through the depth
    // plane's own format is left to the aspect checks, as is a change involving a separate stencil plane.
    let d32 = fam(vk::Format::D32_SFLOAT, 1024, 1024);
    assert_eq!(reshape_of(&held(r32, true), &ask(d32, true), &[]), Reshape::New { unproven: true });
    assert_eq!(reshape_of(&held(r32, false), &ask(d32, true), &[]), Reshape::New { unproven: false });
    assert_eq!(reshape_of(&held(d32, true), &ask(rgba, true), &[]), Reshape::New { unproven: true });
    assert_eq!(reshape_of(&held(d32, true), &ask(rgba, false), &[]), Reshape::Refuse);
    let plane = |write| AskedShape { family: r32, stencil: false, plane_of_held: true, write };
    assert_eq!(reshape_of(&held(d32, true), &plane(false), &[]), Reshape::Keep);
    assert_eq!(reshape_of(&held(d32, true), &plane(true), &[]), Reshape::Keep);
    let ds = fam(vk::Format::D32_SFLOAT_S8_UINT, 1024, 1024);
    assert_eq!(reshape_of(&HeldShape { stencil: true, ..held(ds, true) }, &ask(rgba, true), &[]), Reshape::Keep);
    assert_eq!(reshape_of(&held(rgba, true), &AskedShape { stencil: true, ..ask(ds, true) }, &[]), Reshape::Keep);
    let vol = Family { volume_depth: Some(16), sw_mode: 9, ..r32 };
    assert_eq!(reshape_of(&held(r32, false), &ask(vol, false), &[]), Reshape::New { unproven: false });
    assert_eq!(reshape_of(&held(vol, true), &ask(r32, false), &[]), Reshape::Refuse);
    assert_eq!(reshape_of(&held(vol, true), &ask(Family { volume_depth: Some(32), ..vol }, true), &[]), Reshape::New { unproven: true });
    assert_eq!(reshape_of(&held(vol, true), &ask(vol, true), &[]), Reshape::Keep);
}

#[test]
fn the_ledger_rows_of_a_base_leave_and_come_back_whole() {
    let mut l = WriteLedger::default();
    l.attempt(0x1000);
    l.record_levels(0x1000, 0, 1, (0, 2));
    l.refuse_levels(0x1000, 1, 1, (1, 1));
    l.named.insert(0x1000);
    l.attempt(0x2000);
    l.record_levels(0x2000, 0, 0, (0, 1));
    let rows = l.take_rows(0x1000);
    // Nothing of the base is left, and the next base is untouched.
    assert!(!any_level(&l.attempted, 0x1000) && !any_layer(&l.recorded, 0x1000) && !any_layer(&l.refused, 0x1000) && !l.named.contains(&0x1000));
    assert!(any_level(&l.attempted, 0x2000) && l.is_recorded(0x2000));
    l.put_rows(0x1000, rows);
    // The cover of the refused cell was taken when the refused writer was noted: layer 0 of level 1 is proven, layer 1 is not.
    assert!(l.cover_full(&(0x1000, 1, 0)) && !l.cover_full(&(0x1000, 1, 1)) && l.recorded.contains(&(0x1000, 1, 1)) && l.refused.contains(&(0x1000, 1, 1)) && l.named.contains(&0x1000) && l.is_recorded(0x2000));
}

#[test]
fn the_depth_aspect_a_colour_image_can_take_is_a_packed_float_or_unorm_of_the_t_size() {
    // Vulkan spec, "Depth/Stencil Aspect Copies": D32_SFLOAT and D32_SFLOAT_S8_UINT hold the depth aspect as 32-bit float,
    // D16_UNORM and D16_UNORM_S8_UINT as 16-bit unorm. The 24-bit packings are not taken.
    assert_eq!(depth_aspect_texel(vk::Format::D32_SFLOAT), Some(4));
    assert_eq!(depth_aspect_texel(vk::Format::D32_SFLOAT_S8_UINT), Some(4));
    assert_eq!(depth_aspect_texel(vk::Format::D16_UNORM), Some(2));
    assert_eq!(depth_aspect_texel(vk::Format::D16_UNORM_S8_UINT), Some(2));
    assert_eq!(depth_aspect_texel(vk::Format::D24_UNORM_S8_UINT), None);
    assert_eq!(depth_aspect_texel(vk::Format::X8_D24_UNORM_PACK32), None);
    assert_eq!(depth_aspect_texel(vk::Format::R32_SFLOAT), None);
}

#[test]
fn a_plan_of_fewer_layers_takes_the_first_layers_of_a_saved_array_and_a_grown_one_only_its_new_layers() {
    use vk::Format as F;
    // The old core made one 4-layer array; a bind names the first 2 layers (every layer of an array has the same size, so layer l
    // is the same memory whatever the layer count).
    let arr = SavedTexels { base: 0x10_ab90_0000, vkformat: F::R32_SFLOAT.as_raw(), width: 8, height: 4, layers: 4, depth: 1, levels: 1, data: (0..8 * 4 * 4 * 4).map(|i| (i / (8 * 4 * 4)) as u8).collect() };
    assert!(saved_depth_fits(&arr, F::D32_SFLOAT, 8, 4, 4));
    assert!(saved_depth_fits(&arr, F::D32_SFLOAT, 8, 4, 2), "a prefix of the saved layers");
    assert!(!saved_depth_fits(&arr, F::D32_SFLOAT, 8, 4, 5), "more layers than the save holds");
    let colour = SavedTexels { vkformat: F::R32_UINT.as_raw(), ..arr.clone() };
    assert!(saved_texels_fit(&colour, F::R32_UINT, 8, 4, 2, 1, 0));
    assert!(!saved_texels_fit(&colour, F::R32_UINT, 8, 4, 5, 1, 0));
    // A volume of the same depth still needs one layer: a prefix is for arrays only.
    let vol = SavedTexels { layers: 1, depth: 6, ..colour.clone() };
    assert!(!saved_texels_fit(&vol, F::R32_UINT, 8, 4, 1, 1, 0));
    // The first layers' texels go up for layers 0..2, and a grown image (first 2 layers copied from the old image) takes layers 2..4.
    let (mut staging, mut regions) = (Vec::new(), Vec::new());
    upload_saved_layers(&arr, 0..=0, 0..2, &mut staging, &mut regions);
    assert_eq!(regions.iter().map(|r| r.layer).collect::<Vec<_>>(), vec![0, 1]);
    let (mut staging, mut regions) = (Vec::new(), Vec::new());
    upload_saved_layers(&arr, 0..=0, 2..4, &mut staging, &mut regions);
    assert_eq!(regions.iter().map(|r| r.layer).collect::<Vec<_>>(), vec![2, 3]);
    assert!(staging.iter().all(|b| *b >= 2), "only the texels of layers 2 and 3");
}

#[test]
fn saved_texels_are_the_contents_over_no_hole_or_a_gpu_contents_hole_only() {
    // No hole: the save names nothing missing at the base (the texels are the old core's image). The GPU-contents kinds the
    // surface's own kind adds are taken; any other kind is a real hole in the bytes.
    assert!(saved_kind_ok(None, &[]));
    assert!(saved_kind_ok(Some("gpu_image_contents"), &[]));
    assert!(saved_kind_ok(Some("target_contents"), &["target_contents"]));
    assert!(!saved_kind_ok(Some("target_contents"), &[]));
    assert!(!saved_kind_ok(Some("texture_unmapped"), &["target_contents"]));
    assert!(!saved_kind_ok(Some("cpu_rewrote_between_reads"), &[]));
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
    let done = upload_layers_from(2, base, 3, layout, None, true, &arena, &mut names, &mut staging, &mut regions);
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
    assert!(s.voided.covers(0x1000, 0x1100), "the recorded bytes the skipped command overwrote");
    // A recorded write after it makes its own bytes.
    ImageStore::memory_written(&mut s, GuestRange { base: 0x1040, len: 0x10 });
    assert!(!s.voided.covers(0x1000, 0x1100));
    assert!(s.voided.covers(0x1000, 0x1040) && s.voided.covers(0x1050, 0x1100));
    // A skipped write over memory no recorded command wrote voids nothing.
    let mut t = NativeImages::new();
    ImageStore::skipped_wrote(&mut t, r, false, &[]);
    assert!(!t.voided.overlaps(0x1000, 0x1100));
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

#[test]
fn gpu_written_rows_of_a_linear_surface_are_copied_from_the_device() {
    use crate::gpu::native_frame::detile::Pipes;
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    let desc = SurfaceDesc { sw_mode: 0, format: 56, width: 100, height: 10, levels: 1, slices: 1, linear_pitch: Some(128) };
    let layout = NativeLayout::new(&desc, Pipes::NonRbPlus { pipes_log2: 4 }).unwrap();
    assert_eq!(layout.slice_size, 128 * 10 * 4);
    let base = 0x10_0000u64;
    let arena = GpuWritten(OneRun { base, bytes: vec![0; 2 * layout.slice_size as usize], save_holes: Vec::new() });
    let none = BTreeSet::new();
    // Two layers: one copy each, rows of the pitch, from the layer's own place.
    let got = linear_copies(&arena, base, 2, vk::Format::R8G8B8A8_UNORM, false, &layout, &none).unwrap();
    assert_eq!(got.len(), 2);
    assert_eq!((got[1].0, got[1].1.offset, got[1].2.buffer_row_length, got[1].2.image_extent.width, got[1].2.image_extent.height), (1, layout.slice_size, 128, 100, 10));
    // A layer already made is not copied again.
    let done: BTreeSet<u32> = [0].into();
    assert_eq!(linear_copies(&arena, base, 2, vk::Format::R8G8B8A8_UNORM, false, &layout, &done).unwrap().len(), 1);
    // A save hole in a layer, a compressed format, a volume or depth image, or an unwritten layer: not copied.
    let holed = GpuWritten(OneRun { base, bytes: vec![0; 2 * layout.slice_size as usize], save_holes: vec![(GuestRange { base: base + layout.slice_size, len: 16 }, "texture_unmapped".to_string())] });
    assert!(linear_copies(&holed, base, 2, vk::Format::R8G8B8A8_UNORM, false, &layout, &none).is_none());
    assert!(linear_copies(&arena, base, 2, vk::Format::BC7_UNORM_BLOCK, false, &layout, &none).is_none());
    assert!(linear_copies(&arena, base, 2, vk::Format::R8G8B8A8_UNORM, true, &layout, &none).is_none());
    let unwritten = crate::gpu::native_frame::issue::seam::fakes::OneRun { base, bytes: vec![0; 2 * layout.slice_size as usize], save_holes: Vec::new() };
    assert!(linear_copies(&unwritten, base, 2, vk::Format::R8G8B8A8_UNORM, false, &layout, &none).is_none());
    // A tiled layout is not a copy: the bytes would need an address swizzle.
    let tiled = NativeLayout::new(&SurfaceDesc { sw_mode: 27, format: 56, width: 256, height: 256, levels: 1, slices: 1, linear_pitch: None }, Pipes::NonRbPlus { pipes_log2: 4 }).unwrap();
    assert!(linear_copies(&arena, base, 1, vk::Format::R8G8B8A8_UNORM, false, &tiled, &none).is_none());
}

/// A texture made by a store-only view does not name `texture_dcc` for the storing command; a made-by-read one, and every other
/// hole name, keep theirs.
#[test]
fn a_store_only_view_does_not_own_the_dcc_start_hole_of_the_image_it_makes() {
    let names = || vec![name::TEXTURE_DCC.to_string(), hole::READ_BEFORE_WRITE.to_string()];
    assert_eq!(defer_dcc_hole(names(), false), names());
    assert_eq!(defer_dcc_hole(names(), true), vec![hole::READ_BEFORE_WRITE.to_string()]);
    assert!(defer_dcc_hole(vec![name::TEXTURE_DCC.to_string()], true).is_empty());
}

/// The border colour mapping of a use (`border_map`): only an opaque black S# border (type 1, S# word 3 bits 31:30) under a T# whose
/// DST_SEL is not the identity (0xfac) needs one, and it is exactly the view's DST_SEL and sRGB-ness; two views with different DST_SELs
/// are two mappings (two sampler objects), the same DST_SEL on two formats of different encoding likewise.
#[test]
fn a_border_mapping_is_the_views_own_and_only_for_an_opaque_black_border() {
    let s = |border: u32| [5, 0, 0, border << 30];
    let t = |dst: u32, format: u32| [0x1000, format << 20, 0, (9 << 28) | dst, 0, 0, 0, 0];
    assert_eq!(border_map(&s(1), &t(0xfac, 0)), None);
    assert_eq!(border_map(&s(1), &t(0x1a4, 0)), Some((0x1a4, false)));
    assert_ne!(border_map(&s(1), &t(0x1a4, 0)), border_map(&s(1), &t(0x5a4, 0)));
    for border in [0, 2, 3] {
        assert_eq!(border_map(&s(border), &t(0x1a4, 0)), None, "border {border}");
    }
}

/// An image over memory the GPU wrote as a buffer takes the device path for every layout the upload path decodes (`device_layer`): one
/// region and one set of kernel words for each mip of the view, the source at the layer's own place; only a layer the rule cannot serve
/// is named, each by its reason.
#[test]
fn an_image_over_gpu_written_memory_takes_the_device_path_for_every_layout() {
    use crate::gpu::native_frame::detile::{Pipes, SurfaceDesc};
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    let pipes = Pipes::NonRbPlus { pipes_log2: 4 };
    let base = 0x10_0000u64;
    let layout = |sw_mode: u32, format: u16, levels: u32, slices: u32| NativeLayout::new_evidence(&SurfaceDesc { sw_mode, format, width: 256, height: 128, levels, slices, linear_pitch: (sw_mode == 0).then_some(256) }, pipes).unwrap();
    // Linear, mode 27 with a tail, mode 24, a 4 KiB mode, a BCn block format, 1 and 2 byte elements: one plan per mip.
    for (sw, fmt, levels) in [(0u32, 56u16, 1u32), (27, 56, 9), (24, 64, 5), (5, 14, 4), (27, 182, 8), (27, 170, 3), (27, 1, 6), (9, 77, 2)] {
        let l = layout(sw, fmt, levels, 1);
        let arena = GpuWritten(OneRun { base, bytes: vec![0; 2 * l.slice_size as usize], save_holes: Vec::new() });
        let d = device_layer(&arena, base, &l, None, 1).unwrap_or_else(|e| panic!("mode {sw} format {fmt}: {e}"));
        assert_eq!((d.layer, d.src.offset, d.lo, d.mips.len()), (1, l.slice_size, 0, l.mips.len()), "mode {sw} format {fmt}");
        for (i, (r, w)) in d.mips.iter().enumerate() {
            assert_eq!((r.mip as usize, r.layer, r.width, r.height, r.depth), (i, 1, l.mips[i].texel_w, l.mips[i].texel_h, 1));
            assert_eq!(w[7] as u64 * 4, (l.mips[i].width as u64 * l.mips[i].height as u64 * (1u64 << l.elem_log2)).next_multiple_of(4));
        }
    }
    // A volume: one region of every slice.
    let vol = NativeLayout::for_game_3d(&SurfaceDesc { sw_mode: 9, format: 56, width: 40, height: 30, levels: 1, slices: 9, linear_pitch: None }).unwrap();
    let arena = GpuWritten(OneRun { base, bytes: vec![0; vol.slice_size as usize], save_holes: Vec::new() });
    let d = device_layer(&arena, base, &vol, None, 0).unwrap();
    assert_eq!((d.mips.len(), d.mips[0].0.depth, d.mips[0].0.width, d.mips[0].0.height), (1, 9, 40, 30));
    // A view reads its interval and its mips only.
    let l = layout(27, 56, 9, 1);
    let view = ViewFill { lo: l.mips[2].offset, hi: l.mips[2].offset + 4096, base_level: 2, last_level: 3 };
    let arena = GpuWritten(OneRun { base, bytes: vec![0; l.slice_size as usize], save_holes: Vec::new() });
    let d = device_layer(&arena, base, &l, Some(&view), 0).unwrap();
    assert_eq!((d.lo, d.src.len, d.mips.iter().map(|m| m.0.mip).collect::<Vec<_>>()), (view.lo, 4096, vec![2, 3]));
    // Memory no buffer holds, a layer address that is not a multiple of 4: named by their reasons.
    let unmapped = GpuWritten(OneRun { base: base + 0x10_0000, bytes: vec![0; l.slice_size as usize], save_holes: Vec::new() });
    assert_eq!(device_layer(&unmapped, base, &l, None, 0).unwrap_err(), name::IMAGE_GPU_WRITTEN_RANGE);
    let odd = GpuWritten(OneRun { base: base - 2, bytes: vec![0; l.slice_size as usize + 2], save_holes: Vec::new() });
    assert_eq!(device_layer(&odd, base, &l, None, 0).unwrap_err(), name::IMAGE_GPU_WRITTEN_RANGE);
}

/// Memory with two homes (a recorded write through another image over it that is not older than the buffer writes over it): the
/// arena's copy is not the one true contents.
#[test]
fn an_image_over_memory_another_image_stored_to_is_two_homes() {
    use crate::gpu::native_frame::issue::arena::{Written, write_stamp};
    let recorded: BTreeSet<(u64, u32, u32)> = [(0x2000, 0, 0)].into();
    let others = || vec![(0x2000u64, (0x2000u64, 0x1000u64)), (0x8000, (0x8000, 0x1000))].into_iter();
    let homes = |latest: &BTreeMap<u64, u64>, w: &Written, base, lo, hi| two_homes_among(others(), &recorded, latest, &|a, b, s| w.newer_than(a, b, s), base, lo, hi);
    // No buffer write at all: another image stored to memory that meets the range: two homes. Memory it does not meet, or the image's own
    // base, or an image with no rows: not.
    let none = Written::default();
    let at = |s| BTreeMap::from([(0x2000u64, s)]);
    let s = write_stamp();
    assert!(homes(&at(s), &none, 0x1000, 0x1800, 0x2800));
    assert!(!homes(&at(s), &none, 0x1000, 0x1000, 0x2000));
    assert!(!homes(&at(s), &none, 0x2000, 0x2000, 0x3000));
    assert!(!homes(&at(s), &none, 0x1000, 0x8000, 0x9000), "that image stored nothing");
    assert!(!two_homes_among(others(), &BTreeSet::new(), &at(s), &|_, _, _| false, 0x1000, 0x1800, 0x2800));
    // The image stored first, a buffer write covering what it meets came after: the buffer write is the newer, the arena's copy is true.
    let image_first = write_stamp();
    let w = Written::default();
    w.add(0x1800, 0x2800);
    assert!(!homes(&at(image_first), &w, 0x1000, 0x1800, 0x2800), "equal to the meeting");
    let w = Written::default();
    w.add(0x1000, 0x3000);
    assert!(!homes(&at(image_first), &w, 0x1000, 0x1800, 0x2800), "the buffer write is larger than the meeting");
    // The buffer write came first, the image stored after: the image is the newer.
    let w = Written::default();
    w.add(0x1000, 0x3000);
    let image_last = write_stamp();
    assert!(homes(&at(image_last), &w, 0x1000, 0x1800, 0x2800));
    // Partial: the newer buffer write covers only part of what the image meets, or only the part outside it.
    let w = Written::default();
    w.add(0x2000, 0x2400);
    assert!(homes(&at(image_first), &w, 0x1000, 0x1800, 0x2800), "bytes 0x2400 to 0x2800 no buffer wrote");
    let w = Written::default();
    w.add(0x1800, 0x2000);
    assert!(homes(&at(image_first), &w, 0x1000, 0x1800, 0x2800), "the buffer write is outside the meeting");
    // Two buffer writes, one before the image's store and one after: the older half is the image's.
    let w = Written::default();
    w.add(0x2000, 0x2400);
    let mid = write_stamp();
    w.add(0x2400, 0x2800);
    assert!(homes(&at(mid), &w, 0x1000, 0x1800, 0x2800));
    assert!(!homes(&at(mid), &w, 0x1000, 0x2400, 0x2800), "the range holds only the newer half");
    // A write of unknown extent is newer than nothing.
    let w = Written::default();
    w.add_unbounded(0x1000, 0x3000);
    assert!(homes(&at(image_first), &w, 0x1000, 0x1800, 0x2800));
    // A surface with rows and no stamp counts as the newest.
    let w = Written::default();
    w.add(0x1000, 0x3000);
    assert!(homes(&BTreeMap::new(), &w, 0x1000, 0x1800, 0x2800));
}

/// The integer class of a border (`border_map`, Vulkan "Instruction/Format/Sampler/Image View Validation": an INT `borderColor` goes with integer
/// formats, a FLOAT one with the others): an integer view of an S# that addresses with its border takes the INT forms whatever its DST_SEL and
/// whichever of the three predefined colours the S# states; an S# that does not address with its border, and a float view, are as before. A
/// custom border (type 3) under a view that remaps or reclasses it is `border_check`'s named refusal.
#[test]
fn an_integer_view_takes_the_int_border_class_and_a_custom_border_under_a_remapping_view_is_named() {
    let s = |border: u32, mode: u32| [mode | mode << 3 | mode << 6, 0, 0, border << 30];
    let t = |dst: u32, format: u32| [0x1000, format << 20, 0, (9 << 28) | dst, 0, 0, 0, 0];
    let (r8_uint, r8_unorm) = (5, 1);
    for border in 0..3 {
        assert_eq!(border_map(&s(border, 6), &t(0xfac, r8_uint)), Some((0xfac | BORDER_INT, false)), "border {border}");
        assert_eq!(border_map(&s(border, 2), &t(0xfac, r8_uint)), None, "no border addressing: the class is not read");
        assert_eq!(border_map(&s(border, 6), &t(0xfac, r8_unorm)), None, "a float view");
    }
    // Opaque black under a swizzled integer view: the component mapping and the class together; without border addressing the mapping alone.
    assert_eq!(border_map(&s(1, 6), &t(0x1a4, r8_uint)), Some((0x1a4 | BORDER_INT, false)));
    assert_eq!(border_map(&s(1, 2), &t(0x1a4, r8_uint)), Some((0x1a4, false)));
    assert_eq!(border_map(&s(0, 6), &t(0x1a4, r8_uint)), Some((0xfac | BORDER_INT, false)), "transparent black needs no component mapping");
    assert_ne!(crate::gpu::native_frame::bindless::Key::ssharp(&s(0, 6), false, border_map(&s(0, 6), &t(0xfac, r8_uint))), crate::gpu::native_frame::bindless::Key::ssharp(&s(0, 6), false, None));
    // Custom border: refused at the use when the view is not the identity or is an integer format; the identity float view is the plain case.
    assert_eq!(border_check(&s(3, 6), &t(0x1a4, r8_unorm)), Err(name::SAMPLER_BORDER_CUSTOM_MAPPED));
    assert_eq!(border_check(&s(3, 6), &t(0xfac, r8_uint)), Err(name::SAMPLER_BORDER_CUSTOM_MAPPED));
    assert_eq!(border_check(&s(3, 6), &t(0xfac, r8_unorm)), Ok(None));
    assert_eq!(border_check(&s(1, 6), &t(0x1a4, r8_unorm)), Ok(Some((0x1a4, false))));
    assert!(uses_border(&s(0, 6)) && !uses_border(&s(0, 2)) && uses_border(&[2 << 3 | 6 << 6, 0, 0, 0]));
}

/// Every S# clamp mode (RDNA2 ISA Table 46: 0 Wrap, 1 Mirror, 2 ClampLastTexel, 3 MirrorOnceLastTexel, 4 ClampHalfBorder, 5
/// MirrorOnceHalfBorder, 6 ClampBorder, 7 MirrorOnceBorder), on each of the three axes alone: the modes 4 to 7 read the border colour, so an
/// integer view takes the INT border class under each of them (the gate is not `CLAMP_TO_BORDER` alone), the modes 0 to 3 never do.
#[test]
fn every_clamp_mode_that_reads_the_border_takes_the_int_class() {
    let t = |dst: u32, format: u32| [0x1000, format << 20, 0, (9 << 28) | dst, 0, 0, 0, 0];
    let (r8_uint, r8_unorm) = (5, 1);
    for mode in 0u32..8 {
        let reads = mode >= 4;
        for axis in 0..3 {
            for border in 0u32..3 {
                let s = [mode << (3 * axis), 0, 0, border << 30];
                assert_eq!(uses_border(&s), reads, "mode {mode} on axis {axis}");
                let want = if reads { Some((0xfac | BORDER_INT, false)) } else { None };
                // (Opaque black needs its component mapping only under a view that is not the identity.)
                assert_eq!(border_map(&s, &t(0xfac, r8_uint)), want, "mode {mode} axis {axis} border {border}");
                assert_eq!(border_map(&s, &t(0xfac, r8_unorm)), None, "a float view reads the FLOAT class: no key change");
                // The custom border under an integer view is the named refusal for every mode, whether or not it reads the border.
                assert_eq!(border_check(&[s[0], 0, 0, 3 << 30], &t(0xfac, r8_uint)), Err(name::SAMPLER_BORDER_CUSTOM_MAPPED));
            }
        }
    }
    // A mix of axes: any one axis reading the border is enough.
    assert!(uses_border(&[2 | 1 << 3 | 7 << 6, 0, 0, 0]) && !uses_border(&[3 | 1 << 3 | 2 << 6, 0, 0, 0]));
}

/// Each recorded image write takes the next place in the one clock the buffer writes use, a surface keeps its latest, and the order of a
/// buffer write and an image write decides `image_two_homes` both ways (the case that must change nothing: an image write never recorded).
#[test]
fn recorded_image_writes_and_buffer_writes_share_one_order() {
    use crate::gpu::native_frame::issue::arena::Written;
    let mut l = WriteLedger::default();
    let w = Written::default();
    let others = || vec![(0x2000u64, (0x2000u64, 0x1000u64))].into_iter();
    let homes = |l: &WriteLedger, w: &Written| two_homes_among(others(), &l.recorded, &l.latest, &|a, b, s| w.newer_than(a, b, s), 0x1000, 0x2000, 0x3000);
    assert!(!homes(&l, &w), "nothing was recorded through the other image");
    l.record_levels(0x2000, 0, 0, (0, 1));
    w.add(0x2000, 0x3000);
    assert!(!homes(&l, &w), "the image stored first, the buffer write overwrote it");
    l.record_levels(0x2000, 0, 0, (0, 1));
    assert!(homes(&l, &w), "the image stored again after the buffer write");
    w.add(0x2000, 0x3000);
    assert!(!homes(&l, &w), "and the buffer write after that");
    let first = l.latest[&0x2000];
    l.record_levels(0x5000, 0, 2, (0, 1));
    assert!(l.latest[&0x5000] > first && l.latest.len() == 2);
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

/// An arena with non-resident spans: `OneRun` plus the frame's PRT holes, read as the real arena reads them (zero under a span).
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

#[test]
fn a_non_resident_span_reads_as_zero_only_where_every_fetch_is_proven_and_else_the_layer_is_named() {
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    let s = texture_spec(&view_tsharp(6, 1, 5, 2)).unwrap();
    let layout = s.layout.as_ref().unwrap();
    let base = s.t.base;
    let slice = layout.slice_size;
    // Two layers of poison; the save names layer 1 non-resident (the whole slice), layer 0 resident.
    let arena = NonRes { run: OneRun { base, bytes: vec![0xEEu8; 2 * slice as usize], save_holes: Vec::new() }, nonres: vec![(base + slice, base + 2 * slice)] };
    // Proven: the layer is read, its bytes the zero of the span (nothing of the poison reaches the staging of layer 1).
    let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
    let done = upload_layers_from(0, base, 2, layout, None, true, &arena, &mut names, &mut staging, &mut regions);
    assert!(names.is_empty(), "{names:?}");
    assert_eq!(done.len(), 2);
    for r in regions.iter().filter(|r| r.layer == 1) {
        let end = staging.len().min(r.buffer_offset as usize + (r.width * r.height * 4) as usize);
        assert!(staging[r.buffer_offset as usize..end].iter().all(|b| *b == 0), "layer 1 mip {} is the zero texel", r.mip);
    }
    assert!(regions.iter().any(|r| r.layer == 0), "the resident layer 0 is read");
    // Not proven (a fetch with the bit clear, a load, TFE): layer 1 is not read and the refusal is named; layer 0 (resident) still is.
    let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
    let done = upload_layers_from(0, base, 2, layout, None, false, &arena, &mut names, &mut staging, &mut regions);
    assert_eq!(names.iter().map(String::as_str).collect::<Vec<_>>(), [name::PRT_NONRESIDENT_VALUE_UNPROVEN]);
    assert_eq!(done.into_iter().collect::<Vec<_>>(), [0]);
    assert!(regions.iter().all(|r| r.layer == 0));
}

#[test]
fn a_texture_with_no_non_resident_span_is_the_same_whatever_the_proof() {
    use crate::gpu::native_frame::issue::seam::fakes::OneRun;
    let s = texture_spec(&view_tsharp(6, 1, 5, 2)).unwrap();
    let layout = s.layout.as_ref().unwrap();
    let base = s.t.base;
    let bytes: Vec<u8> = (0..2 * layout.slice_size as usize).map(|i| (i * 7) as u8).collect();
    let arena = NonRes { run: OneRun { base, bytes, save_holes: Vec::new() }, nonres: Vec::new() };
    let run = |zero: bool| {
        let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
        let done = upload_layers_from(0, base, 2, layout, None, zero, &arena, &mut names, &mut staging, &mut regions);
        (names, done, staging, regions.iter().map(|r| (r.mip, r.layer, r.buffer_offset)).collect::<Vec<_>>())
    };
    let (with, without) = (run(true), run(false));
    assert!(with.0.is_empty() && with.1.len() == 2);
    assert_eq!(with, without, "a texture with no non-resident span reads the same bytes with or without the proof");
}

#[test]
fn the_zero_texel_is_exact_only_for_an_uncompressed_four_component_format_and_a_view_with_no_constant_one() {
    use vk::Format as F;
    for f in [F::R8G8B8A8_UNORM, F::R8G8B8A8_SRGB, F::B8G8R8A8_UNORM, F::A2B10G10R10_UNORM_PACK32, F::R16G16B16A16_SFLOAT, F::R32G32B32A32_UINT, F::R4G4B4A4_UNORM_PACK16] {
        assert!(prt_zero_exact(f), "{f:?}");
    }
    // A block-compressed zero block decodes to a colour of its own; fewer than four components return a constant alpha; depth is not a texel.
    for f in [F::BC1_RGBA_UNORM_BLOCK, F::BC3_UNORM_BLOCK, F::BC7_UNORM_BLOCK, F::BC4_UNORM_BLOCK, F::R8_UNORM, F::R8G8_UNORM, F::R16_SFLOAT, F::R5G6B5_UNORM_PACK16, F::B10G11R11_UFLOAT_PACK32, F::D32_SFLOAT, F::UNDEFINED] {
        assert!(!prt_zero_exact(f), "{f:?}");
    }
    let m = |r, g, b, a| vk::ComponentMapping { r, g, b, a };
    use vk::ComponentSwizzle as C;
    assert!(prt_view_ok(&m(C::R, C::G, C::B, C::A)));
    assert!(prt_view_ok(&m(C::A, C::ZERO, C::B, C::R)), "a selector of zero or of an image component keeps the zero");
    assert!(!prt_view_ok(&m(C::R, C::G, C::B, C::ONE)), "a constant one is 1 whatever the memory holds");
}

/// An NFSAVE3 record of a block-compressed image is the image itself: saved in its own `VkFormat`, a level `ceil(w/4) x ceil(h/4)`
/// blocks, uploaded as those blocks with the level's size in texels as the extent (an edge level need not be a whole number of
/// blocks). The old uint-view route (`saved_block_fits`) still takes an NFSAVE2 record of uint blocks.
#[test]
fn a_block_compressed_record_is_uploaded_in_blocks_with_the_levels_texel_extent() {
    let f = vk::Format::BC1_RGBA_UNORM_BLOCK;
    // 10x6 texels: level 0 is 3x2 blocks (6 x 8 bytes), level 1 is 5x3 texels, 2x1 blocks (2 x 8 bytes).
    let rec = SavedTexels { base: 0x10_0000_0000, vkformat: f.as_raw(), width: 10, height: 6, layers: 1, depth: 1, levels: 2, data: (0..64).collect() };
    assert!(saved_texels_fit(&rec, f, 10, 6, 1, 1, 1));
    assert!(!saved_texels_fit(&rec, f, 10, 6, 1, 1, 2), "a level the record lacks");
    assert!(!saved_texels_fit(&rec, f, 12, 6, 1, 1, 0), "another size");
    assert!(!saved_texels_fit(&rec, vk::Format::BC1_RGBA_SRGB_BLOCK, 10, 6, 1, 1, 0), "another format");
    let (mut staging, mut regions) = (Vec::new(), Vec::new());
    upload_saved_layers(&rec, 0..=1, 0..1, &mut staging, &mut regions);
    assert_eq!(regions.iter().map(|r| (r.mip, r.layer, r.width, r.height, r.depth)).collect::<Vec<_>>(), vec![(0, 0, 10, 6, 1), (1, 0, 5, 3, 1)]);
    assert_eq!(regions[0].buffer_offset, 0);
    assert_eq!(&staging[..48], &rec.data[..48], "level 0: its 6 blocks");
    let at = regions[1].buffer_offset as usize;
    assert_eq!((at % 16, &staging[at..at + 16]), (0, &rec.data[48..64]), "level 1: its 2 blocks");
    assert_eq!(staging.len(), at + 16);
    // The uint view of the same blocks (an NFSAVE2 record) is the old route's; a block record is not that route's record.
    let uint = SavedTexels { vkformat: vk::Format::R16G16B16A16_UINT.as_raw(), width: 3, height: 2, levels: 1, data: (0..48).collect(), ..rec.clone() };
    assert!(saved_block_fits(&uint, f, 10, 6, 1, 0));
    assert!(!saved_block_fits(&rec, f, 10, 6, 1, 0));
}
