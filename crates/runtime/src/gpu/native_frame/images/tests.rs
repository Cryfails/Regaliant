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

#[test]
fn texture_spec_names_what_it_cannot_map() {
    let n = |w: [u32; 8]| texture_spec(&w).unwrap_err();
    assert_eq!(n(with(6, 1)), name::TEXTURE_WORDS);
    assert_eq!(n(with(7, 0x8000)), name::TEXTURE_WORDS);
    assert_eq!(n(with(5, 1)), name::TEXTURE_WORDS);
    assert_eq!(n(with(1, good()[1] | (1 << 8))), name::TEXTURE_MIN_LOD);
    assert_eq!(n(with(3, (good()[3] & 0x0fff_ffff) | (10 << 28))), name::TEXTURE_3D);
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
    // slice_xor_unmodeled is a layout refusal (a hole), not a decode refusal.
    let mut x = good();
    x[3] = (x[3] & !(0x1f << 20) & 0x0fff_ffff) | (13 << 28) | (27 << 20);
    x[4] = 3;
    let s = texture_spec(&x).unwrap();
    assert_eq!(s.layout.unwrap_err(), Refusal::SliceXorUnmodeled);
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
    assert_eq!(t, TargetSpec { base: 0x10bf900000, format: vk::Format::R16G16B16A16_SFLOAT, width: 3840, height: 2160, layers: 1, slice: 0, slice_count: 1, sw_mode: 27, compressed: true, stencil: false });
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
    // Stencil bound: D32 with S8.
    set(&mut r, 0x28044, 1);
    assert_eq!(depth_target_spec(&r).unwrap().format, vk::Format::D32_SFLOAT_S8_UINT);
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

/// AMD's RDNA2 ISA (Table 45) says the T# resource level is "set to 1" and gives 0 no meaning, so 0 is not proven:
/// it refuses by name. Where it must change nothing: level 1 decodes the same texture, and the lax sheet read still
/// shows a level 0 texture.
#[test]
fn texture_spec_refuses_resource_level_zero_by_name() {
    assert_eq!(name::TEXTURE_RESOURCE_LEVEL_ZERO, "texture_resource_level_zero");
    assert_eq!(texture_spec(&with_level(good(), 0)).unwrap_err(), name::TEXTURE_RESOURCE_LEVEL_ZERO);
    for w in TITLE_ASSETS {
        // Level 1 as the game wrote it; the same words with level 0 refuse.
        assert!(texture_spec(&w).is_ok(), "{w:08x?}");
        assert_eq!(texture_spec(&with_level(w, 0)).unwrap_err(), name::TEXTURE_RESOURCE_LEVEL_ZERO, "{w:08x?}");
    }
    let (one, zero) = (texture_spec(&good()).unwrap(), texture_spec_with(&with_level(good(), 0), true).unwrap());
    assert_eq!((one.format, one.dim, one.levels, one.layers), (zero.format, zero.dim, zero.levels, zero.layers));
    // The order: an unread bit still names itself first; the level is checked before the min lod and the type.
    assert_eq!(texture_spec(&with_level(with(6, 1), 0)).unwrap_err(), name::TEXTURE_WORDS);
    assert_eq!(texture_spec(&with_level(with(0, 0), 0)).unwrap_err(), name::TEXTURE_RESOURCE_LEVEL_ZERO);
}

#[test]
fn texture_spec_reads_resource_level_perf_mod_and_dcc() {
    assert_eq!(unread_field(&TITLE_A), None);
    assert_eq!(unread_field(&TITLE_B), None);
    for w in TITLE_ASSETS {
        assert_eq!(unread_field(&w), None, "{w:08x?}");
    }
    // The decode (not only the unread-bit check) takes them; `dcc` is set for A only.
    // A and B have the resource level bit clear (render-target T#): refused by name, never taken as level 1.
    assert_eq!(texture_spec(&TITLE_A).unwrap_err(), name::TEXTURE_RESOURCE_LEVEL_ZERO);
    let a = texture_spec(&with_level(TITLE_A, 1)).unwrap();
    assert!(a.dcc);
    assert_eq!(texture_spec(&TITLE_B).unwrap_err(), name::TEXTURE_RESOURCE_LEVEL_ZERO);
    assert!(!texture_spec(&with_level(TITLE_B, 1)).unwrap().dcc);
    for w in TITLE_ASSETS {
        assert!(!texture_spec(&w).unwrap().dcc, "{w:08x?}");
    }
    // A texture without the compression bit starts with no hole; the hole name is its own.
    assert_eq!(name::TEXTURE_DCC, "texture_dcc");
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
    // w5 bits that are not perf_mod: the low byte (array pitch and below), bit 23 and bit 25.
    assert_eq!(unread(with(5, 1 << 8)), Some("w5_upper"));
    assert_eq!(unread(with(5, 1 << 23)), Some("w5_upper"));
    assert_eq!(unread(with(5, 1 << 25)), Some("w5_upper"));
    assert_eq!(unread(with(5, 1)), Some("array_pitch"));
    // perf_mod alone (all 8 values) and w2 bit 31 alone are read.
    for v in 0..8u32 {
        assert_eq!(unread(with(5, v << 20)), None, "perf_mod {v}");
    }
    assert_eq!(unread(with(2, good()[2] | (1 << 31))), None);
    // DCC fields without the compression bit: w6 whole and w7 refuse (the M2 frames' w6 = 0x5b is one).
    assert_eq!(unread(with(6, 0x5b)), Some("w6"));
    assert_eq!(unread(with(6, 0x00f6_0000 & !DCC_ENABLE)), Some("w6"));
    assert_eq!(unread(with(7, 0x0010_ea7f)), Some("w7"));
    assert_eq!(texture_spec(&with(6, 0x5b)).unwrap_err(), name::TEXTURE_WORDS);
    // With the compression bit set: w6 bits 0-14 still refuse, w6 bits 15 and up and w7 are read.
    let mut dcc = TITLE_A;
    assert_eq!(unread(dcc), None);
    dcc[6] |= 1;
    assert_eq!(unread(dcc), Some("w6"));
    dcc[6] = TITLE_A[6] | (1 << 14);
    assert_eq!(unread(dcc), Some("w6"));
    // w7 alone, without the compression bit in w6, refuses.
    let mut w7 = TITLE_A;
    w7[6] = 0;
    assert_eq!(unread(w7), Some("w7"));
}

#[test]
fn the_memory_a_surface_covers_counts_every_array_slice_and_names_what_it_cannot_size() {
    use super::super::compute::GuestRange;
    // good(): one 64 KiB slice at base 0x1000_0000.
    assert_eq!(texture_bytes(&good()), Ok(GuestRange { base: 0x1000_0000, len: 64 * 1024 }));
    // Mode 27 (the game's own record), four slices: the layout refuses the slice XOR it does not model, the extent is
    // four slices all the same.
    let one = SurfaceDesc { sw_mode: 27, format: 56, width: 256, height: 256, levels: 1, slices: 1, linear_pitch: None };
    let four = SurfaceDesc { slices: 4, ..one };
    assert_eq!(NativeLayout::for_game(&four).unwrap_err().name(), "detile_slice_xor_unmodeled");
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
    let t = TargetSpec { base: 0x10d0980000, format: vk::Format::R16G16_SFLOAT, width: 3840, height: 2160, layers: 1, slice: 0, slice_count: 1, sw_mode: 27, compressed: false, stencil: false };
    assert_eq!(target_bytes(&t, false), Ok(GuestRange { base: 0x10d0980000, len: 3840 * 2176 * 4 }));
    // The stencil plane: one byte a texel, its own base and mode.
    let t = TargetSpec { format: vk::Format::D32_SFLOAT_S8_UINT, ..t };
    assert_eq!(stencil_bytes(&t, 27 << 4 | 1, 0x10e0000000).map(|r| r.base), Ok(0x10e0000000));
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
    // The read path still refuses a volume as a texture.
    assert_eq!(texture_spec(&volume(0x1000_0000, 4, 9)).unwrap_err(), name::TEXTURE_3D);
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
