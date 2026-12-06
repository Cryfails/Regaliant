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
    assert_eq!(n(with(6, 1 << 8)), name::TEXTURE_WORDS);
    assert_eq!(n(with(7, 0x8000)), name::TEXTURE_WORDS);
    assert_eq!(n(with(5, 1)), name::TEXTURE_WORDS);
    assert_eq!(n(with(1, good()[1] | (1 << 8))), name::TEXTURE_MIN_LOD);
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
    assert_eq!(t, TargetSpec { base: 0x10bf900000, format: vk::Format::R16G16B16A16_SFLOAT, width: 3840, height: 2160, layers: 1, slice: 0, slice_count: 1, sw_mode: 27, compressed: true, stencil: false, stencil_base: 0 });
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

const S: ImageUses = ImageUses { sample: true, gather: false, fetch: false, other: false, forms: 0 };
const G: ImageUses = ImageUses { sample: false, gather: true, fetch: false, other: false, forms: 0 };
const F: ImageUses = ImageUses { sample: false, gather: false, fetch: true, other: false, forms: 0 };
const SGF: ImageUses = ImageUses { sample: true, gather: true, fetch: true, other: false, forms: 0 };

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

/// What the table proves, as a T# of each row (the probe's own size and chain): the bit 31 = 0 T# is accepted for the
/// ops of the row and decodes to exactly what the bit 31 = 1 T# does. Where it must change: this is what was refused.
#[test]
fn level_zero_inside_a_row_is_accepted_and_read_as_one() {
    assert_eq!(ROWS.len(), 9);
    let same = |zero: &[u32; 8], uses: ImageUses| {
        let one = {
            let mut w = *zero;
            w[2] |= 1 << 31;
            w
        };
        let (z, o) = (texture_spec_for(zero, uses).unwrap(), texture_spec(&one).unwrap());
        assert_eq!((z.format, z.dim, z.levels, z.layers, z.base_level, z.view_levels, z.dcc), (o.format, o.dim, o.levels, o.layers, o.base_level, o.view_levels, o.dcc), "{zero:08x?}");
        let sw = |m: vk::ComponentMapping| [m.r.as_raw(), m.g.as_raw(), m.b.as_raw(), m.a.as_raw()];
        assert_eq!((z.t.base, z.t.width, z.t.height, z.t.sw_mode, sw(z.swizzle)), (o.t.base, o.t.width, o.t.height, o.t.sw_mode, sw(o.swizzle)));
    };
    // 2D: full chains and a view from level 1, every row's three ops alone and together.
    for (fmt, size, mips) in [(71, (1920, 1080), 4), (56, (256, 256), 9), (20, (256, 256), 9), (22, (512, 512), 6), (169, (256, 256), 9), (181, (256, 256), 9)] {
        let dcc = fmt == 71;
        for (base, last) in [(0, mips - 1), (1, 2), (0, 0)] {
            let w = tsharp(9, fmt, size, (base, last, mips - 1), dcc, 0);
            for u in [S, G, F, SGF, ImageUses { sample: true, fetch: true, ..Default::default() }] {
                same(&w, u);
            }
        }
    }
    // 2D array, RGBA8, 6 layers (w4 = layers - 1).
    let mut arr = tsharp(13, 56, (128, 128), (0, 7, 7), false, 0);
    arr[4] = 5;
    same(&arr, SGF);
    // 3D RGBA8: the envelope takes sample and fetch; a volume of four levels is refused by the decode, one level is made.
    let vol = tsharp(10, 56, (64, 64), (0, 3, 3), false, 0);
    assert_eq!(envelope::check(&vol, ImageUses { sample: true, fetch: true, ..Default::default() }), Ok(()));
    assert_eq!(texture_spec_for(&vol, ImageUses { sample: true, fetch: true, ..Default::default() }).unwrap_err(), name::TEXTURE_3D_MIPS);
    let one = tsharp(10, 56, (64, 64), (0, 0, 0), false, 0);
    assert_eq!(texture_spec_for(&one, ImageUses { sample: true, fetch: true, ..Default::default() }).unwrap().dim, Dim::D3);
    // The title's render-target T# (3840x2160 RGBA16F, level 0, one mip), DCC on and off: sample, gather, fetch.
    for dcc in [true, false] {
        let w = tsharp(9, 71, (3840, 2160), (0, 0, 0), dcc, 0);
        same(&w, SGF);
    }
    // The title's own words (w5 perf_mod 7, DCC fields in w6 and w7).
    let (a, b) = (texture_spec_for(&TITLE_A, S).unwrap(), texture_spec_for(&TITLE_B, S).unwrap());
    assert!(a.dcc && !b.dcc);
    assert_eq!(texture_spec_for(&TITLE_A, SGF).unwrap().format, texture_spec(&with_level(TITLE_A, 1)).unwrap().format);
}

/// Outside every row: refused as `texture_resource_level_zero:<clause>`, the clause the first failing column.
#[test]
fn level_zero_outside_a_row_names_what_is_outside() {
    let n = |w: [u32; 8], u: ImageUses| texture_spec_for(&w, u).unwrap_err();
    let rgba8 = |ty, mips: (u32, u32, u32)| tsharp(ty, 56, (256, 256), mips, false, 0);
    // msaa (and FMASK, which is an MSAA type): always, whatever the format and op.
    for ty in [14, 15] {
        assert_eq!(n(rgba8(ty, (0, 0, 0)), SGF), "texture_resource_level_zero:msaa");
    }
    // type: cube, 1D, 1D array, no type.
    for ty in [11, 8, 12, 0, 1] {
        assert_eq!(n(rgba8(ty, (0, 0, 0)), SGF), "texture_resource_level_zero:type", "type {ty}");
    }
    // format: a type with rows but another format (RGBA8 SNORM 57, sRGB BC1 170, RGBA16 UNORM 65); a 3D with a format no 3D row has.
    for fmt in [57, 170, 65, 128, 182] {
        assert_eq!(n(tsharp(9, fmt, (256, 256), (0, 0, 0), false, 0), SGF), "texture_resource_level_zero:format", "format {fmt}");
    }
    assert_eq!(n(tsharp(13, 71, (128, 128), (0, 0, 0), false, 0), SGF), "texture_resource_level_zero:format");
    assert_eq!(n(tsharp(10, 71, (64, 64), (0, 0, 0), false, 0), SGF), "texture_resource_level_zero:format");
    // dcc: a format whose row has DCC off only, and a DCC-on 2D array.
    assert_eq!(n(tsharp(9, 56, (256, 256), (0, 0, 0), true, 0), S), "texture_resource_level_zero:dcc");
    assert_eq!(n(tsharp(9, 22, (512, 512), (0, 0, 0), true, 0), S), "texture_resource_level_zero:dcc");
    // levels: past the row's chain; a render-target size with a view of level 1, or a chain of two.
    assert_eq!(n(tsharp(9, 71, (1920, 1080), (0, 4, 4), true, 0), S), "texture_resource_level_zero:levels");
    assert_eq!(n(tsharp(9, 56, (1024, 1024), (0, 9, 9), false, 0), S), "texture_resource_level_zero:levels");
    assert_eq!(n(tsharp(9, 71, (3840, 2160), (1, 1, 1), false, 0), S), "texture_resource_level_zero:levels");
    assert_eq!(n(tsharp(9, 71, (3840, 2160), (0, 1, 1), false, 0), S), "texture_resource_level_zero:levels");
    // size: the render-target row was measured on the 3840x2160 T# only.
    assert_eq!(n(tsharp(9, 71, (1920, 1080), (0, 0, 0), false, 0), S), "texture_resource_level_zero:size");
    // op: store or atomic or resource info or compare (`other`), 3D gather, and no operation proven at all.
    let rt = tsharp(9, 71, (3840, 2160), (0, 0, 0), true, 0);
    assert_eq!(n(rt, ImageUses { other: true, ..Default::default() }), "texture_resource_level_zero:op");
    assert_eq!(n(rt, ImageUses { sample: true, other: true, ..Default::default() }), "texture_resource_level_zero:op");
    assert_eq!(n(rt, ImageUses::default()), "texture_resource_level_zero:op");
    assert_eq!(texture_spec(&rt).unwrap_err(), "texture_resource_level_zero:op");
    assert_eq!(envelope::check(&tsharp(10, 56, (64, 64), (0, 3, 3), false, 0), G), Err("texture_resource_level_zero:op"));
    assert_eq!(envelope::check(&tsharp(10, 56, (64, 64), (0, 3, 3), false, 0), SGF), Err("texture_resource_level_zero:op"));
    // The order: an unread bit still names itself first.
    assert_eq!(texture_spec_for(&with_level(with(6, 1 << 8), 0), SGF).unwrap_err(), name::TEXTURE_WORDS);
    // The refusal names (stable: rows are matched by them).
    assert_eq!(name::TEXTURE_RESOURCE_LEVEL_ZERO, "texture_resource_level_zero");
}

/// Where it must change nothing: the bit 31 = 1 T# is decoded the same whatever the op proof says (none, store, a compare).
#[test]
fn level_one_is_unchanged_by_the_envelope() {
    let all = [ImageUses::default(), S, G, F, SGF, ImageUses { other: true, ..Default::default() }];
    let mut words = vec![good(), with_level(TITLE_A, 1), with_level(TITLE_B, 1)];
    words.extend(TITLE_ASSETS);
    for w in words {
        let base = texture_spec(&w).unwrap();
        for u in all {
            let z = texture_spec_for(&w, u).unwrap();
            assert_eq!((z.format, z.dim, z.levels, z.layers, z.dcc), (base.format, base.dim, base.levels, base.layers, base.dcc), "{w:08x?}");
        }
    }
    // A level 1 T# with a format, type or dcc no row has still decodes (or refuses) by the old rules, not by the envelope.
    assert_eq!(texture_spec_for(&tsharp(9, 57, (256, 256), (0, 0, 0), false, 1), ImageUses::default()).map(|s| s.format), Ok(vk::Format::R8G8B8A8_SNORM));
    assert_eq!(texture_spec_for(&tsharp(14, 56, (256, 256), (0, 0, 0), false, 1), SGF).unwrap_err(), name::TEXTURE_TYPE);
    // The lax sheet read still shows a level 0 texture whatever the proof.
    assert!(texture_spec_with(&with_level(good(), 0), true, ImageUses::default()).is_ok());
    // A texture without the compression bit starts with no hole; the hole name is its own.
    assert_eq!(name::TEXTURE_DCC, "texture_dcc");
}

/// The two T#s whose level 0 is measured (`LEVEL_ZERO_MEASURED`, probe round 3) are inside the envelope for the read
/// forms the probe ran, at any base; where it must change nothing: a use the probe did not run (a compare, a store, no
/// proven use) stays refused by clause, and so does any T# that is not one of the two.
#[test]
fn the_two_measured_level_zero_tsharps_decode_for_the_probed_reads_and_nothing_else() {
    assert_eq!(LEVEL_ZERO_MEASURED.len(), 2);
    for (i, m) in LEVEL_ZERO_MEASURED.iter().enumerate() {
        assert_eq!(m[2] >> 31, 0, "T# {i} is a level 0 form");
        let mut w = *m;
        // Any base: w0 and w1[7:0].
        w[0] = 0x1102_5900;
        w[1] |= 0x11;
        assert!(level_zero_measured(&w), "{w:08x?}");
        let fetch = ImageUses { fetch: true, forms: envelope::F_LOAD, ..Default::default() };
        let s = texture_spec_for(&w, fetch).unwrap_or_else(|e| panic!("T# {i} {w:08x?}: {e}"));
        assert_eq!((s.t.width, s.t.height), (3840, 2160));
        // Level 1 (the bit set) is the same texture.
        let one = texture_spec(&with_level(w, 1)).unwrap();
        assert_eq!((one.format, one.dim, one.levels, one.layers), (s.format, s.dim, s.levels, s.layers));
        // A compare, a store or an unproven use of the same T#: refused by a clause (the 32_UINT array has no plain
        // row, so it names the format, the depth plane the op).
        for u in [ImageUses { other: true, ..Default::default() }, ImageUses { sample: true, other: true, ..Default::default() }, ImageUses::default()] {
            let e = texture_spec_for(&w, u).unwrap_err();
            assert!(e == name::TEXTURE_LEVEL_ZERO_OP || e == name::TEXTURE_LEVEL_ZERO_FORMAT, "T# {i} {u:?}: {e}");
        }
        assert!(texture_spec(&w).is_err());
        // One bit of w3 (a destination select) or w5 (perf_mod), w1 or w2 off: not the measured word.
        for (word, bit) in [(3usize, 0u32), (5, 20), (1, 8), (2, 3)] {
            let mut x = w;
            x[word] ^= 1 << bit;
            assert!(!level_zero_measured(&x), "word {word} bit {bit}");
        }
    }
    // W053 is the depth plane form (32_FLOAT, dst_sel XXXX), W025 the 32_UINT array.
    let w053 = &LEVEL_ZERO_MEASURED[1];
    assert_eq!((w053[1] >> 20) & 0x1ff, 22);
    assert_eq!(w053[3] & 0xfff, 0x924);
    // Another level 0 T# (the title's render targets) is not in the table.
    assert!(!level_zero_measured(&TITLE_A) && !level_zero_measured(&TITLE_B));
}

#[test]
fn texture_spec_reads_resource_level_perf_mod_and_dcc() {
    assert_eq!(unread_field(&TITLE_A), None);
    assert_eq!(unread_field(&TITLE_B), None);
    for w in TITLE_ASSETS {
        assert_eq!(unread_field(&w), None, "{w:08x?}");
    }
    // The decode (not only the unread-bit check) takes them; `dcc` is set for A only. A and B have the resource level bit
    // clear (render-target T#): with no proven op they refuse by clause, with a sample they are read as level 1.
    assert_eq!(texture_spec(&TITLE_A).unwrap_err(), "texture_resource_level_zero:op");
    assert!(texture_spec_for(&TITLE_A, S).unwrap().dcc);
    assert_eq!(texture_spec(&TITLE_B).unwrap_err(), "texture_resource_level_zero:op");
    assert!(!texture_spec_for(&TITLE_B, S).unwrap().dcc);
    for w in TITLE_ASSETS {
        assert!(!texture_spec(&w).unwrap().dcc, "{w:08x?}");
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
    // The bank does not hide the bits above it.
    assert_eq!(unread(with(6, 0x15b)), Some("w6"));
    assert_eq!(unread(with(6, 0x8000_00d7)), Some("w6"));
    // DCC fields without the compression bit: w6 above the bank and w7 refuse.
    assert_eq!(unread(with(6, 0x00f6_0000 & !DCC_ENABLE)), Some("w6"));
    assert_eq!(unread(with(7, 0x0010_ea7f)), Some("w7"));
    assert_eq!(texture_spec(&with(6, 0x15b)).unwrap_err(), name::TEXTURE_WORDS);
    // With the compression bit set: w6 bits 8-14 still refuse, the bank (7:0) and w6 bits 15 and up and w7 are read.
    let mut dcc = TITLE_A;
    assert_eq!(unread(dcc), None);
    dcc[6] |= 0xff;
    assert_eq!(unread(dcc), None);
    dcc[6] = TITLE_A[6] | (1 << 8);
    assert_eq!(unread(dcc), Some("w6"));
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
    // A layout the old and the native tiling disagree on gives no interval (the whole slice is read: never trusted).
    let mut s = texture_spec(&view_tsharp(6, 1, 5, 1)).unwrap();
    s.layers = 2;
    assert!(view_fill(&s).is_none());
}

fn facts(layers: &[Layer]) -> TouchFacts<'_> {
    TouchFacts { same_spec: true, native_made: false, layers, created_holes: false, stale: false, incomplete: false }
}

#[test]
fn first_touch_follows_the_five_cases() {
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
    let t = TargetSpec { base: 0x10d0980000, format: vk::Format::R16G16_SFLOAT, width: 3840, height: 2160, layers: 1, slice: 0, slice_count: 1, sw_mode: 27, compressed: false, stencil: false, stencil_base: 0 };
    assert_eq!(target_bytes(&t, false), Ok(GuestRange { base: 0x10d0980000, len: 3840 * 2176 * 4 }));
    // The stencil plane: one byte a texel, its own base and mode.
    let t = TargetSpec { format: vk::Format::D32_SFLOAT_S8_UINT, ..t };
    assert_eq!(stencil_bytes(&t, 27 << 4 | 1, 0x10e0000000).map(|r| r.base), Ok(0x10e0000000));
}

/// The op kinds by instruction name: only a plain sample, a non-compare gather and a fetch are proven kinds.
#[test]
fn image_op_kinds_by_name() {
    // The kinds only: the forms have their own test (`round3_forms_by_name`).
    let k = |n: &str| ImageUses { forms: 0, ..envelope::kind_of(Some(n)) };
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
    for n in ["image_sample_c", "image_sample_c_l", "image_gather4_c", "image_gather4_c_lz", "image_load_pck", "image_load_mip_pck_sgn", "image_store", "image_store_mip", "image_atomic_add", "image_get_resinfo", "image_get_lod"] {
        assert_eq!(k(n), other, "{n}");
    }
    assert_eq!(envelope::kind_of(None), other);
}

// ---- Round 3 table (`envelope::ROWS3`) ----

/// The uses of a program whose only image instructions are the given forms.
fn uses_of(forms: u16) -> ImageUses {
    use envelope::*;
    ImageUses {
        sample: forms & (F_SAMPLE | F_SAMPLE_L_LZ | F_SAMPLE_LZ_O | F_SAMPLE_D) != 0,
        gather: forms & F_GATHER4_LZ != 0,
        fetch: forms & (F_LOAD | F_LOAD_MIP) != 0,
        other: false,
        forms,
    }
}

/// The T# of a round 3 row: its type, format, DCC, levels, size (256 x 256 when the row has none) and depth.
fn row3_tsharp(r: &envelope::Row3) -> [u32; 8] {
    let (w, h) = r.size.unwrap_or((256, 256));
    let mut t = tsharp(r.ty, u32::from(r.format), (w, h), (r.base, r.last, r.max_mip), r.dcc, 0);
    t[4] = r.depth.map_or(0, |d| d - 1);
    t
}

/// Every round 3 row: its T# is accepted for each of its forms alone and all together, and where the rest of the decode
/// reads the image it is read as the bit 31 = 1 T# is. The row's witnesses are named and the table has no duplicate key.
#[test]
fn round3_rows_are_accepted_and_read_as_one() {
    use envelope::*;
    assert_eq!(ROWS3.len(), ROWS3.iter().map(|r| (r.ty, r.format, r.dcc, r.base, r.last, r.max_mip, r.size, r.depth)).collect::<std::collections::BTreeSet<_>>().len());
    let mut read = 0;
    for r in ROWS3.iter() {
        assert!(r.witnesses.starts_with('W') && r.forms != 0 && r.forms & F_UNLISTED == 0, "{r:?}");
        let zero = row3_tsharp(r);
        let mut one = zero;
        one[2] |= 1 << 31;
        let mut sets: Vec<u16> = (0..16).map(|b| r.forms & (1 << b)).filter(|f| *f != 0).collect();
        sets.push(r.forms);
        for f in sets {
            assert_eq!(envelope::check(&zero, uses_of(f)), Ok(()), "{r:?} forms {f}");
            if let Ok(o) = texture_spec(&one) {
                let z = texture_spec_for(&zero, uses_of(f)).unwrap();
                assert_eq!((z.format, z.dim, z.levels, z.layers, z.base_level, z.view_levels, z.dcc), (o.format, o.dim, o.levels, o.layers, o.base_level, o.view_levels, o.dcc), "{r:?}");
                assert_eq!((z.t.base, z.t.width, z.t.height, z.t.sw_mode), (o.t.base, o.t.width, o.t.height, o.t.sw_mode));
                read += 1;
            }
        }
    }
    assert!(read > 100, "{read}");
}

/// Outside a row of round 3: refused by clause. Each clause is one change to a row's T# or use.
#[test]
fn round3_outside_a_row_names_what_is_outside() {
    use envelope::*;
    let e = |w: &[u32; 8], u: ImageUses| envelope::check(w, u);
    // A 2D RGBA16F noDCC row of the chain 0..5 of 6 (sample_l/lz only): not in ROWS (chain too long for DCC off? it is
    // outside ROWS' ZeroOnly) and in ROWS3.
    let row = ROWS3.iter().find(|r| r.format == 71 && !r.dcc && r.last == 5 && r.max_mip == 5).unwrap();
    let t = row3_tsharp(row);
    assert_eq!(e(&t, uses_of(F_SAMPLE_L_LZ)), Ok(()));
    // op: a form the row did not run, a form the probes never ran, a mix with a form not in the row, a store.
    assert_eq!(e(&t, uses_of(F_LOAD)), Err("texture_resource_level_zero:op"));
    assert_eq!(e(&t, uses_of(F_SAMPLE_L_LZ | F_LOAD)), Err("texture_resource_level_zero:op"));
    assert_eq!(e(&t, ImageUses { sample: true, forms: F_UNLISTED, ..Default::default() }), Err("texture_resource_level_zero:op"));
    // A program that also stores or compares on the T# is outside round 3 (the first table names its own clause).
    assert!(e(&t, ImageUses { other: true, ..uses_of(F_SAMPLE_L_LZ) }).is_err());
    // levels: another base, last or chain.
    for (b, l, m) in [(1, 5, 5), (0, 4, 5), (0, 5, 6), (2, 2, 5)] {
        let mut w = tsharp(9, 71, (256, 256), (b, l, m), false, 0);
        w[4] = 0;
        assert_eq!(e(&w, uses_of(F_SAMPLE_L_LZ)), Err("texture_resource_level_zero:levels"), "{b} {l} {m}");
    }
    // dcc: a format whose rows are all DCC off (8_UINT) with DCC on; DCC on at this chain has no row of the format either.
    assert_eq!(e(&tsharp(9, 5, (256, 256), (0, 0, 0), true, 0), uses_of(F_LOAD)), Err("texture_resource_level_zero:dcc"));
    assert_eq!(e(&tsharp(9, 71, (256, 256), (0, 5, 5), true, 0), uses_of(F_SAMPLE_L_LZ)), Err("texture_resource_level_zero:levels"));
    // format and type: another format with the row's type; a type with no row at all.
    assert_eq!(e(&tsharp(9, 57, (256, 256), (0, 5, 5), false, 0), uses_of(F_SAMPLE_L_LZ)), Err("texture_resource_level_zero:format"));
    assert_eq!(e(&tsharp(12, 71, (256, 256), (0, 5, 5), false, 0), uses_of(F_SAMPLE_L_LZ)), Err("texture_resource_level_zero:type"));
    // msaa: always.
    assert_eq!(e(&tsharp(14, 71, (256, 256), (0, 0, 0), false, 0), uses_of(F_LOAD)), Err("texture_resource_level_zero:msaa"));
    // size: a DCC row is the drawn T# size only.
    let dcc_row = ROWS3.iter().find(|r| r.dcc && r.format == 36 && r.size == Some((480, 270))).unwrap();
    let mut w = row3_tsharp(dcc_row);
    assert_eq!(e(&w, uses_of(F_SAMPLE_L_LZ)), Ok(()));
    let small = tsharp(9, 36, (240, 135), (0, 0, 0), true, 0);
    assert_eq!(e(&small, uses_of(F_SAMPLE_L_LZ)), Err("texture_resource_level_zero:size"));
    // the same DCC row without the DCC bit has no row either (a noDCC 10_11_11 is not proven).
    w[6] = 0;
    assert_eq!(e(&w, uses_of(F_SAMPLE_L_LZ)), Err("texture_resource_level_zero:dcc"));
    // depth: an array row is its probed layer count only (BC7 array, 64 layers; 63 and 65 are not).
    let arr = ROWS3.iter().find(|r| r.ty == 13 && r.format == 181 && r.last == 7).unwrap();
    let mut a = row3_tsharp(arr);
    assert_eq!(e(&a, uses_of(F_SAMPLE)), Ok(()));
    for d in [63, 65, 256] {
        a[4] = d - 1;
        assert_eq!(e(&a, uses_of(F_SAMPLE)), Err("texture_resource_level_zero:size"), "{d}");
    }
    // Not a row: the BC3 array of 1024 x 1024 x 256 and 11 levels (its probe view was capped to 64 layers); the shorter
    // chains of the same format are rows.
    let mut capped = tsharp(13, 174, (1024, 1024), (0, 10, 10), false, 0);
    capped[4] = 255;
    assert_eq!(e(&capped, uses_of(F_SAMPLE)), Err("texture_resource_level_zero:levels"));
    // The one 8_8_8_8 DCC level 4 view of 9 had no decode shown (its DCC diagnostic read 0): no row.
    assert_eq!(e(&tsharp(9, 56, (512, 512), (4, 4, 8), true, 0), uses_of(F_SAMPLE_L_LZ)), Err("texture_resource_level_zero:levels"));
}

/// Where it must change nothing: a bit 31 = 1 T# decodes the same whatever the forms, and a bit 31 = 0 T# inside a
/// [`envelope::ROWS`] row and outside [`envelope::ROWS3`] is still accepted for the category ops (forms unset or set).
#[test]
fn round3_changes_nothing_for_level_one_and_the_first_table() {
    use envelope::*;
    for r in ROWS3.iter().take(20) {
        let mut one = row3_tsharp(r);
        one[2] |= 1 << 31;
        for f in [0, r.forms, F_UNLISTED, 0x4000] {
            let u = ImageUses { forms: f, ..S };
            assert_eq!(texture_spec_for(&one, u).map(|s| (s.format, s.levels)), texture_spec(&one).map(|s| (s.format, s.levels)));
        }
    }
    // A first-table T# stays accepted when its use carries forms the second table does not know.
    let w = tsharp(9, 56, (256, 256), (0, 8, 8), false, 0);
    assert_eq!(envelope::check(&w, ImageUses { forms: F_UNLISTED, ..S }), Ok(()));
    assert_eq!(envelope::check(&w, S), Ok(()));
}

/// The forms by instruction name.
#[test]
fn round3_forms_by_name() {
    use envelope::*;
    let f = |n: &str| envelope::kind_of(Some(n)).forms;
    assert_eq!(f("image_sample"), F_SAMPLE);
    assert_eq!((f("image_sample_l"), f("image_sample_lz")), (F_SAMPLE_L_LZ, F_SAMPLE_L_LZ));
    assert_eq!((f("image_sample_lz_o"), f("image_sample_d"), f("image_gather4_lz")), (F_SAMPLE_LZ_O, F_SAMPLE_D, F_GATHER4_LZ));
    assert_eq!((f("image_load"), f("image_load_mip")), (F_LOAD, F_LOAD_MIP));
    for n in ["image_sample_b", "image_sample_cl", "image_sample_o", "image_gather4_l", "image_gather4", "image_gather4_lz_o"] {
        assert_eq!(f(n), F_UNLISTED, "{n}");
    }
    for n in ["image_sample_c_lz", "image_gather4_c_lz_o", "image_store", "image_get_resinfo", "image_load_pck"] {
        assert_eq!(f(n), 0, "{n}");
        assert!(envelope::kind_of(Some(n)).other);
    }
    let m = envelope::kind_of(Some("image_sample_l")).merge(envelope::kind_of(Some("image_load")));
    assert_eq!(m.forms, F_SAMPLE_L_LZ | F_LOAD);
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

// ---- Depth and stencil planes ----

/// What the store holds of one image, as the planning rules ask.
fn held(made: Made, format: vk::Format, written: bool) -> SurfaceFacts {
    SurfaceFacts { made, format, width: 3840, height: 2160, levels: 1, layers: 1, volume: false, depth: 1, written }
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
    // Anything a write touched (recorded, attempted, or native work of an earlier frame) keeps the alias refusal.
    assert!(!replaces_depth_read(&held(Made::Texture, vk::Format::R32_SFLOAT, true), &t));
    // Not a read-made image, or not the depth family's colour format, or not the target's size or layers.
    assert!(!replaces_depth_read(&held(Made::Depth, vk::Format::D32_SFLOAT, false), &t));
    assert!(!replaces_depth_read(&held(Made::Color, vk::Format::R32_SFLOAT, false), &t));
    assert!(!replaces_depth_read(&held(Made::Texture, vk::Format::R16_UNORM, false), &t));
    assert!(!replaces_depth_read(&held(Made::Texture, vk::Format::R8G8B8A8_UNORM, false), &t));
    assert!(!replaces_depth_read(&SurfaceFacts { width: 1920, ..held(Made::Texture, vk::Format::R32_SFLOAT, false) }, &t));
    assert!(!replaces_depth_read(&SurfaceFacts { layers: 2, ..held(Made::Texture, vk::Format::R32_SFLOAT, false) }, &t));
    assert!(!replaces_depth_read(&SurfaceFacts { levels: 2, ..held(Made::Texture, vk::Format::R32_SFLOAT, false) }, &t));
    // The 16-bit family replaces for a 16-bit target only.
    let d16 = TargetSpec { format: vk::Format::D16_UNORM, ..t };
    assert!(replaces_depth_read(&held(Made::Texture, vk::Format::R16_UNORM, false), &d16));
    assert!(!replaces_depth_read(&held(Made::Texture, vk::Format::R32_SFLOAT, false), &d16));
}

#[test]
fn a_stencil_plane_image_only_reads_made_is_replaced_the_same_way() {
    let t = title_depth();
    assert!(replaces_stencil_read(&held(Made::Texture, vk::Format::R8_UINT, false), &t));
    assert!(!replaces_stencil_read(&held(Made::Texture, vk::Format::R8_UINT, true), &t), "written: the alias refusal stays");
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
    l.record(depth);
    assert!(!l.read_needs_name_of(depth, stencil));
}
