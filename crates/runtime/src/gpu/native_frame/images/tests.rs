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
    // 3D RGBA8: the envelope takes sample and fetch; the rest of the decode still refuses a volume.
    let vol = tsharp(10, 56, (64, 64), (0, 3, 3), false, 0);
    assert_eq!(envelope::check(&vol, ImageUses { sample: true, fetch: true, ..Default::default() }), Ok(()));
    assert_eq!(texture_spec_for(&vol, ImageUses { sample: true, fetch: true, ..Default::default() }).unwrap_err(), name::TEXTURE_3D);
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
    assert_eq!(texture_spec_for(&with_level(with(6, 1), 0), SGF).unwrap_err(), name::TEXTURE_WORDS);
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
