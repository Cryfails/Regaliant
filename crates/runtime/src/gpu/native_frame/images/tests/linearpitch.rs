//! The row pitch of a linear 2D T# (`linearpitch`): the game's own descriptor, every value of DEPTH and PITCH_MSB, every element
//! size, and the cases that must change nothing.

use crate::gpu::native_frame::detile::{self, NativeLayout, Refusal, SurfaceDesc};
use crate::gpu::native_frame::images::*;
use super::name::{BC_UNALIGNED, UNALIGNED};
use super::PITCH_MSB;

/// The game's linear .ctxr T# (R32_FLOAT 1024x1024, mode 0, DEPTH 0, PITCH_MSB 0; the file's own dwords 1 to 7, with a base in w0).
const GAME_LINEAR: [u32; 8] = [0x0010_0000, 0xc160_0000, 0x80ff_c0ff, 0x9000_0204, 0, 0, 0, 0];
/// A tiled (mode 9) game T# of the title frame: the 463-file descriptor shape of a tiled file.
const GAME_TILED: [u32; 8] = [0x1008_a500, 0xcb10_0000, 0x8007_c007, 0x9090_022c, 0, 0, 0, 0];

/// One format of each element size 1, 2, 4, 8 and 16 bytes (gfx10 FORMAT codes: 8_UNORM, 8_8_UNORM, 32_FLOAT, 32_32_UINT, 32_32_32_32_UINT).
const FORMATS: [(u32, u32); 5] = [(1, 0), (14, 1), (22, 2), (64, 3), (77, 4)];

/// A T# of type `ty`, mode `sw`, `w` x `h`, with word 4 = `w4` and `max_mip` in word 5.
fn t_sharp(fmt: u32, (w, h): (u32, u32), sw: u32, ty: u32, w4: u32, max_mip: u32) -> [u32; 8] {
    let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let (wm, hm) = (w - 1, h - 1);
    [0x0010_0000, (fmt << 20) | ((wm & 3) << 30), (wm >> 2) | (hm << 14) | (1 << 31), dst | (sw << 20) | (ty << 28), w4, max_mip << 4, 0, 0]
}

/// The word 4 of a 2D T# with a custom pitch of `pitch` elements (Mesa `ac_descriptors.c`: DEPTH = pitch - 1, PITCH_MSB = (pitch - 1) >> 13).
fn w4_of(pitch: u32) -> u32 {
    ((pitch - 1) & 0x1fff) | ((((pitch - 1) >> 13) & 1) << 13)
}

fn noise(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i as u32).wrapping_mul(2654435761).rotate_left(7) as u8 ^ (i >> 8) as u8).collect()
}

#[test]
fn the_games_linear_texture_has_its_natural_pitch_and_detiles_by_rows() {
    let s = texture_spec(&GAME_LINEAR).unwrap();
    assert_eq!((s.t.width, s.t.height, s.t.sw_mode, s.t.format, s.dim, s.levels), (1024, 1024, 0, 22, Dim::D2, 1));
    assert_eq!(s.desc.linear_pitch, Some(1024));
    let l = s.layout.as_ref().unwrap();
    assert!(l.linear);
    assert_eq!((l.mips[0].pitch, l.slice_size), (1024, 4 << 20));
    // The guest extent of the texture (what a write to it voids) is the 4 MiB the file holds.
    assert_eq!(texture_bytes(&GAME_LINEAR).unwrap().len, 4 << 20);
    let rows = noise(1024 * 1024 * 4);
    let mut mem = vec![0u8; l.size(1) as usize];
    l.tile_mip(&rows, 0, 0, &mut mem).unwrap();
    assert_eq!(mem, rows, "a pitch equal to the width: the memory is the rows");
    assert_eq!(l.detile_mip(&mem, 0, 0), rows);
}

#[test]
fn the_natural_pitch_is_the_width_aligned_to_256_bytes_for_every_element_size() {
    for (fmt, log2) in FORMATS {
        let align = 256u32 >> log2;
        for w in [1u32, 2, 15, 16, 17, 63, 64, 65, 100, 255, 256, 257, 1000, 4096, 16384] {
            let s = texture_spec(&t_sharp(fmt, (w, 5), 0, 9, 0, 0)).unwrap();
            let want = w.next_multiple_of(align);
            assert_eq!(s.desc.linear_pitch, Some(want), "format {fmt} width {w}");
            let l = s.layout.as_ref().unwrap();
            assert_eq!((l.mips[0].pitch, l.slice_size), (want, (u64::from(want) * 5) << log2), "format {fmt} width {w}");
            assert_eq!(l.mips[0].width, w, "the rows hold the width");
        }
    }
}

#[test]
fn a_custom_pitch_from_depth_and_pitch_msb_is_taken_and_detiles_by_rows() {
    // 1280 (DEPTH only), 8448 (PITCH_MSB set: pitch - 1 = 0x20ff), 16384 (the largest the 14 bits give: PITCH_MSB 1, DEPTH 0x1fff).
    for (fmt, log2, pitch, w) in [(22u32, 2u32, 1280u32, 1000u32), (22, 2, 8448, 1000), (1, 0, 16384, 16000), (77, 4, 8448, 8000)] {
        let w4 = w4_of(pitch);
        assert_eq!(w4 >> 13 & 1, u32::from(pitch > 8192), "PITCH_MSB of pitch {pitch}");
        let words = t_sharp(fmt, (w, 6), 0, 9, w4, 0);
        assert_eq!(unread_field(&words), None, "pitch {pitch}");
        let s = texture_spec(&words).unwrap();
        assert_eq!(s.desc.linear_pitch, Some(pitch), "pitch {pitch}");
        let l = s.layout.as_ref().unwrap();
        assert_eq!((l.mips[0].pitch, l.slice_size), (pitch, (u64::from(pitch) * 6) << log2));
        assert_eq!(texture_bytes(&words).unwrap().len, l.slice_size);
        // The rows lie `pitch` elements apart: row 3 starts at 3 * pitch, and the padding is not part of the image.
        let rows = noise((w as usize * 6) << log2);
        let mut mem = vec![0u8; l.size(1) as usize];
        l.tile_mip(&rows, 0, 0, &mut mem).unwrap();
        let (rb, pb) = ((w as usize) << log2, (pitch as usize) << log2);
        assert_eq!(&mem[3 * pb..3 * pb + rb], &rows[3 * rb..4 * rb]);
        assert!(mem[rb..pb].iter().all(|&b| b == 0), "the padding stays empty");
        assert_eq!(l.detile_mip(&mem, 0, 0), rows);
        // The lax decode (the sheet and the extent of a write) reads the same pitch.
        assert_eq!(texture_spec_with(&words, true, ImageUses::default()).unwrap().desc.linear_pitch, Some(pitch));
    }
}

/// Every one of the 16384 values of DEPTH and PITCH_MSB, for every element size, against the sources' rule.
#[test]
fn every_value_of_depth_and_pitch_msb_is_natural_taken_short_or_unaligned() {
    for (fmt, log2) in FORMATS {
        let (w, align) = (1000u32, 256u32 >> log2);
        for code in 0..=0x3fffu32 {
            let words = t_sharp(fmt, (w, 3), 0, 9, code, 0);
            assert_eq!(unread_field(&words), None, "code {code:#x}");
            let r = texture_spec(&words);
            if code == 0 {
                assert_eq!(r.unwrap().desc.linear_pitch, Some(w.next_multiple_of(align)));
                continue;
            }
            let pitch = code + 1;
            if pitch < w {
                let s = r.unwrap();
                assert_eq!(s.desc.linear_pitch, Some(pitch), "code {code:#x}");
                assert_eq!(s.layout.unwrap_err(), Refusal::LinearPitchShort, "code {code:#x}");
            } else if pitch % align != 0 {
                assert_eq!(r.unwrap_err(), UNALIGNED, "format {fmt} code {code:#x}");
            } else {
                let s = r.unwrap();
                assert_eq!(s.desc.linear_pitch, Some(pitch), "format {fmt} code {code:#x}");
                assert_eq!(s.layout.unwrap().mips[0].pitch, pitch);
            }
        }
    }
}

#[test]
fn a_custom_pitch_below_the_width_refuses_by_the_layout() {
    // R32, width 1024, pitch 512 (a multiple of 64 elements, so aligned, but below the width).
    let s = texture_spec(&t_sharp(22, (1024, 4), 0, 9, w4_of(512), 0)).unwrap();
    assert_eq!(s.desc.linear_pitch, Some(512));
    let r = s.layout.unwrap_err();
    assert_eq!((r, r.name()), (Refusal::LinearPitchShort, "detile_linear_pitch_short"));
    assert_eq!(texture_bytes(&t_sharp(22, (1024, 4), 0, 9, w4_of(512), 0)).unwrap_err(), "detile_linear_pitch_short");
}

#[test]
fn more_than_one_level_refuses_detile_linear_levels() {
    for max_mip in [1u32, 3, 10] {
        let s = texture_spec(&t_sharp(22, (1024, 1024), 0, 9, 0, max_mip)).unwrap();
        assert_eq!(s.levels, max_mip + 1);
        assert_eq!(s.desc.linear_pitch, Some(1024));
        let r = s.layout.unwrap_err();
        assert_eq!((r, r.name()), (Refusal::LinearLevels, "detile_linear_levels"));
    }
}

#[test]
fn a_linear_array_or_cube_takes_the_natural_pitch_and_a_volume_refuses_by_name() {
    // The depth field of these types counts layers: it is no pitch (ALIAS-10: the natural pitch, addrlib `HwlComputeSurfaceInfoLinear`), and
    // PITCH_MSB is an unread bit (PITCH_MSB is for 1D, 2D and 2D-MSAA).
    for (fmt, bytes) in [(1u32, 1u32), (14, 2), (22, 4), (64, 8), (77, 16)] {
        for width in [1u32, 5, 100, 256, 300] {
            let want = width.next_multiple_of(256 / bytes);
            let array = t_sharp(fmt, (width, 8), 0, 13, 3, 0);
            let s = texture_spec(&array).unwrap();
            assert_eq!((s.dim, s.layers, s.desc.linear_pitch), (Dim::D2Array, 4, Some(want)), "array fmt {fmt} width {width}");
            let l = s.layout.as_ref().unwrap();
            assert!(l.linear);
            assert_eq!((l.mips[0].pitch, l.slice_size), (want, u64::from(want) * 8 * u64::from(bytes)));
            let cube = t_sharp(fmt, (width, width), 0, 11, 5, 0);
            let s = texture_spec(&cube).unwrap();
            assert_eq!((s.dim, s.desc.linear_pitch), (Dim::Cube, Some(want)), "cube fmt {fmt} width {width}");
            assert!(s.layout.is_ok());
        }
    }
    // Must change nothing: a block format of an array keeps no pitch (it refuses as before), a tiled array has none, a 2D T# is as before.
    let block = texture_spec(&t_sharp(169, (256, 256), 0, 13, 3, 0)).unwrap();
    assert_eq!(block.desc.linear_pitch, None);
    assert_eq!(texture_spec(&t_sharp(22, (256, 256), 9, 13, 3, 0)).unwrap().desc.linear_pitch, None);
    assert_eq!(texture_spec(&GAME_LINEAR).unwrap().desc.linear_pitch, Some(1024));
    assert_eq!(texture_spec(&t_sharp(22, (64, 64), 0, 10, 7, 0)).unwrap_err(), name::TEXTURE_3D_MODE);
    for ty in [13u32, 11, 10, 12, 14, 15] {
        let mut w = t_sharp(22, (256, 256), 0, ty, 5, 0);
        w[4] |= PITCH_MSB;
        assert_eq!(unread_field(&w), Some(("w4_gap", PITCH_MSB)), "type {ty}");
        assert_eq!(texture_spec(&w).unwrap_err(), name::TEXTURE_WORDS, "type {ty}");
    }
    // A linear 1D T# (type 8) reads PITCH_MSB like a linear 2D one (ISA Table 45: 1D, 2D and 2D-MSAA; covdesc2t R6).
    let mut one_d = t_sharp(22, (256, 256), 0, 8, 5, 0);
    one_d[4] |= PITCH_MSB;
    assert_eq!(unread_field(&one_d), None);
}

/// The gfx10 FORMAT codes of BC1 to BC7 (`rdna::format`): the block bytes of each are what `format_elem` gives.
const BC_FORMATS: [u32; 14] = [169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182];

fn block_bytes(fmt: u32) -> u32 {
    1 << detile::format_elem(fmt as u16).unwrap().0
}

#[test]
fn a_linear_block_format_has_its_natural_pitch_in_blocks() {
    // BC1 and BC4 are 8 bytes a block (256 / 8 = 32 blocks), the others 16 (16 blocks). 100x60 is 25x15 blocks: both round to 32.
    for (fmt, bytes) in [(169u32, 8u32), (170, 8), (175, 8), (171, 16), (173, 16), (177, 16), (179, 16), (181, 16), (182, 16)] {
        assert_eq!(block_bytes(fmt), bytes, "format {fmt}");
    }
    for fmt in [169u32, 181] {
        let s = texture_spec(&t_sharp(fmt, (100, 60), 0, 9, 0, 0)).unwrap();
        assert_eq!(s.desc.linear_pitch, Some(32), "format {fmt}");
        let l = s.layout.as_ref().unwrap();
        assert_eq!((l.mips[0].pitch, l.mips[0].width, l.mips[0].height), (32, 25, 15));
        assert_eq!((l.mips[0].texel_w, l.mips[0].texel_h), (100, 60));
        assert_eq!(l.slice_size, 32 * 15 * u64::from(block_bytes(fmt)));
        assert_eq!(texture_bytes(&t_sharp(fmt, (100, 60), 0, 9, 0, 0)).unwrap().len, l.slice_size);
    }
    // 60 texels is 15 blocks: 16 for a 16-byte block, 32 for an 8-byte one. 64 texels is 16 blocks exactly.
    assert_eq!(texture_spec(&t_sharp(181, (60, 60), 0, 9, 0, 0)).unwrap().desc.linear_pitch, Some(16));
    assert_eq!(texture_spec(&t_sharp(169, (60, 60), 0, 9, 0, 0)).unwrap().desc.linear_pitch, Some(32));
    assert_eq!(texture_spec(&t_sharp(181, (64, 64), 0, 9, 0, 0)).unwrap().desc.linear_pitch, Some(16));
    for fmt in BC_FORMATS {
        let align = 256 / block_bytes(fmt);
        for w in [1u32, 2, 3, 4, 5, 60, 64, 65, 100, 127, 128, 129, 256, 1000, 4096, 16384] {
            let s = texture_spec(&t_sharp(fmt, (w, 9), 0, 9, 0, 0)).unwrap();
            let want = w.div_ceil(4).next_multiple_of(align);
            assert_eq!(s.desc.linear_pitch, Some(want), "format {fmt} width {w}");
            let l = s.layout.as_ref().unwrap();
            assert_eq!((l.mips[0].pitch, l.mips[0].width, l.slice_size), (want, w.div_ceil(4), u64::from(want) * 3 * u64::from(block_bytes(fmt))), "format {fmt} width {w}");
        }
    }
}

#[test]
fn a_custom_block_pitch_is_a_texel_count() {
    // 256 texels: 64 blocks (BC1: 512 bytes, BC7: 1024 bytes, both multiples of 256).
    for (fmt, texels, blocks) in [(169u32, 256u32, 64u32), (181, 256, 64), (181, 64, 16), (169, 128, 32), (181, 8448, 2112), (169, 16384, 4096)] {
        let words = t_sharp(fmt, (texels.min(200), 40), 0, 9, w4_of(texels), 0);
        assert_eq!(unread_field(&words), None, "pitch {texels}");
        let s = texture_spec(&words).unwrap();
        assert_eq!(s.desc.linear_pitch, Some(blocks), "format {fmt} texels {texels}");
        let l = s.layout.as_ref().unwrap();
        assert_eq!((l.mips[0].pitch, l.slice_size), (blocks, u64::from(blocks) * 10 * u64::from(block_bytes(fmt))));
        assert!(crate::gpu::native_frame::images::linear_bc_custom_pitch(&s.t), "the census row counts it");
    }
}

/// Every one of the 16384 values of DEPTH and PITCH_MSB, for every block format, against the rule.
#[test]
fn every_value_of_depth_and_pitch_msb_of_a_block_format_is_natural_taken_short_or_unaligned() {
    for fmt in BC_FORMATS {
        let (w, bytes) = (1000u32, block_bytes(fmt));
        for code in 0..=0x3fffu32 {
            let words = t_sharp(fmt, (w, 8), 0, 9, code, 0);
            assert_eq!(unread_field(&words), None, "code {code:#x}");
            let r = texture_spec(&words);
            if code == 0 {
                assert_eq!(r.unwrap().desc.linear_pitch, Some(250u32.next_multiple_of(256 / bytes)));
                continue;
            }
            let texels = code + 1;
            if texels < w {
                let s = r.unwrap();
                assert_eq!(s.desc.linear_pitch, Some(texels / 4), "format {fmt} code {code:#x}");
                assert_eq!(s.layout.unwrap_err(), Refusal::LinearPitchShort, "format {fmt} code {code:#x}");
            } else if texels % 4 != 0 || ((texels / 4) * bytes) % 256 != 0 {
                assert_eq!(r.unwrap_err(), BC_UNALIGNED, "format {fmt} code {code:#x}");
            } else {
                let s = r.unwrap();
                assert_eq!(s.desc.linear_pitch, Some(texels / 4), "format {fmt} code {code:#x}");
                assert_eq!(s.layout.unwrap().mips[0].pitch, texels / 4);
            }
        }
    }
    assert_eq!(BC_UNALIGNED, "texture_linear_bc_pitch_unaligned");
}

#[test]
fn a_block_pitch_that_is_not_a_whole_number_of_blocks_or_of_256_bytes_refuses() {
    // 258 and 260 texels: 258 is no multiple of 4; 260 is 65 blocks, 520 bytes of BC1 (not a multiple of 256).
    assert_eq!(texture_spec(&t_sharp(169, (200, 40), 0, 9, w4_of(258), 0)).unwrap_err(), BC_UNALIGNED);
    assert_eq!(texture_spec(&t_sharp(181, (200, 40), 0, 9, w4_of(258), 0)).unwrap_err(), BC_UNALIGNED);
    assert_eq!(texture_spec(&t_sharp(169, (200, 40), 0, 9, w4_of(260), 0)).unwrap_err(), BC_UNALIGNED);
    // 64 texels: 16 blocks of 8 bytes is 128 bytes (refused for BC1), 256 bytes of BC7 (taken).
    assert_eq!(texture_spec(&t_sharp(169, (60, 40), 0, 9, w4_of(64), 0)).unwrap_err(), BC_UNALIGNED);
    assert_eq!(texture_spec(&t_sharp(181, (60, 40), 0, 9, w4_of(64), 0)).unwrap().desc.linear_pitch, Some(16));
    // Below the width in texels: the layout names it.
    let s = texture_spec(&t_sharp(181, (1024, 64), 0, 9, w4_of(512), 0)).unwrap();
    assert_eq!(s.desc.linear_pitch, Some(128));
    assert_eq!(s.layout.unwrap_err(), Refusal::LinearPitchShort);
    // More than one level: the layout names it, as for a plain format.
    let s = texture_spec(&t_sharp(169, (256, 256), 0, 9, 0, 3)).unwrap();
    assert_eq!(s.layout.unwrap_err(), Refusal::LinearLevels);
}

#[test]
fn a_linear_block_array_cube_or_volume_gets_no_pitch() {
    let array = t_sharp(169, (256, 256), 0, 13, 3, 0);
    let s = texture_spec(&array).unwrap();
    assert_eq!((s.dim, s.desc.linear_pitch), (Dim::D2Array, None));
    assert_eq!(s.layout.unwrap_err().name(), "detile_linear_pitch_missing");
    assert!(!crate::gpu::native_frame::images::linear_bc_custom_pitch(&s.t), "an array is no 2D T#: no census row");
}

/// The block bytes of a linear BC1 surface of 100x60 texels, as the game lays them (rows of 32 blocks), come out as the source blocks.
#[test]
fn a_linear_block_surface_detiles_to_its_source_blocks() {
    for (fmt, w4) in [(169u32, 0u32), (169, w4_of(256)), (181, 0), (181, w4_of(256))] {
        let bytes = block_bytes(fmt) as usize;
        let s = texture_spec(&t_sharp(fmt, (100, 60), 0, 9, w4, 0)).unwrap();
        let l = s.layout.as_ref().unwrap();
        let pitch = l.mips[0].pitch as usize;
        let blocks = noise(25 * 15 * bytes);
        let mut mem = vec![0u8; l.size(1) as usize];
        l.tile_mip(&blocks, 0, 0, &mut mem).unwrap();
        // Block row 3 lies `pitch` blocks after row 2, and the padding after 25 blocks stays empty.
        assert_eq!(&mem[3 * pitch * bytes..(3 * pitch + 25) * bytes], &blocks[3 * 25 * bytes..4 * 25 * bytes]);
        assert!(mem[25 * bytes..pitch * bytes].iter().all(|&b| b == 0));
        assert_eq!(l.detile_mip(&mem, 0, 0), blocks, "format {fmt} pitch {pitch}");
    }
}

/// Must change nothing: an uncompressed linear T# keeps its pitch in texels, a tiled block T# takes no pitch and keeps its layout, and the census
/// row does not count either.
#[test]
fn uncompressed_linear_and_tiled_block_t_sharps_are_unchanged() {
    for (fmt, log2) in FORMATS {
        let s = texture_spec(&t_sharp(fmt, (100, 60), 0, 9, 0, 0)).unwrap();
        assert_eq!(s.desc.linear_pitch, Some(100u32.next_multiple_of(256 >> log2)), "format {fmt}");
        assert!(!crate::gpu::native_frame::images::linear_bc_custom_pitch(&s.t));
        let s = texture_spec(&t_sharp(fmt, (1000, 3), 0, 9, w4_of(1024), 0)).unwrap_or_else(|e| panic!("{e}"));
        assert!(!crate::gpu::native_frame::images::linear_bc_custom_pitch(&s.t), "a custom pitch of a plain format is not the BC row");
    }
    assert_eq!(texture_spec(&t_sharp(22, (100, 60), 0, 9, w4_of(1000), 0)).unwrap_err(), UNALIGNED, "plain: texels times 4 bytes must be 256");
    for sw in [1u32, 5, 9, 24, 27] {
        let w = t_sharp(169, (64, 32), sw, 9, 0x123, 0);
        let s = texture_spec(&w).unwrap();
        assert_eq!(s.desc.linear_pitch, None, "mode {sw}");
        assert!(!crate::gpu::native_frame::images::linear_bc_custom_pitch(&s.t));
        let same = NativeLayout::for_game(&SurfaceDesc { linear_pitch: None, ..s.desc }).unwrap();
        assert_eq!(s.layout.unwrap().slice_size, same.slice_size);
    }
}

/// Must change nothing: a tiled T# (the game's own, and a mode 9 one with the pitch bits set) takes no pitch, its layout is the one
/// `NativeLayout::for_game` gives, and w4 bit 13 stays the unread gap.
#[test]
fn a_tiled_t_sharp_is_unchanged() {
    let s = texture_spec(&GAME_TILED).unwrap();
    assert_eq!((s.t.sw_mode, s.desc.linear_pitch), (9, None));
    let l = s.layout.as_ref().unwrap();
    let same = NativeLayout::for_game(&SurfaceDesc { linear_pitch: None, ..s.desc }).unwrap();
    assert_eq!((l.slice_size, l.linear, l.mips.len(), l.mips[0].pitch), (same.slice_size, false, same.mips.len(), same.mips[0].pitch));
    for sw in [1u32, 5, 9, 24, 27] {
        let w = t_sharp(56, (64, 32), sw, 9, 0, 0);
        assert_eq!(texture_spec(&w).unwrap().desc.linear_pitch, None, "mode {sw}");
        // DEPTH of a tiled 2D T# is no pitch (it was never read); PITCH_MSB is an unread bit and still refuses by its name.
        let with_depth = t_sharp(56, (64, 32), sw, 9, 0x123, 0);
        assert_eq!(texture_spec(&with_depth).unwrap().desc.linear_pitch, None, "mode {sw}");
        let msb = t_sharp(56, (64, 32), sw, 9, PITCH_MSB, 0);
        assert_eq!(unread_field(&msb), Some(("w4_gap", PITCH_MSB)), "mode {sw}");
        assert_eq!(texture_spec(&msb).unwrap_err(), name::TEXTURE_WORDS, "mode {sw}");
    }
    // The other w4 bits no source defines (15:14, 31:29) are read and ignored with a census row (covdesc2t R3).
    for b in [14u32, 15, 29, 30, 31] {
        assert!(unread_field(&t_sharp(22, (64, 64), 0, 9, 1 << b, 0)).is_none(), "w4 bit {b}");
    }
}
