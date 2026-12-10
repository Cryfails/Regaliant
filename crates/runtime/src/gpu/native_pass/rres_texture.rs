//! The pure T# decode of the owned pass close (R-RES): the game's 8 T# words in, a checked description out, or a named
//! refusal. No device, no image cache, no view. Texture residency and native views are not here (T1 and T2).
//!
//! native: not yet checked (every item of this file).
//!
//! `Tsharp::decode` (desc.rs) stays the field reader. This adds what the old core's view mapping does silently and STRICT
//! turns into refusals: words and bits the code never reads (w6, w7, the unread bits of w1 to w5), a nonzero T# min
//! lod, a type it would turn into a 2D view (`_ => TYPE_2D`), a format with no Vulkan mapping (`vk_format(..).unwrap()`),
//! a swizzle mode it cannot lay out, and a mip range that runs backwards (the old base level clamp). The pure format
//! table (`images::vk_format`) is reused as it is: a table, no state.
//!
//! Off is zero work: nothing calls this yet.

#![allow(dead_code)]

use ash::vk;
use rdna::translate::ImageDim;

use super::rres_slot::WORDS_SHAPE;
use crate::gpu::desc::Tsharp;
use crate::gpu::native_frame::detile;
use crate::gpu::images;

/// A nonzero T# bit that the decode does not map, or a value it cannot lay out. The row names the field.
pub(in crate::gpu::native_pass) const WORDS_UNMAPPED: &str = "rres_texture_words_unmapped";
/// The T# min lod is nonzero (it is not mapped through `VK_EXT_image_view_min_lod`).
pub(in crate::gpu::native_pass) const MIN_LOD: &str = "rres_texture_min_lod";
/// The T# type is 1D (8), MSAA (14, 15) or not a type at all.
pub(in crate::gpu::native_pass) const TYPE: &str = "rres_texture_type";
/// The T# format has no Vulkan format.
pub(in crate::gpu::native_pass) const FORMAT: &str = "rres_texture_format";

/// One named refusal, with the field the row prints and, for unmapped words, the offending bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct TextureRefusal {
    pub name: &'static str,
    pub field: &'static str,
    pub bits: u32,
}

fn refuse<T>(name: &'static str, field: &'static str, bits: u32) -> Result<T, TextureRefusal> {
    Err(TextureRefusal { name, field, bits })
}

/// The bits of each T# word the decode does not read, with the field's name. Every dword that is not listed is read
/// whole. The names are the gfx10 register field names (INFERRED); the masks are what matters.
const UNMAPPED: [&[(u32, &str)]; 8] = [
    &[],
    &[(1 << 29, "format_bit29")],
    &[(0x3 << 12, "width_hi_gap"), (0xf << 28, "perf_mod_and_up")],
    &[(0x7 << 25, "bc_swizzle")],
    &[(0x7 << 13, "w4_gap"), (0x7 << 29, "w4_upper")],
    &[(0xf, "array_pitch"), (!0xff, "w5_upper")],
    &[(!0, "w6")],
    &[(!0, "w7")],
];

/// A T# that passed every check. `t` is `Tsharp::decode` of the same words; `format` and `dim` are the checked
/// mappings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct TextureDecode {
    pub t: Tsharp,
    pub format: vk::Format,
    pub dim: ImageDim,
}

/// The pure T# decode. Checks run in this order: shape (8 words, `rres_words_shape`), unmapped bits (word order),
/// min lod, type, format, swizzle mode, mip range.
///
/// native: not yet checked.
pub(in crate::gpu::native_pass) fn decode(words: &[u32]) -> Result<TextureDecode, TextureRefusal> {
    if words.len() != 8 {
        return refuse(WORDS_SHAPE, "words", words.len() as u32);
    }
    for (word, table) in words.iter().zip(UNMAPPED.iter()) {
        for &(mask, field) in *table {
            if word & mask != 0 {
                return refuse(WORDS_UNMAPPED, field, word & mask);
            }
        }
    }
    let t = Tsharp::decode(words);
    if t.min_lod != 0 {
        return refuse(MIN_LOD, "min_lod", t.min_lod);
    }
    if matches!(t.ty, 8 | 14 | 15) {
        return refuse(TYPE, "type", t.ty);
    }
    let dim = ImageDim::from_type(t.ty, t.depth).ok_or(TextureRefusal { name: TYPE, field: "type", bits: t.ty })?;
    let format = images::vk_format(t.format).ok_or(TextureRefusal { name: FORMAT, field: "format", bits: u32::from(t.format) })?;
    // An XOR mode (16 to 27) takes the chip's one pipe input like every other (`detile::game_pipes`: addrlib selects one pattern table per
    // device), so its layout is `NativeLayout::for_game`'s whenever the mode has a pattern table (17, 18, 21, 22, 24 to 27).
    // Swizzle modes the layout code has no table for (12 to 15, 16, 19, 20, 23, 28 to 31) are not guessed.
    if !(matches!(t.sw_mode, 0..=11) || (detile::is_xor(t.sw_mode) && detile::has_layout(t.sw_mode))) {
        return refuse(WORDS_UNMAPPED, "sw_mode", t.sw_mode);
    }
    if t.last_level < t.base_level {
        return refuse(WORDS_UNMAPPED, "last_level_below_base", t.last_level);
    }
    Ok(TextureDecode { t, format, dim })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 2D RGBA8 UNORM T#, 64x32, one mip, linear swizzle, identity swizzle (xyzw = 4 5 6 7).
    fn good() -> [u32; 8] {
        let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
        // Width 64: (63 & 3) in w1[31:30], (63 >> 2) in w2[11:0]; height 32: 31 in w2[27:14].
        [0x0010_0000, (56 << 20) | (3 << 30), 15 | (31 << 14), dst | (9 << 28), 0, 0, 0, 0]
    }

    fn refusal(words: &[u32]) -> (&'static str, &'static str) {
        match decode(words) { Err(e) => (e.name, e.field), Ok(d) => panic!("accepted {d:?}") }
    }

    fn with(i: usize, v: u32) -> [u32; 8] {
        let mut w = good();
        w[i] = v;
        w
    }

    #[test]
    fn rres_texture_decode_maps_the_games_words() {
        let d = decode(&good()).unwrap();
        assert_eq!(d.format, vk::Format::R8G8B8A8_UNORM);
        assert_eq!(d.dim, ImageDim::D2);
        assert_eq!((d.t.width, d.t.height, d.t.depth, d.t.sw_mode, d.t.dst_sel), (64, 32, 1, 0, 0xfac));
        assert_eq!(d.t, Tsharp::decode(&good()));
        // Cube, 3D, 1D array and 2D array are the accepted types.
        for ty in [10u32, 11, 12, 13] {
            assert!(decode(&with(3, (good()[3] & 0x0fff_ffff) | (ty << 28))).is_ok(), "type {ty}");
        }
        // A mip range and a plain swizzle mode.
        assert!(decode(&with(3, good()[3] | (1 << 12) | (3 << 16) | (9 << 20))).is_ok());
    }

    #[test]
    fn rres_texture_words_unmapped_names_every_unread_bit() {
        let cases: [(usize, u32, &str); 12] = [
            (1, 1 << 29, "format_bit29"), (2, 1 << 12, "width_hi_gap"), (2, 1 << 28, "perf_mod_and_up"),
            (3, 1 << 25, "bc_swizzle"), (4, 1 << 13, "w4_gap"), (4, 1 << 29, "w4_upper"), (5, 1, "array_pitch"),
            (5, 1 << 8, "w5_upper"), (5, 1 << 31, "w5_upper"), (6, 1, "w6"), (6, 1 << 31, "w6"), (7, 0x8000, "w7"),
        ];
        for (word, bit, field) in cases {
            assert_eq!(refusal(&with(word, good()[word] | bit)), (WORDS_UNMAPPED, field), "word {word} bit {bit:#x}");
        }
        // The bits it does read pass: base array, depth, max mip.
        let mut w = good();
        w[4] = (5 << 16) | 3;
        w[5] = 7 << 4;
        assert!(decode(&w).is_ok());
    }

    #[test]
    fn rres_texture_min_lod_refuses() {
        assert_eq!(refusal(&with(1, good()[1] | (1 << 8))), (MIN_LOD, "min_lod"));
        assert_eq!(decode(&with(1, good()[1] | (1 << 8))).unwrap_err().bits, 1);
    }

    #[test]
    fn rres_texture_type_refuses() {
        for ty in [0u32, 1, 7, 8, 14, 15] {
            assert_eq!(refusal(&with(3, (good()[3] & 0x0fff_ffff) | (ty << 28))), (TYPE, "type"), "type {ty}");
        }
    }

    #[test]
    fn rres_texture_format_refuses() {
        let at = |f: u32| with(1, (good()[1] & !(0x1ff << 20)) | (f << 20));
        for f in [0u32, 3, 4, 100, 400] {
            assert_eq!(refusal(&at(f)), (FORMAT, "format"), "format {f}");
        }
        assert_eq!(decode(&at(22)).unwrap().format, vk::Format::R32_SFLOAT);
    }

    #[test]
    fn rres_texture_xor_modes_take_the_chip_wide_layout_and_unmapped_modes_stay_named() {
        let at = |sw: u32| with(3, (good()[3] & !(0x1f << 20)) | (sw << 20));
        // Every XOR mode with a pattern table is taken (it was `rres_texture_xor_unproven`), and the layout the decode names it for exists
        // at every element size of the T# FORMAT table's 1 to 16 byte formats.
        for sw in 16u32..=27 {
            let has = detile::has_layout(sw);
            assert_eq!(decode(&at(sw)).is_ok(), has, "mode {sw}");
            if has {
                for fmt in [1u16, 14, 56, 64, 77] {
                    let d = detile::SurfaceDesc { sw_mode: sw, format: fmt, width: 64, height: 32, levels: 1, slices: 1, linear_pitch: None };
                    assert!(detile::NativeLayout::for_game(&d).is_ok(), "mode {sw} format {fmt}");
                }
            } else {
                assert_eq!(refusal(&at(sw)), (WORDS_UNMAPPED, "sw_mode"), "mode {sw}");
            }
        }
        // The modes the old rule took stay taken (0 to 11), and the layout code has no table for these: named, not guessed.
        for sw in 0u32..=11 {
            assert!(decode(&at(sw)).is_ok(), "mode {sw}");
        }
        for sw in [12u32, 13, 14, 15, 28, 29, 30, 31] {
            assert_eq!(refusal(&at(sw)), (WORDS_UNMAPPED, "sw_mode"), "mode {sw}");
        }
    }

    #[test]
    fn rres_texture_mip_range_running_backwards_refuses() {
        let w3 = (good()[3] & !(0xff << 12)) | (3 << 12) | (2 << 16);
        assert_eq!(refusal(&with(3, w3)), (WORDS_UNMAPPED, "last_level_below_base"));
    }

    #[test]
    fn rres_texture_words_shape_refuses() {
        assert_eq!(refusal(&good()[..7]), (WORDS_SHAPE, "words"));
        assert_eq!(refusal(&[0; 9]), (WORDS_SHAPE, "words"));
        assert_eq!(refusal(&[]), (WORDS_SHAPE, "words"));
    }
}
