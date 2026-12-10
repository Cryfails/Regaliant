//! The pure T# decode of the owned pass close (R-RES): the game's 8 T# words in, a checked description out, or a named
//! refusal. No device, no image cache, no view. Texture residency and native views are not here (T1 and T2).
//!
//! native: not yet checked (every item of this file).
//!
//! `Tsharp::decode` (desc.rs) stays the field reader. This adds what the old core's view mapping does silently and STRICT
//! turns into refusals: words and bits the code never reads (w6, w7, the unread bits of w1 to w5), a T# min
//! lod above the view's last level, a type it would turn into a 2D view (`_ => TYPE_2D`), a format with no Vulkan mapping (`vk_format(..).unwrap()`),
//! a swizzle mode it cannot lay out, and a mip range that runs backwards (the old base level clamp). The format is the native map's
//! (`native_frame::images::vkformat::resolve`: the old table's format with the identity channel order, else the format the device
//! offers for the layouts the old table lacks, with the channel order the decode carries as `chan`); it asks the device only for a
//! format the old table has no entry for.
//!
//! Off is zero work: nothing calls this yet.

#![allow(dead_code)]

use ash::vk;
use rdna::translate::ImageDim;

use super::rres_slot::WORDS_SHAPE;
use crate::gpu::desc::Tsharp;
use crate::gpu::native_frame::detile;
use crate::gpu::native_frame::images::vkformat;

/// A nonzero T# bit that the decode does not map, or a value it cannot lay out. The row names the field.
pub(in crate::gpu::native_pass) const WORDS_UNMAPPED: &str = "rres_texture_words_unmapped";
/// The T# min lod is above the absolute index of the view's last mip level (`last_level`), which `VK_EXT_image_view_min_lod` cannot hold
/// (VUID-VkImageViewMinLodCreateInfoEXT-minLod-06456). The same rule as `images::view_min_lod`.
pub(in crate::gpu::native_pass) const MIN_LOD: &str = "rres_texture_min_lod_beyond_view";
/// The T# type is 1D (8) or not a type at all. (MSAA, 14 and 15, is taken: one level of 2, 4 or 8 samples, `MSAA_RANGE`.)
pub(in crate::gpu::native_pass) const TYPE: &str = "rres_texture_type";
/// A multisampled T# (type 14 or 15) whose BASE_LEVEL is not 0 or whose LAST_LEVEL is not the log2 of 2, 4 or 8 samples (RDNA2 ISA, image resource: "For
/// MSAA, this should be set to 0", "For MSAA, holds log2(number of samples)"), or whose MAX_MIP is none of 0, the count and its log2.
pub(in crate::gpu::native_pass) const MSAA_RANGE: &str = "texture_msaa_range_unmodeled";
/// A multisampled T# in a swizzle mode other than 24 and 27: addrlib's `Gfx10MsaaSwModeMask` holds the Z_X and R_X modes of 64 KiB only (`MsaaLayout`).
pub(in crate::gpu::native_pass) const MSAA_MODE: &str = "detile_msaa_unmodeled";
/// The T# format has no Vulkan format (not in the old table, not in the native map).
pub(in crate::gpu::native_pass) const FORMAT: &str = "rres_texture_format";
/// The T# format has a Vulkan format in the native map (`vkformat`) but the device offers none of its candidates with the features a
/// sampled texture needs.
pub(in crate::gpu::native_pass) const FORMAT_NOT_OFFERED: &str = "rres_texture_format_not_offered";
/// The T# swizzle mode is one the chip does not offer for the resource (`detile::on_chip_2d`, `detile::on_chip_3d`): AMD addrlib's
/// `Gfx10Lib::ValidateSwModeParams` accepts a 2D resource only in `Gfx10Rsrc2dSwModeMask` and a 3D one only in `Gfx10Rsrc3dSwModeMask`,
/// and the VAR modes need the RB+ block size the console's library does not have. The name is `detile::Refusal::SwizzleModeNotOnChip`'s.
pub(in crate::gpu::native_pass) const SWIZZLE_MODE_NOT_ON_CHIP: &str = "swizzle_mode_not_on_chip";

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
    /// Where the T#'s stored channels sit in `format`'s components (`vkformat::NativeFormat::chan`): the identity for every format the
    /// old table maps. A view built from this decode puts the T#'s DST_SEL through it (`vkformat::in_components`), and a border or clear
    /// value it makes does likewise.
    pub chan: [u8; 4],
    pub dim: ImageDim,
}

/// The pure T# decode. Checks run in this order: shape (8 words, `rres_words_shape`), unmapped bits (word order),
/// type, format, swizzle mode, mip range, min lod (the last, it needs the mip range).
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
    if t.ty == 8 {
        return refuse(TYPE, "type", t.ty);
    }
    let dim = ImageDim::from_type(t.ty, t.depth).ok_or(TextureRefusal { name: TYPE, field: "type", bits: t.ty })?;
    let native = vkformat::resolve(t.format).map_err(|why| TextureRefusal { name: if why == crate::gpu::native_frame::images::name::TEXTURE_FORMAT_NOT_OFFERED { FORMAT_NOT_OFFERED } else { FORMAT }, field: "format", bits: u32::from(t.format) })?;
    // A mode the chip offers for this resource is taken: linear and the 14 thin modes (`detile::on_chip_2d`) for a surface, linear and the
    // modes of `detile::on_chip_3d` for a volume (type 10). An XOR mode takes the chip's one pipe input (`detile::game_pipes`: addrlib selects
    // one pattern table per device). Every other value of the field is addrlib's own refusal, named here and never guessed.
    // A multisampled T#: the sample count is LAST_LEVEL's log2 and the resource is one level (`images::samples_of_tsharp`), in a mode addrlib's multisample
    // mask holds (`MsaaLayout`: 24 and 27). The mip range below is then the sample count's, not a chain.
    let msaa = matches!(t.ty, 14 | 15);
    if msaa {
        if let Err(name) = crate::gpu::native_frame::images::samples_of_tsharp(t.base_level, t.last_level, t.max_mip) {
            return refuse(name, "last_level", t.last_level);
        }
        if !matches!(t.sw_mode, 24 | 27) {
            return refuse(MSAA_MODE, "sw_mode", t.sw_mode);
        }
    }
    let on_chip = if t.ty == 10 { detile::on_chip_3d(t.sw_mode) } else { detile::on_chip_2d(t.sw_mode) };
    if !on_chip {
        return refuse(SWIZZLE_MODE_NOT_ON_CHIP, "sw_mode", t.sw_mode);
    }
    if !msaa && t.last_level < t.base_level {
        return refuse(WORDS_UNMAPPED, "last_level_below_base", t.last_level);
    }
    // The T# MIN_LOD (4.8 fixed point, w1 bits 19:8) is mapped, not refused: it is the view's `VkImageViewMinLodCreateInfoEXT::minLod`, an
    // ABSOLUTE level index of the image (counted from level 0, not from BASE_LEVEL), so `t.min_lod` goes to the view as it is. Evidence:
    // PAL `gfx9Device.cpp` `BuildImageSrd` writes `FloatToUFixed(viewInfo.minLod, 4, 8)` into `srd.gfx10.min_lod` beside a separate
    // `srd.base_level`, the PAL Vulkan layer copies the Vulkan `minLod` into `viewInfo.minLod` unchanged, and the Vulkan spec's `d' =
    // max(level_base + clamp(lambda, 0, q), minLod_imageView)` with "minLod_imageView must be less than or equal to level_base + q" is in
    // image level indices (see `images::view_min_lod`). The device's `minLod` feature and the sampled-view rule are the view's (T2).
    // (A multisampled T#'s LAST_LEVEL is the sample count's log2, and its one level is index 0.)
    if t.min_lod > if msaa { 0 } else { t.last_level * 256 } {
        return refuse(MIN_LOD, "min_lod", t.min_lod);
    }
    Ok(TextureDecode { t, format: native.format, chan: native.chan, dim })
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
    fn rres_texture_min_lod_is_absolute_and_refuses_beyond_the_last_level() {
        // Must change nothing: MIN_LOD 0 decodes as before.
        assert_eq!(decode(&good()).unwrap().t.min_lod, 0);
        // good(): one level (last_level 0), so any nonzero MIN_LOD is past the last level index.
        assert_eq!(refusal(&with(1, good()[1] | (1 << 8))), (MIN_LOD, "min_lod"));
        assert_eq!(decode(&with(1, good()[1] | (1 << 8))).unwrap_err().bits, 1);
        // BASE_LEVEL 0, last level 3 (w3 bits 19:16): up to 3.0 (0x300) maps and is kept raw; 0x301 refuses.
        let lv = |base: u32, last: u32, lod: u32| {
            let mut w = good();
            w[3] |= (base << 12) | (last << 16);
            w[1] |= lod << 8;
            w
        };
        assert_eq!(decode(&lv(0, 3, 0x180)).unwrap().t.min_lod, 0x180);
        assert_eq!(decode(&lv(0, 3, 0x300)).unwrap().t.min_lod, 0x300);
        assert_eq!(refusal(&lv(0, 3, 0x301)), (MIN_LOD, "min_lod"));
        // BASE_LEVEL 2, last level 5: the value is the image's level index, not shifted by the base: 5.0 (0x500) maps, and a value
        // below the base (0x100) maps too; 0x501 refuses (it would be accepted if the bound were view-relative, levels - 1 = 3).
        assert_eq!(decode(&lv(2, 5, 0x500)).unwrap().t.min_lod, 0x500);
        assert_eq!(decode(&lv(2, 5, 0x100)).unwrap().t.min_lod, 0x100);
        assert_eq!(decode(&lv(2, 5, 0x400)).unwrap().t.min_lod, 0x400);
        assert_eq!(refusal(&lv(2, 5, 0x501)), (MIN_LOD, "min_lod"));
        // Every 4.8 value up to the largest one the 12-bit field holds is read whole (no bit is dropped).
        assert_eq!(Tsharp::decode(&lv(0, 15, 0xfff)).min_lod, 0xfff);
    }

    #[test]
    fn rres_texture_type_refuses() {
        for ty in [0u32, 1, 7, 8] {
            assert_eq!(refusal(&with(3, (good()[3] & 0x0fff_ffff) | (ty << 28))), (TYPE, "type"), "type {ty}");
        }
    }

    /// A multisampled T# (types 14 and 15, RDNA2 ISA image resource): BASE_LEVEL 0, LAST_LEVEL the log2 of the sample count, MAX_MIP the same log2 (what the
    /// open AMD drivers write; 0 and the count are named), in mode 24 or 27. Every other value of those fields is a named refusal, never a smaller count.
    #[test]
    fn rres_texture_msaa_types_are_taken_with_their_fields_and_nothing_else() {
        let words = |ty: u32, base: u32, last: u32, sw: u32, max_mip: u32| {
            let mut w = good();
            w[3] = (good()[3] & 0xfff) | (base << 12) | (last << 16) | (sw << 20) | (ty << 28);
            w[5] = max_mip << 4;
            w
        };
        for (ty, dim) in [(14u32, ImageDim::D2Msaa), (15, ImageDim::D2MsaaArray)] {
            for (last, samples) in [(1u32, 2u32), (2, 4), (3, 8)] {
                for sw in [24u32, 27] {
                    let d = decode(&words(ty, 0, last, sw, last)).unwrap_or_else(|e| panic!("type {ty} last {last} sw {sw}: {e:?}"));
                    assert_eq!((d.dim, d.t.last_level), (dim, last));
                    for mm in [0, samples, 15] {
                        assert_eq!(refusal(&words(ty, 0, last, sw, mm)), (MSAA_RANGE, "last_level"), "max_mip {mm}");
                    }
                }
                // A mode addrlib's multisample mask does not hold.
                for sw in [0u32, 5, 9, 25, 26] {
                    assert_eq!(refusal(&words(ty, 0, last, sw, last)), (MSAA_MODE, "sw_mode"), "type {ty} mode {sw}");
                }
            }
            for (base, last) in [(1u32, 2u32), (0, 0), (0, 4), (0, 9), (3, 3)] {
                assert_eq!(refusal(&words(ty, base, last, 27, 0)), (MSAA_RANGE, "last_level"), "type {ty} base {base} last {last}");
            }
        }
        // Must change nothing: the single-sample types decode as before, the 1D type is still refused.
        assert!(decode(&words(9, 0, 0, 0, 0)).is_ok());
        assert_eq!(refusal(&words(8, 0, 0, 0, 0)), (TYPE, "type"));
    }

    #[test]
    fn rres_texture_format_refuses() {
        let at = |f: u32| with(1, (good()[1] & !(0x1ff << 20)) | (f << 20));
        for f in [0u32, 3, 4, 100, 400] {
            assert_eq!(refusal(&at(f)), (FORMAT, "format"), "format {f}");
        }
        assert_eq!(decode(&at(22)).unwrap().format, vk::Format::R32_SFLOAT);
    }

    /// The format is the native map's (`vkformat`): the old table's format with the identity channel order and no question to the device,
    /// else the format the device offers for the layouts the old table lacks, with the order the decode carries (`chan`, which a view's DST_SEL
    /// goes through); a device that offers none of a format's candidates is `rres_texture_format_not_offered`, a format no map has is
    /// `rres_texture_format`.
    #[test]
    fn rres_texture_decode_takes_the_native_format_map_and_carries_its_channel_order() {
        use crate::gpu::native_frame::images::vkformat::made_up_device;
        use vk::Format as F;
        let at = |f: u32| with(1, (good()[1] & !(0x1ff << 20)) | (f << 20));
        let id = [0u8, 1, 2, 3];
        let added: [(u32, F, [u8; 4]); 9] = [
            (44, F::A2B10G10R10_UNORM_PACK32, [3, 0, 1, 2]),
            (45, F::A2B10G10R10_SNORM_PACK32, [3, 0, 1, 2]),
            (48, F::A2B10G10R10_UINT_PACK32, [3, 0, 1, 2]),
            (49, F::A2B10G10R10_SINT_PACK32, [3, 0, 1, 2]),
            (51, F::A2B10G10R10_SNORM_PACK32, id),
            (55, F::A2B10G10R10_SINT_PACK32, id),
            (134, F::A1B5G5R5_UNORM_PACK16_KHR, id),
            (135, F::R5G5B5A1_UNORM_PACK16, [3, 2, 1, 0]),
            (136, F::A4B4G4R4_UNORM_PACK16, id),
        ];
        made_up_device(None);
        for (f, vkf, chan) in added {
            let d = decode(&at(f)).unwrap_or_else(|e| panic!("format {f}: {e:?}"));
            assert_eq!((d.format, d.chan), (vkf, chan), "format {f}");
        }
        // Must change nothing: a format the old table maps keeps its format and the identity order.
        let d = decode(&good()).unwrap();
        assert_eq!((d.format, d.chan), (F::R8G8B8A8_UNORM, id));
        // The scaled 10_10_10_2 kinds have no sampled Vulkan format on any device.
        for f in [46u32, 47, 52, 53] {
            assert_eq!(refusal(&at(f)), (FORMAT, "format"), "format {f}");
        }
        // A device that reports nothing: the added formats are the named fallback, the old table's are not asked.
        made_up_device(Some((true, std::collections::HashMap::new())));
        for (f, ..) in added {
            assert_eq!(refusal(&at(f)), (FORMAT_NOT_OFFERED, "format"), "format {f}");
        }
        assert!(decode(&good()).is_ok());
        made_up_device(None);
    }

    #[test]
    fn rres_texture_every_value_of_the_swizzle_mode_field_is_taken_or_named() {
        let at = |sw: u32, ty: u32| with(3, (good()[3] & !(0x1f << 20) & 0x0fff_ffff) | (sw << 20) | (ty << 28));
        // A surface (type 9, 2D): the modes the chip offers (linear and the 14 of `MAPPED_MODES`) are taken, and each XOR mode's layout exists at
        // every element size of the T# FORMAT table's 1 to 16 byte formats.
        for sw in 0u32..32 {
            let on_chip = sw == 0 || detile::MAPPED_MODES.contains(&sw);
            assert_eq!(detile::on_chip_2d(sw), on_chip, "mode {sw}");
            if on_chip {
                assert!(decode(&at(sw, 9)).is_ok(), "mode {sw}");
                if sw != 0 {
                    for fmt in [1u16, 14, 56, 64, 77] {
                        let d = detile::SurfaceDesc { sw_mode: sw, format: fmt, width: 64, height: 32, levels: 1, slices: 1, linear_pitch: None };
                        assert!(detile::NativeLayout::for_game(&d).is_ok(), "mode {sw} format {fmt}");
                    }
                }
            } else {
                // 3, 4, 7, 8, 11 (they were taken by the old rule and refused later as no layout), 12 to 16, 19, 20, 23 and 28 to 31.
                assert_eq!(refusal(&at(sw, 9)), (SWIZZLE_MODE_NOT_ON_CHIP, "sw_mode"), "mode {sw}");
                assert_eq!(decode(&at(sw, 9)).unwrap_err().bits, sw, "mode {sw}");
            }
        }
        // A volume (type 10): linear and the modes of the 3D mask; a 2D-only mode (1, 2, 6, 10, 18, 22) is named, and the answer matches what
        // `for_game_3d` lays out (linear is the decode's own, the layout refuses it by its own name).
        for sw in 0u32..32 {
            let on_chip = sw == 0 || detile::volume_mode(sw);
            assert_eq!(detile::on_chip_3d(sw), on_chip, "mode {sw}");
            assert_eq!(decode(&at(sw, 10)).is_ok(), on_chip, "volume mode {sw}");
            if !on_chip {
                assert_eq!(refusal(&at(sw, 10)), (SWIZZLE_MODE_NOT_ON_CHIP, "sw_mode"), "volume mode {sw}");
            }
        }
        for sw in [5u32, 9, 17, 21, 24, 25, 26, 27] {
            assert!(detile::volume_mode(sw), "mode {sw}");
        }
        for sw in [1u32, 2, 6, 10, 18, 22] {
            assert!(!detile::volume_mode(sw) && detile::on_chip_2d(sw), "mode {sw}");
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
