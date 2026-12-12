//! The row pitch of a linear (T# SW_MODE 0) 2D texture.
//!
//! The rule, from primary sources:
//!
//! 1. T# fields. RDNA2 ISA Table 45 (Image Resource Definition, 256-bit resource): bit 141 `Pitch[13]` is "(pitch-1)[13] of mip0
//!    for 1D, 2D and 2D-MSAA", and bits 140:128 `depth` are "Depth-1 of Mip0 for a 3D map; last array slice for a 2D-array or
//!    1D-array or cube-map". PAL `gfx10_sq_ko_reg.h` (`SqImgRsrcTWord4`: `depth` 13 bits, then `pitch_13` 1 bit at bit 13) and Mesa
//!    `gfx10-rsrc.json` (`SQ_IMG_RSRC_WORD4_gfx103`: DEPTH bits 0..12, PITCH_MSB bit 13, comment "1D, 2D, 2D_MSAA: the pitch if
//!    pitch > width, the low bits are in DEPTH") agree. So a 2D T#'s custom pitch is `((PITCH_MSB << 13) | DEPTH) + 1` elements.
//! 2. Who writes it, and when. Mesa `ac_descriptors.c` (`ac_set_mutable_tex_desc_fields`, the `uses_custom_pitch` block, AMD-authored
//!    open code): "GFX10.3+ can set a custom pitch for 1D and 2D non-array, but it must be a multiple of 256B"; it asserts
//!    `surf_pitch * bpe % 256 == 0` and the surface is linear, and writes `DEPTH = pitch - 1` and `PITCH_MSB = (pitch - 1) >> 13`.
//!    A 2D T# with DEPTH 0 and PITCH_MSB 0 has no custom pitch: a pitch of one element is not a multiple of 256 bytes, so the code
//!    0 cannot be a custom pitch.
//! 3. The natural pitch (no custom pitch). AMD's address library `Gfx10Lib::HwlComputeSurfaceInfoLinear` (Mesa
//!    `src/amd/addrlib/src/gfx10/gfx10addrlib.cpp`): for `ADDR_SW_LINEAR` (mode 0, addrtypes.h `ADDR_SW_LINEAR = 0`; the other
//!    linear mode `ADDR_SW_LINEAR_GENERAL = 32` is no T# mode) `pitchAlign = 256 / elementBytes`, `pitch = PowTwoAlign(width,
//!    pitchAlign)`, `actualHeight = height` (rows are not padded), `sliceSize = pitch * actualHeight * elementBytes`. For one level
//!    `Lib::ApplyCustomizedPitchHeight` (`addrlib2.cpp`) takes a customized pitch only if `pitchInElement % pitchAlignInElement == 0`
//!    and `pitchInElement >= pitch`, else `ADDR_INVALIDPARAMS`.
//! 4. Vulkan (`VkBufferImageCopy`): "bufferRowLength and bufferImageHeight specify in texels a subregion of a larger two- or
//!    three-dimensional image in buffer memory": a plain 2D optimal image is filled from rows of `pitch` elements. The CPU detile
//!    and the device copy (`upload::linear_copies`) already do this from `SurfaceDesc::linear_pitch`; this file only decides that
//!    number. No address maths reaches a shader.
//!
//! 5. Block-compressed formats (BC1 to BC7, `detile::format_elem` block flag). addrlib's `Lib::ComputeSurfaceInfo` takes a block
//!    format as elements before it reaches `HwlComputeSurfaceInfoLinear` (`ElemLib::AdjustSurfaceInfo`: width `ceil(width / 4)`,
//!    bits per element = bits per block), so with no custom pitch the pitch is `PowTwoAlign(ceil(width / 4), 256 / blockBytes)`
//!    BLOCKS (BC1 and BC4: 32 blocks of 8 bytes; the 16-byte formats: 16 blocks). A custom pitch field is in TEXELS: Mesa
//!    `ac_descriptors.c` (lines 775 to 792, `ac_set_mutable_tex_desc_fields`) says "Subsampled images have the pitch in the units of
//!    blocks" and doubles the block pitch it writes for those, so the field is a texel count (decision 5 of the best-evidence note
//!    for the lane's rows, which read those lines). The block pitch is `texels / 4`. A texel pitch that is not a multiple of 4, or
//!    whose blocks times the block bytes are not a multiple of 256 (addrlib's `pitchAlign` in elements, applied to blocks), is refused
//!    [`name::BC_UNALIGNED`]; a pitch below the width is named by the layout as for any format. `NativeLayout::new_linear` takes the
//!    block pitch (every `MipLayout` of a block format counts blocks; `texel_w` and `texel_h` the texels). Vulkan
//!    (`VkBufferImageCopy`, compressed formats): "bufferRowLength must be a multiple of the compressed texel block width" and the
//!    row length is in texels, so a device copy of a block surface passes `blocks * 4` (`upload::linear_copies`).
//!
//! Covered: a 2D T# (type 9), mode 0, a format of 1 to 16 bytes (`detile::format_elem`), plain or block-compressed. The pitch is then
//! `Some(pitch)` (elements; blocks for a block format); `NativeLayout::new_linear` refuses by its own names a pitch below the width (`detile_linear_pitch_short`) and more
//! than one level (`detile_linear_levels`). A custom pitch that is not a multiple of 256 bytes is refused by name here
//! ([`name::UNALIGNED`]). Every other T# (a tiled mode, an array, a cube, a volume) gets no pitch and decodes as before; a linear
//! array or cube therefore still refuses `detile_linear_pitch_missing`, a linear volume `texture_3d_mode_unmodeled`. Mesa also doubles the field for subsampled formats; those ids (147 to 154) have
//! no Vulkan format here and refuse as `texture_format_unmapped` before this point.
//!
//! Cost: a few bit tests, one `format_elem` lookup and for a block format one shift and one division by 4 per T# decode, which
//! `view_memo` memoises per T#. Nothing per draw or per dispatch. The census row `texture_linear_bc_pitch_texels` (`images::name::TEXTURE_LINEAR_BC_PITCH_TEXELS`) costs one flag test per
//! T# use in a game (it counts only when the census tool asked).

use super::*;

/// T# word 4 bit 13: PITCH_MSB of a 1D, 2D or 2D-MSAA T# (an unread gap for every other).
pub(super) const PITCH_MSB: u32 = 1 << 13;
/// T# word 4 bits 12:0: DEPTH, which holds the low 13 bits of (pitch - 1) in a 2D T# with a custom pitch.
const DEPTH_MASK: u32 = 0x1fff;
/// ADDR_SW_LINEAR's pitch alignment in bytes (`HwlComputeSurfaceInfoLinear`: `256 / elementBytes` elements) and the custom
/// pitch's (Mesa: "a multiple of 256B").
const ALIGN_BYTES: u32 = 256;
/// The texels of a block-compressed format's block edge (BC1 to BC7: 4x4).
const BLOCK_TEXELS: u32 = 4;

pub mod name {
    /// A linear 2D T# whose custom pitch (DEPTH and PITCH_MSB) is not a multiple of 256 bytes: AMD's address library takes no such pitch
    /// (`ApplyCustomizedPitchHeight`) and Mesa never writes one.
    pub const UNALIGNED: &str = "texture_linear_pitch_unaligned";
    /// A linear block-compressed 2D T# whose custom pitch (a texel count) is not a multiple of 4, or whose blocks are not a multiple of
    /// 256 bytes of block rows: no source defines such a surface (module text, rule 5).
    pub const BC_UNALIGNED: &str = "texture_linear_bc_pitch_unaligned";
}

/// Whether w4 bit 13 of these T# words is PITCH_MSB: a linear (w3 bits 24:20 = 0) 2D (w3 bits 31:28 = 9) T#.
pub(super) fn reads_pitch_msb(words: &[u32; 8]) -> bool {
    reads_pitch_msb_word(words[3])
}

pub(super) fn reads_pitch_msb_word(word3: u32) -> bool {
    // A linear 1D T# (TYPE 8) is read like a 2D one of height 1 (ISA Table 45: "(pitch-1)[13] of mip0 for 1D, 2D and 2D-MSAA"; Mesa: "GFX10.3+ can set a
    // custom pitch for 1D and 2D non-array"; covdesc2t R6).
    (word3 >> 20) & 0x1f == 0 && matches!(word3 >> 28, 8 | 9)
}

/// The natural row pitch in elements of a linear surface of `width` elements of `1 << elem_log2` bytes: addrlib
/// `Gfx10Lib::HwlComputeSurfaceInfoLinear` for `ADDR_SW_LINEAR` (rule 3): `PowTwoAlign(width, 256 / elementBytes)`. One place for the
/// colour target (`target_spec::target_desc`: the CB has no pitch register on gfx10, Mesa `ac_init_cb_surface` puts a custom pitch "in
/// MIP0_WIDTH" as a multiple of 256 B, which this alignment leaves) and the linear T# arrays (ALIAS-10).
pub(in crate::gpu::native_frame::images) fn natural_pitch(elem_log2: u32, width: u32) -> u32 {
    width.max(1).next_multiple_of(ALIGN_BYTES >> elem_log2.min(8))
}

/// The row pitch in elements of a linear 2D T# (see the module text), or None where this rule gives none (not a linear 2D T#, or a
/// format it does not cover; the layout then refuses as before). A linear 1D, 1D ARRAY, 2D ARRAY or CUBE T# (types 8, 11, 12, 13) takes
/// the natural pitch (rule 3): Mesa's custom pitch is "for 1D and 2D non-array", and an array's DEPTH field is its last slice (RDNA2 ISA
/// Table 45), never a pitch; a 1D T# whose pitch bits are set is refused before this point (they are unread gaps, `unread_field`), so
/// its code is 0 here. A plain format only: a block format of these types keeps no pitch.
pub(super) fn linear_pitch(t: &Tsharp) -> Result<Option<u32>, &'static str> {
    if t.sw_mode != 0 {
        return Ok(None);
    }
    // A linear 1D ARRAY, 2D ARRAY or CUBE T# takes the natural pitch; a linear 1D (8) or 2D (9) T# reads its custom pitch fields (the 1D type since covdesc2t: Mesa
    // "GFX10.3+ can set a custom pitch for 1D and 2D non-array"; a 1D T# with them clear has the natural pitch, as it had).
    if matches!(t.ty, 11 | 12 | 13) {
        return Ok(match detile::format_elem(t.format) {
            Ok((elem_log2, false)) => Some(natural_pitch(elem_log2, t.width)),
            _ => None,
        });
    }
    if !matches!(t.ty, 8 | 9) {
        return Ok(None);
    }
    linear_pitch_fields(t.format, t.width, t.raw[4])
}

pub(super) fn linear_pitch_fields(format: u16, width: u32, word4: u32) -> Result<Option<u32>, &'static str> {
    let Ok((elem_log2, block)) = detile::format_elem(format) else {
        return Ok(None);
    };
    let code = word4 & (DEPTH_MASK | PITCH_MSB);
    if block {
        let blocks_wide = width.div_ceil(BLOCK_TEXELS);
        if code == 0 {
            return Ok(Some(blocks_wide.next_multiple_of(ALIGN_BYTES >> elem_log2)));
        }
        let texels = code + 1;
        // Below the width: the layout names it (`detile_linear_pitch_short`; texels / 4 is then below the width in blocks).
        if texels < width {
            return Ok(Some(texels / BLOCK_TEXELS));
        }
        let blocks = texels / BLOCK_TEXELS;
        if texels % BLOCK_TEXELS != 0 || (u64::from(blocks) << elem_log2) % u64::from(ALIGN_BYTES) != 0 {
            return Err(name::BC_UNALIGNED);
        }
        return Ok(Some(blocks));
    }
    if code == 0 {
        return Ok(Some(width.next_multiple_of(ALIGN_BYTES >> elem_log2)));
    }
    let pitch = code + 1;
    // Below the width: the layout names it (`detile_linear_pitch_short`).
    if pitch >= width && (u64::from(pitch) << elem_log2) % u64::from(ALIGN_BYTES) != 0 {
        return Err(name::UNALIGNED);
    }
    Ok(Some(pitch))
}

/// The first pitch guard's exact partition. Ordinary layout checks a pitch
/// below width separately. The field's zero code picks natural pitch.
pub(super) fn what_if_pitch(format: u16, width: Option<u32>, word4: Option<u32>) -> super::super::issue::allwhy::what_if::Outcome {
    use super::super::issue::allwhy::what_if::Outcome as O;
    const MAX_WIDTH: u32 = 1 << 14;
    let Some(divisor) = pitch_divisor(format) else {
        return O::NotApplicable("texture_format_has_no_linear_pitch");
    };
    match (width, word4) {
        (Some(width), Some(word4)) => O::Exact(linear_pitch_fields(format, width, word4).is_ok()),
        (Some(width), None) => O::PrefixOrMultiple { max: MAX_WIDTH, prefix: (width - 1).max(1), divisor },
        (None, Some(word4)) => {
            let pitch = (word4 & (DEPTH_MASK | PITCH_MSB)) + 1;
            let lo = if pitch == 1 || pitch % divisor == 0 { 0 } else { u64::from(pitch) };
            O::UnsignedWindow { lo, hi: u64::from(MAX_WIDTH - 1), max: u64::from(MAX_WIDTH - 1) }
        }
        (None, None) => O::DescriptorDomain(super::super::issue::allwhy::what_if::DescriptorDomain::LinearPitch {
            divisor: Some(divisor), widths: (1, MAX_WIDTH, 1), pitch: None,
        }),
    }
}

fn pitch_divisor(format: u16) -> Option<u32> {
    let (elem_log2, block) = detile::format_elem(format).ok()?;
    Some((ALIGN_BYTES >> elem_log2) * if block { BLOCK_TEXELS } else { 1 })
}

/// WIDTH spans words 1 and 2 (Table 45). A known word constrains the
/// projection even when FORMAT or the other word is absent.
pub(super) fn what_if_partial_pitch(format: Option<u16>, widths: (u32, u32, u32), word4: Option<u32>)
    -> super::super::issue::allwhy::what_if::Outcome
{
    use super::super::issue::allwhy::what_if::{DescriptorDomain, Outcome};
    let divisor = if let Some(format) = format {
        if widths.0 == widths.1 {
            return what_if_pitch(format, Some(widths.0), word4);
        }
        if widths == (1, 16384, 1) {
            return what_if_pitch(format, None, word4);
        }
        let Some(divisor) = pitch_divisor(format) else {
            return Outcome::NotApplicable("texture_format_has_no_linear_pitch");
        };
        Some(divisor)
    } else {
        None
    };
    Outcome::DescriptorDomain(DescriptorDomain::LinearPitch {
        divisor, widths, pitch: word4.map(|word| (word & (DEPTH_MASK | PITCH_MSB)) + 1),
    })
}

/// Whether this T# is a linear block-compressed 2D one that names a custom pitch (the census row `texture_linear_bc_pitch_texels`).
pub(super) fn custom_bc_pitch(t: &Tsharp) -> bool {
    t.sw_mode == 0 && t.ty == 9 && t.raw[4] & (DEPTH_MASK | PITCH_MSB) != 0 && detile::format_elem(t.format).is_ok_and(|(_, block)| block)
}

#[cfg(test)]
#[path = "tests/linearpitch.rs"]
mod tests;
