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
//! Covered: a 2D T# (type 9), mode 0, an uncompressed format of 1 to 16 bytes (`detile::format_elem`). The pitch is then
//! `Some(pitch)`; `NativeLayout::new_linear` refuses by its own names a pitch below the width (`detile_linear_pitch_short`) and more
//! than one level (`detile_linear_levels`). A custom pitch that is not a multiple of 256 bytes is refused by name here
//! ([`name::UNALIGNED`]). Every other T# (a tiled mode, an array, a cube, a volume) gets no pitch and decodes as before; a linear
//! array or cube therefore still refuses `detile_linear_pitch_missing`, a linear volume `texture_3d_mode_unmodeled`. A block
//! compressed linear surface is not covered (the unit of its T# pitch, texels or blocks, is in no source read here): it gets no pitch
//! and keeps refusing `detile_linear_pitch_missing`. Mesa also doubles the field for subsampled formats; those ids (147 to 154) have
//! no Vulkan format here and refuse as `texture_format_unmapped` before this point.
//!
//! Cost: a few bit tests and one `format_elem` lookup per T# decode, which `view_memo` memoises per T#. Nothing per draw or per
//! dispatch.

use super::*;

/// T# word 4 bit 13: PITCH_MSB of a 1D, 2D or 2D-MSAA T# (an unread gap for every other).
pub(super) const PITCH_MSB: u32 = 1 << 13;
/// T# word 4 bits 12:0: DEPTH, which holds the low 13 bits of (pitch - 1) in a 2D T# with a custom pitch.
const DEPTH_MASK: u32 = 0x1fff;
/// ADDR_SW_LINEAR's pitch alignment in bytes (`HwlComputeSurfaceInfoLinear`: `256 / elementBytes` elements) and the custom
/// pitch's (Mesa: "a multiple of 256B").
const ALIGN_BYTES: u32 = 256;

pub mod name {
    /// A linear 2D T# whose custom pitch (DEPTH and PITCH_MSB) is not a multiple of 256 bytes: AMD's address library takes no such pitch
    /// (`ApplyCustomizedPitchHeight`) and Mesa never writes one.
    pub const UNALIGNED: &str = "texture_linear_pitch_unaligned";
}

/// Whether w4 bit 13 of these T# words is PITCH_MSB: a linear (w3 bits 24:20 = 0) 2D (w3 bits 31:28 = 9) T#.
pub(super) fn reads_pitch_msb(words: &[u32; 8]) -> bool {
    (words[3] >> 20) & 0x1f == 0 && words[3] >> 28 == 9
}

/// The row pitch in elements of a linear 2D T# (see the module text), or None where this rule gives none (not a linear 2D T#, or a
/// format it does not cover; the layout then refuses as before).
pub(super) fn linear_pitch(t: &Tsharp) -> Result<Option<u32>, &'static str> {
    if t.sw_mode != 0 || t.ty != 9 {
        return Ok(None);
    }
    let Ok((elem_log2, false)) = detile::format_elem(t.format) else {
        return Ok(None);
    };
    let code = t.raw[4] & (DEPTH_MASK | PITCH_MSB);
    if code == 0 {
        return Ok(Some(t.width.next_multiple_of(ALIGN_BYTES >> elem_log2)));
    }
    let pitch = code + 1;
    // Below the width: the layout names it (`detile_linear_pitch_short`).
    if pitch >= t.width && (u64::from(pitch) << elem_log2) % u64::from(ALIGN_BYTES) != 0 {
        return Err(name::UNALIGNED);
    }
    Ok(Some(pitch))
}

#[cfg(test)]
#[path = "tests/linearpitch.rs"]
mod tests;
