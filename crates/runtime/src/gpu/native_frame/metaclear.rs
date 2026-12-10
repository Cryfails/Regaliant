//! Whole-image clears the command stream asks for through a surface's metadata.
//!
//! A dispatch the dataflow proved (`fillproof.rs`) fills a range of memory with one word of its own user data. When
//! that memory is the DCC (colour) or HTILE (depth) metadata of a target, the word is what the game asked the card to
//! treat the whole image as: a clear to a known value. Native does not use DCC or HTILE. It reads the value the word
//! means and issues the Vulkan clear of its own image; nothing here decodes a block or keeps AMD metadata.
//!
//! Sources, all AMD-authored open code:
//! - DCC clear codes: Mesa 23.0.0 `si_pipe.h` (`DCC_CODE(x)` is `x` in all four bytes; `GFX8_DCC_CLEAR_0000` 0x00,
//!   `_0001` 0x40, `_1110` 0x80, `_1111` 0xC0, `_REG` 0x20, `GFX9_DCC_CLEAR_SINGLE` 0x10, `DCC_UNCOMPRESSED` 0xFF) and
//!   PAL `gfx9MaskRam.h` (`Gfx9DccClearColor`: 0x20 comp-to-reg, 0x10 gfx10 comp-to-single, 0xFF invalid), PAL
//!   `gfx9MaskRam.cpp` (the codes picked for colours 0000, 0001, 1110, 1111).
//! - What "1" means for a format: Mesa 23.0.0 `si_clear.c` `vi_get_fast_clear_parameters` (a normalized or float
//!   channel is 1.0, an unsigned integer channel its maximum, a signed integer channel the maximum of size minus one
//!   bits). On a chip from Raven2 on the codes need not match the clear registers (`si_clear.c:276` comment); the code
//!   alone carries its value.
//! - 0x10 (comp-to-single) writes the colour into the first pixel of each block in the image data: it needs a read per
//!   block and stays refused.
//! - HTILE fast-clear word: PAL `Gfx9Htile::GetClearValue` (`gfx9MaskRam.cpp`), Mesa `si_clear.c` (the same
//!   words; ZMask = SMem = 0, stencil results 0xF in the layout with stencil).
//! - Metadata size: addrlib `Gfx10Lib::HwlComputeDccInfo`, `HwlComputeHtileInfo`, `GetMetaBlkSize` (2D, one mip, one
//!   sample, pipe aligned, the console's pipe input `detile::GAME_PIPES`). The game's own sizes are the oracles
//!   (`tests`): HTILE 1024x512 = 0x8000, HTILE 3840x2160 = 0xa0000, DCC 3840x2160 RGBA16F = 0x48000.

use ash::vk;

/// The refusal names of this module (the frame's holes and lines).
pub mod name {
    /// The metadata's byte size is not proven for this target (a swizzle mode, a pipe alignment or a resource type the
    /// size rule is not shown for).
    pub const EXTENT_UNPROVEN: &str = "target_meta_extent_unproven";
    /// A fill covers the metadata base but not all of the metadata.
    pub const FILL_PARTIAL: &str = "target_meta_fill_partial";
    /// DCC code 0x10: the colour sits in the image data of each block.
    pub const DCC_COMP_TO_SINGLE: &str = "target_dcc_comp_to_single";
    /// A DCC fill whose bytes differ, or a byte that is no clear code.
    pub const DCC_CODE_UNKNOWN: &str = "target_dcc_code_unknown";
    /// A "1" code whose alpha is not proven to be channel 3 of a standard swap.
    pub const DCC_ALPHA_UNPROVEN: &str = "target_dcc_alpha_unproven";
    /// A texture's DCC code 0x40 or 0x80 (colour and alpha differ) on a T# format with no alpha channel the code can name: the
    /// codes are made for a surface with an alpha channel on the most significant side (Mesa `gfx8_get_dcc_clear_parameters`:
    /// three channels have no alpha, one channel is colour and alpha at once, so no clear makes a mixed code there).
    pub const TEXTURE_DCC_ALPHA_UNPROVEN: &str = "texture_dcc_alpha_unproven";
    /// A texture's DCC clear code on a T# format outside the colour formats a target can write (a block-compressed format, or
    /// a shared-exponent one): no surface of that format was cleared through DCC, so the code has no value there.
    pub const TEXTURE_DCC_FORMAT_UNPROVEN: &str = "texture_dcc_clear_format_unproven";
    /// A texture's DCC code 0x20: the colour is in the writing target's `CB_COLORn_CLEAR_WORD`, which a T# cannot read. AMD's
    /// drivers run a fast-clear eliminate first (Mesa `si_clear.c`: `eliminate_needed` with `GFX8_DCC_CLEAR_REG`), so a texture
    /// that meets this code is invalid input.
    pub const TEXTURE_DCC_REGISTER_CLEAR_UNREAD: &str = "texture_dcc_register_clear_unread";
    /// A clear value that does not survive the Vulkan conversion bit for bit (a NaN, or a value the format cannot hold).
    pub const CLEAR_INEXACT: &str = "target_clear_inexact";
    /// A register clear (0x20) of a format or swap whose word packing is not proven.
    pub const CLEAR_WORD_UNPROVEN: &str = "target_clear_word_unproven";
    /// Two targets of one draw sit on one metadata block: which image the clear was for is not known.
    pub const DCC_SHARED_UNRESOLVED: &str = "target_dcc_shared_unresolved";
    /// DCC code 0xFF: the image is uncompressed, which is no clear.
    pub const DCC_UNCOMPRESSED: &str = "target_dcc";
    /// An HTILE word that is not the fast-clear word of the depth clear register.
    pub const HTILE_WORD: &str = "target_htile";
}

// ---------------------------------------------------------------------------------------------
// Metadata sizes (addrlib gfx10)
// ---------------------------------------------------------------------------------------------

/// `m_pipesLog2` of the console's address library (`detile::GAME_PIPES`: `NonRbPlus { pipes_log2: 4 }`).
const PIPES_LOG2: u32 = 4;
/// `m_pipeInterleaveLog2`: 256 bytes (addrlib asserts it for its equation tables; the oracles in `tests` fail without it).
const PIPE_INTERLEAVE_LOG2: u32 = 8;
/// `ADDR_SW_64KB_Z_X` and `ADDR_SW_64KB_R_X` (addrtypes.h).
const SW_64KB_Z_X: u32 = 24;
const SW_64KB_R_X: u32 = 27;
/// `ADDR_RSRC_TEX_2D`.
const RSRC_2D: u32 = 1;

/// `GetMetaBlkSize` for a 2D thin surface that is not a standard or display swizzle (no RB+, one sample): the block's size
/// log2 and its width and height in elements. `color`: the data is colour (else depth). `pipe_aligned`: a metadata block
/// that is not pipe aligned is `Min(data block size log2, 12)` bytes (the 64 KiB swizzle modes: 4 KiB), addrlib's
/// `pipeAlign == FALSE` branch; the pipe aligned size is never below `pipe interleave + pipes` = 12 here, so the two meet
/// for every element size.
fn meta_block(color: bool, elem_log2: u32, pipe_aligned: bool) -> (u32, u32, u32) {
    // GetMetaElementSizeLog2 / GetMetaCacheSizeLog2: colour 0 and 6, depth 2 and 8.
    let (meta_elem, cache) = if color { (0i32, 6i32) } else { (2, 8) };
    // GetCompressedBlockSizeLog2 / GetBlk256SizeLog2 for the overlap: colour uses the 256 byte micro block, depth 3+3.
    let blk256 = {
        let bits = 8 - elem_log2 as i32;
        (bits >> 1) + (bits & 1) + (bits >> 1)
    };
    let comp = if color { blk256 } else { 6 };
    let overlap = (PIPES_LOG2 as i32 - comp.max(blk256)).max(0);
    // numPipesLog2 >= 4 here (GAME_PIPES is 4).
    let mut size_log2 = cache + overlap + PIPES_LOG2 as i32;
    size_log2 = size_log2.max(PIPE_INTERLEAVE_LOG2 as i32 + PIPES_LOG2 as i32);
    if !color {
        // "For htile surfaces, pad meta block size to 2K * num_pipes".
        size_log2 = size_log2.max(11 + PIPES_LOG2 as i32);
    }
    if !pipe_aligned {
        // addrlib: `metablkSizeLog2 = Min(dataBlkSizeLog2, 12)`; GetBlockSizeLog2 of the 64 KiB modes is 16.
        size_log2 = 12;
    }
    let comp_blk_size_log2 = if color { 8 } else { 6 };
    let bits = size_log2 + comp_blk_size_log2 - elem_log2 as i32 - meta_elem;
    (size_log2 as u32, 1 << ((bits >> 1) + (bits & 1)), 1 << (bits >> 1))
}

fn align_pow2(v: u32, a: u32) -> u64 {
    ((v as u64) + a as u64 - 1) & !(a as u64 - 1)
}

/// The bytes of a colour target's DCC (`HwlComputeDccInfo`, one mip level): `bytes` per texel, `layers` array slices.
/// Only the 64KB_R_X swizzle and 2D resources are shown (the sizes the game's own oracle covers).
pub fn dcc_size(width: u32, height: u32, layers: u32, bytes: u32, sw_mode: u32, pipe_aligned: bool, resource_type: u32, meta_linear: bool) -> Result<u64, &'static str> {
    dcc_size_chain(width, height, layers, bytes, sw_mode, pipe_aligned, resource_type, meta_linear, 1, 1)
}

/// [`dcc_size`] for a chain of `levels` mip levels (`HwlComputeDccInfo` with `numMipLevels` above 1): the mips that are
/// not in the mip tail (`first_mip_in_tail` is the first level in the tail, `levels` when there is none) each take their
/// own blocks, the smallest first at the lowest offset, and the tail takes one block in front of them; every array slice
/// repeats that. The chain is the T#'s own (`BASE_LEVEL` 0 to `LAST_LEVEL`), the one the texel layout (`detile.rs`)
/// uses.
#[allow(clippy::too_many_arguments)]
pub fn dcc_size_chain(width: u32, height: u32, layers: u32, bytes: u32, sw_mode: u32, pipe_aligned: bool, resource_type: u32, meta_linear: bool, levels: u32, first_mip_in_tail: u32) -> Result<u64, &'static str> {
    if sw_mode != SW_64KB_R_X || resource_type != RSRC_2D || meta_linear || !bytes.is_power_of_two() || bytes > 16 || width == 0 || height == 0 || levels == 0 || levels > 16 || first_mip_in_tail > levels {
        return Err(name::EXTENT_UNPROVEN);
    }
    let (size_log2, w, h) = meta_block(true, bytes.trailing_zeros(), pipe_aligned);
    let block = 1u64 << size_log2;
    let blocks = |mw: u32, mh: u32| (align_pow2(mw, w) / w as u64) * (align_pow2(mh, h) / h as u64);
    let slice = if levels == 1 {
        blocks(width, height) * block
    } else {
        // `offset` starts at one block for the tail; mips are laid from the first one before the tail down to level 0.
        let mut offset = if first_mip_in_tail == levels { 0 } else { block };
        for i in (0..first_mip_in_tail).rev() {
            offset += blocks((width >> i).max(1), (height >> i).max(1)) * block;
        }
        offset
    };
    Ok(slice * layers.max(1) as u64)
}

/// The bytes of a depth target's HTILE (`HwlComputeHtileInfo`, one mip level). Only the 64KB_Z_X swizzle, pipe aligned.
pub fn htile_size(width: u32, height: u32, layers: u32, sw_mode: u32, pipe_aligned: bool) -> Result<u64, &'static str> {
    if sw_mode != SW_64KB_Z_X || !pipe_aligned || width == 0 || height == 0 {
        return Err(name::EXTENT_UNPROVEN);
    }
    let (size_log2, w, h) = meta_block(false, 0, true);
    let blocks = (align_pow2(width, w) / w as u64) * (align_pow2(height, h) / h as u64);
    Ok(blocks * (1u64 << size_log2) * layers.max(1) as u64)
}

// ---------------------------------------------------------------------------------------------
// DCC clear codes
// ---------------------------------------------------------------------------------------------

/// A DCC clear code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DccCode {
    /// 0x00: every bit 0.
    C0000,
    /// 0x40: colour channels 0, alpha 1.
    C0001,
    /// 0x80: colour channels 1, alpha 0.
    C1110,
    /// 0xC0: every channel 1.
    C1111,
    /// 0x20: the colour is in CB_COLORn_CLEAR_WORD0/1.
    Register,
}

/// The code a fill word of the DCC memory means: its four bytes are one byte (`DCC_CODE`), and that byte is a clear code.
pub fn dcc_code(word: u32) -> Result<DccCode, &'static str> {
    let b = (word & 0xFF) as u8;
    if word != u32::from_ne_bytes([b; 4]) {
        return Err(name::DCC_CODE_UNKNOWN);
    }
    match b {
        0x00 => Ok(DccCode::C0000),
        0x40 => Ok(DccCode::C0001),
        0x80 => Ok(DccCode::C1110),
        0xC0 => Ok(DccCode::C1111),
        0x20 => Ok(DccCode::Register),
        0x10 => Err(name::DCC_COMP_TO_SINGLE),
        0xFF => Err(name::DCC_UNCOMPRESSED),
        _ => Err(name::DCC_CODE_UNKNOWN),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Num {
    Unorm,
    Snorm,
    Uint,
    Sint,
    Float,
    Srgb,
}

/// A format of four components of one width, in the order the Vulkan format names them (R, G, B, A): the number
/// kind and the component width in bits.
fn rgba(format: vk::Format) -> Option<(Num, u32)> {
    use vk::Format as F;
    Some(match format {
        F::R8G8B8A8_UNORM => (Num::Unorm, 8),
        F::R8G8B8A8_SNORM => (Num::Snorm, 8),
        F::R8G8B8A8_UINT => (Num::Uint, 8),
        F::R8G8B8A8_SINT => (Num::Sint, 8),
        F::R8G8B8A8_SRGB => (Num::Srgb, 8),
        F::R16G16B16A16_UNORM => (Num::Unorm, 16),
        F::R16G16B16A16_SNORM => (Num::Snorm, 16),
        F::R16G16B16A16_UINT => (Num::Uint, 16),
        F::R16G16B16A16_SINT => (Num::Sint, 16),
        F::R16G16B16A16_SFLOAT => (Num::Float, 16),
        F::R32G32B32A32_UINT => (Num::Uint, 32),
        F::R32G32B32A32_SINT => (Num::Sint, 32),
        F::R32G32B32A32_SFLOAT => (Num::Float, 32),
        _ => return None,
    })
}

fn is_int(format: vk::Format) -> bool {
    let n = format!("{format:?}");
    n.contains("UINT") || n.contains("SINT")
}

/// A clear value of `num` and `width` whose four channels are `v` (1 = the "1" of the format, 0 = zero).
fn one_or_zero(num: Num, width: u32, v: [bool; 4]) -> vk::ClearColorValue {
    match num {
        Num::Unorm | Num::Snorm | Num::Float | Num::Srgb => vk::ClearColorValue { float32: v.map(|b| if b { 1.0 } else { 0.0 }) },
        Num::Uint => {
            let max = if width >= 32 { u32::MAX } else { (1u32 << width) - 1 };
            vk::ClearColorValue { uint32: v.map(|b| if b { max } else { 0 }) }
        }
        Num::Sint => {
            let max = if width >= 32 { i32::MAX } else { (1i32 << (width - 1)) - 1 };
            vk::ClearColorValue { int32: v.map(|b| if b { max } else { 0 }) }
        }
    }
}

/// The 16 bit float `h` as an f32 (exact).
fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1F) as u32, (h & 0x3FF) as u32);
    let bits = match (e, m) {
        (0, 0) => s << 31,
        (0, m) => {
            // A subnormal: normalize.
            let shift = m.leading_zeros() - 21;
            let m2 = (m << shift) & 0x3FF;
            (s << 31) | ((113 - shift) << 23) | (m2 << 13)
        }
        (0x1F, m) => (s << 31) | (0xFF << 23) | (m << 13),
        (e, m) => (s << 31) | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// The value a register clear (0x20) holds: CB_COLORn_CLEAR_WORD0/1 are the packed colour bits in the format
/// (PAL `gfx9MaskRam.h`: "Packed fast-clear color bits"). Component `i` is bits `i*w..(i+1)*w` of the 64 bit word (the
/// standard swap: R in the lowest bits), unpacked to the value the format means, then packed again as Vulkan converts a
/// clear value; the bits must come back unchanged.
fn register_value(num: Num, width: u32, words: [u32; 2]) -> Result<vk::ClearColorValue, &'static str> {
    if width * 4 > 64 {
        return Err(name::CLEAR_WORD_UNPROVEN);
    }
    let all = words[0] as u64 | (words[1] as u64) << 32;
    let mask = (1u64 << width) - 1;
    let comp = |i: u32| ((all >> (i * width)) & mask) as u32;
    let signed = |c: u32| ((c << (32 - width)) as i32) >> (32 - width);
    match num {
        // Vulkan: an integer clear value is used as is (it is in the format's range here by construction).
        Num::Uint => Ok(vk::ClearColorValue { uint32: [comp(0), comp(1), comp(2), comp(3)] }),
        Num::Sint => Ok(vk::ClearColorValue { int32: [signed(comp(0)), signed(comp(1)), signed(comp(2)), signed(comp(3))] }),
        Num::Unorm => {
            let max = mask as f32;
            let f = [0, 1, 2, 3].map(|i| comp(i) as f32 / max);
            // Vulkan converts a float to unorm as round(f * max): it must give the code back.
            if (0..4).any(|i| (f[i as usize] * max).round() as u32 != comp(i)) {
                return Err(name::CLEAR_INEXACT);
            }
            Ok(vk::ClearColorValue { float32: f })
        }
        Num::Snorm => {
            let max = (mask >> 1) as f32;
            let f = [0, 1, 2, 3].map(|i| (signed(comp(i)) as f32 / max).max(-1.0));
            // The most negative code is -1.0 on conversion back, which is -max: not the same code.
            if (0..4).any(|i| (f[i as usize] * max).round() as i32 != signed(comp(i))) {
                return Err(name::CLEAR_INEXACT);
            }
            Ok(vk::ClearColorValue { float32: f })
        }
        Num::Float if width == 16 => {
            let f = [0, 1, 2, 3].map(|i| f16_to_f32(comp(i) as u16));
            // Every 16 bit float is an exact f32 and converts back to its own bits; a NaN has no one set of bits.
            if f.iter().any(|v| v.is_nan()) {
                return Err(name::CLEAR_INEXACT);
            }
            Ok(vk::ClearColorValue { float32: f })
        }
        Num::Float | Num::Srgb => Err(name::CLEAR_WORD_UNPROVEN),
    }
}

/// The clear a DCC code asks for, on a colour target of `format`. `comp_swap`: CB_COLORn_INFO.COMP_SWAP; `words`:
/// CB_COLORn_CLEAR_WORD0/1 (used by the register code only).
pub fn dcc_clear(code: DccCode, format: vk::Format, comp_swap: u32, words: Option<[u32; 2]>) -> Result<vk::ClearColorValue, &'static str> {
    match code {
        // Every bit 0 is zero in every colour format.
        DccCode::C0000 => Ok(if is_int(format) { vk::ClearColorValue { uint32: [0; 4] } } else { vk::ClearColorValue { float32: [0.0; 4] } }),
        DccCode::C0001 | DccCode::C1110 | DccCode::C1111 => {
            // Mixed codes need channel 3 to be alpha. All-one is independent of component order.
            let (num, width) = match rgba(format) {
                Some(f) if comp_swap == 0 || code == DccCode::C1111 => f,
                _ => return Err(name::DCC_ALPHA_UNPROVEN),
            };
            let v = match code {
                DccCode::C0001 => [false, false, false, true],
                DccCode::C1110 => [true, true, true, false],
                _ => [true; 4],
            };
            Ok(one_or_zero(num, width, v))
        }
        DccCode::Register => match (rgba(format), words) {
            (Some((num, width)), Some(words)) if comp_swap == 0 => register_value(num, width, words),
            _ => Err(name::CLEAR_WORD_UNPROVEN),
        },
    }
}

/// The channels of a colour format a T# names, in the order the Vulkan format names them (R, G, B, A): the number kind, the bits
/// of each channel and the channel count. Only the colour formats a target can write have DCC (a block-compressed format and the
/// shared-exponent one are not in the table).
fn view_channels(format: vk::Format) -> Option<(Num, [u32; 4], usize)> {
    use vk::Format as F;
    if let Some((num, w)) = rgba(format) {
        return Some((num, [w; 4], 4));
    }
    Some(match format {
        F::R8_UNORM => (Num::Unorm, [8, 0, 0, 0], 1),
        F::R8_SNORM => (Num::Snorm, [8, 0, 0, 0], 1),
        F::R8_UINT => (Num::Uint, [8, 0, 0, 0], 1),
        F::R8_SINT => (Num::Sint, [8, 0, 0, 0], 1),
        F::R8_SRGB => (Num::Srgb, [8, 0, 0, 0], 1),
        F::R16_UNORM => (Num::Unorm, [16, 0, 0, 0], 1),
        F::R16_SNORM => (Num::Snorm, [16, 0, 0, 0], 1),
        F::R16_UINT => (Num::Uint, [16, 0, 0, 0], 1),
        F::R16_SINT => (Num::Sint, [16, 0, 0, 0], 1),
        F::R16_SFLOAT => (Num::Float, [16, 0, 0, 0], 1),
        F::R32_UINT => (Num::Uint, [32, 0, 0, 0], 1),
        F::R32_SINT => (Num::Sint, [32, 0, 0, 0], 1),
        F::R32_SFLOAT => (Num::Float, [32, 0, 0, 0], 1),
        F::R8G8_UNORM => (Num::Unorm, [8, 8, 0, 0], 2),
        F::R8G8_SNORM => (Num::Snorm, [8, 8, 0, 0], 2),
        F::R8G8_UINT => (Num::Uint, [8, 8, 0, 0], 2),
        F::R8G8_SINT => (Num::Sint, [8, 8, 0, 0], 2),
        F::R8G8_SRGB => (Num::Srgb, [8, 8, 0, 0], 2),
        F::R16G16_UNORM => (Num::Unorm, [16, 16, 0, 0], 2),
        F::R16G16_SNORM => (Num::Snorm, [16, 16, 0, 0], 2),
        F::R16G16_UINT => (Num::Uint, [16, 16, 0, 0], 2),
        F::R16G16_SINT => (Num::Sint, [16, 16, 0, 0], 2),
        F::R16G16_SFLOAT => (Num::Float, [16, 16, 0, 0], 2),
        F::R32G32_UINT => (Num::Uint, [32, 32, 0, 0], 2),
        F::R32G32_SINT => (Num::Sint, [32, 32, 0, 0], 2),
        F::R32G32_SFLOAT => (Num::Float, [32, 32, 0, 0], 2),
        F::B10G11R11_UFLOAT_PACK32 => (Num::Float, [11, 11, 10, 0], 3),
        F::B5G6R5_UNORM_PACK16 => (Num::Unorm, [5, 6, 5, 0], 3),
        F::A2B10G10R10_UNORM_PACK32 => (Num::Unorm, [10, 10, 10, 2], 4),
        F::A2B10G10R10_UINT_PACK32 => (Num::Uint, [10, 10, 10, 2], 4),
        _ => return None,
    })
}

/// The clear a DCC code asks for on a texture whose T# names `format`, with no writing target to say its format or registers
/// (the texture is the first user of the image: a proven fill of its metadata made the clear). "1" is the format's own one,
/// read through the T#'s format and number kind: 1.0 for a normalized or float channel, the maximum for an unsigned integer
/// channel, the maximum of size minus one bits for a signed one (Mesa `si_clear.c`, `gfx8_get_dcc_clear_parameters`: the
/// codes are chosen only when each channel's clear is 0 or exactly that one). From Raven2 on the code alone carries the value
/// (`si_clear.c`, `gfx8_get_dcc_clear_parameters`: only chips predating Raven2 need the codes to match the clear registers), so no register is read.
///
/// Mixed codes name the alpha channel as Mesa's writer does: the last channel of a format with two or four channels
/// (`alpha_channel = nr_channels - 1` when alpha is on the most significant side, which every swap but the two reversed ones
/// has, and a T# carries none: it names the format whose channel order is the memory's). A format with one channel (colour and
/// alpha are the same channel) or three (no alpha) is made by no clear with a mixed code and stays refused. Code 0x20 stays
/// refused: a texture cannot read `CB_COLORn_CLEAR_WORD` (AMD drivers eliminate that clear first, `eliminate_needed`). Code
/// 0x00 is zero in every format (the same value `dcc_clear` gives a target).
/// Cost: none per frame; a few comparisons once when the image is made.
pub fn dcc_clear_view(code: DccCode, format: vk::Format) -> Result<vk::ClearColorValue, &'static str> {
    if code == DccCode::C0000 {
        return dcc_clear(code, format, 0, None);
    }
    if code == DccCode::Register {
        return Err(name::TEXTURE_DCC_REGISTER_CLEAR_UNREAD);
    }
    let (num, bits, n) = view_channels(format).ok_or(name::TEXTURE_DCC_FORMAT_UNPROVEN)?;
    let one: [bool; 4] = match code {
        DccCode::C1111 => [true; 4],
        _ => {
            if n != 2 && n != 4 {
                return Err(name::TEXTURE_DCC_ALPHA_UNPROVEN);
            }
            let alpha = n - 1;
            let mixed = code == DccCode::C0001;
            std::array::from_fn(|i| if i == alpha { mixed } else { !mixed })
        }
    };
    Ok(match num {
        Num::Unorm | Num::Snorm | Num::Float | Num::Srgb => vk::ClearColorValue { float32: std::array::from_fn(|i| if i < n && one[i] { 1.0 } else { 0.0 }) },
        Num::Uint => vk::ClearColorValue { uint32: std::array::from_fn(|i| if i < n && one[i] { if bits[i] >= 32 { u32::MAX } else { (1u32 << bits[i]) - 1 } } else { 0 }) },
        Num::Sint => vk::ClearColorValue { int32: std::array::from_fn(|i| if i < n && one[i] { if bits[i] >= 32 { i32::MAX } else { (1i32 << (bits[i] - 1)) - 1 } } else { 0 }) },
    })
}

// ---------------------------------------------------------------------------------------------
// HTILE clear word
// ---------------------------------------------------------------------------------------------

/// `Gfx9Htile::GetClearValue`: the HTILE word of a fast depth clear to `depth` (`stencil_layout`: each HTILE holds a
/// Z range, SMem, SR1/SR0 and ZMask; else a max Z, a min Z and ZMask). ZMask and SMem are 0 for a clear.
pub fn htile_word(depth: f32, stencil_layout: bool) -> u32 {
    let z_min = ((depth * 0x3FFF as f32) + 0.5) as u32;
    let z_max = z_min;
    if stencil_layout {
        let z_range = (z_max << 6) | 0;
        ((z_range & 0xFFFFF) << 12) | (0xF << 4)
    } else {
        ((z_max & 0x3FFF) << 18) | ((z_min & 0x3FFF) << 4)
    }
}

/// What an HTILE fill asks for: the depth, and the stencil value when the layout holds the stencil.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthClear {
    pub depth: f32,
    /// The stencil clear value, only in the layout with stencil results (the stencil plane is cleared with it).
    pub stencil: Option<u32>,
}

/// The clear an HTILE fill word asks for, given DB_DEPTH_CLEAR (`depth_bits`, an f32), DB_STENCIL_CLEAR,
/// DB_STENCIL_INFO.TILE_STENCIL_DISABLE (`tile_stencil_disabled`) and the image's format. Only the word that equals the
/// fast-clear word of the depth clear register is a clear; the "uncompressed" words and PAL's initial word are not.
pub fn htile_clear(word: u32, depth_bits: u32, stencil_clear: u32, tile_stencil_disabled: bool, format: vk::Format) -> Result<DepthClear, &'static str> {
    let depth = f32::from_bits(depth_bits);
    if !(0.0..=1.0).contains(&depth) {
        return Err(name::CLEAR_INEXACT);
    }
    let stencil_layout = !tile_stencil_disabled;
    if word != htile_word(depth, stencil_layout) {
        return Err(name::HTILE_WORD);
    }
    match format {
        vk::Format::D32_SFLOAT => {}
        vk::Format::D32_SFLOAT_S8_UINT => {}
        vk::Format::D16_UNORM => {
            // Vulkan stores round(d * 65535); the value must come back as the same f32.
            let code = (depth * 65535.0).round();
            if (code / 65535.0).to_bits() != depth.to_bits() {
                return Err(name::CLEAR_INEXACT);
            }
        }
        _ => return Err(name::HTILE_WORD),
    }
    // The layout with stencil results needs the stencil plane to clear (SMem 0, SR 0xF: the stencil is the clear value).
    if stencil_layout && format != vk::Format::D32_SFLOAT_S8_UINT {
        return Err(name::HTILE_WORD);
    }
    Ok(DepthClear { depth, stencil: stencil_layout.then_some(stencil_clear & 0xFF) })
}

// ---------------------------------------------------------------------------------------------
// Pending clears
// ---------------------------------------------------------------------------------------------

/// A metadata range a proven fill wrote, not yet bound by a target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetaFill {
    pub lo: u64,
    pub hi: u64,
    pub word: u32,
    /// Which fill of the frame's text it was (its order among the fills seen).
    pub index: u32,
}

/// What a target's metadata range finds among the pending fills.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Found {
    /// No fill touches the range.
    None,
    /// A fill holds the whole range.
    Whole(MetaFill),
    /// A fill touches the range without proving the whole range.
    Partial(MetaFill),
}

/// The fills no target has bound yet, keyed by their metadata range. A later fill replaces what it overlaps; a write
/// removes what it overlaps; a target that binds the metadata takes its range.
#[derive(Clone, Debug, Default)]
pub struct Pending {
    fills: Vec<MetaFill>,
    seen: u32,
}

impl Pending {
    /// Removes `lo..hi` from the pending fills.
    pub fn subtract(&mut self, lo: u64, hi: u64) {
        if self.fills.is_empty() {
            return;
        }
        let mut out = Vec::with_capacity(self.fills.len() + 1);
        for &f in &self.fills {
            if f.hi <= lo || f.lo >= hi {
                out.push(f);
                continue;
            }
            if f.lo < lo {
                out.push(MetaFill { hi: lo, ..f });
            }
            if f.hi > hi {
                out.push(MetaFill { lo: hi, ..f });
            }
        }
        self.fills = out;
    }

    /// A proven fill of `lo..hi` with `word` (the second fill replaces the first where they overlap).
    pub fn add(&mut self, lo: u64, hi: u64, word: u32) {
        self.subtract(lo, hi);
        // A metadata word must have the same byte phase throughout the range. The compute proof emits aligned stores.
        if lo < hi && (lo | hi) & 3 == 0 {
            let at = self.fills.partition_point(|f| f.lo < lo);
            self.fills.insert(at, MetaFill { lo, hi, word, index: self.seen });
        }
        self.seen += 1;
    }

    /// The fill that holds the metadata `lo..hi`. A game clears one metadata block with several fills (a memset in pieces):
    /// fills that follow each other with no gap and carry one word hold the range together, as one fill (the first piece's
    /// number). A gap, or a piece with another word, leaves the range partial: its clear value is not one value.
    pub fn find(&self, lo: u64, hi: u64) -> Found {
        if lo >= hi {
            return Found::None;
        }
        let at = self.fills.partition_point(|f| f.hi <= lo);
        let Some(&first) = self.fills.get(at).filter(|f| f.lo < hi) else { return Found::None };
        if first.lo > lo {
            return Found::Partial(first);
        }
        let mut end = first.hi;
        for next in &self.fills[at + 1..] {
            if end >= hi || next.lo != end || next.word != first.word {
                break;
            }
            end = next.hi;
        }
        if end >= hi { Found::Whole(MetaFill { hi: end, ..first }) } else { Found::Partial(first) }
    }

    /// A target took the metadata `lo..hi`: no later target takes it again.
    pub fn take(&mut self, lo: u64, hi: u64) {
        self.subtract(lo, hi);
    }

    pub fn is_empty(&self) -> bool {
        self.fills.is_empty()
    }

    pub fn len(&self) -> usize {
        self.fills.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_metadata_sizes_are_the_games_own() {
        // The oracles: the sizes the game's own fills have.
        assert_eq!(htile_size(1024, 512, 1, 24, true), Ok(0x8000));
        assert_eq!(htile_size(3840, 2160, 1, 24, true), Ok(0xa0000));
        // RGBA16F, 8 bytes a texel.
        assert_eq!(dcc_size(3840, 2160, 1, 8, 27, true, 1, false), Ok(0x48000));
        // Layers multiply; another swizzle mode, no pipe alignment, a 3D resource or linear metadata are unproven.
        assert_eq!(htile_size(1024, 512, 3, 24, true), Ok(0x18000));
        for r in [
            htile_size(1024, 512, 1, 25, true),
            htile_size(1024, 512, 1, 24, false),
            dcc_size(3840, 2160, 1, 8, 25, true, 1, false),
            dcc_size(3840, 2160, 1, 8, 27, true, 2, false),
            dcc_size(3840, 2160, 1, 8, 27, true, 1, true),
        ] {
            assert_eq!(r, Err(name::EXTENT_UNPROVEN));
        }
    }

    #[test]
    fn a_dcc_mip_chain_is_sized_by_its_blocks_and_tail() {
        // The game's own fill: a 1920x1080 RGBA16F texture of 4 levels (no mip in the tail) has 0x1d000 bytes of DCC:
        // 512x256 blocks of 4 KiB: 4x5 + 2x3 + 1x2 + 1x1 blocks.
        assert_eq!(dcc_size_chain(1920, 1080, 1, 8, 27, true, 1, false, 4, 4), Ok(0x1d000));
        // The pipe alignment does not change a 64 KiB mode's block here (addrlib: `Min(16, 12)` against 12).
        assert_eq!(dcc_size_chain(1920, 1080, 1, 8, 27, false, 1, false, 4, 4), Ok(0x1d000));
        assert_eq!(dcc_size(3840, 2160, 1, 8, 27, false, 1, false), Ok(0x48000));
        // A tail adds one block in front of the mips before it; slices repeat the chain.
        // 256x256 at 4 bytes: 512x512 blocks hold each mip in one block: four mips and the tail are five blocks.
        assert_eq!(dcc_size_chain(256, 256, 1, 4, 27, true, 1, false, 9, 4), Ok(0x5000));
        assert_eq!(dcc_size_chain(1920, 1080, 3, 8, 27, true, 1, false, 4, 4), Ok(3 * 0x1d000));
        // A chain whose tail starts past its length is unproven; so is a mode other than 64KB_R_X.
        assert_eq!(dcc_size_chain(1920, 1080, 1, 8, 27, true, 1, false, 4, 5), Err(name::EXTENT_UNPROVEN));
        assert_eq!(dcc_size_chain(1920, 1080, 1, 8, 25, true, 1, false, 4, 4), Err(name::EXTENT_UNPROVEN));
    }

    #[test]
    fn every_dcc_code_is_taken_or_named() {
        let w = |b: u8| u32::from_ne_bytes([b; 4]);
        assert_eq!(dcc_code(w(0x00)), Ok(DccCode::C0000));
        assert_eq!(dcc_code(w(0x40)), Ok(DccCode::C0001));
        assert_eq!(dcc_code(w(0x80)), Ok(DccCode::C1110));
        assert_eq!(dcc_code(w(0xC0)), Ok(DccCode::C1111));
        assert_eq!(dcc_code(w(0x20)), Ok(DccCode::Register));
        assert_eq!(dcc_code(w(0x10)), Err(name::DCC_COMP_TO_SINGLE));
        assert_eq!(dcc_code(w(0xFF)), Err(name::DCC_UNCOMPRESSED));
        assert_eq!(dcc_code(w(0x22)), Err(name::DCC_CODE_UNKNOWN));
        assert_eq!(dcc_code(0x0000_0040), Err(name::DCC_CODE_UNKNOWN));
        assert_eq!(dcc_code(0x4000_0000), Err(name::DCC_CODE_UNKNOWN));
    }

    #[test]
    fn the_codes_mean_their_values_in_the_formats_that_prove_them() {
        use vk::Format as F;
        // 0x00 is exact in every colour format.
        unsafe {
            assert_eq!(dcc_clear(DccCode::C0000, F::R16G16B16A16_SFLOAT, 0, None).unwrap().float32, [0.0; 4]);
            assert_eq!(dcc_clear(DccCode::C0000, F::R8_UINT, 0, None).unwrap().uint32, [0; 4]);
            // 0xC0 and 0x40 and 0x80: 1.0, the unsigned maximum, the signed maximum.
            assert_eq!(dcc_clear(DccCode::C1111, F::R8G8B8A8_UNORM, 0, None).unwrap().float32, [1.0; 4]);
            assert_eq!(dcc_clear(DccCode::C1111, F::R8G8B8A8_UNORM, 1, None).unwrap().float32, [1.0; 4]);
            assert_eq!(dcc_clear(DccCode::C0001, F::R16G16B16A16_SFLOAT, 0, None).unwrap().float32, [0.0, 0.0, 0.0, 1.0]);
            assert_eq!(dcc_clear(DccCode::C1110, F::R8G8B8A8_UINT, 0, None).unwrap().uint32, [255, 255, 255, 0]);
            assert_eq!(dcc_clear(DccCode::C1111, F::R16G16B16A16_SINT, 0, None).unwrap().int32, [32767; 4]);
            assert_eq!(dcc_clear(DccCode::C1111, F::R32G32B32A32_UINT, 0, None).unwrap().uint32, [u32::MAX; 4]);
        }
        // Alpha is not proven for another swap, a format of fewer channels or a packed one.
        assert_eq!(dcc_clear(DccCode::C1110, F::R8G8B8A8_UNORM, 1, None).err().unwrap(), name::DCC_ALPHA_UNPROVEN);
        assert_eq!(dcc_clear(DccCode::C0001, F::R8G8_UNORM, 0, None).err().unwrap(), name::DCC_ALPHA_UNPROVEN);
        assert_eq!(dcc_clear(DccCode::C1110, F::A2B10G10R10_UNORM_PACK32, 0, None).err().unwrap(), name::DCC_ALPHA_UNPROVEN);
    }

    /// A texture is the first user of the image: its T#'s format reads the code. Every code, every number kind, every width.
    #[test]
    fn a_textures_codes_are_read_in_the_t_sharps_own_format() {
        use vk::Format as F;
        let v = |c, f| dcc_clear_view(c, f).unwrap();
        unsafe {
            // 0xC0: every channel the format's one. UNORM, SNORM, SRGB and float: 1.0.
            assert_eq!(v(DccCode::C1111, F::R8G8B8A8_UNORM).float32, [1.0; 4]);
            assert_eq!(v(DccCode::C1111, F::R8G8B8A8_SNORM).float32, [1.0; 4]);
            assert_eq!(v(DccCode::C1111, F::R8G8B8A8_SRGB).float32, [1.0; 4]);
            assert_eq!(v(DccCode::C1111, F::R16G16B16A16_SFLOAT).float32, [1.0; 4]);
            assert_eq!(v(DccCode::C1111, F::R32_SFLOAT).float32, [1.0, 0.0, 0.0, 0.0]);
            assert_eq!(v(DccCode::C1111, F::R16_UNORM).float32, [1.0, 0.0, 0.0, 0.0]);
            // Unsigned integers: the maximum of the width, at every width.
            assert_eq!(v(DccCode::C1111, F::R32_UINT).uint32, [0xFFFF_FFFF, 0, 0, 0]);
            assert_eq!(v(DccCode::C1111, F::R16_UINT).uint32, [0xFFFF, 0, 0, 0]);
            assert_eq!(v(DccCode::C1111, F::R8_UINT).uint32, [0xFF, 0, 0, 0]);
            assert_eq!(v(DccCode::C1111, F::R32G32_UINT).uint32, [u32::MAX, u32::MAX, 0, 0]);
            assert_eq!(v(DccCode::C1111, F::R32G32B32A32_UINT).uint32, [u32::MAX; 4]);
            // Signed integers: the maximum of size minus one bits.
            assert_eq!(v(DccCode::C1111, F::R16_SINT).int32, [0x7FFF, 0, 0, 0]);
            assert_eq!(v(DccCode::C1111, F::R8_SINT).int32, [0x7F, 0, 0, 0]);
            assert_eq!(v(DccCode::C1111, F::R32_SINT).int32, [i32::MAX, 0, 0, 0]);
            assert_eq!(v(DccCode::C1111, F::R16G16B16A16_SINT).int32, [0x7FFF; 4]);
            // Packed formats: each channel its own width.
            assert_eq!(v(DccCode::C1111, F::A2B10G10R10_UINT_PACK32).uint32, [1023, 1023, 1023, 3]);
            assert_eq!(v(DccCode::C1111, F::A2B10G10R10_UNORM_PACK32).float32, [1.0; 4]);
            assert_eq!(v(DccCode::C1111, F::B10G11R11_UFLOAT_PACK32).float32, [1.0, 1.0, 1.0, 0.0]);
            assert_eq!(v(DccCode::C1111, F::B5G6R5_UNORM_PACK16).float32, [1.0, 1.0, 1.0, 0.0]);
            // 0x40: colour 0, alpha 1; 0x80: colour 1, alpha 0 (alpha is the last channel of a format of two or four channels).
            assert_eq!(v(DccCode::C0001, F::R8G8B8A8_UNORM).float32, [0.0, 0.0, 0.0, 1.0]);
            assert_eq!(v(DccCode::C1110, F::R8G8B8A8_UNORM).float32, [1.0, 1.0, 1.0, 0.0]);
            assert_eq!(v(DccCode::C0001, F::R8G8B8A8_UINT).uint32, [0, 0, 0, 255]);
            assert_eq!(v(DccCode::C1110, F::R32G32B32A32_UINT).uint32, [u32::MAX, u32::MAX, u32::MAX, 0]);
            assert_eq!(v(DccCode::C0001, F::R16G16B16A16_SINT).int32, [0, 0, 0, 0x7FFF]);
            assert_eq!(v(DccCode::C1110, F::R16G16B16A16_SFLOAT).float32, [1.0, 1.0, 1.0, 0.0]);
            assert_eq!(v(DccCode::C0001, F::A2B10G10R10_UINT_PACK32).uint32, [0, 0, 0, 3]);
            assert_eq!(v(DccCode::C1110, F::A2B10G10R10_UINT_PACK32).uint32, [1023, 1023, 1023, 0]);
            assert_eq!(v(DccCode::C0001, F::R8G8_UNORM).float32, [0.0, 1.0, 0.0, 0.0]);
            assert_eq!(v(DccCode::C1110, F::R16G16_SINT).int32, [0x7FFF, 0, 0, 0]);
            assert_eq!(v(DccCode::C0001, F::R32G32_UINT).uint32, [0, u32::MAX, 0, 0]);
            // 0x00: zero in every format (the target's value, unchanged), in the number kind of the format.
            assert_eq!(v(DccCode::C0000, F::R32_UINT).uint32, [0; 4]);
            assert_eq!(v(DccCode::C0000, F::R8G8B8A8_UNORM).float32, [0.0; 4]);
            assert_eq!(v(DccCode::C0000, F::BC7_UNORM_BLOCK).float32, [0.0; 4]);
        }
        // A format of one channel (colour and alpha are one) or three (no alpha) has no mixed code.
        for f in [F::R32_UINT, F::R8_UNORM, F::R16_SFLOAT, F::B10G11R11_UFLOAT_PACK32, F::B5G6R5_UNORM_PACK16] {
            assert_eq!(dcc_clear_view(DccCode::C0001, f).err(), Some(name::TEXTURE_DCC_ALPHA_UNPROVEN), "{f:?}");
            assert_eq!(dcc_clear_view(DccCode::C1110, f).err(), Some(name::TEXTURE_DCC_ALPHA_UNPROVEN), "{f:?}");
        }
        // 0x20: the colour is in a register a T# cannot read, for every format.
        for f in [F::R8G8B8A8_UNORM, F::R32_UINT, F::R16G16B16A16_SFLOAT, F::R8_SINT] {
            assert_eq!(dcc_clear_view(DccCode::Register, f).err(), Some(name::TEXTURE_DCC_REGISTER_CLEAR_UNREAD), "{f:?}");
        }
        // A format no target writes has no DCC value for a nonzero code.
        for f in [F::BC7_UNORM_BLOCK, F::E5B9G9R9_UFLOAT_PACK32, F::D32_SFLOAT] {
            assert_eq!(dcc_clear_view(DccCode::C1111, f).err(), Some(name::TEXTURE_DCC_FORMAT_UNPROVEN), "{f:?}");
        }
        // Must change nothing: the target's own rule (the writer's swap and registers) is the same as before.
        assert_eq!(dcc_clear(DccCode::C1111, F::R32_UINT, 0, None).err(), Some(name::DCC_ALPHA_UNPROVEN));
        assert_eq!(dcc_clear(DccCode::C1110, F::R8G8B8A8_UNORM, 1, None).err(), Some(name::DCC_ALPHA_UNPROVEN));
        assert_eq!(dcc_clear(DccCode::Register, F::R8G8B8A8_UNORM, 0, None).err(), Some(name::CLEAR_WORD_UNPROVEN));
    }

    #[test]
    fn a_register_clear_is_taken_only_when_the_bits_come_back() {
        use vk::Format as F;
        // 8888 unorm: R = 0x10, G = 0x20, B = 0x30, A = 0xFF.
        let v = dcc_clear(DccCode::Register, F::R8G8B8A8_UNORM, 0, Some([0xFF30_2010, 0])).unwrap();
        let f = unsafe { v.float32 };
        assert_eq!(f.map(|x| (x * 255.0).round() as u32), [0x10, 0x20, 0x30, 0xFF]);
        // 16 bit float: 1.0 (0x3C00), 0.5 (0x3800), -2.0 (0xC000), 0.
        let v = dcc_clear(DccCode::Register, F::R16G16B16A16_SFLOAT, 0, Some([0x3800_3C00, 0x0000_C000])).unwrap();
        assert_eq!(unsafe { v.float32 }, [1.0, 0.5, -2.0, 0.0]);
        // A NaN (0x7E00) is refused; the most negative snorm code has no bit-exact value.
        assert_eq!(dcc_clear(DccCode::Register, F::R16G16B16A16_SFLOAT, 0, Some([0x0000_7E00, 0])).err().unwrap(), name::CLEAR_INEXACT);
        assert_eq!(dcc_clear(DccCode::Register, F::R8G8B8A8_SNORM, 0, Some([0x0000_0080, 0])).err().unwrap(), name::CLEAR_INEXACT);
        // Integers are exact; a signed value is sign extended.
        let v = dcc_clear(DccCode::Register, F::R8G8B8A8_SINT, 0, Some([0x0000_00FF, 0])).unwrap();
        assert_eq!(unsafe { v.int32 }, [-1, 0, 0, 0]);
        // 32 bit components do not fit the two words; sRGB and another swap are unproven.
        assert_eq!(dcc_clear(DccCode::Register, F::R32G32B32A32_UINT, 0, Some([0; 2])).err().unwrap(), name::CLEAR_WORD_UNPROVEN);
        assert_eq!(dcc_clear(DccCode::Register, F::R8G8B8A8_SRGB, 0, Some([0; 2])).err().unwrap(), name::CLEAR_WORD_UNPROVEN);
        assert_eq!(dcc_clear(DccCode::Register, F::R8G8B8A8_UNORM, 1, Some([0; 2])).err().unwrap(), name::CLEAR_WORD_UNPROVEN);
        assert_eq!(dcc_clear(DccCode::Register, F::R8G8B8A8_UNORM, 0, None).err().unwrap(), name::CLEAR_WORD_UNPROVEN);
    }

    #[test]
    fn the_htile_words_of_0_half_and_1_in_both_layouts() {
        // No stencil: max Z << 18 | min Z << 4. 0.0 -> 0; 1.0 -> 0x3FFF; 0.5 -> 0x2000 (8191.5 + 0.5 = 8192).
        assert_eq!(htile_word(0.0, false), 0);
        assert_eq!(htile_word(1.0, false), (0x3FFF << 18) | (0x3FFF << 4));
        assert_eq!(htile_word(0.5, false), (0x2000 << 18) | (0x2000 << 4));
        // With stencil: Z range (zMax << 6) at bit 12, SR 0xF at bit 4.
        assert_eq!(htile_word(0.0, true), 0xF0);
        assert_eq!(htile_word(1.0, true), ((0x3FFF << 6) << 12) | 0xF0);
        assert_eq!(htile_word(0.5, true), ((0x2000 << 6) << 12) | 0xF0);
    }

    #[test]
    fn an_htile_word_is_a_clear_only_when_it_is_the_clear_words_value() {
        use vk::Format as F;
        let d = |x: f32| x.to_bits();
        // Depth 0.0, no stencil layout, a D32 image: the zero word.
        assert_eq!(htile_clear(0, d(0.0), 0, true, F::D32_SFLOAT), Ok(DepthClear { depth: 0.0, stencil: None }));
        // A stencil image under the depth-only layout clears the depth plane only.
        assert_eq!(htile_clear(0, d(0.0), 7, true, F::D32_SFLOAT_S8_UINT), Ok(DepthClear { depth: 0.0, stencil: None }));
        // The layout with stencil results clears both: the stencil is DB_STENCIL_CLEAR's low byte.
        assert_eq!(htile_clear(htile_word(1.0, true), d(1.0), 0x1AB, false, F::D32_SFLOAT_S8_UINT), Ok(DepthClear { depth: 1.0, stencil: Some(0xAB) }));
        // The layout with stencil needs a stencil plane.
        assert_eq!(htile_clear(htile_word(1.0, true), d(1.0), 0, false, F::D32_SFLOAT), Err(name::HTILE_WORD));
        // 0.5 in D32 is exact; in D16 it is not (32767.5 rounds away); 1.0 is.
        assert!(htile_clear(htile_word(0.5, false), d(0.5), 0, true, F::D32_SFLOAT).is_ok());
        assert_eq!(htile_clear(htile_word(0.5, false), d(0.5), 0, true, F::D16_UNORM), Err(name::CLEAR_INEXACT));
        assert!(htile_clear(htile_word(1.0, false), d(1.0), 0, true, F::D16_UNORM).is_ok());
        // A word that is not the clear word: the "uncompressed" words, PAL's initial word, another depth.
        for w in [0xfffc_000f, 0xffff_f30f, 0xF, 0x1234_5678] {
            assert_eq!(htile_clear(w, d(0.0), 0, false, F::D32_SFLOAT_S8_UINT), Err(name::HTILE_WORD));
            assert_eq!(htile_clear(w, d(0.0), 0, true, F::D32_SFLOAT), Err(name::HTILE_WORD));
        }
        assert_eq!(htile_clear(0, d(0.5), 0, true, F::D32_SFLOAT), Err(name::HTILE_WORD));
        // A NaN or out of range clear depth.
        assert_eq!(htile_clear(0, f32::NAN.to_bits(), 0, true, F::D32_SFLOAT), Err(name::CLEAR_INEXACT));
        assert_eq!(htile_clear(0, d(2.0), 0, true, F::D32_SFLOAT), Err(name::CLEAR_INEXACT));
    }

    #[test]
    fn pending_fills_are_taken_by_the_first_target_and_replaced_by_the_next_fill() {
        let mut p = Pending::default();
        p.add(0x1000, 0x1000 + 0x48000, 0);
        // The same block filled again replaces the first (one entry).
        p.add(0x1000, 0x1000 + 0x48000, 0);
        assert_eq!(p.find(0x1000, 0x1000 + 0x48000), Found::Whole(MetaFill { lo: 0x1000, hi: 0x49000, word: 0, index: 1 }));
        // A target whose metadata is only part of the fill still finds it whole, and takes just its range.
        assert!(matches!(p.find(0x1000, 0x1000 + 0x8000), Found::Whole(_)));
        p.take(0x1000, 0x1000 + 0x8000);
        assert_eq!(p.find(0x1000, 0x2000), Found::None);
        assert!(matches!(p.find(0x1000 + 0x8000, 0x1000 + 0x10000), Found::Whole(_)));
        // A fill that holds the first byte but not the range is partial.
        assert!(matches!(p.find(0x1000 + 0x40000, 0x1000 + 0x60000), Found::Partial(_)));
        // A second fill of a shared block comes after the first was taken: one more clear, for the next target only.
        p.add(0x1000, 0x1000 + 0x48000, 0);
        let Found::Whole(f) = p.find(0x1000, 0x1000 + 0x48000) else { panic!() };
        assert_eq!(f.index, 2);
        p.take(0x1000, 0x1000 + 0x48000);
        assert!(p.is_empty());
        // A memset in pieces: fills that follow each other with one word hold the range together; a gap or another word does not.
        let mut q = Pending::default();
        for i in 0..8u64 {
            q.add(0x10_0000 + i * 0x10000, 0x10_0000 + (i + 1) * 0x10000, 0);
        }
        assert!(matches!(q.find(0x10_0000, 0x10_0000 + 0x80000), Found::Whole(f) if f.lo == 0x10_0000 && f.hi == 0x18_0000 && f.word == 0));
        assert!(matches!(q.find(0x10_0000, 0x10_0000 + 0x90000), Found::Partial(_)));
        q.add(0x13_0000, 0x14_0000, 7);
        assert!(matches!(q.find(0x10_0000, 0x10_0000 + 0x80000), Found::Partial(_)));
        q.take(0x10_0000, 0x11_0000);
        assert!(matches!(q.find(0x10_0000, 0x12_0000), Found::Partial(_)));
        q.take(0x10_0000, 0x12_0000);
        q.add(0x10_0000, 0x11_0000, 0);
        assert!(matches!(q.find(0x10_0000, 0x12_0000), Found::Partial(_)));
        // A write over a fill removes it.
        p.add(0, 0x100, 0x40404040);
        p.subtract(0x40, 0x80);
        assert_eq!(p.find(0, 0x100), Found::Partial(MetaFill { lo: 0, hi: 0x40, word: 0x40404040, index: 3 }));
    }
}
