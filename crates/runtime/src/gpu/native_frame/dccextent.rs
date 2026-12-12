//! The byte extent of the DCC metadata of one texture allocation: what a T# with `Compression Enable` names.
//!
//! Source: AMD's address library (PAL `src/core/imported/addrlib`, `gfx10/gfx10addrlib.cpp`):
//! `Gfx10Lib::HwlComputeDccInfo` (the block grid and the mip chain), `GetMetaBlkSize` (the block size),
//! `GetMetaOverlapLog2`, `GetBlk256SizeLog2` and `GetMipSize` (`ShiftCeil`, so an odd mip size rounds up).
//! The console's pipe input is `detile::GAME_PIPES` (16 pipes, no RB+, 256 byte pipe interleave).
//!
//! What it covers, every value the library defines for a one-sample thin colour resource:
//! - swizzle modes: the two render-target-optimized X modes the console has, `4KB_R_X` (23) and `64KB_R_X` (27). The
//!   library asserts `IsRtOptSwizzle` for DCC; every other mode, and the variable-size `VAR_R_X` (31), is refused by name
//!   (a variable block's size is `m_blockVarSizeLog2`, set from the chip's pipe and SA counts the T# does not carry);
//! - pipe aligned and not pipe aligned (T# `Meta Pipe Aligned`, ISA Table 45 bit 211);
//! - element sizes 1, 2, 4, 8 and 16 bytes;
//! - any number of array slices (2D arrays and cubes: `numSlices`);
//! - a mip chain: `numMipLevels` above 1 with the mips before the tail laid smallest first behind one block for the tail.
//!
//! Refused by name (`name::EXTENT_UNPROVEN`): a volume (thick DCC has its own block rule), more than one sample, a
//! format that is block compressed or depth, a mip chain the texel layout cannot split into mips and tail, a size the T#
//! does not prove the allocation of (a view that does not start at level 0).

use super::metaclear::name;

/// `m_pipesLog2` and `m_pipeInterleaveLog2` of the console's library (`detile::GAME_PIPES`, 256 bytes).
const PIPES_LOG2: i32 = 4;
const PIPE_INTERLEAVE_LOG2: i32 = 8;
/// `ADDR_SW_4KB_R_X` and `ADDR_SW_64KB_R_X` (addrtypes.h).
pub const SW_4KB_R_X: u32 = 23;
pub const SW_64KB_R_X: u32 = 27;

/// `GetBlockSizeLog2` of a render-target-optimized X mode.
fn data_block_log2(sw_mode: u32) -> Option<i32> {
    match sw_mode {
        SW_4KB_R_X => Some(12),
        SW_64KB_R_X => Some(16),
        _ => None,
    }
}

/// `GetMetaBlkSize(Gfx10DataColor, ..)` of a thin one-sample resource that is neither standard nor display: the block's
/// size log2 and its width and height in texels.
pub fn meta_block(elem_log2: u32, sw_mode: u32, pipe_aligned: bool) -> Result<(u32, u32, u32), &'static str> {
    let data_block = data_block_log2(sw_mode).ok_or(name::EXTENT_UNPROVEN)?;
    if elem_log2 > 4 {
        return Err(name::EXTENT_UNPROVEN);
    }
    let elem = elem_log2 as i32;
    let size_log2 = if !pipe_aligned {
        // `metablkSizeLog2 = Min(dataBlkSizeLog2, 12)`.
        data_block.min(12)
    } else {
        // GetMetaCacheSizeLog2 (colour) 6; GetMetaOverlapLog2 with the 256 byte block's log2 width + height (8 - elem) and
        // `numPipesLog2 - Max(comp, blk256)`; `Max(.., pipeInterleave + numPipes)`. numPipesLog2 = 4 takes the `>= 4` arm.
        let blk256 = 8 - elem;
        let overlap = (PIPES_LOG2 - blk256).max(0);
        (6 + overlap + PIPES_LOG2).max(PIPE_INTERLEAVE_LOG2 + PIPES_LOG2)
    };
    // metablkBitsLog2 = size + compBlkSizeLog2 (8, colour) - elem - metaBlkSamples (0) - metaElem (0).
    let bits = size_log2 + 8 - elem;
    Ok((size_log2 as u32, 1 << ((bits >> 1) + (bits & 1)), 1 << (bits >> 1)))
}

fn shift_ceil(a: u32, b: u32) -> u32 {
    (a >> b) + u32::from(a & ((1u32 << b) - 1) != 0)
}

fn align_pow2(v: u32, a: u32) -> u64 {
    (u64::from(v) + u64::from(a) - 1) & !(u64::from(a) - 1)
}

/// Where one mip level's metadata blocks sit inside an array slice's chain: `offset` bytes from the slice's start, `pitch_blocks` blocks a row
/// (`pitchInBlock = PowTwoAlign(mipWidth, metaBlk.w) / metaBlk.w`), as `HwlComputeDccInfo` lays them out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MipPlace {
    pub offset: u64,
    pub pitch_blocks: u64,
    pub width: u32,
    pub height: u32,
}

/// The whole chain of one array slice's DCC (`HwlComputeDccInfo`): the meta block, one place for each mip level before the tail (index = level), and the slice size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chain {
    pub block_log2: u32,
    pub block_w: u32,
    pub block_h: u32,
    pub slice_bytes: u64,
    pub mips: Vec<MipPlace>,
}

/// The chain of one slice. The one loop `dcc_extent` sizes by: `offset` starts at one block for the tail (when `first_mip_in_tail` is below `levels`) and
/// each mip before the tail, from the last down to level 0, takes the next blocks, so the place of level `i` is the `offset` before its blocks are added.
#[allow(clippy::too_many_arguments)]
pub fn dcc_chain(width: u32, height: u32, bytes: u32, sw_mode: u32, pipe_aligned: bool, levels: u32, first_mip_in_tail: u32) -> Result<Chain, &'static str> {
    if !bytes.is_power_of_two() || bytes > 16 || width == 0 || height == 0 || levels == 0 || levels > 16 || first_mip_in_tail > levels {
        return Err(name::EXTENT_UNPROVEN);
    }
    let (size_log2, bw, bh) = meta_block(bytes.trailing_zeros(), sw_mode, pipe_aligned)?;
    let block = 1u64 << size_log2;
    let pitch = |w: u32| align_pow2(w, bw) / u64::from(bw);
    let blocks = |w: u32, h: u32| pitch(w) * (align_pow2(h, bh) / u64::from(bh));
    let mut mips = vec![MipPlace { offset: 0, pitch_blocks: 0, width: 0, height: 0 }; first_mip_in_tail.max(1) as usize];
    let slice_bytes = if levels > 1 {
        let mut offset = if first_mip_in_tail == levels { 0 } else { block };
        for i in (0..first_mip_in_tail).rev() {
            let (w, h) = (shift_ceil(width, i).max(1), shift_ceil(height, i).max(1));
            mips[i as usize] = MipPlace { offset, pitch_blocks: pitch(w), width: w, height: h };
            offset += blocks(w, h) * block;
        }
        offset
    } else {
        mips[0] = MipPlace { offset: 0, pitch_blocks: pitch(width), width, height };
        blocks(width, height) * block
    };
    Ok(Chain { block_log2: size_log2, block_w: bw, block_h: bh, slice_bytes, mips })
}

/// `HwlComputeDccInfo`'s `dccRamSize` for a thin one-sample resource of `width` x `height` texels of `bytes` bytes,
/// `slices` array slices and `levels` mip levels (`first_mip_in_tail` = `levels` when no mip is in the tail).
#[allow(clippy::too_many_arguments)]
pub fn dcc_extent(width: u32, height: u32, slices: u32, bytes: u32, sw_mode: u32, pipe_aligned: bool, levels: u32, first_mip_in_tail: u32) -> Result<u64, &'static str> {
    if slices == 0 {
        return Err(name::EXTENT_UNPROVEN);
    }
    // `dccRamSize = dccRamSliceSize * (depth / metaBlk.d)`; a thin block has d = 1 and depth = numSlices.
    Ok(dcc_chain(width, height, bytes, sw_mode, pipe_aligned, levels, first_mip_in_tail)?.slice_bytes * u64::from(slices))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_games_own_fills_are_the_oracles() {
        // 3840x2160 RGBA16F, one level: 0x48000 (the game's own fill of its DCC).
        assert_eq!(dcc_extent(3840, 2160, 1, 8, SW_64KB_R_X, true, 1, 1), Ok(0x48000));
        // 1920x1080 RGBA16F, four levels, no tail: 0x1d000 (4 x 5 + 2 x 3 + 1 x 2 + 1 blocks of 4 KiB).
        assert_eq!(dcc_extent(1920, 1080, 1, 8, SW_64KB_R_X, true, 4, 4), Ok(0x1d000));
    }

    #[test]
    fn block_sizes_follow_the_library_per_element_size() {
        // Pipe aligned, 16 pipes: every element size has a 4 KiB block (12 = interleave 8 + pipes 4); a metadata byte covers one 256 byte data block, so it spans 1 MiB of data: its width x height.
        for (elem, w, h) in [(0u32, 1024u32, 1024u32), (1, 1024, 512), (2, 512, 512), (3, 512, 256), (4, 256, 256)] {
            assert_eq!(meta_block(elem, SW_64KB_R_X, true), Ok((12, w, h)), "elem {elem}");
            assert_eq!(meta_block(elem, SW_4KB_R_X, true), Ok((12, w, h)), "4 KiB, elem {elem}");
            // Not pipe aligned: Min(data block, 12) is the same block for both 4 KiB and 64 KiB modes.
            assert_eq!(meta_block(elem, SW_64KB_R_X, false), Ok((12, w, h)), "unaligned, elem {elem}");
        }
    }

    #[test]
    fn slices_repeat_the_chain_and_odd_mips_round_up() {
        let one = dcc_extent(1920, 1080, 1, 8, SW_64KB_R_X, true, 4, 4).unwrap();
        assert_eq!(dcc_extent(1920, 1080, 6, 8, SW_64KB_R_X, true, 4, 4), Ok(6 * one));
        // 120x67 RGBA16F: every level fits one block here, so the rounding of the halves (60x34, 30x17) shows in a larger
        // one: 1100x1100 levels 1100, 550, 275 have 3, 2, 1 columns of 512.
        let blocks = |w: u64, h: u64| w.div_ceil(512) * h.div_ceil(256) * 0x1000;
        let by_hand = blocks(1100, 1100) + blocks(550, 550) + blocks(275, 275);
        assert_eq!(dcc_extent(1100, 1100, 1, 8, SW_64KB_R_X, true, 3, 3), Ok(by_hand));
        // 1025 wide: level 1 is 513 (rounded up), two columns, where a floor of 512 would give one.
        assert_eq!(dcc_extent(1025, 256, 1, 8, SW_64KB_R_X, true, 2, 2), Ok((3 * 1 + 2 * 1) * 0x1000));
        // A tail adds one block ahead of the mips before it.
        let with_tail = dcc_extent(256, 256, 1, 4, SW_64KB_R_X, true, 9, 4).unwrap();
        let without = dcc_extent(256, 256, 1, 4, SW_64KB_R_X, true, 4, 4).unwrap();
        assert_eq!(with_tail, without + 0x1000);
    }

    #[test]
    fn what_the_library_does_not_size_here_is_refused_by_name() {
        for r in [
            dcc_extent(256, 256, 1, 8, 25, true, 1, 1),   // 64KB_S_X: not render-target optimized
            dcc_extent(256, 256, 1, 8, 31, true, 1, 1),   // VAR_R_X
            dcc_extent(256, 256, 1, 8, 0, true, 1, 1),    // linear
            dcc_extent(256, 256, 1, 3, SW_64KB_R_X, true, 1, 1), // 3 byte element
            dcc_extent(256, 256, 1, 32, SW_64KB_R_X, true, 1, 1),
            dcc_extent(0, 256, 1, 8, SW_64KB_R_X, true, 1, 1),
            dcc_extent(256, 256, 1, 8, SW_64KB_R_X, true, 4, 5),
        ] {
            assert_eq!(r, Err(name::EXTENT_UNPROVEN));
        }
    }
}
