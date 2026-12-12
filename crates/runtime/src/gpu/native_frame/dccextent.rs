//! The byte extent of the DCC metadata of one texture allocation: what a T# with `Compression Enable` names.
//!
//! Source: AMD's address library (PAL `src/core/imported/addrlib`, `gfx10/gfx10addrlib.cpp`):
//! `Gfx10Lib::HwlComputeDccInfo` (the block grid and the mip chain), `GetMetaBlkSize` (the block size),
//! `GetMetaOverlapLog2`, `GetBlk256SizeLog2` and `GetMipSize` (`ShiftCeil`, so an odd mip size rounds up).
//! The console's pipe input is `detile::GAME_PIPES` (16 pipes, no RB+, 256 byte pipe interleave).
//!
//! What it covers, every value the library defines for a one-sample thin colour resource:
//! - swizzle modes: the two render-target-optimized X modes the console has, `4KB_R_X` (23) and `64KB_R_X` (27), and `64KB_Z_X` (24). The
//!   library asserts `IsRtOptSwizzle` for DCC (`HwlComputeDccInfo`: "only SW_*_R_X surfaces may be DCC compressed when attached to the CB"), and
//!   Mesa's `ac_surface.c` `is_dcc_supported_by_CB` lists `ADDR_SW_64KB_Z_X || ADDR_SW_64KB_R_X` for GFX10 and GFX10_3 (read as web text,
//!   sources.debian.org mesa 26.3.2-2): the extent of a thin one-sample 2D resource is `GetMetaBlkSize`'s, which depends on the mode only through
//!   `GetBlockSizeLog2` (64 KiB for both X modes) and an `IsRtOptSwizzle` branch that needs `compFragLog2 > 1` (more than one fragment: not here), so
//!   `64KB_Z_X` has the `64KB_R_X` extent (best evidence, G391, named: the two sources differ on whether a Z mode is compressed by the CB; the extent
//!   is the same whichever holds). `4KB_R_X` stays accepted on the library's text alone (Mesa's list names only the 64 KiB modes). Every other mode
//!   (S_X, D_X, the non-X modes, linear, 256B) and the variable-size `VAR_R_X` (31) is refused by name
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
/// `ADDR_SW_64KB_Z_X` (addrtypes.h).
pub const SW_64KB_Z_X: u32 = 24;

/// `GetBlockSizeLog2` of a render-target-optimized X mode.
fn data_block_log2(sw_mode: u32) -> Option<i32> {
    match sw_mode {
        SW_4KB_R_X => Some(12),
        SW_64KB_R_X | SW_64KB_Z_X => Some(16),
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

/// `ADDR_RSRC_TEX_1D` (addrtypes.h; CB_COLORn_ATTRIB3.RESOURCE_TYPE 0), `ADDR_RSRC_TEX_2D` (1) and `ADDR_RSRC_TEX_3D` (2).
const RSRC_1D: u32 = 0;
const RSRC_2D: u32 = 1;
const RSRC_3D: u32 = 2;
/// `ADDR_SW_64KB_R_X_VAR`'s sibling: `ADDR_SW_VAR_R_X` (addrtypes.h).
pub const SW_VAR_R_X: u32 = 31;

/// What of a colour target's DCC the registers leave unproven (ALIAS-08c): the field the extent needs and the T#/CB registers do not carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DccField {
    /// `SW_VAR_R_X`: the block's size is `m_blockVarSizeLog2`, a chip value no register carries.
    VarRX,
    /// A swizzle mode that is not a render-target-optimized X mode: addrlib asserts `IsRtOptSwizzle` for DCC.
    OtherMode,
    /// CB_COLORn_ATTRIB3.RESOURCE_TYPE 3D in a mode `Gfx10Rsrc3dSwModeMask` does not hold with a render-target-optimized X block (4KB_R_X): the
    /// library has no 3D resource of that mode.
    Volume,
    /// CB_COLORn_ATTRIB3.RESOURCE_TYPE 3, which is no `AddrResourceType` (`ADDR_RSRC_TEX_1D` 0, `_2D` 1, `_3D` 2).
    ResourceType,
    /// CB_COLORn_ATTRIB3.META_LINEAR with DCC enabled: PAL (`gfx9ColorTargetView.cpp`, `META_LINEAR = IsSubResourceLinear`: "no meta-data, but should
    /// be set for linear surfaces") gives a linear surface no metadata, and `HwlComputeDccInfo` refuses a linear swizzle mode
    /// (`ADDR_INVALIDPARAMS`): a target that has both has no source for what its DCC words are.
    MetaLinear,
    /// An element size addrlib has no DCC for, or an empty extent.
    Shape,
}

impl DccField {
    pub const COUNT: usize = 6;
    pub const ALL: [DccField; Self::COUNT] = [Self::VarRX, Self::OtherMode, Self::Volume, Self::ResourceType, Self::MetaLinear, Self::Shape];
    pub fn name(self) -> &'static str {
        match self {
            Self::VarRX => "sw_var_r_x",
            Self::OtherMode => "sw_mode_not_rt_opt",
            Self::Volume => "resource_3d",
            Self::ResourceType => "resource_type",
            Self::MetaLinear => "dcc_meta_linear_with_dcc",
            Self::Shape => "shape",
        }
    }
}

/// The DCC bytes of a colour target (`HwlComputeDccInfo`, one level) from the registers' fields: [`dcc_extent`] when the metadata is not linear
/// and the resource is one `HwlComputeDccInfo` sizes, else the field that keeps it unproven.
///
/// - 1D (`ADDR_RSRC_TEX_1D`) and 2D: `Gfx10Rsrc1dSwModeMask` holds the Linear, R and Z modes (`gfx10addrlib.h`), and `HwlComputeDccInfo` has no code
///   for the resource type but the thick compress block: a thin resource takes `Block256_2d`, so a 1D target is the 2D rule with one row.
/// - 3D: a resource is thick only in a standard or display mode (`HwlIsThick`: "3D and standard or display"); the render-target-optimized X mode
///   is thin, so a 3D target of `64KB_R_X` (in `Gfx10Rsrc3dSwModeMask`) has `metaBlk.d` 1 and `dccRamSize = dccRamSliceSize * depth`: the 2D rule
///   with `slices` the depth (CB_COLORn_ATTRIB3.MIP0_DEPTH + 1). `4KB_R_X` is not in the 3D mask. (`color_target_spec` still refuses a 3D target, so
///   this is the extent the library gives, not a target the engine binds.)
#[allow(clippy::too_many_arguments)]
pub fn target_dcc_extent(width: u32, height: u32, slices: u32, bytes: u32, sw_mode: u32, pipe_aligned: bool, resource_type: u32, meta_linear: bool) -> Result<u64, DccField> {
    target_dcc_extent_chain(width, height, slices, bytes, sw_mode, pipe_aligned, resource_type, meta_linear, 1, 1)
}

/// [`target_dcc_extent`] for a chain of `levels` mip levels (`first_mip_in_tail` = `levels` when there is no tail). A chain is sized for a 2D target
/// only (the rule `dcc_size_chain` was); a 1D or 3D chain (the mips of a volume shrink their depth too, a rule no source text here gives) is named:
/// `Volume` for 3D, `Shape` for 1D.
#[allow(clippy::too_many_arguments)]
pub fn target_dcc_extent_chain(width: u32, height: u32, slices: u32, bytes: u32, sw_mode: u32, pipe_aligned: bool, resource_type: u32, meta_linear: bool, levels: u32, first_mip_in_tail: u32) -> Result<u64, DccField> {
    if meta_linear {
        return Err(DccField::MetaLinear);
    }
    match resource_type {
        RSRC_1D | RSRC_2D => {}
        RSRC_3D if sw_mode == SW_64KB_R_X || sw_mode == SW_64KB_Z_X => {}
        RSRC_3D => return Err(DccField::Volume),
        _ => return Err(DccField::ResourceType),
    }
    match sw_mode {
        SW_VAR_R_X => return Err(DccField::VarRX),
        SW_4KB_R_X | SW_64KB_R_X | SW_64KB_Z_X => {}
        _ => return Err(DccField::OtherMode),
    }
    if levels > 1 && resource_type != RSRC_2D {
        return Err(if resource_type == RSRC_3D { DccField::Volume } else { DccField::Shape });
    }
    dcc_extent(width, height, slices, bytes, sw_mode, pipe_aligned, levels, first_mip_in_tail).map_err(|_| DccField::Shape)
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

    // ---- ALIAS-08c: the extent of a colour target's DCC from the registers' fields -------------------------------------------------------

    #[test]
    fn a_2d_target_of_a_render_target_x_mode_is_sized_by_the_library() {
        // 64KB_R_X (27): the same size `metaclear::dcc_size` gave for every element size and both pipe alignments.
        for bytes in [1u32, 2, 4, 8, 16] {
            for aligned in [false, true] {
                let want = crate::gpu::native_frame::metaclear::dcc_size(1920, 1080, 3, bytes, 27, aligned, 1, false).unwrap();
                assert_eq!(target_dcc_extent(1920, 1080, 3, bytes, 27, aligned, 1, false), Ok(want), "{bytes} bytes, aligned {aligned}");
            }
        }
        // 4KB_R_X (23): a size, which the 64 KiB-only function refused.
        for bytes in [1u32, 2, 4, 8, 16] {
            for aligned in [false, true] {
                let n = target_dcc_extent(1920, 1080, 1, bytes, 23, aligned, 1, false).unwrap();
                assert!(n > 0 && n % 0x1000 == 0, "{bytes} bytes, aligned {aligned}: {n:#x}");
            }
        }
        assert_eq!(target_dcc_extent(3840, 2160, 1, 8, 27, true, 1, false), Ok(0x48000), "the game's own fill");
    }

    /// ALIAS-08c: a 1D target is the thin rule of one row; a 3D target of 64KB_R_X is thin (`HwlIsThick` is false for it), so its depth is the slice count.
    #[test]
    fn one_d_and_volume_targets_of_the_thin_mode_follow_the_library() {
        for bytes in [1u32, 2, 4, 8, 16] {
            for aligned in [false, true] {
                // 1D: width x 1 (height 1 aligned up to the block's height).
                let one_d = target_dcc_extent(4096, 1, 1, bytes, 27, aligned, 0, false);
                assert_eq!(one_d, dcc_extent(4096, 1, 1, bytes, 27, aligned, 1, 1).map_err(|_| DccField::Shape), "1D {bytes} {aligned}");
                assert!(one_d.is_ok() && one_d.unwrap() > 0);
                // 3D 64KB_R_X: the array rule with the depth as the slices (metaBlk.d is 1 for a thin block).
                let vol = target_dcc_extent(256, 256, 5, bytes, 27, aligned, 2, false);
                assert_eq!(vol, target_dcc_extent(256, 256, 5, bytes, 27, aligned, 1, false), "3D {bytes} {aligned}");
                assert_eq!(vol.unwrap(), 5 * target_dcc_extent(256, 256, 1, bytes, 27, aligned, 1, false).unwrap());
            }
        }
    }

    /// ALIAS-08c-modes: 64KB_Z_X has the extent of 64KB_R_X (`GetMetaBlkSize` depends on the mode through the 64 KiB block only), for every element size and
    /// both pipe alignments, in 2D, a chain and a 3D (thin) target; `64KB_S_X`/`D_X` and 256B/4KB non-X modes stay `OtherMode`.
    #[test]
    fn the_z_x_mode_has_the_r_x_extent_and_the_other_modes_stay_refused() {
        for bytes in [1u32, 2, 4, 8, 16] {
            for aligned in [false, true] {
                assert_eq!(target_dcc_extent(1920, 1080, 3, bytes, SW_64KB_Z_X, aligned, 1, false), target_dcc_extent(1920, 1080, 3, bytes, SW_64KB_R_X, aligned, 1, false), "2D {bytes} {aligned}");
                assert_eq!(target_dcc_extent_chain(1920, 1080, 1, bytes, SW_64KB_Z_X, aligned, 1, false, 4, 4), target_dcc_extent_chain(1920, 1080, 1, bytes, SW_64KB_R_X, aligned, 1, false, 4, 4), "chain {bytes} {aligned}");
                assert_eq!(target_dcc_extent(256, 256, 5, bytes, SW_64KB_Z_X, aligned, 2, false), target_dcc_extent(256, 256, 5, bytes, SW_64KB_R_X, aligned, 2, false), "3D {bytes} {aligned}");
            }
        }
        assert_eq!(target_dcc_extent(3840, 2160, 1, 8, SW_64KB_Z_X, true, 1, false), Ok(0x48000));
        // A chain is the 2D rule: a 1D or 3D chain is named (Shape, Volume), a 2D chain equals `dcc_extent`.
        assert_eq!(target_dcc_extent_chain(1920, 1080, 1, 8, SW_64KB_R_X, true, 1, false, 4, 4), Ok(0x1d000));
        assert_eq!(target_dcc_extent_chain(1920, 1080, 1, 8, SW_64KB_R_X, true, 2, false, 4, 4), Err(DccField::Volume));
        assert_eq!(target_dcc_extent_chain(1920, 1, 1, 8, SW_64KB_R_X, true, 0, false, 4, 4), Err(DccField::Shape));
        for mode in [25u32, 26] {
            assert_eq!(target_dcc_extent(256, 256, 1, 8, mode, true, 1, false), Err(DccField::OtherMode), "S_X/D_X {mode}");
        }
        // The 64KB_Z_X 4KB sibling is not a CB mode here.
        assert_eq!(target_dcc_extent(256, 256, 1, 8, 20, true, 1, false), Err(DccField::OtherMode));
    }

    #[test]
    fn what_the_registers_leave_unproven_is_named_by_field() {
        assert_eq!(target_dcc_extent(256, 256, 1, 8, SW_VAR_R_X, true, 1, false), Err(DccField::VarRX));
        assert_eq!(target_dcc_extent(256, 256, 1, 8, 23, true, 2, false), Err(DccField::Volume), "4KB_R_X is not in the 3D mode mask");
        assert_eq!(target_dcc_extent(256, 256, 1, 8, 27, true, 3, false), Err(DccField::ResourceType));
        assert_eq!(target_dcc_extent(256, 256, 1, 8, 27, true, 1, true), Err(DccField::MetaLinear));
        for mode in [0u32, 1, 2, 5, 6, 9, 10, 17, 18, 21, 22, 25, 26, 28, 29, 30] {
            assert_eq!(target_dcc_extent(256, 256, 1, 8, mode, true, 1, false), Err(DccField::OtherMode), "mode {mode}");
        }
        assert_eq!(target_dcc_extent(256, 256, 1, 3, 27, true, 1, false), Err(DccField::Shape));
        assert_eq!(target_dcc_extent(0, 256, 1, 8, 27, true, 1, false), Err(DccField::Shape));
        // Every field has its own counter slot and name.
        let names: std::collections::BTreeSet<_> = DccField::ALL.iter().map(|f| f.name()).collect();
        assert_eq!(names.len(), DccField::COUNT);
        assert!(DccField::ALL.iter().enumerate().all(|(i, f)| *f as usize == i));
    }
}
