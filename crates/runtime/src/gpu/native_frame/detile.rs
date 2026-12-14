//! Native detile: gfx10 surface address math with the pipe count and the table as inputs
//! (stage 2, lane D). Pure functions, no device, no globals.
//!
//! Transformed from `gpu/tiling.rs` (the old core stays as it is). Two things differ on purpose:
//!
//! 1. The in-block offset of an element is taken from the FULL element coordinates, as AMD's
//!    address library does (`Lib::ComputeOffsetFromSwizzlePattern(pattern, x, y, ...)`): bit `i`
//!    of the offset is the parity of `x & mask_x[i]` and `y & mask_y[i]` over the whole
//!    coordinates. `tiling.rs` (`Layout::offset`, its detile loops, and the GPU kernel in
//!    `rdna/src/kernels.rs`) reduces the coordinates to `x % block_w`, `y % block_h` first, so it
//!    drops every mask bit that lies above the block. Where the pattern has no such bit the two
//!    rules agree byte for byte (`high_terms` is empty); where it has, they differ and the
//!    difference is named by `high_terms` and pinned in the tests.
//! 2. The pipe count is an input (`Pipes`), never a global or an environment value. A mode that
//!    depends on it (16..=27) refuses with `detile_pipes_unproven` when an explicit input names none
//!    (`NativeLayout::new` with `Pipes::Unproven`); the console path (`for_game`) always names
//!    `GAME_PIPES`. `Pipes::RbPlus` selects the RB+ tables (`*_RBPLUS_PATINFO`, 15 groups of 5
//!    rows) by group index; the mapping from the GPU's pipe and packer counts to a group is NOT
//!    decided here (see `Pipes`).
//!
//! One pipe input for the whole chip (`GAME_PIPES`, `game_pipes`). AMD's address library picks ONE swizzle
//! pattern table per device: `Gfx10Lib::GetSwizzlePatternInfo` takes the row `index = IsXor(swizzleMode) ?
//! (m_colorBaseIndex + elemLog2) : elemLog2`, `m_colorBaseIndex` is set once from the device's pipe count
//! (`HwlInitGlobalParams`: `m_colorBaseIndex += m_pipesLog2 * MaxNumOfBpp`, and for the RB+ family
//! `m_settings.supportRbPlus` once), so the game's records for modes 24 and 27 (below) prove the input
//! for every XOR mode and every element size. The full-coordinate rule is addrlib's
//! `ComputeOffsetFromSwizzlePattern` for every mode. Nothing in `build` refuses a mode with a pattern
//! table for the pipe input or for the full-coordinate rule any more. A surface whose (mode, element
//! size) has no record of its own is counted, never refused (`pipes_chip_wide`, census row
//! `detile_pipes_chip_wide`).
//!
//! The console's own address library (`GAME_PIPES`, `game_record_proven`): the table
//! at eboot+0x2783780 holds a record for 2D single-sample mode 27 (1..16 B) and mode 24 (1..8 B),
//! and each equals `Pipes::NonRbPlus { pipes_log2: 4 }` over address bits 0..15 with the
//! full-coordinate rule. The native full-coordinate result is the proven one for those cases
//! (the old core's block-only result is the divergence, kept in `DIVERGENCE_AT_16_PIPES`).
//! AMD AddrLib (`Gfx10Lib::HwlComputeSlicePipeBankXor`, `ComputeOffsetFromSwizzlePattern`) derives the slice
//! contribution from the third field of the selected pattern. Address bit i XORs in the parity of
//! `slice & mask_z[i]`. Thin mip tails have `mipTailCoordZ = 0` (`ComputeSurfaceInfoMacroTiled`). For the game's
//! nine records in modes 24 and 27 the masks reverse the four low slice bits into address bits 8..11.
//! Other pattern rows supply their own masks. The contribution stays within the selected block and leaves
//! slice size unchanged. Layouts using the sample field stay refused as `detile_slice_xor_unmodeled`.
//!
//! 256 B modes (1, 2) take AMD's `Gfx10Lib::ComputeSurfaceInfoMicroTiled`: no mip tail
//! (`firstMipIdInTail = numMipLevels`), every mip its own blocks (pitch aligned to the block width, height to the block height),
//! laid smallest first from offset 0 (`LAYOUT_DIVERGENCE_256B` names where this differs from the old core).
//!
//! Unchanged from the old core: block sizes, the mip chain with its tail block (the 4 KiB and 64 KiB modes) and the 4x4 block element rule for BCn.
//!
//! Which swizzle modes the chip offers (`on_chip_2d`, `volume_tables`; AMD addrlib `Gfx10Lib::ValidateSwModeParams`, masks in `gfx10addrlib.h`):
//! the 14 thin 2D modes of `MAPPED_MODES` and linear. Every other value of the field (3, 4, 7, 8, 11 to 16, 19, 20, 23, 28 to 31, 32 up) is
//! refused as `swizzle_mode_not_on_chip`: it is in no addrlib mask for a 2D resource, or (the VAR modes 28 and 31) needs `m_blockVarSizeLog2`,
//! which addrlib sets only for the RB+ family while the console's library takes the non-RB+ input (`GAME_PIPES`). Volumes
//! (`NativeLayout::for_game_3d`): the thick modes 5, 9, 17, 21, 25, 26 and the thin 24 and 27, one level. Multisampled surfaces
//! (`MsaaLayout`, `for_game_msaa`): modes 24 and 27, 2, 4 or 8 fragments, one level, the slice and sample terms of the pattern together.
//! Not covered (named refusals): thick and thin volumes with more than one level, linear volumes, BCn volumes and MSAA, any pipe-bank XOR
//! from the T# (the old core ignores it too), DCC/HTILE/CMASK metadata.

#![allow(dead_code)]

use super::super::swizzle_tables as t;

mod msaa;
#[allow(unused_imports)]
pub use msaa::{msaa_block_log2, MsaaLayout};

/// Why a surface is not detiled. `name()` is the refusal's name in logs and rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Refusal {
    /// The swizzle mode is not one the chip offers for this resource (AMD addrlib `Gfx10Lib::ValidateSwModeParams`, see
    /// `on_chip_2d` and `volume_tables`): 3, 4, 7, 8, 11 to 16, 19, 20, 23, 28 to 31 and 32 up for a 2D surface, and a mode outside
    /// the 3D mask for a volume. Never guessed: no table exists to lay such a mode out.
    SwizzleModeNotOnChip,
    /// The FORMAT is unknown, special, or its element size is not 1, 2, 4, 8 or 16 bytes.
    FormatUnmapped,
    /// The mode's pattern depends on the pipe count and the caller's input names none (`Pipes::Unproven`): only an explicit
    /// `NativeLayout::new` input can name that; the console path always takes `GAME_PIPES`.
    PipesUnproven,
    /// The pipe count or RB+ group is outside the tables.
    PipeIndexUnmapped,
    /// A linear surface without its row pitch.
    LinearPitchMissing,
    /// A linear surface whose pitch is below its width.
    LinearPitchShort,
    /// A linear surface with more than one mip level (addrlib has none).
    LinearLevels,
    /// A tiled buffer too short for the elements written.
    BufferShort,
    /// A single-sample pattern that carries a sample field: the slice and sample parity terms of a multisampled surface are
    /// modelled together by `MsaaLayout` (`for_game_msaa`), not by this layout. (The slice parity itself is: `NativeLayout::slice_xor`.)
    SliceXorUnmodeled,
    /// A multisampled surface outside what addrlib defines (`for_game_msaa`): a fragment count other than 2, 4 or 8, more than one
    /// level, a block format, a mode other than 24 and 27, or a 24 element wider than 4 bytes.
    MsaaUnmodeled,
    /// A volume outside what `NativeLayout::for_game_3d` models: linear, more than one level, a block format, an empty extent, or a pattern with
    /// a sample bit.
    ThickUnmodeled,
}

impl Refusal {
    pub fn name(self) -> &'static str {
        match self {
            Refusal::SwizzleModeNotOnChip => "swizzle_mode_not_on_chip",
            Refusal::FormatUnmapped => "detile_format_unmapped",
            Refusal::PipesUnproven => "detile_pipes_unproven",
            Refusal::PipeIndexUnmapped => "detile_pipe_index_unmapped",
            Refusal::LinearPitchMissing => "detile_linear_pitch_missing",
            Refusal::LinearPitchShort => "detile_linear_pitch_short",
            Refusal::LinearLevels => "detile_linear_levels",
            Refusal::BufferShort => "detile_buffer_short",
            Refusal::SliceXorUnmodeled => "detile_slice_xor_unmodeled",
            Refusal::ThickUnmodeled => "detile_thick_unmodeled",
            Refusal::MsaaUnmodeled => "detile_msaa_unmodeled",
        }
    }
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// The pipe configuration of the pattern row: an input, never assumed.
///
/// `NonRbPlus` is the table the old core reads (`pipes_log2 * 5 + elem_log2`, 7 groups): its
/// default guess is `pipes_log2 = 4` (16 pipes). `RbPlus` is the gfx10.3 table: 15 groups, row
/// `group * 5 + elem_log2`. For S_X (25) the groups 0, 1, 4, 7, 10 and 13 equal the non-RB+
/// groups for pipes 0 to 5 (checked in the tests); which group a GPU takes (from its pipe and
/// packer counts) is for the proof lane to say, so it is passed as it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Pipes {
    /// No proven count: refuses the modes that depend on it.
    Unproven,
    NonRbPlus { pipes_log2: u32 },
    RbPlus { group: u32 },
}

/// The pipe input the console's address library uses, read from the game binary at
/// eboot+0x2783780 (record table, 108 records of 0xd4 bytes). Records 25..29 (mode 27, 1/2/4/8/16 B)
/// and 65..68 (mode 24, 1/2/4/8 B) each equal this input and no other of the 22 inputs here, over
/// address bits 0..15 and the full coordinates (RE-ADDRLIB-PASS.md section 4, independently
/// re-read). It is the input for the whole chip (`game_pipes`).
pub const GAME_PIPES: Pipes = Pipes::NonRbPlus { pipes_log2: 4 };

/// Whether the game binary's record table (eboot+0x2783780) has a 2D single-sample record for
/// this swizzle mode and element size (kept to count the cases `pipes_chip_wide` names, not to gate): mode 27 at 1, 2, 4, 8, 16 B (records 25..29) and mode 24 at
/// 1, 2, 4, 8 B (records 65..68). Mode 24 at 16 B, modes 21, 22, 25, 26 have none.
pub fn game_record_proven(sw: u32, elem_log2: u32) -> bool {
    match sw {
        27 => elem_log2 <= 4,
        24 => elem_log2 <= 3,
        _ => false,
    }
}

/// The pipe input of the console's address library for any (mode, element size): `GAME_PIPES`. The library selects one
/// table per device (`GetSwizzlePatternInfo`: `index = IsXor(swizzleMode) ? (m_colorBaseIndex + elemLog2) : elemLog2`, with
/// `m_colorBaseIndex` and `supportRbPlus` set once from the device in `HwlInitGlobalParams`), so the records of modes 24 and
/// 27 prove the input for every XOR mode and element size; a mode that is not XOR ignores it.
pub fn game_pipes(_sw: u32, _elem_log2: u32) -> Pipes {
    GAME_PIPES
}

/// Whether a layout of this (mode, element size) takes the chip-wide pipe input without a game record of its own: an XOR mode with
/// a pattern table and an element size of 1 to 16 bytes that `game_record_proven` does not cover. Counted in the census
/// (`detile_pipes_chip_wide`), never refused.
pub fn pipes_chip_wide(sw: u32, elem_log2: u32) -> bool {
    is_xor(sw) && tables(sw).is_some() && elem_log2 <= 4 && !game_record_proven(sw, elem_log2)
}

/// Whether the mode has a pattern table here (so `for_game` lays it out at every element size): the 14 modes of `MAPPED_MODES`
/// and linear (0, which needs its pitch).
pub fn has_layout(sw: u32) -> bool {
    sw == 0 || tables(sw).is_some()
}

pub const MAX_PIPES_LOG2: u32 = 6;
pub const RB_PLUS_GROUPS: u32 = 15;

/// The thin swizzle modes with a pattern table: 256 B S/D, 4 KiB S/D, 64 KiB S/D, S_T/D_T and the
/// X modes (21, 22, 24..=27), as in `tiling.rs`.
pub const MAPPED_MODES: [u32; 14] = [1, 2, 5, 6, 9, 10, 17, 18, 21, 22, 24, 25, 26, 27];

/// Modes whose pattern row depends on the pipe count (the old core's `is_xor`).
pub fn is_xor(sw: u32) -> bool {
    (16..=27).contains(&sw)
}

fn block_log2(sw: u32) -> Option<u32> {
    Some(match sw {
        1..=3 => 8,
        4..=7 | 20..=23 => 12,
        8..=11 | 16..=19 | 24..=27 => 16,
        _ => return None,
    })
}

/// (non-RB+ table, RB+ table) of a thin swizzle mode.
fn tables(sw: u32) -> Option<(&'static [[u16; 5]], &'static [[u16; 5]])> {
    Some(match sw {
        1 => (t::GFX10_SW_256_S_PATINFO, t::GFX10_SW_256_S_RBPLUS_PATINFO),
        2 => (t::GFX10_SW_256_D_PATINFO, t::GFX10_SW_256_D_RBPLUS_PATINFO),
        5 => (t::GFX10_SW_4K_S_PATINFO, t::GFX10_SW_4K_S_RBPLUS_PATINFO),
        6 => (t::GFX10_SW_4K_D_PATINFO, t::GFX10_SW_4K_D_RBPLUS_PATINFO),
        9 => (t::GFX10_SW_64K_S_PATINFO, t::GFX10_SW_64K_S_RBPLUS_PATINFO),
        10 => (t::GFX10_SW_64K_D_PATINFO, t::GFX10_SW_64K_D_RBPLUS_PATINFO),
        17 => (t::GFX10_SW_64K_S_T_PATINFO, t::GFX10_SW_64K_S_T_RBPLUS_PATINFO),
        18 => (t::GFX10_SW_64K_D_T_PATINFO, t::GFX10_SW_64K_D_T_RBPLUS_PATINFO),
        21 => (t::GFX10_SW_4K_S_X_PATINFO, t::GFX10_SW_4K_S_X_RBPLUS_PATINFO),
        22 => (t::GFX10_SW_4K_D_X_PATINFO, t::GFX10_SW_4K_D_X_RBPLUS_PATINFO),
        24 => (t::GFX10_SW_64K_Z_X_1xaa_PATINFO, t::GFX10_SW_64K_Z_X_1xaa_RBPLUS_PATINFO),
        25 => (t::GFX10_SW_64K_S_X_PATINFO, t::GFX10_SW_64K_S_X_RBPLUS_PATINFO),
        26 => (t::GFX10_SW_64K_D_X_PATINFO, t::GFX10_SW_64K_D_X_RBPLUS_PATINFO),
        27 => (t::GFX10_SW_64K_R_X_1xaa_PATINFO, t::GFX10_SW_64K_R_X_1xaa_RBPLUS_PATINFO),
        _ => return None,
    })
}

/// The swizzle modes the chip offers for a 2D surface, and the only ones this module lays out: linear and the 14 thin modes of
/// `MAPPED_MODES`. Source: AMD addrlib `Gfx10Lib::ValidateSwModeParams` (`gfx10addrlib.cpp`) rejects a 2D mode whose bit is not in
/// `Gfx10Rsrc2dSwModeMask` (`gfx10addrlib.h`) = `Gfx10LinearSwModeMask | Gfx10Blk256BSwModeMask | Gfx10Blk4KBSwModeMask |
/// Gfx10Blk64KBSwModeMask | Gfx10BlkVarSwModeMask`, i.e. ADDR_SW_LINEAR, 256B_S/D, 4KB_S/D/S_X/D_X, 64KB_S/D/S_T/D_T/Z_X/S_X/D_X/R_X, and
/// the two VAR modes (VAR_Z_X 28, VAR_R_X 31). The VAR modes need `m_blockVarSizeLog2`, which `Gfx10Lib::HwlInitGlobalParams` sets
/// (`m_blockVarSizeLog2 = m_pipesLog2 + 14`) only `if (m_settings.supportRbPlus)`, and `ValidateSwModeParams` rejects
/// `IsBlockVariable` when it is 0; `GetSwizzlePatternInfo` has VAR tables only in the RB+ family. The console's library takes the
/// non-RB+ input (`GAME_PIPES`, proven by the game's own records), so the VAR modes are not on this chip. Every other value of the
/// 5-bit field (3, 4, 7, 8, 11 to 16, 19, 20, 23, 29, 30) and 32 (ADDR_SW_LINEAR_GENERAL) is in no mask.
pub fn on_chip_2d(sw: u32) -> bool {
    sw == 0 || MAPPED_MODES.contains(&sw)
}

/// A volume (3D resource) swizzle mode this module lays out: (block bytes log2, thick, non-RB+ table, RB+ table). Source: AMD addrlib
/// `Gfx10Lib::ValidateSwModeParams` accepts a 3D mode only in `Gfx10Rsrc3dSwModeMask` (LINEAR, 4KB_S, 64KB_S, 64KB_S_T, 4KB_S_X,
/// 64KB_Z_X, 64KB_S_X, 64KB_D_X, 64KB_R_X and the VAR modes); `HwlIsThick` is true for a 3D resource in a standard (S) or display (D)
/// mode (4KB_S, 64KB_S, 64KB_S_T, 4KB_S_X, 64KB_S_X, 64KB_D_X), thin for Z_X and R_X; `GetSwizzlePatternInfo` takes for a 3D resource the
/// `4K_S3`, `64K_S3`, `64K_S3_T`, `4K_S3_X`, `64K_S3_X` tables for the S modes, `64K_D3_X` for D_X, and the 2D `64K_Z_X_1xaa` and
/// `64K_R_X_1xaa` tables for the thin Z_X and R_X (`4KB_R_X` returns no table). Linear (0) and the VAR modes are not laid out here.
fn volume_tables(sw: u32) -> Option<(u32, bool, &'static [[u16; 5]], &'static [[u16; 5]])> {
    Some(match sw {
        5 => (12, true, t::GFX10_SW_4K_S3_PATINFO, t::GFX10_SW_4K_S3_RBPLUS_PATINFO),
        9 => (16, true, t::GFX10_SW_64K_S3_PATINFO, t::GFX10_SW_64K_S3_RBPLUS_PATINFO),
        17 => (16, true, t::GFX10_SW_64K_S3_T_PATINFO, t::GFX10_SW_64K_S3_T_RBPLUS_PATINFO),
        21 => (12, true, t::GFX10_SW_4K_S3_X_PATINFO, t::GFX10_SW_4K_S3_X_RBPLUS_PATINFO),
        25 => (16, true, t::GFX10_SW_64K_S3_X_PATINFO, t::GFX10_SW_64K_S3_X_RBPLUS_PATINFO),
        26 => (16, true, t::GFX10_SW_64K_D3_X_PATINFO, t::GFX10_SW_64K_D3_X_RBPLUS_PATINFO),
        24 => (16, false, t::GFX10_SW_64K_Z_X_1xaa_PATINFO, t::GFX10_SW_64K_Z_X_1xaa_RBPLUS_PATINFO),
        27 => (16, false, t::GFX10_SW_64K_R_X_1xaa_PATINFO, t::GFX10_SW_64K_R_X_1xaa_RBPLUS_PATINFO),
        _ => return None,
    })
}

/// Whether `NativeLayout::for_game_3d` lays a volume of this swizzle mode out (the modes of `volume_tables`).
pub fn volume_mode(sw: u32) -> bool {
    volume_tables(sw).is_some()
}

/// log2 of the block's width, height and depth in elements of a volume in `sw` (None: not a `volume_mode`): the thick block of
/// `thick_block_log2` for a thick mode, the thin 2D block with depth 1 for Z_X and R_X. The same numbers `for_game_3d` aligns by.
pub fn volume_block_log2(sw: u32, elem_log2: u32) -> Option<(u32, u32, u32)> {
    let (block_log2, thick, ..) = volume_tables(sw)?;
    if elem_log2 > 4 {
        return None;
    }
    Some(if thick {
        thick_block_log2(elem_log2, block_log2)
    } else {
        let (lw, lh) = thin_block(block_log2, elem_log2);
        (lw, lh, 0)
    })
}

/// Whether a volume may be in this swizzle mode at all (`Gfx10Rsrc3dSwModeMask`: linear and the modes of `volume_tables`; the VAR modes
/// are not on this chip, see `on_chip_2d`).
pub fn on_chip_3d(sw: u32) -> bool {
    sw == 0 || volume_mode(sw)
}

/// (non-RB+ table, RB+ table) of a thin swizzle mode at a fragment count (log2, 0 to 3): the single-sample `tables`, and for the MSAA modes
/// (Z_X 24, R_X 27; `Gfx10MsaaSwModeMask` = Z and R modes) the `2xaa`, `4xaa` and `8xaa` tables `GetSwizzlePatternInfo` picks by `numFrag`.
fn tables_aa(sw: u32, frags_log2: u32) -> Option<(&'static [[u16; 5]], &'static [[u16; 5]])> {
    Some(match (sw, frags_log2) {
        (_, 0) => return tables(sw),
        (24, 1) => (t::GFX10_SW_64K_Z_X_2xaa_PATINFO, t::GFX10_SW_64K_Z_X_2xaa_RBPLUS_PATINFO),
        (24, 2) => (t::GFX10_SW_64K_Z_X_4xaa_PATINFO, t::GFX10_SW_64K_Z_X_4xaa_RBPLUS_PATINFO),
        (24, 3) => (t::GFX10_SW_64K_Z_X_8xaa_PATINFO, t::GFX10_SW_64K_Z_X_8xaa_RBPLUS_PATINFO),
        (27, 1) => (t::GFX10_SW_64K_R_X_2xaa_PATINFO, t::GFX10_SW_64K_R_X_2xaa_RBPLUS_PATINFO),
        (27, 2) => (t::GFX10_SW_64K_R_X_4xaa_PATINFO, t::GFX10_SW_64K_R_X_4xaa_RBPLUS_PATINFO),
        (27, 3) => (t::GFX10_SW_64K_R_X_8xaa_PATINFO, t::GFX10_SW_64K_R_X_8xaa_RBPLUS_PATINFO),
        _ => return None,
    })
}

/// The pattern of one table pair for the pipe input and element size: AMD `GetSwizzlePatternInfo`'s row `IsXor ? colorBaseIndex +
/// elemLog2 : elemLog2` (the group is the pipe input, `group * 5 + elem_log2`).
fn row_pattern(nonrb: &[[u16; 5]], rb: &[[u16; 5]], xor: bool, elem_log2: u32, pipes: Pipes) -> Result<[u64; 20], Refusal> {
    let (table, group) = if xor {
        match pipes {
            Pipes::Unproven => return Err(Refusal::PipesUnproven),
            Pipes::NonRbPlus { pipes_log2 } if pipes_log2 <= MAX_PIPES_LOG2 => (nonrb, pipes_log2),
            Pipes::RbPlus { group } if group < RB_PLUS_GROUPS => (rb, group),
            _ => return Err(Refusal::PipeIndexUnmapped),
        }
    } else {
        // Pipe independent: every group's rows are the same (tested), so the first is read and
        // no pipe count is needed.
        (if matches!(pipes, Pipes::RbPlus { .. }) { rb } else { nonrb }, 0)
    };
    let info = table.get((group * 5 + elem_log2) as usize).ok_or(Refusal::PipeIndexUnmapped)?;
    let mut p = [0u64; 20];
    p[..8].copy_from_slice(t::GFX10_SW_PATTERN_NIBBLE01.get(info[1] as usize).ok_or(Refusal::PipeIndexUnmapped)?);
    p[8..12].copy_from_slice(t::GFX10_SW_PATTERN_NIBBLE2.get(info[2] as usize).ok_or(Refusal::PipeIndexUnmapped)?);
    p[12..16].copy_from_slice(t::GFX10_SW_PATTERN_NIBBLE3.get(info[3] as usize).ok_or(Refusal::PipeIndexUnmapped)?);
    p[16..20].copy_from_slice(t::GFX10_SW_PATTERN_NIBBLE4.get(info[4] as usize).ok_or(Refusal::PipeIndexUnmapped)?);
    Ok(p)
}

/// The 20 address bits of the pattern, each with four 16-bit masks (x, y, slice, sample).
pub fn pattern(sw: u32, elem_log2: u32, pipes: Pipes) -> Result<[u64; 20], Refusal> {
    pattern_aa(sw, elem_log2, pipes, 0)
}

/// [`pattern`] of a multisampled surface: `frags_log2` is log2 of the fragment count (0 to 3), the table `GetSwizzlePatternInfo` takes for
/// `numFrag` (only the modes 24 and 27 have one beyond `1xaa`).
pub fn pattern_aa(sw: u32, elem_log2: u32, pipes: Pipes, frags_log2: u32) -> Result<[u64; 20], Refusal> {
    let (nonrb, rb) = if frags_log2 == 0 {
        tables(sw).ok_or(Refusal::SwizzleModeNotOnChip)?
    } else {
        tables_aa(sw, frags_log2).ok_or(Refusal::MsaaUnmodeled)?
    };
    if elem_log2 > 4 {
        return Err(Refusal::FormatUnmapped);
    }
    row_pattern(nonrb, rb, is_xor(sw), elem_log2, pipes)
}

/// Offset contribution of coordinate `v` through field `field` (0 x, 1 y) of the first `bits`
/// address bits. The full coordinate is passed in (AMD's rule).
fn field_offset(p: &[u64; 20], bits: u32, field: u32, v: u32) -> u32 {
    let mut off = 0;
    for (i, &b) in p.iter().take(bits as usize).enumerate() {
        let mask = ((b >> (16 * field)) & 0xFFFF) as u32;
        if (mask & v).count_ones() & 1 != 0 {
            off |= 1 << i;
        }
    }
    off
}

/// log2 of the thin block's width and height in elements (the width takes the extra bit).
fn thin_block(block_log2: u32, elem_log2: u32) -> (u32, u32) {
    let n = block_log2 - elem_log2;
    let w = n.div_ceil(2);
    (w, n - w)
}

/// One address bit of the in-block offset that takes coordinate bits lying above the block.
/// The old core's in-block-only rule drops exactly these.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HighTerm {
    pub addr_bit: u32,
    pub x_bits: Vec<u32>,
    pub y_bits: Vec<u32>,
}

impl HighTerm {
    /// `"8:X7"`, `"10:X6^Y3"`: address bit, then the high coordinate bits XORed into it.
    pub fn name(&self) -> String {
        let mut s = format!("{}:", self.addr_bit);
        let parts: Vec<String> = self.x_bits.iter().map(|b| format!("X{b}")).chain(self.y_bits.iter().map(|b| format!("Y{b}"))).collect();
        s.push_str(&parts.join("^"));
        s
    }
}

/// The terms by which the old core's address differs from the native one for a mode, element
/// size and pipe input. Empty: the two agree for every coordinate of every mip.
pub fn high_terms(sw: u32, elem_log2: u32, pipes: Pipes) -> Result<Vec<HighTerm>, Refusal> {
    let p = pattern(sw, elem_log2, pipes)?;
    let bl = block_log2(sw).ok_or(Refusal::SwizzleModeNotOnChip)?;
    let (lw, lh) = thin_block(bl, elem_log2);
    let mut out = Vec::new();
    for (i, &b) in p.iter().take(bl as usize).enumerate() {
        let (mx, my) = ((b & 0xFFFF) as u32, ((b >> 16) & 0xFFFF) as u32);
        let x_bits: Vec<u32> = (lw..16).filter(|k| mx >> k & 1 != 0).collect();
        let y_bits: Vec<u32> = (lh..16).filter(|k| my >> k & 1 != 0).collect();
        if !x_bits.is_empty() || !y_bits.is_empty() {
            out.push(HighTerm { addr_bit: i as u32, x_bits, y_bits });
        }
    }
    Ok(out)
}

/// The documented differences from the old core at its guessed 16 pipes (`NonRbPlus { 4 }`):
/// (mode, element bytes, terms). Every other mode and element size agrees byte for byte.
/// Asserted against the pattern tables in the tests.
pub const DIVERGENCE_AT_16_PIPES: &[(u32, u32, &[&str])] = &[
    (21, 1, &["8:X7", "9:Y7", "10:X6", "11:Y6"]),
    (21, 2, &["8:X7", "9:Y6", "10:X6", "11:Y5"]),
    (21, 4, &["8:X6", "9:Y6", "10:X5", "11:Y5"]),
    (21, 8, &["8:X6", "9:Y5", "10:X5", "11:Y4"]),
    (21, 16, &["8:X5", "9:Y5", "10:X4", "11:Y4"]),
    (22, 1, &["8:X7", "9:Y7", "10:X6", "11:Y6"]),
    (22, 2, &["8:X7", "9:Y6", "10:X6", "11:Y5"]),
    (22, 4, &["8:X6", "9:Y6", "10:X5", "11:Y5"]),
    (22, 8, &["8:X6", "9:Y5", "10:X5", "11:Y4"]),
    (22, 16, &["8:X5", "9:Y5", "10:X4", "11:Y4"]),
    (24, 8, &["11:Y6"]),
    (24, 16, &["10:X6", "11:Y6"]),
    (27, 8, &["11:Y6"]),
    (27, 16, &["10:X6", "11:Y6"]),
];

/// The one layout difference from the old core: 256 B modes (1, 2) with more than one mip level
/// take addrlib's micro-tiled chain (`ComputeSurfaceInfoMicroTiled`: no mip tail, every mip its own blocks,
/// smallest first from offset 0). The old core keeps two mips in a tail block, and the second
/// one is addressed into the block that holds the next mip (it overwrites it: a round trip fails).
/// Every other mode has the same geometry as the old core. Asserted in the tests.
pub const LAYOUT_DIVERGENCE_256B: &[u32] = &[1, 2];

/// Element size log2 and block flag of a gfx10 FORMAT: BCn elements are 4x4 blocks of 8 or 16
/// bytes. Refuses (`detile_format_unmapped`) unknown formats and sizes other than 1, 2, 4, 8
/// and 16 bytes (the 3-component 32-bit formats among them).
pub fn format_elem(fmt: u16) -> Result<(u32, bool), Refusal> {
    let f = super::images::format_table::guest(fmt).ok_or(Refusal::FormatUnmapped)?;
    let bytes = f.bytes();
    if !matches!(bytes, 1 | 2 | 4 | 8 | 16) {
        return Err(Refusal::FormatUnmapped);
    }
    Ok((bytes.trailing_zeros(), f.block))
}

/// What a T# says about a 2D surface (one array slice's layout; slices are `slice_size` apart).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceDesc {
    pub sw_mode: u32,
    pub format: u16,
    /// In texels.
    pub width: u32,
    pub height: u32,
    pub levels: u32,
    /// Array slices, or depth of a 3D surface (1 = a single 2D surface).
    pub slices: u32,
    /// Row pitch in elements of a linear surface (mode 0); ignored by the tiled modes.
    pub linear_pitch: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct MipLayout {
    /// Logical size in elements (texels, or 4x4 blocks): what holds data.
    pub width: u32,
    pub height: u32,
    pub texel_w: u32,
    pub texel_h: u32,
    /// Row pitch and padded height in elements.
    pub pitch: u32,
    pub padded_height: u32,
    /// Byte offset of the mip within a slice.
    pub offset: u64,
    /// Element coordinates inside the mip-tail block (mips in the tail).
    pub tail: Option<(u32, u32)>,
}

#[derive(Clone, Debug)]
pub struct NativeLayout {
    pub sw: u32,
    pub elem_log2: u32,
    pub block_w: u32,
    pub block_h: u32,
    pub block_log2: u32,
    pub linear: bool,
    /// Bytes per array slice (whole mip chain).
    pub slice_size: u64,
    pub mips: Vec<MipLayout>,
    /// Per-axis offset tables over the whole padded extent, from the FULL coordinates:
    /// the in-block offset of (x, y) is `xs[x] ^ ys[y]` (parity is linear over XOR).
    xs: Vec<u32>,
    ys: Vec<u32>,
    /// Slice-coordinate mask for each address bit within the largest mapped thin block (64 KiB).
    z_masks: [u16; 16],
    /// A thick 3D volume (`for_game_3d`): `slice_size` is then the whole volume.
    pub thick: Option<Thick>,
    /// The element is a 10_10_10_2 texel (`images::vkformat::is_repacked`: the 2-bit channel in the least significant bits, a layout no
    /// Vulkan format has): the detile writes each 32-bit element rotated right by two bits (the `A2B10G10R10` form of the same number
    /// kind), `tile_mip` takes it back, and the device kernels, which move bytes and never convert, have no words for the layout.
    pub repack: bool,
    /// A multisampled surface (`for_game_msaa`): `slice_size` is then one array slice of every fragment plane, `mips` holds its one level, and
    /// the address rule is this layout's (`xs`, `ys` are empty). The single-sample detilers of this type refuse it (`walk`, `device_words`).
    pub msaa: Option<Box<MsaaLayout>>,
}

/// What a thick 3D volume adds to its layout: the block's depth, the volume's depth in slices (and padded to the block),
/// and the per-slice offset table of the pattern's third field.
#[derive(Clone, Debug)]
pub struct Thick {
    pub block_d: u32,
    pub depth: u32,
    pub padded_depth: u32,
    zs: Vec<u32>,
    /// Bytes of the whole mip chain of one slice (`sliceSize` of addrlib; a thick slab of `block_d` slices is `block_d` times it). For one level
    /// it is the pitch times the padded height times the element bytes.
    pub chain_slice: u64,
    /// The logical depth of each mip, excluding the guest allocation's padding.
    pub mip_depth: Vec<u32>,
}

/// log2 of the 64 KiB block's width, height and depth in elements for a thick 3D volume of 2^`elem_log2`-byte elements:
/// AMD's address library `Block1K_3d` (`ComputeThickBlockDimension`) grown evenly over the three axes, the odd bit to
/// the depth first, then the height (the rule `images.rs::texture_3d_bytes` sizes the extent by).
pub fn thick_block_log2(elem_log2: u32, block_log2: u32) -> (u32, u32, u32) {
    const BLOCK_1K_3D_LOG2: [(u32, u32, u32); 5] = [(4, 3, 3), (3, 3, 3), (3, 3, 2), (3, 2, 2), (2, 2, 2)];
    let (w0, h0, d0) = BLOCK_1K_3D_LOG2[elem_log2 as usize];
    let in_1k = block_log2 - 10;
    let (avg, rest) = (in_1k / 3, in_1k % 3);
    (w0 + avg, h0 + avg + rest / 2, d0 + avg + u32::from(rest != 0))
}

/// The mask of address bit `bit` of a per-axis table over the coordinate bits below its length (the table is the XOR of its entries at the
/// powers of two): the form `rdna::kernels::detile_native` takes. None for a table longer than 2^16.
fn axis_masks(table: &[u32]) -> Option<[u32; 16]> {
    if table.len() > 1 << 16 {
        return None;
    }
    let mut out = [0u32; 16];
    for (bit, o) in out.iter_mut().enumerate() {
        for b in 0..16 {
            if (1usize << b) < table.len() && (table[1 << b] >> bit) & 1 != 0 {
                *o |= 1 << b;
            }
        }
    }
    Some(out)
}

fn shift_ceil(v: u32, s: u32) -> u32 {
    (v + (1 << s) - 1) >> s
}

/// The elements of a 10_10_10_2 surface (little-endian 32-bit words, tightly packed) taken to the Vulkan image's form (`inverse` false: each
/// word rotated right by two bits, `vkformat::repack_texel`) or back to the guest's (`inverse`: rotated left, `vkformat::unpack_texel`).
/// Cost: one shift pair per texel, in the pass that already copies the element; it runs for 10_10_10_2 surfaces only (`NativeLayout::repack`).
fn repack_elements(bytes: &mut [u8], inverse: bool) {
    let f = if inverse { super::images::vkformat::unpack_texel } else { super::images::vkformat::repack_texel };
    for w in bytes.chunks_exact_mut(4) {
        let v = f(u32::from_le_bytes([w[0], w[1], w[2], w[3]]));
        w.copy_from_slice(&v.to_le_bytes());
    }
}

impl NativeLayout {
    /// The bytes (offset within an array slice, length) mip `level` occupies in guest memory, from this layout's own rule: a tiled
    /// mip fills its padded pitch and height; the mips in the mip tail share the one block at the start of the slice; a linear surface
    /// is its one level. None for a level the layout does not size (a level past the chain, a thick 3D volume). Cost: a few integer
    /// operations.
    pub fn level_bytes(&self, level: u32) -> Option<(u64, u64)> {
        if self.thick.is_some() || self.msaa.is_some() {
            return None;
        }
        let m = self.mips.get(level as usize)?;
        if m.tail.is_some() {
            return Some((0, 1u64.checked_shl(self.block_log2)?));
        }
        let elements = u64::from(m.pitch).checked_mul(u64::from(m.padded_height))?;
        Some((m.offset, elements.checked_mul(1u64.checked_shl(self.elem_log2)?)?))
    }

    /// The layout of `desc` under the pipe input, or the refusal by name. The full-coordinate rule (addrlib
    /// `ComputeOffsetFromSwizzlePattern`) holds for every mode; the 256 B modes take addrlib's micro-tiled mip chain.
    pub fn new(desc: &SurfaceDesc, pipes: Pipes) -> Result<NativeLayout, Refusal> {
        Self::build(desc, pipes)
    }

    /// The layout under the console's own pipe input, `GAME_PIPES` for every mode and element size (`game_pipes`): the
    /// library takes one pipe input for the chip, and the game's records for modes 24 and 27 prove it.
    pub fn for_game(desc: &SurfaceDesc) -> Result<NativeLayout, Refusal> {
        let (elem_log2, _) = format_elem(desc.format)?;
        Self::build(desc, game_pipes(desc.sw_mode, elem_log2))
    }

    /// The layout of a multisampled 2D surface of `frags` fragments (2, 4 or 8) per pixel and `desc.slices` array slices: [`MsaaLayout::for_game`]
    /// wrapped as a `NativeLayout` so the extent of its memory (`slice_size` of every fragment plane of one slice, one level) is read like any
    /// other layout's. Its texels are not read by the single-sample detilers; `NativeLayout::msaa` is the layout to use. Refusals: those of
    /// `MsaaLayout::for_game`.
    pub fn for_game_msaa(desc: &SurfaceDesc, frags: u32) -> Result<NativeLayout, Refusal> {
        // A repacked 10_10_10_2 element (`NativeLayout::repack`) is rotated by the plane detile and tile too (`MsaaLayout::repack`, fixm6alias5m).
        let m = MsaaLayout::for_game(desc, frags)?;
        let mip = MipLayout { width: m.width, height: m.height, texel_w: m.width, texel_h: m.height, pitch: m.pitch, padded_height: m.padded_height, offset: 0, tail: None };
        Ok(NativeLayout { sw: m.sw, elem_log2: m.elem_log2, block_w: m.block_w, block_h: m.block_h, block_log2: 16, linear: false, slice_size: m.slice_size, mips: vec![mip], xs: Vec::new(), ys: Vec::new(), z_masks: [0; 16], thick: None, repack: m.repack, msaa: Some(Box::new(m)) })
    }

    /// The layout of a volume (3D resource) of one or more levels, a plain element of 1 to 16 bytes, in a mode of `volume_tables` (5, 9, 17, 21,
    /// 25, 26 thick; 24, 27 thin). `desc.slices` is the depth. The source is AMD's address library (`gfx10addrlib.cpp`, `addrlib2.cpp`,
    /// `gfx10addrlib.h`): `GetSwizzlePatternInfo` takes the `S3`/`D3_X` table of the mode for a 3D resource (`volume_tables`),
    /// `ComputeBlockDimensionForSurf` the thick block (`thick_block_log2`: `ComputeThickBlockDimension`, the 1 KiB micro block `Block1K_3d`
    /// grown over the three axes) for a thick mode and the thin 2D block with depth 1 for Z_X and R_X (`ComputeThinBlockDimension`),
    /// `ComputeSurfaceInfoMacroTiled` aligns pitch, height and slices to that block (`numSlices = PowTwoAlign(numSlices, blockSlices)`),
    /// and `ComputeSurfaceAddrFromCoordMacroTiled` gives `sliceSize * sliceId + macroBlockOffset + (blkIdx << blkSizeLog2) + pattern(x, y, z)`
    /// with `sliceSize` the whole mip chain of one slice (times `blockSlices` for a thick mode), `sliceId = z / blockSlices` for a thick mode
    /// and `z` for a thin one, and `blkIdx = (y / blockHeight) * (mipPitch / blockWidth) + x / blockWidth`. The pattern's address bit i is
    /// the parity of `x & mask_x[i]`, `y & mask_y[i]` and `z & mask_z[i]` (`Lib::ComputeOffsetFromSwizzlePattern`: the third 16-bit field is
    /// z, the fourth the sample), the full coordinates as everywhere (bits above the block take part: the per-axis tables cover the padded
    /// extent). The XOR modes (17, 21, 25, 26, 24, 27) take the chip's one pipe input (`game_pipes`); the S modes (5, 9) have no pipe term.
    /// A thin volume is a `Thick` with a block depth of 1, its slices `sliceSize` apart.
    ///
    /// The mip chain (`ComputeSurfaceInfoMacroTiled`, `numMipLevels > 1`): mip i has the size `ShiftCeil(max(dim0, 1), i)` of the unaligned
    /// width, height and (thick only; a thin volume's depth is 1 here) depth. `IsInMipTail(tailMaxDim, maxMipsInTail, w, h, levels - i)`
    /// (the depth is not tested) ends the chain: from that mip on the levels share one block (`blockSize / blockSlices` per slice in the
    /// chain). `GetMipTailDim` halves the width of a thin block; for a thick block it halves the height when `log2(blockSize) % 3 == 0`,
    /// the width when it is 1, the depth when it is 2. `GetMaxNumMipsInTail`: `effectiveLog2 = blockSizeLog2`, minus `(blockSizeLog2 - 8) /
    /// 3` for a thick block; `effectiveLog2 <= 11 ? 1 + (1 << (effectiveLog2 - 9)) : effectiveLog2 - 4`. Each other mip aligns its pitch and
    /// height to the block and its depth to `blockSlices`: `sliceSize += pitch * height * bytes`, and its `mipSliceSize` is that times
    /// `blockSlices`. `macroBlockOffset` of mip i is one block when a tail exists plus the `mipSliceSize` of the mips after it (smaller
    /// ones first, from the last non-tail mip down to mip 0). A tail mip's `m = maxMipsInTail - 1 - (i - firstMipInTail)` gives `mipOffset
    /// = m > 6 ? 16 << m : m << 8`, its tail coordinates the de-interleave of bits 8 to 14 of `mipOffset` (swapped when `blockSizeLog2` is odd,
    /// with the extra shift when the element size's log2 is odd) times `Block256_2d[index]` (thin) or `Block256_3d[index]` (thick) width and
    /// height, and `mipTailCoordZ` is 0; the address adds them to x and y (and z) but takes the block index from the unshifted x and y.
    /// `surfSize = sliceSize * numSlices`. `MipLayout::offset` of a volume's mip is its `macroBlockOffset`; `slice_size` is `surfSize`.
    ///
    /// Refused as `detile_thick_unmodeled`: linear (0), a block format, an element that is not 1, 2, 4, 8 or 16 bytes, an empty extent, a
    /// pattern with a sample bit (a volume has no samples: `ValidateNonSwModeParams` rejects `msaa` for 1D and 3D); as
    /// `swizzle_mode_not_on_chip`: any other mode. Cost: the tables once per surface (O(pitch + height + depth) parities) and the chain.
    pub fn for_game_3d(desc: &SurfaceDesc) -> Result<NativeLayout, Refusal> {
        let (elem_log2, block) = format_elem(desc.format)?;
        let Some((block_log2, thick, nonrb, rb)) = volume_tables(desc.sw_mode) else {
            return Err(if desc.sw_mode == 0 { Refusal::ThickUnmodeled } else { Refusal::SwizzleModeNotOnChip });
        };
        if block || desc.width == 0 || desc.height == 0 || desc.slices == 0 {
            return Err(Refusal::ThickUnmodeled);
        }
        let p = row_pattern(nonrb, rb, is_xor(desc.sw_mode), elem_log2, game_pipes(desc.sw_mode, elem_log2))?;
        let (lw, lh, ld) = volume_block_log2(desc.sw_mode, elem_log2).ok_or(Refusal::FormatUnmapped)?;
        if p.iter().take(block_log2 as usize).any(|b| b >> 48 != 0) {
            return Err(Refusal::ThickUnmodeled);
        }
        let (bw, bh, bd) = (1u32 << lw, 1u32 << lh, 1u32 << ld);
        let (pitch, ph, pd) = (desc.width.next_multiple_of(bw), desc.height.next_multiple_of(bh), desc.slices.next_multiple_of(bd));
        let levels = desc.levels.max(1);
        let blk = 1u64 << block_log2;
        // (ComputeSurfaceInfoMacroTiled, `numMipLevels > 1`; one level is the chain of its one mip, no tail: `sliceSize = pitch * height * bytes`.)
        let mut first_tail = levels;
        let mut chain = 0u64;
        let mut mip_slice = vec![0u64; levels as usize];
        let mut mips: Vec<MipLayout> = Vec::with_capacity(levels as usize);
        let logical = |i| super::savefmt::level_extent3(desc.width, desc.height, i, desc.slices);
        let mip_depth: Vec<u32> = (0..levels).map(|i| logical(i).2).collect();
        let (tail_w, tail_h) = if levels > 1 {
            if !thick {
                (bw >> 1, bh)
            } else {
                match block_log2 % 3 {
                    0 => (bw, bh >> 1),
                    1 => (bw >> 1, bh),
                    _ => (bw, bh),
                }
            }
        } else {
            (0, 0)
        };
        let effective_log2 = if thick { block_log2 - (block_log2 - 8) / 3 } else { block_log2 };
        let max_in_tail = if effective_log2 <= 11 { 1 + (1 << (effective_log2 - 9)) } else { effective_log2 - 4 };
        for i in 0..levels {
            let (w, h) = (shift_ceil(desc.width, i), shift_ceil(desc.height, i));
            if levels > 1 && w <= tail_w && h <= tail_h && levels - i <= max_in_tail {
                first_tail = i;
                chain += blk / bd as u64;
                break;
            }
            let (mp, mh) = (w.next_multiple_of(bw), h.next_multiple_of(bh));
            // (A thin volume's mip depth is 1 in `GetMipSize`: its block depth is 1 as well.)
            let slice = (mp as u64 * mh as u64) << elem_log2;
            mip_slice[i as usize] = slice * bd as u64;
            chain += slice;
            // AddrLib rounds the backing dimensions up. The native mip packs only logical texels.
            let (w, h, _) = logical(i);
            mips.push(MipLayout { width: w, height: h, texel_w: w, texel_h: h, pitch: mp, padded_height: mh, offset: 0, tail: None });
        }
        let mut macro_off = if first_tail != levels { blk } else { 0 };
        for i in (0..first_tail as usize).rev() {
            mips[i].offset = macro_off;
            macro_off += mip_slice[i];
        }
        // The tail mips: fixed offsets inside the one block (`mipOffset`), their coordinates in elements of the 256 B micro block.
        let b256_2d: [(u32, u32); 5] = [(16, 16), (16, 8), (8, 8), (8, 4), (4, 4)];
        let b256_3d: [(u32, u32); 5] = [(8, 4), (4, 4), (4, 4), (4, 2), (2, 2)];
        let (mut tp, mut th) = (tail_w, tail_h);
        for i in first_tail..levels {
            let m = max_in_tail - 1 - (i - first_tail);
            let mip_off = if m > 6 { 16u32 << m } else { m << 8 };
            let mut mx = ((mip_off >> 9) & 1) | ((mip_off >> 10) & 2) | ((mip_off >> 11) & 4) | ((mip_off >> 12) & 8) | ((mip_off >> 13) & 16) | ((mip_off >> 14) & 32);
            let mut my = ((mip_off >> 8) & 1) | ((mip_off >> 9) & 2) | ((mip_off >> 10) & 4) | ((mip_off >> 11) & 8) | ((mip_off >> 12) & 16) | ((mip_off >> 13) & 32);
            if block_log2 & 1 != 0 {
                std::mem::swap(&mut mx, &mut my);
                if elem_log2 & 1 != 0 {
                    my = (my << 1) | (mx & 1);
                    mx >>= 1;
                }
            }
            let (ew, eh) = if thick { b256_3d[elem_log2 as usize] } else { b256_2d[elem_log2 as usize] };
            let (w, h, _) = logical(i);
            mips.push(MipLayout { width: w, height: h, texel_w: w, texel_h: h, pitch: tp, padded_height: th, offset: 0, tail: Some((mx * ew, my * eh)) });
            tp = (tp >> 1).max(ew);
            th = (th >> 1).max(eh);
        }
        let slice_size = chain * pd as u64;
        let xs = (0..mips[0].pitch.max(bw)).map(|x| field_offset(&p, block_log2, 0, x)).collect();
        let ys = (0..mips[0].padded_height.max(bh)).map(|y| field_offset(&p, block_log2, 1, y)).collect();
        let zs = (0..pd).map(|z| field_offset(&p, block_log2, 2, z)).collect();
        Ok(NativeLayout { sw: desc.sw_mode, elem_log2, block_w: bw, block_h: bh, block_log2, linear: false, slice_size, mips, xs, ys, z_masks: [0; 16], msaa: None, repack: super::images::vkformat::is_repacked(desc.format), thick: Some(Thick { block_d: bd, depth: desc.slices, padded_depth: pd, zs, chain_slice: chain, mip_depth }) })
    }

    /// Byte offset of element (x, y, z) of mip 0 of a volume (`for_game_3d`). `x < pitch`, `y < padded height`, `z < padded depth`.
    pub fn offset_3d(&self, x: u32, y: u32, z: u32) -> u64 {
        self.offset_3d_mip(0, x, y, z)
    }

    /// Byte offset of element (x, y, z) of mip `mip` of a volume, `ComputeSurfaceAddrFromCoordMacroTiled`: x, y, z are the mip's own
    /// coordinates (`x < mip pitch`, `y < mip padded height`, `z < padded depth` of the mip 0, the pattern taking the full coordinate).
    pub fn offset_3d_mip(&self, mip: usize, x: u32, y: u32, z: u32) -> u64 {
        let t = self.thick.as_ref().expect("offset_3d_mip: a thick layout");
        let m = &self.mips[mip];
        let (tx, ty) = m.tail.unwrap_or((0, 0));
        // The block index uses the unshifted x and y; a tail mip's pitch is below the block's, so its block count is 0.
        let blocks_per_row = (m.pitch / self.block_w) as u64;
        let slab = (z / t.block_d) as u64 * t.chain_slice * t.block_d as u64;
        let blk = ((y / self.block_h) as u64 * blocks_per_row + (x / self.block_w) as u64) << self.block_log2;
        slab + m.offset + blk + (self.xs[(x + tx) as usize] ^ self.ys[(y + ty) as usize] ^ t.zs[z as usize]) as u64
    }

    /// The volume from tiled `src` as tightly packed texels (x fastest, then y, then z). Elements beyond `src` are zeros.
    pub fn detile_volume_into(&self, src: &[u8], dst: &mut [u8]) {
        self.detile_volume_mip_into(src, 0, dst)
    }

    /// Mip `mip` of a volume from tiled `src` (the whole volume's bytes) as tightly packed texels of the mip's own size (x fastest, then y,
    /// then z, with the logical mip depth). Elements beyond `src` are zeros.
    pub fn detile_volume_mip_into(&self, src: &[u8], mip: usize, dst: &mut [u8]) {
        let t = self.thick.as_ref().expect("detile_volume_mip_into: a thick layout");
        let e = 1usize << self.elem_log2;
        let m = &self.mips[mip];
        let (w, h, d) = (m.texel_w as usize, m.texel_h as usize, t.mip_depth[mip] as usize);
        assert_eq!(dst.len(), w * h * d * e, "detile_volume_mip_into: destination size");
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let o = self.offset_3d_mip(mip, x as u32, y as u32, z as u32) as usize;
                    let at = ((z * h + y) * w + x) * e;
                    match src.get(o..o + e) {
                        Some(s) => dst[at..at + e].copy_from_slice(s),
                        None => dst[at..at + e].fill(0),
                    }
                }
            }
        }
        if self.repack {
            repack_elements(dst, false);
        }
    }

    /// The inverse of [`NativeLayout::detile_volume_mip_into`]: the mip's packed texels written into the tiled volume `tiled` (bytes of padding
    /// and of the other mips are left alone). `Err(detile_buffer_short)` when an element would land beyond `tiled`.
    pub fn tile_volume_mip(&self, packed: &[u8], mip: usize, tiled: &mut [u8]) -> Result<(), Refusal> {
        let t = self.thick.as_ref().expect("tile_volume_mip: a thick layout");
        let e = 1usize << self.elem_log2;
        let m = &self.mips[mip];
        let (w, h, d) = (m.texel_w as usize, m.texel_h as usize, t.mip_depth[mip] as usize);
        assert_eq!(packed.len(), w * h * d * e, "tile_volume_mip: source size");
        // A repacked 10_10_10_2 element goes back to the guest's own bits (as `tile_mip` does).
        let unpacked;
        let packed = if self.repack {
            let mut v = packed.to_vec();
            repack_elements(&mut v, true);
            unpacked = v;
            &unpacked[..]
        } else {
            packed
        };
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let o = self.offset_3d_mip(mip, x as u32, y as u32, z as u32) as usize;
                    let at = ((z * h + y) * w + x) * e;
                    match tiled.get_mut(o..o + e) {
                        Some(dst) => dst.copy_from_slice(&packed[at..at + e]),
                        None => return Err(Refusal::BufferShort),
                    }
                }
            }
        }
        Ok(())
    }

    /// [`NativeLayout::new`] (the proof gates it once had are gone): the name the tests of other modules keep.
    #[cfg(test)]
    pub(crate) fn new_evidence(desc: &SurfaceDesc, pipes: Pipes) -> Result<NativeLayout, Refusal> {
        Self::build(desc, pipes)
    }

    fn build(desc: &SurfaceDesc, pipes: Pipes) -> Result<NativeLayout, Refusal> {
        let (elem_log2, block) = format_elem(desc.format)?;
        let elems = |t: u32| if block { t.div_ceil(4) } else { t };
        let (width, height) = (elems(desc.width.max(1)), elems(desc.height.max(1)));
        let logical = |i: u32| {
            let (tw, th) = ((desc.width >> i).max(1), (desc.height >> i).max(1));
            (elems(tw), elems(th), tw, th)
        };
        if desc.sw_mode == 0 {
            return Self::new_linear(desc, elem_log2, width, height);
        }
        let block_log2 = block_log2(desc.sw_mode).ok_or(Refusal::SwizzleModeNotOnChip)?;
        let p = pattern(desc.sw_mode, elem_log2, pipes)?;
        // AddrLib evaluates the masks only for `blockBits` address bits.
        let mut z_masks = [0; 16];
        let block_pattern = &p[..block_log2 as usize];
        if block_pattern.iter().any(|&b| b >> 48 != 0) {
            return Err(Refusal::SliceXorUnmodeled);
        }
        for (mask, &bit) in z_masks.iter_mut().zip(block_pattern) {
            *mask = (bit >> 32) as u16;
        }
        let (lw, lh) = thin_block(block_log2, elem_log2);
        let (bw, bh) = (1u32 << lw, 1u32 << lh);
        let blk = 1u64 << block_log2;
        let levels = desc.levels.max(1);
        let mut mips: Vec<MipLayout> = Vec::new();
        let slice_size;
        if block_log2 == 8 {
            // AMD `Gfx10Lib::ComputeSurfaceInfoMicroTiled` (256 B modes, `IsBlock256b`): no mip tail (`firstMipIdInTail =
            // numMipLevels`), every mip its own blocks (`pitch = PowTwoAlign(mipWidth, blockWidth)`, `height =
            // PowTwoAlign(mipHeight, blockHeight)`), `for (i = numMipLevels - 1; i >= 0; i--)` so the smallest mip is at offset 0 and
            // each next one follows the sum of the smaller ones; `sliceSize` is that sum (`mipSliceSize`), one level included.
            mips.resize(levels as usize, MipLayout { width: 0, height: 0, texel_w: 0, texel_h: 0, pitch: 0, padded_height: 0, offset: 0, tail: None });
            let mut at = 0u64;
            for i in (0..levels).rev() {
                let (w, h) = (shift_ceil(width.max(1), i), shift_ceil(height.max(1), i));
                let (pitch, ph) = (w.next_multiple_of(bw), h.next_multiple_of(bh));
                let (lw_, lh_, tw, th) = logical(i);
                mips[i as usize] = MipLayout { width: lw_, height: lh_, texel_w: tw, texel_h: th, pitch, padded_height: ph, offset: at, tail: None };
                at += (pitch as u64 * ph as u64) << elem_log2;
            }
            slice_size = at;
        } else if levels > 1 {
            // Mip tail: blocks of half the width (thin), the last mips stored at fixed offsets
            // inside one block at the start of the slice (same geometry as the old core).
            let (tail_w, tail_h) = (bw >> 1, bh);
            // addrlib `GetMaxNumMipsInTail` for a thin block (the 256 B modes have no tail and took the branch above).
            let max_in_tail = if block_log2 <= 11 {
                1 + (1 << (block_log2 - 9))
            } else {
                block_log2 - 4
            };
            let mut first_tail = levels;
            let mut sizes = vec![0u64; levels as usize];
            let mut chain = 0u64;
            for i in 0..levels {
                let (w, h) = (shift_ceil(width.max(1), i), shift_ceil(height.max(1), i));
                if w <= tail_w && h <= tail_h && levels - i <= max_in_tail {
                    first_tail = i;
                    chain += blk;
                    break;
                }
                let pitch = w.next_multiple_of(bw);
                let ph = h.next_multiple_of(bh);
                sizes[i as usize] = pitch as u64 * ph as u64 * (1u64 << elem_log2);
                chain += sizes[i as usize];
                let (lw_, lh_, tw, th) = logical(i);
                mips.push(MipLayout { width: lw_, height: lh_, texel_w: tw, texel_h: th, pitch, padded_height: ph, offset: 0, tail: None });
            }
            slice_size = chain;
            let mut offset = if first_tail != levels { blk } else { 0 };
            for i in (0..first_tail).rev() {
                mips[i as usize].offset = offset;
                offset += sizes[i as usize];
            }
            let b256: [(u32, u32); 5] = [(16, 16), (16, 8), (8, 8), (8, 4), (4, 4)];
            let (mut pitch, mut ph) = (tail_w, tail_h);
            for i in first_tail..levels {
                let m = max_in_tail - 1 - (i - first_tail);
                let mip_off = if m > 6 { 16u32 << m } else { m << 8 };
                let mut mx = ((mip_off >> 9) & 1) | ((mip_off >> 10) & 2) | ((mip_off >> 11) & 4) | ((mip_off >> 12) & 8) | ((mip_off >> 13) & 16) | ((mip_off >> 14) & 32);
                let mut my = ((mip_off >> 8) & 1) | ((mip_off >> 9) & 2) | ((mip_off >> 10) & 4) | ((mip_off >> 11) & 8) | ((mip_off >> 12) & 16) | ((mip_off >> 13) & 32);
                if block_log2 & 1 != 0 {
                    std::mem::swap(&mut mx, &mut my);
                    if elem_log2 & 1 != 0 {
                        my = (my << 1) | (mx & 1);
                        mx >>= 1;
                    }
                }
                let (ew, eh) = b256[elem_log2.min(4) as usize];
                let (lw_, lh_, tw, th) = logical(i);
                mips.push(MipLayout { width: lw_, height: lh_, texel_w: tw, texel_h: th, pitch, padded_height: ph, offset: 0, tail: Some((mx * ew, my * eh)) });
                pitch = (pitch >> 1).max(ew);
                ph = (ph >> 1).max(eh);
            }
        } else {
            let pitch = width.max(1).next_multiple_of(bw);
            let ph = height.max(1).next_multiple_of(bh);
            slice_size = pitch as u64 * ph as u64 * (1u64 << elem_log2);
            mips.push(MipLayout { width, height, texel_w: desc.width.max(1), texel_h: desc.height.max(1), pitch, padded_height: ph, offset: 0, tail: None });
        }
        // Tables over the full padded extent of mip 0 (every other mip is inside it), and over
        // one whole block for the tail coordinates.
        let xn = mips[0].pitch.max(bw);
        let yn = mips[0].padded_height.max(bh);
        let xs = (0..xn).map(|x| field_offset(&p, block_log2, 0, x)).collect();
        let ys = (0..yn).map(|y| field_offset(&p, block_log2, 1, y)).collect();
        Ok(NativeLayout { sw: desc.sw_mode, elem_log2, block_w: bw, block_h: bh, block_log2, linear: false, slice_size, mips, xs, ys, z_masks, thick: None, msaa: None, repack: super::images::vkformat::is_repacked(desc.format) })
    }

    fn new_linear(desc: &SurfaceDesc, elem_log2: u32, width: u32, height: u32) -> Result<NativeLayout, Refusal> {
        if desc.levels > 1 {
            return Err(Refusal::LinearLevels);
        }
        let pitch = desc.linear_pitch.ok_or(Refusal::LinearPitchMissing)?;
        if pitch < width {
            return Err(Refusal::LinearPitchShort);
        }
        let slice_size = pitch as u64 * height as u64 * (1u64 << elem_log2);
        let mips = vec![MipLayout { width, height, texel_w: desc.width.max(1), texel_h: desc.height.max(1), pitch, padded_height: height, offset: 0, tail: None }];
        Ok(NativeLayout { sw: 0, elem_log2, block_w: 1, block_h: 1, block_log2: 0, linear: true, slice_size, mips, xs: Vec::new(), ys: Vec::new(), z_masks: [0; 16], thick: None, msaa: None, repack: super::images::vkformat::is_repacked(desc.format) })
    }

    /// The push constants (words 4 to 31) `rdna::kernels::detile_native` takes to detile `mip` of array slice `z` (a volume: the whole
    /// volume, `mip` 0) into tightly packed rows: this layout's address rule as data. The rule is XOR-linear in the coordinates (the
    /// tables `xs`, `ys` and `zs` are parities of the coordinate against a mask per address bit), so each table is the XOR of its
    /// entries at the powers of two, and the mask of address bit i holds bit b when `table[1 << b]` has bit i. `lo`, `hi`: the bytes of
    /// the layer the kernel may read (zero outside). None: a layout the kernel cannot take (a slice of 4 GiB or more, a table longer
    /// than 2^16, a volume's masks over 8 bits).
    pub fn device_words(&self, mip: usize, z: u32, lo: u64, hi: u64) -> Option<[u32; 28]> {
        // (A multisampled surface is detiled one fragment plane at a time: `MsaaLayout::plane_words`.)
        if self.msaa.is_some() {
            return None;
        }
        // A repacked layout (10_10_10_2) is the 4-byte element the kernels rotate by two bits (`DETILE_NATIVE_ROTATE`, the device twin of
        // `repack_texel`, which the CPU detile applies): a fixed bit-order conversion of the game's own element into the Vulkan format the
        // engine chose, not a decompression. Every repacked format has 4-byte elements; any other size has no words.
        // (The kernels' dispatch reads the element size from the words: elements of 1 to 16 bytes, `rdna::kernels::detile_native`.)
        if (self.repack && self.elem_log2 != 2) || self.slice_size >= 1 << 32 || hi > self.slice_size || lo > hi || self.elem_log2 > 4 {
            return None;
        }
        let rotate = if self.repack { rdna::kernels::DETILE_NATIVE_ROTATE } else { 0 };
        let m = self.mips.get(mip)?;
        let mut w = [0u32; 28];
        // (The dword numbers are the kernel's push constants minus 4.)
        w[1] = m.width;
        w[2] = m.height;
        w[9] = lo as u32;
        w[10] = hi as u32;
        if self.linear {
            w[0] = m.offset as u32;
            w[5] = m.pitch;
            w[6] = self.elem_log2 | self.elem_log2 << 24 | rotate;
            w[7] = ((m.width as u64 * m.height as u64 * (1u64 << self.elem_log2)).div_ceil(4)) as u32;
            return Some(w);
        }
        let lw = self.block_w.trailing_zeros();
        let lh = self.block_h.trailing_zeros();
        let shifts = self.block_log2 | lw << 8 | lh << 16 | self.elem_log2 << 24;
        let masks = axis_masks;
        if let Some(t) = &self.thick {
            let (mx, my, mz) = (masks(&self.xs)?, masks(&self.ys)?, masks(&t.zs)?);
            for i in 0..16 {
                if mx[i] > 0xFF || my[i] > 0xFF || mz[i] > 0xFF {
                    return None;
                }
                w[12 + i] = mx[i] | my[i] << 8 | mz[i] << 16;
            }
            // A tail mip of a volume needs the tail coordinates, which the kernel's volume form has no room for (its tail slots hold the depth
            // and the block depth): not served here. Every other mip is the kernel's volume of the mip's own size at its `macroBlockOffset`.
            let mp = &self.mips[mip];
            if mp.tail.is_some() {
                return None;
            }
            let depth = t.mip_depth[mip];
            let bytes = mp.texel_w as u64 * mp.texel_h as u64 * depth as u64 * (1u64 << self.elem_log2);
            w[0] = u32::try_from(mp.offset).ok()?;
            w[1] = mp.texel_w;
            w[2] = mp.texel_h;
            w[3] = depth;
            w[4] = t.block_d.trailing_zeros();
            w[5] = mp.pitch / self.block_w;
            w[6] = shifts | rdna::kernels::DETILE_NATIVE_THICK | rotate;
            w[7] = bytes.div_ceil(4) as u32;
            w[11] = u32::try_from(t.chain_slice * t.block_d as u64).ok()?;
            return Some(w);
        }
        let (mx, my) = (masks(&self.xs)?, masks(&self.ys)?);
        for i in 0..16 {
            w[12 + i] = mx[i] | my[i] << 16;
        }
        w[0] = m.offset as u32;
        let (tx, ty) = m.tail.unwrap_or((0, 0));
        w[3] = tx;
        w[4] = ty;
        w[5] = (m.pitch / self.block_w).max(1);
        w[6] = shifts | rotate;
        w[7] = (m.width as u64 * m.height as u64 * (1u64 << self.elem_log2)).div_ceil(4) as u32;
        w[8] = self.slice_xor(z);
        Some(w)
    }

    /// Total bytes of `slices` array slices.
    pub fn size(&self, slices: u32) -> u64 {
        self.slice_size * slices.max(1) as u64
    }

    fn tail_adjusted(&self, mip: usize, x: u32, y: u32) -> (u32, u32) {
        match self.mips[mip].tail {
            Some((tx, ty)) => (x + tx, y + ty),
            None => (x, y),
        }
    }

    fn block_base(&self, m: &MipLayout, x: u32, y: u32) -> u64 {
        let (lw, lh) = (self.block_w.trailing_zeros(), self.block_h.trailing_zeros());
        let pitch_blocks = (m.pitch / self.block_w).max(1) as u64;
        (((y >> lh) as u64 * pitch_blocks + (x >> lw) as u64) << self.block_log2) as u64
    }

    /// Byte offset of element (x, y) of `mip` in array slice `slice`, from the full coordinates.
    /// `x < pitch`, `y < padded_height` of the mip.
    pub fn offset(&self, mip: usize, slice: u32, x: u32, y: u32) -> u64 {
        let m = &self.mips[mip];
        let base = slice as u64 * self.slice_size + m.offset;
        if self.linear {
            return base + ((y as u64 * m.pitch as u64 + x as u64) << self.elem_log2);
        }
        let (x, y) = self.tail_adjusted(mip, x, y);
        base + self.block_base(m, x, y) + (self.xs[x as usize] ^ self.ys[y as usize] ^ self.slice_xor(slice)) as u64
    }

    /// The in-block offset bits the array slice `z` XORs in (AMD's address library: the parity of `z & mask_z[i]` for
    /// address bit i, see the module doc). Zero for slice 0 and for a mode with no slice bits. Constant per slice: a
    /// walk of a mip computes it once.
    fn slice_xor(&self, z: u32) -> u32 {
        if z == 0 {
            return 0;
        }
        self.z_masks.iter().enumerate().fold(0, |offset, (bit, &mask)| offset | (((z & u32::from(mask)).count_ones() & 1) << bit))
    }

    /// What the old core's rule gives for the same element: the in-block offset from
    /// `x % block_w`, `y % block_h` (`tiling.rs` `Layout::offset`). For comparison only.
    pub fn legacy_offset(&self, mip: usize, slice: u32, x: u32, y: u32) -> u64 {
        let m = &self.mips[mip];
        let base = slice as u64 * self.slice_size + m.offset;
        if self.linear {
            return self.offset(mip, slice, x, y);
        }
        let (x, y) = self.tail_adjusted(mip, x, y);
        let inner = self.xs[(x % self.block_w) as usize] ^ self.ys[(y % self.block_h) as usize];
        base + self.block_base(m, x, y) + inner as u64
    }

    /// The XY part of the in-block offset the old rule drops.
    pub fn high_xor(&self, mip: usize, x: u32, y: u32) -> u32 {
        if self.linear {
            return 0;
        }
        let (x, y) = self.tail_adjusted(mip, x, y);
        (self.xs[x as usize] ^ self.ys[y as usize]) ^ (self.xs[(x % self.block_w) as usize] ^ self.ys[(y % self.block_h) as usize])
    }

    /// `mip` of `slice` from tiled `src` as tightly packed rows. Elements beyond `src` are zeros.
    pub fn detile_mip(&self, src: &[u8], mip: usize, slice: u32) -> Vec<u8> {
        let m = &self.mips[mip];
        let mut dst = vec![0u8; m.width as usize * m.height as usize * (1usize << self.elem_log2)];
        self.detile_mip_into(src, mip, slice, &mut dst);
        dst
    }

    /// `detile_mip` into `dst`, exactly the mip's packed size.
    pub fn detile_mip_into(&self, src: &[u8], mip: usize, slice: u32, dst: &mut [u8]) {
        self.detile_mip_at(src, mip, slice, slice, dst);
    }

    /// [`NativeLayout::detile_mip_into`] of the array slice `z` whose own bytes are `src` (the slice's chain starts at
    /// `src[0]`): the slice index still takes part in the address through the pattern's slice bits.
    pub fn detile_mip_of_slice_into(&self, src: &[u8], mip: usize, z: u32, dst: &mut [u8]) {
        self.detile_mip_at(src, mip, 0, z, dst);
    }

    /// `slice_at`: the slice whose chain starts `slice_at * slice_size` into `src`; `z`: the slice index of the pattern.
    fn detile_mip_at(&self, src: &[u8], mip: usize, slice_at: u32, z: u32, dst: &mut [u8]) {
        let e = 1usize << self.elem_log2;
        let m = &self.mips[mip];
        let (w, h) = (m.width as usize, m.height as usize);
        assert_eq!(dst.len(), w * h * e, "detile_mip_into: destination size");
        if w == 0 || h == 0 {
            return;
        }
        self.walk(mip, slice_at, z, |x, y, o| {
            let d = (y * w + x) * e;
            match src.get(o..o + e) {
                Some(s) => dst[d..d + e].copy_from_slice(s),
                None => dst[d..d + e].fill(0),
            }
            true
        });
        if self.repack {
            repack_elements(dst, false);
        }
    }

    /// The inverse: packed rows `linear` of `mip` of `slice` written into the tiled buffer
    /// (bytes of padding and of other mips are left alone). `Err(detile_buffer_short)` when an
    /// element would land beyond `tiled`.
    pub fn tile_mip(&self, linear: &[u8], mip: usize, slice: u32, tiled: &mut [u8]) -> Result<(), Refusal> {
        let e = 1usize << self.elem_log2;
        let m = &self.mips[mip];
        let (w, h) = (m.width as usize, m.height as usize);
        assert_eq!(linear.len(), w * h * e, "tile_mip: source size");
        let unpacked;
        let linear = if self.repack {
            let mut v = linear.to_vec();
            repack_elements(&mut v, true);
            unpacked = v;
            &unpacked[..]
        } else {
            linear
        };
        let mut ok = true;
        self.walk(mip, slice, slice, |x, y, o| {
            let s = (y * w + x) * e;
            match tiled.get_mut(o..o + e) {
                Some(d) => d.copy_from_slice(&linear[s..s + e]),
                None => ok = false,
            }
            ok
        });
        if ok {
            Ok(())
        } else {
            Err(Refusal::BufferShort)
        }
    }

    /// Calls `f(x, y, byte_offset)` for every element of the mip in row order until it
    /// returns false.
    fn walk(&self, mip: usize, slice_at: u32, z: u32, mut f: impl FnMut(usize, usize, usize) -> bool) {
        assert!(self.msaa.is_none(), "a multisampled layout is walked by `MsaaLayout`");
        let m = &self.mips[mip];
        let (w, h) = (m.width as usize, m.height as usize);
        let base = slice_at as u64 * self.slice_size + m.offset;
        let zx = self.slice_xor(z);
        if self.linear {
            for y in 0..h {
                for x in 0..w {
                    let o = base + ((y as u64 * m.pitch as u64 + x as u64) << self.elem_log2);
                    if !f(x, y, o as usize) {
                        return;
                    }
                }
            }
            return;
        }
        let (tx, ty) = m.tail.map(|(a, b)| (a as usize, b as usize)).unwrap_or((0, 0));
        let (lw, lh) = (self.block_w.trailing_zeros(), self.block_h.trailing_zeros());
        let pitch_blocks = (m.pitch / self.block_w).max(1) as u64;
        for y in 0..h {
            let gy = y + ty;
            let ysv = self.ys[gy] ^ zx;
            let rb = base + (((gy >> lh) as u64 * pitch_blocks) << self.block_log2);
            for x in 0..w {
                let gx = x + tx;
                let o = rb + (((gx >> lw) as u64) << self.block_log2) + (self.xs[gx] ^ ysv) as u64;
                if !f(x, y, o as usize) {
                    return;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::tiling;
    use super::*;

    /// A texel format of each element size, and a BC format of 8 and 16 bytes.
    const FMT_BY_LOG2: [u16; 5] = [1, 14, 56, 64, 77];
    const FMT_BC8: u16 = 170;
    const FMT_BC16: u16 = 182;

    fn desc(sw: u32, format: u16, width: u32, height: u32, levels: u32) -> SurfaceDesc {
        SurfaceDesc { sw_mode: sw, format, width, height, levels, slices: 1, linear_pitch: None }
    }

    /// The old core's layout and the native one have the same sizes, offsets, pitches and tails.
    fn same_layout(old: &tiling::Layout, new: &NativeLayout) -> bool {
        old.slice_size == new.slice_size
            && old.mips.len() == new.mips.len()
            && old.mips.iter().zip(&new.mips).all(|(a, b)| (a.width, a.height, a.pitch, a.padded_height, a.offset, a.tail) == (b.width, b.height, b.pitch, b.padded_height, b.offset, b.tail))
    }

    fn noise(n: usize, seed: usize) -> Vec<u8> {
        (0..n).map(|i| ((i + seed) * 2654435761usize >> 7) as u8).collect()
    }

    #[test]
    fn format_and_mode_refusals_by_name() {
        assert_eq!(format_elem(56), Ok((2, false)));
        assert_eq!(format_elem(170), Ok((3, true)));
        assert_eq!(format_elem(182), Ok((4, true)));
        assert_eq!(format_elem(77), Ok((4, false)));
        // 32_32_32 is 12 bytes; 9999 and 0 are no formats.
        for f in [72u16, 74, 9999, 0] {
            assert_eq!(format_elem(f), Err(Refusal::FormatUnmapped), "format {f}");
        }
        let px = Pipes::NonRbPlus { pipes_log2: 4 };
        for sw in [3u32, 4, 7, 8, 11, 12, 15, 16, 19, 20, 23, 28, 31] {
            assert_eq!(NativeLayout::new(&desc(sw, 56, 256, 256, 1), px).unwrap_err(), Refusal::SwizzleModeNotOnChip, "mode {sw}");
        }
        assert_eq!(NativeLayout::new(&desc(27, 72, 256, 256, 1), px).unwrap_err().name(), "detile_format_unmapped");
        assert_eq!(NativeLayout::new(&desc(27, 56, 256, 256, 1), Pipes::NonRbPlus { pipes_log2: 7 }).unwrap_err().name(), "detile_pipe_index_unmapped");
        assert_eq!(NativeLayout::new(&desc(27, 56, 256, 256, 1), Pipes::RbPlus { group: 15 }).unwrap_err().name(), "detile_pipe_index_unmapped");
        assert_eq!(NativeLayout::new(&desc(3, 56, 256, 256, 1), px).unwrap_err().name(), "swizzle_mode_not_on_chip");
        let mut d = desc(0, 56, 100, 10, 1);
        assert_eq!(NativeLayout::new(&d, px).unwrap_err().name(), "detile_linear_pitch_missing");
        d.linear_pitch = Some(99);
        assert_eq!(NativeLayout::new(&d, px).unwrap_err().name(), "detile_linear_pitch_short");
        d.linear_pitch = Some(128);
        d.levels = 2;
        assert_eq!(NativeLayout::new(&d, px).unwrap_err().name(), "detile_linear_levels");
    }

    #[test]
    fn pipes_unproven_refuses_xor_modes_only() {
        for sw in MAPPED_MODES {
            for el in 0..5 {
                let r = pattern(sw, el, Pipes::Unproven);
                if is_xor(sw) {
                    assert_eq!(r, Err(Refusal::PipesUnproven), "mode {sw} elem {el}");
                } else {
                    assert!(r.is_ok(), "mode {sw} elem {el}");
                }
            }
            let r = NativeLayout::new(&desc(sw, 56, 300, 200, 1), Pipes::Unproven);
            assert_eq!(r.is_err(), is_xor(sw), "mode {sw}");
            if let Err(e) = r {
                assert_eq!(e.name(), "detile_pipes_unproven");
            }
        }
    }

    #[test]
    fn non_xor_modes_do_not_depend_on_the_pipe_input() {
        // Why they take no proven pipe count: every group of both tables holds the same rows.
        for sw in [1u32, 2, 5, 6, 9, 10] {
            for el in 0..5 {
                let base = pattern(sw, el, Pipes::Unproven).unwrap();
                for g in 0..=MAX_PIPES_LOG2 {
                    assert_eq!(pattern(sw, el, Pipes::NonRbPlus { pipes_log2: g }).unwrap(), base, "mode {sw} elem {el} pipes {g}");
                }
                for g in 0..RB_PLUS_GROUPS {
                    // (A mode's RB+ table differs from the non-RB+ one only where it is XOR.)
                    let rb0 = pattern(sw, el, Pipes::RbPlus { group: 0 }).unwrap();
                    assert_eq!(pattern(sw, el, Pipes::RbPlus { group: g }).unwrap(), rb0);
                }
            }
        }
        // And the raw table rows agree across groups too.
        for sw in [1u32, 2, 5, 6, 9, 10] {
            let (nonrb, rb) = tables(sw).unwrap();
            for (tab, groups) in [(nonrb, 7usize), (rb, 15usize)] {
                assert_eq!(tab.len(), groups * 5);
                for g in 1..groups {
                    for k in 0..5 {
                        assert_eq!(tab[g * 5 + k], tab[k], "mode {sw} group {g} elem {k}");
                    }
                }
            }
        }
    }

    #[test]
    fn rb_plus_s_x_groups_equal_non_rb_plus_pipes() {
        // Documented fact for the proof lane: S_X's RB+ groups 0, 1, 4, 7, 10, 13 are the
        // non-RB+ rows of pipes 0..=5.
        for (pipes_log2, group) in [(0u32, 0u32), (1, 1), (2, 4), (3, 7), (4, 10), (5, 13)] {
            for el in 0..5 {
                assert_eq!(
                    pattern(25, el, Pipes::NonRbPlus { pipes_log2 }).unwrap(),
                    pattern(25, el, Pipes::RbPlus { group }).unwrap(),
                    "S_X pipes {pipes_log2} vs rb group {group} elem {el}"
                );
            }
        }
        // And the R_X table differs (the rows the old core never read).
        assert_ne!(pattern(27, 2, Pipes::NonRbPlus { pipes_log2: 4 }).unwrap(), pattern(27, 2, Pipes::RbPlus { group: 10 }).unwrap());
    }

    /// Terms of every mode and element size at every pipe input: pinned counts, and the exact
    /// list at the old core's 16 pipes.
    #[test]
    fn divergence_is_named_and_pinned() {
        let names = |sw: u32, el: u32, pipes: Pipes| -> Vec<String> { high_terms(sw, el, pipes).unwrap().iter().map(|h| h.name()).collect() };
        // The exact list at 16 pipes (non-RB+).
        let p16 = Pipes::NonRbPlus { pipes_log2: 4 };
        let mut found: Vec<(u32, u32, Vec<String>)> = Vec::new();
        for sw in MAPPED_MODES {
            for el in 0..5 {
                let n = names(sw, el, p16);
                if !n.is_empty() {
                    found.push((sw, 1 << el, n));
                }
            }
        }
        for (sw, bytes, terms) in &found {
            println!("DIVERGES from the old core at 16 pipes: mode {sw}, {bytes}-byte elements: address bits {}", terms.join(" "));
        }
        let want: Vec<(u32, u32, Vec<String>)> = DIVERGENCE_AT_16_PIPES.iter().map(|&(s, b, ts)| (s, b, ts.iter().map(|t| t.to_string()).collect())).collect();
        assert_eq!(found, want);
        // Counts of (mode, element) pairs with a difference, per non-RB+ pipes_log2 0..=6 and
        // per RB+ group 0..=14.
        let nonrb: Vec<usize> = (0..=6).map(|g| MAPPED_MODES.iter().flat_map(|&sw| (0..5).map(move |el| (sw, el))).filter(|&(sw, el)| !names(sw, el, Pipes::NonRbPlus { pipes_log2: g }).is_empty()).count()).collect();
        assert_eq!(nonrb, vec![0, 0, 0, 10, 14, 28, 30]);
        let rb: Vec<usize> = (0..15).map(|g| MAPPED_MODES.iter().flat_map(|&sw| (0..5).map(move |el| (sw, el))).filter(|&(sw, el)| !names(sw, el, Pipes::RbPlus { group: g }).is_empty()).count()).collect();
        assert_eq!(rb, vec![10, 10, 10, 20, 10, 20, 20, 20, 20, 30, 20, 30, 30, 30, 30]);
        // The modes that never differ at any pipe input: all non-XOR modes and S_T, D_T.
        for sw in [1u32, 2, 5, 6, 9, 10, 17, 18] {
            for el in 0..5 {
                for g in 0..=6 {
                    assert!(names(sw, el, Pipes::NonRbPlus { pipes_log2: g }).is_empty(), "mode {sw}");
                }
            }
        }
        println!("DIVERGENCE counts of (mode, elem) pairs: non-RB+ pipes_log2 0..=6 {nonrb:?}; RB+ groups 0..=14 {rb:?}");
    }

    /// The old core's address against the native one, for every element of every mip and slice
    /// of the mapped modes at the old core's own pipe guess. Equal where the pattern has no
    /// term above the block; elsewhere they differ by exactly the high terms.
    #[test]
    fn byte_test_against_the_old_core() {
        let pl = tiling::pipes_log2();
        let pipes = Pipes::NonRbPlus { pipes_log2: pl };
        let mut compared = 0u64;
        let mut equal_combos = 0;
        let mut differing_combos = 0;
        let mut differing_elems = 0u64;
        let mut layout_diverged = 0;
        for sw in MAPPED_MODES {
            for el in 0..5u32 {
                let named = !high_terms(sw, el, pipes).unwrap().is_empty();
                let mut any_diff = false;
                for (fmt, block, w, h, levels, slices) in [(FMT_BY_LOG2[el as usize], false, 300u32, 200u32, 9u32, 2u32), (FMT_BY_LOG2[el as usize], false, 512, 512, 10, 1), (FMT_BY_LOG2[el as usize], false, 64, 64, 7, 1)]
                    .into_iter()
                    .chain((el == 3).then_some((FMT_BC8, true, 512, 512, 10, 1)))
                    .chain((el == 4).then_some((FMT_BC16, true, 512, 256, 10, 1)))
                {
                    let old = tiling::layout(sw, el, w, h, levels, block).unwrap();
                    let new = NativeLayout::new_evidence(&desc(sw, fmt, w, h, levels), pipes).unwrap();
                    if !same_layout(&old, &new) {
                        // Named layout divergence: the 256 B tail holds one mip, not two. It may
                        // only show in the 256 B modes with several levels.
                        assert!(LAYOUT_DIVERGENCE_256B.contains(&sw) && levels > 1, "mode {sw} {w}x{h} x{levels}: unnamed layout difference");
                        layout_diverged += 1;
                        continue;
                    }
                    assert_eq!((old.block_w, old.block_h, old.block_log2, old.slice_size), (new.block_w, new.block_h, new.block_log2, new.slice_size));
                    assert_eq!(old.mips.len(), new.mips.len());
                    for mip in 0..old.mips.len() {
                        let (om, nm) = (&old.mips[mip], &new.mips[mip]);
                        assert_eq!((om.width, om.height, om.pitch, om.padded_height, om.offset, om.tail), (nm.width, nm.height, nm.pitch, nm.padded_height, nm.offset, nm.tail));
                        for slice in 0..slices {
                            for y in 0..nm.height {
                                for x in 0..nm.width {
                                    let (o, n, l) = (old.offset(mip, slice, x, y), new.offset(mip, slice, x, y), new.legacy_offset(mip, slice, x, y));
                                    compared += 1;
                                    // The old rule, kept natively for the other pipe inputs, is the old core's.
                                    assert_eq!(l, o, "legacy rule sw {sw} el {el} mip {mip} ({x},{y})");
                                    // The native address differs by exactly the dropped terms.
                                    // The old core has no slice XOR: it is the other named difference (slice 1 and up).
                                    let zx = new.slice_xor(slice);
                                    assert_eq!(n ^ o, (new.high_xor(mip, x, y) ^ zx) as u64, "sw {sw} el {el} mip {mip} ({x},{y})");
                                    if n != o && zx == 0 {
                                        any_diff = true;
                                        differing_elems += 1;
                                        assert!(named, "mode {sw} elem {el}: differs but no high term is named");
                                        // Only past the first block, in a non-tail mip.
                                        assert!(nm.tail.is_none() && (x >= new.block_w || y >= new.block_h), "mode {sw} elem {el} mip {mip} ({x},{y})");
                                    }
                                }
                            }
                        }
                    }
                }
                if named {
                    assert!(any_diff, "mode {sw} elem {el}: named differences never showed");
                    differing_combos += 1;
                } else {
                    assert!(!any_diff);
                    equal_combos += 1;
                }
            }
        }
        println!("BYTE TEST at {} pipes: {compared} elements compared, {equal_combos} (mode, element) pairs equal everywhere, {differing_combos} pairs differ ({differing_elems} elements), {layout_diverged} 256 B multi-mip layouts differ (tail rule)", 1 << pl);
        assert!(layout_diverged >= 10);
        if pl == 4 {
            assert_eq!(differing_combos, DIVERGENCE_AT_16_PIPES.len());
        }
        assert_eq!(equal_combos + differing_combos, 70);
    }

    /// First-block coordinates agree at every pipe input and both tables (the rules only part
    /// beyond a block), against the legacy rule (itself checked against the old core above).
    #[test]
    fn block_local_coordinates_agree_at_every_pipe_input() {
        let mut inputs: Vec<Pipes> = (0..=6).map(|g| Pipes::NonRbPlus { pipes_log2: g }).collect();
        inputs.extend((0..15).map(|group| Pipes::RbPlus { group }));
        let mut checked = 0u64;
        for pipes in inputs {
            for sw in MAPPED_MODES {
                for el in 0..5usize {
                    let l = NativeLayout::new_evidence(&desc(sw, FMT_BY_LOG2[el], 1024, 1024, 1), pipes).unwrap();
                    for y in 0..l.block_h {
                        for x in 0..l.block_w {
                            assert_eq!(l.offset(0, 0, x, y), l.legacy_offset(0, 0, x, y), "{pipes:?} mode {sw} elem {el} ({x},{y})");
                            checked += 1;
                        }
                    }
                    // A whole block is a bijection onto its element slots.
                    let mut seen = vec![false; 1usize << (l.block_log2 - el as u32)];
                    for y in 0..l.block_h {
                        for x in 0..l.block_w {
                            let o = l.offset(0, 0, x, y) as usize;
                            assert_eq!(o % (1 << el), 0);
                            assert!(o < 1 << l.block_log2 && !std::mem::replace(&mut seen[o >> el], true), "{pipes:?} mode {sw} elem {el}");
                        }
                    }
                }
            }
        }
        println!("BLOCK-LOCAL: {checked} coordinates agree at 7 non-RB+ and 15 RB+ pipe inputs");
    }

    /// Where a beyond-block coordinate is named as different, the native address stays a
    /// bijection over the whole surface (no two elements share a byte slot).
    #[test]
    fn native_addresses_are_a_bijection_over_the_surface() {
        for pipes in [Pipes::NonRbPlus { pipes_log2: 4 }, Pipes::NonRbPlus { pipes_log2: 6 }, Pipes::RbPlus { group: 10 }, Pipes::RbPlus { group: 14 }] {
            for sw in [9u32, 21, 22, 24, 25, 26, 27] {
                for el in 0..5usize {
                    let l = NativeLayout::new_evidence(&desc(sw, FMT_BY_LOG2[el], 512, 384, 1), pipes).unwrap();
                    let m = &l.mips[0];
                    let mut seen = vec![false; (l.slice_size >> el) as usize];
                    for y in 0..m.height {
                        for x in 0..m.width {
                            let o = l.offset(0, 0, x, y) as usize;
                            assert!(!std::mem::replace(&mut seen[o >> el], true), "{pipes:?} mode {sw} elem {el} ({x},{y}) collides");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn whole_mip_detile_matches_old_core_where_rules_agree_and_per_element_elsewhere() {
        let pl = tiling::pipes_log2();
        let pipes = Pipes::NonRbPlus { pipes_log2: pl };
        let (mut same, mut elsewhere) = (0, 0);
        for sw in MAPPED_MODES {
            for el in 0..5usize {
                let block = el >= 3 && sw % 2 == 1; // some BCn too
                let (fmt, w, h) = if block { (if el == 3 { FMT_BC8 } else { FMT_BC16 }, 700u32, 520u32) } else { (FMT_BY_LOG2[el], 300, 200) };
                let old = tiling::layout(sw, el as u32, w, h, 9, block).unwrap();
                let new = NativeLayout::new_evidence(&desc(sw, fmt, w, h, 9), pipes).unwrap();
                // 256 B modes: a different mip layout (named); the old core is compared on the
                // other modes.
                let layout_differs = !same_layout(&old, &new);
                assert!(!layout_differs || LAYOUT_DIVERGENCE_256B.contains(&sw), "mode {sw}: unnamed layout difference");
                let size = new.size(2) as usize;
                let full = noise(size, sw as usize * 5 + el);
                let agree = high_terms(sw, el as u32, pipes).unwrap().is_empty();
                for (mip, slice, cut) in (0..new.mips.len()).flat_map(|m| [(m, 0u32, size), (m, 1, size), (m, 1, size * 3 / 5 + 7)]) {
                    let src = &full[..cut];
                    let got = new.detile_mip(src, mip, slice);
                    // Per element through the native address (the reference definition).
                    let m = &new.mips[mip];
                    let e = 1usize << el;
                    let mut want = vec![0u8; got.len()];
                    for y in 0..m.height {
                        for x in 0..m.width {
                            let o = new.offset(mip, slice, x, y) as usize;
                            let d = (y as usize * m.width as usize + x as usize) * e;
                            if o + e <= src.len() {
                                want[d..d + e].copy_from_slice(&src[o..o + e]);
                            }
                        }
                    }
                    assert_eq!(got, want, "mode {sw} elem {el} mip {mip} slice {slice} cut {cut}");
                    if layout_differs || new.slice_xor(slice) != 0 {
                        // The old core has no slice XOR (a named difference of its own: `slice_xor`).
                        continue;
                    }
                    let mut old_out = Vec::new();
                    old.detile(src, mip, slice, &mut old_out);
                    if agree {
                        assert!(old_out == got, "old core and native detile differ: mode {sw} elem {el} mip {mip}");
                        same += 1;
                    } else if cut == size && (0..m.height).any(|y| (0..m.width).any(|x| new.high_xor(mip, x, y) != 0)) {
                        assert!(old_out != got, "mode {sw} elem {el} mip {mip}: expected the named difference");
                        elsewhere += 1;
                    }
                }
            }
        }
        println!("DETILE vs old core: {same} mips byte-identical, {elsewhere} mips differ as named");
        assert!(same > 100 && elsewhere > 0);
    }

    #[test]
    fn round_trip_every_mode_element_size_and_pipe_input() {
        let mut inputs = vec![Pipes::NonRbPlus { pipes_log2: 4 }, Pipes::NonRbPlus { pipes_log2: 5 }, Pipes::NonRbPlus { pipes_log2: 6 }, Pipes::RbPlus { group: 0 }, Pipes::RbPlus { group: 10 }, Pipes::RbPlus { group: 14 }];
        inputs.push(Pipes::NonRbPlus { pipes_log2: 0 });
        let mut mips_done = 0;
        for pipes in inputs {
            for sw in MAPPED_MODES {
                // 4-, 8- and 16-byte elements, texel and BCn (BC1 8 bytes, BC7 16 bytes).
                for fmt in [56u16, 64, 77, FMT_BC8, FMT_BC16, 1, 14] {
                    for (w, h, levels) in [(300u32, 200u32, 9u32), (517, 129, 1), (256, 256, 5)] {
                        let l = NativeLayout::new_evidence(&desc(sw, fmt, w, h, levels), pipes).unwrap();
                        let slices = 2u32;
                        let mut tiled = vec![0u8; l.size(slices) as usize];
                        let mut originals = Vec::new();
                        for slice in 0..slices {
                            for mip in 0..l.mips.len() {
                                let m = &l.mips[mip];
                                let lin = noise(m.width as usize * m.height as usize * (1usize << l.elem_log2), mip * 7 + slice as usize);
                                l.tile_mip(&lin, mip, slice, &mut tiled).unwrap();
                                originals.push((mip, slice, lin));
                            }
                        }
                        // Every mip, and then again after all others are written: no overlap.
                        for (mip, slice, lin) in &originals {
                            assert_eq!(&l.detile_mip(&tiled, *mip, *slice), lin, "{pipes:?} mode {sw} fmt {fmt} {w}x{h} mip {mip} slice {slice}");
                            mips_done += 1;
                        }
                        // A buffer one slice short refuses by name.
                        if levels == 1 {
                            let m = &l.mips[0];
                            let lin = vec![1u8; m.width as usize * m.height as usize * (1usize << l.elem_log2)];
                            let mut short = vec![0u8; l.size(1) as usize];
                            assert_eq!(l.tile_mip(&lin, 0, 1, &mut short), Err(Refusal::BufferShort));
                        }
                    }
                }
            }
        }
        println!("ROUND TRIP: {mips_done} mips tiled and detiled back byte for byte");
        assert!(mips_done > 1000);
    }

    /// A 10_10_10_2 surface (T# 44 to 49: the 2-bit channel in the least significant bits, no Vulkan format) is detiled with each 32-bit
    /// element rotated right by two bits into the `A2B10G10R10` form, in every layout the upload takes (linear, tiled with mip tails, a
    /// thick volume); `tile_mip` takes it back to the guest's bytes; the device kernels' words carry the rotate bit for it. Every other layout of the
    /// same element size (2_10_10_10 and R8G8B8A8, which Vulkan formats hold as they lie) detiles exactly as before.
    #[test]
    fn a_10_10_10_2_surface_is_detiled_rotated_and_tiled_back_as_the_guest_holds_it() {
        let rot = |b: &[u8]| -> Vec<u8> { b.chunks_exact(4).flat_map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]).rotate_right(2).to_le_bytes()).collect() };
        // Which T# formats carry the repack, whatever the number kind; the same element size elsewhere does not.
        for (fmt, want) in [(44u16, true), (45, true), (46, true), (47, true), (48, true), (49, true), (50, false), (51, false), (54, false), (56, false), (36, false), (62, false)] {
            let l = NativeLayout::for_game(&SurfaceDesc { sw_mode: 9, format: fmt, width: 8, height: 8, levels: 1, slices: 1, linear_pitch: None }).unwrap();
            assert_eq!(l.repack, want, "format {fmt}");
        }
        for (sw, levels) in [(0u32, 1u32), (9, 3), (27, 1), (24, 4)] {
            let mk = |fmt: u16| {
                let mut d = desc(sw, fmt, 45, 21, levels);
                d.linear_pitch = (sw == 0).then_some(64);
                NativeLayout::for_game(&d).unwrap()
            };
            let (plain, packed) = (mk(50), mk(44));
            assert_eq!((plain.slice_size, plain.mips.len()), (packed.slice_size, packed.mips.len()), "sw {sw}");
            // Guest memory, written through the plain layout; the repacked layout reads each element rotated.
            let mut tiled = vec![0u8; plain.slice_size as usize];
            let lin: Vec<Vec<u8>> = plain.mips.iter().enumerate().map(|(i, m)| noise((m.width * m.height * 4) as usize, 9 + i)).collect();
            for (i, l) in lin.iter().enumerate() {
                plain.tile_mip(l, i, 0, &mut tiled).unwrap();
            }
            for (i, l) in lin.iter().enumerate() {
                assert_eq!(plain.detile_mip(&tiled, i, 0), *l, "sw {sw} mip {i}: unchanged for a layout Vulkan holds as it lies");
                let got = packed.detile_mip(&tiled, i, 0);
                assert_eq!(got, rot(l), "sw {sw} mip {i}");
                assert_ne!(got, *l);
                // Back: the repacked texels tiled into a fresh guest buffer are the guest's own bytes at every element.
                let mut back = vec![0u8; tiled.len()];
                packed.tile_mip(&got, i, 0, &mut back).unwrap();
                let mut want = vec![0u8; tiled.len()];
                plain.tile_mip(l, i, 0, &mut want).unwrap();
                assert_eq!(back, want, "sw {sw} mip {i} round trip");
            }
            // The kernels' words: the repacked layout carries the rotate bit (the device twin of the rotation above), the plain one does not.
            let rot_bit = rdna::kernels::DETILE_NATIVE_ROTATE;
            let (pw, lw) = (packed.device_words(0, 0, 0, packed.slice_size).expect("repacked words"), plain.device_words(0, 0, 0, plain.slice_size).expect("plain words"));
            assert_eq!(pw[6] & rot_bit, rot_bit, "sw {sw}");
            assert_eq!(lw[6] & rot_bit, 0, "sw {sw}");
            assert_eq!(pw[6] & !rot_bit, lw[6], "sw {sw}: the rotate bit is the only difference");
            assert_eq!(&pw[..6], &lw[..6]);
            assert_eq!(&pw[7..], &lw[7..]);
        }
        // A thick volume (64 KiB S, one level).
        let vol = |fmt: u16| NativeLayout::for_game_3d(&SurfaceDesc { sw_mode: 9, format: fmt, width: 20, height: 12, levels: 1, slices: 5, linear_pitch: None }).unwrap();
        let (plain, packed) = (vol(54), vol(48));
        assert!(packed.repack && !plain.repack);
        let guest = noise(plain.slice_size as usize, 77);
        let n = 20 * 12 * 5 * 4;
        let (mut a, mut b) = (vec![0u8; n], vec![0u8; n]);
        plain.detile_volume_into(&guest, &mut a);
        packed.detile_volume_into(&guest, &mut b);
        assert_eq!(b, rot(&a));
        let (pw, lw) = (packed.device_words(0, 0, 0, packed.slice_size).unwrap(), plain.device_words(0, 0, 0, plain.slice_size).unwrap());
        assert_eq!(pw[6], lw[6] | rdna::kernels::DETILE_NATIVE_ROTATE);
        assert_eq!(lw[6] & rdna::kernels::DETILE_NATIVE_ROTATE, 0);
    }

    #[test]
    fn linear_surface_rows() {
        let mut d = desc(0, 56, 100, 10, 1);
        d.linear_pitch = Some(128);
        let l = NativeLayout::new(&d, Pipes::Unproven).unwrap();
        assert_eq!(l.size(1), 128 * 10 * 4);
        assert_eq!(l.offset(0, 0, 3, 2), (2 * 128 + 3) * 4);
        assert_eq!(l.offset(0, 1, 0, 0), 128 * 10 * 4);
        let lin = noise(100 * 10 * 4, 3);
        let mut tiled = vec![0u8; l.size(1) as usize];
        l.tile_mip(&lin, 0, 0, &mut tiled).unwrap();
        assert_eq!(l.detile_mip(&tiled, 0, 0), lin);
        assert_eq!(&tiled[(128 * 4)..(128 * 4 + 4)], &lin[100 * 4..100 * 4 + 4]);
    }

    #[test]
    fn tail_mips_stay_inside_the_first_block() {
        // Tail coordinates are below the block size, so the full-coordinate rule is the in-block
        // one there: no difference in any tail mip, even in a mode with high terms.
        let pipes = Pipes::NonRbPlus { pipes_log2: 6 };
        for sw in [21u32, 24, 25, 27] {
            for el in 0..5usize {
                let l = NativeLayout::new_evidence(&desc(sw, FMT_BY_LOG2[el], 1024, 1024, 11), pipes).unwrap();
                let mut tails = 0;
                for (mip, m) in l.mips.iter().enumerate() {
                    if m.tail.is_some() {
                        tails += 1;
                        for y in 0..m.height {
                            for x in 0..m.width {
                                assert_eq!(l.offset(mip, 0, x, y), l.legacy_offset(mip, 0, x, y));
                                assert!(l.offset(mip, 0, x, y) < 1 << l.block_log2);
                            }
                        }
                    }
                }
                assert!(tails > 0, "mode {sw} elem {el}");
            }
        }
    }

    /// The 256 B chain this file had before addrlib's micro-tiled rule (one mip at most in the tail block), rebuilt from its own text so the new loop
    /// can be compared with it: the slice size and, per mip, (offset, in the tail block, pitch in elements). Its tail mip sits at tail coordinates
    /// (0, 0) (`m = max_in_tail - 1 - 0 = 0`, so `mip_off = 0`), which are the mip's own.
    fn one_in_tail_256b(el: u32, w0: u32, h0: u32, levels: u32) -> (u64, Vec<(u64, bool, u32)>) {
        let (lw, lh) = thin_block(8, el);
        let (bw, bh) = (1u32 << lw, 1u32 << lh);
        let (tail_w, tail_h) = (bw >> 1, bh);
        let mut first_tail = levels;
        let mut sizes = vec![0u64; levels as usize];
        let mut chain = 0u64;
        let mut out: Vec<(u64, bool, u32)> = Vec::new();
        for i in 0..levels {
            let (w, h) = (shift_ceil(w0.max(1), i), shift_ceil(h0.max(1), i));
            if w <= tail_w && h <= tail_h && levels - i <= 1 {
                first_tail = i;
                chain += 256;
                break;
            }
            let (pitch, ph) = (w.next_multiple_of(bw), h.next_multiple_of(bh));
            sizes[i as usize] = (pitch as u64 * ph as u64) << el;
            chain += sizes[i as usize];
            out.push((0, false, pitch));
        }
        let mut offset = if first_tail != levels { 256 } else { 0 };
        for i in (0..first_tail).rev() {
            out[i as usize].0 = offset;
            offset += sizes[i as usize];
        }
        for _ in first_tail..levels {
            out.push((0, true, tail_w));
        }
        (chain, out)
    }

    /// addrlib `Gfx10Lib::ComputeSurfaceInfoMicroTiled` (PAL gfx10addrlib.cpp, `IsBlock256b` modes 1 and 2): no mip tail, every mip its own blocks, smallest mip
    /// at offset 0. The expected values are written from the source text, per mip: `pitch = PowTwoAlign(mipWidth, blockWidth)`, `height =
    /// PowTwoAlign(mipHeight, blockHeight)`, `offset` = the sum of the sizes of the smaller mips, `sliceSize` = the sum of all. And the same chain
    /// as the layout this file had (one mip at most in the tail block): the same slice size, the same mip offsets and the same address of every
    /// element of every mip, at every level count from 1 to 9 and every element size, texel and BCn. Cost: none per frame (a layout is built once
    /// per surface and kept).
    #[test]
    fn micro_tiled_256b_chain_is_addrlibs_and_equals_the_old_one_in_tail_offsets() {
        let (mut layouts, mut elements) = (0u32, 0u64);
        for sw in [1u32, 2] {
            for fmt in [1u16, 14, 56, 64, 77, FMT_BC8, FMT_BC16] {
                let (el, block) = format_elem(fmt).unwrap();
                let elems = |t: u32| if block { t.div_ceil(4) } else { t };
                let (lw, lh) = thin_block(8, el);
                let (bw, bh) = (1u32 << lw, 1u32 << lh);
                for &(w0, h0) in &[(300u32, 200u32), (64, 64), (17, 5), (1, 1), (33, 129)] {
                    let chain = 32 - w0.max(h0).leading_zeros();
                    for levels in 1..=9u32.min(chain) {
                        let why = format!("mode {sw} fmt {fmt} {w0}x{h0} levels {levels}");
                        let l = NativeLayout::for_game(&desc(sw, fmt, w0, h0, levels)).unwrap_or_else(|e| panic!("{why}: {e}"));
                        assert_eq!(l.mips.len() as u32, levels, "{why}");
                        // The source's loop, from the largest mip down: every mip's aligned size, then each mip's offset is the sum of the smaller ones.
                        let aligned: Vec<(u32, u32)> = (0..levels).map(|i| (shift_ceil(elems(w0).max(1), i).next_multiple_of(bw), shift_ceil(elems(h0).max(1), i).next_multiple_of(bh))).collect();
                        let size = |i: usize| (aligned[i].0 as u64 * aligned[i].1 as u64) << el;
                        assert_eq!(l.slice_size, (0..levels as usize).map(size).sum::<u64>(), "{why}: sliceSize");
                        for i in 0..levels as usize {
                            let m = &l.mips[i];
                            assert_eq!((m.pitch, m.padded_height), aligned[i], "{why} mip {i}: pitch and height are aligned to the block");
                            assert_eq!(m.offset, (i + 1..levels as usize).map(size).sum::<u64>(), "{why} mip {i}: smallest mip at offset 0");
                            assert!(m.tail.is_none(), "{why} mip {i}: no mip tail (firstMipIdInTail = numMipLevels)");
                            assert_eq!(l.level_bytes(i as u32), Some((m.offset, size(i))), "{why} mip {i}");
                        }
                        assert_eq!(l.mips[levels as usize - 1].offset, 0, "{why}");
                        // The old chain: the same slice size and offsets, and the address of every element.
                        let (old_size, old) = one_in_tail_256b(el, elems(w0), elems(h0), levels);
                        assert_eq!(l.slice_size, old_size, "{why}");
                        for (i, &(old_off, in_tail, old_pitch)) in old.iter().enumerate() {
                            let m = &l.mips[i];
                            assert_eq!(m.offset, old_off, "{why} mip {i}");
                            // The old tail mip (one block, laid at the start) is the new last mip: the same block.
                            if in_tail {
                                assert_eq!((size(i), m.offset), (256, 0), "{why} mip {i}");
                            }
                            let pitch_blocks = (old_pitch / bw).max(1) as u64;
                            for y in 0..m.height {
                                for x in 0..m.width {
                                    let want = old_off + ((((y >> lh) as u64 * pitch_blocks + (x >> lw) as u64) << 8) + (l.xs[x as usize] ^ l.ys[y as usize]) as u64);
                                    assert_eq!(l.offset(i, 0, x, y), want, "{why} mip {i} ({x},{y})");
                                    elements += 1;
                                }
                            }
                        }
                        // Tile every mip, then detile every mip: no mip overwrites another.
                        let mut tiled = vec![0u8; l.size(1) as usize];
                        let lin: Vec<Vec<u8>> = (0..l.mips.len()).map(|i| noise(l.mips[i].width as usize * l.mips[i].height as usize * (1usize << el), i * 5 + sw as usize)).collect();
                        for (i, d) in lin.iter().enumerate() {
                            l.tile_mip(d, i, 0, &mut tiled).unwrap();
                        }
                        for (i, d) in lin.iter().enumerate() {
                            assert_eq!(&l.detile_mip(&tiled, i, 0), d, "{why} mip {i}: round trip");
                        }
                        layouts += 1;
                    }
                }
            }
        }
        println!("MICRO TILED 256 B: {layouts} chains equal the one-in-tail chain and addrlib's loop, {elements} element addresses compared");
        assert!(layouts > 400 && elements > 1_000_000);
    }

    /// The case that must change nothing, pinned: the 256 B layouts of every (mode, element size, BCn) at six shapes and every address of them are
    /// the ones the file gave before the micro-tiled loop (FNV-1a of the size, each mip's logical size and offset, and every element's address,
    /// taken from the previous code).
    const PINNED_256B: [(u32, u16, usize, u64); 84] = [
        (1, 1, 0, 0x6049126a122605c3), (1, 1, 1, 0x280daf6d3404afed), (1, 1, 2, 0xb5e5a8178886c59c), (1, 1, 3, 0xe240ffcc4969c1ab), (1, 1, 4, 0x0ebba5f1bb4c34ad), (1, 1, 5, 0xca46dcc2720f1584),
        (1, 14, 0, 0x1c55b3194e94a07a), (1, 14, 1, 0xa9d0f76e023c4ef8), (1, 14, 2, 0xeceec25bf4ab9ef7), (1, 14, 3, 0xe240ffcc4969c1ab), (1, 14, 4, 0x5891e56961455e96), (1, 14, 5, 0xaeb2e3e25fa36f49),
        (1, 56, 0, 0x90e7870060ac0a35), (1, 56, 1, 0x519990ce5f94cb3e), (1, 56, 2, 0xe47b9468600e364a), (1, 56, 3, 0xe240ffcc4969c1ab), (1, 56, 4, 0x78457f04a5ba6e40), (1, 56, 5, 0x593cea05fb0f4922),
        (1, 64, 0, 0xbd9afcb9da3524c3), (1, 64, 1, 0xd07c98686f599772), (1, 64, 2, 0xef8218b43c39ccac), (1, 64, 3, 0xe240ffcc4969c1ab), (1, 64, 4, 0xe79c9a2dc015915c), (1, 64, 5, 0x393e43edda945c39),
        (1, 77, 0, 0xca41c381e79ab765), (1, 77, 1, 0x6237d5b7cf4120c7), (1, 77, 2, 0x80b2c5e99058fa93), (1, 77, 3, 0xe240ffcc4969c1ab), (1, 77, 4, 0x21655debfb1f0eb4), (1, 77, 5, 0x2d4b72e0a069f39c),
        (1, 170, 0, 0xae773751528c7d32), (1, 170, 1, 0x23dfeafd45a4e410), (1, 170, 2, 0xf665622202593346), (1, 170, 3, 0xe240ffcc4969c1ab), (1, 170, 4, 0x516c654c88196e44), (1, 170, 5, 0xde0461408a3d3a92),
        (1, 182, 0, 0x39df3809511d4727), (1, 182, 1, 0xf1fa934c183d065c), (1, 182, 2, 0xbe9c02a64ffb7903), (1, 182, 3, 0xe240ffcc4969c1ab), (1, 182, 4, 0x06d24d2bf7f44e8d), (1, 182, 5, 0xac7b84e82f30cc65),
        (2, 1, 0, 0x2c97efa0a30c0ad3), (2, 1, 1, 0xc8baa705f7796fed), (2, 1, 2, 0x033d19b89a3157cc), (2, 1, 3, 0xe240ffcc4969c1ab), (2, 1, 4, 0x13496547e42128ad), (2, 1, 5, 0xd11db85d1cba0454),
        (2, 14, 0, 0x1c55b3194e94a07a), (2, 14, 1, 0xa9d0f76e023c4ef8), (2, 14, 2, 0xeceec25bf4ab9ef7), (2, 14, 3, 0xe240ffcc4969c1ab), (2, 14, 4, 0x5891e56961455e96), (2, 14, 5, 0xaeb2e3e25fa36f49),
        (2, 56, 0, 0x90e7870060ac0a35), (2, 56, 1, 0x519990ce5f94cb3e), (2, 56, 2, 0xe47b9468600e364a), (2, 56, 3, 0xe240ffcc4969c1ab), (2, 56, 4, 0x78457f04a5ba6e40), (2, 56, 5, 0x593cea05fb0f4922),
        (2, 64, 0, 0xca7b8c20eeef7883), (2, 64, 1, 0x0598dc95687e1ab2), (2, 64, 2, 0x5b54efadd29a4a6c), (2, 64, 3, 0xe240ffcc4969c1ab), (2, 64, 4, 0x5e8eb0bf3ec21b5c), (2, 64, 5, 0x79da721306ba5839),
        (2, 77, 0, 0x6bac06404606c955), (2, 77, 1, 0x643eeac4bbd6b0c7), (2, 77, 2, 0x30cb51f26e7712c3), (2, 77, 3, 0xe240ffcc4969c1ab), (2, 77, 4, 0x0b783af9193380b4), (2, 77, 5, 0x9bef0fa3ad2f966c),
        (2, 170, 0, 0xc5cc0de4705f5ab2), (2, 170, 1, 0xc43b6837f3e187d0), (2, 170, 2, 0x15a27889179ff9c6), (2, 170, 3, 0xe240ffcc4969c1ab), (2, 170, 4, 0x873aa88ddc992844), (2, 170, 5, 0x6027f2023af51652),
        (2, 182, 0, 0x5851f6615e839707), (2, 182, 1, 0xb4c78cc43f0fdc7c), (2, 182, 2, 0x267bea5ca80b91e3), (2, 182, 3, 0xe240ffcc4969c1ab), (2, 182, 4, 0x88075c7526dcae8d), (2, 182, 5, 0xd309dfbc4dab6935),
    ];

    #[test]
    fn the_256b_layouts_are_byte_identical_to_the_ones_before_the_micro_tiled_loop() {
        let mut at = 0;
        for sw in [1u32, 2] {
            for fmt in [1u16, 14, 56, 64, 77, FMT_BC8, FMT_BC16] {
                for (k, &(w, h, lv)) in SHAPES_256B.iter().enumerate() {
                    let l = NativeLayout::for_game(&desc(sw, fmt, w, h, lv)).unwrap();
                    assert_eq!(PINNED_256B[at], (sw, fmt, k, fingerprint_addr(&l)), "mode {sw} fmt {fmt} shape {k}");
                    at += 1;
                }
            }
        }
        assert_eq!(at, PINNED_256B.len());
    }

    /// The case that must change nothing, pinned (G391): the game-record cases (modes 24 at 1 to 8 B and 27 at 1 to 16 B), 1920x1080 with six levels,
    /// lay out as they did before the pipe input took every mode (FNV-1a of the sizes, each mip's geometry and tail, and a strided grid of
    /// addresses of every mip, taken from the previous code), and still equal the game's own records (`lifted_game_cases_match_the_game_record_terms_over_several_blocks`).
    const PINNED_GAME_RECORD_LAYOUTS: [(u32, u32, u64); 9] = [
        (24, 0, 0xb2164aee0f794c55),
        (24, 1, 0x2ac434a144078420),
        (24, 2, 0x43445f964fcc5c48),
        (24, 3, 0x5869ac85c54584e7),
        (27, 0, 0x5cd59d665abddb33),
        (27, 1, 0xb67597b95c334dcc),
        (27, 2, 0xaa37e337dd612400),
        (27, 3, 0x1ba070e582860467),
        (27, 4, 0xe2174db327c0ef9a),
    ];

    #[test]
    fn the_game_record_layouts_are_byte_identical_to_the_ones_before_every_mode_took_the_chip_wide_input() {
        let mut seen = 0;
        for sw in [24u32, 27] {
            for el in 0..5u32 {
                if !game_record_proven(sw, el) {
                    continue;
                }
                let l = NativeLayout::for_game(&desc(sw, FMT_BY_LOG2[el as usize], 1920, 1080, 6)).unwrap();
                assert_eq!(PINNED_GAME_RECORD_LAYOUTS[seen], (sw, el, fingerprint(&l)), "mode {sw} elem {el}");
                // The explicit input the records name gives the same layout.
                assert_eq!(fingerprint(&NativeLayout::new(&desc(sw, FMT_BY_LOG2[el as usize], 1920, 1080, 6), GAME_PIPES).unwrap()), fingerprint(&l));
                seen += 1;
            }
        }
        assert_eq!(seen, 9);
    }

    /// addrlib `ComputeOffsetFromSwizzlePattern` evaluated on its own: address bit i is the parity of `x & mask_x[i]` and `y & mask_y[i]` over the
    /// FULL coordinates (the third and fourth fields are slice and sample, none here).
    fn addrlib_in_block(p: &[u64; 20], block_log2: u32, x: u32, y: u32) -> u64 {
        let mut off = 0u64;
        for (i, &b) in p.iter().take(block_log2 as usize).enumerate() {
            let (mx, my) = ((b & 0xFFFF) as u32, ((b >> 16) & 0xFFFF) as u32);
            if ((mx & x).count_ones() + (my & y).count_ones()) & 1 != 0 {
                off |= 1 << i;
            }
        }
        off
    }

    /// Every XOR swizzle mode with a pattern table (17, 18, 21, 22, 24 to 27) at every element size builds under `for_game`, with one mip and with
    /// a chain, texel and BCn, at the one chip-wide pipe input: the same layout as the explicit `GAME_PIPES`, and the address of an element is
    /// addrlib's full-coordinate rule in the block named by the block row and column (the two refusals that stood here, `detile_pipes_unproven`
    /// for a case without a game record and `detile_xor_unproven` for a pattern bit above the block, are gone).
    #[test]
    fn every_xor_mode_and_element_size_builds_at_the_chip_wide_input() {
        let mut built = 0;
        for sw in MAPPED_MODES.into_iter().filter(|&m| is_xor(m)) {
            for fmt in [1u16, 14, 56, 64, 77, FMT_BC8, FMT_BC16] {
                let (el, _) = format_elem(fmt).unwrap();
                let p = pattern(sw, el, GAME_PIPES).unwrap();
                let bl = block_log2(sw).unwrap();
                for (w, h, lv) in [(1920u32, 1080u32, 6u32), (300, 200, 9), (517, 129, 1)] {
                    let why = format!("mode {sw} fmt {fmt} {w}x{h} x{lv}");
                    let d = desc(sw, fmt, w, h, lv);
                    let l = NativeLayout::for_game(&d).unwrap_or_else(|e| panic!("{why}: {e}"));
                    assert_eq!(fingerprint(&l), fingerprint(&NativeLayout::new(&d, GAME_PIPES).unwrap()), "{why}");
                    for (i, m) in l.mips.iter().enumerate().filter(|(_, m)| m.tail.is_none()) {
                        let (lw, lh) = (l.block_w.trailing_zeros(), l.block_h.trailing_zeros());
                        let pitch_blocks = (m.pitch / l.block_w) as u64;
                        for y in (0..m.height).step_by(7).chain([m.height - 1]) {
                            for x in (0..m.width).step_by(5).chain([m.width - 1]) {
                                let want = m.offset + ((((y >> lh) as u64 * pitch_blocks + (x >> lw) as u64) << bl) + addrlib_in_block(&p, bl, x, y));
                                assert_eq!(l.offset(i, 0, x, y), want, "{why} mip {i} ({x},{y})");
                            }
                        }
                    }
                    built += 1;
                }
            }
        }
        println!("XOR MODES AT THE CHIP-WIDE INPUT: {built} layouts built and equal to addrlib's rule");
        assert_eq!(built, 8 * 7 * 3);
    }

    /// The old refusals lifted for every pipe input and mode: `new` lays out every mapped mode at every non-RB+ and RB+ input, with one mip and
    /// several (256 B modes included), however many pattern bits lie above the block. The cases the old core's in-block rule gets wrong
    /// (`DIVERGENCE_AT_16_PIPES`) are laid out by the full-coordinate rule: an element beyond the first block is not where the old rule puts it.
    #[test]
    fn no_pipe_input_or_xor_term_refuses_a_mapped_mode_any_longer() {
        let mut inputs: Vec<Pipes> = (0..=6).map(|g| Pipes::NonRbPlus { pipes_log2: g }).collect();
        inputs.extend((0..15).map(|group| Pipes::RbPlus { group }));
        let mut built = 0;
        for pipes in inputs {
            for sw in MAPPED_MODES {
                for el in 0..5usize {
                    for levels in [1u32, 3, 6] {
                        let r = NativeLayout::new(&desc(sw, FMT_BY_LOG2[el], 1024, 1024, levels), pipes);
                        assert!(r.is_ok(), "{pipes:?} mode {sw} elem {el} levels {levels}: {:?}", r.err());
                        built += 1;
                    }
                }
            }
        }
        assert_eq!(built, 22 * 14 * 5 * 3);
        for &(sw, bytes, _) in DIVERGENCE_AT_16_PIPES {
            let el = bytes.trailing_zeros() as usize;
            let l = NativeLayout::for_game(&desc(sw, FMT_BY_LOG2[el], 1024, 1024, 3)).unwrap();
            let m = &l.mips[0];
            assert!((0..m.height).any(|y| (0..m.width).any(|x| l.offset(0, 0, x, y) != l.legacy_offset(0, 0, x, y))), "mode {sw} {bytes} B: the full coordinates are used");
        }
        // The input is still an input: 32 pipes is another table, so another layout than the chip's.
        let d = desc(27, 64, 512, 512, 1);
        assert_ne!(fingerprint(&NativeLayout::new(&d, Pipes::NonRbPlus { pipes_log2: 5 }).unwrap()), fingerprint(&NativeLayout::for_game(&d).unwrap()));
    }

    /// The game's records, read from the game binary at eboot+0x2783780 (record = 0xd4 bytes;
    /// header byte 0 = mode, byte 4 = log2 element bytes; x list at +0x3a, y list at +0x60).
    /// (record index, mode, elem_log2, x direct mask, x left terms (shift, mask), y direct mask,
    /// y left terms). All right-shift lists are empty. A term sets `offset ^= (v << shift) & mask`;
    /// the direct mask sets `offset ^= v & direct`. Decoded with the Python copy of
    /// `self_file.rs::to_elf` of RE-ADDRLIB-PASS.md; no sample list (empty) in these records.
    type Terms = &'static [(u32, u32)];
    const GAME_RECORDS: &[(u32, u32, u32, u32, Terms, u32, Terms)] = &[
        // mode 27 (64K R_X, 1xaa): records 25..29
        (25, 27, 0, 0x7, &[(3, 0x40), (4, 0x400), (5, 0x300), (6, 0x800), (7, 0x2000), (8, 0x8000)], 0x0, &[(2, 0x8), (3, 0xa0), (4, 0x10), (5, 0xf00), (6, 0x1000), (7, 0x4000)]),
        (26, 27, 1, 0x0, &[(1, 0xe), (4, 0x480), (5, 0x300), (6, 0x800), (7, 0x2000), (8, 0x8000)], 0x0, &[(4, 0x70), (5, 0xf00), (8, 0x5000)]),
        (27, 27, 2, 0x0, &[(2, 0xc), (4, 0x400), (5, 0x380), (6, 0x800), (9, 0xa000)], 0x0, &[(4, 0x70), (5, 0xf00), (8, 0x4000), (9, 0x1000)]),
        (28, 27, 3, 0x0, &[(3, 0x8), (4, 0x460), (5, 0x300), (6, 0x800), (9, 0x8000), (10, 0x2000)], 0x0, &[(4, 0x10), (5, 0xf00), (6, 0x80), (10, 0x5000)]),
        (29, 27, 4, 0x0, &[(4, 0x410), (5, 0x340), (6, 0x800), (11, 0xa000)], 0x0, &[(5, 0xf20), (6, 0x80), (10, 0x1000), (11, 0x4000)]),
        // mode 24 (64K Z_X, 1xaa): records 65..68
        (65, 24, 0, 0x1, &[(1, 0x4), (2, 0x10), (3, 0x40), (4, 0x400), (5, 0x300), (6, 0x800), (7, 0x2000), (8, 0x8000)], 0x0, &[(1, 0x2), (2, 0x8), (3, 0xa0), (5, 0xf00), (6, 0x1000), (7, 0x4000)]),
        (66, 24, 1, 0x0, &[(1, 0x2), (2, 0x8), (3, 0x20), (4, 0x480), (5, 0x300), (6, 0x800), (7, 0x2000), (8, 0x8000)], 0x0, &[(2, 0x4), (3, 0x10), (4, 0x40), (5, 0xf00), (8, 0x5000)]),
        (67, 24, 2, 0x0, &[(2, 0x4), (3, 0x10), (4, 0x440), (5, 0x300), (6, 0x800), (9, 0xa000)], 0x0, &[(3, 0x8), (4, 0x20), (5, 0xf80), (8, 0x4000), (9, 0x1000)]),
        (68, 24, 3, 0x0, &[(3, 0x8), (4, 0x420), (5, 0x380), (6, 0x800), (9, 0x8000), (10, 0x2000)], 0x0, &[(4, 0x10), (5, 0xf40), (10, 0x5000)]),
    ];

    fn decode_list(direct: u32, left: Terms, v: u32) -> u32 {
        left.iter().fold(v & direct, |o, &(s, m)| o ^ ((v << s) & m))
    }

    /// Every lifted (mode, element) case: the native address equals the game's own record terms
    /// over several 64 KiB blocks in x and in y (in-block offset and block index).
    /// `level_bytes` sizes every level of a mip chain inside the slice: the levels outside the tail do not overlap each other or
    /// the tail block at the start of the slice, the tail levels are that block, and a chain of one level is the whole slice.
    #[test]
    fn level_bytes_are_the_guest_bytes_of_each_level_of_the_slice() {
        let &(_, sw, el, ..) = GAME_RECORDS.first().unwrap();
        let l = NativeLayout::for_game(&desc(sw, FMT_BY_LOG2[el as usize], 1920, 1080, 6)).unwrap();
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for (i, m) in l.mips.iter().enumerate() {
            let (off, len) = l.level_bytes(i as u32).unwrap();
            assert!(off + len <= l.slice_size, "level {i} lies inside the slice");
            if m.tail.is_some() {
                assert_eq!((off, len), (0, 1u64 << l.block_log2), "a tail level is the tail block");
            } else {
                spans.push((off, off + len));
            }
        }
        spans.sort_unstable();
        assert!(spans.windows(2).all(|w| w[0].1 <= w[1].0), "levels outside the tail do not overlap: {spans:?}");
        assert!(l.level_bytes(l.mips.len() as u32).is_none(), "a level past the chain has no size");
        let one = NativeLayout::for_game(&desc(sw, FMT_BY_LOG2[el as usize], 1920, 1080, 1)).unwrap();
        assert_eq!(one.level_bytes(0), Some((0, one.slice_size)));
    }

    #[test]
    fn lifted_game_cases_match_the_game_record_terms_over_several_blocks() {
        let mut checked = 0u64;
        for &(rec, sw, el, xd, xl, yd, yl) in GAME_RECORDS {
            assert!(game_record_proven(sw, el), "record {rec}");
            let probe = NativeLayout::for_game(&desc(sw, FMT_BY_LOG2[el as usize], 64, 64, 1)).unwrap();
            let (bw, bh) = (probe.block_w, probe.block_h);
            assert_eq!(1u64 << probe.block_log2, 65536, "record {rec}");
            // 3 blocks wide, 3 blocks high (and a ragged edge).
            let (w, h) = (bw * 3 + 5, bh * 3 + 3);
            let l = NativeLayout::for_game(&desc(sw, FMT_BY_LOG2[el as usize], w, h, 1)).unwrap();
            let m = &l.mips[0];
            let pitch_blocks = (m.pitch / bw) as u64;
            let want = |x: u32, y: u32| -> u64 {
                let inner = (decode_list(xd, xl, x) ^ decode_list(yd, yl, y)) as u64 & 0xffff;
                (((y / bh) as u64 * pitch_blocks + (x / bw) as u64) << 16) + inner
            };
            // Every x along row 0 and every y along column 0 (x or y varies alone), plus a strided
            // grid of both coordinates beyond the first block.
            for x in 0..w {
                assert_eq!(l.offset(0, 0, x, 0), want(x, 0), "record {rec} x {x}");
                checked += 1;
            }
            for y in 0..h {
                assert_eq!(l.offset(0, 0, 0, y), want(0, y), "record {rec} y {y}");
                checked += 1;
            }
            for y in (0..h).step_by(5) {
                for x in (0..w).step_by(3) {
                    assert_eq!(l.offset(0, 0, x, y), want(x, y), "record {rec} ({x},{y})");
                    checked += 1;
                }
            }
            // The coordinates above the block are really used (not the old core's block-only rule)
            // exactly where the divergence table names the case.
            let named = DIVERGENCE_AT_16_PIPES.iter().any(|&(s, b, _)| s == sw && b == 1 << el);
            let differs = (0..h).any(|y| (0..w).any(|x| l.high_xor(0, x, y) != 0));
            assert_eq!(named, differs, "record {rec}");
            // Tiling round trip on the lifted layout.
            let lin = noise(m.width as usize * m.height as usize * (1usize << el), rec as usize);
            let mut tiled = vec![0u8; l.size(1) as usize];
            l.tile_mip(&lin, 0, 0, &mut tiled).unwrap();
            assert_eq!(l.detile_mip(&tiled, 0, 0), lin, "record {rec} round trip");
        }
        println!("GAME RECORDS: {} records, {checked} addresses equal the game's own term lists", GAME_RECORDS.len());
    }

    /// One pipe input for the whole chip (`game_pipes`): the same `GAME_PIPES` for every mode and element size, so no (mode, element size) refuses
    /// as `detile_pipes_unproven` on the console path; the game's nine records are the cases `game_record_proven` names, and every other XOR case with
    /// a pattern table is the one the census counts (`pipes_chip_wide`, 31 cases), never refuses.
    #[test]
    fn the_chip_has_one_pipe_input_and_the_census_counts_the_cases_without_a_game_record() {
        assert_eq!(GAME_PIPES, Pipes::NonRbPlus { pipes_log2: 4 });
        let (mut wide, mut recorded) = (Vec::new(), Vec::new());
        for sw in 0..32u32 {
            for el in 0..8u32 {
                assert_eq!(game_pipes(sw, el), GAME_PIPES, "mode {sw} elem {el}");
                let table = tables(sw).is_some();
                match pattern(sw, el, game_pipes(sw, el)) {
                    Ok(_) => assert!(table && el <= 4, "mode {sw} elem {el}"),
                    Err(e) => assert_eq!(e, if !table { Refusal::SwizzleModeNotOnChip } else { Refusal::FormatUnmapped }, "mode {sw} elem {el}"),
                }
                assert_eq!(has_layout(sw), sw == 0 || table, "mode {sw}");
                if game_record_proven(sw, el) {
                    recorded.push((sw, el));
                }
                if pipes_chip_wide(sw, el) {
                    wide.push((sw, el));
                    // A counted case builds: no refusal for the pipe input, the full-coordinate rule or the slice terms.
                    assert!(NativeLayout::for_game(&desc(sw, FMT_BY_LOG2[el as usize], 512, 512, 3)).is_ok(), "mode {sw} elem {el}");
                }
            }
        }
        // The game's records (RE-ADDRLIB-PASS section 4): mode 27 at 1 to 16 B and mode 24 at 1 to 8 B.
        let mut want: Vec<(u32, u32)> = GAME_RECORDS.iter().map(|r| (r.1, r.2)).collect();
        want.sort();
        assert_eq!(recorded, want);
        assert_eq!(recorded.len(), 9);
        // Counted: every XOR mode with a table at every size of 1 to 16 B that no record covers: 8 modes x 5 sizes - 9 records.
        assert_eq!(wide.len(), 8 * 5 - 9);
        for &(sw, el) in &wide {
            assert!(is_xor(sw) && tables(sw).is_some() && !game_record_proven(sw, el) && el <= 4, "mode {sw} elem {el}");
        }
        for sw in [17u32, 18, 21, 22, 25, 26] {
            assert!((0..5).all(|el| wide.contains(&(sw, el))), "mode {sw}");
        }
        assert!(wide.contains(&(24, 4)) && !wide.contains(&(24, 3)) && !wide.contains(&(27, 4)));
        // Not counted: a mode that is not XOR (it ignores the input), linear, an unmapped mode, and a size past the tables.
        for sw in [0u32, 1, 2, 5, 6, 9, 10, 3, 16, 19, 20, 23, 28, 31] {
            assert!((0..8).all(|el| !pipes_chip_wide(sw, el)), "mode {sw}");
        }
        assert!(!pipes_chip_wide(25, 5));
        // An explicit input that names none still refuses by name (only `new` takes one).
        assert_eq!(NativeLayout::new(&desc(25, 56, 64, 64, 1), Pipes::Unproven).unwrap_err().name(), "detile_pipes_unproven");
        // A mode with no table, an unknown format and a pipe index past the tables keep their own names.
        assert_eq!(NativeLayout::for_game(&desc(23, 56, 64, 64, 1)).unwrap_err().name(), "swizzle_mode_not_on_chip");
        assert_eq!(NativeLayout::for_game(&desc(25, 72, 64, 64, 1)).unwrap_err().name(), "detile_format_unmapped");
        assert_eq!(NativeLayout::new(&desc(25, 56, 64, 64, 1), Pipes::NonRbPlus { pipes_log2: 7 }).unwrap_err().name(), "detile_pipe_index_unmapped");
    }

    /// The cases without a record of their own detile and tile back byte for byte through `for_game`: modes 17, 18, 21, 22, 25, 26 at every element
    /// size, one mip and a chain, an array of slices (the slice terms of their patterns) and a ragged edge.
    #[test]
    fn xor_cases_without_a_record_round_trip_through_for_game() {
        let mut mips_done = 0;
        for sw in [17u32, 18, 21, 22, 25, 26] {
            for el in 0..5usize {
                for (w, h, levels, slices) in [(300u32, 200u32, 6u32, 3u32), (517, 129, 1, 2)] {
                    let mut d = desc(sw, FMT_BY_LOG2[el], w, h, levels);
                    d.slices = slices;
                    let l = NativeLayout::for_game(&d).unwrap_or_else(|e| panic!("mode {sw} elem {el}: {e}"));
                    let mut tiled = vec![0u8; l.size(slices) as usize];
                    let mut originals = Vec::new();
                    for z in 0..slices {
                        for mip in 0..l.mips.len() {
                            let m = &l.mips[mip];
                            let lin = noise(m.width as usize * m.height as usize * (1usize << el), mip * 7 + z as usize + sw as usize);
                            l.tile_mip(&lin, mip, z, &mut tiled).unwrap();
                            originals.push((mip, z, lin));
                        }
                    }
                    for (mip, z, lin) in &originals {
                        assert_eq!(&l.detile_mip(&tiled, *mip, *z), lin, "mode {sw} elem {el} {w}x{h} mip {mip} slice {z}");
                        mips_done += 1;
                    }
                }
            }
        }
        println!("XOR WITHOUT A RECORD: {mips_done} mips round trip");
        assert!(mips_done > 200);
    }

    /// The game's own slice rule (RE-ADDRLIB-PASS section 4): slice bit 0 to address bit 11, 1 to 10, 2 to 9, 3 to 8, no other
    /// slice bit takes part, and nothing outside the 4 KiB block it names changes.
    fn game_slice_xor(z: u32) -> u32 {
        ((z & 1) << 11) | ((z >> 1 & 1) << 10) | ((z >> 2 & 1) << 9) | ((z >> 3 & 1) << 8)
    }

    #[test]
    fn the_slice_xor_of_the_game_records_is_the_pattern_third_field() {
        for &(rec, sw, el, ..) in GAME_RECORDS {
            let mut d = desc(sw, FMT_BY_LOG2[el as usize], 512, 512, 1);
            let one = NativeLayout::for_game(&d).unwrap();
            for slices in [2u32, 6, 17, 64] {
                d.slices = slices;
                let l = NativeLayout::for_game(&d).unwrap_or_else(|e| panic!("record {rec} slices {slices}: {e}"));
                assert_eq!(l.slice_size, one.slice_size, "the XOR stays in the block: record {rec}");
                for z in 0..slices {
                    // Bits above bit 3 of the slice index take no part (the pattern has four slice bits).
                    assert_eq!(l.slice_xor(z), game_slice_xor(z & 15), "record {rec} slice {z}");
                    for (x, y) in [(0u32, 0u32), (5, 9), (130, 77), (511, 300)] {
                        assert_eq!(l.offset(0, z, x, y), z as u64 * l.slice_size + (one.offset(0, 0, x, y) ^ game_slice_xor(z & 15) as u64), "record {rec} slice {z} ({x},{y})");
                    }
                }
            }
        }
        // A mode with no slice bits in its pattern is laid out as before: a slice only moves the start.
        let mut d = desc(9, 56, 300, 200, 1);
        d.slices = 5;
        let l = NativeLayout::new(&d, Pipes::Unproven).unwrap();
        assert_eq!(l.slice_xor(3), 0);
    }

    #[test]
    fn an_array_of_the_game_modes_detiles_each_slice_through_its_own_bits_and_round_trips() {
        for &(rec, sw, el, ..) in GAME_RECORDS {
            let mut d = desc(sw, FMT_BY_LOG2[el as usize], 200, 130, 1);
            d.slices = 5;
            let l = NativeLayout::for_game(&d).unwrap();
            let lin: Vec<Vec<u8>> = (0..5).map(|z| noise(l.mips[0].width as usize * l.mips[0].height as usize * (1 << el), z as usize * 7 + rec as usize)).collect();
            let mut tiled = vec![0u8; l.size(5) as usize];
            for z in 0..5 {
                l.tile_mip(&lin[z as usize], 0, z, &mut tiled).unwrap();
            }
            for z in 0..5u32 {
                assert_eq!(l.detile_mip(&tiled, 0, z), lin[z as usize], "record {rec} slice {z} whole array");
                // The slice's own bytes alone (the upload reads each layer's range): the same texels.
                let own = &tiled[(z as u64 * l.slice_size) as usize..((z as u64 + 1) * l.slice_size) as usize];
                let mut got = vec![0u8; lin[z as usize].len()];
                l.detile_mip_of_slice_into(own, 0, z, &mut got);
                assert_eq!(got, lin[z as usize], "record {rec} slice {z} own bytes");
            }
            // Slice 1 differs from slice 0's addressing: a layout without the XOR would not read it back.
            assert_ne!(l.offset(0, 1, 3, 3) - l.slice_size, l.offset(0, 0, 3, 3));
        }
    }

    #[test]
    fn a_pattern_with_a_sample_field_still_refuses_as_the_slice_xor() {
        // No 1xaa table has one; the refusal stays named for a pattern that would.
        for &(_, sw, el, ..) in GAME_RECORDS {
            let p = pattern(sw, el, GAME_PIPES).unwrap();
            assert!(p.iter().all(|b| b >> 48 == 0), "mode {sw} elem {el}");
        }
        assert_eq!(Refusal::SliceXorUnmodeled.name(), "detile_slice_xor_unmodeled");
    }

    #[test]
    fn multi_mip_256b_builds_through_the_game_path() {
        for sw in LAYOUT_DIVERGENCE_256B {
            for fmt in [56u16, 64, FMT_BC16] {
                // Several mips: laid out (it was `detile_tail_rule_unproven`), smallest first from offset 0.
                let many = NativeLayout::for_game(&desc(*sw, fmt, 300, 200, 9)).unwrap();
                assert_eq!(many.mips.len(), 9);
                assert_eq!(many.mips[8].offset, 0);
                assert!(many.mips.windows(2).all(|w| w[0].offset > w[1].offset));
                // One mip: unchanged (no pipe input needed for a non-XOR mode).
                let one = NativeLayout::for_game(&desc(*sw, fmt, 300, 200, 1)).unwrap();
                let lin = noise(one.mips[0].width as usize * one.mips[0].height as usize * (1usize << one.elem_log2), 5);
                let mut tiled = vec![0u8; one.size(1) as usize];
                one.tile_mip(&lin, 0, 0, &mut tiled).unwrap();
                assert_eq!(one.detile_mip(&tiled, 0, 0), lin);
                assert_eq!(fingerprint_addr(&NativeLayout::new(&desc(*sw, fmt, 300, 200, 1), Pipes::Unproven).unwrap()), fingerprint_addr(&one));
            }
        }
    }

    #[test]
    fn identical_case_still_detiles_publicly() {
        // Mode 25 (64K S_X), 4-byte elements, 16 pipes: no bit above the block, identical to the old core.
        let p16 = Pipes::NonRbPlus { pipes_log2: 4 };
        let l = NativeLayout::new(&desc(25, 56, 300, 200, 6), p16).unwrap();
        let old = tiling::layout(25, 2, 300, 200, 6, false).unwrap();
        let full = noise(l.size(1) as usize, 11);
        for mip in 0..l.mips.len() {
            let mut old_out = Vec::new();
            old.detile(&full, mip, 0, &mut old_out);
            assert_eq!(l.detile_mip(&full, mip, 0), old_out, "mip {mip}");
        }
        // And a 64K non-XOR mode with no pipe count at all.
        let l = NativeLayout::new(&desc(9, 64, 300, 200, 4), Pipes::Unproven).unwrap();
        let lin = noise(l.mips[0].width as usize * l.mips[0].height as usize * 8, 2);
        let mut tiled = vec![0u8; l.size(1) as usize];
        l.tile_mip(&lin, 0, 0, &mut tiled).unwrap();
        assert_eq!(l.detile_mip(&tiled, 0, 0), lin);
    }
    /// R16 (coverage rows ctx 96, 109, 1059; desc 33, 35, 38 to 41; mem 87 to 121): what every value of the 5-bit swizzle mode field
    /// (T# word 3 [24:20], DB_Z_INFO and DB_STENCIL_INFO SW_MODE [8:4], CB_COLOR*_ATTRIB3 COLOR_SW_MODE [18:14]) does through the
    /// console's own layout path, at every element size. The expected answer is derived from the sources, not read back from the code:
    /// a mode has a pattern table only if Mesa's `gfx10SwizzlePattern.h` (the generated `swizzle_tables.rs`) holds one for it and its
    /// block size is fixed (modes 28 and 31, VAR_Z_X and VAR_R_X, have RB+ tables only and a block size that is chip configuration, not
    /// in any source held for the console); a mode that depends on the pipe count (16 to 27, addrlib `IsXor`) is built at every element size
    /// at the chip's one pipe input (`game_pipes`; the game's records of modes 24 and 27 prove it). Cost: none per frame (pure address math, run once
    /// per image spec; the table walk below is test-only).
    #[test]
    fn r16_every_value_of_the_swizzle_mode_field_is_handled_or_refused_by_name() {
        // Modes with a pattern table in the generated Mesa tables (non-RB+ and RB+): AddrSwizzleMode names from addrtypes.h.
        const WITH_TABLE: [(u32, &str); 14] = [
            (1, "ADDR_SW_256B_S"),
            (2, "ADDR_SW_256B_D"),
            (5, "ADDR_SW_4KB_S"),
            (6, "ADDR_SW_4KB_D"),
            (9, "ADDR_SW_64KB_S"),
            (10, "ADDR_SW_64KB_D"),
            (17, "ADDR_SW_64KB_S_T"),
            (18, "ADDR_SW_64KB_D_T"),
            (21, "ADDR_SW_4KB_S_X"),
            (22, "ADDR_SW_4KB_D_X"),
            (24, "ADDR_SW_64KB_Z_X"),
            (25, "ADDR_SW_64KB_S_X"),
            (26, "ADDR_SW_64KB_D_X"),
            (27, "ADDR_SW_64KB_R_X"),
        ];
        for sw in 0..32u32 {
            let table = WITH_TABLE.iter().any(|&(m, _)| m == sw);
            assert_eq!(tables(sw).is_some(), table, "mode {sw}: a pattern table exists exactly for the 14 modes");
            assert_eq!(MAPPED_MODES.contains(&sw), table, "mode {sw}");
            // addrtypes.h: 256 B = 1..=3, 4 KiB = 4..=7 and 20..=23, 64 KiB = 8..=11, 16..=19 and 24..=27; 12..=15 are reserved and
            // 28..=31 are the variable-size block (VAR_Z_X, two reserved, VAR_R_X): no fixed block size, so no layout.
            assert_eq!(block_log2(sw).is_some(), (1..=11).contains(&sw) || (16..=27).contains(&sw), "mode {sw}");
        }
        // Mode 0 (linear): the T# gives no pitch (the pitch rows are refused at the decode); with one the layout is built.
        for el in 0..5usize {
            let mut d = desc(0, FMT_BY_LOG2[el], 100, 10, 1);
            assert_eq!(NativeLayout::for_game(&d).unwrap_err(), Refusal::LinearPitchMissing, "linear elem {el}");
            d.linear_pitch = Some(99);
            assert_eq!(NativeLayout::for_game(&d).unwrap_err(), Refusal::LinearPitchShort, "linear elem {el}");
            d.linear_pitch = Some(100);
            let l = NativeLayout::for_game(&d).unwrap();
            assert!(l.linear && l.slice_size == 100 * 10 << el, "linear elem {el}");
            d.levels = 2;
            assert_eq!(NativeLayout::for_game(&d).unwrap_err(), Refusal::LinearLevels, "linear elem {el}");
        }
        for sw in 1..32u32 {
            for el in 0..5usize {
                let one = NativeLayout::for_game(&desc(sw, FMT_BY_LOG2[el], 512, 512, 1));
                let many = NativeLayout::for_game(&desc(sw, FMT_BY_LOG2[el], 512, 512, 6));
                let table = tables(sw).is_some();
                let why = format!("mode {sw} elem {el}");
                if !table {
                    // 3, 4, 7, 8, 11, 12..=16, 19, 20, 23 and 28..=31: no pattern table, so no layout.
                    assert_eq!(one.unwrap_err().name(), "swizzle_mode_not_on_chip", "{why}");
                    assert_eq!(many.unwrap_err().name(), "swizzle_mode_not_on_chip", "{why}");
                } else {
                    // 1, 2, 5, 6, 9, 10 (no pipe input) and every XOR mode with a table (17, 18, 21, 22, 24 to 27) at every size: the console's one
                    // pipe input (`game_pipes`), the full-coordinate rule, and for the 256 B modes addrlib's micro-tiled chain.
                    let one = one.unwrap_or_else(|e| panic!("{why}: {e}"));
                    assert!(!one.linear && one.block_log2 == block_log2(sw).unwrap(), "{why}");
                    assert!(many.unwrap().mips.len() > 1, "{why}");
                }
            }
        }
        // The game's own address library (RE-ADDRLIB-PASS section 1) supports modes 0, 1, 2, 5, 9, 17, 24 and 27 only; of those the
        // record is lifted for 24 and 27: nothing else is.
        for sw in 0..32u32 {
            for el in 0..5u32 {
                assert_eq!(game_record_proven(sw, el), (sw == 27) || (sw == 24 && el <= 3), "mode {sw} elem {el}");
            }
        }
    }

    /// R16 (mem 119): an element size that is not 1, 2, 4, 8 or 16 bytes, an unknown format, and a size past the 16 B tables.
    #[test]
    fn r16_element_sizes_outside_the_tables_are_refused_by_name() {
        for f in [72u16, 74, 9999, 0] {
            assert_eq!(NativeLayout::for_game(&desc(27, f, 64, 64, 1)).unwrap_err().name(), "detile_format_unmapped", "format {f}");
        }
        // The pattern tables hold five element sizes (log2 0 to 4).
        assert_eq!(pattern(9, 5, Pipes::Unproven).unwrap_err().name(), "detile_format_unmapped");
        for el in 0..5u32 {
            assert!(pattern(9, el, Pipes::Unproven).is_ok(), "elem {el}");
        }
    }

    /// R16 (mem 120, 121): the mip rule of a 256 B mode (addrlib's micro-tiled chain, no tail) and the above-block XOR terms are laid out, and a
    /// pattern that carries a sample field stays refused as `detile_slice_xor_unmodeled`.
    #[test]
    fn r16_tail_xor_and_sample_rules_are_named() {
        let p16 = Pipes::NonRbPlus { pipes_log2: 4 };
        for sw in [1u32, 2] {
            for f in FMT_BY_LOG2 {
                let l = NativeLayout::new(&desc(sw, f, 300, 200, 4), p16).unwrap_or_else(|e| panic!("mode {sw} fmt {f}: {e}"));
                assert!(l.mips.iter().all(|m| m.tail.is_none()), "mode {sw} fmt {f}: no mip tail");
            }
        }
        // Mode 21 at 4 B has high terms at 16 pipes (DIVERGENCE_AT_16_PIPES): laid out by the full-coordinate rule.
        assert!(!high_terms(21, 2, p16).unwrap().is_empty());
        assert!(NativeLayout::new(&desc(21, 56, 512, 512, 1), p16).is_ok());
        // The sample field: no 1xaa row of the generated tables has one at the sizes the game uses, so the refusal is reached only
        // by a table that does; the rows that are built never carry it.
        for sw in MAPPED_MODES {
            for el in 0..5u32 {
                if let Ok(p) = pattern(sw, el, GAME_PIPES) {
                    assert!(p[..block_log2(sw).unwrap() as usize].iter().all(|b| b >> 48 == 0), "mode {sw} elem {el}");
                }
            }
        }
    }

    /// addrlib's `Lib::ComputeOffsetFromSwizzlePattern` over the four 16-bit fields of the pattern, written out bit by bit (the test oracle
    /// for the table-driven layouts).
    fn oracle(p: &[u64; 20], bits: u32, x: u32, y: u32, z: u32, s: u32) -> u32 {
        let par = |v: u32, m: u64, f: u32| (v & ((m >> (16 * f)) & 0xFFFF) as u32).count_ones() & 1;
        (0..bits).fold(0, |o, i| {
            let b = p[i as usize];
            o | ((par(x, b, 0) ^ par(y, b, 1) ^ par(z, b, 2) ^ par(s, b, 3)) << i)
        })
    }

    /// Rule: which swizzle modes the chip offers (`Gfx10Rsrc2dSwModeMask`, VAR modes need the RB+ block size). Every value of the 5-bit
    /// field and 32 up has a verdict: laid out, or `swizzle_mode_not_on_chip`; a pattern, a 2D layout and a volume layout agree.
    #[test]
    fn every_value_of_the_swizzle_mode_field_is_laid_out_or_not_on_chip() {
        const ON_CHIP: [u32; 15] = [0, 1, 2, 5, 6, 9, 10, 17, 18, 21, 22, 24, 25, 26, 27];
        const VOLUME: [u32; 8] = [5, 9, 17, 21, 24, 25, 26, 27];
        for sw in 0..64u32 {
            let on = ON_CHIP.contains(&sw);
            assert_eq!(on_chip_2d(sw), on, "mode {sw}");
            let mut d = desc(sw, 56, 64, 64, 1);
            d.linear_pitch = Some(64);
            match NativeLayout::for_game(&d) {
                Ok(_) => assert!(on, "mode {sw}"),
                Err(e) => {
                    assert!(!on, "mode {sw}: {e}");
                    assert_eq!(e.name(), "swizzle_mode_not_on_chip", "mode {sw}");
                }
            }
            if sw != 0 {
                assert_eq!(pattern(sw, 2, GAME_PIPES).is_ok(), on, "mode {sw}");
            }
            assert_eq!(volume_mode(sw), VOLUME.contains(&sw), "mode {sw}");
            assert_eq!(on_chip_3d(sw), sw == 0 || VOLUME.contains(&sw), "mode {sw}");
            let v = NativeLayout::for_game_3d(&SurfaceDesc { slices: 5, ..desc(sw, 56, 64, 64, 1) });
            match (volume_mode(sw), sw) {
                (true, _) => assert!(v.is_ok(), "volume mode {sw}"),
                (false, 0) => assert_eq!(v.unwrap_err(), Refusal::ThickUnmodeled),
                (false, _) => assert_eq!(v.unwrap_err().name(), "swizzle_mode_not_on_chip", "volume mode {sw}"),
            }
            // The VAR modes (28, 31) and the reserved ones have no fixed block, so no 2D layout and no multisampled one.
            if !on {
                assert_eq!(MsaaLayout::for_game(&desc(sw, 56, 64, 64, 1), 4).unwrap_err().name(), "swizzle_mode_not_on_chip", "mode {sw}");
            }
        }
    }

    /// Rule: volumes (`ComputeSurfaceInfoMacroTiled`, `ComputeSurfaceAddrFromCoordMacroTiled`): every volume mode at every element size takes the
    /// block of addrlib, a bijection of one block onto 2^block_log2 bytes, and the address of `oracle` (the pattern bit by bit, full
    /// coordinates), over coordinates that include the bits above the block.
    #[test]
    fn every_volume_mode_and_element_size_lays_out_by_the_addrlib_equation() {
        // Block log2 (w, h, d) by element size: `Block1K_3d` grown by `ComputeThickBlockDimension` (64 KiB: 2 bits each way; 4 KiB:
        // the 2 extra bits go to height and depth) and the thin 2D block (`ComputeThinBlockDimension`, one sample, depth 1).
        const THICK_64K: [(u32, u32, u32); 5] = [(6, 5, 5), (5, 5, 5), (5, 5, 4), (5, 4, 4), (4, 4, 4)];
        const THICK_4K: [(u32, u32, u32); 5] = [(4, 4, 4), (3, 4, 4), (3, 4, 3), (3, 3, 3), (2, 3, 3)];
        const THIN_64K: [(u32, u32, u32); 5] = [(8, 8, 0), (8, 7, 0), (7, 7, 0), (7, 6, 0), (6, 6, 0)];
        for sw in [5u32, 9, 17, 21, 24, 25, 26, 27] {
            for el in 0..5usize {
                let why = format!("mode {sw} elem {el}");
                let (block_bits, want) = match sw {
                    5 | 21 => (12, THICK_4K[el]),
                    24 | 27 => (16, THIN_64K[el]),
                    _ => (16, THICK_64K[el]),
                };
                assert_eq!(volume_block_log2(sw, el as u32), Some(want), "{why}");
                assert_eq!(want.0 + want.1 + want.2 + el as u32, block_bits, "{why}: the block holds exactly 2^block_log2 bytes");
                let (w, h, d) = (70u32, 45u32, 21u32);
                let l = NativeLayout::for_game_3d(&SurfaceDesc { sw_mode: sw, format: FMT_BY_LOG2[el], width: w, height: h, levels: 1, slices: d, linear_pitch: None }).unwrap_or_else(|e| panic!("{why}: {e}"));
                let t = l.thick.as_ref().unwrap();
                assert_eq!((l.block_w, l.block_h, t.block_d), (1 << want.0, 1 << want.1, 1 << want.2), "{why}");
                assert_eq!(l.block_log2, block_bits, "{why}");
                let p = {
                    let (_, _, nonrb, rb) = volume_tables(sw).unwrap();
                    row_pattern(nonrb, rb, is_xor(sw), el as u32, GAME_PIPES).unwrap()
                };
                // The pattern reaches exactly the block: one block's coordinates map onto 0..2^block_log2 once each.
                let mut seen = vec![false; 1 << (block_bits - el as u32)];
                for z in 0..t.block_d {
                    for y in 0..l.block_h {
                        for x in 0..l.block_w {
                            let o = oracle(&p, block_bits, x, y, z, 0) as usize;
                            assert_eq!(o & ((1 << el) - 1), 0, "{why}: an element starts on its own size");
                            assert!(!std::mem::replace(&mut seen[o >> el], true), "{why}: ({x},{y},{z}) collides");
                            assert_eq!(l.offset_3d(x, y, z), o as u64, "{why}: ({x},{y},{z})");
                        }
                    }
                }
                assert!(seen.iter().all(|&b| b), "{why}: every element slot of the block is used");
                // Coordinates of several blocks, above-block bits included.
                let m = &l.mips[0];
                let blocks_per_row = u64::from(m.pitch / l.block_w);
                let slab = u64::from(m.pitch) * u64::from(m.padded_height) * u64::from(t.block_d) << el;
                for z in (0..t.padded_depth).step_by(3) {
                    for y in (0..m.padded_height).step_by(5) {
                        for x in (0..m.pitch).step_by(7) {
                            let blk = (u64::from(y / l.block_h) * blocks_per_row + u64::from(x / l.block_w)) << block_bits;
                            let want = u64::from(z / t.block_d) * slab + blk + u64::from(oracle(&p, block_bits, x, y, z, 0));
                            assert_eq!(l.offset_3d(x, y, z), want, "{why}: ({x},{y},{z})");
                        }
                    }
                }
                assert_eq!(l.slice_size, u64::from(m.pitch) * u64::from(m.padded_height) * u64::from(t.padded_depth) << el, "{why}");
                // The volume reads back through its own addresses.
                let e = 1usize << el;
                let src = noise(l.slice_size as usize, sw as usize + el);
                let mut out = vec![0u8; w as usize * h as usize * d as usize * e];
                l.detile_volume_into(&src, &mut out);
                for (x, y, z) in [(0u32, 0u32, 0u32), (w - 1, h - 1, d - 1), (33, 17, 11), (69, 0, 20), (1, 44, 1)] {
                    let o = l.offset_3d(x, y, z) as usize;
                    let at = ((z as usize * h as usize + y as usize) * w as usize + x as usize) * e;
                    assert_eq!(out[at..at + e], src[o..o + e], "{why}: ({x},{y},{z})");
                }
            }
        }
    }

    /// Rule: a thin volume (Z_X 24, R_X 27: `HwlIsThick` is false) is `sliceSize * slice` apart 2D slices with the pattern's slice bits: it
    /// addresses exactly the element of the same 2D array layout (`for_game`), and the thick modes (5, 21) are no array (a thick slab differs).
    #[test]
    fn a_thin_volume_is_the_array_of_the_2d_layout() {
        for sw in [24u32, 27] {
            for el in 0..5usize {
                let d = SurfaceDesc { sw_mode: sw, format: FMT_BY_LOG2[el], width: 150, height: 90, levels: 1, slices: 9, linear_pitch: None };
                let vol = NativeLayout::for_game_3d(&d).unwrap();
                let arr = NativeLayout::for_game(&d).unwrap();
                assert_eq!(vol.thick.as_ref().unwrap().block_d, 1);
                assert_eq!(vol.slice_size, arr.size(9), "mode {sw} elem {el}");
                for z in 0..9 {
                    for (x, y) in [(0u32, 0u32), (149, 89), (77, 33), (128, 64), (3, 70)] {
                        assert_eq!(vol.offset_3d(x, y, z), arr.offset(0, z, x, y), "mode {sw} elem {el} ({x},{y},{z})");
                    }
                }
            }
        }
    }

    /// Must change nothing: the mode 9 volume (the one the game's volumes use) keeps its geometry and addresses through the generalised builder.
    #[test]
    fn the_mode_9_volume_is_what_it_was() {
        let l = NativeLayout::for_game_3d(&SurfaceDesc { sw_mode: 9, format: 56, width: 64, height: 64, levels: 1, slices: 32, linear_pitch: None }).unwrap();
        assert_eq!((l.block_w, l.block_h, l.thick.as_ref().unwrap().block_d, l.block_log2), (32, 32, 16, 16));
        assert_eq!(l.offset_3d(0, 0, 0), 0);
        assert_eq!(l.offset_3d(32, 0, 0), 0x1_0000);
        assert_eq!(l.offset_3d(0, 32, 0), 2 * 0x1_0000);
        assert_eq!(l.offset_3d(0, 0, 16), 64 * 64 * 16 * 4);
        // The 64 KiB S pattern has no bit above the block, and no pipe input is read.
        for el in 0..5u32 {
            let a = row_pattern(t::GFX10_SW_64K_S3_PATINFO, t::GFX10_SW_64K_S3_RBPLUS_PATINFO, false, el, GAME_PIPES).unwrap();
            let b = row_pattern(t::GFX10_SW_64K_S3_PATINFO, t::GFX10_SW_64K_S3_RBPLUS_PATINFO, false, el, Pipes::Unproven).unwrap();
            assert_eq!(a, b);
        }
    }

    /// addrlib's volume mip chain written out again from `ComputeSurfaceInfoMacroTiled` (the test oracle of `for_game_3d` with several levels):
    /// (per mip: pitch, padded height, macroBlockOffset, tail coordinates), the chain bytes of one slice and the first mip in the tail.
    #[allow(clippy::type_complexity)]
    fn addrlib_chain(sw: u32, el: u32, w0: u32, h0: u32, d0: u32, levels: u32) -> (Vec<(u32, u32, u64, Option<(u32, u32)>)>, u64, u32, u32) {
        let (block_log2, thick, ..) = volume_tables(sw).unwrap();
        let (lw, lh, ld) = volume_block_log2(sw, el).unwrap();
        let (bw, bh, bd) = (1u32 << lw, 1u32 << lh, 1u32 << ld);
        let blk = 1u64 << block_log2;
        // GetMipTailDim
        let (tw, th) = if thick {
            match block_log2 % 3 {
                0 => (bw, bh / 2),
                1 => (bw / 2, bh),
                _ => (bw, bh),
            }
        } else {
            (bw / 2, bh)
        };
        // GetMaxNumMipsInTail
        let mut eff = block_log2;
        if thick {
            eff -= (block_log2 - 8) / 3;
        }
        let max_tail = if eff <= 11 { 1 + (1 << (eff - 9)) } else { eff - 4 };
        let ceil = |v: u32, i: u32| (v.max(1) + (1 << i) - 1) >> i;
        let (mut first, mut chain) = (levels, 0u64);
        let mut slice_of = vec![0u64; levels as usize];
        let mut geom = vec![(0u32, 0u32); levels as usize];
        for i in 0..levels {
            let (mw, mh) = (ceil(w0, i), ceil(h0, i));
            if levels > 1 && mw <= tw && mh <= th && levels - i <= max_tail {
                first = i;
                chain += blk / bd as u64;
                break;
            }
            let (p, h) = (mw.next_multiple_of(bw), mh.next_multiple_of(bh));
            let sl = (p as u64 * h as u64) << el;
            slice_of[i as usize] = sl * bd as u64;
            chain += sl;
            geom[i as usize] = (p, h);
        }
        let mut out: Vec<(u32, u32, u64, Option<(u32, u32)>)> = vec![(0, 0, 0, None); levels as usize];
        let mut macro_off = if first != levels { blk } else { 0 };
        for i in (0..first).rev() {
            out[i as usize] = (geom[i as usize].0, geom[i as usize].1, macro_off, None);
            macro_off += slice_of[i as usize];
        }
        let (mut pitch, mut height) = (tw, th);
        let (e2, e3): ([(u32, u32); 5], [(u32, u32); 5]) = ([(16, 16), (16, 8), (8, 8), (8, 4), (4, 4)], [(8, 4), (4, 4), (4, 4), (4, 2), (2, 2)]);
        for i in first..levels {
            let m = max_tail - 1 - (i - first);
            let off = if m > 6 { 16 << m } else { m << 8 };
            let mut x = 0;
            let mut y = 0;
            for b in 0..6 {
                x |= ((off >> (9 + b + b)) & 1) << b;
                y |= ((off >> (8 + b + b)) & 1) << b;
            }
            if block_log2 & 1 != 0 {
                std::mem::swap(&mut x, &mut y);
                if el & 1 != 0 {
                    y = (y << 1) | (x & 1);
                    x >>= 1;
                }
            }
            let (ew, eh) = if thick { e3[el as usize] } else { e2[el as usize] };
            out[i as usize] = (pitch, height, 0, Some((x * ew, y * eh)));
            pitch = (pitch >> 1).max(ew);
            height = (height >> 1).max(eh);
        }
        (out, chain, first, bd)
    }

    /// Rule: a volume of several levels (`ComputeSurfaceInfoMacroTiled` with `numMipLevels > 1`, `ComputeSurfaceAddrFromCoordMacroTiled`):
    /// every volume mode at every element size and a spread of shapes lays out every mip. The chain, the mip offsets and the tail coordinates are
    /// the library's (`addrlib_chain`); each element's address is `sliceSize * sliceId + macroBlockOffset + block + pattern` of the full
    /// coordinates; the addresses of all elements of all mips are distinct and inside the volume; the packed mips round trip.
    #[test]
    fn a_volume_of_several_levels_lays_out_every_mip_by_the_addrlib_chain() {
        let shapes: [(u32, u32, u32, u32); 7] = [(64, 64, 64, 7), (70, 45, 21, 7), (8, 8, 8, 4), (1, 1, 1, 1), (33, 5, 40, 6), (16, 16, 130, 5), (130, 20, 3, 8)];
        for sw in [5u32, 9, 17, 21, 24, 25, 26, 27] {
            let (block_log2, ..) = volume_tables(sw).unwrap();
            let p_of = |el: u32| {
                let (_, _, nonrb, rb) = volume_tables(sw).unwrap();
                row_pattern(nonrb, rb, is_xor(sw), el, GAME_PIPES).unwrap()
            };
            for el in 0..5u32 {
                let p = p_of(el);
                for (w, h, d, levels) in shapes {
                    let why = format!("mode {sw} elem {el} {w}x{h}x{d} lv{levels}");
                    let l = NativeLayout::for_game_3d(&SurfaceDesc { sw_mode: sw, format: FMT_BY_LOG2[el as usize], width: w, height: h, levels, slices: d, linear_pitch: None }).unwrap_or_else(|e| panic!("{why}: {e}"));
                    let t = l.thick.as_ref().unwrap();
                    let (want, chain, first, bd) = addrlib_chain(sw, el, w, h, d, levels);
                    assert_eq!(t.chain_slice, chain, "{why}: sliceSize");
                    assert_eq!(l.slice_size, chain * u64::from(d.next_multiple_of(bd)), "{why}: surfSize");
                    assert_eq!(l.mips.len(), levels as usize, "{why}");
                    let tail_first = l.mips.iter().position(|m| m.tail.is_some()).unwrap_or(levels as usize) as u32;
                    assert_eq!(tail_first, first, "{why}: firstMipIdInTail");
                    for (i, (m, (pitch, ph, macro_off, tail))) in l.mips.iter().zip(&want).enumerate() {
                        assert_eq!((m.pitch, m.padded_height, m.offset, m.tail), (*pitch, *ph, *macro_off, *tail), "{why} mip {i}");
                        assert_eq!((m.texel_w, m.texel_h, t.mip_depth[i]), ((w >> i).max(1), (h >> i).max(1), (d >> i).max(1)), "{why} mip {i}: logical size");
                    }
                    // Every element of every mip: the library's address, distinct, inside the volume.
                    let mut seen = std::collections::HashSet::new();
                    let e = 1u64 << el;
                    for (i, m) in l.mips.iter().enumerate() {
                        let (tx, ty) = m.tail.unwrap_or((0, 0));
                        for z in 0..t.mip_depth[i] {
                            for y in 0..m.texel_h {
                                for x in 0..m.texel_w {
                                    let blkidx = u64::from(y / l.block_h) * u64::from(m.pitch / l.block_w) + u64::from(x / l.block_w);
                                    let want = u64::from(z / bd) * chain * u64::from(bd) + want[i].2 + (blkidx << block_log2) + u64::from(oracle(&p, block_log2, x + tx, y + ty, z, 0));
                                    let got = l.offset_3d_mip(i, x, y, z);
                                    assert_eq!(got, want, "{why} mip {i} ({x},{y},{z})");
                                    assert!(got + e <= l.slice_size, "{why} mip {i} ({x},{y},{z}): inside the volume");
                                    assert!(seen.insert(got), "{why} mip {i} ({x},{y},{z}): collides");
                                }
                            }
                        }
                        if m.tail.is_some() {
                            // A tail mip sits in the first block of its slab.
                            let z = t.mip_depth[i] - 1;
                            let slab = u64::from(z / bd) * chain * u64::from(bd);
                            let o = l.offset_3d_mip(i, m.texel_w - 1, m.texel_h - 1, z);
                            assert!(o >= slab && o < slab + (1 << block_log2), "{why} mip {i}: tail block");
                        }
                    }
                    // The packed mips round trip through the tiled bytes.
                    let mut tiled = vec![0u8; l.slice_size as usize];
                    for i in 0..levels as usize {
                        let m = &l.mips[i];
                        let n = m.texel_w as usize * m.texel_h as usize * t.mip_depth[i] as usize * (1 << el);
                        let packed = noise(n, i + sw as usize);
                        l.tile_volume_mip(&packed, i, &mut tiled).unwrap();
                        let mut back = vec![0u8; n];
                        l.detile_volume_mip_into(&tiled, i, &mut back);
                        assert_eq!(back, packed, "{why} mip {i}: round trip");
                    }
                    if (w * h * d) as usize * (1usize << el) > 1 {
                        assert_eq!(l.tile_volume_mip(&vec![0u8; (1 << el) as usize * (w * h * d) as usize], 0, &mut tiled[..1]).unwrap_err(), Refusal::BufferShort, "{why}");
                    }
                }
            }
        }
    }

    /// The numbers of a volume of several levels worked out by hand from the library's text: mode 9 (64 KiB S), 4-byte elements, 64x64x64 of 7
    /// levels. The block is 32x32x16 and `GetMipTailDim` halves its width (16 % 3 = 1); `GetMaxNumMipsInTail` is 14 - 4 = 10; the chain
    /// ends at mip 2 (16x16, 5 levels left): 64x64x16 and 32x32x16 slabs of 4 and 1 blocks around the one tail block of the slab.
    #[test]
    fn the_hand_worked_volume_chain_of_mode_9() {
        let l = NativeLayout::for_game_3d(&SurfaceDesc { sw_mode: 9, format: 56, width: 64, height: 64, levels: 7, slices: 64, linear_pitch: None }).unwrap();
        let t = l.thick.as_ref().unwrap();
        assert_eq!((l.block_w, l.block_h, t.block_d), (32, 32, 16));
        assert_eq!(t.chain_slice, 16384 + 4096 + 4096);
        assert_eq!(l.slice_size, 24576 * 64);
        assert_eq!((l.mips[0].offset, l.mips[1].offset, l.mips[2].offset), (131_072, 65_536, 0));
        assert_eq!(l.mips.iter().map(|m| m.tail.is_some()).collect::<Vec<_>>(), [false, false, true, true, true, true, true]);
        // Mip 0 of the second slab starts one slab (6 blocks) on; mip 1 of the first.
        assert_eq!(l.offset_3d_mip(0, 0, 0, 0), 131_072);
        assert_eq!(l.offset_3d_mip(0, 0, 0, 16), 393_216 + 131_072);
        assert_eq!(l.offset_3d_mip(1, 0, 0, 0), 65_536);
        assert!((65_536..131_072).contains(&l.offset_3d_mip(1, 31, 31, 15)), "mip 1's one slab is the one block after the tail block");
    }

    #[test]
    fn odd_volume_mip_packs_only_logical_texels_and_leaves_guest_padding() {
        let layout = NativeLayout::for_game_3d(&SurfaceDesc {
            sw_mode: 9, format: 56, width: 71, height: 45, levels: 7, slices: 21, linear_pitch: None,
        }).unwrap();
        let mip = 1;
        let m = &layout.mips[mip];
        let words = layout.device_words(mip, 0, 0, layout.slice_size).unwrap();
        assert_eq!((m.pitch, m.padded_height), (64, 32));
        assert_eq!((words[1], words[2], words[3], words[7]), (35, 22, 10, 35 * 22 * 10));
        assert_eq!(u64::from(words[0]), m.offset);

        let mut tiled = vec![0x3c; layout.slice_size as usize];
        let packed = vec![0xa5; 35 * 22 * 10 * 4];
        layout.tile_volume_mip(&packed, mip, &mut tiled).unwrap();
        for (x, y, z) in [(35, 0, 0), (0, 22, 0), (0, 0, 10)] {
            let offset = layout.offset_3d_mip(mip, x, y, z) as usize;
            assert_eq!(tiled[offset..offset + 4], [0x3c; 4]);
        }
        let mut returned = vec![0; packed.len()];
        layout.detile_volume_mip_into(&tiled, mip, &mut returned);
        assert_eq!(returned, packed);
    }

    /// Must change nothing: a volume of one level is what `for_game_3d` made before it took several (the chain is its one mip).
    #[test]
    fn one_level_volumes_keep_their_layout_and_the_device_words() {
        for sw in [5u32, 9, 17, 21, 24, 25, 26, 27] {
            for el in 0..5usize {
                let l = NativeLayout::for_game_3d(&SurfaceDesc { sw_mode: sw, format: FMT_BY_LOG2[el], width: 70, height: 45, levels: 1, slices: 21, linear_pitch: None }).unwrap();
                let t = l.thick.as_ref().unwrap();
                let m = &l.mips[0];
                assert_eq!((m.offset, m.tail), (0, None), "mode {sw} elem {el}");
                assert_eq!(t.chain_slice, (u64::from(m.pitch) * u64::from(m.padded_height)) << el, "mode {sw} elem {el}");
                assert_eq!(l.slice_size, t.chain_slice * u64::from(t.padded_depth), "mode {sw} elem {el}");
                if let Some(w) = l.device_words(0, 0, 0, l.slice_size) {
                    assert_eq!((w[0], w[11]), (0, (t.chain_slice * u64::from(t.block_d)) as u32), "mode {sw} elem {el}");
                }
            }
        }
    }

    /// The kernel's volume words of a mip of several levels: a mip outside the tail is the kernel's volume at the mip's `macroBlockOffset`
    /// and a slab of the whole chain; a tail mip has no form there (`None`, the CPU detiler lays it out).
    #[test]
    fn volume_mip_device_words_take_the_macro_offset_and_refuse_a_tail_mip() {
        let l = NativeLayout::for_game_3d(&SurfaceDesc { sw_mode: 9, format: 56, width: 64, height: 64, levels: 7, slices: 64, linear_pitch: None }).unwrap();
        let w = l.device_words(0, 0, 0, l.slice_size).unwrap();
        assert_eq!((w[0], w[1], w[2], w[3], w[5], w[11]), (131_072, 64, 64, 64, 2, 24_576 * 16));
        let w = l.device_words(1, 0, 0, l.slice_size).unwrap();
        assert_eq!((w[0], w[1], w[2], w[3], w[5], w[7]), (65_536, 32, 32, 32, 1, 32 * 32 * 32));
        assert!(l.device_words(2, 0, 0, l.slice_size).is_none());
    }

    /// Rule: the MSAA tables and the one-sample tables are the same data set: `pattern_aa` at 0 is `pattern`, every table has the rows of its
    /// layout (7 groups of 5 for the non-RB+, 15 of 5 for the RB+), and a table of `F` fragments uses exactly `log2 F` sample bits.
    #[test]
    fn the_msaa_pattern_tables_have_their_rows_and_use_the_sample_field_by_the_fragment_count() {
        for sw in [24u32, 27] {
            for el in 0..5u32 {
                assert_eq!(pattern_aa(sw, el, GAME_PIPES, 0), pattern(sw, el, GAME_PIPES));
                for fl in 1..=3u32 {
                    let (nonrb, rb) = tables_aa(sw, fl).unwrap();
                    assert_eq!((nonrb.len(), rb.len()), (35, 75), "mode {sw} frags {}", 1 << fl);
                    for px in [GAME_PIPES, Pipes::NonRbPlus { pipes_log2: 0 }, Pipes::NonRbPlus { pipes_log2: 6 }, Pipes::RbPlus { group: 0 }, Pipes::RbPlus { group: 14 }] {
                        let p = pattern_aa(sw, el, px, fl).unwrap();
                        let used = p[..16].iter().fold(0u32, |m, b| m | (b >> 48) as u32);
                        assert_eq!(used, (1 << fl) - 1, "mode {sw} elem {el} frags {} pipes {px:?}: the sample bits", 1 << fl);
                    }
                }
            }
        }
        // Only Z_X and R_X have them; frags past 8 and a non-MSAA mode are `detile_msaa_unmodeled`.
        assert_eq!(pattern_aa(25, 2, GAME_PIPES, 1).unwrap_err(), Refusal::MsaaUnmodeled);
        assert_eq!(pattern_aa(27, 2, GAME_PIPES, 4).unwrap_err(), Refusal::MsaaUnmodeled);
        assert_eq!(Refusal::MsaaUnmodeled.name(), "detile_msaa_unmodeled");
    }

    /// FNV-1a over a layout: sizes, every mip's geometry, and the offset of a strided grid of elements of every mip.
    fn fingerprint(l: &NativeLayout) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |v: u64| {
            for b in v.to_le_bytes() {
                h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        mix(l.slice_size);
        mix(l.mips.len() as u64);
        for (i, m) in l.mips.iter().enumerate() {
            for v in [m.width, m.height, m.texel_w, m.texel_h, m.pitch, m.padded_height] {
                mix(v as u64);
            }
            mix(m.offset);
            let (tx, ty) = m.tail.map_or((u64::MAX, u64::MAX), |(a, b)| (a as u64, b as u64));
            mix(tx);
            mix(ty);
            for y in (0..m.height).step_by(3).chain(std::iter::once(m.height - 1)) {
                for x in (0..m.width).step_by(3).chain(std::iter::once(m.width - 1)) {
                    mix(l.offset(i, 0, x, y));
                }
            }
        }
        h
    }

    const SHAPES_256B: [(u32, u32, u32); 6] = [(300, 200, 9), (64, 64, 7), (17, 5, 5), (1, 1, 1), (256, 256, 1), (33, 129, 8)];

    /// FNV-1a over what an address reader sees of a layout: the size, each mip's logical size and offset, and the offset of every element.
    fn fingerprint_addr(l: &NativeLayout) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |v: u64| {
            for b in v.to_le_bytes() {
                h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        mix(l.slice_size);
        mix(l.mips.len() as u64);
        for (i, m) in l.mips.iter().enumerate() {
            mix(m.width as u64);
            mix(m.height as u64);
            mix(m.offset);
            for y in 0..m.height {
                for x in 0..m.width {
                    mix(l.offset(i, 0, x, y));
                }
            }
        }
        h
    }
}
