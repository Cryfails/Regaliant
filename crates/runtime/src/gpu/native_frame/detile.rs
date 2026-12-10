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
//!    depends on it (16..=27) refuses with `detile_pipes_unproven` when none is given. The
//!    caller must only pass a count the proof lane has proven. `Pipes::RbPlus` selects the RB+
//!    tables (`*_RBPLUS_PATINFO`, 15 groups of 5 rows) by group index; the mapping from the
//!    GPU's pipe and packer counts to a group is NOT decided here (see `Pipes`).
//!
//! Proof gates (G230, proven reads only): the public `NativeLayout::new` refuses
//! `detile_tail_rule_unproven` (256 B modes, several mips) and `detile_xor_unproven` (every case
//! where the two rules differ). The ungated layout stays as `new_evidence`, test only, so the
//! divergence evidence and its tests remain.
//!
//! Lifted for the console's own address library (`GAME_PIPES`, `game_record_proven`): the table
//! at eboot+0x2783780 holds a record for 2D single-sample mode 27 (1..16 B) and mode 24 (1..8 B),
//! and each equals `Pipes::NonRbPlus { pipes_log2: 4 }` over address bits 0..15 with the
//! full-coordinate rule. For exactly those cases the pipe input is `GAME_PIPES` (`for_game`),
//! `detile_pipes_unproven` does not fire and the native full-coordinate result is the proven
//! one (the old core's block-only result is the divergence, kept in `DIVERGENCE_AT_16_PIPES`).
//! AMD AddrLib (`Gfx10Lib::HwlComputeSlicePipeBankXor`, `ComputeOffsetFromSwizzlePattern`) derives the slice
//! contribution from the third field of the selected pattern. Address bit i XORs in the parity of
//! `slice & mask_z[i]`. Thin mip tails have `mipTailCoordZ = 0` (`ComputeSurfaceInfoMacroTiled`). For the game's
//! nine records in modes 24 and 27 the masks reverse the four low slice bits into address bits 8..11.
//! Other pattern rows supply their own masks. The contribution stays within the selected block and leaves
//! slice size unchanged. Layouts using the sample field stay refused as `detile_slice_xor_unmodeled`.
//!
//! Unchanged from the old core: block sizes, the mip chain with its tail block (except the 256 B
//! modes, `LAYOUT_DIVERGENCE_256B`) and the 4x4 block element rule for BCn. Thick 3D volumes are `NativeLayout::for_game_3d` (64 KiB S only). Not covered (refused or absent, see `Refusal`): the
//! other thick modes, the
//! modes without a pattern table (3, 4, 7, 8, 11, 12..=15, 16, 19, 20, 23, 28..), MSAA, any
//! pipe-bank XOR from the T# (the old core ignores it too), DCC/HTILE/CMASK metadata.

#![allow(dead_code)]

use super::super::swizzle_tables as t;

/// Why a surface is not detiled. `name()` is the refusal's name in logs and rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Refusal {
    /// The swizzle mode has no pattern table here.
    ModeUnmapped,
    /// The FORMAT is unknown, special, or its element size is not 1, 2, 4, 8 or 16 bytes.
    FormatUnmapped,
    /// The mode's pattern depends on the pipe count and none was proven.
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
    /// 256 B mode with more than one mip: where the tail holds its mips is not proven (the old
    /// core and addrlib-from-memory disagree). The evidence stays in the test-only path.
    TailRuleUnproven,
    /// The XOR bits above the 64 KiB (or 4 KiB) block change the address here (the native rule
    /// differs from the old core's): which side matches the PS5 is not proven by a GPU-written
    /// image yet.
    XorUnproven,
    /// A pattern with a sample field (MSAA): the slice and sample parity terms are not modelled together. (The slice
    /// parity itself is: `NativeLayout::slice_xor`.)
    SliceXorUnmodeled,
    /// A thick 3D volume outside what is modelled: a mode other than 64 KiB S (9), more than one level, a block
    /// format, or a pattern that has a bit above the block (see `NativeLayout::for_game_3d`).
    ThickUnmodeled,
}

impl Refusal {
    pub fn name(self) -> &'static str {
        match self {
            Refusal::ModeUnmapped => "detile_mode_unmapped",
            Refusal::FormatUnmapped => "detile_format_unmapped",
            Refusal::PipesUnproven => "detile_pipes_unproven",
            Refusal::PipeIndexUnmapped => "detile_pipe_index_unmapped",
            Refusal::LinearPitchMissing => "detile_linear_pitch_missing",
            Refusal::LinearPitchShort => "detile_linear_pitch_short",
            Refusal::LinearLevels => "detile_linear_levels",
            Refusal::BufferShort => "detile_buffer_short",
            Refusal::TailRuleUnproven => "detile_tail_rule_unproven",
            Refusal::XorUnproven => "detile_xor_unproven",
            Refusal::SliceXorUnmodeled => "detile_slice_xor_unmodeled",
            Refusal::ThickUnmodeled => "detile_thick_unmodeled",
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
/// re-read). Valid only where `game_record_proven` says so.
pub const GAME_PIPES: Pipes = Pipes::NonRbPlus { pipes_log2: 4 };

/// Whether the game binary's record table (eboot+0x2783780) has a 2D single-sample record for
/// this swizzle mode and element size: mode 27 at 1, 2, 4, 8, 16 B (records 25..29) and mode 24 at
/// 1, 2, 4, 8 B (records 65..68). Mode 24 at 16 B, modes 21, 22, 25, 26 have none.
pub fn game_record_proven(sw: u32, elem_log2: u32) -> bool {
    match sw {
        27 => elem_log2 <= 4,
        24 => elem_log2 <= 3,
        _ => false,
    }
}

/// The pipe input for a (mode, element size): `GAME_PIPES` where the game's record exists,
/// `Pipes::Unproven` everywhere else.
pub fn game_pipes(sw: u32, elem_log2: u32) -> Pipes {
    if game_record_proven(sw, elem_log2) {
        GAME_PIPES
    } else {
        Pipes::Unproven
    }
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

/// The 20 address bits of the pattern, each with four 16-bit masks (x, y, slice, sample).
pub fn pattern(sw: u32, elem_log2: u32, pipes: Pipes) -> Result<[u64; 20], Refusal> {
    let (nonrb, rb) = tables(sw).ok_or(Refusal::ModeUnmapped)?;
    if elem_log2 > 4 {
        return Err(Refusal::FormatUnmapped);
    }
    let (table, group) = if is_xor(sw) {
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
    let bl = block_log2(sw).ok_or(Refusal::ModeUnmapped)?;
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
/// keep at most one mip in the tail block (addrlib's rule). The old core keeps two, and the second
/// one is addressed into the block that holds the next mip (it overwrites it: a round trip fails).
/// Every other mode has the same geometry as the old core. Asserted in the tests.
pub const LAYOUT_DIVERGENCE_256B: &[u32] = &[1, 2];

/// Element size log2 and block flag of a gfx10 FORMAT: BCn elements are 4x4 blocks of 8 or 16
/// bytes. Refuses (`detile_format_unmapped`) unknown formats and sizes other than 1, 2, 4, 8
/// and 16 bytes (the 3-component 32-bit formats among them).
pub fn format_elem(fmt: u16) -> Result<(u32, bool), Refusal> {
    let f = rdna::format::gfx10(fmt).ok_or(Refusal::FormatUnmapped)?;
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
}

/// What a thick 3D volume adds to its layout: the block's depth, the volume's depth in slices (and padded to the block),
/// and the per-slice offset table of the pattern's third field.
#[derive(Clone, Debug)]
pub struct Thick {
    pub block_d: u32,
    pub depth: u32,
    pub padded_depth: u32,
    zs: Vec<u32>,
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
        if self.thick.is_some() {
            return None;
        }
        let m = self.mips.get(level as usize)?;
        if m.tail.is_some() {
            return Some((0, 1u64 << self.block_log2));
        }
        if self.linear {
            return Some((m.offset, self.slice_size));
        }
        Some((m.offset, (m.pitch as u64 * m.padded_height as u64) << self.elem_log2))
    }

    /// The layout of `desc` under the pipe input, or the refusal by name.
    ///
    /// Refuses `detile_tail_rule_unproven` (256 B modes with several mips) and
    /// `detile_xor_unproven` (every case where the full-coordinate rule differs from the old
    /// core's in-block rule, see `high_terms`) until a proof names a side. The game binary's
    /// record proves it for the `game_record_proven` cases at `GAME_PIPES` (2D only).
    pub fn new(desc: &SurfaceDesc, pipes: Pipes) -> Result<NativeLayout, Refusal> {
        Self::build(desc, pipes, true)
    }

    /// The layout under the console's own pipe input: `GAME_PIPES` for the (mode, element size)
    /// cases with a record in the game binary, `Pipes::Unproven` (so `detile_pipes_unproven` for
    /// the XOR modes) for every other case. The records also prove the full-coordinate and
    /// single-sample slice terms for those cases.
    pub fn for_game(desc: &SurfaceDesc) -> Result<NativeLayout, Refusal> {
        let (elem_log2, _) = format_elem(desc.format)?;
        Self::build(desc, game_pipes(desc.sw_mode, elem_log2), true)
    }

    /// The layout of a thick 3D volume in the 64 KiB S mode (9): one level, a plain element of 1 to 16 bytes. `desc.slices`
    /// is the depth. The source is AMD's address library (Mesa `gfx10addrlib.cpp`): `GetSwizzlePatternInfo` takes
    /// `GFX10_SW_64K_S3_PATINFO` for a 3D resource in this mode, `HwlIsThick` is true, and
    /// `ComputeSurfaceAddrFromCoordMacroTiled` gives `sliceSize * blockSlices * (z / blockSlices) + ((y / blockHeight) *
    /// pitchBlocks + x / blockWidth) << 16 + pattern(x, y, z)` with no pipe or bank XOR (`IsXor` is false for mode 9),
    /// where the pattern's address bit i is the parity of `x & mask_x[i]`, `y & mask_y[i]` and `z & mask_z[i]`
    /// (`Lib::ComputeOffsetFromSwizzlePattern`: the third 16-bit field is z, the fourth the sample). The first row of each
    /// element size is read: every group of the table has the same five rows. Gate: refused as `detile_thick_unmodeled`
    /// when any pattern bit takes a coordinate bit above the block, or a sample bit, so that the in-block rule is the whole
    /// rule; and for a mode other than 9, a block format, an element that is not 1 to 16 bytes or more than one level.
    pub fn for_game_3d(desc: &SurfaceDesc) -> Result<NativeLayout, Refusal> {
        let (elem_log2, block) = format_elem(desc.format)?;
        if desc.sw_mode != 9 || block || desc.levels > 1 || desc.width == 0 || desc.height == 0 || desc.slices == 0 {
            return Err(Refusal::ThickUnmodeled);
        }
        let block_log2 = 16;
        let info = t::GFX10_SW_64K_S3_PATINFO.get(elem_log2 as usize).ok_or(Refusal::PipeIndexUnmapped)?;
        let mut p = [0u64; 20];
        p[..8].copy_from_slice(t::GFX10_SW_PATTERN_NIBBLE01.get(info[1] as usize).ok_or(Refusal::PipeIndexUnmapped)?);
        p[8..12].copy_from_slice(t::GFX10_SW_PATTERN_NIBBLE2.get(info[2] as usize).ok_or(Refusal::PipeIndexUnmapped)?);
        p[12..16].copy_from_slice(t::GFX10_SW_PATTERN_NIBBLE3.get(info[3] as usize).ok_or(Refusal::PipeIndexUnmapped)?);
        p[16..20].copy_from_slice(t::GFX10_SW_PATTERN_NIBBLE4.get(info[4] as usize).ok_or(Refusal::PipeIndexUnmapped)?);
        let (lw, lh, ld) = thick_block_log2(elem_log2, block_log2);
        for b in p.iter().take(block_log2 as usize) {
            let (mx, my, mz, ms) = ((b & 0xFFFF) as u32, ((b >> 16) & 0xFFFF) as u32, ((b >> 32) & 0xFFFF) as u32, (b >> 48) as u32);
            if mx >> lw != 0 || my >> lh != 0 || mz >> ld != 0 || ms != 0 {
                return Err(Refusal::ThickUnmodeled);
            }
        }
        let (bw, bh, bd) = (1u32 << lw, 1u32 << lh, 1u32 << ld);
        let (pitch, ph, pd) = (desc.width.next_multiple_of(bw), desc.height.next_multiple_of(bh), desc.slices.next_multiple_of(bd));
        let slice_size = (pitch as u64 * ph as u64 * pd as u64) << elem_log2;
        let xs = (0..pitch).map(|x| field_offset(&p, block_log2, 0, x)).collect();
        let ys = (0..ph).map(|y| field_offset(&p, block_log2, 1, y)).collect();
        let zs = (0..pd).map(|z| field_offset(&p, block_log2, 2, z)).collect();
        let mips = vec![MipLayout { width: desc.width, height: desc.height, texel_w: desc.width, texel_h: desc.height, pitch, padded_height: ph, offset: 0, tail: None }];
        Ok(NativeLayout { sw: desc.sw_mode, elem_log2, block_w: bw, block_h: bh, block_log2, linear: false, slice_size, mips, xs, ys, z_masks: [0; 16], thick: Some(Thick { block_d: bd, depth: desc.slices, padded_depth: pd, zs }), repack: super::images::vkformat::is_repacked(desc.format) })
    }

    /// Byte offset of element (x, y, z) of a thick volume (`for_game_3d`). `x < pitch`, `y < padded height`, `z < padded depth`.
    pub fn offset_3d(&self, x: u32, y: u32, z: u32) -> u64 {
        let t = self.thick.as_ref().expect("offset_3d: a thick layout");
        let m = &self.mips[0];
        let blocks_per_row = (m.pitch / self.block_w) as u64;
        let slab = (z / t.block_d) as u64 * ((m.pitch as u64 * m.padded_height as u64 * t.block_d as u64) << self.elem_log2);
        let blk = ((y / self.block_h) as u64 * blocks_per_row + (x / self.block_w) as u64) << self.block_log2;
        slab + blk + (self.xs[x as usize] ^ self.ys[y as usize] ^ t.zs[z as usize]) as u64
    }

    /// The volume from tiled `src` as tightly packed texels (x fastest, then y, then z). Elements beyond `src` are zeros.
    pub fn detile_volume_into(&self, src: &[u8], dst: &mut [u8]) {
        let t = self.thick.as_ref().expect("detile_volume_into: a thick layout");
        let e = 1usize << self.elem_log2;
        let m = &self.mips[0];
        let (w, h, d) = (m.texel_w as usize, m.texel_h as usize, t.depth as usize);
        assert_eq!(dst.len(), w * h * d * e, "detile_volume_into: destination size");
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let o = self.offset_3d(x as u32, y as u32, z as u32) as usize;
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

    /// The same layout without the two proof gates: test evidence only, never a public path.
    #[cfg(test)]
    pub(crate) fn new_evidence(desc: &SurfaceDesc, pipes: Pipes) -> Result<NativeLayout, Refusal> {
        Self::build(desc, pipes, false)
    }

    fn build(desc: &SurfaceDesc, pipes: Pipes, gated: bool) -> Result<NativeLayout, Refusal> {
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
        let block_log2 = block_log2(desc.sw_mode).ok_or(Refusal::ModeUnmapped)?;
        let p = pattern(desc.sw_mode, elem_log2, pipes)?;
        if gated {
            if LAYOUT_DIVERGENCE_256B.contains(&desc.sw_mode) && desc.levels > 1 {
                return Err(Refusal::TailRuleUnproven);
            }
            if !(pipes == GAME_PIPES && game_record_proven(desc.sw_mode, elem_log2)) && !high_terms(desc.sw_mode, elem_log2, pipes)?.is_empty() {
                return Err(Refusal::XorUnproven);
            }
        }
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
        if levels > 1 {
            // Mip tail: blocks of half the width (thin), the last mips stored at fixed offsets
            // inside one block at the start of the slice (same geometry as the old core).
            let (tail_w, tail_h) = (bw >> 1, bh);
            // addrlib `GetMaxNumMipsInTail`: one mip for a 256 B block (the old core's formula gives
            // two there, and its second tail mip lands on the next mip's block; named in
            // `LAYOUT_DIVERGENCE_256B`).
            let max_in_tail = if block_log2 <= 8 {
                1
            } else if block_log2 <= 11 {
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
        Ok(NativeLayout { sw: desc.sw_mode, elem_log2, block_w: bw, block_h: bh, block_log2, linear: false, slice_size, mips, xs, ys, z_masks, thick: None, repack: super::images::vkformat::is_repacked(desc.format) })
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
        Ok(NativeLayout { sw: 0, elem_log2, block_w: 1, block_h: 1, block_log2: 0, linear: true, slice_size, mips, xs: Vec::new(), ys: Vec::new(), z_masks: [0; 16], thick: None, repack: super::images::vkformat::is_repacked(desc.format) })
    }

    /// The push constants (words 4 to 31) `rdna::kernels::detile_native` takes to detile `mip` of array slice `z` (a volume: the whole
    /// volume, `mip` 0) into tightly packed rows: this layout's address rule as data. The rule is XOR-linear in the coordinates (the
    /// tables `xs`, `ys` and `zs` are parities of the coordinate against a mask per address bit), so each table is the XOR of its
    /// entries at the powers of two, and the mask of address bit i holds bit b when `table[1 << b]` has bit i. `lo`, `hi`: the bytes of
    /// the layer the kernel may read (zero outside). None: a layout the kernel cannot take (a slice of 4 GiB or more, a table longer
    /// than 2^16, a volume's masks over 8 bits).
    pub fn device_words(&self, mip: usize, z: u32, lo: u64, hi: u64) -> Option<[u32; 28]> {
        // The kernels move bytes and never convert: a repacked layout has no words (`image_repack_device_unmapped`).
        if self.repack || self.slice_size >= 1 << 32 || hi > self.slice_size || lo > hi {
            return None;
        }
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
            w[6] = self.elem_log2 | self.elem_log2 << 24;
            w[7] = ((m.width as u64 * m.height as u64 * (1u64 << self.elem_log2)).div_ceil(4)) as u32;
            return Some(w);
        }
        let lw = self.block_w.trailing_zeros();
        let lh = self.block_h.trailing_zeros();
        let shifts = self.block_log2 | lw << 8 | lh << 16 | self.elem_log2 << 24;
        // The mask of address bit `bit` of a table over the coordinate bits below its length.
        let masks = |table: &[u32]| -> Option<[u32; 16]> {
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
        };
        if let Some(t) = &self.thick {
            let (mx, my, mz) = (masks(&self.xs)?, masks(&self.ys)?, masks(&t.zs)?);
            for i in 0..16 {
                if mx[i] > 0xFF || my[i] > 0xFF || mz[i] > 0xFF {
                    return None;
                }
                w[12 + i] = mx[i] | my[i] << 8 | mz[i] << 16;
            }
            let mp = &self.mips[0];
            let bytes = mp.texel_w as u64 * mp.texel_h as u64 * t.depth as u64 * (1u64 << self.elem_log2);
            w[0] = 0;
            w[1] = mp.texel_w;
            w[2] = mp.texel_h;
            w[3] = t.depth;
            w[4] = t.block_d.trailing_zeros();
            w[5] = mp.pitch / self.block_w;
            w[6] = shifts | rdna::kernels::DETILE_NATIVE_THICK;
            w[7] = bytes.div_ceil(4) as u32;
            w[11] = ((mp.pitch as u64 * mp.padded_height as u64 * t.block_d as u64) << self.elem_log2) as u32;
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
        w[6] = shifts;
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
            assert_eq!(NativeLayout::new(&desc(sw, 56, 256, 256, 1), px).unwrap_err(), Refusal::ModeUnmapped, "mode {sw}");
        }
        assert_eq!(NativeLayout::new(&desc(27, 72, 256, 256, 1), px).unwrap_err().name(), "detile_format_unmapped");
        assert_eq!(NativeLayout::new(&desc(27, 56, 256, 256, 1), Pipes::NonRbPlus { pipes_log2: 7 }).unwrap_err().name(), "detile_pipe_index_unmapped");
        assert_eq!(NativeLayout::new(&desc(27, 56, 256, 256, 1), Pipes::RbPlus { group: 15 }).unwrap_err().name(), "detile_pipe_index_unmapped");
        assert_eq!(NativeLayout::new(&desc(3, 56, 256, 256, 1), px).unwrap_err().name(), "detile_mode_unmapped");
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
    /// thick volume); `tile_mip` takes it back to the guest's bytes; the device kernels have no words for it. Every other layout of the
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
            // The kernels move bytes and never convert: no words for the repacked layout, words for the plain one.
            assert!(packed.device_words(0, 0, 0, packed.slice_size).is_none(), "sw {sw}");
            assert!(plain.device_words(0, 0, 0, plain.slice_size).is_some(), "sw {sw}");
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
        assert!(packed.device_words(0, 0, 0, packed.slice_size).is_none());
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

    #[test]
    fn tail_rule_refusal_fires_for_256b_multi_mip_only() {
        let px = Pipes::NonRbPlus { pipes_log2: 4 };
        for sw in LAYOUT_DIVERGENCE_256B {
            for fmt in [56u16, 64, FMT_BC16] {
                let e = NativeLayout::new(&desc(*sw, fmt, 300, 200, 9), px).unwrap_err();
                assert_eq!(e.name(), "detile_tail_rule_unproven", "mode {sw} fmt {fmt}");
                // The evidence path still lays it out.
                assert!(NativeLayout::new_evidence(&desc(*sw, fmt, 300, 200, 9), px).is_ok());
                // One mip: unchanged.
                let one = NativeLayout::new(&desc(*sw, fmt, 300, 200, 1), px).unwrap();
                let lin = noise(one.mips[0].width as usize * one.mips[0].height as usize * (1usize << one.elem_log2), 5);
                let mut tiled = vec![0u8; one.size(1) as usize];
                one.tile_mip(&lin, 0, 0, &mut tiled).unwrap();
                assert_eq!(one.detile_mip(&tiled, 0, 0), lin);
            }
        }
    }

    #[test]
    fn xor_refusal_fires_exactly_where_native_and_old_core_diverge() {
        let p16 = Pipes::NonRbPlus { pipes_log2: 4 };
        let (mut refused, mut allowed) = (0, 0);
        let mut inputs: Vec<Pipes> = (0..=6).map(|g| Pipes::NonRbPlus { pipes_log2: g }).collect();
        inputs.extend((0..15).map(|group| Pipes::RbPlus { group }));
        for pipes in inputs {
            for sw in MAPPED_MODES {
                if LAYOUT_DIVERGENCE_256B.contains(&sw) {
                    continue; // single-mip below, multi-mip refuses for the tail rule
                }
                for el in 0..5usize {
                    // The game's own records lift the gate (see `lifted_game_cases_...`).
                    let diverges = !high_terms(sw, el as u32, pipes).unwrap().is_empty() && !(pipes == GAME_PIPES && game_record_proven(sw, el as u32));
                    let r = NativeLayout::new(&desc(sw, FMT_BY_LOG2[el], 1024, 1024, 3), pipes);
                    if diverges {
                        assert_eq!(r.unwrap_err().name(), "detile_xor_unproven", "{pipes:?} mode {sw} elem {el}");
                        refused += 1;
                    } else {
                        assert!(r.is_ok(), "{pipes:?} mode {sw} elem {el}");
                        allowed += 1;
                    }
                }
            }
        }
        // The documented 16-pipe list is exactly what refuses there.
        for &(sw, bytes, _) in DIVERGENCE_AT_16_PIPES {
            let el = bytes.trailing_zeros() as usize;
            let r = NativeLayout::new(&desc(sw, FMT_BY_LOG2[el], 512, 512, 1), p16);
            if game_record_proven(sw, el as u32) {
                assert!(r.is_ok(), "mode {sw} elem {el}: lifted");
            } else {
                assert_eq!(r.unwrap_err(), Refusal::XorUnproven, "mode {sw} elem {el}");
            }
        }
        assert!(refused > 0 && allowed > 0);
        println!("XOR GATE: {refused} (pipe input, mode, element) cases refuse, {allowed} identical cases detile");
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

    #[test]
    fn lifted_cases_are_exactly_the_proven_ones_and_lift_the_two_gates() {
        let p16 = GAME_PIPES;
        assert_eq!(p16, Pipes::NonRbPlus { pipes_log2: 4 });
        let mut lifted = Vec::new();
        for sw in MAPPED_MODES {
            for el in 0..5u32 {
                if game_record_proven(sw, el) {
                    lifted.push((sw, el));
                    assert_eq!(game_pipes(sw, el), GAME_PIPES);
                    // Neither detile_pipes_unproven nor detile_xor_unproven: the layout is built.
                    assert!(NativeLayout::for_game(&desc(sw, FMT_BY_LOG2[el as usize], 1024, 1024, 3)).is_ok(), "mode {sw} elem {el}");
                    assert!(NativeLayout::new(&desc(sw, FMT_BY_LOG2[el as usize], 1024, 1024, 3), p16).is_ok());
                } else if is_xor(sw) {
                    assert_eq!(game_pipes(sw, el), Pipes::Unproven);
                    assert_eq!(NativeLayout::for_game(&desc(sw, FMT_BY_LOG2[el as usize], 1024, 1024, 1)).unwrap_err().name(), "detile_pipes_unproven", "mode {sw} elem {el}");
                }
            }
        }
        let want: Vec<(u32, u32)> = GAME_RECORDS.iter().map(|r| (r.1, r.2)).collect();
        let mut lifted_sorted = lifted.clone();
        lifted_sorted.sort();
        let mut want_sorted = want.clone();
        want_sorted.sort();
        assert_eq!(lifted_sorted, want_sorted);
        assert_eq!(lifted.len(), 9);
    }

    #[test]
    fn game_cases_without_a_record_keep_refusing() {
        // Mode 24 at 16 B has no record (records 65..68 end at 8 B): pipes unproven through the game
        // path, and xor unproven through the explicit 16-pipe input (its term 10:X6 above the block).
        let d = desc(24, FMT_BY_LOG2[4], 512, 512, 1);
        assert_eq!(NativeLayout::for_game(&d).unwrap_err().name(), "detile_pipes_unproven");
        assert_eq!(NativeLayout::new(&d, GAME_PIPES).unwrap_err().name(), "detile_xor_unproven");
        // Modes 21, 22, 25, 26 have no record: all element sizes.
        for sw in [21u32, 22, 25, 26] {
            for el in 0..5usize {
                assert_eq!(NativeLayout::for_game(&desc(sw, FMT_BY_LOG2[el], 512, 512, 1)).unwrap_err().name(), "detile_pipes_unproven", "mode {sw} elem {el}");
            }
        }
        for sw in [21u32, 22] {
            assert_eq!(NativeLayout::new(&desc(sw, 56, 512, 512, 1), GAME_PIPES).unwrap_err().name(), "detile_xor_unproven");
        }
        // Mode 17 (records 50..54 match but are not lifted here) still needs an input.
        assert_eq!(NativeLayout::for_game(&desc(17, 56, 512, 512, 1)).unwrap_err().name(), "detile_pipes_unproven");
        // Another pipe input does not get the lift: mode 27 8 B at 32 pipes.
        assert_eq!(NativeLayout::new(&desc(27, 64, 512, 512, 1), Pipes::NonRbPlus { pipes_log2: 5 }).unwrap_err().name(), "detile_xor_unproven");
        assert_eq!(NativeLayout::new(&desc(27, 64, 512, 512, 1), Pipes::RbPlus { group: 10 }).unwrap_err().name(), "detile_xor_unproven");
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
    fn multi_mip_256b_still_refuses_through_the_game_path() {
        for sw in LAYOUT_DIVERGENCE_256B {
            assert_eq!(NativeLayout::for_game(&desc(*sw, 56, 300, 200, 9)).unwrap_err().name(), "detile_tail_rule_unproven");
            // One mip is unchanged (no pipe input needed for a non-XOR mode).
            assert!(NativeLayout::for_game(&desc(*sw, 56, 300, 200, 1)).is_ok());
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
    /// in any source held for the console); a mode that depends on the pipe count (16 to 27, addrlib `IsXor`) is built only where the
    /// game's own record table (eboot+0x2783780, modes 24 and 27) has a record. Cost: none per frame (pure address math, run once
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
                let proven = game_record_proven(sw, el as u32);
                let why = format!("mode {sw} elem {el}");
                if !table {
                    // 3, 4, 7, 8, 11, 12..=16, 19, 20, 23 and 28..=31: no pattern table, so no layout.
                    assert_eq!(one.unwrap_err().name(), "detile_mode_unmapped", "{why}");
                    assert_eq!(many.unwrap_err().name(), "detile_mode_unmapped", "{why}");
                } else if is_xor(sw) && !proven {
                    // 17, 18, 21, 22, 25, 26 at every size and 24 at 16 B: the pipe input is not proven for the console.
                    assert_eq!(one.unwrap_err().name(), "detile_pipes_unproven", "{why}");
                    assert_eq!(many.unwrap_err().name(), "detile_pipes_unproven", "{why}");
                } else {
                    // 1, 2, 5, 6, 9, 10 (no pipe input) and 24 (1 to 8 B), 27 (1 to 16 B) with the game's record.
                    let one = one.unwrap_or_else(|e| panic!("{why}: {e}"));
                    assert!(!one.linear && one.block_log2 == block_log2(sw).unwrap(), "{why}");
                    if LAYOUT_DIVERGENCE_256B.contains(&sw) {
                        // 256 B modes with several mips: where the tail holds its mips is not proven.
                        assert_eq!(many.unwrap_err().name(), "detile_tail_rule_unproven", "{why}");
                    } else {
                        assert!(many.unwrap().mips.len() > 1, "{why}");
                    }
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

    /// R16 (mem 120, 121): the mip tail rule of a 256 B mode and the above-block XOR terms stay refused by name where the proof lacks
    /// them, and a pattern that carries a sample field stays refused as `detile_slice_xor_unmodeled`.
    #[test]
    fn r16_tail_xor_and_sample_rules_are_named() {
        let p16 = Pipes::NonRbPlus { pipes_log2: 4 };
        for sw in [1u32, 2] {
            for f in FMT_BY_LOG2 {
                assert_eq!(NativeLayout::new(&desc(sw, f, 300, 200, 4), p16).unwrap_err().name(), "detile_tail_rule_unproven", "mode {sw} fmt {f}");
            }
        }
        // Mode 21 at 4 B has high terms at 16 pipes (DIVERGENCE_AT_16_PIPES): refused unless the game's record proves it.
        assert!(!high_terms(21, 2, p16).unwrap().is_empty());
        assert_eq!(NativeLayout::new(&desc(21, 56, 512, 512, 1), p16).unwrap_err().name(), "detile_xor_unproven");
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
}
