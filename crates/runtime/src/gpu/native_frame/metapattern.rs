//! Where addrlib puts a CMASK nibble and an FMASK element: the swizzle pattern tables of AMD's addrlib, read from the text of Mesa's copy
//! (`src/amd/addrlib/src/gfx10/gfx10SwizzlePattern.h` and `gfx10addrlib.cpp`, Debian package mesa 26.3.2-2, MIT licence, AMD). The tables are in
//! [`tables`], cell for cell as the header writes them. Native does not read or write AMD metadata: this is the map from "which metadata bytes a fill covers" to "which
//! pixels they stand for", so the fill can be served as the PC clears and the sample gather (`metaclear.rs`).
//!
//! The console's address library (`detile::GAME_PIPES`, read from the game binary) is `NonRbPlus` with 16 pipes. addrlib selects its tables from that:
//! - CMASK, `Gfx10Lib::HwlComputeCmaskAddrFromCoord`:
//!   `patIdxTable = (swizzleMode == ADDR_SW_VAR_Z_X) ? GFX10_CMASK_VAR_RBPLUS_PATIDX : (m_settings.supportRbPlus ? GFX10_CMASK_64K_RBPLUS_PATIDX : GFX10_CMASK_64K_PATIDX)`.
//!   The console's CMASK swizzle mode is `ADDR_SW_64KB_Z_X` (`ADDR_SW_VAR_Z_X` is invalid without RB+, `metaclear::cmask_geometry`) and `supportRbPlus` is the RB+
//!   pipe input's: the console's is NonRbPlus, so the table is `GFX10_CMASK_64K_PATIDX` and its patterns are `GFX10_CMASK_SW_PATTERN`.
//!   `index = m_xmaskBaseIndex + fmaskElemLog2`, with `m_xmaskBaseIndex = MaxNumOfBppCMask (the unaligned entries) + m_pipesLog2 * MaxNumOfBppCMask`
//!   (`HwlInitGlobalParams`), `MaxNumOfBppCMask` 4 (the table has 4 entries for each of 8 pipe types: `ADDR_C_ASSERT(sizeof(GFX10_CMASK_64K_PATIDX) == (numPipeType + 1) *
//!   MaxNumOfBppCMask)`), `fmaskElemLog2 = Log2(GetFmaskBpp(numSamples, numFrags) >> 3)`.
//!   `blkSizeLog2 = Log2(metaBlkWidth) + Log2(metaBlkHeight) - 7` (12), `blkOffset = ComputeOffsetFromSwizzlePattern(GFX10_CMASK_SW_PATTERN[patIdxTable[index]], blkSizeLog2 + 1,
//!   x, y, slice, 0)` (the +1 is the nibble offset), `addr = sliceSize * slice + blkIndex * (1 << blkSizeLog2) + ((blkOffset >> 1) ^ pipeXor)`, `bitPosition = (blkOffset & 1) << 2`,
//!   `pipeXor = ((pIn->pipeXor & pipeMask) << m_pipeInterleaveLog2) & blkMask`.
//! - FMASK: `Lib::ComputeFmaskAddrFromCoord` is `ADDR_NOTIMPLEMENTED` in addrlib (`addrlib2.cpp`), so no FMASK address function exists to quote. The FMASK is made by
//!   `Lib::ComputeFmaskInfo` as an ordinary one fragment, one sample 2D surface of `GetFmaskBpp` bits a texel, swizzle mode as given (`localIn.numFrags = 1`,
//!   `localIn.numSamples = 1`, `ComputeSurfaceInfo`), so the address of an element is the one `Gfx10Lib::ComputeSurfaceAddrFromCoordMacroTiled` gives such a surface: the
//!   single fragment path, `blkOffset = ComputeOffsetFromEquation(m_equationTable[eqIndex], x << elemLog2, y, z)` and `addr = sliceSize * slice + blkIdx * (1 << blkSizeLog2) +
//!   (blkOffset ^ pipeBankXor)` (`blkIdx = yb * pitchInBlock + xb`). The equation is `ConvertSwizzlePatternToEquation` of the pattern
//!   `GetSwizzlePatternFromPatternInfo(GetSwizzlePatternInfo(swizzleMode, elemLog2, 1 fragment))`: `GFX10_SW_PATTERN_NIBBLE01[nibble01Idx]` for offset bits 0..7, `NIBBLE2` for 8..11,
//!   `NIBBLE3` for 12..15, `NIBBLE4` for 16..19. `GetSwizzlePatternInfo` returns `&GFX10_SW_64K_Z_X_1xaa_PATINFO[index]` for `ADDR_SW_64KB_Z_X` with `numFrag` 1 (non RB+ table),
//!   `index = IsXor(swizzleMode) ? m_colorBaseIndex + elemLog2 : elemLog2`, `m_colorBaseIndex = m_pipesLog2 * MaxNumOfBpp` (`HwlInitGlobalParams`), `MaxNumOfBpp` 5: entry 20 + `elemLog2`.
//!   The equation of a pattern is the pattern: bit `i` of the offset is the xor of the coordinate bits the cell `i` names, so [`offset_from_pattern`] is the equation.
//!
//! The notation of a cell (`X3`, `Y4`, `Z2^X4^Y4`, `0`): bit 3 of x, bit 4 of y, the xor of bit 2 of the slice and bits 4 of x and y, no input. It is the table's own text; addrlib's
//! `ComputeOffsetFromSwizzlePattern` loops `for i < numBits` and sets `offset |= (v << i)` with `v` the xor of the named coordinate bits (best evidence for the cell notation
//! itself, G391: the macro definitions of `X0`... are not in the files read; the tests check that every pattern is a bijection of the block, which a wrong notation would not be).
//!
//! The pipe xor of a metadata surface (`pipeXor` here, `pipeBankXor` for the FMASK) is the surface's own tile swizzle. PAL takes it from the image
//! (`Gfx9MaskRam::GetPipeBankXor`, a cMask using its fMask's) and applies it as a byte xor of `(xor & pipeMask) << pipeInterleaveLog2` (`CalcPipeXorMask`). The engine places with the xor
//! the caller names: `0` means the plane is block aligned from its base (`metaclear::plane_origin_aligned`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

mod tables;
pub use tables::{CMASK_64K_PATIDX, CMASK_SW_PATTERN};

/// `m_pipesLog2` of the console's address library: `detile::GAME_PIPES`, `NonRbPlus { pipes_log2: 4 }`.
pub const PIPES_LOG2: u32 = 4;
/// `m_pipeInterleaveLog2`: 256 bytes.
pub const PIPE_INTERLEAVE_LOG2: u32 = 8;
/// `MaxNumOfBppCMask`: entries of `GFX10_CMASK_64K_PATIDX` for each pipe type.
pub const MAX_NUM_OF_BPP_CMASK: u32 = 4;
/// `MaxNumOfBpp`: entries of every colour/Z `PATINFO` table for each pipe type.
pub const MAX_NUM_OF_BPP: u32 = 5;
/// The CMASK block: 1024 by 512 pixels in 4096 bytes (`metaclear::cmask_geometry`), one nibble for each 8 by 8 pixels.
pub const CMASK_BLOCK_LOG2: u32 = 12;
/// The FMASK block of `ADDR_SW_64KB_Z_X`: 64 KiB.
pub const FMASK_BLOCK_LOG2: u32 = 16;
/// Width and height in pixels of what one CMASK nibble stands for (`HwlComputeCmaskInfo`: `compBlkSizeLog2` 6 for the 64 pixel 8 by 8 compressed block).
pub const CMASK_TILE: u32 = 8;

/// One bit of an offset: the coordinate bits it xors (a mask of bits of x, of y, of the slice and of the sample).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bit {
    pub x: u16,
    pub y: u16,
    pub z: u16,
    pub s: u16,
}

/// A cell of a table as a [`Bit`]: terms `X<n>`, `Y<n>`, `Z<n>`, `S<n>` joined by `^`, or `0`.
pub fn parse_bit(cell: &str) -> Bit {
    let mut bit = Bit::default();
    if cell == "0" {
        return bit;
    }
    for term in cell.split('^') {
        let (axis, n) = term.split_at(1);
        let mask = 1u16 << n.parse::<u32>().expect("a pattern cell names a bit index");
        match axis {
            "X" => bit.x |= mask,
            "Y" => bit.y |= mask,
            "Z" => bit.z |= mask,
            "S" => bit.s |= mask,
            other => panic!("pattern cell axis {other}"),
        }
    }
    bit
}

fn parity(v: u32) -> u32 {
    v.count_ones() & 1
}

/// addrlib `ComputeOffsetFromSwizzlePattern`: bit `i` of the offset is the xor of the coordinate bits `pattern[i]` names, for `i < num_bits`.
pub fn offset_from_pattern(pattern: &[Bit], num_bits: u32, x: u32, y: u32, z: u32, s: u32) -> u32 {
    let mut offset = 0;
    for (i, b) in pattern.iter().take(num_bits as usize).enumerate() {
        let v = parity(x & b.x as u32) ^ parity(y & b.y as u32) ^ parity(z & b.z as u32) ^ parity(s & b.s as u32);
        offset |= v << i;
    }
    offset
}

/// `m_xmaskBaseIndex + fmaskElemLog2`: the index into `GFX10_CMASK_64K_PATIDX` for an FMASK element of `1 << fmask_elem_log2` bytes.
pub fn cmask_table_index(fmask_elem_log2: u32) -> usize {
    (MAX_NUM_OF_BPP_CMASK + PIPES_LOG2 * MAX_NUM_OF_BPP_CMASK + fmask_elem_log2) as usize
}

/// The `GFX10_CMASK_SW_PATTERN` index for an FMASK element size (`patIdxTable[index]`). An element above 8 bytes has no entry (`fmask_elem_log2 < 4`).
pub fn cmask_pattern_index(fmask_elem_log2: u32) -> Option<usize> {
    (fmask_elem_log2 < MAX_NUM_OF_BPP_CMASK).then(|| CMASK_64K_PATIDX[cmask_table_index(fmask_elem_log2)] as usize)
}

fn cmask_pattern(fmask_elem_log2: u32) -> Option<Vec<Bit>> {
    let idx = cmask_pattern_index(fmask_elem_log2)?;
    Some(CMASK_SW_PATTERN[idx].iter().map(|c| parse_bit(c)).collect())
}

/// `blkOffset` of the CMASK nibble of the 8 by 8 pixel tile at pixel `(x, y)` of array slice `slice`, in nibbles from the start of its block
/// (`HwlComputeCmaskAddrFromCoord`, `blkSizeLog2 + 1` bits).
pub fn cmask_blk_offset(fmask_elem_log2: u32, x: u32, y: u32, slice: u32) -> Option<u32> {
    Some(offset_from_pattern(&cmask_pattern(fmask_elem_log2)?, CMASK_BLOCK_LOG2 + 1, x, y, slice, 0))
}

/// The byte (from the start of its block) and the bit position of the CMASK nibble of the tile at pixel `(x, y)`, slice `slice`
/// (`addr`'s block part and `bitPosition` of `HwlComputeCmaskAddrFromCoord`). `pipe_xor` is `pIn->pipeXor`.
pub fn cmask_nibble_address(fmask_elem_log2: u32, x: u32, y: u32, slice: u32, pipe_xor: u32) -> Option<(u32, u32)> {
    let off = cmask_blk_offset(fmask_elem_log2, x, y, slice)?;
    Some(((off >> 1) ^ cmask_pipe_xor_bytes(pipe_xor), (off & 1) << 2))
}

/// `((pipeXor & pipeMask) << m_pipeInterleaveLog2) & blkMask` of the CMASK.
pub fn cmask_pipe_xor_bytes(pipe_xor: u32) -> u32 {
    let pipe_mask = (1u32 << PIPES_LOG2) - 1;
    ((pipe_xor & pipe_mask) << PIPE_INTERLEAVE_LOG2) & ((1 << CMASK_BLOCK_LOG2) - 1)
}

/// The full swizzle pattern of the FMASK surface for an element of `1 << elem_log2` bytes: 20 bits, the `PATINFO` entry's four nibble rows in order
/// (`GetSwizzlePatternFromPatternInfo`). `None` for an element above 16 bytes (only 1, 2, 4, 8 and 16 byte entries exist, 20 + `elem_log2` of 16 pipes).
fn fmask_pattern(elem_log2: u32) -> Option<Vec<Bit>> {
    let info = tables::Z_X_1XAA_16_PIPES_PATINFO.get(elem_log2 as usize)?;
    let row = |table: &'static [(u16, [&'static str; 4])], idx: u16| table.iter().find(|r| r.0 == idx).map(|r| r.1);
    let n01 = tables::NIBBLE_01.iter().find(|r| r.0 == info[1])?.1;
    let (n2, n3, n4) = (row(tables::NIBBLE_2, info[2])?, row(tables::NIBBLE_3, info[3])?, row(tables::NIBBLE_4, info[4])?);
    Some(n01.iter().chain(n2.iter()).chain(n3.iter()).chain(n4.iter()).map(|c| parse_bit(c)).collect())
}

/// The byte offset of the FMASK element at pixel `(x, y)` of slice `slice` inside its 64 KiB block, before the pipe/bank xor
/// (`ComputeOffsetFromEquation` of the pattern's equation, `x << elemLog2` and the equation indexes shifted by `elemLog2`: the same bits as the pattern on element coordinates).
pub fn fmask_blk_offset(elem_log2: u32, x: u32, y: u32, slice: u32) -> Option<u32> {
    Some(offset_from_pattern(&fmask_pattern(elem_log2)?, FMASK_BLOCK_LOG2, x, y, slice, 0))
}

/// `(pipeBankXor & (pipeMask | bankMask)) << m_pipeInterleaveLog2`, masked to the block (`ComputeSurfaceAddrFromCoordMacroTiled`): the FMASK's xor in bytes. The bank bits of
/// a 64 KiB block are `Min(blkSizeLog2 - pipeInterleave - pipes - ColumnBits, 2)` = 2, above the 4 pipe bits and `ColumnBits` 2.
pub fn fmask_pipe_bank_xor_bytes(pipe_bank_xor: u32) -> u32 {
    const COLUMN_BITS: u32 = 2;
    let bank_bits = (FMASK_BLOCK_LOG2 - PIPE_INTERLEAVE_LOG2 - PIPES_LOG2 - COLUMN_BITS).min(2);
    let pipe_mask = (1u32 << PIPES_LOG2) - 1;
    let bank_mask = ((1u32 << bank_bits) - 1) << (PIPES_LOG2 + COLUMN_BITS);
    (((pipe_bank_xor & (pipe_mask | bank_mask)) << PIPE_INTERLEAVE_LOG2)) & ((1 << FMASK_BLOCK_LOG2) - 1)
}

/// The size in pixels of the block of an FMASK of `1 << elem_log2` byte elements (`Lib::ComputeThinBlockDimension`, as `metaclear::fmask_geometry`).
pub fn fmask_block_dim(elem_log2: u32) -> (u32, u32) {
    let n = FMASK_BLOCK_LOG2 - elem_log2;
    let w = (n + 1) / 2;
    (1 << w, 1 << (n - w))
}

/// The slice bits a pattern reads: two slices that agree on them have the same placement.
fn z_mask(pattern: &[Bit], num_bits: u32) -> u32 {
    pattern.iter().take(num_bits as usize).fold(0, |m, b| m | b.z as u32)
}

type Cache = Mutex<HashMap<(u8, u32, u32), Arc<Vec<u16>>>>;

fn cache() -> &'static Cache {
    static CACHE: OnceLock<Cache> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// For the CMASK of a surface whose FMASK element is `1 << fmask_elem_log2` bytes, slice `slice`: nibble index inside a block (`blkOffset`, 13 bits) to the tile it is for, packed
/// `ty << 7 | tx` (tile column `tx` 0..128, row `ty` 0..64 of 8 by 8 pixels, from the block's corner). The inverse of [`cmask_blk_offset`], built once for each slice class.
pub fn cmask_tiles(fmask_elem_log2: u32, slice: u32) -> Option<Arc<Vec<u16>>> {
    let pattern = cmask_pattern(fmask_elem_log2)?;
    let key = (0u8, fmask_elem_log2, slice & z_mask(&pattern, CMASK_BLOCK_LOG2 + 1));
    if let Some(t) = cache().lock().unwrap().get(&key) {
        return Some(t.clone());
    }
    let (cols, rows) = (1024 / CMASK_TILE, 512 / CMASK_TILE);
    let mut inv = vec![u16::MAX; 1 << (CMASK_BLOCK_LOG2 + 1)];
    for ty in 0..rows {
        for tx in 0..cols {
            let n = offset_from_pattern(&pattern, CMASK_BLOCK_LOG2 + 1, tx * CMASK_TILE, ty * CMASK_TILE, key.2, 0) as usize;
            assert_eq!(inv[n], u16::MAX, "the CMASK pattern places two tiles on one nibble");
            inv[n] = (ty << 7 | tx) as u16;
        }
    }
    let t = Arc::new(inv);
    cache().lock().unwrap().insert(key, t.clone());
    Some(t)
}

/// For the FMASK of `1 << elem_log2` byte elements, slice `slice`: element index inside a block (`blkOffset >> elem_log2`) to the pixel it is for, packed `y << 8 | x` from the block's corner.
/// The inverse of [`fmask_blk_offset`], built once for each slice class.
pub fn fmask_elements(elem_log2: u32, slice: u32) -> Option<Arc<Vec<u16>>> {
    let pattern = fmask_pattern(elem_log2)?;
    let key = (1u8, elem_log2, slice & z_mask(&pattern, FMASK_BLOCK_LOG2));
    if let Some(t) = cache().lock().unwrap().get(&key) {
        return Some(t.clone());
    }
    let (w, h) = fmask_block_dim(elem_log2);
    let mut inv = vec![u16::MAX; 1 << (FMASK_BLOCK_LOG2 - elem_log2)];
    for y in 0..h {
        for x in 0..w {
            let off = offset_from_pattern(&pattern, FMASK_BLOCK_LOG2, x, y, key.2, 0) as usize;
            assert_eq!(off & ((1 << elem_log2) - 1), 0, "an FMASK offset has bits inside its element");
            let e = off >> elem_log2;
            assert_eq!(inv[e], u16::MAX, "the FMASK pattern places two pixels on one element");
            inv[e] = (y << 8 | x) as u16;
        }
    }
    let t = Arc::new(inv);
    cache().lock().unwrap().insert(key, t.clone());
    Some(t)
}

/// Whether the four bytes of an FMASK dword of 1 byte elements are the four pixels of one 2 by 2 quad in the order `x`, then `y` (offset bit 0 is `X0` and bit 1 is `Y0`): the
/// byte `l` of the dword is the pixel `(x0 + (l & 1), y0 + (l >> 1))` of the quad whose first element is the dword's first byte.
pub fn fmask_dword_is_quad(elem_log2: u32) -> bool {
    elem_log2 == 0 && fmask_pattern(0).is_some_and(|p| p[0] == Bit { x: 1, ..Bit::default() } && p[1] == Bit { y: 1, ..Bit::default() })
}

#[cfg(test)]
mod tests;
