//! fixlive5b: where a texel's DCC key byte is, and what each key byte says (the pure part of the mixed-key rule; the live rule is `dcckeys.rs`).
//!
//! Source of the place: AMD's address library, `Gfx10Lib::HwlComputeDccAddrFromCoord` (the local copy of its tables is
//! `coverage/public/r8m/mesa-gfx10SwizzlePattern.h`, `GFX10_DCC_64K_R_X_SW_PATTERN` and `GFX10_DCC_64K_R_X_PATIDX`, AMD, SPDX-License-Identifier: MIT).
//! A key byte of the texel (x, y) of array slice `z` of a level is at
//! `z * sliceSize + mipOffset + blkIndex * metaBlkSize + ((blkOffset >> 1) ^ pipeXor)`, with `blkIndex = (y / metaBlkH) * pitchInBlocks + x / metaBlkW`
//! and `blkOffset` the nibble address `sum(parity(x & xmask | y & ymask | z & zmask) << k)` of the pattern row's entry `k` (entry 0 is always 0: a key is a
//! whole byte, which is why the address is shifted by one). The row is the one the library's `GFX10_DCC_64K_R_X_PATIDX` names for the console's
//! inputs (16 pipes, no RB+: `metaclear::PIPES_LOG2`, the game's `NonRbPlus`): `16 pipes N bpe pa` is pattern row 23, 24, 25, 26, 27 for 1, 2, 4, 8,
//! 16 bytes an element when the metadata is pipe aligned (T# `Meta Pipe Aligned`), `4+ pipes N bpe ua` is row 7, 6, 2, 3, 4 when it is not. Only
//! these ten rows are copied (below, each with the line of the table it is). The meta block is 4 KiB for every element size of these modes
//! (`dccextent::meta_block`), so the nibble address has 13 bits and entries 13 to 16 of every one of the ten rows are 0 (checked in the table).
//!
//! What stays unaddressed (named, never guessed): the library's table is of `ADDR_SW_64KB_R_X` only (another mode takes `GFX10_DCC_VAR_R_X_PATIDX`,
//! which the engine does not copy), and a surface of more than one sample has no DCC pattern (`texture_dcc_keys_mode_unaddressed`); the keys of the
//! mip tail levels (`texture_dcc_keys_tail_unaddressed`) are addressed only when the tail's one block is one byte throughout. That is the place of a *key*. A whole
//! fill of comp to single needs no key place (`uniform_singles`): it covers every mode that has DCC, every sample count and the tail's levels.
//!
//! The mips: the table has no mip input; addrlib sizes every mip with the same meta block and `HwlComputeDccInfo` gives each mip's `offset` and pitch
//! (`dccextent::dcc_chain`), so a level before the tail is addressed with its own coordinates at its own offset (best evidence, owner G391: no source
//! says the hardware computes it another way; named here and in the report).
//!
//! What a key byte says (the sources `dcckeys.rs` cites: Mesa `si_pipe.h` `DCC_CODE`, PAL `Gfx9DccClearColor`): 0xFF the data bytes are the texels;
//! 0x00 0x40 0x80 0xC0 a fast cleared block (the colour of the code); 0x10 comp to single (the colour is in the first texel of the 256 byte block of data,
//! `block_origin`: Mesa radv `radv_meta_clear.c` stores it there, `radv_cmd_buffer.c`: "the hardware gets the value from the image directly"); 0x20 the colour
//! is in the writer's clear registers (`dcckeys.rs::register_value`); any other byte is a block the hardware compressed.
//!
//! Cost: once per DCC texture made from keys, one pass over the texture's tiles (a tile is the pixel group no entry of the row splits: 8x8, 8x4 or 4x4):
//! three table lookups and two xors a tile (`parity` is linear over xor, so the offset of a tile is `fx[x] ^ fy[y] ^ fz[z]`); 3840x2160 RGBA16F is
//! 259200 tiles. No GPU work, no per-frame work.

use crate::gpu::native_frame::dccextent::{self, Chain};
use std::collections::BTreeMap;

/// One entry of a pattern row: the x, y and slice bits whose parity is the nibble address bit.
type Entry = (u16, u16, u16);

/// The nibble address bits 1 to 12 of one pattern row (bit 0 is 0 in all of them).
type Row = [Entry; 12];

/// `GFX10_DCC_64K_R_X_SW_PATTERN` rows 7, 6, 2, 3, 4 (`4+ pipes 1, 2, 4, 8, 16 bpe ua`) and rows 23, 24, 25, 26, 27 (`16 pipes 1, 2, 4, 8, 16 bpe pa`).
const ROWS: [Row; 10] = [
    // pattern row 7: X3^Y3 X4^Y4 X5 Y5 X6 Y6 X7 Y7 X8 Y8 X9 Y9
    [(0x8, 0x8, 0x0), (0x10, 0x10, 0x0), (0x20, 0x0, 0x0), (0x0, 0x20, 0x0), (0x40, 0x0, 0x0), (0x0, 0x40, 0x0), (0x80, 0x0, 0x0), (0x0, 0x80, 0x0), (0x100, 0x0, 0x0), (0x0, 0x100, 0x0), (0x200, 0x0, 0x0), (0x0, 0x200, 0x0)],
    // pattern row 6: X3^Y3 X4 Y4 X5 Y5 X6 Y6 X7 Y7 X8 Y8 X9
    [(0x8, 0x8, 0x0), (0x10, 0x0, 0x0), (0x0, 0x10, 0x0), (0x20, 0x0, 0x0), (0x0, 0x20, 0x0), (0x40, 0x0, 0x0), (0x0, 0x40, 0x0), (0x80, 0x0, 0x0), (0x0, 0x80, 0x0), (0x100, 0x0, 0x0), (0x0, 0x100, 0x0), (0x200, 0x0, 0x0)],
    // pattern row 2: X3 Y3 X4 Y4 X5 Y5 X6 Y6 X7 Y7 X8 Y8
    [(0x8, 0x0, 0x0), (0x0, 0x8, 0x0), (0x10, 0x0, 0x0), (0x0, 0x10, 0x0), (0x20, 0x0, 0x0), (0x0, 0x20, 0x0), (0x40, 0x0, 0x0), (0x0, 0x40, 0x0), (0x80, 0x0, 0x0), (0x0, 0x80, 0x0), (0x100, 0x0, 0x0), (0x0, 0x100, 0x0)],
    // pattern row 3: Y2 X3 Y3 X4 Y4 X5 Y5 X6 Y6 X7 Y7 X8
    [(0x0, 0x4, 0x0), (0x8, 0x0, 0x0), (0x0, 0x8, 0x0), (0x10, 0x0, 0x0), (0x0, 0x10, 0x0), (0x20, 0x0, 0x0), (0x0, 0x20, 0x0), (0x40, 0x0, 0x0), (0x0, 0x40, 0x0), (0x80, 0x0, 0x0), (0x0, 0x80, 0x0), (0x100, 0x0, 0x0)],
    // pattern row 4: X2 Y2 X3 Y3 X4 Y4 X5 Y5 X6 Y6 X7 Y7
    [(0x4, 0x0, 0x0), (0x0, 0x4, 0x0), (0x8, 0x0, 0x0), (0x0, 0x8, 0x0), (0x10, 0x0, 0x0), (0x0, 0x10, 0x0), (0x20, 0x0, 0x0), (0x0, 0x20, 0x0), (0x40, 0x0, 0x0), (0x0, 0x40, 0x0), (0x80, 0x0, 0x0), (0x0, 0x80, 0x0)],
    // pattern row 23: X6 Y6 X7 Y7 X8 Y8 X9 Y9 X3^Y3^Z3 Z2^X4^Y4 Z1^Y5^X6 Z0^X5^Y6
    [(0x40, 0x0, 0x0), (0x0, 0x40, 0x0), (0x80, 0x0, 0x0), (0x0, 0x80, 0x0), (0x100, 0x0, 0x0), (0x0, 0x100, 0x0), (0x200, 0x0, 0x0), (0x0, 0x200, 0x0), (0x8, 0x8, 0x8), (0x10, 0x10, 0x4), (0x40, 0x20, 0x2), (0x20, 0x40, 0x1)],
    // pattern row 24: Y4 X6 Y6 X7 Y7 X8 Y8 X9 X3^Y3^Z3 Z2^X4^Y4 Z1^Y5^X6 Z0^X5^Y6
    [(0x0, 0x10, 0x0), (0x40, 0x0, 0x0), (0x0, 0x40, 0x0), (0x80, 0x0, 0x0), (0x0, 0x80, 0x0), (0x100, 0x0, 0x0), (0x0, 0x100, 0x0), (0x200, 0x0, 0x0), (0x8, 0x8, 0x8), (0x10, 0x10, 0x4), (0x40, 0x20, 0x2), (0x20, 0x40, 0x1)],
    // pattern row 25: X3 Y4 X6 Y6 X7 Y7 X8 Y8 X3^Y3^Z3 Z2^X4^Y4 Z1^Y5^X6 Z0^X5^Y6
    [(0x8, 0x0, 0x0), (0x0, 0x10, 0x0), (0x40, 0x0, 0x0), (0x0, 0x40, 0x0), (0x80, 0x0, 0x0), (0x0, 0x80, 0x0), (0x100, 0x0, 0x0), (0x0, 0x100, 0x0), (0x8, 0x8, 0x8), (0x10, 0x10, 0x4), (0x40, 0x20, 0x2), (0x20, 0x40, 0x1)],
    // pattern row 26: Y2 X3 Y4 X6 Y6 X7 Y7 X8 X3^Y3^Z3 Z2^X4^Y4 Z1^Y5^X6 Z0^X5^Y6
    [(0x0, 0x4, 0x0), (0x8, 0x0, 0x0), (0x0, 0x10, 0x0), (0x40, 0x0, 0x0), (0x0, 0x40, 0x0), (0x80, 0x0, 0x0), (0x0, 0x80, 0x0), (0x100, 0x0, 0x0), (0x8, 0x8, 0x8), (0x10, 0x10, 0x4), (0x40, 0x20, 0x2), (0x20, 0x40, 0x1)],
    // pattern row 27: X2 Y2 X3 Y4 X6 Y6 X7 Y7 X3^Y3^Z3 Z2^X4^Y4 Z1^Y5^X6 Z0^X5^Y6
    [(0x4, 0x0, 0x0), (0x0, 0x4, 0x0), (0x8, 0x0, 0x0), (0x0, 0x10, 0x0), (0x40, 0x0, 0x0), (0x0, 0x40, 0x0), (0x80, 0x0, 0x0), (0x0, 0x80, 0x0), (0x8, 0x8, 0x8), (0x10, 0x10, 0x4), (0x40, 0x20, 0x2), (0x20, 0x40, 0x1)],
];

/// The refusal name of a mode or sample count the library's table does not cover.
pub const MODE_UNADDRESSED: &str = "texture_dcc_keys_mode_unaddressed";
/// The refusal name of a mip tail whose block is not one byte throughout.
pub const TAIL_UNADDRESSED: &str = "texture_dcc_keys_tail_unaddressed";

/// The width and height in texels of the 256 byte block of data one DCC key stands for, by element size (`elem_log2` 0 to 4): addrlib's `Block256_2d`
/// (`{16, 16}, {16, 8}, {8, 8}, {8, 4}, {4, 4}`, AMD, MIT; `Lib::Block256_2d` in `addrlib2.cpp`), which `Gfx10Lib::HwlComputeDccInfo` returns as
/// `compressBlkWidth` and `compressBlkHeight` for a thin surface. Mesa radv's comp to single clear (`radv_meta_clear.c`,
/// `build_clear_dcc_comp_to_single_shader`: "storing the clear value at the beginning of every 256B block", the texel at `block id * dcc block size`,
/// with `dcc_block_width` and `dcc_block_height` the library's) puts the colour in the first texel of this rectangle, so the first texel of a key's
/// block is `(x - x % w, y - y % h)` of any texel of the block, whatever the key's own pixel group (`tile_of`) is (a 1 or 2 byte element's keys are of
/// 8x8 pixel groups that are not rectangular blocks: their footprint is several groups, and each group takes the colour of the block it lies in).
pub fn block_dims(elem_log2: u32) -> Option<(u32, u32)> {
    const BLOCK256_2D: [(u32, u32); 5] = [(16, 16), (16, 8), (8, 8), (8, 4), (4, 4)];
    BLOCK256_2D.get(elem_log2 as usize).copied()
}

/// The first texel of the 256 byte block that holds the texel `(x, y)`: where comp to single keeps its colour (`block_dims`).
pub fn block_origin(elem_log2: u32, x: u32, y: u32) -> Option<(u32, u32)> {
    let (w, h) = block_dims(elem_log2)?;
    Some((x - x % w, y - y % h))
}

/// The pattern row of an element size (`elem_log2` 0 to 4) and pipe alignment.
fn row_of(elem_log2: u32, pipe_aligned: bool) -> Option<&'static Row> {
    (elem_log2 <= 4).then(|| &ROWS[if pipe_aligned { 5 } else { 0 } + elem_log2 as usize])
}

/// The pixel group no entry of the row splits: `2^lowest x bit` by `2^lowest y bit` over every entry. Every texel of a tile has the same key.
fn tile_of(row: &Row) -> (u32, u32) {
    let (xs, ys) = row.iter().fold((0u16, 0u16), |(x, y), e| (x | e.0, y | e.1));
    (1 << xs.trailing_zeros(), 1 << ys.trailing_zeros())
}

/// The parity of the entry's bits of one coordinate: bit `k - 1` of the byte offset is bit `k` of the nibble address.
fn axis(row: &Row, coord: u32, pick: impl Fn(&Entry) -> u16) -> u16 {
    row.iter().enumerate().fold(0u16, |acc, (i, e)| acc | ((((coord & u32::from(pick(e))).count_ones() & 1) as u16) << i))
}

/// The byte offset in the 4 KiB meta block of the texel (x, y) of slice z, before the pipe xor: `blkOffset >> 1` of `HwlComputeDccAddrFromCoord`.
pub fn key_offset(elem_log2: u32, pipe_aligned: bool, x: u32, y: u32, z: u32) -> Option<u32> {
    let row = row_of(elem_log2, pipe_aligned)?;
    Some(u32::from(axis(row, x, |e| e.0) ^ axis(row, y, |e| e.1) ^ axis(row, z, |e| e.2)))
}

/// The tile (width, height) in texels of an element size and pipe alignment.
pub fn tile_dims(elem_log2: u32, pipe_aligned: bool) -> Option<(u32, u32)> {
    row_of(elem_log2, pipe_aligned).map(tile_of)
}

/// The pipe xor of a metadata base address: `((pipeXor & ((1 << numPipesLog2) - 1)) << pipeInterleaveLog2) & blkMask` of `HwlComputeDccAddrFromCoord`, with
/// the pipe xor the tile swizzle Mesa ORs into the metadata address (`ac_set_mutable_tex_desc_fields`: `meta_va |= swizzle << 8`, masked by the metadata
/// alignment), 16 pipes (bits 8 to 11) and the 4 KiB block (mask 0xFFF).
pub fn pipe_xor(meta_base: u64) -> u32 {
    (meta_base & 0xF00) as u32
}

/// The start of the allocation a metadata address names: the tile swizzle bits are not part of the address.
pub fn aligned_base(meta_base: u64) -> u64 {
    meta_base & !0xFFF
}

/// What a texture's keys are walked over.
#[derive(Clone, Debug)]
pub struct Shape {
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub levels: u32,
    /// Bytes an element.
    pub bytes: u32,
    pub sw_mode: u32,
    pub samples: u32,
    pub pipe_aligned: bool,
    /// The first level in the mip tail (`levels` when there is none): the texel layout's, as `texture_dcc_meta` sizes the metadata by.
    pub first_tail: u32,
    /// The (width, height) of every level, the layout's.
    pub mips: Vec<(u32, u32)>,
}

/// A rectangle of one level and layer, in texels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub level: u32,
    pub layer: u32,
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// What one walk over the tiles found.
#[derive(Debug)]
pub struct Walked {
    /// The tile size in texels.
    pub tile: (u32, u32),
    /// The key bytes some tile has.
    pub seen: [bool; 256],
    /// The first key that is neither data, a clear code, comp to single nor register (a block the hardware compressed): the byte and its offset in the keys.
    pub first_bad: Option<(u8, u64)>,
    /// The rectangles of every key byte except 0xFF (a run of tiles of one tile row with that key), in walk order.
    pub rects: BTreeMap<u8, Vec<Rect>>,
}

/// The swizzle modes a comp to single fill of a whole image is composed for: the render-target-optimized X modes `dccextent` sizes the metadata of (`4KB_R_X`, `64KB_R_X`
/// and `64KB_Z_X`). The library asserts `IsRtOptSwizzle` for DCC (`HwlComputeDccInfo`), so another mode (S_X, D_X, the non-X modes, linear, 256B) has no DCC and a
/// metadata fill over it is no source of keys; `VAR_R_X` has a block size that is a chip value no register carries (`dccextent.rs`). The colour of a comp to single block
/// is in the first texel of its 256 byte block (`block_origin`), which is addrlib's `Block256_2d` of the element size and does not depend on the mode, so a whole fill
/// needs no key place: the mode only has to be one that has DCC.
pub fn single_mode_known(sw_mode: u32) -> bool {
    matches!(sw_mode, dccextent::SW_4KB_R_X | dccextent::SW_64KB_R_X | dccextent::SW_64KB_Z_X)
}

/// The tiles of an image every key of which is comp to single (a whole fill of 0x10 over its metadata): one tile for each 256 byte block (`block_dims`) of every level
/// and layer, clipped to the level, and the first texel of each (where its colour is). No key is read or placed: whatever the key's place, every block takes the colour
/// of its first texel.
#[derive(Debug)]
pub struct SingleTiles {
    pub tile: (u32, u32),
    pub singles: Vec<Rect>,
    pub origins: Vec<(u32, u32)>,
}

/// [`SingleTiles`] of `shape` for every level (the tail's too), layer and sample count of it. Cost: one pass over the blocks of the image, a few additions each.
///
/// What each value of the shape gets (every one the shape can hold):
/// * `sw_mode`: `single_mode_known`, else `MODE_UNADDRESSED` (no DCC in that mode, above).
/// * `bytes`: 1, 2, 4, 8, 16 have a `Block256_2d` row; anything else is `EXTENT_UNPROVEN` (addrlib's table has five rows and a CB or T# element is at most 128 bits, so no
///   format a game can bind has another size).
/// * `samples`: 1, 2, 4 and 8. Each sample is its own plane of the Vulkan image (`msaaimg`: one plane per sample), the colour of a block is the first texel of the block in
///   every sample plane (Mesa radv `radv_clear_dcc_comp_to_single` writes the clear value to every sample of the block's first texel), so the tiles are the same for every
///   count and the copies of `dcccompose.rs` move every sample of a region at once. A multisampled image has one level (`target_mip_chain_msaa`).
/// * levels before the mip tail: the level's own texel coordinates and block grid (`dccextent.rs`: no source says the hardware computes it another way).
/// * levels in the mip tail: the same grid. The tail's levels sit at tail coordinates (`detile.rs`, `MipLayout::tail`) that are whole multiples of `Block256_2d`, so a tail
///   level's 256 byte blocks are the blocks of its own coordinates and the first texel of each is a texel of the level (the colour is never in another level or padding).
pub fn uniform_singles(shape: &Shape) -> Result<SingleTiles, &'static str> {
    use crate::gpu::native_frame::metaclear::name;
    if !single_mode_known(shape.sw_mode) {
        return Err(MODE_UNADDRESSED);
    }
    if !shape.bytes.is_power_of_two() || shape.bytes > 16 || shape.mips.len() != shape.levels as usize || shape.levels == 0 || shape.layers == 0
        || shape.width == 0 || shape.height == 0 || !matches!(shape.samples, 1 | 2 | 4 | 8) || (shape.samples > 1 && shape.levels > 1)
    {
        return Err(name::EXTENT_UNPROVEN);
    }
    let (bw, bh) = block_dims(shape.bytes.trailing_zeros()).ok_or(name::EXTENT_UNPROVEN)?;
    let mut singles = Vec::new();
    for level in 0..shape.levels {
        let (mw, mh) = shape.mips[level as usize];
        if mw == 0 || mh == 0 {
            return Err(name::EXTENT_UNPROVEN);
        }
        singles.reserve(mw.div_ceil(bw) as usize * mh.div_ceil(bh) as usize * shape.layers as usize);
        for layer in 0..shape.layers {
            let mut y = 0;
            while y < mh {
                let mut x = 0;
                while x < mw {
                    singles.push(Rect { level, layer, x, y, w: bw.min(mw - x), h: bh.min(mh - y) });
                    x += bw;
                }
                y += bh;
            }
        }
    }
    let origins = singles.iter().map(|r| (r.x, r.y)).collect();
    Ok(SingleTiles { tile: (bw, bh), singles, origins })
}

/// Whether a key byte is one a source gives a meaning (data, the four clear codes, comp to single, register).
pub fn key_known(b: u8) -> bool {
    matches!(b, 0xFF | 0x00 | 0x40 | 0x80 | 0xC0 | 0x10 | 0x20)
}

struct Runs<'a> {
    w: &'a mut Walked,
    open: Option<(u8, Rect)>,
}

impl Runs<'_> {
    fn close(&mut self) {
        if let Some((key, r)) = self.open.take() {
            self.w.rects.entry(key).or_default().push(r);
        }
    }

    fn tile(&mut self, key: u8, r: Rect) {
        if key == 0xFF {
            return self.close();
        }
        if let Some((k, open)) = &mut self.open {
            if *k == key && open.y == r.y && open.x + open.w == r.x {
                open.w += r.w;
                return;
            }
        }
        self.close();
        self.open = Some((key, r));
    }
}

/// Walks every tile of every level before the tail of every layer, and the tail if it is one byte throughout (`TAIL_UNADDRESSED` otherwise). `keys` are the
/// bytes from `aligned_base(meta_base)`, `xor` is `pipe_xor(meta_base)`. A tile outside the image is never looked at (padding keys are not read).
/// Errors: `MODE_UNADDRESSED`, `TAIL_UNADDRESSED`, or `EXTENT_UNPROVEN` when the keys end before a place.
pub fn walk(shape: &Shape, keys: &[u8], xor: u32) -> Result<Walked, &'static str> {
    use crate::gpu::native_frame::metaclear::name;
    if shape.sw_mode != dccextent::SW_64KB_R_X || shape.samples > 1 {
        return Err(MODE_UNADDRESSED);
    }
    if !shape.bytes.is_power_of_two() || shape.bytes > 16 || shape.mips.len() != shape.levels as usize {
        return Err(name::EXTENT_UNPROVEN);
    }
    let elem_log2 = shape.bytes.trailing_zeros();
    let row = row_of(elem_log2, shape.pipe_aligned).ok_or(name::EXTENT_UNPROVEN)?;
    let chain: Chain = dccextent::dcc_chain(shape.width, shape.height, shape.bytes, shape.sw_mode, shape.pipe_aligned, shape.levels, shape.first_tail)?;
    let (tw, th) = tile_of(row);
    let block = 1u64 << chain.block_log2;
    let mut walked = Walked { tile: (tw, th), seen: [false; 256], first_bad: None, rects: BTreeMap::new() };
    let key_at = |at: u64| keys.get(at as usize).copied().ok_or(name::EXTENT_UNPROVEN);
    let xor = (xor & 0xFFF) as u16;
    for level in 0..shape.first_tail {
        let place = chain.mips[level as usize];
        let (mw, mh) = shape.mips[level as usize];
        let (tiles_x, tiles_y) = (mw.div_ceil(tw), mh.div_ceil(th));
        let fx: Vec<u16> = (0..tiles_x).map(|t| axis(row, t * tw, |e| e.0)).collect();
        for layer in 0..shape.layers {
            let fz = axis(row, layer, |e| e.2);
            let mut runs = Runs { w: &mut walked, open: None };
            for ty in 0..tiles_y {
                let y = ty * th;
                let fy = axis(row, y, |e| e.1) ^ fz ^ xor;
                let by = u64::from(y / chain.block_h) * place.pitch_blocks;
                for tx in 0..tiles_x {
                    let x = tx * tw;
                    let at = u64::from(layer) * chain.slice_bytes + place.offset + (by + u64::from(x / chain.block_w)) * block + u64::from(fx[tx as usize] ^ fy);
                    let key = key_at(at)?;
                    runs.w.seen[key as usize] = true;
                    if !key_known(key) && runs.w.first_bad.is_none() {
                        runs.w.first_bad = Some((key, at));
                    }
                    runs.tile(key, Rect { level, layer, x, y, w: tw.min(mw - x), h: th.min(mh - y) });
                }
                runs.close();
            }
        }
    }
    if shape.first_tail < shape.levels {
        // The tail's one block (at the slice's start): every byte of it, in every layer, must be one key (no source gives the key place of a tail level).
        let block_len = block as usize;
        let first = key_at(0)?;
        for layer in 0..shape.layers {
            let at = (u64::from(layer) * chain.slice_bytes) as usize;
            let tail = keys.get(at..at + block_len).ok_or(name::EXTENT_UNPROVEN)?;
            if tail.iter().any(|&b| b != first) {
                return Err(TAIL_UNADDRESSED);
            }
        }
        walked.seen[first as usize] = true;
        if !key_known(first) {
            walked.first_bad.get_or_insert((first, 0));
        }
        if first != 0xFF {
            for level in shape.first_tail..shape.levels {
                let (mw, mh) = shape.mips[level as usize];
                for layer in 0..shape.layers {
                    // Every tile of the level is the tail block's one key: one rectangle a layer.
                    walked.rects.entry(first).or_default().push(Rect { level, layer, x: 0, y: 0, w: mw, h: mh });
                }
            }
        }
    }
    Ok(walked)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_the_ten_the_library_names() {
        // Entry 0 of every row is 0 and the table has no bit above the 4 KiB block's 12 (entries 13 to 16 of these rows are 0 in the header).
        assert_eq!(ROWS.len(), 10);
        for (i, r) in ROWS.iter().enumerate() {
            assert_eq!(r.len(), 12, "row {i}");
        }
        // Tile sizes: 8x8 for 1, 2 and 4 byte elements, 8x4 for 8, 4x4 for 16 (both alignments).
        for pa in [false, true] {
            assert_eq!([0, 1, 2, 3, 4].map(|e| tile_dims(e, pa).unwrap()), [(8, 8), (8, 8), (8, 8), (8, 4), (4, 4)], "pa {pa}");
        }
    }

    /// live18 unit D2: a shape of `bytes` byte texels, `w` x `h`, `levels` levels (each half the one before), `layers` layers, from mode 64KB_R_X.
    fn shape(bytes: u32, w: u32, h: u32, levels: u32, layers: u32, first_tail: u32) -> Shape {
        Shape { width: w, height: h, layers, levels, bytes, sw_mode: dccextent::SW_64KB_R_X, samples: 1, pipe_aligned: true, first_tail,
            mips: (0..levels).map(|i| ((w >> i).max(1), (h >> i).max(1))).collect() }
    }

    /// The texels the tiles of one cell cover.
    fn area(t: &SingleTiles, level: u32, layer: u32) -> u64 {
        t.singles.iter().filter(|r| r.level == level && r.layer == layer).map(|r| u64::from(r.w) * u64::from(r.h)).sum()
    }

    /// A whole comp to single fill tiles every texel of every level and layer once, by the 256 byte block of the element size, and the colour of a tile is its own
    /// corner (the tile is the block).
    #[test]
    fn a_whole_fill_tiles_every_texel_of_every_level_and_layer_once() {
        let s = shape(4, 100, 70, 3, 2, 3);
        let t = uniform_singles(&s).unwrap();
        assert_eq!(t.tile, (8, 8));
        assert_eq!(t.singles.len(), t.origins.len());
        for level in 0..3u32 {
            let (w, h) = s.mips[level as usize];
            for layer in 0..2u32 {
                assert_eq!(area(&t, level, layer), u64::from(w) * u64::from(h), "level {level} layer {layer}");
                let tiles = t.singles.iter().filter(|r| r.level == level && r.layer == layer).count() as u32;
                assert_eq!(tiles, w.div_ceil(8) * h.div_ceil(8), "level {level} layer {layer}: one tile a block");
            }
        }
        for (r, o) in t.singles.iter().zip(&t.origins) {
            let (w, h) = s.mips[r.level as usize];
            assert!(r.x % 8 == 0 && r.y % 8 == 0 && r.x + r.w <= w && r.y + r.h <= h, "{r:?} is a block of its level");
            assert_eq!(*o, (r.x, r.y));
        }
    }

    /// Every element size: the tile is the size's `Block256_2d` (256 bytes of texels), the edge tile is clipped, the colour is the block's first texel.
    #[test]
    fn every_element_size_tiles_by_its_256_byte_block() {
        for (bytes, block) in [(1u32, (16u32, 16u32)), (2, (16, 8)), (4, (8, 8)), (8, (8, 4)), (16, (4, 4))] {
            let s = shape(bytes, 40, 21, 1, 1, 1);
            let t = uniform_singles(&s).unwrap();
            assert_eq!(t.tile, block, "{bytes} bytes");
            assert_eq!(u64::from(block.0 * block.1) * u64::from(bytes), 256);
            assert_eq!(t.singles.len() as u32, 40u32.div_ceil(block.0) * 21u32.div_ceil(block.1), "{bytes} bytes");
            assert_eq!(area(&t, 0, 0), 40 * 21, "{bytes} bytes");
            for (r, o) in t.singles.iter().zip(&t.origins) {
                assert_eq!(Some(*o), block_origin(bytes.trailing_zeros(), r.x, r.y));
                assert!(r.w <= block.0 && r.h <= block.1 && r.x + r.w <= 40 && r.y + r.h <= 21);
            }
        }
    }

    /// The mip tail's levels are tiled by their own blocks too (their tail coordinates are whole blocks, `detile.rs`): every texel of every tail level is in a tile, and a
    /// 1x1 level is one tile of one texel whose colour is that texel.
    #[test]
    fn the_mip_tail_levels_are_tiled_by_their_own_blocks() {
        let s = shape(4, 256, 256, 9, 2, 4);
        let t = uniform_singles(&s).unwrap();
        for level in 4..9u32 {
            for layer in 0..2u32 {
                let (w, h) = s.mips[level as usize];
                assert_eq!(area(&t, level, layer), u64::from(w) * u64::from(h), "tail level {level} layer {layer}");
            }
        }
        let last: Vec<_> = t.singles.iter().zip(&t.origins).filter(|(r, _)| r.level == 8).collect();
        assert_eq!(last.len(), 2, "one tile a layer");
        for (r, o) in last {
            assert_eq!(((r.w, r.h), *o), ((1, 1), (0, 0)));
        }
    }

    /// Every swizzle mode that has DCC and every sample count tile the same; what has no DCC or no layout is named.
    #[test]
    fn modes_and_sample_counts_and_what_has_no_layout() {
        let s = shape(4, 64, 64, 1, 1, 1);
        let base = uniform_singles(&s).unwrap();
        for mode in [dccextent::SW_4KB_R_X, dccextent::SW_64KB_R_X, dccextent::SW_64KB_Z_X] {
            let t = uniform_singles(&Shape { sw_mode: mode, ..s.clone() }).unwrap();
            assert_eq!((t.tile, t.singles.len()), (base.tile, base.singles.len()), "mode {mode}");
        }
        for samples in [2u32, 4, 8] {
            let t = uniform_singles(&Shape { samples, ..s.clone() }).unwrap();
            assert_eq!(t.singles.len(), base.singles.len(), "{samples} samples: the same blocks, every sample plane takes them");
        }
        let name = crate::gpu::native_frame::metaclear::name::EXTENT_UNPROVEN;
        for mode in [0u32, 1, 5, 9, 17, 21, 25, 26, 28, 31] {
            assert_eq!(uniform_singles(&Shape { sw_mode: mode, ..s.clone() }).unwrap_err(), MODE_UNADDRESSED, "mode {mode}");
        }
        for bytes in [0u32, 3, 6, 32] {
            assert_eq!(uniform_singles(&Shape { bytes, ..s.clone() }).unwrap_err(), name, "{bytes} bytes");
        }
        for samples in [0u32, 3, 16] {
            assert_eq!(uniform_singles(&Shape { samples, ..s.clone() }).unwrap_err(), name, "{samples} samples");
        }
        // A multisampled chain (addrlib rejects msaa with mipmaps), no layer, no extent, mips that are not the levels.
        let chain = shape(4, 64, 64, 2, 1, 2);
        assert_eq!(uniform_singles(&Shape { samples: 4, ..chain.clone() }).unwrap_err(), name);
        assert_eq!(uniform_singles(&Shape { layers: 0, ..s.clone() }).unwrap_err(), name);
        assert_eq!(uniform_singles(&Shape { width: 0, ..s.clone() }).unwrap_err(), name);
        assert_eq!(uniform_singles(&Shape { levels: 2, ..s.clone() }).unwrap_err(), name);
        assert!(single_mode_known(dccextent::SW_64KB_R_X) && !single_mode_known(0));
    }
}
