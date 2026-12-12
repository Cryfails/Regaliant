//! covcb2m4: the placement of CMASK nibbles and FMASK elements is addrlib's own address function, computed here from the table text by code that shares nothing with
//! the engine's (a reference that reads the cells as strings), for every sample count the console has.

use super::tables::{CMASK_64K_PATIDX, CMASK_SW_PATTERN, NIBBLE_01, NIBBLE_2, NIBBLE_3, NIBBLE_4, Z_X_1XAA_16_PIPES_PATINFO};
use super::*;
use crate::gpu::native_frame::metaclear::{self, AreaRect, MetaGeometry, SampleMap};
use std::collections::BTreeMap;

/// A table's cells read as text, once: for each offset bit the terms it xors, `(axis, bit)`.
struct RefPattern(Vec<Vec<(char, u32)>>);

impl RefPattern {
    fn new(cells: &[&str]) -> RefPattern {
        RefPattern(cells.iter().map(|cell| {
            if *cell == "0" {
                return Vec::new();
            }
            cell.split('^').map(|term| (term.chars().next().unwrap(), term[1..].parse().unwrap())).collect()
        }).collect())
    }

    /// The offset of the first `bits` bits: bit `i` is the xor of the coordinate bits the cell `i` names.
    fn offset(&self, bits: usize, x: u32, y: u32, z: u32) -> u32 {
        (0..bits).map(|i| {
            let v = self.0[i].iter().map(|&(axis, n)| match axis {
                'X' => (x >> n) & 1,
                'Y' => (y >> n) & 1,
                'Z' => (z >> n) & 1,
                other => panic!("axis {other}"),
            }).fold(0, |a, b| a ^ b);
            v << i
        }).sum()
    }
}

fn elem_log2_of(samples: u32) -> u32 {
    (metaclear::fmask_bpp(samples, samples) / 8).trailing_zeros()
}

/// `HwlComputeCmaskAddrFromCoord` (`pipeXor` 0) written from the quoted function: the byte offset from the plane's start and the bit position of a tile's nibble.
fn ref_cmask_pattern(samples: u32) -> RefPattern {
    // index = m_xmaskBaseIndex + fmaskElemLog2, m_xmaskBaseIndex = 4 + 4 * 4 (m_pipesLog2 4, MaxNumOfBppCMask 4); the non RB+ table.
    let index = 4 + 4 * 4 + elem_log2_of(samples) as usize;
    RefPattern::new(&CMASK_SW_PATTERN[CMASK_64K_PATIDX[index] as usize])
}

fn ref_cmask(pattern: &RefPattern, g: &MetaGeometry, x: u32, y: u32, slice: u32) -> (u64, u32) {
    // blkSizeLog2 = Log2(1024) + Log2(512) - 7 = 12, +1 for the nibble offset.
    let blk_offset = pattern.offset(13, x, y, slice);
    let (xb, yb) = (u64::from(x / g.block_w), u64::from(y / g.block_h));
    let blk_index = yb * g.blocks_x + xb;
    (g.slice_bytes() * u64::from(slice) + blk_index * g.block_bytes + u64::from(blk_offset >> 1), (blk_offset & 1) << 2)
}

/// The byte offset of an FMASK element: `GFX10_SW_64K_Z_X_1xaa_PATINFO[20 + elemLog2]`'s four nibble rows, the block index and the slice.
fn ref_fmask_pattern(samples: u32) -> RefPattern {
    let elem = elem_log2_of(samples);
    let info = Z_X_1XAA_16_PIPES_PATINFO[elem as usize];
    let mut cells: Vec<&str> = Vec::new();
    cells.extend(NIBBLE_01.iter().find(|r| r.0 == info[1]).unwrap().1);
    cells.extend(NIBBLE_2.iter().find(|r| r.0 == info[2]).unwrap().1);
    cells.extend(NIBBLE_3.iter().find(|r| r.0 == info[3]).unwrap().1);
    cells.extend(NIBBLE_4.iter().find(|r| r.0 == info[4]).unwrap().1);
    RefPattern::new(&cells)
}

fn ref_fmask(pattern: &RefPattern, g: &MetaGeometry, x: u32, y: u32, slice: u32) -> u64 {
    let offset = pattern.offset(16, x, y, slice);
    let (xb, yb) = (u64::from(x / g.block_w), u64::from(y / g.block_h));
    g.slice_bytes() * u64::from(slice) + (yb * g.blocks_x + xb) * g.block_bytes + u64::from(offset)
}

fn cmask_geometry(w: u32, h: u32) -> MetaGeometry {
    metaclear::cmask_geometry(w, h, 24, true, 1, false).unwrap()
}

fn fmask_geometry(w: u32, h: u32, samples: u32) -> MetaGeometry {
    metaclear::fmask_geometry(w, h, samples, samples, 24, 1, false).unwrap()
}

/// The tiles of rectangles of `cell` pixels, one `(layer, x, y)` each.
fn cells_of(rects: &[AreaRect], cell: u32) -> Vec<(u32, u32, u32)> {
    let mut out = Vec::new();
    for r in rects {
        for y in (r.y..r.y + r.h).step_by(cell as usize) {
            for x in (r.x..r.x + r.w).step_by(cell as usize) {
                out.push((r.layer, x, y));
            }
        }
    }
    out
}

/// Quoted from `gfx10SwizzlePattern.h`: the rows the console's CMASK and FMASK read. A cell mistyped in the tables fails here.
#[test]
fn covcb2m4_the_tables_are_the_headers() {
    // GFX10_CMASK_64K_PATIDX: `4, // 16 pipes 1 bpe pa` ... `4, // 16 pipes 8 bpe pa` (entries 20..=23), and `6, 6, 6, 7` for 64 pipes.
    assert_eq!(&CMASK_64K_PATIDX[20..24], &[4, 4, 4, 4]);
    assert_eq!(&CMASK_64K_PATIDX[28..], &[6, 6, 6, 7]);
    assert_eq!(CMASK_64K_PATIDX.len(), 32);
    // GFX10_CMASK_SW_PATTERN row 4 (`//4`).
    assert_eq!(CMASK_SW_PATTERN[4][..13], ["X3", "Y4", "X6", "Y6", "X7", "Y7", "X8", "Y8", "X9", "X3^Y3^Z3", "Z2^X4^Y4", "Z1^Y5^X6", "Z0^X5^Y6"]);
    assert!(CMASK_SW_PATTERN[4][13..].iter().all(|c| *c == "0"));
    // GFX10_SW_64K_Z_X_1xaa_PATINFO, `16 pipes 1 bpe` ... `16 pipes 16 bpe` (entries 20..=24).
    assert_eq!(Z_X_1XAA_16_PIPES_PATINFO, [[3, 12, 74, 1, 0], [3, 9, 74, 30, 0], [3, 10, 74, 31, 0], [3, 11, 74, 32, 0], [3, 7, 74, 33, 0]]);
    // The rows of the 1 byte element (12, 74, 1, 0) and the 4 byte element (10, 74, 31, 0).
    let n01 = |i: u16| NIBBLE_01.iter().find(|r| r.0 == i).unwrap().1;
    assert_eq!(n01(12), ["X0", "Y0", "X1", "Y1", "X2", "Y2", "X3", "Y4"]);
    assert_eq!(n01(10), ["0", "0", "X0", "Y0", "X1", "Y1", "X2", "Y2"]);
    assert_eq!(NIBBLE_2.iter().find(|r| r.0 == 74).unwrap().1, ["X3^Y3^Z3", "Z2^X4^Y4", "Z1^Y5^X6", "Z0^X5^Y6"]);
    assert_eq!(NIBBLE_3.iter().find(|r| r.0 == 1).unwrap().1, ["Y6", "X6", "Y7", "X7"]);
    assert_eq!(NIBBLE_3.iter().find(|r| r.0 == 31).unwrap().1, ["Y3", "X4", "Y6", "X6"]);
    assert_eq!(NIBBLE_4.iter().find(|r| r.0 == 0).unwrap().1, ["0", "0", "0", "0"]);
    // The console's index: m_xmaskBaseIndex 4 + 16 plus the FMASK element log2, for every FMASK element size.
    for e in 0..4 {
        assert_eq!(cmask_table_index(e), 20 + e as usize);
        assert_eq!(cmask_pattern_index(e), Some(4));
    }
    assert_eq!(cmask_pattern_index(4), None);
    // The constants the table selection rests on are the engine's geometry's.
    assert_eq!(PIPES_LOG2, 4);
    assert_eq!(CMASK_BLOCK_LOG2, 12);
}

/// The FMASK element of every sample count: 2 and 4 samples are one byte (`GetFmaskBpp` 8), 8 samples four (32).
#[test]
fn covcb2m4_the_fmask_element_of_every_sample_count() {
    assert_eq!([2, 4, 8].map(elem_log2_of), [0, 0, 2]);
    assert_eq!(metapattern_dim(), [(256, 256), (256, 128), (128, 128), (128, 64)]);
    for samples in [2u32, 4, 8] {
        let g = fmask_geometry(1000, 500, samples);
        assert_eq!((g.block_w, g.block_h), fmask_block_dim(elem_log2_of(samples)), "{samples}x");
    }
}

fn metapattern_dim() -> [(u32, u32); 4] {
    [0, 1, 2, 3].map(fmask_block_dim)
}

/// Every pattern is a bijection of its block: a tile (an element) has one nibble (one place) and no two share it, whatever the slice.
#[test]
fn covcb2m4_every_pattern_is_a_bijection_for_every_slice() {
    for slice in 0..40 {
        for elem in 0..4 {
            let tiles = cmask_tiles(elem, slice).unwrap();
            assert_eq!(tiles.len(), 8192);
            assert!(tiles.iter().all(|t| *t != u16::MAX));
        }
        for elem in 0..5 {
            let Some(els) = fmask_elements(elem, slice) else { continue };
            // Every element of the block is some pixel's, no two the same (the packed pixel (255, 255) is u16::MAX, so no sentinel is tested).
            let distinct: std::collections::BTreeSet<u16> = els.iter().copied().collect();
            assert_eq!(distinct.len(), els.len(), "elem {elem} slice {slice}");
        }
    }
    assert!(fmask_elements(5, 0).is_none() && cmask_tiles(4, 0).is_none());
}

/// The byte `l` of a 1 byte element dword is the pixel `(l & 1, l >> 1)` of a 2 by 2 quad (offset bits 0 and 1 are `X0` and `Y0`); a 4 byte element is one pixel.
#[test]
fn covcb2m4_an_fmask_dword_is_a_quad_of_byte_elements() {
    assert!(fmask_dword_is_quad(0));
    for elem in 1..4 {
        assert!(!fmask_dword_is_quad(elem));
    }
    for slice in 0..16 {
        let els = fmask_elements(0, slice).unwrap();
        for d in 0..(1usize << 14) {
            let (x0, y0) = ((els[4 * d] & 0xFF) as u32, (els[4 * d] >> 8) as u32);
            assert!(x0 % 2 == 0 && y0 % 2 == 0);
            for l in 0..4usize {
                assert_eq!((els[4 * d + l] & 0xFF) as u32, x0 + (l as u32 & 1));
                assert_eq!((els[4 * d + l] >> 8) as u32, y0 + (l as u32 >> 1));
            }
        }
    }
}

/// The pipe xor: a byte xor in the block, `((pipeXor & pipeMask) << 8) & blkMask` for the CMASK; the FMASK's adds two bank bits above the pipe and column bits.
#[test]
fn covcb2m4_the_pipe_xor_of_a_plane() {
    assert_eq!(cmask_pipe_xor_bytes(0), 0);
    assert_eq!(cmask_pipe_xor_bytes(0x5), 0x500);
    assert_eq!(cmask_pipe_xor_bytes(0x15), 0x500);
    assert_eq!(fmask_pipe_bank_xor_bytes(0x5), 0x500);
    assert_eq!(fmask_pipe_bank_xor_bytes(0xC5), 0xC500);
    // bankMask = ((1 << GetBankXorBits(16)) - 1) << (m_pipesLog2 + ColumnBits) = 0b11 << 6, pipeMask 0xF: 0xCF.
    assert_eq!(fmask_pipe_bank_xor_bytes(0xFFFF), 0xCF00);
    let (byte0, _) = cmask_nibble_address(0, 16, 24, 1, 0).unwrap();
    let (byte1, pos) = cmask_nibble_address(0, 16, 24, 1, 0x5).unwrap();
    assert_eq!(byte1, byte0 ^ 0x500);
    assert_eq!(pos, cmask_nibble_address(0, 16, 24, 1, 0).unwrap().1);
}

/// A CMASK fill word with eight different nibbles over the whole plane: every tile of the picture is placed in the nibble addrlib's address function names for it, for
/// every sample count and every array slice, and the tiles of the block padding outside the picture are dropped.
#[test]
fn covcb2m4_cmask_nibbles_are_placed_where_addrlib_puts_them_for_every_sample_count() {
    for samples in [1u32, 2, 4, 8] {
        let (w, h, layers) = (1500u32, 700u32, 3u32);
        let g = cmask_geometry(w, h);
        let total = g.slice_bytes() * u64::from(layers);
        // Eight distinct nibbles: nibble k of the word is k, so a tile's nibble names which nibble of the dword it sat in.
        let word = 0x7654_3210u32;
        // Eight different nibbles cannot be merged into rectangles: a run of more tiles than `TILE_RECT_CAP` is the named line, never a silent drop.
        assert_eq!(metaclear::cmask_tiles_in(&g, layers, w, h, samples, 0, total, word).err(), Some(metaclear::name::FILL_PARTIAL), "{samples}x whole plane");
        let pattern = ref_cmask_pattern(samples);
        // Runs of 0x600 bytes (3072 tiles) at the plane's start, across a block edge, across a slice edge and at its end.
        let runs = [(0u64, 0x600u64), (g.block_bytes - 0x300, g.block_bytes + 0x300), (g.blocks_x * g.block_bytes - 0x300, g.blocks_x * g.block_bytes + 0x300),
            (g.slice_bytes() - 0x300, g.slice_bytes() + 0x300), (total - 0x600, total)];
        for (lo, hi) in runs {
            let groups = metaclear::cmask_tiles_in(&g, layers, w, h, samples, lo, hi, word).unwrap();
            let mut got: BTreeMap<(u32, u32, u32), u8> = BTreeMap::new();
            for (nibble, rects) in &groups {
                for c in cells_of(rects, 8) {
                    assert!(got.insert(c, *nibble).is_none(), "{samples}x tile {c:?} placed twice");
                }
            }
            let mut want = BTreeMap::new();
            for layer in 0..layers {
                for y in (0..h).step_by(8) {
                    for x in (0..w).step_by(8) {
                        let (byte, pos) = ref_cmask(&pattern, &g, x, y, layer);
                        if (lo..hi).contains(&byte) {
                            want.insert((layer, x, y), ((word >> (8 * (byte % 4) as u32 + pos)) & 0xF) as u8);
                        }
                    }
                }
            }
            assert_eq!(got, want, "{samples}x {lo:#x}..{hi:#x}");
        }
    }
}

/// A fill that starts and ends inside blocks covers exactly the tiles whose nibbles lie in its bytes (the tiles of the other bytes are untouched), for every sample count.
#[test]
fn covcb2m4_a_cmask_fill_inside_a_block_covers_exactly_its_tiles() {
    for samples in [1u32, 2, 4, 8] {
        let (w, h, layers) = (2100u32, 1100u32, 2u32);
        let g = cmask_geometry(w, h);
        let total = g.slice_bytes() * u64::from(layers);
        // Starts 0x37c bytes into block 0 and ends 0x104 bytes into block 6 of slice 1 (dword aligned, neither at a block start).
        for &(lo, hi) in &[(0x37Cu64, 0x97Cu64), (0x4, 0x8), (g.slice_bytes() - 0x10, g.slice_bytes() + 0x5F8), (0x1000, 0x1004), (total - 4, total), (5 * 0x1000 + 0x37C, 5 * 0x1000 + 0x6F8)] {
            let word = 0xB0C0_D0E0u32;
            let groups = metaclear::cmask_tiles_in(&g, layers, w, h, samples, lo, hi, word).unwrap();
            let mut got: BTreeMap<(u32, u32, u32), u8> = BTreeMap::new();
            for (nibble, rects) in &groups {
                for c in cells_of(rects, 8) {
                    assert!(got.insert(c, *nibble).is_none());
                }
            }
            let pattern = ref_cmask_pattern(samples);
            let mut want = BTreeMap::new();
            for layer in 0..layers {
                for y in (0..h).step_by(8) {
                    for x in (0..w).step_by(8) {
                        let (byte, pos) = ref_cmask(&pattern, &g, x, y, layer);
                        if (lo..hi).contains(&byte) {
                            want.insert((layer, x, y), ((word >> (8 * (byte % 4) as u32 + pos)) & 0xF) as u8);
                        }
                    }
                }
            }
            assert_eq!(got, want, "{samples}x {lo:#x}..{hi:#x}");
        }
    }
}

/// A run that is not whole dwords or leaves the plane is the named hole; whole blocks of one nibble are the block grid's (`blocks_area`), no placement.
#[test]
fn covcb2m4_a_cmask_run_the_plane_cannot_place_is_named() {
    let g = cmask_geometry(1500, 700);
    let total = g.slice_bytes();
    for (lo, hi) in [(1u64, 8u64), (0, 6), (8, 8), (0, total + 4), (total, total + 4)] {
        assert_eq!(metaclear::cmask_tiles_in(&g, 1, 1500, 700, 4, lo, hi, 0).err(), Some(metaclear::name::FILL_PARTIAL), "{lo}..{hi}");
    }
    let uniform = metaclear::cmask_plan(&Ok(g), 1, 1500, 700, 4, 0, g.block_bytes, 0, false, true).unwrap();
    assert_eq!(uniform.clear, metaclear::blocks_area(&g, 1, 1500, 700, 0, g.block_bytes).unwrap());
    // A plane that starts inside a block is not placed tile by tile; whole blocks of one state need no placement.
    assert_eq!(metaclear::cmask_plan(&Ok(g), 1, 1500, 700, 4, 4, 8, 0, false, false).err(), Some(metaclear::name::FILL_PARTIAL));
    assert!(metaclear::cmask_plan(&Ok(g), 1, 1500, 700, 4, 0, g.block_bytes, 0, false, false).is_ok());
}

/// The pixels a list of strided gathers reach, with the map each is gathered through.
fn gathered(gs: &[metaclear::LaneGather]) -> BTreeMap<(u32, u32, u32), u32> {
    let mut out = BTreeMap::new();
    for g in gs {
        for r in &g.rects {
            for j in 0..r.h {
                for i in 0..r.w {
                    let at = (r.layer, r.x + i * g.step, r.y + j * g.step);
                    assert!(out.insert(at, g.map.nibbles).is_none(), "pixel {at:?} gathered twice");
                }
            }
        }
    }
    out
}

/// An FMASK fill of every sample count: each pixel is gathered through the map of the byte its element lies on (addrlib's surface address of the FMASK), whole plane,
/// partial range inside blocks, bytes that are equal and bytes that differ, an identity lane that asks no gather, and nothing outside the range.
#[test]
fn covcb2m4_fmask_bytes_are_placed_on_their_pixels_for_every_sample_count() {
    // (samples, word): 2x bytes 0x02 (identity) 0x01 (swapped) 0x00 and 0x03; 4x 0xE4 (identity) 0x1B (reversed) 0x00 and 0xFF; 8x one map for every pixel.
    let cases: [(u32, u32); 6] = [(2, 0x0300_0102), (2, 0x0101_0101), (4, 0xFF00_1BE4), (4, 0x1B1B_1B1B), (8, 0x0123_4567), (8, 0x7654_3210)];
    for (samples, word) in cases {
        let (w, h, layers) = (420u32, 200u32, 2u32);
        let g = fmask_geometry(w, h, samples);
        let total = g.slice_bytes() * u64::from(layers);
        let lanes = metaclear::fmask_lane_maps(word, samples).unwrap();
        // addrlib's address of every pixel's element, once.
        let pattern = ref_fmask_pattern(samples);
        let mut addrs: Vec<(u32, u32, u32, u64)> = Vec::new();
        for layer in 0..layers {
            for y in 0..h {
                for x in 0..w {
                    addrs.push((layer, x, y, ref_fmask(&pattern, &g, x, y, layer)));
                }
            }
        }
        for &(lo, hi) in &[(0u64, total), (0x2A4, 0x1_2A08), (g.slice_bytes() - 0x40, g.slice_bytes() + 0x10000), (g.block_bytes, 3 * g.block_bytes), (total - 4, total)] {
            let gs = metaclear::fmask_gathers(&Ok(g), layers, w, h, samples, lo, hi, word, true).unwrap();
            let mut want: BTreeMap<(u32, u32, u32), u32> = BTreeMap::new();
            for &(layer, x, y, a) in &addrs {
                if !(lo..hi).contains(&a) {
                    continue;
                }
                // A byte element is the byte `a % 4` of its dword; a 4 byte element is the whole word.
                let map = if samples == 8 { lanes[0] } else { lanes[(a % 4) as usize] };
                if !map.is_identity() {
                    want.insert((layer, x, y), map.nibbles);
                }
            }
            assert_eq!(gathered(&gs), want, "{samples}x word {word:#010x} {lo:#x}..{hi:#x}");
            if lanes.iter().all(|m| m.is_identity()) {
                assert!(gs.is_empty());
            }
        }
    }
}

/// Bytes that differ are a gather for each non-identity lane of every second pixel (step 2); equal bytes are plain rectangles (step 1).
#[test]
fn covcb2m4_the_lanes_of_an_fmask_dword_are_strided_gathers() {
    let (w, h) = (256u32, 256u32);
    let g = fmask_geometry(w, h, 4);
    let whole = |word| metaclear::fmask_gathers(&Ok(g), 1, w, h, 4, 0, g.block_bytes, word, true).unwrap();
    // 0xE4 identity in byte 0 and byte 3 0xE4 too: lanes 1 and 2 are the gathers.
    let gs = whole(0xE41B_00E4);
    let lane_steps: Vec<(u32, u32)> = gs.iter().map(|g| (g.step, g.map.nibbles)).collect();
    assert_eq!(lane_steps.len(), 2, "{lane_steps:?}");
    assert!(gs.iter().all(|g| g.step == 2));
    // Equal bytes are one plain gather over the block.
    let plain = whole(0x1B1B_1B1B);
    assert_eq!(plain.len(), 1);
    assert_eq!((plain[0].step, plain[0].rects.clone()), (1, vec![AreaRect { layer: 0, x: 0, y: 0, w: 256, h: 256 }]));
    // All lanes identity: nothing.
    assert!(whole(0xE4E4_E4E4).is_empty());
    // An index no source names stays named, whichever lane holds it (2x: above 3; 8x: above 7).
    assert_eq!(metaclear::fmask_lane_maps(0x0000_0400, 2).err(), Some(metaclear::name::FMASK_CODE_UNNAMED));
    assert_eq!(metaclear::fmask_lane_maps(0x0000_0008, 8).err(), Some(metaclear::name::FMASK_CODE_UNNAMED));
    assert_eq!(metaclear::fmask_lane_maps(0, 1).err(), Some(metaclear::name::EXTENT_UNPROVEN));
    // The zero map is "FMASK cleared to 0".
    assert_eq!(metaclear::fmask_lane_maps(0, 4).unwrap()[2], SampleMap::zero(4));
}
