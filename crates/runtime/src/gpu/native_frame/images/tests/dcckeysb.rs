//! fixlive5b (`images/dcckeymap.rs`, `images/dcccompose.rs`, `images/dcckeys.rs`, the unknown writers' reach): the DCC keys of different kinds in one texture.
//! Plan, pure maps and records only (no device); the made-up T# words are `tests/dcckeys.rs`'s with the format as an argument.

use super::*;
use crate::gpu::native_frame::images::refill::dcccompose;
use crate::gpu::native_frame::images::refill::dcckeymap::{self, Rect, Shape};
use crate::gpu::native_frame::images::refill::dcckeys::{why, KeysMade, WriterProof};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};

/// An arena whose byte at address `a` is `pattern[a % pattern.len()]` (the metadata base of these tests is a multiple of 4096).
struct PatternArena {
    pattern: Vec<u8>,
    reads: Cell<u32>,
}

impl PatternArena {
    fn of(pattern: &[u8]) -> PatternArena {
        PatternArena { pattern: pattern.to_vec(), reads: Cell::new(0) }
    }
}

impl Arena for PatternArena {
    fn locate(&self, _r: GuestRange) -> Result<BufRef, &'static str> {
        Err(hole::ARENA_GAP)
    }
    fn save_hole(&self, _r: GuestRange) -> Option<&str> {
        None
    }
    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.reads.set(self.reads.get() + 1);
        for (i, b) in out.iter_mut().enumerate() {
            *b = self.pattern[(r.base as usize + i) % self.pattern.len()];
        }
        Ok(())
    }
}

/// A made-up T# of a DCC texture at `base`: `format` (the FORMAT field), `sw_mode`, pipe aligned or not, the metadata `0x10_0000` after the data.
fn words(base: u64, width: u32, height: u32, format: u32, sw_mode: u32, pipe_aligned: bool) -> [u32; 8] {
    let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    let (w, h) = (width - 1, height - 1);
    let meta = (base + 0x10_0000) >> 8;
    let on = DCC_ENABLE | DCC_ALPHA_ON_MSB | if pipe_aligned { DCC_PIPE_ALIGNED } else { 0 };
    [(base >> 8) as u32, (format << 20) | ((w & 3) << 30), (w >> 2) | (h << 14), dst | (sw_mode << 20) | (9 << 28), 0, 0, on | (((meta & 0xFF) as u32) << 24), (meta >> 8) as u32]
}

fn spec(format: u32, width: u32, height: u32, sw_mode: u32, pipe_aligned: bool) -> TextureSpec {
    texture_spec(&words(0x10_bf90_0000, width, height, format, sw_mode, pipe_aligned)).expect("a DCC T#")
}

fn live() -> NativeImages<ImageCensusOnly> {
    let mut s = NativeImages::<ImageCensusOnly>::with_diagnostics();
    s.retirement.live_retire = true;
    s
}

fn said(im: &NativeImages<ImageCensusOnly>) -> Vec<&'static str> {
    im.refills.meta_writes.said.iter().map(|(_, r)| *r).collect()
}

const FORMATS: [(u32, u32); 5] = [(1, 1), (7, 2), (56, 4), (71, 8), (77, 16)];

/// R1: the place of a key. Hand values from the header's rows (4 byte elements, rows 25 pipe aligned and 2 not), and for every one of the ten rows the
/// table is a whole 256 byte block of texels for each key: every offset below 4096, each hit by the same number of tiles, and that many tiles of texels is 256 bytes.
#[test]
fn dcc_key_offset_matches_the_addrlib_rows() {
    // Row 25 `0 X3 Y4 X6 Y6 X7 Y7 X8 Y8 X3^Y3^Z3 Z2^X4^Y4 Z1^Y5^X6 Z0^X5^Y6`: nibble bit k of the entry is byte bit k - 1.
    assert_eq!(dcckeymap::key_offset(2, true, 8, 0, 0), Some(0x101), "X3 is in entry 1 (byte bit 0) and in X3^Y3^Z3 (byte bit 8)");
    assert_eq!(dcckeymap::key_offset(2, true, 0, 16, 0), Some(0x202), "Y4 is in entry 2 (byte bit 1) and in Z2^X4^Y4 (byte bit 9)");
    assert_eq!(dcckeymap::key_offset(2, true, 0, 8, 0), Some(0x100), "Y3 is only in X3^Y3^Z3, byte bit 8");
    assert_eq!(dcckeymap::key_offset(2, true, 8, 8, 0), Some(1), "X3 and Y3 cancel in X3^Y3^Z3");
    assert_eq!(dcckeymap::key_offset(2, true, 0, 0, 1), Some(0x800), "Z0 is in Z0^X5^Y6, byte bit 11");
    assert_eq!(dcckeymap::key_offset(2, true, 0, 0, 8), Some(0x100), "Z3 is in X3^Y3^Z3");
    // Row 2 `0 X3 Y3 X4 Y4 ...` (4+ pipes, 4 bpe, not pipe aligned).
    assert_eq!(dcckeymap::key_offset(2, false, 8, 0, 0), Some(1));
    assert_eq!(dcckeymap::key_offset(2, false, 0, 8, 0), Some(2));
    assert_eq!(dcckeymap::key_offset(2, false, 16, 0, 0), Some(4));
    assert_eq!(dcckeymap::key_offset(5, true, 0, 0, 0), None, "no row above 16 byte elements");
    for pa in [false, true] {
        for (elem, (_, bytes)) in FORMATS.iter().enumerate() {
            let (tw, th) = dcckeymap::tile_dims(elem as u32, pa).unwrap();
            let (bw, bh, _) = {
                let (_, w, h) = crate::gpu::native_frame::dccextent::meta_block(elem as u32, 27, pa).unwrap();
                (w, h, 0)
            };
            let mut hits: BTreeMap<u32, u32> = BTreeMap::new();
            for ty in 0..bh / th {
                for tx in 0..bw / tw {
                    let off = dcckeymap::key_offset(elem as u32, pa, tx * tw, ty * th, 0).unwrap();
                    assert!(off < 4096, "row of {bytes} bytes pa {pa}: offset {off:#x}");
                    *hits.entry(off).or_default() += 1;
                }
            }
            assert_eq!(hits.len(), 4096, "{bytes} bytes pa {pa}: every key of the block is some tile's");
            let each = hits.values().next().copied().unwrap();
            assert!(hits.values().all(|&n| n == each), "{bytes} bytes pa {pa}: the tiles of a key are as many for every key");
            assert_eq!(u64::from(each) * u64::from(tw) * u64::from(th) * u64::from(*bytes), 256, "{bytes} bytes pa {pa}: a key is a 256 byte block of texels");
        }
    }
}

/// The pipe xor of the metadata address moves the key's place inside its block; a base with no tile swizzle reads what fixlive5 read.
#[test]
fn dcc_key_pipe_xor_moves_the_read_and_the_bytes() {
    assert_eq!(dcckeymap::pipe_xor(0x10_c090_0000), 0);
    assert_eq!(dcckeymap::pipe_xor(0x10_c090_0300), 0x300);
    assert_eq!(dcckeymap::aligned_base(0x10_c090_0300), 0x10_c090_0000);
    let shape = Shape { width: 64, height: 64, layers: 1, levels: 1, bytes: 4, sw_mode: 27, samples: 1, pipe_aligned: true, first_tail: 1, mips: vec![(64, 64)] };
    let tile = (3u32, 2u32);
    let off = dcckeymap::key_offset(2, true, tile.0 * 8, tile.1 * 8, 0).unwrap();
    let mut keys = vec![0xFFu8; 0x1000];
    keys[off as usize] = 0x00;
    let w = dcckeymap::walk(&shape, &keys, 0).unwrap();
    assert_eq!(w.rects[&0x00], vec![Rect { level: 0, layer: 0, x: 24, y: 16, w: 8, h: 8 }]);
    // The same tile with a swizzle: its key is read where the xor puts it.
    let mut keys = vec![0xFFu8; 0x1000];
    keys[(off ^ 0x300) as usize] = 0x40;
    let w = dcckeymap::walk(&shape, &keys, 0x300).unwrap();
    assert_eq!(w.rects[&0x40], vec![Rect { level: 0, layer: 0, x: 24, y: 16, w: 8, h: 8 }]);
    // Without the xor the same bytes name another tile (or none): the read moved.
    let w = dcckeymap::walk(&shape, &keys, 0).unwrap();
    assert!(w.rects.get(&0x40).is_none_or(|r| r != &[Rect { level: 0, layer: 0, x: 24, y: 16, w: 8, h: 8 }]));
}

/// Every one of the 256 values of a key byte, uniform and beside 0xFF.
#[test]
fn dcc_keys_every_byte_value_is_classified() {
    let s = spec(56, 64, 64, 27, true);
    for b in 0..=255u8 {
        // Every tile one key (the rule of fixlive5, on the tile keys).
        let arena = PatternArena::of(&[b]);
        let mut im = live();
        let made = im.texture_dcc_from_keys(&arena, &s);
        match b {
            0xFF => assert!(matches!(made, KeysMade::Plain), "{b:#x}"),
            0x00 | 0x40 | 0x80 | 0xC0 => assert!(matches!(made, KeysMade::Clear(_)), "{b:#x}"),
            0x10 => assert!(matches!(&made, KeysMade::Compose(c) if c.clears.is_empty() && c.singles.len() == 64), "{b:#x}"),
            0x20 => {
                assert!(matches!(made, KeysMade::Hole), "{b:#x}");
                assert_eq!(said(&im), [metaclear::name::TEXTURE_DCC_REGISTER_CLEAR_UNREAD]);
            }
            _ => {
                assert!(matches!(made, KeysMade::Hole), "{b:#x}");
                assert_eq!(said(&im), [metaclear::name::DCC_CODE_UNKNOWN], "{b:#x}");
            }
        }
        // Beside 0xFF (tile columns alternate: byte bit 0 of the place is X3).
        let arena = PatternArena::of(&[0xFF, b]);
        let mut im = live();
        let made = im.texture_dcc_from_keys(&arena, &s);
        match b {
            0xFF => assert!(matches!(made, KeysMade::Plain), "{b:#x}"),
            0x00 | 0x40 | 0x80 | 0xC0 => assert!(matches!(&made, KeysMade::Compose(c) if c.clears.len() == 1 && c.singles.is_empty()), "{b:#x}"),
            0x10 => assert!(matches!(&made, KeysMade::Compose(c) if c.clears.is_empty() && c.singles.len() == 32), "{b:#x}"),
            0x20 => assert_eq!(said(&im), [metaclear::name::TEXTURE_DCC_REGISTER_CLEAR_UNREAD], "{b:#x}"),
            _ => {
                assert!(matches!(made, KeysMade::Hole), "{b:#x}");
                assert_eq!(said(&im), [why::BLOCK_ENCODED], "{b:#x}");
            }
        }
    }
}

/// R1: keys of different kinds compose by tile, with the same answers as the plain rules where the keys are one.
#[test]
fn dcc_keys_mixed_compose_regions() {
    let s = spec(56, 64, 64, 27, true);
    // Columns of tiles alternate data and clear 0x00: 4 runs of one tile in each of the 8 tile rows.
    let arena = PatternArena::of(&[0xFF, 0x00]);
    let mut im = live();
    let KeysMade::Compose(c) = im.texture_dcc_from_keys(&arena, &s) else { panic!("compose") };
    assert_eq!(arena.reads.get(), 1, "one read of the metadata");
    assert_eq!(c.tile, (8, 8));
    assert_eq!(c.clears.len(), 1);
    let rects = &c.clears[0].1;
    assert_eq!(rects.len(), 32);
    assert!(rects.iter().all(|r| r.w == 8 && r.h == 8 && (r.x / 8) % 2 == 1 && r.level == 0 && r.layer == 0));
    assert_eq!(rects.iter().map(|r| r.y).collect::<BTreeSet<_>>(), (0..8).map(|i| i * 8).collect());
    // Two clear colours and data: 0x40 and 0x80 are other colours than 0x00; each its own entry, rectangles disjoint.
    let arena = PatternArena::of(&[0xFF, 0x00, 0x40, 0x80]);
    let mut im = live();
    let KeysMade::Compose(c) = im.texture_dcc_from_keys(&arena, &s) else { panic!("compose") };
    assert_eq!(c.clears.len(), 3);
    let mut seen = BTreeSet::new();
    for (_, rects) in &c.clears {
        for r in rects {
            assert!(seen.insert((r.x, r.y)), "tiles of two colours do not overlap");
        }
    }
    let n: usize = c.clears.iter().map(|(_, r)| r.iter().map(|r| (r.w / 8) as usize).sum::<usize>()).sum();
    assert_eq!(n, 48, "three of four tiles of the 64 are written");
    // Data and 0x10: singles are tiles of 8x8 (one DCC block each).
    let arena = PatternArena::of(&[0xFF, 0x10]);
    let mut im = live();
    let KeysMade::Compose(c) = im.texture_dcc_from_keys(&arena, &s) else { panic!("compose") };
    assert!(c.clears.is_empty());
    assert_eq!(c.singles.len(), 32);
    assert!(c.singles.iter().all(|r| r.w == 8 && r.h == 8 && (r.x / 8) % 2 == 1));
    // Must change nothing: every key 0xFF is the plain texture, every key 0x00 is the clear of fixlive5 (a tile's keys are the whole image's).
    let mut im = live();
    assert!(matches!(im.texture_dcc_from_keys(&PatternArena::of(&[0xFF]), &s), KeysMade::Plain));
    let mut im = live();
    assert!(matches!(im.texture_dcc_from_keys(&PatternArena::of(&[0x00]), &s), KeysMade::Clear(_)));
    // The garbage in the keys no texel of the image reaches (padding of the 512 x 512 texel meta block) refuses nothing: only the 8 x 8 tiles of the image are read.
    let mut keys = vec![0x37u8; 0x1000];
    for ty in 0..8u32 {
        for tx in 0..8u32 {
            keys[dcckeymap::key_offset(2, true, tx * 8, ty * 8, 0).unwrap() as usize] = 0xFF;
        }
    }
    let shape = Shape { width: 64, height: 64, layers: 1, levels: 1, bytes: 4, sw_mode: 27, samples: 1, pipe_aligned: true, first_tail: 1, mips: vec![(64, 64)] };
    let w = dcckeymap::walk(&shape, &keys, 0).unwrap();
    assert!(w.first_bad.is_none() && w.rects.is_empty() && w.seen.iter().filter(|&&x| x).count() == 1);
}

/// The walk places a key by level and layer: the slice stride, the level's offset in the chain and its own block pitch, all derived from `dcc_chain`.
#[test]
fn dcc_keys_walk_places_levels_and_layers() {
    use crate::gpu::native_frame::dccextent::dcc_chain;
    // 1100 x 1100 RGBA16F: three levels of 3, 2 and 1 columns of 512 texel blocks; two layers.
    let mips = vec![(1100, 1100), (550, 550), (275, 275)];
    let shape = Shape { width: 1100, height: 1100, layers: 2, levels: 3, bytes: 8, sw_mode: 27, samples: 1, pipe_aligned: true, first_tail: 3, mips: mips.clone() };
    let chain = dcc_chain(1100, 1100, 8, 27, true, 3, 3).unwrap();
    let mut keys = vec![0xFFu8; (chain.slice_bytes * 2) as usize];
    // The key of the texel (520, 260) of level 1, layer 1: block column 1 of 2, block row 1 of 5 -> (1, 1) in 512 x 256 blocks.
    let (x, y, z, level) = (520u32, 260u32, 1u32, 1usize);
    let place = chain.mips[level];
    let block = ((y / chain.block_h) as u64 * place.pitch_blocks + (x / chain.block_w) as u64) * 4096;
    let in_block = dcckeymap::key_offset(3, true, x, y, z).unwrap();
    let at = z as u64 * chain.slice_bytes + place.offset + block + u64::from(in_block);
    keys[at as usize] = 0x80;
    let w = dcckeymap::walk(&shape, &keys, 0).unwrap();
    assert_eq!(w.rects.len(), 1);
    assert_eq!(w.rects[&0x80], vec![Rect { level: 1, layer: 1, x: 520, y: 260, w: 8, h: 4 }], "the tile is 8 x 4 texels of 8 bytes");
    // A level's block pitch is its own: level 2 (275 wide) has one block column, level 0 three.
    assert_eq!([chain.mips[0].pitch_blocks, chain.mips[1].pitch_blocks, chain.mips[2].pitch_blocks], [3, 2, 1]);
    assert!(chain.mips[0].offset > chain.mips[1].offset && chain.mips[1].offset > chain.mips[2].offset, "the smallest level first");
    // A key array that ends before a place is the named extent refusal, not a panic.
    assert_eq!(dcckeymap::walk(&shape, &keys[..0x1000], 0).unwrap_err(), metaclear::name::EXTENT_UNPROVEN);
}

/// R6: the mip tail's keys are addressed when one byte throughout, a named refusal otherwise; the mode and sample count have no table.
#[test]
fn dcc_keys_tail_uniform_or_named_and_mode_and_msaa_unaddressed() {
    // 256 x 256 RGBA8, nine levels, first level of the tail is 4 (dccextent's oracle).
    let mips: Vec<(u32, u32)> = (0..9).map(|i| ((256u32 >> i).max(1), (256u32 >> i).max(1))).collect();
    let shape = Shape { width: 256, height: 256, layers: 1, levels: 9, bytes: 4, sw_mode: 27, samples: 1, pipe_aligned: true, first_tail: 4, mips };
    let chain = crate::gpu::native_frame::dccextent::dcc_chain(256, 256, 4, 27, true, 9, 4).unwrap();
    let len = chain.slice_bytes as usize;
    // Every byte of the tail's block (at the slice's start) 0x00 and the levels before it 0xFF: levels 4 to 8 are the clear colour.
    let mut keys = vec![0xFFu8; len];
    keys[..0x1000].fill(0x00);
    let w = dcckeymap::walk(&shape, &keys, 0).unwrap();
    let tail: Vec<u32> = w.rects[&0x00].iter().map(|r| r.level).collect();
    assert_eq!(tail, vec![4, 5, 6, 7, 8]);
    assert!(w.rects[&0x00].iter().all(|r| r.x == 0 && r.y == 0 && r.w == (256u32 >> r.level).max(1)));
    // A tail block of different bytes is not addressed.
    let mut keys = vec![0xFFu8; len];
    keys[..0x1000].fill(0x00);
    keys[7] = 0x40;
    assert_eq!(dcckeymap::walk(&shape, &keys, 0).unwrap_err(), dcckeymap::TAIL_UNADDRESSED);
    // 0xFF throughout the tail adds no rectangle.
    assert!(dcckeymap::walk(&shape, &vec![0xFFu8; len], 0).unwrap().rects.is_empty());
    // Mode and samples: no table.
    let other = Shape { sw_mode: 23, ..shape.clone() };
    assert_eq!(dcckeymap::walk(&other, &keys, 0).unwrap_err(), dcckeymap::MODE_UNADDRESSED);
    let msaa = Shape { samples: 4, ..shape };
    assert_eq!(dcckeymap::walk(&msaa, &keys, 0).unwrap_err(), dcckeymap::MODE_UNADDRESSED);
    // A texture in 4 KiB mode: keys of one byte are read as before; mixed keys are the named refusal.
    let s = spec(56, 64, 64, 23, true);
    let mut im = live();
    assert!(matches!(im.texture_dcc_from_keys(&PatternArena::of(&[0x00]), &s), KeysMade::Clear(_)));
    let mut im = live();
    assert!(matches!(im.texture_dcc_from_keys(&PatternArena::of(&[0xFF, 0x00]), &s), KeysMade::Hole));
    assert_eq!(said(&im), [dcckeymap::MODE_UNADDRESSED]);
}

/// R2 (fixlive5c): a comp to single key takes the colour of the first texel of its 256 byte block for every texel size: the tile itself for 4, 8 and 16 byte
/// texels, the corner of the 16x16 or 16x8 block the 8x8 pixel group lies in for 1 and 2 byte texels (addrlib `Block256_2d`).
#[test]
fn dcc_keys_singles_of_every_texel_size_take_the_colour_of_their_256_byte_block() {
    for (format, bytes) in FORMATS {
        let (bw, bh) = dcckeymap::block_dims(bytes.trailing_zeros()).expect("a block");
        assert_eq!(u64::from(bw * bh) * u64::from(bytes), 256, "{bytes} bytes: a block is 256 bytes of texels");
        for pa in [false, true] {
            let s = spec(format, 64, 64, 27, pa);
            let mut im = live();
            let made = im.texture_dcc_from_keys(&PatternArena::of(&[0x10]), &s);
            assert!(said(&im).is_empty(), "{bytes} bytes pa {pa}: {:?}", said(&im));
            let KeysMade::Compose(c) = made else { panic!("{bytes} bytes pa {pa}: compose") };
            let (tw, th) = c.tile;
            assert_eq!(c.singles.len() as u32, (64 / tw) * (64 / th), "{bytes} bytes pa {pa}: every tile");
            assert_eq!(c.origins.len(), c.singles.len());
            let mut blocks = BTreeSet::new();
            for (r, o) in c.singles.iter().zip(&c.origins) {
                assert!(o.0 % bw == 0 && o.1 % bh == 0, "{bytes} bytes: the origin is a block's corner");
                assert!(o.0 <= r.x && r.x < o.0 + bw && o.1 <= r.y && r.y < o.1 + bh, "{bytes} bytes: the tile ({},{}) lies in the block of origin {o:?}", r.x, r.y);
                assert_eq!(*o, dcckeymap::block_origin(bytes.trailing_zeros(), r.x, r.y).unwrap());
                blocks.insert(*o);
            }
            assert_eq!(blocks.len() as u32, (64 / bw) * (64 / bh), "{bytes} bytes: every block has a colour");
            // 1 and 2 byte texels: a block is several tiles; 4, 8 and 16 byte texels: a block is one.
            let per_block = (bw * bh) / (tw * th);
            assert_eq!(per_block, if bytes >= 4 { 1 } else { 256 / bytes / (64) }, "{bytes} bytes: tiles in a block");
            if bytes >= 4 {
                assert!(c.singles.iter().zip(&c.origins).all(|(r, o)| (r.x, r.y) == *o), "{bytes} bytes: the tile is the block");
            }
            assert_eq!(dcccompose::first_apart(&c), bytes < 4, "{bytes} bytes");
        }
    }
    // No texel size is refused any more: the one named refusal of fixlive5b is gone from the walk.
    let s = spec(1, 64, 64, 27, true);
    let mut im = live();
    assert!(matches!(im.texture_dcc_from_keys(&PatternArena::of(&[0xFF, 0x10, 0x10]), &s), KeysMade::Compose(_)));
    assert!(said(&im).is_empty());
}

/// live18 unit D2: a comp to single key in a mip tail level is composed, not refused. The walk gives a tail level as one rectangle of the whole level (its keys are one
/// byte throughout); it is cut into tiles whose block corners are texels of the level (the tail coordinates are whole `Block256_2d` blocks, `detile.rs`).
#[test]
fn dcc_keys_comp_to_single_in_the_mip_tail_is_composed_by_the_levels_own_blocks() {
    let mut w = view_tsharp(6, 0, 5, 1);
    w[3] = (w[3] & !(0x1f << 20)) | (27 << 20);
    let meta = (0x1000_0000u64 + 0x100_0000) >> 8;
    w[6] = DCC_ENABLE | DCC_PIPE_ALIGNED | DCC_ALPHA_ON_MSB | (((meta & 0xFF) as u32) << 24);
    w[7] = (meta >> 8) as u32;
    let s = texture_spec(&w).expect("a DCC chain T#");
    let first_tail = s.layout.as_ref().unwrap().mips.iter().position(|m| m.tail.is_some()).expect("the chain has a tail") as u32;
    assert!(first_tail >= 1 && first_tail < 6);
    let mut im = live();
    let made = im.texture_dcc_from_keys(&PatternArena::of(&[0x10]), &s);
    assert!(said(&im).is_empty(), "{:?}", said(&im));
    let KeysMade::Compose(c) = made else { panic!("a compose") };
    for level in 0..6u32 {
        let area: u64 = c.singles.iter().filter(|r| r.level == level).map(|r| u64::from(r.w) * u64::from(r.h)).sum();
        assert_eq!(area, u64::from((256u32 >> level).max(1)).pow(2), "level {level}: every texel in one tile");
    }
    assert!(c.singles.iter().any(|r| r.level >= first_tail), "the tail's levels are composed");
    assert_eq!(c.singles.len(), c.origins.len());
    for (r, o) in c.singles.iter().zip(&c.origins) {
        assert_eq!(*o, dcckeymap::block_origin(2, r.x, r.y).unwrap(), "RGBA8: the corner of the 8x8 block of the level's own coordinates");
        assert!(o.0 <= r.x && o.1 <= r.y, "the colour's texel is a texel of the level");
        assert!(r.w <= c.tile.0 && r.h <= c.tile.1, "a tail tile is a tile, not the whole level");
    }
}

/// The block's corner of a texel, by texel size and edge (the table is addrlib's; an element size over 16 bytes has none).
#[test]
fn dcc_keys_block_origin_is_the_blocks_corner() {
    assert_eq!(dcckeymap::block_dims(0), Some((16, 16)));
    assert_eq!(dcckeymap::block_dims(1), Some((16, 8)));
    assert_eq!(dcckeymap::block_dims(2), Some((8, 8)));
    assert_eq!(dcckeymap::block_dims(3), Some((8, 4)));
    assert_eq!(dcckeymap::block_dims(4), Some((4, 4)));
    assert_eq!(dcckeymap::block_dims(5), None);
    assert_eq!(dcckeymap::block_origin(0, 8, 8), Some((0, 0)));
    assert_eq!(dcckeymap::block_origin(0, 17, 31), Some((16, 16)));
    assert_eq!(dcckeymap::block_origin(1, 8, 8), Some((0, 8)));
    assert_eq!(dcckeymap::block_origin(1, 23, 15), Some((16, 8)));
    assert_eq!(dcckeymap::block_origin(2, 15, 15), Some((8, 8)));
    assert_eq!(dcckeymap::block_origin(3, 9, 7), Some((8, 4)));
    assert_eq!(dcckeymap::block_origin(4, 7, 7), Some((4, 4)));
}

/// A model of the doubling copies: image texel (tile, x, y) and scratch texel (tile, x, y); a texel holds the colour or not. `rect` is the part of each tile
/// inside the image (an edge tile is smaller than `tile`), `origin_of` the texel of each tile's block the colour is read from.
fn doubling_model(tile: (u32, u32), rect: (u32, u32), n: usize, origin_of: impl Fn(&Rect) -> (u32, u32)) {
    let tiles: Vec<Rect> = (0..n as u32).map(|i| Rect { level: 0, layer: i % 2, x: 32 + i * 8, y: 16, w: rect.0, h: rect.1 }).collect();
    let origins: Vec<(u32, u32)> = tiles.iter().map(&origin_of).collect();
    let apart = tiles.iter().zip(&origins).any(|(r, o)| (r.x, r.y) != *o);
    let steps = dcccompose::single_steps(tile.0, tile.1, apart);
    assert_eq!(steps.len() as u32, 2 * (tile.0.trailing_zeros() + tile.1.trailing_zeros()) + u32::from(apart), "{tile:?}: calls");
    let (grid, extent) = dcccompose::scratch_grid(n, tile);
    assert_eq!((grid, extent), (n as u32, (n as u32 * tile.0, tile.1)));
    // The image holds the colour at a tile's own first texel when that is the tile's origin (a tile that is a part of a block does not hold it there).
    let mut image: BTreeSet<(usize, u32, u32)> = (0..n).filter(|&i| (tiles[i].x, tiles[i].y) == origins[i]).map(|i| (i, 0, 0)).collect();
    let mut scratch: BTreeSet<(usize, u32, u32)> = BTreeSet::new();
    for step in &steps {
        let regions = dcccompose::step_regions(step, &tiles, &origins, grid, tile);
        let mut written = BTreeSet::new();
        let mut moved: Vec<(usize, u32, u32)> = Vec::new();
        let by_tile: Vec<usize> = if step.gather { (0..n).collect() } else { (0..n).filter(|&i| !dcccompose::step_regions(step, &tiles[i..=i], &origins[i..=i], 1, tile).is_empty()).collect() };
        assert_eq!(regions.len(), by_tile.len(), "{tile:?} {rect:?}: one region for each tile that has texels in the step");
        for (r, &i) in regions.iter().zip(&by_tile) {
            let cell = dcccompose::cell_origin(i, grid, tile);
            for dy in 0..r.extent.1 {
                for dx in 0..r.extent.0 {
                    if step.gather {
                        assert_eq!((r.src_offset, r.extent, r.src), (origins[i], (1, 1), (tiles[i].level, tiles[i].layer)), "the gather reads the colour's texel");
                    } else if step.to_scratch {
                        let (sx, sy) = (r.src_offset.0 - tiles[i].x + dx, r.src_offset.1 - tiles[i].y + dy);
                        assert!(sx < rect.0 && sy < rect.1, "{tile:?} {rect:?}: a copy reads outside the part of the tile in the image");
                        assert!(image.contains(&(i, sx, sy)), "{tile:?} step {step:?}: texel ({sx},{sy}) of tile {i} is read before it holds the colour");
                    } else {
                        let (sx, sy) = (r.src_offset.0 - cell.0 + dx, r.src_offset.1 - cell.1 + dy);
                        assert!(scratch.contains(&(i, sx, sy)), "{tile:?} step {step:?}: scratch texel ({sx},{sy}) of tile {i} is read before it holds the colour");
                    }
                    let (tx, ty) = if step.to_scratch { (r.dst_offset.0 - cell.0 + dx, r.dst_offset.1 - cell.1 + dy) } else { (r.dst_offset.0 - tiles[i].x + dx, r.dst_offset.1 - tiles[i].y + dy) };
                    if !step.to_scratch {
                        assert!(tx < rect.0 && ty < rect.1, "{tile:?} {rect:?}: a copy writes outside the part of the tile in the image");
                    }
                    assert!(written.insert((i, tx, ty)), "{tile:?}: a texel written twice in one call");
                    moved.push((i, tx, ty));
                }
            }
        }
        let to = if step.to_scratch { &mut scratch } else { &mut image };
        to.extend(moved);
    }
    let full: BTreeSet<(usize, u32, u32)> = (0..n).flat_map(|i| (0..rect.1).flat_map(move |y| (0..rect.0).map(move |x| (i, x, y)))).collect();
    assert_eq!(image, full, "{tile:?} {rect:?}: every texel of every tile holds the colour at the end");
}

/// R2: the doubling copies fill every texel of a tile from its first texel, never read and write one image in one call, write no texel twice in a call,
/// and (fixlive5c) read the colour from the tile's block corner and stay inside an edge tile.
#[test]
fn dcc_keys_compose_records_clear_copy_and_doubling() {
    for tile in [(8u32, 8u32), (8, 4), (4, 4)] {
        // A whole tile, the colour in the tile's own first texel.
        doubling_model(tile, tile, 5, |r| (r.x, r.y));
        // A 1 or 2 byte texel's tile in a 16x16 or 16x8 block: the colour is at the block's corner, another tile's texel.
        doubling_model(tile, tile, 5, |r| (r.x - r.x % 16, r.y - r.y % 16));
    }
    // An edge tile smaller than the tile (the image's width or height is not a multiple of the tile): no copy leaves the image.
    for tile in [(8u32, 8u32), (8, 4), (4, 4)] {
        for rect in [(1u32, 1u32), (3, 2), (tile.0, 1), (1, tile.1), (tile.0 - 1, tile.1 - 1), (5.min(tile.0), 3.min(tile.1))] {
            doubling_model(tile, rect, 3, |r| (r.x, r.y));
        }
    }
    // The clear copy: rectangles of colour i come from layer i of the patch at offset 0, the patch is as large as the largest rectangle.
    let s = spec(56, 64, 64, 27, true);
    let mut im = live();
    let KeysMade::Compose(c) = im.texture_dcc_from_keys(&PatternArena::of(&[0xFF, 0x00, 0x40, 0x80]), &s) else { panic!("compose") };
    let regions = dcccompose::clear_regions(&c);
    assert_eq!(regions.len(), c.clears.iter().map(|(_, r)| r.len()).sum::<usize>(), "one region a rectangle, one copy call for all");
    assert!(regions.iter().all(|r| r.src_offset == (0, 0) && r.src.0 == 0 && (r.src.1 as usize) < c.clears.len() && r.extent == (8, 8)));
    assert_eq!(dcccompose::patch_extent(&c), (8, 8), "as large as the largest rectangle");
}

/// The words a register clear of RGBA8 unorm was applied with: R 0x20, G 0x40, B 0x80, A 0xFF (the standard swap: R in the lowest bits).
const REGISTER_WORDS: [u32; 2] = [0xFF80_4020, 0];

fn register_floats() -> [f32; 4] {
    [0x20 as f32 / 255.0, 0x40 as f32 / 255.0, 0x80 as f32 / 255.0, 1.0]
}

fn record_register(im: &mut NativeImages<ImageCensusOnly>, base: u64, format: vk::Format, comp_swap: u32) {
    im.active.register_clear_words.insert(base, crate::gpu::native_frame::images::create::RegisterClear { words: REGISTER_WORDS, format, comp_swap });
}

fn floats_of(v: vk::ClearColorValue) -> [f32; 4] {
    // SAFETY: the clears of these tests are float clears (RGBA8 unorm).
    unsafe { v.float32 }
}

/// R3 (fixlive5c): key 0x20 is the colour of the writer's clear registers, recorded when the engine applied the register clear; no record, another format
/// or a swap the words are not proven for stay the named refusals. Uniform, beside data, and beside a clear code.
#[test]
fn dcc_keys_register_keys_take_the_writers_clear_words() {
    let s = spec(56, 64, 64, 27, true);
    let base = s.t.base;
    let oracle = metaclear::dcc_clear(metaclear::DccCode::Register, vk::Format::R8G8B8A8_UNORM, 0, Some(REGISTER_WORDS)).expect("the target's own value");
    assert_eq!(floats_of(oracle), register_floats());
    // Every tile 0x20: the image is the colour (the same value the target's clear used).
    let mut im = live();
    record_register(&mut im, base, s.format, 0);
    let KeysMade::Clear(v) = im.texture_dcc_from_keys(&PatternArena::of(&[0x20]), &s) else { panic!("clear") };
    assert_eq!(floats_of(v), register_floats());
    assert!(said(&im).is_empty());
    // Beside data: the 0x20 tiles are clear rectangles of the registers' colour, the others stay data.
    let mut im = live();
    record_register(&mut im, base, s.format, 0);
    let KeysMade::Compose(c) = im.texture_dcc_from_keys(&PatternArena::of(&[0xFF, 0x20]), &s) else { panic!("compose") };
    assert_eq!((c.clears.len(), c.singles.len()), (1, 0));
    assert_eq!(floats_of(c.clears[0].0), register_floats());
    assert_eq!(c.clears[0].1.len(), 32, "half of the 64 tiles");
    assert!(c.clears[0].1.iter().all(|r| r.w == 8 && r.h == 8 && (r.x / 8) % 2 == 1));
    // Beside a clear code and comp to single: three colours' layers in the patch, singles as before.
    let mut im = live();
    record_register(&mut im, base, s.format, 0);
    let KeysMade::Compose(c) = im.texture_dcc_from_keys(&PatternArena::of(&[0x20, 0x00, 0x10, 0xFF]), &s) else { panic!("compose") };
    assert_eq!(c.clears.len(), 2);
    assert!(c.clears.iter().any(|(v, _)| floats_of(*v) == register_floats()) && c.clears.iter().any(|(v, _)| floats_of(*v) == [0.0; 4]));
    assert!(!c.singles.is_empty());
    let regions = dcccompose::clear_regions(&c);
    assert!(regions.iter().all(|r| (r.src.1 as usize) < c.clears.len()));
    // No writer recorded: the old name, in both shapes.
    for pattern in [&[0x20u8][..], &[0xFF, 0x20][..]] {
        let mut im = live();
        assert!(matches!(im.texture_dcc_from_keys(&PatternArena::of(pattern), &s), KeysMade::Hole));
        assert_eq!(said(&im), [metaclear::name::TEXTURE_DCC_REGISTER_CLEAR_UNREAD]);
    }
    // A record of another format: the words are packed for that one.
    let mut im = live();
    record_register(&mut im, base, vk::Format::R16G16B16A16_SFLOAT, 0);
    assert!(matches!(im.texture_dcc_from_keys(&PatternArena::of(&[0xFF, 0x20]), &s), KeysMade::Hole));
    assert_eq!(said(&im), [why::REGISTER_WRITER_FORMAT]);
    // A swap the words are not proven for (the target's own rule).
    let mut im = live();
    record_register(&mut im, base, s.format, 1);
    assert!(matches!(im.texture_dcc_from_keys(&PatternArena::of(&[0x20]), &s), KeysMade::Hole));
    assert_eq!(said(&im), [metaclear::name::CLEAR_WORD_UNPROVEN]);
    // A record of another base is no record of this texture.
    let mut im = live();
    record_register(&mut im, base + 0x1000_0000, s.format, 0);
    assert!(matches!(im.texture_dcc_from_keys(&PatternArena::of(&[0x20]), &s), KeysMade::Hole));
    assert_eq!(said(&im), [metaclear::name::TEXTURE_DCC_REGISTER_CLEAR_UNREAD]);
    // Must change nothing: a replay run reads nothing and keeps nothing, with the record there.
    let arena = PatternArena::of(&[0x20]);
    let mut im = NativeImages::<ImageCensusOnly>::with_diagnostics();
    record_register(&mut im, base, s.format, 0);
    assert!(matches!(im.texture_dcc_from_keys(&arena, &s), KeysMade::Hole));
    assert_eq!(arena.reads.get(), 0);
    // The other keys do not depend on the record (a clear code is the same with and without one).
    let mut with = live();
    record_register(&mut with, base, s.format, 0);
    let mut without = live();
    let a = with.texture_dcc_from_keys(&PatternArena::of(&[0x40]), &s);
    let b = without.texture_dcc_from_keys(&PatternArena::of(&[0x40]), &s);
    assert!(matches!((a, b), (KeysMade::Clear(x), KeysMade::Clear(y)) if floats_of(x) == floats_of(y)));
}

/// The device report: a format that lacks a transfer feature leaves the texture a hole with the named reason, nothing made.
#[test]
fn dcc_keys_compose_unoffered_on_a_made_up_device() {
    let s = spec(56, 64, 64, 27, true);
    let mut im = live();
    let KeysMade::Compose(c) = im.texture_dcc_from_keys(&PatternArena::of(&[0xFF, 0x00]), &s) else { panic!("compose") };
    // A made-up device report: the colour format has everything but TRANSFER_SRC.
    let all = vk::FormatFeatureFlags::TRANSFER_DST | vk::FormatFeatureFlags::SAMPLED_IMAGE;
    let report: std::collections::HashMap<vk::Format, vk::FormatFeatureFlags> = [(s.format, all)].into_iter().collect();
    vkformat::made_up_device(Some((true, report)));
    assert!(!dcccompose::offered(s.format));
    assert_eq!(im.dcc_compose_prepare(&s, &c).err(), Some(why::COMPOSE_UNOFFERED));
    let (made, scratches) = im.texture_dcc_compose_prepare(&s, KeysMade::Compose(c));
    assert!(matches!(made, KeysMade::Hole) && scratches.is_none());
    assert_eq!(said(&im), [why::COMPOSE_UNOFFERED]);
    // The report that offers both: the check passes.
    let both: std::collections::HashMap<vk::Format, vk::FormatFeatureFlags> = [(s.format, all | vk::FormatFeatureFlags::TRANSFER_SRC)].into_iter().collect();
    vkformat::made_up_device(Some((true, both)));
    assert!(dcccompose::offered(s.format));
    vkformat::made_up_device(None);
}

/// A made-up memory manager that proves the reach of an unknown writer has no other view of its physical bytes (`WriterProof::aliases_of` answers none): no direct
/// backing, no watch.
struct NoOtherViews;

impl WriterProof for NoOtherViews {
    fn generation(&self) -> u64 { 1 }
    fn backing(&self, _: u64, _: u64) -> Option<crate::mem::DirectBacking> { None }
    fn current(&self, _: &[crate::mem::DirectBacking]) -> Vec<bool> { Vec::new() }
    fn aliases_of(&self, _: u64, _: u64) -> Option<Vec<(u64, u64)>> { Some(Vec::new()) }
}

/// R5: an unknown writer whose reach is bounded leaves the keys of metadata outside its spans readable; an unbounded one still turns the read off.
/// Where the memory manager proves the aliases of the reach (a made-up report), the held fill the reach cannot meet stays (live17 unit D, `void_unknown_writes`); the real
/// manager cannot prove the aliases of an unmapped reach, so there the whole drop runs, as the unbounded write's does (`bounded.whole`).
#[test]
fn dcc_keys_unknown_reach() {
    let s = spec(56, 64, 64, 27, true);
    let (lo, size) = texture_dcc_meta(&s).unwrap();
    let mut reach = RangeSet::default();
    reach.add(lo + size + 0x10_0000, lo + size + 0x11_0000);
    // A reach that misses the metadata, aliases proven: the fill over the metadata stays held (the writer cannot have written it), and the keys are read.
    let mut im = live();
    im.refills.meta_writes.writers = Some(Box::new(NoOtherViews));
    im.refills.meta.add(lo, lo + size, 0x4040_4040);
    ImageStore::memory_write_unknown_reach(&mut im, &reach);
    assert!(matches!(im.refills.meta.find(lo, lo + size), metaclear::Found::Whole(_)), "the fill the reach cannot meet is kept");
    assert_eq!((im.refills.meta_writes.bounded.cuts, im.refills.meta_writes.bounded.whole, im.refills.meta_writes.unknown), (1, 0, 0));
    let arena = PatternArena::of(&[0xFF]);
    assert!(matches!(im.texture_dcc_from_keys(&arena, &s), KeysMade::Plain));
    assert_eq!(arena.reads.get(), 1);
    // The same reach, the real memory manager (nothing is mapped here, so the aliases cannot be proven): every held fill ends, as for an unbounded write.
    let mut im = live();
    im.refills.meta.add(lo, lo + size, 0x4040_4040);
    ImageStore::memory_write_unknown_reach(&mut im, &reach);
    assert!(im.refills.meta.is_empty(), "unproven aliases: the whole drop");
    assert_eq!((im.refills.meta_writes.bounded.cuts, im.refills.meta_writes.bounded.whole), (0, 1));
    let arena = PatternArena::of(&[0xFF]);
    assert!(matches!(im.texture_dcc_from_keys(&arena, &s), KeysMade::Plain));
    assert_eq!(arena.reads.get(), 1);
    // A reach that meets the metadata: device written.
    let mut meets = RangeSet::default();
    meets.add(lo + 0x10, lo + 0x20);
    let mut im = live();
    ImageStore::memory_write_unknown_reach(&mut im, &meets);
    let arena = PatternArena::of(&[0xFF]);
    assert!(matches!(im.texture_dcc_from_keys(&arena, &s), KeysMade::Hole));
    assert_eq!((arena.reads.get(), said(&im)), (0, vec![why::DEVICE_WRITTEN]));
    // No reach: the old rule, unknown everywhere.
    let mut im = live();
    ImageStore::memory_write_unknown(&mut im);
    assert!(matches!(im.texture_dcc_from_keys(&PatternArena::of(&[0xFF]), &s), KeysMade::Hole));
    assert_eq!(said(&im), [why::WRITER_UNKNOWN]);
    // A replay keeps nothing of either.
    let mut im = NativeImages::<ImageCensusOnly>::with_diagnostics();
    ImageStore::memory_write_unknown_reach(&mut im, &meets);
    assert!(im.refills.meta_writes.is_empty());
}

/// R5: `raise_with` keeps every count of `raise` (a replay's results are the same) and only counts the unbounded ones apart; the `Unknowns` of one command.
#[test]
fn dcc_keys_raise_with_keeps_the_replay_counts() {
    use crate::gpu::native_frame::issue::seam::{Unknowns, Unrun, UnrunBook};
    let mut a = Unrun { cmd: 3, ..Unrun::default() };
    let mut b = Unrun { cmd: 3, ..Unrun::default() };
    for why in ["x", "y", "x"] {
        a.raise(why);
        b.raise_with(why, true);
    }
    b.note_reach(0x1000, 0x2000);
    assert_eq!((a.unknown, &a.why, a.first, &a.unknown_cmds), (b.unknown, &b.why, b.first, &b.unknown_cmds));
    assert_eq!((a.unbounded, b.unbounded), (3, 0));
    assert!(b.reach.overlaps(0x1800, 0x1801) && !b.reach.overlaps(0x2000, 0x2001));
    // One command: a bounded cause, then an unbounded one, is an unbounded command (the first cause names it).
    let mut book = Unrun { cmd: 4, ..Unrun::default() };
    {
        let mut u = Unknowns::default();
        let mut cx_book = UnrunBook::replay(&mut book);
        u.bounded(&mut cx_book, "first", 0x1000, || Ok(0x100));
        assert!(!u.is_bounded(), "a replay's book keeps nothing bounded: the cause is unbounded");
        u.raise_on(&mut cx_book);
    }
    assert_eq!((book.unknown, book.unbounded, book.first), (1, 1, Some("first")));
    assert!(book.reach.len() == 0);
    // Only a live call's book notes the span.
    let live_book = crate::gpu::native_frame::issue::seam::LiveBook::default();
    let mut delta = Unrun { cmd: 5, ..Unrun::default() };
    {
        let mut cx_book = UnrunBook::live_call(&live_book, &mut delta);
        let mut u = Unknowns::default();
        u.bounded(&mut cx_book, "pointer", 0x4000, || Ok(0x100));
        assert!(u.is_bounded());
        u.bounded(&mut cx_book, "refused", 0x9000, || Err("global_base_unmapped"));
        assert!(!u.is_bounded(), "an extent no rule gives makes the command unbounded");
        u.raise_on(&mut cx_book);
    }
    assert_eq!((delta.unknown, delta.unbounded, delta.first), (1, 1, Some("pointer")));
    assert!(delta.reach.overlaps(0x4000, 0x4100));
    let mut delta = Unrun { cmd: 6, ..Unrun::default() };
    {
        let mut cx_book = UnrunBook::live_call(&live_book, &mut delta);
        let mut u = Unknowns::default();
        u.bounded(&mut cx_book, "pointer", 0x4000, || Ok(0x100));
        u.raise_on(&mut cx_book);
    }
    assert_eq!((delta.unknown, delta.unbounded), (1, 0), "every unknown cause bounded: the live store keeps where");
}

/// The sites of fixlive5b that need a device or a draw's registers are in the source, one call each.
#[test]
fn dcc_keys_fixlive5b_sites_are_in_place() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu/native_frame");
    let text = |f: &str| std::fs::read_to_string(root.join(f)).expect("source");
    let tsharp = text("images/tsharp.rs");
    assert!(tsharp.contains("self.require_native_dcc_color(s)?;"));
    assert!(!tsharp.contains("self.texture_dcc_compose_prepare(") && !tsharp.contains("self.texture_dcc_compose_apply("));
    let compute = text("compute.rs");
    assert!(compute.contains("Store::UnknownAt(\"dispatch_store_pointer\", base)")
        && compute.contains("Store::UnknownAt(\"dispatch_store_buffer_unbounded\", base)"));
    let (_, bounded) = compute.split_once("Store::UnknownAt(why, base) => {").expect("unknown store handling");
    assert!(bounded.contains("unknown.bounded(&mut cx.unrun, why, base,"));
    assert!(compute.contains("unknown.raise_on(&mut cx.unrun);"));
    let draw = text("draw.rs");
    assert_eq!(draw.matches("unknown.bounded(&mut cx.unrun,").count(), 1, "the one site of a live skipped stage's stores (the code-only read is a replay's)");
    // (91d2f5d10: a draw with an empty scissor no longer records its vertex stage's stores; the skipped draw's own book is `note_writer_coverage`, which
    // takes the one unknown of the command and its bound: the tainted-draw site raises, the skipped-draw site books.)
    // MF2 (G487): an empty-scissor clear draw books its vertex stage's stores unrun (they are not run, and counted), and an empty-scissor discard draw
    // whose vertex stage stores unbounded raises its cause; with the tainted-draw site these are the three.
    assert_eq!(draw.matches("unknown.raise_on(&mut cx.unrun);").count(), 3);
    assert!(draw.contains("} else if discard_empty && let Some(why) = pair.vertex.unbounded_store {"));
    assert!(draw.contains("note_stage_writes(&pair.vertex, DrawStorage::Direct, cx, &mut unknown);"));
    assert!(draw.contains("note_writer_coverage::<REPORT>(&mut cx.unrun, unknown.cause(), unknown.is_bounded(), visit);"));
    let live = text("live.rs");
    assert!(live.contains("memory_write_unknown_reach(&delta.reach)") && live.contains("memory_write_unknown_reach(reach)"));
}

/// fixlive5c: the sites of the third pass are in place (a source check, as for fixlive5b's): the fill stamp, the flip's judgement and the writer record's two writers.
#[test]
fn dcc_keys_fixlive5c_sites_are_in_place() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu/native_frame");
    let text = |f: &str| std::fs::read_to_string(root.join(f)).expect("source");
    let images = text("images.rs");
    assert_eq!(images.matches("self.meta_carry_note(r.base, r.base.saturating_add(r.len));").count(), 1, "the one site of a metadata fill");
    assert_eq!(text("images/fresh.rs").matches("self.meta_carried_flip(now);").count(), 1, "the flip's one judgement");
    assert!(text("images/target_spec.rs").contains("create::RegisterClear { words, format: clear.target.format, comp_swap: clear.comp_swap }"));
    assert!(text("images/partclear.rs").contains("create::RegisterClear { words: [ctx_reg(regs, word0), ctx_reg(regs, word0 + 4)], format: t.format, comp_swap }"));
    // Every writer of the record is one of those two: a third would need the writer's format and swap too.
    let (mut sites, mut files) = (0, 0);
    for f in ["images.rs", "images/target_spec.rs", "images/partclear.rs", "images/create.rs", "images/fixm2a2_writers.rs"] {
        let t = text(f);
        let n = t.matches("register_clear_words.insert(").count();
        sites += n;
        files += usize::from(n > 0);
    }
    assert_eq!((sites, files), (2, 2));
}

/// live17 unit D: the sites of the first-contents route are in place (a source check, as for fixlive5b's): the one caller of the game's-own-bytes route, its hold
/// like a carried fill, the unconditional hold-back of replays, the one trace site of `planes.rs` and the stale-check order of the store-only bind.
#[test]
fn n20d_sites_are_in_place() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu/native_frame");
    let text = |f: &str| std::fs::read_to_string(root.join(f)).expect("source").replace('\r', "");
    let tsharp = text("images/tsharp.rs");
    assert_eq!(tsharp.matches("self.cpu_meta_start(io.arena, &s)").count(), 1, "the one caller of the route");
    let (before, after) = tsharp.split_once("self.cpu_meta_start(io.arena, &s)").expect("the caller");
    assert!(before.ends_with("{\n                "), "asked only inside the guard of the cases that took nothing");
    assert!(after.contains("self.meta_carry_note(lo, hi);"), "the made image is held like a carried fill");
    assert!(!tsharp.contains("owner G481"), "G481 is the Codex-to-Claude rule, not a DCC rule");
    let keys = text("images/dcckeys.rs");
    assert!(keys.contains("if !self.retirement.live_retire || !s.dcc || self.dcc_unfilled_start(s) != DccStart::NoFill {"), "live only, and only the NoFill case");
    assert!(keys.contains("pub(in crate::gpu::native_frame::images) fn cpu_meta_word(arena: &dyn Arena, s: &TextureSpec)"));
    assert_eq!(keys.matches("arena.read(GuestRange { base: at, len }, &mut buf)").count(), 1, "the one read of the game's own bytes");
    let planes = text("images/planes.rs");
    assert!(planes.contains("note_guest_compressed(case, meta.base, Some(GuestRange { base: meta.base, len: meta.len }))"));
    assert_eq!(planes.matches("Err(name::IMAGE_GUEST_BYTES_COMPRESSED)").count(), 1);
}
