//! 3D sparse residency (piece prtb8vol): a volume is bound in the device's 3D sparse image blocks, every z slice of a unit; made-up 3D granularity
//! reports (the five standard shapes, a nonstandard one, a shape that is not the layout's) and made-up device offers; a plain image and a 2D image change nothing.
//!
//! Source of the shapes (Vulkan specification, Sparse Resources, "Standard Sparse Image Block Shapes (Single Sample)", 3D): a 64 KiB block is 64x32x32 texels
//! of 8 bits, 32x32x32 of 16 bits, 32x32x16 of 32 bits, 32x16x16 of 64 bits and 16x16x16 of 128 bits; `VkSparseImageFormatProperties::imageGranularity` is "the
//! width, height, and depth of the sparse image block in texels or compressed texel blocks". The engine takes the shape from the device's report, never from this
//! table: the table is only what the made-up reports below say.

use super::*;
use crate::gpu::native_frame::images::sparse::bind::{BindSink, Binder, ImageGeom};
use crate::gpu::native_frame::images::sparse::feed::{Feed, MapLog};
use crate::gpu::native_frame::images::sparse::host::{HostBinder, ImageUnits, LaneBinder, SharedBinder};
use crate::gpu::native_frame::images::sparse::make::{self, Ask, Verdict, fakes::FakeProbe};
use crate::gpu::native_frame::images::sparse::units::{self, LevelGeom, LevelMask, Place};
use crate::gpu::native_frame::images::sparse::{BindList, FormatSparse, MapEvent, Part, Residency, SparseBinds, SparseId, SparseOffer, Tail, Unit};
use crate::gpu::native_frame::issue::arena::non_resident_spans_of;
use crate::gpu::native_frame::submit::binds::ImageBindOp;
use ash::vk::Handle;
use parking_lot::Mutex;
use std::collections::BTreeSet;
use std::sync::Arc;

const BASE: u64 = 0x10_0000_0000;
const NONE: vk::SparseImageFormatFlags = vk::SparseImageFormatFlags::empty();

/// A format of each element size (log2 bytes 0..=4) the volume layout lays out, and the standard 3D block of that size.
const SIZES: [(u16, u32, [u32; 3]); 5] = [(1, 0, [64, 32, 32]), (14, 1, [32, 32, 32]), (56, 2, [32, 32, 16]), (64, 3, [32, 16, 16]), (77, 4, [16, 16, 16])];

fn volume(fmt: u16, w: u32, h: u32, d: u32) -> NativeLayout {
    NativeLayout::for_game_3d(&SurfaceDesc { sw_mode: 9, format: fmt, width: w, height: h, levels: 1, slices: d, linear_pitch: None }).unwrap()
}

fn fs3(g: [u32; 3], flags: vk::SparseImageFormatFlags, first: u32, tail: u64) -> FormatSparse {
    FormatSparse { granularity: g, flags, first_tail_lod: first, tail_size: tail, tail_offset: 0x4000_0000, tail_stride: 0 }
}

fn units_in(l: &NativeLayout, f: &FormatSparse, spans: &[(u64, u64)]) -> Vec<(Part, Residency)> {
    units::units_of(l, BASE, 1, 1, spans, f).unwrap()
}

fn blocks_of(u: &[(Part, Residency)], r: Residency) -> BTreeSet<(u32, u32, u32)> {
    u.iter()
        .filter(|x| x.1 == r)
        .filter_map(|x| match x.0 {
            Part::Unit(Unit { block: Some((bx, by)), slab, .. }) => Some((bx, by, slab)),
            _ => None,
        })
        .collect()
}

fn geom_of(l: &NativeLayout, f: &FormatSparse) -> ImageGeom {
    ImageGeom { levels: LevelGeom::of(l), mip_levels: 1, array_layers: 1, aspect: 1, fs: *f, block_bytes: 0x1_0000, memory_type: 0, compressed: false, block_mode: units::block_mode(l, f), extra: units::Aspects::default(), vk: crate::gpu::native_frame::images::sparse::bindcheck::VkFacts::for_levels(&LevelGeom::of(l)) }
}

/// Which z slices in `0..depth` lie in a bind of the op; no bind may lie past the volume.
fn z_covered(op: &ImageBindOp, depth: u32) -> Vec<bool> {
    let mut z = vec![false; depth as usize];
    for b in &op.blocks {
        assert!(b.offset[2] + b.extent[2] <= depth, "a bind past the volume's last slice: {b:?}");
        for s in b.offset[2]..b.offset[2] + b.extent[2] {
            z[s as usize] = true;
        }
    }
    z
}

#[derive(Default)]
struct RecSink {
    ops: Mutex<Vec<ImageBindOp>>,
}
impl BindSink for Arc<RecSink> {
    fn queue_bind(&self, op: ImageBindOp) -> Result<u64, &'static str> {
        let mut o = self.ops.lock();
        o.push(op);
        Ok(o.len() as u64)
    }
    fn submit_binds(&self) -> Result<(), &'static str> {
        Ok(())
    }
    fn bind_done(&self) -> u64 {
        0
    }
    fn grow(&self, _t: u32, _c: u32, _b: u64) -> bool {
        true
    }
}

fn unit(bx: u32, by: u32, slab: u32) -> Part {
    Part::Unit(Unit { layer: 0, level: 0, block: Some((bx, by)), slab })
}

fn whole() -> Part {
    Part::Unit(Unit { layer: 0, level: 0, block: None, slab: 0 })
}

// ---------------------------------------------------------------------------------------------
// The layout's blocks and the device's blocks
// ---------------------------------------------------------------------------------------------

/// The layout's 64 KiB thick block of each element size is exactly the standard 3D block shape of that size (so a device that reports the standard shape is in
/// block mode), and a 64 KiB block holds exactly its own rectangle: every element of a volume lies in the 64 KiB the unit of its block names.
#[test]
fn sparse_volume_the_layouts_block_is_the_standard_3d_shape_and_holds_exactly_its_rectangle() {
    for (fmt, elog, g) in SIZES {
        let l = volume(fmt, 70, 45, 37);
        assert_eq!(l.elem_log2, elog);
        let t = l.thick.as_ref().unwrap();
        assert_eq!([l.block_w, l.block_h, t.block_d], g, "elem {elog}");
        let f = fs3(g, NONE, 1, 0);
        assert!(units::block_mode(&l, &f), "elem {elog}");
        let (tx, ty, tz) = ((70u32).div_ceil(g[0]), (45u32).div_ceil(g[1]), (37u32).div_ceil(g[2]));
        assert_eq!(l.slice_size, u64::from(tx * ty * tz) * 0x1_0000, "elem {elog}: the volume is whole blocks");
        for z in 0..37 {
            for y in 0..45 {
                for x in 0..70 {
                    let o = l.offset_3d(x, y, z);
                    let (lo, hi) = units::guest_extent(&l, 0, 1, &f, true, unit(x / g[0], y / g[1], z / g[2])).unwrap();
                    assert!(lo <= o && o + (1 << elog) <= hi, "elem {elog} ({x},{y},{z}) at {o:#x} not in its block {lo:#x}..{hi:#x}");
                }
            }
        }
    }
}

/// Block mode is the report's, field by field: each member of `imageGranularity` that differs, and the nonstandard flag, keep the whole volume as the unit.
/// A 2D layout's block mode is as it was.
#[test]
fn sparse_volume_block_mode_needs_the_reported_shape_to_be_the_layouts_block() {
    let (fmt, _, g) = SIZES[2];
    let l = volume(fmt, 70, 45, 37);
    assert!(units::block_mode(&l, &fs3(g, NONE, 1, 0)));
    for i in 0..3 {
        for v in [g[i] / 2, g[i] * 2, 1] {
            let mut h = g;
            h[i] = v;
            assert!(!units::block_mode(&l, &fs3(h, NONE, 1, 0)), "member {i} = {v}");
        }
    }
    assert!(!units::block_mode(&l, &fs3(g, vk::SparseImageFormatFlags::NONSTANDARD_BLOCK_SIZE, 1, 0)));
    assert!(units::block_mode(&l, &fs3(g, vk::SparseImageFormatFlags::SINGLE_MIPTAIL | vk::SparseImageFormatFlags::ALIGNED_MIP_SIZE, 1, 0)), "the other flags are not the block's shape");
    // A 2D tiled layout: the same report with a depth of 1 is its block, a volume's report (depth above 1) is not.
    let l2 = NativeLayout::for_game(&SurfaceDesc { sw_mode: 9, format: 56, width: 256, height: 256, levels: 3, slices: 2, linear_pitch: None }).unwrap();
    assert!(units::block_mode(&l2, &fs3([l2.block_w, l2.block_h, 1], NONE, 2, 0x1_0000)));
    assert!(!units::block_mode(&l2, &fs3([l2.block_w, l2.block_h, 16], NONE, 2, 0x1_0000)));
}

// ---------------------------------------------------------------------------------------------
// Units
// ---------------------------------------------------------------------------------------------

/// A volume of every element size is one unit per 64 KiB block over x, y and every z slab: all resident with no span, all non-resident when wholly unmapped.
#[test]
fn sparse_volume_units_are_the_blocks_over_every_z_slab() {
    for (fmt, elog, g) in SIZES {
        let l = volume(fmt, 70, 45, 37);
        let f = fs3(g, NONE, 1, 0);
        let (tx, ty, tz) = ((70u32).div_ceil(g[0]), (45u32).div_ceil(g[1]), (37u32).div_ceil(g[2]));
        let all = units_in(&l, &f, &[]);
        assert_eq!(all.len() as u32, tx * ty * tz, "elem {elog}");
        assert!(all.iter().all(|x| x.1 == Residency::Resident && matches!(x.0, Part::Unit(u) if u.layer == 0 && u.level == 0 && u.block.is_some())));
        assert_eq!(blocks_of(&all, Residency::Resident).len() as u32, tx * ty * tz, "every (x, y, z block) once");
        assert!(blocks_of(&all, Residency::Resident).iter().all(|&(x, y, z)| x < tx && y < ty && z < tz));
        let none = units_in(&l, &f, &[(BASE, BASE + l.slice_size)]);
        assert_eq!((none.len() as u32, blocks_of(&none, Residency::NonResident).len() as u32), (tx * ty * tz, tx * ty * tz));
        // The mask: the volume's one level holds memory exactly when a unit does.
        assert!(LevelMask::of(&all, 1, 1, &f).resident(0, 0) && !LevelMask::of(&none, 1, 1, &f).resident(0, 0));
    }
}

/// A map edge on a block edge: the unmapped slabs from slab 1 on are non-resident and slab 0 stays resident; one block of a middle slab is its own unit; a cut
/// inside a block is `prt_bind_granularity`, the dense route, whatever the report.
#[test]
fn sparse_volume_a_hole_in_z_unbinds_exactly_its_slabs_and_a_cut_inside_a_block_is_named() {
    let (fmt, _, g) = SIZES[2];
    let l = volume(fmt, 70, 45, 37);
    let f = fs3(g, NONE, 1, 0);
    let (tx, ty, tz) = (3u32, 2u32, 3u32);
    assert_eq!((tx, ty, tz), ((70u32).div_ceil(g[0]), (45u32).div_ceil(g[1]), (37u32).div_ceil(g[2])));
    let slab_bytes = l.slice_size / u64::from(tz);
    let u = units_in(&l, &f, &[(BASE + slab_bytes, BASE + l.slice_size)]);
    let (res, non) = (blocks_of(&u, Residency::Resident), blocks_of(&u, Residency::NonResident));
    assert!(res.iter().all(|b| b.2 == 0) && res.len() as u32 == tx * ty);
    assert!(non.iter().all(|b| b.2 >= 1) && non.len() as u32 == tx * ty * (tz - 1));
    // One block of the middle slab unmapped: the others are resident.
    let one = BASE + slab_bytes + 0x1_0000;
    let u = units_in(&l, &f, &[(one, one + 0x1_0000)]);
    assert_eq!(blocks_of(&u, Residency::NonResident), BTreeSet::from([(1, 0, 1)]));
    // A cut 4 KiB into a block.
    assert_eq!(units::units_of(&l, BASE, 1, 1, &[(one + 0x1000, one + 0x1_0000)], &f), Err("prt_bind_granularity"));
    // The extent of a block is its own 64 KiB, in the slab it lies in.
    assert_eq!(units::guest_extent(&l, BASE, 1, &f, true, unit(1, 0, 1)), Some((one, one + 0x1_0000)));
    // A block outside the volume, and a whole-level unit with a z block, have no bytes.
    assert_eq!(units::guest_extent(&l, BASE, 1, &f, true, unit(0, 0, tz)), None);
    assert_eq!(units::guest_extent(&l, BASE, 1, &f, true, unit(tx, 0, 0)), None);
    assert_eq!(units::guest_extent(&l, BASE, 1, &f, true, unit(0, ty, 0)), None);
    assert_eq!(units::guest_extent(&l, BASE, 1, &f, true, Part::Unit(Unit { layer: 0, level: 0, block: None, slab: 1 })), None);
}

/// A device whose 3D block is not the layout's (any other shape, or the nonstandard flag): the whole volume is the one unit, resident or not, and a span that
/// cuts it is `prt_bind_granularity`.
#[test]
fn sparse_volume_a_block_that_is_not_the_layouts_keeps_the_whole_volume_as_the_unit() {
    let l = volume(56, 70, 45, 37);
    for f in [fs3([16, 16, 8], NONE, 1, 0), fs3([64, 64, 32], NONE, 1, 0), fs3([32, 32, 16], vk::SparseImageFormatFlags::NONSTANDARD_BLOCK_SIZE, 1, 0)] {
        assert!(!units::block_mode(&l, &f));
        let u = units_in(&l, &f, &[]);
        assert_eq!(u, vec![(whole(), Residency::Resident)]);
        let n = units_in(&l, &f, &[(BASE, BASE + l.slice_size)]);
        assert_eq!(n, vec![(whole(), Residency::NonResident)]);
        assert_eq!(units::units_of(&l, BASE, 1, 1, &[(BASE + 4, BASE + 8)], &f), Err("prt_bind_granularity"));
        assert_eq!(units::guest_extent(&l, BASE, 1, &f, false, u[0].0), Some((BASE, BASE + l.slice_size)));
    }
}

/// A volume the device keeps in its mip tail (the level smaller than a block: `imageMipTailFirstLod` 0): one tail over the whole volume's bytes, the same as a
/// 2D image's; a volume of exactly one block has one unit, not a tail.
#[test]
fn sparse_volume_a_volume_in_the_tail_is_one_opaque_tail() {
    let l = volume(56, 20, 20, 9);
    let f = fs3([32, 32, 16], NONE, 0, 0x1_0000);
    let u = units_in(&l, &f, &[]);
    assert_eq!(u, vec![(Part::Tail(Tail { layer: 0 }), Residency::Resident)]);
    assert_eq!(units::guest_extent(&l, BASE, 1, &f, true, u[0].0), Some((BASE, BASE + l.slice_size)));
    let non = units_in(&l, &f, &[(BASE, BASE + l.slice_size)]);
    assert_eq!(non, vec![(Part::Tail(Tail { layer: 0 }), Residency::NonResident)]);
    assert!(LevelMask::of(&u, 1, 1, &f).resident(0, 0) && !LevelMask::of(&non, 1, 1, &f).resident(0, 0));
    assert_eq!(units::units_of(&l, BASE, 1, 1, &[(BASE + 8, BASE + 12)], &f), Err("prt_bind_granularity"));
    let one = volume(56, 32, 32, 16);
    let fo = fs3([32, 32, 16], NONE, 1, 0);
    assert_eq!(units_in(&one, &fo, &[]), vec![(whole(), Residency::Resident)]);
}

// ---------------------------------------------------------------------------------------------
// Where a unit goes in the image
// ---------------------------------------------------------------------------------------------

#[test]
fn sparse_volume_places_are_3d_blocks_cut_at_the_volumes_edge() {
    // 70x45x37 of 4 bytes: blocks 32x32x16: 3 x 2 x 3.
    let l = volume(56, 70, 45, 37);
    let f = fs3([32, 32, 16], NONE, 1, 0);
    let g = LevelGeom::of(&l);
    assert_eq!(g[0].depth, 37);
    let at = |bx, by, bz| units::place_of(unit(bx, by, bz), &f, &g, 0x1_0000, false, true);
    assert_eq!(at(0, 0, 0), Some(Place::Blocks { mip_level: 0, array_layer: 0, offset: [0, 0, 0], extent: [32, 32, 16], bytes: 0x1_0000 }));
    assert_eq!(at(1, 1, 1), Some(Place::Blocks { mip_level: 0, array_layer: 0, offset: [32, 32, 16], extent: [32, 13, 16], bytes: 0x1_0000 }));
    assert_eq!(at(2, 0, 2), Some(Place::Blocks { mip_level: 0, array_layer: 0, offset: [64, 0, 32], extent: [6, 32, 5], bytes: 0x1_0000 }), "the edge block ends at the last slice");
    assert_eq!((at(3, 0, 0), at(0, 2, 0), at(0, 0, 3)), (None, None, None));
    // The whole volume: every block that covers it, every slice.
    let w = units::place_of(whole(), &f, &g, 0x1_0000, false, false).unwrap();
    assert_eq!(w, Place::Blocks { mip_level: 0, array_layer: 0, offset: [0, 0, 0], extent: [70, 45, 37], bytes: 18 * 0x1_0000 });
    // A z block with no block mode, or on a whole-level unit, has no place.
    assert_eq!(units::place_of(unit(0, 0, 0), &f, &g, 0x1_0000, false, false), None);
    assert_eq!(units::place_of(Part::Unit(Unit { layer: 0, level: 0, block: None, slab: 1 }), &f, &g, 0x1_0000, false, false), None);
    // The tail of a volume is the opaque range the device names.
    assert_eq!(units::place_of(Part::Tail(Tail { layer: 0 }), &fs3([32, 32, 16], NONE, 0, 0x1_0000), &g, 0x1_0000, false, true), Some(Place::Opaque { resource_offset: 0x4000_0000, bytes: 0x1_0000 }));
}

/// A 2D image changes nothing: its places have z 0 and 1, a z block of it is outside, and a 2D layout's geometry has depth 1.
#[test]
fn sparse_volume_a_2d_image_has_z_zero_and_one() {
    let l = NativeLayout::for_game(&SurfaceDesc { sw_mode: 9, format: 56, width: 256, height: 256, levels: 3, slices: 2, linear_pitch: None }).unwrap();
    let g = LevelGeom::of(&l);
    assert!(g.iter().all(|x| x.depth == 1));
    let f = fs3([l.block_w, l.block_h, 1], NONE, 2, 0x1_0000);
    let p = units::place_of(Part::Unit(Unit { layer: 1, level: 0, block: Some((1, 0)), slab: 0 }), &f, &g, 0x1_0000, false, true).unwrap();
    assert_eq!(p, Place::Blocks { mip_level: 0, array_layer: 1, offset: [l.block_w, 0, 0], extent: [l.block_w, l.block_h, 1], bytes: 0x1_0000 });
    assert_eq!(units::place_of(Part::Unit(Unit { layer: 1, level: 0, block: Some((1, 0)), slab: 1 }), &f, &g, 0x1_0000, false, true), None);
    let u = units::units_of(&l, BASE, 2, 3, &[], &f).unwrap();
    assert!(u.iter().all(|(p, _)| !matches!(p, Part::Unit(Unit { slab, .. }) if *slab != 0)));
}

// ---------------------------------------------------------------------------------------------
// Binds that cover every z slice
// ---------------------------------------------------------------------------------------------

/// Binding a fully resident volume binds every block over every z slice exactly once, at offsets that are multiples of the block shape
/// (`VkSparseImageMemoryBind`), extents that are the shape or reach the edge, one block's memory each; unbinding gives every region back. For every made-up
/// report: the five standard shapes in block mode, and shapes that are not the layout's (the whole volume cut into the device's blocks).
#[test]
fn sparse_volume_binds_cover_every_z_slice_for_every_shape() {
    for (fmt, elog, std) in SIZES {
        let l = volume(fmt, 70, 45, 37);
        for (name, g, block_mode_expected) in [("standard", std, true), ("half z", [std[0], std[1], std[2] / 2], false), ("wide", [std[0] * 2, std[1], std[2]], false)] {
            let f = fs3(g, NONE, 1, 0);
            assert_eq!(units::block_mode(&l, &f), block_mode_expected, "{name} elem {elog}");
            let sink = Arc::new(RecSink::default());
            let mut b = Binder::new(sink.clone());
            let image = vk::Image::from_raw(0x51);
            b.register(image, geom_of(&l, &f));
            let u = units_in(&l, &f, &[]);
            let v = b.set_residency(image, &u).unwrap();
            assert_eq!(v, 1);
            let ops = sink.ops.lock();
            let op = &ops[0];
            assert!(op.opaque.is_empty() && !op.ordered);
            assert_eq!(z_covered(op, 37), vec![true; 37], "{name} elem {elog}: every z slice is bound");
            let n = (70u32).div_ceil(g[0]) * (45u32).div_ceil(g[1]) * (37u32).div_ceil(g[2]);
            assert_eq!(op.blocks.len() as u32, n, "{name} elem {elog}");
            let regions: BTreeSet<_> = op.blocks.iter().map(|b| (b.offset, b.extent)).collect();
            assert_eq!(regions.len(), op.blocks.len(), "no region twice");
            for b in &op.blocks {
                assert!(b.memory.is_some() && b.level == 0 && b.layer == 0);
                for i in 0..3 {
                    assert_eq!(b.offset[i] % g[i], 0, "offset {i} is a multiple of the block");
                    let dim = [70, 45, 37][i];
                    assert!(b.extent[i] % g[i] == 0 || b.offset[i] + b.extent[i] == dim, "extent {i} is whole blocks or reaches the edge: {b:?}");
                    assert!(b.extent[i] >= 1 && b.extent[i] <= g[i]);
                }
            }
            let mem: BTreeSet<_> = op.blocks.iter().map(|b| b.memory.unwrap().offset).collect();
            assert_eq!(mem.len(), op.blocks.len(), "one block of the pool each");
            drop(ops);
            let all: Vec<(Part, Residency)> = u.iter().map(|(p, _)| (*p, Residency::NonResident)).collect();
            b.set_residency(image, &all).unwrap();
            let ops = sink.ops.lock();
            assert_eq!(z_covered(&ops[1], 37), vec![true; 37]);
            assert!(ops[1].blocks.iter().all(|x| x.memory.is_none()));
            assert_eq!(ops[1].blocks.len() as u32, n);
        }
    }
}

/// A resident slab binds only its own z slices: slabs 1 and 2 of a 3-slab volume are bound alone, then slab 1 is unbound alone.
#[test]
fn sparse_volume_a_slab_binds_only_its_slices() {
    let l = volume(56, 70, 45, 37);
    let f = fs3([32, 32, 16], NONE, 1, 0);
    let sink = Arc::new(RecSink::default());
    let mut b = Binder::new(sink.clone());
    let image = vk::Image::from_raw(0x52);
    b.register(image, geom_of(&l, &f));
    let slab = |z: u32| -> Vec<(Part, Residency)> { (0..2).flat_map(|by| (0..3).map(move |bx| (unit(bx, by, z), Residency::Resident))).collect() };
    let mut want = slab(1);
    want.extend(slab(2));
    b.set_residency(image, &want).unwrap();
    let z = z_covered(&sink.ops.lock()[0], 37);
    assert_eq!((z.iter().filter(|x| **x).count(), z[15], z[16], z[36]), (21, false, true, true));
    assert_eq!(sink.ops.lock()[0].blocks.len(), 12);
    let un: Vec<_> = slab(1).into_iter().map(|(p, _)| (p, Residency::NonResident)).collect();
    b.set_residency(image, &un).unwrap();
    let ops = sink.ops.lock();
    assert_eq!(ops[1].blocks.len(), 6);
    assert!(ops[1].blocks.iter().all(|x| x.memory.is_none() && x.offset[2] == 16 && x.extent[2] == 16));
    let held = b.resident(image);
    assert_eq!(held.len(), 6);
    assert!(held.iter().all(|p| matches!(p, Part::Unit(Unit { slab: 2, .. }))));
}

/// The part a volume cannot express is `prt_bind_granularity` and changes nothing: a z block past the volume, a block with no block mode.
#[test]
fn sparse_volume_a_part_outside_the_volume_binds_nothing() {
    let l = volume(56, 70, 45, 37);
    let f = fs3([32, 32, 16], NONE, 1, 0);
    let sink = Arc::new(RecSink::default());
    let mut b = Binder::new(sink.clone());
    let image = vk::Image::from_raw(0x53);
    b.register(image, geom_of(&l, &f));
    assert_eq!(b.set_residency(image, &[(unit(0, 0, 3), Residency::Resident)]), Err("prt_bind_granularity"));
    assert!(sink.ops.lock().is_empty() && b.resident(image).is_empty());
    let mut c = Binder::new(sink.clone());
    c.register(image, geom_of(&l, &fs3([16, 16, 8], NONE, 1, 0)));
    assert_eq!(c.set_residency(image, &[(unit(0, 0, 0), Residency::Resident)]), Err("prt_bind_granularity"));
    // The whole volume of that device is every one of its 16x16x8 blocks: 5 x 3 x 5.
    c.set_residency(image, &[(whole(), Residency::Resident)]).unwrap();
    assert_eq!(sink.ops.lock()[0].blocks.len(), 5 * 3 * 5);
    assert_eq!(z_covered(&sink.ops.lock()[0], 37), vec![true; 37]);
}

/// A volume in the tail binds its tail as an opaque range (the volume's blocks are not bound one by one).
#[test]
fn sparse_volume_a_tail_volume_binds_the_opaque_range() {
    let l = volume(56, 20, 20, 9);
    let f = fs3([32, 32, 16], NONE, 0, 0x1_0000);
    let sink = Arc::new(RecSink::default());
    let mut b = Binder::new(sink.clone());
    let image = vk::Image::from_raw(0x54);
    b.register(image, geom_of(&l, &f));
    b.set_residency(image, &units_in(&l, &f, &[])).unwrap();
    let ops = sink.ops.lock();
    assert!(ops[0].blocks.is_empty());
    assert_eq!((ops[0].opaque.len(), ops[0].opaque[0].resource_offset, ops[0].opaque[0].size), (1, 0x4000_0000, 0x1_0000));
}

/// A bind list the game's change feed sends for a volume: the pages the caller took are bound to the one block of the slab, cut at the volume's edge.
#[test]
fn sparse_volume_a_bind_list_names_the_slab_and_its_pages_are_one_block_each() {
    let l = volume(64, 40, 40, 20);
    let f = fs3([32, 16, 16], NONE, 1, 0);
    let sink = Arc::new(RecSink::default());
    let mut b = Binder::new(sink.clone());
    let image = vk::Image::from_raw(0x62);
    b.register(image, geom_of(&l, &f));
    let part = unit(1, 2, 1);
    let at = b.take_pages(image, part).unwrap();
    let mut list = BindList::default();
    list.bind(part, at);
    let v = SparseBinds::try_queue(&mut b, image, list).unwrap();
    assert_eq!(v, 1);
    let ops = sink.ops.lock();
    assert!(ops[0].ordered);
    assert_eq!(ops[0].blocks.len(), 1);
    let bb = ops[0].blocks[0];
    assert_eq!((bb.offset, bb.extent), ([32, 32, 16], [8, 8, 4]), "40x40x20 cut at the edge");
    assert_eq!(bb.memory.map(|m| (m.chunk, m.offset)), Some((at.chunk, at.offset)));
}

// ---------------------------------------------------------------------------------------------
// The creation rule, the device's limits and the feed
// ---------------------------------------------------------------------------------------------

fn full() -> SparseOffer {
    SparseOffer { binding: true, image2d: true, image3d: true, strict: true, std2d_shape: true, std3d_shape: true, queue_family: Some(0), ..SparseOffer::default() }
}

fn vol_ask(depth: u32) -> Ask {
    Ask { format: vk::Format::R8G8B8A8_UNORM, usage: vk::ImageUsageFlags::SAMPLED, flags: make::sparse_flags(vk::ImageCreateFlags::empty()), volume: true, samples: vk::SampleCountFlags::TYPE_1, width: 70, height: 45, depth, layers: 1, levels: 1 }
}

/// The rule for a volume, per made-up report: sparse where the device offers 3D residency; each missing fact is its own named dense route (route C); the standard
/// 3D shape fact is not a refusal; a layout that names its bytes forms units (a volume's does), one that does not is `prt_bind_granularity`. A volume with no
/// non-resident byte is plain on every device.
#[test]
fn sparse_volume_the_creation_rule_follows_the_device_offer() {
    let l = volume(56, 70, 45, 37);
    assert!(units::forms_units(&l));
    let unitless = !units::forms_units(&l);
    let mut p = FakeProbe::yes();
    assert_eq!(make::verdict(true, true, unitless, &full(), &vol_ask(37), &mut p), Verdict::Sparse);
    assert_eq!(make::verdict(true, true, unitless, &SparseOffer { std3d_shape: false, ..full() }, &vol_ask(37), &mut p), Verdict::Sparse);
    assert_eq!(make::verdict(true, true, unitless, &SparseOffer { image3d: false, ..full() }, &vol_ask(37), &mut p), Verdict::Dense("prt_sparse_unsupported"));
    assert_eq!(make::verdict(true, true, unitless, &SparseOffer { image2d: false, ..full() }, &vol_ask(37), &mut p), Verdict::Sparse, "a 2D feature is not asked of a volume");
    assert_eq!(make::verdict(true, true, unitless, &SparseOffer { binding: false, ..full() }, &vol_ask(37), &mut p), Verdict::Dense("prt_sparse_unsupported"));
    assert_eq!(make::verdict(true, true, unitless, &SparseOffer { queue_family: None, ..full() }, &vol_ask(37), &mut p), Verdict::Dense("prt_sparse_no_queue"));
    assert_eq!(make::verdict(true, true, unitless, &SparseOffer { strict: false, ..full() }, &vol_ask(37), &mut p), Verdict::Dense("prt_device_not_strict"));
    assert_eq!(make::verdict(true, false, unitless, &full(), &vol_ask(37), &mut p), Verdict::Dense("prt_sparse_unsupported"));
    assert_eq!(make::verdict(true, true, true, &full(), &vol_ask(37), &mut p), Verdict::Dense("prt_bind_granularity"));
    // Must change nothing: no non-resident byte, any device, any attach state: plain.
    for o in [SparseOffer::default(), full(), SparseOffer { image3d: false, ..full() }] {
        for attached in [false, true] {
            assert_eq!(make::verdict(false, attached, unitless, &o, &vol_ask(37), &mut p), Verdict::Plain);
        }
    }
    let mut no = FakeProbe { answer: Err("prt_sparse_format_unsupported"), asked: Vec::new() };
    assert_eq!(make::verdict(true, true, unitless, &full(), &vol_ask(37), &mut no), Verdict::Dense("prt_sparse_format_unsupported"));
    assert!(no.asked[0].volume && no.asked[0].depth == 37, "the device is asked the volume's own depth");
    // Every name is one the dense route takes.
    for o in [SparseOffer::default(), SparseOffer { image3d: false, ..full() }, SparseOffer { strict: false, ..full() }, SparseOffer { queue_family: None, ..full() }] {
        if let Verdict::Dense(n) = make::verdict(true, true, unitless, &o, &vol_ask(37), &mut FakeProbe::yes()) {
            assert!(super::super::sparse::dense::route_of(Some(n)).is_dense(), "{n}");
        }
    }
}

/// The device's creation limits (`vkGetPhysicalDeviceImageFormatProperties`) hold a volume's depth to `maxExtent.depth`; a 2D image (depth 1) is held as before.
#[test]
fn sparse_volume_the_depth_limit_is_the_devices() {
    let lim = (2048, 256, 1, 12);
    assert_eq!(make::within_limits(lim, &vol_ask(256)), Ok(()));
    assert_eq!(make::within_limits(lim, &vol_ask(257)), Err("prt_sparse_format_unsupported"));
    assert_eq!(make::within_limits(lim, &Ask { width: 2049, ..vol_ask(1) }), Err("prt_sparse_format_unsupported"));
    assert_eq!(make::within_limits(lim, &Ask { layers: 2, ..vol_ask(1) }), Err("prt_sparse_format_unsupported"));
    assert_eq!(make::within_limits((2048, 1, 256, 12), &Ask { volume: false, depth: 1, layers: 100, levels: 12, ..vol_ask(1) }), Ok(()));
}

struct Log {
    gen_now: std::cell::Cell<u64>,
    events: std::cell::RefCell<Vec<MapEvent>>,
}
impl MapLog for Log {
    fn generation(&self) -> u64 {
        self.gen_now.get()
    }
    fn changes_since(&self, generation: u64) -> Option<(u64, Vec<MapEvent>)> {
        Some((self.gen_now.get(), self.events.borrow().iter().filter(|e| e.map_gen > generation).copied().collect()))
    }
}

/// The residency feed follows a volume: the game unmaps slabs 1 and 2 (their slices are unbound, slab 0 stays), then maps slab 2 (its binds, ordered, memory from
/// the pool, only its own slices); the units that became resident are listed for the upload. A span that cuts a block is named and binds nothing.
#[test]
fn sparse_volume_the_feed_unbinds_and_binds_the_slabs_the_game_maps() {
    let l = volume(56, 70, 45, 37);
    let f = fs3([32, 32, 16], NONE, 1, 0);
    let slab_bytes = l.slice_size / 3;
    let sink = Arc::new(RecSink::default());
    let shared: SharedBinder = Arc::new(Mutex::new(HostBinder::new(sink.clone())));
    let (image, id) = (vk::Image::from_raw(0x61), SparseId(1));
    let units0 = units_in(&l, &f, &[]);
    {
        let mut h = shared.lock();
        h.register(id, image, geom_of(&l, &f));
        h.set_residency(image, &units0).unwrap();
    }
    assert_eq!(sink.ops.lock().len(), 1);
    let mut feed = Feed::new();
    feed.register(id, image, BASE, BASE + l.slice_size, Box::new(ImageUnits { layout: l.clone(), base: BASE, layers: 1, levels: 1, fs: f }), units0, 0);
    let log = Log { gen_now: std::cell::Cell::new(0), events: std::cell::RefCell::new(Vec::new()) };
    let mut io = LaneBinder(shared.clone());
    let mut spans = vec![(BASE + slab_bytes, BASE + l.slice_size)];
    log.gen_now.set(1);
    log.events.borrow_mut().push(MapEvent { map_gen: 1, start: BASE + slab_bytes, end: BASE + l.slice_size });
    let out = feed.poll(&log, &|r| non_resident_spans_of(&spans, r), &mut io);
    assert!(out.refused.is_empty(), "{out:?}");
    assert_eq!((out.changes.len(), out.changes[0].unmapped.len(), out.changes[0].mapped.len()), (1, 12, 0));
    {
        let ops = sink.ops.lock();
        let op = &ops[1];
        assert!(op.ordered && op.blocks.iter().all(|b| b.memory.is_none() && b.offset[2] >= 16));
        let z = z_covered(op, 37);
        assert_eq!((z[0], z[15], z[16], z[36]), (false, false, true, true));
    }
    spans = vec![(BASE + slab_bytes, BASE + 2 * slab_bytes)];
    log.gen_now.set(2);
    log.events.borrow_mut().push(MapEvent { map_gen: 2, start: BASE + 2 * slab_bytes, end: BASE + 3 * slab_bytes });
    let out = feed.poll(&log, &|r| non_resident_spans_of(&spans, r), &mut io);
    assert!(out.refused.is_empty(), "{out:?}");
    assert_eq!((out.changes[0].mapped.len(), out.changes[0].unmapped.len()), (6, 0));
    assert!(out.changes[0].mapped.iter().all(|p| matches!(p, Part::Unit(Unit { slab: 2, .. }))));
    {
        let ops = sink.ops.lock();
        let op = ops.last().unwrap();
        assert!(op.ordered && op.blocks.len() == 6 && op.blocks.iter().all(|b| b.memory.is_some() && b.offset[2] == 32 && b.extent[2] == 5));
    }
    let before = sink.ops.lock().len();
    spans = vec![(BASE + 4, BASE + 8), (BASE + slab_bytes, BASE + 2 * slab_bytes)];
    log.gen_now.set(3);
    log.events.borrow_mut().push(MapEvent { map_gen: 3, start: BASE + 4, end: BASE + 8 });
    let out = feed.poll(&log, &|r| non_resident_spans_of(&spans, r), &mut io);
    assert_eq!(out.refused.len(), 1);
    assert_eq!(out.refused[0].1, "prt_bind_granularity");
    assert_eq!(sink.ops.lock().len(), before);
}

/// The upload for newly mapped units: the units of a volume hold its one level, whose guest bytes are the whole volume (`level_range`), so the existing masked
/// upload reads the volume's bytes and detiles every slice as one region; a volume with no resident unit uploads nothing (the mask), and a volume has no
/// second level.
#[test]
fn sparse_volume_newly_mapped_units_upload_the_volumes_slices() {
    let l = volume(56, 40, 40, 20);
    assert_eq!(units::level_range(&l, 0), Some((0, l.slice_size)));
    assert_eq!(units::level_range(&l, 1), None, "a volume has one level");
    let f = fs3([32, 32, 16], NONE, 1, 0);
    let all = units_in(&l, &f, &[]);
    let none = units_in(&l, &f, &[(BASE, BASE + l.slice_size)]);
    assert!(LevelMask::of(&all, 1, 1, &f).resident(0, 0) && !LevelMask::of(&none, 1, 1, &f).resident(0, 0));
    assert_eq!(units::part_levels(&f, 1, unit(0, 0, 1)), (0, 0));
    let mut tiled = vec![0u8; l.slice_size as usize];
    for z in 0..20u32 {
        for y in 0..40u32 {
            for x in 0..40u32 {
                let o = l.offset_3d(x, y, z) as usize;
                tiled[o..o + 4].copy_from_slice(&((z << 16) | (y << 8) | x).to_le_bytes());
            }
        }
    }
    let mut out = vec![0u8; 40 * 40 * 20 * 4];
    l.detile_volume_into(&tiled, &mut out);
    let texel = |x: usize, y: usize, z: usize| u32::from_le_bytes(out[((z * 40 + y) * 40 + x) * 4..][..4].try_into().unwrap());
    assert_eq!((texel(0, 0, 0), texel(39, 39, 19), texel(5, 7, 16)), (0, (19 << 16) | (39 << 8) | 39, (16 << 16) | (7 << 8) | 5));
}
