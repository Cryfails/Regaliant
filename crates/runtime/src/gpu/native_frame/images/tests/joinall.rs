//! The merged sparse residency (piece prtb9join): a depth and stencil image (split entries and a metadata entry, piece prtb8ds), a volume (piece prtb8vol) and a
//! plain 2D colour image go through the same binder (one `HostBinder`, one bind sink) and the same change feed (one `Feed`, one poll), on made-up device reports.
//! The creation binds are unordered, the game's own unmap and map are ordered, each image's binds name only its own image, aspects and slices, and a poll that
//! moves no unit binds nothing (must change nothing). Per-frame cost: none (pure; the feed's poll is once per game submission).

use super::join::{Log, RecSink};
use super::*;
use crate::gpu::native_frame::images::sparse::bind::ImageGeom;
use crate::gpu::native_frame::images::sparse::feed::Feed;
use crate::gpu::native_frame::images::sparse::host::{HostBinder, ImagePlanes, ImageUnits, LaneBinder, SharedBinder, StencilGuest};
use crate::gpu::native_frame::images::sparse::make;
use crate::gpu::native_frame::images::sparse::offer::FormatEntry;
use crate::gpu::native_frame::images::sparse::units::{self, Aspects, LevelGeom, PlaneGeom, StencilIn};
use crate::gpu::native_frame::images::sparse::{FormatSparse, MapEvent, Part, Residency, SparseId};
use crate::gpu::native_frame::issue::arena::non_resident_spans_of;
use ash::vk::Handle;
use parking_lot::Mutex;
use std::sync::Arc;

const NONE: vk::SparseImageFormatFlags = vk::SparseImageFormatFlags::empty();
const BLOCK: u64 = 0x1_0000;
const DEPTH_BASE: u64 = 0x10_8a50_0000;
const STENCIL_BASE: u64 = 0x11_0000_0000;
const VOL_BASE: u64 = 0x12_0000_0000;
const COLOR_BASE: u64 = 0x13_0000_0000;
const DS_LAYERS: u32 = 4;
const D: u32 = vk::ImageAspectFlags::DEPTH.as_raw();
const S: u32 = vk::ImageAspectFlags::STENCIL.as_raw();
const HANDLES: [u64; 3] = [0xa1, 0xa2, 0xa3];

fn entry(aspect: vk::ImageAspectFlags, g: u32, flags: vk::SparseImageFormatFlags, first: u32, tail: u64, offset: u64) -> (vk::SparseImageMemoryRequirements, FormatEntry) {
    let r = vk::SparseImageMemoryRequirements {
        format_properties: vk::SparseImageFormatProperties { aspect_mask: aspect, image_granularity: vk::Extent3D { width: g, height: g, depth: 1 }, flags },
        image_mip_tail_first_lod: first,
        image_mip_tail_size: tail,
        image_mip_tail_offset: offset,
        image_mip_tail_stride: 0x2_0000,
    };
    (r, FormatEntry::from_vk(&r.format_properties))
}

fn parts_of(units: &[(Part, Residency)], place: &dyn Fn(Part) -> Option<units::Place>) -> Vec<(Part, Residency)> {
    make::initial_parts(units, place)
}

/// Which part's image a bind op names: the index into [`HANDLES`].
fn which(op: &crate::gpu::native_frame::submit::binds::ImageBindOp) -> usize {
    HANDLES.iter().position(|h| *h == op.image).expect("an op of one of the three images")
}

#[test]
fn a_depth_and_stencil_image_a_volume_and_a_plain_image_share_one_binder_and_one_feed() {
    let sink = Arc::new(RecSink::default());
    let shared: SharedBinder = Arc::new(Mutex::new(HostBinder::new(sink.clone())));
    let mut feed = Feed::new();
    let log = Log { gen_now: std::cell::Cell::new(0), events: std::cell::RefCell::new(Vec::new()) };

    // 1. Depth and stencil: depth 512x512 in 128 blocks, stencil 512x512 in 256 blocks, a metadata tail (the split report with a metadata entry).
    let dl = NativeLayout::for_game(&SurfaceDesc { sw_mode: 24, format: 22, width: 512, height: 512, levels: 1, slices: DS_LAYERS, linear_pitch: None }).unwrap();
    let sl = NativeLayout::for_game(&SurfaceDesc { sw_mode: 24, format: 1, width: 512, height: 512, levels: 1, slices: DS_LAYERS, linear_pitch: None }).unwrap();
    let (reqs, props): (Vec<_>, Vec<_>) = [
        entry(vk::ImageAspectFlags::DEPTH, 128, NONE, 1, 0, 0),
        entry(vk::ImageAspectFlags::STENCIL, 256, NONE, 1, 0, 0),
        entry(vk::ImageAspectFlags::METADATA, 64, vk::SparseImageFormatFlags::SINGLE_MIPTAIL, 0, 4 * BLOCK, 0x80_0000),
    ]
    .into_iter()
    .unzip();
    let asp = make::pick_aspects(&reqs, vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL, &props).unwrap();
    let dfs = asp.primary.fs;
    let st = StencilIn { layout: &sl, base: STENCIL_BASE, split: asp.stencil.as_ref().map(|p| &p.fs) };
    let ds_units = units::units_of_planes(&dl, DEPTH_BASE, DS_LAYERS, 1, &[], &dfs, Some(st), asp.meta.as_ref()).unwrap();
    let extra = Aspects { stencil: asp.stencil.map(|p| PlaneGeom { aspect: p.aspect.as_raw(), fs: p.fs, levels: LevelGeom::of(&sl), block_mode: units::block_mode(&sl, &p.fs) }), meta: asp.meta };
    let ds_geom = ImageGeom { levels: LevelGeom::of(&dl), mip_levels: 1, array_layers: DS_LAYERS, aspect: asp.primary.aspect.as_raw(), fs: dfs, block_bytes: BLOCK, memory_type: 0, compressed: false, block_mode: units::block_mode(&dl, &dfs), extra: extra.clone(), vk: crate::gpu::native_frame::images::sparse::bindcheck::VkFacts::for_levels(&LevelGeom::of(&dl)) };
    let ds_parts = parts_of(&ds_units, &|p| units::place_of_in(p, &dfs, &ds_geom.levels, BLOCK, false, ds_geom.block_mode, &extra));

    // 2. Volume 64x64x32 RGBA8: the standard 32x32x16 block, 2 x 2 x 2 units.
    let vl = NativeLayout::for_game_3d(&SurfaceDesc { sw_mode: 9, format: 56, width: 64, height: 64, levels: 1, slices: 32, linear_pitch: None }).unwrap();
    let vfs = FormatSparse { granularity: [32, 32, 16], flags: NONE, first_tail_lod: 1, tail_size: 0, tail_offset: 0x4000_0000, tail_stride: 0 };
    let v_units = units::units_of(&vl, VOL_BASE, 1, 1, &[], &vfs).unwrap();
    assert_eq!(v_units.len(), 8, "2 x 2 blocks in 2 slabs");
    let v_geom = ImageGeom { levels: LevelGeom::of(&vl), mip_levels: 1, array_layers: 1, aspect: 1, fs: vfs, block_bytes: BLOCK, memory_type: 0, compressed: false, block_mode: units::block_mode(&vl, &vfs), extra: Aspects::default(), vk: crate::gpu::native_frame::images::sparse::bindcheck::VkFacts::for_levels(&LevelGeom::of(&vl)) };
    let v_parts = parts_of(&v_units, &|p| units::place_of_in(p, &vfs, &v_geom.levels, BLOCK, false, v_geom.block_mode, &v_geom.extra));

    // 3. Plain 2D colour image 512x256 RGBA8, two layers of 4 x 2 blocks of 128 texels, no mip tail.
    let cl = NativeLayout::for_game(&SurfaceDesc { sw_mode: 9, format: 56, width: 512, height: 256, levels: 1, slices: 2, linear_pitch: None }).unwrap();
    let cfs = FormatSparse { granularity: [128, 128, 1], flags: NONE, first_tail_lod: 1, tail_size: 0, tail_offset: 0, tail_stride: 0 };
    let c_units = units::units_of(&cl, COLOR_BASE, 2, 1, &[], &cfs).unwrap();
    let c_geom = ImageGeom { levels: LevelGeom::of(&cl), mip_levels: 1, array_layers: 2, aspect: 1, fs: cfs, block_bytes: BLOCK, memory_type: 0, compressed: false, block_mode: units::block_mode(&cl, &cfs), extra: Aspects::default(), vk: crate::gpu::native_frame::images::sparse::bindcheck::VkFacts::for_levels(&LevelGeom::of(&cl)) };
    let c_parts = parts_of(&c_units, &|p| units::place_of_in(p, &cfs, &c_geom.levels, BLOCK, false, c_geom.block_mode, &c_geom.extra));

    // Creation: each image registers with the one binder and binds its resident parts, unordered.
    {
        let mut h = shared.lock();
        for (i, (geom, parts)) in [(ds_geom, &ds_parts), (v_geom, &v_parts), (c_geom, &c_parts)].into_iter().enumerate() {
            h.register(SparseId(i as u32 + 1), vk::Image::from_raw(HANDLES[i]), geom);
            h.set_residency(vk::Image::from_raw(HANDLES[i]), parts).unwrap();
        }
    }
    {
        let ops = sink.ops.lock();
        assert_eq!(ops.len(), 3, "one change set for each image, through the one sink");
        assert!(ops.iter().all(|o| !o.ordered), "creation binds are unordered");
        assert_eq!((which(&ops[0]), which(&ops[1]), which(&ops[2])), (0, 1, 2));
        assert!(ops.iter().all(|o| o.blocks.iter().all(|b| b.memory.is_some()) && o.opaque.iter().all(|b| b.memory.is_some())));
        // The depth and stencil image binds both aspects and its metadata with the metadata flag; the volume's binds cover every slice; the colour image is 2D blocks.
        assert_eq!(ops[0].blocks.iter().filter(|b| b.aspect == D).count(), 16 * 4);
        assert_eq!(ops[0].blocks.iter().filter(|b| b.aspect == S).count(), 4 * 4);
        assert_eq!(ops[0].opaque.iter().filter(|o| o.metadata).count(), 1);
        assert_eq!(ops[1].blocks.len(), 8);
        assert!(ops[1].blocks.iter().all(|b| b.extent == [32, 32, 16] && b.offset[2] % 16 == 0 && b.layer == 0));
        assert_eq!(ops[2].blocks.len(), 16, "2 layers of 4 x 2 blocks");
        assert!(ops[2].blocks.iter().all(|b| b.extent == [128, 128, 1] && b.extent[2] == 1) && ops[2].opaque.is_empty());
    }

    // One feed follows all three.
    feed.register_planes(
        SparseId(1),
        vk::Image::from_raw(HANDLES[0]),
        &[(DEPTH_BASE, DEPTH_BASE + u64::from(DS_LAYERS) * dl.slice_size), (STENCIL_BASE, STENCIL_BASE + u64::from(DS_LAYERS) * sl.slice_size)],
        Box::new(ImagePlanes { primary: ImageUnits { layout: dl.clone(), base: DEPTH_BASE, layers: DS_LAYERS, levels: 1, fs: dfs }, stencil: Some(StencilGuest { layout: sl.clone(), base: STENCIL_BASE, split: asp.stencil.map(|p| p.fs) }), meta: asp.meta }),
        ds_units,
        0,
    );
    feed.register(SparseId(2), vk::Image::from_raw(HANDLES[1]), VOL_BASE, VOL_BASE + vl.slice_size, Box::new(ImageUnits { layout: vl.clone(), base: VOL_BASE, layers: 1, levels: 1, fs: vfs }), v_units, 0);
    feed.register(SparseId(3), vk::Image::from_raw(HANDLES[2]), COLOR_BASE, COLOR_BASE + 2 * cl.slice_size, Box::new(ImageUnits { layout: cl.clone(), base: COLOR_BASE, layers: 2, levels: 1, fs: cfs }), c_units, 0);
    let mut io = LaneBinder(shared.clone());
    let before = sink.ops.lock().len();

    // Must change nothing: a change far from every image binds nothing.
    log.gen_now.set(1);
    log.events.borrow_mut().push(MapEvent { map_gen: 1, start: 0x1000, end: 0x2000 });
    let out = feed.poll(&log, &|r| non_resident_spans_of(&[], r), &mut io);
    assert!(out.changes.is_empty() && out.refused.is_empty());
    assert_eq!(sink.ops.lock().len(), before);

    // The game unmaps the stencil plane's layer 1, the volume's second slab and the colour image's layer 1 in one submission: one poll, three images.
    let (vslab, cslice) = (vl.slice_size / 2, cl.slice_size);
    let mut spans = vec![(STENCIL_BASE + sl.slice_size, STENCIL_BASE + 2 * sl.slice_size), (VOL_BASE + vslab, VOL_BASE + vl.slice_size), (COLOR_BASE + cslice, COLOR_BASE + 2 * cslice)];
    log.gen_now.set(2);
    for (a, b) in &spans {
        log.events.borrow_mut().push(MapEvent { map_gen: 2, start: *a, end: *b });
    }
    let out = feed.poll(&log, &|r| non_resident_spans_of(&spans, r), &mut io);
    assert!(out.refused.is_empty(), "{out:?}");
    assert_eq!(out.changes.len(), 3, "each image is one change");
    for c in &out.changes {
        assert!(c.mapped.is_empty() && !c.unmapped.is_empty(), "{c:?}");
    }
    {
        let ops = sink.ops.lock();
        let new = &ops[before..];
        assert_eq!(new.len(), 3);
        assert!(new.iter().all(|o| o.ordered), "the game's own unmaps are ordered");
        assert!(new.iter().all(|o| o.blocks.iter().all(|b| b.memory.is_none()) && o.opaque.iter().all(|b| b.memory.is_none())));
        let of = |i: usize| new.iter().find(|o| which(o) == i).unwrap();
        // Stencil only (depth and metadata untouched), layer 1; the volume's z 16..32 only; the colour image's layer 1 only.
        assert!(of(0).blocks.len() == 4 && of(0).blocks.iter().all(|b| b.aspect == S && b.layer == 1) && of(0).opaque.is_empty());
        assert!(of(1).blocks.len() == 4 && of(1).blocks.iter().all(|b| b.offset[2] == 16 && b.extent[2] == 16));
        assert!(of(2).blocks.len() == 8 && of(2).blocks.iter().all(|b| b.layer == 1));
    }

    // The game maps all three again: pages from the one pool, ordered, and the units that became resident are listed for the upload.
    let before = sink.ops.lock().len();
    spans.clear();
    log.gen_now.set(3);
    for (a, b) in [(STENCIL_BASE, STENCIL_BASE + 4 * sl.slice_size), (VOL_BASE, VOL_BASE + vl.slice_size), (COLOR_BASE, COLOR_BASE + 2 * cl.slice_size)] {
        log.events.borrow_mut().push(MapEvent { map_gen: 3, start: a, end: b });
    }
    let out = feed.poll(&log, &|r| non_resident_spans_of(&spans, r), &mut io);
    assert!(out.refused.is_empty(), "{out:?}");
    assert_eq!(out.changes.len(), 3);
    assert!(out.changes.iter().all(|c| !c.mapped.is_empty() && c.unmapped.is_empty()));
    let ops = sink.ops.lock();
    let new = &ops[before..];
    assert_eq!(new.len(), 3);
    assert!(new.iter().all(|o| o.ordered && o.blocks.iter().all(|b| b.memory.is_some())));
    // No page is bound twice in one batch: the pages of the three images' binds are distinct.
    let mut pages: Vec<_> = new.iter().flat_map(|o| o.blocks.iter().filter_map(|b| b.memory)).collect();
    let all = pages.len();
    pages.sort_by_key(|p| (p.chunk, p.offset));
    pages.dedup();
    assert_eq!(pages.len(), all, "one pool: no page is given to two units");
}
