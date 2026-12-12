//! The depth, stencil and metadata aspects of a sparse image (piece prtb8ds), end to end on made-up device reports: the requirements of each aspect shape
//! (`make::pick_aspects`), the units of every plane, the binder's binds (aspect masks and the metadata flag) and the change feed following the stencil plane.

use super::*;
use crate::gpu::native_frame::images::sparse::bind::{BindSink, ImageGeom};
use crate::gpu::native_frame::images::sparse::feed::{Feed, MapLog, UnitMap};
use crate::gpu::native_frame::images::sparse::host::{HostBinder, ImagePlanes, ImageUnits, LaneBinder, SharedBinder, StencilGuest};
use crate::gpu::native_frame::images::sparse::make;
use crate::gpu::native_frame::images::sparse::offer::FormatEntry;
use crate::gpu::native_frame::images::sparse::units::{self, Aspects, LevelGeom, PlaneGeom, StencilIn};
use crate::gpu::native_frame::images::sparse::{FormatSparse, MapEvent, Part, Residency, SparseId, Tail, Unit};
use crate::gpu::native_frame::issue::arena::non_resident_spans_of;
use crate::gpu::native_frame::submit::binds::ImageBindOp;
use ash::vk::Handle;
use parking_lot::Mutex;
use std::sync::Arc;

const D: u32 = vk::ImageAspectFlags::DEPTH.as_raw();
const S: u32 = vk::ImageAspectFlags::STENCIL.as_raw();
const DEPTH_BASE: u64 = 0x10_8a50_0000;
const STENCIL_BASE: u64 = 0x11_0000_0000;
const LAYERS: u32 = 4;
const BLOCK: u64 = 0x1_0000;
const NONE: vk::SparseImageFormatFlags = vk::SparseImageFormatFlags::empty();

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

fn layout(format: u16, side: u32) -> NativeLayout {
    NativeLayout::for_game(&SurfaceDesc { sw_mode: 24, format, width: side, height: side, levels: 1, slices: LAYERS, linear_pitch: None }).expect("layout")
}
fn fs(g: u32, flags: vk::SparseImageFormatFlags, first: u32, tail: u64, offset: u64) -> FormatSparse {
    FormatSparse { granularity: [g, g, 1], flags, first_tail_lod: first, tail_size: tail, tail_offset: offset, tail_stride: 0x2_0000 }
}
fn span(base: u64, slice: u64, layer: u32) -> (u64, u64) {
    (base + u64::from(layer) * slice, base + u64::from(layer + 1) * slice)
}

/// The made-up device: its requirements for a depth and stencil image of 512 x 512 (D32 and a stencil plane, mode 24), as `vkGetImageSparseMemoryRequirements`
/// would return them, in one of the shapes a device may report.
#[derive(Clone, Copy, Debug)]
enum Shape {
    /// One shared depth and stencil entry.
    Shared,
    /// Depth and stencil entries.
    Split,
    /// Depth and stencil entries and a metadata entry.
    SplitMeta,
    /// One shared entry and a metadata entry.
    SharedMeta,
}

fn req(aspect: vk::ImageAspectFlags, g: u32, flags: vk::SparseImageFormatFlags, first: u32, tail: u64, offset: u64) -> (vk::SparseImageMemoryRequirements, FormatEntry) {
    let r = vk::SparseImageMemoryRequirements {
        format_properties: vk::SparseImageFormatProperties { aspect_mask: aspect, image_granularity: vk::Extent3D { width: g, height: g, depth: 1 }, flags },
        image_mip_tail_first_lod: first,
        image_mip_tail_size: tail,
        image_mip_tail_offset: offset,
        image_mip_tail_stride: 0x2_0000,
    };
    (r, FormatEntry::from_vk(&r.format_properties))
}

fn report(shape: Shape) -> (Vec<vk::SparseImageMemoryRequirements>, Vec<FormatEntry>) {
    let ds = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    let meta = req(vk::ImageAspectFlags::METADATA, 64, vk::SparseImageFormatFlags::SINGLE_MIPTAIL, 0, 4 * BLOCK, 0x80_0000);
    let mut v = match shape {
        Shape::Shared | Shape::SharedMeta => vec![req(ds, 128, NONE, 1, 0, 0)],
        Shape::Split | Shape::SplitMeta => vec![req(vk::ImageAspectFlags::DEPTH, 128, NONE, 1, 0, 0), req(vk::ImageAspectFlags::STENCIL, 256, NONE, 1, 0, 0)],
    };
    if matches!(shape, Shape::SplitMeta | Shape::SharedMeta) {
        v.push(meta);
    }
    v.into_iter().unzip()
}

/// What the creation of a sparse depth and stencil image does with `shape`: the requirements, the units over `spans`, the binder's geometry and the binds
/// of the resident parts. The bind sink records every op.
struct Img {
    sink: Arc<RecSink>,
    shared: SharedBinder,
    image: vk::Image,
    id: SparseId,
    units: Vec<(Part, Residency)>,
    guest: (NativeLayout, NativeLayout),
    fs: FormatSparse,
    asp: crate::gpu::native_frame::images::sparse::offer::AspectSparse,
}

fn made(shape: Shape, spans: &[(u64, u64)]) -> Result<Img, &'static str> {
    let (d, s) = (layout(22, 512), layout(1, 512));
    let (reqs, props) = report(shape);
    let asp = make::pick_aspects(&reqs, vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL, &props)?;
    let fs = asp.primary.fs;
    let st = StencilIn { layout: &s, base: STENCIL_BASE, split: asp.stencil.as_ref().map(|p| &p.fs) };
    let units = units::units_of_planes(&d, DEPTH_BASE, LAYERS, 1, spans, &fs, Some(st), asp.meta.as_ref())?;
    let extra = Aspects {
        stencil: asp.stencil.map(|p| PlaneGeom { aspect: p.aspect.as_raw(), fs: p.fs, levels: LevelGeom::of(&s), block_mode: units::block_mode(&s, &p.fs) }),
        meta: asp.meta,
    };
    let geom = ImageGeom { levels: LevelGeom::of(&d), mip_levels: 1, array_layers: LAYERS, aspect: asp.primary.aspect.as_raw(), fs, block_bytes: BLOCK, memory_type: 0, compressed: false, block_mode: units::block_mode(&d, &fs), extra: extra.clone(), vk: crate::gpu::native_frame::images::sparse::bindcheck::VkFacts::for_levels(&LevelGeom::of(&d)) };
    let place = |p| units::place_of_in(p, &fs, &geom.levels, BLOCK, false, geom.block_mode, &extra);
    let parts = make::initial_parts(&units, &place);
    let sink = Arc::new(RecSink::default());
    let shared: SharedBinder = Arc::new(Mutex::new(HostBinder::new(sink.clone())));
    let (image, id) = (vk::Image::from_raw(0x99), SparseId(1));
    {
        let mut h = shared.lock();
        h.register(id, image, geom);
        h.set_residency(image, &parts)?;
    }
    Ok(Img { sink, shared, image, id, units, guest: (d, s), fs, asp })
}

fn block_aspects(op: &ImageBindOp) -> Vec<u32> {
    let mut v: Vec<u32> = op.blocks.iter().map(|b| b.aspect).collect();
    v.sort_unstable();
    v.dedup();
    v
}

#[test]
fn every_shape_of_the_requirements_gives_the_aspects_the_image_has() {
    let img = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    for (shape, shared, split, meta) in [(Shape::Shared, true, false, false), (Shape::Split, false, true, false), (Shape::SplitMeta, false, true, true), (Shape::SharedMeta, true, false, true)] {
        let (reqs, props) = report(shape);
        let a = make::pick_aspects(&reqs, img, &props).unwrap();
        assert_eq!((a.shared_stencil(), a.stencil.is_some(), a.meta.is_some(), a.has_stencil()), (shared, split, meta, true), "{shape:?}");
    }
    // A depth-only image (one entry) and a colour image keep their one entry, whatever the report of a depth and stencil image says.
    let (reqs, props) = report(Shape::Shared);
    let d = req(vk::ImageAspectFlags::DEPTH, 128, NONE, 1, 0, 0);
    assert!(make::pick_aspects(&[d.0], vk::ImageAspectFlags::DEPTH, &[d.1]).is_ok());
    assert_eq!(make::pick_aspects(&reqs, vk::ImageAspectFlags::DEPTH, &props), Err("prt_sparse_format_unsupported"), "a shared entry for a depth-only image covers an aspect it has not");
    assert_eq!(make::pick_aspects(&[d.0], img, &[d.1]), Err("prt_sparse_format_unsupported"), "a depth entry alone does not cover a stencil aspect");
}

#[test]
fn a_sparse_depth_and_stencil_image_of_a_split_device_binds_each_aspect_with_its_own_mask() {
    let m = made(Shape::Split, &[span(STENCIL_BASE, m_slice(), 3)]).unwrap();
    let ops = m.sink.ops.lock();
    assert_eq!(ops.len(), 1, "one change set");
    let op = &ops[0];
    assert!(!op.ordered && op.opaque.is_empty());
    assert_eq!(block_aspects(op), vec![D, S]);
    // Depth: 16 blocks of 128 texels a layer in four resident layers; stencil: 4 blocks of 256 texels a layer in three resident layers.
    let depth: Vec<_> = op.blocks.iter().filter(|b| b.aspect == D).collect();
    let stencil: Vec<_> = op.blocks.iter().filter(|b| b.aspect == S).collect();
    assert_eq!((depth.len(), stencil.len()), (16 * 4, 4 * 3));
    assert!(depth.iter().all(|b| b.extent == [128, 128, 1] && b.memory.is_some()));
    assert!(stencil.iter().all(|b| b.extent == [256, 256, 1] && b.layer < 3 && b.memory.is_some()), "the stencil plane's layer 3 is unmapped: no bind");
    assert!(stencil.iter().all(|b| b.offset[0] % 256 == 0 && b.offset[1] % 256 == 0));
}

fn m_slice() -> u64 {
    layout(1, 512).slice_size
}
fn d_slice() -> u64 {
    layout(22, 512).slice_size
}

#[test]
fn a_shared_entry_binds_both_aspects_in_one_block_and_the_metadata_with_its_flag() {
    let m = made(Shape::SharedMeta, &[]).unwrap();
    let ops = m.sink.ops.lock();
    let op = &ops[0];
    assert_eq!(block_aspects(op), vec![D | S], "one bind of a block names both aspects");
    assert_eq!(op.blocks.len(), 16 * 4);
    assert_eq!(op.opaque.len(), 1);
    let o = op.opaque[0];
    assert_eq!((o.resource_offset, o.size, o.metadata, o.memory.is_some()), (0x80_0000, 4 * BLOCK, true, true), "All metadata must be bound prior to device use");
    // The metadata is bound even with every unit non-resident: the image is used (read as the device's value) before the game maps anything.
    drop(ops);
    let all_nonres = made(Shape::SharedMeta, &[(DEPTH_BASE, DEPTH_BASE + 4 * d_slice()), (STENCIL_BASE, STENCIL_BASE + 4 * m_slice())]).unwrap();
    let ops = all_nonres.sink.ops.lock();
    assert_eq!(ops.len(), 1);
    assert!(ops[0].blocks.is_empty() && ops[0].opaque.len() == 1 && ops[0].opaque[0].metadata);
}

#[test]
fn a_device_with_no_stencil_or_metadata_entry_binds_exactly_the_first_entry() {
    let m = made(Shape::Shared, &[span(DEPTH_BASE, d_slice(), 1), span(STENCIL_BASE, m_slice(), 1)]).unwrap();
    let ops = m.sink.ops.lock();
    assert!(ops[0].opaque.is_empty(), "no metadata entry, no metadata bind");
    assert_eq!(block_aspects(&ops[0]), vec![D | S]);
    assert_eq!(ops[0].blocks.len(), 16 * 3);
    assert!(ops[0].blocks.iter().all(|b| b.layer != 1));
}

#[test]
fn a_depth_and_stencil_plane_that_disagree_under_a_shared_entry_is_the_dense_route() {
    assert_eq!(made(Shape::Shared, &[span(STENCIL_BASE, m_slice(), 1)]).err(), Some("prt_bind_granularity"));
    assert_eq!(made(Shape::SharedMeta, &[span(DEPTH_BASE, d_slice(), 2)]).err(), Some("prt_bind_granularity"));
    // The split device takes the same spans, aspect by aspect.
    assert!(made(Shape::Split, &[span(STENCIL_BASE, m_slice(), 1)]).is_ok());
    assert!(made(Shape::SplitMeta, &[span(DEPTH_BASE, d_slice(), 2)]).is_ok());
}

#[test]
fn releasing_the_image_unbinds_the_metadata_with_its_flag_and_every_aspect() {
    let m = made(Shape::SplitMeta, &[]).unwrap();
    let before = m.sink.ops.lock().len();
    let v = m.shared.lock().release(m.id, m.image).unwrap();
    assert!(v > 0);
    let ops = m.sink.ops.lock();
    let op = ops.last().unwrap();
    assert_eq!(ops.len(), before + 1);
    assert!(op.blocks.iter().all(|b| b.memory.is_none()) && op.opaque.iter().all(|o| o.memory.is_none()), "an unbind carries no memory");
    assert_eq!(block_aspects(op), vec![D, S]);
    assert_eq!(op.opaque.iter().filter(|o| o.metadata).count(), 1, "the unbind of the metadata names the metadata flag too");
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
impl Log {
    fn change(&self, start: u64, end: u64) {
        let g = self.gen_now.get() + 1;
        self.gen_now.set(g);
        self.events.borrow_mut().push(MapEvent { map_gen: g, start, end });
    }
}

/// The feed over an image made as `shape`: both planes' ranges followed.
fn followed(m: &Img) -> Feed {
    let (d, s) = &m.guest;
    let primary = ImageUnits { layout: d.clone(), base: DEPTH_BASE, layers: LAYERS, levels: 1, fs: m.fs };
    let guest = StencilGuest { layout: s.clone(), base: STENCIL_BASE, split: m.asp.stencil.map(|p| p.fs) };
    let planes = [(DEPTH_BASE, DEPTH_BASE + 4 * d.slice_size), (STENCIL_BASE, STENCIL_BASE + 4 * s.slice_size)];
    let mut feed = Feed::new();
    feed.register_planes(m.id, m.image, &planes, Box::new(ImagePlanes { primary, stencil: Some(guest), meta: m.asp.meta }), m.units.clone(), 0);
    feed
}

#[test]
fn the_feed_follows_the_stencil_plane_of_a_split_image_and_binds_only_its_aspect() {
    let m = made(Shape::SplitMeta, &[]).unwrap();
    let mut feed = followed(&m);
    let log = Log { gen_now: std::cell::Cell::new(0), events: std::cell::RefCell::new(Vec::new()) };
    let mut io = LaneBinder(m.shared.clone());
    let before = m.sink.ops.lock().len();
    // The game unmaps the stencil plane's layer 1 (memory far from the depth plane): the image is met by that range.
    let mut spans = vec![span(STENCIL_BASE, m_slice(), 1)];
    log.change(spans[0].0, spans[0].1);
    let out = feed.poll(&log, &|r| non_resident_spans_of(&spans, r), &mut io);
    assert!(out.refused.is_empty(), "{out:?}");
    assert_eq!(out.changes.len(), 1);
    assert!(out.changes[0].mapped.is_empty() && out.changes[0].unmapped.len() == 4 && out.changes[0].unmapped.iter().all(|p| matches!(p, Part::Stencil(u) if u.layer == 1)));
    {
        let ops = m.sink.ops.lock();
        assert_eq!(ops.len(), before + 1);
        let op = ops.last().unwrap();
        assert!(op.ordered, "the game's own unmap is ordered against its work");
        assert_eq!(block_aspects(op), vec![S], "the depth aspect and the metadata are untouched");
        assert!(op.blocks.iter().all(|b| b.memory.is_none() && b.layer == 1) && op.opaque.is_empty());
    }
    // A second poll with the same state changes nothing (must change nothing); so does a change far from both planes.
    log.change(0x1000, 0x2000);
    let out = feed.poll(&log, &|r| non_resident_spans_of(&spans, r), &mut io);
    assert!(out.changes.is_empty() && out.refused.is_empty());
    assert_eq!(m.sink.ops.lock().len(), before + 1);
    // The game maps it again: pages from the same pool, the stencil blocks bound again.
    spans.clear();
    log.change(STENCIL_BASE, STENCIL_BASE + 4 * m_slice());
    let out = feed.poll(&log, &|r| non_resident_spans_of(&spans, r), &mut io);
    assert_eq!((out.changes.len(), out.changes[0].mapped.len()), (1, 4));
    let ops = m.sink.ops.lock();
    assert!(ops.last().unwrap().blocks.iter().all(|b| b.aspect == S && b.memory.is_some() && b.layer == 1));
}

#[test]
fn the_feed_binds_a_shared_entry_only_when_both_planes_agree() {
    let m = made(Shape::Shared, &[]).unwrap();
    let mut feed = followed(&m);
    let log = Log { gen_now: std::cell::Cell::new(0), events: std::cell::RefCell::new(Vec::new()) };
    let mut io = LaneBinder(m.shared.clone());
    let before = m.sink.ops.lock().len();
    // The stencil plane's layer 2 alone is unmapped: one block cannot be half bound, the image is left as it was and named.
    let mut spans = vec![span(STENCIL_BASE, m_slice(), 2)];
    log.change(spans[0].0, spans[0].1);
    let out = feed.poll(&log, &|r| non_resident_spans_of(&spans, r), &mut io);
    assert_eq!(out.refused, vec![(m.id, "prt_bind_granularity")]);
    assert!(out.changes.is_empty());
    assert_eq!(m.sink.ops.lock().len(), before);
    // The depth plane's layer 2 is unmapped too: now every block of the layer is unbound, with both aspects named.
    spans.push(span(DEPTH_BASE, d_slice(), 2));
    spans.sort_unstable();
    log.change(DEPTH_BASE, DEPTH_BASE + 4 * d_slice());
    let out = feed.poll(&log, &|r| non_resident_spans_of(&spans, r), &mut io);
    assert!(out.refused.is_empty(), "{out:?}");
    assert_eq!(out.changes[0].unmapped.len(), 16);
    let ops = m.sink.ops.lock();
    let op = ops.last().unwrap();
    assert_eq!(block_aspects(op), vec![D | S]);
    assert!(op.blocks.iter().all(|b| b.layer == 2 && b.memory.is_none()));
}

#[test]
fn the_unit_map_of_the_planes_gives_every_aspect_its_guest_bytes() {
    let m = made(Shape::Split, &[]).unwrap();
    let (d, s) = &m.guest;
    let primary = ImageUnits { layout: d.clone(), base: DEPTH_BASE, layers: LAYERS, levels: 1, fs: m.fs };
    let map = ImagePlanes { primary, stencil: Some(StencilGuest { layout: s.clone(), base: STENCIL_BASE, split: m.asp.stencil.map(|p| p.fs) }), meta: m.asp.meta };
    let units = map.units(&[]).unwrap();
    assert_eq!(units.len(), 16 * 4 + 4 * 4 + 0, "every depth block, every stencil block, and no metadata (not in the split report)");
    for (p, r) in &units {
        assert_eq!(*r, Residency::Resident);
        let (a, b) = map.extent(*p).unwrap_or_else(|| panic!("{p:?} has guest bytes"));
        let (lo, hi) = if matches!(p, Part::Stencil(_)) { (STENCIL_BASE, STENCIL_BASE + 4 * s.slice_size) } else { (DEPTH_BASE, DEPTH_BASE + 4 * d.slice_size) };
        assert!(lo <= a && b <= hi && a < b, "{p:?}");
        assert_eq!(map.second_extent(*p), None, "a split entry has one range a part");
    }
    // The metadata aspect has no guest bytes at all and the shared entry's unit has two ranges.
    let m = made(Shape::SharedMeta, &[]).unwrap();
    let (d, s) = &m.guest;
    let primary = ImageUnits { layout: d.clone(), base: DEPTH_BASE, layers: LAYERS, levels: 1, fs: m.fs };
    let map = ImagePlanes { primary, stencil: Some(StencilGuest { layout: s.clone(), base: STENCIL_BASE, split: None }), meta: m.asp.meta };
    assert_eq!(map.extent(Part::Meta(Tail { layer: 0 })), None);
    assert_eq!(map.second_extent(Part::Meta(Tail { layer: 0 })), None);
    let u = Part::Unit(Unit { layer: 1, level: 0, block: None, slab: 0 });
    let (a, b) = map.second_extent(u).unwrap();
    assert_eq!((a, b), (STENCIL_BASE + s.slice_size, STENCIL_BASE + 2 * s.slice_size), "the stencil plane's level of the unit's layer");
}
