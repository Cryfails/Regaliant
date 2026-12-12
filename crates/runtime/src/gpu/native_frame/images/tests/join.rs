//! The join of the sparse residency parts (piece prtb7join): which route each image takes on a made-up device report (no sparse, sparse without strict
//! residency, full sparse), that an image with no non-resident byte takes the plain path, and that the binder, the units and the change feed agree.

use super::*;
use crate::gpu::native_frame::images::sparse::bind::{BindSink, ImageGeom};
use crate::gpu::native_frame::images::sparse::dense::{self, Route};
use crate::gpu::native_frame::images::sparse::feed::{Feed, MapLog, UnitMap};
use crate::gpu::native_frame::images::sparse::host::{HostBinder, ImageUnits, LaneBinder, SharedBinder, StoreBinder};
use crate::gpu::native_frame::images::sparse::make::{self, Ask, Verdict, fakes::FakeProbe};
use crate::gpu::native_frame::images::sparse::units::{self, LevelGeom, LevelMask};
use crate::gpu::native_frame::images::sparse::{FormatSparse, MapEvent, Part, Residency, SparseId, SparseOffer};
use crate::gpu::native_frame::issue::arena::non_resident_spans_of;
use crate::gpu::native_frame::submit::binds::ImageBindOp;
use ash::vk::Handle;
use parking_lot::Mutex;
use std::sync::Arc;

pub(super) const BASE: u64 = 0x10_0000;

/// The device reports of the three kinds of device the route rule must serve.
pub(super) fn none() -> SparseOffer {
    SparseOffer::default()
}
fn non_strict() -> SparseOffer {
    SparseOffer { binding: true, image2d: true, image3d: true, strict: false, std2d_shape: true, queue_family: Some(0), ..SparseOffer::default() }
}
pub(super) fn full() -> SparseOffer {
    SparseOffer { binding: true, image2d: true, image3d: true, strict: true, std2d_shape: true, queue_family: Some(0), ..SparseOffer::default() }
}

fn ask(volume: bool) -> Ask {
    Ask { format: vk::Format::R8G8B8A8_UNORM, usage: vk::ImageUsageFlags::SAMPLED, flags: make::sparse_flags(vk::ImageCreateFlags::empty()), volume, samples: vk::SampleCountFlags::TYPE_1, width: 128, height: 128, depth: if volume { 32 } else { 1 }, layers: 4, levels: 8 }
}

/// The route an image takes: the creation rule (`make::verdict`) and the route its fallback name gives (`dense::route_of`), as `build` composes them.
fn route(has_spans: bool, attached: bool, thick: bool, offer: &SparseOffer, volume: bool) -> (Verdict, Route) {
    let v = make::verdict(has_spans, attached, thick, offer, &ask(volume), &mut FakeProbe::yes());
    let r = match v {
        Verdict::Dense(n) => dense::route_of(Some(n)),
        Verdict::Sparse | Verdict::Plain => Route::Normal,
    };
    (v, r)
}

#[test]
fn a_device_that_offers_nothing_makes_every_prt_image_dense_and_names_it() {
    for volume in [false, true] {
        let (v, r) = route(true, true, false, &none(), volume);
        assert_eq!((v, r), (Verdict::Dense("prt_sparse_unsupported"), Route::Dense("prt_sparse_unsupported")), "volume {volume}");
    }
    let (v, r) = route(true, true, false, &SparseOffer { queue_family: None, ..full() }, false);
    assert_eq!((v, r), (Verdict::Dense("prt_sparse_no_queue"), Route::Dense("prt_sparse_no_queue")));
}

#[test]
fn sparse_without_strict_residency_makes_the_image_dense_under_prt_device_not_strict() {
    let (v, r) = route(true, true, false, &non_strict(), false);
    assert_eq!((v, r), (Verdict::Dense("prt_device_not_strict"), Route::Dense("prt_device_not_strict")));
}

/// Full sparse: the 2D image is sparse (route B); a layout that names no bytes for its levels is dense under `prt_bind_granularity` (a volume's thick layout names its volume and forms units: `sparse_volume`); no binder attached is dense under
/// `prt_sparse_unsupported`; a device that refuses the format sends it dense by name. Must change nothing: an image with no non-resident byte is plain on
/// every device and every attach state, with no name.
#[test]
fn a_full_sparse_device_makes_a_prt_image_sparse_and_a_plain_image_stays_plain() {
    assert_eq!(route(true, true, false, &full(), false), (Verdict::Sparse, Route::Normal));
    assert_eq!(route(true, true, true, &full(), false).0, Verdict::Dense("prt_bind_granularity"));
    assert_eq!(route(true, false, false, &full(), false).0, Verdict::Dense("prt_sparse_unsupported"));
    for offer in [none(), non_strict(), full()] {
        for attached in [false, true] {
            assert_eq!(route(false, attached, false, &offer, false), (Verdict::Plain, Route::Normal), "{offer:?} attached {attached}");
        }
    }
    let mut no = FakeProbe { answer: Err("prt_sparse_format_unsupported"), asked: Vec::new() };
    assert_eq!(make::verdict(true, true, false, &full(), &ask(false), &mut no), Verdict::Dense("prt_sparse_format_unsupported"));
    // Every name a verdict gives is one the dense route takes (no image is lost between the two).
    for offer in [none(), non_strict(), full(), SparseOffer { queue_family: None, ..full() }] {
        for (attached, thick) in [(false, false), (true, false), (true, true)] {
            if let Verdict::Dense(n) = make::verdict(true, attached, thick, &offer, &ask(false), &mut FakeProbe::yes()) {
                assert!(dense::route_of(Some(n)).is_dense(), "{n}");
            }
        }
    }
}

/// The route depends only on the report: the same report gives the same route (no card, vendor or driver key in the rule).
#[test]
fn the_route_depends_only_on_the_report() {
    for offer in [none(), non_strict(), full()] {
        assert_eq!(route(true, true, false, &offer, false), route(true, true, false, &offer.clone(), false));
    }
}

// ---------------------------------------------------------------------------------------------
// The binder, the units and the feed over one shared binder
// ---------------------------------------------------------------------------------------------

/// A bind sink that records every op.
#[derive(Default)]
pub(super) struct RecSink {
    pub(super) ops: Mutex<Vec<ImageBindOp>>,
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

/// 40x24 RGBA8, 3 mips, `layers` layers, and the sparse facts of a device whose block is 128x128 texels (the whole level in the tail).
pub(super) fn small(layers: u32) -> (NativeLayout, FormatSparse) {
    let layout = NativeLayout::for_game(&SurfaceDesc { sw_mode: 9, format: 56, width: 40, height: 24, levels: 3, slices: layers, linear_pitch: None }).unwrap();
    let fs = FormatSparse { granularity: [128, 128, 1], flags: vk::SparseImageFormatFlags::empty(), first_tail_lod: 0, tail_size: 0x1_0000, tail_offset: 0, tail_stride: 0x1_0000 };
    (layout, fs)
}

pub(super) fn geom_of(l: &NativeLayout, f: &FormatSparse, layers: u32) -> ImageGeom {
    ImageGeom { levels: LevelGeom::of(l), mip_levels: 3, array_layers: layers, aspect: 1, fs: *f, block_bytes: 0x1_0000, memory_type: 0, compressed: false, block_mode: units::block_mode(l, f), extra: units::Aspects::default(), vk: crate::gpu::native_frame::images::sparse::bindcheck::VkFacts::for_levels(&LevelGeom::of(l)) }
}

pub(super) struct Log {
    pub(super) gen_now: std::cell::Cell<u64>,
    pub(super) events: std::cell::RefCell<Vec<MapEvent>>,
}

impl MapLog for Log {
    fn generation(&self) -> u64 {
        self.gen_now.get()
    }
    fn changes_since(&self, generation: u64) -> Option<(u64, Vec<MapEvent>)> {
        Some((self.gen_now.get(), self.events.borrow().iter().filter(|e| e.map_gen > generation).copied().collect()))
    }
}

/// The image's creation binds its resident parts unordered (no game work runs before a new image); the game's own unmap and map reach the same binder
/// through the feed and are ordered; an unbind carries no memory and a map carries pages.
#[test]
fn creation_binds_unordered_and_the_feed_binds_the_games_changes_ordered_through_the_same_binder() {
    let layers = 3;
    let (l, f) = small(layers);
    let sink = Arc::new(RecSink::default());
    let shared: SharedBinder = Arc::new(Mutex::new(HostBinder::new(sink.clone())));
    let (image, id, slice) = (vk::Image::from_raw(0x77), SparseId(1), l.slice_size);
    // Layer 2 is unmapped at creation.
    let mut spans = vec![(BASE + 2 * slice, BASE + 3 * slice)];
    let units0 = units::units_of(&l, BASE, layers, 3, &spans, &f).unwrap();
    let (geom, bm) = (LevelGeom::of(&l), units::block_mode(&l, &f));
    let parts = make::initial_parts(&units0, &|p| units::place_of(p, &f, &geom, 0x1_0000, true, bm));
    assert!(!parts.is_empty() && parts.iter().all(|(_, r)| *r == Residency::Resident));
    {
        let mut h = shared.lock();
        h.register(id, image, geom_of(&l, &f, layers));
        h.set_residency(image, &parts).unwrap();
    }
    assert!(!sink.ops.lock().is_empty() && sink.ops.lock().iter().all(|o| !o.ordered), "creation: unordered");
    let mask = LevelMask::of(&units0, layers, 3, &f);
    assert!(mask.resident(0, 0) && mask.resident(1, 2) && !mask.resident(2, 0));
    // The feed follows the image through the lane's view of the same binder.
    let mut feed = Feed::new();
    feed.register(id, image, BASE, BASE + u64::from(layers) * slice, Box::new(ImageUnits { layout: l.clone(), base: BASE, layers, levels: 3, fs: f }), units0, 0);
    let log = Log { gen_now: std::cell::Cell::new(0), events: std::cell::RefCell::new(Vec::new()) };
    let mut io = LaneBinder(shared.clone());
    let before = sink.ops.lock().len();
    // The game unmaps layer 0.
    spans.insert(0, (BASE, BASE + slice));
    log.gen_now.set(1);
    log.events.borrow_mut().push(MapEvent { map_gen: 1, start: BASE, end: BASE + slice });
    let out = feed.poll(&log, &|r| non_resident_spans_of(&spans, r), &mut io);
    assert!(out.refused.is_empty(), "{out:?}");
    assert_eq!(out.changes.len(), 1);
    assert!(!out.changes[0].unmapped.is_empty() && out.changes[0].mapped.is_empty());
    {
        let ops = sink.ops.lock();
        assert_eq!(ops.len(), before + 1);
        let op = ops.last().unwrap();
        assert!(op.ordered, "the game's own unmap is ordered against the work it recorded");
        assert!(op.blocks.iter().all(|b| b.memory.is_none()) && op.opaque.iter().all(|o| o.memory.is_none()), "an unbind carries no memory");
    }
    // The game maps layer 2: pages from the same pool, the bind is ordered.
    spans = vec![(BASE, BASE + slice)];
    log.gen_now.set(2);
    log.events.borrow_mut().push(MapEvent { map_gen: 2, start: BASE + 2 * slice, end: BASE + 3 * slice });
    let out = feed.poll(&log, &|r| non_resident_spans_of(&spans, r), &mut io);
    assert!(out.refused.is_empty(), "{out:?}");
    assert_eq!(out.changes.len(), 1);
    assert!(!out.changes[0].mapped.is_empty() && out.changes[0].unmapped.is_empty());
    let ops = sink.ops.lock();
    let op = ops.last().unwrap();
    assert!(op.ordered && op.blocks.iter().all(|b| b.memory.is_some() && b.layer == 2) && op.opaque.iter().all(|o| o.memory.is_some()));
}

/// A change that leaves every unit as it was binds nothing (must change nothing).
#[test]
fn a_change_that_changes_no_unit_binds_nothing() {
    let (l, f) = small(2);
    let sink = Arc::new(RecSink::default());
    let shared: SharedBinder = Arc::new(Mutex::new(HostBinder::new(sink.clone())));
    let (image, id) = (vk::Image::from_raw(0x78), SparseId(1));
    let units0 = units::units_of(&l, BASE, 2, 3, &[], &f).unwrap();
    shared.lock().register(id, image, geom_of(&l, &f, 2));
    let mut feed = Feed::new();
    feed.register(id, image, BASE, BASE + 2 * l.slice_size, Box::new(ImageUnits { layout: l.clone(), base: BASE, layers: 2, levels: 3, fs: f }), units0, 0);
    let log = Log { gen_now: std::cell::Cell::new(1), events: std::cell::RefCell::new(vec![MapEvent { map_gen: 1, start: BASE, end: BASE + 16 }]) };
    let out = feed.poll(&log, &|r| non_resident_spans_of(&[], r), &mut LaneBinder(shared));
    assert!(out.changes.is_empty() && out.refused.is_empty());
    assert!(sink.ops.lock().is_empty());
}

/// `ImageUnits` is `units::units_of` and `units::guest_extent`: a span that cuts a unit is named, and the units' bytes lie inside the image.
#[test]
fn the_feeds_unit_map_gives_the_units_and_their_guest_bytes() {
    let (l, f) = small(2);
    let map = ImageUnits { layout: l.clone(), base: BASE, layers: 2, levels: 3, fs: f };
    let units = map.units(&[]).unwrap();
    assert!(!units.is_empty());
    for (p, _) in &units {
        let (a, b) = map.extent(*p).expect("a unit of the image has bytes");
        assert!(a >= BASE && b <= BASE + 2 * l.slice_size && a < b, "{p:?} {a:#x}..{b:#x}");
    }
    assert_eq!(map.units(&[(BASE + 8, BASE + 16)]).err(), Some("prt_bind_granularity"));
}
