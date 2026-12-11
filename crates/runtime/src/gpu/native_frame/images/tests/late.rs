//! The gaps the join of the sparse residency parts left (piece prtb8late): the plain cases of the creation rule, each named or proven empty, and an image that
//! is fully resident when made and unmapped later by the game (a late unmap, followed by route B's feed and by route C's events). No device is used here; the
//! same rules run on the real device in `devsparse.rs` (`--ignored`). The evict gating of a retired sparse image is tested in `evict.rs`.

use super::join::{BASE, Log, RecSink, geom_of, none, full, small};
use super::*;
use crate::gpu::native_frame::images::sparse::attempt::{Case, prt_case};
use crate::gpu::native_frame::images::sparse::dense::{self, Action, Dense, Route};
use crate::gpu::native_frame::images::sparse::feed::{Feed, UnitMap, in_prt_aperture};
use crate::gpu::native_frame::images::sparse::host::{HostBinder, ImageUnits, LaneBinder, SharedBinder, StoreBinder};
use crate::gpu::native_frame::images::sparse::units::{self, LevelGeom, LevelMask};
use crate::gpu::native_frame::images::sparse::{MapEvent, Part, Residency, SparseId};
use crate::gpu::native_frame::issue::arena::non_resident_spans_of;
use crate::gpu::native_frame::issue::seam::fakes::OneRun;
use ash::vk::Handle;
use parking_lot::Mutex;
use std::cell::Cell;
use std::sync::Arc;

// ---------------------------------------------------------------------------------------------
// The creation rule: every case of `prt_case`
// ---------------------------------------------------------------------------------------------

/// Every value of the three inputs: a layout with bytes, with none, or unavailable; non-resident bytes now or not; the span in an aperture or not. The
/// aperture is asked only when its answer decides (never for an image with a non-resident byte, never for a slice of no byte).
#[test]
fn the_creation_rule_names_each_plain_case_and_asks_the_aperture_only_when_it_decides() {
    let asked = Cell::new(0u32);
    let case = |slice: Option<u64>, spans: bool, region: bool| {
        asked.set(0);
        let c = prt_case(slice, spans, &|| {
            asked.set(asked.get() + 1);
            region
        });
        (c, asked.get())
    };
    let ss = Some(0x1_0000);
    // A layout with bytes.
    assert_eq!(case(ss, true, false), (Case::Prt, 0), "non-resident bytes now: a PRT image, the aperture is not asked");
    assert_eq!(case(ss, true, true), (Case::Prt, 0));
    assert_eq!(case(ss, false, true), (Case::Prt, 1), "fully resident in an aperture: a PRT image (the late unmap)");
    assert_eq!(case(ss, false, false), (Case::Plain, 1), "outside every aperture: made as it always was");
    // A slice of no byte holds no byte that can be non-resident: plain, nothing asked, whatever the other inputs say.
    for (spans, region) in [(false, false), (false, true), (true, false), (true, true)] {
        assert_eq!(case(Some(0), spans, region), (Case::Plain, 0), "spans {spans} region {region}");
    }
    // An unavailable layout: named plain where the image lies in an aperture, plain without a name elsewhere.
    assert_eq!(case(None, false, true), (Case::PlainNamed("prt_layout_unavailable"), 1));
    assert_eq!(case(None, false, false), (Case::Plain, 1));
    assert_eq!(name::PRT_LAYOUT_UNAVAILABLE, "prt_layout_unavailable");
}

/// The aperture test over the table the title sets (`ps5::prt_apertures`): inside, straddling either edge, touching, beside, empty ranges, unset entries,
/// and a base near the end of the address space (no overflow).
#[test]
fn a_range_is_in_a_prt_region_exactly_when_a_byte_of_it_lies_in_an_aperture() {
    let r = |base: u64, len: u64| GuestRange { base, len };
    let ap = [(0x10_0000, 0x10_0000), (0, 0), (0x80_0000, 0x1000)];
    assert!(in_prt_aperture(r(0x10_0000, 1), &ap) && in_prt_aperture(r(0x1F_FFFF, 1), &ap), "the first and the last byte of an aperture");
    assert!(in_prt_aperture(r(0x12_0000, 0x4000), &ap), "inside");
    assert!(in_prt_aperture(r(0x0F_F000, 0x2000), &ap), "straddles the start");
    assert!(in_prt_aperture(r(0x1F_F000, 0x2000), &ap), "straddles the end");
    assert!(in_prt_aperture(r(0x0, 0x100_0000), &ap), "covers it");
    assert!(in_prt_aperture(r(0x80_0800, 0x10), &ap), "the third entry");
    assert!(!in_prt_aperture(r(0x0F_0000, 0x1_0000), &ap), "ends where the aperture starts");
    assert!(!in_prt_aperture(r(0x20_0000, 0x1_0000), &ap), "starts where the aperture ends");
    assert!(!in_prt_aperture(r(0x12_0000, 0), &ap), "an empty range holds no byte");
    assert!(!in_prt_aperture(r(0x40_0000, 0x1000), &ap), "between the apertures");
    assert!(!in_prt_aperture(r(0, 0x1000), &[(0, 0); 3]), "no aperture set: nothing is in a PRT region");
    assert!(!in_prt_aperture(r(0x10_0000, 0x1000), &[(0x10_0000, 0), (0, 0), (0, 0)]), "an entry of size 0 is not set");
    assert!(in_prt_aperture(r(u64::MAX - 0x1000, u64::MAX), &[(u64::MAX - 0x800, 0x4000), (0, 0), (0, 0)]), "no overflow at the end of the space");
}

/// An arena over one run of bytes with the PRT apertures the title set and the bytes the game has left unmapped inside them.
struct Region {
    run: OneRun,
    nonres: Vec<(u64, u64)>,
    apertures: Vec<(u64, u64)>,
}

impl Arena for Region {
    fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
        self.run.locate(r)
    }
    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.run.read(r, out)
    }
    fn save_hole(&self, r: GuestRange) -> Option<&str> {
        self.run.save_hole(r)
    }
    fn non_resident(&self, r: GuestRange) -> bool {
        !non_resident_spans_of(&self.nonres, r).is_empty()
    }
    fn non_resident_spans(&self, r: GuestRange) -> Vec<(u64, u64)> {
        non_resident_spans_of(&self.nonres, r)
    }
    fn prt_region(&self, r: GuestRange) -> bool {
        self.apertures.iter().any(|&(a, b)| a < r.base.saturating_add(r.len) && r.base < b)
    }
}

fn region_arena(nonres: Vec<(u64, u64)>, apertures: Vec<(u64, u64)>) -> Region {
    Region { run: OneRun { base: BASE, bytes: Vec::new(), save_holes: Vec::new() }, nonres, apertures }
}

/// The route an image fully resident in an aperture takes on each device report: route B's where the device offers sparse images, the named fallback
/// elsewhere; and an image outside every aperture is `Normal` on every report (must change nothing). A replay's arena (the default) is never in a region.
#[test]
fn a_fully_resident_image_in_an_aperture_takes_the_devices_route_and_one_outside_changes_nothing() {
    let (layout, _f) = small(3);
    let slice = layout.slice_size;
    let inside = region_arena(Vec::new(), vec![(BASE - 0x1_0000, BASE + 3 * slice + 0x1_0000)]);
    let outside = region_arena(Vec::new(), vec![(BASE + 0x100_0000, BASE + 0x200_0000)]);
    let replay = OneRun { base: BASE, bytes: Vec::new(), save_holes: Vec::new() };
    assert_eq!(dense::route_for(&inside, BASE, slice, 3, false, &none()), Route::Dense("prt_sparse_unsupported"));
    assert_eq!(dense::route_for(&inside, BASE, slice, 3, false, &full()), Route::Normal, "route B's, not this route's");
    assert_eq!(dense::route_for(&inside, BASE, slice, 3, true, &super::join::none()), Route::Dense("prt_sparse_unsupported"));
    for offer in [none(), full()] {
        assert_eq!(dense::route_for(&outside, BASE, slice, 3, false, &offer), Route::Normal);
        assert_eq!(dense::route_for(&replay, BASE, slice, 3, false, &offer), Route::Normal);
        assert!(!replay.prt_region(GuestRange { base: BASE, len: slice }), "the default arena has no aperture");
    }
    // An image with a non-resident byte keeps its route whether or not the arena names an aperture (the rule asks the spans first).
    let nonres = region_arena(vec![(BASE + slice, BASE + 2 * slice)], Vec::new());
    assert_eq!(dense::route_for(&nonres, BASE, slice, 3, false, &none()), Route::Dense("prt_sparse_unsupported"));
}

// ---------------------------------------------------------------------------------------------
// A late unmap: the image is fully resident when made, the game unmaps later
// ---------------------------------------------------------------------------------------------

/// Route B. The image is made with every unit resident (no span), the creation binds all of them unordered, and the game's own unmap reaches the same
/// binder through the feed as an ordered bind with no memory; the game's map of it again binds pages. A change that leaves the units as they were binds
/// nothing.
#[test]
fn a_sparse_image_made_fully_resident_follows_the_games_later_unmap_and_map() {
    let layers = 3;
    let (l, f) = small(layers);
    let sink = Arc::new(RecSink::default());
    let shared: SharedBinder = Arc::new(Mutex::new(HostBinder::new(sink.clone())));
    let (image, id, slice) = (vk::Image::from_raw(0x91), SparseId(1), l.slice_size);
    let units0 = units::units_of(&l, BASE, layers, 3, &[], &f).unwrap();
    assert!(units0.iter().all(|u| u.1 == Residency::Resident), "no span: every unit resident");
    let (geom, bm) = (LevelGeom::of(&l), units::block_mode(&l, &f));
    let parts = sparse::make::initial_parts(&units0, &|p| units::place_of(p, &f, &geom, 0x1_0000, true, bm));
    assert_eq!(parts.len(), units0.len(), "every unit takes its pages at creation");
    {
        let mut h = shared.lock();
        h.register(id, image, geom_of(&l, &f, layers));
        h.set_residency(image, &parts).unwrap();
    }
    let mask = LevelMask::of(&units0, layers, 3, &f);
    assert!((0..layers).all(|layer| mask.resident(0, layer)), "the upload covers every layer");
    let mut feed = Feed::new();
    feed.register(id, image, BASE, BASE + u64::from(layers) * slice, Box::new(ImageUnits { layout: l.clone(), base: BASE, layers, levels: 3, fs: f }), units0, 0);
    let log = Log { gen_now: Cell::new(0), events: std::cell::RefCell::new(Vec::new()) };
    let mut io = LaneBinder(shared.clone());
    let before = sink.ops.lock().len();
    // A change that touches the image and leaves every unit as it was: nothing is bound.
    log.gen_now.set(1);
    log.events.borrow_mut().push(MapEvent { map_gen: 1, start: BASE, end: BASE + 16 });
    let out = feed.poll(&log, &|r| non_resident_spans_of(&[], r), &mut io);
    assert!(out.changes.is_empty() && out.refused.is_empty());
    assert_eq!(sink.ops.lock().len(), before, "must change nothing");
    // The game unmaps layer 1 (late): the units of layer 1 and only those become non-resident.
    let mut spans = vec![(BASE + slice, BASE + 2 * slice)];
    log.gen_now.set(2);
    log.events.borrow_mut().push(MapEvent { map_gen: 2, start: BASE + slice, end: BASE + 2 * slice });
    let out = feed.poll(&log, &|r| non_resident_spans_of(&spans, r), &mut io);
    assert!(out.refused.is_empty(), "{out:?}");
    assert_eq!(out.changes.len(), 1);
    let ch = &out.changes[0];
    assert!(ch.mapped.is_empty() && !ch.unmapped.is_empty());
    assert!(ch.unmapped.iter().all(|p| match p {
        Part::Unit(u) => u.layer == 1,
        Part::Tail(t) => t.layer == 1,
        // A plain colour image has no stencil or metadata part.
        Part::Stencil(_) | Part::StencilTail(_) | Part::Meta(_) => false,
    }));
    {
        let ops = sink.ops.lock();
        assert_eq!(ops.len(), before + 1);
        let op = ops.last().unwrap();
        assert!(op.ordered, "the game's unmap is ordered against the work it recorded");
        assert!(op.blocks.iter().all(|b| b.memory.is_none() && b.layer == 1) && op.opaque.iter().all(|o| o.memory.is_none()), "an unbind carries no memory");
    }
    // The game maps it again.
    spans.clear();
    log.gen_now.set(3);
    log.events.borrow_mut().push(MapEvent { map_gen: 3, start: BASE + slice, end: BASE + 2 * slice });
    let out = feed.poll(&log, &|r| non_resident_spans_of(&spans, r), &mut io);
    assert!(out.refused.is_empty(), "{out:?}");
    assert!(out.changes[0].unmapped.is_empty() && !out.changes[0].mapped.is_empty(), "mapped again: its texels are read again by the remap");
    let ops = sink.ops.lock();
    let op = ops.last().unwrap();
    assert!(op.ordered && op.blocks.iter().all(|b| b.memory.is_some() && b.layer == 1) && op.opaque.iter().all(|o| o.memory.is_some()));
}

/// Route C. The dense image is made with no non-resident span; the game's later unmap of a layer overwrites that layer with zero bytes, a cut of a layer
/// reads it again, and a change that leaves the spans as they were does nothing.
#[test]
fn a_dense_image_made_fully_resident_follows_the_games_later_unmap() {
    let (l, _f) = small(3);
    let slice = l.slice_size;
    let d = Dense { fallback: "prt_sparse_unsupported", base: BASE, slice, layers: 3, lo: 0, hi: slice, view: None, mips: 0..l.mips.len(), spans: Vec::new(), depth_runs: None };
    assert!(d.meets(&[MapEvent { map_gen: 1, start: BASE + slice, end: BASE + slice + 16 }]), "an event inside the image");
    assert!(!d.meets(&[MapEvent { map_gen: 1, start: BASE + 3 * slice, end: BASE + 3 * slice + 16 }]), "an event past the image");
    assert!(dense::changes(&d, &[]).is_empty(), "must change nothing: no span before, none now");
    // Layer 1 wholly unmapped: zeroed. Layer 2 cut: read again.
    let now = [(BASE + slice, BASE + 2 * slice), (BASE + 2 * slice + 0x40, BASE + 2 * slice + 0x80)];
    assert_eq!(dense::changes(&d, &now), vec![(1, Action::Zero), (2, Action::Refill)]);
    // The same spans seen again change nothing.
    let seen = Dense { spans: now.to_vec(), ..d.clone() };
    assert!(dense::changes(&seen, &now).is_empty());
    // The game maps layer 1 again: read again.
    assert_eq!(dense::changes(&seen, &now[1..]), vec![(1, Action::Refill)]);
    // The zero copies cover every level of the layer.
    let plan = dense::zero_plan(&l, &d.mips, &[1]);
    assert_eq!(plan.regions.len(), l.mips.len());
    assert!(plan.regions.iter().all(|r| r.layer == 1) && plan.bytes > 0);
}
