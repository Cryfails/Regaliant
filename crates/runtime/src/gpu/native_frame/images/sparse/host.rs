//! The join of the sparse residency mechanism (DRAFT-B, piece prtb7join): the one binder the image store, the change feed and the page pool share, and
//! the change work the feed hands the store.
//!
//! One interface for each role (the parts were written against guessed ones; the guesses are gone):
//! - Pages and binds: [`bind::Binder`] (prtb3bind) is the only owner of pages. The image store reaches it through [`StoreBinder`] (register, set a
//!   residency, release), the change feed through [`LaneBinder`] (`feed::Pages` and `SparseBinds`), both over the same [`SharedBinder`].
//! - Units of an image: `units::units_of` and `units::place_of` (prtb2make) are the only geometry; the feed asks them through [`ImageUnits`]
//!   (`feed::UnitMap`), the binder through `bind::ImageGeom::shape`, which is `place_of` cut into blocks.
//! - Device facts: `Ctx::sparse` (`SparseOffer`, prtb1dev), the format's own entry (`Ctx::sparse_format_entries`) and the bind queue
//!   (`Ctx::with_sparse_queue`).
//!
//! Per-frame cost: none. A change set of the game costs what `feed` and `bind` say; [`PendingMaps::push`] and [`PendingMaps::take`] move one `Vec` under
//! a lock once per game submission that changed the map, and the store reads one relaxed atomic flag per texture fetch.

use super::feed::{ImageChange, Pages, SparseLane, UnitMap};
use super::bind::{BindSink, Binder, ImageGeom};
use super::units;
use super::{BindList, FormatSparse, MapEvent, PageRef, Part, Residency, SparseBinds, SparseId, SparseOffer, Unit};
use crate::gpu::native_frame::detile::NativeLayout;
use crate::gpu::native_frame::issue::seam::ImageStore;
use crate::gpu::native_frame::submit::{self, Spine, binds::ImageBindOp};
use ash::vk;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicBool, Ordering};

/// The carry's count and its capped line for a gap (G487, `images/alias.rs`), reached from outside `images` through this one route: `images.rs` names no
/// path to the alias module, and `sparse` is the part of `images` the rest of `native_frame` can name. Used by `guest.rs`, `importrule.rs`,
/// `live/visibility.rs` and `live/write_claims.rs` (unit N22-KC2).
pub(in crate::gpu::native_frame) use crate::gpu::native_frame::images::alias::note_range_gap_carried;
/// The process-wide count of carried gaps (`note_range_gap_carried`, `note_gap_carried`), for the census and the tests.
#[allow(unused_imports)] // read by the census wiring and the tests
pub(in crate::gpu::native_frame) use crate::gpu::native_frame::images::alias::arena_gap_carried;

/// What the image store asks of the binder: one interface, implemented by [`HostBinder`] over the real binder (and by a recorder in the tests).
pub trait StoreBinder: Send {
    /// Makes sparse image `image` (named `id` in the store) known, nothing bound yet.
    fn register(&mut self, id: SparseId, image: vk::Image, geom: ImageGeom);
    /// Takes pages for the parts that become resident and unbinds the parts that become non-resident (`Binder::set_residency`); returns the bind value
    /// later work waits (0: nothing changed). Err: `prt_page_pool_full`, `prt_bind_granularity`, or the spine's stop name.
    fn set_residency(&mut self, image: vk::Image, parts: &[(Part, Residency)]) -> Result<u64, &'static str>;
    /// The image is retired: every resident part is unbound, its pages return when the bind has passed. Returns the bind value the image's
    /// destruction waits for (0: it held nothing).
    fn release(&mut self, id: SparseId, image: vk::Image) -> Result<u64, &'static str>;
    /// The image is destroyed with the device idle (the store goes): its pages return now, nothing is queued.
    fn forget(&mut self, id: SparseId, image: vk::Image);
    /// The newest bind value the device has executed.
    fn bind_done(&self) -> u64;
    /// Submit queued binds before the replay store waits idle and destroys images.
    fn submit_pending(&mut self) -> Result<(), &'static str> { Ok(()) }
    /// The pages for `part` of the image `id` (`feed::Pages`).
    fn place(&mut self, id: SparseId, part: Part) -> Result<PageRef, &'static str>;
    /// The game's own change set of an image: binds and unbinds with pages `place` gave (`SparseBinds::try_queue`, ordered against the game's work).
    fn queue(&mut self, image: vk::Image, list: BindList) -> Result<u64, &'static str>;
    /// Part `part` of the image `id`, registered as `image`, holds pages now (its bind is queued). A binder that cannot say proves nothing: false.
    fn holds(&self, _id: SparseId, _image: vk::Image, _part: Part) -> bool { false }
}

/// The one binder of the process, behind a lock: the image store and the change feed's lane both hold it.
pub type SharedBinder = Arc<Mutex<dyn StoreBinder>>;

/// Both engines attach the same page pool and feed, selected by the device's sparse offer.
/// The dense fallback follows the feed even when there is no bind queue.
pub(in crate::gpu::native_frame) fn attach<S: BindSink + Send + 'static>(
    offer: Option<&SparseOffer>,
    lane: &Arc<SparseLane>,
    pending: &Arc<PendingMaps>,
    sink: impl FnOnce() -> S,
    install: impl FnOnce(Option<SharedBinder>, Arc<SparseLane>, Arc<PendingMaps>),
) {
    let binder = offer.is_some_and(SparseOffer::usable)
        .then(|| Arc::new(Mutex::new(HostBinder::new(sink()))) as SharedBinder);
    if let Some(binder) = &binder {
        lane.set_binder(Box::new(LaneBinder(binder.clone())));
    }
    install(binder, lane.clone(), pending.clone());
}

pub(in crate::gpu::native_frame) struct ReplayFeed {
    pub lane: Arc<SparseLane>,
    pub pending: Arc<PendingMaps>,
}

pub(in crate::gpu::native_frame) fn attach_replay<S: BindSink + Send + 'static>(
    images: &mut dyn ImageStore, offer: Option<&SparseOffer>, sink: impl FnOnce() -> S,
) -> ReplayFeed {
    let lane = Arc::new(SparseLane::new());
    let pending = Arc::new(PendingMaps::default());
    attach(offer, &lane, &pending, sink,
        |binder, lane, pending| images.attach_sparse(binder, lane, pending));
    ReplayFeed { lane, pending }
}

/// Replay uses the native bind queue and page pool, with its own fenced
/// command recorder. Start the spine only when a sparse image needs pages.
#[derive(Clone, Default)]
pub(in crate::gpu::native_frame) struct ReplayBind(Arc<OnceLock<Result<Arc<Spine>, &'static str>>>);

impl ReplayBind {
    fn spine(&self) -> Result<&Arc<Spine>, &'static str> {
        self.0.get_or_init(submit::global).as_ref().map_err(|&why| why)
    }

    pub(in crate::gpu::native_frame) fn wait_after(&self, waited: u64) -> Result<Option<(vk::Semaphore, u64)>, &'static str> {
        match self.0.get() {
            Some(Ok(spine)) => {
                Spine::submit_binds(spine).map_err(|stop| stop.0)?;
                spine.replay_bind_wait(waited)
            }
            // A setup failure is already returned to the bind request and
            // takes the same named dense path as an allocation failure.
            _ => Ok(None),
        }
    }
}

impl BindSink for ReplayBind {
    fn queue_bind(&self, op: ImageBindOp) -> Result<u64, &'static str> {
        // Only initial and lifetime binds can reach a sparse replay image.
        // Reject any later map bind here before starting or using the spine.
        if op.ordered {
            return Err(crate::gpu::native_frame::images::name::PRT_REPLAY_MAP_ORDER_UNPROVEN);
        }
        Spine::queue_bind(self.spine()?, vec![op]).map_err(|stop| stop.0)
    }

    fn submit_binds(&self) -> Result<(), &'static str> {
        match self.0.get() {
            Some(Ok(spine)) => Spine::submit_binds(spine).map_err(|stop| stop.0),
            _ => Ok(()),
        }
    }

    fn bind_done(&self) -> u64 {
        self.0.get().and_then(|spine| spine.as_ref().ok()).map_or(0, |spine| spine.bind_done())
    }

    fn grow(&self, type_index: u32, chunk: u32, bytes: u64) -> bool {
        self.spine().is_ok_and(|spine| spine.alloc_bind_chunk(type_index, chunk, bytes))
    }
}

/// [`StoreBinder`] over a [`Binder`] and the names the store gave its images.
pub struct HostBinder<S: BindSink> {
    binder: Binder<S>,
    ids: HashMap<SparseId, vk::Image>,
}

impl<S: BindSink> HostBinder<S> {
    pub fn new(sink: S) -> HostBinder<S> {
        HostBinder { binder: Binder::new(sink), ids: HashMap::new() }
    }

    /// The binder, for a test to read what it holds.
    pub fn binder(&self) -> &Binder<S> {
        &self.binder
    }
}

impl<S: BindSink + Send> StoreBinder for HostBinder<S> {
    fn register(&mut self, id: SparseId, image: vk::Image, geom: ImageGeom) {
        self.ids.insert(id, image);
        self.binder.register(image, geom);
    }

    fn set_residency(&mut self, image: vk::Image, parts: &[(Part, Residency)]) -> Result<u64, &'static str> {
        self.binder.set_residency(image, parts)
    }

    fn release(&mut self, id: SparseId, image: vk::Image) -> Result<u64, &'static str> {
        self.ids.remove(&id);
        self.binder.release(image)
    }

    fn forget(&mut self, id: SparseId, image: vk::Image) {
        self.ids.remove(&id);
        self.binder.forget(image);
    }

    fn bind_done(&self) -> u64 {
        self.binder.bind_done()
    }

    fn submit_pending(&mut self) -> Result<(), &'static str> {
        self.binder.submit()
    }

    fn place(&mut self, id: SparseId, part: Part) -> Result<PageRef, &'static str> {
        let image = *self.ids.get(&id).ok_or(crate::gpu::native_frame::images::name::PRT_SPARSE_UNSUPPORTED)?;
        self.binder.take_pages(image, part)
    }

    fn holds(&self, id: SparseId, image: vk::Image, part: Part) -> bool {
        self.ids.get(&id) == Some(&image) && self.binder.holds(image, part)
    }

    fn queue(&mut self, image: vk::Image, list: BindList) -> Result<u64, &'static str> {
        SparseBinds::try_queue(&mut self.binder, image, list)
    }
}

/// The change feed's view of the shared binder (`feed::Pages` and `SparseBinds`).
pub struct LaneBinder(pub SharedBinder);

impl Pages for LaneBinder {
    fn place(&mut self, image: SparseId, part: Part) -> Result<PageRef, &'static str> {
        self.0.lock().place(image, part)
    }
}

impl SparseBinds for LaneBinder {
    fn queue(&mut self, image: vk::Image, list: BindList) -> u64 {
        self.0.lock().queue(image, list).unwrap_or(0)
    }

    fn try_queue(&mut self, image: vk::Image, list: BindList) -> Result<u64, &'static str> {
        self.0.lock().queue(image, list)
    }
}

/// The units of one sparse image for the change feed (`feed::UnitMap`): `units::units_of` over the image's layout and the device's answers, and the
/// guest bytes of a unit (`units::guest_extent`). Made once per image.
pub struct ImageUnits {
    pub layout: NativeLayout,
    pub base: u64,
    pub layers: u32,
    pub levels: u32,
    pub fs: FormatSparse,
}

impl UnitMap for ImageUnits {
    fn units(&self, nonres: &[(u64, u64)]) -> Result<Vec<(Part, Residency)>, &'static str> {
        units::units_of(&self.layout, self.base, self.layers, self.levels, nonres, &self.fs)
    }

    fn extent(&self, part: Part) -> Option<(u64, u64)> {
        extent_of_plane(&self.layout, self.base, self.layers, self.levels, &self.fs, units::block_mode(&self.layout, &self.fs), part)
    }

    fn tail_layers(&self, nonres: &[(u64, u64)]) -> Option<Vec<Residency>> {
        units::shared_tail_layers(&self.layout, self.base, self.layers, self.levels, nonres, &self.fs)
    }
}

pub(super) fn extent_of_plane(layout: &NativeLayout, base: u64, layers: u32, levels: u32, fs: &FormatSparse, block_mode: bool, part: Part) -> Option<(u64, u64)> {
    let (start, end) = units::guest_extent(layout, base, levels, fs, block_mode, part)?;
    // A single opaque tail covers all array layers, including their
    // separated runs of guest bytes, in the same Vulkan bind.
    let last = if matches!(part, Part::Tail(_)) && fs.single_miptail() {
        end.checked_add(layout.slice_size.checked_mul(u64::from(layers.checked_sub(1)?))?)?
    } else { end };
    Some((start, last))
}

/// The stencil plane's guest side of a depth and stencil image: the plane's layout and base (the game keeps it in memory of its own, one byte a texel) and
/// the stencil aspect's own entry, None when the device reports depth and stencil as one shared entry.
#[derive(Clone, Debug)]
pub struct StencilGuest {
    pub layout: NativeLayout,
    pub base: u64,
    pub split: Option<FormatSparse>,
}

/// The units of an image whose requirements have more than one entry, for the change feed: the first entry's [`ImageUnits`], the stencil plane's parts (the
/// feed follows the plane's guest range as well, `Feed::register_planes`), and the metadata aspect, which no map call reaches (resident from the creation,
/// never listed as a change). Made once per image.
pub struct ImagePlanes {
    pub primary: ImageUnits,
    pub stencil: Option<StencilGuest>,
    pub meta: Option<FormatSparse>,
}

impl UnitMap for ImagePlanes {
    fn units(&self, nonres: &[(u64, u64)]) -> Result<Vec<(Part, Residency)>, &'static str> {
        let p = &self.primary;
        let stencil = self.stencil.as_ref().map(|s| units::StencilIn { layout: &s.layout, base: s.base, split: s.split.as_ref() });
        units::units_of_planes(&p.layout, p.base, p.layers, p.levels, nonres, &p.fs, stencil, self.meta.as_ref())
    }

    fn extent(&self, part: Part) -> Option<(u64, u64)> {
        let Some(s) = &self.stencil else { return self.primary.extent(part) };
        let (levels, sfs) = (self.primary.levels, s.split.as_ref());
        match (part, sfs) {
            (Part::Stencil(u), Some(f)) => extent_of_plane(&s.layout, s.base, self.primary.layers, levels, f, units::block_mode(&s.layout, f), Part::Unit(u)),
            (Part::StencilTail(t), Some(f)) => extent_of_plane(&s.layout, s.base, self.primary.layers, levels, f, units::block_mode(&s.layout, f), Part::Tail(t)),
            (Part::Stencil(_) | Part::StencilTail(_) | Part::Meta(_), _) => None,
            _ => self.primary.extent(part),
        }
    }

    fn tail_layers(&self, nonres: &[(u64, u64)]) -> Option<Vec<Residency>> {
        // The layers of a depth and stencil image are not followed per layer: the stencil plane's texels have no per-layer read of their own.
        if self.stencil.is_some() { None } else { self.primary.tail_layers(nonres) }
    }

    fn tail_layers_split(&self, nonres: &[(u64, u64)]) -> bool {
        let differs = |layers: Option<Vec<Residency>>| layers.as_deref().is_some_and(units::shared_tail_differs);
        let p = &self.primary;
        differs(self.primary.tail_layers(nonres))
            || self.stencil.as_ref().is_some_and(|s| differs(units::shared_tail_layers(&s.layout, s.base, p.layers, p.levels, nonres, s.split.as_ref().unwrap_or(&p.fs))))
    }

    fn second_extent(&self, part: Part) -> Option<(u64, u64)> {
        // Under one shared entry a unit holds the same level (or tail) of the stencil plane: its bytes there are the unit's second range.
        let s = self.stencil.as_ref().filter(|s| s.split.is_none())?;
        let (levels, fs) = (self.primary.levels, &self.primary.fs);
        match part {
            Part::Unit(u) => units::guest_extent(&s.layout, s.base, levels, fs, false, Part::Unit(Unit { block: None, ..u })),
            Part::Tail(t) => extent_of_plane(&s.layout, s.base, self.primary.layers, levels, fs, false, Part::Tail(t)),
            _ => None,
        }
    }
}

/// What a game submission's look at the change log left for the image store: the events the dense images (route C) are zeroed or read again by, and
/// the changes of the sparse images (the units that became resident need their texels). One buffer, filled by the live engine's submission start, taken
/// by the store at its next texture fetch (which has the recorder these copies are recorded into).
#[derive(Default)]
pub struct PendingMaps {
    flag: AtomicBool,
    work: Mutex<MapWork>,
    /// The fallback names the store noted (an image made dense, once per image), for the census (`TOTALS`) at the next submission.
    notes_flag: AtomicBool,
    notes: Mutex<Vec<&'static str>>,
}

/// The work of [`PendingMaps`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MapWork {
    pub events: Vec<MapEvent>,
    pub changes: Vec<ImageChange>,
}

impl MapWork {
    pub fn is_empty(&self) -> bool {
        self.events.is_empty() && self.changes.is_empty()
    }
}

impl PendingMaps {
    /// Adds the work of one poll (nothing for an empty one).
    pub fn push(&self, events: Vec<MapEvent>, changes: Vec<ImageChange>) {
        if events.is_empty() && changes.is_empty() {
            return;
        }
        let mut w = self.work.lock();
        w.events.extend(events);
        w.changes.extend(changes);
        self.flag.store(true, Ordering::Release);
    }

    /// The store made an image dense under `why` (route C, named once per image): the census counts it at the next submission.
    pub fn note(&self, why: &'static str) {
        self.notes.lock().push(why);
        self.notes_flag.store(true, Ordering::Release);
    }

    /// Whether names wait for the census: one relaxed atomic load.
    pub fn notes_waiting(&self) -> bool {
        self.notes_flag.load(Ordering::Relaxed)
    }

    /// The names noted, and nothing left.
    pub fn take_notes(&self) -> Vec<&'static str> {
        let mut n = self.notes.lock();
        self.notes_flag.store(false, Ordering::Release);
        std::mem::take(&mut *n)
    }

    /// Whether work waits: one relaxed atomic load, no lock.
    pub fn waiting(&self) -> bool {
        self.flag.load(Ordering::Relaxed)
    }

    /// Whether the waiting work changes sparse image `id` (one lock).
    pub fn touches(&self, id: SparseId) -> bool {
        self.work.lock().changes.iter().any(|ch| ch.id == id)
    }

    /// Whether the record of sparse image `id` waits for map work: work is waiting and some of it is the image's own. Work that changes other
    /// images leaves this image's record as the store has it (a poll hands over a change only for an image whose units moved). With nothing
    /// waiting: one relaxed atomic load, no lock.
    pub fn waiting_for(&self, id: SparseId) -> bool {
        self.waiting() && self.touches(id)
    }

    /// Whether map work waits over guest bytes `[lo, hi)`: some event the poll left (the events a dense image, route C, is zeroed or read again by) meets
    /// the range. Work elsewhere in the game's memory leaves a record over these bytes as the store has it, so it is no reason to retake a reach over them
    /// (unit N22-KC2, K7: `NativeImages::dense_reach` asks over the image's own span). A range of no byte meets nothing. With nothing waiting: one relaxed
    /// atomic load, no lock; else one lock and one pass over the events waiting (one poll's worth, taken at the next texture fetch).
    pub fn waiting_over(&self, lo: u64, hi: u64) -> bool {
        self.waiting() && lo < hi && self.work.lock().events.iter().any(|e| e.start < hi && lo < e.end)
    }

    /// The work, and nothing left.
    pub fn take(&self) -> MapWork {
        let mut w = self.work.lock();
        self.flag.store(false, Ordering::Release);
        std::mem::take(&mut *w)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::gpu::native_frame::images::{NativeImages, name};
    use super::super::{make, offer::{self, SparseFamily, SparseReport}};

    fn report(usable: bool) -> SparseOffer {
        offer::offer_of(&SparseReport {
            binding: true,
            image2d: usable,
            strict: true,
            families: vec![SparseFamily { flags: vk::QueueFlags::SPARSE_BINDING, count: 1 }],
            ..Default::default()
        })
    }

    pub(in crate::gpu::native_frame::images::sparse) fn replay_images(usable: bool) -> (NativeImages, ReplayFeed) {
        let mut images = NativeImages::new();
        let sparse = attach_replay(&mut images, Some(&report(usable)), ReplayBind::default);
        (images, sparse)
    }

    #[test]
    fn fixrsparse_replay_attaches_the_reported_route_and_preserves_plain_images() {
        let Ok(_device) = crate::mem::test_state::device("fixrsparse_replay_attaches_the_reported_route_and_preserves_plain_images") else { return };
        let ask = make::Ask {
            format: vk::Format::R8G8B8A8_UNORM, usage: vk::ImageUsageFlags::SAMPLED,
            flags: make::sparse_flags(vk::ImageCreateFlags::empty()), volume: false,
            samples: vk::SampleCountFlags::TYPE_1, width: 256, height: 128, depth: 1, layers: 1, levels: 1,
        };
        for surface in [false, true] {
            let (images, sparse) = replay_images(surface);
            assert_eq!(images.sparse.attached(), surface);
            assert!(Arc::ptr_eq(images.sparse.pending.as_ref().unwrap(), &sparse.pending));
            assert_eq!(sparse.lane.with(|_, binder| binder.is_some()), surface);
            let mut probe = make::fakes::FakeProbe::yes();
            let decide = |has_spans, attached, probe: &mut make::fakes::FakeProbe| {
                make::verdict(has_spans, attached, false, &report(surface), &ask, probe)
            };
            let want = if surface { make::Verdict::Sparse } else { make::Verdict::Dense(name::PRT_SPARSE_UNSUPPORTED) };
            assert_eq!(decide(true, images.sparse.attached(), &mut probe), want);
            let before = decide(false, false, &mut probe);
            assert_eq!(decide(false, images.sparse.attached(), &mut probe), before);
            assert_eq!(before, make::Verdict::Plain);
            assert!(!sparse.pending.waiting());
        }
    }

    #[test]
    fn fixrsparse2_replay_bind_never_queues_an_unordered_map_change() {
        let bind = ReplayBind::default();
        assert_eq!(bind.queue_bind(ImageBindOp { ordered: true, ..Default::default() }),
            Err(name::PRT_REPLAY_MAP_ORDER_UNPROVEN));
        assert!(bind.0.get().is_none());
        assert_eq!(bind.wait_after(0), Ok(None));
    }

    #[test]
    fn waiting_for_is_the_images_own_work_only() {
        let p = PendingMaps::default();
        let (mine, other) = (SparseId(1), SparseId(2));
        assert!(!p.waiting_for(mine), "nothing waits");
        let change = |id| ImageChange {
            id, image: vk::Image::null(), mapped: Vec::new(), unmapped: Vec::new(), tails: Vec::new(), bind_value: 0,
            depth: Vec::new(), generation: 1, depth_tracked: false, refusal: None,
        };
        p.push(vec![MapEvent { map_gen: 2, start: 0x1000, end: 0x2000 }], vec![change(other)]);
        assert!(p.waiting() && !p.waiting_for(mine), "another image's work, and the events alone, are not mine");
        assert!(p.waiting_for(other));
        p.push(Vec::new(), vec![change(mine)]);
        assert!(p.waiting_for(mine));
        p.take();
        assert!(!p.waiting_for(mine) && !p.waiting_for(other), "taken");
    }

    /// N22-KC2: work waiting elsewhere in the game's memory is no reason to retake a reach over a dense image. Only an event that meets the range asked is.
    /// Must change nothing: `waiting` and `waiting_for` answer as before, and an empty list, an empty range and a taken list answer no.
    #[test]
    fn n22kc2_waiting_over_is_the_events_that_meet_the_range_only() {
        let p = PendingMaps::default();
        assert!(!p.waiting_over(0, u64::MAX), "nothing waits");
        let event = |start, end| MapEvent { map_gen: 2, start, end };
        let change = |id| ImageChange {
            id, image: vk::Image::null(), mapped: Vec::new(), unmapped: Vec::new(), tails: Vec::new(), bind_value: 0,
            depth: Vec::new(), generation: 1, depth_tracked: false, refusal: None,
        };
        p.push(vec![event(0x4000, 0x5000)], vec![change(SparseId(1))]);
        assert!(p.waiting(), "work waits");
        // Inside, across each edge, covering, and one byte at each edge.
        assert!(p.waiting_over(0x4400, 0x4800), "inside");
        assert!(p.waiting_over(0x3000, 0x4001), "across the start");
        assert!(p.waiting_over(0x4fff, 0x6000), "across the end");
        assert!(p.waiting_over(0x0, 0x10_0000), "covering");
        // Touching an edge, apart, and an empty or reversed range meet nothing.
        assert!(!p.waiting_over(0x3000, 0x4000), "ends where the event starts");
        assert!(!p.waiting_over(0x5000, 0x6000), "starts where the event ends");
        assert!(!p.waiting_over(0x8000, 0x9000), "apart");
        assert!(!p.waiting_over(0x4400, 0x4400), "an empty range");
        assert!(!p.waiting_over(0x4800, 0x4400), "a reversed range");
        // Changes of sparse images carry no range: they never make a dense reach wait, and `waiting_for` still answers by image id.
        let q = PendingMaps::default();
        q.push(Vec::new(), vec![change(SparseId(7))]);
        assert!(q.waiting() && q.waiting_for(SparseId(7)) && !q.waiting_over(0, u64::MAX));
        // Several events: any one that meets.
        p.push(vec![event(0x9000, 0xa000)], Vec::new());
        assert!(p.waiting_over(0x9800, 0x9900) && p.waiting_over(0x4400, 0x4800) && !p.waiting_over(0x6000, 0x8000));
        p.take();
        assert!(!p.waiting_over(0x4400, 0x4800) && !p.waiting_over(0, u64::MAX), "taken");
    }

    #[test]
    fn pending_maps_hold_the_work_of_a_poll_until_the_store_takes_it() {
        let p = PendingMaps::default();
        assert!(!p.waiting());
        p.push(Vec::new(), Vec::new());
        assert!(!p.waiting(), "an empty poll leaves nothing");
        let ev = MapEvent { map_gen: 2, start: 0x1000, end: 0x2000 };
        p.push(vec![ev], Vec::new());
        p.push(vec![ev], Vec::new());
        assert!(p.waiting());
        let w = p.take();
        assert_eq!(w.events, vec![ev, ev], "two polls, in order");
        assert!(!p.waiting() && p.take().is_empty());
        // The names the store noted reach the census once each.
        assert!(!p.notes_waiting());
        p.note("prt_device_not_strict");
        p.note("prt_device_not_strict");
        assert!(p.notes_waiting());
        assert_eq!(p.take_notes(), vec!["prt_device_not_strict"; 2]);
        assert!(!p.notes_waiting() && p.take_notes().is_empty());
    }
}
