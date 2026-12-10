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

use super::feed::{ImageChange, Pages, UnitMap};
use super::bind::{BindSink, Binder, ImageGeom};
use super::units;
use super::{BindList, FormatSparse, MapEvent, PageRef, Part, Residency, SparseBinds, SparseId};
use crate::gpu::native_frame::detile::NativeLayout;
use ash::vk;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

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
    /// The pages for `part` of the image `id` (`feed::Pages`).
    fn place(&mut self, id: SparseId, part: Part) -> Result<PageRef, &'static str>;
    /// The game's own change set of an image: binds and unbinds with pages `place` gave (`SparseBinds::try_queue`, ordered against the game's work).
    fn queue(&mut self, image: vk::Image, list: BindList) -> Result<u64, &'static str>;
}

/// The one binder of the process, behind a lock: the image store and the change feed's lane both hold it.
pub type SharedBinder = Arc<Mutex<dyn StoreBinder>>;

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

    fn place(&mut self, id: SparseId, part: Part) -> Result<PageRef, &'static str> {
        let image = *self.ids.get(&id).ok_or(crate::gpu::native_frame::images::name::PRT_SPARSE_UNSUPPORTED)?;
        self.binder.take_pages(image, part)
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
        units::guest_extent(&self.layout, self.base, self.levels, &self.fs, units::block_mode(&self.layout, &self.fs), part)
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

    /// The work, and nothing left.
    pub fn take(&self) -> MapWork {
        let mut w = self.work.lock();
        self.flag.store(false, Ordering::Release);
        std::mem::take(&mut *w)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
