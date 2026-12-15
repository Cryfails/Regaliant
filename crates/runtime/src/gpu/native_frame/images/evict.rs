//! The image store's memory budget and its frees (row L1-ex1-0098): which images the store lets go of when the device runs short of
//! memory, and the thread that does the frees, so no queue waits on a driver free. A live store (`ImageStore::set_live_retire`) only;
//! a replay store frees nothing before it goes.
//!
//! What a native PC engine does, by the Vulkan specification:
//! - Memory is read from the device, never guessed: with `VK_EXT_memory_budget`, `VkPhysicalDeviceMemoryBudgetPropertiesEXT` gives per
//!   heap `heapUsage` ("an estimate of how much memory the process is currently using in that heap") and `heapBudget` ("a rough
//!   estimate of how much memory the process can allocate from that heap before allocations may fail or cause performance
//!   degradation"), read once per flip. `maxMemoryAllocationCount` (`VkPhysicalDeviceLimits`) bounds the allocations alive at once.
//!   The images' share of it is `memplace::image_allocation_cap`.
//! - Residency is budget driven: when a heap this store's images live in is over its high mark, the least recently used images are
//!   released until it is under the low mark. Only an image whose contents are exactly the guest bytes may go: the next use of its
//!   base makes it again from the guest bytes, as the first use did. A written image (a target, a copy's or a draw's output) holds
//!   contents the guest bytes do not, so it is never released.
//! - Destruction waits for the GPU: VUID-vkDestroyImage-image-01000 ("All submitted commands that refer to image, either directly or
//!   via a VkImageView, must have completed execution"), VUID-vkDestroyImageView-imageView-01026 (the same for a view) and
//!   VUID-vkFreeMemory-memory-00677 ("All submitted commands that refer to memory (via images or buffers) must have completed
//!   execution"). The gate that proves it (`RetireGate::passed`, the epoch rule of `imagelife`) is the one the store already had; what
//!   changed is where the frees run: on the store's reaper thread, after the gate, not on the flip.
//! - Host access to a `VkImage` handle being destroyed must be externally synchronized (vkDestroyImage), and Vulkan may give a
//!   destroyed image's handle value to a later image: the placer's book of the image is therefore detached before the destroy and
//!   the range given back after it (`Placer::detach`, `Placer::give_back`).
//!
//! The old core's reaper pass (`reap_spans`, row 0098) and where each of its jobs stands here:
//! - dead images (`reap_dead_images`): covered by `reap_retired` (the epoch gate, `images.rs`) and now off the flip thread (`Reaper`).
//! - cold images (`images::maybe_evict`): new here (`reap_with`, `evictable`, `pick_cold`). Its demotion to system memory and its
//!   promotion back are not built: the placer has no system placement (`memplace`), a full device is the named stop
//!   `image_create_failed`. Its operating system per-process counters are not needed: the budget report is what this process may allocate.
//! - its idle slab release (`slab::idle_bytes`): `Placer::free_idle_keep` on the reaper.
//! - dead spans, the import age census, cold import eviction, deferred decommits (`mem::retry_deferred`): the windows' and the guest
//!   memory's (`live/winlife.rs`, rperf-fuex2livewinjo); the image store imports nothing and defers no decommit.
//! - `resident::maybe_unback`: not needed. It unbacks the old core's sparse device mirror of guest memory; the native engine reads
//!   guest memory through host pointer imports and mirrors nothing.
//! - dead pipelines and pipeline eviction: not the image store; native_frame destroys no pipeline outside tests.
//! - `free_left_targets`: covered by `retire_gone` and the reshape's bury: a target whose memory the game still holds keeps contents
//!   the game may read.
//!
//! Named counts (never refusals): `image_budget_unreported` (no `VK_EXT_memory_budget`, or no heap the images live in reports a budget:
//! the count rule alone runs), `image_evict_nothing_cold` (pressure and nothing could go), device loss is not mirrored here: after a
//! loss the queues' completion values stop, `RetireGate::passed` stays false and nothing is handed off (the window lane's lost flag is
//! its own).
//!
//! Cost per flip (live only): one `vkGetPhysicalDeviceMemoryProperties2` with the budget chain (skipped without the extension), one
//! placer lock (types held, free room, allocation count, what the retired and queued images take) and the retired list's pass as before;
//! one channel send when frees are due. Under pressure only: one pass over the surfaces, a sort of the cold candidates, at most
//! `EVICT_BYTES_PER_FLIP` picked, and `retire` per pick. Per texture handed out: one 16 byte hash insert under the lock the call holds.
//! Off the flip thread: every `vkDestroyImageView`, `vkDestroyImage`, range return and `vkFreeMemory`.

use super::memplace::{Device, Held, PlacedInfo, SharedPlacer};
use super::*;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc;

#[derive(Default)]
pub(super) struct Retirement {
    /// Surfaces a later frame replaced: kept until the store goes (the recorder still knows their handles' layouts).
    pub(super) graveyard: Vec<Entry>,
    /// A live engine's retired surfaces (`bury`), each with when it was retired (a `Flight` tick, else the reap count) and whether a wait
    /// for an in-flight call was counted for it; freed by `reap_retired`.
    pub(super) doomed: Vec<(Entry, u64, bool)>,
    /// A live engine's in-flight calls (`ImageStore::set_live_flight`): a retired image waits for every call that began before it.
    pub(super) flight: Option<Arc<crate::gpu::native_frame::lockstat::Flight>>,
    /// A live engine's images across queues (`ImageStore::set_live_life`): an image a reshape replaces is buried there (every later use of it
    /// is refused by name, `surface_used_after_reshape`) and freed by the epoch rule.
    pub(super) life: Option<Arc<crate::gpu::native_frame::imagelife::ImageLife>>,
    /// Retired surfaces are freed (a live engine) instead of kept until the store goes.
    pub(super) live_retire: bool,
    /// How many times `reap_retired` has run (a live engine's flips).
    pub(super) reaps: u64,
    /// The memory budget rule's and the reaper's state (`images/evict.rs`).
    pub(super) evict: State,
}

/// A heap is under pressure when its use (net of the room free inside the images' blocks and of what is already on its way back)
/// is above this percent of its budget. Engine policy; the old core's `vram_high` is a hint, never read.
pub(super) const IMG_HIGH_PCT: u64 = 85;
/// Images are released until the net use is at or under this percent of the budget.
pub(super) const IMG_LOW_PCT: u64 = 75;
/// The most image bytes picked for release in one flip (one image larger goes alone): releasing 13.9 GB in one pass froze the old
/// core for 9.4 s, so a large debt is paid over flips.
pub(super) const EVICT_BYTES_PER_FLIP: u64 = 512 << 20;
/// The most image bytes handed to the reaper in one flip (one image larger goes alone; the rest next flip).
pub(super) const REAP_BYTES_PER_FLIP: u64 = 256 << 20;
/// Idle blocks kept per memory type while nothing presses, so images that come and go do not allocate and free a block each time.
const IDLE_KEPT_PER_TYPE: usize = 1;
/// Memory types and heaps the arrays below hold (`VK_MAX_MEMORY_TYPES` is 32, `VK_MAX_MEMORY_HEAPS` 16).
const SLOTS: usize = 32;

static EVICTED: AtomicU64 = AtomicU64::new(0);
static EVICT_NOTHING_COLD: AtomicU64 = AtomicU64::new(0);
static BUDGET_UNREPORTED: AtomicU64 = AtomicU64::new(0);
static REAPER_FREED: AtomicU64 = AtomicU64::new(0);
/// Images a store handed to the reaper that made no device object of its own (made-up handles in a pure store): their placer books were updated
/// and nothing was destroyed, because no device made them. Counted, never silent.
pub(super) static NO_DEVICE_FREED: AtomicU64 = AtomicU64::new(0);

/// (images released for the budget, flips with pressure and nothing cold, flips the budget was unreported, images the reaper freed)
/// since the process began.
pub fn evict_counts() -> (u64, u64, u64, u64) {
    (EVICTED.load(Ordering::Relaxed), EVICT_NOTHING_COLD.load(Ordering::Relaxed), BUDGET_UNREPORTED.load(Ordering::Relaxed), REAPER_FREED.load(Ordering::Relaxed))
}

/// When a texture was last handed out: the flip (`reaps`) and the `Flight` tick (0 without one).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Used {
    pub flip: u64,
    pub tick: u64,
}

/// What the device offers the rule, read once per flip.
pub(super) trait Report {
    /// Per heap (`heapUsage`, `heapBudget`); None without `VK_EXT_memory_budget`.
    fn heaps(&self) -> Option<Vec<(u64, u64)>>;
    /// The heap memory type `ty` is in.
    fn heap_of(&self, ty: u32) -> u32;
    /// `maxMemoryAllocationCount`; None when the device does not say.
    fn max_allocations(&self) -> Option<u32>;
}

/// The device's own report.
pub(super) struct CtxReport(pub &'static crate::gpu::vk::Ctx);

impl Report for CtxReport {
    fn heaps(&self) -> Option<Vec<(u64, u64)>> {
        let c = self.0;
        if !c.memory_budget {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe { c.instance.get_physical_device_memory_properties2(c.pdev, &mut p2) };
        let n = (p2.memory_properties.memory_heap_count as usize).min(SLOTS);
        Some((0..n).map(|i| (budget.heap_usage[i], budget.heap_budget[i])).collect())
    }

    fn heap_of(&self, ty: u32) -> u32 {
        let p = &self.0.mem_props;
        if ty < p.memory_type_count { p.memory_types[ty as usize].heap_index } else { u32::MAX }
    }

    fn max_allocations(&self) -> Option<u32> {
        Some(self.0.limits.max_memory_allocation_count).filter(|n| *n > 0)
    }
}

/// No device (a store without a context): no budget and no count rule.
struct NoReport;

impl Report for NoReport {
    fn heaps(&self) -> Option<Vec<(u64, u64)>> {
        None
    }
    fn heap_of(&self, _ty: u32) -> u32 {
        0
    }
    fn max_allocations(&self) -> Option<u32> {
        None
    }
}

/// `pct` percent of `n`, exact.
fn pct(n: u64, pct: u64) -> u64 {
    (u128::from(n) * u128::from(pct) / 100) as u64
}

/// How far over the marks the images' memory is.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Pressure {
    /// (heap, bytes to drop to reach the low mark) of each heap over its high mark.
    pub bytes: Vec<(u32, u64)>,
    /// Allocations to drop to reach the count rule's target.
    pub count: u32,
    /// Images live in heaps and none of them reports a budget (no `VK_EXT_memory_budget`, or a zero budget): the byte rule did not run.
    pub unreported: bool,
}

impl Pressure {
    pub(super) fn any(&self) -> bool {
        !self.bytes.is_empty() || self.count > 0
    }

    /// The marks, from what the device reports (`heaps`: usage and budget per heap), `held` (bit per heap the images live in),
    /// the bytes free inside the images' blocks per heap (`room`, count as available) and the bytes already on their way back
    /// (`coming`: retired, queued for the reaper), the allocations alive net of those on their way back (`allocations`) and the images'
    /// share of the allocation count (`cap`, None: the device does not say).
    pub(super) fn of(heaps: Option<&[(u64, u64)]>, held: u32, room: &[u64; SLOTS], coming: &[u64; SLOTS], allocations: u32, cap: Option<u32>) -> Pressure {
        let mut p = Pressure::default();
        if let Some(cap) = cap {
            let cap = u64::from(cap);
            let alive = u64::from(allocations);
            if alive >= cap - cap / 8 {
                p.count = alive.saturating_sub(cap * 3 / 4) as u32;
            }
        }
        let mut reported = false;
        for (i, &(usage, budget)) in heaps.unwrap_or(&[]).iter().enumerate().take(SLOTS) {
            if held & (1 << i) == 0 || budget == 0 {
                continue;
            }
            reported = true;
            let net = usage.saturating_sub(room[i].saturating_add(coming[i]));
            if net > pct(budget, IMG_HIGH_PCT) {
                p.bytes.push((i as u32, net - pct(budget, IMG_LOW_PCT)));
            }
        }
        p.unreported = held != 0 && !reported;
        p
    }
}

/// An image that may go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Cand {
    pub base: u64,
    /// The flip it was last handed out in.
    pub flip: u64,
    /// What it takes of the placer.
    pub bytes: u64,
    pub heap: u32,
    /// It has an allocation of its own (letting it go frees one of the count at once).
    pub dedicated: bool,
}

/// The images to release: least recently used first (flip, then base), each that serves a pressed heap's bytes or, with an allocation of
/// its own, the count; until both are met or `EVICT_BYTES_PER_FLIP` is picked (an image larger than what is left of it goes alone,
/// first, or waits for a flip where it is first).
pub(super) fn pick_cold(mut cands: Vec<Cand>, p: &Pressure) -> Vec<u64> {
    cands.sort_unstable_by_key(|c| (c.flip, c.base));
    let mut need: Vec<(u32, u64)> = p.bytes.clone();
    let mut count = p.count;
    let (mut picked, mut bytes) = (Vec::new(), 0u64);
    for c in cands {
        if need.iter().all(|n| n.1 == 0) && count == 0 {
            break;
        }
        let heap_need = need.iter_mut().find(|n| n.0 == c.heap && n.1 > 0);
        let serves_bytes = heap_need.is_some();
        let serves_count = c.dedicated && count > 0;
        if !serves_bytes && !serves_count {
            continue;
        }
        if !picked.is_empty() && bytes.saturating_add(c.bytes) > EVICT_BYTES_PER_FLIP {
            continue;
        }
        if let Some(n) = heap_need {
            n.1 = n.1.saturating_sub(c.bytes);
        }
        if c.dedicated {
            count = count.saturating_sub(1);
        }
        bytes = bytes.saturating_add(c.bytes);
        picked.push(c.base);
    }
    picked
}

/// What the store knows of an image that decides whether it may go.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Facts {
    /// Fetched for writing by a command (the ledger's attempted set).
    pub attempted: bool,
    /// A write of it was recorded.
    pub recorded: bool,
    /// A writer of it was refused.
    pub refused: bool,
    /// It is the depth image of a stencil plane, or takes one (`stencil_of`).
    pub stencil_linked: bool,
    /// Another surface shares guest bytes with it (`overlap`).
    pub overlapped: bool,
    /// Another shape of the same base is parked.
    pub parked: bool,
    /// When it was last handed out; None: never seen.
    pub stamp: Option<Used>,
}

/// Whether the image's contents are exactly the guest bytes, so that its next use makes it again as its first use did: Ok, or the
/// count name of what keeps it (every field the store keeps about how an image's contents came to be).
pub(super) fn evictable(e: &Entry, f: &Facts) -> Result<(), &'static str> {
    if e.made != Made::Texture {
        return Err("evict_not_texture");
    }
    if e.range.is_none() {
        return Err("evict_no_guest_range");
    }
    if e.native_made {
        return Err("evict_native_made");
    }
    if e.prior_shape_wrote {
        return Err("evict_prior_shape_wrote");
    }
    if f.attempted {
        return Err("evict_fetched_for_writing");
    }
    if f.recorded {
        return Err("evict_write_recorded");
    }
    if f.refused {
        return Err("evict_writer_refused");
    }
    if e.bound_writer.is_some() {
        return Err("evict_bound_writer");
    }
    if e.compressed() {
        return Err("evict_metadata");
    }
    if e.saved_gpu {
        return Err("evict_saved_gpu");
    }
    if e.created_holes {
        return Err("evict_created_holes");
    }
    if !e.alias_holes.is_empty() {
        return Err("evict_alias_holes");
    }
    if !e.pending.is_empty() {
        return Err("evict_pending_holes");
    }
    if !e.deferred.is_empty() {
        return Err("evict_deferred_holes");
    }
    if e.incomplete {
        return Err("evict_incomplete");
    }
    if e.stale {
        return Err("evict_stale");
    }
    if e.stencil.is_some() || f.stencil_linked {
        return Err("evict_stencil_plane");
    }
    if f.parked {
        return Err("evict_parked");
    }
    if f.overlapped {
        return Err("evict_overlapped");
    }
    if f.stamp.is_none() {
        return Err("evict_no_stamp");
    }
    Ok(())
}

/// Whether an image last handed out at `used` is cold: not handed out in this flip or the last one (`reaps` is the flip now), and no
/// consumer call that began before the hand-out is still running (`Flight::clear`).
pub(super) fn cold(used: Used, reaps: u64, flight: Option<&super::super::lockstat::Flight>) -> bool {
    used.flip.saturating_add(1) < reaps && flight.is_none_or(|f| f.clear(used.tick))
}

/// What the reaper does with the placer's idle blocks after a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Idle {
    /// Nothing presses: one idle block per memory type stays.
    KeepOne,
    /// Something presses: every idle block goes back to the device.
    FreeAll,
}

/// A retired image the reaper destroys: its handles and what it takes of the placer.
#[derive(Debug)]
pub(super) struct Dead {
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub views: Vec<vk::ImageView>,
    pub ty: u32,
    pub bytes: u64,
    pub dedicated: bool,
}

impl Dead {
    fn of(e: Entry, info: Option<PlacedInfo>) -> Dead {
        let (ty, bytes, dedicated) = info.map_or((0, 0, false), |i| (i.ty, i.size, i.dedicated));
        Dead { image: e.image, memory: e.memory, views: e.views.values().copied().collect(), ty, bytes, dedicated }
    }
}

/// What the reaper has been handed and not yet freed: by memory type, and the allocations among it.
#[derive(Default)]
struct Pending {
    bytes: [AtomicU64; SLOTS],
    dedicated: AtomicU32,
}

impl Pending {
    fn add(&self, dead: &[Dead]) {
        for d in dead {
            self.bytes[(d.ty as usize).min(SLOTS - 1)].fetch_add(d.bytes, Ordering::Relaxed);
            self.dedicated.fetch_add(u32::from(d.dedicated), Ordering::Relaxed);
        }
    }

    fn sub(&self, gone: &[(u32, u64, bool)]) {
        for &(ty, bytes, dedicated) in gone {
            self.bytes[(ty as usize).min(SLOTS - 1)].fetch_sub(bytes, Ordering::Relaxed);
            self.dedicated.fetch_sub(u32::from(dedicated), Ordering::Relaxed);
        }
    }
}

struct Job {
    dead: Vec<Dead>,
    idle: Idle,
}

type FreeFn = Box<dyn FnMut(Vec<Dead>, Idle) + Send>;

/// The thread that frees (`img-reaper`), or, where the thread could not be made, the free itself run in place.
enum Reaper {
    Thread { tx: mpsc::Sender<Job>, join: std::thread::JoinHandle<()> },
    Inline(FreeFn),
}

/// What the store keeps for its budget rule and its reaper (one field of `NativeImages`).
#[derive(Default)]
pub(super) struct State {
    /// When each texture (guest base) was last handed out. Live stores only.
    uses: HashMap<u64, Used>,
    /// Retired images the gate passed, waiting for their share of a flip's `REAP_BYTES_PER_FLIP`.
    ready: Vec<Dead>,
    reaper: Option<Reaper>,
    pending: Arc<Pending>,
    /// Test seam: the free the reaper runs, in place of the device's (made at the first hand-off).
    pub(super) free_override: Option<FreeFn>,
    /// Why images were kept, by count name, since the store began.
    pub(super) kept: BTreeMap<&'static str, u64>,
}

impl State {
    #[cfg(test)]
    pub(super) fn assert_cold(&self) {
        let Self { uses, ready, reaper, pending, free_override, kept } = self;
        assert_eq!((uses.capacity(), ready.capacity(), Arc::strong_count(pending)), (0, 0, 1));
        assert!(reaper.is_none() && free_override.is_none() && kept.is_empty());
        assert_eq!(pending.dedicated.load(Ordering::Relaxed), 0);
        assert!(pending.bytes.iter().all(|count| count.load(Ordering::Relaxed) == 0));
    }

    /// Whether the store must wait for the device and stop the reaper before it goes.
    pub(super) fn busy(&self) -> bool {
        self.reaper.is_some() || !self.ready.is_empty()
    }
}

/// What one flip did (for the tests; the flip ignores it).
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Pass {
    pub pressure: Pressure,
    /// Bases released for the budget.
    pub picked: Vec<u64>,
    /// Images handed to the reaper.
    pub sent: usize,
    /// The rule for idle blocks of the job sent, None: no job.
    pub idle: Option<Idle>,
    pub nothing_cold: bool,
}

/// The reaper's work on a batch, against the device `dev`: for each image the placer's book is detached, `destroy` destroys the
/// views and the image, and the range goes back (or the allocation is freed, or, for memory the placer did not place, the memory);
/// then the idle blocks go by `idle`. The one body the reaper thread and the tests run.
pub(super) fn free_batch(placer: &SharedPlacer, dev: &mut dyn Device, dead: &[Dead], idle: Idle, destroy: &mut dyn FnMut(&Dead)) {
    for d in dead {
        let held: Option<Held> = placer.detach(d.image);
        // Its image homes go before its views and the image do (`stagingretire::LIVE_IMAGES`): no reader is handed a handle being destroyed.
        super::stagingretire::LIVE_IMAGES.forget(d.image);
        destroy(d);
        match held {
            Some(h) => placer.give_back(dev, h),
            // (A sparse image has no memory of its own: its pages are the pool's and went back at the retire.)
            None if d.memory == vk::DeviceMemory::null() => {}
            None => dev.free(d.memory),
        }
    }
    placer.free_idle_keep(dev, match idle {
        Idle::KeepOne => IDLE_KEPT_PER_TYPE,
        Idle::FreeAll => 0,
    });
}

/// The device's destroy of an image's views and the image (the recorder's notes of them go first).
fn destroy_handles(c: &crate::gpu::vk::Ctx, d: &Dead) {
    unsafe {
        for v in &d.views {
            bindless::destroy_view(&c.device, *v);
        }
        bindless::destroy_owned_image(&c.device, d.image);
    }
}

/// A store that made no device object (`NativeImages::owned_device` is None): the handles it holds are made up, so no Vulkan call is made for
/// them; the placer's books are updated as a free would update them.
struct NoDevice;

impl Device for NoDevice {
    fn max_allocations(&self) -> u32 {
        u32::MAX
    }
    fn heap_size(&self, _ty: u32) -> u64 {
        u64::MAX
    }
    fn allocate(&mut self, _ty: u32, _size: u64, _dedicated: Option<vk::Image>) -> Result<vk::DeviceMemory, String> {
        Err("no device".into())
    }
    fn free(&mut self, _memory: vk::DeviceMemory) {}
}

/// Frees `dead` for a store: on its own device when it made device objects (`device` Some: the one the store captured), else the books only.
fn free_for(placer: &SharedPlacer, device: Option<&'static crate::gpu::vk::Ctx>, dead: &[Dead], idle: Idle) {
    match device {
        Some(c) => free_batch(placer, &mut super::memplace::CtxDevice(c), dead, idle, &mut |d| destroy_handles(c, d)),
        None => {
            NO_DEVICE_FREED.fetch_add(dead.len() as u64, Ordering::Relaxed);
            free_batch(placer, &mut NoDevice, dead, idle, &mut |_| {});
        }
    }
}

/// The reaper's free: on the device its store made objects on, if it did.
fn device_free(placer: SharedPlacer, device: Option<&'static crate::gpu::vk::Ctx>) -> FreeFn {
    Box::new(move |dead, idle| free_for(&placer, device, &dead, idle))
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// A texture was handed out (`texture_used`): it is the most recently used. A live store only.
    pub(super) fn stamp_use(&mut self, base: u64) {
        if self.retirement.live_retire {
            let tick = self.retirement.flight.as_ref().map_or(0, |f| f.now());
            self.retirement.evict.uses.insert(base, Used { flip: self.retirement.reaps, tick });
        }
    }

    /// Once per flip, a live upload queue only (`set_live_staging`): every upload of this store's line whose image is no longer its surface
    /// at the upload's key (parked, moved, reused by another surface, retired), or that a command was fetched to write, wrote, had a writer
    /// refused or has a writer bound, is withdrawn with its homes. The same write facts `evictable` keeps an image for: a home is an image whose
    /// contents are its guest bytes alone. A write is counted `image_home_written`. Cost: one lock and one pass over the line's uploads.
    pub(super) fn prune_image_homes(&mut self) {
        use super::stagingretire::{HomeHold, LIVE_IMAGES, book_id, home_refusal};
        let Some(book) = &self.transfers.live_staging else { return };
        let (surfaces, ledger) = (&self.active.surfaces, &self.contents.ledger);
        let (_, written) = LIVE_IMAGES.retain_held(book_id(book), |key, image| match surfaces.get(&key) {
            Some(e) if e.image == image => {
                let wrote = any_level(&ledger.attempted, key) || ledger.is_recorded(key) || any_layer(&ledger.refused, key) || e.bound_writer.is_some() || e.stale;
                if wrote { HomeHold::Written } else { HomeHold::Kept }
            }
            _ => HomeHold::Left,
        });
        for _ in 0..written {
            LIVE_IMAGES.refuse(home_refusal::WRITTEN);
        }
    }

    /// The flip's reap: free what is due off this thread, and release cold images when the device is short of memory.
    pub(super) fn reap_evict(&mut self, gate: &dyn super::issue::seam::RetireGate) {
        // The store's own device, never whatever device the process has: a pure store reads no real budget and frees nothing on it.
        match self.owned_device() {
            Some(c) => self.reap_with(gate, &CtxReport(c)),
            None => self.reap_with(gate, &NoReport),
        };
    }

    /// [`NativeImages::reap_evict`] against `report`.
    pub(super) fn reap_with(&mut self, gate: &dyn super::issue::seam::RetireGate, report: &dyn Report) -> Pass {
        let mut pass = Pass::default();
        self.sparse_reap_discards();
        self.prune_image_homes();
        let batch = self.reap_retired(gate);
        if !self.retirement.live_retire {
            debug_assert!(batch.is_empty());
            return pass;
        }
        // One look at the placer: what it holds, and what the images retired or just freed take of it.
        let nb = batch.len();
        let images: Vec<vk::Image> = batch.iter().map(|e| e.image).chain(self.retirement.doomed.iter().map(|d| d.0.image)).collect();
        let sv = self.active.placer.survey(&images);
        for (e, info) in batch.into_iter().zip(sv.images.iter()) {
            // A sparse image's pages go back to the pool: the retire gate has passed, no submission uses the image any more.
            self.sparse_release_of(e.image, e.sparse);
            self.retirement.evict.ready.push(Dead::of(e, *info));
        }
        let heap_of = |ty: u32| (report.heap_of(ty) as usize).min(SLOTS);
        let (mut held, mut room, mut coming) = (0u32, [0u64; SLOTS], [0u64; SLOTS]);
        for ty in 0..SLOTS as u32 {
            if sv.held_types & (1 << ty) != 0 && heap_of(ty) < SLOTS {
                held |= 1 << heap_of(ty);
            }
        }
        for &(ty, free) in &sv.room {
            if heap_of(ty) < SLOTS {
                room[heap_of(ty)] += free;
            }
        }
        let mut coming_ded = self.retirement.evict.pending.dedicated.load(Ordering::Relaxed);
        for info in sv.images[nb..].iter().flatten() {
            if heap_of(info.ty) < SLOTS {
                coming[heap_of(info.ty)] += info.size;
            }
            coming_ded += u32::from(info.dedicated);
        }
        for d in &self.retirement.evict.ready {
            if heap_of(d.ty) < SLOTS {
                coming[heap_of(d.ty)] += d.bytes;
            }
            coming_ded += u32::from(d.dedicated);
        }
        for ty in 0..SLOTS as u32 {
            let b = self.retirement.evict.pending.bytes[ty as usize].load(Ordering::Relaxed);
            if b > 0 && heap_of(ty) < SLOTS {
                coming[heap_of(ty)] += b;
            }
        }
        let heaps = report.heaps();
        let cap = report.max_allocations().map(super::memplace::image_allocation_cap);
        pass.pressure = Pressure::of(heaps.as_deref(), held, &room, &coming, sv.allocations.saturating_sub(coming_ded), cap);
        if pass.pressure.unreported {
            BUDGET_UNREPORTED.fetch_add(1, Ordering::Relaxed);
        }
        let pressed = pass.pressure.any();
        // Hand the due frees to the reaper (the pressure says what it does with idle blocks).
        let idle = if pressed { Idle::FreeAll } else { Idle::KeepOne };
        pass.sent = self.hand_off(idle, pressed && sv.idle_blocks > 0, &mut pass.idle);
        if pressed {
            pass.picked = self.evict_cold(gate, report, &pass.pressure);
            pass.nothing_cold = pass.picked.is_empty();
            if pass.nothing_cold {
                EVICT_NOTHING_COLD.fetch_add(1, Ordering::Relaxed);
            }
        }
        if self.retirement.evict.uses.len() > self.active.surfaces.len() + 64 {
            let surfaces = &self.active.surfaces;
            self.retirement.evict.uses.retain(|b, _| surfaces.contains_key(b));
        }
        pass
    }

    /// Hands the reaper up to `REAP_BYTES_PER_FLIP` of the retired images that are ready (one larger alone), and the idle rule; with
    /// nothing ready and no idle blocks to free, nothing. The images sent: how many.
    fn hand_off(&mut self, idle: Idle, idle_due: bool, sent_idle: &mut Option<Idle>) -> usize {
        // A retired sparse image whose unbinds the bind timeline has not passed is not destroyed yet (a bind that names a destroyed image is invalid):
        // it goes after the ready ones. Cost: nothing when no sparse image is retiring.
        let mut waiting: std::collections::HashSet<vk::Image> = std::collections::HashSet::new();
        if !self.sparse.retiring.is_empty() {
            let images: Vec<vk::Image> = self.retirement.evict.ready.iter().map(|d| d.image).collect();
            waiting = images.into_iter().filter(|i| self.sparse_unbind_pending(*i)).collect();
            if !waiting.is_empty() {
                self.retirement.evict.ready.sort_by_key(|d| waiting.contains(&d.image));
            }
        }
        let (mut take, mut bytes) = (0, 0u64);
        for d in &self.retirement.evict.ready {
            if waiting.contains(&d.image) {
                break;
            }
            if take > 0 && bytes.saturating_add(d.bytes) > REAP_BYTES_PER_FLIP {
                break;
            }
            bytes = bytes.saturating_add(d.bytes);
            take += 1;
        }
        if take == 0 && !idle_due {
            return 0;
        }
        let dead: Vec<Dead> = self.retirement.evict.ready.drain(..take).collect();
        self.retirement.evict.pending.add(&dead);
        *sent_idle = Some(idle);
        self.send(Job { dead, idle });
        take
    }

    fn send(&mut self, job: Job) {
        if self.retirement.evict.reaper.is_none() {
            let free = self.retirement.evict.free_override.take().unwrap_or_else(|| device_free(self.active.placer.clone(), self.owned_device()));
            let pending = self.retirement.evict.pending.clone();
            let (tx, rx) = mpsc::channel::<Job>();
            let spawned = std::thread::Builder::new().name("img-reaper".into()).spawn(move || {
                super::super::flipstats::register_other_thread("img-reaper");
                let mut free = free;
                for job in rx {
                    let gone: Vec<(u32, u64, bool)> = job.dead.iter().map(|d| (d.ty, d.bytes, d.dedicated)).collect();
                    let n = job.dead.len() as u64;
                    free(job.dead, job.idle);
                    pending.sub(&gone);
                    REAPER_FREED.fetch_add(n, Ordering::Relaxed);
                }
            });
            // Where the thread cannot be made, the frees run in place (a slower flip, never a wrong one).
            self.retirement.evict.reaper = Some(match spawned {
                Ok(join) => Reaper::Thread { tx, join },
                Err(_) => Reaper::Inline(device_free(self.active.placer.clone(), self.owned_device())),
            });
        }
        match self.retirement.evict.reaper.as_mut() {
            Some(Reaper::Thread { tx, .. }) => {
                let _ = tx.send(job);
            }
            Some(Reaper::Inline(f)) => {
                let gone: Vec<(u32, u64, bool)> = job.dead.iter().map(|d| (d.ty, d.bytes, d.dedicated)).collect();
                let n = job.dead.len() as u64;
                f(job.dead, job.idle);
                self.retirement.evict.pending.sub(&gone);
                REAPER_FREED.fetch_add(n, Ordering::Relaxed);
            }
            None => {}
        }
    }

    /// Under pressure: picks the cold images to release and retires them (`retire`: their views leave the table, the image waits in
    /// `doomed` for the gate and then the reaper). The bases picked.
    fn evict_cold(&mut self, gate: &dyn super::issue::seam::RetireGate, report: &dyn Report, p: &Pressure) -> Vec<u64> {
        let stencil_homes: BTreeSet<u64> = self.depth_bindings.stencil_of.values().copied().collect();
        let (mut kept, mut cands, mut images) = (BTreeMap::<&'static str, u64>::new(), Vec::new(), Vec::new());
        let flight = self.retirement.flight.as_deref();
        for (&base, e) in &self.active.surfaces {
            let f = Facts {
                attempted: any_level(&self.contents.ledger.attempted, base),
                recorded: self.contents.ledger.is_recorded(base),
                refused: any_layer(&self.contents.ledger.refused, base),
                stencil_linked: self.depth_bindings.stencil_of.contains_key(&base) || stencil_homes.contains(&base),
                overlapped: self.aliases.overlap.get(&base).is_some_and(|v| !v.is_empty()),
                parked: self.contents.parked.get(&base).is_some_and(|v| !v.is_empty()),
                stamp: self.retirement.evict.uses.get(&base).copied(),
            };
            if let Err(name) = evictable(e, &f) {
                *kept.entry(name).or_default() += 1;
                continue;
            }
            let used = f.stamp.expect("evictable names a missing stamp");
            if !cold(used, self.retirement.reaps, flight) {
                *kept.entry("evict_hot").or_default() += 1;
                continue;
            }
            if !gate.passed(e.image) {
                *kept.entry("evict_in_use_by_a_queue").or_default() += 1;
                continue;
            }
            images.push(e.image);
            cands.push((base, used.flip));
        }
        let placed = self.active.placer.placed_of(&images);
        let mut list = Vec::new();
        for ((base, flip), info) in cands.into_iter().zip(placed) {
            match info {
                Some(i) => list.push(Cand { base, flip, bytes: i.size, heap: report.heap_of(i.ty), dedicated: i.dedicated }),
                None => *kept.entry("evict_not_placed").or_default() += 1,
            }
        }
        for (name, n) in kept {
            *self.retirement.evict.kept.entry(name).or_default() += n;
        }
        let picked = pick_cold(list, p);
        for &base in &picked {
            self.retirement.evict.uses.remove(&base);
            // An evictable image holds its guest bytes alone, which is what a home is: it leaves the homes before the retire takes its tick.
            if let Some(image) = self.active.surfaces.get(&base).map(|e| e.image) {
                self.withdraw_image_home(image);
            }
            self.retire(base);
        }
        EVICTED.fetch_add(picked.len() as u64, Ordering::Relaxed);
        picked
    }

    /// The store goes: waits for the device, ends the reaper (it frees what it was handed first) and frees what was ready.
    pub(super) fn stop_reaper(&mut self) {
        if !self.retirement.evict.busy() {
            return;
        }
        let device = self.owned_device();
        if let Some(c) = device {
            c.wait_idle();
        }
        match self.retirement.evict.reaper.take() {
            Some(Reaper::Thread { tx, join }) => {
                drop(tx);
                let _ = join.join();
            }
            Some(Reaper::Inline(_)) | None => {}
        }
        let dead: Vec<Dead> = self.retirement.evict.ready.drain(..).collect();
        if !dead.is_empty() {
            free_for(&self.active.placer, device, &dead, Idle::KeepOne);
        }
    }
}

#[cfg(test)]
#[path = "tests/evict.rs"]
mod tests;
