//! The host seam under the live engine's windows (`live::Windows` over the game's memory): the rules of a window are written once
//! over two small traits, so that a unit test runs them on a fake host and on made-up device reports, and the engine runs the same
//! code on the process's Vulkan device and memory map. `HostWindows<D, M>` is generic over both (static dispatch: no call through a
//! vtable is added, and nothing is added to a command: a window is looked up, and made only when none holds the range).
//!
//! The rules (each is tested in `winhost_tests.rs`):
//!
//! * A window is one `VkBuffer` over the game's pages, imported with `VK_EXT_external_memory_host`
//!   (`VkImportMemoryHostPointerInfoEXT`, handle type `HOST_ALLOCATION_EXT`) on a host-coherent memory type only: the device's answer
//!   for the pointer (`VkMemoryHostPointerPropertiesEXT.memoryTypeBits`) is intersected with the buffer's requirements and a type
//!   that is not host-coherent is refused `import_not_coherent` (`WinDevice::import_host_coherent`).
//! * Start and size are multiples of `VkPhysicalDeviceExternalMemoryHostPropertiesEXT.minImportedHostPointerAlignment` (valid usage
//!   of `VkImportMemoryHostPointerInfoEXT::pHostPointer` and of `VkMemoryAllocateInfo::allocationSize` for that handle type). A run
//!   whose start is not a multiple is `arena_gap`; the end is cut down to a multiple, and a request the cut run no longer holds is
//!   `arena_gap` (`aligned_run`). The reported value is taken as the device offers it, at least the host page (`HOST_PAGE`).
//! * The window is cut to one run of one protection class (`importrule`): a request that crosses a class is `import_mixed_protection`,
//!   code pages are `import_code_pages`, nothing mapped is `arena_gap`.
//! * One import per window, made outside the list lock: the list holds an in-progress entry (the tile the import is cut inside) and
//!   drops its lock for the driver call. A request for the same tile waits on that entry and looks up again (so two threads that ask
//!   for one range make one import); a request for another tile does not wait. The decommit hold (`HostWindows::may_cover`) answers
//!   "may cover" over an in-progress tile, registered before the memory map is read.
//! * A window the driver refused is held for `winlife::HOLD_EPOCHS` flips (or until a free changed the room) and answered by name
//!   (`live_import_failed`), then asked again; a refused tile is retried once as a narrow window cut to the alignment
//!   (`winlife::narrow_cut`); `import_not_coherent` is a fact of the device's memory types for the pointer and stays.
//! * Read-only pages are not imported: they are copied once into a buffer of their own (`importrule`), the copy is the game's memory
//!   only while the memory map still shows the pages read-only, and it is made again after they turn writable.
//! * `may_cover` holds the game's decommit while a `Writable` window may cover the range (`VkImportMemoryHostPointerInfoEXT`: the
//!   application must ensure the imported memory range remains valid and accessible for the lifetime of the imported memory object).
//!   The memory manager's question is also its request to give the range back (`WinMap::hold_is_release`; decommit, alias view release
//!   and their retries): the windows over the range leave the lookup at once (`retire_over`), are freed when their epoch is complete
//!   and the retry then lets the release run, so a window nothing evicts never holds a release for ever. An import already running
//!   when the request came is dropped as it is made; one that began after it is kept. A busy list leaves the request for the next
//!   lookup or pass (`settle`), never a wait.
//! * The ceilings refuse by name: the window cap (`HostWindows::cap`: `WINDOWS_MAX` or half of
//!   `VkPhysicalDeviceLimits.maxMemoryAllocationCount`, whichever is less, counting windows dropped and not yet freed and imports in
//!   progress: `live_import_limit`) and `VkPhysicalDeviceLimits.maxStorageBufferRange` (a storage binding longer than it is
//!   `buffer_over_device_range`, `compute.rs` `place_capped`, which reads it through `WinDevice::max_storage_range` in the engine).
//! * Lifecycle (`winlife`): a lookup that hits stamps the epoch into the window (one store under the lock the lookup already holds).
//!   Once per gfx flip (`Windows::end_epoch`) the windows no incomplete epoch used are dropped when the heaps the imports are in are
//!   within `EVICT_ROOM` of the device's budget (`VK_EXT_memory_budget`) or when the window count nears the cap, longest unused first and
//!   at most `EVICT_BYTES_PER_FLIP` per pass. A dropped window (also a stale read-only copy) leaves the lookup and the run table at once,
//!   stays counted by `may_cover` and `guest_of` until it is freed, and is freed (`vkDestroyBuffer`, `vkFreeMemory`) when its epoch
//!   has completed on every queue (VUID-vkDestroyBuffer-buffer-00922, VUID-vkFreeMemory-memory-00677: "All submitted commands that
//!   refer to" the object "must have completed execution"), on a reaper thread, never after the session stopped; after frees the
//!   game's deferred decommits are retried (`WinMap::after_free`, `mem::retry_deferred`).
//! * A direct walk's buffer home pins its window (`HostWindows::pin_home`): a pinned window is not evicted, and once dropped (a release
//!   request) it stays counted by `may_cover` and is not freed until the pin, kept until the walk's submission completed, is dropped.
//!
//! Cost per frame: a command's lookup is one list lock, one hash probe of the tile index (a short list) and one `u64` store (no
//! `BTreeMap` walk, no atomic). Per gfx flip: one list lock, one `vkGetPhysicalDeviceMemoryProperties2` (with the budget
//! extension; skipped without it), a pass over the dropped list, one channel send when something is due; under pressure only, a sort of
//! at most `cap` windows. The import, the copy, the map reads and the frees happen once per window made or dropped, never per command,
//! and off the list lock.

use super::super::compute::GuestRange;
use super::super::importrule::{self, Class};
use super::super::issue::arena::{DevRun, DeviceRuns};
use super::super::issue::seam::{BufRef, hole};
use super::super::hostlife::lost_code;
use super::{Windows, name, run_table};
use ash::vk::{self, Handle};
use parking_lot::{Condvar, Mutex};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, mpsc};

#[cfg(test)]
#[path = "winhost_tests.rs"]
mod winhost_tests;

#[path = "live/winlife.rs"]
mod winlife;
use winlife::{Cand, Pressure, Refused, TileIndex};

/// Windows are made in tiles of this size (clamped to the mapping): requests near each other share one import.
pub(super) const WINDOW: u64 = 1 << 20;
/// The most windows kept when the device allows more than twice this many allocations (`HostCore::cap`).
pub(super) const WINDOWS_MAX: usize = 2048;
/// The least alignment of an imported pointer and size: the host's page (the memory map is page-granular), whatever the device
/// reports below it.
pub(super) const HOST_PAGE: u64 = 4096;
/// `VK_MAX_MEMORY_HEAPS`: the heaps of a memory report (a bit of a heap mask each).
pub(super) const HEAPS: usize = 16;

/// What `VkPhysicalDeviceMemoryBudgetPropertiesEXT` says per heap: (`heapUsage`, `heapBudget`) in bytes.
pub type HeapReport = [(u64, u64); HEAPS];

/// The device calls a window makes: what the device offers, and nothing keyed to a card, a vendor or a driver.
pub trait WinDevice: Send + Sync {
    /// `VkPhysicalDeviceExternalMemoryHostPropertiesEXT.minImportedHostPointerAlignment` as reported (0 when the device reports none).
    fn min_imported_alignment(&self) -> u64;
    /// Imports [ptr, ptr + size) as a buffer of `usage` on a host-coherent memory type only (`import_not_coherent` when none): the
    /// buffer, its memory and the buffer's device address (0 without `bufferDeviceAddress`).
    fn import_host_coherent(&self, ptr: u64, size: u64, usage: vk::BufferUsageFlags) -> Result<(vk::Buffer, vk::DeviceMemory, u64), String>;
    /// A system-memory buffer of `size` bytes the CPU fills, for a copy of read-only pages.
    fn read_only_copy(&self, size: u64, usage: vk::BufferUsageFlags) -> Result<(vk::Buffer, vk::DeviceMemory, *mut u8), String>;
    /// `vkGetBufferDeviceAddress` of `buffer` (0 without `bufferDeviceAddress`).
    fn buffer_address(&self, buffer: vk::Buffer) -> u64;
    /// `VkPhysicalDeviceLimits.maxStorageBufferRange`: a storage binding longer than it is refused by name (`compute.rs` `place_capped`,
    /// `buffer_over_device_range`); that lane reads it from the same device through this method (`VkGpu::max_range` via `device_max_range`), and the tests give both one report.
    fn max_storage_range(&self) -> u64;
    /// The heaps (a bit per heap index) the host pointer `ptr` can be imported in: the host-visible, host-coherent memory types of
    /// `VkMemoryHostPointerPropertiesEXT.memoryTypeBits` ("one bit set for every memory type which the specified host pointer can be
    /// imported as"), mapped to their `heapIndex`. 0 when the device does not say.
    fn import_heaps(&self, ptr: u64) -> u32;
    /// Every heap's usage and budget (`VkPhysicalDeviceMemoryBudgetPropertiesEXT`: `heapBudget` is "a rough estimate of how much
    /// memory the process can allocate from the corresponding heap before allocations may fail"); None without `VK_EXT_memory_budget`.
    fn heap_reports(&self) -> Option<HeapReport>;
    /// `VkPhysicalDeviceLimits.maxMemoryAllocationCount`: how many device memory allocations can exist at once (0: not reported).
    fn max_allocations(&self) -> u32;
    /// `vkDestroyBuffer` and `vkFreeMemory` of a window (VUID-vkDestroyBuffer-buffer-00922 and VUID-vkFreeMemory-memory-00677: no
    /// submitted command that refers to them may be incomplete: the caller frees a window only after its epoch completed).
    fn free(&self, buffer: vk::Buffer, memory: vk::DeviceMemory);
}

/// The memory map's answers a window needs.
pub trait WinMap: Send + Sync {
    /// The run of one class around `addr` inside [lo, hi), and the class of what follows it (`importrule::run_around`).
    fn mapping_run(&self, addr: u64, lo: u64, hi: u64) -> Option<(u64, u64, Class, Option<Class>)>;
    /// The first accessible guest byte before end. Used by live fragment requests on a gap.
    fn next_mapped(&self, _start: u64, _end: u64) -> Option<u64> { None }
    /// Whether the pages [start, end) are still one read-only run.
    fn still_read_only(&self, start: u64, end: u64) -> bool;
    /// Whether memory at `start` is backed by sections (imports then go through alias views).
    fn section_backed(&self, start: u64) -> bool;
    /// Whether section-backed memory is on for the whole address space (a bridge of aliases may then be made).
    fn sections_on(&self) -> bool;
    /// The alias slot whose adjacent views cover [start, start + len) with no gap.
    fn alias_slot_for(&self, start: u64, len: u64) -> Option<u8>;
    /// Makes aliases over [start, end) in one slot where mappings lack them (section-backed memory only); that slot.
    fn bridge_aliases(&self, start: u64, end: u64) -> Option<u8>;
    /// The address an alias of guest address 0 has in `slot` (the offset to add to a guest address).
    fn alias_offset(&self, slot: u8) -> u64;
    /// Copies `n` bytes of the pages at `start` to `dst`.
    ///
    /// # Safety
    /// [start, start + n) is one run of mapped, readable pages (`mapping_run` found it under the map's lock) and `dst` holds `n` bytes.
    unsafe fn copy_pages(&self, start: u64, dst: *mut u8, n: usize);
    /// The game's flip count now (a window records when it was made).
    fn flip_now(&self) -> u64;
    /// Windows were freed: the game's decommits that waited for them are made now (`mem::retry_deferred`). Called outside the list
    /// lock (the memory manager asks `may_cover` meanwhile).
    fn after_free(&self);
    /// Whether a `may_cover` question is the memory manager's request to give the range back (decommit, alias view release, or a retry of
    /// either): then the windows over it are retired by that question (`HostCore::retire_over`), so the free that lets the deferred release
    /// run is not left to memory pressure. False (the default): the question is a probe and changes nothing.
    fn hold_is_release(&self) -> bool {
        false
    }
}

/// What the windows did, for the engine's row (`live::Hooks::row`) and for tests (one set per host).
pub struct WinCounts {
    pub imports: AtomicU64,
    pub import_bytes: AtomicU64,
    pub import_fails: AtomicU64,
    /// Windows served by a copy of read-only pages, their bytes, and ranges refused by the rule (`importrule`).
    pub snapshots: AtomicU64,
    pub snapshot_bytes: AtomicU64,
    pub refused_code: AtomicU64,
    pub refused_mixed: AtomicU64,
    /// Windows dropped (cold ones under pressure, stale copies, replaced ones), their bytes (pressure only), windows freed and their
    /// bytes, narrow retries made, and flips on which the device offered no budget for the heaps in use (`window_budget_unreported`:
    /// the count rules ran alone).
    pub evicted: AtomicU64,
    pub evicted_bytes: AtomicU64,
    pub freed: AtomicU64,
    pub freed_bytes: AtomicU64,
    pub narrow_retries: AtomicU64,
    pub budget_unreported: AtomicU64,
    /// Windows retired because the memory manager asked to give back their range (`HostCore::retire_over`; also counted in `evicted`),
    /// and the requests that found the list busy and were settled by the next lookup or pass.
    pub released: AtomicU64,
    pub release_late: AtomicU64,
}

impl WinCounts {
    pub const fn new() -> WinCounts {
        WinCounts {
            imports: AtomicU64::new(0),
            import_bytes: AtomicU64::new(0),
            import_fails: AtomicU64::new(0),
            snapshots: AtomicU64::new(0),
            snapshot_bytes: AtomicU64::new(0),
            refused_code: AtomicU64::new(0),
            refused_mixed: AtomicU64::new(0),
            evicted: AtomicU64::new(0),
            evicted_bytes: AtomicU64::new(0),
            freed: AtomicU64::new(0),
            freed_bytes: AtomicU64::new(0),
            narrow_retries: AtomicU64::new(0),
            budget_unreported: AtomicU64::new(0),
            released: AtomicU64::new(0),
            release_late: AtomicU64::new(0),
        }
    }
}

impl Default for WinCounts {
    fn default() -> Self {
        Self::new()
    }
}

/// The engine's counts (one process, one engine).
pub static VK_COUNTS: WinCounts = WinCounts::new();

struct Win {
    end: u64,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    /// `Writable`: the game's pages imported in place. `ReadOnly`: a copy of pages the CPU cannot write, made once (`importrule`);
    /// it is used while the memory map still shows those pages read-only.
    class: Class,
    /// The flip it was imported at (the fault reports' "since when").
    born: u64,
    /// The device address of the buffer's first byte (asked once, when the window was made; 0: the device gives no buffer an address).
    dev: u64,
    /// The live epoch of the newest lookup that found this window (or of its making): a window an incomplete epoch may have used is
    /// never dropped. Written under the list lock a lookup holds anyway.
    last: u64,
    /// The heaps its import was made in (`WinDevice::import_heaps`; 0 for a copy).
    heaps: u32,
    /// The import's number (`WinState::next_import`, taken when the import was listed, before the memory map was read): a request to
    /// give the range back that came after it (`retire_over`) retires the window, one that came before it does not.
    id: u64,
}

/// A window that left the lookup and the run table and is not freed yet: it is still the game's memory for `may_cover`, still named
/// by `guest_of`, and the GPU may still read it until its epoch completes.
struct Dropped {
    start: u64,
    end: u64,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    class: Class,
    /// The epoch of the window's last lookup: freed when this epoch has completed.
    last: u64,
    /// Handed to the reaper (listed until the free returns).
    freeing: bool,
    /// The window's import number (`Win::id`): its identity. The driver may hand a freed raw handle out again before the reaper
    /// forgets it, so the reaper forgets by this, never by the handle alone.
    id: u64,
}

#[derive(Default)]
struct WinState {
    by_start: BTreeMap<u64, Win>,
    /// Raw buffer handle: (start, id) of the window that holds it now (a reused handle names the newest window made with it).
    by_buffer: HashMap<u64, (u64, u64)>,
    /// The windows by the tiles they touch (the lookup).
    tiles: TileIndex,
    /// Windows (tile or narrow cut) the driver refused, with the refusal's name and when: answered from here while held
    /// (`Refused::held`; a refused import is a driver call that fails, and a command asks for its range again at every dispatch).
    failed: HashMap<(u64, u64), Refused>,
    /// Grows with every window made or dropped: the run table is made again when it differs (`Windows::device_runs`).
    version: u64,
    /// The run table of `version`.
    table: Option<(u64, Arc<Vec<DevRun>>)>,
    /// The live epoch now (`HostCore::end_pass`).
    epoch: u64,
    /// The newest epoch every queue has finished (monotone; None before the first).
    done: Option<u64>,
    dropped: Vec<Dropped>,
    /// Imports in progress: (id, lo, hi), the range the import is cut inside, listed before the memory map is read.
    importing: Vec<(u64, u64, u64)>,
    next_import: u64,
    /// Requests to give a range back (lo, hi, stamp) that an import in progress listed before the stamp may still meet: its window is
    /// retired as it is made. Kept only while such an import runs.
    wants: Vec<(u64, u64, u64)>,
    /// How many reaps freed something (a refusal is asked again after one: the room changed).
    freed_gen: u64,
    /// Windows a direct walk's buffer home holds (`HostWindows::pin_home`), by buffer: how many pins. A pinned window is not evicted
    /// and, once dropped, not freed until its last pin is let go.
    pins: HashMap<u64, u32>,
}

/// Windows handed to the reaper: (buffer, memory, size, id).
#[derive(Default, Debug)]
pub struct Reap {
    items: Vec<(vk::Buffer, vk::DeviceMemory, u64, u64)>,
}

impl Reap {
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.items.len()
    }
}

/// The window rules over a device and a memory map (see the module's text). Shared: the reaper thread holds the same core.
pub struct HostCore<D: WinDevice + 'static, M: WinMap + 'static> {
    dev: D,
    map: M,
    align: u64,
    /// The most windows (live, dropped and not freed, and importing): `min(WINDOWS_MAX, maxMemoryAllocationCount / 2)`, the engine's
    /// share of a limit the whole process shares; `WINDOWS_MAX` when the device reports none.
    cap: usize,
    counts: &'static WinCounts,
    state: Mutex<WinState>,
    /// Requests to give a range back that found the list busy (`may_cover` never waits for it): taken by the next lookup or pass. A leaf
    /// lock, held for one push or one take and never across another call.
    asked: Mutex<Vec<(u64, u64)>>,
    /// `asked` is not empty (one load in a lookup).
    asked_any: AtomicBool,
    /// Woken when an import in progress ends.
    cv: Condvar,
    /// The session stopped (device lost): nothing is dropped or freed any more.
    lost: AtomicBool,
}

/// [`HostCore`] and the reaper thread that frees dropped windows off the game's threads.
pub struct HostWindows<D: WinDevice + 'static, M: WinMap + 'static> {
    core: Arc<HostCore<D, M>>,
    /// Sends the windows to free to the reaper thread, spawned at the first (None: it could not be spawned; freed on the caller).
    reaper: OnceLock<Option<mpsc::Sender<Reap>>>,
}

impl<D: WinDevice + 'static, M: WinMap + 'static> std::ops::Deref for HostWindows<D, M> {
    type Target = HostCore<D, M>;
    fn deref(&self) -> &HostCore<D, M> {
        &self.core
    }
}

/// The cut of the run [vs, ve) a window of a request ending at `end` may have: the start is the run's own (a multiple of `a`), the
/// end is cut down to a multiple of `a`, and the window must still hold the request. None: `arena_gap`.
pub(super) fn aligned_run(vs: u64, ve: u64, a: u64, end: u64) -> Option<(u64, u64)> {
    // (`%` and not a mask: the rule needs no power of two of the device's report.)
    let stop = ve - ve % a;
    (vs % a == 0 && stop > vs && stop >= end).then_some((vs, stop))
}

/// A window made: start, stop, buffer, memory, class and the heaps it was imported in.
type Made = (u64, u64, vk::Buffer, vk::DeviceMemory, Class, u32);

/// What the driver calls of one request ended in (made outside the list lock).
#[derive(Default)]
struct Attempt {
    made: Option<Made>,
    /// The tile's import was refused (`live_import_failed` or `import_not_coherent`).
    tile: Option<&'static str>,
    /// The narrow retry was refused.
    narrow: Option<&'static str>,
    /// Another named refusal (`arena_gap`, `import_mixed_protection`, `import_code_pages`): not held, answered as it is.
    other: Option<&'static str>,
    /// The device address of the window made.
    dev: u64,
}

impl<D: WinDevice + 'static, M: WinMap + 'static> HostWindows<D, M> {
    pub fn with_host(dev: D, map: M, counts: &'static WinCounts) -> HostWindows<D, M> {
        let align = dev.min_imported_alignment().max(HOST_PAGE);
        // `VkPhysicalDeviceLimits.maxMemoryAllocationCount` is shared by everything the process allocates: windows take at most half.
        let max = dev.max_allocations() as usize;
        let cap = if max == 0 { WINDOWS_MAX } else { WINDOWS_MAX.min(max / 2).max(1) };
        let core = HostCore { dev, map, align, cap, counts, state: Mutex::new(WinState::default()), asked: Mutex::new(Vec::new()), asked_any: AtomicBool::new(false), cv: Condvar::new(), lost: AtomicBool::new(false) };
        HostWindows { core: Arc::new(core), reaper: OnceLock::new() }
    }

    /// The window that holds guest [base, base + len) as a direct walk's buffer home (`direct::resident`): the window lookup itself
    /// and pin acquisition share the list lock. The driver may reuse raw handles after a free, so keep the selected buffer and its
    /// memory are not freed (VUID-vkDestroyBuffer-buffer-00922, VUID-vkFreeMemory-memory-00677) until the pin is dropped, also after
    /// the window left the lookup. Returns the buffer, the range's offset in it, whether it is the game's pages in place (else a copy of
    /// read-only pages, valid as of this lookup) and the pin. Refused by the lookup's own name, `window_home_range` for an empty or
    /// overflowing range, `window_home_lost` after the session stopped.
    pub fn pin_home(&self, base: u64, len: u64) -> Result<(vk::Buffer, u64, bool, HomePin<D, M>), &'static str> {
        if len == 0 || base.checked_add(len).is_none() {
            return Err(HOME_RANGE);
        }
        if self.lost.load(Ordering::Acquire) {
            return Err(HOME_LOST);
        }
        let (r, class) = self.core.window_lookup::<true, false>(GuestRange { base, len })?;
        Ok((r.buffer, r.offset, class == Class::Writable, HomePin { core: self.core.clone(), buffer: r.buffer }))
    }

    /// Live fragment lookup. The returned guest range gives the address of byte zero of the view.
    /// None means the request has no mapped bytes. The whole-range lookup keeps its original contract.
    pub(super) fn window_fragment(&self, request: GuestRange) -> Result<Option<(GuestRange, BufRef)>, &'static str> {
        let Some(part) = self.core.fragment_span(request)? else { return Ok(None) };
        let (view, _) = self.core.window_lookup::<false, true>(part)?;
        Ok(Some((GuestRange { len: view.len, ..part }, view)))
    }
}

/// A range of a pinned window has no bytes or overflows.
pub const HOME_RANGE: &str = "window_home_range";
/// The session stopped: nothing is pinned (nothing is freed either).
pub const HOME_LOST: &str = "window_home_lost";
/// The window found was handed to the reaper meanwhile.
pub const HOME_FREED: &str = "window_home_freed";

/// A direct walk's hold on one window (`HostWindows::pin_home`). Kept with the walk's sealed homes until its submission completed (or
/// dropped with them when the walk was not recorded); its drop lets the next pass free the window once dropped and its epoch complete.
pub struct HomePin<D: WinDevice + 'static, M: WinMap + 'static> {
    core: Arc<HostCore<D, M>>,
    buffer: vk::Buffer,
}

impl<D: WinDevice + 'static, M: WinMap + 'static> Drop for HomePin<D, M> {
    fn drop(&mut self) {
        let raw = self.buffer.as_raw();
        let mut st = self.core.state.lock();
        if let Some(n) = st.pins.get_mut(&raw) {
            *n -= 1;
            if *n == 0 {
                st.pins.remove(&raw);
            }
        }
    }
}

impl<D: WinDevice + 'static, M: WinMap + 'static> HostCore<D, M> {
    /// The alignment windows are made with.
    #[cfg(test)]
    pub fn alignment(&self) -> u64 {
        self.align
    }

    /// The most windows kept.
    #[cfg(test)]
    pub fn cap(&self) -> usize {
        self.cap
    }

    /// The device (tests read what it was asked).
    #[cfg(test)]
    pub fn device(&self) -> &D {
        &self.dev
    }

    /// Windows now kept (not the dropped ones).
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.state.lock().by_start.len()
    }

    /// Windows dropped and not freed yet.
    #[cfg(test)]
    pub fn dropped_len(&self) -> usize {
        self.state.lock().dropped.len()
    }

    /// The epoch stamped in the window that starts at `start` (a test reads it).
    #[cfg(test)]
    pub fn stamp(&self, start: u64) -> Option<u64> {
        self.state.lock().by_start.get(&start).map(|w| w.last)
    }

    /// How many pins hold the window of `buffer` (a test reads it).
    #[cfg(test)]
    pub fn pins(&self, buffer: vk::Buffer) -> u32 {
        self.state.lock().pins.get(&buffer.as_raw()).copied().unwrap_or(0)
    }

    /// The starts of the windows kept, sorted.
    #[cfg(test)]
    pub fn starts(&self) -> Vec<u64> {
        self.state.lock().by_start.keys().copied().collect()
    }

    fn serve_window(
        &self, class: Class, run_end: u64, end: u64, next: Option<Class>, carry: bool,
    ) -> Result<importrule::Served, &'static str> {
        if carry {
            // Bound the logged tail to the actual hole. A later mapping belongs to the next fragment.
            let end = if run_end < end && next.is_none() {
                let cut = self.map.next_mapped(run_end, end).unwrap_or(end);
                if cut == run_end {
                    return Err(hole::ARENA_GAP);
                }
                cut
            } else {
                end
            };
            importrule::serve_carrying(class, run_end, end, next)
        } else {
            importrule::serve(class, run_end, end, next)
                .map(|class| importrule::Served { class, end, gap: None })
        }
    }

    fn fragment_span(&self, request: GuestRange) -> Result<Option<GuestRange>, &'static str> {
        let end = request.base.checked_add(request.len).filter(|&end| request.base < end).ok_or(HOME_RANGE)?;
        let mut base = request.base;
        let mut run = self.map.mapping_run(base, base, end);
        if run.is_none() {
            base = self.map.next_mapped(base, end).unwrap_or(end);
            if base > request.base {
                super::super::images::sparse::host::note_range_gap_carried(
                    "importrule.serve", "window_head", GuestRange { base: request.base, len: base - request.base },
                );
            }
            if base == end {
                return Ok(None);
            }
            run = self.map.mapping_run(base, base, end);
        }
        let (_, run_end, class, next) = run.ok_or(hole::ARENA_GAP)?;
        let served = self.serve_window(class, run_end, end, next, true)?;
        Ok(Some(GuestRange { base, len: served.end - base }))
    }

    /// Import one coherent writable run or copy one read-only run. Called outside the window list lock.
    fn import<const CARRY: bool>(&self, base: u64, end: u64, lo: u64, hi: u64) -> Result<Made, &'static str> {
        let a = self.align;
        let (vs, ve, class, next) = self.map.mapping_run(base, lo, hi).ok_or(hole::ARENA_GAP)?;
        let served = match self.serve_window(class, ve, end, next, CARRY) {
            Ok(served) => served,
            Err(n) => {
                if n == name::IMPORT_CODE_PAGES {
                    self.counts.refused_code.fetch_add(1, Ordering::Relaxed);
                } else if n == name::IMPORT_MIXED_PROTECTION {
                    self.counts.refused_mixed.fetch_add(1, Ordering::Relaxed);
                }
                return Err(n);
            }
        };
        let class = served.class;
        let end = served.end;
        let (mut start, mut stop) = aligned_run(vs, ve, a, end).ok_or(hole::ARENA_GAP)?;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER;
        if class == Class::ReadOnly {
            // Pages the CPU cannot write: the bytes are what they will be, so the device reads a copy made now (a system-memory buffer
            // the CPU fills once; the GPU reads it across the bus). The copy is of the run, not of the request.
            let n = stop - start;
            let read_usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER;
            return match self.dev.read_only_copy(n, read_usage) {
                Ok((buffer, memory, ptr)) => {
                    // SAFETY: [start, stop) is one run of mapped, readable pages (`mapping_run` found it in the memory map under its
                    // lock); the buffer holds `n` bytes.
                    unsafe { self.map.copy_pages(start, ptr, n as usize) };
                    self.counts.snapshots.fetch_add(1, Ordering::Relaxed);
                    self.counts.snapshot_bytes.fetch_add(n, Ordering::Relaxed);
                    Ok((start, stop, buffer, memory, Class::ReadOnly, 0))
                }
                Err(e) => {
                    if self.counts.import_fails.fetch_add(1, Ordering::Relaxed) < 8 {
                        crate::warn!("native_frame live: copy of read-only {start:#x}..{stop:#x} refused: {e}");
                    }
                    Err(name::IMPORT_FAILED)
                }
            };
        }
        // Section-backed memory: the import is of the alias views (contiguous in one slot), the window narrowed to the
        // binding when the run is not (gpu/exec.rs `import_once`, "Section-backed memory").
        let mut alias = 0u64;
        if self.map.sections_on() || self.map.section_backed(start) {
            let slot = self.map.alias_slot_for(start, stop - start).or_else(|| {
                // (`stop` stays inside the cut run `ve` cut to `a` above: `aligned_run`'s end.)
                let cut = ve - ve % a;
                (start, stop) = (((base - base % a).max(vs)), end.next_multiple_of(a).min(cut));
                self.map.alias_slot_for(start, stop - start).or_else(|| if self.map.sections_on() { self.map.bridge_aliases(start, stop) } else { None })
            });
            let Some(slot) = slot else { return Err(hole::ARENA_GAP) };
            alias = self.map.alias_offset(slot);
        }
        match self.dev.import_host_coherent(start + alias, stop - start, usage) {
            Ok((buffer, memory, _)) => {
                self.counts.imports.fetch_add(1, Ordering::Relaxed);
                self.counts.import_bytes.fetch_add(stop - start, Ordering::Relaxed);
                Ok((start, stop, buffer, memory, Class::Writable, self.dev.import_heaps(start + alias)))
            }
            Err(e) => {
                if self.counts.import_fails.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::warn!("native_frame live: import of {start:#x}..{stop:#x} (alias {alias:#x}) refused: {e}");
                }
                Err(if e == name::IMPORT_NOT_COHERENT { name::IMPORT_NOT_COHERENT } else { name::IMPORT_FAILED })
            }
        }
    }

    /// The imported windows as sorted `(start, end)` (the write-watch probe's runs, `wwprobe`).
    pub fn ranges(&self) -> Vec<(u64, u64)> {
        self.state.lock().by_start.iter().filter(|(_, w)| w.class == Class::Writable).map(|(&s, w)| (s, w.end)).collect()
    }

    /// `DS_HEAP_PROBE`, research only: the first window that overlaps guest [base, base+len), as (start, end, class name, flip made).
    /// `Err(())`: the window list is busy (the answer is not known; never waits, for the fatal-fault report).
    pub fn covering(&self, base: u64, len: u64) -> Result<Option<(u64, u64, &'static str, u64)>, ()> {
        let st = self.state.try_lock().ok_or(())?;
        let end = base.saturating_add(len);
        Ok(st.by_start.range(..end).rev().find(|(_, w)| base < w.end).map(|(&s, w)| (s, w.end, if w.class == Class::Writable { "writable, imported in place" } else { "read-only copy" }, w.born)))
    }

    /// Whether a window may cover guest [base, base+len): true also while the window list is busy for a moment (a caller inside the
    /// memory manager's lock while the list is held), over a range an import is being made in (listed before its memory map is read:
    /// the pages may change meanwhile), and over a window that was dropped and is not freed yet. The game's decommit of such a range
    /// then waits (`mem::retry_deferred` asks again after the frees), as under the old core's imports: VK_EXT_external_memory_host,
    /// VkImportMemoryHostPointerInfoEXT: "the application must ensure that the imported memory range remains valid and accessible for
    /// the lifetime of the imported memory object". A copy of read-only pages holds nothing of the game's memory: false over it.
    ///
    /// When the map says the question is the memory manager's request to give the range back (`WinMap::hold_is_release`), the windows
    /// over the range are also retired here (`retire_over`): the hold ends when the dropped windows are freed, which their epoch's
    /// completion allows, not when memory pressure happens to pick them (a window nobody evicts would hold the game's decommit, and a
    /// view's release, for ever). No wait: the list is only tried, and a busy list leaves the request for the next lookup or pass.
    pub fn may_cover(&self, base: u64, len: u64) -> bool {
        let end = base.saturating_add(len);
        let release = self.map.hold_is_release();
        let Some(mut st) = self.state.try_lock() else {
            if release {
                self.asked.lock().push((base, end));
                self.asked_any.store(true, Ordering::Release);
                self.counts.release_late.fetch_add(1, Ordering::Relaxed);
            }
            return true;
        };
        let covered = st.importing.iter().any(|&(_, lo, hi)| base < hi && lo < end)
            || st.by_start.range(..end).any(|(_, w)| base < w.end && w.class == Class::Writable)
            || st.dropped.iter().any(|d| d.class == Class::Writable && base < d.end && d.start < end);
        if covered && release {
            let stamp = st.next_import;
            self.retire_over(&mut st, base, end, stamp);
        }
        covered
    }

    /// The game asked to give back guest [lo, hi): drops every writable window over it that was listed before `stamp` (a window of an
    /// import that began after the request holds pages read after it: the map says what they are), and remembers the request for an
    /// import in progress that began before `stamp`, whose window is dropped as it is made. A drop waits for the window's epoch
    /// (`Dropped::last`): a command already recorded may still use it. A copy of read-only pages holds nothing of the game's memory.
    fn retire_over(&self, st: &mut WinState, lo: u64, hi: u64, stamp: u64) {
        let hit: Vec<u64> = st.by_start.range(..hi).filter(|(_, w)| lo < w.end && w.class == Class::Writable && w.id < stamp).map(|(&s, _)| s).collect();
        for start in hit {
            self.counts.evicted.fetch_add(1, Ordering::Relaxed);
            self.counts.released.fetch_add(1, Ordering::Relaxed);
            Self::drop_window(st, start);
        }
        if st.importing.iter().any(|&(id, l, h)| id < stamp && lo < h && l < hi) {
            st.wants.push((lo, hi, stamp));
        }
    }

    /// Takes the requests that found the list busy (`may_cover`) and retires the windows they name. Under the list lock. A request is
    /// stamped as of now: every window listed before is retired, as the request began before it.
    fn settle(&self, st: &mut WinState) {
        // (A load first: a lookup pays one load, not a read-modify-write.)
        if !self.asked_any.load(Ordering::Acquire) || !self.asked_any.swap(false, Ordering::AcqRel) {
            return;
        }
        let asked = std::mem::take(&mut *self.asked.lock());
        let stamp = st.next_import;
        for (lo, hi) in asked {
            self.retire_over(st, lo, hi, stamp);
        }
    }

    /// Takes the window at `start` out of the lookup and the run table, to be freed when its epoch is complete (`end_pass`). Its
    /// buffer stays named by `guest_of` and the window stays counted by `may_cover` until the free.
    fn drop_window(st: &mut WinState, start: u64) {
        if let Some(w) = st.by_start.remove(&start) {
            st.tiles.remove(start, w.end);
            st.dropped.push(Dropped { start, end: w.end, buffer: w.buffer, memory: w.memory, class: w.class, last: w.last, freeing: false, id: w.id });
            st.version += 1;
        }
    }

    /// The refusal that still answers for `key` (an expired one is forgotten).
    fn held_name(st: &mut WinState, key: (u64, u64)) -> Option<&'static str> {
        let (ep, fg) = (st.epoch, st.freed_gen);
        match st.failed.get(&key) {
            Some(f) if f.held(ep, fg) => Some(f.name),
            Some(_) => {
                st.failed.remove(&key);
                None
            }
            None => None,
        }
    }

    /// The driver calls of one request: the tile's import (unless it is held), then one narrow retry after a refusal (unless that is
    /// held or the same cut). Outside the list lock.
    fn attempt<const CARRY: bool>(&self, base: u64, end: u64, tile: (u64, u64), nar: (u64, u64), try_tile: bool, try_narrow: bool) -> Attempt {
        let mut o = Attempt::default();
        if try_tile {
            match self.import::<CARRY>(base, end, tile.0, tile.1) {
                Ok(m) => o.made = Some(m),
                Err(n) if n == name::IMPORT_FAILED || n == name::IMPORT_NOT_COHERENT => o.tile = Some(n),
                Err(n) => o.other = Some(n),
            }
        }
        // `import_not_coherent` is a fact of the memory types for the pointer: no narrow retry. A request answered by another name
        // (`arena_gap`, a class boundary) is not retried either: the narrow cut would answer the same.
        if o.made.is_none() && o.other.is_none() && o.tile != Some(name::IMPORT_NOT_COHERENT) && try_narrow {
            self.counts.narrow_retries.fetch_add(1, Ordering::Relaxed);
            match self.import::<CARRY>(base, end, nar.0, nar.1) {
                Ok(m) => o.made = Some(m),
                Err(n) if n == name::IMPORT_FAILED || n == name::IMPORT_NOT_COHERENT => o.narrow = Some(n),
                // (The tile's refusal stands for the request; the narrow cut's own gap is not held.)
                Err(_) => {}
            }
        }
        if let Some((_, _, buffer, _, _, _)) = o.made {
            o.dev = self.dev.buffer_address(buffer);
        }
        o
    }

    fn window_impl(&self, r: GuestRange) -> Result<BufRef, &'static str> {
        self.window_lookup::<false, false>(r).map(|(view, _)| view)
    }

    // Hold the selected allocation before returning the raw handle. Dropping the lock first
    // lets release + reaping + reuse associate the offset with an unrelated allocation.
    fn window_lookup<const PIN: bool, const CARRY: bool>(&self, r: GuestRange) -> Result<(BufRef, Class), &'static str> {
        let end = r.base + r.len;
        let tile = (r.base & !(WINDOW - 1), end.next_multiple_of(WINDOW));
        let nar = winlife::narrow_cut(r.base, end, self.align);
        let span = (tile.0.min(nar.0), tile.1.max(nar.1));
        let mut st = self.state.lock();
        loop {
            self.settle(&mut st);
            if let Some(start) = st.tiles.holder(r.base, end) {
                let epoch = st.epoch;
                let (w_end, class) = {
                    let w = &st.by_start[&start];
                    (w.end, w.class)
                };
                // A copy of read-only pages is the game's memory only while the pages stay read-only.
                if class == Class::Writable || self.map.still_read_only(start, w_end) {
                    let w = st.by_start.get_mut(&start).unwrap();
                    w.last = epoch;
                    let buffer = w.buffer;
                    if PIN {
                        *st.pins.entry(buffer.as_raw()).or_insert(0) += 1;
                    }
                    return Ok((BufRef { buffer, offset: r.base - start, len: r.len }, class));
                }
                // (The stale copy is dropped, freed once its epoch is complete: a command already recorded may still read it.)
                self.counts.evicted.fetch_add(1, Ordering::Relaxed);
                Self::drop_window(&mut st, start);
            }
            // An import of these pages is in progress: wait for it, then look again (any other request does not wait).
            if st.importing.iter().any(|&(_, lo, hi)| span.0 < hi && lo < span.1) {
                self.cv.wait(&mut st);
                continue;
            }
            let tile_name = Self::held_name(&mut st, tile);
            let nar_cut = (nar != tile).then_some(nar);
            let nar_name = nar_cut.and_then(|k| Self::held_name(&mut st, k));
            if tile_name == Some(name::IMPORT_NOT_COHERENT) {
                return Err(name::IMPORT_NOT_COHERENT);
            }
            let (try_tile, try_narrow) = (tile_name.is_none(), nar_cut.is_some() && nar_name.is_none());
            if !try_tile && !try_narrow {
                return Err(tile_name.or(nar_name).unwrap_or(name::IMPORT_FAILED));
            }
            if st.by_start.len() + st.dropped.len() + st.importing.len() >= self.cap {
                return Err(name::IMPORT_LIMIT);
            }
            let id = st.next_import;
            st.next_import += 1;
            st.importing.push((id, span.0, span.1));
            // (A later request is stamped above `id`; the list lock is not held while the pages are read.)
            drop(st);
            let o = self.attempt::<CARRY>(r.base, end, tile, nar, try_tile, try_narrow);
            let born = self.map.flip_now();
            let mut st = self.state.lock();
            // Process a release that saw the table busy while our ticket
            // is still visible. Until the insertion below there is no other
            // record of these pages for retire_over to find.
            self.settle(&mut st);
            st.importing.retain(|i| i.0 != id);
            self.cv.notify_all();
            // A request to give the pages back that came while the import ran: the window serves this command (its epoch keeps it) and
            // is dropped at once, never pinning pages the game gave back.
            let released = o.made.is_some_and(|(s, e, ..)| st.wants.iter().any(|&(lo, hi, stamp)| id < stamp && lo < e && s < hi));
            if !st.wants.is_empty() {
                let running = st.importing.clone();
                st.wants.retain(|&(lo, hi, stamp)| running.iter().any(|&(i, l, h)| i < stamp && lo < h && l < hi));
            }
            // The driver's answers are held (the first refusal of each cut keeps its epoch): also when the narrow retry made a window,
            // the tile that was refused is not asked again meanwhile.
            let (epoch, freed) = (st.epoch, st.freed_gen);
            if let Some(n) = o.tile {
                st.failed.entry(tile).or_insert(Refused { name: n, epoch, freed });
            }
            if let (Some(n), Some(k)) = (o.narrow, nar_cut) {
                st.failed.entry(k).or_insert(Refused { name: n, epoch, freed });
            }
            if let Some((start, stop, buffer, memory, class, heaps)) = o.made {
                // A window of the same start that did not hold the request is replaced (and dropped, not leaked).
                if st.by_start.contains_key(&start) {
                    Self::drop_window(&mut st, start);
                }
                let last = st.epoch;
                st.by_buffer.insert(buffer.as_raw(), (start, id));
                st.tiles.insert(start, stop);
                st.by_start.insert(start, Win { end: stop, buffer, memory, class, born, dev: o.dev, last, heaps, id });
                st.version += 1;
                if released && class == Class::Writable {
                    self.counts.evicted.fetch_add(1, Ordering::Relaxed);
                    self.counts.released.fetch_add(1, Ordering::Relaxed);
                    Self::drop_window(&mut st, start);
                }
                if PIN {
                    *st.pins.entry(buffer.as_raw()).or_insert(0) += 1;
                }
                return Ok((BufRef { buffer, offset: r.base - start, len: r.len.min(stop - r.base) }, class));
            }
            if let Some(n) = o.other {
                return Err(n);
            }
            return Err(o.tile.or(o.narrow).or(tile_name).unwrap_or(name::IMPORT_FAILED));
        }
    }

    /// One pass at the end of a gfx flip's epoch (`Windows::end_epoch`): `cur` is the epoch recorded from now on and `complete` the
    /// newest epoch every queue has finished. Under pressure (`Pressure::of`) it drops the longest-unused windows that no incomplete
    /// epoch used, at most `EVICT_BYTES_PER_FLIP`, and returns the dropped windows whose epoch is complete: to be freed by `reap`
    /// off the list lock. `lost`: the session stopped; nothing is dropped, nothing is handed out, nothing is freed again.
    pub fn end_pass(&self, cur: u64, complete: Option<u64>, lost: bool) -> Reap {
        // (A stopped session stays stopped: the flag is not cleared by a later pass.)
        if lost {
            self.lost.store(true, Ordering::Release);
        }
        if self.lost.load(Ordering::Acquire) {
            return Reap::default();
        }
        // (A driver call outside the list lock.)
        let report = self.dev.heap_reports();
        let mut st = self.state.lock();
        self.settle(&mut st);
        st.epoch = st.epoch.max(cur);
        if let Some(c) = complete {
            st.done = Some(st.done.map_or(c, |d| d.max(c)));
        }
        let (ep, fg) = (st.epoch, st.freed_gen);
        st.failed.retain(|_, f| f.held(ep, fg));
        let Some(done) = st.done else { return Reap::default() };
        let mask = st.by_start.values().fold(0u32, |m, w| m | w.heaps);
        let live = st.by_start.len() + st.importing.len();
        let mut p = Pressure::of(report.as_ref(), mask, live, self.cap);
        if st.by_start.is_empty() {
            p.unreported = false;
        }
        if p.unreported {
            self.counts.budget_unreported.fetch_add(1, Ordering::Relaxed);
        }
        // What is dropped already will be freed: it is not asked again.
        let pending: u64 = st.dropped.iter().map(|d| d.end - d.start).sum();
        p.bytes = p.bytes.saturating_sub(pending);
        if !p.none() {
            let cands: Vec<Cand> = st.by_start.iter().filter(|(_, w)| w.last <= done && !st.pins.contains_key(&w.buffer.as_raw())).map(|(&start, w)| Cand { start, size: w.end - start, last: w.last, heaps: w.heaps }).collect();
            for start in winlife::pick_cold(cands, &p, winlife::EVICT_BYTES_PER_FLIP) {
                let size = st.by_start[&start].end - start;
                self.counts.evicted.fetch_add(1, Ordering::Relaxed);
                self.counts.evicted_bytes.fetch_add(size, Ordering::Relaxed);
                Self::drop_window(&mut st, start);
            }
        }
        let mut reap = Reap::default();
        // (A pinned window waits for its last pin: a direct walk's submission may still read it.)
        let WinState { dropped, pins, .. } = &mut *st;
        for d in dropped.iter_mut().filter(|d| !d.freeing && d.last <= done && !pins.contains_key(&d.buffer.as_raw())) {
            d.freeing = true;
            reap.items.push((d.buffer, d.memory, d.end - d.start, d.id));
        }
        reap
    }

    /// Frees the windows of `r` (`vkDestroyBuffer`, `vkFreeMemory`), then forgets them, then lets the game's deferred decommits run once.
    /// Not after the session stopped. Never called with the list lock held.
    ///
    /// The frees run off the list lock, so an import may be handed a freed raw handle again and list its window before the lock is
    /// taken here: a window is forgotten by its import number (`Dropped::id`), and its handle's name only while it still names it.
    pub fn reap(&self, r: Reap) {
        let mut gone: Vec<(u64, u64, u64)> = Vec::with_capacity(r.items.len());
        for &(buffer, memory, size, id) in &r.items {
            if self.lost.load(Ordering::Acquire) {
                break;
            }
            self.dev.free(buffer, memory);
            gone.push((buffer.as_raw(), size, id));
        }
        if gone.is_empty() {
            return;
        }
        {
            let mut st = self.state.lock();
            for &(raw, _, id) in &gone {
                if st.by_buffer.get(&raw).is_some_and(|&(_, named)| named == id) {
                    st.by_buffer.remove(&raw);
                }
            }
            st.dropped.retain(|d| !gone.iter().any(|g| g.2 == d.id));
            st.freed_gen += 1;
        }
        self.counts.freed.fetch_add(gone.len() as u64, Ordering::Relaxed);
        self.counts.freed_bytes.fetch_add(gone.iter().map(|g| g.1).sum(), Ordering::Relaxed);
        // The memory manager's deferred decommits (`mem::retry_deferred`) ask `may_cover`: the list is not held here.
        self.map.after_free();
    }
}

impl<D: WinDevice + 'static, M: WinMap + 'static> Windows for HostWindows<D, M> {
    fn window_fragment(&self, r: GuestRange) -> Result<Option<(GuestRange, BufRef)>, &'static str> {
        HostWindows::window_fragment(self, r)
    }

    fn window(&self, r: GuestRange) -> Result<BufRef, &'static str> {
        self.core.window_impl(r)
    }

    fn imported_window(&self, r: GuestRange) -> Option<BufRef> {
        let mut st = self.state.try_lock()?;
        self.core.settle(&mut st);
        let start = st.tiles.holder(r.base, r.base.checked_add(r.len)?)?;
        let epoch = st.epoch;
        let w = st.by_start.get_mut(&start)?;
        if w.class != Class::Writable { return None; }
        w.last = epoch;
        Some(BufRef { buffer: w.buffer, offset: r.base - start, len: r.len })
    }

    fn buffer_size(&self, buffer: vk::Buffer) -> Option<u64> {
        let state = self.state.lock();
        let &(start, id) = state.by_buffer.get(&buffer.as_raw())?;
        // (The window kept at `start` may be a replacement made with another buffer: only the buffer's own window answers.)
        let w = state.by_start.get(&start).filter(|w| w.id == id)?;
        Some(w.end - start)
    }

    fn guest_of(&self, buffer: vk::Buffer) -> Option<u64> {
        self.state.lock().by_buffer.get(&buffer.as_raw()).map(|&(start, _)| start)
    }

    /// The windows that are the game's own pages in place (`Class::Writable`): a copy of read-only pages is the game's memory only while
    /// the pages stay read-only, which a table the device keeps for a while cannot know, so a chain that ends in one is the resolver's
    /// `desc_gpu_unmapped` (a named hole), never a read of a stale copy. Made again only when a window was made or dropped; the device
    /// address of an imported buffer is asked once, when the window is made (`bufferDeviceAddress`; none: no table).
    fn device_runs(&self) -> Option<DeviceRuns> {
        let mut st = self.state.lock();
        if let Some((v, runs)) = &st.table {
            if *v == st.version {
                return Some(DeviceRuns { version: *v + 1, runs: runs.clone() });
            }
        }
        let mut wins = Vec::with_capacity(st.by_start.len());
        for (&start, w) in st.by_start.iter().filter(|(_, w)| w.class == Class::Writable) {
            if w.dev == 0 {
                return None;
            }
            wins.push((start, w.end, w.dev));
        }
        let runs = Arc::new(run_table(wins));
        let v = st.version;
        st.table = Some((v, runs.clone()));
        // (The resolver treats version 0 as "nothing sent": the table's own versions start at 1.)
        Some(DeviceRuns { version: v + 1, runs })
    }

    /// The gfx flip's pass (`HostCore::end_pass`); the windows due are freed on the reaper thread (one channel send), so the flip does
    /// not wait for the driver to unpin pages.
    fn end_epoch(&self, cur: u64, complete: Option<u64>, lost: bool) {
        let r = self.core.end_pass(cur, complete, lost);
        if r.items.is_empty() {
            return;
        }
        let tx = self.reaper.get_or_init(|| {
            let (tx, rx) = mpsc::channel::<Reap>();
            let core = self.core.clone();
            std::thread::Builder::new().name("live-win-reaper".into()).spawn(move || rx.into_iter().for_each(|r| core.reap(r))).ok().map(|_| tx)
        });
        match tx {
            Some(tx) => {
                if let Err(e) = tx.send(r) {
                    self.core.reap(e.0);
                }
            }
            None => self.core.reap(r),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The process's device and memory map
// ---------------------------------------------------------------------------------------------

/// [`WinDevice`] on the process's Vulkan device.
pub struct VkDevice;

impl WinDevice for VkDevice {
    fn min_imported_alignment(&self) -> u64 {
        let c = crate::gpu::vk::ctx();
        let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut host);
        unsafe { c.instance.get_physical_device_properties2(c.pdev, &mut p2) };
        host.min_imported_host_pointer_alignment
    }

    fn import_host_coherent(&self, ptr: u64, size: u64, usage: vk::BufferUsageFlags) -> Result<(vk::Buffer, vk::DeviceMemory, u64), String> {
        crate::gpu::vk::ctx().import_host_coherent(ptr, size, usage)
    }

    fn read_only_copy(&self, size: u64, usage: vk::BufferUsageFlags) -> Result<(vk::Buffer, vk::DeviceMemory, *mut u8), String> {
        crate::gpu::vk::ctx().upload_buffer(size, usage)
    }

    fn buffer_address(&self, buffer: vk::Buffer) -> u64 {
        crate::gpu::vk::ctx().buffer_address(buffer)
    }

    fn max_storage_range(&self) -> u64 {
        u64::from(crate::gpu::vk::ctx().limits.max_storage_buffer_range)
    }

    fn import_heaps(&self, ptr: u64) -> u32 {
        let c = crate::gpu::vk::ctx();
        let Some(ext) = c.ext_host.as_ref() else { return 0 };
        let mut props = vk::MemoryHostPointerPropertiesEXT::default();
        // A lost device is reported (Vulkan spec, Return Codes: "VK_ERROR_DEVICE_LOST The logical or physical device has been lost. See
        // Lost Device."): the result goes through the host-life funnel, and any failure is still "no import heaps" for this caller.
        // SAFETY: the function is the extension's entry point of this device; `ptr` is a host pointer the caller just imported (it is
        // valid), and `props` is a valid output structure.
        let r = lost_code(unsafe { (ext.fp().get_memory_host_pointer_properties_ext)(c.device.handle(), vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT, ptr as *const std::ffi::c_void, &mut props) }, "vkGetMemoryHostPointerPropertiesEXT");
        if r != vk::Result::SUCCESS {
            return 0;
        }
        let hv = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let mut mask = 0u32;
        for t in 0..c.mem_props.memory_type_count as usize {
            let ty = c.mem_props.memory_types[t];
            if props.memory_type_bits >> t & 1 == 1 && ty.property_flags.contains(hv) && (ty.heap_index as usize) < HEAPS {
                mask |= 1 << ty.heap_index;
            }
        }
        mask
    }

    fn heap_reports(&self) -> Option<HeapReport> {
        let c = crate::gpu::vk::ctx();
        if !c.memory_budget {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        // SAFETY: `pdev` is the process's physical device and `p2` chains a valid budget structure (the extension is enabled: `memory_budget`).
        unsafe { c.instance.get_physical_device_memory_properties2(c.pdev, &mut p2) };
        let n = (p2.memory_properties.memory_heap_count as usize).min(HEAPS);
        drop(p2);
        let mut out: HeapReport = [(0, 0); HEAPS];
        for (i, o) in out.iter_mut().enumerate().take(n) {
            *o = (budget.heap_usage[i], budget.heap_budget[i]);
        }
        Some(out)
    }

    fn max_allocations(&self) -> u32 {
        crate::gpu::vk::ctx().limits.max_memory_allocation_count
    }

    fn free(&self, buffer: vk::Buffer, memory: vk::DeviceMemory) {
        let c = crate::gpu::vk::ctx();
        // SAFETY: the caller frees a window only after every queue finished all commands that could refer to it (its epoch is complete),
        // and the handles are the ones the import or the copy returned; freeing mapped memory unmaps it.
        unsafe {
            c.device.destroy_buffer(buffer, None);
            c.device.free_memory(memory, None);
        }
    }
}

/// [`WinMap`] on the process's memory map and section aliases.
pub struct VkMap;

impl WinMap for VkMap {
    /// The run of one class (`importrule`) around `addr` inside [lo, hi): the old core's `mapping_run` (gpu/exec.rs), ported, with the
    /// class of the run and the class of what follows it.
    fn mapping_run(&self, addr: u64, lo: u64, hi: u64) -> Option<(u64, u64, Class, Option<Class>)> {
        let (lo, hi) = crate::mem::same_backing(addr, lo, hi);
        let st = crate::mem::MEM.lock();
        let (start, end, class) = importrule::run_around(&st.vmas, addr, lo, hi)?;
        Some((start, end, class, importrule::class_at(&st.vmas, end)))
    }

    fn next_mapped(&self, start: u64, end: u64) -> Option<u64> {
        importrule::next_mapped(&crate::mem::MEM.lock().vmas, start, end)
    }

    /// Whether the pages of a copy made of [start, end) are still read-only (the memory map is asked under its lock).
    fn still_read_only(&self, start: u64, end: u64) -> bool {
        let st = crate::mem::MEM.lock();
        importrule::run_around(&st.vmas, start, start, end).is_some_and(|(s, e, class)| s == start && e >= end && class == Class::ReadOnly)
    }

    fn section_backed(&self, start: u64) -> bool {
        crate::mem::view_window(start)
    }

    fn sections_on(&self) -> bool {
        crate::sections::on()
    }

    fn alias_slot_for(&self, start: u64, len: u64) -> Option<u8> {
        crate::sections::alias_slot_for(start, len)
    }

    fn bridge_aliases(&self, start: u64, end: u64) -> Option<u8> {
        crate::mem::bridge_aliases(start, end)
    }

    fn alias_offset(&self, slot: u8) -> u64 {
        crate::sections::alias_of(0, slot)
    }

    unsafe fn copy_pages(&self, start: u64, dst: *mut u8, n: usize) {
        // SAFETY: the caller's (see the trait).
        unsafe { std::ptr::copy_nonoverlapping(start as *const u8, dst, n) };
    }

    fn flip_now(&self) -> u64 {
        crate::gpu::frame_now()
    }

    fn after_free(&self) {
        crate::mem::retry_deferred();
    }

    /// The memory manager's questions (`gpu::imports_may_cover`: decommit, alias view release, their retries) are requests to give the
    /// range back: it holds them only while a window pins the pages.
    fn hold_is_release(&self) -> bool {
        true
    }
}

/// The live engine's windows: the game's memory imported in place on the process's device.
pub type VkWindows = HostWindows<VkDevice, VkMap>;

impl VkWindows {
    pub fn new() -> VkWindows {
        HostWindows::with_host(VkDevice, VkMap, &VK_COUNTS)
    }

    /// The live engine's windows (installed by `live::build`); None before the engine is installed.
    pub fn live() -> Option<Arc<VkWindows>> {
        super::LIVE_WINDOWS.get().cloned()
    }
}

impl Default for VkWindows {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod n23kc3_tests {
    use super::*;

    const PAGE: u64 = 0x1000;
    const BASE: u64 = WINDOW;
    static COUNTS: WinCounts = WinCounts::new();

    struct Device {
        imports: Mutex<Vec<(u64, u64)>>,
        align: u64,
    }

    impl WinDevice for Device {
        fn min_imported_alignment(&self) -> u64 { self.align }
        fn import_host_coherent(&self, ptr: u64, size: u64, _: vk::BufferUsageFlags)
            -> Result<(vk::Buffer, vk::DeviceMemory, u64), String> {
            self.imports.lock().push((ptr, size));
            Ok((vk::Buffer::from_raw(ptr), vk::DeviceMemory::from_raw(ptr), ptr))
        }
        fn read_only_copy(&self, _: u64, _: vk::BufferUsageFlags)
            -> Result<(vk::Buffer, vk::DeviceMemory, *mut u8), String> { unreachable!() }
        fn buffer_address(&self, buffer: vk::Buffer) -> u64 { buffer.as_raw() }
        fn max_storage_range(&self) -> u64 { WINDOW }
        fn import_heaps(&self, _: u64) -> u32 { 0 }
        fn heap_reports(&self) -> Option<HeapReport> { None }
        fn max_allocations(&self) -> u32 { 64 }
        fn free(&self, _: vk::Buffer, _: vk::DeviceMemory) {}
    }

    struct Map(Vec<(GuestRange, Class)>);

    impl Map {
        fn class_at(&self, at: u64) -> Option<Class> {
            self.0.iter().find_map(|(span, class)| (span.base <= at && at < span.base + span.len).then_some(*class))
        }
    }

    impl WinMap for Map {
        fn mapping_run(&self, addr: u64, lo: u64, hi: u64) -> Option<(u64, u64, Class, Option<Class>)> {
            self.0.iter().find_map(|(span, class)| {
                let end = span.base + span.len;
                if span.base <= addr && addr < end {
                    let end = end.min(hi);
                    Some((span.base.max(lo), end, *class, self.class_at(end)))
                } else {
                    None
                }
            })
        }
        fn next_mapped(&self, start: u64, end: u64) -> Option<u64> {
            if self.class_at(start).is_some() {
                Some(start)
            } else {
                self.0.iter().find_map(|(span, _)| (start < span.base && span.base < end).then_some(span.base))
            }
        }
        fn still_read_only(&self, _: u64, _: u64) -> bool { unreachable!() }
        fn section_backed(&self, _: u64) -> bool { false }
        fn sections_on(&self) -> bool { false }
        fn alias_slot_for(&self, _: u64, _: u64) -> Option<u8> { unreachable!() }
        fn bridge_aliases(&self, _: u64, _: u64) -> Option<u8> { unreachable!() }
        fn alias_offset(&self, _: u8) -> u64 { unreachable!() }
        unsafe fn copy_pages(&self, _: u64, _: *mut u8, _: usize) { unreachable!() }
        fn flip_now(&self) -> u64 { 0 }
        fn after_free(&self) {}
    }

    fn range(page: u64, count: u64) -> GuestRange {
        GuestRange { base: BASE + page * PAGE, len: count * PAGE }
    }

    #[test]
    fn n23kc3_window_carries_only_the_real_fragment_and_keeps_whole_lookups_strict() {
        let first = range(1, 1);
        let second = range(3, 1);
        let map = Map(vec![(first, Class::Writable), (second, Class::Writable),
            (range(4, 1), Class::ReadOnly), (range(6, 1), Class::Code)]);
        let device = Device { imports: Mutex::default(), align: PAGE };
        let windows = HostWindows::with_host(device, map, &COUNTS);
        let before = super::super::super::images::sparse::host::arena_gap_carried();
        assert_eq!(windows.window(range(0, 4)).err(), Some(hole::ARENA_GAP));
        assert_eq!(windows.window(range(1, 3)).err(), Some(hole::ARENA_GAP));
        assert_eq!(windows.window_fragment(range(2, 1)).unwrap(), None, "entirely in a hole");
        let (served, view) = windows.window_fragment(range(0, 4)).unwrap().unwrap();
        assert_eq!(served, first);
        assert_eq!((view.offset, view.len, windows.guest_of(view.buffer)), (0, PAGE, Some(first.base)));
        assert!(super::super::super::images::sparse::host::arena_gap_carried() >= before + 3);
        assert_eq!(windows.window(first), Ok(view));
        assert_eq!(windows.window_fragment(range(1, 3)).unwrap(), Some((first, view)));
        let (served, view) = windows.window_fragment(range(2, 2)).unwrap().unwrap();
        assert_eq!(served, second);
        assert_eq!((view.offset, view.len, windows.guest_of(view.buffer)), (0, PAGE, Some(second.base)));
        assert_eq!(*windows.device().imports.lock(), [(first.base, PAGE), (second.base, PAGE)]);
        assert_eq!(windows.window_fragment(range(3, 2)), Err(name::IMPORT_MIXED_PROTECTION));
        assert_eq!(windows.window_fragment(range(5, 2)), Err(name::IMPORT_CODE_PAGES));
        assert_eq!(windows.window_fragment(range(0, 0)), Err(HOME_RANGE));
        assert_eq!(windows.window_fragment(GuestRange { base: u64::MAX, len: 2 }), Err(HOME_RANGE));
    }

    #[test]
    fn n23kc3_import_alignment_uses_the_served_end_and_keeps_device_limits() {
        let first = range(0, 2);
        let request_end = range(3, 1).base;
        for align in [PAGE, 2 * PAGE, 4 * PAGE] {
            let device = Device { imports: Mutex::default(), align };
            let windows = HostWindows::with_host(device, Map(vec![(first, Class::Writable)]), &COUNTS);
            let lo = first.base;
            let hi = lo + WINDOW;
            assert_eq!(windows.core.import::<false>(lo, request_end, lo, hi).err(), Some(hole::ARENA_GAP));
            let result = windows.core.import::<true>(lo, request_end, lo, hi);
            if align <= first.len {
                assert_eq!(result.map(|(start, stop, ..)| (start, stop)), Ok((lo, lo + first.len)));
                assert_eq!(*windows.device().imports.lock(), [(lo, first.len)]);
            } else {
                assert_eq!(result.err(), Some(hole::ARENA_GAP));
                assert!(windows.device().imports.lock().is_empty());
            }
        }
    }
}
