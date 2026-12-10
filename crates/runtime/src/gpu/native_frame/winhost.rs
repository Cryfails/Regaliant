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
//! * One import per window, made under the list lock: the lock is held across the import, so two threads that ask for one range make
//!   one import, and the decommit hold (`HostWindows::may_cover`) answers "busy" (true) meanwhile.
//! * A window the device refused is remembered by name (`live_import_failed`, `import_not_coherent`) and answered from there.
//! * Read-only pages are not imported: they are copied once into a buffer of their own (`importrule`), the copy is the game's memory
//!   only while the memory map still shows the pages read-only, and it is made again after they turn writable.
//! * `may_cover` holds the game's decommit while a `Writable` window may cover the range (`VkImportMemoryHostPointerInfoEXT`: the
//!   application must ensure the imported memory range remains valid and accessible for the lifetime of the imported memory object).
//! * The ceilings refuse by name: `WINDOWS_MAX` windows (`live_import_limit`; the driver's allocation count is the limit) and
//!   `VkPhysicalDeviceLimits.maxStorageBufferRange` (a storage binding longer than it is `buffer_over_device_range`, `compute.rs`
//!   `place_capped`, which reads it through `WinDevice::max_storage_range` in the engine).
//!
//! Cost per frame: none added. `window` is the same lookup as before (one list lock and a bounded walk of `LOOKBACK` entries); the
//! import, the copy and the map reads happen once per window made, never per command.

use super::super::compute::GuestRange;
use super::super::importrule::{self, Class};
use super::super::issue::arena::{DevRun, DeviceRuns};
use super::super::issue::seam::{BufRef, hole};
use super::{Windows, name, run_table};
use ash::vk::{self, Handle};
use parking_lot::Mutex;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(test)]
#[path = "winhost_tests.rs"]
mod winhost_tests;

/// Windows are made in tiles of this size (clamped to the mapping): requests near each other share one import.
pub(super) const WINDOW: u64 = 1 << 20;
/// The most windows kept (the driver's allocation count is the limit; a window is never freed in slice 1).
pub(super) const WINDOWS_MAX: usize = 2048;
/// How far back a lookup looks for a window that holds a range.
pub(super) const LOOKBACK: usize = 256;
/// The least alignment of an imported pointer and size: the host's page (the memory map is page-granular), whatever the device
/// reports below it.
pub(super) const HOST_PAGE: u64 = 4096;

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
    /// `buffer_over_device_range`); that lane reads it from the same device (`CsGpu::max_range`), and the tests give both one report.
    #[cfg_attr(not(test), allow(dead_code))]
    fn max_storage_range(&self) -> u64;
}

/// The memory map's answers a window needs.
pub trait WinMap: Send + Sync {
    /// The run of one class around `addr` inside [lo, hi), and the class of what follows it (`importrule::run_around`).
    fn mapping_run(&self, addr: u64, lo: u64, hi: u64) -> Option<(u64, u64, Class, Option<Class>)>;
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
    // (Never freed in slice 1: the memory handle is kept so the import stays alive.)
    _memory: vk::DeviceMemory,
    /// `Writable`: the game's pages imported in place. `ReadOnly`: a copy of pages the CPU cannot write, made once (`importrule`);
    /// it is used while the memory map still shows those pages read-only.
    class: Class,
    /// The flip it was imported at (the fault reports' "since when").
    born: u64,
    /// The device address of the buffer's first byte (asked once, when the window was made; 0: the device gives no buffer an address).
    dev: u64,
}

#[derive(Default)]
struct WinState {
    by_start: BTreeMap<u64, Win>,
    by_buffer: HashMap<u64, u64>,
    bytes: u64,
    /// Windows (start, end) the driver refused to import, with the refusal's name: asked for again, they are answered from here
    /// (a refused import is a driver call that fails, and a command asks for its range again at every dispatch).
    failed: HashMap<(u64, u64), &'static str>,
    /// Grows with every window made or dropped: the run table is made again when it differs (`Windows::device_runs`).
    version: u64,
    /// The run table of `version`.
    table: Option<(u64, Arc<Vec<DevRun>>)>,
}

/// The window rules over a device and a memory map (see the module's text).
pub struct HostWindows<D: WinDevice + 'static, M: WinMap + 'static> {
    dev: D,
    map: M,
    align: u64,
    counts: &'static WinCounts,
    state: Mutex<WinState>,
}

/// The cut of the run [vs, ve) a window of a request ending at `end` may have: the start is the run's own (a multiple of `a`), the
/// end is cut down to a multiple of `a`, and the window must still hold the request. None: `arena_gap`.
pub(super) fn aligned_run(vs: u64, ve: u64, a: u64, end: u64) -> Option<(u64, u64)> {
    // (`%` and not a mask: the rule needs no power of two of the device's report.)
    let stop = ve - ve % a;
    (vs % a == 0 && stop > vs && stop >= end).then_some((vs, stop))
}

impl<D: WinDevice + 'static, M: WinMap + 'static> HostWindows<D, M> {
    pub fn with_host(dev: D, map: M, counts: &'static WinCounts) -> HostWindows<D, M> {
        let align = dev.min_imported_alignment().max(HOST_PAGE);
        HostWindows { dev, map, align, counts, state: Mutex::new(WinState::default()) }
    }

    /// The alignment windows are made with.
    #[cfg(test)]
    pub fn alignment(&self) -> u64 {
        self.align
    }

    /// The device (tests read what it was asked).
    #[cfg(test)]
    pub fn device(&self) -> &D {
        &self.dev
    }

    /// Windows now kept.
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.state.lock().by_start.len()
    }

    /// Makes the window around [base, end): the old core's `import_once` rule (the mapping run clamps it, section-backed memory
    /// imports its alias views), by the class of the run (`importrule`): writable pages are imported in place with a coherent memory
    /// type only; read-only pages are copied once (the driver does not import them); code pages and a range that crosses classes are
    /// refused by name.
    fn import(&self, base: u64, end: u64) -> Result<(u64, u64, vk::Buffer, vk::DeviceMemory, Class), &'static str> {
        let a = self.align;
        let (lo, hi) = (base & !(WINDOW - 1), end.next_multiple_of(WINDOW));
        let (vs, ve, class, next) = self.map.mapping_run(base, lo, hi).ok_or(hole::ARENA_GAP)?;
        let class = match importrule::serve(class, ve, end, next) {
            Ok(class) => class,
            Err(n) => {
                if n == name::IMPORT_CODE_PAGES {
                    self.counts.refused_code.fetch_add(1, Ordering::Relaxed);
                } else if n == name::IMPORT_MIXED_PROTECTION {
                    self.counts.refused_mixed.fetch_add(1, Ordering::Relaxed);
                }
                return Err(n);
            }
        };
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
                    Ok((start, stop, buffer, memory, Class::ReadOnly))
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
                Ok((start, stop, buffer, memory, Class::Writable))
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
        Ok(st.by_start.range(..end).rev().take(LOOKBACK).find(|(_, w)| base < w.end).map(|(&s, w)| (s, w.end, if w.class == Class::Writable { "writable, imported in place" } else { "read-only copy" }, w.born)))
    }

    /// Whether a window (never freed in slice 1) may cover guest [base, base+len): true also while the window list is busy (an import
    /// in progress, or a caller inside the memory manager's lock while `window` holds the list and takes that lock). The game's
    /// decommit of such a range then waits, as under the old core's imports: VK_EXT_external_memory_host,
    /// VkImportMemoryHostPointerInfoEXT: "the application must ensure that the imported memory range remains valid and accessible for
    /// the lifetime of the imported memory object". A copy of read-only pages holds nothing of the game's memory: false over it.
    pub fn may_cover(&self, base: u64, len: u64) -> bool {
        let Some(st) = self.state.try_lock() else { return true };
        let end = base.saturating_add(len);
        st.by_start.range(..end).any(|(_, w)| base < w.end && w.class == Class::Writable)
    }
}

impl<D: WinDevice + 'static, M: WinMap + 'static> Windows for HostWindows<D, M> {
    fn window(&self, r: GuestRange) -> Result<BufRef, &'static str> {
        let end = r.base + r.len;
        let mut st = self.state.lock();
        let mut stale = None;
        if let Some((&start, w)) = st.by_start.range(..=r.base).rev().take(LOOKBACK).find(|(_, w)| w.end >= end) {
            // A copy of read-only pages is the game's memory only while the pages stay read-only.
            if w.class == Class::Writable || self.map.still_read_only(start, w.end) {
                return Ok(BufRef { buffer: w.buffer, offset: r.base - start, len: r.len });
            }
            stale = Some(start);
        }
        if let Some(start) = stale {
            // (The old copy is kept alive, never freed: a command already recorded may still read it.)
            st.by_start.remove(&start);
            st.version += 1;
        }
        if st.by_start.len() >= WINDOWS_MAX {
            return Err(name::IMPORT_LIMIT);
        }
        if let Some(&n) = st.failed.get(&(r.base & !(WINDOW - 1), end.next_multiple_of(WINDOW))) {
            return Err(n);
        }
        let (start, stop, buffer, memory, class) = match self.import(r.base, end) {
            Ok(w) => w,
            Err(n) if n == name::IMPORT_FAILED || n == name::IMPORT_NOT_COHERENT => {
                // The driver's answer for this window: not asked again.
                let key = (r.base & !(WINDOW - 1), end.next_multiple_of(WINDOW));
                return Err(*st.failed.entry(key).or_insert(n));
            }
            Err(n) => return Err(n),
        };
        st.bytes += stop - start;
        st.by_buffer.insert(buffer.as_raw(), start);
        st.by_start.insert(start, Win { end: stop, buffer, _memory: memory, class, born: self.map.flip_now(), dev: self.dev.buffer_address(buffer) });
        st.version += 1;
        Ok(BufRef { buffer, offset: r.base - start, len: r.len })
    }

    fn guest_of(&self, buffer: vk::Buffer) -> Option<u64> {
        self.state.lock().by_buffer.get(&buffer.as_raw()).copied()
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
}

/// The live engine's windows: the game's memory imported in place on the process's device.
pub type VkWindows = HostWindows<VkDevice, VkMap>;

impl VkWindows {
    pub fn new() -> VkWindows {
        HostWindows::with_host(VkDevice, VkMap, &VK_COUNTS)
    }
}

impl Default for VkWindows {
    fn default() -> Self {
        Self::new()
    }
}
