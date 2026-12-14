//! Tests of the window rules (`winhost`) on a fake device and a fake memory map: made-up device reports, no device and no game memory.

use super::super::super::compute::{ComputeId, ComputeObject, ComputeSlotSource, ComputeSlots, CsGpu, Desc, Launch, SeamCompute};
use super::super::super::effects::SparseHost;
use super::super::{LiveArena, Progress};
use super::*;
use std::sync::mpsc;
use std::sync::atomic::{AtomicBool, AtomicU32};
use std::time::Duration;

const BASE: u64 = 0x4_0000_0000;
const MIB: u64 = 1 << 20;
const FAR: u64 = 0x40_0000_0000;

type Imp = (u64, u64, vk::BufferUsageFlags);

#[derive(Default)]
struct FakeDev {
    align: u64,
    max_range: u64,
    next: AtomicU64,
    /// Every import that was made: (pointer, size, usage).
    imports: Mutex<Vec<Imp>>,
    /// Every import that was asked (made or refused).
    attempts: AtomicU64,
    /// Every read-only copy buffer: (size, usage, address of the bytes).
    copies: Mutex<Vec<(u64, vk::BufferUsageFlags, usize)>>,
    /// The error the next imports and copies answer with.
    fail: Mutex<Option<String>>,
    /// The device gives no buffer an address (no `bufferDeviceAddress`).
    zero_address: AtomicBool,
    sleep_ms: AtomicU64,
    /// A test that holds an import open: the import tells it is inside, then waits to be let go.
    inside: Mutex<Option<mpsc::Sender<()>>>,
    release: Mutex<Option<mpsc::Receiver<()>>>,
    /// The heaps `import_heaps` answers (a made-up `memoryTypeBits` mapped to heaps).
    heap_mask: AtomicU32,
    /// The made-up `VkPhysicalDeviceMemoryBudgetPropertiesEXT` (None: no `VK_EXT_memory_budget`).
    report: Mutex<Option<HeapReport>>,
    /// The made-up `maxMemoryAllocationCount`.
    max_alloc: AtomicU32,
    /// Every window freed: (buffer, memory) raw handles, in order.
    freed: Mutex<Vec<(u64, u64)>>,
    /// The thread that freed last (the reaper's, not the caller's).
    free_thread: Mutex<Option<std::thread::ThreadId>>,
    /// Every import that was asked, made or refused: (pointer, size).
    asked: Mutex<Vec<(u64, u64)>>,
    /// Imports of more than this many bytes are refused (0: none are): a driver that refuses a big window and takes a narrow one.
    fail_over: AtomicU64,
    /// A test that holds a free open after the driver took the handles back: the free tells it, then waits to be let go.
    freeing: Mutex<Option<mpsc::Sender<()>>>,
    free_release: Mutex<Option<mpsc::Receiver<()>>>,
}

impl WinDevice for FakeDev {
    fn min_imported_alignment(&self) -> u64 {
        self.align
    }

    fn import_host_coherent(&self, ptr: u64, size: u64, usage: vk::BufferUsageFlags) -> Result<(vk::Buffer, vk::DeviceMemory, u64), String> {
        self.attempts.fetch_add(1, Ordering::SeqCst);
        self.asked.lock().push((ptr, size));
        if let Some(tx) = self.inside.lock().take() {
            let _ = tx.send(());
        }
        // (Taken first: the guard of the scrutinee would be held across the wait and block every other import.)
        let rx = self.release.lock().take();
        if let Some(rx) = rx {
            let _ = rx.recv();
        }
        let ms = self.sleep_ms.load(Ordering::SeqCst);
        if ms > 0 {
            std::thread::sleep(Duration::from_millis(ms));
        }
        if let Some(e) = self.fail.lock().clone() {
            return Err(e);
        }
        let over = self.fail_over.load(Ordering::SeqCst);
        if over > 0 && size > over {
            return Err("vkAllocateMemory: ERROR_OUT_OF_DEVICE_MEMORY".to_string());
        }
        let raw = 0x1000 + self.next.fetch_add(1, Ordering::SeqCst) + 1;
        self.imports.lock().push((ptr, size, usage));
        Ok((vk::Buffer::from_raw(raw), vk::DeviceMemory::from_raw(raw), 0))
    }

    fn read_only_copy(&self, size: u64, usage: vk::BufferUsageFlags) -> Result<(vk::Buffer, vk::DeviceMemory, *mut u8), String> {
        if let Some(e) = self.fail.lock().clone() {
            return Err(e);
        }
        let raw = 0x1000 + self.next.fetch_add(1, Ordering::SeqCst) + 1;
        let bytes: &'static mut [u8] = vec![0u8; size as usize].leak();
        let ptr = bytes.as_mut_ptr();
        self.copies.lock().push((size, usage, ptr as usize));
        Ok((vk::Buffer::from_raw(raw), vk::DeviceMemory::from_raw(raw), ptr))
    }

    fn buffer_address(&self, buffer: vk::Buffer) -> u64 {
        if self.zero_address.load(Ordering::SeqCst) { 0 } else { buffer.as_raw() * 0x1_0000 }
    }

    fn max_storage_range(&self) -> u64 {
        self.max_range
    }

    fn import_heaps(&self, _ptr: u64) -> u32 {
        self.heap_mask.load(Ordering::SeqCst)
    }

    fn heap_reports(&self) -> Option<HeapReport> {
        *self.report.lock()
    }

    fn max_allocations(&self) -> u32 {
        self.max_alloc.load(Ordering::SeqCst)
    }

    fn free(&self, buffer: vk::Buffer, memory: vk::DeviceMemory) {
        self.freed.lock().push((buffer.as_raw(), memory.as_raw()));
        *self.free_thread.lock() = Some(std::thread::current().id());
        if let Some(tx) = self.freeing.lock().take() {
            let _ = tx.send(());
        }
        let rx = self.free_release.lock().take();
        if let Some(rx) = rx {
            let _ = rx.recv();
        }
    }
}

#[derive(Default)]
struct Sec {
    on: bool,
    backed_from: Option<u64>,
    /// Alias views: guest [start, end) is contiguous in this slot.
    slots: Vec<(u64, u64, u8)>,
    bridge: Option<u8>,
    asked: Vec<(u64, u64)>,
    bridged: Vec<(u64, u64)>,
}

#[derive(Default)]
struct FakeMap {
    /// The memory map: a later run wins where two hold an address.
    runs: Mutex<Vec<(u64, u64, Class)>>,
    flip: AtomicU64,
    copied: Mutex<Vec<(u64, usize)>>,
    sec: Mutex<Sec>,
    /// How many times the game's deferred decommits were told to retry.
    after_free: AtomicU64,
    /// `may_cover` is the memory manager's request to give the range back (`WinMap::hold_is_release`): off, it is a probe.
    release: AtomicBool,
}

impl FakeMap {
    fn class_at(&self, at: u64) -> Option<(u64, u64, Class)> {
        self.runs.lock().iter().rev().find(|r| r.0 <= at && at < r.1).copied()
    }
}

impl WinMap for FakeMap {
    fn mapping_run(&self, addr: u64, lo: u64, hi: u64) -> Option<(u64, u64, Class, Option<Class>)> {
        let (s, e, c) = self.class_at(addr)?;
        let end = e.min(hi);
        Some((s.max(lo), end, c, self.class_at(end).map(|r| r.2)))
    }

    fn still_read_only(&self, start: u64, end: u64) -> bool {
        self.class_at(start).is_some_and(|(_, e, c)| c == Class::ReadOnly && e >= end)
    }

    fn section_backed(&self, start: u64) -> bool {
        self.sec.lock().backed_from.is_some_and(|b| start >= b)
    }

    fn sections_on(&self) -> bool {
        self.sec.lock().on
    }

    fn alias_slot_for(&self, start: u64, len: u64) -> Option<u8> {
        let mut s = self.sec.lock();
        s.asked.push((start, start + len));
        s.slots.iter().find(|x| x.0 <= start && start + len <= x.1).map(|x| x.2)
    }

    fn bridge_aliases(&self, start: u64, end: u64) -> Option<u8> {
        let mut s = self.sec.lock();
        s.bridged.push((start, end));
        s.bridge
    }

    fn alias_offset(&self, slot: u8) -> u64 {
        0x1000_0000_0000 * (slot as u64 + 1)
    }

    unsafe fn copy_pages(&self, start: u64, dst: *mut u8, n: usize) {
        for i in 0..n {
            // SAFETY: the caller's: `dst` holds `n` bytes.
            unsafe { dst.add(i).write((start + i as u64) as u8) };
        }
        self.copied.lock().push((start, n));
    }

    fn flip_now(&self) -> u64 {
        self.flip.load(Ordering::SeqCst)
    }

    fn after_free(&self) {
        self.after_free.fetch_add(1, Ordering::SeqCst);
    }

    fn hold_is_release(&self) -> bool {
        self.release.load(Ordering::SeqCst)
    }
}

type Fake = HostWindows<FakeDev, FakeMap>;

/// A fake host with a device that reports alignment `align` and the map's runs.
fn host(align: u64, runs: &[(u64, u64, Class)]) -> Fake {
    let counts: &'static WinCounts = Box::leak(Box::new(WinCounts::new()));
    let dev = FakeDev { align, max_range: u64::MAX, max_alloc: AtomicU32::new(4096), ..Default::default() };
    let map = FakeMap::default();
    *map.runs.lock() = runs.to_vec();
    HostWindows::with_host(dev, map, counts)
}

fn writable() -> Fake {
    host(4096, &[(BASE, BASE + 4096 * MIB, Class::Writable)])
}

fn range(base: u64, len: u64) -> GuestRange {
    GuestRange { base, len }
}

const IMPORT_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw() | vk::BufferUsageFlags::TRANSFER_SRC.as_raw() | vk::BufferUsageFlags::TRANSFER_DST.as_raw() | vk::BufferUsageFlags::INDEX_BUFFER.as_raw() | vk::BufferUsageFlags::INDIRECT_BUFFER.as_raw(),
);
const COPY_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw() | vk::BufferUsageFlags::TRANSFER_SRC.as_raw() | vk::BufferUsageFlags::INDEX_BUFFER.as_raw() | vk::BufferUsageFlags::INDIRECT_BUFFER.as_raw(),
);

#[test]
fn a_second_use_of_a_held_range_makes_no_second_import() {
    let w = writable();
    w.map.flip.store(7, Ordering::SeqCst);
    let a = w.window(range(BASE + 0x1234, 0x100)).unwrap();
    // The first use imports the tile around the range (the 1 MiB tile, cut to the run) and records its flip and device address.
    assert_eq!(*w.dev.imports.lock(), vec![(BASE, MIB, IMPORT_USAGE)]);
    assert_eq!(a.offset, 0x1234);
    assert_eq!(a.len, 0x100);
    let (s, e, class, born) = w.covering(BASE + 0x1234, 0x100).unwrap().map(|(s, e, c, b)| (s, e, c, b)).unwrap();
    assert_eq!((s, e, class, born), (BASE, BASE + MIB, "writable, imported in place", 7));
    let t = w.device_runs().unwrap();
    assert_eq!((t.runs.len(), t.runs[0].start, t.runs[0].end, t.runs[0].dev), (1, BASE, BASE + MIB, a.buffer.as_raw() * 0x1_0000));
    assert_eq!(w.guest_of(a.buffer), Some(BASE));
    // The same range again, and another range of the same window: the same buffer, no second import.
    let b = w.window(range(BASE + 0x1234, 0x100)).unwrap();
    let c = w.window(range(BASE + 0x8_0000, 0x10)).unwrap();
    assert_eq!((b.buffer, b.offset), (a.buffer, 0x1234));
    assert_eq!((c.buffer, c.offset), (a.buffer, 0x8_0000));
    assert_eq!(w.dev.imports.lock().len(), 1);
    assert_eq!(w.dev.attempts.load(Ordering::SeqCst), 1);
    assert_eq!((w.counts.imports.load(Ordering::SeqCst), w.counts.import_bytes.load(Ordering::SeqCst)), (1, MIB));
    // Must change nothing else: a range in another tile is a window of its own.
    let d = w.window(range(BASE + MIB + 0x10, 0x10)).unwrap();
    assert_ne!(d.buffer, a.buffer);
    assert_eq!((d.offset, w.dev.imports.lock().len(), w.len()), (0x10, 2, 2));
}

#[test]
fn a_holder_a_thousand_windows_back_is_found_and_no_range_is_imported_twice() {
    let w = host(4096, &[]);
    // 1000 small windows, each a run of one page.
    for k in 1..=1000u64 {
        w.map.runs.lock().push((BASE + 0x1000 * k, BASE + 0x1000 * (k + 1), Class::Writable));
        w.window(range(BASE + 0x1000 * k, 0x10)).unwrap();
    }
    assert_eq!(w.len(), 1000);
    // The big window (5 MiB), made last but starting before all of them.
    w.map.runs.lock().push((BASE, BASE + 0x50_0000, Class::Writable));
    let big = w.window(range(BASE + 0x500, 0x40_0000)).unwrap();
    assert_eq!(w.len(), 1001);
    assert_eq!(w.dev.imports.lock().len(), 1001);
    // A range only the big window holds, past all 1000 small windows: found (they all start between the big window and the range), no
    // second import. (A look-back of 256 starts did not reach it and imported it again.)
    let held = w.window(range(BASE + 0x40_0010, 0x10)).unwrap();
    assert_eq!((held.buffer, held.offset), (big.buffer, 0x40_0010));
    // A range a small window and the big one both hold: the window that starts last (the small one) answers.
    let small = w.window(range(BASE + 0x20_0010, 0x10)).unwrap();
    assert_ne!(small.buffer, big.buffer);
    assert_eq!(small.offset, 0x10);
    // Must change nothing: no window was made or dropped by the lookups.
    assert_eq!((w.len(), w.dev.imports.lock().len(), w.dropped_len()), (1001, 1001, 0));
}

#[test]
fn two_threads_asking_one_range_make_one_import() {
    let w = writable();
    // The import takes a while: the second asker is inside `window` meanwhile, waiting for the list.
    w.dev.sleep_ms.store(60, Ordering::SeqCst);
    let r = range(BASE + 0x40, 0x40);
    let got: Vec<BufRef> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..4).map(|_| s.spawn(|| w.window(r).unwrap())).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(got.iter().all(|b| b.buffer == got[0].buffer && b.offset == 0x40));
    assert_eq!(w.dev.attempts.load(Ordering::SeqCst), 1);
    assert_eq!(w.dev.imports.lock().len(), 1);
    assert_eq!(w.len(), 1);
}

#[test]
fn the_import_carries_the_five_usage_flags() {
    let w = host(4096, &[(BASE, BASE + MIB, Class::Writable), (BASE + MIB, BASE + 2 * MIB, Class::ReadOnly)]);
    w.window(range(BASE, 0x10)).unwrap();
    w.window(range(BASE + MIB, 0x10)).unwrap();
    // The import: STORAGE, TRANSFER_SRC, TRANSFER_DST, INDEX and INDIRECT; the read-only copy has no TRANSFER_DST (nothing writes it).
    let u = w.dev.imports.lock()[0].2;
    assert_eq!(u, IMPORT_USAGE);
    for f in [vk::BufferUsageFlags::STORAGE_BUFFER, vk::BufferUsageFlags::TRANSFER_SRC, vk::BufferUsageFlags::TRANSFER_DST, vk::BufferUsageFlags::INDEX_BUFFER, vk::BufferUsageFlags::INDIRECT_BUFFER] {
        assert!(u.contains(f));
    }
    let c = w.dev.copies.lock()[0].1;
    assert_eq!(c, COPY_USAGE);
    assert!(!c.contains(vk::BufferUsageFlags::TRANSFER_DST));
    assert_eq!(w.dev.imports.lock().len(), 1);
}

#[test]
fn alignment_of_zero_4096_and_0x10000_rounds_the_window_and_a_short_run_is_arena_gap() {
    // The alignment is the device's report, at least the host page.
    for (report, align) in [(0, 4096), (4096, 4096), (0x10000, 0x10000)] {
        let w = host(report, &[(BASE, BASE + 4 * MIB, Class::Writable)]);
        assert_eq!(w.alignment(), align);
        w.window(range(BASE + 0x123, 0x10)).unwrap();
        let (ptr, size, _) = w.dev.imports.lock()[0];
        assert_eq!((ptr % align, size % align), (0, 0), "report {report:#x}");
    }
    // A run that ends inside an alignment unit is cut down to the unit: [BASE, BASE + 0x18000) is imported as 0x10000 bytes under 0x10000
    // and whole under 4096; a request past the cut is `arena_gap`, and a run shorter than the unit has no window at all.
    for (report, imported, past_cut) in [(0x10000u64, Some(0x10000u64), Some(BASE + 0x17000)), (4096, Some(0x18000), None)] {
        let w = host(report, &[(BASE, BASE + 0x18000, Class::Writable)]);
        assert_eq!(w.window(range(BASE + 0x100, 0x10)).map(|b| b.offset), Ok(0x100));
        assert_eq!(w.dev.imports.lock()[0].1, imported.unwrap());
        if let Some(p) = past_cut {
            assert_eq!(w.window(range(p, 0x10)).err(), Some(hole::ARENA_GAP));
        }
    }
    let w = host(0x10000, &[(BASE, BASE + 0x8000, Class::Writable)]);
    assert_eq!(w.window(range(BASE + 0x100, 0x10)).err(), Some(hole::ARENA_GAP));
    // A run that starts inside an alignment unit is `arena_gap` (the import's pointer would not be a multiple).
    let w = host(0x10000, &[(BASE + 0x1000, BASE + 0x40000, Class::Writable)]);
    assert_eq!(w.window(range(BASE + 0x2000, 0x10)).err(), Some(hole::ARENA_GAP));
    assert_eq!(w.dev.attempts.load(Ordering::SeqCst), 0);
    // Must change nothing: the same run under 4096 is imported from its start.
    let w = host(4096, &[(BASE + 0x1000, BASE + 0x40000, Class::Writable)]);
    assert_eq!(w.window(range(BASE + 0x2000, 0x10)).map(|b| b.offset), Ok(0x1000));
    // The cut as a function: start must be a multiple, the end is cut down, the request must still lie inside, an empty cut is none.
    assert_eq!(aligned_run(0x10000, 0x28000, 0x10000, 0x20000), Some((0x10000, 0x20000)));
    assert_eq!(aligned_run(0x10000, 0x28000, 0x10000, 0x21000), None);
    assert_eq!(aligned_run(0x11000, 0x28000, 0x10000, 0x12000), None);
    assert_eq!(aligned_run(0x10000, 0x18000, 0x10000, 0x10010), None);
    assert_eq!(aligned_run(0x1000, 0x3000, 0x1000, 0x2000), Some((0x1000, 0x3000)));
}

#[test]
fn a_refused_window_is_asked_once_and_answered_by_name_after() {
    // The driver's refusal: the tile and its narrow cut are asked once each, then answered from the hold.
    let w = writable();
    *w.dev.fail.lock() = Some("vkAllocateMemory(import 0x100000): ERROR_OUT_OF_DEVICE_MEMORY".to_string());
    assert_eq!(w.window(range(BASE + 0x10, 0x10)).err(), Some(name::IMPORT_FAILED));
    assert_eq!(w.dev.attempts.load(Ordering::SeqCst), 2);
    // Asked again: answered from the hold, the device is not asked.
    assert_eq!(w.window(range(BASE + 0x10, 0x10)).err(), Some(name::IMPORT_FAILED));
    assert_eq!(w.dev.attempts.load(Ordering::SeqCst), 2);
    // Another range of the same tile: the tile is held, its own narrow cut is asked once (a written range is not given up on, rows
    // 0059 0060), and then held too.
    assert_eq!(w.window(range(BASE + 0x9000, 0x20)).err(), Some(name::IMPORT_FAILED));
    assert_eq!(w.window(range(BASE + 0x9000, 0x20)).err(), Some(name::IMPORT_FAILED));
    assert_eq!(w.dev.attempts.load(Ordering::SeqCst), 3);
    assert_eq!(w.counts.import_fails.load(Ordering::SeqCst), 3);
    // Must change nothing for another tile: it is asked, and imports once the device answers.
    *w.dev.fail.lock() = None;
    assert!(w.window(range(BASE + MIB + 0x10, 0x10)).is_ok());
    assert_eq!(w.dev.attempts.load(Ordering::SeqCst), 4);
    assert_eq!(w.len(), 1);
    // The held ranges stay refused by the same name.
    assert_eq!(w.window(range(BASE + 0x10, 0x10)).err(), Some(name::IMPORT_FAILED));
    assert_eq!(w.dev.attempts.load(Ordering::SeqCst), 4);
    // `import_not_coherent` is a fact of the device's memory types for the pointer: one ask, no narrow retry, any range of the tile.
    let w = writable();
    *w.dev.fail.lock() = Some("import_not_coherent".to_string());
    assert_eq!(w.window(range(BASE + 0x10, 0x10)).err(), Some(name::IMPORT_NOT_COHERENT));
    assert_eq!(w.window(range(BASE + 0x9000, 0x20)).err(), Some(name::IMPORT_NOT_COHERENT));
    assert_eq!(w.dev.attempts.load(Ordering::SeqCst), 1);
    assert_eq!(w.counts.import_fails.load(Ordering::SeqCst), 1);
    *w.dev.fail.lock() = None;
    assert!(w.window(range(BASE + MIB + 0x10, 0x10)).is_ok());
    assert_eq!(w.window(range(BASE + 0x10, 0x10)).err(), Some(name::IMPORT_NOT_COHERENT));
    // Every refusal is counted (the first eight are logged, the rest only counted): ten tiles, each asked as a tile and as a narrow cut.
    let w = writable();
    *w.dev.fail.lock() = Some("refused".to_string());
    for k in 0..10 {
        assert_eq!(w.window(range(BASE + k * MIB, 0x10)).err(), Some(name::IMPORT_FAILED));
    }
    assert_eq!(w.counts.import_fails.load(Ordering::SeqCst), 20);
    // A copy the device cannot make is the same refusal, counted.
    let w = host(4096, &[(BASE, BASE + MIB, Class::ReadOnly)]);
    *w.dev.fail.lock() = Some("no memory".to_string());
    assert_eq!(w.window(range(BASE, 0x10)).err(), Some(name::IMPORT_FAILED));
    assert_eq!(w.counts.import_fails.load(Ordering::SeqCst), 2);
}

#[test]
fn a_range_over_a_class_boundary_or_code_is_refused_by_name_and_counted() {
    let w = host(
        4096,
        &[(BASE, BASE + MIB, Class::Writable), (BASE + MIB, BASE + 2 * MIB, Class::ReadOnly), (BASE + 2 * MIB, BASE + 3 * MIB, Class::Code)],
    );
    // Crossing from writable into read-only pages: no one buffer holds it.
    assert_eq!(w.window(range(BASE + MIB - 0x10, 0x20)).err(), Some(name::IMPORT_MIXED_PROTECTION));
    // Code pages are not given to the device.
    assert_eq!(w.window(range(BASE + 2 * MIB + 0x10, 0x10)).err(), Some(name::IMPORT_CODE_PAGES));
    // Nothing mapped is the hole.
    assert_eq!(w.window(range(BASE + 3 * MIB, 0x10)).err(), Some(hole::ARENA_GAP));
    assert_eq!((w.counts.refused_mixed.load(Ordering::SeqCst), w.counts.refused_code.load(Ordering::SeqCst)), (1, 1));
    assert_eq!(w.dev.attempts.load(Ordering::SeqCst), 0);
    // Must change nothing: a range inside one run is served.
    assert!(w.window(range(BASE + 0x10, 0x10)).is_ok());
    assert_eq!(w.len(), 1);
}

#[test]
fn section_alias_slot_found_narrowed_bridged_and_missing() {
    let run = [(BASE, BASE + 4 * MIB, Class::Writable)];
    let sections = |w: &Fake, on: bool, backed: bool, slots: &[(u64, u64, u8)], bridge: Option<u8>| {
        *w.map.sec.lock() = Sec { on, backed_from: backed.then_some(BASE), slots: slots.to_vec(), bridge, ..Default::default() };
    };
    // The whole window is contiguous in slot 1: it is imported at that slot's alias of the window's start.
    let w = host(4096, &run);
    sections(&w, true, true, &[(BASE, BASE + 4 * MIB, 1)], None);
    w.window(range(BASE + 0x3000, 0x10)).unwrap();
    assert_eq!(first_import(&w), (BASE + 0x2000_0000_0000, MIB));
    // Not contiguous over the window, but over the binding: the window is narrowed to the request (rounded to the alignment).
    let w = host(4096, &run);
    sections(&w, true, true, &[(BASE + 0x2000, BASE + 0x6000, 0)], None);
    let b = w.window(range(BASE + 0x3010, 0x10)).unwrap();
    assert_eq!(first_import(&w), (BASE + 0x3000 + 0x1000_0000_0000, 0x1000));
    assert_eq!(b.offset, 0x10);
    assert_eq!(w.guest_of(b.buffer), Some(BASE + 0x3000));
    assert_eq!(w.sec_asked(), vec![(BASE, BASE + MIB), (BASE + 0x3000, BASE + 0x4000)]);
    // No slot over either, section memory on: aliases are bridged over the narrowed range, and the slot that gives is used.
    let w = host(4096, &run);
    sections(&w, true, true, &[], Some(2));
    w.window(range(BASE + 0x3010, 0x10)).unwrap();
    assert_eq!(w.map.sec.lock().bridged, vec![(BASE + 0x3000, BASE + 0x4000)]);
    assert_eq!(first_import(&w), (BASE + 0x3000 + 0x3000_0000_0000, 0x1000));
    // No slot and no bridge: `arena_gap`, nothing imported.
    let w = host(4096, &run);
    sections(&w, true, true, &[], None);
    assert_eq!(w.window(range(BASE + 0x3010, 0x10)).err(), Some(hole::ARENA_GAP));
    assert_eq!(w.dev.attempts.load(Ordering::SeqCst), 0);
    // A view window with section memory off never bridges (the bridge is for section-backed memory): `arena_gap`, no bridge asked.
    let w = host(4096, &run);
    sections(&w, false, true, &[], Some(2));
    assert_eq!(w.window(range(BASE + 0x3010, 0x10)).err(), Some(hole::ARENA_GAP));
    assert!(w.map.sec.lock().bridged.is_empty());
    // Must change nothing: memory that is not section-backed is imported where it is, with no alias and no slot asked.
    let w = host(4096, &run);
    sections(&w, false, false, &[(BASE, BASE + 4 * MIB, 1)], Some(2));
    w.window(range(BASE + 0x3010, 0x10)).unwrap();
    assert_eq!(first_import(&w), (BASE, MIB));
    assert!(w.map.sec.lock().asked.is_empty());
}

/// The first import's (pointer, size), the list locked once.
fn first_import(w: &Fake) -> (u64, u64) {
    let i = w.dev.imports.lock();
    (i[0].0, i[0].1)
}

impl Fake {
    fn sec_asked(&self) -> Vec<(u64, u64)> {
        self.map.sec.lock().asked.clone()
    }
}

#[test]
fn a_read_only_copy_is_made_once_and_again_after_the_pages_turn_writable() {
    let w = host(4096, &[(BASE, BASE + 4 * MIB, Class::ReadOnly)]);
    let a = w.window(range(BASE + 0x20, 0x10)).unwrap();
    // One copy of the run's tile (not imported), holding the bytes of the pages.
    assert_eq!(w.dev.imports.lock().len(), 0);
    assert_eq!(w.dev.copies.lock().len(), 1);
    let (size, _, at) = w.dev.copies.lock()[0];
    assert_eq!(size, MIB);
    assert_eq!(*w.map.copied.lock(), vec![(BASE, MIB as usize)]);
    // SAFETY: the fake leaked a buffer of `size` bytes at `at`.
    let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, size as usize) };
    assert!(bytes.iter().enumerate().all(|(i, b)| *b == (BASE + i as u64) as u8));
    assert_eq!((w.counts.snapshots.load(Ordering::SeqCst), w.counts.snapshot_bytes.load(Ordering::SeqCst)), (1, MIB));
    // While the pages are read-only the copy is reused.
    for _ in 0..3 {
        assert_eq!(w.window(range(BASE + 0x20, 0x10)).unwrap().buffer, a.buffer);
    }
    assert_eq!(w.dev.copies.lock().len(), 1);
    // A copy is not the game's memory in place: no write-watch run, no device run.
    assert!(w.ranges().is_empty());
    // The pages turn writable: the copy is stale and dropped, the window is made again, now imported in place.
    *w.map.runs.lock() = vec![(BASE, BASE + 4 * MIB, Class::Writable)];
    let b = w.window(range(BASE + 0x20, 0x10)).unwrap();
    assert_ne!(b.buffer, a.buffer);
    assert_eq!(w.dev.copies.lock().len(), 1);
    assert_eq!(w.dev.imports.lock().len(), 1);
    assert_eq!(w.ranges(), vec![(BASE, BASE + MIB)]);
    assert_eq!(w.len(), 1);
}

#[test]
fn the_2049th_window_refuses_import_limit() {
    let w = writable();
    for k in 0..WINDOWS_MAX as u64 {
        w.window(range(BASE + k * MIB, 0x10)).unwrap();
    }
    assert_eq!(w.len(), WINDOWS_MAX);
    assert_eq!(w.window(range(BASE + WINDOWS_MAX as u64 * MIB, 0x10)).err(), Some(name::IMPORT_LIMIT));
    assert_eq!(w.dev.attempts.load(Ordering::SeqCst), WINDOWS_MAX as u64);
    // Must change nothing for what is held: a held range is still answered, and the refusal asks the device nothing.
    assert!(w.window(range(BASE + 0x10, 0x10)).is_ok());
    assert!(w.window(range(BASE + 5 * MIB + 0x10, 0x10)).is_ok());
    assert_eq!(w.window(range(BASE + (WINDOWS_MAX as u64 + 1) * MIB, 0x10)).err(), Some(name::IMPORT_LIMIT));
    assert_eq!(w.dev.attempts.load(Ordering::SeqCst), WINDOWS_MAX as u64);
}

struct NoSlots;

impl ComputeSlotSource for NoSlots {
    fn slots(&self, _id: &ComputeId) -> Result<ComputeSlots, &'static str> {
        Err("store_miss")
    }
}

struct NoProgress;

impl Progress for NoProgress {
    fn done(&self, _slot: usize) -> u64 {
        0
    }
}

/// A compute lane on the device the windows were made on: its ceiling is read as `VkGpu::max_range` reads it, through
/// `device_max_range` on the window seam's device.
struct MaxGpu(Arc<Fake>);

impl CsGpu for MaxGpu {
    fn storage_align(&self) -> u64 {
        256
    }
    fn max_range(&self) -> u64 {
        super::super::super::compute::device_max_range(self.0.device())
    }
    fn upload(&mut self, _cb: vk::CommandBuffer, _words: &[u32]) -> Result<(vk::Buffer, u64), &'static str> {
        Err("fake")
    }
    fn dispatch(&mut self, _cb: vk::CommandBuffer, _object: &ComputeObject, _descs: &[Desc], _launch: Launch) -> Result<(), &'static str> {
        Err("fake")
    }
    #[cfg(feature = "loop-watchdog")]
    fn watchdog(&mut self) -> Result<vk::Buffer, &'static str> {
        Err("fake")
    }
    fn reset(&mut self) {}
}

/// A windows host over 4 GiB of writable memory on a device that reports `max` as `maxStorageBufferRange`, and the compute lane
/// reading its ceiling from that device.
fn max_host(max: u64) -> (Arc<Fake>, SeamCompute, LiveArena) {
    let mut dev = FakeDev { align: 4096, max_range: max, max_alloc: AtomicU32::new(4096), ..Default::default() };
    dev.next = AtomicU64::new(0);
    let counts: &'static WinCounts = Box::leak(Box::new(WinCounts::new()));
    let map = FakeMap::default();
    *map.runs.lock() = vec![(BASE, BASE + 4096 * MIB, Class::Writable)];
    let w = Arc::new(HostWindows::with_host(dev, map, counts));
    let arena = LiveArena::new(Arc::new(SparseHost::default()), w.clone(), Arc::new(NoProgress));
    let c = SeamCompute::new(Arc::new(NoSlots), Box::new(MaxGpu(w.clone())));
    (w, c, arena)
}

#[test]
fn a_range_over_max_storage_range_refuses() {
    // Every report shape: none (0), the smallest, a page, the u32 ceiling Vulkan limits are made of, and a made-up wide one.
    for max in [0u64, 1, 0x1000, 1 << 28, u64::from(u32::MAX)] {
        let (w, c, arena) = max_host(max);
        // The compute lane's ceiling is the report, as the window seam gives it (must change nothing: no scaling, no clamp).
        assert_eq!(super::super::super::compute::device_max_range(w.device()), max);
        // One byte over: refused by name, and no window was made for it.
        assert_eq!(c.place(&arena, GuestRange { base: BASE, len: max + 1 }, true).err().unwrap().hole, "buffer_over_device_range");
        assert_eq!(w.device().attempts.load(Ordering::SeqCst), 0);
        if max == 0 {
            // A zero-length range is empty whatever the ceiling is: no window either.
            let p = c.place(&arena, GuestRange { base: BASE, len: 0 }, true).ok().unwrap();
            assert!(p.buf.is_none());
            assert_eq!(w.device().attempts.load(Ordering::SeqCst), 0);
            continue;
        }
        // Must change nothing: exactly the ceiling is placed in a window over the game's memory.
        let p = c.place(&arena, GuestRange { base: BASE, len: max }, true).ok().unwrap();
        assert_eq!(p.range, GuestRange { base: BASE, len: max });
        assert!(p.buf.is_some());
        assert_eq!(w.device().imports.lock().len(), 1);
    }
}

#[test]
fn an_address_binding_does_not_take_the_storage_descriptor_limit() {
    let (_w, c, arena) = max_host(0x1000);
    let r = GuestRange { base: BASE + 4, len: 0x1000 };
    let b = c.place(&arena, r, false).ok().unwrap();
    assert_eq!(b.range, r);
    assert_eq!(b.bias, 0);
    assert_eq!(c.place(&arena, r, true).err().unwrap().hole, "buffer_over_device_range");
}

#[test]
fn windows_may_cover_is_true_while_importing_true_over_a_writable_window_and_false_over_a_copy() {
    // No window: free to decommit. No live engine installed in a unit test: false.
    let w = host(4096, &[(BASE, BASE + MIB, Class::Writable), (BASE + MIB, BASE + 2 * MIB, Class::ReadOnly)]);
    assert!(!w.may_cover(BASE, 0x1000));
    assert!(!super::super::windows_may_cover(BASE, 0x1000));
    let w = Arc::new(w);
    // An import in progress: the tile it is made in (listed before the memory map is read) may be covered, so the game's decommit of it
    // waits; the list is not held, so the probe answers and another range is free to decommit.
    let (inside_tx, inside_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    *w.dev.inside.lock() = Some(inside_tx);
    *w.dev.release.lock() = Some(release_rx);
    let h = {
        let w = w.clone();
        std::thread::spawn(move || w.window(range(BASE + 0x10, 0x10)).unwrap())
    };
    inside_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(w.may_cover(BASE, 1));
    assert!(w.may_cover(BASE + MIB - 1, 0x10));
    assert!(!w.may_cover(FAR, 0x1000));
    assert!(!w.may_cover(BASE + 0x500_0000, 1));
    assert_eq!(w.covering(BASE, 1), Ok(None));
    release_tx.send(()).unwrap();
    h.join().unwrap();
    // Over the writable window (the imported pages must stay valid): true, also for a range that only touches its edge page.
    assert!(w.may_cover(BASE, 1));
    assert!(w.may_cover(BASE + MIB - 1, 0x10));
    assert!(w.may_cover(BASE - 0x1000, 0x2000));
    // Past it, or before it: false.
    assert!(!w.may_cover(BASE + MIB, 0x1000));
    assert!(!w.may_cover(BASE - 0x2000, 0x1000));
    assert!(!w.may_cover(FAR, 0x1000));
    // Over a copy of read-only pages: false (the copy holds none of the game's pages).
    w.window(range(BASE + MIB + 0x10, 0x10)).unwrap();
    assert!(!w.may_cover(BASE + MIB, 0x1000));
    assert_eq!(w.covering(BASE + MIB, 0x10).unwrap().map(|c| c.2), Some("read-only copy"));
    assert!(w.may_cover(BASE, 1));
}

/// The game's request to give a range back retires the writable window over it at once (it leaves the lookup and the table), the hold
/// stays until the window's epoch is complete and it is freed, and then the game's decommit is told to run.
#[test]
fn a_release_request_retires_the_window_and_only_its_free_ends_the_hold() {
    let w = host(4096, &[(BASE, BASE + 4 * MIB, Class::Writable)]);
    w.map.release.store(true, Ordering::SeqCst);
    w.end_pass(1, None, false);
    let a = w.window(range(BASE + 0x10, 0x10)).unwrap();
    let kept = w.window(range(BASE + 2 * MIB + 0x10, 0x10)).unwrap();
    assert_eq!(w.len(), 2);
    // A decommit of one page of the first window: held, and the window is out of the lookup, still named and counted until freed.
    assert!(w.may_cover(BASE + 0x2000, 0x1000));
    assert_eq!((w.len(), w.dropped_len(), w.counts.released.load(Ordering::SeqCst)), (1, 1, 1));
    assert_eq!(w.guest_of(a.buffer), Some(BASE));
    // Its epoch (1) is not complete: nothing is freed, the hold stays; asking again retires nothing more.
    assert_eq!(w.end_pass(2, None, false).len(), 0);
    assert!(w.may_cover(BASE + 0x2000, 0x1000));
    assert_eq!((w.dev.freed.lock().len(), w.counts.released.load(Ordering::SeqCst)), (0, 1));
    // Complete: freed (after the pass, off the list lock), the hold ends and the game's decommits are told to retry.
    let r = w.end_pass(3, Some(1), false);
    assert_eq!(r.len(), 1);
    w.reap(r);
    assert!(!w.may_cover(BASE + 0x2000, 0x1000));
    assert_eq!((w.map.after_free.load(Ordering::SeqCst), w.guest_of(a.buffer)), (1, None));
    // Must change nothing for a window the range does not touch: found again, no second import for it.
    assert_eq!(w.window(range(BASE + 2 * MIB + 0x20, 0x10)).unwrap().buffer, kept.buffer);
    // The range asked again is a new import (the map says what the pages are now).
    let b = w.window(range(BASE + 0x10, 0x10)).unwrap();
    assert_ne!(b.buffer, a.buffer);
    assert_eq!(w.dev.imports.lock().len(), 3);
}

/// Negative controls: a probe (the map does not call the question a release) and a range over a copy of read-only pages retire nothing.
#[test]
fn a_probe_or_a_range_over_a_copy_retires_no_window() {
    let w = host(4096, &[(BASE, BASE + MIB, Class::Writable), (BASE + MIB, BASE + 2 * MIB, Class::ReadOnly)]);
    w.window(range(BASE + 0x10, 0x10)).unwrap();
    w.window(range(BASE + MIB + 0x10, 0x10)).unwrap();
    assert!(w.may_cover(BASE, 0x1000));
    assert_eq!((w.len(), w.dropped_len(), w.counts.released.load(Ordering::SeqCst)), (2, 0, 0));
    w.map.release.store(true, Ordering::SeqCst);
    assert!(!w.may_cover(BASE + MIB, 0x1000));
    assert_eq!((w.len(), w.dropped_len(), w.counts.released.load(Ordering::SeqCst)), (2, 0, 0));
    // Past the window: free to release, and the window stays.
    assert!(!w.may_cover(BASE + 3 * MIB, 0x1000));
    assert_eq!((w.len(), w.counts.released.load(Ordering::SeqCst)), (2, 0));
}

/// An import in progress when the game asks to give the range back: the command that asked for it is served, the window is dropped as
/// it is made, and a window imported after the request is not retired by it.
#[test]
fn a_request_during_an_import_drops_the_window_as_it_is_made_and_a_later_one_is_kept() {
    let w = host(4096, &[(BASE, BASE + 4 * MIB, Class::Writable)]);
    w.map.release.store(true, Ordering::SeqCst);
    let w = Arc::new(w);
    let (inside_tx, inside_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    *w.dev.inside.lock() = Some(inside_tx);
    *w.dev.release.lock() = Some(release_rx);
    let h = {
        let w = w.clone();
        std::thread::spawn(move || w.window(range(BASE + 0x10, 0x10)).unwrap())
    };
    inside_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(w.may_cover(BASE, 0x1000));
    release_tx.send(()).unwrap();
    let served = h.join().unwrap();
    assert_eq!((w.len(), w.dropped_len(), w.guest_of(served.buffer)), (0, 1, Some(BASE)));
    assert!(w.may_cover(BASE, 0x1000));
    // Nothing remembers the request once the import ended: the next window is kept.
    let next = w.window(range(BASE + 0x10, 0x10)).unwrap();
    assert_ne!(next.buffer, served.buffer);
    assert_eq!((w.len(), w.dropped_len()), (1, 1));
    assert_eq!(w.window(range(BASE + 0x20, 0x10)).unwrap().buffer, next.buffer);
}

#[test]
fn a_queued_release_during_import_must_still_see_the_inflight_ticket() {
    let w = host(4096, &[(BASE, BASE + 4 * MIB, Class::Writable)]);
    w.map.release.store(true, Ordering::SeqCst);
    let w = Arc::new(w);
    let (inside_tx, inside_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    *w.dev.inside.lock() = Some(inside_tx);
    *w.dev.release.lock() = Some(release_rx);
    let h = {
        let w = w.clone();
        std::thread::spawn(move || w.window(range(BASE + 0x10, 0x10)).unwrap())
    };
    inside_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    // Make the release take the queued path while the driver owns the import.
    let guard = w.state.lock();
    assert!(w.may_cover(BASE, 0x1000));
    assert_eq!(w.counts.release_late.load(Ordering::SeqCst), 1);
    drop(guard);
    release_tx.send(()).unwrap();
    let served = h.join().unwrap();
    assert_eq!((w.len(), w.dropped_len(), w.guest_of(served.buffer)), (0, 1, Some(BASE)));
    assert!(w.may_cover(BASE, 0x1000));
    // Nothing remembers the request once the import ended: the next window is kept.
    let next = w.window(range(BASE + 0x10, 0x10)).unwrap();
    assert_ne!(next.buffer, served.buffer);
    assert_eq!((w.len(), w.dropped_len()), (1, 1));
    assert_eq!(w.window(range(BASE + 0x20, 0x10)).unwrap().buffer, next.buffer);
}

/// The list is busy when the game asks (the question never waits for it): the request is kept and the next lookup retires the window.
#[test]
fn a_request_that_found_the_list_busy_is_settled_by_the_next_lookup() {
    let w = host(4096, &[(BASE, BASE + 4 * MIB, Class::Writable)]);
    w.map.release.store(true, Ordering::SeqCst);
    let old = w.window(range(BASE + 0x10, 0x10)).unwrap();
    let held = w.state.lock();
    assert!(w.may_cover(BASE, 0x1000), "busy: held, without waiting");
    drop(held);
    assert_eq!((w.len(), w.counts.release_late.load(Ordering::SeqCst)), (1, 1));
    let new = w.window(range(BASE + 0x10, 0x10)).unwrap();
    assert_ne!(new.buffer, old.buffer);
    assert_eq!((w.len(), w.dropped_len(), w.counts.released.load(Ordering::SeqCst)), (1, 1, 1));
    // The request is spent: the new window is found by the next lookup.
    assert_eq!(w.window(range(BASE + 0x20, 0x10)).unwrap().buffer, new.buffer);
    // A busy list with the map's question a probe leaves nothing to settle.
    let p = host(4096, &[(BASE, BASE + MIB, Class::Writable)]);
    let first = p.window(range(BASE + 0x10, 0x10)).unwrap();
    let held = p.state.lock();
    assert!(p.may_cover(BASE, 1));
    drop(held);
    assert_eq!(p.window(range(BASE + 0x20, 0x10)).unwrap().buffer, first.buffer);
}

#[test]
fn the_run_table_follows_the_windows_and_a_zero_address_gives_none() {
    let w = host(4096, &[(BASE, BASE + 4 * MIB, Class::Writable), (BASE + 8 * MIB, BASE + 9 * MIB, Class::ReadOnly)]);
    // No window: an empty table (a version the resolver treats as sent).
    let t0 = w.device_runs().unwrap();
    assert!(t0.runs.is_empty());
    let a = w.window(range(BASE + 0x10, 0x10)).unwrap();
    let t1 = w.device_runs().unwrap();
    assert!(t1.version > t0.version);
    assert_eq!(t1.runs.iter().map(|r| (r.start, r.end, r.dev)).collect::<Vec<_>>(), vec![(BASE, BASE + MIB, a.buffer.as_raw() * 0x1_0000)]);
    // Nothing made or dropped: the same table, the same version.
    let t1b = w.device_runs().unwrap();
    assert_eq!(t1b.version, t1.version);
    assert!(Arc::ptr_eq(&t1b.runs, &t1.runs));
    // A second window is a second piece, sorted, with its own device address; the table has a newer version.
    let b = w.window(range(BASE + 2 * MIB + 0x10, 0x10)).unwrap();
    let t2 = w.device_runs().unwrap();
    assert!(t2.version > t1.version);
    assert_eq!(
        t2.runs.iter().map(|r| (r.start, r.end, r.dev)).collect::<Vec<_>>(),
        vec![(BASE, BASE + MIB, a.buffer.as_raw() * 0x1_0000), (BASE + 2 * MIB, BASE + 3 * MIB, b.buffer.as_raw() * 0x1_0000)]
    );
    // The windows are found by buffer, and the write-watch runs are the same pieces.
    assert_eq!((w.guest_of(a.buffer), w.guest_of(b.buffer)), (Some(BASE), Some(BASE + 2 * MIB)));
    assert_eq!(w.ranges(), vec![(BASE, BASE + MIB), (BASE + 2 * MIB, BASE + 3 * MIB)]);
    // A copy of read-only pages is a window, but not a piece of the table.
    let c = w.window(range(BASE + 8 * MIB + 0x10, 0x10)).unwrap();
    assert_eq!(w.guest_of(c.buffer), Some(BASE + 8 * MIB));
    let t3 = w.device_runs().unwrap();
    assert_eq!(t3.runs.len(), 2);
    assert_eq!(w.ranges().len(), 2);
    // A device that gives no buffer an address: no table at all (the commands that need the resolver are refused by name).
    let w = writable();
    w.dev.zero_address.store(true, Ordering::SeqCst);
    w.window(range(BASE + 0x10, 0x10)).unwrap();
    assert!(w.device_runs().is_none());
}

/// A direct walk's pin keeps a dropped window from the reaper until its last pin is let go; an unpinned window beside it is freed as
/// before.
#[test]
fn a_pinned_window_is_freed_only_after_its_last_pin_is_dropped() {
    let w = host(4096, &[(BASE, BASE + 4 * MIB, Class::Writable), (BASE + 8 * MIB, BASE + 9 * MIB, Class::ReadOnly)]);
    w.map.release.store(true, Ordering::SeqCst);
    w.end_pass(1, None, false);
    let (buffer, offset, in_place, pin) = w.pin_home(BASE + 0x10, 0x10).unwrap();
    assert_eq!((offset, in_place, w.pins(buffer), w.guest_of(buffer)), (0x10, true, 1, Some(BASE)));
    // A second pin of the same window is one more hold on the same buffer; a copy of read-only pages is not in place.
    let (again, _, _, pin2) = w.pin_home(BASE + 0x800, 0x10).unwrap();
    assert_eq!((again, w.pins(buffer), w.dev.imports.lock().len()), (buffer, 2, 1));
    let (copy, _, copy_in_place, copy_pin) = w.pin_home(BASE + 8 * MIB + 0x10, 0x10).unwrap();
    assert!(!copy_in_place);
    drop(copy_pin);
    assert_eq!(w.pins(copy), 0);
    let free = w.window(range(BASE + 2 * MIB + 0x10, 0x10)).unwrap();
    // The game gives both writable ranges back: both leave the lookup, the pinned one still holds its pages.
    assert!(w.may_cover(BASE + 0x2000, 0x1000));
    assert!(w.may_cover(BASE + 2 * MIB, 0x1000));
    assert_eq!(w.dropped_len(), 2);
    // Their epoch is complete: only the unpinned one is handed to the reaper.
    let r = w.end_pass(3, Some(1), false);
    assert_eq!(r.len(), 1);
    w.reap(r);
    assert_eq!(*w.dev.freed.lock(), vec![(free.buffer.as_raw(), free.buffer.as_raw())]);
    assert!(w.may_cover(BASE + 0x2000, 0x1000));
    // One pin left: nothing more is freed.
    drop(pin);
    assert_eq!(w.end_pass(4, Some(1), false).len(), 0);
    // The last pin let go: freed at the next pass, and the hold on the game's pages ends.
    drop(pin2);
    let r = w.end_pass(5, Some(1), false);
    assert_eq!(r.len(), 1);
    w.reap(r);
    assert_eq!((w.pins(buffer), w.guest_of(buffer), w.dev.freed.lock().len()), (0, None, 2));
    assert!(!w.may_cover(BASE + 0x2000, 0x1000));
}

#[test]
fn a_pin_tracks_its_allocation_when_the_driver_reuses_a_freed_handle() {
    let w = host(4096, &[(BASE, BASE + 4 * MIB, Class::Writable)]);
    w.map.release.store(true, Ordering::SeqCst);
    w.end_pass(1, None, false);
    let (first, _, _, keep) = w.pin_home(BASE + 0x180, 0x10).unwrap();
    assert!(w.may_cover(BASE + 0x1000, 0x1000));
    assert_eq!(w.end_pass(2, Some(1), false).len(), 0);
    assert_eq!(w.guest_of(first), Some(BASE));
    drop(keep);
    let ready = w.end_pass(3, Some(2), false);
    assert_eq!(ready.len(), 1);
    w.reap(ready);
    w.dev.next.store(0, Ordering::SeqCst);
    let other = BASE + 2 * MIB;
    let (reused, offset, _, next) = w.pin_home(other + 0x20, 0x10).unwrap();
    assert_eq!((reused, offset, w.pins(reused), w.guest_of(reused)), (first, 0x20, 1, Some(other)));
    let regular = w.window(range(other + 0x80, 0x20)).unwrap();
    assert_eq!((regular.buffer, w.pins(reused)), (reused, 1));
    drop(next);
    assert_eq!(w.pins(reused), 0);
}

#[test]
fn a_pin_is_refused_by_name_and_takes_nothing() {
    let w = writable();
    assert_eq!(w.pin_home(BASE, 0).err(), Some(HOME_RANGE));
    assert_eq!(w.pin_home(u64::MAX - 4, 0x10).err(), Some(HOME_RANGE));
    assert_eq!(w.pin_home(FAR, 0x10).err(), Some(hole::ARENA_GAP));
    assert_eq!((w.len(), w.dev.imports.lock().len()), (0, 0));
    w.end_pass(1, None, true);
    assert_eq!(w.pin_home(BASE + 0x10, 0x10).err(), Some(HOME_LOST));
    assert_eq!(w.dev.imports.lock().len(), 0);
}

/// Reaps `r` on another thread and runs `between` once the driver has taken the handles back and before the reaper forgets them (the
/// gap a driver that reuses a freed handle at once can hand it to an import in).
fn reap_with_gap<T>(w: &Fake, r: Reap, between: impl FnOnce() -> T) -> T {
    let (freeing_tx, freeing_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel();
    *w.dev.freeing.lock() = Some(freeing_tx);
    *w.dev.free_release.lock() = Some(go_rx);
    std::thread::scope(|s| {
        let reaper = s.spawn(move || w.reap(r));
        freeing_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        let out = between();
        go_tx.send(()).unwrap();
        reaper.join().unwrap();
        out
    })
}

/// A window given back at epoch 1 and handed to the reaper: (the host, the window's view, the reap).
fn reaped_window() -> (Fake, BufRef, Reap) {
    let w = host(4096, &[(BASE, BASE + 4 * MIB, Class::Writable)]);
    w.map.release.store(true, Ordering::SeqCst);
    w.end_pass(1, None, false);
    let old = w.window(range(BASE + 0x10, 0x10)).unwrap();
    assert!(w.may_cover(BASE, 0x1000));
    let r = w.end_pass(2, Some(1), false);
    assert_eq!(r.len(), 1);
    (w, old, r)
}

/// The driver hands the freed raw handle to an import made before the reaper forgets the freed window: the reaper forgets only the
/// window it freed (by its import number), the new window stays named and sized, and its own release and pass free it.
#[test]
fn a_reap_forgets_only_the_window_it_freed_when_the_driver_reuses_the_handle_first() {
    let (w, old, r) = reaped_window();
    let other = BASE + 2 * MIB;
    let new = reap_with_gap(&w, r, || {
        w.dev.next.store(0, Ordering::SeqCst);
        w.window(range(other + 0x20, 0x10)).unwrap()
    });
    assert_eq!((new.buffer, new.offset), (old.buffer, 0x20));
    // The freed window is forgotten (control); the one made with its handle is not.
    assert_eq!((w.len(), w.dropped_len(), w.dev.freed.lock().len()), (1, 0, 1));
    assert_eq!((w.guest_of(new.buffer), w.buffer_size(new.buffer)), (Some(other), Some(MIB)));
    assert!(w.may_cover(other, 0x1000));
    let r = w.end_pass(3, Some(2), false);
    assert_eq!(r.len(), 1);
    w.reap(r);
    assert_eq!((w.guest_of(new.buffer), w.buffer_size(new.buffer), w.dropped_len()), (None, None, 0));
    assert_eq!(*w.dev.freed.lock(), vec![(old.buffer.as_raw(), old.buffer.as_raw()); 2]);
    assert!(!w.may_cover(other, 0x1000));
}

/// The window made with the reused handle is also given back before the reaper forgets the freed one: it stays dropped and counted
/// over the game's pages (the decommit waits) until its own pass frees it, never forgotten unfreed with the other.
#[test]
fn a_window_given_back_with_a_reused_handle_stays_held_until_its_own_free() {
    let (w, old, r) = reaped_window();
    let other = BASE + 2 * MIB;
    let new = reap_with_gap(&w, r, || {
        w.dev.next.store(0, Ordering::SeqCst);
        let new = w.window(range(other + 0x20, 0x10)).unwrap();
        assert!(w.may_cover(other, 0x1000));
        new
    });
    assert_eq!(new.buffer, old.buffer);
    assert_eq!((w.len(), w.dropped_len(), w.guest_of(new.buffer), w.dev.freed.lock().len()), (0, 1, Some(other), 1));
    assert!(w.may_cover(other, 0x1000));
    let r = w.end_pass(3, Some(2), false);
    assert_eq!(r.len(), 1);
    w.reap(r);
    assert_eq!((w.dropped_len(), w.guest_of(new.buffer), w.dev.freed.lock().len()), (0, None, 2));
    assert!(!w.may_cover(other, 0x1000));
}

#[path = "live/winlife_tests.rs"]
mod winlife_tests;
