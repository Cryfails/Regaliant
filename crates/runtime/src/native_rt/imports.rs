//! Alone mode's guest memory imported into the executor's device (NATIVE-DESIGN.md 7k, the fast
//! form of the coherence model): the write-back gather stores the GPU's dwords straight into
//! guest memory through these imports (`native::exec::WbGather::table`), and the mirror's copies
//! of guest memory read it through them (`Exec::copy_imports`), both in the GPU's order, so no
//! CPU thread has to wait for the GPU between a write-back and a copy.
//!
//! Windows of 4 MiB clipped to the guest mapping run there, made
//! on demand from the executor's thread (`ask`: the gather's ring records, the uploads), dropped
//! when their memory's mapping changes (`remapped`, from main's remap notice through
//! `ww::host_written`) and freed once the executor's GPU has passed the work that may use them.

use ::native::exec::WB_TABLE_BLOCK as BLOCK;
use ::native::gpu::{Buffer, Gpu};
use parking_lot::Mutex;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};

/// Import windows: 4 MiB, clipped to the mapping run. (16 MiB, main's size, pinned 3.75 GB of
/// guest memory at the gate, much of it never used, and took ~1 GB more of the PC's free memory
/// than the same run without imports: the memory guard stopped it, run -175843.)
const WINDOW: u64 = 4 << 20;
/// An import is not made within `SETTLE_MS` of a title's unmap just past either of its ends (within
/// `SETTLE_PAD`): the device was lost three times by a GPU write into the last page of a 512 KiB
/// import made ~10 ms after the title unmapped the memory just past it at a teleport, the write the
/// first through the new import (runs -211308, -211559, -003339; NATIVE-FINDINGS.md). (Over the
/// window too and for 2 s, ~166,000 imports were put off by the Doran arrival and the transitions
/// were ~7-10% slower, run -004259.)
const SETTLE_MS: u64 = 500;
const SETTLE_PAD: u64 = 64 << 10;

/// `DS_NATIVE_IMPORT_TABLE_NOW=1`: a new import's table entries written at once (`Imports::entries`).
fn table_now() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_IMPORT_TABLE_NOW").ok().as_deref() == Some("1"))
}

/// Live imports at most: the driver's memory allocations are ~4,096 in all on Windows, and the
/// executor's images and buffers take their share.
const MAX_LIVE: usize = 2500;

static ON: AtomicBool = AtomicBool::new(false);
/// Guest addresses whose windows are wanted imported (blocks, deduplicated as they come).
static ASKS: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// Guest ranges whose mappings changed since the last service.
static DROPS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// The ranges of the live imports and of those dropped but not yet freed, for main's memory manager
/// on the title's threads (`may_cover`).
static LIVE: Mutex<BTreeMap<u64, u64>> = Mutex::new(BTreeMap::new());
/// The last 256 mapping changes over live imports (`remapped`): when, the changed range and the
/// import's, for a lost device's report (`Imports::which`).
static RECENT: Mutex<std::collections::VecDeque<(std::time::Instant, u64, u64, u64, u64)>> = Mutex::new(std::collections::VecDeque::new());
static GRAVES: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// The last imports freed: device range, guest range, the executor's flip then (`Imports::which`,
/// for a lost device's faulting address).
static FREED: Mutex<std::collections::VecDeque<(u64, u64, u64, u64, u64)>> = Mutex::new(std::collections::VecDeque::new());

/// Flips a dropped import is kept after the GPU has passed the work submitted when it was dropped:
/// the device was lost in ~9 of ~35 gate runs, each as imports were dropped (a GPU write above the
/// mirror's addresses), and in none of 4 with dropped imports never freed
/// (`DS_NATIVE_ALONE_KEEP_GRAVES=1`, runs -055023, -055333, -055641, -055951): some work still uses a
/// dropped import after that value, not yet found (NATIVE-FINDINGS.md).
const GRAVE_FLIPS: u64 = 4;

/// Whether an import of the executor's, live or dropped and not yet freed, may cover [base, base +
/// len) (true when that cannot be told without waiting): main's memory manager defers a decommit
/// under one until it is freed (`mem::retry_deferred`), as under its own imports. An import's host
/// memory must stay valid while the GPU may use it: the gather stored the GPU's dwords into an
/// import whose memory the title had just decommitted, and the device was lost in four gate runs,
/// each at imports dropped (runs -030038, -034925, -041906, -043334; main lost its device so at
/// level loads before its own deferral, FINDINGS.md 2026-10-13).
pub fn may_cover(base: u64, len: u64) -> bool {
    if !ON.load(Ordering::Relaxed) || len == 0 {
        return false;
    }
    let end = base.saturating_add(len);
    let Some(live) = LIVE.try_lock() else { return true };
    if live.range(..end).any(|(_, &e)| e > base) {
        return true;
    }
    drop(live);
    let Some(graves) = GRAVES.try_lock() else { return true };
    graves.iter().any(|&(a, e)| a < end && base < e)
}

/// The working-set state of guest pages `pages` (QueryWorkingSetEx's): for each, whether it is
/// resident (valid) and locked. An import pins its pages for the GPU only if the driver locks them;
/// a page the CPU never touches the memory manager may trim from the working set, where the GPU's
/// stores then fault (the lost devices' writes inside live imports, the lead of 2026-11-30 night).
fn residency(pages: &[u64]) -> Vec<(bool, bool)> {
    use windows_sys::Win32::System::ProcessStatus::{QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut v: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = pages.iter().map(|&a| {
        let mut e: PSAPI_WORKING_SET_EX_INFORMATION = unsafe { std::mem::zeroed() };
        e.VirtualAddress = a as *mut core::ffi::c_void;
        e
    }).collect();
    let ok = unsafe { QueryWorkingSetEx(GetCurrentProcess(), v.as_mut_ptr() as *mut core::ffi::c_void, (v.len() * std::mem::size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32) };
    if ok == 0 {
        return Vec::new();
    }
    v.iter().map(|e| {
        let f = unsafe { e.VirtualAttributes.Flags };
        (f & 1 != 0, (f >> 22) & 1 != 0)
    }).collect()
}

/// The CPU protection of guest page `a` (VirtualQuery's), or None.
fn protection(a: u64) -> Option<u32> {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION};
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let n = unsafe { VirtualQuery(a as *const core::ffi::c_void, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
    (n != 0).then_some(info.Protect)
}

/// The parts of [a, b) whose pages the CPU cannot write (their protection), for an import's check:
/// an import pins its pages for the GPU, and a page the CPU may only read may be pinned read-only
/// for the GPU too, where the gather's write-backs store (a lost device's lead, 2026-11-30 night).
fn unwritable(a: u64, b: u64) -> Vec<(u64, u64, u32)> {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION};
    let mut out = Vec::new();
    let mut at = a;
    while at < b {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let n = unsafe { VirtualQuery(at as *const core::ffi::c_void, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
        if n == 0 {
            break;
        }
        let end = (info.BaseAddress as u64 + info.RegionSize as u64).min(b).max(at + 4096);
        // (PAGE_READWRITE 0x04, PAGE_WRITECOPY 0x08, PAGE_EXECUTE_READWRITE 0x40,
        // PAGE_EXECUTE_WRITECOPY 0x80; the guard, no-cache and write-combine bits aside.)
        if info.Protect & 0xCC == 0 {
            out.push((at, end, info.Protect));
        }
        at = end;
    }
    out
}

/// Whether the imports exist (`Imports::new`).
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// A guest address whose block is wanted imported (nothing before the imports exist).
pub fn ask(addr: u64) {
    if !ON.load(Ordering::Relaxed) {
        return;
    }
    let b = addr & !(BLOCK - 1);
    let mut g = ASKS.lock();
    if g.last() != Some(&b) && g.len() < 1 << 16 {
        g.push(b);
    }
}

/// Main's remap notice (a mapping committed, decommitted or protected over [base, base + len)):
/// the imports over it are dropped at the executor's next service.
pub fn remapped(base: u64, len: u64) {
    if ON.load(Ordering::Relaxed) && len != 0 {
        // (Over a live import: logged, the import still in the gather's table until the next
        // service. The device was lost three times on 2026-11-30 by a GPU write inside a live
        // import, runs -114237, -165302, -190722: matched against these lines.)
        let end = base.saturating_add(len);
        if let Some(live) = LIVE.try_lock() {
            if let Some((&a, &e)) = live.range(..end).find(|&(_, &e)| e > base) {
                {
                    let mut r = RECENT.lock();
                    if r.len() >= 256 {
                        r.pop_front();
                    }
                    r.push_back((std::time::Instant::now(), base, end, a, e));
                }
                static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if N.fetch_add(1, Ordering::Relaxed) < 64 {
                    crate::info!("native exec: alone mode: a mapping change over [{base:#x}, {end:#x}) under the live import of [{a:#x}, {e:#x})");
                }
            }
        }
        DROPS.lock().push((base, len));
    }
}

/// Asks or drops waiting for a service (a cheap look before flushing anything).
pub fn pending() -> bool {
    ON.load(Ordering::Relaxed) && (!ASKS.lock().is_empty() || !DROPS.lock().is_empty())
}

pub struct Imports {
    base: u64,
    span: u64,
    /// The gather's table (mapped): a u64 a block, the device address of the block in its import.
    table: *mut u64,
    /// Live imports by start: (end, the imported buffer).
    live: BTreeMap<u64, (u64, Buffer)>,
    /// Dropped imports, the executor's timeline value after which nothing uses them, and their
    /// guest ranges; and the executor's flip each was dropped at (`GRAVE_FLIPS`).
    graveyard: Vec<(u64, Buffer, (u64, u64))>,
    grave_flips: Vec<u64>,
    /// Each live import's making, by start: the executor's flip then and when (a lost device's
    /// report gives the faulting import's age).
    made_at: HashMap<u64, (u64, std::time::Instant)>,
    /// Windows whose imports failed, and how often (tried at most three times).
    failed: HashMap<u64, u32>,
    pub made: u64,
    /// Imports put off beside a fresh unmap of the title's (`SETTLE_MS`).
    pub settles: u64,
    /// New imports' table entries not written yet: (the executor's last submitted value when the
    /// import was made, guest range, device address). The gather kernel reads the table as it runs,
    /// and the CPU wrote it at once: work submitted before an import existed (a gather in flight)
    /// could store through the new import's address, memory made after its submission. The entries
    /// are written once the GPU has passed that value; meanwhile the import's blocks are gathered as
    /// before it was made (`DS_NATIVE_IMPORT_TABLE_NOW=1`: at once, as before 2026-12-01).
    entries: Vec<(u64, u64, u64, u64)>,
    /// Entries written late so far (`entries`).
    pub entries_late: u64,
    pub made_bytes: u64,
    pub dropped: u64,
    pub fails: u64,
    /// The time spent making imports in the executor's flip `spent_flip` (`import_budget`), the
    /// rounds of asks the budget cut short so far, and the most asks a cut left queued.
    spent_flip: u64,
    spent: std::time::Duration,
    pub put_off: u64,
    pub put_off_asks: u64,
}

/// `DS_NATIVE_IMPORT_BUDGET_US=<n>`: the time the imports' making may take of an executor's flip
/// (3 ms by default, 0 none); the asks left are asked again at the next guest point. Made all at
/// once, an arrival's imports held the executor's thread 30-80 ms in a submission's end (the
/// driver pins each 4 MiB window's pages; run -034051's profile).
fn import_budget() -> std::time::Duration {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    std::time::Duration::from_micros(*N.get_or_init(|| std::env::var("DS_NATIVE_IMPORT_BUDGET_US").ok().and_then(|v| v.parse().ok()).unwrap_or(3000)))
}

// (The table's pointer is the executor's own mapping, used on its thread only.)
unsafe impl Send for Imports {}

impl Imports {
    /// Over [base, base + span), the table mapped at `table` (the gather's, zeroed).
    pub fn new(table: *mut u8, base: u64, span: u64) -> Self {
        ON.store(true, Ordering::Relaxed);
        Imports { base, span, table: table as *mut u64, settles: 0, entries: Vec::new(), entries_late: 0, live: BTreeMap::new(), graveyard: Vec::new(), grave_flips: Vec::new(), made_at: HashMap::new(), failed: HashMap::new(), made: 0, made_bytes: 0, dropped: 0, fails: 0, spent_flip: u64::MAX, spent: std::time::Duration::ZERO, put_off: 0, put_off_asks: 0 }
    }

    pub fn live(&self) -> usize {
        self.live.len()
    }

    pub fn has_graves(&self) -> bool {
        !self.graveyard.is_empty()
    }

    /// The table's entries of the blocks of [a, b) (block-aligned): the device addresses from
    /// `addr` on, or 0.
    fn set_blocks(&self, a: u64, b: u64, addr: Option<u64>) {
        let mut g = a;
        while g < b {
            let i = ((g - self.base) / BLOCK) as usize;
            let v = addr.map_or(0, |d| d + (g - a));
            unsafe { std::ptr::write_volatile(self.table.add(i), v) };
            g += BLOCK;
        }
    }

    /// Which import's device range holds `dev` (a lost device's faulting address): live, dropped
    /// and not yet freed, or freed lately, with its guest range; or none.
    pub fn which(&self, dev: u64) -> String {
        for (&s, (e, b)) in &self.live {
            if dev >= b.address && dev < b.address + (e - s) {
                let (s, e) = (s, *e);
                let now = std::time::Instant::now();
                let near: Vec<String> = RECENT.lock().iter().rev().filter(|x| x.3 == s || (x.1 < e && s < x.2)).take(8).map(|&(t, b0, b1, ..)| format!("[{b0:#x}, {b1:#x}) {:.2} s before", now.duration_since(t).as_secs_f64())).collect();
                let g = s + (dev - b.address);
                let prot = protection(g).map_or("unknown".to_string(), |p| format!("{p:#x}"));
                let res = residency(&[g & !4095]).first().map_or("unknown".to_string(), |&(v, l)| format!("resident {v}, locked {l}"));
                let prot = format!("{prot}, {res}");
                let made = self.made_at.get(&s).map_or("unknown".to_string(), |&(f, t)| format!("at flip {f}, {:.2} s before", now.duration_since(t).as_secs_f64()));
                // (The title's unmaps and protection removals noted over the page and the pages
                // just outside the import: the losses came in imports made again beside the
                // title's unmaps, 2026-11-30 night.)
                let notes = |a: u64| {
                    let v = crate::mem::unmaps_covering(a);
                    if v.is_empty() { "none".to_string() } else { v.join("; ") }
                };
                return format!("{dev:#x} in a live import of guest {s:#x}..{e:#x} made {made} (at {:#x} in it, guest {g:#x}: its protection now {prot}, armed by the host {}; the last mapping changes over it: {}; the title's unmaps over the page: {}, over the page before the import: {}, after it: {})", dev - b.address, crate::hosted::armed(g), if near.is_empty() { "none noted".to_string() } else { near.join(", ") }, notes(g & !4095), notes(s.saturating_sub(4096)), notes(e));
            }
        }
        for (k, (v, b, (s, e))) in self.graveyard.iter().enumerate() {
            if dev >= b.address && dev < b.address + (e - s) {
                return format!("{dev:#x} in an import of guest {s:#x}..{e:#x} dropped at flip {} (timeline value {v}), not yet freed", self.grave_flips[k]);
            }
        }
        if let Some(&(lo, _, s, e, fl)) = FREED.lock().iter().rev().find(|&&(lo, hi, ..)| dev >= lo && dev < hi) {
            return format!("{dev:#x} in an import of guest {s:#x}..{e:#x} freed at flip {fl} (at {:#x} in it)", dev - lo);
        }
        format!("{dev:#x} in none of the imports' ranges (live, dropped or the last 4,096 freed)")
    }

    /// The import holding [addr, addr + n) whole: its buffer and the offset of `addr` in it.
    pub fn covering(&self, addr: u64, n: u64) -> Option<(ash::vk::Buffer, u64)> {
        let (&s, (e, b)) = self.live.range(..=addr).next_back()?;
        (n > 0 && addr + n <= *e).then(|| (b.buffer, addr - s))
    }

    /// The drops, frees and imports asked for: `submitted` the executor's timeline value of all
    /// the work recorded so far (the caller flushed it), `passed` the value its GPU has passed.
    /// New imports' table entries wait to be written (`entries`).
    pub fn has_entries(&self) -> bool {
        !self.entries.is_empty()
    }

    pub fn service(&mut self, gpu: &Gpu, submitted: u64, passed: u64, flip: u64) {
        // (New imports' entries written once the work submitted before them is done, if the import
        // is still the live one there.)
        let mut k = 0;
        while k < self.entries.len() {
            let (v, g0, g1, addr) = self.entries[k];
            if v <= passed {
                self.entries.swap_remove(k);
                if self.live.get(&g0).is_some_and(|(e, b)| *e == g1 && b.address == addr) {
                    self.set_blocks(g0, g1, Some(addr));
                }
            } else {
                k += 1;
            }
        }
        // (Every 10 s: every 16th page of every live import, resident or not, `residency`.)
        {
            static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
            let due = LAST.lock().is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(10));
            if due && !self.live.is_empty() {
                *LAST.lock() = Some(std::time::Instant::now());
                let pages: Vec<u64> = self.live.iter().flat_map(|(&s, (e, _))| (s..*e).step_by(16 * 4096)).collect();
                let r = residency(&pages);
                let out: Vec<u64> = pages.iter().zip(&r).filter(|(_, x)| !x.0).map(|(&a, _)| a).collect();
                let locked = r.iter().filter(|x| x.1).count();
                static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if !out.is_empty() || N.fetch_add(1, Ordering::Relaxed) < 3 {
                    crate::info!("native exec: alone mode: the live imports' pages (every 16th of {} imports): {} sampled, {} not resident, {} locked{}", self.live.len(), r.len(), out.len(), locked, if out.is_empty() { String::new() } else { format!("; not resident: {}", out.iter().take(6).map(|a| format!("{a:#x}")).collect::<Vec<_>>().join(", ")) });
                }
            }
        }
        // (Imports nothing uses any more: freed, their pages unpinned; then the decommits deferred
        // under them done, `may_cover`.)
        let mut k = 0;
        let mut freed = false;
        // (`DS_NATIVE_ALONE_KEEP_GRAVES=1`, diagnosis: dropped imports never freed, their memory never
        // decommitted: whether the device losses at the title's remaps are an import freed under
        // work still using it.)
        static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let keep = *KEEP.get_or_init(|| std::env::var("DS_NATIVE_ALONE_KEEP_GRAVES").ok().as_deref() == Some("1"));
        while !keep && k < self.graveyard.len() {
            if self.graveyard[k].0 <= passed && flip >= self.grave_flips[k] + GRAVE_FLIPS {
                let (_, b, r) = self.graveyard.swap_remove(k);
                self.grave_flips.swap_remove(k);
                {
                    let mut f = FREED.lock();
                    if f.len() >= 4096 {
                        f.pop_front();
                    }
                    f.push_back((b.address, b.address + (r.1 - r.0), r.0, r.1, flip));
                }
                gpu.free_buffer(b);
                GRAVES.lock().retain(|&x| x != r);
                freed = true;
            } else {
                k += 1;
            }
        }
        if freed {
            crate::mem::retry_deferred();
        }
        // (A mapping changed: its imports leave the table now and the graveyard later.)
        let drops = std::mem::take(&mut *DROPS.lock());
        for (a, n) in drops {
            let end = a.saturating_add(n);
            let hits: Vec<u64> = self.live.range(..end).filter(|(_, (e, _))| *e > a).map(|(&s, _)| s).collect();
            for s in hits {
                if let Some((e, b)) = self.live.remove(&s) {
                    self.made_at.remove(&s);
                    self.set_blocks(s, e, None);
                    GRAVES.lock().push((s, e));
                    LIVE.lock().remove(&s);
                    self.graveyard.push((submitted, b, (s, e)));
                    self.grave_flips.push(flip);
                    self.dropped += 1;
                    self.failed.remove(&(s & !(WINDOW - 1)));
                }
            }
        }
        if self.spent_flip != flip {
            self.spent_flip = flip;
            self.spent = std::time::Duration::ZERO;
        }
        let budget = import_budget();
        // (The flip's time spent: the asks stay queued, untouched, until the next flip. Sorted and
        // put back at every guest point instead, a walk counted 254 million asks put off, run
        // -044452.)
        if !budget.is_zero() && self.spent >= budget {
            return;
        }
        let mut asks = std::mem::take(&mut *ASKS.lock());
        asks.sort_unstable();
        asks.dedup();
        let align = gpu.import_align.max(BLOCK);
        for (i, &addr) in asks.iter().enumerate() {
            if self.live.len() >= MAX_LIVE {
                break;
            }
            if !budget.is_zero() && self.spent >= budget {
                ASKS.lock().extend_from_slice(&asks[i..]);
                self.put_off += 1;
                self.put_off_asks = self.put_off_asks.max((asks.len() - i) as u64);
                break;
            }
            if addr < self.base || addr >= self.base + self.span || self.covering(addr, 1).is_some() {
                continue;
            }
            let lo = addr & !(WINDOW - 1);
            if self.failed.get(&lo).copied().unwrap_or(0) >= 3 {
                continue;
            }
            let hi = (lo + WINDOW).min(self.base + self.span);
            let Some((vs, ve, _)) = crate::gpu::exec::mapping_run(addr, lo, hi) else { continue };
            let (start, end) = (vs.max(lo).next_multiple_of(align), ve.min(hi) & !(align - 1));
            if end <= start {
                continue;
            }
            // (The parts of [start, end) no live import covers.)
            let mut gaps: Vec<(u64, u64)> = Vec::new();
            let mut at = start;
            for (&s, (e, _)) in self.live.range(..end) {
                if *e <= at {
                    continue;
                }
                if s > at {
                    gaps.push((at, s.min(end)));
                }
                at = at.max(*e);
                if at >= end {
                    break;
                }
            }
            if at < end {
                gaps.push((at, end));
            }
            for (g0, g1) in gaps {
                let (g0, g1) = (g0.next_multiple_of(align), g1 & !(align - 1));
                if g1 <= g0 {
                    continue;
                }
                // (Not beside a fresh unmap of the title's: put off until it settles, its window asked
                // for again by the gather's records meanwhile, `SETTLE_MS`.)
                if crate::mem::unmapped_lately(g1, g1.saturating_add(SETTLE_PAD), SETTLE_MS) || crate::mem::unmapped_lately(g0.saturating_sub(SETTLE_PAD), g0, SETTLE_MS) {
                    self.settles += 1;
                    continue;
                }
                // (No protection over pages the driver pins: as main's imports.)
                let t_imp = std::time::Instant::now();
                crate::hosted::disarm_if_armed(g0, g1 - g0);
                crate::hostcensus::release(g0, g1 - g0);
                let ro = unwritable(g0, g1);
                if !ro.is_empty() {
                    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    if N.fetch_add(1, Ordering::Relaxed) < 32 {
                        let parts: Vec<String> = ro.iter().take(4).map(|(a, e, pr)| format!("[{a:#x}, {e:#x}) protection {pr:#x}")).collect();
                        crate::warn!("native exec: alone mode: importing guest {g0:#x}..{g1:#x} over pages the CPU cannot write: {}", parts.join(", "));
                    }
                }
                let made = gpu.import_host(g0, g1 - g0);
                self.spent += t_imp.elapsed();
                match made {
                    Ok(b) => {
                        if table_now() {
                            self.set_blocks(g0, g1, Some(b.address));
                        } else {
                            self.entries.push((submitted, g0, g1, b.address));
                            self.entries_late += 1;
                        }
                        LIVE.lock().insert(g0, g1);
                        self.live.insert(g0, (g1, b));
                        self.made_at.insert(g0, (flip, std::time::Instant::now()));
                        self.made += 1;
                        self.made_bytes += g1 - g0;
                    }
                    Err(e) => {
                        *self.failed.entry(lo).or_insert(0) += 1;
                        self.fails += 1;
                        if self.fails <= 8 {
                            crate::warn!("native exec: alone mode: guest memory {g0:#x}..{g1:#x} not imported: {e}");
                        }
                    }
                }
            }
        }
    }
}
