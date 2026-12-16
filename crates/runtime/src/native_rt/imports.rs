//! Alone mode's guest memory imported into the executor's device (NATIVE-DESIGN.md 7k, the fast
//! form of the coherence model): the write-back gather stores the GPU's dwords straight into
//! guest memory through these imports (`native::exec::WbGather::table`), and the mirror's copies
//! of guest memory read it through them (`Exec::copy_imports`), both in the GPU's order, so no
//! CPU thread has to wait for the GPU between a write-back and a copy.
//!
//! Windows of 4 MiB clipped to the guest mapping run there, made on demand by a worker thread of
//! their own (`ask`: the gather's ring records, the uploads; `worker`) and installed at the
//! executor's next service, dropped when their memory's mapping changes (`remapped`, from main's
//! remap notice through `ww::host_written`) and freed once the executor's GPU has passed the work
//! that may use them.

use ::native::exec::WB_TABLE_BLOCK as BLOCK;
use ::native::gpu::{Buffer, HostImporter};
use parking_lot::Mutex;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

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
/// Mapping changes counted (`remapped`) and the last `DROP_LOG_LEN` of them: (number, start, end).
/// An import made over a change numbered from the reading of its window's mapping on is freed
/// unused at its install (`Imports::service`): a drop the executor's service took before the
/// worker handed the import over would miss it.
static DROP_SEQ: AtomicU64 = AtomicU64::new(0);
static DROP_LOG: Mutex<VecDeque<(u64, u64, u64)>> = Mutex::new(VecDeque::new());
const DROP_LOG_LEN: usize = 16384;
/// The ranges of the live imports, those made and not yet installed among them, by start: for
/// main's memory manager on the title's threads (`may_cover`, with `GRAVES`) and for the worker.
/// They never overlap.
static LIVE: Mutex<BTreeMap<u64, u64>> = Mutex::new(BTreeMap::new());
/// Imports the worker made, waiting for the executor's service (`Made`).
static MADE: Mutex<Vec<Made>> = Mutex::new(Vec::new());
/// Windows whose imports failed, and how often (tried at most three times; a drop forgets them).
static FAILED: Mutex<BTreeMap<u64, u32>> = Mutex::new(BTreeMap::new());
/// The worker's thread, woken by the first ask after it emptied the queue (`ask`).
static WORKER: Mutex<Option<std::thread::Thread>> = Mutex::new(None);
/// The worker's host thread id (the guest profiler's `native-imports`).
pub static IMPORT_TID: AtomicU32 = AtomicU32::new(0);
/// The worker's counts: imports made, their bytes, put off beside a fresh unmap (`SETTLE_MS`),
/// failed; and the most asks a round of it took.
static N_MADE: AtomicU64 = AtomicU64::new(0);
static N_BYTES: AtomicU64 = AtomicU64::new(0);
/// The live imports' bytes (guest pages the driver holds locked), for the working set's floor.
pub static LIVE_BYTES: AtomicU64 = AtomicU64::new(0);
static N_SETTLES: AtomicU64 = AtomicU64::new(0);
static N_FAILS: AtomicU64 = AtomicU64::new(0);
static N_ROUND_MAX: AtomicU64 = AtomicU64::new(0);

/// An import the worker made: its guest range and buffer, the mapping changes counted before its
/// window's mapping was read (`DROP_SEQ`), when it was made.
struct Made {
    g0: u64,
    g1: u64,
    b: Buffer,
    seq: u64,
    at: std::time::Instant,
}

// (The buffer's pointer is the guest memory's address, not used through it.)
unsafe impl Send for Made {}
/// The last 256 mapping changes over live imports (`remapped`): when, the changed range and the
/// import's, for a lost device's report (`Imports::which`).
static RECENT: Mutex<std::collections::VecDeque<(std::time::Instant, u64, u64, u64, u64)>> = Mutex::new(std::collections::VecDeque::new());
static GRAVES: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// The last imports freed: device range, guest range, the executor's flip then (`Imports::which`,
/// for a lost device's faulting address).
static FREED: Mutex<std::collections::VecDeque<(u64, u64, u64, u64, u64)>> = Mutex::new(std::collections::VecDeque::new());

/// Imports freed on the freer's thread (`freer`) and on the executor's (no freer): their count,
/// time and the longest (ns); and the executor's time in `Imports::service` (count, ns, longest).
/// (Freed on the executor's thread, the driver's destruction of the allocations was 92% of the
/// service, 17.8% of the executor in the flips whose guest effects took 10 ms or more, profile walk
/// pv1 -174714.)
pub static FREED_AHEAD: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
pub static FREED_HERE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
pub static SERVICE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn stat(a: &[AtomicU64; 3], t: std::time::Instant) {
    let ns = t.elapsed().as_nanos() as u64;
    a[0].fetch_add(1, Ordering::Relaxed);
    a[1].fetch_add(ns, Ordering::Relaxed);
    a[2].fetch_max(ns, Ordering::Relaxed);
}

/// An import to free: the buffer, the guest range `GRAVES` holds for it until it is freed, and
/// its entry in `FREED`'s log.
struct FreeJob(Buffer, Option<(u64, u64)>, Option<(u64, u64, u64, u64, u64)>);

// (The buffer's pointer is the guest's memory it imports: the freer never reads through it.)
unsafe impl Send for FreeJob {}

/// One import freed and its range out of `GRAVES` (one entry: two dropped imports of a range hold
/// two), its log entry kept.
fn free_one(imp: &HostImporter, FreeJob(b, r, log): FreeJob) {
    if let Some(l) = log {
        let mut f = FREED.lock();
        if f.len() >= 4096 {
            f.pop_front();
        }
        f.push_back(l);
    }
    super::hold::import_freed(b.buffer);
    imp.free(b);
    if let Some(r) = r {
        let mut g = GRAVES.lock();
        if let Some(i) = g.iter().position(|&x| x == r) {
            g.swap_remove(i);
        }
    }
}

/// `DS_NATIVE_ARM_IMPORT_TEST=2` (a test of the device losses' cause, never for play): each new
/// import's pages armed against writes as soon as it is made (exec.rs `ARM_IMPORT_AGE`).
fn arm_at_import_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_ARM_IMPORT_TEST").ok().as_deref() == Some("2"))
}

/// `DS_NATIVE_IMPORT_FREER=0`: imports freed on the executor's thread, as before 2026-12-07 evening.
fn freer_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_IMPORT_FREER").ok().as_deref() != Some("0"))
}

/// The freer: imports given to it freed in order, then the decommits deferred under them done
/// (`crate::mem::retry_deferred`) once a batch is through. Its ranges stay in `GRAVES` until
/// each is freed, so a decommit of the title's over one still waits for it (`may_cover`).
fn freer(imp: HostImporter, rx: std::sync::mpsc::Receiver<FreeJob>) {
    crate::thread::pin_native();
    while let Ok(j) = rx.recv() {
        let t = std::time::Instant::now();
        free_one(&imp, j);
        stat(&FREED_AHEAD, t);
        while let Ok(j) = rx.try_recv() {
            let t = std::time::Instant::now();
            free_one(&imp, j);
            stat(&FREED_AHEAD, t);
        }
        crate::mem::retry_deferred();
    }
}

/// Flips a dropped import is kept after the GPU has passed the work submitted when it was dropped:
/// the device was lost in ~9 of ~35 gate runs, each as imports were dropped (a GPU write above the
/// mirror's addresses), and in none of 4 with dropped imports never freed
/// (`DS_NATIVE_ALONE_KEEP_GRAVES=1`, runs -055023, -055333, -055641, -055951): some work still uses a
/// dropped import after that value, not yet found (NATIVE-FINDINGS.md). (Copies recorded after a
/// gather's service gave their import back are held for since 2026-12-07, `hold_graves`; with no
/// margin and imports given back every 5 flips two walks lost no device, runs -195650, -200000.)
const GRAVE_FLIPS: u64 = 4;

/// `DS_NATIVE_GRAVE_FLIPS=<n>`, diagnosis: `GRAVE_FLIPS` other than 4 (0: a dropped import freed
/// once the GPU has passed its value, to bare what still uses one after it).
fn grave_flips() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_GRAVE_FLIPS").ok().and_then(|v| v.parse().ok()).unwrap_or(GRAVE_FLIPS))
}

/// `DS_NATIVE_IMPORT_LATE_HOLD=0`: an import given back or dropped between a copy's lookup of it
/// and the copy's recording not held for the copy (`Imports::hold_graves`), as before 2026-12-07:
/// only counted.
pub fn late_hold_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_IMPORT_LATE_HOLD").ok().as_deref() != Some("0"))
}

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
    // (The ranges never overlap: the last one starting before `end` ends last.)
    if live.range(..end).next_back().is_some_and(|(_, &e)| e > base) {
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
        let wake = g.is_empty();
        g.push(b);
        drop(g);
        if wake {
            if let Some(t) = WORKER.lock().as_ref() {
                t.unpark();
            }
        }
    }
}

/// Each window's pages copied or landed without an import (`ask_used`): the executor's flip of the
/// last (plus one), how many flips had some with at most `USED_GAP` between two, and their pages.
static USED: [AtomicU64; (rdna::kernels::MARK_SPAN_BYTES / WINDOW) as usize] = [const { AtomicU64::new(0) }; (rdna::kernels::MARK_SPAN_BYTES / WINDOW) as usize];
/// Less than the flips an import is kept unused for (30 at the least, `import_press_on`): memory
/// used further apart would be imported and given back over and over.
const USED_GAP: u64 = 10;
/// Landed pages near each other in time that ask for an import at once: the gathers' ring must
/// never fill (a page past it is lost), and 256 pages cost the guest thread more than an import.
const USED_PAGES: u64 = 256;

/// `DS_NATIVE_IMPORT_USES=<n>`: the flips a window's pages are copied in without an import before
/// one is asked for (0: at the first, as before 2026-12-15).
fn uses_wanted() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_IMPORT_USES").ok().and_then(|v| v.parse().ok()).unwrap_or(4))
}

/// `ask` for a page copied by the CPU at the executor's flip `flip` for want of an import
/// (`landed`: the GPU's results through the gathers' ring, else an upload's): only once its
/// window is in steady use. An import locks 1,024 pages and pauses the title (`importgate`):
/// 18,823 of a walk's 19,384 were given back with nothing more copied from them (run -220113;
/// 194,361 of 195,676 in a player's session).
pub fn ask_used(addr: u64, flip: u64, landed: bool) {
    let want = uses_wanted();
    if want > 0 {
        let Some(u) = addr.checked_sub(super::exec::MARKS_BASE).and_then(|o| USED.get((o / WINDOW) as usize)) else { return ask(addr) };
        let v = u.load(Ordering::Relaxed);
        let (f, n, p) = (v >> 32, (v >> 16) & 0xFFFF, v & 0xFFFF);
        let now = (flip + 1) & 0xFFFF_FFFF;
        let (n, p) = match now.wrapping_sub(f) {
            0 => (n, (p + landed as u64).min(0xFFFF)),
            d if f != 0 && d <= USED_GAP => ((n + 1).min(0xFFFF), (p + landed as u64).min(0xFFFF)),
            _ => (1, landed as u64),
        };
        u.store(now << 32 | n << 16 | p, Ordering::Relaxed);
        if n < want && p < USED_PAGES {
            return;
        }
    }
    ask(addr)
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
            if let Some((&a, &e)) = live.range(..end).next_back().filter(|&(_, &e)| e > base) {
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
        // (Numbered in the log before the drop is queued: a made import's install reads the log,
        // `Imports::service`.)
        {
            let mut l = DROP_LOG.lock();
            let n = DROP_SEQ.fetch_add(1, Ordering::SeqCst);
            if l.len() >= DROP_LOG_LEN {
                l.pop_front();
            }
            l.push_back((n, base, end));
        }
        DROPS.lock().push((base, len));
    }
}

/// Made imports or drops waiting for a service (a cheap look before flushing anything; the asks
/// are the worker's).
pub fn pending() -> bool {
    ON.load(Ordering::Relaxed) && (!MADE.lock().is_empty() || !DROPS.lock().is_empty())
}

pub struct Imports {
    base: u64,
    /// The gather's table (mapped): a u64 a block, the device address of the block in its import.
    table: *mut u64,
    /// Live imports by start: (end, the imported buffer).
    live: BTreeMap<u64, (u64, Buffer)>,
    /// Dropped imports, the executor's timeline value after which nothing uses them, and their
    /// guest ranges; and the executor's flip each was dropped at (`GRAVE_FLIPS`).
    graveyard: Vec<(u64, Buffer, (u64, u64))>,
    grave_flips: Vec<u64>,
    /// Each live import's making, by start: the executor's flip at its install and when it was
    /// made (a lost device's report gives the faulting import's age).
    made_at: HashMap<u64, (u64, std::time::Instant)>,
    /// New imports' table entries not written yet: (the executor's last submitted value when the
    /// import was made, guest range, device address). The gather kernel reads the table as it runs,
    /// and the CPU wrote it at once: work submitted before an import existed (a gather in flight)
    /// could store through the new import's address, memory made after its submission. The entries
    /// are written once the GPU has passed that value; meanwhile the import's blocks are gathered as
    /// before it was made (`DS_NATIVE_IMPORT_TABLE_NOW=1`: at once, as before 2026-12-01).
    entries: Vec<(u64, u64, u64, u64)>,
    /// Entries written late so far (`entries`).
    pub entries_late: u64,
    pub dropped: u64,
    /// Imports given back unused (`release_idle`): their count and bytes so far.
    pub idle_released: u64,
    pub idle_bytes: u64,
    /// Imports made over a mapping change before their install, freed unused (`service`).
    pub early: u64,
    /// Copies recorded from an import given back or dropped since their lookup (`hold_graves`):
    /// the imports so met, and those held for the copies.
    pub late: u64,
    pub late_held: u64,
    /// The worker (`worker`) and its stop.
    stop: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
    /// The freer (`freer`): its jobs and its thread.
    freer: Option<(std::sync::mpsc::Sender<FreeJob>, std::thread::JoinHandle<()>)>,
    /// The importer the executor frees with when there is no freer.
    imp: HostImporter,
}

// (The table's pointer is the executor's own mapping, used on its thread only.)
unsafe impl Send for Imports {}

impl Drop for Imports {
    /// The worker stopped first: it uses the device, which the executor drops after the imports.
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(w) = self.worker.take() {
            w.thread().unpark();
            let _ = w.join();
        }
        *WORKER.lock() = None;
        // (The freer's jobs all done before the device goes: its channel closed, then joined.)
        if let Some((tx, t)) = self.freer.take() {
            drop(tx);
            let _ = t.join();
        }
    }
}

impl Imports {
    /// Over [base, base + span), the table mapped at `table` (the gather's, zeroed), its imports
    /// made through `imp` by a worker of their own (`worker`).
    pub fn new(table: *mut u8, base: u64, span: u64, imp: HostImporter) -> Self {
        ON.store(true, Ordering::Relaxed);
        let stop = Arc::new(AtomicBool::new(false));
        let st = stop.clone();
        let freer = if freer_on() {
            let (tx, rx) = std::sync::mpsc::channel::<FreeJob>();
            let fi = imp.clone();
            match std::thread::Builder::new().name("native-import-freer".into()).spawn(move || freer(fi, rx)) {
                Ok(t) => Some((tx, t)),
                Err(e) => {
                    crate::warn!("native exec: alone mode: no import freer ({e}): imports freed on the executor's thread");
                    None
                }
            }
        } else {
            None
        };
        let own = imp.clone();
        let worker = match std::thread::Builder::new().name("native-imports".into()).spawn(move || worker(imp, base, span, st)) {
            Ok(w) => {
                *WORKER.lock() = Some(w.thread().clone());
                Some(w)
            }
            Err(e) => {
                crate::warn!("native exec: alone mode: no import worker ({e}): guest memory not imported");
                None
            }
        };
        Imports { base, table: table as *mut u64, entries: Vec::new(), entries_late: 0, live: BTreeMap::new(), graveyard: Vec::new(), grave_flips: Vec::new(), made_at: HashMap::new(), dropped: 0, idle_released: 0, idle_bytes: 0, early: 0, late: 0, late_held: 0, stop, worker, freer, imp: own }
    }

    pub fn live(&self) -> usize {
        self.live.len()
    }

    /// The worker's counts (`N_MADE` and the rest): imports made and their bytes, put off beside a
    /// fresh unmap, failed, the most asks a round took.
    pub fn made(&self) -> u64 {
        N_MADE.load(Ordering::Relaxed)
    }

    pub fn made_bytes(&self) -> u64 {
        N_BYTES.load(Ordering::Relaxed)
    }

    pub fn settles(&self) -> u64 {
        N_SETTLES.load(Ordering::Relaxed)
    }

    pub fn fails(&self) -> u64 {
        N_FAILS.load(Ordering::Relaxed)
    }

    pub fn round_max(&self) -> u64 {
        N_ROUND_MAX.load(Ordering::Relaxed)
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

    /// `covering`, with the executor flip its import was installed at (`u64::MAX` unknown).
    pub fn covering_made(&self, addr: u64, n: u64) -> Option<(ash::vk::Buffer, u64, u64)> {
        let (&s, (e, b)) = self.live.range(..=addr).next_back()?;
        (n > 0 && addr + n <= *e).then(|| (b.buffer, addr - s, self.made_at.get(&s).map_or(u64::MAX, |m| m.0)))
    }

    /// The newest making flip of the imports overlapping guest [a, b), None when none does. Those
    /// the worker is making or has made and the executor has not installed yet (in `LIVE`, not in
    /// `live`) count as made now (`u64::MAX`), as does one whose making flip is not noted. Asked
    /// under `hosted::arm_lock` with the arming that follows: the worker takes that lock to
    /// disarm a range before importing it, so no import can be made over the range in between.
    pub fn newest_made_over(&self, a: u64, b: u64) -> Option<u64> {
        // (The imports never overlap: back from the last one starting before `b`.)
        let all = LIVE.lock();
        all.range(..b).rev().take_while(|(_, e)| **e > a).map(|(s, _)| if self.live.contains_key(s) { self.made_at.get(s).map_or(u64::MAX, |m| m.0) } else { u64::MAX }).max()
    }

    /// The live imports made at flip `since` or later, as guest [start, end) (the arming's test).
    pub fn made_since(&self, since: u64) -> Vec<(u64, u64)> {
        self.made_at.iter().filter(|(_, m)| m.0 >= since).filter_map(|(&s, _)| self.live.get(&s).map(|(e, _)| (s, *e))).collect()
    }

    /// The drops, frees and imports asked for: `submitted` the executor's mark of its guest point
    /// (`exec::Run::next_mark`; all the work before it is done once the guest thread has passed it),
    /// `passed` the last mark the guest thread passed (`exec::GUEST_M_DONE`), NATIVE-DESIGN.md 10.
    /// New imports' table entries wait to be written (`entries`).
    pub fn has_entries(&self) -> bool {
        !self.entries.is_empty()
    }

    /// The live imports installed at or before executor flip `made_by` whose guest range `idle`
    /// says nothing has used for long (NATIVE-DESIGN.md 11): each import pins its window's pages,
    /// and they were 4.0-4.5 GB in 1,500-1,700 imports by a walk's end (run -002216), all counted
    /// in system memory's heap. Their starts, for `release`.
    pub fn idle(&self, made_by: u64, idle: impl Fn(u64, u64) -> bool) -> Vec<u64> {
        self.live.iter().filter(|(s, (e, _))| self.made_at.get(s).is_some_and(|m| m.0 <= made_by) && idle(**s, *e)).map(|(&s, _)| s).collect()
    }

    /// Imports given back as a remap's are (out of the gather's table now, freed once the GPU has
    /// passed `submitted`, all the work recorded so far, the caller having flushed it): asked for
    /// again at their next use (the gather's ring, the uploads), the takes meanwhile copying
    /// without them. Returns their bytes.
    pub fn release(&mut self, starts: &[u64], submitted: u64, flip: u64) -> u64 {
        let mut bytes = 0;
        for &s in starts {
            // (Its held pages released while it lives: `hold::release_import`.)
            if let Some(&(e, _)) = self.live.get(&s) {
                super::hold::release_import(s, e);
            }
            if let Some((e, b)) = self.live.remove(&s) {
                LIVE_BYTES.fetch_sub(e - s, Ordering::Relaxed);
                self.made_at.remove(&s);
                self.set_blocks(s, e, None);
                GRAVES.lock().push((s, e));
                LIVE.lock().remove(&s);
                self.graveyard.push((submitted, b, (s, e)));
                self.grave_flips.push(flip);
                self.idle_released += 1;
                self.idle_bytes += e - s;
                bytes += e - s;
            }
        }
        // (New entries of imports given back are not written later.)
        self.entries.retain(|x| self.live.get(&x.1).is_some_and(|(e, b)| *e == x.2 && b.address == x.3));
        bytes
    }

    /// Whether any of `bufs` is an import given back or dropped and not yet freed.
    pub fn in_graves(&self, bufs: &[ash::vk::Buffer]) -> bool {
        self.graveyard.iter().any(|g| bufs.contains(&g.1.buffer))
    }

    /// Copies from `bufs` were just recorded at executor flip `flip`, their imports looked up
    /// before a gather of the same op whose service gave back or dropped some of them (`exec`'s
    /// takes and uploads, `guest_point`): those are held until the GPU has passed the work
    /// recorded by the next service, these copies among it (their value restamped there), and
    /// `GRAVE_FLIPS` counted from `flip` (`DS_NATIVE_IMPORT_LATE_HOLD=0`: only counted). Freed at
    /// the value of their give-back, such a copy read host memory no longer imported once the GPU
    /// ran behind by `GRAVE_FLIPS` flips. Returns the imports met.
    pub fn hold_graves(&mut self, bufs: &[ash::vk::Buffer], flip: u64) -> u64 {
        let mut n = 0;
        for k in 0..self.graveyard.len() {
            if !bufs.contains(&self.graveyard[k].1.buffer) {
                continue;
            }
            n += 1;
            self.late += 1;
            if self.late <= 8 {
                let (v, _, (s, e)) = &self.graveyard[k];
                crate::info!("native exec: alone mode: a copy from the import of guest {s:#x}..{e:#x} recorded at flip {flip} after it was given back or dropped at flip {} (timeline value {v}){} (the {}th)", self.grave_flips[k], if late_hold_on() { ": held until the copy is done" } else { ", not held (DS_NATIVE_IMPORT_LATE_HOLD=0)" }, self.late);
            }
            if late_hold_on() {
                self.graveyard[k].0 = u64::MAX;
                self.grave_flips[k] = self.grave_flips[k].max(flip);
                self.late_held += 1;
            }
        }
        n
    }

    pub fn service(&mut self, submitted: u64, passed: u64, flip: u64) {
        let t0 = std::time::Instant::now();
        // (The worker's imports installed, unless a mapping change numbered from the reading of
        // their window's mapping on overlaps one (or the log no longer reaches back to it): that
        // one is freed at once, nothing having used it. The drops below reach the ones installed.)
        let mut freed = false;
        let made = std::mem::take(&mut *MADE.lock());
        if !made.is_empty() {
            let gone: Vec<bool> = {
                let log = DROP_LOG.lock();
                made.iter().map(|m| log.front().is_some_and(|x| x.0 > m.seq) || log.iter().rev().take_while(|x| x.0 >= m.seq).any(|x| x.1 < m.g1 && m.g0 < x.2)).collect()
            };
            for (m, gone) in made.into_iter().zip(gone) {
                if gone {
                    // (Its range in `GRAVES` until it is freed: out of `LIVE`, a decommit over it
                    // must still wait for its pages to be unpinned.)
                    GRAVES.lock().push((m.g0, m.g1));
                    LIVE.lock().remove(&m.g0);
                    freed |= self.free_later(FreeJob(m.b, Some((m.g0, m.g1)), None));
                    self.early += 1;
                    continue;
                }
                if table_now() {
                    self.set_blocks(m.g0, m.g1, Some(m.b.address));
                } else {
                    self.entries.push((submitted, m.g0, m.g1, m.b.address));
                    self.entries_late += 1;
                }
                self.made_at.insert(m.g0, (flip, m.at));
                LIVE_BYTES.fetch_add(m.g1 - m.g0, Ordering::Relaxed);
                self.live.insert(m.g0, (m.g1, m.b));
            }
        }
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
        // (Imports held for copies recorded after they were given back or dropped
        // (`hold_graves`): their value now the work recorded so far's, those copies among it.)
        for g in self.graveyard.iter_mut() {
            if g.0 == u64::MAX {
                g.0 = submitted;
            }
        }
        // (Imports nothing uses any more: freed, their pages unpinned; then the decommits deferred
        // under them done, `may_cover`.)
        let mut k = 0;
        // (`DS_NATIVE_ALONE_KEEP_GRAVES=1`, diagnosis: dropped imports never freed, their memory never
        // decommitted: whether the device losses at the title's remaps are an import freed under
        // work still using it.)
        static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let keep = *KEEP.get_or_init(|| std::env::var("DS_NATIVE_ALONE_KEEP_GRAVES").ok().as_deref() == Some("1"));
        while !keep && k < self.graveyard.len() {
            if self.graveyard[k].0 <= passed && flip >= self.grave_flips[k] + grave_flips() {
                let (_, b, r) = self.graveyard.swap_remove(k);
                self.grave_flips.swap_remove(k);
                let log = (b.address, b.address + (r.1 - r.0), r.0, r.1, flip);
                freed |= self.free_later(FreeJob(b, Some(r), Some(log)));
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
            // (The imports never overlap: back from the last one starting before `end`.)
            let hits: Vec<u64> = self.live.range(..end).rev().take_while(|(_, (e, _))| *e > a).map(|(&s, _)| s).collect();
            for s in hits {
                // (The whole import leaves, its pages outside the change too: its held pages
                // released while it lives, `hold::release_import`.)
                if let Some(&(e, _)) = self.live.get(&s) {
                    super::hold::release_import(s, e);
                }
                if let Some((e, b)) = self.live.remove(&s) {
                    LIVE_BYTES.fetch_sub(e - s, Ordering::Relaxed);
                    self.made_at.remove(&s);
                    self.set_blocks(s, e, None);
                    GRAVES.lock().push((s, e));
                    LIVE.lock().remove(&s);
                    self.graveyard.push((submitted, b, (s, e)));
                    self.grave_flips.push(flip);
                    self.dropped += 1;
                    FAILED.lock().remove(&(s & !(WINDOW - 1)));
                }
            }
        }
        stat(&SERVICE, t0);
    }

    /// An import freed on the freer's thread, or here when there is none: whether it was freed
    /// here (the service then retries the decommits deferred under it).
    fn free_later(&mut self, j: FreeJob) -> bool {
        let j = match &self.freer {
            Some((tx, _)) => match tx.send(j) {
                Ok(()) => return false,
                Err(e) => e.0,
            },
            None => j,
        };
        let t = std::time::Instant::now();
        free_one(&self.imp, j);
        stat(&FREED_HERE, t);
        true
    }
}

/// Every 16th page of every live import, resident or not (`residency`): noted when one is not, and
/// the first three times.
fn sample_residency() {
    let ranges: Vec<(u64, u64)> = LIVE.lock().iter().map(|(&s, &e)| (s, e)).collect();
    if ranges.is_empty() {
        return;
    }
    let pages: Vec<u64> = ranges.iter().flat_map(|&(s, e)| (s..e).step_by(16 * 4096)).collect();
    let r = residency(&pages);
    let out: Vec<u64> = pages.iter().zip(&r).filter(|(_, x)| !x.0).map(|(&a, _)| a).collect();
    let locked = r.iter().filter(|x| x.1).count();
    static N: AtomicU64 = AtomicU64::new(0);
    if !out.is_empty() || N.fetch_add(1, Ordering::Relaxed) < 3 {
        crate::info!("native exec: alone mode: the live imports' pages (every 16th of {} imports): {} sampled, {} not resident, {} locked{}", ranges.len(), r.len(), out.len(), locked, if out.is_empty() { String::new() } else { format!("; not resident: {}", out.iter().take(6).map(|a| format!("{a:#x}")).collect::<Vec<_>>().join(", ")) });
    }
}

/// The worker making the imports asked for (`ask`) off the executor's thread: the driver pins a
/// window's pages as it imports them, and on the executor's thread an arrival's ~1,800 imports
/// took ~12% of its time in the arrivals' hitches, its 3 ms a flip for them used up 439 times
/// with up to ~64,000 asks put off (run -174546). Each import is in `LIVE` before the driver pins
/// its pages, so a decommit of the title's over it meanwhile waits (`may_cover`), and the host's
/// arming keeps out of it until it is made (`hosted::importing`). The imports made wait in `MADE`
/// for the executor's service, which installs them.
fn worker(imp: HostImporter, base: u64, span: u64, stop: Arc<AtomicBool>) {
    crate::thread::pin_native();
    IMPORT_TID.store(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }, Ordering::Relaxed);
    let align = imp.align.max(BLOCK);
    let mut sampled = std::time::Instant::now();
    while !stop.load(Ordering::Relaxed) {
        // (Every 10 s: every 16th page of every live import, resident or not.)
        if sampled.elapsed() >= std::time::Duration::from_secs(10) {
            sampled = std::time::Instant::now();
            sample_residency();
        }
        let mut asks = std::mem::take(&mut *ASKS.lock());
        if asks.is_empty() {
            std::thread::park_timeout(std::time::Duration::from_millis(100));
            continue;
        }
        asks.sort_unstable();
        asks.dedup();
        N_ROUND_MAX.fetch_max(asks.len() as u64, Ordering::Relaxed);
        // (The end of the mapping run last handled: the asks below it were imported, put off or
        // failed with it.)
        let mut done_to = 0u64;
        for &addr in &asks {
            if stop.load(Ordering::Relaxed) {
                return;
            }
            if addr < done_to || addr < base || addr >= base + span {
                continue;
            }
            {
                let live = LIVE.lock();
                if live.len() >= MAX_LIVE {
                    break;
                }
                if live.range(..=addr).next_back().is_some_and(|(_, &e)| addr < e) {
                    continue;
                }
            }
            // (One given back or dropped and not freed yet over it: the GPU may still store through
            // that one, which the new one's check of its pages would undo, `importgate`.)
            if GRAVES.lock().iter().any(|&(a, e)| a < (addr | (WINDOW - 1)) + 1 && (addr & !(WINDOW - 1)) < e) {
                continue;
            }
            let lo = addr & !(WINDOW - 1);
            if FAILED.lock().get(&lo).copied().unwrap_or(0) >= 3 {
                continue;
            }
            let hi = (lo + WINDOW).min(base + span);
            // (Counted before the mapping is read: a change from here on frees the import unused.)
            let seq = DROP_SEQ.load(Ordering::SeqCst);
            let Some((vs, ve, _)) = crate::gpu::exec::mapping_run(addr, lo, hi) else { continue };
            done_to = ve.min(hi);
            let (start, end) = (vs.max(lo).next_multiple_of(align), ve.min(hi) & !(align - 1));
            if end <= start {
                continue;
            }
            // (The parts of [start, end) no import covers.)
            let gaps = {
                let live = LIVE.lock();
                let mut gaps: Vec<(u64, u64)> = Vec::new();
                let mut at = start;
                let first = live.range(..=start).next_back().map(|(&s, &e)| (s, e));
                for (s, e) in first.into_iter().chain(live.range(start + 1..end).map(|(&s, &e)| (s, e))) {
                    if e <= at {
                        continue;
                    }
                    if s > at {
                        gaps.push((at, s.min(end)));
                    }
                    at = at.max(e);
                    if at >= end {
                        break;
                    }
                }
                if at < end {
                    gaps.push((at, end));
                }
                gaps
            };
            for (g0, g1) in gaps {
                let (g0, g1) = (g0.next_multiple_of(align), g1 & !(align - 1));
                if g1 <= g0 {
                    continue;
                }
                // (Not beside a fresh unmap of the title's: put off until it settles, its window asked
                // for again by the gather's records meanwhile, `SETTLE_MS`.)
                if crate::mem::unmapped_lately(g1, g1.saturating_add(SETTLE_PAD), SETTLE_MS) || crate::mem::unmapped_lately(g0.saturating_sub(SETTLE_PAD), g0, SETTLE_MS) {
                    N_SETTLES.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                LIVE.lock().insert(g0, g1);
                super::watch::gpu_import_started(g0, g1 - g0);
                // (No protection over pages the driver pins, as main's imports; and none put there
                // until the import is made.)
                {
                    let _arm = crate::hosted::arm_lock();
                    crate::hosted::importing(g0, g1);
                    crate::hosted::disarm_if_armed(g0, g1 - g0);
                }
                crate::hostcensus::release(g0, g1 - g0);
                let ro = unwritable(g0, g1);
                if !ro.is_empty() {
                    static N: AtomicU64 = AtomicU64::new(0);
                    if N.fetch_add(1, Ordering::Relaxed) < 32 {
                        let parts: Vec<String> = ro.iter().take(4).map(|(a, e, pr)| format!("[{a:#x}, {e:#x}) protection {pr:#x}")).collect();
                        crate::warn!("native exec: alone mode: importing guest {g0:#x}..{g1:#x} over pages the CPU cannot write: {}", parts.join(", "));
                    }
                }
                // (With nothing storing into the range: the kernel's check of its pages undoes a
                // store made beside it, `importgate`.)
                let touch = ro.is_empty() && crate::mem::readable(g0, g1 - g0);
                let made = imp.import_with(g0, g1 - g0, &mut |f| super::importgate::import(g0, g1, touch, f).is_some());
                crate::hosted::importing(0, 0);
                let Some(made) = made.transpose() else {
                    LIVE.lock().remove(&g0);
                    crate::mem::retry_deferred();
                    continue;
                };
                match made {
                    Ok(b) => {
                        N_MADE.fetch_add(1, Ordering::Relaxed);
                        // (`DS_NATIVE_ARM_IMPORT_TEST=2`, a test of the device losses' cause: the
                        // new import's pages armed at once, as main's test that lost its device at
                        // the first load of every run.)
                        if arm_at_import_test() {
                            let r = crate::hosted::arm(g0, g1 - g0);
                            static T: AtomicU64 = AtomicU64::new(0);
                            let n = T.fetch_add(1, Ordering::Relaxed);
                            if n < 8 || n % 2000 == 0 {
                                crate::warn!("native exec: alone mode: the test (DS_NATIVE_ARM_IMPORT_TEST=2) armed the new import of guest {g0:#x}..{g1:#x} at once ({} so far): {r:?}", n + 1);
                            }
                        }
                        N_BYTES.fetch_add(g1 - g0, Ordering::Relaxed);
                        MADE.lock().push(Made { g0, g1, b, seq, at: std::time::Instant::now() });
                    }
                    Err(e) => {
                        LIVE.lock().remove(&g0);
                        *FAILED.lock().entry(lo).or_insert(0) += 1;
                        if N_FAILS.fetch_add(1, Ordering::Relaxed) < 8 {
                            crate::warn!("native exec: alone mode: guest memory {g0:#x}..{g1:#x} not imported: {e}");
                        }
                        // (A decommit put off under it meanwhile done now.)
                        crate::mem::retry_deferred();
                    }
                }
            }
        }
    }
}
