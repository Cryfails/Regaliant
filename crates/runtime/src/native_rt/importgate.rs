//! Guest memory kept still while the driver takes it (`imports::worker`).
//!
//! An import locks its pages for the GPU's writes, and Windows checks each page for that by
//! reading its first byte and writing it back (the kernel's probe for write). A store another
//! thread makes to that byte in between is undone: the game's words at the starts of pages went
//! back to older bytes, one to three a walk here and up to ~195,000 imports a session on a player's
//! PC (2026-12-15: dispatches in shapes the title never made, a shader pointer read as ...009, a
//! command buffer written over another's object; `native-gpu import-race` shows it alone: ~7,000
//! stores of 80 million lost in 6 s, every one at a page's first byte, none with the writers
//! still). So while an import is made nothing may store into its range: the title's threads are
//! suspended for it (~0.3 ms), the file reads into guest memory keep it waiting (`io`), and our
//! own stores of the GPU's results wait for it (`store`).

use parking_lot::{Condvar, Mutex, RwLock, RwLockReadGuard};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::HANDLE;
use windows_sys::Win32::System::Threading::{FlushProcessWriteBuffers, GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread, THREAD_SUSPEND_RESUME};

/// `DS_NATIVE_IMPORT_GATE=0` (a test of the fault): imports made beside the title's stores.
fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_IMPORT_GATE").ok().as_deref() != Some("0"))
}

/// The file reads into guest memory under way (`io`), and the range being imported.
struct Io {
    ranges: Vec<(u64, u64)>,
    importing: (u64, u64),
}

static IO: Mutex<Io> = Mutex::new(Io { ranges: Vec::new(), importing: (0, 0) });
static IO_DONE: Condvar = Condvar::new();

/// Our threads' own stores into guest memory (shared), and an import (alone).
static STORES: RwLock<()> = RwLock::new(());

/// [pauses, their time in ns, the longest, the title's threads suspended, imports put off beside a
/// file read or a store, pauses the watch ended, the suspending's time in ns].
static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// A thread handle to suspend by (closed never: a title's thread is opened once).
#[derive(Clone, Copy)]
struct H(HANDLE);
// SAFETY: a kernel handle, usable from any thread.
unsafe impl Send for H {}

/// The threads suspended now and since when: taken by whoever resumes them, the importer or, past
/// `PAUSE_MAX`, the watch.
static PAUSED: Mutex<Option<(Instant, Vec<H>)>> = Mutex::new(None);
static PAUSED_CHANGED: Condvar = Condvar::new();
/// A pause this long is ended by the watch: a suspended thread could hold a lock of Windows' that
/// the driver waits for. (An import takes ~0.15 ms.)
const PAUSE_MAX: Duration = Duration::from_millis(25);

/// A file read into guest [base, base + len) (`mem::kernel_io`): no import of its range until it
/// is dropped; it waits for one being made.
pub struct IoGuard((u64, u64));

pub fn io(base: u64, len: u64) -> IoGuard {
    let r = (base, base.saturating_add(len));
    let mut g = IO.lock();
    while g.importing.0 < r.1 && r.0 < g.importing.1 {
        IO_DONE.wait_for(&mut g, Duration::from_millis(10));
    }
    g.ranges.push(r);
    IoGuard(r)
}

impl Drop for IoGuard {
    fn drop(&mut self) {
        let mut g = IO.lock();
        if let Some(i) = g.ranges.iter().position(|r| *r == self.0) {
            g.ranges.swap_remove(i);
        }
    }
}

/// Held around a store of ours into guest memory on a thread that is not the title's.
pub fn store() -> RwLockReadGuard<'static, ()> {
    STORES.read()
}

fn resume(v: Vec<H>) {
    for h in v {
        unsafe { ResumeThread(h.0) };
    }
}

/// Ends a pause that lasts too long (`PAUSE_MAX`).
fn watch() {
    let mut g = PAUSED.lock();
    loop {
        match g.as_ref().map(|(t, _)| t.elapsed()) {
            None => PAUSED_CHANGED.wait(&mut g),
            Some(d) if d < PAUSE_MAX => {
                PAUSED_CHANGED.wait_for(&mut g, PAUSE_MAX - d);
            }
            Some(_) => {
                if let Some((_, v)) = g.take() {
                    resume(v);
                    STATS[5].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }
}

/// The title's threads, suspended and standing.
fn suspend() -> Vec<H> {
    static OPEN: Mutex<Option<HashMap<u64, H>>> = Mutex::new(None);
    let me = unsafe { GetCurrentThreadId() };
    let threads: Vec<(u64, u32)> = crate::thread::THREADS.lock().iter().filter(|t| t.exited.try_lock().is_some_and(|e| e.is_none())).map(|t| (*t as *const _ as u64, t.host_tid.load(Ordering::Relaxed) as u32)).filter(|&(_, tid)| tid != 0 && tid != me).collect();
    let mut open = OPEN.lock();
    let open = open.get_or_insert_with(HashMap::new);
    let mut v = Vec::with_capacity(threads.len());
    for (k, tid) in threads {
        let h = *open.entry(k).or_insert_with(|| H(unsafe { OpenThread(THREAD_SUSPEND_RESUME, 0, tid) }));
        if !h.0.is_null() && unsafe { SuspendThread(h.0) } != u32::MAX {
            v.push(h);
        }
    }
    // (SuspendThread returns before a running thread stands still: an interrupt to every processor
    // the process runs on, behind the suspensions' own, has each one through them. Reading each
    // thread's context instead waits until it was scheduled once more, a waiting one too: ~0.1 ms
    // a thread in the game.)
    unsafe { FlushProcessWriteBuffers() };
    v
}

/// Runs `make`, an import of guest [lo, hi), with nothing storing there. None: put off, a file
/// read into the range or a store of ours under way (it is asked for again at its next use).
/// `touch`: every page of it mapped and writable, as the caller saw with its decommits held off.
pub fn import<T>(lo: u64, hi: u64, touch: bool, make: impl FnOnce() -> T) -> Option<T> {
    if !on() {
        return Some(make());
    }
    static WATCH: std::sync::Once = std::sync::Once::new();
    WATCH.call_once(|| {
        let _ = std::thread::Builder::new().name("native-import-watch".into()).spawn(watch);
    });
    {
        let mut g = IO.lock();
        if g.ranges.iter().any(|r| r.0 < hi && lo < r.1) {
            STATS[4].fetch_add(1, Ordering::Relaxed);
            return None;
        }
        g.importing = (lo, hi);
    }
    let end = || {
        IO.lock().importing = (0, 0);
        IO_DONE.notify_all();
    };
    // (Its pages brought into memory first, beside the title's stores: an atomic or of nothing
    // writes a page and changes none of it. The import itself then finds them there.)
    for a in (lo..if touch { hi } else { lo }).step_by(4096) {
        unsafe { (*(a as *const std::sync::atomic::AtomicU8)).fetch_or(0, Ordering::Relaxed) };
    }
    // (Tried, not queued for: a waiting writer would hold back the stores behind it.)
    let t = Instant::now();
    let alone = loop {
        if let Some(g) = STORES.try_write() {
            break g;
        }
        if t.elapsed() > Duration::from_millis(5) {
            end();
            STATS[4].fetch_add(1, Ordering::Relaxed);
            return None;
        }
        std::thread::yield_now();
    };
    let t = Instant::now();
    let v = suspend();
    STATS[6].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    STATS[3].fetch_add(v.len() as u64, Ordering::Relaxed);
    *PAUSED.lock() = Some((t, v));
    PAUSED_CHANGED.notify_one();
    let r = make();
    if let Some((_, v)) = PAUSED.lock().take() {
        resume(v);
    }
    let ns = t.elapsed().as_nanos() as u64;
    drop(alone);
    end();
    STATS[0].fetch_add(1, Ordering::Relaxed);
    STATS[1].fetch_add(ns, Ordering::Relaxed);
    STATS[2].fetch_max(ns, Ordering::Relaxed);
    // (The title's threads get most of the time between two pauses: an arrival asks for hundreds.)
    std::thread::sleep(Duration::from_nanos(3 * ns).min(Duration::from_millis(2)));
    Some(r)
}

pub fn status() -> String {
    let s = |i: usize| STATS[i].load(Ordering::Relaxed);
    let n = s(0).max(1);
    format!("the title paused for {} of them, {:.2} ms each ({:.2} at most; the suspending {:.2}), {} threads; {} put off beside a file read or a store; {} pauses ended by the watch", s(0), s(1) as f64 / 1e6 / n as f64, s(2) as f64 / 1e6, s(6) as f64 / 1e6 / n as f64, s(3) / n, s(4), s(5))
}
