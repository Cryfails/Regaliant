//! The host heap: mimalloc, or the Windows process heap with
//! `DS_ALLOC=system` (decided once, at the process's first allocation).
//!
//! The command processors allocate and free many small blocks per draw
//! (prepared stages, binding lists): with the Windows heap ~19% of the
//! graphics command processor's busy samples and ~23% of the parallel
//! workers' were in RtlAllocateHeap/RtlFreeHeap (profile run
//! 20261011-211613).
//!
//! mimalloc places its segments at hint addresses between 2 and 6 TiB on
//! 64-bit Windows, inside the guest address range (`mem::GUEST_BASE` ..
//! `GUEST_END`), which must be reserved in one piece. `main` reserves it
//! before it allocates anything (nothing is allocated before `main`); should
//! an allocation ever come first, it reserves the range itself.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU8, Ordering};

pub struct HostAlloc;

unsafe extern "C" {
    /// mimalloc's own: its free pages given back to Windows (`force`: all of them now).
    fn mi_collect(force: bool);
}

/// The heap's free pages given back to Windows (the commit guard, `exec::maybe_evict_pipes`): with
/// mimalloc, its collection; Windows' heap keeps its own.
pub fn give_back() {
    if MODE.load(Ordering::Acquire) == MIMALLOC {
        unsafe { mi_collect(true) };
    }
}

const UNDECIDED: u8 = 0;
const MIMALLOC: u8 = 1;
const SYSTEM: u8 = 2;
const DECIDING: u8 = 3;

static MODE: AtomicU8 = AtomicU8::new(UNDECIDED);

#[inline]
fn mode() -> u8 {
    let m = MODE.load(Ordering::Acquire);
    if m == MIMALLOC || m == SYSTEM {
        return m;
    }
    decide()
}

#[cold]
fn decide() -> u8 {
    if MODE.compare_exchange(UNDECIDED, DECIDING, Ordering::AcqRel, Ordering::Acquire).is_ok() {
        crate::mem::reserve_guest_range_early();
        // (Without the guest range the start ends at status 10 (`main`): Windows' heap then, so
        // mimalloc's segments, hinted into 2-6 TiB, do not appear in the report as the holder.
        // Should main's later attempt succeed, the session runs on it: `name` says so in the
        // log's first line.)
        let for_range = !crate::mem::guest_range_reserved();
        if for_range {
            SYSTEM_FOR_RANGE.store(true, Ordering::Relaxed);
        }
        let m = if env_is_system() || for_range { SYSTEM } else { MIMALLOC };
        if m == MIMALLOC {
            // (Set before mimalloc takes its first page.)
            set_options();
        }
        MODE.store(m, Ordering::Release);
        return m;
    }
    loop {
        let m = MODE.load(Ordering::Acquire);
        if m == MIMALLOC || m == SYSTEM {
            return m;
        }
        std::hint::spin_loop();
    }
}

/// `DS_ALLOC=system` (read without allocating).
fn env_is_system() -> bool {
    crate::mem::env_is("DS_ALLOC", "system")
}

/// mimalloc v3's options (its `mi_option_t` by number, as `libmimalloc-sys` 0.1.49 builds it),
/// set before its first page: its free pages given back to Windows after 100 ms instead of
/// 1,000 (15, the purge delay; 24, the arenas' multiplier of it, stays 1) and a page's memory
/// committed as it is used (40): ~330 MiB less commit at the walk's end in four walks of the
/// main walk, our threads' CPU a flip the same (NATIVE-FINDINGS 2026-12-07). Then
/// `DS_HEAP_OPTS=<option>=<value>,...` (tests; `15=1000,40=0` mimalloc's own defaults), read
/// without allocating. Its option functions are compiled in without the crate's `extended`
/// feature.
fn set_options() {
    unsafe {
        mi_option_set(15, 100);
        mi_option_set(40, 1);
    }
    use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;
    let name: [u16; 13] = [68, 83, 95, 72, 69, 65, 80, 95, 79, 80, 84, 83, 0];
    let mut buf = [0u16; 128];
    let len = unsafe { GetEnvironmentVariableW(name.as_ptr(), buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if len == 0 || len >= buf.len() {
        return;
    }
    let mut n = 0usize;
    for part in buf[..len].split(|&c| c == b',' as u16) {
        let mut it = part.split(|&c| c == b'=' as u16);
        let (Some(k), Some(v)) = (it.next(), it.next()) else { continue };
        let num = |d: &[u16]| -> Option<i64> {
            let (neg, d) = if d.first() == Some(&(b'-' as u16)) { (true, &d[1..]) } else { (false, d) };
            if d.is_empty() || d.len() > 12 || !d.iter().all(|&c| (b'0' as u16..=b'9' as u16).contains(&c)) {
                return None;
            }
            let x = d.iter().fold(0i64, |a, &c| a * 10 + (c - b'0' as u16) as i64);
            Some(if neg { -x } else { x })
        };
        let (Some(k), Some(v)) = (num(k), num(v)) else { continue };
        if (0..64).contains(&k) {
            unsafe { mi_option_set(k as i32, v as core::ffi::c_long) };
            n += 1;
        }
    }
    OPTS_SET.store(n as u8, Ordering::Relaxed);
}

/// How many of `DS_HEAP_OPTS`'s options were set (the status line).
static OPTS_SET: AtomicU8 = AtomicU8::new(0);

unsafe extern "C" {
    fn mi_option_set(option: i32, value: core::ffi::c_long);
}

/// Windows' heap was chosen because the guest range was not reserved at the first allocation.
static SYSTEM_FOR_RANGE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Which heap is in use (status line).
pub fn name() -> &'static str {
    match MODE.load(Ordering::Acquire) {
        SYSTEM if SYSTEM_FOR_RANGE.load(Ordering::Relaxed) => "Windows heap (the guest range was held at the first allocation, reserved later: slower)",
        SYSTEM => "Windows heap (DS_ALLOC=system)",
        _ if OPTS_SET.load(Ordering::Relaxed) > 0 => "mimalloc (its free pages given back after 100 ms, then options from DS_HEAP_OPTS)",
        _ => "mimalloc (its free pages given back after 100 ms)",
    }
}

unsafe impl GlobalAlloc for HostAlloc {
    #[inline]
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        unsafe {
            if mode() == SYSTEM {
                System.alloc(l)
            } else {
                mimalloc::MiMalloc.alloc(l)
            }
        }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        unsafe {
            if mode() == SYSTEM {
                System.alloc_zeroed(l)
            } else {
                mimalloc::MiMalloc.alloc_zeroed(l)
            }
        }
    }

    #[inline]
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe {
            if mode() == SYSTEM {
                System.dealloc(p, l)
            } else {
                mimalloc::MiMalloc.dealloc(p, l)
            }
        }
    }

    #[inline]
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        unsafe {
            if mode() == SYSTEM {
                System.realloc(p, l, n)
            } else {
                mimalloc::MiMalloc.realloc(p, l, n)
            }
        }
    }
}
