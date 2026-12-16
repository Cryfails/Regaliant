//! `DS_NATIVE_CMDCHECK=1` (diagnosis): finds what changes the title's memory behind its back.
//!
//! Players' crashes of 2026-12-15 (a command buffer's object overwritten with command words, a
//! shader pointer's low byte changed) and the dispatches met in shapes the title never made
//! (`shadow::shape_note`, one to three a walk here) say that single dwords of the title's memory
//! change after it wrote them. Every word the title writes through the command functions
//! (`agc_cmd::emit`) is kept beside its address with its time; the pre-walk compares the register
//! packets it meets with what was written, and the shader objects' register tables are compared
//! with their copies of when they were made. A difference is logged with the words around it and
//! the GPU work whose written ranges hold the address, or end just before it.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};
use std::time::Instant;

const BASE: u64 = 0x10_0000_0000;
const SPAN: u64 = 32 << 30;
const CHUNK_DW: usize = 1 << 14;
const CHUNKS: usize = (SPAN >> 16) as usize;

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_CMDCHECK").ok().as_deref() == Some("1"))
}

fn now_ms() -> u32 {
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_millis() as u32 + 1
}

/// The words written, a 64 KiB of the window each: time (ms) << 32 | word, 0 never written.
static WORDS: [AtomicPtr<AtomicU64>; CHUNKS] = [const { AtomicPtr::new(std::ptr::null_mut()) }; CHUNKS];

fn slot(addr: u64, make: bool) -> Option<&'static AtomicU64> {
    let o = addr.checked_sub(BASE).filter(|&o| o < SPAN)?;
    let c = &WORDS[(o >> 16) as usize];
    let mut p = c.load(Ordering::Acquire);
    if p.is_null() {
        if !make {
            return None;
        }
        let b: Box<[AtomicU64]> = (0..CHUNK_DW).map(|_| AtomicU64::new(0)).collect();
        let n = Box::leak(b).as_mut_ptr();
        p = match c.compare_exchange(std::ptr::null_mut(), n, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => n,
            Err(q) => q,
        };
    }
    Some(unsafe { &*p.add(((o & 0xFFFF) >> 2) as usize) })
}

/// The title wrote `dw` at `addr` (`agc_cmd::emit`).
pub fn wrote(addr: u64, dw: &[u32]) {
    let t = (now_ms() as u64) << 32;
    for (i, &w) in dw.iter().enumerate() {
        if let Some(s) = slot(addr + 4 * i as u64, true) {
            s.store(t | w as u64, Ordering::Relaxed);
        }
    }
}

/// The GPU work walked lately: (ms, start, bytes, program, queue).
static WRITERS: parking_lot::Mutex<Vec<(u32, u64, u64, u64, u32)>> = parking_lot::Mutex::new(Vec::new());
static WRITERS_AT: AtomicU64 = AtomicU64::new(0);
const WRITERS_N: usize = 1 << 20;

pub fn writers(prog: u64, queue: u32, ranges: &[(u64, u64)]) {
    let t = now_ms();
    let mut g = WRITERS.lock();
    for &(a, n) in ranges {
        let k = WRITERS_AT.fetch_add(1, Ordering::Relaxed) as usize;
        if g.len() < WRITERS_N {
            g.push((t, a, n, prog, queue));
        } else {
            g[k % WRITERS_N] = (t, a, n, prog, queue);
        }
    }
}

fn writers_near(addr: u64) -> String {
    let now = now_ms();
    let g = WRITERS.lock();
    // By program and range, the latest: those holding the address, then those ending up to 64 KiB
    // before it or starting up to 4 KiB after it.
    let mut hold: std::collections::BTreeMap<(u64, u64, u64, u32), (u32, u32)> = Default::default();
    let mut near = hold.clone();
    for &(t, a, n, p, q) in g.iter() {
        let m = if a <= addr && addr < a + n {
            &mut hold
        } else if (a + n <= addr && addr - (a + n) < 0x10000) || (addr < a && a - addr < 0x1000) {
            &mut near
        } else {
            continue;
        };
        let e = m.entry((p, a, n, q)).or_insert((0, 0));
        e.0 = e.0.max(t);
        e.1 += 1;
    }
    let show = |m: std::collections::BTreeMap<(u64, u64, u64, u32), (u32, u32)>| {
        let mut v: Vec<_> = m.into_iter().collect();
        v.sort_by_key(|e| std::cmp::Reverse(e.1.0));
        let n = v.len();
        let s: Vec<String> = v.iter().take(10).map(|((p, a, n, q), (t, c))| format!("{p:016x} [{a:#x}, +{n:#x}) q{q:#x} {} ms ago x{c}", now.saturating_sub(*t))).collect();
        format!("{n}: {}", s.join("; "))
    };
    format!("written over by {}; near by {}", show(hold), show(near))
}

static FOUND: AtomicU64 = AtomicU64::new(0);
static CHECKED: AtomicU64 = AtomicU64::new(0);

/// The pre-walk met a SET_*_REG packet of one register at `addr` (its header) holding `have`
/// (header, offset, value). Most are the direct register writers' (`set_regs_direct`), which
/// nothing patches.
pub fn packet(addr: u64, have: [u32; 3], queue: u32, at: usize, len: usize) {
    let n = CHECKED.fetch_add(1, Ordering::Relaxed);
    if n % (1 << 24) == 0 {
        crate::info!("native cmdcheck: {n} register packets compared with what the title wrote, {} changed", FOUND.load(Ordering::Relaxed));
    }
    let mut was = [0u64; 3];
    for (i, w) in was.iter_mut().enumerate() {
        match slot(addr + 4 * i as u64, false) {
            Some(s) => *w = s.load(Ordering::Relaxed),
            None => return,
        }
        if *w == 0 {
            return;
        }
    }
    if (0..3).all(|i| was[i] as u32 == have[i]) {
        return;
    }
    let k = FOUND.fetch_add(1, Ordering::Relaxed);
    if k >= 200 {
        return;
    }
    let now = now_ms();
    let around: Vec<String> = (-12i64..15)
        .map(|i| {
            let a = addr.wrapping_add_signed(4 * i);
            let h = unsafe { std::ptr::read_volatile(a as *const u32) };
            match slot(a, false).map(|s| s.load(Ordering::Relaxed)) {
                Some(w) if w != 0 && w as u32 == h => format!("{h:x}"),
                Some(w) if w != 0 => format!("{h:x}!={:x}({} ms)", w as u32, now.saturating_sub((w >> 32) as u32)),
                _ => format!("{h:x}?"),
            }
        })
        .collect();
    let bad = (0..3).find(|&i| was[i] as u32 != have[i]).unwrap_or(0) as u64;
    crate::warn!(
        "native cmdcheck: {}: the packet at {addr:#x} (dword {at} of {len}, queue {queue:#x}) holds {have:x?}, the title wrote {:x?} {} ms before; around it {}; {}; {}",
        k + 1,
        was.map(|w| w as u32),
        now.saturating_sub((was[0] >> 32) as u32),
        around.join(" "),
        super::exec::wb_landed_note(addr + 4 * bad).unwrap_or_default(),
        writers_near(addr + 4 * bad)
    );
}

/// The shader objects' register tables as made: (table, words).
static TABLES: parking_lot::Mutex<std::collections::BTreeMap<u64, Vec<u32>>> = parking_lot::Mutex::new(std::collections::BTreeMap::new());

/// A shader object's table of `n` registers at `regs` (`agc::create_shader`, its addresses set).
pub fn table(regs: u64, n: u64) {
    static THREAD: std::sync::Once = std::sync::Once::new();
    THREAD.call_once(|| {
        let _ = std::thread::Builder::new().name("native-cmdcheck".into()).spawn(|| {
            loop {
                std::thread::sleep(std::time::Duration::from_millis(50));
                tables_look();
            }
        });
    });
    let v: Vec<u32> = (0..2 * n).map(|i| unsafe { std::ptr::read_volatile((regs + 4 * i) as *const u32) }).collect();
    TABLES.lock().insert(regs, v);
}

fn tables_look() {
    let mut g = TABLES.lock();
    let mut gone = Vec::new();
    for (&a, v) in g.iter_mut() {
        if !crate::mem::readable(a, 4 * v.len() as u64) {
            gone.push(a);
            continue;
        }
        let now: Vec<u32> = (0..v.len()).map(|i| unsafe { std::ptr::read_volatile((a + 4 * i as u64) as *const u32) }).collect();
        if now == *v {
            continue;
        }
        let d: Vec<usize> = (0..v.len()).filter(|&i| now[i] != v[i]).collect();
        // (Most of its words others: its memory freed and used again.)
        if d.len() * 2 > v.len() || d.len() > 8 {
            gone.push(a);
            continue;
        }
        let k = FOUND.fetch_add(1, Ordering::Relaxed);
        if k < 200 {
            let l: Vec<String> = d.iter().map(|&i| format!("+{:#x} {:x} -> {:x}", 4 * i, v[i], now[i])).collect();
            let at = a + 4 * d[0] as u64;
            crate::warn!("native cmdcheck: {}: the shader object's registers at {a:#x} ({} of them) changed: {}; {}; {}", k + 1, v.len() / 2, l.join(", "), super::exec::wb_landed_note(at).unwrap_or_default(), writers_near(at));
        }
        *v = now;
    }
    for a in gone {
        g.remove(&a);
    }
}
