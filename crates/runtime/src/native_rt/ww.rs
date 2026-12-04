//! The guest write watch as the every-frame walk's change detector (NATIVE.md): which guest
//! pages the CPU wrote since the walk last hashed them, so that it hashes those and the pages it
//! never hashed instead of every page a command names (~182 MiB a flip at the main menu, of which
//! the write watch marked ~3% written).
//!
//! The OS's marks are main's: its takes (`mem::take_written`) reset what they report. A page the
//! walk must look at again is one the OS still marks (`mem::written_pages`, a query that resets
//! nothing) or one a take of main's reported since the walk last looked: `take_end` marks those in
//! a bitmap here, and the walk clears the marks it read. A take resets the OS's marks before it
//! marks them here, so the walk's look (`dirty`) counts only when no take was under way at its
//! start and none began or ended during it; else it looks again, and after `LOOK_TRIES` the range
//! is hashed as before. Writes the kernel makes for main (file reads into guest memory) and
//! mapping changes are marked here too (`host_written`).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

static ON: AtomicBool = AtomicBool::new(false);
/// Takes under way (`take_begin`, `take_end`): main's (and every other caller's) a `FOREIGN` each,
/// alone mode's own looks (`ALONE_WHO`, the executor's and the look thread's, each over windows
/// it alone holds) a 1 each; and the takes ended.
static IN_FLIGHT: AtomicU64 = AtomicU64::new(0);
const FOREIGN: u64 = 1 << 32;
/// `mem::take_written`'s caller id of alone mode's looks (`take`).
const ALONE_WHO: usize = 7;
static ENDED: AtomicU64 = AtomicU64::new(0);
/// The pages main's takes reported since the walk last looked at them: a bit a page of
/// [`BASE`, `END`).
static BITS: OnceLock<Vec<AtomicU64>> = OnceLock::new();
static BASE: AtomicU64 = AtomicU64::new(0);
static END: AtomicU64 = AtomicU64::new(0);
/// Alone mode: the pages a look took marks of (`dirty`, `take`), by the walk's flip, `EPOCHS`
/// deep. A wait's snapshot made at an earlier flip counts them as written: the walk runs ahead
/// of the executor, and a later command's look took marks the snapshot still needed (its pages
/// left as the walk had read them although the CPU had written them since).
const EPOCHS: u64 = 4;
static RECENT: OnceLock<Vec<Vec<AtomicU64>>> = OnceLock::new();
static EPOCH: AtomicU64 = AtomicU64::new(0);
/// Looks taken again before the range is hashed as before, and how long one waits for main's
/// takes under way to end.
const LOOK_TRIES: u32 = 8;
const QUIET_WAIT: Duration = Duration::from_millis(2);

/// Starts the detector for guest [base, end) (the executor's span).
pub fn enable(base: u64, end: u64) {
    let words = (((end - base) >> 12) as usize).div_ceil(64);
    if super::exec::alone() {
        let _ = RECENT.set((0..EPOCHS).map(|_| (0..words).map(|_| AtomicU64::new(0)).collect()).collect());
    }
    if BITS.set((0..words).map(|_| AtomicU64::new(0)).collect()).is_ok() {
        BASE.store(base, Ordering::Relaxed);
        END.store(end, Ordering::Relaxed);
        ON.store(true, Ordering::SeqCst);
        crate::info!("native exec: the walk's change detector is the guest write watch ({} MiB of marks)", words * 8 >> 20);
    }
}

pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// The walk's flip now (`new_epoch`), for a snapshot made now.
pub fn epoch() -> u64 {
    EPOCH.load(Ordering::SeqCst)
}

/// Alone mode: the walk's flip `f` begins; the record of the flip `EPOCHS` before it cleared.
pub fn new_epoch(f: u64) {
    let Some(r) = RECENT.get() else { return };
    let cur = EPOCH.load(Ordering::SeqCst);
    if f <= cur {
        return;
    }
    for e in (cur + 1).max(f.saturating_sub(EPOCHS - 1))..=f {
        for w in &r[(e % EPOCHS) as usize] {
            w.store(0, Ordering::Relaxed);
        }
    }
    EPOCH.store(f, Ordering::SeqCst);
}

/// Pages a look took marks of, recorded for the snapshots (`RECENT`).
fn note_taken(pages: &[u64]) {
    let (Some(r), Some(_)) = (RECENT.get(), BITS.get()) else { return };
    let (b, e) = (BASE.load(Ordering::Relaxed) >> 12, END.load(Ordering::Relaxed) >> 12);
    let bits = &r[(EPOCH.load(Ordering::SeqCst) % EPOCHS) as usize];
    for &p in pages {
        if p >= b && p < e {
            let i = (p - b) as usize;
            bits[i / 64].fetch_or(1 << (i % 64), Ordering::SeqCst);
        }
    }
}

/// Alone mode, a wait's snapshot made at the walk's flip `e0`: the pages of [p0, p1) written since
/// (`peek`'s, and those a look took marks of since `e0`), in order; false when it cannot tell (a
/// take under way, or `e0` older than the record).
pub fn peek_since(p0: u64, p1: u64, e0: u64, out: &mut Vec<u64>) -> bool {
    let Some(r) = RECENT.get() else { return false };
    let now = EPOCH.load(Ordering::SeqCst);
    if now.saturating_sub(e0) >= EPOCHS - 1 {
        return false;
    }
    let first = out.len();
    if !peek(p0, p1, out) {
        return false;
    }
    let (b, e) = (BASE.load(Ordering::Relaxed) >> 12, END.load(Ordering::Relaxed) >> 12);
    let (q0, q1) = (p0.max(b), p1.min(e));
    if q1 > q0 {
        let (w0, w1) = (((q0 - b) / 64) as usize, ((q1 - 1 - b) / 64) as usize);
        for ep in e0..=now {
            let bits = &r[(ep % EPOCHS) as usize];
            for (w, word) in bits.iter().enumerate().take(w1 + 1).skip(w0) {
                let lo = b + 64 * w as u64;
                let mut m = word.load(Ordering::SeqCst);
                if lo < q0 {
                    m &= !0u64 << (q0 - lo);
                }
                if lo + 64 > q1 {
                    m &= !0u64 >> (lo + 64 - q1);
                }
                while m != 0 {
                    out.push(lo + m.trailing_zeros() as u64);
                    m &= m - 1;
                }
            }
        }
    }
    // (The record of flips before `e0` cleared meanwhile: it cannot tell.)
    if EPOCH.load(Ordering::SeqCst).saturating_sub(e0) >= EPOCHS - 1 {
        out.truncate(first);
        return false;
    }
    out[first..].sort_unstable();
    let mut v: Vec<u64> = out.split_off(first);
    v.dedup();
    out.extend(v);
    true
}

/// A take begins (before it resets anything), by caller `who` (`mem::WW_WHO_NAMES`): what it
/// adds to `IN_FLIGHT` (0: not counted, the detector off).
pub fn take_begin(who: usize) -> u64 {
    if !ON.load(Ordering::SeqCst) {
        return 0;
    }
    let n = if who == ALONE_WHO && super::exec::alone() { 1 } else { FOREIGN };
    IN_FLIGHT.fetch_add(n, Ordering::SeqCst);
    n
}

/// A take ended (`take_begin`'s count), reporting (and having reset) `pages` (page addresses).
pub fn take_end(counted: u64, pages: &[u64]) {
    if counted == 0 {
        return;
    }
    mark(pages.iter().map(|&a| a >> 12));
    ENDED.fetch_add(1, Ordering::SeqCst);
    IN_FLIGHT.fetch_sub(counted, Ordering::SeqCst);
}

/// Guest [base, base + len) written outside the write watch's sight, or its mapping changed.
pub fn host_written(base: u64, len: u64) {
    if !ON.load(Ordering::Relaxed) || len == 0 {
        return;
    }
    mark((base >> 12)..((base + len - 1) >> 12) + 1);
}

/// The pages of [p0, p1) (page numbers) the CPU wrote by the OS's marks and those here, into
/// `out` (in order, without repeats), nothing taken, in one look that does not wait: false when
/// one of main's takes is under way (look again later) or the write watch cannot tell.
pub fn peek(p0: u64, p1: u64, out: &mut Vec<u64>) -> bool {
    let Some(bits) = BITS.get() else { return false };
    let (b, e) = (BASE.load(Ordering::Relaxed) >> 12, END.load(Ordering::Relaxed) >> 12);
    let (p0, p1) = (p0.max(b), p1.min(e));
    if p1 <= p0 || IN_FLIGHT.load(Ordering::SeqCst) != 0 {
        return false;
    }
    let e0 = ENDED.load(Ordering::SeqCst);
    let mut os: Vec<u64> = Vec::new();
    if crate::mem::written_pages(p0 << 12, p1 << 12, &mut os).is_none() {
        return false;
    }
    let mut v: Vec<u64> = os.iter().map(|a| a >> 12).filter(|&p| p >= p0 && p < p1).collect();
    let (w0, w1) = (((p0 - b) / 64) as usize, ((p1 - 1 - b) / 64) as usize);
    for (w, word) in bits.iter().enumerate().take(w1 + 1).skip(w0) {
        let mut m = word.load(Ordering::SeqCst);
        let lo = b + 64 * w as u64;
        if lo < p0 {
            m &= !0u64 << (p0 - lo);
        }
        if lo + 64 > p1 {
            m &= !0u64 >> (lo + 64 - p1);
        }
        while m != 0 {
            v.push(lo + m.trailing_zeros() as u64);
            m &= m - 1;
        }
    }
    if IN_FLIGHT.load(Ordering::SeqCst) != 0 || ENDED.load(Ordering::SeqCst) != e0 {
        return false;
    }
    v.sort_unstable();
    v.dedup();
    out.extend(v);
    true
}

/// Pages [p0, p1) (page numbers) seen as they are now: the marks here for them are dropped (the
/// executor's own work wrote them; a CPU write after this marks them again).
pub fn forget(p0: u64, p1: u64) {
    let Some(bits) = BITS.get() else { return };
    let (b, e) = (BASE.load(Ordering::Relaxed) >> 12, END.load(Ordering::Relaxed) >> 12);
    let (p0, p1) = (p0.max(b), p1.min(e));
    let mut p = p0;
    while p < p1 {
        let i = (p - b) as usize;
        let (w, o) = (i / 64, i % 64);
        let n = (64 - o as u64).min(p1 - p);
        let m = if n == 64 { u64::MAX } else { ((1u64 << n) - 1) << o };
        bits[w].fetch_and(!m, Ordering::SeqCst);
        p += n;
    }
}

/// `DS_NATIVE_ALONE_TAKES=0` (diagnosis): alone mode's walk looks without taking, as beside main.
fn alone_takes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_ALONE_TAKES").ok().as_deref() != Some("0"))
}

/// Alone mode's look (`dirty`): main's front end 2 does not run, so no take of main's resets the
/// OS's marks and every page the CPU wrote since the boot stayed marked, hashed again each flip:
/// the walk takes them itself, through the take that tells the textures' regions of pages
/// written (native on its own: native's, `watch::take`; else main's, `precache::take_written_for`,
/// which tells its image cache; its pages marked here by `take_end`), then takes the marks here
/// (the pages the other takes reported).
fn take(bits: &[AtomicU64], b: u64, p0: u64, p1: u64, out: &mut Vec<u64>) -> bool {
    let mut os: Vec<u64> = Vec::new();
    let r = if super::own() { super::watch::take(p0 << 12, (p1 - p0) << 12, &mut os, None, 7) } else { crate::gpu::precache::take_written_for(p0 << 12, (p1 - p0) << 12, &mut os, None, 7) };
    if r.is_none() {
        return false;
    }
    // (Another take under way may have reset marks of pages here that it marks only when it ends:
    // main's, any range. Alone mode's own looks are over windows each holds alone, `exec::Looks`:
    // the executor and the look thread do not wait for each other's.)
    let t0 = Instant::now();
    while IN_FLIGHT.load(Ordering::SeqCst) >= FOREIGN && t0.elapsed() < QUIET_WAIT {
        std::hint::spin_loop();
    }
    let (w0, w1) = (((p0 - b) / 64) as usize, ((p1 - 1 - b) / 64) as usize);
    let mut v: Vec<u64> = os.iter().map(|a| a >> 12).filter(|&p| p >= p0 && p < p1).collect();
    for (w, word) in bits.iter().enumerate().take(w1 + 1).skip(w0) {
        let lo = b + 64 * w as u64;
        let mut m = !0u64;
        if lo < p0 {
            m &= !0u64 << (p0 - lo);
        }
        if lo + 64 > p1 {
            m &= !0u64 >> (lo + 64 - p1);
        }
        let mut got = word.fetch_and(!m, Ordering::SeqCst) & m;
        while got != 0 {
            v.push(lo + got.trailing_zeros() as u64);
            got &= got - 1;
        }
    }
    v.sort_unstable();
    v.dedup();
    note_taken(&v);
    out.extend(v);
    true
}

fn mark(pages: impl Iterator<Item = u64>) {
    let Some(bits) = BITS.get() else { return };
    let (b, e) = (BASE.load(Ordering::Relaxed) >> 12, END.load(Ordering::Relaxed) >> 12);
    for p in pages {
        if p >= b && p < e {
            let i = (p - b) as usize;
            bits[i / 64].fetch_or(1 << (i % 64), Ordering::SeqCst);
        }
    }
}

/// The pages of [p0, p1) (page numbers) written since the walk last looked at them, into `out`
/// (in order, without repeats), their marks here taken; false when no quiet look could be had or
/// the write watch cannot tell for this memory (hash the range as before then).
pub fn dirty(p0: u64, p1: u64, out: &mut Vec<u64>) -> bool {
    let Some(bits) = BITS.get() else { return false };
    let (b, e) = (BASE.load(Ordering::Relaxed) >> 12, END.load(Ordering::Relaxed) >> 12);
    if p0 < b || p1 > e || p1 <= p0 {
        return false;
    }
    if super::exec::alone() && alone_takes() {
        return take(bits, b, p0, p1, out);
    }
    let mut os: Vec<u64> = Vec::new();
    for _ in 0..LOOK_TRIES {
        let t0 = Instant::now();
        while IN_FLIGHT.load(Ordering::SeqCst) != 0 && t0.elapsed() < QUIET_WAIT {
            std::hint::spin_loop();
        }
        if IN_FLIGHT.load(Ordering::SeqCst) != 0 {
            continue;
        }
        let e0 = ENDED.load(Ordering::SeqCst);
        os.clear();
        if crate::mem::written_pages(p0 << 12, p1 << 12, &mut os).is_none() {
            return false;
        }
        // The marks of [p0, p1) as they stand (read, not yet taken).
        let (w0, w1) = (((p0 - b) / 64) as usize, ((p1 - 1 - b) / 64) as usize);
        let mut seen: Vec<(usize, u64)> = Vec::new();
        for (w, word) in bits.iter().enumerate().take(w1 + 1).skip(w0) {
            let mut v = word.load(Ordering::SeqCst);
            let lo = b + 64 * w as u64;
            if lo < p0 {
                v &= !0u64 << (p0 - lo);
            }
            if lo + 64 > p1 {
                v &= !0u64 >> (lo + 64 - p1);
            }
            if v != 0 {
                seen.push((w, v));
            }
        }
        if IN_FLIGHT.load(Ordering::SeqCst) != 0 || ENDED.load(Ordering::SeqCst) != e0 {
            continue;
        }
        // A quiet look: the marks read are taken (marks set since stay), and the pages are those
        // the OS marks and those marked here.
        let mut v: Vec<u64> = os.iter().map(|a| a >> 12).filter(|&p| p >= p0 && p < p1).collect();
        for (w, m) in seen {
            bits[w].fetch_and(!m, Ordering::SeqCst);
            let lo = b + 64 * w as u64;
            let mut m = m;
            while m != 0 {
                v.push(lo + m.trailing_zeros() as u64);
                m &= m - 1;
            }
        }
        v.sort_unstable();
        v.dedup();
        note_taken(&v);
        out.extend(v);
        return true;
    }
    false
}
