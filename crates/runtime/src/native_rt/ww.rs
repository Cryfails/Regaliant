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
/// The pages of the executor's span (`exec::SPAN_BASE`..`SPAN_END`) all zeros since their commit
/// as far as anything here knows: a bit a page, set where the memory manager commits fresh host
/// pages (`committed`, from the first commit on: the title commits its large pools at the boot,
/// before the executor starts) and cleared by every write seen (a take of the OS's marks
/// reporting the page, a look of the walk's, a host write, a mapping change, a write-back landing,
/// the guest thread's writes of GPU results, a look that cannot tell), and by the take that fills
/// the page's mirror with zeros (`zero_take`): a take's copy of a page never touched since its
/// commit reads it in at a page fault, ~2 us a page (runs -061227, -061924), and the read alone
/// makes the OS's write watch report the page written, copied again at the next take (a 90 MiB
/// take two flips after the first, run -064834). Only the memory manager's takes reset the OS's
/// marks, each reporting its pages (`take_end`). `DS_NATIVE_ZERO_FILL=0`: none set, every such
/// page copied as before.
static ZERO: OnceLock<Vec<AtomicU64>> = OnceLock::new();
/// `DS_NATIVE_ZERO_WHY=1` (diagnosis): what last changed each page's zero mark (`zero_why`), a
/// byte a page of the span.
static ZWHY: OnceLock<Vec<std::sync::atomic::AtomicU8>> = OnceLock::new();
/// Pages marked zero at commits, and taken as zeros.
static ZERO_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Zero marks cleared, by what cleared them (`ZC_*`).
static ZERO_CLEARS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
/// What clears zero marks: a take of the OS's marks, a look of the walk's, a host write, a mapping
/// change, a look that cannot tell, a write-back range landed, the landed stamps, the guest
/// thread's writes of GPU results.
pub const ZC_TAKE: usize = 0;
pub const ZC_LOOK: usize = 1;
pub const ZC_HOST: usize = 2;
pub const ZC_REMAP: usize = 3;
pub const ZC_UNTOLD: usize = 4;
pub const ZC_LANDED: usize = 5;
pub const ZC_STAMP: usize = 6;
pub const ZC_GUEST: usize = 7;
/// A take of another caller's than alone mode's own looks (`take_end` with a foreign count): the
/// textures' takes, whose resets come before their marks here.
pub const ZC_FOREIGN: usize = 8;
/// Alone mode: the pages a look took marks of (`dirty`, `take`), by the walk's flip, `EPOCHS`
/// deep. A wait's snapshot made at an earlier flip counts them as written: the walk runs ahead
/// of the executor, and a later command's look took marks the snapshot still needed (its pages
/// left as the walk had read them although the CPU had written them since).
const EPOCHS: u64 = 4;
static RECENT: OnceLock<Vec<Vec<AtomicU64>>> = OnceLock::new();
/// Each `RECENT` record's words a look set (from zero), for `new_epoch` to clear only those
/// (`exec::lean_walk`: clearing the whole 3 MiB record every flip was ~2.9% of the walk's
/// thread, the stage that sets the pace, pf13 -174559).
static RECENT_SET: [parking_lot::Mutex<Vec<u32>>; EPOCHS as usize] = [const { parking_lot::Mutex::new(Vec::new()) }; EPOCHS as usize];
static EPOCH: AtomicU64 = AtomicU64::new(0);
/// Looks taken again before the range is hashed as before, and how long one waits for main's
/// takes under way to end.
const LOOK_TRIES: u32 = 8;
const QUIET_WAIT: Duration = Duration::from_millis(2);

/// Races counted: looks that gave up waiting for another caller's take, zero fills checked while
/// one was under way, and of those the pages found holding data (copied instead).
pub static RACES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `DS_NATIVE_WW_RACE_LOG=1` (diagnosis).
pub fn race_log() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_WW_RACE_LOG").ok().as_deref() == Some("1"))
}

/// Whether page `p` (a page number) holds a mark here not yet taken by a look (read only).
pub fn marked(p: u64) -> bool {
    let Some(bits) = BITS.get() else { return false };
    let (b, e) = (BASE.load(Ordering::Relaxed) >> 12, END.load(Ordering::Relaxed) >> 12);
    if p < b || p >= e {
        return false;
    }
    let i = (p - b) as usize;
    bits[i / 64].load(Ordering::SeqCst) >> (i % 64) & 1 != 0
}

/// Whether a take is under way now on another thread than the caller's (the executor's thread
/// calls this outside its own takes): the textures' takes or the look thread's, whose resets of
/// the OS's marks come before their zero marks are cleared and their marks made here.
pub fn take_in_flight() -> bool {
    IN_FLIGHT.load(Ordering::SeqCst) != 0
}

/// `DS_NATIVE_WW_RACE_FIX=0` (A/B): the races with other threads' takes left as they were, a zero
/// fill made without reading the page and a look that gave up waiting counting what it had.
pub fn race_fix() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_WW_RACE_FIX").ok().as_deref() != Some("0"))
}

/// `DS_NATIVE_SIM_RACE_US=<n>` (test): each take of the streamed textures' chunks (`tex::pre_take`,
/// on its own thread) spins n us between its reset of the OS's marks and its end here
/// (`take_end`), widening the window in which the executor's takes meet it (`RACES`). (With every
/// take of other callers' spinning, the textures' checks on the executor's way among them, a
/// boot had not reached its level after 8 minutes.)
pub fn sim_race_wait(counted: u64) {
    static US: OnceLock<u64> = OnceLock::new();
    let us = *US.get_or_init(|| std::env::var("DS_NATIVE_SIM_RACE_US").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    if us == 0 || counted < FOREIGN || std::thread::current().name() != Some("native-pretake") {
        return;
    }
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_micros(us) {
        std::hint::spin_loop();
    }
}

/// `RACES` as they stand.
pub fn races() -> [u64; 3] {
    std::array::from_fn(|i| RACES[i].load(Ordering::Relaxed))
}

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
    let lean = super::exec::lean_walk();
    for e in (cur + 1).max(f.saturating_sub(EPOCHS - 1))..=f {
        let slot = (e % EPOCHS) as usize;
        let set = std::mem::take(&mut *RECENT_SET[slot].lock());
        if lean {
            for &i in &set {
                if let Some(w) = r[slot].get(i as usize) {
                    w.store(0, Ordering::Relaxed);
                }
            }
        } else {
            for w in &r[slot] {
                w.store(0, Ordering::Relaxed);
            }
        }
        // (The list's room kept for the record's next flips.)
        let mut g = RECENT_SET[slot].lock();
        if g.is_empty() && g.capacity() < set.capacity() {
            let mut set = set;
            set.clear();
            *g = set;
        }
    }
    EPOCH.store(f, Ordering::SeqCst);
}

/// Pages a look took marks of, recorded for the snapshots (`RECENT`).
fn note_taken(pages: &[u64]) {
    let (Some(r), Some(_)) = (RECENT.get(), BITS.get()) else { return };
    let (b, e) = (BASE.load(Ordering::Relaxed) >> 12, END.load(Ordering::Relaxed) >> 12);
    let slot = (EPOCH.load(Ordering::SeqCst) % EPOCHS) as usize;
    let bits = &r[slot];
    let mut set: smallvec::SmallVec<[u32; 32]> = smallvec::SmallVec::new();
    for &p in pages {
        if p >= b && p < e {
            let i = (p - b) as usize;
            if bits[i / 64].fetch_or(1 << (i % 64), Ordering::SeqCst) == 0 {
                set.push((i / 64) as u32);
            }
        }
    }
    if !set.is_empty() {
        RECENT_SET[slot].lock().extend_from_slice(&set);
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
    // (The OS's marks of these pages are gone now: their zero marks go with them, whoever took.)
    zero_clear_pages(pages.iter().map(|&a| a >> 12), if counted >= FOREIGN { ZC_FOREIGN } else { ZC_TAKE });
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
    // (Their zero marks stay: pages GPU work wrote are left out of zero fills while its results
    // are pending, `Run::take_op`, and their landing clears the marks.)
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
    // (A look that gave up waiting for another caller's take under way, which may have reset marks
    // of pages here it has not yet marked: it takes what it has and tells its caller it cannot tell,
    // so the caller counts the range written. Counted; `DS_NATIVE_WW_RACE_LOG=1` logs the first
    // 400.)
    let gave_up = IN_FLIGHT.load(Ordering::SeqCst) >= FOREIGN;
    if gave_up {
        let n = RACES[0].fetch_add(1, Ordering::Relaxed);
        if race_log() && n < 400 {
            crate::info!("native exec: ww race: a look of {:#x}..{:#x} gave up waiting for another take under way ({} so far)", p0 << 12, p1 << 12, n + 1);
        }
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
    // (No zero marks cleared here: the OS's marks taken were cleared with them (`take_end`), and the
    // marks here come from commits, decommits, host writes and other takes, which clear or set
    // them themselves. Cleared here, a commit's own marks undid its zero marks at the next look:
    // 1.6 M pages copied from here as zeros by faults in a walk, run -070159.)
    note_taken(&v);
    out.extend(v);
    !(gave_up && race_fix())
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
        // (The OS's marks read without a take: their zero marks cleared here, `take` above.)
        zero_clear_pages(v.iter().copied(), ZC_LOOK);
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

/// `DS_NATIVE_ZERO_FILL=0` (diagnosis): no zero marks, a take's never-touched pages copied as
/// before.
pub fn zero_fill() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_ZERO_FILL").ok().as_deref() != Some("0"))
}

/// The zero marks' span in pages.
fn zero_span() -> (u64, u64) {
    (super::exec::SPAN_BASE >> 12, super::exec::SPAN_END >> 12)
}

/// The memory manager committed fresh host pages at guest [base, base + len), all zeros (the
/// pages whole inside it marked; the marks made at the first such commit, native on its own).
pub fn committed(base: u64, len: u64) {
    if !zero_fill() || !super::own() {
        return;
    }
    let (b, e) = zero_span();
    let z = ZERO.get_or_init(|| {
        if std::env::var("DS_NATIVE_ZERO_WHY").ok().as_deref() == Some("1") {
            let _ = ZWHY.set((0..(e - b) as usize).map(|_| std::sync::atomic::AtomicU8::new(0)).collect());
        }
        (0..((e - b) as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect()
    });
    let (p0, p1) = ((base.next_multiple_of(4096) >> 12).max(b), ((base + len) >> 12).min(e));
    if p1 > p0 {
        let n = zero_bits(z, b, p0, p1, true, 0);
        ZERO_STATS[0].fetch_add(n, Ordering::Relaxed);
    }
}

/// Guest [base, base + len) written or changed: its pages' zero marks cleared (`src`: `ZC_*`).
pub fn zero_clear(base: u64, len: u64, src: usize) {
    let Some(z) = ZERO.get() else { return };
    if len == 0 {
        return;
    }
    let (b, e) = zero_span();
    let (p0, p1) = ((base >> 12).max(b), (((base + len - 1) >> 12) + 1).min(e));
    if p1 <= p0 {
        return;
    }
    let n = zero_bits(z, b, p0, p1, false, src);
    if n > 0 {
        ZERO_CLEARS[src].fetch_add(n, Ordering::Relaxed);
    }
}

/// Pages (page numbers) written: their zero marks cleared (`src`: `ZC_*`).
pub fn zero_clear_pages(pages: impl Iterator<Item = u64>, src: usize) {
    let Some(z) = ZERO.get() else { return };
    let (b, e) = zero_span();
    let mut n = 0u64;
    for p in pages {
        if p >= b && p < e {
            let i = (p - b) as usize;
            let m = 1u64 << (i % 64);
            if z[i / 64].fetch_and(!m, Ordering::SeqCst) & m != 0 {
                n += 1;
                why_note(i, 2 + src as u8);
            }
        }
    }
    if n > 0 {
        ZERO_CLEARS[src].fetch_add(n, Ordering::Relaxed);
    }
}

/// Zero marks cleared so far, by `ZC_*`.
pub fn zero_clears() -> [u64; 9] {
    std::array::from_fn(|i| ZERO_CLEARS[i].load(Ordering::Relaxed))
}

/// Whether any page of [p0, p1) (page numbers) still holds its zero mark, read and not taken: a
/// take's run of pages with none is copied without asking the OS which of them were written
/// (`exec`'s takes; that query was ~4% of the executor's thread over a walk, run -185726). A mark
/// set just after this read (a fresh commit) only means the page is copied, as zeros.
pub fn zero_any(p0: u64, p1: u64) -> bool {
    let Some(z) = ZERO.get() else { return false };
    let (b, e) = zero_span();
    let (p0, p1) = (p0.max(b), p1.min(e));
    let mut p = p0;
    while p < p1 {
        let i = (p - b) as usize;
        let (w, o) = (i / 64, i % 64);
        let k = (64 - o as u64).min(p1 - p);
        let m = if k == 64 { u64::MAX } else { ((1u64 << k) - 1) << o };
        if z[w].load(Ordering::Relaxed) & m != 0 {
            return true;
        }
        p += k;
    }
    false
}

/// Whether page `p` (a page number) is still all zeros since its commit, its mark taken: the
/// caller fills the page's mirror with zeros instead of copying it.
pub fn zero_take(p: u64) -> bool {
    let Some(z) = ZERO.get() else { return false };
    let (b, e) = zero_span();
    if p < b || p >= e {
        return false;
    }
    let i = (p - b) as usize;
    let m = 1u64 << (i % 64);
    let hit = z[i / 64].fetch_and(!m, Ordering::SeqCst) & m != 0;
    if hit {
        ZERO_STATS[1].fetch_add(1, Ordering::Relaxed);
        why_note(i, 20);
    }
    hit
}

/// `DS_NATIVE_ZERO_WHY=1`: what last changed page `p`'s zero mark: 0 never marked, 1 marked at a
/// commit, 2 + `ZC_*` cleared by that, 20 taken as zeros; None when off.
pub fn zero_why(p: u64) -> Option<u8> {
    let w = ZWHY.get()?;
    let (b, e) = zero_span();
    (p >= b && p < e).then(|| w[(p - b) as usize].load(Ordering::Relaxed))
}

fn why_note(i: usize, v: u8) {
    if let Some(w) = ZWHY.get() {
        w[i].store(v, Ordering::Relaxed);
    }
}

/// [pages marked zero at commits, pages taken as zeros].
pub fn zero_stats() -> [u64; 2] {
    [ZERO_STATS[0].load(Ordering::Relaxed), ZERO_STATS[1].load(Ordering::Relaxed)]
}

/// Sets (`set`) or clears the zero marks of pages [p0, p1) (page numbers inside the span, `b` its
/// first); the bits changed.
fn zero_bits(z: &[AtomicU64], b: u64, p0: u64, p1: u64, set: bool, src: usize) -> u64 {
    let mut p = p0;
    let mut n = 0u64;
    while p < p1 {
        let i = (p - b) as usize;
        let (w, o) = (i / 64, i % 64);
        let k = (64 - o as u64).min(p1 - p);
        let m = if k == 64 { u64::MAX } else { ((1u64 << k) - 1) << o };
        let changed = if set { !z[w].fetch_or(m, Ordering::SeqCst) & m } else { z[w].fetch_and(!m, Ordering::SeqCst) & m };
        n += changed.count_ones() as u64;
        if ZWHY.get().is_some() {
            let mut c = changed;
            while c != 0 {
                why_note(w * 64 + c.trailing_zeros() as usize, if set { 1 } else { 2 + src as u8 });
                c &= c - 1;
            }
        }
        p += k;
    }
    n
}
