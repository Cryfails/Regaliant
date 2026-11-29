//! `tune sub_snap` (design-slabspike.md round 4): the pages the graphics command processor reads
//! for vertex-stage bindings (`tune rec_up`'s staged pages) as of the title's submission, not as of
//! our draw. The title rewrites a page in place after submitting the buffers that read it; the
//! command processor takes the submission 4-26 ms later.
//!
//! Mode 1 is the census: at `submit()` a sampled hash (16 cache lines) of each hot page; at the
//! draw the same sample again. Mode 2 copies the hot pages at `submit()` (an eager pre-image) and
//! `Exec::rec_up_run` stages from that copy. Mode 3 stages from memory as `rec_up` does and
//! compares the copy with memory at the draw. Needs `tune rec_up` 1 or more (the staging path is
//! the hook); mode 2 needs `rec_up` 2.

use super::resident::PAGE;
use parking_lot::Mutex;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// Most pages in the hot set.
const HOT_MAX: usize = 4096;
/// Flips a page stays hot after it was last staged.
const HOT_FLIPS: u64 = 2;
/// Lines logged by the census.
const LOG_MAX: u64 = 20;
/// Most bytes the copies of the submissions not run yet hold (modes 2 and 3): past it a
/// submission takes none (counted).
const LIVE_MAX: u64 = 64 << 20;

/// What a graphics submission holds from its `submit()`.
pub struct Img {
    mode: u8,
    at: Instant,
    /// The hot pages, sorted.
    pages: Vec<u64>,
    /// Their sampled hashes at the submission (mode 1).
    hashes: Vec<u64>,
    /// Their bytes at the submission, page after page (modes 2 and 3).
    data: Vec<u8>,
    /// `REL` at the submission: a release observed since may order later title writes first.
    rel: u64,
    /// The completed batch sequence at the submission (`exec::done_seq`): GPU work and deferred
    /// CP writes of batches after it may have stored into the pages since.
    done0: u64,
}

impl Drop for Img {
    fn drop(&mut self) {
        LIVE.fetch_sub(self.data.len() as u64, Ordering::Relaxed);
    }
}

/// Counters (indices below).
static SS: [AtomicU64; 18] = [const { AtomicU64::new(0) }; 18];
const S_SUBS: usize = 0;
const S_HOT: usize = 1;
const S_FLIPS: usize = 2;
const S_NS: usize = 3;
const S_CHK: usize = 4;
const S_CHG: usize = 5;
const S_CHK_REL: usize = 6;
const S_CHG_REL: usize = 7;
const S_MISS: usize = 8;
const S_MS: usize = 9;
const S_MS_N: usize = 10;
const S_HOT_MAX: usize = 11;
const S_SERVED: usize = 12;
const S_UNSERVED: usize = 13;
const S_CMP_PAGES: usize = 14;
const S_CMP_WORDS: usize = 15;
const S_BYTES: usize = 16;
const S_OVER: usize = 17;
/// Waits the CPU released that any command processor observed (`note_release`).
static REL: AtomicU64 = AtomicU64::new(0);
/// The newest `REL` the graphics queue's position depends on: its own releases, and at a wait on
/// another queue's write, every release observed by then (that writer may have passed one).
static DEP: AtomicU64 = AtomicU64::new(0);
/// Bytes the live images hold.
static LIVE: AtomicU64 = AtomicU64::new(0);
/// Lines logged by the check.
const CHECK_LOG_MAX: u64 = 32;
static CHECK_LOGGED: AtomicU64 = AtomicU64::new(0);

/// The last flip a submission was counted in.
static LAST_FLIP: AtomicU64 = AtomicU64::new(u64::MAX);
static LOGGED: AtomicU64 = AtomicU64::new(0);

/// The hot set the title thread copies: swapped whole, a brief lock.
static HOT: Mutex<Option<Arc<Vec<u64>>>> = Mutex::new(None);
/// Page -> the flip it was last staged in.
static HOT_PAGES: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);
/// By program: [checked, changed, checked after a release, changed after a release].
static PROGS: Mutex<Option<HashMap<u64, [u64; 4]>>> = Mutex::new(None);

struct Cur {
    img: Arc<Img>,
    index: u64,
}

thread_local! {
    static CUR: RefCell<Option<Cur>> = const { RefCell::new(None) };
    /// Pages staged since this thread's last submission start.
    static PENDING: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

#[inline]
fn sample(pg: u64) -> u64 {
    let mut h = 0u64;
    for k in 0..16u64 {
        let line = pg + k * (PAGE / 16);
        for j in 0..8u64 {
            let w = unsafe { std::ptr::read_volatile((line + 8 * j) as *const u64) };
            h = (h ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(5);
        }
    }
    h
}

/// At the title's `submit()` for the graphics queue: the submission's image, or None for mode 0
/// (the one load).
#[inline]
pub fn at_submit() -> Option<Arc<Img>> {
    let mode = super::tune::sub_snap();
    if mode == 0 {
        return None;
    }
    Some(take(mode.min(3) as u8))
}

#[cold]
fn take(mode: u8) -> Arc<Img> {
    let t0 = Instant::now();
    // (Both before any byte is read: a release or a completion after them only makes the image
    // stale for the pages it may touch.)
    let rel = REL.load(Ordering::SeqCst);
    let done0 = super::exec::done_seq();
    let mut hot = HOT.lock().clone();
    if mode != 1 && hot.as_ref().is_some_and(|h| LIVE.load(Ordering::Relaxed) + h.len() as u64 * PAGE > LIVE_MAX) {
        SS[S_OVER].fetch_add(1, Ordering::Relaxed);
        hot = None;
    }
    let mut img = Img { mode, at: t0, pages: Vec::new(), hashes: Vec::new(), data: Vec::new(), rel, done0 };
    if let Some(h) = hot {
        for &pg in h.iter() {
            if !super::cp::guest_readable(pg, PAGE) {
                continue;
            }
            img.pages.push(pg);
            if mode == 1 {
                img.hashes.push(sample(pg));
            } else {
                if img.data.capacity() == 0 {
                    img.data.reserve_exact(h.len() * PAGE as usize);
                }
                img.data.extend_from_slice(unsafe { std::slice::from_raw_parts(pg as *const u8, PAGE as usize) });
            }
        }
    }
    let n = img.pages.len() as u64;
    LIVE.fetch_add(img.data.len() as u64, Ordering::Relaxed);
    SS[S_SUBS].fetch_add(1, Ordering::Relaxed);
    SS[S_HOT].fetch_add(n, Ordering::Relaxed);
    SS[S_HOT_MAX].fetch_max(n, Ordering::Relaxed);
    SS[S_BYTES].fetch_add(img.data.len() as u64, Ordering::Relaxed);
    let flip = super::FRAMES.load(Ordering::Relaxed);
    if LAST_FLIP.swap(flip, Ordering::Relaxed) != flip {
        SS[S_FLIPS].fetch_add(1, Ordering::Relaxed);
    }
    SS[S_NS].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    Arc::new(img)
}

/// The command processor begins submission `index`: its image (None: none or mode 0) becomes this
/// thread's, and the hot set is published from the pages staged since.
#[inline]
pub fn enter(img: &Option<Arc<Img>>, index: u64) {
    match img {
        Some(i) => enter_img(i, index),
        None => {
            CUR.with(|c| {
                let mut c = c.borrow_mut();
                if c.is_some() {
                    *c = None;
                }
            });
        }
    }
}

#[cold]
fn enter_img(i: &Arc<Img>, index: u64) {
    CUR.with(|c| *c.borrow_mut() = Some(Cur { img: i.clone(), index }));
    publish();
}

/// After the submission: nothing of it is kept.
#[inline]
pub fn leave() {
    enter(&None, 0);
}

/// A wait the CPU released passed (or may have) on a command processor (`gfx`: the graphics
/// queue's or one of its workers): the title's writes before the label are legitimate for what
/// follows, so no image taken before this is used there.
#[inline]
pub fn note_release(gfx: bool) {
    let v = REL.fetch_add(1, Ordering::SeqCst) + 1;
    if gfx {
        DEP.fetch_max(v, Ordering::SeqCst);
    }
}

/// The graphics queue passed a wait on another queue's write: that queue may have passed a wait
/// the CPU released, so every release observed so far orders what follows.
#[inline]
pub fn note_gpu_wait(gfx: bool) {
    if gfx {
        let v = REL.load(Ordering::SeqCst);
        if v > DEP.load(Ordering::Relaxed) {
            DEP.fetch_max(v, Ordering::SeqCst);
        }
    }
}

/// A release that orders the current position was observed after `img`'s submission.
#[inline]
fn released(img: &Img) -> bool {
    DEP.load(Ordering::SeqCst) > img.rel
}

/// A submission with an image is running on this thread.
#[inline]
pub fn active() -> bool {
    CUR.with(|c| c.borrow().is_some())
}

/// Merges the staged pages into the hot set and publishes it (sorted, at most `HOT_MAX`, those
/// staged within the last `HOT_FLIPS` flips).
fn publish() {
    let now = super::FRAMES.load(Ordering::Relaxed);
    let fresh: Vec<u64> = PENDING.with(|p| std::mem::take(&mut *p.borrow_mut()));
    let mut g = HOT_PAGES.lock();
    let m = g.get_or_insert_with(HashMap::new);
    for pg in fresh {
        m.insert(pg, now);
    }
    m.retain(|_, f| *f + HOT_FLIPS >= now);
    let mut v: Vec<(u64, u64)> = m.iter().map(|(&p, &f)| (f, p)).collect();
    if v.len() > HOT_MAX {
        v.sort_unstable_by(|a, b| b.cmp(a));
        v.truncate(HOT_MAX);
        let keep: std::collections::HashSet<u64> = v.iter().map(|x| x.1).collect();
        m.retain(|p, _| keep.contains(p));
    }
    let mut pages: Vec<u64> = v.into_iter().map(|x| x.1).collect();
    pages.sort_unstable();
    drop(g);
    let mut h = HOT.lock();
    if h.as_ref().map(|a| a.as_slice()) != Some(pages.as_slice()) {
        *h = Some(Arc::new(pages));
    }
}

/// A read-only vertex-stage binding's dirty run [cx, ce) of program `prog` is being staged at a
/// draw (`Exec::rec_up_run`); `hot_ok`: no GPU work writes it. Notes the pages for the hot set and
/// runs the census on those in the submission's image.
pub fn run(prog: u64, cx: u64, ce: u64, hot_ok: bool) {
    CUR.with(|c| {
        let c = c.borrow();
        let Some(cur) = c.as_ref() else { return };
        let img = &*cur.img;
        let released = released(img);
        let mut pg = cx & !(PAGE - 1);
        while pg < ce {
            if hot_ok {
                PENDING.with(|p| p.borrow_mut().push(pg));
            }
            match img.pages.binary_search(&pg) {
                Err(_) => {
                    SS[S_MISS].fetch_add(1, Ordering::Relaxed);
                }
                // (Unmapped since the submission: not read.)
                Ok(_) if img.mode != 2 && !super::cp::guest_readable(pg, PAGE) => {}
                Ok(i) if img.mode == 1 => census(img, i, pg, prog, released, cur.index),
                Ok(_) if img.mode == 2 => {}
                Ok(i) => compare(img, i, pg, cx.max(pg), ce.min(pg + PAGE), prog, released, cur.index),
            }
            pg += PAGE;
        }
    });
}

fn census(img: &Img, i: usize, pg: u64, prog: u64, released: bool, index: u64) {
    let changed = img.mode == 1 && sample(pg) != img.hashes[i];
    let ms = img.at.elapsed().as_millis() as u64;
    SS[S_MS].fetch_add(ms, Ordering::Relaxed);
    SS[S_MS_N].fetch_add(1, Ordering::Relaxed);
    let (k, kc) = if released { (S_CHK_REL, S_CHG_REL) } else { (S_CHK, S_CHG) };
    SS[k].fetch_add(1, Ordering::Relaxed);
    {
        let mut g = PROGS.lock();
        let e = g.get_or_insert_with(HashMap::new).entry(prog).or_insert([0; 4]);
        e[if released { 2 } else { 0 }] += 1;
        if changed {
            e[if released { 3 } else { 1 }] += 1;
        }
    }
    if changed {
        SS[kc].fetch_add(1, Ordering::Relaxed);
        if LOGGED.fetch_add(1, Ordering::Relaxed) < LOG_MAX {
            crate::info!(
                "gpu: sub_snap census: program {prog:#018x} vertex data page {pg:#x} written after submission {index} (flip {}), {ms} ms after it, {} a released wait",
                super::FRAMES.load(Ordering::Relaxed),
                if released { "after" } else { "before" }
            );
        }
    }
}

/// Mode 2 and 3 at a draw: the page's bytes in [lo, hi) in the image against memory now; counted
/// by program like the census, the differing words too.
#[allow(clippy::too_many_arguments)]
fn compare(img: &Img, i: usize, pg: u64, lo: u64, hi: u64, prog: u64, released: bool, index: u64) {
    let base = i * PAGE as usize;
    let mut diff = 0u64;
    let mut first = None;
    let mut a = lo & !3;
    while a < hi {
        let old = u32::from_le_bytes(img.data[base + (a - pg) as usize..][..4].try_into().unwrap());
        let now = unsafe { std::ptr::read_volatile(a as *const u32) };
        if old != now {
            diff += 1;
            first.get_or_insert((a, old, now));
        }
        a += 4;
    }
    SS[S_CMP_PAGES].fetch_add(1, Ordering::Relaxed);
    SS[S_CMP_WORDS].fetch_add(diff, Ordering::Relaxed);
    let ms = img.at.elapsed().as_millis() as u64;
    SS[S_MS].fetch_add(ms, Ordering::Relaxed);
    SS[S_MS_N].fetch_add(1, Ordering::Relaxed);
    SS[if released { S_CHK_REL } else { S_CHK }].fetch_add(1, Ordering::Relaxed);
    {
        let mut g = PROGS.lock();
        let e = g.get_or_insert_with(HashMap::new).entry(prog).or_insert([0; 4]);
        e[if released { 2 } else { 0 }] += 1;
        if diff != 0 {
            e[if released { 3 } else { 1 }] += 1;
        }
    }
    if let Some((a, old, now)) = first {
        SS[if released { S_CHG_REL } else { S_CHG }].fetch_add(1, Ordering::Relaxed);
        if CHECK_LOGGED.fetch_add(1, Ordering::Relaxed) < CHECK_LOG_MAX {
            crate::info!(
                "gpu: sub_snap check: program {prog:#018x} page {pg:#x} submission {index} (flip {}): {diff} words differ, {ms} ms after the submission, first {a:#x}: {old:#x} -> {now:#x}, {} a released wait",
                super::FRAMES.load(Ordering::Relaxed),
                if released { "after" } else { "before" }
            );
        }
    }
}

/// Mode 2: where the submission's copy of page `pg` is (None: not in it, not mode 2, a release
/// observed since the submission orders this position (`released`), or `port_wrote(done0)`: GPU
/// work or a CP write may have stored into it since; current memory is read as before). Counted.
pub fn page_src(pg: u64, port_wrote: impl FnOnce(u64) -> bool) -> Option<*const u8> {
    CUR.with(|c| {
        let c = c.borrow();
        let img = &*c.as_ref()?.img;
        if img.mode != 2 {
            return None;
        }
        if released(img) {
            SS[S_UNSERVED].fetch_add(1, Ordering::Relaxed);
            return None;
        }
        match img.pages.binary_search(&pg) {
            Ok(_) if port_wrote(img.done0) => {
                SS[S_UNSERVED].fetch_add(1, Ordering::Relaxed);
                None
            }
            Ok(i) => {
                SS[S_SERVED].fetch_add(1, Ordering::Relaxed);
                Some(unsafe { img.data.as_ptr().add(i * PAGE as usize) })
            }
            Err(_) => {
                SS[S_UNSERVED].fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    })
}

/// Status line of `tune sub_snap` (empty when off and nothing counted).
pub fn line() -> String {
    let mode = super::tune::sub_snap();
    let v: Vec<u64> = SS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    if v.iter().all(|&x| x == 0) {
        return String::new();
    }
    let per = |a: u64, b: u64| if b == 0 { 0.0 } else { a as f64 / b as f64 };
    let mut out = format!(
        "    `sub_snap` (mode {mode}): {} graphics submissions in {} flips ({:.2} a flip), hot set {:.0} pages a submission (largest {}), {:.0} us at submit; vertex data written after submission, before the draw: {} of {} pages before a released wait, {} of {} after one; {} staged pages not in the hot set; {:.1} ms from submission to draw; mode 2: {} pages from the submission's copy, {} from memory ({} MB copied, {} submissions over the {} MB bound); mode 3: {} pages compared, {} differing words; SGPR data: not counted\n",
        v[S_SUBS],
        v[S_FLIPS],
        per(v[S_SUBS], v[S_FLIPS]),
        per(v[S_HOT], v[S_SUBS]),
        v[S_HOT_MAX],
        per(v[S_NS], v[S_SUBS]) / 1000.0,
        v[S_CHG],
        v[S_CHK],
        v[S_CHG_REL],
        v[S_CHK_REL],
        v[S_MISS],
        per(v[S_MS], v[S_MS_N]),
        v[S_SERVED],
        v[S_UNSERVED],
        v[S_BYTES] >> 20,
        v[S_OVER],
        LIVE_MAX >> 20,
        v[S_CMP_PAGES],
        v[S_CMP_WORDS],
    );
    if let Some(m) = PROGS.lock().as_ref() {
        let mut p: Vec<_> = m.iter().collect();
        p.sort_by_key(|(h, e)| (std::cmp::Reverse(e[1] + e[3]), **h));
        for (h, e) in p.into_iter().take(8) {
            out.push_str(&format!("      program {h:#018x}: changed {} of {} (after a release {} of {})\n", e[1], e[0], e[3], e[2]));
        }
    }
    out
}
