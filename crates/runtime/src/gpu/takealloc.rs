//! `take_by_alloc` (`DS_TAKE_BY_ALLOC`), mode 1, the census: would the GPU arena's allocation table
//! (`engine::alloc_entry_of`: per MiB, generation << 32 | high-water mark) tell that a run's pages
//! were not written since their last take? Before a front end 2 take `predict` says, per page of
//! the run, "quiet" (no allocation touched it since the last take that covered it) or "fresh";
//! after the take `compare` counts the pages the write watch found written. A page found written
//! while predicted quiet is a mismatch (an in-place update with no allocation event), by the age of
//! its MiB's last allocation event. Nothing here changes what a take does. Mode 0: one relaxed load.
//!
//! Snapshots are stored from the entry read BEFORE the take, so an allocation that races the take
//! shows as fresh at the next one. A MiB's whole-MiB take sets `whole`; a take of part of a MiB
//! (the edges of a run) sets per-page snapshots (`pages`), which win over `whole`.

use super::resident::PAGE;
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::sync::OnceLock;

const MIB: u64 = 1 << 20;
const PAGES_PER_MIB: usize = (MIB / PAGE) as usize;
const SEEN: u64 = 1 << 63;
const KINDS: usize = 4;
const CLASSES: usize = 3;
const SIZES: usize = 3;
const AGES: usize = 6;
/// Counters per (kind, class, size, predicted): takes, pages, ns, takes that found writes, pages found written.
const PER: usize = 5;
const KEYS: usize = KINDS * CLASSES * SIZES * 2;
/// Thread-local layout: the keyed counters, then [arena pages predicted quiet, arena pages predicted fresh,
/// fresh pages found written, takes compared, mismatch pages], then per owner [takes, pages, ns].
const T_EXTRA: usize = KEYS * PER;
const T_OWNER: usize = T_EXTRA + 5;
const T_LEN: usize = T_OWNER + 256 * 3;
const KIND_NAMES: [&str; KINDS] = ["gfx main", "gfx par", "acb queue", "other"];
const CLASS_NAMES: [&str; CLASSES] = ["arena-only", "mixed", "other owner"];
const SIZE_NAMES: [&str; SIZES] = ["<=16 pages", "<=256", "larger"];

#[inline]
pub fn on() -> bool {
    super::tune::take_by_alloc() != 0
}

struct Tables {
    whole: &'static [AtomicU64],
    last: &'static [AtomicU64],
    chg: &'static [AtomicU32],
    pages: &'static [AtomicPtr<AtomicU64>],
}

fn zeroed<T>(n: usize) -> &'static [T] {
    let layout = std::alloc::Layout::array::<T>(n).expect("layout");
    // (All-zero is a valid atomic integer and a null pointer; the pages are committed on first touch.)
    let p = unsafe { std::alloc::alloc_zeroed(layout) } as *const T;
    assert!(!p.is_null(), "takealloc tables");
    unsafe { std::slice::from_raw_parts(p, n) }
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let n = crate::engine::MIB_ENTRIES as usize;
        Tables { whole: zeroed(n), last: zeroed(n), chg: zeroed(n), pages: zeroed(n) }
    })
}

/// The census runs only with the hooks it reads in place and no missed allocations.
fn active() -> bool {
    static READY: AtomicBool = AtomicBool::new(false);
    if !READY.load(Ordering::Relaxed) {
        if !(crate::titlefix::applied("engine map (arena allocations)") && crate::titlefix::applied("engine map (arena tag frees)")) {
            return false;
        }
        READY.store(true, Ordering::Relaxed);
    }
    crate::engine::table_misses().0 == 0
}

/// The pages [first, end) (indices in the MiB) an allocation event since snapshot `s` touched, for the
/// MiB's entry `e`. A generation change: every page below the new mark; otherwise the pages from the
/// old mark's page up to the new mark. An empty span: quiet.
fn fresh_span(s: u64, e: u64) -> (usize, usize) {
    let (gs, hs) = ((s & !SEEN) >> 32, (s & 0x1F_FFFF) as usize);
    let (ge, he) = ((e & !SEEN) >> 32, (e & 0x1F_FFFF) as usize);
    let end = he.div_ceil(PAGE as usize);
    if ge == gs && he <= hs {
        return (0, 0);
    }
    let first = if ge != gs { 0 } else { hs / PAGE as usize };
    (first, end.max(first))
}

/// Whether page `i` of a MiB is fresh: no snapshot, or inside the span.
fn page_fresh(s: u64, e: u64, i: usize) -> bool {
    if s & SEEN == 0 {
        return true;
    }
    let (a, b) = fresh_span(s, e);
    i >= a && i < b
}

fn age_bucket(age: u64) -> usize {
    match age {
        0 => 0,
        1 => 1,
        2..=3 => 2,
        4..=7 => 3,
        8..=15 => 4,
        _ => 5,
    }
}

fn size_class(pages: u64) -> usize {
    if pages <= 16 {
        0
    } else if pages <= 256 {
        1
    } else {
        2
    }
}

fn page_snaps(t: &Tables, m: usize) -> Option<&'static [AtomicU64]> {
    let p = t.pages[m].load(Ordering::Acquire);
    (!p.is_null()).then(|| unsafe { std::slice::from_raw_parts(p as *const AtomicU64, PAGES_PER_MIB) })
}

fn page_snaps_or_make(t: &Tables, m: usize) -> &'static [AtomicU64] {
    if let Some(s) = page_snaps(t, m) {
        return s;
    }
    let fresh = zeroed::<AtomicU64>(PAGES_PER_MIB).as_ptr() as *mut AtomicU64;
    match t.pages[m].compare_exchange(std::ptr::null_mut(), fresh, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => unsafe { std::slice::from_raw_parts(fresh as *const AtomicU64, PAGES_PER_MIB) },
        Err(p) => unsafe { std::slice::from_raw_parts(p as *const AtomicU64, PAGES_PER_MIB) },
    }
}

/// The snapshot page `i` of MiB `m` is compared with: its own, else the whole-MiB one.
fn snap_of(w: u64, snaps: Option<&[AtomicU64]>, i: usize) -> u64 {
    match snaps {
        Some(sn) => match sn[i].load(Ordering::Relaxed) {
            0 => w,
            v => v,
        },
        None => w,
    }
}

#[derive(Default)]
struct Pending {
    on: bool,
    ta: u64,
    tb: u64,
    kind: usize,
    class: usize,
    quiet_run: bool,
    /// Bit per page of the run: predicted quiet (arena pages only).
    quiet: Vec<u64>,
    arena_pages: u64,
    quiet_pages: u64,
    /// Per MiB of the run: (MiB, entry read before the take (0: not the arena), whole MiB, age bucket).
    mibs: Vec<(u64, u64, bool, u8)>,
    /// Per MiB of the run: (owner, pages).
    owners: Vec<(u8, u64)>,
}

thread_local! {
    static PEND: RefCell<Pending> = RefCell::new(Pending::default());
    static LOCAL: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    static LOCAL_N: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static PLACE_LOCAL: std::cell::Cell<[u64; KINDS * 4]> = const { std::cell::Cell::new([0; KINDS * 4]) };
    static PLACE_N: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

static KEYED: [AtomicU64; KEYS * PER] = [const { AtomicU64::new(0) }; KEYS * PER];
static EXTRA: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static BY_OWNER: [AtomicU64; 256 * 3] = [const { AtomicU64::new(0) }; 256 * 3];
/// Pages found written in a run's page predicted quiet, by the age of its MiB's last allocation event.
static MISMATCH: [AtomicU64; AGES] = [const { AtomicU64::new(0) }; AGES];
static MISMATCH_LOGGED: AtomicU64 = AtomicU64::new(0);
/// Per kind: full placements, on arena-only ranges, answerable by the gate (every page quiet, age >= 2),
/// and of those with every page valid.
static PLACES: [AtomicU64; KINDS * 4] = [const { AtomicU64::new(0) }; KINDS * 4];

/// Before a take of [ta, tb) (`fe2::take_run`): the prediction. `kind`: the caller class (`fe2`).
/// Returns whether `compare` must follow (false with the switch off: one relaxed load).
pub fn predict(ta: u64, tb: u64, frame: u64, kind: usize) -> bool {
    if !on() {
        return false;
    }
    PEND.with(|p| p.borrow_mut().on = false);
    if tb <= ta || !active() {
        return true;
    }
    let arena = crate::engine::arena_owner();
    if arena == 0 {
        return true;
    }
    let t = tables();
    PEND.with(|p| {
        let mut p = p.borrow_mut();
        let pages = (tb - ta) / PAGE;
        p.on = true;
        p.ta = ta;
        p.tb = tb;
        p.kind = kind.min(KINDS - 1);
        p.quiet.clear();
        p.quiet.resize((pages as usize).div_ceil(64), 0);
        p.arena_pages = 0;
        p.quiet_pages = 0;
        p.mibs.clear();
        p.owners.clear();
        let mut m = ta >> 20;
        while m <= (tb - 1) >> 20 {
            let (ms, me) = (m << 20, (m + 1) << 20);
            let (a, b) = (ta.max(ms), tb.min(me));
            let n = (b - a) / PAGE;
            let o = crate::engine::owner(ms);
            p.owners.push((o, n));
            if o != arena || m >= crate::engine::MIB_ENTRIES {
                p.mibs.push((m, 0, false, 0));
                m += 1;
                continue;
            }
            let mi = m as usize;
            let e = crate::engine::alloc_entry_of(m) | SEEN;
            // (The age of the MiB's last allocation event: the flip this entry was last seen to
            // change, by any thread's take or placement count.)
            if t.last[mi].swap(e, Ordering::Relaxed) != e {
                t.chg[mi].store(frame as u32, Ordering::Relaxed);
            }
            let age = frame.saturating_sub(t.chg[mi].load(Ordering::Relaxed) as u64);
            let whole = a == ms && b == me;
            let w = t.whole[mi].load(Ordering::Relaxed);
            let snaps = page_snaps(t, mi);
            let mut x = a;
            while x < b {
                let i = ((x - ms) / PAGE) as usize;
                if !page_fresh(snap_of(w, snaps, i), e, i) {
                    let r = ((x - ta) / PAGE) as usize;
                    p.quiet[r / 64] |= 1 << (r % 64);
                    p.quiet_pages += 1;
                }
                x += PAGE;
            }
            p.arena_pages += n;
            p.mibs.push((m, e, whole, age_bucket(age) as u8));
            m += 1;
        }
        p.class = if p.arena_pages == pages {
            0
        } else if p.arena_pages == 0 {
            2
        } else {
            1
        };
        p.quiet_run = p.arena_pages != 0 && p.quiet_pages == p.arena_pages;
    });
    true
}

/// After the take: counts what it found against the prediction and stores the snapshots.
pub fn compare(written: &[u64], ns: u64, ok: bool) {
    let go = PEND.with(|p| {
        let mut p = p.borrow_mut();
        let was = p.on;
        p.on = false;
        was && ok
    });
    if !go {
        return;
    }
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        if l.is_empty() {
            l.resize(T_LEN, 0);
        }
        PEND.with(|p| {
            let p = p.borrow();
            let pages = (p.tb - p.ta) / PAGE;
            let key = ((p.kind * CLASSES + p.class) * SIZES + size_class(pages)) * 2 + p.quiet_run as usize;
            let k = key * PER;
            l[k] += 1;
            l[k + 1] += pages;
            l[k + 2] += ns;
            if !written.is_empty() {
                l[k + 3] += 1;
            }
            l[k + 4] += written.len() as u64;
            l[T_EXTRA] += p.quiet_pages;
            l[T_EXTRA + 1] += p.arena_pages - p.quiet_pages;
            l[T_EXTRA + 3] += 1;
            let m0 = p.ta >> 20;
            let arena = crate::engine::arena_owner();
            for &pg in written {
                if pg < p.ta || pg >= p.tb {
                    continue;
                }
                let r = ((pg - p.ta) / PAGE) as usize;
                if p.quiet[r / 64] >> (r % 64) & 1 != 0 {
                    let age = p.mibs.get(((pg >> 20) - m0) as usize).map_or(0, |x| x.3 as usize);
                    l[T_EXTRA + 4] += 1;
                    MISMATCH[age].fetch_add(1, Ordering::Relaxed);
                    if MISMATCH_LOGGED.fetch_add(1, Ordering::Relaxed) < 20 {
                        crate::warn!(
                            "take_by_alloc: page {pg:#x} (owner {}) written while predicted quiet (MiB age bucket {age}; run {:#x}..{:#x}, {} pages)",
                            crate::engine::owner(pg),
                            p.ta,
                            p.tb,
                            pages
                        );
                    }
                } else if crate::engine::owner(pg) == arena {
                    l[T_EXTRA + 2] += 1;
                }
            }
            if let Some(&(o, _)) = p.owners.first() {
                let q = T_OWNER + o as usize * 3;
                l[q] += 1;
                l[q + 2] += ns;
            }
            for &(o, n) in &p.owners {
                l[T_OWNER + o as usize * 3 + 1] += n;
            }
            // The snapshots, from the entries read before the take.
            let t = tables();
            for &(m, e, whole, _) in p.mibs.iter() {
                if e == 0 {
                    continue;
                }
                let mi = m as usize;
                let (ms, me) = (m << 20, (m + 1) << 20);
                let (a, b) = (p.ta.max(ms), p.tb.min(me));
                if whole {
                    t.whole[mi].store(e, Ordering::Relaxed);
                    if let Some(sn) = page_snaps(t, mi) {
                        for s in sn {
                            s.store(0, Ordering::Relaxed);
                        }
                    }
                } else {
                    let sn = page_snaps_or_make(t, mi);
                    let mut x = a;
                    while x < b {
                        sn[((x - ms) / PAGE) as usize].store(e, Ordering::Relaxed);
                        x += PAGE;
                    }
                }
            }
        });
    });
    let n = LOCAL_N.with(|c| {
        c.set(c.get() + 1);
        c.get()
    });
    if n >= 1024 {
        flush_local();
    }
}

fn flush_local() {
    LOCAL_N.with(|c| c.set(0));
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        for (i, v) in l.iter_mut().enumerate() {
            if *v == 0 {
                continue;
            }
            let a = if i < T_EXTRA {
                &KEYED[i]
            } else if i < T_OWNER {
                &EXTRA[i - T_EXTRA]
            } else {
                &BY_OWNER[i - T_OWNER]
            };
            a.fetch_add(*v, Ordering::Relaxed);
            *v = 0;
        }
    });
}

/// A full placement of [lo, hi) (`Exec::fe2_place_inner`): the gate's answer, counted. Every page in
/// the arena and quiet for at least 2 flips by the table, and (the last count) every page valid.
pub fn place(lo: u64, hi: u64, frame: u64, kind: usize) {
    if hi <= lo || !active() {
        return;
    }
    let arena = crate::engine::arena_owner();
    if arena == 0 {
        return;
    }
    let t = tables();
    let k = kind.min(KINDS - 1) * 4;
    let mut arena_only = true;
    let mut quiet = true;
    let mut m = lo >> 20;
    while m <= (hi - 1) >> 20 {
        let ms = m << 20;
        if m >= crate::engine::MIB_ENTRIES || crate::engine::owner(ms) != arena {
            arena_only = false;
            break;
        }
        let mi = m as usize;
        let e = crate::engine::alloc_entry_of(m) | SEEN;
        let age = if t.last[mi].load(Ordering::Relaxed) == e { frame.saturating_sub(t.chg[mi].load(Ordering::Relaxed) as u64) } else { 0 };
        if age < 2 {
            quiet = false;
        } else if quiet {
            let w = t.whole[mi].load(Ordering::Relaxed);
            let snaps = page_snaps(t, mi);
            let (a, b) = (lo.max(ms), hi.min(ms + MIB));
            let mut x = a;
            while x < b {
                let i = ((x - ms) / PAGE) as usize;
                if page_fresh(snap_of(w, snaps, i), e, i) {
                    quiet = false;
                    break;
                }
                x += PAGE;
            }
        }
        m += 1;
    }
    let valid = arena_only && quiet && {
        let mut x = lo & !(PAGE - 1);
        let mut all = true;
        while x < hi {
            if !super::fe2::page_valid(x) {
                all = false;
                break;
            }
            x += PAGE;
        }
        all
    };
    PLACE_LOCAL.with(|c| {
        let mut v = c.get();
        v[k] += 1;
        v[k + 1] += arena_only as u64;
        v[k + 2] += (arena_only && quiet) as u64;
        v[k + 3] += valid as u64;
        c.set(v);
    });
    let n = PLACE_N.with(|c| {
        c.set(c.get() + 1);
        c.get()
    });
    if n >= 1024 {
        PLACE_N.with(|c| c.set(0));
        PLACE_LOCAL.with(|c| {
            for (a, v) in PLACES.iter().zip(c.get().iter()) {
                a.fetch_add(*v, Ordering::Relaxed);
            }
            c.set([0; KINDS * 4]);
        });
    }
}

/// The census lines for the profile report (empty with the switch off).
pub fn report() -> String {
    if !on() {
        return String::new();
    }
    let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
    let (missed, compared) = crate::engine::table_misses();
    let mut out = format!(
        "    take_by_alloc census (`DS_TAKE_BY_ALLOC`): {}; allocations the table missed (ADV[4]) {missed} of {compared} cursors compared; arena pages predicted quiet {}, fresh {} (fresh found written {}); mismatches (pages written where quiet was predicted) {}\n",
        if !active() {
            "gated off (hooks not applied or table misses)"
        } else if crate::engine::census_on() {
            "running"
        } else {
            "running, table misses not measured (`DS_ENGINE_CENSUS` off)"
        },
        g(&EXTRA[0]),
        g(&EXTRA[1]),
        g(&EXTRA[2]),
        g(&EXTRA[4])
    );
    let mm: Vec<String> = ["0", "1", "2-3", "4-7", "8-15", "16+"].iter().enumerate().map(|(i, n)| format!("age {n} flips: {}", g(&MISMATCH[i]))).collect();
    out += &format!("    take_by_alloc mismatches by age of the MiB's last allocation: {}\n", mm.join(", "));
    for kind in 0..KINDS {
        for class in 0..CLASSES {
            for size in 0..SIZES {
                let mut parts = Vec::new();
                let mut any = false;
                for q in 0..2 {
                    let k = (((kind * CLASSES + class) * SIZES + size) * 2 + q) * PER;
                    let (takes, pages, ns, tw, pw) = (g(&KEYED[k]), g(&KEYED[k + 1]), g(&KEYED[k + 2]), g(&KEYED[k + 3]), g(&KEYED[k + 4]));
                    any |= takes != 0;
                    parts.push(format!(
                        "predicted {}: {takes} takes, {pages} pages, {:.1} us each, {tw} found writes, {pw} pages written",
                        if q == 1 { "quiet" } else { "fresh" },
                        ns as f64 / 1e3 / takes.max(1) as f64
                    ));
                }
                if any {
                    out += &format!("    take_by_alloc {} / {} / {}: {}\n", KIND_NAMES[kind], CLASS_NAMES[class], SIZE_NAMES[size], parts.join("; "));
                }
            }
        }
    }
    let mut owners: Vec<(usize, u64)> = (0..256).filter(|&o| g(&BY_OWNER[o * 3]) != 0).map(|o| (o, g(&BY_OWNER[o * 3 + 2]))).collect();
    owners.sort_by_key(|x| std::cmp::Reverse(x.1));
    let top: Vec<String> = owners.iter().take(8).map(|&(o, ns)| format!("owner {o}: {} takes, {} pages, {:.1} ms", g(&BY_OWNER[o * 3]), g(&BY_OWNER[o * 3 + 1]), ns as f64 / 1e6)).collect();
    if !top.is_empty() {
        out += &format!("    take_by_alloc takes by owner of the run's first MiB (arena owner {}): {}\n", crate::engine::arena_owner(), top.join("; "));
    }
    for (kind, name) in KIND_NAMES.iter().enumerate() {
        let k = kind * 4;
        if g(&PLACES[k]) != 0 {
            out += &format!(
                "    take_by_alloc full placements ({name}): {}, on arena-only ranges {}, the gate could answer (all quiet, age >= 2) {}, with every page valid {}\n",
                g(&PLACES[k]),
                g(&PLACES[k + 1]),
                g(&PLACES[k + 2]),
                g(&PLACES[k + 3])
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn ent(g: u64, hwm: u64) -> u64 {
        g << 32 | hwm | SEEN
    }

    #[test]
    fn unseen_page_is_fresh() {
        assert!(page_fresh(0, ent(1, 0x3000), 0));
        assert!(page_fresh(0, 0, 200));
    }

    #[test]
    fn same_generation_only_new_allocation_is_fresh() {
        let s = ent(5, 0x2800); // mark inside page 2
        assert!(!page_fresh(s, ent(5, 0x2800), 0));
        assert!(!page_fresh(s, ent(5, 0x2800), 2));
        // The mark moved within page 2 and into page 3: pages 2 and 3 fresh, 0 and 1 quiet.
        let e = ent(5, 0x3100);
        assert!(!page_fresh(s, e, 0));
        assert!(!page_fresh(s, e, 1));
        assert!(page_fresh(s, e, 2));
        assert!(page_fresh(s, e, 3));
        assert!(!page_fresh(s, e, 4));
        // A mark on a page boundary: that page is untouched until the mark moves.
        let s = ent(5, 0x2000);
        assert!(!page_fresh(s, ent(5, 0x2000), 2));
        assert!(page_fresh(s, ent(5, 0x2001), 2));
    }

    #[test]
    fn new_generation_everything_below_the_mark_is_fresh() {
        let s = ent(5, 0xff000);
        let e = ent(6, 0x2000);
        assert!(page_fresh(s, e, 0));
        assert!(page_fresh(s, e, 1));
        assert!(!page_fresh(s, e, 2));
        assert!(!page_fresh(s, e, 100));
    }

    #[test]
    fn age_and_size_buckets() {
        let b: Vec<usize> = [0, 1, 2, 3, 4, 7, 8, 15, 16, 1000].iter().map(|&a| age_bucket(a)).collect();
        assert_eq!(b, [0, 1, 2, 2, 3, 3, 4, 4, 5, 5]);
        assert_eq!([size_class(1), size_class(16), size_class(17), size_class(256), size_class(257)], [0, 0, 1, 1, 2]);
    }
}
