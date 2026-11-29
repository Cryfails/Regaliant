//! `take_by_alloc` (`DS_TAKE_BY_ALLOC`), mode 1, the census v2: allocation-aware coherence per page,
//! closed by first use. Nothing here changes what a take or a placement does (mode 0: one relaxed
//! load); every take still runs and is compared with the prediction.
//!
//! State: the inserted allocation code (`engine::alloc_insert_code`) stamps every page it places an
//! allocation in with the epoch (`engine::pev_block`, `mev_of`). Here, per arena MiB (made on first
//! take), three tables of 256 closing records and 7 whole-MiB ones (`Blk`): a page is "closed" when a
//! take or upload read it after its last allocation event under one of the closing points (variants):
//!   0 "bound": a bounded binding of an executor whose view is past the stamp covered the page;
//!   1-5 "lag D": a take found it D title submissions (1, 2, 4, 8, 39) after the stamp;
//!   6 "frame": a take found it at least 2 flips after the stamp's flip.
//! A page is predicted quiet under a variant when its record matches its generation and stamp; a page
//! never stamped, above its MiB's mark, or in a MiB with no block is "unowned" and always open. After
//! each take `compare` counts, per variant, pages found written while predicted quiet (mismatches), by
//! the age of the stamp and the tag class, the histogram of how late after the allocation pages are
//! still written, writes to unowned pages, and what a take skipping the quiet pages would save by the
//! cost model. `place` counts, per variant, the full placements whose pages are all quiet and valid.

use super::resident::PAGE;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicU8, Ordering};
use std::sync::OnceLock;

const MIB: u64 = 1 << 20;
const PPM: usize = (MIB / PAGE) as usize;
const NV: usize = 7;
const FULL: u32 = (1 << NV) - 1;
const VAR_NAMES: [&str; NV] = ["bound (by binding)", "lag 1", "lag 2", "lag 4", "lag 8", "lag 39 (~a flip)", "frame (after the next flip)"];
const LAGS: [u64; 5] = [1, 2, 4, 8, 39];
const NC: usize = 4;
const TAG_NAMES: [&str; NC] = ["per-frame", "long-lived", "other tag", "untagged"];
const AGES: usize = 6;
const AGE_NAMES: [&str; AGES] = ["0", "1", "2-3", "4-7", "8-15", "16+"];
const LATES: usize = 8;
const LATE_NAMES: [&str; LATES] = ["0", "1", "2-3", "4-7", "8-15", "16-38", "39+", "no earlier take"];
const KINDS: usize = 4;
const CLASSES: usize = 3;
const SIZES: usize = 3;
const KIND_NAMES: [&str; KINDS] = ["gfx main", "gfx par", "acb queue", "other"];
const CLASS_NAMES: [&str; CLASSES] = ["arena-only", "mixed", "other owner"];
const SIZE_NAMES: [&str; SIZES] = ["<=16 pages", "<=256", "larger"];
/// Cost model of a take (ns; the fit to the arena-only classes of design-l1v2.md 1d).
const FIXED_Q: i64 = 2800;
const FIXED_W: i64 = 8000;
const SCAN_CNS: i64 = 245;
const WRITTEN_NS: i64 = 160;
/// Quiet gaps shorter than this (pages) are merged into one take.
const MERGE_GAP: usize = 1024;

// Counter layout (thread-local, flushed to `G`).
const PER: usize = 5; // takes, pages, ns, takes that found writes, pages found written
const KEYS: usize = KINDS * CLASSES * SIZES;
const O_KEYED: usize = 0;
const VPER: usize = 8; // quiet pages, takes fully quiet, sub-runs, span pages, saved ns (i64), open pages in binding, of them found written, mismatches
const O_VAR: usize = O_KEYED + KEYS * PER;
const O_MM: usize = O_VAR + NV * VPER;
const O_LATE: usize = O_MM + NV * NC * AGES;
const O_UNOWN: usize = O_LATE + LATES; // per tag class: pages scanned unowned, found written
const O_MISC: usize = O_UNOWN + NC * 2; // takes compared, arena pages, owned pages, pages in MiBs with no block, owned pages never stamped, census ns
const O_OWNER: usize = O_MISC + 6;
const T_LEN: usize = O_OWNER + 256 * 3;
const PPK: usize = 2 + 2 * NV;

#[inline]
pub fn on() -> bool {
    super::tune::take_by_alloc() != 0
}

// One block per arena MiB: 256 records each of the variants 0 (gn << 32 | stamp), 1-5 (gen16 << 48 |
// lag16 << 32 | stamp) and 6 (as 0), then the whole-MiB ones per variant (gn << 32 | the MiB's latest
// stamp: every owned page closed).
const O_CA: usize = 0;
const O_CB: usize = PPM;
const O_CC: usize = 2 * PPM;
const O_MCL: usize = 3 * PPM;
const BLK: usize = 3 * PPM + NV;

struct Tables {
    blk: &'static [AtomicPtr<AtomicU64>],
    tagc: &'static [AtomicU8],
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
        Tables { blk: zeroed(n), tagc: zeroed(n) }
    })
}

fn blocks(t: &Tables, m: usize) -> Option<&'static [AtomicU64]> {
    let p = t.blk[m].load(Ordering::Acquire);
    (!p.is_null()).then(|| unsafe { std::slice::from_raw_parts(p as *const AtomicU64, BLK) })
}

fn blocks_or_make(t: &Tables, m: usize) -> &'static [AtomicU64] {
    if let Some(s) = blocks(t, m) {
        return s;
    }
    let fresh = zeroed::<AtomicU64>(BLK).as_ptr() as *mut AtomicU64;
    match t.blk[m].compare_exchange(std::ptr::null_mut(), fresh, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => unsafe { std::slice::from_raw_parts(fresh as *const AtomicU64, BLK) },
        Err(p) => unsafe { std::slice::from_raw_parts(p as *const AtomicU64, BLK) },
    }
}

/// The census runs with the allocation hooks applied and the page stamps built into the inserted code.
fn active() -> bool {
    static READY: AtomicBool = AtomicBool::new(false);
    if !READY.load(Ordering::Relaxed) {
        if !(crate::titlefix::applied("engine map (arena allocations)") && crate::titlefix::applied("engine map (arena tag frees)") && crate::engine::pev_hooked()) {
            return false;
        }
        READY.store(true, Ordering::Relaxed);
    }
    true
}

/// The tag class of an arena tag value: the high byte 0x28 or 0x1c per-frame rings, 0x1e long-lived.
fn tag_class(tag: u64) -> usize {
    if tag == 0 {
        return 2;
    }
    let hb = (63 - tag.leading_zeros()) / 8;
    match (tag >> (hb * 8)) & 0xFF {
        0x28 | 0x1c => 0,
        0x1e => 1,
        _ => 2,
    }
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

fn late_bucket(lag: u64) -> usize {
    match lag {
        0 => 0,
        1 => 1,
        2..=3 => 2,
        4..=7 => 3,
        8..=15 => 4,
        16..=38 => 5,
        _ => 6,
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

// ---------------------------------------------------------------------------------------------
// Submissions: the epoch and flip at each title submission, to turn a stamp into "submissions ago".
// ---------------------------------------------------------------------------------------------

const RING: usize = 1 << 13;
static RING_E: [AtomicU64; RING] = [const { AtomicU64::new(0) }; RING];
static SEQ: AtomicU64 = AtomicU64::new(0);
static REFRESHED: AtomicU64 = AtomicU64::new(0);

/// A title submission starts (`engine::on_submit`): its epoch and flip are kept, and (every 2 s) the
/// arena's page-stamp blocks and tag classes made.
pub fn note_submit() {
    let n = SEQ.fetch_add(1, Ordering::AcqRel);
    RING_E[n as usize % RING].store((super::precache::epoch() & 0xFFFF_FFFF) << 32 | (super::FRAMES.load(Ordering::Relaxed) & 0xFFFF_FFFF), Ordering::Release);
    if let Some((lo, hi)) = crate::engine::page_ev_refresh() {
        let t = tables();
        let (m0, m1) = (lo >> 20, (hi >> 20).min(crate::engine::MIB_ENTRIES));
        let mut cls = vec![0u8; m1.saturating_sub(m0) as usize];
        for (_, tag, _, runs) in crate::engine::arena_tags() {
            let c = tag_class(tag) as u8 + 1;
            for (s, len) in runs {
                for m in (s >> 20).max(m0)..((s + len) >> 20).min(m1) {
                    cls[(m - m0) as usize] = c;
                }
            }
        }
        for (i, c) in cls.iter().enumerate() {
            t.tagc[m0 as usize + i].store(*c, Ordering::Relaxed);
        }
        REFRESHED.fetch_add(1, Ordering::Relaxed);
    }
}

thread_local! {
    static EVM: Cell<(u32, u64, u64, u64)> = const { Cell::new((0, u64::MAX, 0, 0)) };
}

/// For a stamp: (the number of submissions that started before it, the flip it fell in).
fn ev(pev: u32, n: u64) -> (u64, u64) {
    let m = EVM.with(|c| c.get());
    if m.0 == pev && m.1 == n {
        return (m.2, m.3);
    }
    if n == 0 {
        return (0, 0);
    }
    let lo0 = n.saturating_sub(RING as u64);
    let (mut lo, mut hi) = (lo0, n);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if (RING_E[mid as usize % RING].load(Ordering::Acquire) >> 32) as u32 <= pev {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let idx = if lo > lo0 { lo - 1 } else { lo0 };
    let r = (lo, RING_E[idx as usize % RING].load(Ordering::Acquire) & 0xFFFF_FFFF);
    EVM.with(|c| c.set((pev, n, r.0, r.1)));
    r
}

// ---------------------------------------------------------------------------------------------
// Bit sets over a run's pages.
// ---------------------------------------------------------------------------------------------

fn set_range(b: &mut [u64], r0: usize, r1: usize) {
    if r0 >= r1 {
        return;
    }
    let (w0, w1) = (r0 / 64, (r1 - 1) / 64);
    let (m0, m1) = (!0u64 << (r0 % 64), !0u64 >> (63 - (r1 - 1) % 64));
    if w0 == w1 {
        b[w0] |= m0 & m1;
    } else {
        b[w0] |= m0;
        for w in &mut b[w0 + 1..w1] {
            *w = !0;
        }
        b[w1] |= m1;
    }
}

fn get_bit(b: &[u64], r: usize) -> bool {
    b[r / 64] >> (r % 64) & 1 != 0
}

/// The pages in [r0, r1) set in `a` and not in `q`.
fn count_open(a: &[u64], q: &[u64], r0: usize, r1: usize) -> u64 {
    let mut n = 0;
    let mut r = r0;
    while r < r1 {
        let w = r / 64;
        let end = ((w + 1) * 64).min(r1);
        let mut m = !0u64 << (r % 64);
        if end - w * 64 < 64 {
            m &= (1u64 << (end - w * 64)) - 1;
        }
        n += (a[w] & !q[w] & m).count_ones() as u64;
        r = end;
    }
    n
}

fn next_bit(b: &[u64], n: usize, from: usize, v: bool) -> usize {
    let mut i = from;
    while i < n {
        let w = i / 64;
        let x = (if v { b[w] } else { !b[w] }) & (!0u64 << (i % 64));
        if x != 0 {
            return (w * 64 + x.trailing_zeros() as usize).min(n);
        }
        i = (w + 1) * 64;
    }
    n
}

/// The takes that would cover the open (not quiet) pages of a run of `n` pages once quiet gaps shorter
/// than `gap` are merged: (takes, pages they cover).
fn subruns(q: &[u64], n: usize, gap: usize) -> (u64, u64) {
    let mut i = next_bit(q, n, 0, false);
    if i >= n {
        return (0, 0);
    }
    let (mut nsub, mut span) = (0, 0);
    let mut start = i;
    loop {
        let e = next_bit(q, n, i, true);
        if e >= n {
            span += n - start;
            nsub += 1;
            break;
        }
        let nxt = next_bit(q, n, e, false);
        if nxt >= n {
            span += e - start;
            nsub += 1;
            break;
        }
        if nxt - e < gap {
            i = nxt;
            continue;
        }
        span += e - start;
        nsub += 1;
        start = nxt;
        i = nxt;
    }
    (nsub, span as u64)
}

// ---------------------------------------------------------------------------------------------
// The prediction.
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct MibInfo {
    arena: bool,
    block: bool,
    m: u64,
    e: u64,
    mev: u32,
    cls: usize,
    i0: usize,
    own_hi: usize,
    op: usize,
    r0: usize,
    hit: u32,
}

#[derive(Default)]
struct Pending {
    on: bool,
    ta: u64,
    tb: u64,
    kind: usize,
    class: usize,
    frame: u64,
    seq: u64,
    /// The binding being checked: [lo, hi), bounded, the view's epoch.
    bind: (u64, u64, bool, u32),
    quiet: [Vec<u64>; NV],
    arena: Vec<u64>,
    wr: Vec<u64>,
    pev: Vec<u32>,
    mibs: Vec<MibInfo>,
    /// Per MiB of the run: (owner, pages).
    owners: Vec<(u8, u64)>,
    arena_pages: u64,
    noblock: u64,
    unstamped: u64,
    /// Arena pages without allocation knowledge (above the mark, never stamped, no block) per tag class.
    unown: [u64; NC],
    cost: u64,
}

thread_local! {
    static PEND: RefCell<Pending> = RefCell::new(Pending::default());
    static BIND: Cell<(u64, u64, bool, u32)> = const { Cell::new((0, 0, false, 0)) };
    static LOCAL: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    static LOCAL_N: Cell<u32> = const { Cell::new(0) };
    static LOCAL_GEN: Cell<u64> = const { Cell::new(0) };
    static PLACE_LOCAL: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    static PLACE_N: Cell<u32> = const { Cell::new(0) };
}

static G: [AtomicU64; T_LEN] = [const { AtomicU64::new(0) }; T_LEN];
static PLACES: [AtomicU64; KINDS * PPK] = [const { AtomicU64::new(0) }; KINDS * PPK];
static RESET_GEN: AtomicU64 = AtomicU64::new(1);
static RESET_FRAME: AtomicU64 = AtomicU64::new(0);
static LOGGED: [AtomicU64; NV] = [const { AtomicU64::new(0) }; NV];
const LOG_PER_VARIANT: u64 = 8;

/// `profile reset` (`fe2::reset_callers`): the counts start again (the closing tables stay).
pub fn reset() {
    if !on() {
        return;
    }
    for a in G.iter().chain(PLACES.iter()).chain(LOGGED.iter()) {
        a.store(0, Ordering::Relaxed);
    }
    RESET_GEN.fetch_add(1, Ordering::AcqRel);
    RESET_FRAME.store(super::FRAMES.load(Ordering::Relaxed), Ordering::Relaxed);
    crate::engine::reset_table_misses();
}

/// The binding a place is checking (`Exec::fe2_place_inner`, before its checks): [lo, hi), whether it is
/// bounded (not an unbounded pointer), and the epoch its executor's view needs.
pub fn set_binding(lo: u64, hi: u64, bounded: bool, want: u32) {
    BIND.with(|b| b.set((lo, hi, bounded, want)));
}

/// After the checks of a binding.
pub fn clear_binding() {
    BIND.with(|b| b.set((0, 0, false, 0)));
}

/// Before a take of [ta, tb) (`fe2::take_run`): the prediction under each closing point. `kind`: the
/// caller class (`fe2`). Returns whether `compare` must follow (false with the switch off: one relaxed
/// load).
pub fn predict(ta: u64, tb: u64, frame: u64, kind: usize) -> bool {
    if !on() {
        return false;
    }
    let t0 = std::time::Instant::now();
    PEND.with(|p| p.borrow_mut().on = false);
    if tb <= ta || !active() {
        return true;
    }
    let arena = crate::engine::arena_owner();
    if arena == 0 {
        return true;
    }
    let t = tables();
    let seq = SEQ.load(Ordering::Acquire);
    let bind = BIND.with(|b| b.get());
    PEND.with(|p| {
        let mut p = p.borrow_mut();
        let pages = ((tb - ta) / PAGE) as usize;
        let words = pages.div_ceil(64);
        p.on = true;
        p.ta = ta;
        p.tb = tb;
        p.kind = kind.min(KINDS - 1);
        p.frame = frame;
        p.seq = seq;
        p.bind = bind;
        for q in p.quiet.iter_mut() {
            q.clear();
            q.resize(words, 0);
        }
        p.arena.clear();
        p.arena.resize(words, 0);
        p.wr.clear();
        p.wr.resize(words, 0);
        p.pev.clear();
        p.pev.resize(pages, 0);
        p.mibs.clear();
        p.owners.clear();
        p.arena_pages = 0;
        p.noblock = 0;
        p.unstamped = 0;
        p.unown = [0; NC];
        let Pending { quiet, arena: abits, pev, mibs, owners, arena_pages, noblock, unstamped, unown, .. } = &mut *p;
        let mut m = ta >> 20;
        while m <= (tb - 1) >> 20 {
            let (ms, me) = (m << 20, (m + 1) << 20);
            let (a, b) = (ta.max(ms), tb.min(me));
            let n = (b - a) / PAGE;
            let o = crate::engine::owner(ms);
            owners.push((o, n));
            if o != arena || m >= crate::engine::MIB_ENTRIES {
                mibs.push(MibInfo::default());
                m += 1;
                continue;
            }
            let (i0, i1) = (((a - ms) / PAGE) as usize, ((b - ms) / PAGE) as usize);
            let r0 = ((a - ta) / PAGE) as usize;
            set_range(abits, r0, r0 + (i1 - i0));
            *arena_pages += n;
            let e = crate::engine::alloc_entry_of(m);
            let op = ((e & 0x1F_FFFF) as usize).div_ceil(PAGE as usize).min(PPM);
            let own_hi = i1.min(op).max(i0);
            let cls = match t.tagc[m as usize].load(Ordering::Relaxed) {
                0 => 3,
                c => c as usize - 1,
            };
            let mut info = MibInfo { arena: true, block: false, m, e, mev: 0, cls, i0, own_hi, op, r0, hit: 0 };
            unown[cls] += (i1 - own_hi) as u64;
            let Some(pb) = crate::engine::pev_block(m) else {
                // (A MiB with no block is unknown: open, counted.)
                *noblock += (own_hi - i0) as u64;
                unown[cls] += (own_hi - i0) as u64;
                mibs.push(info);
                m += 1;
                continue;
            };
            info.block = true;
            info.mev = crate::engine::mev_of(m);
            let cur = (e >> 32) << 32 | info.mev as u64;
            let cb = blocks(t, m as usize);
            if let Some(c) = cb {
                if own_hi > i0 {
                    for v in 0..NV {
                        if c[O_MCL + v].load(Ordering::Relaxed) == cur {
                            info.hit |= 1 << v;
                        }
                    }
                }
            }
            for i in i0..own_hi {
                pev[r0 + i - i0] = pb[i].load(Ordering::Relaxed);
            }
            for v in 0..NV {
                if info.hit >> v & 1 != 0 {
                    set_range(&mut quiet[v], r0, r0 + own_hi - i0);
                }
            }
            if info.hit != FULL {
                let gn = e >> 32;
                for i in i0..own_hi {
                    let r = r0 + i - i0;
                    let pv = pev[r];
                    if pv == 0 {
                        *unstamped += 1;
                        unown[cls] += 1;
                        continue;
                    }
                    let Some(c) = cb else { continue };
                    let key = gn << 32 | pv as u64;
                    let bit = 1u64 << (r % 64);
                    if info.hit & 1 == 0 && c[O_CA + i].load(Ordering::Relaxed) == key {
                        quiet[0][r / 64] |= bit;
                    }
                    let bv = c[O_CB + i].load(Ordering::Relaxed);
                    if bv as u32 == pv && bv >> 48 == gn & 0xFFFF {
                        let lag = bv >> 32 & 0xFFFF;
                        for (k, &d) in LAGS.iter().enumerate() {
                            if lag >= d && info.hit >> (1 + k) & 1 == 0 {
                                quiet[1 + k][r / 64] |= bit;
                            }
                        }
                    }
                    if info.hit >> 6 & 1 == 0 && c[O_CC + i].load(Ordering::Relaxed) == key {
                        quiet[6][r / 64] |= bit;
                    }
                }
            }
            mibs.push(info);
            m += 1;
        }
        p.class = if p.arena_pages == pages as u64 {
            0
        } else if p.arena_pages == 0 {
            2
        } else {
            1
        };
        p.cost = t0.elapsed().as_nanos() as u64;
    });
    true
}

/// After the take: counts what it found against the predictions and updates the closing tables.
pub fn compare(written: &[u64], ns: u64, ok: bool) {
    let t0 = std::time::Instant::now();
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
        let gn = RESET_GEN.load(Ordering::Acquire);
        if LOCAL_GEN.with(|g| g.replace(gn)) != gn {
            l.iter_mut().for_each(|x| *x = 0);
        }
        PEND.with(|p| {
            let mut p = p.borrow_mut();
            let t = tables();
            let pages = ((p.tb - p.ta) / PAGE) as usize;
            let key = ((p.kind * CLASSES + p.class) * SIZES + size_class(pages as u64)) * PER;
            l[O_KEYED + key] += 1;
            l[O_KEYED + key + 1] += pages as u64;
            l[O_KEYED + key + 2] += ns;
            let mut inrun = 0u64;
            let (blo, bhi, bounded, want) = p.bind;
            let (rb0, rb1) = if bounded && bhi > blo { ((blo.max(p.ta) - p.ta).div_ceil(PAGE) as usize, (bhi.min(p.tb).saturating_sub(p.ta) / PAGE) as usize) } else { (0, 0) };
            let (ta, tb, frame, seq) = (p.ta, p.tb, p.frame, p.seq);
            let m0 = ta >> 20;
            // The pages found written.
            let mut wr = std::mem::take(&mut p.wr);
            let mut w_open_bound = [0u64; NV];
            for &pg in written {
                if pg < ta || pg >= tb {
                    continue;
                }
                inrun += 1;
                let r = ((pg - ta) / PAGE) as usize;
                wr[r / 64] |= 1 << (r % 64);
                let info = p.mibs[((pg >> 20) - m0) as usize];
                if !info.arena {
                    continue;
                }
                let i = ((pg - (info.m << 20)) / PAGE) as usize;
                let pv = p.pev[r];
                if !info.block || i >= info.own_hi || pv == 0 {
                    l[O_UNOWN + info.cls * 2 + 1] += 1;
                    for v in 0..NV {
                        if !get_bit(&p.quiet[v], r) && r >= rb0 && r < rb1 {
                            w_open_bound[v] += 1;
                        }
                    }
                    continue;
                }
                let (_, fr) = ev(pv, seq);
                let age = age_bucket(frame.saturating_sub(fr));
                let cb = blocks(t, info.m as usize);
                let late = match cb {
                    Some(c) => {
                        let bv = c[O_CB + i].load(Ordering::Relaxed);
                        if bv as u32 == pv && bv >> 48 == (info.e >> 32) & 0xFFFF {
                            late_bucket(bv >> 32 & 0xFFFF)
                        } else {
                            LATES - 1
                        }
                    }
                    None => LATES - 1,
                };
                l[O_LATE + late] += 1;
                for v in 0..NV {
                    if get_bit(&p.quiet[v], r) {
                        l[O_MM + (v * NC + info.cls) * AGES + age] += 1;
                        l[O_VAR + v * VPER + 7] += 1;
                        if matches!(v, 0 | 3 | 5 | 6) && LOGGED[v].fetch_add(1, Ordering::Relaxed) < LOG_PER_VARIANT {
                            let close = cb.map_or(0, |c| match v {
                                0 => c[O_CA + i].load(Ordering::Relaxed),
                                6 => c[O_CC + i].load(Ordering::Relaxed),
                                _ => c[O_CB + i].load(Ordering::Relaxed),
                            });
                            crate::warn!(
                                "take_by_alloc: variant {} page {pg:#x} (tag class {}, MiB generation {}) written while predicted quiet: stamp {pv} ({} flips old), close {close:#x}, view {want}; binding {blo:#x}..{bhi:#x} bounded {bounded}; run {ta:#x}..{tb:#x} ({pages} pages)",
                                VAR_NAMES[v],
                                TAG_NAMES[info.cls],
                                info.e >> 32,
                                frame.saturating_sub(fr)
                            );
                        }
                    } else if r >= rb0 && r < rb1 {
                        w_open_bound[v] += 1;
                    }
                }
            }
            if inrun != 0 {
                l[O_KEYED + key + 3] += 1;
            }
            l[O_KEYED + key + 4] += inrun;
            // The cost model, per variant.
            let wn = inrun as i64;
            let fixed = if wn > 0 { FIXED_W } else { FIXED_Q };
            let old = fixed + pages as i64 * SCAN_CNS / 100 + wn * WRITTEN_NS;
            for v in 0..NV {
                let q = &p.quiet[v];
                let qp: u64 = q.iter().map(|w| w.count_ones() as u64).sum();
                let (nsub, span) = subruns(q, pages, MERGE_GAP);
                let new = if nsub == 0 { 0 } else { fixed + (nsub as i64 - 1) * FIXED_Q + span as i64 * SCAN_CNS / 100 + wn * WRITTEN_NS };
                let o = O_VAR + v * VPER;
                l[o] += qp;
                l[o + 1] += (nsub == 0 && p.arena_pages == pages as u64) as u64;
                l[o + 2] += nsub;
                l[o + 3] += span;
                l[o + 4] = l[o + 4].wrapping_add((old - new) as u64);
                if rb1 > rb0 {
                    l[o + 5] += count_open(&p.arena, q, rb0, rb1);
                    l[o + 6] += w_open_bound[v];
                }
            }
            p.wr = wr;
            // Counters of the run.
            l[O_MISC] += 1;
            l[O_MISC + 1] += p.arena_pages;
            let owned: u64 = p.mibs.iter().filter(|x| x.arena && x.block).map(|x| (x.own_hi - x.i0) as u64).sum();
            l[O_MISC + 2] += owned;
            l[O_MISC + 3] += p.noblock;
            l[O_MISC + 4] += p.unstamped;
            for c in 0..NC {
                l[O_UNOWN + c * 2] += p.unown[c];
            }
            if let Some(&(o, _)) = p.owners.first() {
                let q = O_OWNER + o as usize * 3;
                l[q] += 1;
                l[q + 2] += ns;
            }
            for &(o, n) in &p.owners {
                l[O_OWNER + o as usize * 3 + 1] += n;
            }
            // The closing tables, from the stamps read before the take.
            for info in p.mibs.iter() {
                let need = FULL & !info.hit;
                if !info.arena || !info.block || need == 0 || info.own_hi <= info.i0 {
                    continue;
                }
                let cb = blocks_or_make(t, info.m as usize);
                let gn = info.e >> 32;
                let mut cnt = [0usize; NV];
                for i in info.i0..info.own_hi {
                    let r = info.r0 + i - info.i0;
                    let pv = p.pev[r];
                    if pv == 0 {
                        continue;
                    }
                    let k = gn << 32 | pv as u64;
                    let (sq, fr) = ev(pv, seq);
                    let lag = seq.saturating_sub(sq).min(0xFFFF);
                    cb[O_CB + i].store((gn & 0xFFFF) << 48 | lag << 32 | pv as u64, Ordering::Relaxed);
                    for (j, &d) in LAGS.iter().enumerate() {
                        cnt[1 + j] += (lag >= d) as usize;
                    }
                    if frame >= fr + 2 {
                        cb[O_CC + i].store(k, Ordering::Relaxed);
                    }
                    cnt[6] += (cb[O_CC + i].load(Ordering::Relaxed) == k) as usize;
                    if bounded && r >= rb0 && r < rb1 && want > pv {
                        cb[O_CA + i].store(k, Ordering::Relaxed);
                    }
                    cnt[0] += (cb[O_CA + i].load(Ordering::Relaxed) == k) as usize;
                }
                if info.i0 == 0 && info.own_hi == info.op {
                    let cur = gn << 32 | info.mev as u64;
                    for v in 0..NV {
                        if need >> v & 1 != 0 && cnt[v] == info.op {
                            cb[O_MCL + v].store(cur, Ordering::Relaxed);
                        }
                    }
                }
            }
            l[O_MISC + 5] += p.cost + t0.elapsed().as_nanos() as u64;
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
        if LOCAL_GEN.with(|g| g.get()) == RESET_GEN.load(Ordering::Acquire) {
            for (a, v) in G.iter().zip(l.iter()) {
                if *v != 0 {
                    a.fetch_add(*v, Ordering::Relaxed);
                }
            }
        }
        l.iter_mut().for_each(|x| *x = 0);
    });
}

/// A full placement of [lo, hi) (`Exec::fe2_place_inner`): per closing point, whether every page of it
/// is in the arena and predicted quiet (the lean check of mode 3 could answer it), and every page valid.
pub fn place(lo: u64, hi: u64, _frame: u64, kind: usize) {
    if hi <= lo || !active() {
        return;
    }
    let arena = crate::engine::arena_owner();
    if arena == 0 {
        return;
    }
    let t = tables();
    let k = kind.min(KINDS - 1) * PPK;
    let mut arena_only = true;
    let mut m = lo >> 20;
    while m <= (hi - 1) >> 20 {
        if m >= crate::engine::MIB_ENTRIES || crate::engine::owner(m << 20) != arena {
            arena_only = false;
            break;
        }
        m += 1;
    }
    let mut alive = if arena_only { FULL } else { 0 };
    let mut m = lo >> 20;
    while alive != 0 && m <= (hi - 1) >> 20 {
        let ms = m << 20;
        let (a, b) = (lo.max(ms), hi.min(ms + MIB));
        let (i0, i1) = (((a - ms) / PAGE) as usize, (b - ms).div_ceil(PAGE) as usize);
        let e = crate::engine::alloc_entry_of(m);
        let op = ((e & 0x1F_FFFF) as usize).div_ceil(PAGE as usize).min(PPM);
        let (pb, cb) = (crate::engine::pev_block(m), blocks(t, m as usize));
        let (Some(pb), Some(c)) = (pb, cb) else {
            alive = 0;
            break;
        };
        if i1 > op {
            alive = 0;
            break;
        }
        let cur = (e >> 32) << 32 | crate::engine::mev_of(m) as u64;
        let mut need = 0;
        for v in 0..NV {
            if alive >> v & 1 != 0 && c[O_MCL + v].load(Ordering::Relaxed) != cur {
                need |= 1 << v;
            }
        }
        let gn = e >> 32;
        let mut i = i0;
        while need != 0 && i < i1 {
            let pv = pb[i].load(Ordering::Relaxed);
            let key = gn << 32 | pv as u64;
            let bv = c[O_CB + i].load(Ordering::Relaxed);
            let lag = if bv as u32 == pv && bv >> 48 == gn & 0xFFFF { Some(bv >> 32 & 0xFFFF) } else { None };
            let mut q = 0u32;
            if pv != 0 {
                q |= (c[O_CA + i].load(Ordering::Relaxed) == key) as u32;
                for (j, &d) in LAGS.iter().enumerate() {
                    q |= (lag.is_some_and(|x| x >= d) as u32) << (1 + j);
                }
                q |= ((c[O_CC + i].load(Ordering::Relaxed) == key) as u32) << 6;
            }
            let dead = need & !q;
            alive &= !dead;
            need &= !dead;
            i += 1;
        }
        m += 1;
    }
    let valid = alive != 0 && {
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
        let mut v = c.borrow_mut();
        if v.is_empty() {
            v.resize(KINDS * PPK, 0);
        }
        v[k] += 1;
        v[k + 1] += arena_only as u64;
        for j in 0..NV {
            let a = (alive >> j & 1) as u64;
            v[k + 2 + 2 * j] += a;
            v[k + 3 + 2 * j] += a & valid as u64;
        }
    });
    let n = PLACE_N.with(|c| {
        c.set(c.get() + 1);
        c.get()
    });
    if n >= 1024 {
        PLACE_N.with(|c| c.set(0));
        PLACE_LOCAL.with(|c| {
            let mut v = c.borrow_mut();
            for (a, x) in PLACES.iter().zip(v.iter()) {
                a.fetch_add(*x, Ordering::Relaxed);
            }
            v.iter_mut().for_each(|x| *x = 0);
        });
    }
}

/// The census lines for the profile report (empty with the switch off).
pub fn report() -> String {
    if !on() {
        return String::new();
    }
    let g = |i: usize| G[i].load(Ordering::Relaxed);
    let flips = (super::FRAMES.load(Ordering::Relaxed).saturating_sub(RESET_FRAME.load(Ordering::Relaxed))).max(1) as f64;
    let (missed, compared) = crate::engine::table_misses();
    let (parked, excess) = crate::engine::table_parked();
    let mut out = format!(
        "    take_by_alloc census v2 (`DS_TAKE_BY_ALLOC`, since boot or `profile reset`, {flips} flips): {}; cursors vs allocation table: real misses (ADV[4]) {missed} of {compared} compared (largest excess {excess:#x}), parked in a freed unit {parked}; takes compared {}, arena pages {} (stamped and owned {}, never stamped {}, in MiBs with no block {}); census cost {:.1} ms ({:.1} us a flip, {} tables refreshes)\n",
        if !active() {
            "gated off (hooks or page stamps not applied: set DS_TAKE_BY_ALLOC=1 at boot)"
        } else if crate::engine::census_on() {
            "running"
        } else {
            "running, cursor misses not measured (`DS_ENGINE_CENSUS` off)"
        },
        g(O_MISC),
        g(O_MISC + 1),
        g(O_MISC + 2),
        g(O_MISC + 4),
        g(O_MISC + 3),
        g(O_MISC + 5) as f64 / 1e6,
        g(O_MISC + 5) as f64 / 1e3 / flips,
        REFRESHED.load(Ordering::Relaxed),
    );
    out += "    take_by_alloc closing points side by side (by binding, after D submissions, after the next flip):\n";
    for v in 0..NV {
        let o = O_VAR + v * VPER;
        let (q, full, nsub, span, saved, ob, obw, mm) = (g(o), g(o + 1), g(o + 2), g(o + 3), g(o + 4) as i64, g(o + 5), g(o + 6), g(o + 7));
        out += &format!(
            "      {}: pages predicted quiet {q} of {} run pages; MISMATCHES {mm}; takes fully quiet {full} of {}; sub-runs after merging gaps < {MERGE_GAP} pages {nsub} covering {span} pages; modelled saving {:.1} ms ({:.2} ms a flip); open pages in bounded bindings {ob}, found written {obw} (extra uploads without a take {})\n",
            VAR_NAMES[v],
            (0..KEYS).map(|k| g(O_KEYED + k * PER + 1)).sum::<u64>(),
            g(O_MISC),
            saved as f64 / 1e6,
            saved as f64 / 1e6 / flips,
            ob.saturating_sub(obw)
        );
        for c in 0..NC {
            let row: Vec<u64> = (0..AGES).map(|a| g(O_MM + (v * NC + c) * AGES + a)).collect();
            if row.iter().any(|&x| x != 0) {
                let s: Vec<String> = row.iter().enumerate().map(|(a, x)| format!("age {} {x}", AGE_NAMES[a])).collect();
                out += &format!("        mismatches, {}: {}\n", TAG_NAMES[c], s.join(", "));
            }
        }
    }
    let late: Vec<String> = (0..LATES).map(|i| format!("{} {}", LATE_NAMES[i], g(O_LATE + i))).collect();
    out += &format!("    take_by_alloc late writes (pages found written, by submissions between their allocation and their previous take): {}\n", late.join(", "));
    let un: Vec<String> = (0..NC).map(|c| format!("{}: {} pages, {} found written", TAG_NAMES[c], g(O_UNOWN + c * 2), g(O_UNOWN + c * 2 + 1))).collect();
    out += &format!("    take_by_alloc writes to unowned arena pages (above the mark, never stamped, no block): {}\n", un.join("; "));
    for kind in 0..KINDS {
        for class in 0..CLASSES {
            for size in 0..SIZES {
                let k = O_KEYED + ((kind * CLASSES + class) * SIZES + size) * PER;
                let (takes, pages, ns, tw, pw) = (g(k), g(k + 1), g(k + 2), g(k + 3), g(k + 4));
                if takes != 0 {
                    out += &format!(
                        "    take_by_alloc {} / {} / {}: {takes} takes, {pages} pages, {:.1} us each, {tw} found writes, {pw} pages written\n",
                        KIND_NAMES[kind],
                        CLASS_NAMES[class],
                        SIZE_NAMES[size],
                        ns as f64 / 1e3 / takes as f64
                    );
                }
            }
        }
    }
    let mut owners: Vec<(usize, u64)> = (0..256).filter(|&o| g(O_OWNER + o * 3) != 0).map(|o| (o, g(O_OWNER + o * 3 + 2))).collect();
    owners.sort_by_key(|x| std::cmp::Reverse(x.1));
    let top: Vec<String> = owners.iter().take(8).map(|&(o, ns)| format!("owner {o}: {} takes, {} pages, {:.1} ms", g(O_OWNER + o * 3), g(O_OWNER + o * 3 + 1), ns as f64 / 1e6)).collect();
    if !top.is_empty() {
        out += &format!("    take_by_alloc takes by owner of the run's first MiB (arena owner {}): {}\n", crate::engine::arena_owner(), top.join("; "));
    }
    let p = |i: usize| PLACES[i].load(Ordering::Relaxed);
    for (kind, name) in KIND_NAMES.iter().enumerate() {
        let k = kind * PPK;
        if p(k) != 0 {
            let vs: Vec<String> = (0..NV).map(|j| format!("{} {} (valid {})", VAR_NAMES[j], p(k + 2 + 2 * j), p(k + 3 + 2 * j))).collect();
            out += &format!("    take_by_alloc full placements ({name}): {}, on arena-only ranges {}, answerable (every page quiet) by: {}\n", p(k), p(k + 1), vs.join("; "));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets() {
        let b: Vec<usize> = [0, 1, 2, 3, 4, 7, 8, 15, 16, 1000].iter().map(|&a| age_bucket(a)).collect();
        assert_eq!(b, [0, 1, 2, 2, 3, 3, 4, 4, 5, 5]);
        let l: Vec<usize> = [0, 1, 3, 4, 15, 16, 38, 39, 500].iter().map(|&a| late_bucket(a)).collect();
        assert_eq!(l, [0, 1, 2, 3, 4, 5, 5, 6, 6]);
        assert_eq!([size_class(1), size_class(16), size_class(17), size_class(256), size_class(257)], [0, 0, 1, 1, 2]);
    }

    #[test]
    fn tag_classes() {
        assert_eq!(tag_class(0x28_0000_0003), 0);
        assert_eq!(tag_class(0x1c_0000_0001), 0);
        assert_eq!(tag_class(0x1e_0000_0002), 1);
        assert_eq!(tag_class(0x2800_0000_0000_0001), 0);
        assert_eq!(tag_class(0x1e00_0000_0000_0001), 1);
        assert_eq!(tag_class(0x77), 2);
        assert_eq!(tag_class(0), 2);
    }

    #[test]
    fn bit_ranges() {
        let mut b = vec![0u64; 4];
        set_range(&mut b, 3, 5);
        assert_eq!(b[0], 0b11000);
        set_range(&mut b, 60, 130);
        assert!(get_bit(&b, 60) && get_bit(&b, 64) && get_bit(&b, 129) && !get_bit(&b, 130) && !get_bit(&b, 59));
        let a = vec![!0u64; 4];
        let mut q = vec![0u64; 4];
        set_range(&mut q, 10, 20);
        assert_eq!(count_open(&a, &q, 0, 30), 20);
        assert_eq!(count_open(&a, &q, 5, 128), 123 - 10);
    }

    #[test]
    fn open_runs_merge_short_gaps() {
        let n: usize = 3000;
        let mut q = vec![0u64; n.div_ceil(64)];
        set_range(&mut q, 100, 2000);
        // Open [0, 100) and [2000, 3000): the gap of 1900 is longer than 1024.
        assert_eq!(subruns(&q, n, 1024), (2, 1100));
        // A gap of 1900 under 2000 merges them.
        assert_eq!(subruns(&q, n, 2000), (1, 3000));
        // Fully quiet: nothing to take.
        let mut all = vec![0u64; n.div_ceil(64)];
        set_range(&mut all, 0, n);
        assert_eq!(subruns(&all, n, 1024), (0, 0));
        // A quiet tail is not part of any take.
        let mut tail = vec![0u64; n.div_ceil(64)];
        set_range(&mut tail, 1000, n);
        assert_eq!(subruns(&tail, n, 1024), (1, 1000));
    }
}
