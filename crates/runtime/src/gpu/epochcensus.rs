//! `DS_EPOCH_CENSUS=1` (census only, no behaviour change; not a tune switch): the counts that decide
//! three set-aside levers (design-revive.md, A, D and E).
//!
//! A, `epoch_pretake`: of front end 2's takes on the graphics chain (main and the parallel workers,
//! `prio::role()` 0 and 1), how many take a range (base, size) that one of the 4 previous epochs
//! took too ("would hit": a pretake made when the view moved would have served it), and how much
//! time lay between the epoch's start (`precache::end_scope`) and the take (the slack a pretake
//! has to finish in).
//! D, L5: epochs by the cause that began them, their lengths, and "barren" ones (graphics-chain
//! front end 2 takes were made and none found a written page) against ones without any such take.
//! E, L6: takes of 256+ pages by thread kind: pages, pages found written, the call's time, the
//! write-watch query time alone against with other queries in flight, and (when the caller says
//! `set_bound`) the taken span against the bytes the binding reads.
//!
//! Cost with the switch off: one `OnceLock` load at each of three call sites. On: thread-local
//! counters flushed to the globals every 256 takes, a short lock over a small ring in a front end 2
//! graphics-chain take, and a few relaxed atomics in `end_scope`.

use parking_lot::Mutex;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;
use std::time::Instant;

/// Log2 histogram buckets (microseconds: bucket k holds [2^k, 2^(k+1)), 0 below 2).
const HB: usize = 17;
const FLUSH_EVERY: u32 = 256;
/// Entries kept per epoch in the ring.
const RING_CAP: usize = 1024;
const RING: usize = 8;

// A: takes, ns, pages, takes that found writes, pages found written, would-hit takes, their ns and
// pages, would-hit by distance 1-4 (4), would-hit takes with slack >= 30 us and their ns, slack
// sums of all takes and of would-hit takes (ns), slack histogram of all, of would-hit.
const A_BASE: usize = 0;
const A_DIST: usize = 8;
const A_HIT_S30: usize = 12;
const A_SLACK_ALL: usize = 14;
const A_SLACK_HIT: usize = 15;
const A_HIST_ALL: usize = 16;
const A_HIST_HIT: usize = A_HIST_ALL + HB;
const A_END: usize = A_HIST_HIT + HB;
// D: epochs [cause 3][untouched, barren, productive], length sum ns [3], graphics-chain takes [3],
// length histogram [3][HB].
const D_EP: usize = A_END;
const D_LEN: usize = D_EP + 9;
const D_TK: usize = D_LEN + 3;
const D_HIST: usize = D_TK + 3;
const D_END: usize = D_HIST + 3 * HB;
// E per (kind 4, front end 2 or other 2): takes, pages, pages found written, call ns, query ns,
// alone takes, alone query ns, concurrent takes, concurrent query ns, others summed, takes with a
// bound, span bytes, bound bytes, span/bound histogram (<=1.1, <=2, <=4, <=16, more).
const E_BASE: usize = D_END;
const E_PER: usize = 18;
const E_END: usize = E_BASE + 8 * E_PER;
// E by the engine allocator owning the first MiB of a big take (`engine::owner`, 256 ids), front end
// 2 takes only: takes, pages, call ns, takes with a bound, span bytes, bound bytes.
const O_BASE: usize = E_END;
const O_PER: usize = 6;
const O_END: usize = O_BASE + 256 * O_PER;
const TOTAL: usize = O_END;

static G: [AtomicU64; TOTAL] = [const { AtomicU64::new(0) }; TOTAL];
/// Graphics raises by cause (title submission, label wait adoption, par-run view sync), if a caller notes them.
static RAISES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// The current epoch: when it began (ns on `now_ns`'s clock), the cause that began it, the
/// graphics-chain front end 2 takes made in it, and whether any found a written page.
static START: AtomicU64 = AtomicU64::new(0);
static CAUSE: AtomicU64 = AtomicU64::new(0);
static EP_TAKES: AtomicU64 = AtomicU64::new(0);
static EP_FOUND: AtomicU64 = AtomicU64::new(0);
/// The ranges taken by the last epochs: (epoch + 1, (base, size) taken).
static RING_SLOTS: Mutex<[(u64, Vec<(u64, u64)>); RING]> = Mutex::new([const { (0, Vec::new()) }; RING]);

thread_local! {
    static LOCAL: RefCell<[u64; TOTAL]> = const { RefCell::new([0; TOTAL]) };
    static LOCAL_N: Cell<u32> = const { Cell::new(0) };
    /// The write-watch queries of the take in progress: (ns summed, most other queries in flight).
    static QUERY: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
    /// The bytes the binding of the next big take reads (0: not told).
    static BOUND: Cell<u64> = const { Cell::new(0) };
}

#[inline]
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_EPOCH_CENSUS").ok().as_deref() == Some("1"))
}

fn now_ns() -> u64 {
    static BASE: OnceLock<Instant> = OnceLock::new();
    BASE.get_or_init(Instant::now).elapsed().as_nanos() as u64 + 1
}

fn bucket(us: u64) -> usize {
    ((63 - us.max(1).leading_zeros()) as usize).min(HB - 1)
}

/// Before a take (`precache::take_written_for`): clears the thread's query tally; returns (the
/// time, the epoch).
pub fn begin() -> (u64, u64) {
    QUERY.with(|q| q.set((0, 0)));
    (now_ns(), super::precache::epoch())
}

/// One write-watch query ended (`mem::ww_note`): its ns and the queries in flight when it began.
pub fn query_note(others: u64, ns: u64) {
    QUERY.with(|q| {
        let (a, o) = q.get();
        q.set((a + ns, o.max(others)));
    });
}

/// The next big take on this thread reads `bytes` of the span it takes (for a caller that knows).
#[allow(dead_code)]
pub fn set_bound(bytes: u64) {
    if on() {
        BOUND.with(|b| b.set(bytes));
    }
}

/// A graphics raise of a view by cause (0 title submission, 1 label wait adoption, 2 par-run sync).
#[allow(dead_code)]
pub fn raise(cause: usize) {
    if on() {
        RAISES[cause.min(2)].fetch_add(1, Relaxed);
    }
}

/// After a take: `found` pages found written, `start` from `begin`.
pub fn note_take(base: u64, size: u64, who: usize, found: usize, start: (u64, u64)) {
    let (t0, epoch) = start;
    let end = now_ns();
    let kind = (super::prio::role() as usize).min(3);
    let pages = ((base & 4095) + size).div_ceil(4096);
    let (qns, others) = QUERY.with(|q| q.replace((0, 0)));
    let fe2 = who == crate::mem::WW_WHO_FE2;
    let gfx = kind <= 1 && fe2;
    let found = found as u64;
    LOCAL.with(|l| {
        let mut l = l.borrow_mut();
        let ns = end.saturating_sub(t0);
        if gfx {
            l[A_BASE] += 1;
            l[A_BASE + 1] += ns;
            l[A_BASE + 2] += pages;
            l[A_BASE + 3] += (found != 0) as u64;
            l[A_BASE + 4] += found;
            let slack = match START.load(Relaxed) {
                0 => None,
                s => Some(t0.saturating_sub(s)),
            };
            let hit = ring_hit(epoch, base, size);
            if let Some(sl) = slack {
                l[A_SLACK_ALL] += sl;
                l[A_HIST_ALL + bucket(sl / 1000)] += 1;
            }
            if let Some(d) = hit {
                l[A_BASE + 5] += 1;
                l[A_BASE + 6] += ns;
                l[A_BASE + 7] += pages;
                l[A_DIST + d - 1] += 1;
                if let Some(sl) = slack {
                    l[A_SLACK_HIT] += sl;
                    l[A_HIST_HIT + bucket(sl / 1000)] += 1;
                    if sl >= 30_000 {
                        l[A_HIT_S30] += 1;
                        l[A_HIT_S30 + 1] += ns;
                    }
                }
            }
            EP_TAKES.fetch_add(1, Relaxed);
            if found != 0 {
                EP_FOUND.store(1, Relaxed);
            }
        }
        // A bound told for a take that is not big (or on another path) must not leak into the next one.
        let bound = BOUND.with(|b| b.replace(0));
        if pages >= 256 {
            let e = E_BASE + (kind * 2 + fe2 as usize) * E_PER;
            l[e] += 1;
            l[e + 1] += pages;
            l[e + 2] += found;
            l[e + 3] += ns;
            l[e + 4] += qns;
            if others == 0 {
                l[e + 5] += 1;
                l[e + 6] += qns;
            } else {
                l[e + 7] += 1;
                l[e + 8] += qns;
                l[e + 9] += others;
            }
            let o = O_BASE + crate::engine::owner(base) as usize * O_PER;
            if fe2 {
                l[o] += 1;
                l[o + 1] += pages;
                l[o + 2] += ns;
            }
            if bound != 0 {
                let span = pages * 4096;
                if fe2 {
                    l[o + 3] += 1;
                    l[o + 4] += span;
                    l[o + 5] += bound;
                }
                l[e + 10] += 1;
                l[e + 11] += span;
                l[e + 12] += bound;
                let r = span as f64 / bound as f64;
                l[e + 13 + if r <= 1.1 { 0 } else if r <= 2.0 { 1 } else if r <= 4.0 { 2 } else if r <= 16.0 { 3 } else { 4 }] += 1;
            }
        }
        if gfx || pages >= 256 {
            let n = LOCAL_N.with(|c| {
                c.set(c.get() + 1);
                c.get()
            });
            if n >= FLUSH_EVERY {
                flush(&mut l);
            }
        }
    });
}

fn flush(l: &mut [u64; TOTAL]) {
    LOCAL_N.with(|c| c.set(0));
    for (a, v) in G.iter().zip(l.iter_mut()) {
        if *v != 0 {
            a.fetch_add(*v, Relaxed);
            *v = 0;
        }
    }
}

/// Whether one of the 4 epochs before `epoch` took (base, size) (the nearest's distance); records
/// this take in its epoch's slot.
fn ring_hit(epoch: u64, base: u64, size: u64) -> Option<usize> {
    let mut s = RING_SLOTS.lock();
    let mut hit = None;
    for d in 1..=4u64 {
        if epoch >= d {
            let slot = &s[((epoch - d) % RING as u64) as usize];
            if slot.0 == epoch - d + 1 && slot.1.contains(&(base, size)) {
                hit = Some(d as usize);
                break;
            }
        }
    }
    let slot = &mut s[(epoch % RING as u64) as usize];
    if slot.0 != epoch + 1 {
        slot.0 = epoch + 1;
        slot.1.clear();
    }
    if slot.1.len() < RING_CAP && !slot.1.contains(&(base, size)) {
        slot.1.push((base, size));
    }
    hit
}

/// An epoch ends (`precache::end_scope`, `why` 0 title submission, 1 CPU-released wait, 2 REWIND):
/// the closing epoch is counted by the cause that began it.
pub fn epoch_end(why: usize) {
    let now = now_ns();
    let prev = START.swap(now, Relaxed);
    let cause = (CAUSE.swap(why.min(2) as u64, Relaxed) as usize).min(2);
    let takes = EP_TAKES.swap(0, Relaxed);
    let found = EP_FOUND.swap(0, Relaxed);
    if prev == 0 {
        return;
    }
    let len = now.saturating_sub(prev);
    let class = if takes == 0 { 0 } else if found == 0 { 1 } else { 2 };
    G[D_EP + cause * 3 + class].fetch_add(1, Relaxed);
    G[D_LEN + cause].fetch_add(len, Relaxed);
    G[D_TK + cause].fetch_add(takes, Relaxed);
    G[D_HIST + cause * HB + bucket(len / 1000)].fetch_add(1, Relaxed);
}

/// `profile reset`: the window starts (counters batched in threads' locals still land in it).
pub fn reset() {
    if !on() {
        return;
    }
    for a in G.iter().chain(RAISES.iter()) {
        a.store(0, Relaxed);
    }
    EP_TAKES.store(0, Relaxed);
    EP_FOUND.store(0, Relaxed);
    for s in RING_SLOTS.lock().iter_mut() {
        s.0 = 0;
        s.1.clear();
    }
}

fn p50(h: &[u64]) -> String {
    let total: u64 = h.iter().sum();
    if total == 0 {
        return "n/a".into();
    }
    let mut acc = 0;
    for (k, &c) in h.iter().enumerate() {
        acc += c;
        if acc * 2 >= total {
            return if k == 0 { "<2 us".into() } else if k == HB - 1 { format!(">= {} us", 1u64 << k) } else { format!("{}-{} us", 1u64 << k, 1u64 << (k + 1)) };
        }
    }
    "n/a".into()
}

fn pct(a: u64, b: u64) -> f64 {
    a as f64 * 100.0 / b.max(1) as f64
}

/// The lines for the profile report (empty with the switch off).
pub fn report() -> String {
    if !on() {
        return String::new();
    }
    let g = |i: usize| G[i].load(Relaxed);
    let mut out = String::new();
    let t = g(A_BASE);
    out += &format!(
        "    epoch census A (`DS_EPOCH_CENSUS`, front end 2 takes on the graphics chain): {t} takes, {} pages, {:.1} ms, {} found writes ({} pages); would hit (same range taken in one of the 4 previous epochs): {} takes = {:.1}% of takes, {:.1}% of take ns ({:.1} ms), by distance 1/2/3/4: {}/{}/{}/{}; slack from the epoch's start to the take: p50 {} (mean {:.1} us), of would-hit takes p50 {} (mean {:.1} us), {} would-hit takes ({:.1}% of them, {:.1}% of their ns) with slack >= 30 us\n",
        g(A_BASE + 2),
        g(A_BASE + 1) as f64 / 1e6,
        g(A_BASE + 3),
        g(A_BASE + 4),
        g(A_BASE + 5),
        pct(g(A_BASE + 5), t),
        pct(g(A_BASE + 6), g(A_BASE + 1)),
        g(A_BASE + 6) as f64 / 1e6,
        g(A_DIST),
        g(A_DIST + 1),
        g(A_DIST + 2),
        g(A_DIST + 3),
        p50(&(0..HB).map(|i| g(A_HIST_ALL + i)).collect::<Vec<_>>()),
        g(A_SLACK_ALL) as f64 / 1e3 / (0..HB).map(|i| g(A_HIST_ALL + i)).sum::<u64>().max(1) as f64,
        p50(&(0..HB).map(|i| g(A_HIST_HIT + i)).collect::<Vec<_>>()),
        g(A_SLACK_HIT) as f64 / 1e3 / (0..HB).map(|i| g(A_HIST_HIT + i)).sum::<u64>().max(1) as f64,
        g(A_HIT_S30),
        pct(g(A_HIT_S30), g(A_BASE + 5)),
        pct(g(A_HIT_S30 + 1), g(A_BASE + 6))
    );
    const CAUSES: [&str; 3] = ["title submission", "CPU-released wait", "REWIND"];
    let parts: Vec<String> = (0..3)
        .filter_map(|c| {
            let n: u64 = (0..3).map(|k| g(D_EP + c * 3 + k)).sum();
            (n != 0).then(|| {
                format!(
                    "{} {n} (no gfx take {}, barren {} = {:.1}%, with writes {}; length mean {:.1} us p50 {}; {:.1} gfx takes each)",
                    CAUSES[c],
                    g(D_EP + c * 3),
                    g(D_EP + c * 3 + 1),
                    pct(g(D_EP + c * 3 + 1), n),
                    g(D_EP + c * 3 + 2),
                    g(D_LEN + c) as f64 / 1e3 / n as f64,
                    p50(&(0..HB).map(|i| g(D_HIST + c * HB + i)).collect::<Vec<_>>()),
                    g(D_TK + c) as f64 / n as f64
                )
            })
        })
        .collect();
    if !parts.is_empty() {
        out += &format!("    epoch census D, epochs by the cause that began them (barren: front end 2 takes on the graphics chain, none found a written page): {}\n", parts.join("; "));
    }
    let r: Vec<u64> = RAISES.iter().map(|a| a.load(Relaxed)).collect();
    if r.iter().any(|&v| v != 0) {
        out += &format!("    epoch census D, graphics view raises by cause: title submission {}, label wait adoption {}, par-run sync {}\n", r[0], r[1], r[2]);
    }
    const KINDS: [&str; 4] = ["gfx main", "gfx par/other", "acb queue 0x50", "acb other"];
    for kind in 0..4 {
        for fe2 in 0..2 {
            let e = E_BASE + (kind * 2 + fe2) * E_PER;
            let n = g(e);
            if n == 0 {
                continue;
            }
            let mut s = format!(
                "    epoch census E, takes of 256+ pages ({}, {}): {n} takes, {:.0} pages each, {} pages found written, {:.1} us a call, {:.1} us of query; query alone {} takes {:.1} us, with others in flight {} takes {:.1} us ({:.1} others on average)",
                KINDS[kind],
                if fe2 == 1 { "front end 2" } else { "other callers" },
                g(e + 1) as f64 / n as f64,
                g(e + 2),
                g(e + 3) as f64 / 1e3 / n as f64,
                g(e + 4) as f64 / 1e3 / n as f64,
                g(e + 5),
                g(e + 6) as f64 / 1e3 / g(e + 5).max(1) as f64,
                g(e + 7),
                g(e + 8) as f64 / 1e3 / g(e + 7).max(1) as f64,
                g(e + 9) as f64 / g(e + 7).max(1) as f64
            );
            if g(e + 10) != 0 {
                s += &format!("; span against bound bytes on {} takes: {:.2}x on average, <=1.1x {}, <=2x {}, <=4x {}, <=16x {}, more {}", g(e + 10), g(e + 11) as f64 / g(e + 12).max(1) as f64, g(e + 13), g(e + 14), g(e + 15), g(e + 16), g(e + 17));
            }
            out += &(s + "\n");
        }
    }
    // E by owner: the big front end 2 takes, grouped by the allocator owning the take's first MiB.
    let mut owners: Vec<usize> = (0..256).filter(|&o| g(O_BASE + o * O_PER) != 0).collect();
    owners.sort_by_key(|&o| std::cmp::Reverse(g(O_BASE + o * O_PER + 2)));
    if !owners.is_empty() {
        let top: Vec<String> = owners
            .iter()
            .take(10)
            .map(|&o| {
                let q = O_BASE + o * O_PER;
                let mut s = format!("owner {o}: {} takes, {:.0} pages each, {:.1} ms ({:.1} us a take)", g(q), g(q + 1) as f64 / g(q) as f64, g(q + 2) as f64 / 1e6, g(q + 2) as f64 / 1e3 / g(q) as f64);
                if g(q + 3) != 0 {
                    s += &format!(", span {:.2}x bound on {} takes ({:.0} KiB taken, {:.0} KiB bound a take)", g(q + 4) as f64 / g(q + 5).max(1) as f64, g(q + 3), g(q + 4) as f64 / 1024.0 / g(q + 3) as f64, g(q + 5) as f64 / 1024.0 / g(q + 3) as f64);
                }
                s
            })
            .collect();
        out += &format!("    epoch census E, big front end 2 takes by the engine allocator owning the first MiB (by ns, top {}): {}\n", top.len(), top.join("; "));
    }
    let (bt, bs, bb): (u64, u64, u64) = (0..8).fold((0, 0, 0), |a, k| (a.0 + g(E_BASE + k * E_PER + 10), a.1 + g(E_BASE + k * E_PER + 11), a.2 + g(E_BASE + k * E_PER + 12)));
    if bt == 0 {
        out += "    epoch census E: no big take had a bound told (`set_bound` not called, or no binding on these takes)\n";
    } else {
        out += &format!("    epoch census E, span taken against bytes bound: {bt} big takes with a bound, {:.1} MiB taken, {:.1} MiB bound, {:.2}x overall\n", bs as f64 / 1048576.0, bb as f64 / 1048576.0, bs as f64 / bb.max(1) as f64);
    }
    out
}
