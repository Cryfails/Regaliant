//! L3, past-frame stage reuse (`tune stage_reuse`, `DS_STAGE_REUSE`; design:
//! temp/perf-runs/design-stagereuse.md). The title rebuilds its command buffers every frame in a
//! ring, so a draw packet comes back at the same address a few flips later with the same
//! registers but user data whose pointers moved (census v3: user data differs in 74-83% of the
//! entries; census v4 classifies the moves, `reuse.rs`). A graphics stage (vertex or pixel) is
//! looked up by (packet, stage) in one table for the graphics CP and its parallel workers. When
//! the entry was made by the same registers (every register `shaders::reg_lists` names other
//! than the user data, compared by value) under the same switches, shader registrations,
//! LOD-measuring flag and start-instance word, the stage is made again from it
//! (`lean::rewalk`): the lean lane's walk of the compiled plan under the new user data, so
//! every pointer, descriptor and scalar load is re-read at the addresses the new user data and
//! the re-read pointers give (a pointer moved by a per-stage shift, or any other way, is
//! followed to its new place), and the old stage's translation is kept only when every
//! descriptor decision made from the words read now equals the old stage's. Any difference
//! (or anything unreadable, no compiled plan or translation on this thread) prepares in full.
//! The result is the lean lane's own result for the same inputs; what it skips is R2's
//! template lookup and the translation search by template.
//!
//! Modes: 0 off (each preparation reads one switch, nothing else); 1 reuse; 2 check: every
//! reused stage is also prepared in full, compared field by field (`same`), and the full one
//! is used; the counts must show 0 differing before mode 1 is turned on.
//! Snapshot preparations (`gpu::ahead`, `RegRead::live_packet` 0) and compute stages are
//! never reused.

use super::shaders::{self, Prepared, RegRead, StageKind, REUSE_REGS};
use parking_lot::Mutex;
use rdna::translate::Stage;
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// Direct-mapped table slots (by packet and stage).
const SLOTS: usize = 1 << 14;

struct Entry {
    packet: u64,
    vertex: bool,
    n: u8,
    regs: [u32; REUSE_REGS],
    extras: [u64; 3],
    user: [u32; 32],
    addr: u64,
    code_hash: u64,
    found: Arc<shaders::Found>,
}

static TABLE: OnceLock<Box<[Mutex<Option<Box<Entry>>>]>> = OnceLock::new();

/// The table (made at the first lookup: nothing while the switch is off).
fn table() -> &'static [Mutex<Option<Box<Entry>>>] {
    TABLE.get_or_init(|| (0..SLOTS).map(|_| Mutex::new(None)).collect())
}

fn slot(packet: u64, vertex: bool) -> usize {
    let k = (packet >> 2) ^ (vertex as u64) << 62;
    (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - 14)) as usize
}

// Counts, per stage (0 vertex, 1 pixel), `N` each.
/// Preparations asked for (a live packet).
const ASKED: usize = 0;
/// Not eligible (the R2 template and lean lane's way not taken: diagnoses, batched or
/// GPU-resolved draws, probes, profiles, vertex dumps).
const INELIGIBLE: usize = 1;
/// No entry for the packet and stage.
const NONE: usize = 2;
/// An entry whose registers or other inputs differ.
const REGS: usize = 3;
/// Fell back after the lookup, by `lean::RW_*` (6 slots).
const WHY: usize = 4;
/// Reused.
const HITS: usize = WHY + WHYS;
/// Reused stages by their user data against the entry's: equal, one pointer shift, several
/// shifts, other words (`user_class`).
const UCLASS: usize = HITS + 1;
/// Cycles of reused stages (lookup to result), and of the misses' lookups and stores.
const HIT_CYC: usize = UCLASS + 4;
const MISS_CYC: usize = HIT_CYC + 1;
/// Cycles and count of the full preparations of misses (not eligible ones excluded).
const FULL_CYC: usize = MISS_CYC + 1;
const FULL_N: usize = FULL_CYC + 1;
/// Check mode: compared, differing at the first compare, of those equal at a second reuse
/// (the title's data read twice moments apart), still differing; the full preparation failed
/// where the reuse did not; paired cycles of [reuse, full] for the compared stages.
const CHK: usize = FULL_N + 1;
const CHK_REUSE_CYC: usize = CHK + 5;
const CHK_FULL_CYC: usize = CHK + 6;
const N: usize = CHK + 7;

/// Fallback reasons after a lookup (`lean::RW_*`).
const WHYS: usize = shaders::REUSE_WHYS;

static COUNTS: [AtomicU64; 2 * N] = [const { AtomicU64::new(0) }; 2 * N];

thread_local! {
    static LOCAL: [Cell<u64>; 2 * N] = const { [const { Cell::new(0) }; 2 * N] };
    static EVENTS: Cell<u32> = const { Cell::new(0) };
    /// Check mode: the order of the next comparison's two preparations (alternating, so that
    /// neither always finds the caches the other warmed).
    static FLIP_ORDER: Cell<bool> = const { Cell::new(false) };
}

#[inline]
fn add(st: usize, i: usize, n: u64) {
    LOCAL.with(|c| c[st * N + i].set(c[st * N + i].get() + n));
}

/// One event done: every 256 the thread's counts are added to the shared ones.
fn tick() {
    let n = EVENTS.with(|c| {
        c.set(c.get() + 1);
        c.get()
    });
    if n >= 256 {
        EVENTS.with(|c| c.set(0));
        LOCAL.with(|l| {
            for (g, x) in COUNTS.iter().zip(l.iter()) {
                let v = x.replace(0);
                if v != 0 {
                    g.fetch_add(v, Ordering::Relaxed);
                }
            }
        });
    }
}

#[inline]
fn now() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// How user data `new` differs from `old` (32 dwords): 0 equal; 1 pointers only, all moved by
/// the same shift (`d`, new minus old); 2 pointers only, by several shifts; 3 other words. A
/// differing dword is taken with the next as a 64-bit pointer when both pairs' high dwords are
/// at most 16 bits (a 48-bit address; an equal high dword with a differing low one included).
pub fn user_class(old: &[u32; 32], new: &[u32; 32]) -> (u8, i64) {
    let mut d: Option<i64> = None;
    let mut several = false;
    let mut k = 0;
    while k < 32 {
        if old[k] == new[k] {
            k += 1;
            continue;
        }
        if k + 1 >= 32 || old[k + 1] >> 16 != 0 || new[k + 1] >> 16 != 0 {
            return (3, 0);
        }
        let p0 = old[k] as u64 | (old[k + 1] as u64) << 32;
        let p1 = new[k] as u64 | (new[k + 1] as u64) << 32;
        let s = p1.wrapping_sub(p0) as i64;
        match d {
            None => d = Some(s),
            Some(x) if x != s => several = true,
            _ => {}
        }
        k += 2;
    }
    match d {
        None => (0, 0),
        Some(x) if !several => (1, x),
        Some(_) => (2, 0),
    }
}

/// A graphics stage's preparation under `tune stage_reuse` (`shaders::prepare_ps`,
/// `prepare_ngg`): reused from the table when it can be, else `full` (the preparation as
/// before), whose result then becomes the packet's entry.
pub fn prepare<R: RegRead + ?Sized>(kind: StageKind, cp: &R, full: impl Fn() -> Result<Prepared, String>) -> Result<Prepared, String> {
    let packet = cp.live_packet();
    if packet == 0 || kind == StageKind::Compute {
        return full();
    }
    let st = (kind == StageKind::Pixel) as usize;
    add(st, ASKED, 1);
    if !shaders::reuse_gate(kind, cp) {
        add(st, INELIGIBLE, 1);
        tick();
        return full();
    }
    let t0 = now();
    let mut regs = [0u32; REUSE_REGS];
    let mut user = [0u32; 32];
    let n = shaders::reuse_regs(kind, cp, &mut regs, &mut user);
    let extras = shaders::reuse_extras();
    let vertex = kind == StageKind::Vertex;
    let cell = &table()[slot(packet, vertex)];
    // (The entry's stage taken out of the lock: the walk runs without it.)
    let old = {
        let g = cell.lock();
        match g.as_deref() {
            Some(e) if e.packet == packet && e.vertex == vertex => {
                if e.n as usize == n && e.regs[..n] == regs[..n] && e.extras == extras {
                    Ok((e.found.clone(), e.addr, e.code_hash, e.user))
                } else {
                    Err(REGS)
                }
            }
            _ => Err(NONE),
        }
    };
    let stage = if vertex { Stage::Vertex } else { Stage::Fragment };
    let lost = match old {
        Ok((found, addr, code_hash, old_user)) => match shaders::reuse_stage(&found, addr, code_hash, stage, &user) {
            Ok(p) => {
                add(st, HITS, 1);
                add(st, UCLASS + user_class(&old_user, &user).0 as usize, 1);
                let t1 = now();
                add(st, HIT_CYC, t1.wrapping_sub(t0));
                let r = if super::tune::stage_reuse() == 2 { check(st, p, t1.wrapping_sub(t0), &found, addr, code_hash, stage, &user, &full) } else { Ok(p) };
                tick();
                return r;
            }
            Err(why) => {
                add(st, WHY + (why as usize).min(WHYS - 1), 1);
                now().wrapping_sub(t0)
            }
        },
        Err(why) => {
            add(st, why, 1);
            now().wrapping_sub(t0)
        }
    };
    let t1 = now();
    let r = full();
    let t2 = now();
    add(st, FULL_CYC, t2.wrapping_sub(t1));
    add(st, FULL_N, 1);
    if let Ok(p) = &r {
        // (Only a stage of the program the registers name: the full path may fail over to
        // another for none.)
        let e = Box::new(Entry { packet, vertex, n: n as u8, regs, extras, user, addr: p.addr, code_hash: p.code_hash, found: p.found.clone() });
        let old = cell.lock().replace(e);
        drop(old);
    }
    add(st, MISS_CYC, lost + now().wrapping_sub(t2));
    tick();
    r
}

/// Check mode: the reused stage `reused` (made in `reuse_cyc`) against the full preparation;
/// the full one is returned.
#[allow(clippy::too_many_arguments)]
fn check(st: usize, reused: Prepared, reuse_cyc: u64, found: &Arc<shaders::Found>, addr: u64, code_hash: u64, stage: Stage, user: &[u32; 32], full: &impl Fn() -> Result<Prepared, String>) -> Result<Prepared, String> {
    let first_full = FLIP_ORDER.with(|c| {
        let v = c.get();
        c.set(!v);
        v
    });
    // (Alternating orders: the reuse made first half the time, else again after the full one.)
    let (reused, reuse_cyc, fresh, full_cyc) = if first_full {
        let t = now();
        let f = full();
        let fc = now().wrapping_sub(t);
        let t = now();
        let again = shaders::reuse_stage(found, addr, code_hash, stage, user);
        let rc = now().wrapping_sub(t);
        match again {
            Ok(p) => (p, rc, f, fc),
            Err(_) => (reused, reuse_cyc, f, fc),
        }
    } else {
        let t = now();
        let f = full();
        (reused, reuse_cyc, f, now().wrapping_sub(t))
    };
    add(st, CHK, 1);
    add(st, CHK_REUSE_CYC, reuse_cyc);
    add(st, CHK_FULL_CYC, full_cyc);
    let Ok(fresh) = fresh else {
        add(st, CHK + 4, 1);
        log_diff(&reused, None, &["the full preparation failed"]);
        return fresh;
    };
    let d = diffs(&reused, &fresh);
    if d.is_empty() {
        return Ok(fresh);
    }
    add(st, CHK + 1, 1);
    // A difference in the words read alone may be the title writing between the two reads.
    let second = shaders::reuse_stage(found, addr, code_hash, stage, user).ok();
    match second.as_ref().map(|q| diffs(q, &fresh)) {
        Some(d2) if d2.is_empty() => add(st, CHK + 2, 1),
        _ => {
            add(st, CHK + 3, 1);
            log_diff(&reused, Some(&fresh), &d);
        }
    }
    Ok(fresh)
}

fn log_diff(a: &Prepared, b: Option<&Prepared>, d: &[&str]) {
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if LOGGED.fetch_add(1, Ordering::Relaxed) < 20 {
        crate::info!("stage reuse check: {:?} {:#x}{}: the reused stage differs from the full preparation in {}", a.stage, a.addr, b.map_or(String::new(), |b| format!(" (full {:#x})", b.addr)), d.join(", "));
    }
}

/// The fields in which two preparations of a stage differ (the translation by its shared
/// block or its specialization, as the lean lane's check compares; the mapping and image
/// generations are when each was made and are not compared).
fn diffs(a: &Prepared, b: &Prepared) -> Vec<&'static str> {
    let same_tr = Arc::ptr_eq(&a.found.tr.0, &b.found.tr.0) || a.tr.spec == b.tr.spec;
    [
        (a.stage != b.stage || a.addr != b.addr || a.code_hash != b.code_hash, "stage, program or code"),
        (!Arc::ptr_eq(&a.found.insts.0, &b.found.insts.0), "program instructions"),
        (!same_tr, "translation"),
        (a.resources != b.resources, "resources"),
        (a.res_addrs != b.res_addrs, "resource addresses"),
        (a.reads != b.reads, "reads"),
        (a.words != b.words, "words"),
        (a.unread != b.unread, "unread"),
        (a.data_loads != b.data_loads, "data loads"),
        (a.sgpr_data != b.sgpr_data, "sgpr data"),
        (a.cmp_images != b.cmp_images || a.cmp_depth != b.cmp_depth, "compared images"),
        (a.user != b.user, "user data"),
        (a.ahead != b.ahead, "origin"),
    ]
    .into_iter()
    .filter(|x| x.0)
    .map(|x| x.1)
    .collect()
}

/// `profile reset`: the counts and the table emptied.
pub fn reset() {
    for c in COUNTS.iter() {
        c.store(0, Ordering::Relaxed);
    }
    if let Some(t) = TABLE.get() {
        for s in t.iter() {
            drop(s.lock().take());
        }
    }
}

/// The status line ("" while nothing was asked).
pub fn line(flips: u64) -> String {
    let g = |st: usize, i: usize| COUNTS[st * N + i].load(Ordering::Relaxed);
    let hz = super::threadcpu::tsc_hz();
    let fl = flips.max(1) as f64;
    let mut parts = Vec::new();
    for (st, name) in ["vertex", "pixel"].iter().enumerate() {
        let asked = g(st, ASKED);
        if asked == 0 {
            continue;
        }
        let pc = |x: u64| 100.0 * x as f64 / asked as f64;
        let ns = |c: u64, n: u64| if n == 0 { 0.0 } else { c as f64 * 1e9 / hz / n as f64 };
        let hits = g(st, HITS);
        let misses = g(st, NONE) + g(st, REGS) + (0..WHYS).map(|k| g(st, WHY + k)).sum::<u64>();
        let full_mean = ns(g(st, FULL_CYC), g(st, FULL_N));
        let hit_mean = ns(g(st, HIT_CYC), hits);
        let miss_mean = ns(g(st, MISS_CYC), misses);
        // (Against the misses' mean full preparation: biased high, the misses include the full
        // path's slower preparations; the check mode's pair is the measurement.)
        let saved = hits as f64 * (full_mean - hit_mean) / 1e3 / fl;
        let overhead = misses as f64 * miss_mean / 1e3 / fl;
        let why = ["diagnosis", "program changed", "no plan on this thread", "unreadable", "descriptor decisions differ", "translation not on this thread"];
        let whys: Vec<String> = (0..WHYS).map(|k| format!("{} {:.1}%", why.get(k).copied().unwrap_or("?"), pc(g(st, WHY + k)))).collect();
        let chk = g(st, CHK);
        let chk_part = if chk == 0 {
            String::new()
        } else {
            format!(
                "; check: {chk} compared, {} differing ({} equal at a second reuse, {} still differing), {} where only the full preparation failed; paired {:.0} ns reused against {:.0} ns full",
                g(st, CHK + 1),
                g(st, CHK + 2),
                g(st, CHK + 3),
                g(st, CHK + 4),
                ns(g(st, CHK_REUSE_CYC), chk),
                ns(g(st, CHK_FULL_CYC), chk)
            )
        };
        parts.push(format!(
            "{name}: {:.0} asked a flip; not eligible {:.1}%, no entry {:.1}%, registers differ {:.1}%, fell back: {}; reused {:.1}% (user data equal {}, one pointer shift {}, several shifts {}, other words {}); {:.0} ns a reuse, {:.0} ns a miss's full preparation, {:.0} ns a miss's lookup and store; about {:.1} us saved and {:.1} us spent on misses a flip{chk_part}",
            asked as f64 / fl,
            pc(g(st, INELIGIBLE)),
            pc(g(st, NONE)),
            pc(g(st, REGS)),
            whys.join(", "),
            pc(hits),
            g(st, UCLASS),
            g(st, UCLASS + 1),
            g(st, UCLASS + 2),
            g(st, UCLASS + 3),
            hit_mean,
            full_mean,
            miss_mean,
            saved,
            overhead
        ));
    }
    if parts.is_empty() {
        return String::new();
    }
    format!("    stage reuse (`tune stage_reuse` {}, by packet across flips, summed over threads): {}\n", super::tune::stage_reuse(), parts.join("; "))
}

#[cfg(test)]
mod tests {
    use super::user_class;

    #[test]
    fn classes() {
        let mut a = [0u32; 32];
        a[0] = 0x1000;
        a[1] = 0x2;
        a[4] = 0x5000;
        a[5] = 0x2;
        a[8] = 7;
        assert_eq!(user_class(&a, &a), (0, 0));
        let mut b = a;
        b[0] += 0x40;
        b[4] += 0x40;
        assert_eq!(user_class(&a, &b), (1, 0x40));
        b[4] += 0x40;
        assert_eq!(user_class(&a, &b).0, 2);
        let mut c = a;
        c[1] = 0x1234_0000;
        c[0] = 1;
        assert_eq!(user_class(&a, &c).0, 3);
    }
}
