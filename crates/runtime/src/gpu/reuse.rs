//! `DS_REUSE_CENSUS=1` (diagnosis, lever L3 of the RPERF study): would the
//! prepared stage of the last flip at the same packet have been reusable?
//! Nothing is reused; this only counts. At each stage binding the stage is
//! looked up by (command buffer packet address, stage kind) in the table of
//! the recording thread kind, which keeps the last flip's entry. A stage
//! whose entry is from the flip before is a candidate; it is a register match
//! when the program and the translation's shape are the same (the
//! preparation's register inputs other than the user data), and a hit when
//! the bytes the user-data pointers reached (a bounded number of words per
//! read range) also hash the same. The saved time of a hit is estimated as
//! the mean measured preparation time of that stage kind. Counts are kept per
//! thread and added to the shared ones in batches; `profile reset` clears
//! them. Off, each site reads one OnceLock.

use super::shaders::Prepared;
use parking_lot::Mutex;
use rdna::translate::Stage;
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// Words hashed at most from each guest range a preparation read (one pointer's reach).
const WORDS_PER_RANGE: usize = 16;
/// Ranges hashed at most per stage.
const RANGES_PER_STAGE: usize = 128;
/// Entries a shard keeps before it starts again.
const SHARD_CAP: usize = 1 << 15;
const SHARDS: usize = 16;
/// Thread kinds (`Exec::c2_kind`): gfx main, gfx parallel worker, compute queue, compute worker.
pub const KINDS: usize = 4;
const STAGES: usize = 3;
/// Counts per (kind, stage): stages, no entry, entry from this flip, entry older than last flip,
/// candidates (entry from last flip), register matches, hits.
const N: usize = 8;
const FIRST: usize = 0;
const NONE: usize = 1;
const SAME_FLIP: usize = 2;
const STALE: usize = 3;
const CAND: usize = 4;
const REGS: usize = 5;
const HIT: usize = 6;
/// Preparation timing per stage: [ns, preparations].
const PREP: usize = KINDS * STAGES * N;
/// Census v2 (`DS_REUSE_CENSUS=2`): per (kind, stage) and age bucket (flips since the entry's flip:
/// 1, 2, 3, 4, 5-8, 9+): [entries found, register matches, hits].
const BUCKETS: usize = 6;
const AGE: usize = PREP + STAGES * 2;
/// Shard clears per kind (a clear shows up as "no entry").
const CLEARS: usize = AGE + KINDS * STAGES * BUCKETS * 3;
const TOTAL: usize = CLEARS + KINDS;

fn mode() -> u8 {
    static M: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *M.get_or_init(|| match std::env::var("DS_REUSE_CENSUS").ok().as_deref() {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    })
}

/// `DS_REUSE_CENSUS` is 1 or 2.
pub fn on() -> bool {
    mode() != 0
}

fn bucket(age: u64) -> usize {
    match age {
        0..=4 => age.max(1) as usize - 1,
        5..=8 => 4,
        _ => 5,
    }
}

#[derive(Clone, Copy)]
struct Entry {
    flip: u64,
    regs: u64,
    bytes: u64,
}

type Shard = Mutex<Option<HashMap<(u64, u8), Entry>>>;
static SEEN: [[Shard; SHARDS]; KINDS] = [const { [const { Mutex::new(None) }; SHARDS] }; KINDS];
static COUNTS: [AtomicU64; TOTAL] = [const { AtomicU64::new(0) }; TOTAL];

thread_local! {
    static LOCAL: [Cell<u64>; TOTAL] = const { [const { Cell::new(0) }; TOTAL] };
    static EVENTS: Cell<u32> = const { Cell::new(0) };
}

#[inline]
fn add(i: usize, n: u64) {
    LOCAL.with(|c| c[i].set(c[i].get() + n));
}

/// One event done: every 512 the thread's counts are added to the shared ones.
fn tick() {
    let n = EVENTS.with(|c| {
        c.set(c.get() + 1);
        c.get()
    });
    if n >= 512 {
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

fn stage_index(s: Stage) -> usize {
    match s {
        Stage::Vertex => 0,
        Stage::Fragment => 1,
        Stage::Compute => 2,
    }
}

/// Stage kind numbers for `timed_prep`.
pub const VERTEX: usize = 0;
pub const PIXEL: usize = 1;
pub const COMPUTE: usize = 2;

/// Times a preparation of stage kind `stage` (census on).
pub fn timed_prep<T>(stage: usize, f: impl FnOnce() -> T) -> T {
    let t = std::time::Instant::now();
    let r = f();
    add(PREP + 2 * stage, t.elapsed().as_nanos() as u64);
    add(PREP + 2 * stage + 1, 1);
    tick();
    r
}

#[inline]
fn fnv(h: u64, x: u64) -> u64 {
    (h ^ x).wrapping_mul(0x100_0000_01b3)
}

/// A stage binding: `kind` is the recording thread kind, `packet` the command processor's packet address.
pub fn note(p: &Prepared, kind: usize, packet: u64, flip: u64) {
    if packet == 0 || kind >= KINDS {
        return;
    }
    let st = stage_index(p.stage);
    let b = (kind * STAGES + st) * N;
    // Register side: the program and the translation's shape.
    let mut regs = fnv(0xcbf2_9ce4_8422_2325, p.addr);
    regs = fnv(regs, p.code_hash);
    regs = fnv(regs, p.found.tr.out.bindings.len() as u64);
    regs = fnv(regs, p.sgpr_data.len() as u64);
    regs = fnv(regs, p.cmp_images);
    regs = fnv(regs, p.cmp_depth);
    regs = fnv(regs, p.found.resources.len() as u64);
    // Pointer side: the words each pointer's range reached, bounded.
    let mut bytes = 0xcbf2_9ce4_8422_2325u64;
    let mut at = 0usize;
    for &(_, n) in p.found.reads.iter().take(RANGES_PER_STAGE) {
        let w = (n / 4) as usize;
        let take = w.min(WORDS_PER_RANGE);
        bytes = fnv(bytes, n);
        for k in 0..take {
            bytes = fnv(bytes, p.found.words.get(at + k).copied().unwrap_or(0) as u64);
        }
        at += w;
    }
    let shard = ((packet >> 3) ^ (packet >> 13)) as usize & (SHARDS - 1);
    let prev = {
        let mut g = SEEN[kind][shard].lock();
        let m = g.get_or_insert_with(HashMap::new);
        if m.len() > SHARD_CAP {
            m.clear();
            add(CLEARS + kind, 1);
        }
        m.insert((packet, st as u8), Entry { flip, regs, bytes })
    };
    if mode() == 2 {
        if let Some(e) = prev.filter(|e| e.flip < flip) {
            let a = AGE + ((kind * STAGES + st) * BUCKETS + bucket(flip - e.flip)) * 3;
            add(a, 1);
            if e.regs == regs {
                add(a + 1, 1);
                if e.bytes == bytes {
                    add(a + 2, 1);
                }
            }
        }
    }
    add(b + FIRST, 1);
    match prev {
        None => add(b + NONE, 1),
        Some(e) if e.flip == flip => add(b + SAME_FLIP, 1),
        Some(e) if e.flip + 1 != flip => add(b + STALE, 1),
        Some(e) => {
            add(b + CAND, 1);
            if e.regs == regs {
                add(b + REGS, 1);
                if e.bytes == bytes {
                    add(b + HIT, 1);
                }
            }
        }
    }
    tick();
}

pub fn reset() {
    for c in COUNTS.iter() {
        c.store(0, Ordering::Relaxed);
    }
    for k in SEEN.iter() {
        for s in k.iter() {
            *s.lock() = None;
        }
    }
}

/// The status line ("" when off or nothing counted).
pub fn line(flips: u64) -> String {
    if !on() {
        return String::new();
    }
    let g = |i: usize| COUNTS[i].load(Ordering::Relaxed);
    let fl = flips.max(1) as f64;
    let mut parts = Vec::new();
    let mut saved_total = 0.0;
    for (k, kn) in ["gfx main", "gfx par worker", "acb queue", "acb worker"].iter().enumerate() {
        let (mut stages, mut cand, mut regs, mut hits, mut saved) = (0u64, 0u64, 0u64, 0u64, 0f64);
        let mut by_stage = Vec::new();
        for (s, sn) in ["vertex", "pixel", "compute"].iter().enumerate() {
            let b = (k * STAGES + s) * N;
            let n = g(b + FIRST);
            if n == 0 {
                continue;
            }
            let pn = g(PREP + 2 * s + 1);
            let mean = if pn == 0 { 0.0 } else { g(PREP + 2 * s) as f64 / pn as f64 };
            by_stage.push(format!("{sn} {n} stages, {:.1}% candidates, {:.1}% hits, {:.0} ns mean prep", 100.0 * g(b + CAND) as f64 / n as f64, 100.0 * g(b + HIT) as f64 / n as f64, mean));
            stages += n;
            cand += g(b + CAND);
            regs += g(b + REGS);
            hits += g(b + HIT);
            saved += g(b + HIT) as f64 * mean;
        }
        if stages == 0 {
            continue;
        }
        saved_total += saved;
        let sum = |c: usize| (0..STAGES).map(|s| g((k * STAGES + s) * N + c)).sum::<u64>() as f64;
        parts.push(format!(
            "{kn}: {:.0} stages a flip, the packet seen last flip {:.1}% (no entry {:.1}%, repeat in the flip {:.1}%, older {:.1}%), registers matched {:.1}% of those, hits (registers and pointer bytes) {:.1}% of stages ({:.1}% of candidates), saving about {:.1} us a flip [{}]",
            stages as f64 / fl,
            100.0 * cand as f64 / stages as f64,
            100.0 * sum(NONE) / stages as f64,
            100.0 * sum(SAME_FLIP) / stages as f64,
            100.0 * sum(STALE) / stages as f64,
            100.0 * regs as f64 / cand.max(1) as f64,
            100.0 * hits as f64 / stages as f64,
            100.0 * hits as f64 / cand.max(1) as f64,
            saved / 1e3 / fl,
            by_stage.join("; ")
        ));
    }
    if parts.is_empty() {
        return String::new();
    }
    let mut out = format!(
        "    reuse census (`DS_REUSE_CENSUS`, the last flip's prepared stage by packet; summed over threads, about {:.1} us a flip saved in all; at most {WORDS_PER_RANGE} words a read range hashed): {}\n",
        saved_total / 1e3 / fl,
        parts.join("; ")
    );
    if mode() == 2 {
        // (Census v2: the entry's age at a lookup, the modal age being the ring period.)
        const NAMES: [&str; BUCKETS] = ["1", "2", "3", "4", "5-8", "9+"];
        let mean = |s: usize| {
            let pn = g(PREP + 2 * s + 1);
            if pn == 0 { 0.0 } else { g(PREP + 2 * s) as f64 / pn as f64 }
        };
        let mut v2 = Vec::new();
        for (k, kn) in ["gfx main", "gfx par worker", "acb queue", "acb worker"].iter().enumerate() {
            let stages: u64 = (0..STAGES).map(|s| g((k * STAGES + s) * N + FIRST)).sum();
            if stages == 0 {
                continue;
            }
            let at = |s: usize, bk: usize, c: usize| g(AGE + ((k * STAGES + s) * BUCKETS + bk) * 3 + c);
            let found: Vec<u64> = (0..BUCKETS).map(|bk| (0..STAGES).map(|s| at(s, bk, 0)).sum()).collect();
            let p = (0..BUCKETS).max_by_key(|&bk| found[bk]).unwrap_or(0);
            let regs: u64 = (0..STAGES).map(|s| at(s, p, 1)).sum();
            let hits: u64 = (0..STAGES).map(|s| at(s, p, 2)).sum();
            let saved: f64 = (0..STAGES).map(|s| at(s, p, 2) as f64 * mean(s)).sum();
            let hist = (0..BUCKETS).map(|bk| format!("{} {:.1}%", NAMES[bk], 100.0 * found[bk] as f64 / stages as f64)).collect::<Vec<_>>().join(", ");
            v2.push(format!(
                "{kn}: modal age {} flips, entries there {:.1}% of stages, registers matched {:.1}% of those, hits {:.1}% of stages, saving about {:.1} us a flip; ages [{hist}]; shard clears {}",
                NAMES[p],
                100.0 * found[p] as f64 / stages as f64,
                100.0 * regs as f64 / found[p].max(1) as f64,
                100.0 * hits as f64 / stages as f64,
                saved / 1e3 / fl,
                g(CLEARS + k)
            ));
        }
        if !v2.is_empty() {
            out += &format!("    reuse census v2 (`DS_REUSE_CENSUS=2`, the same packet's entry by age): {}\n", v2.join("; "));
        }
    }
    out
}
