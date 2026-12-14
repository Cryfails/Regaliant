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
//! Census v4 (`DS_REUSE_CENSUS=4`, design-wave4.md 2.3 and design-stagereuse.md): with the
//! registers equal and the user data differing, whether the difference is a pointer shift, one
//! per stage, whose read ranges and words (pointers moved by the shift aside) are the same at
//! the new addresses; and how many stages `tune stage_reuse` covers (the same translation and
//! depth views from the same registers, whatever the user data).

use super::shaders::Prepared;
use parking_lot::Mutex;
use rdna::translate::Stage;
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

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
/// Census v3 (`DS_REUSE_CENSUS=3`): per (kind, stage) `V3N` counts, see `note3`.
const V3: usize = CLEARS + KINDS;
const V3N: usize = 18;
/// Shard lookup time per kind: [ns, lookups].
const LK: usize = V3 + KINDS * STAGES * V3N;
/// Census v4: per (kind, stage) `V4N` counts, see `note4`.
const V4: usize = LK + KINDS * 2;
const V4N: usize = 11;
const TOTAL: usize = V4 + KINDS * STAGES * V4N;
/// Census v4 keeps at most these read ranges and words of an entry (longer ones are counted
/// as not classified).
const V4_RANGES: usize = 16;
const V4_WORDS: usize = 256;
/// Entries a census v4 shard keeps before it starts again (each holds its words).
const SHARD_CAP4: usize = 4096;

fn mode() -> u8 {
    static M: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *M.get_or_init(|| match std::env::var("DS_REUSE_CENSUS").ok().as_deref() {
        Some("1") => 1,
        Some("2") => 2,
        Some("3") => 3,
        Some("4") => 4,
        _ => 0,
    })
}

/// `DS_REUSE_CENSUS` is 1, 2, 3 or 4.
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
/// Census v3 entry: the parts of the key, kept apart to say what differs.
#[derive(Clone, Copy)]
struct Entry3 {
    flip: u64,
    regs: u64,
    user: u64,
    addrs: u64,
    /// Words outside the data-only loads.
    words: u64,
    /// As `words`, also without the base-address dwords of the descriptors read at `res_addrs`.
    neutral: u64,
    /// The data-only loads' words.
    data: u64,
}

type Shard3 = Mutex<Option<HashMap<(u64, u8), Entry3>>>;
/// One table for the gfx kinds (0 and 1); the compute kinds keep their own.
static SEEN3: [[Shard3; SHARDS]; KINDS] = [const { [const { Mutex::new(None) }; SHARDS] }; KINDS];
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
        Stage::Vertex | Stage::TessEval => 0,
        Stage::Fragment => 1,
        Stage::Compute => 2,
        Stage::MeshGs(_) => 0,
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
    if mode() == 3 {
        return note3(p, kind, packet, flip);
    }
    if mode() == 4 {
        return note4(p, kind, packet, flip);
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

/// Census v3. Classes, in the order of the first differing part: 0 lookups (an entry from an
/// earlier flip), 1 registers differ, 2 user data differs, 3 read ranges (addresses, lengths)
/// differ, 4 words outside the data-only loads differ, 5 only the data-only loads differ
/// (a data-refresh hit), 6 exact hit, 7 address-neutral hit (informative: also ignoring the
/// base dwords of descriptors). Slots 8-15 repeat 0-7 for entries exactly two flips old; 16 no
/// entry, 17 entry from this flip.
fn note3(p: &Prepared, kind: usize, packet: u64, flip: u64) {
    let st = stage_index(p.stage);
    let f = &*p.found;
    let mut regs = fnv(0xcbf2_9ce4_8422_2325, p.addr);
    regs = fnv(regs, p.code_hash);
    regs = fnv(regs, f.tr.out.bindings.len() as u64);
    regs = fnv(regs, p.sgpr_data.len() as u64);
    regs = fnv(regs, p.cmp_images);
    regs = fnv(regs, p.cmp_depth);
    regs = fnv(regs, f.resources.len() as u64);
    regs = fnv(regs, p.map_gen);
    regs = fnv(regs, p.images_gen);
    regs = fnv(regs, f.unread.len() as u64);
    let mut user = 0xcbf2_9ce4_8422_2325u64;
    for &w in p.user.words() {
        user = fnv(user, w as u64);
    }
    let mut addrs = 0xcbf2_9ce4_8422_2325u64;
    let (mut words, mut neutral, mut data) = (addrs, addrs, addrs);
    let mut at = 0usize;
    let mut dl = 0usize;
    for &(a, n) in f.reads.iter() {
        addrs = fnv(fnv(addrs, a), n);
        let base = f.res_addrs.iter().any(|&r| r == Some(a));
        for k in 0..(n / 4) as usize {
            let j = at + k;
            while dl < f.data_loads.len() && (f.data_loads[dl].word as usize + f.data_loads[dl].dwords as usize) <= j {
                dl += 1;
            }
            let w = f.words.get(j).copied().unwrap_or(0) as u64;
            if dl < f.data_loads.len() && j >= f.data_loads[dl].word as usize {
                data = fnv(data, w);
            } else {
                words = fnv(words, w);
                neutral = fnv(neutral, if base && k < 2 { 0 } else { w });
            }
        }
        at += (n / 4) as usize;
    }
    let table = if kind <= 1 { 0 } else { kind };
    let shard = ((packet >> 3) ^ (packet >> 13)) as usize & (SHARDS - 1);
    let t = std::time::Instant::now();
    let prev = {
        let mut g = SEEN3[table][shard].lock();
        let m = g.get_or_insert_with(HashMap::new);
        if m.len() > SHARD_CAP {
            m.clear();
            add(CLEARS + kind, 1);
        }
        m.insert((packet, st as u8), Entry3 { flip, regs, user, addrs, words, neutral, data })
    };
    add(LK + 2 * kind, t.elapsed().as_nanos() as u64);
    add(LK + 2 * kind + 1, 1);
    add((kind * STAGES + st) * N + FIRST, 1);
    let c = V3 + (kind * STAGES + st) * V3N;
    match prev {
        None => add(c + 16, 1),
        Some(e) if e.flip >= flip => add(c + 17, 1),
        Some(e) => {
            let mut cls = [false; 8];
            cls[0] = true;
            if e.regs != regs {
                cls[1] = true;
            } else if e.user != user {
                cls[2] = true;
            } else if e.addrs != addrs {
                cls[3] = true;
            } else {
                if e.words != words {
                    cls[4] = true;
                } else if e.data != data {
                    cls[5] = true;
                } else {
                    cls[6] = true;
                }
                if e.neutral == neutral {
                    cls[7] = true;
                }
            }
            let age2 = flip - e.flip == 2;
            for (i, &on) in cls.iter().enumerate() {
                if on {
                    add(c + i, 1);
                    if age2 {
                        add(c + 8 + i, 1);
                    }
                }
            }
        }
    }
    tick();
}

/// Census v4 entry: the v3 register side, and what the shift classes compare.
struct Entry4 {
    flip: u64,
    regs: u64,
    user: [u32; 32],
    /// The read ranges and words (None: more than `V4_RANGES` / `V4_WORDS`).
    reads: Option<Box<[(u64, u64)]>>,
    words: Option<Box<[u32]>>,
    /// The data-only loads' words (their values are re-read at a reuse).
    data: u64,
    /// The translation's shared block (by address), the depth views, nothing unread.
    tr: usize,
    cmp: (u64, u64),
    clean: bool,
}

type Shard4 = Mutex<Option<HashMap<(u64, u8), Entry4>>>;
static SEEN4: [[Shard4; SHARDS]; KINDS] = [const { [const { Mutex::new(None) }; SHARDS] }; KINDS];

/// Whether word `j` of `f.words` is a data-only load's.
fn in_data(f: &super::shaders::Found, j: usize) -> bool {
    f.data_loads.iter().any(|d| j >= d.word as usize && j < d.word as usize + d.dwords as usize)
}

/// Census v4. Slots: 0 entries from an earlier flip, 1 registers equal, 2 user data equal too,
/// then with user data differing: 3 pointers only (u1), 4 one shift for the stage (u2), 5 read
/// ranges equal or moved by the shift (u3), 6 and every other word equal but pointers moved
/// by it (u4, a ring-relative data-refresh hit), 7 and the data loads' words equal (u5,
/// ring-relative exact); 8 covered by `tune stage_reuse` (registers equal, the same
/// translation and depth views, nothing unread); 9 not classified (too many ranges or words);
/// 10 no entry.
fn note4(p: &Prepared, kind: usize, packet: u64, flip: u64) {
    let st = stage_index(p.stage);
    let f = &*p.found;
    let mut regs = fnv(0xcbf2_9ce4_8422_2325, p.addr);
    regs = fnv(regs, p.code_hash);
    regs = fnv(regs, f.tr.out.bindings.len() as u64);
    regs = fnv(regs, p.sgpr_data.len() as u64);
    regs = fnv(regs, p.cmp_images);
    regs = fnv(regs, p.cmp_depth);
    regs = fnv(regs, f.resources.len() as u64);
    regs = fnv(regs, p.map_gen);
    regs = fnv(regs, p.images_gen);
    regs = fnv(regs, f.unread.len() as u64);
    let mut user = [0u32; 32];
    let uw = p.user.words();
    user[..uw.len()].copy_from_slice(uw);
    let mut data = 0xcbf2_9ce4_8422_2325u64;
    for d in f.data_loads.iter() {
        for k in 0..d.dwords as usize {
            data = fnv(data, f.words.get(d.word as usize + k).copied().unwrap_or(0) as u64);
        }
    }
    let small = f.reads.len() <= V4_RANGES && f.words.len() <= V4_WORDS;
    let e = Entry4 {
        flip,
        regs,
        user,
        reads: small.then(|| f.reads.clone().into_boxed_slice()),
        words: small.then(|| f.words.clone().into_boxed_slice()),
        data,
        tr: Arc::as_ptr(&f.tr.0) as usize,
        cmp: (p.cmp_images, p.cmp_depth),
        clean: f.unread.is_empty(),
    };
    let (tr, cmp, clean) = (e.tr, e.cmp, e.clean);
    let table = if kind <= 1 { 0 } else { kind };
    let shard = ((packet >> 3) ^ (packet >> 13)) as usize & (SHARDS - 1);
    let t = std::time::Instant::now();
    let prev = {
        let mut g = SEEN4[table][shard].lock();
        let m = g.get_or_insert_with(HashMap::new);
        if m.len() > SHARD_CAP4 {
            m.clear();
            add(CLEARS + kind, 1);
        }
        m.insert((packet, st as u8), e)
    };
    add(LK + 2 * kind, t.elapsed().as_nanos() as u64);
    add(LK + 2 * kind + 1, 1);
    add((kind * STAGES + st) * N + FIRST, 1);
    let c = V4 + (kind * STAGES + st) * V4N;
    let Some(o) = prev.filter(|o| o.flip < flip) else {
        add(c + 10, 1);
        tick();
        return;
    };
    add(c, 1);
    if o.regs == regs {
        add(c + 1, 1);
        if o.tr == tr && o.cmp == cmp && o.clean && clean {
            add(c + 8, 1);
        }
        if o.user == user {
            add(c + 2, 1);
        } else {
            let (class, d) = super::stagereuse::user_class(&o.user, &user);
            if class == 1 || class == 2 {
                add(c + 3, 1);
            }
            if class == 1 {
                add(c + 4, 1);
                match (&o.reads, &o.words, small) {
                    (Some(or), Some(ow), true) => {
                        let ranges = or.len() == f.reads.len() && or.iter().zip(f.reads.iter()).all(|(&(a0, n0), &(a1, n1))| n0 == n1 && (a1 == a0 || a1 == a0.wrapping_add(d as u64)));
                        if ranges {
                            add(c + 5, 1);
                            // (Words equal, or a 64-bit pair moved by the shift: a pointer into
                            // the moved data, a buffer's base; the data loads re-read apart.)
                            let mut ok = ow.len() == f.words.len();
                            let mut j = 0;
                            while ok && j < ow.len() {
                                if in_data(f, j) || ow[j] == f.words[j] {
                                    j += 1;
                                    continue;
                                }
                                ok = j + 1 < ow.len() && !in_data(f, j + 1) && {
                                    let p0 = ow[j] as u64 | (ow[j + 1] as u64) << 32;
                                    let p1 = f.words[j] as u64 | (f.words[j + 1] as u64) << 32;
                                    p1.wrapping_sub(p0) as i64 == d
                                };
                                j += 2;
                            }
                            if ok {
                                add(c + 6, 1);
                                if o.data == data {
                                    add(c + 7, 1);
                                }
                            }
                        }
                    }
                    _ => add(c + 9, 1),
                }
            }
        }
    }
    tick();
}

/// Census v4 report: per thread kind, the shift classes and the stage-reuse cover as shares
/// of the stages, and their modelled savings (the share x the mean preparation).
fn line4(flips: u64) -> String {
    let g = |i: usize| COUNTS[i].load(Ordering::Relaxed);
    let fl = flips.max(1) as f64;
    let mean = |s: usize| {
        let pn = g(PREP + 2 * s + 1);
        if pn == 0 { 0.0 } else { g(PREP + 2 * s) as f64 / pn as f64 }
    };
    let mut parts = Vec::new();
    for (k, kn) in ["gfx main", "gfx par worker", "acb queue", "acb worker"].iter().enumerate() {
        let stages: u64 = (0..STAGES).map(|s| g((k * STAGES + s) * N + FIRST)).sum();
        if stages == 0 {
            continue;
        }
        let sum = |i: usize| (0..STAGES).map(|s| g(V4 + (k * STAGES + s) * V4N + i)).sum::<u64>();
        let save = |i: usize| (0..STAGES).map(|s| g(V4 + (k * STAGES + s) * V4N + i) as f64 * mean(s)).sum::<f64>() / 1e3 / fl;
        let pc = |n: u64| 100.0 * n as f64 / stages as f64;
        let (lk_ns, lk_n) = (g(LK + 2 * k), g(LK + 2 * k + 1));
        parts.push(format!(
            "{kn}: {:.0} stages a flip, no entry {:.1}%, entries {:.1}%, registers equal {:.1}%, user data equal too {:.1}%; user data differing: pointers only {:.1}%, one shift for the stage {:.1}%, read ranges equal or moved by it {:.1}%, ring-relative data-refresh hits {:.1}%, ring-relative exact {:.1}% (not classified, too many ranges or words: {:.1}%); covered by stage reuse (the same translation and depth views) {:.1}%; lookup {:.0} ns; modelled saving a flip: ring-relative data-refresh {:.1} us, stage-reuse cover {:.1} us (gross: a whole mean preparation each)",
            stages as f64 / fl,
            pc(sum(10)),
            pc(sum(0)),
            pc(sum(1)),
            pc(sum(2)),
            pc(sum(3)),
            pc(sum(4)),
            pc(sum(5)),
            pc(sum(6)),
            pc(sum(7)),
            pc(sum(9)),
            pc(sum(8)),
            lk_ns as f64 / lk_n.max(1) as f64,
            save(6),
            save(8)
        ));
    }
    if parts.is_empty() {
        return String::new();
    }
    format!("    reuse census v4 (`DS_REUSE_CENSUS=4`, one gfx table for main and workers; the same packet's entry from an earlier flip; a shift is the new pointer minus the old, one per stage): {}\n", parts.join("; "))
}

/// Census v3 report: per thread kind, hits over all ages and at the ring age (2), what still
/// differs, and the modelled saving (hits x mean preparation time).
fn line3(flips: u64) -> String {
    let g = |i: usize| COUNTS[i].load(Ordering::Relaxed);
    let fl = flips.max(1) as f64;
    let mean = |s: usize| {
        let pn = g(PREP + 2 * s + 1);
        if pn == 0 { 0.0 } else { g(PREP + 2 * s) as f64 / pn as f64 }
    };
    let mut parts = Vec::new();
    for (k, kn) in ["gfx main", "gfx par worker", "acb queue", "acb worker"].iter().enumerate() {
        let stages: u64 = (0..STAGES).map(|s| g((k * STAGES + s) * N + FIRST)).sum();
        if stages == 0 {
            continue;
        }
        let sum = |i: usize| (0..STAGES).map(|s| g(V3 + (k * STAGES + s) * V3N + i)).sum::<u64>();
        let save = |i: usize| (0..STAGES).map(|s| g(V3 + (k * STAGES + s) * V3N + i) as f64 * mean(s)).sum::<f64>();
        let pc = |n: u64, d: u64| 100.0 * n as f64 / d.max(1) as f64;
        let (lk_ns, lk_n) = (g(LK + 2 * k), g(LK + 2 * k + 1));
        let rep = |o: usize| {
            let look = sum(o);
            let ex = sum(o + 6);
            let rf = ex + sum(o + 5);
            format!(
                "entries {:.1}% of stages; exact {:.1}%, data-refresh {:.1}%, address-neutral {:.1}% of stages; still differs (of entries): registers {:.1}%, user data {:.1}%, read ranges {:.1}%, other words {:.1}%, data loads only {:.1}%; saving about {:.1} us exact, {:.1} us data-refresh a flip",
                pc(look, stages),
                pc(ex, stages),
                pc(rf, stages),
                pc(sum(o + 7), stages),
                pc(sum(o + 1), look),
                pc(sum(o + 2), look),
                pc(sum(o + 3), look),
                pc(sum(o + 4), look),
                pc(sum(o + 5), look),
                save(o + 6) / 1e3 / fl,
                (save(o + 6) + save(o + 5)) / 1e3 / fl
            )
        };
        parts.push(format!(
            "{kn}: {:.0} stages a flip, no entry {:.1}%, entry from this flip {:.1}%, lookup {:.0} ns; all ages: {}; age 2: {}",
            stages as f64 / fl,
            pc(sum(16), stages),
            pc(sum(17), stages),
            lk_ns as f64 / lk_n.max(1) as f64,
            rep(0),
            rep(8)
        ));
    }
    if parts.is_empty() {
        return String::new();
    }
    format!(
        "    reuse census v3 (`DS_REUSE_CENSUS=3`, one gfx table for main and workers; exact key: registers, user data, read ranges, every word; data-refresh leaves out the data-only loads; address-neutral also the descriptors' base dwords): {}\n",
        parts.join("; ")
    )
}

pub fn reset() {
    for k in SEEN4.iter() {
        for s in k.iter() {
            *s.lock() = None;
        }
    }
    for k in SEEN3.iter() {
        for s in k.iter() {
            *s.lock() = None;
        }
    }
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
    if mode() == 3 {
        return line3(flips);
    }
    if mode() == 4 {
        return line4(flips);
    }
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
