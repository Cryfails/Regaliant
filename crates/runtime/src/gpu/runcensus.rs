//! Census for "one batch per parallel run" (`DS_RUN_CENSUS=1`, diagnosis only, no behaviour
//! change): per chunk the fixed costs (batch begin with its slot wait, the first command's
//! placements, commit with its submit and turn wait), chunks per run and per flip, how long
//! main waits after the slowest chunk's recording end, and the placements and takes that
//! several chunks of one run did for the same range (what a per-run table of "checked,
//! nothing to do" answers would save). Counts and times are collected per thread for the
//! chunk being recorded and added to the shared totals once per chunk. Off: one `OnceLock`
//! read at each site.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

/// `DS_RUN_CENSUS=1`.
#[inline]
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_RUN_CENSUS").ok().as_deref() == Some("1"))
}

// Per-chunk counters (thread-local, then the shared totals): the same numbering.
const BEGINS: usize = 0;
const BEGIN_NS: usize = 1;
const SLOTS: usize = 2;
const SLOT_NS: usize = 3;
const FIRST_PLACES: usize = 4;
const FIRST_NS: usize = 5;
const FIRST_FULL: usize = 6;
const FIRST_NOTHING: usize = 7;
const FIRST_TAKES: usize = 8;
const FULL_ALL: usize = 9;
const TAKES_ALL: usize = 10;
const SUBMIT_NS: usize = 11;
const TURN_NS: usize = 12;
const COMMIT_NS: usize = 13;
const REC_NS: usize = 14;
const CHUNKS: usize = 15;
const DUP_FIRST_FULL: usize = 16;
const DUP_FIRST_NS: usize = 17;
const DUP_FULL: usize = 18;
const DUP_TAKES: usize = 19;
const RUNS: usize = 20;
const RUN_CHUNKS: usize = 21;
const CRIT_NS: usize = 22;
const CRIT_RUNS: usize = 23;
const COMMIT_BEFORE: usize = 24;
const COMMIT_PUSH: usize = 25;
const COMMIT_AFTER: usize = 26;
const COMMIT_BATCHES: usize = 27;
const MAIN_RUNS: usize = 28;
const MAIN_LATE: usize = 29;
const MAIN_LATE_NS: usize = 30;
const N: usize = 31;
/// Counters a chunk adds to (the rest are added by the run's end or the duplicate check).
const LOCAL_N: usize = CHUNKS + 1;

static G: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static FLIPS_AT_RESET: AtomicU64 = AtomicU64::new(0);

/// A full placement a chunk made: its range and word generations, what came of it (bit 0
/// nothing to do, bit 1 a take, bit 2 at the batch's first command) and its ns (first
/// commands only).
type Key = (u64, u64, u64, u8, u32);

/// The ranges of one run's earlier chunks: (base, size, gens) to the flags seen.
type Seen = HashMap<u64, HashMap<(u64, u64, u64), u8>>;
static RUNS_SEEN: parking_lot::Mutex<Option<Seen>> = parking_lot::Mutex::new(None);

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static LOCAL: [Cell<u64>; LOCAL_N] = const { [const { Cell::new(0) }; LOCAL_N] };
    static KEYS: RefCell<Vec<Key>> = const { RefCell::new(Vec::new()) };
}

#[inline]
fn add(i: usize, n: u64) {
    LOCAL.with(|l| l[i].set(l[i].get() + n));
}

/// A chunk is being recorded on this thread (and the census is on).
#[inline]
pub fn active() -> bool {
    on() && ACTIVE.with(|a| a.get())
}

/// The worker starts recording a chunk.
pub fn chunk_begin() {
    ACTIVE.with(|a| a.set(true));
    LOCAL.with(|l| l.iter().for_each(|c| c.set(0)));
    KEYS.with(|k| k.borrow_mut().clear());
}

/// A batch began on this thread (`Exec::begin_batch`, slot wait included).
pub fn note_begin(ns: u64) {
    add(BEGINS, 1);
    add(BEGIN_NS, ns);
}

/// A batch slot wait on this thread.
pub fn note_slot(ns: u64) {
    if active() {
        add(SLOTS, 1);
        add(SLOT_NS, ns);
    }
}

/// Batch begin ns so far on this chunk (to take nested begins out of a placement's time).
pub fn begin_ns() -> u64 {
    LOCAL.with(|l| l[BEGIN_NS].get())
}

pub fn note_submit(ns: u64) {
    add(SUBMIT_NS, ns);
}

pub fn note_turn(ns: u64) {
    add(TURN_NS, ns);
}

/// A placement and what it did. `first`: at the batch's first command; `ns`: its time (first
/// commands only); `full`: it reached front end 2's full placement; `nothing`: no take and no
/// upload.
#[allow(clippy::too_many_arguments)]
pub fn note_place(first: bool, full: bool, take: bool, nothing: bool, base: u64, size: u64, gens: u64, ns: u64) {
    if first {
        add(FIRST_PLACES, 1);
        add(FIRST_NS, ns);
        if take {
            add(FIRST_TAKES, 1);
        }
    }
    if take {
        add(TAKES_ALL, 1);
    }
    if !full {
        return;
    }
    add(FULL_ALL, 1);
    if first {
        add(FIRST_FULL, 1);
        if nothing {
            add(FIRST_NOTHING, 1);
        }
    }
    let flags = nothing as u8 | (take as u8) << 1 | (first as u8) << 2;
    KEYS.with(|k| {
        let mut k = k.borrow_mut();
        if k.len() < 4096 {
            k.push((base, size, gens, flags, ns.min(u32::MAX as u64) as u32));
        }
    });
}

/// The chunk is done (recorded, committed or posted): its counts and the duplicate check
/// against the earlier chunks of its run join the totals.
pub fn chunk_end(run: u64, commit_ns: u64, rec_ns: u64) {
    if !ACTIVE.with(|a| a.replace(false)) {
        return;
    }
    add(COMMIT_NS, commit_ns);
    add(REC_NS, rec_ns);
    add(CHUNKS, 1);
    let keys = KEYS.with(|k| std::mem::take(&mut *k.borrow_mut()));
    let (mut d_first, mut d_first_ns, mut d_full, mut d_takes) = (0u64, 0u64, 0u64, 0u64);
    if !keys.is_empty() {
        let mut g = RUNS_SEEN.lock();
        let m = g.get_or_insert_with(HashMap::new);
        if !m.contains_key(&run) && m.len() >= 48 {
            // (The oldest runs' entries go: runs of every queue interleave, ids only rise.)
            let mut ids: Vec<u64> = m.keys().copied().collect();
            ids.sort_unstable();
            let drop = ids.len() - 32;
            for id in ids.iter().take(drop) {
                m.remove(id);
            }
        }
        let seen = m.entry(run).or_default();
        let mut mine: HashMap<(u64, u64, u64), u8> = HashMap::new();
        for &(b, s, g2, flags, ns) in &keys {
            let key = (b, s, g2);
            if let Some(&e) = seen.get(&key) {
                // An earlier chunk of the run placed this range with nothing to do (bit 0):
                // a shared table would have answered this one.
                if e & 1 != 0 && flags & 1 != 0 {
                    d_full += 1;
                    if flags & 4 != 0 {
                        d_first += 1;
                        d_first_ns += ns as u64;
                    }
                }
                if e & 2 != 0 && flags & 2 != 0 {
                    d_takes += 1;
                }
            }
            *mine.entry(key).or_default() |= flags;
        }
        for (k, f) in mine {
            *seen.entry(k).or_default() |= f;
        }
    }
    LOCAL.with(|l| {
        for (i, c) in l.iter().enumerate() {
            let v = c.replace(0);
            if v != 0 {
                G[i].fetch_add(v, Ordering::Relaxed);
            }
        }
    });
    for (i, v) in [(DUP_FIRST_FULL, d_first), (DUP_FIRST_NS, d_first_ns), (DUP_FULL, d_full), (DUP_TAKES, d_takes)] {
        if v != 0 {
            G[i].fetch_add(v, Ordering::Relaxed);
        }
    }
}

/// Main took the run's last chunk: its chunk count and the ns from the slowest chunk's
/// recording end to now.
pub fn run_end(chunks: usize, crit_ns: Option<u64>) {
    G[RUNS].fetch_add(1, Ordering::Relaxed);
    G[RUN_CHUNKS].fetch_add(chunks as u64, Ordering::Relaxed);
    if let Some(n) = crit_ns {
        G[CRIT_RUNS].fetch_add(1, Ordering::Relaxed);
        G[CRIT_NS].fetch_add(n, Ordering::Relaxed);
    }
}

/// One batch of a worker chunk committed (`Exec::submit_closed_list`): ns before `push_batch`
/// (slot reset, fe2 generations, the `cpu_wait` check, actions), in it, and after it.
pub fn note_commit_split(before: u64, push: u64, after: u64) {
    G[COMMIT_BEFORE].fetch_add(before, Ordering::Relaxed);
    G[COMMIT_PUSH].fetch_add(push, Ordering::Relaxed);
    G[COMMIT_AFTER].fetch_add(after, Ordering::Relaxed);
    G[COMMIT_BATCHES].fetch_add(1, Ordering::Relaxed);
}

/// A run ended with main's own part over (`main_end`, ns since the run began, 0: unknown) and the
/// latest worker recording end `rec_end` (0: none): main was late when its part ended after
/// every chunk's recording.
pub fn note_main_part(main_end: u64, rec_end: u64) {
    if main_end == 0 || rec_end == 0 {
        return;
    }
    G[MAIN_RUNS].fetch_add(1, Ordering::Relaxed);
    if main_end > rec_end {
        G[MAIN_LATE].fetch_add(1, Ordering::Relaxed);
        G[MAIN_LATE_NS].fetch_add(main_end - rec_end, Ordering::Relaxed);
    }
}

/// `profile reset`.
pub fn reset() {
    for c in &G {
        c.store(0, Ordering::Relaxed);
    }
    FLIPS_AT_RESET.store(super::FRAMES.load(Ordering::Relaxed), Ordering::Relaxed);
    *RUNS_SEEN.lock() = None;
}

/// The profile report's lines (empty when off or nothing was counted).
pub fn line() -> String {
    if !on() {
        return String::new();
    }
    let g = |i: usize| G[i].load(Ordering::Relaxed);
    if g(RUNS) == 0 && g(CHUNKS) == 0 {
        return String::new();
    }
    let flips = super::FRAMES.load(Ordering::Relaxed).saturating_sub(FLIPS_AT_RESET.load(Ordering::Relaxed)).max(1) as f64;
    let ch = g(CHUNKS).max(1) as f64;
    let us = |i: usize, n: f64| g(i) as f64 / 1e3 / n.max(1.0);
    let ms_flip = |i: usize| g(i) as f64 / 1e6 / flips;
    let pct = |a: u64, b: u64| a as f64 * 100.0 / b.max(1) as f64;
    let mut out = format!(
        "    run census (`DS_RUN_CENSUS`, {flips:.0} flips): {:.1} runs a flip, {:.1} worker chunks a flip ({:.1} a run); main's wait from the slowest chunk's recording end to its resume {:.1} us a run ({:.2} ms a flip, {} runs)\n",
        g(RUNS) as f64 / flips,
        g(CHUNKS) as f64 / flips,
        g(RUN_CHUNKS) as f64 / g(RUNS).max(1) as f64,
        us(CRIT_NS, g(CRIT_RUNS) as f64),
        ms_flip(CRIT_NS),
        g(CRIT_RUNS)
    );
    out += &format!(
        "    run census, per worker chunk: begin batch incl. slot wait {:.1} us ({:.2} batches a chunk, {:.2} ms a flip; slot waits {} at {:.1} us), first-command placements {:.1} us ({:.1} a chunk, {:.2} ms a flip), commit {:.1} us (of it submit {:.1}; turn wait before it {:.1}; {:.2} ms a flip commit), recording {:.1} us\n",
        us(BEGIN_NS, ch),
        g(BEGINS) as f64 / ch,
        ms_flip(BEGIN_NS),
        g(SLOTS),
        us(SLOT_NS, g(SLOTS) as f64),
        us(FIRST_NS, ch),
        g(FIRST_PLACES) as f64 / ch,
        ms_flip(FIRST_NS),
        us(COMMIT_NS, ch),
        us(SUBMIT_NS, ch),
        us(TURN_NS, ch),
        ms_flip(COMMIT_NS),
        us(REC_NS, ch)
    );
    out += &format!(
        "    run census, duplicates: first-command full placements {} ({} with nothing to do, {} placements with a take), of them {} ({:.0}%) already found with nothing to do by an earlier chunk of the run ({:.2} ms a flip); all full placements {}, {} repeats ({:.0}%); takes {}, {} repeats of an earlier chunk's take of the same range\n",
        g(FIRST_FULL),
        g(FIRST_NOTHING),
        g(FIRST_TAKES),
        g(DUP_FIRST_FULL),
        pct(g(DUP_FIRST_FULL), g(FIRST_FULL)),
        ms_flip(DUP_FIRST_NS),
        g(FULL_ALL),
        g(DUP_FULL),
        pct(g(DUP_FULL), g(FULL_ALL)),
        g(TAKES_ALL),
        g(DUP_TAKES)
    );
    let b = g(COMMIT_BATCHES).max(1) as f64;
    out += &format!(
        "    run census, main's part and the commit: main's own part ended after every worker chunk's recording in {} of {} runs ({:.0}%), by {:.1} us on average; a worker commit of {} batches: {:.1} us before `push_batch`, {:.1} us in it, {:.1} us after it
",
        g(MAIN_LATE),
        g(MAIN_RUNS),
        pct(g(MAIN_LATE), g(MAIN_RUNS)),
        g(MAIN_LATE_NS) as f64 / 1e3 / g(MAIN_LATE).max(1) as f64,
        g(COMMIT_BATCHES),
        g(COMMIT_BEFORE) as f64 / 1e3 / b,
        g(COMMIT_PUSH) as f64 / 1e3 / b,
        g(COMMIT_AFTER) as f64 / 1e3 / b
    );
    out
}
