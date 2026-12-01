//! inst3 test instrument (`tune gate_inst`, `DS_GATE_INST`; design: temp/perf-runs/draft-inst3.md).
//! It measures and changes nothing. Off (0) every part is one relaxed load.
//!
//! Bit 1: (a) the gate word's writer (hardware write watch on slot 3, `DS_GATE_ADDR`), the writing
//! thread's last wait (`BLK`) and who woke it (the signaller table), the histogram from the
//! command processor's wait start to the gate write; (c) the head phase columns of the flight
//! recorder's csv (wait records, progress values); (e) job wake latency.
//! Bit 2: (b) the sleep census (`short_sleep`, `sleep_or_wake`, `wait_on_address`, counted
//! sleeps) and the title's sleep and wait census (`hle::waitcensus`).
//! Bit 4: (f) the chunk helpers' wake latency (`parwake`); with `tune par_idle_spin` (g) the idle
//! helpers' spin counts.
//!
//! The watch's fast path (`gate_hit`) runs in the exception handler on the writing thread: atomics
//! only (no lock, no log, no allocation).

use parking_lot::Mutex;
use std::cell::Cell;
use std::collections::HashMap;
use std::panic::Location;
use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}};

/// "No limit" in an asked time.
pub const INF: u64 = u64::MAX;
const HOST_BIT: u64 = 1 << 63;

#[inline]
pub fn on1() -> bool {
    crate::gpu::tune::gate_inst() & 1 != 0
}

#[inline]
pub fn on2() -> bool {
    crate::gpu::tune::gate_inst() & 2 != 0
}

#[inline]
pub fn on4() -> bool {
    crate::gpu::tune::gate_inst() & 4 != 0
}

pub fn now_us() -> u64 {
    crate::hle::kernel::time::process_time_us().max(1)
}

// ---- The gate word ------------------------------------------------------------------------

static GATE_A: AtomicU64 = AtomicU64::new(0);

/// The gate word's guest address (`DS_GATE_ADDR`, hex; default 0x1028984c78), 8-byte aligned.
/// Read once (allocates: not for the exception handler, which uses `gate_addr_fast`).
pub fn gate_addr() -> u64 {
    let a = GATE_A.load(Relaxed);
    if a != 0 {
        return a;
    }
    let v = std::env::var("DS_GATE_ADDR").ok().and_then(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()).filter(|&a| a != 0).unwrap_or(0x10_2898_4c78) & !7;
    GATE_A.store(v, Relaxed);
    v
}

/// The address once read (0 before).
#[inline]
pub fn gate_addr_fast() -> u64 {
    GATE_A.load(Relaxed)
}

/// `tune gate_inst` changed (control command): arms or disarms the write watch on slot 3.
pub fn gate_changed() {
    let a = gate_addr();
    let cur = crate::exception::watch_slot_addr(3);
    if on1() {
        if cur != a {
            let n = crate::exception::set_watch(3, a, 1, 8, true);
            crate::info!("gate_inst: write watch on slot 3 at {a:#x} ({n} threads)");
        }
    } else if cur == a {
        let n = crate::exception::set_watch(3, 0, 1, 8, true);
        crate::info!("gate_inst: write watch on slot 3 off ({n} threads)");
    }
}

/// Whether the gate watch is armed at boot (`exception::watch_env_init`): its address, else 0.
pub fn boot_watch() -> u64 {
    if on1() { gate_addr() } else { 0 }
}

// ---- The last wait of this thread ---------------------------------------------------------------

const KIND_NAMES: [&str; 15] = ["none", "usleep", "nanosleep", "sleep", "mutex", "cond", "rwlock", "sema", "evflag", "equeue", "once", "audio", "apr", "flip", "other"];

fn kind_of_what(w: &str) -> u8 {
    if w.starts_with("mutex") {
        4
    } else if w.starts_with("cond") {
        5
    } else if w.starts_with("rwlock") {
        6
    } else if w.starts_with("sema") {
        7
    } else if w.starts_with("event flag") {
        8
    } else if w.starts_with("equeue") {
        9
    } else if w.starts_with("pthread_once") {
        10
    } else if w.starts_with("audio") {
        11
    } else if w.starts_with("apr") {
        12
    } else {
        14
    }
}

fn kind_of_scope(k: &str) -> u8 {
    match k {
        "usleep" => 1,
        "nanosleep" => 2,
        "sleep" => 3,
        "cond" => 5,
        "sema" => 7,
        "event flag" => 8,
        _ if k.starts_with("equeue") => 9,
        _ if k.starts_with("flip") || k == "wait vblank" => 13,
        _ => 14,
    }
}

thread_local! {
    /// This thread's last wait: [kind, object, asked us (INF: none), from us, to us, flags (1 timed
    /// out, 2 signalled), signaller id, spare].
    static BLK: Cell<[u64; 8]> = const { Cell::new([0; 8]) };
    /// A timed wait ended by its timeout (set at the timeout branches, taken by the wait's end).
    static OUTCOME: Cell<bool> = const { Cell::new(false) };
    /// The thread's census kind (0: not known yet).
    static TK: Cell<u8> = const { Cell::new(0) };
    /// This thread ran a job worker hook.
    static JOBW: Cell<bool> = const { Cell::new(false) };
    static HOST_REG: Cell<bool> = const { Cell::new(false) };
}

/// A wait on `obj` timed out (`hle::kernel::note_timeout` and the event queue's wait).
pub fn note_timeout() {
    if on1() {
        OUTCOME.set(true);
    }
}

/// `WaitGuard::drop`: the wait on `what`/`obj` lasted from `from` to `to` (us, process time).
pub fn wait_end(what: &'static str, obj: u64, from: u64, to: u64) {
    let timed = OUTCOME.replace(false);
    let (flags, by) = if timed {
        (1, 0)
    } else {
        match sig_find(obj, from) {
            Some(id) => (2, id),
            None => (0, 0),
        }
    };
    BLK.set([kind_of_what(what) as u64, obj, INF, from, to, flags, by, 0]);
}

/// `waitcensus::Scope::drop`: a scope of `kind` and asked time `asked` (us; 0 with a waiting kind:
/// no limit) lasted `ns`.
pub fn scope_end(kind: &str, asked: u64, ns: u64) {
    let to = now_us();
    let from = to.saturating_sub(ns / 1000);
    let k = kind_of_scope(kind);
    let asked = if asked == 0 && matches!(k, 5 | 7 | 8 | 9) { INF } else { asked };
    let mut b = BLK.get();
    if b[0] == k as u64 && b[4] >= from {
        // (The wait's own guard ended inside this scope: it keeps its object and outcome.)
        b[2] = asked;
        b[3] = from;
        b[4] = to;
        BLK.set(b);
    } else {
        let flags = if matches!(k, 1..=3) { 1 } else { OUTCOME.replace(false) as u64 };
        BLK.set([k as u64, 0, asked, from, to, flags, 0, 0]);
    }
}

// ---- Who woke whom -------------------------------------------------------------------------------

const SIG_N: usize = 1024;
/// By object address: [object, signaller id, time us]. Racy by design (a torn entry is a lost sample).
static SIG: [[AtomicU64; 3]; SIG_N] = [const { [const { AtomicU64::new(0) }; 3] }; SIG_N];

fn sig_slot(obj: u64) -> &'static [AtomicU64; 3] {
    &SIG[((obj >> 3).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54) as usize % SIG_N]
}

/// The calling thread's id: its guest thread id, else HOST_BIT | its host thread id.
fn signaller_id() -> u64 {
    if let Some(t) = crate::thread::current() {
        return t.id;
    }
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() } as u64;
    if !HOST_REG.replace(true) {
        HOST_NAMES.lock().push((tid, crate::log::thread_name()));
    }
    HOST_BIT | tid
}

static HOST_NAMES: Mutex<Vec<(u64, String)>> = Mutex::new(Vec::new());

/// A wake of the waiters on `obj` (unlock, signal, set, trigger): kept for the waiter.
#[inline]
pub fn signal(obj: u64) {
    if !on1() {
        return;
    }
    let id = signaller_id();
    let e = sig_slot(obj);
    e[1].store(id, Relaxed);
    e[2].store(now_us(), Relaxed);
    e[0].store(obj, Release);
}

fn sig_find(obj: u64, since: u64) -> Option<u64> {
    if obj == 0 {
        return None;
    }
    let e = sig_slot(obj);
    if e[0].load(Acquire) != obj {
        return None;
    }
    let (id, t) = (e[1].load(Relaxed), e[2].load(Relaxed));
    (t >= since && id != 0).then_some(id)
}

fn name_of_id(id: u64) -> String {
    if id == 0 {
        return "-".into();
    }
    if id & HOST_BIT != 0 {
        let tid = id & !HOST_BIT;
        return HOST_NAMES.lock().iter().find(|x| x.0 == tid).map_or_else(|| format!("host{tid}"), |x| x.1.clone());
    }
    crate::thread::name_only(id).unwrap_or_else(|| format!("g{id}"))
}

// ---- (a) The gate word's writes ------------------------------------------------------------------------

const GR: usize = 2048;
/// [tag (the write's number), time us, value, writer id, rip (eboot offset), kind, object, asked, from, to,
/// flags, signaller].
static GATE: [[AtomicU64; 12]; GR] = [const { [const { AtomicU64::new(0) }; 12] }; GR];
static GATE_N: AtomicU64 = AtomicU64::new(0);
static GATE_T: AtomicU64 = AtomicU64::new(0);
static GATE_PREV: Mutex<u64> = Mutex::new(0);
/// (start of the command processor's wait -> gate write) in us, one per joined starve.
static GATE_HIST: Mutex<Vec<i64>> = Mutex::new(Vec::new());

/// A write to the gate word at `addr` completed (hardware write watch, slot 3; the exception
/// handler, on the writing thread): atomics only, no lock, no log, no allocation. `rip` is the
/// instruction after the write.
pub fn gate_hit(rip: u64, addr: u64) {
    let t = now_us();
    // (A plain read: the watch is on writes.)
    let v = unsafe { std::ptr::read_volatile(addr as *const u64) };
    let w = match crate::thread::current() {
        Some(t) => t.id,
        None => HOST_BIT | unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() } as u64,
    };
    let b = BLK.get();
    let n = GATE_N.fetch_add(1, Relaxed) + 1;
    let e = &GATE[n as usize % GR];
    e[0].store(0, Relaxed);
    e[1].store(t, Relaxed);
    e[2].store(v, Relaxed);
    e[3].store(w, Relaxed);
    e[4].store(rip.wrapping_sub(crate::jobidle::image_base()), Relaxed);
    for k in 0..7 {
        e[5 + k].store(b[k], Relaxed);
    }
    e[0].store(n, Release);
    GATE_T.store(t, Relaxed);
}

#[derive(Clone, Copy)]
pub struct GateRec {
    pub t: u64,
    pub writer: u64,
}

/// The latest gate write at or before `t_max` and after `t_min` (us), if still in the ring.
pub fn gate_find(t_max: u64, t_min: u64) -> Option<GateRec> {
    let n = GATE_N.load(Acquire);
    let mut k = n;
    let mut seen = 0;
    while k >= 1 && seen < GR {
        let e = &GATE[k as usize % GR];
        if e[0].load(Acquire) == k {
            let (t, w) = (e[1].load(Relaxed), e[3].load(Relaxed));
            if e[0].load(Acquire) == k && t <= t_max {
                return (t >= t_min).then_some(GateRec { t, writer: w });
            }
        }
        k -= 1;
        seen += 1;
    }
    None
}

/// A starve that began at `at` and whose job's condition at `cond` was seen true at `truth`
/// (`jobidle::join_one`): when the gate word was written at or before the truth stamp, minus `at`.
pub fn gate_join(at: u64, truth: u64, cond: u64) {
    if !on1() || truth == 0 || gate_addr_fast() == 0 || cond & !7 != gate_addr_fast() {
        return;
    }
    if let Some(g) = gate_find(truth, 0) {
        let mut h = GATE_HIST.lock();
        if h.len() < 200_000 {
            h.push(g.t as i64 - at as i64);
        }
    }
}

fn round50(x: u64) -> u64 {
    (x + 25) / 50 * 50
}

fn asked_txt(a: u64) -> String {
    if a == INF { "inf".into() } else { a.to_string() }
}

fn gate_line(flips: u64, hist: &mut Vec<i64>) -> String {
    let n = GATE_N.load(Acquire);
    let mut prev = GATE_PREV.lock();
    let hits = n.saturating_sub(*prev);
    let from = (*prev + 1).max(n.saturating_sub(GR as u64 - 1));
    *prev = n;
    drop(prev);
    let mut writers: HashMap<(u64, u64), u64> = HashMap::new();
    let mut tuples: HashMap<(u64, u64, u64, u64, u64), u64> = HashMap::new();
    for k in from..=n {
        if k == 0 {
            continue;
        }
        let e = &GATE[k as usize % GR];
        if e[0].load(Acquire) != k {
            continue;
        }
        let (w, rip, kind, asked, f, t, fl, by) = (e[3].load(Relaxed), e[4].load(Relaxed), e[5].load(Relaxed), e[7].load(Relaxed), e[8].load(Relaxed), e[9].load(Relaxed), e[10].load(Relaxed), e[11].load(Relaxed));
        if e[0].load(Acquire) != k {
            continue;
        }
        *writers.entry((w, rip)).or_default() += 1;
        let asked = if asked == INF { INF } else { round50(asked) };
        *tuples.entry((kind, asked, round50(t.saturating_sub(f)), fl, by)).or_default() += 1;
    }
    let mut wv: Vec<_> = writers.into_iter().collect();
    wv.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut tv: Vec<_> = tuples.into_iter().collect();
    tv.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut s = format!("    gatewrite flips {flips} | hits {:.2} | writer ", hits as f64 / flips.max(1) as f64);
    for ((w, rip), c) in wv.iter().take(5) {
        s += &format!("{} id {w} rip eboot+{rip:#x} n {c}; ", name_of_id(*w));
    }
    s += "| last ";
    for ((kind, asked, blk, fl, by), c) in tv.iter().take(8) {
        let outcome = match *fl {
            1 => "timeout",
            2 => "signal",
            _ => "none",
        };
        s += &format!("{} asked {} blocked {blk} {outcome} by {} n {c}; ", KIND_NAMES.get(*kind as usize).unwrap_or(&"other"), asked_txt(*asked), name_of_id(*by));
    }
    hist.sort_unstable();
    let mut bins = [0u64; 80];
    let (mut under, mut over) = (0u64, 0u64);
    for &v in hist.iter() {
        if v < -1000 {
            under += 1;
        } else if v >= 3000 {
            over += 1;
        } else {
            bins[((v + 1000) / 50) as usize] += 1;
        }
    }
    let mean = if hist.is_empty() { 0.0 } else { hist.iter().sum::<i64>() as f64 / hist.len() as f64 };
    let p50 = hist.get(hist.len().saturating_sub(1) / 2).copied().unwrap_or(0);
    let b: Vec<String> = bins.iter().map(|c| c.to_string()).collect();
    s += &format!("| wait_to_true b50 from -1000: {} under {under} over {over} mean {mean:.1} p50 {p50}\n", b.join(","));
    s
}

// ---- (c) Head phase stamps -------------------------------------------------------------------------------

const WR: usize = 1024;
/// [tag, start us, end us, kind (0 starve, 1 yields, 2 wake, 3 past wait), sub index, waited seq].
static WREC: [[AtomicU64; 6]; WR] = [const { [const { AtomicU64::new(0) }; 6] }; WR];
static WREC_N: AtomicU64 = AtomicU64::new(0);

/// A wait of the graphics command processor ended (`mod.rs` starve, `cp.rs` label wait on the gate
/// word).
pub fn wait_rec(kind: u64, start: u64, end: u64, sub: u64, seq: u64) {
    if !on1() {
        return;
    }
    let n = WREC_N.fetch_add(1, Relaxed) + 1;
    let e = &WREC[n as usize % WR];
    e[0].store(0, Relaxed);
    e[1].store(start, Relaxed);
    e[2].store(end, Relaxed);
    e[3].store(kind, Relaxed);
    e[4].store(sub, Relaxed);
    e[5].store(seq, Relaxed);
    e[0].store(n, Release);
}

/// The longest wait that ended in (lo, hi] (us): (start, end, kind, sub, seq).
pub fn wait_find(lo: u64, hi: u64) -> Option<[u64; 5]> {
    let n = WREC_N.load(Acquire);
    let mut best: Option<[u64; 5]> = None;
    let mut k = n;
    let mut seen = 0;
    while k >= 1 && seen < WR {
        let e = &WREC[k as usize % WR];
        if e[0].load(Acquire) == k {
            let v = [e[1].load(Relaxed), e[2].load(Relaxed), e[3].load(Relaxed), e[4].load(Relaxed), e[5].load(Relaxed)];
            if e[0].load(Acquire) == k && v[1] > lo && v[1] <= hi && best.map_or(true, |b| v[1] - v[0].min(v[1]) > b[1] - b[0].min(b[1])) {
                best = Some(v);
            }
            if e[0].load(Acquire) == k && v[1] <= lo {
                break;
            }
        }
        k -= 1;
        seen += 1;
    }
    best
}

/// A batch's wait value on the main queue's progress (a compute batch's submit) and the batch that
/// signalled a progress value.
static PV: [[AtomicU64; 2]; 4096] = [const { [const { AtomicU64::new(0) }; 2] }; 4096];
static PMAP: [[AtomicU64; 2]; 4096] = [const { [const { AtomicU64::new(0) }; 2] }; 4096];
/// The progress values of the latest page-table update (1) and the latest own prologue (2).
static PROG_VAL: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

thread_local! {
    static PROG_MARK: Cell<u8> = const { Cell::new(0) };
}

/// The next progress signal of this thread is a page-table update (1) or an own prologue (2): its
/// value is kept (`tune xq_gwait` 1). 0 clears.
#[inline]
pub fn progress_mark(kind: u8) {
    PROG_MARK.set(kind);
}

/// `vk::Ctx::progress_signal` made value `v` for a main queue submission that signals batch `seq`
/// (0: none).
#[inline]
pub fn progress_signaled(v: u64, seq: u64) {
    let m = PROG_MARK.replace(0);
    if m != 0 {
        PROG_VAL[(m as usize).min(2)].store(v, Relaxed);
    }
    if seq != 0 && on1() {
        let e = &PMAP[v as usize & 4095];
        e[0].store(v, Relaxed);
        e[1].store(seq, Relaxed);
    }
}

pub fn prog_val(kind: usize) -> u64 {
    PROG_VAL[kind % 3].load(Relaxed)
}

/// Compute batch `seq` waits for main queue progress `v` (or would, with `xq_gwait`).
pub fn pv_note(seq: u64, v: u64) {
    if on1() {
        let e = &PV[seq as usize & 4095];
        e[1].store(v, Relaxed);
        e[0].store(seq, Relaxed);
    }
}

fn pv_get(seq: u64) -> Option<u64> {
    let e = &PV[seq as usize & 4095];
    (seq != 0 && e[0].load(Relaxed) == seq).then(|| e[1].load(Relaxed))
}

fn pmap_get(v: u64) -> Option<u64> {
    let e = &PMAP[v as usize & 4095];
    (v != 0 && e[0].load(Relaxed) == v).then(|| e[1].load(Relaxed))
}

/// The progress value compute batch `seq` waited for and the main queue batch that signalled it.
pub fn pv_of(seq: u64) -> (Option<u64>, Option<u64>) {
    let v = pv_get(seq);
    (v, v.and_then(pmap_get))
}

/// The first use of a `tune xq_gwait` mode is logged once.
pub fn xq_gwait_once(mode: u64) {
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    let bit = 1u64 << mode.min(63);
    if LOGGED.fetch_or(bit, Relaxed) & bit == 0 {
        if mode == 1 {
            crate::info!("xq_gwait 1: compute batches skip the wait for the main queue's progress except for the latest page-table update and their own main-queue prologue (pictures may be wrong)");
        } else {
            crate::info!("xq_gwait {mode}: compute batches skip the wait for the main queue's progress altogether (no page-table or prologue edge kept; pictures may be wrong, the device may be lost)");
        }
    }
}

// ---- (e) Job wake latency ------------------------------------------------------------------------------------

/// 50 us bins, 0..2000 us, and over: ready (a condition seen true, else the submit) -> run, for
/// jobs ready before (0) and after (1) the latest gate write, and submit -> run (2).
static JW: [[AtomicU64; 41]; 3] = [const { [const { AtomicU64::new(0) }; 41] }; 3];
static JW_MISS: AtomicU64 = AtomicU64::new(0);
static JW_PREV: Mutex<([[u64; 41]; 3], u64)> = Mutex::new(([[0; 41]; 3], 0));

fn jw_add(i: usize, us: u64) {
    JW[i][(us / 50).min(40) as usize].fetch_add(1, Relaxed);
}

/// `jobidle::run_hook`: a worker runs a job at `run` (us) with the job table's stamps (job, first
/// seen, first seen true, condition, flags (bit 32: seen at its submit), compare value).
pub fn jobwake(run: u64, stamps: [u64; 6]) {
    let [_, seen, truth, _, flags, _] = stamps;
    if seen == 0 && truth == 0 {
        JW_MISS.fetch_add(1, Relaxed);
        return;
    }
    let posted = if flags >> 32 & 1 != 0 { seen } else { 0 };
    if posted != 0 {
        jw_add(2, run.saturating_sub(posted));
    }
    let ready = if truth != 0 { truth } else { posted };
    if ready == 0 {
        return;
    }
    let g = GATE_T.load(Relaxed);
    jw_add((g != 0 && ready >= g) as usize, run.saturating_sub(ready));
}

fn bin_pct(b: &[u64; 41], p: u64) -> u64 {
    let n: u64 = b.iter().sum();
    if n == 0 {
        return 0;
    }
    let want = (n * p).div_ceil(100).max(1);
    let mut acc = 0;
    for (i, c) in b.iter().enumerate() {
        acc += c;
        if acc >= want {
            return i as u64 * 50 + 25;
        }
    }
    2000
}

fn jobwake_line(flips: u64) -> String {
    let mut g = JW_PREV.lock();
    let mut d = [[0u64; 41]; 3];
    for i in 0..3 {
        for k in 0..41 {
            let v = JW[i][k].load(Relaxed);
            d[i][k] = v.saturating_sub(g.0[i][k]);
            g.0[i][k] = v;
        }
    }
    let miss = JW_MISS.load(Relaxed);
    let dm = miss.saturating_sub(g.1);
    g.1 = miss;
    let part = |name: &str, b: &[u64; 41]| {
        let n: u64 = b.iter().sum();
        let c: Vec<String> = b.iter().map(|x| x.to_string()).collect();
        format!("{name} n {:.2} p50 {} p90 {} b50 {}", n as f64 / flips.max(1) as f64, bin_pct(b, 50), bin_pct(b, 90), c.join(","))
    };
    format!(
        "    jobwake flips {flips} | {} | {} | posted_run p50 {} p90 {} | miss {dm}\n",
        part("pre", &d[0]),
        part("post", &d[1]),
        bin_pct(&d[2], 50),
        bin_pct(&d[2], 90)
    )
}

// ---- (b) Sleep census ---------------------------------------------------------------------------------------------

const TK_CPG: u8 = 1;
const TK_CPC: u8 = 2;
const TK_HELP: u8 = 3;
const TK_JOB: u8 = 4;
const TK_TITLE: u8 = 5;
const TK_PRES: u8 = 6;
const TK_OTHER: u8 = 7;
const TK_NAMES: [&str; 8] = ["?", "cpg", "cpc", "help", "job", "title", "pres", "other"];

/// This thread ran a job worker hook.
#[inline]
pub fn mark_job_worker() {
    if !JOBW.get() {
        JOBW.set(true);
    }
}

fn thread_kind() -> u8 {
    if JOBW.get() {
        return TK_JOB;
    }
    let k = TK.get();
    if k != 0 {
        return k;
    }
    let name = crate::log::thread_name();
    let k = if name == "gpu-gfx" {
        TK_CPG
    } else if name.starts_with("gpu-acb") && !name.contains("-par") {
        TK_CPC
    } else if name.starts_with("gpu-") && name.contains("-par") {
        TK_HELP
    } else if crate::thread::current().is_some() {
        TK_TITLE
    } else if name == "vblank" {
        TK_PRES
    } else {
        TK_OTHER
    };
    TK.set(k);
    k
}

const SCN: usize = 64;
/// By call site and thread kind: [key, calls, asked us, slept us, calls without a limit].
static SC: [[AtomicU64; 5]; SCN] = [const { [const { AtomicU64::new(0) }; 5] }; SCN];
static SC_PREV: Mutex<[[u64; 5]; SCN]> = Mutex::new([[0; 5]; SCN]);

fn tpu() -> u64 {
    static T: AtomicU64 = AtomicU64::new(0);
    let t = T.load(Relaxed);
    if t != 0 {
        return t;
    }
    let t = (crate::hle::kernel::time::tsc_hz() / 1_000_000).max(1);
    T.store(t, Relaxed);
    t
}

#[inline]
pub fn tsc() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// A sleep or wait at `loc` that began at TSC `t0` ended: `asked` us (None: no limit).
pub fn sleep_end(loc: &'static Location<'static>, asked: Option<u64>, t0: u64) {
    let slept = tsc().wrapping_sub(t0) / tpu();
    let kind = thread_kind();
    let key = (loc as *const Location<'static> as usize as u64 & ((1 << 56) - 1)) | (kind as u64) << 56;
    let h = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize;
    for k in 0..SCN {
        let e = &SC[(h + k) % SCN];
        let cur = e[0].load(Relaxed);
        if cur == key || (cur == 0 && (e[0].compare_exchange(0, key, Relaxed, Relaxed).is_ok() || e[0].load(Relaxed) == key)) {
            e[1].fetch_add(1, Relaxed);
            match asked {
                Some(a) => e[2].fetch_add(a, Relaxed),
                None => e[4].fetch_add(1, Relaxed),
            };
            e[3].fetch_add(slept, Relaxed);
            return;
        }
    }
}

fn short_file(f: &str) -> String {
    let f = f.replace('\\', "/");
    match f.rsplit_once("src/") {
        Some((_, r)) => r.to_string(),
        None => f,
    }
}

fn sleep_line(flips: u64) -> String {
    let mut g = SC_PREV.lock();
    let mut rows: Vec<(u64, [u64; 5])> = Vec::new();
    for (i, e) in SC.iter().enumerate() {
        let key = e[0].load(Relaxed);
        if key == 0 {
            continue;
        }
        let mut d = [key, 0, 0, 0, 0];
        for k in 1..5 {
            let v = e[k].load(Relaxed);
            d[k] = v.saturating_sub(g[i][k]);
            g[i][k] = v;
        }
        if d[1] > 0 {
            rows.push((key, d));
        }
    }
    rows.sort_unstable_by(|a, b| b.1[3].cmp(&a.1[3]).then(b.1[1].cmp(&a.1[1])));
    let f = flips.max(1) as f64;
    let mut s = format!("    sleepcensus flips {flips} | ");
    for (key, d) in rows.iter().take(24) {
        let loc = unsafe { &*((key & ((1 << 56) - 1)) as usize as *const Location<'static>) };
        let kind = TK_NAMES[((key >> 56) as usize).min(7)];
        let asked = if d[4] == d[1] { "inf".to_string() } else { format!("{:.2}", d[2] as f64 / f) };
        s += &format!("{}:{} {kind} c {:.2} a {asked} s {:.2}; ", short_file(loc.file()), loc.line(), d[1] as f64 / f, d[3] as f64 / f);
    }
    s.push('\n');
    s
}

// ---- (f) Helper wake latency, (g) idle spin counts -----------------------------------------------------

const PWB: usize = 101;
const PW_SUM: usize = 4 * PWB;
const PW_GIVE: usize = PW_SUM + 4;
const PW_SPIN: usize = PW_GIVE + 10;
const PW_N: usize = PW_SPIN + 3;
/// One flat table of relaxed counters: for each of 4 kinds (0 give to the graphics helpers, 1 give to
/// the compute helpers, 2 turn wait, 3 collect wait) 101 bins of 10 us (the last: over 1000 us), then
/// the 4 kinds' latency sums (TSC ticks), then for each give kind [runs, wakes, nosleep, latest start
/// sum, first start sum] (ticks, the sums wrap), then the idle spin [found, blocked, us spun].
static PW: [AtomicU64; PW_N] = [const { AtomicU64::new(0) }; PW_N];
static PW_PREV: Mutex<[u64; PW_N]> = Mutex::new([0; PW_N]);

fn pw_hist(kind: usize, ticks: u64) {
    let us = ticks / tpu();
    PW[kind * PWB + (us / 10).min(PWB as u64 - 1) as usize].fetch_add(1, Relaxed);
    PW[PW_SUM + kind].fetch_add(ticks, Relaxed);
}

/// A run was given to the helpers and their wake called (`par::Pool::wake_run`).
#[inline]
pub fn give_note(g: usize) {
    PW[PW_GIVE + g * 5].fetch_add(1, Relaxed);
}

/// A helper (`g`: 0 graphics, 1 compute) began its first chunk of a run whose wake call was at TSC
/// `give` (0: not stamped yet: counted with those that did not sleep, no latency), after it slept
/// (`slept`) or without. `first` and `late` are the run's first and latest start so far (TSC): the
/// sums over runs of (first start - give) and (latest start - give) are kept as running deltas.
pub fn helper_start(g: usize, give: u64, first: &AtomicU64, late: &AtomicU64, slept: bool) {
    let base = PW_GIVE + g * 5;
    if give == 0 {
        PW[base + 2].fetch_add(1, Relaxed);
        return;
    }
    let t = tsc();
    let pf = first.fetch_min(t, Relaxed);
    if pf == u64::MAX {
        PW[base + 4].fetch_add(t.saturating_sub(give), Relaxed);
    } else if t < pf {
        PW[base + 4].fetch_sub(pf - t, Relaxed);
    }
    let pl = late.fetch_max(t, Relaxed).max(give);
    if t > pl {
        PW[base + 3].fetch_add(t - pl, Relaxed);
    }
    if slept {
        PW[base + 1].fetch_add(1, Relaxed);
        pw_hist(g, t.saturating_sub(give));
    } else {
        PW[base + 2].fetch_add(1, Relaxed);
    }
}

/// A wait that blocked ended `kind` (2 turn wait, 3 collect wait) after the wake stamped at TSC
/// `stamp` (0: none known: not counted).
#[inline]
pub fn wake_lat(kind: usize, stamp: u64) {
    if stamp != 0 {
        pw_hist(kind, tsc().saturating_sub(stamp));
    }
}

/// `tune par_idle_spin` is used: logged once.
pub fn idle_spin_once(us: u64) {
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if LOGGED.swap(1, Relaxed) == 0 {
        crate::info!("par_idle_spin {us}: idle helpers spin up to {us} us before they block");
    }
}

/// An idle helper's spin ended: it found work (`found`) or ran out and blocks, after `us`.
pub fn idle_spin_end(found: bool, us: u64) {
    PW[PW_SPIN + (!found) as usize].fetch_add(1, Relaxed);
    PW[PW_SPIN + 2].fetch_add(us, Relaxed);
}

fn pw_pct(b: &[u64], p: u64) -> u64 {
    let n: u64 = b.iter().sum();
    if n == 0 {
        return 0;
    }
    let want = (n * p).div_ceil(100).max(1);
    let mut acc = 0;
    for (i, c) in b.iter().enumerate() {
        acc += c;
        if acc >= want {
            return i as u64 * 10 + 5;
        }
    }
    1000
}

fn pw_part(d: &[u64; PW_N], kind: usize, f: f64) -> String {
    let b = &d[kind * PWB..(kind + 1) * PWB];
    let n: u64 = b.iter().sum();
    let mean = if n == 0 { 0.0 } else { d[PW_SUM + kind] as f64 / tpu() as f64 / n as f64 };
    let c: Vec<String> = b.iter().map(|x| x.to_string()).collect();
    let _ = f;
    format!("p50 {} p90 {} mean {mean:.1} b10 {}", pw_pct(b, 50), pw_pct(b, 90), c.join(","))
}

/// The `parwake` line: per flip since the last status, empty unless bit 4 or `par_idle_spin`.
fn parwake_line(flips: u64) -> String {
    let spin = crate::gpu::tune::par_idle_spin() > 0;
    let bit4 = on4();
    if !spin && !bit4 {
        return String::new();
    }
    let mut p = PW_PREV.lock();
    let mut d = [0u64; PW_N];
    for i in 0..PW_N {
        let v = PW[i].load(Relaxed);
        d[i] = v.wrapping_sub(p[i]);
        p[i] = v;
    }
    let f = flips.max(1) as f64;
    let mut s = format!("    parwake flips {flips} | ");
    if bit4 {
        for (g, name) in ["gfx", "cmp"].iter().enumerate() {
            let base = PW_GIVE + g * 5;
            // (The two sums are signed: a later first start can lower the first's.)
            let ms = |v: u64| v as i64 as f64 / (tpu() as f64 * 1000.0) / f;
            s += &format!(
                "give {name} runs {:.2} wakes {:.2} nosleep {:.2} {} | lateststart sum {:.3} | firststart sum {:.3} | ",
                d[base] as f64 / f,
                d[base + 1] as f64 / f,
                d[base + 2] as f64 / f,
                pw_part(&d, g, f),
                ms(d[base + 3]),
                ms(d[base + 4])
            );
        }
        for (k, name) in [(2, "turn"), (3, "collect")] {
            let n: u64 = d[k * PWB..(k + 1) * PWB].iter().sum();
            s += &format!("{name} n {:.2} {} | ", n as f64 / f, pw_part(&d, k, f));
        }
    }
    s += &format!("idlespin n_found {:.2} n_blocked {:.2} spun {:.3}
", d[PW_SPIN] as f64 / f, d[PW_SPIN + 1] as f64 / f, d[PW_SPIN + 2] as f64 / 1000.0 / f);
    s
}

// ---- The status block ---------------------------------------------------------------------------------------------------

static LAST_FRAMES: AtomicU64 = AtomicU64::new(0);

/// The lines for the status block (`jobidle::status`): empty with `gate_inst` 0.
pub fn status_lines() -> String {
    let bits = crate::gpu::tune::gate_inst();
    // (`tune run_cross`: its line, empty while it is 0.)
    let rc = crate::gpu::cp::runcross_line();
    if bits == 0 && crate::gpu::tune::par_idle_spin() == 0 {
        return rc;
    }
    let frames = crate::gpu::FRAMES.load(Relaxed);
    let flips = frames.saturating_sub(LAST_FRAMES.swap(frames, Relaxed));
    let mut s = String::new();
    if bits & 1 != 0 {
        let mut hist = std::mem::take(&mut *GATE_HIST.lock());
        s += &gate_line(flips, &mut hist);
        s += &jobwake_line(flips);
    }
    if bits & 2 != 0 {
        s += &sleep_line(flips);
        s += &crate::hle::waitcensus::titlesleep_line(flips);
    }
    s += &parwake_line(flips);
    s += &rc;
    s
}
