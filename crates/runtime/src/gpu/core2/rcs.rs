//! Lane RCS: where a recorder's time goes (`tune core2_rcs` 1, counting only). A recorder's busy time
//! (from after its claim to before its complete, the span `C_REC_NS` measures) is split by part with the
//! cycle counter: load and begin, record, served versions, read set, history pre-check, lock waits, pack and
//! close, give-back. Outside busy: the claim (scan, idle in the wait, waits for the shared lock) and the
//! complete. Every number is added into the thread's own accumulator while a piece is recorded and flushed
//! once at the end of the piece into the recorder's own cache line (`RCS`), so recorders share no line.
//! Nothing here runs while the tune is 0: the thread flag `ON` is false, and every helper returns at once.
//!
//! Nesting: `nested` is the running total of ticks that served versions and lock waits added. A region is
//! `mark()` and `close(P, m)`: `close` adds the ticks of the region less what nested parts took inside it.
//! So `P_REC` and `P_PRE` hold their own time, and `P_SERVE` and `P_LOCK` hold theirs. Served versions are
//! timed for 1 call in 8 (8 x the ticks): the sum can differ a little from busy, and the rest prints as
//! "other".

use super::super::cp::Cp;
use super::super::threadcpu;
use super::tsc;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering};

// Parts inside busy (ticks).
pub const P_LOAD: usize = 0;
pub const P_REC: usize = 1;
pub const P_SERVE: usize = 2;
pub const P_SET: usize = 3;
pub const P_PRE: usize = 4;
pub const P_LOCK: usize = 5;
pub const P_PACK: usize = 6;
pub const P_GIVE: usize = 7;
/// Busy by the cycle counter, and the thread's own cycles in it.
pub const P_BUSY: usize = 8;
pub const P_CPU: usize = 9;
// Outside busy (ticks): the claim in all, the wait in the condition variable, waits for the shared lock at
// the claim, the complete in all, waits for the shared lock at the complete.
pub const O_CLAIM: usize = 10;
pub const O_IDLE: usize = 11;
pub const O_SHW: usize = 12;
pub const O_DONE: usize = 13;
pub const O_DONEW: usize = 14;
// Lock waits by lock (ns): the first of six.
const K0: usize = 15;
pub const K_HIST: u8 = 0;
pub const K_IMAGE: u8 = 1;
pub const K_WLOG: u8 = 2;
pub const K_COPY: u8 = 3;
pub const K_HOMES: u8 = 4;
pub const K_MAILBOX: u8 = 5;
const K_N: usize = 6;
// Counts.
const N_PIECES: usize = 21;
const N_RECORDS: usize = 22;
const N_CMDS: usize = 23;
const N_SERVE: usize = 24;
const N_SERVE_T: usize = 25;
const N_NOKEPT: usize = 26;
const T_NOKEPT: usize = 27;
const N_PART: usize = 28;
const T_PART: usize = 29;
/// Waits in the claim's condition variable (each one follows an empty scan).
const N_EMPTY: usize = 30;
const N: usize = 32;

/// One recorder's totals, alone on its cache lines.
#[repr(align(64))]
struct Slot([AtomicU64; N]);

static RCS: [Slot; 16] = [const { Slot([const { AtomicU64::new(0) }; N]) }; 16];

struct Acc {
    v: [u64; N],
    nested: u64,
}

thread_local! {
    /// A piece is being counted on this thread.
    static ON: Cell<bool> = const { Cell::new(false) };
    /// The recorder's index.
    static IDX: Cell<usize> = const { Cell::new(0) };
    static ACC: RefCell<Acc> = const { RefCell::new(Acc { v: [0; N], nested: 0 }) };
}

/// The recorder's index, set once at the thread's start.
pub fn set_index(i: usize) {
    IDX.with(|x| x.set(i.min(15)));
}

/// Whether a piece is being counted on this thread.
#[inline]
pub fn on() -> bool {
    ON.with(|o| o.get())
}

/// Measures the counter's rate now (a first use waits 20 ms), so no piece pays for it.
pub fn warm() {
    let _ = threadcpu::tsc_hz();
}

/// A recorder has claimed a piece: counting starts.
pub fn begin_piece() {
    ACC.with(|a| {
        let mut a = a.borrow_mut();
        a.v = [0; N];
        a.nested = 0;
    });
    ON.with(|o| o.set(true));
}

/// The piece is recorded: its numbers go into the recorder's totals and counting stops.
pub fn end_piece() {
    ON.with(|o| o.set(false));
    let i = IDX.with(|x| x.get());
    ACC.with(|a| {
        let mut a = a.borrow_mut();
        a.v[N_PIECES] += 1;
        for (k, &x) in a.v.iter().enumerate() {
            if x != 0 {
                RCS[i].0[k].fetch_add(x, Ordering::Relaxed);
            }
        }
    });
}

/// A region's start: the counter and the nested total now.
#[derive(Clone, Copy, Default)]
pub struct Mark {
    t: u64,
    n: u64,
}

#[inline]
pub fn mark() -> Mark {
    if !on() {
        return Mark::default();
    }
    let n = ACC.with(|a| a.borrow().nested);
    Mark { t: tsc(), n }
}

/// A region's end: its ticks, less what served versions and lock waits took inside it, go to part `p`.
#[inline]
pub fn close(p: usize, m: Mark) {
    if !on() {
        return;
    }
    let now = tsc();
    ACC.with(|a| {
        let mut a = a.borrow_mut();
        let d = now.wrapping_sub(m.t) as i64 - a.nested.wrapping_sub(m.n) as i64;
        a.v[p] += d.max(0) as u64;
    });
}

/// Adds `n` to a field of the piece being counted.
#[inline]
pub fn add(i: usize, n: u64) {
    if !on() {
        return;
    }
    ACC.with(|a| a.borrow_mut().v[i] += n);
}

/// A lock wait of `ns` on lock `k` (`K_*`; 255 and more: not counted).
#[inline]
pub fn lock_wait(k: u8, ns: u64) {
    if k as usize >= K_N || !on() {
        return;
    }
    let t = (ns as f64 * threadcpu::tsc_hz() / 1e9) as u64;
    ACC.with(|a| {
        let mut a = a.borrow_mut();
        a.v[K0 + k as usize] += ns;
        a.v[P_LOCK] += t;
        a.nested += t;
    });
}

/// Ticks served versions took (8 x a sampled call).
#[inline]
pub fn serve_ticks(t: u64) {
    ACC.with(|a| {
        let mut a = a.borrow_mut();
        a.v[P_SERVE] += t;
        a.nested += t;
    });
}

/// The version view ended: its serve calls and the ones that were timed.
pub fn serve_counts(calls: u64, timed: u64) {
    add(N_SERVE, calls);
    add(N_SERVE_T, timed);
}

/// A record (one `run_chunk`) ended with `cmds` commands.
pub fn record_done(cmds: u64) {
    add(N_RECORDS, 1);
    add(N_CMDS, cmds);
}

/// The piece's busy ticks, with the outcome: nothing kept, or stopped in part.
pub fn outcome(busy: u64, nothing_kept: bool, in_part: bool) {
    if nothing_kept {
        add(N_NOKEPT, 1);
        add(T_NOKEPT, busy);
    } else if in_part {
        add(N_PART, 1);
        add(T_PART, busy);
    }
}

/// Ticks outside busy (the claim and the complete), straight into the recorder's totals.
pub fn outside(i: usize, ticks: u64) {
    let k = IDX.with(|x| x.get());
    RCS[k].0[i].fetch_add(ticks, Ordering::Relaxed);
    if i == O_IDLE {
        RCS[k].0[N_EMPTY].fetch_add(1, Ordering::Relaxed);
    }
}

/// `Cp::worker_discard`, timed into give-back; the pack region begun at `pm` ends first.
pub fn discard(cp: &mut Cp, pm: Mark) {
    close(P_PACK, pm);
    let g = mark();
    cp.worker_discard();
    close(P_GIVE, g);
}

/// `profile reset`.
pub fn reset() {
    for s in RCS.iter() {
        for x in s.0.iter() {
            x.store(0, Ordering::Relaxed);
        }
    }
}

fn sum() -> [u64; N] {
    let mut t = [0u64; N];
    for s in RCS.iter() {
        for (k, x) in s.0.iter().enumerate() {
            t[k] += x.load(Ordering::Relaxed);
        }
    }
    t
}

/// The text for the `core2` line: empty while the tune is 0 and nothing was counted. `rec_pieces` and
/// `rec_cmds` are the recorders' pieces and commands (`C_REC_PIECES`, `C_REC_CMDS`), `timer_ns` busy by the
/// timer (`C_REC_NS`).
pub fn report(flips: f64, hz: f64, rec_pieces: u64, rec_cmds: u64, timer_ns: u64) -> String {
    let lvl = super::super::tune::core2_rcs();
    let t = sum();
    if lvl == 0 && t[P_BUSY] == 0 && t[O_CLAIM] == 0 {
        return String::new();
    }
    let ms = |x: u64| x as f64 * 1e3 / hz / flips;
    let lms = |x: u64| x as f64 / 1e6 / flips;
    let pieces = rec_pieces.max(1) as f64;
    let cmds = rec_cmds.max(1) as f64;
    let up = |x: u64| x as f64 * 1e6 / hz / pieces;
    let uc = |x: u64| x as f64 * 1e6 / hz / cmds;
    let named = t[P_LOAD] + t[P_REC] + t[P_SERVE] + t[P_SET] + t[P_PRE] + t[P_LOCK] + t[P_PACK] + t[P_GIVE];
    let busy = ms(t[P_BUSY]);
    let other = busy - ms(named);
    let pct = if t[P_BUSY] == 0 { 0.0 } else { named as f64 * 100.0 / t[P_BUSY] as f64 };
    let cpu = if t[P_CPU] == 0 { "n/a".to_string() } else { format!("{:.2}", ms(t[P_CPU])) };
    let off = if t[P_CPU] == 0 { "n/a".to_string() } else { format!("{:.2}", busy - ms(t[P_CPU])) };
    let scan = t[O_CLAIM].saturating_sub(t[O_IDLE]).saturating_sub(t[O_SHW]);
    let pairs = [
        ("load", t[P_LOAD]),
        ("record", t[P_REC]),
        ("read set and served", t[P_SET] + t[P_SERVE]),
        ("pre-check", t[P_PRE]),
        ("locks", t[P_LOCK]),
        ("pack", t[P_PACK]),
        ("give-back", t[P_GIVE]),
    ];
    let per_piece: Vec<String> = pairs.iter().map(|(n, x)| format!("{n} {:.1}", up(*x))).collect();
    let per_cmd: Vec<String> = pairs.iter().map(|(n, x)| format!("{n} {:.2}", uc(*x))).collect();
    format!(
        "recorder ms a flip by part (tune core2_rcs {lvl}): busy {busy:.2} (busy by the timer {timer:.2}), scan and claim {scan:.2} (outside busy; SH lock waits {shw:.2}, empty scans {empty:.1} a flip), load and begin {load:.2}, record (run_chunk) {rec:.2}, read set and served versions {vs:.2} (served versions {sv:.2}, read set {set:.2}; serve calls a flip {calls:.0}, timed 1 in 8 {timed:.0}), history pre-check {pre:.2}, lock waits {lock:.2} (history {k0:.2}, image cache {k1:.2}, write logs {k2:.2}, copy cache {k3:.2}, homes {k4:.2}, mailbox {k5:.2}), pack and close {pack:.2}, give-back {give:.2} (pieces with nothing kept a flip {nk:.1}, their busy {nkt:.2} ms; in part {np:.1}, their busy {npt:.2} ms), other {other:.2} (named parts are {pct:.1}% of busy); on CPU {cpu}, off CPU {off}; per piece us: {pp}; per command us: {pc}; records a flip {recs:.1} ({rpp:.2} a piece, commands counted a flip {cc:.0}); complete {done:.2} (outside busy; SH waits {donew:.2}); idle in claim {idle:.2}",
        timer = timer_ns as f64 / 1e6 / flips,
        shw = ms(t[O_SHW]),
        empty = t[N_EMPTY] as f64 / flips,
        load = ms(t[P_LOAD]),
        rec = ms(t[P_REC]),
        vs = ms(t[P_SERVE] + t[P_SET]),
        sv = ms(t[P_SERVE]),
        set = ms(t[P_SET]),
        calls = t[N_SERVE] as f64 / flips,
        timed = t[N_SERVE_T] as f64 / flips,
        pre = ms(t[P_PRE]),
        lock = ms(t[P_LOCK]),
        k0 = lms(t[K0]),
        k1 = lms(t[K0 + 1]),
        k2 = lms(t[K0 + 2]),
        k3 = lms(t[K0 + 3]),
        k4 = lms(t[K0 + 4]),
        k5 = lms(t[K0 + 5]),
        pack = ms(t[P_PACK]),
        give = ms(t[P_GIVE]),
        nk = t[N_NOKEPT] as f64 / flips,
        nkt = ms(t[T_NOKEPT]),
        np = t[N_PART] as f64 / flips,
        npt = ms(t[T_PART]),
        pp = per_piece.join(", "),
        pc = per_cmd.join(", "),
        recs = t[N_RECORDS] as f64 / flips,
        rpp = t[N_RECORDS] as f64 / pieces,
        cc = t[N_CMDS] as f64 / flips,
        done = ms(t[O_DONE]),
        donew = ms(t[O_DONEW]),
        idle = ms(t[O_IDLE]),
    )
}
