//! Lane RCS2: where a recorder's `run_chunk` time goes, by what a command does (`tune core2_rcs` 2,
//! counting only). The old core is counted the same way while `tune core2` is 0: its graphics workers
//! (`run_chunk`) and its main graphics command processor (`Cp::run`). Both record through the same
//! functions, so one sampler serves both.
//!
//! A group is a command and the state packets before it. A group's time is cut at the boundaries the code
//! already has (a packet's decode, a command's front, each executor step mark): each cut reads the cycle
//! counter once and puts the time since the last read into the class that just ran. The first group of each
//! chunk is always timed. Later groups are timed about 1 in 8 (a per-thread random gap of 5 to 12), and every
//! group is counted. A class's ms is the first groups' ticks plus the timed later groups' ticks times
//! (later groups / later groups timed).
//!
//! Every thread times 256 back-to-back reads once and takes (reads closed into a class) x (that cost) off the
//! class. Nests (batch begin, uploads) are timed apart and taken out of the interval around them.
//!
//! Nothing here runs while the tune is not 2: no span is open, so `SAMPLED` is false and every helper
//! returns at once. A thread's numbers are added into its own cells and flushed at the end of each span into
//! the thread's slot (`SLOTS`), so threads share no line (but for threads past the 32nd, which share the last).

use super::super::cp::is_state;
use super::super::threadcpu;
use super::tsc;
use crate::hle::libs::agc_cmd::op;
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

// Classes.
pub const C_LOOP: u8 = 0;
pub const C_STATE: u8 = 1;
pub const C_OTHER: u8 = 2;
pub const C_FRONT: u8 = 3;
pub const C_IND: u8 = 4;
pub const C_SHADER: u8 = 5;
pub const C_MEM: u8 = 6;
pub const C_UPLOAD: u8 = 7;
pub const C_INDEX: u8 = 8;
pub const C_TARGET: u8 = 9;
pub const C_HAZARD: u8 = 10;
pub const C_PIPE: u8 = 11;
pub const C_DESC: u8 = 12;
pub const C_BATCH: u8 = 13;
pub const C_DRAW: u8 = 14;
pub const C_TRACK: u8 = 15;
pub const NC: usize = 16;

/// The classes' names for the report, by id.
pub const NAMES: [&str; NC] = [
    "packet loop",
    "state apply",
    "other packets",
    "command front",
    "indirect arguments",
    "shader prepare",
    "buffer and texture sync",
    "uploads",
    "vertex, index and indirect setup",
    "render targets",
    "image hazards",
    "pipeline",
    "descriptors and binding",
    "batch begin",
    "draw or dispatch call",
    "write tracking",
];

// Buckets: a recorder, the old core's main graphics command processor, the old core's graphics workers.
pub const B_REC: u8 = 0;
pub const B_OLD_CP: u8 = 1;
pub const B_OLD_WK: u8 = 2;

// Counts (after the classes' sums in a thread's cells and in a slot).
const K_GF: usize = 0; // groups, first
const K_GL: usize = 1; // groups, later
const K_LT: usize = 2; // later groups timed
const K_DRAW: usize = 3;
const K_DISP: usize = 4;
const K_PKT: usize = 5; // packets in timed groups
const K_RCT: usize = 6; // run_chunk ticks
const K_RCN: usize = 7; // run_chunk calls
const K_TKF: usize = 8; // read ticks taken off, first groups
const K_TKL: usize = 9; // read ticks taken off, later groups
const K_COST: usize = 10; // calibrated ticks a read, summed over spans
const K_COSTN: usize = 11; // spans
const NK: usize = 12;
/// Slot cells: first groups' sums, later groups' sums, counts.
const NCELL: usize = 2 * NC + NK;

/// One thread's cells, in one thread-local so a helper does one lookup.
struct St {
    sampled: Cell<bool>,
    between_serial_packets: Cell<bool>,
    first: Cell<bool>,
    in_span: Cell<bool>,
    calibrated: Cell<bool>,
    bucket: Cell<u8>,
    /// 255 until assigned.
    slot: Cell<u8>,
    gap: Cell<u32>,
    rng: Cell<u32>,
    /// Packets in the current group (counted whether the group is timed or not).
    pkts: Cell<u32>,
    last: Cell<u64>,
    nest: Cell<u64>,
    cost: Cell<u64>,
    acc: [Cell<u64>; NC],
    cnt: [Cell<u32>; NC],
    sum_f: [Cell<i64>; NC],
    sum_l: [Cell<i64>; NC],
    n: [Cell<u64>; NK],
}

thread_local! {
    static ST: St = const {
        St {
            sampled: Cell::new(false),
            between_serial_packets: Cell::new(false),
            first: Cell::new(false),
            in_span: Cell::new(false),
            calibrated: Cell::new(false),
            bucket: Cell::new(0),
            slot: Cell::new(255),
            gap: Cell::new(0),
            rng: Cell::new(1),
            pkts: Cell::new(0),
            last: Cell::new(0),
            nest: Cell::new(0),
            cost: Cell::new(0),
            acc: [const { Cell::new(0) }; NC],
            cnt: [const { Cell::new(0) }; NC],
            sum_f: [const { Cell::new(0) }; NC],
            sum_l: [const { Cell::new(0) }; NC],
            n: [const { Cell::new(0) }; NK],
        }
    };
}

/// One thread's totals by bucket, alone on its cache lines.
#[repr(align(128))]
struct Slot([[AtomicU64; NCELL]; 3]);

static SLOTS: [Slot; 32] = [const { Slot([const { [const { AtomicU64::new(0) }; NCELL] }; 3]) }; 32];
static NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn bump(s: &St, k: usize, v: u64) {
    s.n[k].set(s.n[k].get().wrapping_add(v));
}

/// Closes the interval since the last read into class `c`, less the nests inside it.
#[inline]
fn lap_in(s: &St, c: usize) {
    if s.between_serial_packets.get() {
        return;
    }
    let t = tsc();
    let d = t.saturating_sub(s.last.get()).saturating_sub(s.nest.get());
    s.nest.set(0);
    s.acc[c].set(s.acc[c].get().wrapping_add(d));
    s.cnt[c].set(s.cnt[c].get() + 1);
    s.last.set(t);
}

/// Closes the time since the last read into class `c` (`C_*`), on a timed group.
#[inline]
pub fn lap(c: u8) {
    ST.with(|s| {
        if s.sampled.get() {
            lap_in(s, c as usize);
        }
    });
}

/// Whether the current group is timed.
#[inline]
pub fn sampled() -> bool {
    ST.with(|s| s.sampled.get() && !s.between_serial_packets.get())
}

/// Whether a span is open on this thread.
#[inline]
pub fn in_span() -> bool {
    ST.with(|s| s.in_span.get())
}

/// A nest's start: the counter now, or 0 when the group is not timed.
#[inline]
pub fn nest_mark() -> u64 {
    ST.with(|s| if s.sampled.get() && !s.between_serial_packets.get() { tsc().max(1) } else { 0 })
}

/// A nest's end: its ticks go to class `c`, and the next `lap` takes them out of its own interval.
#[inline]
pub fn nest_close(c: u8, m: u64) {
    if m == 0 {
        return;
    }
    ST.with(|s| {
        if s.sampled.get() {
            let d = tsc().saturating_sub(m);
            s.acc[c as usize].set(s.acc[c as usize].get().wrapping_add(d));
            s.nest.set(s.nest.get().wrapping_add(d));
        }
    });
}

/// Whether `opcode` is a draw (the draw arm of `Cp::packet`).
#[inline]
pub fn is_draw(opcode: u32) -> bool {
    matches!(
        opcode,
        op::DRAW_INDEX_2
            | op::DRAW_INDEX_AUTO
            | op::DRAW_INDEX_OFFSET_2
            | op::DRAW_INDIRECT
            | op::DRAW_INDEX_INDIRECT
            | op::DRAW_INDIRECT_MULTI
            | op::DRAW_INDEX_INDIRECT_MULTI
            | op::DRAW_INDEX_MULTI_AUTO
    )
}

/// The class of a packet that is not a command: state apply, or other packets.
#[inline]
fn class_of(opcode: u32) -> u8 {
    if is_state(opcode) || matches!(opcode, op::SET_PREDICATION | op::CLEAR_STATE | op::CONTEXT_CONTROL) {
        C_STATE
    } else {
        C_OTHER
    }
}

/// The packet is done. A packet that is not a command closes its class (state apply or other packets). A
/// command closes `C_FRONT`, is counted (a draw or a dispatch), and ends the group.
#[inline]
pub fn pkt_post(opcode: u32, command: bool, draw: bool) {
    ST.with(|s| {
        if !s.in_span.get() {
            return;
        }
        if !command {
            s.pkts.set(s.pkts.get() + 1);
            if s.sampled.get() {
                lap_in(s, class_of(opcode) as usize);
            }
            return;
        }
        s.pkts.set(s.pkts.get() + 1);
        if s.sampled.get() {
            lap_in(s, C_FRONT as usize);
        }
        bump(s, if draw { K_DRAW } else { K_DISP }, 1);
        group_end(s);
    });
}

/// The old core's main graphics command processor: the time between packets (its planning and
/// scheduling) is not a class, so the next packet starts a fresh interval.
#[inline]
pub fn pkt_pre_serial() {
    ST.with(|s| {
        s.between_serial_packets.set(false);
        if s.sampled.get() {
            s.last.set(tsc());
            s.nest.set(0);
        }
    });
}

/// Stop charging time after a serial packet, including while the CP collects workers.
#[inline]
pub fn pkt_post_serial(opcode: u32, command: bool, draw: bool) {
    pkt_post(opcode, command, draw);
    ST.with(|s| s.between_serial_packets.set(true));
}

/// Puts the timed group's classes into the first or later sums, with the read cost taken off.
fn flush_acc(s: &St) {
    let first = s.first.get();
    let cost = s.cost.get();
    let mut taken = 0u64;
    for c in 0..NC {
        let k = s.cnt[c].get();
        let a = s.acc[c].get();
        if k == 0 && a == 0 {
            continue;
        }
        let off = k as u64 * cost;
        taken += off;
        let net = (a as i64).wrapping_sub(off as i64);
        let cell = if first { &s.sum_f[c] } else { &s.sum_l[c] };
        cell.set(cell.get().wrapping_add(net));
        s.acc[c].set(0);
        s.cnt[c].set(0);
    }
    bump(s, if first { K_TKF } else { K_TKL }, taken);
}

/// A group ends: it is counted (first or later); a timed one goes into the sums; the next group's
/// timing is decided.
fn group_end(s: &St) {
    let timed = s.sampled.get();
    if s.first.get() {
        bump(s, K_GF, 1);
    } else {
        bump(s, K_GL, 1);
        if timed {
            bump(s, K_LT, 1);
        }
    }
    if timed {
        bump(s, K_PKT, s.pkts.get() as u64);
        flush_acc(s);
    }
    s.pkts.set(0);
    s.first.set(false);
    let g = s.gap.get().saturating_sub(1);
    if g == 0 {
        let mut x = s.rng.get();
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s.rng.set(x);
        s.gap.set(5 + (x & 7));
        s.sampled.set(true);
        s.nest.set(0);
        s.last.set(tsc());
    } else {
        s.gap.set(g);
        s.sampled.set(false);
    }
}

/// Once per thread: the rate of the counter, then the ticks one `lap` costs.
fn calibrate() {
    let _ = threadcpu::tsc_hz();
    ST.with(|s| {
        s.sampled.set(true);
        s.nest.set(0);
        s.last.set(tsc());
    });
    for _ in 0..256 {
        lap(C_LOOP);
    }
    ST.with(|s| {
        s.cost.set(s.acc[0].get() / 256);
        s.acc[0].set(0);
        s.cnt[0].set(0);
        s.sampled.set(false);
        s.calibrated.set(true);
    });
}

/// An open span (a `run_chunk`, or the old core's main graphics `Cp::run`). Dropping it ends it (also on a
/// panic), flushes the thread's numbers into its slot, and stops the timing.
pub struct Span {
    t0: u64,
    serial: bool,
}

fn begin(bucket: u8, serial: bool) -> Span {
    let fresh = ST.with(|s| {
        if s.slot.get() == 255 {
            let i = NEXT_SLOT.fetch_add(1, Ordering::Relaxed).min(31);
            s.slot.set(i as u8);
            s.rng.set(0x9E37_79B9u32 ^ ((i as u32 + 1).wrapping_mul(0x85EB_CA6B)) | 1);
        }
        !s.calibrated.get()
    });
    if fresh {
        calibrate();
    }
    ST.with(|s| {
        s.bucket.set(bucket);
        s.between_serial_packets.set(serial);
        s.first.set(true);
        s.in_span.set(true);
        s.pkts.set(0);
        s.nest.set(0);
        s.sampled.set(true);
        let t = tsc();
        s.last.set(t);
        Span { t0: t, serial }
    })
}

/// A `run_chunk` begins (bucket `B_REC` or `B_OLD_WK`); its first group is always timed.
pub fn chunk_begin(bucket: u8) -> Span {
    begin(bucket, false)
}

/// The old core's main graphics `Cp::run` begins.
pub fn serial_begin() -> Span {
    begin(B_OLD_CP, true)
}

impl Drop for Span {
    fn drop(&mut self) {
        ST.with(|s| {
            let timed = s.sampled.get();
            if timed && !self.serial {
                lap_in(s, C_LOOP as usize);
            }
            // A group left open (a stopped command, trailing packets) ends as an 'other group'.
            let open = s.pkts.get() != 0 || (1..NC).any(|c| s.cnt[c].get() != 0);
            if open {
                group_end(s);
            } else if timed {
                flush_acc(s);
            }
            if !self.serial {
                bump(s, K_RCT, tsc().saturating_sub(self.t0));
                bump(s, K_RCN, 1);
            }
            bump(s, K_COST, s.cost.get());
            bump(s, K_COSTN, 1);
            flush_slot(s);
            s.sampled.set(false);
            s.in_span.set(false);
            s.between_serial_packets.set(false);
            s.pkts.set(0);
            s.nest.set(0);
            for c in 0..NC {
                s.acc[c].set(0);
                s.cnt[c].set(0);
            }
        });
    }
}

/// The thread's sums and counts are added into its slot, then zeroed.
fn flush_slot(s: &St) {
    let cells = &SLOTS[s.slot.get().min(31) as usize].0[(s.bucket.get() as usize).min(2)];
    for c in 0..NC {
        let f = s.sum_f[c].replace(0);
        if f != 0 {
            cells[c].fetch_add(f as u64, Ordering::Relaxed);
        }
        let l = s.sum_l[c].replace(0);
        if l != 0 {
            cells[NC + c].fetch_add(l as u64, Ordering::Relaxed);
        }
    }
    for k in 0..NK {
        let v = s.n[k].replace(0);
        if v != 0 {
            cells[2 * NC + k].fetch_add(v, Ordering::Relaxed);
        }
    }
}

/// The bucket a `run_chunk` of this command processor counts in, or None: level 2 only, no span open on this
/// thread, and a recorder, or a graphics worker while `tune core2` is 0.
pub fn want(cp_core2_rec: bool, compute: bool) -> Option<u8> {
    if super::super::tune::core2_rcs() != 2 || in_span() {
        return None;
    }
    if cp_core2_rec {
        Some(B_REC)
    } else if !compute && super::super::tune::core2() == 0 {
        Some(B_OLD_WK)
    } else {
        None
    }
}

/// Whether the main graphics command processor's `Cp::run` is counted: level 2, `tune core2` 0.
pub fn want_serial(main_gfx: bool, compute: bool) -> bool {
    super::super::tune::core2_rcs() == 2 && main_gfx && !compute && super::super::tune::core2() == 0 && !in_span()
}

/// `profile reset`.
pub fn reset() {
    for s in SLOTS.iter() {
        for b in s.0.iter() {
            for x in b.iter() {
                x.store(0, Ordering::Relaxed);
            }
        }
    }
}

/// One bucket's numbers a flip.
struct Row {
    cls: [f64; NC],
    draws: f64,
    disp: f64,
    gf: f64,
    gl: f64,
    lt: f64,
    pk: f64,
    timed_groups: f64,
    rc_ms: f64,
    taken_ms: f64,
    cost_ns: f64,
}

fn row(c: &[u64; NCELL], flips: f64, hz: f64) -> Row {
    let k = |i: usize| c[2 * NC + i];
    let w = if k(K_LT) == 0 { 0.0 } else { k(K_GL) as f64 / k(K_LT) as f64 };
    let mut cls = [0.0; NC];
    for (i, x) in cls.iter_mut().enumerate() {
        let f = c[i] as i64 as f64;
        let l = c[NC + i] as i64 as f64;
        *x = ((f + w * l) * 1e3 / hz / flips).max(0.0);
    }
    Row {
        cls,
        draws: k(K_DRAW) as f64 / flips,
        disp: k(K_DISP) as f64 / flips,
        gf: k(K_GF) as f64 / flips,
        gl: k(K_GL) as f64 / flips,
        lt: k(K_LT) as f64 / flips,
        pk: k(K_PKT) as f64,
        timed_groups: (k(K_GF) + k(K_LT)) as f64,
        rc_ms: k(K_RCT) as f64 * 1e3 / hz / flips,
        taken_ms: (k(K_TKF) as f64 + w * k(K_TKL) as f64) * 1e3 / hz / flips,
        cost_ns: if k(K_COSTN) == 0 { 0.0 } else { k(K_COST) as f64 / k(K_COSTN) as f64 * 1e9 / hz },
    }
}

/// The fields of a line from rows: the sum of the rows (a core's buckets).
fn fields(rows: &[&Row], chunk_coverage: bool) -> String {
    let mut cls = [0.0; NC];
    let (mut draws, mut disp, mut gf, mut gl, mut lt, mut pk, mut tg, mut rc, mut tk) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut cost, mut nc) = (0.0, 0.0);
    for r in rows {
        for i in 0..NC {
            cls[i] += r.cls[i];
        }
        draws += r.draws;
        disp += r.disp;
        gf += r.gf;
        gl += r.gl;
        lt += r.lt;
        pk += r.pk;
        tg += r.timed_groups;
        rc += r.rc_ms;
        tk += r.taken_ms;
        if r.cost_ns != 0.0 {
            cost += r.cost_ns;
            nc += 1.0;
        }
    }
    let cmds = (draws + disp).max(1e-9);
    let draws_d = draws.max(1e-9);
    let sum: f64 = cls.iter().sum();
    let totals = if chunk_coverage {
        let pct = if rc == 0.0 { 0.0 } else { sum * 100.0 / rc };
        format!("run_chunk ms a flip {rc:.2}; classes sum {sum:.2} ms ({pct:.1}%)")
    } else {
        format!("classes sum {sum:.2} ms")
    };
    let list: Vec<String> = (0..NC).map(|i| format!("{} {:.2} / {:.3} / {:.3}", NAMES[i], cls[i], cls[i] * 1000.0 / cmds, cls[i] * 1000.0 / draws_d)).collect();
    format!(
        "commands a flip {:.0} (draws {:.0}, dispatches {:.0}; groups {:.0}, of them first {:.0}, later timed {:.0} of {:.0}), packets a timed group {:.1}; {totals}, read cost {:.1} ns, taken off {:.2} ms; by class ms a flip / us a command / us a draw: {}",
        draws + disp,
        draws,
        disp,
        gf + gl,
        gf,
        lt,
        gl,
        if tg == 0.0 { 0.0 } else { pk / tg },
        if nc == 0.0 { 0.0 } else { cost / nc },
        tk,
        list.join(", ")
    )
}

/// The report lines (one per core): at level 2, or while a cell of the core is not 0. Empty otherwise.
pub fn report(flips: f64) -> String {
    let lvl = super::super::tune::core2_rcs();
    if lvl != 2 && NEXT_SLOT.load(Ordering::Relaxed) == 0 {
        return String::new();
    }
    let mut t = [[0u64; NCELL]; 3];
    for s in SLOTS.iter() {
        for (b, cells) in s.0.iter().enumerate() {
            for (k, x) in cells.iter().enumerate() {
                t[b][k] = t[b][k].wrapping_add(x.load(Ordering::Relaxed));
            }
        }
    }
    let any = |b: usize| t[b].iter().any(|&x| x != 0);
    let core2_on = super::super::tune::core2() != 0;
    let want_rec = any(B_REC as usize) || (lvl == 2 && core2_on);
    let want_old = any(B_OLD_CP as usize) || any(B_OLD_WK as usize) || (lvl == 2 && !core2_on);
    let mut s = String::new();
    if !want_rec && !want_old {
        return s;
    }
    let hz = threadcpu::tsc_hz();
    if want_rec {
        let r = row(&t[B_REC as usize], flips, hz);
        s.push_str(&format!("    record classes (tune core2_rcs {lvl}), core2 recorders: {}\n", fields(&[&r], true)));
    }
    if want_old {
        let cp = row(&t[B_OLD_CP as usize], flips, hz);
        let wk = row(&t[B_OLD_WK as usize], flips, hz);
        let cp_m: f64 = cp.cls.iter().sum();
        let wk_m: f64 = wk.cls.iter().sum();
        let wk_pct = if wk.rc_ms == 0.0 { 0.0 } else { wk_m * 100.0 / wk.rc_ms };
        s.push_str(&format!(
            "    record classes (tune core2_rcs {lvl}), old core (gfx CP packets and its graphics workers): {}; (gfx CP: commands {:.0}, classes {:.2} ms; workers: commands {:.0}, run_chunk ms {:.2}, classes {:.2} ms ({:.1}%))\n",
            fields(&[&cp, &wk], false),
            cp.draws + cp.disp,
            cp_m,
            wk.draws + wk.disp,
            wk.rc_ms,
            wk_m,
            wk_pct
        ));
    }
    s
}
