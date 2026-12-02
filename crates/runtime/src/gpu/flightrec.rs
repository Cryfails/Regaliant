//! Slow-frame flight recorder (`DS_FLIGHTREC=1`): for every flip, the timeline of the whole
//! pipeline that produced it, a handful of timestamps per stage (never per command), in rings of
//! the last flips, batches and graphics command processor waits. At the end of a window
//! (control `flightrec dump`, or `profile report`) every flip is classed slow (its interval more
//! than 1.5 ms over the window's median) or normal, and its interval is walked back from the
//! moment it was shown along the chain it waited on: the flip ready (the batch holding it
//! completed), that batch on the GPU, the GPU busy with the batches before it on its queue (or
//! idle waiting for that batch's submission), the submission thread, then the command processor
//! that closed the batch (busy, or waiting: on its parallel workers, batch slots, reads, labels,
//! title submissions). Each piece of the interval goes to the stage that was on the critical
//! path then. The report has the mean per stage per class, the 20 slowest flips with their
//! chains, and the raw per-flip records as `flightrec-<flip>.csv` in the run directory.
//!
//! Clock: the performance counter (`timeline::now`); GPU timestamps are put on it with
//! calibrated timestamps (renewed every second). Cost while on: a few relaxed atomic stores per
//! batch and per command processor wait, ~40 per flip; no locks on the recording paths. Off:
//! one `OnceLock` read per hook.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

const R: Ordering = Ordering::Relaxed;

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("DS_FLIGHTREC").ok().as_deref() == Some("1");
        if on {
            crate::info!("flight recorder on (`DS_FLIGHTREC`): `flightrec dump` or `profile report` classifies the flips since the last dump");
        }
        on
    })
}

/// The recorder's clock (performance counter ticks).
pub fn now() -> u64 {
    super::timeline::now().max(0) as u64
}

fn freq() -> f64 {
    static F: OnceLock<f64> = OnceLock::new();
    *F.get_or_init(|| {
        let mut f = 0i64;
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut f) };
        f.max(1) as f64
    })
}

pub(super) fn frequency_hz() -> u64 {
    freq() as u64
}

/// Ticks of a duration.
pub fn ticks(d: std::time::Duration) -> u64 {
    (d.as_nanos() as f64 * freq() / 1e9) as u64
}

fn ms(t: u64) -> f64 {
    t as f64 * 1e3 / freq()
}

fn msi(t: i64) -> f64 {
    t as f64 * 1e3 / freq()
}

// ---- Thread roles -------------------------------------------------------------------------

/// The graphics queue's main command processor (gpu-gfx).
pub const ROLE_CP: u8 = 1;
/// The title's render thread (CRenderContext::SubmitAndFlip).
pub const ROLE_RENDER: u8 = 2;
/// The title's main thread (its frame step).
pub const ROLE_MAIN: u8 = 3;

thread_local! {
    static ROLE: Cell<u8> = const { Cell::new(0) };
}

pub fn set_role(r: u8) {
    ROLE.with(|c| c.set(r));
}

fn role() -> u8 {
    ROLE.with(|c| c.get())
}

// ---- Command processor waits --------------------------------------------------------------

pub const W_WORKERS: u8 = 0;
pub const W_SLOT: u8 = 1;
pub const W_OWN: u8 = 2;
pub const W_READ: u8 = 3;
pub const W_FOREIGN: u8 = 4;
pub const W_DEFERRED: u8 = 5;
pub const W_LABEL: u8 = 6;
pub const W_DISPLAY: u8 = 7;
pub const W_FLIPQ: u8 = 8;
pub const W_STARVED: u8 = 9;
/// Under core2: the committer waits for the planner (a submission not yet planned).
pub const W_C2PLAN: u8 = 10;
/// Under core2: the committer waits for a lock recorders or pushing threads hold (timed only when
/// `try_lock` fails).
pub const W_C2LOCK: u8 = 11;
const NW: usize = 12;
const W_NAMES: [&str; NW] = [
    "CP wait: parallel workers",
    "CP wait: batch slot (GPU behind)",
    "CP wait: own batches (CPU read)",
    "CP wait: read of own writes",
    "CP wait: another queue's batch",
    "CP wait: deferred CP writes",
    "CP wait: label",
    "CP wait: display buffer",
    "CP wait: flip queue full",
    "title late (CP starved)",
    "CP wait: core2 planner",
    "CP wait: core2 locks, other",
];
const W_SHORT: [&str; NW] = ["w_workers", "w_slot", "w_own", "w_read", "w_foreign", "w_deferred", "w_label", "w_display", "w_flipq", "w_starved", "w_c2plan", "w_c2lock"];

/// Cumulative wait ticks of the graphics command processor by kind.
static CPW: [AtomicU64; NW] = [const { AtomicU64::new(0) }; NW];

/// The start of a wait of the graphics command processor (0: not recorded).
#[inline]
pub fn begin() -> u64 {
    if on() && role() == ROLE_CP { now() } else { 0 }
}

/// The end of a wait begun with `begin`.
#[inline]
pub fn end(t0: u64, cat: u8) {
    if t0 != 0 {
        let t = now();
        span(cat, t0, t);
        if cat == W_LABEL {
            LAST_LABEL.store(t, R);
        }
    }
}

/// Locks a recorder or a pushing thread may hold, taken by the committer (core2): the lock at once
/// when it is free; when it is not, the wait is a `W_C2LOCK` span. With the flight recorder off, or
/// on another thread than the committer's, a plain `lock`.
#[inline]
pub fn lock_c2<T>(m: &parking_lot::Mutex<T>) -> parking_lot::MutexGuard<'_, T> {
    lock_c2_k(m, L_OTHER)
}

/// Slots of `lock_c2_k`: the planner's `SH`, the write history, the dated batches, cplan's destinations
/// and version write lists, any other.
pub const L_PLANNER: usize = 0;
pub const L_HIST: usize = 1;
pub const L_DATED: usize = 2;
pub const L_CPLAN: usize = 3;
pub const L_OTHER: usize = 4;
pub const NL: usize = 5;

/// The committer's wait ns and the number of waits, per lock slot (the committer's own counter: kept
/// with the flight recorder off too; the clock is read only when `try_lock` fails).
static C2LOCK_NS: [AtomicU64; NL] = [const { AtomicU64::new(0) }; NL];
static C2LOCK_N: [AtomicU64; NL] = [const { AtomicU64::new(0) }; NL];

/// `lock_c2` with the slot `k` (`L_*`) the wait is counted in. The committer is the thread with role
/// `ROLE_CP` (set whatever the flight recorder does); on any other thread a plain `lock`.
#[inline]
pub fn lock_c2_k<T>(m: &parking_lot::Mutex<T>, k: usize) -> parking_lot::MutexGuard<'_, T> {
    if role() != ROLE_CP {
        return m.lock();
    }
    if let Some(g) = m.try_lock() {
        return g;
    }
    let t0 = now();
    let g = m.lock();
    let t1 = now();
    let k = k.min(NL - 1);
    C2LOCK_NS[k].fetch_add((t1.saturating_sub(t0) as f64 * 1e9 / freq()) as u64, R);
    C2LOCK_N[k].fetch_add(1, R);
    if on() {
        end(t0, W_C2LOCK);
    }
    g
}

/// "committer lock waits ms a flip by lock: planner X.XX (n X.X), history ..." (`core2` line).
pub fn c2lock_report(flips: f64) -> String {
    let f = |k: usize| format!("{:.2} (n {:.1})", C2LOCK_NS[k].load(R) as f64 / 1e6 / flips, C2LOCK_N[k].load(R) as f64 / flips);
    format!(
        "committer lock waits ms a flip by lock: planner {}, history {}, dated {}, cplan {}, other {}",
        f(L_PLANNER),
        f(L_HIST),
        f(L_DATED),
        f(L_CPLAN),
        f(L_OTHER)
    )
}

/// `profile reset`.
pub fn c2lock_reset() {
    for x in C2LOCK_NS.iter().chain(C2LOCK_N.iter()) {
        x.store(0, R);
    }
}

/// A recorder's recording time: the start tick, 0 with the flight recorder off.
#[inline]
pub fn rec_start() -> u64 {
    if on() { now() } else { 0 }
}

/// A core2 recorder recorded a piece from `t0` (`rec_start`) to now: the "workers" recording total.
#[inline]
pub fn rec_done(t0: u64) {
    if t0 != 0 {
        WK_REC.fetch_add(now().saturating_sub(t0), R);
    }
}

/// The planner thread's time by what it was doing, from `t0` (`rec_start`) to now: busy, parked with
/// no submission, parked at the cap, halted or inactive (`PL_BUSY` ..).
#[inline]
pub fn planner_span(kind: usize, t0: u64) {
    if t0 != 0 {
        PL_T[kind.min(3)].fetch_add(now().saturating_sub(t0), R);
    }
}

pub const PL_WORK: usize = 0;
pub const PL_NOSUB: usize = 1;
pub const PL_CAP: usize = 2;
pub const PL_HALT: usize = 3;
static PL_T: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// When the graphics command processor's last label wait ended (`tune ingest`: data a run needed
/// may have been there only then).
static LAST_LABEL: AtomicU64 = AtomicU64::new(0);

fn span(cat: u8, t0: u64, t1: u64) {
    let c = (cat as usize).min(NW - 1);
    CPW[c].fetch_add(t1.saturating_sub(t0), R);
    CPW_ALL.fetch_add(t1.saturating_sub(t0), R);
    let r = rings();
    let i = SPAN_N.fetch_add(1, R);
    r.spans.at(i, 0).store(t0, R);
    r.spans.at(i, 1).store(t1, R);
    r.spans.at(i, 2).store(c as u64, R);
    r.spans.at(i, 3).store(i + 1, Ordering::Release);
}

static SPAN_N: AtomicU64 = AtomicU64::new(0);
/// All of `CPW` (`phase`: a phase's busy time is its time less the waits within it).
static CPW_ALL: AtomicU64 = AtomicU64::new(0);

// ---- Graphics command processor phases (`tune cp_phases`) ---------------------------------

/// Outside its command buffers: taking title submissions, between them (its waits apart, as
/// every phase's).
pub const PH_OUT: u8 = 0;
/// Serial packets (outside parallel runs, not past one or a label wait): state, NOPs, indirect
/// buffer calls (with `cp_phases` 1 every serial packet).
pub const PH_SERIAL: u8 = 1;
/// Serial draws and dispatches (`cp_phases` 2, as the classes below).
pub const PH_CMD: u8 = 2;
/// Serial EVENT_WRITE and ACQUIRE_MEM.
pub const PH_SYNC: u8 = 3;
/// Serial CP writes and other effects (WRITE_DATA, RELEASE_MEM, COPY_DATA, DMA_DATA, others).
pub const PH_CPW: u8 = 4;
/// Serial label waits (WAIT_REG_MEM; their busy part).
pub const PH_LABEL: u8 = 5;
/// Serial private packets (flips, context state, branches, LOD statistics...).
pub const PH_PRIV: u8 = 6;
/// Its own chunk of a parallel run.
pub const PH_OWN: u8 = 7;
/// Planning runs (`Cp::par_plan`, `Cp::plan_ahead`), split or left serial.
pub const PH_PLAN: u8 = 8;
/// Collecting chunks and settling stretches past runs or label waits.
pub const PH_COLLECT: u8 = 9;
/// Recording past a parallel run (while its chunks record).
pub const PH_PAST: u8 = 10;
/// Recording past a label wait.
pub const PH_PASTWAIT: u8 = 11;
/// Submissions at command buffer ends and for labels (`Cp::submit_gpu`).
pub const PH_SUBMIT: u8 = 12;
const NPH: usize = 13;
const PH_NAMES: [&str; NPH] = [
    "outside its command buffers",
    "serial: state, NOPs, buffer calls (1: all serial)",
    "serial: draws and dispatches",
    "serial: events and acquires",
    "serial: CP writes and other effects",
    "serial: label waits (busy part)",
    "serial: private packets (flips, context state)",
    "own chunks of parallel runs",
    "planning runs",
    "collecting chunks, settling stretches",
    "recording past runs",
    "recording past label waits",
    "buffer-end and label submissions",
];
const PH_SHORT: [&str; NPH] = ["out", "serial", "cmd", "sync", "cpw", "label", "priv", "own", "plan", "collect", "past", "pastwait", "submit"];

/// Counts of the phases (`count`): commands recorded serially, in its own chunks, past runs,
/// past label waits; runs split, runs left serial; then its serial commands by why
/// (`SER_WHY_NAMES`).
pub const C_SERIAL: usize = 0;
pub const C_OWN: usize = 1;
pub const C_PAST: usize = 2;
pub const C_PASTWAIT: usize = 3;
pub const C_SPLIT: usize = 4;
pub const C_LEFT: usize = 5;
pub const C_WHY: usize = 6;
pub const SER_WHYS: usize = 10;
const NPC_COUNTS: usize = C_WHY + SER_WHYS;
const C_NAMES: [&str; C_WHY] = ["serial", "own", "past", "pastwait", "runs_split", "runs_serial"];
const SER_WHY_NAMES: [&str; SER_WHYS] = [
    "no plan (small fetched or live buffers, held, predicated)",
    "short run ended by a CS partial flush",
    "short run ended by another GPU-only event",
    "short run ended by another event",
    "short run ended by a label wait",
    "short run ended by a CP write or other packet",
    "short run ended by a context state push/pop",
    "short run ended by another private packet",
    "short run ended by its buffer end or a limit",
    "run of 32 or more commands under par_min",
];
const SER_WHY_SHORT: [&str; SER_WHYS] = ["s_noplan", "s_csflush", "s_gpuevent", "s_event", "s_label", "s_cpw", "s_ctxstate", "s_private", "s_end", "s_long"];

/// Busy ticks by phase (its waits apart), and the counts.
static PH_TICKS: [AtomicU64; NPH] = [const { AtomicU64::new(0) }; NPH];
static PH_COUNT: [AtomicU64; NPC_COUNTS] = [const { AtomicU64::new(0) }; NPC_COUNTS];

thread_local! {
    /// The graphics command processor's phase, since when, and `CPW_ALL` then.
    static PH_AT: Cell<(u8, u64, u64)> = const { Cell::new((PH_OUT, 0, 0)) };
}

/// `tune cp_phases` while the recorder is on (0 otherwise).
#[inline]
pub fn phases() -> u64 {
    if on() { super::tune::cp_phases() } else { 0 }
}

/// The graphics command processor enters phase `p`: its time since the last change, less the
/// waits recorded meanwhile, goes to the phase it leaves. (Other threads: nothing.)
#[inline]
pub fn phase(p: u8) {
    if role() != ROLE_CP {
        return;
    }
    PH_AT.with(|c| {
        let (cur, t0, w0) = c.get();
        if cur == p && t0 != 0 {
            return;
        }
        let (t, w) = (now(), CPW_ALL.load(R));
        if t0 != 0 {
            PH_TICKS[(cur as usize).min(NPH - 1)].fetch_add(t.saturating_sub(t0).saturating_sub(w.saturating_sub(w0)), R);
        }
        c.set((p, t, w));
    });
}

/// The current phase's time so far added (at a flip packet), the phase kept.
fn phase_flush() {
    PH_AT.with(|c| {
        let (cur, t0, w0) = c.get();
        if t0 == 0 {
            return;
        }
        let (t, w) = (now(), CPW_ALL.load(R));
        PH_TICKS[(cur as usize).min(NPH - 1)].fetch_add(t.saturating_sub(t0).saturating_sub(w.saturating_sub(w0)), R);
        c.set((cur, t, w));
    });
}

/// One more of count `k` (the graphics command processor's thread only).
#[inline]
pub fn count(k: usize) {
    if role() == ROLE_CP {
        PH_COUNT[k.min(NPC_COUNTS - 1)].fetch_add(1, R);
    }
}

// ---- Title (guest) side -------------------------------------------------------------------

pub const GK_FLIP: u8 = 0;
pub const GK_EQUEUE: u8 = 1;
pub const GK_SLEEP: u8 = 2;
pub const GK_SYNC: u8 = 3;
/// 0: submission throttle; then render thread [flip/vblank, equeue, sleep, sync], main thread
/// the same; then the GPU readback waits of any title thread (cullread.rs).
const NG: usize = 10;
const G_NAMES: [&str; NG] = ["submit throttle", "render: flip/vblank", "render: equeue", "render: sleep", "render: sync", "main: flip/vblank", "main: equeue", "main: sleep", "main: sync", "gpu read"];
const G_SHORT: [&str; NG] = ["g_throttle", "g_r_flip", "g_r_equeue", "g_r_sleep", "g_r_sync", "g_m_flip", "g_m_equeue", "g_m_sleep", "g_m_sync", "g_gpu_read"];
static GW: [AtomicU64; NG] = [const { AtomicU64::new(0) }; NG];
static LAST_SAF: AtomicU64 = AtomicU64::new(0);
static LAST_STEP: AtomicU64 = AtomicU64::new(0);
static STEP_DT: AtomicU64 = AtomicU64::new(0);
/// The latest title submission's index, and the longest GPU readback wait since the last flip
/// packet (ticks, and how many submissions after the flip's one it ended).
static LAST_SUB: AtomicU64 = AtomicU64::new(0);
static RB_LEN: AtomicU64 = AtomicU64::new(0);
static RB_IDX: AtomicU64 = AtomicU64::new(0);

/// The start of a title thread's wait (0: not recorded: off, or not its render or main thread).
#[inline]
pub fn guest_begin() -> u64 {
    if on() && matches!(role(), ROLE_RENDER | ROLE_MAIN) { now() } else { 0 }
}

pub fn guest_end(t0: u64, kind: u8) {
    if t0 == 0 {
        return;
    }
    let base = if role() == ROLE_MAIN { 5 } else { 1 };
    GW[base + (kind as usize).min(3)].fetch_add(now().saturating_sub(t0), R);
}

/// A title submission waited `d` for the queue's earlier ones (`throttle`).
pub fn guest_throttle(d: std::time::Duration) {
    if on() {
        GW[0].fetch_add(ticks(d), R);
    }
}

/// The start of a title thread's GPU readback wait (0: census off).
#[inline]
pub fn gpu_read_begin() -> u64 {
    if on() { now() } else { 0 }
}

/// A title thread's GPU readback wait (cullread.rs) begun at `t0` ended: counted in the "gpu
/// read" slot; the longest since the last flip packet is kept with its submission index.
pub fn guest_gpu_read(t0: u64) {
    if t0 == 0 {
        return;
    }
    let len = now().saturating_sub(t0);
    GW[9].fetch_add(len, R);
    if len > RB_LEN.load(R) {
        let f = &rings().flips;
        let n = CUR_FLIP.load(R);
        RB_LEN.store(len, R);
        RB_IDX.store(LAST_SUB.load(R).saturating_sub(f.at(n, F_CP_SUB).load(R)), R);
    }
}

/// The render thread entered CRenderContext::SubmitAndFlip.
pub fn guest_saf() {
    if on() {
        set_role(ROLE_RENDER);
        LAST_SAF.store(now(), R);
    }
}

/// The main thread's frame step returned.
pub fn guest_step() {
    if on() {
        set_role(ROLE_MAIN);
        let t = now();
        let was = LAST_STEP.swap(t, R);
        if was != 0 {
            STEP_DT.store(t.saturating_sub(was), R);
        }
    }
}

// Submission ring (graphics queue's title submissions by index).
const S_IDX: usize = 0;
const S_T: usize = 1;
const S_TAKEN: usize = 2;
const S_SAF: usize = 3;
const S_STEP: usize = 4;
const S_STEP_DT: usize = 5;
const S_GW: usize = 6;
/// Its size in dwords, the submissions queued ahead of it, and the workers' recording total
/// (`WK_REC`) when it was queued (`tune ingest`).
const S_DW: usize = S_GW + NG;
const S_BEHIND: usize = S_DW + 1;
const S_WK: usize = S_DW + 2;
const S_W: usize = S_DW + 3;

/// Graphics title submission `index` of `dwords` dwords was queued (the title's thread, after a
/// throttle wait), `behind` submissions waiting before it.
pub fn guest_submit(index: u64, dwords: u64, behind: u64) {
    let r = rings();
    let s = &r.subs;
    s.at(index, S_T).store(now(), R);
    s.at(index, S_TAKEN).store(0, R);
    s.at(index, S_SAF).store(LAST_SAF.load(R), R);
    s.at(index, S_STEP).store(LAST_STEP.load(R), R);
    s.at(index, S_STEP_DT).store(STEP_DT.load(R), R);
    for k in 0..NG {
        s.at(index, S_GW + k).store(GW[k].load(R), R);
    }
    s.at(index, S_DW).store(dwords, R);
    s.at(index, S_BEHIND).store(behind, R);
    s.at(index, S_WK).store(WK_REC.load(R), R);
    LAST_SUB.store(index, R);
    s.at(index, S_IDX).store(index, Ordering::Release);
}

/// The graphics command processor took title submission `index`.
pub fn sub_taken(index: u64) {
    let s = &rings().subs;
    if s.at(index, S_IDX).load(Ordering::Acquire) == index {
        s.at(index, S_TAKEN).store(now(), R);
    }
}

// ---- Census of runs and serial stretches (`tune ingest`) -----------------------------------

// Runs ring: one row per split run (kind 0 unheld, 2 held: inside a stretch past a label wait, 3 gated:
// `tune pipe_runs`) or serial stretch (kind 1) of the graphics command
// processor. Flip `R_FLIP` is the last flip packet it had reached when the row was made: the row
// belongs to the interval of flip `R_FLIP + 1`.
const R_SEQ: usize = 0;
const R_KIND: usize = 1;
const R_FLIP: usize = 2;
const R_SUB: usize = 3;
/// When the run's title submission was queued, when its data was there (that or the last label
/// wait's end, the later), when the run was planned (a stretch: began), when it ended.
const R_TQ: usize = 4;
const R_TREADY: usize = 5;
const R_TPLAN: usize = 6;
const R_TEND: usize = 7;
/// The workers' recording total (`WK_REC`) when the submission was queued, at the plan, at the end.
const R_WK_Q: usize = 8;
const R_WK_PLAN: usize = 9;
const R_WK_END: usize = 10;
const R_CMDS: usize = 11;
const R_CHUNKS: usize = 12;
/// The run's own helper recording (`par::Run::cen_wk`, ticks; kinds 0, 2, 3).
const R_WK_RUN: usize = 13;
const R_W: usize = 14;
const RUNS: usize = 1 << 16;
static RUN_SEQ: AtomicU64 = AtomicU64::new(0);
/// The longest wait for a title submission since the last flip packet: its ticks, how many
/// submissions after the flip's one it began, and when after the last flip packet.
static TW_LEN: AtomicU64 = AtomicU64::new(0);
static TW_IDX: AtomicU64 = AtomicU64::new(0);
static TW_AT: AtomicU64 = AtomicU64::new(0);
/// The most batches one submission to Vulkan held since the last flip packet.
static SUB_GRP: AtomicU64 = AtomicU64::new(0);

/// A field of graphics title submission `sub`'s record (0: gone from the ring).
fn sub_field(sub: u64, f: usize) -> u64 {
    let s = &rings().subs;
    if s.at(sub, S_IDX).load(Ordering::Acquire) == sub { s.at(sub, f).load(R) } else { 0 }
}

fn run_row(seq: u64, kind: u64, sub: u64, cmds: u32, chunks: u32, t_plan: u64, t_end: u64) {
    let q = runs_ring();
    let tq = sub_field(sub, S_T);
    let wk = WK_REC.load(R);
    q.at(seq, R_KIND).store(kind, R);
    q.at(seq, R_FLIP).store(CUR_FLIP.load(R), R);
    q.at(seq, R_SUB).store(sub, R);
    q.at(seq, R_TQ).store(tq, R);
    q.at(seq, R_TREADY).store(tq.max(LAST_LABEL.load(R)), R);
    q.at(seq, R_TPLAN).store(t_plan, R);
    q.at(seq, R_TEND).store(t_end, R);
    q.at(seq, R_WK_Q).store(sub_field(sub, S_WK), R);
    q.at(seq, R_WK_PLAN).store(wk, R);
    q.at(seq, R_WK_END).store(wk, R);
    q.at(seq, R_CMDS).store(cmds as u64, R);
    q.at(seq, R_CHUNKS).store(chunks as u64, R);
    q.at(seq, R_WK_RUN).store(0, R);
    q.at(seq, R_SEQ).store(seq, Ordering::Release);
}

/// The graphics command processor planned a split run (`kind` 0, 2 or 3) of `cmds` commands in
/// `chunks` chunks in title submission `sub`. Returns its number for `run_done`.
pub fn run_planned(kind: u64, sub: u64, cmds: u32, chunks: u32) -> u64 {
    let seq = RUN_SEQ.fetch_add(1, R) + 1;
    run_row(seq, kind, sub, cmds, chunks, now(), 0);
    seq
}

/// Run `seq`'s `ParRun` went (collected, cancelled, held collect, or its past stretch settled);
/// `wk` its helpers' recording.
pub fn run_done(seq: u64, wk: u64) {
    let q = runs_ring();
    if q.at(seq, R_SEQ).load(Ordering::Acquire) == seq {
        q.at(seq, R_WK_RUN).store(wk, R);
        q.at(seq, R_WK_END).store(WK_REC.load(R), R);
        q.at(seq, R_TEND).store(now(), R);
    }
}

/// A stretch of `cmds` serial commands of title submission `sub`, begun at `t0`, ended.
pub fn serial_done(sub: u64, cmds: u32, t0: u64) {
    let seq = RUN_SEQ.fetch_add(1, R) + 1;
    run_row(seq, 1, sub, cmds, 0, t0, now());
}

/// The graphics command processor waited from `t0` until now (before title submission `index`)
/// with no title submission to take: the longest of these since the last flip packet is kept.
pub fn starved_for(t0: u64, index: u64) {
    let len = now().saturating_sub(t0);
    if len > TW_LEN.load(R) {
        let f = &rings().flips;
        let n = CUR_FLIP.load(R);
        TW_LEN.store(len, R);
        TW_IDX.store(index.saturating_sub(f.at(n, F_CP_SUB).load(R)), R);
        TW_AT.store(t0.saturating_sub(f.at(n, F_CP_T).load(R)), R);
    }
}

// ---- Parallel workers and the submission thread -------------------------------------------

static WK_REC: AtomicU64 = AtomicU64::new(0);
static WK_TURN: AtomicU64 = AtomicU64::new(0);
static WK_CHUNKS: AtomicU64 = AtomicU64::new(0);
static WK_MAX: AtomicU64 = AtomicU64::new(0);
static SUB_BUSY: AtomicU64 = AtomicU64::new(0);

/// What the flight recorder keeps of a flip's longest graphics chunk (`chunk_detail`): its
/// commands, first packet, slowest command (opcode; TSC cycles with the state packets before
/// it), its planned recording cost (TSC cycles; 0: its run not split at measured costs) and its
/// kind (0 a chunk, 1 a chunk that split, `tune chunk_steal`: its own share, 2 a share an idle
/// recorder took).
#[derive(Clone, Copy, Default)]
pub struct ChunkDetail {
    pub cmds: u32,
    pub first: u64,
    pub slow_op: u32,
    pub slow_cyc: u64,
    pub expect_cyc: u64,
    pub kind: u8,
}

/// The longest chunk since the last flip packet and its detail (taken only by a chunk longer than
/// the longest so far: a few a flip).
static LONG: parking_lot::Mutex<Option<(u64, ChunkDetail)>> = parking_lot::Mutex::new(None);
static WK_STEALS: AtomicU64 = AtomicU64::new(0);
static WK_MOVED: AtomicU64 = AtomicU64::new(0);

/// A graphics worker recorded a chunk from `t0` to now (0: not recorded), `d` its detail.
pub fn chunk_detail(t0: u64, d: ChunkDetail) -> u64 {
    if t0 == 0 {
        return 0;
    }
    let dt = now().saturating_sub(t0);
    WK_REC.fetch_add(dt, R);
    WK_CHUNKS.fetch_add(1, R);
    if WK_MAX.fetch_max(dt, R) < dt {
        let mut g = LONG.lock();
        if g.is_none_or(|x| dt >= x.0) {
            *g = Some((dt, d));
        }
    }
    dt
}

/// A split chunk was posted (`tune chunk_steal`): `moved` TSC cycles of it were recorded by idle
/// recorders.
pub fn stolen(moved: u64) {
    if on() {
        WK_STEALS.fetch_add(1, R);
        WK_MOVED.fetch_add(moved, R);
    }
}

/// A graphics worker waited for its chunk's turn from `t0` to now.
pub fn turn_wait(t0: u64) {
    if t0 != 0 {
        WK_TURN.fetch_add(now().saturating_sub(t0), R);
    }
}

// ---- Batches ------------------------------------------------------------------------------

const B_SEQ: usize = 0;
/// Kind (0 graphics main, 1 graphics worker, 2 other) | on the compute family queue << 8 |
/// the graphics CP's flip << 16.
const B_KIND: usize = 1;
const B_CLOSE: usize = 2;
const B_SUB: usize = 3;
const B_GBEG: usize = 4;
const B_GEND: usize = 5;
const B_W: usize = 6;
static MAX_SEQ: AtomicU64 = AtomicU64::new(0);
/// The last flip the graphics command processor reached.
static CUR_FLIP: AtomicU64 = AtomicU64::new(0);

/// Batch `seq` of the queue `name` was closed and queued for submission.
pub fn batch_closed(seq: u64, name: &str, on_c: bool) {
    let b = &rings().batches;
    let kind: u64 = if name == "gpu-gfx" {
        0
    } else if name.starts_with("gpu-gfx") {
        1
    } else {
        2
    };
    b.at(seq, B_KIND).store(kind | (on_c as u64) << 8 | CUR_FLIP.load(R) << 16, R);
    b.at(seq, B_CLOSE).store(now(), R);
    for f in [B_SUB, B_GBEG, B_GEND] {
        b.at(seq, f).store(0, R);
    }
    b.at(seq, B_SEQ).store(seq, Ordering::Release);
    MAX_SEQ.fetch_max(seq, R);
}

fn batch_set(seq: u64, f: usize, v: u64) {
    let b = &rings().batches;
    if b.at(seq, B_SEQ).load(Ordering::Acquire) == seq {
        b.at(seq, f).store(v, R);
    }
}

/// Batches were submitted to Vulkan (the submission thread busy since `t0`; 0: inline).
pub fn submitted(seqs: &[u64], t0: u64) {
    let t = now();
    if t0 != 0 {
        SUB_BUSY.fetch_add(t.saturating_sub(t0), R);
    }
    for &s in seqs {
        batch_set(s, B_SUB, t);
    }
    if super::tune::ingest() != 0 {
        SUB_GRP.fetch_max(seqs.len() as u64, R);
    }
}

/// GPU clock against the recorder's: (GPU ticks, counter, ns per tick, counter at calibration).
static CAL: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static CAL_BUSY: AtomicBool = AtomicBool::new(false);

/// Batch `seq` ran on the GPU between timestamps `start` and `end`.
pub fn gpu_batch(seq: u64, start: u64, end: u64) {
    if end <= start {
        return;
    }
    let t = now();
    let at = CAL[3].load(R);
    if (at == 0 || t.saturating_sub(at) as f64 > freq()) && !CAL_BUSY.swap(true, Ordering::Acquire) {
        if let Some((g, q)) = super::vk::try_ctx().and_then(|c| c.calibrate()) {
            let p = super::vk::ctx().limits.timestamp_period as f64;
            CAL[0].store(g, R);
            CAL[1].store(q.max(0) as u64, R);
            CAL[2].store(p.to_bits(), R);
            CAL[3].store(t, R);
        }
        CAL_BUSY.store(false, Ordering::Release);
    }
    if CAL[3].load(R) == 0 {
        return;
    }
    let (g0, q0, p) = (CAL[0].load(R), CAL[1].load(R) as i64, f64::from_bits(CAL[2].load(R)));
    let conv = |x: u64| (q0 + (x.wrapping_sub(g0) as i64 as f64 * p * freq() / 1e9) as i64).max(1) as u64;
    batch_set(seq, B_GBEG, conv(start));
    batch_set(seq, B_GEND, conv(end));
    if crate::jobidle::classify() {
        crate::jobidle::seq_stamp_at(seq, crate::jobidle::SQ_GPU_BEG, ticks_to_us(conv(start)));
        crate::jobidle::seq_stamp_at(seq, crate::jobidle::SQ_GPU_END, ticks_to_us(conv(end)));
    }
}

/// A recorder tick as `process_time_us`, from a pair of both clocks taken
/// once (0 before the first call has one).
fn ticks_to_us(t: u64) -> u64 {
    static PAIR: OnceLock<(u64, u64)> = OnceLock::new();
    let (t0, us0) = *PAIR.get_or_init(|| (now(), crate::hle::kernel::time::process_time_us()));
    let d = (t as i64 - t0 as i64) as f64 * 1e6 / freq();
    ((us0 as i64 + d as i64).max(1)) as u64
}

// ---- Flips --------------------------------------------------------------------------------

const F_CP_NUM: usize = 0;
const F_CP_T: usize = 1;
const F_CP_SUB: usize = 2;
const F_CP_CYC: usize = 3;
const F_SUB_BUSY: usize = 4;
const F_WK_REC: usize = 5;
const F_WK_TURN: usize = 6;
const F_WK_CHUNKS: usize = 7;
const F_WK_MAX: usize = 8;
const F_G_T: usize = 9;
const F_G_TAKEN: usize = 10;
const F_G_SAF: usize = 11;
const F_G_STEP: usize = 12;
const F_G_STEP_DT: usize = 13;
const F_Q_NUM: usize = 14;
const F_Q_T: usize = 15;
const F_R_T: usize = 16;
const F_R_SEQ: usize = 17;
const F_P_NUM: usize = 18;
const F_P_T: usize = 19;
const F_P_DONE: usize = 20;
const F_CPW: usize = 21;
const F_GW: usize = F_CPW + NW;
/// The flip's longest chunk (`ChunkDetail`): commands, first packet, slowest command's opcode |
/// kind << 32, its cycles, the planned cycles; then the chunk steals so far and the cycles moved.
const F_L: usize = F_GW + NG;
const F_STEALS: usize = F_L + 5;
const F_MOVED: usize = F_L + 6;
/// The graphics command processor's phases so far (`tune cp_phases`): busy ticks, then counts.
const F_PH: usize = F_L + 7;
const F_PC: usize = F_PH + NPH;
/// The longest wait for a title submission since the last flip packet (`starved_for`: ticks,
/// submissions after the flip's, ticks after the flip packet), and the most batches of one
/// submission to Vulkan, then the queue time of the frame's first title submission (the one after
/// the previous flip's; 0: not known) (`tune ingest`).
const F_CEN: usize = F_PC + NPC_COUNTS;
/// The planner thread's busy, parked-without-submission, parked-at-the-cap and halted ticks so far.
const F_PL: usize = F_CEN + 8;
const F_W: usize = F_PL + 4;
static LAST_P: AtomicU64 = AtomicU64::new(0);
/// The window's first flip (`reset`, each dump).
static WIN_FROM: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AcceptedFlip {
    pub(crate) sequence: u64,
    pub(crate) submission: u64,
    pub(crate) receipt: crate::hle::libs::videoout::FlipReceipt,
    pub(crate) tick: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PresentedFlip {
    pub(crate) ordinal: u64,
    pub(crate) generation: u64,
    pub(crate) tick: u64,
    pub(crate) shown: u64,
}

// Zero is an uncommitted/reused slot. The release fence before the payload
// pairs with a reader's acquire fence if it sees any field from a reuse.
pub(super) struct MeasurementSlot<const N: usize> {
    sequence: AtomicU64,
    fields: [AtomicU64; N],
}

impl<const N: usize> MeasurementSlot<N> {
    pub(super) fn new() -> Self {
        Self { sequence: AtomicU64::new(0), fields: std::array::from_fn(|_| AtomicU64::new(0)) }
    }

    pub(super) fn write(&self, sequence: u64, fields: [u64; N]) {
        self.sequence.store(0, R);
        std::sync::atomic::fence(Ordering::Release);
        for (cell, value) in self.fields.iter().zip(fields) {
            cell.store(value, R);
        }
        self.sequence.store(sequence, Ordering::Release);
    }

    pub(super) fn read(&self, expected: u64) -> Option<[u64; N]> {
        if expected == 0 || self.sequence.load(Ordering::Acquire) != expected {
            return None;
        }
        let fields = std::array::from_fn(|i| self.fields[i].load(R));
        std::sync::atomic::fence(Ordering::Acquire);
        (self.sequence.load(R) == expected).then_some(fields)
    }
}

pub(super) const MEASUREMENT_BYTES: usize =
    FLIPS * (std::mem::size_of::<MeasurementSlot<5>>() + std::mem::size_of::<MeasurementSlot<3>>());

struct Measurement {
    accepted: Box<[MeasurementSlot<5>]>,
    presented: Box<[MeasurementSlot<3>]>,
    // Even values are completed acceptances. Odd spans the next boundary timestamp.
    acceptance_clock: AtomicU64,
    reset_after: AtomicU64,
    reset_tick: AtomicU64,
}

static MEASUREMENT: OnceLock<Measurement> = OnceLock::new();
static MEASUREMENT_OWNERS: AtomicU8 = AtomicU8::new(0);

#[derive(Clone, Copy)]
pub(crate) enum MeasurementOwner {
    Observe = 1,
    NativePass = 2,
}

pub(crate) fn measurement_enable(owner: MeasurementOwner, enabled: bool) {
    if enabled {
        MEASUREMENT.get_or_init(|| Measurement {
            accepted: (0..FLIPS).map(|_| MeasurementSlot::new()).collect(),
            presented: (0..FLIPS).map(|_| MeasurementSlot::new()).collect(),
            acceptance_clock: AtomicU64::new(0),
            reset_after: AtomicU64::new(0),
            reset_tick: AtomicU64::new(0),
        });
        MEASUREMENT_OWNERS.fetch_or(owner as u8, Ordering::AcqRel);
    } else {
        MEASUREMENT_OWNERS.fetch_and(!(owner as u8), Ordering::AcqRel);
    }
}

pub(crate) fn measurement_owned_by(owner: MeasurementOwner) -> bool {
    MEASUREMENT_OWNERS.load(Ordering::Acquire) & owner as u8 != 0
}

#[inline]
pub(crate) fn measurement_on() -> bool {
    MEASUREMENT_OWNERS.load(Ordering::Acquire) != 0
}

#[inline]
pub(crate) fn accepted_sequence() -> u64 {
    MEASUREMENT.get().map_or(0, |m| m.acceptance_clock.load(Ordering::Acquire) / 2)
}

pub(crate) fn accepted(sequence: u64) -> Option<AcceptedFlip> {
    use crate::hle::libs::videoout::FlipReceipt;
    let m = MEASUREMENT.get()?;
    let [submission, ticket, display_ordinal, generation, tick] =
        m.accepted[sequence as usize % FLIPS].read(sequence)?;
    Some(AcceptedFlip {
        sequence, submission, receipt: FlipReceipt {
            display_ordinal, generation, ticket: (ticket != 0).then_some(ticket),
        }, tick,
    })
}

pub(crate) fn presentation(ordinal: u64) -> Option<PresentedFlip> {
    let m = MEASUREMENT.get()?;
    let slot = &m.presented[ordinal as usize % FLIPS];
    let tick = slot.sequence.load(Ordering::Acquire);
    let [recorded, generation, shown] = slot.read(tick)?;
    (recorded == ordinal).then_some(PresentedFlip { ordinal, generation, tick, shown })
}

pub(crate) fn measurement_origin() -> Option<(u64, u64)> {
    if !measurement_on() {
        return None;
    }
    let m = MEASUREMENT.get()?;
    let tick = m.reset_tick.load(R);
    (tick != 0).then(|| (m.reset_after.load(R), tick))
}

/// Called by the owning graphics CP only, after VideoOut accepted the packet.
pub(crate) fn cp_accepted(submission: u64, receipt: crate::hle::libs::videoout::FlipReceipt) -> AcceptedFlip {
    use super::native_pass::cost::{Group, TickPair};
    let cost = TickPair::start(Group::FlipAccept);
    let m = MEASUREMENT.get().unwrap();
    let clock = m.acceptance_clock.load(R);
    m.acceptance_clock.store(clock + 1, Ordering::SeqCst);
    let tick = now();
    let sequence = clock / 2 + 1;
    m.accepted[sequence as usize % FLIPS].write(sequence, [
        submission, receipt.ticket.unwrap_or(0), receipt.display_ordinal, receipt.generation, tick,
    ]);
    drop(cost);
    if measurement_owned_by(MeasurementOwner::NativePass) {
        super::native_pass::report::capture_cut(sequence);
    }
    m.acceptance_clock.store(clock + 2, Ordering::SeqCst);
    if on() {
        cp_flip_at(receipt.display_ordinal, submission, Some(tick));
    }
    AcceptedFlip { sequence, submission, receipt, tick }
}

/// The graphics command processor reached flip `n`'s packet in title submission `sub`.
pub fn cp_flip(n: u64, sub: u64) {
    cp_flip_at(n, sub, None);
}

fn cp_flip_at(n: u64, sub: u64, measurement_tick: Option<u64>) {
    let r = rings();
    let f = &r.flips;
    if measurement_tick.is_some() {
        f.at(n, F_CP_NUM).store(0, R);
        std::sync::atomic::fence(Ordering::Release);
    }
    f.at(n, F_CP_T).store(measurement_tick.unwrap_or_else(now), R);
    f.at(n, F_CP_SUB).store(sub, R);
    f.at(n, F_CP_CYC).store(if role() == ROLE_CP { super::threadcpu::own_cycles() } else { 0 }, R);
    f.at(n, F_SUB_BUSY).store(SUB_BUSY.load(R), R);
    f.at(n, F_WK_REC).store(WK_REC.load(R), R);
    f.at(n, F_WK_TURN).store(WK_TURN.load(R), R);
    f.at(n, F_WK_CHUNKS).store(WK_CHUNKS.load(R), R);
    f.at(n, F_WK_MAX).store(WK_MAX.swap(0, R), R);
    let l = LONG.lock().take().map_or_else(ChunkDetail::default, |x| x.1);
    f.at(n, F_L).store(l.cmds as u64, R);
    f.at(n, F_L + 1).store(l.first, R);
    f.at(n, F_L + 2).store(l.slow_op as u64 | (l.kind as u64) << 32, R);
    f.at(n, F_L + 3).store(l.slow_cyc, R);
    f.at(n, F_L + 4).store(l.expect_cyc, R);
    f.at(n, F_STEALS).store(WK_STEALS.load(R), R);
    f.at(n, F_MOVED).store(WK_MOVED.load(R), R);
    for k in 0..NW {
        f.at(n, F_CPW + k).store(CPW[k].load(R), R);
    }
    if role() == ROLE_CP && super::tune::cp_phases() != 0 {
        phase_flush();
    }
    for k in 0..NPH {
        f.at(n, F_PH + k).store(PH_TICKS[k].load(R), R);
    }
    for k in 0..NPC_COUNTS {
        f.at(n, F_PC + k).store(PH_COUNT[k].load(R), R);
    }
    f.at(n, F_CEN).store(TW_LEN.swap(0, R), R);
    f.at(n, F_CEN + 1).store(TW_IDX.swap(0, R), R);
    f.at(n, F_CEN + 2).store(TW_AT.swap(0, R), R);
    f.at(n, F_CEN + 3).store(SUB_GRP.swap(0, R), R);
    let s = &r.subs;
    let have = s.at(sub, S_IDX).load(Ordering::Acquire) == sub;
    let g = |i: usize| if have { s.at(sub, i).load(R) } else { 0 };
    f.at(n, F_G_T).store(g(S_T), R);
    f.at(n, F_G_TAKEN).store(g(S_TAKEN), R);
    f.at(n, F_G_SAF).store(g(S_SAF), R);
    f.at(n, F_G_STEP).store(g(S_STEP), R);
    f.at(n, F_G_STEP_DT).store(g(S_STEP_DT), R);
    for k in 0..NG {
        f.at(n, F_GW + k).store(g(S_GW + k), R);
    }
    let first_q = if super::tune::ingest() != 0 && n > 1 && f.at(n - 1, F_CP_NUM).load(Ordering::Acquire) == n - 1 {
        let prev = f.at(n - 1, F_CP_SUB).load(R);
        if prev != 0 && sub > prev { sub_field(prev + 1, S_T) } else { 0 }
    } else {
        0
    };
    f.at(n, F_CEN + 4).store(first_q, R);
    // (The first submission's "gpu read" total, so the window's share is the flip's less this.)
    let first_gr = if first_q != 0 {
        let prev = f.at(n - 1, F_CP_SUB).load(R);
        sub_field(prev + 1, S_GW + 9)
    } else {
        0
    };
    f.at(n, F_CEN + 5).store(first_gr, R);
    f.at(n, F_CEN + 6).store(RB_LEN.swap(0, R), R);
    f.at(n, F_CEN + 7).store(RB_IDX.swap(0, R), R);
    for k in 0..4 {
        f.at(n, F_PL + k).store(PL_T[k].load(R), R);
    }
    CUR_FLIP.store(n, R);
    f.at(n, F_CP_NUM).store(n, Ordering::Release);
}

/// Flip `n` was queued (ready: shown once due; else once `flip_ready`).
pub fn flip_queued(n: u64, ready: bool) {
    let f = &rings().flips;
    let t = now();
    f.at(n, F_Q_T).store(t, R);
    f.at(n, F_R_T).store(if ready { t } else { 0 }, R);
    f.at(n, F_R_SEQ).store(0, R);
    f.at(n, F_Q_NUM).store(n, Ordering::Release);
}

/// Flip `n` became ready (the completion thread, performing batch `seq`'s effects).
pub fn flip_ready(n: u64, seq: u64) {
    let f = &rings().flips;
    if f.at(n, F_Q_NUM).load(Ordering::Acquire) == n {
        f.at(n, F_R_T).store(now(), R);
        f.at(n, F_R_SEQ).store(seq, R);
    }
}

/// Flip `n` was taken for display (the vblank thread).
pub fn flip_presented(n: u64, generation: u64) {
    let tick = now();
    if measurement_on() {
        use super::native_pass::cost::{Group, TickPair};
        let _cost = TickPair::start(Group::FlipPresented);
        let m = MEASUREMENT.get().unwrap();
        m.presented[n as usize % FLIPS].write(tick, [n, generation, 0]);
    }
    if on() {
        let f = &rings().flips;
        f.at(n, F_P_T).store(tick, R);
        f.at(n, F_P_DONE).store(0, R);
        f.at(n, F_P_NUM).store(n, Ordering::Release);
        LAST_P.fetch_max(n, R);
    }
}

/// Flip `n`'s present call returned.
pub fn flip_shown(n: u64, generation: u64, image_presented: bool) {
    use super::native_pass::cost::{Group, TickPair};
    let measuring = image_presented && measurement_on();
    let _cost = if measuring { TickPair::start(Group::FlipShown) } else { None };
    let presented = measuring && presentation(n).is_some_and(|p| p.generation == generation);
    let recorder = on().then(|| &rings().flips)
        .filter(|f| f.at(n, F_P_NUM).load(Ordering::Acquire) == n);
    if presented || recorder.is_some() {
        let tick = now();
        if let Some(f) = recorder {
            f.at(n, F_P_DONE).store(tick, R);
        }
        if presented {
            // The display thread owns the slot and publishes completion once.
            let m = MEASUREMENT.get().unwrap();
            m.presented[n as usize % FLIPS].fields[2].store(tick, Ordering::Release);
        }
    }
}

// ---- Rings --------------------------------------------------------------------------------

const FLIPS: usize = 4096;
const BATCHES: usize = 1 << 19;
const SPANS: usize = 1 << 19;
const SUBS: usize = 1 << 14;

struct Ring {
    w: usize,
    mask: usize,
    v: Box<[AtomicU64]>,
}

impl Ring {
    fn new(n: usize, w: usize) -> Ring {
        Ring { w, mask: n - 1, v: (0..n * w).map(|_| AtomicU64::new(0)).collect() }
    }

    #[inline]
    fn at(&self, i: u64, f: usize) -> &AtomicU64 {
        &self.v[(i as usize & self.mask) * self.w + f]
    }
}

struct Rings {
    flips: Ring,
    batches: Ring,
    spans: Ring,
    subs: Ring,
}

fn rings() -> &'static Rings {
    static RINGS: OnceLock<Rings> = OnceLock::new();
    RINGS.get_or_init(|| Rings { flips: Ring::new(FLIPS, F_W), batches: Ring::new(BATCHES, B_W), spans: Ring::new(SPANS, 4), subs: Ring::new(SUBS, S_W) })
}

/// The runs ring (`tune ingest`), made at its first use (1 << 16 rows of 14 fields: 7 MiB).
fn runs_ring() -> &'static Ring {
    static RUNS_RING: OnceLock<Ring> = OnceLock::new();
    RUNS_RING.get_or_init(|| Ring::new(RUNS, R_W))
}

/// A new window from the next flip (`profile reset`, `flightrec reset`).
pub fn reset_window() {
    if on() {
        WIN_FROM.store(LAST_P.load(R), R);
    }
    if measurement_on() {
        let m = MEASUREMENT.get().unwrap();
        // Take the reset time between published boundaries. A racing CP must
        // not make a post-reset acceptance look like the preceding one.
        let mut origin_tick = 0;
        for _ in 0..8 {
            let before = m.acceptance_clock.load(Ordering::SeqCst);
            let tick = now();
            if before % 2 == 0 && m.acceptance_clock.load(Ordering::SeqCst) == before {
                m.reset_after.store(before / 2, R);
                origin_tick = tick;
                break;
            }
        }
        m.reset_tick.store(origin_tick, R);
    }
}

// ---- Analysis -----------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct Batch {
    kind: u8,
    on_c: bool,
    close: u64,
    sub: u64,
    gbeg: u64,
    gend: u64,
}

struct Batches {
    base: u64,
    v: Vec<Option<Batch>>,
}

impl Batches {
    fn get(&self, seq: u64) -> Option<Batch> {
        let i = seq.checked_sub(self.base)? as usize;
        self.v.get(i).copied().flatten()
    }

    /// The batch before `seq` on the same Vulkan queue with GPU timestamps.
    fn prev_stamped(&self, seq: u64, on_c: bool) -> Option<(u64, Batch)> {
        let mut s = seq;
        for _ in 0..4096 {
            s = s.checked_sub(1)?;
            if s < self.base {
                return None;
            }
            if let Some(b) = self.get(s) {
                if b.on_c == on_c && b.gend != 0 {
                    return Some((s, b));
                }
            }
        }
        None
    }
}

/// Stages of the critical path.
const PC_PRESENT: usize = 0;
const PC_COMPLETE: usize = 1;
const PC_GPU: usize = 2;
const PC_GPUSTART: usize = 3;
const PC_SUBMIT: usize = 4;
const PC_COMPUTE: usize = 5;
const PC_CPBUSY: usize = 6;
const PC_CPW: usize = 7;
const PC_UNKNOWN: usize = PC_CPW + NW;
const NPC: usize = PC_UNKNOWN + 1;

fn pc_name(i: usize) -> &'static str {
    match i {
        PC_PRESENT => "present wait (ready, waiting for its vblank/pace)",
        PC_COMPLETE => "completion (GPU done -> flip ready)",
        PC_GPU => "GPU busy",
        PC_GPUSTART => "GPU start (submitted -> running: semaphores, driver)",
        PC_SUBMIT => "submit thread (closed -> vkQueueSubmit returned)",
        PC_COMPUTE => "compute CP (closed the batch)",
        PC_CPBUSY => "gfx CP busy (recording)",
        PC_UNKNOWN => "unknown (data missing)",
        _ => W_NAMES[i - PC_CPW],
    }
}

fn pc_short(i: usize) -> String {
    match i {
        PC_PRESENT => "present".into(),
        PC_COMPLETE => "completion".into(),
        PC_GPU => "GPU".into(),
        PC_GPUSTART => "GPU start".into(),
        PC_SUBMIT => "submit".into(),
        PC_COMPUTE => "compute CP".into(),
        PC_CPBUSY => "CP busy".into(),
        PC_UNKNOWN => "unknown".into(),
        _ if i == PC_CPW + W_STARVED as usize => "title late".into(),
        _ => format!("CP {}", W_SHORT[i - PC_CPW].trim_start_matches("w_")),
    }
}

/// One flip's record with its derived numbers (ticks).
struct Flip {
    n: u64,
    p: u64,
    interval: u64,
    path: [u64; NPC],
    /// Path pieces in the order walked (merged), the command processor part as totals.
    chain: Vec<(usize, u64)>,
    // Pipeline numbers (ticks; 0 where unknown).
    cp_frame: u64,
    cp_waits: [u64; NW],
    cp_busy: u64,
    cp_cpu_ms: f64,
    wk_rec: u64,
    wk_turn: u64,
    wk_chunks: u64,
    wk_max: u64,
    /// The longest chunk's commands, first packet, slowest command's opcode and kind, its
    /// time and the chunk's planned time (ms; 0: not planned at measured costs).
    wl_cmds: u64,
    wl_first: u64,
    wl_op: u32,
    wl_kind: u8,
    wl_slow_ms: f64,
    wl_expect_ms: f64,
    /// Chunk steals (`tune chunk_steal`) and the ms idle recorders recorded of them.
    steals: u64,
    moved_ms: f64,
    sub_busy: u64,
    /// The core2 planner thread's ticks in the interval: busy, parked with no submission, parked at the
    /// cap, halted.
    pl: [u64; 4],
    gpu_busy: u64,
    q_to_p: i64,
    r_to_p: i64,
    cp_to_close: i64,
    gend_to_r: i64,
    p_call: u64,
    title_frame: u64,
    title_ahead: i64,
    saf_to_sub: i64,
    step_dt: u64,
    g_waits: [u64; NG],
    /// The graphics command processor's busy ticks by phase and the phases' counts (`tune
    /// cp_phases`; zeros when off).
    ph: [u64; NPH],
    pc: [u64; NPC_COUNTS],
    /// `tune ingest`: submissions the flip's frame took, queue time of the flip's submission less
    /// that of the frame's first (ticks), the longest wait for a title submission (ticks, how many
    /// submissions after the flip's, ticks after the previous flip packet), the most batches of
    /// one submission to Vulkan, GPU busy ticks in the interval by batch kind (graphics main,
    /// worker, other) and submitted to an idle GPU but not started.
    n_subs: u64,
    title_prod: i64,
    tw_len: u64,
    tw_idx: u64,
    tw_at: u64,
    sub_grp: u64,
    /// GPU readback wait inside the window (ticks), the longest one in the flip and how many
    /// submissions after the flip's it ended.
    rb_win: u64,
    rb_long: u64,
    rb_idx: u64,
    gpu_k: [u64; 3],
    gpu_unstarted: u64,
    /// The head phase columns (`tune gate_inst` bit 1; empty when off), each with its comma first.
    gcols: String,
}

fn load(r: &Rings, n: u64, f: usize) -> u64 {
    r.flips.at(n, f).load(R)
}

/// Union of GPU busy intervals (sorted, merged).
fn gpu_union(b: &Batches) -> Vec<(u64, u64)> {
    gpu_union_by(b, |_| true)
}

/// `gpu_union` of the batches `keep` takes.
fn gpu_union_by(b: &Batches, keep: impl Fn(&Batch) -> bool) -> Vec<(u64, u64)> {
    merge(b.v.iter().flatten().filter(|x| x.gend > x.gbeg && x.gbeg != 0 && keep(x)).map(|x| (x.gbeg, x.gend)).collect())
}

/// Time batches spent submitted but not started while the GPU was idle (`gu`: the GPU's busy
/// union), merged.
fn gpu_unstarted(b: &Batches, gu: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut v: Vec<(u64, u64)> = Vec::new();
    for x in b.v.iter().flatten() {
        if x.sub == 0 || x.gbeg <= x.sub {
            continue;
        }
        let mut c = x.sub;
        for &(a, e) in &gu[gu.partition_point(|g| g.1 <= c)..] {
            if a >= x.gbeg {
                break;
            }
            if a > c {
                v.push((c, a));
            }
            c = c.max(e);
            if c >= x.gbeg {
                break;
            }
        }
        if c < x.gbeg {
            v.push((c, x.gbeg));
        }
    }
    merge(v)
}

fn merge(mut v: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    v.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(v.len());
    for (a, e) in v {
        match out.last_mut() {
            Some(l) if a <= l.1 => l.1 = l.1.max(e),
            _ => out.push((a, e)),
        }
    }
    out
}

fn busy_in(u: &[(u64, u64)], a: u64, b: u64) -> u64 {
    let i = u.partition_point(|x| x.1 <= a);
    let mut sum = 0;
    for &(x, y) in &u[i..] {
        if x >= b {
            break;
        }
        sum += y.min(b).saturating_sub(x.max(a));
    }
    sum
}

/// Command processor waits in [a, b) by kind (spans sorted by start).
fn waits_in(spans: &[(u64, u64, u8)], a: u64, b: u64) -> [u64; NW] {
    let mut w = [0u64; NW];
    if b <= a {
        return w;
    }
    // (Spans do not overlap and are short against the ring: start a little before.)
    let i = spans.partition_point(|s| s.0 < a).saturating_sub(64);
    for &(x, y, c) in &spans[i..] {
        if x >= b {
            break;
        }
        let d = y.min(b).saturating_sub(x.max(a));
        w[c as usize] += d;
    }
    w
}

/// Walks flip `n`'s interval [f, p) back from its display (see the module's comment).
fn walk(n: u64, f: u64, p: u64, r: &Rings, bt: &Batches, spans: &[(u64, u64, u8)]) -> ([u64; NPC], Vec<(usize, u64)>) {
    let mut path = [0u64; NPC];
    let mut chain: Vec<(usize, u64)> = Vec::new();
    let mut c = p;
    let take = |cat: usize, to: u64, c: &mut u64, path: &mut [u64; NPC], chain: &mut Vec<(usize, u64)>| {
        let to = to.clamp(f, *c);
        let d = *c - to;
        if d > 0 {
            path[cat] += d;
            match chain.last_mut() {
                Some(l) if l.0 == cat => l.1 += d,
                _ => chain.push((cat, d)),
            }
        }
        *c = to;
    };
    let q_ok = load(r, n, F_Q_NUM) == n;
    let rt = if q_ok { load(r, n, F_R_T) } else { 0 };
    if rt == 0 {
        take(PC_UNKNOWN, f, &mut c, &mut path, &mut chain);
        return (path, chain);
    }
    take(PC_PRESENT, rt, &mut c, &mut path, &mut chain);
    let seq = load(r, n, F_R_SEQ);
    // The batch the command processor's part ends at, and its recorder.
    let mut closer: Option<Batch> = None;
    if c > f && seq != 0 {
        match bt.get(seq) {
            None => take(PC_UNKNOWN, f, &mut c, &mut path, &mut chain),
            Some(b0) => {
                let mut seq = seq;
                let mut b = b0;
                // (A batch without GPU timestamps ran right after the one before it.)
                let mut prev = bt.prev_stamped(seq, b.on_c);
                if b.gend == 0 {
                    let e = b.sub.max(prev.map_or(0, |x| x.1.gend));
                    b.gbeg = e;
                    b.gend = e;
                }
                take(PC_COMPLETE, b.gend, &mut c, &mut path, &mut chain);
                loop {
                    if c <= f {
                        break;
                    }
                    take(PC_GPU, b.gbeg, &mut c, &mut path, &mut chain);
                    if c <= f {
                        break;
                    }
                    match prev {
                        Some((ps, pb)) if b.sub != 0 && pb.gend + ticks(std::time::Duration::from_micros(20)) >= b.sub => {
                            // The GPU was still busy with the batch before when this one was
                            // submitted: GPU-bound.
                            take(PC_GPU, pb.gend, &mut c, &mut path, &mut chain);
                            seq = ps;
                            b = pb;
                            prev = bt.prev_stamped(seq, b.on_c);
                        }
                        _ => {
                            if b.sub == 0 {
                                take(PC_UNKNOWN, f, &mut c, &mut path, &mut chain);
                                break;
                            }
                            take(PC_GPUSTART, b.sub, &mut c, &mut path, &mut chain);
                            take(PC_SUBMIT, b.close, &mut c, &mut path, &mut chain);
                            closer = Some(b);
                            break;
                        }
                    }
                }
            }
        }
    }
    if c > f {
        if closer.is_some_and(|b| b.kind == 2) {
            take(PC_COMPUTE, f, &mut c, &mut path, &mut chain);
        } else {
            // The graphics command processor from here back: its waits by kind, the rest busy.
            let w = waits_in(spans, f, c);
            let total: u64 = w.iter().sum::<u64>().min(c - f);
            let mut parts: Vec<(usize, u64)> = w.iter().enumerate().filter(|x| *x.1 > 0).map(|(k, &d)| (PC_CPW + k, d)).collect();
            parts.push((PC_CPBUSY, (c - f) - total));
            parts.sort_by(|a, b| b.1.cmp(&a.1));
            let mut left = c - f;
            for (k, d) in parts {
                let d = d.min(left);
                left -= d;
                path[k] += d;
                if d > 0 {
                    chain.push((k, d));
                }
            }
        }
    }
    (path, chain)
}

fn load_batches(r: &Rings) -> Batches {
    let max = MAX_SEQ.load(R);
    let base = max.saturating_sub(BATCHES as u64 - 1024).max(1);
    let mut v = Vec::with_capacity((max + 1).saturating_sub(base) as usize);
    for s in base..=max {
        let b = &r.batches;
        if b.at(s, B_SEQ).load(Ordering::Acquire) != s {
            v.push(None);
            continue;
        }
        let k = b.at(s, B_KIND).load(R);
        v.push(Some(Batch { kind: (k & 0xff) as u8, on_c: (k >> 8) & 1 != 0, close: b.at(s, B_CLOSE).load(R), sub: b.at(s, B_SUB).load(R), gbeg: b.at(s, B_GBEG).load(R), gend: b.at(s, B_GEND).load(R) }));
    }
    Batches { base, v }
}

fn load_spans(r: &Rings) -> Vec<(u64, u64, u8)> {
    let n = SPAN_N.load(R);
    let from = n.saturating_sub(SPANS as u64 - 1024);
    let mut v = Vec::with_capacity((n - from) as usize);
    for i in from..n {
        let s = &r.spans;
        if s.at(i, 3).load(Ordering::Acquire) != i + 1 {
            continue;
        }
        let (a, b, c) = (s.at(i, 0).load(R), s.at(i, 1).load(R), s.at(i, 2).load(R));
        if b >= a {
            v.push((a, b, c as u8));
        }
    }
    v.sort_unstable_by_key(|s| s.0);
    v
}

fn d(a: u64, b: u64) -> i64 {
    if a == 0 || b == 0 { 0 } else { a as i64 - b as i64 }
}

/// The head phase columns of an unknown flip.
const GINST_EMPTY: &str = ",nan,nan,nan,-1,-1,-1,-1,nan,nan,nan,nan,nan,-1,-1,-1,nan,nan";

fn ginst_empty() -> String {
    GINST_EMPTY.to_string()
}

/// Flip `n`'s head phase columns (`tune gate_inst` bit 1): times in ms from flip N-1's command
/// processor stamp (`nan` when unknown), integers -1 when unknown. The wait is the longest of the
/// graphics command processor's waits that ended in the flip's interval (`ginst::wait_rec`); the
/// batches are the one it waited for and the flip's own.
fn ginst_cols(r: &Rings, bt: &Batches, n: u64, flip_batch: Option<Batch>) -> String {
    let (cp0, cp1) = (load(r, n - 1, F_CP_T), load(r, n, F_CP_T));
    if cp0 == 0 || cp1 == 0 {
        return ginst_empty();
    }
    let base = ticks_to_us(cp0);
    let end = ticks_to_us(cp1);
    let us = |t: u64| if t == 0 { "nan".to_string() } else { format!("{:.3}", (t as i64 - base as i64) as f64 / 1e3) };
    let tk = |t: u64| if t == 0 { "nan".to_string() } else { us(ticks_to_us(t)) };
    let prev_sub = load(r, n - 1, F_CP_SUB);
    let take = if prev_sub != 0 { sub_field(prev_sub + 1, S_TAKEN) } else { 0 };
    let w = crate::ginst::wait_find(base, end);
    let (beg, wend, kind, sub, seq) = w.map_or((0, 0, -1, -1, 0), |v| (v[0], v[1], v[2] as i64, v[3] as i64, v[4]));
    let b = if seq != 0 { bt.get(seq) } else { None };
    let q = b.map_or(-1, |b| b.kind as i64 + if b.on_c { 256 } else { 0 });
    let g = crate::ginst::gate_find(if wend != 0 { wend } else { end }, base);
    let (pv, pv_seq) = crate::ginst::pv_of(seq);
    let pvb = pv_seq.and_then(|s| bt.get(s));
    let opt = |v: Option<u64>| v.map_or(-1, |x| x as i64);
    format!(
        ",{},{},{},{kind},{sub},{},{q},{},{},{},{},{},{},{},{},{},{}",
        tk(take),
        us(beg),
        us(wend),
        if seq != 0 { seq as i64 } else { -1 },
        b.map_or("nan".to_string(), |b| tk(b.close)),
        b.map_or("nan".to_string(), |b| tk(b.sub)),
        b.map_or("nan".to_string(), |b| tk(b.gbeg)),
        b.map_or("nan".to_string(), |b| tk(b.gend)),
        g.map_or("nan".to_string(), |g| us(g.t)),
        g.map_or(-1, |g| g.writer as i64),
        opt(pv),
        opt(pv_seq),
        pvb.map_or("nan".to_string(), |b| tk(b.gend)),
        flip_batch.map_or("nan".to_string(), |b| tk(b.gend)),
    )
}

/// The window's report (and its CSV); a new window starts after it.
pub fn report(at_flip: u64) -> String {
    if !on() {
        return String::new();
    }
    let r = rings();
    let last = LAST_P.load(R);
    let from = WIN_FROM.load(R).max(last.saturating_sub(FLIPS as u64 - 64)) + 2;
    WIN_FROM.store(last, R);
    if last < from + 8 {
        return format!("    flight recorder (`DS_FLIGHTREC`): too few flips since the last dump ({})\n", last.saturating_sub(from - 2));
    }
    let bt = load_batches(r);
    let spans = load_spans(r);
    let gu = gpu_union(&bt);
    // (`tune ingest`: the GPU's busy time by batch kind, and batches waiting to start on an idle GPU.)
    let cen = super::tune::ingest() != 0;
    let gk: [Vec<(u64, u64)>; 3] = if cen { [0u8, 1, 2].map(|k| gpu_union_by(&bt, |x| x.kind == k)) } else { Default::default() };
    let gun = if cen { gpu_unstarted(&bt, &gu) } else { Vec::new() };
    let tsc = super::threadcpu::tsc_hz();
    let ginst = crate::ginst::on1();
    let mut flips: Vec<Flip> = Vec::new();
    let mut measurement_edges = measurement_on().then(Vec::new);
    for n in from..=last {
        if load(r, n, F_P_NUM) != n || load(r, n - 1, F_P_NUM) != n - 1 {
            continue;
        }
        let (p, f) = (load(r, n, F_P_T), load(r, n - 1, F_P_T));
        if p <= f {
            continue;
        }
        let (path, chain) = walk(n, f, p, r, &bt, &spans);
        let cp_ok = r.flips.at(n, F_CP_NUM).load(Ordering::Acquire) == n
            && r.flips.at(n - 1, F_CP_NUM).load(Ordering::Acquire) == n - 1;
        let dl = |k: usize| if cp_ok { load(r, n, k).saturating_sub(load(r, n - 1, k)) } else { 0 };
        let mut cp_waits = [0u64; NW];
        for (k, w) in cp_waits.iter_mut().enumerate() {
            *w = dl(F_CPW + k);
        }
        let mut g_waits = [0u64; NG];
        for (k, w) in g_waits.iter_mut().enumerate() {
            *w = dl(F_GW + k);
        }
        let mut ph = [0u64; NPH];
        for (k, w) in ph.iter_mut().enumerate() {
            *w = dl(F_PH + k);
        }
        let mut pc = [0u64; NPC_COUNTS];
        for (k, w) in pc.iter_mut().enumerate() {
            *w = dl(F_PC + k);
        }
        let cp_frame = dl(F_CP_T);
        let seq = load(r, n, F_R_SEQ);
        let fb = if seq != 0 { bt.get(seq) } else { None };
        let q_ok = load(r, n, F_Q_NUM) == n;
        let cyc = dl(F_CP_CYC);
        let lop = if cp_ok { load(r, n, F_L + 2) } else { 0 };
        let cms = |c: u64| c as f64 * 1e3 / tsc;
        let row = Flip {
            n,
            p,
            interval: p - f,
            path,
            chain,
            cp_frame,
            cp_waits,
            cp_busy: cp_frame.saturating_sub(cp_waits.iter().sum()),
            cp_cpu_ms: if cp_ok && load(r, n - 1, F_CP_CYC) != 0 { cyc as f64 * 1e3 / tsc } else { 0.0 },
            wk_rec: dl(F_WK_REC),
            wk_turn: dl(F_WK_TURN),
            wk_chunks: dl(F_WK_CHUNKS),
            wk_max: if cp_ok { load(r, n, F_WK_MAX) } else { 0 },
            wl_cmds: if cp_ok { load(r, n, F_L) } else { 0 },
            wl_first: if cp_ok { load(r, n, F_L + 1) } else { 0 },
            wl_op: lop as u32,
            wl_kind: (lop >> 32) as u8,
            wl_slow_ms: if cp_ok { cms(load(r, n, F_L + 3)) } else { 0.0 },
            wl_expect_ms: if cp_ok { cms(load(r, n, F_L + 4)) } else { 0.0 },
            steals: dl(F_STEALS),
            moved_ms: cms(dl(F_MOVED)),
            sub_busy: dl(F_SUB_BUSY),
            pl: [dl(F_PL), dl(F_PL + 1), dl(F_PL + 2), dl(F_PL + 3)],
            gpu_busy: busy_in(&gu, f, p),
            q_to_p: if q_ok { d(p, load(r, n, F_Q_T)) } else { 0 },
            r_to_p: if q_ok { d(p, load(r, n, F_R_T)) } else { 0 },
            cp_to_close: fb.map_or(0, |b| if cp_ok { d(b.close, load(r, n, F_CP_T)) } else { 0 }),
            gend_to_r: fb.map_or(0, |b| if q_ok { d(load(r, n, F_R_T), b.gend) } else { 0 }),
            p_call: load(r, n, F_P_DONE).saturating_sub(p),
            title_frame: if cp_ok { d(load(r, n, F_G_T), load(r, n - 1, F_G_T)).max(0) as u64 } else { 0 },
            title_ahead: if cp_ok { d(load(r, n, F_G_TAKEN), load(r, n, F_G_T)) } else { 0 },
            saf_to_sub: if cp_ok && load(r, n, F_G_SAF) != 0 { d(load(r, n, F_G_T), load(r, n, F_G_SAF)) } else { 0 },
            step_dt: if cp_ok { load(r, n, F_G_STEP_DT) } else { 0 },
            g_waits,
            ph,
            pc,
            n_subs: if cen { dl(F_CP_SUB) } else { 0 },
            title_prod: if cen && cp_ok { title_prod(r, n) } else { 0 },
            tw_len: if cen && cp_ok { load(r, n, F_CEN) } else { 0 },
            tw_idx: if cen && cp_ok { load(r, n, F_CEN + 1) } else { 0 },
            tw_at: if cen && cp_ok { load(r, n, F_CEN + 2) } else { 0 },
            sub_grp: if cen && cp_ok { load(r, n, F_CEN + 3) } else { 0 },
            rb_win: if cen && cp_ok && load(r, n, F_CEN + 4) != 0 { load(r, n, F_GW + 9).saturating_sub(load(r, n, F_CEN + 5)) } else { 0 },
            rb_long: if cen && cp_ok { load(r, n, F_CEN + 6) } else { 0 },
            rb_idx: if cen && cp_ok { load(r, n, F_CEN + 7) } else { 0 },
            gpu_k: if cen { [busy_in(&gk[0], f, p), busy_in(&gk[1], f, p), busy_in(&gk[2], f, p)] } else { [0; 3] },
            gpu_unstarted: if cen { busy_in(&gun, f, p) } else { 0 },
            gcols: if ginst && cp_ok { ginst_cols(r, &bt, n, fb) } else if ginst { ginst_empty() } else { String::new() },
        };
        if let Some(records) = &mut measurement_edges {
            let edge = |ordinal, tick| {
                let presented = presentation(ordinal).filter(|edge| edge.tick == tick);
                let sub = if cp_ok { load(r, ordinal, F_CP_SUB) } else { 0 };
                let cp_tick = if cp_ok { load(r, ordinal, F_CP_T) } else { 0 };
                [ordinal, presented.map_or(0, |p| p.generation), sub, cp_tick, tick, presented.map_or(0, |p| p.shown)]
            };
            let mut edges = [edge(n - 1, f), edge(n, p)];
            std::sync::atomic::fence(Ordering::Acquire);
            if r.flips.at(n, F_CP_NUM).load(R) != n || r.flips.at(n - 1, F_CP_NUM).load(R) != n - 1 {
                for edge in &mut edges {
                    edge[2] = 0;
                    edge[3] = 0;
                }
            }
            records.push(edges);
        }
        flips.push(row);
    }
    if flips.len() < 8 {
        return format!("    flight recorder (`DS_FLIGHTREC`): {} complete flip records in {from}-{last}\n", flips.len());
    }
    let mut iv: Vec<u64> = flips.iter().map(|x| x.interval).collect();
    iv.sort_unstable();
    let median = iv[iv.len() / 2];
    let slow_cut = median + ticks(std::time::Duration::from_micros(1500));
    let csv = write_csv(&flips, measurement_edges.as_deref(), at_flip, slow_cut);
    let (rows, first_full, open) = if cen { run_rows(r, &flips) } else { (Vec::new(), 0, 0) };
    let runs_csv = if cen { Some(write_runs_csv(&rows, at_flip)) } else { None };
    let (slow, normal): (Vec<&Flip>, Vec<&Flip>) = flips.iter().partition(|x| x.interval > slow_cut);
    let mut s = format!(
        "    flight recorder (`DS_FLIGHTREC`): flips {}-{} ({} with full records), interval median {:.2} ms, slow (> median + 1.5 ms): {} flips ({:.1}%), mean {:.2} ms against {:.2} ms for the other {}{}\n",
        flips[0].n,
        flips[flips.len() - 1].n,
        flips.len(),
        ms(median),
        slow.len(),
        slow.len() as f64 * 100.0 / flips.len() as f64,
        mean(&slow, &|x| ms(x.interval)),
        mean(&normal, &|x| ms(x.interval)),
        normal.len(),
        csv.map_or_else(|e| format!("; CSV not written ({e})"), |p| format!("; raw records: {p}"))
    );
    s.push_str("      critical path, ms per flip (slow | normal | slow minus normal), walked back from each flip's display:\n");
    let mut order: Vec<usize> = (0..NPC).collect();
    let extra = |k: usize| mean(&slow, &|x| ms(x.path[k])) - mean(&normal, &|x| ms(x.path[k]));
    order.sort_by(|a, b| extra(*b).partial_cmp(&extra(*a)).unwrap_or(std::cmp::Ordering::Equal));
    for k in order {
        let (a, b) = (mean(&slow, &|x| ms(x.path[k])), mean(&normal, &|x| ms(x.path[k])));
        if a < 0.005 && b < 0.005 {
            continue;
        }
        s.push_str(&format!("        {:<52} {:6.2} | {:6.2} | {:+6.2}\n", pc_name(k), a, b, a - b));
    }
    s.push_str("      pipeline per flip, ms (slow | normal):\n");
    let row = |s: &mut String, name: &str, g: &dyn Fn(&Flip) -> f64| {
        s.push_str(&format!("        {:<52} {:6.2} | {:6.2}\n", name, mean(&slow, g), mean(&normal, g)));
    };
    row(&mut s, "gfx CP: flip packet to flip packet", &|x| ms(x.cp_frame));
    row(&mut s, "gfx CP: busy (not in a recorded wait)", &|x| ms(x.cp_busy));
    row(&mut s, "gfx CP: on a CPU (thread cycles)", &|x| x.cp_cpu_ms);
    for k in 0..NW {
        let (a, b) = (mean(&slow, &|x| ms(x.cp_waits[k])), mean(&normal, &|x| ms(x.cp_waits[k])));
        if a >= 0.005 || b >= 0.005 {
            row(&mut s, &format!("gfx {}", W_NAMES[k].replace("title late (CP starved)", "CP wait: no title submission")), &|x| ms(x.cp_waits[k]));
        }
    }
    row(&mut s, "workers: chunk recording (sum)", &|x| ms(x.wk_rec));
    row(&mut s, "workers: waiting for their turn (sum)", &|x| ms(x.wk_turn));
    row(&mut s, "workers: chunks (count)", &|x| x.wk_chunks as f64);
    row(&mut s, "workers: longest chunk", &|x| ms(x.wk_max));
    row(&mut s, "workers: longest chunk's commands", &|x| x.wl_cmds as f64);
    row(&mut s, "workers: longest chunk's slowest command", &|x| x.wl_slow_ms);
    row(&mut s, "workers: longest chunk's planned cost (0: not costed)", &|x| x.wl_expect_ms);
    if slow.iter().chain(normal.iter()).any(|x| x.steals > 0) || super::tune::chunk_steal() != 0 {
        row(&mut s, "workers: chunk steals (count)", &|x| x.steals as f64);
        row(&mut s, "workers: chunk steals, ms recorded by idle recorders", &|x| x.moved_ms);
    }
    row(&mut s, "submit thread: busy", &|x| ms(x.sub_busy));
    if slow.iter().chain(normal.iter()).any(|x| x.pl.iter().any(|&t| t > 0)) {
        row(&mut s, "core2 planner: busy", &|x| ms(x.pl[0]));
        row(&mut s, "core2 planner: parked, no submission", &|x| ms(x.pl[1]));
        row(&mut s, "core2 planner: parked at the cap", &|x| ms(x.pl[2]));
        row(&mut s, "core2 planner: halted or inactive", &|x| ms(x.pl[3]));
    }
    row(&mut s, "GPU: busy within the flip's interval", &|x| ms(x.gpu_busy));
    row(&mut s, "GPU: idle within the flip's interval", &|x| ms(x.interval.saturating_sub(x.gpu_busy)));
    row(&mut s, "flip batch: closed after the flip packet", &|x| msi(x.cp_to_close));
    row(&mut s, "flip batch: GPU end to flip ready", &|x| msi(x.gend_to_r));
    row(&mut s, "flip: queued to shown", &|x| msi(x.q_to_p));
    row(&mut s, "flip: ready to shown", &|x| msi(x.r_to_p));
    row(&mut s, "flip: present call", &|x| ms(x.p_call));
    row(&mut s, "title: flip submission to flip submission", &|x| ms(x.title_frame));
    row(&mut s, "title: flip submission queued until the CP took it", &|x| msi(x.title_ahead));
    row(&mut s, "title: SubmitAndFlip entry to the flip submission", &|x| msi(x.saf_to_sub));
    row(&mut s, "title: main thread frame step interval", &|x| ms(x.step_dt));
    for k in 0..NG {
        let (a, b) = (mean(&slow, &|x| ms(x.g_waits[k])), mean(&normal, &|x| ms(x.g_waits[k])));
        if a >= 0.005 || b >= 0.005 {
            row(&mut s, &format!("title waits: {}", G_NAMES[k]), &|x| ms(x.g_waits[k]));
        }
    }
    s.push_str(&phases_part(&slow, &normal));
    if let Some(c) = runs_csv {
        s.push_str(&census_part(&flips, &rows, first_full, open, c));
    }
    s.push_str(&longest_line(&slow));
    let mut worst: Vec<&Flip> = flips.iter().collect();
    worst.sort_by(|a, b| b.interval.cmp(&a.interval));
    s.push_str("      slowest flips (critical path from the display back, ms; then the pipeline):\n");
    for x in worst.iter().take(20) {
        let chain: Vec<String> = x.chain.iter().filter(|c| ms(c.1) >= 0.1).map(|c| format!("{} {:.1}", pc_short(c.0), ms(c.1))).collect();
        s.push_str(&format!(
            "        #{} {:.2} ms ({:+.2}): {} | CP frame {:.1} (busy {:.1}, on CPU {:.1}, workers {:.1}), worker chunks {} longest {:.2}, GPU busy {:.1}, title ahead {:.1}\n",
            x.n,
            ms(x.interval),
            msi(x.interval as i64 - median as i64),
            chain.join(" < "),
            ms(x.cp_frame),
            ms(x.cp_busy),
            x.cp_cpu_ms,
            ms(x.cp_waits[W_WORKERS as usize]),
            x.wk_chunks,
            ms(x.wk_max),
            ms(x.gpu_busy),
            msi(x.title_ahead)
        ));
    }
    s
}

/// Flip `n`'s submission's queue time less that of its frame's first submission, both taken at
/// the flip packet (ticks; 0: not known).
fn title_prod(r: &Rings, n: u64) -> i64 {
    d(load(r, n, F_G_T), load(r, n, F_CEN + 4))
}

/// One run or serial stretch of the census with its derived numbers (ms).
struct RunRow {
    seq: u64,
    kind: u64,
    flip: u64,
    sub: u64,
    sub_in_frame: u64,
    /// Plan (a stretch: its start) less when its data was there, and less when its submission was
    /// queued.
    lead_ms: f64,
    lead_q_ms: f64,
    span_ms: f64,
    wk_ms: f64,
    /// The recorder's total between plan and end (all helpers; for comparison).
    wk_win_ms: f64,
    idle_ms: f64,
    cmds: u64,
    chunks: u64,
    flip_ms: f64,
}

/// The census rows of the runs and stretches in the window's flips' intervals.
fn run_rows(r: &Rings, flips: &[Flip]) -> (Vec<RunRow>, u64, u32) {
    let n = RUN_SEQ.load(R);
    let q = runs_ring();
    let workers = super::par::workers() as f64;
    let mut v = Vec::new();
    let lo = n.saturating_sub(RUNS as u64 - 64).max(1);
    let (wrapped, mut first_full, mut open) = (lo > 1, 0u64, 0u32);
    for s in lo..=n {
        if q.at(s, R_SEQ).load(Ordering::Acquire) != s {
            continue;
        }
        let g = |f: usize| q.at(s, f).load(R);
        let (kind, tq, tready, tplan, tend) = (g(R_KIND), g(R_TQ), g(R_TREADY), g(R_TPLAN), g(R_TEND));
        let flip = g(R_FLIP) + 1;
        if wrapped && first_full == 0 {
            first_full = flip + 1;
        }
        if flip < first_full {
            continue;
        }
        let Ok(i) = flips.binary_search_by_key(&flip, |x| x.n) else { continue };
        if kind != 1 && tend == 0 {
            open += 1;
            continue;
        }
        if tend == 0 || tplan == 0 || tend < tplan {
            continue;
        }
        let lead = if tready == 0 { 0 } else { tplan.saturating_sub(tready) };
        // (The workers' recording since the submission was queued, as far as the lead: the stretch's
        // total was taken at its end, a run's at its plan.)
        let at = if kind == 1 { tend } else { tplan };
        let (wk_q, wk_plan) = (g(R_WK_Q), g(R_WK_PLAN));
        let wk_in_lead = if tq != 0 && at > tq && wk_q != 0 { wk_plan.saturating_sub(wk_q) as f64 * lead as f64 / (at - tq) as f64 } else { 0.0 };
        let prev = if flip > 1 && load(r, flip - 1, F_CP_NUM) == flip - 1 { load(r, flip - 1, F_CP_SUB) } else { 0 };
        v.push(RunRow {
            seq: s,
            kind,
            flip,
            sub: g(R_SUB),
            sub_in_frame: if prev == 0 { 0 } else { g(R_SUB).saturating_sub(prev) },
            lead_ms: ms(lead),
            lead_q_ms: if tq == 0 { 0.0 } else { msi(tplan as i64 - tq as i64) },
            span_ms: ms(tend - tplan),
            wk_ms: if kind == 1 { 0.0 } else { ms(g(R_WK_RUN)) },
            wk_win_ms: ms(g(R_WK_END).saturating_sub(g(R_WK_PLAN))),
            idle_ms: (ms(lead) * workers - wk_in_lead * 1e3 / freq()).max(0.0),
            cmds: g(R_CMDS),
            chunks: g(R_CHUNKS),
            flip_ms: ms(flips[i].interval),
        });
    }
    v.sort_by_key(|x| x.seq);
    (v, first_full, open)
}

fn write_runs_csv(rows: &[RunRow], at: u64) -> Result<String, String> {
    use std::fmt::Write;
    let dir = crate::run_dir().ok_or("no run directory")?;
    let path = dir.join(format!("flightrec-runs-{at}.csv"));
    let mut out = String::with_capacity(rows.len() * 80 + 100);
    out.push_str("seq,kind,flip,sub,sub_in_frame,lead_ms,lead_q_ms,span_ms,wk_ms,idle_ms,cmds,chunks,flip_ms,wk_win_ms\n");
    for x in rows {
        let _ = writeln!(out, "{},{},{},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{},{},{:.3},{:.3}", x.seq, x.kind, x.flip, x.sub, x.sub_in_frame, x.lead_ms, x.lead_q_ms, x.span_ms, x.wk_ms, x.idle_ms, x.cmds, x.chunks, x.flip_ms, x.wk_win_ms);
    }
    std::fs::write(&path, out).map_err(|e| e.to_string())?;
    Ok(path.display().to_string())
}

/// The value at quantile `q` of `v` (sorted here).
fn quant(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    v[((v.len() - 1) as f64 * q).round() as usize]
}

/// The report's "ingest census" (`tune ingest`): how early the runs' data was there and how idle
/// the workers were, by the flips' time; serial stretches by length; the title's production and
/// waits; GPU time by queue kind.
fn census_part(all: &[Flip], rows: &[RunRow], first_full: u64, open: u32, csv: Result<String, String>) -> String {
    const BINS: [(&str, f64); 5] = [("< 17", 17.0), ("17-19", 19.0), ("19-22", 22.0), ("22-27", 27.0), (">= 27", f64::MAX)];
    let bin = |t: f64| BINS.iter().position(|b| t < b.1).unwrap_or(BINS.len() - 1);
    let flips = all;
    let cov: Vec<&Flip> = all.iter().filter(|x| x.n >= first_full).collect();
    let mut s = format!("      ingest census (`tune ingest` {}; {} runs and stretches in the window's flips; rows: {}):\n", super::tune::ingest(), rows.len(), csv.unwrap_or_else(|e| format!("CSV not written ({e})")));
    s.push_str(&format!(
        "        rows cover flips {}-{} ({} of {} flips; rows' numbers use these only), {} runs not ended at the dump\n",
        cov.first().map_or(0, |x| x.n),
        cov.last().map_or(0, |x| x.n),
        cov.len(),
        all.len(),
        open
    ));
    s.push_str("        flip time (ms) | flips | runs, run cmds a flip | lead ms p10 p50 p90 | lead scaled p50 | f | f_scaled\n");
    for (b, (name, _)) in BINS.iter().enumerate() {
        let nf = cov.iter().filter(|x| bin(ms(x.interval)) == b).count();
        let runs: Vec<&RunRow> = rows.iter().filter(|x| x.kind == 0 && bin(x.flip_ms) == b).collect();
        if nf == 0 {
            continue;
        }
        let mut lead: Vec<f64> = runs.iter().map(|x| x.lead_ms).collect();
        let mut scaled: Vec<f64> = runs.iter().map(|x| x.lead_ms * 16.7 / x.flip_ms.max(0.1)).collect();
        let wk: f64 = runs.iter().map(|x| x.wk_ms).sum();
        let f = runs.iter().map(|x| x.wk_ms.min(x.idle_ms)).sum::<f64>() / wk.max(1e-9);
        let fs = runs.iter().map(|x| x.wk_ms.min(x.idle_ms * 16.7 / x.flip_ms.max(0.1))).sum::<f64>() / wk.max(1e-9);
        s.push_str(&format!(
            "        {:<14} | {:5} | {:5.1}, {:7.0} | {:5.2} {:5.2} {:5.2} | {:5.2} | {:.3} | {:.3}\n",
            name,
            nf,
            runs.len() as f64 / nf as f64,
            runs.iter().map(|x| x.cmds).sum::<u64>() as f64 / nf as f64,
            quant(&mut lead, 0.1),
            quant(&mut lead, 0.5),
            quant(&mut lead, 0.9),
            quant(&mut scaled, 0.5),
            f,
            fs
        ));
    }
    let mut per: std::collections::BTreeMap<u64, (f64, u32)> = std::collections::BTreeMap::new();
    let mut by_kind = [0usize; 4];
    let (mut wk_all, mut wk_unheld) = (0.0f64, 0.0f64);
    for x in rows.iter().filter(|x| x.kind != 1) {
        let e = per.entry(x.flip).or_insert((0.0, 0));
        e.0 += x.wk_ms;
        e.1 += 1;
        by_kind[(x.kind as usize).min(3)] += 1;
        wk_all += x.wk_ms;
        if x.kind == 0 {
            wk_unheld += x.wk_ms;
        }
    }
    let nc = cov.len().max(1) as f64;
    let rec: f64 = cov.iter().map(|x| ms(x.wk_rec)).sum();
    let mut ratio: Vec<f64> = cov.iter().filter(|x| x.wk_rec > 0).map(|x| per.get(&x.n).map_or(0.0, |e| e.0) / ms(x.wk_rec)).collect();
    let within = ratio.iter().filter(|r| (**r - 1.0).abs() <= 0.05).count();
    let nr = ratio.len();
    s.push_str(&format!(
        "        gates: run rows a flip by kind: unheld {:.1}, held {:.1}, gated {:.1}; helper recording a flip: rows' total {:.2} ms (unheld only {:.2}) against {:.2} ms recorded; window ratio {:.3}; per-flip ratio p50 {:.3}; flips within 5%: {} of {}\n",
        by_kind[0] as f64 / nc,
        by_kind[2] as f64 / nc,
        by_kind[3] as f64 / nc,
        wk_all / nc,
        wk_unheld / nc,
        rec / nc,
        wk_all / rec.max(1e-9),
        quant(&mut ratio, 0.5),
        within,
        nr
    ));
    if super::tune::cp_phases() != 0 {
        let eq = cov.iter().filter(|x| per.get(&x.n).map_or(0, |e| e.1) as u64 == x.pc[C_SPLIT]).count();
        s.push_str(&format!("        gates: flips whose rows of kinds 0, 2, 3 equal n_runs_split: {} of {}\n", eq, cov.len()));
    }
    s.push_str("        serial stretches by commands | count | commands | ms | ms with lead >= 2 ms\n");
    for (name, lo, hi) in [("1-7", 1u64, 7u64), ("8-31", 8, 31), ("32-63", 32, 63), ("64+", 64, u64::MAX)] {
        let v: Vec<&RunRow> = rows.iter().filter(|x| x.kind == 1 && x.cmds >= lo && x.cmds <= hi).collect();
        s.push_str(&format!(
            "        {:<28} | {:6} | {:8} | {:8.1} | {:8.1}\n",
            name,
            v.len(),
            v.iter().map(|x| x.cmds).sum::<u64>(),
            v.iter().map(|x| x.span_ms).sum::<f64>(),
            v.iter().filter(|x| x.lead_ms >= 2.0).map(|x| x.span_ms).sum::<f64>()
        ));
    }
    let mut ns: Vec<f64> = flips.iter().map(|x| x.n_subs as f64).collect();
    let mut tp: Vec<f64> = flips.iter().filter(|x| x.title_prod != 0).map(|x| msi(x.title_prod)).collect();
    let tp_unknown = flips.iter().filter(|x| x.title_prod == 0).count();
    let mut grp: Vec<f64> = flips.iter().map(|x| x.sub_grp as f64).collect();
    let mut own: Vec<f64> = flips.iter().filter(|x| x.title_prod != 0).map(|x| msi(x.title_prod) - ms(x.rb_win)).collect();
    let mut rbw: Vec<f64> = flips.iter().filter(|x| x.title_prod != 0).map(|x| ms(x.rb_win)).collect();
    s.push_str(&format!(
        "        title submissions a flip: p50 {:.0} p90 {:.0}; production (first submission queued to the flip's) ms: p50 {:.2} p90 {:.2} ({} flips unknown); most batches of one Vulkan submission: p50 {:.0} max {}\n",
        quant(&mut ns, 0.5),
        quant(&mut ns, 0.9),
        quant(&mut tp, 0.5),
        quant(&mut tp, 0.9),
        tp_unknown,
        quant(&mut grp, 0.5),
        flips.iter().map(|x| x.sub_grp).max().unwrap_or(0)
    ));
    s.push_str(&format!(
        "        title readback waits in the production window ms: p50 {:.2} p90 {:.2}; title_own (production less those) ms: p50 {:.2} p90 {:.2}
",
        quant(&mut rbw, 0.5),
        quant(&mut rbw, 0.9),
        quant(&mut own, 0.5),
        quant(&mut own, 0.9)
    ));
    let mut hist = [0usize; 6];
    for x in flips {
        hist[if x.tw_len == 0 { 0 } else { (x.tw_idx as usize).min(4) + 1 }] += 1;
    }
    let waited = flips.iter().filter(|x| x.tw_len > 0).count();
    s.push_str(&format!(
        "        longest wait for a title submission in a flip: none {}; began at submission +0 {}, +1 {}, +2 {}, +3 {}, +4 or more {} (flips); mean length {:.2} ms, mean start {:.2} ms into the flip\n",
        hist[0],
        hist[1],
        hist[2],
        hist[3],
        hist[4],
        hist[5],
        flips.iter().map(|x| ms(x.tw_len)).sum::<f64>() / flips.len().max(1) as f64,
        flips.iter().filter(|x| x.tw_len > 0).map(|x| ms(x.tw_at)).sum::<f64>() / waited.max(1) as f64
    ));
    let m = |g: &dyn Fn(&Flip) -> u64| flips.iter().map(|x| ms(g(x))).sum::<f64>() / flips.len().max(1) as f64;
    s.push_str(&format!(
        "        GPU busy ms a flip by queue kind: graphics main {:.2}, graphics workers {:.2}, other {:.2}; submitted to an idle GPU and not started {:.2}\n",
        m(&|x| x.gpu_k[0]),
        m(&|x| x.gpu_k[1]),
        m(&|x| x.gpu_k[2]),
        m(&|x| x.gpu_unstarted)
    ));
    s
}

/// What the slow flips' longest chunks are made of: one command dominating (its slowest over
/// half the chunk) or many, its planned cost against the recorded time (a split at the wrong
/// place, or a run not split at measured costs), and the slowest commands' kinds.
fn longest_line(slow: &[&Flip]) -> String {
    let v: Vec<&&Flip> = slow.iter().filter(|x| x.wk_max > 0 && x.wl_cmds > 0).collect();
    if v.is_empty() {
        return String::new();
    }
    let n = v.len() as f64;
    let one = v.iter().filter(|x| x.wl_slow_ms * 2.0 > ms(x.wk_max)).count();
    let costed: Vec<f64> = v.iter().filter(|x| x.wl_expect_ms > 0.0).map(|x| ms(x.wk_max) / x.wl_expect_ms).collect();
    let mut ratio = costed.clone();
    ratio.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med = ratio.get(ratio.len() / 2).copied().unwrap_or(0.0);
    let mut ops: Vec<(u32, u64, f64)> = Vec::new();
    for x in &v {
        match ops.iter_mut().find(|o| o.0 == x.wl_op) {
            Some(o) => {
                o.1 += 1;
                o.2 += x.wl_slow_ms;
            }
            None => ops.push((x.wl_op, 1, x.wl_slow_ms)),
        }
    }
    ops.sort_by(|a, b| b.1.cmp(&a.1));
    let ops: Vec<String> = ops.iter().take(6).map(|o| format!("{:#x} {} ({:.2} ms)", o.0, o.1, o.2 / o.1 as f64)).collect();
    let mut firsts: Vec<(u64, u64)> = Vec::new();
    for x in &v {
        match firsts.iter_mut().find(|f| f.0 == x.wl_first) {
            Some(f) => f.1 += 1,
            None => firsts.push((x.wl_first, 1)),
        }
    }
    firsts.sort_by(|a, b| b.1.cmp(&a.1));
    format!(
        "      slow flips' longest chunks: {} flips, {:.0} commands and {:.2} ms on average, the slowest command {:.2} ms ({:.0}% of the chunk; over half of it in {:.0}% of the flips); planned at measured costs in {:.0}%, recorded / planned median {:.2}; slowest commands by opcode (flips, mean ms): {}; most frequent first packet {:#x} ({} flips); split chunks or shares (`tune chunk_steal`) {}\n",
        v.len(),
        v.iter().map(|x| x.wl_cmds as f64).sum::<f64>() / n,
        v.iter().map(|x| ms(x.wk_max)).sum::<f64>() / n,
        v.iter().map(|x| x.wl_slow_ms).sum::<f64>() / n,
        v.iter().map(|x| x.wl_slow_ms).sum::<f64>() * 100.0 / v.iter().map(|x| ms(x.wk_max)).sum::<f64>().max(1e-9),
        one as f64 * 100.0 / n,
        costed.len() as f64 * 100.0 / n,
        med,
        ops.join(", "),
        firsts.first().map_or(0, |f| f.0),
        firsts.first().map_or(0, |f| f.1),
        v.iter().filter(|x| x.wl_kind != 0).count()
    )
}

/// The graphics command processor's busy time by phase and its commands by where it recorded
/// them (`tune cp_phases`; empty when no phase was timed).
fn phases_part(slow: &[&Flip], normal: &[&Flip]) -> String {
    if !slow.iter().chain(normal.iter()).any(|x| x.ph.iter().any(|&t| t > 0)) {
        return String::new();
    }
    let mut s = format!("      gfx CP busy by phase (`tune cp_phases` {}), ms per flip (slow | normal | slow minus normal):\n", super::tune::cp_phases());
    let line = |s: &mut String, name: &str, g: &dyn Fn(&Flip) -> f64| {
        let (a, b) = (mean(slow, g), mean(normal, g));
        s.push_str(&format!("        {:<52} {:6.2} | {:6.2} | {:+6.2}\n", name, a, b, a - b));
    };
    for k in 0..NPH {
        if slow.iter().chain(normal.iter()).any(|x| x.ph[k] > 0) {
            line(&mut s, PH_NAMES[k], &|x| ms(x.ph[k]));
        }
    }
    line(&mut s, "phases' sum (against gfx CP busy above)", &|x| ms(x.ph.iter().sum()));
    s.push_str("      its commands and runs per flip (slow | normal | slow minus normal):\n");
    for (k, name) in ["commands recorded serially", "commands of its own chunks", "commands recorded past runs", "commands recorded past label waits", "runs split", "runs left serial"].iter().enumerate() {
        line(&mut s, name, &|x| x.pc[k] as f64);
    }
    s.push_str("      its serial commands per flip by why (slow | normal | slow minus normal):\n");
    for k in 0..SER_WHYS {
        if slow.iter().chain(normal.iter()).any(|x| x.pc[C_WHY + k] > 0) {
            line(&mut s, SER_WHY_NAMES[k], &|x| x.pc[C_WHY + k] as f64);
        }
    }
    s
}

fn mean(v: &[&Flip], g: &dyn Fn(&Flip) -> f64) -> f64 {
    if v.is_empty() { 0.0 } else { v.iter().map(|x| g(x)).sum::<f64>() / v.len() as f64 }
}

fn write_csv(flips: &[Flip], measurement_edges: Option<&[[[u64; 6]; 2]]>, at: u64, slow_cut: u64) -> Result<String, String> {
    use std::fmt::Write;
    let dir = crate::run_dir().ok_or("no run directory")?;
    let path = dir.join(format!("flightrec-{at}.csv"));
    let t0 = flips.first().map_or(0, |x| x.p - x.interval);
    let mut out = String::with_capacity(flips.len() * 400);
    out.push_str("flip,shown_ms,interval_ms,slow");
    for k in 0..NPC {
        let _ = write!(out, ",path_{}", pc_short(k).replace(' ', "_").to_lowercase());
    }
    out.push_str(",cp_frame,cp_busy,cp_cpu");
    for n in W_SHORT {
        let _ = write!(out, ",cp_{n}");
    }
    out.push_str(",wk_rec,wk_turn,wk_chunks,wk_max,sub_busy,gpu_busy,flip_q_to_shown,flip_ready_to_shown,flipbatch_close_after_cp,flipbatch_gend_to_ready,present_call,title_frame,title_ahead,saf_to_sub,main_step");
    for n in G_SHORT {
        let _ = write!(out, ",{n}");
    }
    out.push_str(",wl_cmds,wl_first,wl_slow_op,wl_kind,wl_slow_ms,wl_expect_ms,steals,steal_moved_ms,pl_busy,pl_no_sub,pl_cap,pl_halt");
    for n in PH_SHORT {
        let _ = write!(out, ",ph_{n}");
    }
    for n in C_NAMES {
        let _ = write!(out, ",n_{n}");
    }
    for n in SER_WHY_SHORT {
        let _ = write!(out, ",{n}");
    }
    let cen = super::tune::ingest() != 0;
    if cen {
        out.push_str(",n_subs,title_prod,tw_idx,tw_at,sub_grp,rb_win,rb_long,rb_idx,gpu_gfx,gpu_par,gpu_other,gpu_unstarted");
    }
    // (`tune gate_inst` bit 1: the head phase columns, in ms from flip N-1's command processor stamp.)
    let ginst = flips.iter().any(|x| !x.gcols.is_empty());
    if ginst {
        out.push_str(",g_sub1_take,g_wait_beg,g_wait_end,g_wait_kind,g_wait_sub,g_wait_seq,g_wait_q,g_b_close,g_b_submit,g_b_gbeg,g_b_gend,g_true,g_writer,g_pv,g_pv_seq,g_pv_gend,g_flipb_gend");
    }
    if measurement_edges.is_some() {
        for edge in ["native_prev", "native_end"] {
            for field in ["ordinal", "generation", "submission", "cp_tick", "present_tick", "shown_tick"] {
                let _ = write!(out, ",{edge}_{field}");
            }
        }
    }
    out.push('\n');
    for (i, x) in flips.iter().enumerate() {
        let _ = write!(out, "{},{:.3},{:.3},{}", x.n, ms(x.p - t0), ms(x.interval), (x.interval > slow_cut) as u8);
        for k in 0..NPC {
            let _ = write!(out, ",{:.3}", ms(x.path[k]));
        }
        let _ = write!(out, ",{:.3},{:.3},{:.3}", ms(x.cp_frame), ms(x.cp_busy), x.cp_cpu_ms);
        for w in x.cp_waits {
            let _ = write!(out, ",{:.3}", ms(w));
        }
        let _ = write!(
            out,
            ",{:.3},{:.3},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3}",
            ms(x.wk_rec),
            ms(x.wk_turn),
            x.wk_chunks,
            ms(x.wk_max),
            ms(x.sub_busy),
            ms(x.gpu_busy),
            msi(x.q_to_p),
            msi(x.r_to_p),
            msi(x.cp_to_close),
            msi(x.gend_to_r),
            ms(x.p_call),
            ms(x.title_frame),
            msi(x.title_ahead),
            msi(x.saf_to_sub),
            ms(x.step_dt)
        );
        for w in x.g_waits {
            let _ = write!(out, ",{:.3}", ms(w));
        }
        let _ = write!(out, ",{},{:#x},{:#x},{},{:.3},{:.3},{},{:.3}", x.wl_cmds, x.wl_first, x.wl_op, x.wl_kind, x.wl_slow_ms, x.wl_expect_ms, x.steals, x.moved_ms);
        let _ = write!(out, ",{:.3},{:.3},{:.3},{:.3}", ms(x.pl[0]), ms(x.pl[1]), ms(x.pl[2]), ms(x.pl[3]));
        for t in x.ph {
            let _ = write!(out, ",{:.3}", ms(t));
        }
        for c in x.pc {
            let _ = write!(out, ",{c}");
        }
        if cen {
            let _ = write!(out, ",{},{:.3},{},{:.3},{},{:.3},{:.3},{},{:.3},{:.3},{:.3},{:.3}", x.n_subs, msi(x.title_prod), x.tw_idx, ms(x.tw_at), x.sub_grp, ms(x.rb_win), ms(x.rb_long), x.rb_idx, ms(x.gpu_k[0]), ms(x.gpu_k[1]), ms(x.gpu_k[2]), ms(x.gpu_unstarted));
        }
        if ginst {
            out.push_str(if x.gcols.is_empty() { GINST_EMPTY } else { x.gcols.as_str() });
        }
        if let Some(records) = measurement_edges {
            for field in records[i].iter().flatten() {
                let _ = write!(out, ",{field}");
            }
        }
        out.push('\n');
    }
    std::fs::write(&path, out).map_err(|e| e.to_string())?;
    Ok(path.display().to_string())
}

#[cfg(test)]
mod measurement_tests {
    use super::*;

    #[test]
    fn recycled_slot_cannot_supply_an_old_acceptance() {
        let slot = MeasurementSlot::<5>::new();
        assert!(slot.read(4).is_none());
        slot.write(4, [17, 4100, 5100, 7, 6300]);
        assert_eq!(slot.read(4), Some([17, 4100, 5100, 7, 6300]));
        slot.write(FLIPS as u64 + 4, [18, 4101, 5101, 7, 6301]);
        assert!(slot.read(4).is_none());
        slot.sequence.store(0, R);
        assert!(slot.read(FLIPS as u64 + 4).is_none());
    }
}
