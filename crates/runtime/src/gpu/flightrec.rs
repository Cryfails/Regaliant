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
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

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
const NW: usize = 10;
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
];
const W_SHORT: [&str; NW] = ["w_workers", "w_slot", "w_own", "w_read", "w_foreign", "w_deferred", "w_label", "w_display", "w_flipq", "w_starved"];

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
        span(cat, t0, now());
    }
}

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
/// the same.
const NG: usize = 9;
const G_NAMES: [&str; NG] = ["submit throttle", "render: flip/vblank", "render: equeue", "render: sleep", "render: sync", "main: flip/vblank", "main: equeue", "main: sleep", "main: sync"];
const G_SHORT: [&str; NG] = ["g_throttle", "g_r_flip", "g_r_equeue", "g_r_sleep", "g_r_sync", "g_m_flip", "g_m_equeue", "g_m_sleep", "g_m_sync"];
static GW: [AtomicU64; NG] = [const { AtomicU64::new(0) }; NG];
static LAST_SAF: AtomicU64 = AtomicU64::new(0);
static LAST_STEP: AtomicU64 = AtomicU64::new(0);
static STEP_DT: AtomicU64 = AtomicU64::new(0);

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
const S_W: usize = S_GW + NG;

/// Graphics title submission `index` was queued (the title's thread, after a throttle wait).
pub fn guest_submit(index: u64) {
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
    s.at(index, S_IDX).store(index, Ordering::Release);
}

/// The graphics command processor took title submission `index`.
pub fn sub_taken(index: u64) {
    let s = &rings().subs;
    if s.at(index, S_IDX).load(Ordering::Acquire) == index {
        s.at(index, S_TAKEN).store(now(), R);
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
pub fn chunk_detail(t0: u64, d: ChunkDetail) {
    if t0 == 0 {
        return;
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
const F_W: usize = F_PC + NPC_COUNTS;
static LAST_P: AtomicU64 = AtomicU64::new(0);
/// The window's first flip (`reset`, each dump).
static WIN_FROM: AtomicU64 = AtomicU64::new(0);

/// The graphics command processor reached flip `n`'s packet in title submission `sub`.
pub fn cp_flip(n: u64, sub: u64) {
    let r = rings();
    let f = &r.flips;
    f.at(n, F_CP_T).store(now(), R);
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
pub fn flip_presented(n: u64) {
    let f = &rings().flips;
    f.at(n, F_P_T).store(now(), R);
    f.at(n, F_P_DONE).store(0, R);
    f.at(n, F_P_NUM).store(n, Ordering::Release);
    LAST_P.fetch_max(n, R);
}

/// Flip `n`'s present call returned.
pub fn flip_shown(n: u64) {
    let f = &rings().flips;
    if f.at(n, F_P_NUM).load(Ordering::Acquire) == n {
        f.at(n, F_P_DONE).store(now(), R);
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

/// A new window from the next flip (`profile reset`, `flightrec reset`).
pub fn reset_window() {
    if on() {
        WIN_FROM.store(LAST_P.load(R), R);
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
}

fn load(r: &Rings, n: u64, f: usize) -> u64 {
    r.flips.at(n, f).load(R)
}

/// Union of GPU busy intervals (sorted, merged).
fn gpu_union(b: &Batches) -> Vec<(u64, u64)> {
    let mut v: Vec<(u64, u64)> = b.v.iter().flatten().filter(|x| x.gend > x.gbeg && x.gbeg != 0).map(|x| (x.gbeg, x.gend)).collect();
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
    let tsc = super::threadcpu::tsc_hz();
    let mut flips: Vec<Flip> = Vec::new();
    for n in from..=last {
        if load(r, n, F_P_NUM) != n || load(r, n - 1, F_P_NUM) != n - 1 {
            continue;
        }
        let (p, f) = (load(r, n, F_P_T), load(r, n - 1, F_P_T));
        if p <= f {
            continue;
        }
        let (path, chain) = walk(n, f, p, r, &bt, &spans);
        let cp_ok = load(r, n, F_CP_NUM) == n && load(r, n - 1, F_CP_NUM) == n - 1;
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
        flips.push(Flip {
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
        });
    }
    if flips.len() < 8 {
        return format!("    flight recorder (`DS_FLIGHTREC`): {} complete flip records in {from}-{last}\n", flips.len());
    }
    let mut iv: Vec<u64> = flips.iter().map(|x| x.interval).collect();
    iv.sort_unstable();
    let median = iv[iv.len() / 2];
    let slow_cut = median + ticks(std::time::Duration::from_micros(1500));
    let csv = write_csv(&flips, at_flip, slow_cut);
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

fn write_csv(flips: &[Flip], at: u64, slow_cut: u64) -> Result<String, String> {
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
    out.push_str(",wl_cmds,wl_first,wl_slow_op,wl_kind,wl_slow_ms,wl_expect_ms,steals,steal_moved_ms");
    for n in PH_SHORT {
        let _ = write!(out, ",ph_{n}");
    }
    for n in C_NAMES {
        let _ = write!(out, ",n_{n}");
    }
    for n in SER_WHY_SHORT {
        let _ = write!(out, ",{n}");
    }
    out.push('\n');
    for x in flips {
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
        for t in x.ph {
            let _ = write!(out, ",{:.3}", ms(t));
        }
        for c in x.pc {
            let _ = write!(out, ",{c}");
        }
        out.push('\n');
    }
    std::fs::write(&path, out).map_err(|e| e.to_string())?;
    Ok(path.display().to_string())
}
