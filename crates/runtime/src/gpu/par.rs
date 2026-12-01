//! Parallel recording of synchronization-free runs (STATUS: Next steps 1,
//! parallel recording).
//!
//! A long run of commands without synchronization packets between them is
//! split at command boundaries into chunks. (The graphics queue's runs also
//! hold the title's GPU timestamps, label waits that held when the run was
//! planned and multi-draws, `Cp::run_pass`, `Cp::run_multi`: none of them
//! orders later commands after earlier ones on the hardware.) The main command processor
//! executes the first chunk itself; the others form a queue (`Run`) that the
//! workers take in program order: a worker is a command processor of its own
//! (`Cp`, started from a copy of the register state at the chunk's start)
//! whose executor is deferred (`Exec::deferred`): it records the chunk's
//! draws and dispatches with the same code into batches that it closes, then
//! waits for the chunk's turn, submits them, posts the state at the chunk's
//! end and takes the next chunk not taken. The main command processor gives
//! a chunk its turn once its own work before the chunk went to the GPU
//! (`Cp::par_collect`) and continues with the state at the chunk's end; a
//! chunk that ran to its end passes the turn to the next itself, so the GPU
//! starts on a run while its later chunks are still being recorded (`tune
//! par_split`: chunks per recorder). A command the worker cannot record
//! without flushing or waiting for its own unsubmitted work stops the chunk
//! there; the main command processor executes the rest of that chunk itself
//! and then gives the next chunk its turn. (Long runs through the title's
//! GPU-side synchronization, `tune long_runs`, chained, parked and sealed
//! work and runs past label waits were level and are removed: FINDINGS.md
//! 2026-11-01.) Inside a stretch the graphics command processor records past
//! a label wait, runs are held (`Run::held`, `tune held_runs`, since
//! 2026-11-13): the workers post each chunk once recorded and keep its
//! batches until the stretch settles, when the command processor submits
//! them in program order (`Cp::held_collect`, `Cp::held_commit`).

use super::cp::{ChunkState, Cp};
use parking_lot::{Condvar, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

/// Chunk workers wanted (`tune par`; 0: runs are recorded by the command
/// processor alone). By default half the logical CPUs, 2 to 8: on 24 logical
/// CPUs 6, 7 and 8 workers recorded +2.0%, +2.2% and +2.4% against 5
/// (FINDINGS.md 2026-10-14) and 12 no more than 8; on 8 logical CPUs 4
/// workers +6% against 2 and 8 none more (2026-10-21, with the title's idle
/// job workers asleep: a third was for CPUs shared with their polling).
pub fn workers() -> usize {
    match super::tune::par() {
        1000 => {
            static AUTO: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *AUTO.get_or_init(|| std::thread::available_parallelism().map_or(5, |n| (n.get() / 2).clamp(2, 8)))
        }
        v => (v as usize).min(16),
    }
}

/// The fewest commands a graphics run is split at (`tune par_min`; 0:
/// automatic): 64 with eight workers or more, else 128. On 24 logical CPUs
/// 64 against 128 gave +1.6% flips/s at +5.4% CPU per command (more, smaller
/// chunks; FINDINGS.md 2026-10-16): worth it while CPUs are spare, a loss
/// once they are not.
/// The shortest run split into parallel chunks whatever `par_min` and
/// `par_min_compute` say (`tune par_floor`, default 48).
pub fn floor() -> usize {
    super::tune::par_floor().max(2) as usize
}

pub fn min_run() -> usize {
    match super::tune::par_min() {
        0 => {
            if workers() >= 8 {
                64
            } else {
                128
            }
        }
        v => v as usize,
    }
}

/// The fewest commands a graphics run is split at (`min_run` and `floor`). With `tune par_min`
/// 0 (automatic) and eight workers or more it follows the bottleneck: 32 while the GPU is busy
/// under 70% of the frames (`hitch::gpu_busy_share`: the command processors leave it waiting;
/// TowerL Top x1.013 against 64, its CP 14.5 against 15.1 ms a flip), the 64 again once it is
/// busy over 85% (where the GPU limits, the more chunks' seams cost it: x0.98 at the swamp;
/// FINDINGS.md 2026-11-13).
pub fn graphics_min() -> usize {
    let fixed = min_run().max(floor());
    if super::tune::par_min() != 0 || workers() < 8 {
        return fixed;
    }
    static CP_LIMITED: AtomicBool = AtomicBool::new(false);
    let share = super::hitch::gpu_busy_share();
    let was = CP_LIMITED.load(Ordering::Relaxed);
    let limited = if share < 0.70 {
        true
    } else if share > 0.85 {
        false
    } else {
        was
    };
    if limited != was {
        CP_LIMITED.store(limited, Ordering::Relaxed);
        MIN_SWITCHES.fetch_add(1, Ordering::Relaxed);
    }
    if limited {
        MIN_LOW.fetch_add(1, Ordering::Relaxed);
        32.min(fixed)
    } else {
        MIN_HIGH.fetch_add(1, Ordering::Relaxed);
        fixed
    }
}

/// `graphics_min`'s answers: [32 (the GPU waiting), the fixed threshold, switches between them].
static MIN_LOW: AtomicU64 = AtomicU64::new(0);
static MIN_HIGH: AtomicU64 = AtomicU64::new(0);
static MIN_SWITCHES: AtomicU64 = AtomicU64::new(0);

/// Chunks per recorder (the main command processor and each worker) a run
/// is split into (`tune par_split`; 1: one each, all submitted when the
/// main command processor's own chunk is done).
pub fn split() -> usize {
    (super::tune::par_split() as usize).clamp(1, 16)
}

/// The main command processor's chunk relative to a worker's.
pub fn main_weight() -> f64 {
    let fixed = super::tune::par_weight();
    if fixed > 0 {
        fixed.min(4000) as f64 / 1000.0
    } else {
        1.0
    }
}

/// A chunk as its worker left it.
pub struct Done {
    /// Where it stopped (None: it ran to its end).
    pub stopped: Option<u64>,
    /// The command-processor state where it stopped or ended.
    pub state: ChunkState,
    /// The sequence of its last batch (None: it submitted none).
    pub last: Option<u64>,
    /// Why it stopped ("" when it ran to its end).
    pub why: &'static str,
    /// TSC cycles each command recorded took, in order (`tune par_cost`;
    /// the first one with the chunk's setup).
    pub costs: Vec<u32>,
    /// What its batches write (`DS_RUN_PROBE` only).
    pub writes: super::ranges::Ranges,
    /// A held run's chunk (`Run::held`): its record (None: failed, its batches dropped), and
    /// the worker whose executor keeps its batches (`Pool::get`).
    pub held: Option<Box<super::exec::HeldChunk>>,
    pub worker: usize,
}

/// The chunks of a parallel run that the workers record (all but the main
/// command processor's), in program order.
pub struct Run {
    /// Chunk i: its start state (taken by the worker that records it), its
    /// first packet and the packet after it.
    chunks: Vec<(Mutex<Option<Box<ChunkState>>>, u64, u64)>,
    /// The next chunk not taken.
    next: AtomicUsize,
    /// Chunks whose turn came: chunk i submits once this exceeds i.
    turn: AtomicUsize,
    /// Chunks posted (in order: chunk i's once this exceeds i).
    posted: AtomicUsize,
    results: Mutex<Vec<Option<Done>>>,
    cancelled: AtomicBool,
    /// Workers started on the run that have not left it.
    active: AtomicUsize,
    lock: Mutex<()>,
    cv: Condvar,
    /// When the run was planned (the workers' start latency).
    born: std::time::Instant,
    /// The workers time each command (`tune par_cost`).
    pub timed: bool,
    /// Front end 2: the command processor's view when it planned the run
    /// (`fe2::gfx_views`; NO_VIEW: the epoch now).
    pub fe2_view: u32,
    /// Front end 2: the run's id for uploads its parts share (`Exec::
    /// fe2_share`): the main command processor's own part before the
    /// workers' chunks is part 0, chunk i part i + 1.
    pub id: u64,
    /// The label waits the run holds (their packets' addresses, ascending):
    /// they held in guest memory when it was planned (`Cp::run_pass`), or
    /// on a label write earlier in the run (`Cp::compute_pass`).
    pub passed_waits: std::sync::Arc<[u64]>,
    /// The CP writes the run holds (`Cp::compute_pass`): packet address,
    /// guest address, bytes.
    pub cp_writes: std::sync::Arc<[(u64, u64, u64)]>,
    /// `tune run_cross` 3: the graphics run holds CP writes, release labels and label waits met
    /// by a write earlier in it (`Cp::gfx_pass`); the waits' packets, ascending. None: it holds none.
    pub x3_own: Option<std::sync::Arc<[u64]>>,
    /// `tune run_guard`: the image-cache guard of a split graphics run (0 none; 1 its workers' chunks
    /// stop before an image-cache note and the main command processor cancels the run before a
    /// later chunk's turn; 2 the same decisions, counted only): `Cp::run_guard_begin`.
    pub guard: u8,
    /// Mode 2 only: bit i (i < 64) is set once chunk i recorded a command mode 1 would have stopped at.
    pub guard_would: AtomicU64,
    /// A split graphics run planned at `tune run_cross` 3: its recording counts the CPU reads of what
    /// its earlier GPU work writes (`Exec::l3_note`).
    pub l3: bool,
    /// `tune rc3_label` as the run was planned (0 when it holds no crossed label write) and the entries
    /// its chunks posted at their turns, by chunk (`Cp::apply_labels`).
    pub label: u8,
    labels: Mutex<Vec<(usize, Vec<LabelEntry>)>>,
    /// The graphics queue's handshake census: the run's segment
    /// (`gpu::hscensus`; 0: not counted).
    pub hs_seg: u64,
    /// Planned inside a stretch recorded past a label wait (`tune held_runs`): its workers
    /// record each chunk held (`Exec::held_chunk_begin`) and post it as recorded without
    /// waiting for a turn, its batches left in their executors until the stretch settles
    /// (`Cp::held_collect`, `Cp::held_commit`); `id` is the stretch's share and chunk i its
    /// part `part_base` + i + 1. `held_writes` and `held_keys`: what the held work before it
    /// writes and the images that work notes (a chunk's CPU read or use of one stops it).
    pub held: bool,
    pub part_base: u32,
    pub held_writes: Arc<super::ranges::Ranges>,
    pub held_keys: Arc<std::collections::HashMap<super::images::ImageKey, u8>>,
    /// A held run's chunks recorded (posted in any order: `collect_held`).
    recorded: Vec<AtomicBool>,
    /// `tune seam_resume` 4 as this run started (empty otherwise): per chunk, whether it is recorded and closed,
    /// plain (not split, failed, gated or across events) and waiting for its turn, so the commit of the chunk before
    /// it may leave its closed list in the submission hold for it (`submit_chunk`).
    waiting: Box<[AtomicBool]>,
    /// `tune turn_wake` as this run started (0 as before; 1 per-chunk turn words; 2 also the
    /// pre-wake): fixed for the run so it never mixes methods.
    turn_mode: u8,
    /// Per chunk (empty at mode 0): the word its worker sleeps on while waiting for its turn:
    /// 0 asleep, 1 turn given, 2 turn soon (spin).
    words: Box<[AtomicU32]>,
    /// Per chunk (empty at mode 0): when the chunk was closed (ns since `born`), when its turn
    /// was given, and whether the main command processor gave it (the census).
    rec_end: Box<[AtomicU64]>,
    turn_at: Box<[AtomicU64]>,
    by_main: Box<[AtomicBool]>,
    /// The latest recording end of its chunks (ns since `born`; `DS_RUN_CENSUS`).
    cen_end: AtomicU64,
    /// `tune ingest`: its chunks' and shares' recording (flight recorder ticks, `flightrec::chunk_detail`).
    pub cen_wk: AtomicU64,
    /// When main's own part of the run ended (ns since `born`; 0: not noted; `DS_RUN_CENSUS`).
    main_end: AtomicU64,
    /// `tune pipe_runs` (design-nextrun.md): 0 not gated; 1 a pipelined next run, handed out at
    /// the stop "next run" while the run before it may still record (`Cp::par_plan` gating); 2
    /// the census (handed out at the normal time, recorded and checked the same, the drops only
    /// counted); 3 pipelined with every chunk dropped (the drop path's test). Its chunks record
    /// held (`Exec::gated_chunk_begin`; `held_writes` and `held_keys`: the stretch's held work
    /// before it, read or used: a stop) and are checked at their turn (`gate_drop`) against
    /// `prior`; one dropped is posted `GATED_DROP` from its start and the rest of the run goes.
    pub gated: u8,
    /// What the run before it wrote and the images with a fast clear or reload pending once
    /// that run settled (`Cp::past_settle`): set before any of its chunks' turns.
    pub prior: std::sync::OnceLock<(Arc<super::ranges::Ranges>, Arc<std::collections::HashSet<super::images::ImageKey>>)>,
    /// The run before it (its id) when planned at a stop "next run" with `tune pipe_runs` on
    /// (0: not): the workers' gap from their last commit of that run to their first chunk here.
    pub prev: u64,
    /// A graphics run that goes across events (`tune run_events`): what its parts write on
    /// the GPU (None: it goes across none).
    pub ev: Option<Arc<RunWrites>>,
    /// Each worker chunk's planned recording cost (TSC cycles; empty: not split at measured
    /// costs or the flight recorder off): the flight recorder's longest chunk against its plan.
    pub expect: Box<[u64]>,
    /// `tune chunk_steal` as the run was planned (0: its chunks never split; set only for the
    /// graphics queue's runs that are not held, gated or across events).
    pub steal: u32,
    /// Per chunk, its split once it made one (`Splitter`), the recorders of the run waiting
    /// for a share (`linger`), the chunks whose recording has not ended, and the recording
    /// time (TSC cycles) and count of the chunks that ended unsplit (the run's mean chunk).
    steals: Box<[std::sync::OnceLock<Arc<Steal>>]>,
    idle: AtomicUsize,
    recording: AtomicUsize,
    fin: [AtomicU64; 2],
    steal_lock: Mutex<()>,
    steal_cv: Condvar,
    /// `tune turn_commit` as this run started (0 as before; 1 one committer: a worker parks the
    /// chunk it recorded and goes on, whoever holds the turn pushes the parked chunks in order; 2
    /// also the order check): fixed for the run so it never mixes methods.
    commit_mode: u8,
    /// Turn hold instrument (`tune cp_phases` 2): on for this run, the first recorded and committed and the last committed (ns from the
    /// plan, MAX for none), the longest recording, the commands, main's collect time, per chunk the time it was parked.
    th: bool,
    th_first_rec: AtomicU64,
    th_first_commit: AtomicU64,
    th_last_commit: AtomicU64,
    th_maxrec: AtomicU64,
    th_cmds: AtomicU64,
    th_collect: AtomicU64,
    th_park: Vec<AtomicU64>,
    /// Per chunk (empty at mode 0): its packed batches waiting for their push (`park`, `drain`).
    parked: Mutex<Vec<Option<Parked>>>,
    /// Mode 2 only: the next chunk index the pushes expect, the highest batch sequence of the run's
    /// program order so far, and per chunk its first sequence (0: not pushed).
    ord_next: AtomicUsize,
    ord_floor: AtomicU64,
    first_seq: Box<[AtomicU64]>,
    /// `tune gate_inst` bit 4 (test instrument): when its wake call was made (TSC, 0: not made
    /// or not counted), the first and the latest start of a helper on it (TSC; first starts at
    /// MAX), per chunk the TSC of the wake of its turn wait, and the TSC of the last notify of
    /// `cv` (`ginst` helper wake latency).
    inst_give: AtomicU64,
    inst_first: AtomicU64,
    inst_late: AtomicU64,
    inst_turn: Box<[AtomicU64]>,
    inst_notify: AtomicU64,
}

/// A crossed label write a chunk kept instead of writing it on the GPU (`tune rc3_label` 1 and 2): where,
/// the dwords (those the GPU write would store), the label (value, bytes) if it is one, whether it is a
/// RELEASE_MEM (follows all GPU work) or a WRITE_DATA, the packet and the queue's name.
pub struct LabelEntry {
    pub a: u64,
    pub vals: Vec<u32>,
    pub label: Option<(u64, u8)>,
    pub eop: bool,
    pub at: u64,
    pub name: String,
}

/// A recorded chunk waiting for its push (`tune turn_commit`).
struct Parked {
    packed: super::exec::Packed,
    pre: Pre,
    stopped: Option<u64>,
}

impl Run {
    /// Chunk `i`'s kept label writes, posted at its turn before its result (`commit`).
    pub fn post_labels(&self, i: usize, v: Vec<LabelEntry>) {
        if !v.is_empty() {
            self.labels.lock().push((i, v));
        }
    }

    /// The kept label writes of chunk `i` (taken once: the main command processor, after its collect).
    pub fn take_labels(&self, i: usize) -> Vec<LabelEntry> {
        let mut g = self.labels.lock();
        match g.iter().position(|e| e.0 == i) {
            Some(k) => g.swap_remove(k).1,
            None => Vec::new(),
        }
    }

    /// ns since the run was planned (`tune main_share`'s counters: the main command processor's
    /// own part, from the plan to its first collect).
    pub fn age_ns(&self) -> u64 {
        self.born.elapsed().as_nanos() as u64
    }
}

/// A gated run's chunk dropped at its turn (`Run::gated`): posted stopped at its start, the
/// main command processor records it and cancels the rest of its run (later parts may have left
/// pages to its claims).
pub const GATED_DROP: &str = "read the run before";

/// What the parts of a graphics run that goes across events (`tune run_events`) write on the
/// GPU: part 0 the main command processor's own, part i + 1 chunk i (with what the main command
/// processor recorded of it after a stop). Before an event a run's commands do not depend on
/// each other's GPU writes; after one a chunk's CPU read (`Exec::sync_for`) may read what an
/// earlier part's GPU work, not yet submitted, will write. Such a read stops the chunk when the
/// earlier part's writes are known then (`Exec::ev_read`); else it is checked once they are
/// (before the chunk's turn and at it, `Exec::ev_validate`), and a hit drops the chunk's batches
/// and the rest of the run (later chunks may leave uploads to its claims), recorded by the
/// main command processor from the chunk's start after the earlier parts were submitted.
pub struct RunWrites {
    /// The run's first event it goes across (its packet's address).
    pub first_event: u64,
    /// Per part, its writes once all are known (set once).
    parts: Box<[std::sync::OnceLock<super::ranges::Ranges>]>,
}

impl RunWrites {
    pub fn new(parts: usize, first_event: u64) -> RunWrites {
        RunWrites { first_event, parts: (0..parts).map(|_| std::sync::OnceLock::new()).collect() }
    }

    /// Part `part`'s writes, all of them (a later publication of the same part is ignored: a
    /// chunk that ran to its end published its own, and the main command processor added none).
    pub fn publish(&self, part: usize, w: super::ranges::Ranges) {
        if let Some(p) = self.parts.get(part) {
            let _ = p.set(w);
        }
    }

    /// Part `part`'s writes, once known.
    pub fn part(&self, part: usize) -> Option<&super::ranges::Ranges> {
        self.parts.get(part)?.get()
    }
}

/// Why a chunk of a run across events was dropped at its turn (`RunWrites`).
pub const EV_DROP: &str = "read an earlier part's GPU writes after an event (dropped at its turn)";

/// Why a split chunk (`tune chunk_steal`) is posted stopped before its end with shares after
/// the stop that went: the main command processor records on from the stop and cancels the rest
/// of the run (later parts may have left pages to those shares' claims), as for `EV_DROP`.
pub const STEAL_DROP: &str = "a share of a split chunk stopped or failed (the shares after it dropped)";

/// The most shares a chunk's split hands to idle recorders, and the front end 2 part ids per
/// chunk of a run with `tune chunk_steal` (its first share and the others, in turn order:
/// `Exec::fe2_share`'s claims follow the parts' order).
pub const MAX_STOLEN: usize = 3;
const PART_STRIDE: usize = MAX_STOLEN + 1;

/// A share's claim (`Steal::claim`): open, taken by an idle recorder, merged into the recording of
/// the share before it (its recorder came to its start before any idle recorder took it).
const SHARE_OPEN: u8 = 0;
const SHARE_TAKEN: u8 = 1;
const SHARE_MERGED: u8 = 2;

/// The front end 2 part of share `b` of chunk `i` (`Exec::fe2_share`: main's own part 0; chunk i
/// part i + 1, or with `tune chunk_steal` i * PART_STRIDE + 1 + b).
fn part_of(run: &Run, i: usize, b: usize) -> usize {
    if run.steal != 0 { i * PART_STRIDE + 1 + b } else { i + 1 }
}

/// A chunk's split (`tune chunk_steal`): its shares in program order, share 0 the rest of its
/// own recording, the others with the state at their start (walked as the planner walks chunk
/// starts), each claimed once; the shares' recorders submit in order (`turn`: shares committed),
/// the last one posts the chunk (`segment_post`).
pub struct Steal {
    /// The chunk's recording start (TSC): its wall time once all its shares are recorded.
    t0: u64,
    shares: Vec<Share>,
    claim: Vec<std::sync::atomic::AtomicU8>,
    turn: AtomicUsize,
    /// A share stopped or failed before the chunk's end: the shares after it are dropped.
    abandoned: AtomicBool,
    acc: Mutex<StealAcc>,
}

struct Share {
    from: u64,
    to: u64,
    state: Mutex<Option<Box<ChunkState>>>,
}

/// What the shares committed so far add up to, in program order: their per-command costs, writes,
/// last batch, recording cycles, latest recording end (TSC) and the cycles idle recorders took.
#[derive(Default)]
struct StealAcc {
    costs: Vec<u32>,
    writes: super::ranges::Ranges,
    last: Option<u64>,
    rec: u64,
    end: u64,
    moved: u64,
}

impl Steal {
    fn new(t0: u64, shares: Vec<Share>) -> Steal {
        let claim = (0..shares.len()).map(|b| std::sync::atomic::AtomicU8::new(if b == 0 { SHARE_MERGED } else { SHARE_OPEN })).collect();
        Steal { t0, shares, claim, turn: AtomicUsize::new(0), abandoned: AtomicBool::new(false), acc: Mutex::new(StealAcc::default()) }
    }
}

/// The share boundaries of what a chunk has left (`tune chunk_steal`): its commands' ends from
/// where it is (`ends`) split into `p` + 1 shares of equal command counts; the starts of shares
/// 1..=p (each the end of a command, as the planner's chunk starts).
fn share_starts(ends: &[u64], p: usize) -> Vec<u64> {
    let q = ends.len() / (p + 1);
    if p == 0 || q == 0 {
        return Vec::new();
    }
    (1..=p).map(|j| ends[j * q - 1]).collect()
}

/// A worker's chunk while it records (`Cp::run_chunk`; `tune chunk_steal`): past its budget (the
/// factor times the run's mean unsplit chunk so far) with a recorder of the run idle, what it has
/// left splits once (`split`); at the end of its share it takes the next one no idle recorder took
/// (`extend`). An idle recorder's share has one too, never splitting.
pub struct Splitter {
    run: Arc<Run>,
    i: usize,
    t0: u64,
    tried: bool,
    steal: Option<Arc<Steal>>,
    /// The last share this recording covers.
    last: usize,
}

fn tsc() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}

impl Splitter {
    fn chunk(run: Arc<Run>, i: usize) -> Splitter {
        Splitter { run, i, t0: tsc(), tried: false, steal: None, last: 0 }
    }

    fn share(run: Arc<Run>, i: usize, steal: Arc<Steal>, b: usize) -> Splitter {
        Splitter { run, i, t0: tsc(), tried: true, steal: Some(steal), last: b }
    }

    /// Whether the chunk is past its budget with an idle recorder (`cmds`: commands recorded).
    #[inline]
    pub fn want(&mut self, cmds: u64) -> bool {
        if self.tried || cmds < 2 {
            return false;
        }
        let n = self.run.fin[1].load(Ordering::Relaxed);
        if n == 0 {
            return false;
        }
        let el = tsc().wrapping_sub(self.t0);
        if (el as u128) * (n as u128) * 10 <= (self.run.steal as u128) * (self.run.fin[0].load(Ordering::Relaxed) as u128) {
            return false;
        }
        self.run.idle.load(Ordering::Relaxed) > 0
    }

    /// Splits what is left from `cur` (the next command, not recorded) to `to` among this
    /// recording and up to `MAX_STOLEN` idle recorders (`st`: the state at `cur`): the end of
    /// this recording's own share, or None (too little left; tried once a chunk).
    pub fn split(&mut self, st: ChunkState, cur: u64, to: u64, cmds: u64, compute: bool) -> Option<u64> {
        self.tried = true;
        let ends = super::cp::chunk_command_ends(cur, to, compute);
        let el = tsc().wrapping_sub(self.t0);
        let rest = el / cmds.max(1) * ends.len() as u64;
        let hz = super::threadcpu::tsc_hz();
        let (min_rest, min_share) = ((hz * 150e-6) as u64, (hz * 60e-6) as u64);
        let idle = self.run.idle.load(Ordering::Acquire);
        let p = idle.min(MAX_STOLEN).min((rest / min_share.max(1)).saturating_sub(1) as usize).min((ends.len() / 2).saturating_sub(1));
        let starts = share_starts(&ends, p);
        if rest < min_rest || starts.is_empty() {
            STEAL[10].fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let mut shares = Vec::with_capacity(starts.len() + 1);
        shares.push(Share { from: cur, to: starts[0], state: Mutex::new(None) });
        let mut st = st;
        let mut at = cur;
        for (j, &s) in starts.iter().enumerate() {
            super::cp::walk_chunk_state(&mut st, at, s);
            at = s;
            let end = starts.get(j + 1).copied().unwrap_or(to);
            shares.push(Share { from: s, to: end, state: Mutex::new(Some(Box::new(st.clone()))) });
        }
        let steal = Arc::new(Steal::new(self.t0, shares));
        if self.run.steals[self.i].set(steal.clone()).is_err() {
            return None;
        }
        self.steal = Some(steal);
        self.last = 0;
        STEAL[0].fetch_add(1, Ordering::Relaxed);
        STEAL[1].fetch_add(starts.len() as u64, Ordering::Relaxed);
        self.run.steal_notify();
        Some(starts[0])
    }

    /// At the end of this recording's shares: the next share's end when no idle recorder took
    /// it (merged into this recording), else None.
    pub fn extend(&mut self) -> Option<u64> {
        let s = self.steal.as_ref()?;
        let nx = self.last + 1;
        if nx < s.shares.len() && s.claim[nx].compare_exchange(SHARE_OPEN, SHARE_MERGED, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            self.last = nx;
            s.shares[nx].state.lock().take();
            STEAL[3].fetch_add(1, Ordering::Relaxed);
            return Some(s.shares[nx].to);
        }
        None
    }
}

/// Chunk steals (`tune chunk_steal`): [0 chunks split, 1 shares split off, 2 shares idle
/// recorders took, 3 shares merged back into the recording before, 4 TSC cycles the idle
/// recorders recorded, 5 the split chunks' recording summed (one recorder's length), 6 their
/// wall time (start to the last share's end), 7 the most of 5, 8 the most of 6, 9 split chunks
/// dropped (`STEAL_DROP`), 10 splits refused (too little left), 11 split chunks posted].
pub static STEAL: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

/// Run ids (`Run::id`; 0: none).
static RUN_IDS: AtomicU64 = AtomicU64::new(1);

/// A new id in the runs' space (`Run::id`): a stretch's share of front end 2's uploads
/// (`Cp::past_wait_start`, `tune held_runs`).
pub fn new_run_id() -> u64 {
    RUN_IDS.fetch_add(1, Ordering::Relaxed)
}

impl Run {
    /// The run of `chunks` ([start state, first packet, end]).
    pub fn new(chunks: Vec<(Box<ChunkState>, u64, u64)>) -> Run {
        let n = chunks.len();
        let turn_mode = super::tune::turn_wake().min(2) as u8;
        let m = if turn_mode != 0 { n } else { 0 };
        let commit_mode = super::tune::turn_commit().min(2) as u8;
        if commit_mode != 0 {
            COMMIT[0].fetch_add(1, Ordering::Relaxed);
        }
        Run {
            chunks: chunks.into_iter().map(|(s, a, b)| (Mutex::new(Some(s)), a, b)).collect(),
            next: AtomicUsize::new(0),
            turn: AtomicUsize::new(0),
            posted: AtomicUsize::new(0),
            results: Mutex::new((0..n).map(|_| None).collect()),
            cancelled: AtomicBool::new(false),
            active: AtomicUsize::new(0),
            lock: Mutex::new(()),
            cv: Condvar::new(),
            born: std::time::Instant::now(),
            timed: false,
            fe2_view: super::fe2::NO_VIEW,
            id: RUN_IDS.fetch_add(1, Ordering::Relaxed),
            passed_waits: std::sync::Arc::from(Vec::new()),
            cp_writes: std::sync::Arc::from(Vec::new()),
            x3_own: None,
            guard: 0,
            guard_would: AtomicU64::new(0),
            l3: false,
            label: 0,
            labels: Mutex::new(Vec::new()),
            hs_seg: 0,
            held: false,
            part_base: 0,
            held_writes: Arc::new(super::ranges::Ranges::new()),
            held_keys: Arc::new(std::collections::HashMap::new()),
            recorded: (0..n).map(|_| AtomicBool::new(false)).collect(),
            waiting: (0..if super::tune::seam_resume() == 4 { n } else { 0 }).map(|_| AtomicBool::new(false)).collect(),
            turn_mode,
            words: (0..m).map(|_| AtomicU32::new(0)).collect(),
            rec_end: (0..m).map(|_| AtomicU64::new(0)).collect(),
            turn_at: (0..m).map(|_| AtomicU64::new(0)).collect(),
            by_main: (0..m).map(|_| AtomicBool::new(false)).collect(),
            cen_end: AtomicU64::new(0),
            cen_wk: AtomicU64::new(0),
            main_end: AtomicU64::new(0),
            gated: 0,
            prior: std::sync::OnceLock::new(),
            prev: 0,
            ev: None,
            expect: Box::new([]),
            steal: 0,
            steals: (0..n).map(|_| std::sync::OnceLock::new()).collect(),
            idle: AtomicUsize::new(0),
            recording: AtomicUsize::new(n),
            fin: [AtomicU64::new(0), AtomicU64::new(0)],
            steal_lock: Mutex::new(()),
            steal_cv: Condvar::new(),
            commit_mode,
            th: super::tune::cp_phases() == 2,
            th_first_rec: AtomicU64::new(u64::MAX),
            th_first_commit: AtomicU64::new(u64::MAX),
            th_last_commit: AtomicU64::new(0),
            th_maxrec: AtomicU64::new(0),
            th_cmds: AtomicU64::new(0),
            th_collect: AtomicU64::new(0),
            th_park: (0..if commit_mode != 0 && super::tune::cp_phases() == 2 { n } else { 0 }).map(|_| AtomicU64::new(0)).collect(),
            parked: Mutex::new(if commit_mode != 0 { (0..n).map(|_| None).collect() } else { Vec::new() }),
            ord_next: AtomicUsize::new(0),
            ord_floor: AtomicU64::new(0),
            first_seq: (0..if commit_mode == 2 { n } else { 0 }).map(|_| AtomicU64::new(0)).collect(),
            inst_give: AtomicU64::new(0),
            inst_first: AtomicU64::new(u64::MAX),
            inst_late: AtomicU64::new(0),
            inst_turn: (0..m).map(|_| AtomicU64::new(0)).collect(),
            inst_notify: AtomicU64::new(0),
        }
    }

    /// `tune turn_commit` as the run started.
    pub fn commit_mode(&self) -> u8 {
        self.commit_mode
    }

    /// Chunk `c`'s packed batches, parked by the worker that recorded it, pushed in order by the
    /// thread that holds the turn (`tune turn_commit`: the one committer): every parked chunk that is
    /// next in order and has its turn, one after another with no wake-up between them. `main`:
    /// the main command processor's grant. Called wherever the turn moved (`grant`, `commit`,
    /// `segment_post`) and after each `park`; insert and drain share one lock, so a turn raised by
    /// another thread is either seen by the drain here or the raiser's drain finds the entry.
    fn drain(&self, main: bool) {
        let mut g = self.parked.lock();
        self.drain_locked(&mut g, main);
    }

    /// `drain` with the parked set's lock already held (`park`, and the old path's post in
    /// `commit` and `segment_post`): the entry or the post and its drain are one step, so the
    /// mode 2 watchdog (`lost_commit`) never sees a granted chunk parked between them.
    fn drain_locked(&self, g: &mut parking_lot::MutexGuard<'_, Vec<Option<Parked>>>, main: bool) {
        loop {
            // (The turn passes chunk c only after chunk c - 1 is posted, or by main's grant of c,
            // which follows its collect of c - 1: so `posted` is the next chunk to push.)
            let c = self.posted.load(Ordering::Acquire);
            if c >= self.chunks.len() || self.turn.load(Ordering::Acquire) <= c {
                break;
            }
            let Some(p) = g.get_mut(c).and_then(|x| x.take()) else { break };
            let mut th = ThHold::begin(self, if self.th { (self.born.elapsed().as_nanos() as u64).saturating_sub(self.th_park.get(c).map_or(0, |x| x.load(Ordering::Relaxed))) } else { 0 });
            if self.commit_mode == 2 {
                self.order_pre(c);
            }
            let t = std::time::Instant::now();
            let thm = th_mark();
            let (first, last) = super::exec::push_packed(p.packed);
            th_batch(thm);
            COMMIT[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            COMMIT[if main { 2 } else { 3 }].fetch_add(1, Ordering::Relaxed);
            if self.commit_mode == 2 {
                self.order_post(c, first, last);
            }
            let stopped = p.stopped;
            self.results.lock()[c] = Some(Done { stopped, state: p.pre.state, last, why: p.pre.why, costs: p.pre.costs, writes: p.pre.writes, held: None, worker: 0 });
            self.posted.store(c + 1, Ordering::Release);
            let thw = th_t();
            if !(stopped.is_none() && self.pass_turn(c + 2, false)) {
                self.notify();
            }
            th_add(TH_WAKE, thw);
            th.finish();
            if stopped.is_some() {
                break;
            }
        }
    }

    /// Chunk `i` recorded and packed (`tune turn_commit`): parked for its push; the thread that
    /// parks it pushes what is next in order if the turn allows. A run cancelled before its turn
    /// drops it (as `commit` discards a chunk not granted).
    fn park(&self, i: usize, p: Parked) {
        let mut g = self.parked.lock();
        if self.cancelled.load(Ordering::SeqCst) && self.turn.load(Ordering::Acquire) <= i {
            drop(g);
            super::exec::drop_packed(p.packed);
            COMMIT[10].fetch_add(1, Ordering::Relaxed);
            return;
        }
        COMMIT[1].fetch_add(1, Ordering::Relaxed);
        if let Some(x) = self.th_park.get(i) {
            x.store(self.born.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        g[i] = Some(p);
        self.drain_locked(&mut g, false);
    }

    /// Mode 2: one order fault (`FAULT_KINDS`), counted, the first 32 logged.
    fn fault(&self, kind: usize, c: usize, first: u64, last: u64) {
        ORDER_FAULTS[kind].fetch_add(1, Ordering::Relaxed);
        if FAULT_LOGGED.fetch_add(1, Ordering::Relaxed) < 32 {
            crate::warn!(
                "gpu: turn_commit order fault: {}: run {} chunk {c} of {}, posted {}, turn {}, seq {first}..{last}, floor {}",
                FAULT_KINDS[kind],
                self.id,
                self.chunks.len(),
                self.posted.load(Ordering::Acquire),
                self.turn.load(Ordering::Acquire),
                self.ord_floor.load(Ordering::Relaxed)
            );
        }
    }

    /// Mode 2, before chunk `c` is pushed or posted: its index is the next expected (a counter of
    /// its own, not `posted`) and its turn came.
    fn order_pre(&self, c: usize) {
        if self.ord_next.load(Ordering::Relaxed) != c {
            self.fault(0, c, 0, 0);
        }
        if self.turn.load(Ordering::Acquire) <= c {
            self.fault(2, c, 0, 0);
        }
    }

    /// Mode 2, chunk `c` pushed (`first`, `last`: its batches' sequences; for a chunk that submitted
    /// itself, the last only in both): above everything before it in program order.
    fn order_post(&self, c: usize, first: Option<u64>, last: Option<u64>) {
        if let Some(f) = first {
            if f <= self.ord_floor.load(Ordering::Relaxed) {
                self.fault(1, c, f, last.unwrap_or(f));
            }
            self.first_seq[c].store(f, Ordering::Relaxed);
        }
        if let Some(l) = last {
            self.ord_floor.fetch_max(l, Ordering::Relaxed);
        }
        self.ord_next.store(c + 1, Ordering::Relaxed);
    }

    /// Mode 2, a chunk that submitted itself (`commit`, `segment_post`) is about to post.
    fn order_old(&self, c: usize, last: Option<u64>) {
        self.order_pre(c);
        self.order_post(c, last, last);
    }

    /// Mode 2: the main command processor's last submitted sequence at the grant of chunk `i`: the
    /// chunk's batches come after it, and it is not pushed before.
    pub fn note_main_seq(&self, i: usize, seq: u64) {
        if self.commit_mode != 2 {
            return;
        }
        self.ord_floor.fetch_max(seq, Ordering::Relaxed);
        if self.posted.load(Ordering::Acquire) > i {
            let f = self.first_seq.get(i).map_or(0, |x| x.load(Ordering::Relaxed));
            if f != 0 && f <= seq {
                self.fault(3, i, f, seq);
            }
        }
    }

    /// Main resumed after the run's last chunk: its wait from the slowest chunk's recording end
    /// (the run census's figure, without the census).
    pub fn note_crit(&self) {
        let end = self.cen_end.load(Ordering::Relaxed);
        if end != 0 {
            let now = self.born.elapsed().as_nanos() as u64;
            CRIT_NS.fetch_add(now.saturating_sub(end), Ordering::Relaxed);
            CRIT_RUNS.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Mode 2, at the run's last collect: nothing may be left parked (a lost commit).
    pub fn check_empty(&self) {
        let left: Vec<(usize, Parked)> = self.parked.lock().iter_mut().enumerate().filter_map(|(i, x)| x.take().map(|p| (i, p))).collect();
        for (i, p) in left {
            self.fault(4, i, 0, 0);
            super::exec::drop_packed(p.packed);
        }
    }

    /// Mode 2, in `collect`'s wait: a granted chunk still parked (nobody pushes it).
    fn lost_commit(&self) -> bool {
        let posted = self.posted.load(Ordering::Acquire);
        // (A try: the pusher holds the lock while it pushes, and `collect` holds `self.lock`, which
        // its wake needs.)
        posted < self.chunks.len() && self.turn.load(Ordering::Acquire) > posted && self.parked.try_lock().is_some_and(|g| g.get(posted).is_some_and(|x| x.is_some()))
    }

    /// Wakes the recorders waiting in the run for a share or for their share's turn (`tune
    /// chunk_steal`).
    fn steal_notify(&self) {
        let _g = self.steal_lock.lock();
        self.steal_cv.notify_all();
    }

    /// Waits until `ready` holds (a share's turn; `tune chunk_steal`).
    fn steal_wait(&self, ready: impl Fn() -> bool) {
        if ready() {
            return;
        }
        let mut spins = 0;
        let limit = super::tune::par_spins();
        while spins < limit && !ready() {
            std::hint::spin_loop();
            spins += 1;
        }
        let mut g = self.steal_lock.lock();
        while !ready() {
            let _ = self.steal_cv.wait_for(&mut g, std::time::Duration::from_millis(5));
        }
    }

    /// A share of a chunk's split no recorder has taken, claimed for this one: (chunk, split,
    /// share).
    fn take_share(&self) -> Option<(usize, Arc<Steal>, usize)> {
        for (i, slot) in self.steals.iter().enumerate() {
            let Some(s) = slot.get() else { continue };
            if s.abandoned.load(Ordering::Acquire) {
                continue;
            }
            for b in 1..s.shares.len() {
                if s.claim[b].compare_exchange(SHARE_OPEN, SHARE_TAKEN, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                    return Some((i, s.clone(), b));
                }
            }
        }
        None
    }

    fn has_open_share(&self) -> bool {
        self.steals.iter().filter_map(|x| x.get()).any(|s| !s.abandoned.load(Ordering::Acquire) && s.claim.iter().any(|c| c.load(Ordering::Acquire) == SHARE_OPEN))
    }

    /// A gated run's `prior` (`Cp::past_settle`, `Cp::par_plan`'s census): once, before any turn.
    pub fn set_prior(&self, writes: Arc<super::ranges::Ranges>, keys: Arc<std::collections::HashSet<super::images::ImageKey>>) {
        let _ = self.prior.set((writes, keys));
    }

    /// The run census's end of the run, at main's resume after its last chunk
    /// (`runcensus::run_end`).
    pub fn census_end(&self) {
        let end = self.cen_end.load(Ordering::Relaxed);
        let now = self.born.elapsed().as_nanos() as u64;
        super::runcensus::run_end(self.chunks.len(), (end != 0).then(|| now.saturating_sub(end)));
        super::runcensus::note_main_part(self.main_end.load(Ordering::Relaxed), end);
    }

    /// Main's own part of the run ended (its first collect; `DS_RUN_CENSUS`).
    pub fn census_main_end(&self) {
        let now = self.born.elapsed().as_nanos() as u64;
        let _ = self.main_end.compare_exchange(0, now.max(1), Ordering::Relaxed, Ordering::Relaxed);
    }

    /// Waits for chunk `i` of a held run to be recorded (`Run::held`): it and how long the
    /// wait took (ns).
    pub fn collect_held(&self, i: usize) -> (Done, u64) {
        let ready = || self.recorded[i].load(Ordering::Acquire);
        let ns = if ready() {
            0
        } else {
            let t = std::time::Instant::now();
            let mut spins = 0;
            let limit = super::tune::par_spins();
            while spins < limit && !ready() {
                std::hint::spin_loop();
                spins += 1;
            }
            let mut g = self.lock.lock();
            let mut logged = false;
            self.inst_block();
            while !ready() {
                let timed = self.cv.wait_for(&mut g, std::time::Duration::from_secs(3)).timed_out();
                self.inst_woke(timed);
                if timed && !logged && !ready() {
                    logged = true;
                    crate::warn!("gpu: waiting > 3 s for chunk {i} of a held run of {} chunks: taken {}, workers on it {}, cancelled {}", self.chunks.len(), self.next.load(Ordering::Acquire), self.active.load(Ordering::Acquire), self.cancelled.load(Ordering::Acquire));
                }
            }
            t.elapsed().as_nanos() as u64
        };
        WAIT_NS.fetch_add(ns, Ordering::Relaxed);
        let d = self.results.lock()[i].take().expect("held chunk collected twice");
        (d, ns)
    }

    fn notify(&self) {
        let _g = self.lock.lock();
        if crate::ginst::on4() {
            self.inst_notify.store(crate::ginst::tsc().max(1), Ordering::Relaxed);
        }
        self.cv.notify_all();
    }

    /// (`tune gate_inst` bit 4.) About to block on `cv` holding `lock`: forgets an older notify.
    #[inline]
    fn inst_block(&self) {
        if crate::ginst::on4() {
            self.inst_notify.store(0, Ordering::Relaxed);
        }
    }

    /// (`tune gate_inst` bit 4.) The wait on `cv` returned (`timed`: by its timeout): the time from
    /// the notify that woke it.
    #[inline]
    fn inst_woke(&self, timed: bool) {
        if crate::ginst::on4() {
            let t = self.inst_notify.swap(0, Ordering::Relaxed);
            if !timed {
                crate::ginst::wake_lat(3, t);
            }
        }
    }

    /// Waits until `ready` holds (spinning briefly first: the chunks of a run
    /// are handed over within microseconds of each other); how long (ns).
    fn wait_until(&self, ready: impl Fn() -> bool) -> u64 {
        if ready() {
            return 0;
        }
        let t = std::time::Instant::now();
        let mut spins = 0;
        let limit = super::tune::par_spins();
        while spins < limit && !ready() {
            std::hint::spin_loop();
            spins += 1;
        }
        if !ready() {
            TURNQ[1].fetch_add(1, Ordering::Relaxed);
            let mut g = self.lock.lock();
            self.inst_block();
            while !ready() {
                self.cv.wait(&mut g);
                self.inst_woke(false);
                if !ready() {
                    TURNQ[5].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        t.elapsed().as_nanos() as u64
    }

    /// The turn moves to `upto` (all chunks below it may submit); at turn mode 1 and 2 wakes
    /// exactly the chunks it frees, and always main's collect. True if it moved the turn.
    fn pass_turn(&self, upto: usize, by_main: bool) -> bool {
        let old = self.turn.fetch_max(upto, Ordering::AcqRel);
        if old >= upto {
            return false;
        }
        if self.turn_mode != 0 {
            let at = self.born.elapsed().as_nanos() as u64;
            for j in old..upto.min(self.chunks.len()) {
                self.turn_at[j].store(at, Ordering::Relaxed);
                self.by_main[j].store(by_main, Ordering::Relaxed);
                // (The turn first, then the word, then the wake: a waiter tests the turn, then
                // the kernel compares the word, so no wake is lost.)
                self.words[j].store(1, Ordering::Release);
                if crate::ginst::on4() {
                    self.inst_turn[j].store(crate::ginst::tsc().max(1), Ordering::Relaxed);
                }
                unsafe { windows_sys::Win32::System::Threading::WakeByAddressSingle(self.words[j].as_ptr() as *const core::ffi::c_void) };
            }
        }
        self.notify();
        true
    }

    /// Turn mode 1 and 2: waits on chunk `i`'s own word until `ready` holds (a 100 ms cap per
    /// sleep, counted: a safety net, not a mechanism).
    fn wait_turn(&self, i: usize, ready: impl Fn() -> bool) {
        let word = &self.words[i];
        let addr = word.as_ptr() as *const core::ffi::c_void;
        let mut slept = false;
        loop {
            if ready() {
                break;
            }
            match word.load(Ordering::Acquire) {
                2 => {
                    // The previous chunk's commit started: its end gives the turn at once.
                    let t = std::time::Instant::now();
                    let mut hit = false;
                    loop {
                        if ready() {
                            hit = true;
                            break;
                        }
                        for _ in 0..32 {
                            std::hint::spin_loop();
                        }
                        if t.elapsed() > std::time::Duration::from_micros(100) {
                            break;
                        }
                    }
                    TURNQ[9].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    if hit {
                        TURNQ[8].fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                    // (Fails if the turn came meanwhile: the next test sees it.)
                    let _ = word.compare_exchange(2, 0, Ordering::AcqRel, Ordering::Acquire);
                }
                0 => {
                    slept = true;
                    let zero = 0u32;
                    let ok = crate::thread::wait_on_address(addr, &zero as *const u32 as *const core::ffi::c_void, 4, 100);
                    // (`tune gate_inst` bit 4: the time from the wake that ended this sleep.)
                    if crate::ginst::on4() {
                        let t = self.inst_turn[i].swap(0, Ordering::Relaxed);
                        if ok != 0 {
                            crate::ginst::wake_lat(2, t);
                        }
                    }
                    if ok == 0 && !ready() {
                        TURNQ[10].fetch_add(1, Ordering::Relaxed);
                    }
                }
                _ => {}
            }
            if !ready() {
                TURNQ[5].fetch_add(1, Ordering::Relaxed);
            }
        }
        if slept {
            TURNQ[1].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Chunk `i` may submit (the main command processor's work before it went
    /// to the GPU).
    pub fn grant(&self, i: usize) {
        self.pass_turn(i + 1, true);
        // (`tune turn_commit`: main holds the turn here and pushes what is recorded already. It
        // takes the lock, not a try: a try that fails while the holder decided to stop loses the
        // commit; the wait lasts at most the pushes main would wait for in `collect` anyway.)
        if self.commit_mode != 0 {
            self.drain(true);
        }
    }

    /// Waits for chunk `i` to be posted: it and how long the wait took (ns).
    /// (A wait of more than 3 s logs the run's state once: a run that cannot
    /// go on.)
    pub fn collect(&self, i: usize) -> (Done, u64) {
        let ready = || self.posted.load(Ordering::Acquire) > i;
        let ns = if ready() {
            0
        } else {
            let t = std::time::Instant::now();
            let t_wait = t;
            let mut spins = 0;
            let limit = super::tune::par_spins();
            while spins < limit && !ready() {
                std::hint::spin_loop();
                spins += 1;
            }
            let mut g = self.lock.lock();
            let mut logged = false;
            self.inst_block();
            // (Mode 2: a short wait, to find a granted chunk nobody pushes within 10 ms.)
            let slice = std::time::Duration::from_millis(if self.commit_mode == 2 { 10 } else { 3000 });
            while !ready() {
                let timed = self.cv.wait_for(&mut g, slice).timed_out();
                self.inst_woke(timed);
                if timed && !logged && !ready() {
                    if self.commit_mode == 2 && self.lost_commit() {
                        self.fault(4, self.posted.load(Ordering::Acquire), 0, 0);
                        // (Recovers it: the drain's wake takes `self.lock`.)
                        parking_lot::MutexGuard::unlocked(&mut g, || self.drain(true));
                        continue;
                    }
                    if self.commit_mode == 2 && t_wait.elapsed() < std::time::Duration::from_secs(3) {
                        continue;
                    }
                    logged = true;
                    // (`tune run_cross` 3: a run across level 3's markers that hangs turns it off.)
                    if self.x3_own.is_some() {
                        super::cp::x3_trip();
                    }
                    crate::warn!(
                        "gpu: waiting > 3 s for chunk {i} of a parallel run of {} chunks: posted {}, turn {}, taken {}, workers on it {}, cancelled {}{}",
                        self.chunks.len(),
                        self.posted.load(Ordering::Acquire),
                        self.turn.load(Ordering::Acquire),
                        self.next.load(Ordering::Acquire),
                        self.active.load(Ordering::Acquire),
                        self.cancelled.load(Ordering::Acquire),
                        if self.commit_mode != 0 { format!(", parked {}, turn_commit {}", self.parked.try_lock().map_or(0, |p| p.iter().filter(|x| x.is_some()).count()), self.commit_mode) } else { String::new() }
                    );
                }
            }
            t.elapsed().as_nanos() as u64
        };
        WAIT_NS.fetch_add(ns, Ordering::Relaxed);
        if self.th {
            self.th_collect.fetch_add(ns, Ordering::Relaxed);
        }
        let d = self.results.lock()[i].take().expect("parallel chunk posted twice");
        (d, ns)
    }

    /// Abandons the run: chunks not yet submitted are dropped by their
    /// workers; returns once every worker left it.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        for w in self.words.iter() {
            w.store(1, Ordering::Release);
            unsafe { windows_sys::Win32::System::Threading::WakeByAddressAll(w.as_ptr() as *const core::ffi::c_void) };
        }
        self.notify();
        if self.steal != 0 {
            self.steal_notify();
        }
        // (`tune turn_commit`: the chunks parked that have no turn are dropped; those below the turn
        // are pushed by the thread that gave it, which this waits for.)
        if self.commit_mode != 0 {
            // (The turn read under the lock: a raiser's drain holds it from its raise to its pushes.)
            let mut g = self.parked.lock();
            let turn = self.turn.load(Ordering::SeqCst);
            let gone: Vec<Parked> = g.iter_mut().enumerate().filter(|(i, _)| *i >= turn).filter_map(|(_, x)| x.take()).collect();
            drop(g);
            for p in gone {
                super::exec::drop_packed(p.packed);
                COMMIT[10].fetch_add(1, Ordering::Relaxed);
            }
        }
        let t = std::time::Instant::now();
        let mut logged = false;
        while self.active.load(Ordering::SeqCst) != 0 {
            let mut g = self.lock.lock();
            if self.active.load(Ordering::SeqCst) == 0 {
                break;
            }
            let _ = self.cv.wait_for(&mut g, std::time::Duration::from_millis(100));
            if !logged && t.elapsed() > std::time::Duration::from_secs(3) {
                logged = true;
                crate::warn!("gpu: a cancelled run waits > 3 s for its workers to leave ({} on it, posted {} of {}, turn {}, taken {})", self.active.load(Ordering::Acquire), self.posted.load(Ordering::Acquire), self.chunks.len(), self.turn.load(Ordering::Acquire), self.next.load(Ordering::Acquire));
            }
        }
        // (Every worker left: whatever is still parked has no one to push it. Mode 2 calls it a lost commit.)
        if self.commit_mode != 0 {
            let left: Vec<(usize, Parked)> = self.parked.lock().iter_mut().enumerate().filter_map(|(i, x)| x.take().map(|p| (i, p))).collect();
            for (i, p) in left {
                if self.commit_mode == 2 {
                    self.fault(4, i, 0, 0);
                }
                super::exec::drop_packed(p.packed);
            }
        }
    }

    fn leave(&self) {
        if self.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.notify();
        }
    }
}

pub struct Worker {
    /// Its index in its pool (`Pool::get`).
    idx: usize,
    /// The command processor it records chunks with (its own executor).
    cp: Mutex<Cp>,
    /// Runs given it, taken in order, and whether there is one (what a
    /// spinning worker looks at).
    job: Mutex<std::collections::VecDeque<Arc<Run>>>,
    has_job: AtomicBool,
    /// Its pool's wake word (`Pool::wake`): an idle worker sleeps on it.
    wake: Arc<AtomicU64>,
    /// `tune pipe_runs`: the run of its last commit and when it ended (`pipe_now`): the gap to its
    /// first chunk of the run after it (`Run::prev`).
    last_run: AtomicU64,
    last_end: AtomicU64,
}

/// Statistics: runs split, chunks handed to workers, chunks that stopped,
/// commands per chunk..., main command processor's waits for workers (ns),
/// workers' waits for their chunks' turns (ns).
pub static RUNS: AtomicU64 = AtomicU64::new(0);
pub static CHUNKS: AtomicU64 = AtomicU64::new(0);
pub static STOPS: AtomicU64 = AtomicU64::new(0);
pub static COMMANDS: AtomicU64 = AtomicU64::new(0);
pub static WAIT_NS: AtomicU64 = AtomicU64::new(0);
pub static TURN_NS: AtomicU64 = AtomicU64::new(0);
/// Workers' time per phase (ns): from the run's planning to their first
/// chunk of it (per worker and run), setting a chunk's state up, recording
/// it, closing its batch, submitting and posting it; and the count of first
/// chunks.
static PHASE_NS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static STARTS: AtomicU64 = AtomicU64::new(0);

/// `PHASE_NS[k]` per chunk in us (`exec::cold_chunk_line`).
pub(super) fn phase_us(k: usize) -> f64 {
    PHASE_NS[k].load(Ordering::Relaxed) as f64 / CHUNKS.load(Ordering::Relaxed).max(1) as f64 / 1e3
}
pub static CANCELLED: AtomicU64 = AtomicU64::new(0);
/// The workers' idle census ([graphics, compute] x [wake-ups from their idle
/// sleep, of them finding no run (the pool's word wakes every idle worker),
/// their own cycles in runs, of them waiting for chunks' turns]; the cycles
/// with `DS_IDLE_CENSUS=1`), and the kinds' thread cycles and the flip count at
/// the window's start (`reset_stats`).
static IDLE: [[AtomicU64; 4]; 2] = [const { [const { AtomicU64::new(0) }; 4] }; 2];
static IDLE_BASE: Mutex<([u64; 2], u64)> = Mutex::new(([0; 2], 0));
static STOP_WHY: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());
/// Chunks' turn waits (`tune turn_wake`): [0 waits, 1 of them slept, 2 ns from the turn given to
/// running, 3 ns waiting for main's part or grant, 4 ns while an earlier chunk was still recording,
/// 5 futile wake-ups, 6 ns preparing the result before the turn, 7 pre-wakes, 8 pre-wake spins that
/// hit, 9 ns spun, 10 capped (100 ms) waits, 11 ns of chain (commits and wakes)]. Lag and the
/// split are counted at modes 1 and 2 only.
static TURNQ: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
/// One committer (`tune turn_commit`): [0 runs planned under it, 1 chunks parked, 2 pushed by the
/// main command processor, 3 pushed by a worker, 4 ns pushing, 5 old path: failed, 6 split, 7 gated,
/// 8 across events, 9 refused by the pack, 10 dropped at a cancel, 11 stops for no batch slot with
/// batches parked, 12 flips at the reset, 13 to 15 unused].
pub(super) static COMMIT: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
/// Turn hold instrument (`tune cp_phases` 2, test only; cumulative, ns except counts): [0 chunks, 1 recording, 2 wait for turn,
/// 3 hold, 4 seq, 5 lock, 6 batch, 7 wb, 8 lbl, 9 push, 10 wake, 11 other, 12 runs, 13 first recorded, 14 first commit, 15 last
/// commit (all from the run's plan), 16 main's collect, 17 commands, 18 chunks in the runs, 19 longest chunk recording].
pub(super) const TH_N: usize = 20;
pub(super) static TH: [AtomicU64; TH_N] = [const { AtomicU64::new(0) }; TH_N];
/// The window's baseline for the status line: the TH counters and the flip count at the last print.
static TH_BASE: Mutex<[u64; TH_N + 1]> = Mutex::new([0; TH_N + 1]);
/// Pieces of a hold (`th_ns`): seq, lock, batch, wb, lbl, push, wake.
pub(super) const TH_SEQ: usize = 0;
pub(super) const TH_LOCK: usize = 1;
pub(super) const TH_BATCH: usize = 2;
pub(super) const TH_WB: usize = 3;
pub(super) const TH_LBL: usize = 4;
pub(super) const TH_PUSH: usize = 5;
pub(super) const TH_WAKE: usize = 6;
thread_local! {
    /// This thread holds a chunk's turn and the instrument is on.
    static TH_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static TH_ACC: std::cell::Cell<[u64; 7]> = const { std::cell::Cell::new([0; 7]) };
    static TH_WAIT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}
/// A clock read only while this thread holds a turn with the instrument on (else one load and a branch).
#[inline]
pub(super) fn th_t() -> Option<std::time::Instant> {
    if TH_ON.with(|c| c.get()) { Some(std::time::Instant::now()) } else { None }
}
/// Adds `ns` to piece `k` of the hold.
#[inline]
pub(super) fn th_ns(k: usize, ns: u64) {
    TH_ACC.with(|a| {
        let mut v = a.get();
        v[k] += ns;
        a.set(v);
    });
}
/// Adds the time since `t` to piece `k`; the ns (0 when off).
#[inline]
pub(super) fn th_add(k: usize, t: Option<std::time::Instant>) -> u64 {
    match t {
        Some(t) => {
            let ns = t.elapsed().as_nanos() as u64;
            th_ns(k, ns);
            ns
        }
        None => 0,
    }
}
/// Start of a span whose own work is the "batch" piece: what the pieces timed inside it do not cover.
#[inline]
pub(super) fn th_mark() -> Option<(std::time::Instant, [u64; 7])> {
    if TH_ON.with(|c| c.get()) { Some((std::time::Instant::now(), TH_ACC.with(|a| a.get()))) } else { None }
}
#[inline]
pub(super) fn th_batch(m: Option<(std::time::Instant, [u64; 7])>) {
    if let Some((t, a0)) = m {
        let a1 = TH_ACC.with(|a| a.get());
        let inner: u64 = [TH_SEQ, TH_LOCK, TH_WB, TH_PUSH].iter().map(|&k| a1[k] - a0[k]).sum();
        th_ns(TH_BATCH, (t.elapsed().as_nanos() as u64).saturating_sub(inner));
    }
}
/// One chunk's hold of the turn, from taking it to passing it (`finish`; also on drop).
struct ThHold<'a> {
    run: &'a Run,
    t: Option<std::time::Instant>,
    wait: u64,
}
impl<'a> ThHold<'a> {
    fn begin(run: &'a Run, wait: u64) -> ThHold<'a> {
        let on = run.th && !TH_ON.with(|c| c.get());
        if on {
            TH_ON.with(|c| c.set(true));
            TH_ACC.with(|a| a.set([0; 7]));
        }
        ThHold { run, t: on.then(std::time::Instant::now), wait }
    }
    fn discard(&mut self) {
        if self.t.take().is_some() {
            TH_ON.with(|c| c.set(false));
        }
    }
    fn finish(&mut self) {
        let Some(t) = self.t.take() else { return };
        let hold = t.elapsed().as_nanos() as u64;
        let a = TH_ACC.with(|a| a.get());
        TH_ON.with(|c| c.set(false));
        let other = hold.saturating_sub(a.iter().sum());
        TH[0].fetch_add(1, Ordering::Relaxed);
        TH[2].fetch_add(self.wait, Ordering::Relaxed);
        TH[3].fetch_add(hold, Ordering::Relaxed);
        for k in 0..7 {
            TH[4 + k].fetch_add(a[k], Ordering::Relaxed);
        }
        TH[11].fetch_add(other, Ordering::Relaxed);
        let at = self.run.born.elapsed().as_nanos() as u64;
        self.run.th_first_commit.fetch_min(at, Ordering::Relaxed);
        self.run.th_last_commit.fetch_max(at, Ordering::Relaxed);
    }
}
impl Drop for ThHold<'_> {
    fn drop(&mut self) {
        self.finish();
    }
}
impl Drop for Run {
    fn drop(&mut self) {
        let first = self.th_first_commit.load(Ordering::Relaxed);
        if !self.th || first == u64::MAX {
            return;
        }
        let fr = self.th_first_rec.load(Ordering::Relaxed);
        TH[12].fetch_add(1, Ordering::Relaxed);
        TH[13].fetch_add(if fr == u64::MAX { 0 } else { fr }, Ordering::Relaxed);
        TH[14].fetch_add(first, Ordering::Relaxed);
        TH[15].fetch_add(self.th_last_commit.load(Ordering::Relaxed), Ordering::Relaxed);
        TH[16].fetch_add(self.th_collect.load(Ordering::Relaxed), Ordering::Relaxed);
        TH[17].fetch_add(self.th_cmds.load(Ordering::Relaxed), Ordering::Relaxed);
        TH[18].fetch_add(self.chunks.len() as u64, Ordering::Relaxed);
        TH[19].fetch_add(self.th_maxrec.load(Ordering::Relaxed), Ordering::Relaxed);
    }
}
/// The status line of the window since the last print (`tune cp_phases` 2; zeros otherwise).
fn th_line() -> String {
    let now: [u64; TH_N + 1] = std::array::from_fn(|k| if k < TH_N { TH[k].load(Ordering::Relaxed) } else { super::FRAMES.load(Ordering::Relaxed) });
    let mut b = TH_BASE.lock();
    let d: [u64; TH_N + 1] = std::array::from_fn(|k| now[k].saturating_sub(b[k]));
    *b = now;
    drop(b);
    let d = if super::tune::cp_phases() == 2 { d } else { [0; TH_N + 1] };
    let fl = d[TH_N].max(1) as f64;
    let m = |k: usize| d[k] as f64 / 1e6 / fl;
    let runs = d[12].max(1) as f64;
    format!(
        "    turn hold: chunks {} rec {:.3} wait {:.3} hold {:.3} (seq {:.3} lock {:.3} batch {:.3} wb {:.3} lbl {:.3} push {:.3} wake {:.3} other {:.3}) ms a flip | runs {} first rec {:.3} first commit {:.3} last commit {:.3} collect {:.3} ms a flip | per run: cmds {:.1} chunks {:.2} max rec {:.3} ms last commit {:.3} ms\n",
        d[0], m(1), m(2), m(3), m(4), m(5), m(6), m(7), m(8), m(9), m(10), m(11), d[12], m(13), m(14), m(15), m(16),
        d[17] as f64 / runs, d[18] as f64 / runs, d[19] as f64 / 1e6 / runs, d[15] as f64 / 1e6 / runs
    )
}
/// Order faults (`tune turn_commit` 2) by kind (`FAULT_KINDS`).
static ORDER_FAULTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const FAULT_KINDS: [&str; 5] = ["out of order", "before an earlier part", "before its turn", "before main's work", "lost commit"];
/// Faults logged this session (the first 32 are).
static FAULT_LOGGED: AtomicU64 = AtomicU64::new(0);
/// Main's wait from the slowest chunk's recording end to its resume after its last chunk (ns),
/// and the runs counted (the run census's figure, without the census).
static CRIT_NS: AtomicU64 = AtomicU64::new(0);
static CRIT_RUNS: AtomicU64 = AtomicU64::new(0);

/// Recording past runs (`tune past_runs`): [runs gone past, committed,
/// dropped, commands recorded past them, ns from going past to the stop,
/// ns waited at the stop for the chunks]; stops and drops by reason.
pub static PAST: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static PAST_STOPS: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());
static PAST_DROPS: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());

/// Pipelined next runs (`tune pipe_runs`, `Run::gated`): [0 stops "next run" seen with it on,
/// 1 runs pipelined, 2 of them settled at their first collect, 3 ns main waited there for the run
/// before, 4 of them with no wait, 5 settled at an earlier stop (the run lived on unheld), 6 gated
/// chunks committed, 7 dropped reading what the run before wrote, 8 dropped on images, 9 dropped
/// by mode 3, 10 gated runs cancelled, 11 census runs, 12 census chunks checked, 13 of them would
/// drop on reads, 14 on images, 15 census chunks dropped on notes pending at their turn].
pub static PIPE: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
/// Stops "next run" not pipelined, by why (`Cp::pipe_not`).
static PIPE_NOT: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());
/// The graphics workers' gap from their last commit of a run to their first chunk of the run
/// planned at its stop "next run": [pipelined ns, count, not pipelined ns, count].
static PIPE_GAP: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Graphics chunks' recording while `tune pipe_runs` is on: [gated ns, their commands, others'
/// ns, their commands] (the census's tracking cost).
static PIPE_REC: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A stop "next run" not pipelined (`why`).
pub fn note_pipe_not(why: &'static str) {
    let mut g = PIPE_NOT.lock();
    match g.iter_mut().find(|e| e.0 == why) {
        Some(e) => e.1 += 1,
        None => g.push((why, 1)),
    }
}

/// The runs' status line's part for pipelined next runs ("" while `tune pipe_runs` saw no stop).
pub fn pipe_part() -> String {
    let p = |i: usize| PIPE[i].load(Ordering::Relaxed);
    if p(0) == 0 {
        return String::new();
    }
    let mut not = PIPE_NOT.lock().clone();
    not.sort_by(|a, b| b.1.cmp(&a.1));
    let not: Vec<String> = not.iter().map(|(w, n)| format!("{w} {n}")).collect();
    let g = |i: usize| PIPE_GAP[i].load(Ordering::Relaxed);
    let r = |i: usize| PIPE_REC[i].load(Ordering::Relaxed);
    let per = |ns: u64, n: u64| if n == 0 { 0.0 } else { ns as f64 / 1e3 / n as f64 };
    let (gap_on, gap_off) = (per(g(0), g(1)), per(g(2), g(3)));
    let (rec_on, rec_off) = (per(r(0), r(1)), per(r(2), r(3)));
    let flips = super::FRAMES.load(Ordering::Relaxed).saturating_sub(IDLE_BASE.lock().1).max(1) as f64;
    // (An estimate: the gap pipelining took off each pipelined run, against the gap at the stops
    // not pipelined in the same window.)
    let saved = if g(1) > 0 && g(3) > 0 { (gap_off - gap_on) * p(1) as f64 / flips } else { 0.0 };
    format!(
        "; pipelined next runs (`tune pipe_runs` {}): {} stops \"next run\", {} pipelined (not: {}), settled at their first collect {} ({:.0} us waited there for the run before, {} with no wait), at an earlier stop {}; gated chunks committed {}, dropped {} reading the run before's writes, {} on images, {} by mode 3; gated runs cancelled {}; census: {} runs, {} chunks checked, would drop {} on reads and {} on images ({:.1}%), {} dropped on notes pending at their turn; recording {:.2} us a command gated against {:.2} ({:+.1}%); workers' gap at the stop {:.1} us pipelined ({}) against {:.1} us ({}), est. {:.0} us a flip saved",
        super::tune::pipe_runs(),
        p(0),
        p(1),
        not.join(", "),
        p(2),
        per(p(3), p(2)),
        p(4),
        p(5),
        p(6),
        p(7),
        p(8),
        p(9),
        p(10),
        p(11),
        p(12),
        p(13),
        p(14),
        (p(13) + p(14)) as f64 * 100.0 / p(12).max(1) as f64,
        p(15),
        rec_on,
        rec_off,
        if rec_off > 0.0 { (rec_on / rec_off - 1.0) * 100.0 } else { 0.0 },
        gap_on,
        g(1),
        gap_off,
        g(3),
        saved
    )
}

/// A stretch recorded past a run ended at a stop (`why`); `dropped`: why
/// it was dropped.
pub fn note_past(why: &'static str, dropped: Option<&'static str>) {
    let bump = |l: &Mutex<Vec<(&'static str, u64)>>, w: &'static str| {
        let mut g = l.lock();
        match g.iter_mut().find(|e| e.0 == w) {
            Some(e) => e.1 += 1,
            None => g.push((w, 1)),
        }
    };
    bump(&PAST_STOPS, why);
    if let Some(d) = dropped {
        bump(&PAST_DROPS, d);
    }
}

/// Runs the planner saw, by length (commands): [<32, <64, <192, <512,
/// <2048, more] x [runs, commands]; and by what ended them (PM4 opcode,
/// 0x100 + private operation, 0x130 buffer end, 0x131 limit, 0x133
/// predicated, 0x134 an indirect command after an event the run went across,
/// `tune run_events`) x [runs, commands].
static LENGTHS: Mutex<[[u64; 2]; 6]> = Mutex::new([[0; 2]; 6]);
static ENDS: Mutex<Vec<(usize, u64, u64)>> = Mutex::new(Vec::new());
/// The same for the compute queues' runs (`cp::compute_workers`).
static LENGTHS_C: Mutex<[[u64; 2]; 6]> = Mutex::new([[0; 2]; 6]);
static ENDS_C: Mutex<Vec<(usize, u64, u64)>> = Mutex::new(Vec::new());
/// The graphics queue's runs of fewer than 32 commands by what ended them.
static ENDS_SHORT: Mutex<Vec<(usize, u64, u64)>> = Mutex::new(Vec::new());

/// A run of `n` commands ended by `why` (planner statistics); `compute`: of
/// a compute queue.
pub fn note_run(n: usize, why: usize, compute: bool) {
    let (lengths, ends) = if compute { (&LENGTHS_C, &ENDS_C) } else { (&LENGTHS, &ENDS) };
    let b = match n {
        0..32 => 0,
        32..64 => 1,
        64..192 => 2,
        192..512 => 3,
        512..2048 => 4,
        _ => 5,
    };
    let mut g = lengths.lock();
    g[b][0] += 1;
    g[b][1] += n as u64;
    let note = |ends: &Mutex<Vec<(usize, u64, u64)>>| {
        let mut e = ends.lock();
        match e.iter_mut().find(|x| x.0 == why) {
            Some(x) => {
                x.1 += 1;
                x.2 += n as u64;
            }
            None => e.push((why, 1, n as u64)),
        }
    };
    note(ends);
    if !compute && n < 32 {
        note(&ENDS_SHORT);
    }
}

/// A chunk stopped early for `why`.
pub fn note_stop(why: &'static str) {
    let mut g = STOP_WHY.lock();
    match g.iter_mut().find(|e| e.0 == why) {
        Some(e) => e.1 += 1,
        None => g.push((why, 1)),
    }
}

/// The workers of a queue's command processor (created on first use).
pub struct Pool {
    workers: Vec<Arc<Worker>>,
    /// Moves when runs were handed out (`Worker::give`, `wake`): the idle
    /// workers sleep on it (`WaitOnAddress`), so one call wakes them all
    /// (a condition variable each took ~21 us of the planner per run,
    /// FINDINGS.md 2026-10-16).
    wake: Arc<AtomicU64>,
}

impl Pool {
    pub fn new() -> Pool {
        Pool { workers: Vec::new(), wake: Arc::new(AtomicU64::new(0)) }
    }

    /// Wakes the idle workers to the runs given them (`Worker::give`).
    pub fn wake(&self) {
        self.wake.fetch_add(1, Ordering::AcqRel);
        unsafe { windows_sys::Win32::System::Threading::WakeByAddressAll(Arc::as_ptr(&self.wake) as *const core::ffi::c_void) };
    }

    /// `wake` for the run just given to the workers (`compute`: the compute queues' pool); with
    /// `tune gate_inst` bit 4 its wake call is stamped for the workers' start latency.
    pub fn wake_run(&self, run: &Run, compute: bool) {
        if crate::ginst::on4() {
            crate::ginst::give_note(compute as usize);
            run.inst_give.store(crate::ginst::tsc().max(1), Ordering::Relaxed);
        }
        self.wake();
    }

    /// Worker `i` of the command processor `name` (started on first use);
    /// None if it cannot be made.
    pub fn worker(&mut self, i: usize, name: &str, compute: bool) -> Option<Arc<Worker>> {
        while self.workers.len() <= i {
            let n = self.workers.len();
            let wname = format!("{name}-par{n}");
            let mut cp = Cp::new(&wname, compute);
            if let Err(e) = cp.make_worker_exec() {
                crate::warn!("gpu[{wname}]: no executor for a parallel worker ({e})");
                return None;
            }
            let w = Arc::new(Worker { idx: n, cp: Mutex::new(cp), job: Mutex::new(Default::default()), has_job: AtomicBool::new(false), wake: self.wake.clone(), last_run: AtomicU64::new(0), last_end: AtomicU64::new(0) });
            let w2 = w.clone();
            let tname = wname.clone();
            let qname = name.to_string();
            let r = crate::thread::spawn_host(
                &wname,
                8 << 20,
                Box::new(move || {
                    crate::log::set_thread_name(&tname);
                    crate::exception::arm_watch_current_thread(false);
                    // (The compute queues' workers sample as their own kind; their
                    // CPU counts as "par" in `threadcpu`.)
                    super::profile_this_thread(if compute { "cpar" } else { "par" });
                    if compute {
                        super::forward::enable_foreign();
                    }
                    if !compute {
                        super::forward::enable_here();
                    } else if let Some(id) = qname.strip_prefix("gpu-acb").and_then(|h| u32::from_str_radix(h.trim_start_matches("0x"), 16).ok()) {
                        super::prio::set_compute_worker(id);
                    }
                    run_worker(&w2, &tname, compute);
                }),
            );
            if let Err(e) = r {
                crate::warn!("gpu[{wname}]: no thread for a parallel worker ({e})");
                return None;
            }
            self.workers.push(w);
        }
        Some(self.workers[i].clone())
    }
}

impl Default for Pool {
    fn default() -> Pool {
        Pool::new()
    }
}

impl Pool {
    /// Worker `i`, if it was started.
    pub fn get(&self, i: usize) -> Option<Arc<Worker>> {
        self.workers.get(i).cloned()
    }

    /// Workers started.
    pub fn count(&self) -> usize {
        self.workers.len()
    }
}

fn run_worker(w: &Worker, name: &str, compute: bool) {
    let k = compute as usize;
    let census = super::threadcpu::idle_census();
    loop {
        super::prio::apply();
        let mut woke = false;
        let run = loop {
            // The word before looking: a run given after this wakes the
            // sleep below (or it does not start).
            let seen = w.wake.load(Ordering::Acquire);
            {
                let mut job = w.job.lock();
                if let Some(r) = job.pop_front() {
                    w.has_job.store(!job.is_empty(), Ordering::Release);
                    break r;
                }
            }
            if woke {
                IDLE[k][1].fetch_add(1, Ordering::Relaxed);
            }
            // (`tune par_idle_spin`, test only: an idle helper spins this many us for work before it blocks.)
            let spin_us = super::tune::par_idle_spin();
            if spin_us > 0 {
                crate::ginst::idle_spin_once(spin_us);
                let t0 = std::time::Instant::now();
                let limit = std::time::Duration::from_micros(spin_us);
                let mut found = false;
                loop {
                    if w.wake.load(Ordering::Acquire) != seen || w.has_job.load(Ordering::Acquire) {
                        found = true;
                        break;
                    }
                    for _ in 0..16 {
                        std::hint::spin_loop();
                    }
                    if t0.elapsed() >= limit {
                        break;
                    }
                }
                crate::ginst::idle_spin_end(found, t0.elapsed().as_micros() as u64);
                if found {
                    continue;
                }
            }
            crate::thread::wait_on_address(
                Arc::as_ptr(&w.wake) as *const core::ffi::c_void,
                &seen as *const u64 as *const core::ffi::c_void,
                8,
                windows_sys::Win32::System::Threading::INFINITE,
            );
            IDLE[k][0].fetch_add(1, Ordering::Relaxed);
            woke = true;
        };
        let slept = woke;
        let c0 = if census { super::threadcpu::own_cycles() } else { 0 };
        // (Counted on the run from here: a cancel waits for the workers
        // recording or committing its chunks, not for those given it that
        // are still busy with earlier runs.)
        run.active.fetch_add(1, Ordering::SeqCst);
        take_chunks(w, &run, name, k, census, slept);
        run.leave();
        if census {
            IDLE[k][2].fetch_add(super::threadcpu::own_cycles().wrapping_sub(c0), Ordering::Relaxed);
        }
    }
}

/// Records, submits and posts chunks of `run` until none is left or the run
/// is cancelled.
fn take_chunks(w: &Worker, run: &Arc<Run>, name: &str, k: usize, census: bool, slept: bool) {
    let mut first = true;
    let lap = |k: usize, t: &mut std::time::Instant| {
        let now = std::time::Instant::now();
        PHASE_NS[k].fetch_add((now - *t).as_nanos() as u64, Ordering::Relaxed);
        *t = now;
    };
    // (`tune pipe_runs`: the graphics workers' recording cost and gaps, counted while it is on.)
    let pipe = k == 0 && (run.gated != 0 || super::tune::pipe_runs() != 0);
    loop {
        if run.cancelled.load(Ordering::SeqCst) {
            return;
        }
        let i = run.next.fetch_add(1, Ordering::AcqRel);
        let Some((state, from, to)) = run.chunks.get(i) else {
            // (`tune chunk_steal`: an idle recorder of the run while its chunks record.)
            if run.steal != 0 && k == 0 {
                linger(w, run);
            }
            return;
        };
        let Some(state) = state.lock().take() else { return };
        let (from, to) = (*from, *to);
        let rc = super::runcensus::on();
        if rc {
            super::runcensus::chunk_begin();
        }
        let mut t = std::time::Instant::now();
        if std::mem::take(&mut first) {
            PHASE_NS[0].fetch_add((t - run.born).as_nanos() as u64, Ordering::Relaxed);
            STARTS.fetch_add(1, Ordering::Relaxed);
            // (`tune gate_inst` bit 4: this helper's first instruction on the run, from the wake call.)
            if crate::ginst::on4() {
                crate::ginst::helper_start(k, run.inst_give.load(Ordering::Relaxed), &run.inst_first, &run.inst_late, slept);
            }
            if pipe && run.prev != 0 && w.last_run.load(Ordering::Relaxed) == run.prev {
                // (From its last commit of the run before to its first chunk here.)
                let gap = pipe_now().saturating_sub(w.last_end.load(Ordering::Relaxed));
                let at = if run.gated & 1 == 1 { 0 } else { 2 };
                PIPE_GAP[at].fetch_add(gap, Ordering::Relaxed);
                PIPE_GAP[at + 1].fetch_add(1, Ordering::Relaxed);
            }
        }
        let mut cp = w.cp.lock();
        cp.set_chunk_state(&state);
        cp.set_hs_seg(run.hs_seg);
        cp.chunk_waits = run.passed_waits.clone();
        cp.x3_own = run.x3_own.clone();
        cp.run_guard_begin(run.guard);
        cp.l3_begin(run.l3, run.ev.clone(), i + 1);
        cp.l3_label_begin(run.label);
        cp.set_run_writes(run.cp_writes.iter().filter(|w| w.0 < from).map(|w| (w.1, w.2)).collect());
        cp.fe2_set_view(run.fe2_view);
        cp.fe2_set_run(run.id, if run.held { run.part_base as usize + i + 1 } else { part_of(run, i, 0) });
        cp.chunk_start();
        cp.ev_chunk_begin(run.ev.clone(), i + 1, from);
        if run.held {
            cp.held_chunk_begin(run.held_writes.clone(), run.held_keys.clone());
        } else if run.gated != 0 {
            cp.gated_chunk_begin(run.held_writes.clone(), run.held_keys.clone());
        }
        cp.chunk_costs = run.timed.then(|| Vec::with_capacity(512));
        // (`tune chunk_steal`: the chunk may split once it overruns, `Splitter`.)
        let steal = run.steal != 0 && k == 0;
        if steal {
            cp.chunk_split = Some(Box::new(Splitter::chunk(run.clone(), i)));
        }
        lap(1, &mut t);
        let fr = if k == 0 && super::flightrec::on() { super::flightrec::now() } else { 0 };
        let c0 = if steal { tsc() } else { 0 };
        let th_rt = run.th.then(std::time::Instant::now);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cp.run_chunk(from, to)));
        if let Some(t) = th_rt {
            let ns = t.elapsed().as_nanos() as u64;
            TH[1].fetch_add(ns, Ordering::Relaxed);
            run.th_maxrec.fetch_max(ns, Ordering::Relaxed);
            run.th_first_rec.fetch_min(run.born.elapsed().as_nanos() as u64, Ordering::Relaxed);
            run.th_cmds.fetch_add(cp.chunk_cmds, Ordering::Relaxed);
        }
        if run.guard == 2 && cp.run_guard_would() {
            run.guard_would.fetch_or(1 << i.min(63), Ordering::Release);
        }
        let c1 = if steal { tsc() } else { 0 };
        // (Its split, if it made one: the shares it covers; else its time counts for the run's mean.)
        // (A recording that panicked lost its splitter: a split it made is still posted, dropped.)
        let seg = cp.chunk_split.take().and_then(|sp| {
            let last = sp.last;
            sp.steal.map(|s| (s, last, c1.wrapping_sub(c0), c1))
        });
        let seg = if steal && seg.is_none() && r.is_err() { run.steals[i].get().map(|s| (s.clone(), 0, c1.wrapping_sub(c0), c1)) } else { seg };
        if fr != 0 {
            let (slow, op, _) = cp.chunk_slow;
            let dt = super::flightrec::chunk_detail(fr, super::flightrec::ChunkDetail { cmds: cp.chunk_cmds as u32, first: from, slow_op: op, slow_cyc: slow, expect_cyc: run.expect.get(i).copied().unwrap_or(0), kind: seg.is_some() as u8 });
            if super::tune::ingest() != 0 {
                run.cen_wk.fetch_add(dt, Ordering::Relaxed);
            }
        }
        if steal {
            if seg.is_none() {
                run.fin[0].fetch_add(c1.wrapping_sub(c0), Ordering::Relaxed);
                run.fin[1].fetch_add(1, Ordering::Relaxed);
            }
            if run.recording.fetch_sub(1, Ordering::AcqRel) == 1 {
                run.steal_notify();
            }
        }
        let failed = r.is_err();
        let stopped = r.unwrap_or(Some(from));
        let rec_ns = if rc { t.elapsed().as_nanos() as u64 } else { 0 };
        if pipe {
            // (Recording cost per command, gated against not: the census's tracking cost.)
            let at = if run.gated != 0 { 0 } else { 2 };
            PIPE_REC[at].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            PIPE_REC[at + 1].fetch_add(cp.chunk_costs.as_ref().map_or(0, |c| c.len()) as u64, Ordering::Relaxed);
        }
        lap(2, &mut t);
        cp.chunk_finish();
        cp.fe2_set_run(0, 0);
        if run.held {
            let held = cp.held_chunk_end();
            lap(3, &mut t);
            post_held(run, i, cp, stopped, failed, state, held, w.idx);
            if rc {
                super::runcensus::chunk_end(run.id, 0, rec_ns);
            }
            continue;
        }
        // (`tune run_events`: its writes are known to the later chunks now; its CPU reads after an
        // event are checked against the earlier parts' writes known now, the rest at its turn.)
        if let Some(reg) = run.ev.as_deref() {
            if stopped.is_none() && !failed {
                reg.publish(i + 1, cp.worker_writes());
            }
            if !failed {
                cp.ev_validate(false);
            }
        }
        // (A stopped chunk's writes: the main command processor's record of its part adds them.)
        let ev_stop = run.ev.is_some() && stopped.is_some();
        // (A gated run's chunk: its record for the check at its turn; its forwarded view stays
        // held on this thread until then, `Exec::gated_chunk_begin`.)
        let gated = (run.gated != 0).then(|| cp.held_chunk_end());
        lap(3, &mut t);
        // (Read by `census_end` and `note_crit`: one relaxed atomic a chunk.)
        run.cen_end.fetch_max(run.born.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let mode = run.turn_mode;
        let own_end = if mode != 0 { run.born.elapsed().as_nanos() as u64 } else { 0 };
        if mode != 0 {
            run.rec_end[i].store(own_end, Ordering::Relaxed);
        }
        // The result built before the wait (what only reads this worker's own state: the closed
        // batches' writes, why it stopped, the registers at its end, the timings).
        let pre = if mode != 0 && !failed {
            let tp = std::time::Instant::now();
            let writes = if super::runprobe::on() || super::tune::past_runs() || ev_stop { cp.worker_writes() } else { Default::default() };
            let why = if stopped.is_some() { cp.worker_stop_why() } else { "" };
            let state = cp.chunk_state();
            let costs = cp.chunk_costs.take().unwrap_or_default();
            TURNQ[6].fetch_add(tp.elapsed().as_nanos() as u64, Ordering::Relaxed);
            Some(Pre { writes, why, state, costs })
        } else {
            None
        };
        // (`tune turn_commit`: a chunk that goes the ordinary way (not failed, split, gated or across
        // events) is packed and parked for the one committer (`Run::drain`), and this worker goes on
        // to its next chunk at once instead of waiting for the turn.)
        let mut pre = pre;
        if run.commit_mode != 0 && !failed && seg.is_none() && gated.is_none() && run.ev.is_none() {
            let p = pre.take().unwrap_or_else(|| make_pre(&mut cp, stopped));
            match cp.worker_pack() {
                Some(packed) => {
                    drop(cp);
                    run.park(i, Parked { packed, pre: p, stopped });
                    lap4(&mut t);
                    if rc {
                        super::runcensus::chunk_end(run.id, 0, rec_ns);
                    }
                    continue;
                }
                None => {
                    COMMIT[9].fetch_add(1, Ordering::Relaxed);
                    pre = Some(p);
                }
            }
        } else if run.commit_mode != 0 {
            let at = if failed {
                5
            } else if seg.is_some() {
                6
            } else if gated.is_some() {
                7
            } else {
                8
            };
            COMMIT[at].fetch_add(1, Ordering::Relaxed);
        }
        let ready = || run.turn.load(Ordering::Acquire) > i || run.cancelled.load(Ordering::Acquire);
        // (`tune seam_resume` 4: this chunk's list is closed and its commit follows its turn, whatever the wait.)
        if let Some(w) = run.waiting.get(i) {
            if !failed && seg.is_none() && gated.is_none() && run.ev.is_none() {
                w.store(true, Ordering::Release);
            }
        }
        let th_w = run.th.then(std::time::Instant::now);
        if !ready() {
            let tw_rc = rc.then(std::time::Instant::now);
            let fr_turn = if fr != 0 { super::flightrec::now() } else { 0 };
            let tl = super::timeline::mark();
            let c0 = if census { super::threadcpu::own_cycles() } else { 0 };
            TURNQ[0].fetch_add(1, Ordering::Relaxed);
            if mode == 0 {
                TURN_NS.fetch_add(run.wait_until(ready), Ordering::Relaxed);
            } else {
                let tw = std::time::Instant::now();
                run.wait_turn(i, ready);
                TURN_NS.fetch_add(tw.elapsed().as_nanos() as u64, Ordering::Relaxed);
                let now = run.born.elapsed().as_nanos() as u64;
                let wait = now.saturating_sub(own_end);
                // (0: cancelled, or the turn seen before `pass_turn` stored its time: no sample.)
                let at = run.turn_at[i].load(Ordering::Relaxed);
                if at != 0 {
                    TURNQ[2].fetch_add(now.saturating_sub(at), Ordering::Relaxed);
                }
                if run.by_main[i].load(Ordering::Relaxed) || i == 0 {
                    TURNQ[3].fetch_add(wait, Ordering::Relaxed);
                } else {
                    let imb = run.rec_end[i - 1].load(Ordering::Relaxed).saturating_sub(own_end).min(wait);
                    TURNQ[4].fetch_add(imb, Ordering::Relaxed);
                    TURNQ[11].fetch_add(wait - imb, Ordering::Relaxed);
                }
            }
            if census {
                IDLE[k][3].fetch_add(super::threadcpu::own_cycles().wrapping_sub(c0), Ordering::Relaxed);
            }
            super::timeline::end(name, tl, || "wait: chunk turn".into());
            super::flightrec::turn_wait(fr_turn);
            if let Some(t) = tw_rc {
                super::runcensus::note_turn(t.elapsed().as_nanos() as u64);
            }
        }
        let tc = rc.then(std::time::Instant::now);
        if let Some(t) = th_w {
            TH_WAIT.with(|c| c.set(t.elapsed().as_nanos() as u64));
        }
        commit(run, i, cp, stopped, failed, state, pre, from, gated, seg);
        if let Some(tc) = tc {
            super::runcensus::chunk_end(run.id, tc.elapsed().as_nanos() as u64, rec_ns);
        }
        if pipe && run.turn.load(Ordering::Acquire) > i {
            w.last_run.store(run.id, Ordering::Relaxed);
            w.last_end.store(pipe_now(), Ordering::Relaxed);
        }
    }
}

/// Nanoseconds since the first call (`tune pipe_runs`' worker gaps).
fn pipe_now() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
}

/// Whether a gated run's chunk is dropped at its turn (`Run::gated`), and the counts: its CPU
/// reads meet what the run before it wrote (`Run::prior`: unknown while it recorded), or an image
/// it used had a fast clear or reload pending when that run settled (resolved since, it would be
/// hidden now) or has one now (noted by the work before it since it recorded: that run's, the
/// stretch's, this run's earlier chunks'); with mode 3 every chunk. The census (mode 2) counts
/// what it would drop and drops only on notes pending now.
fn gate_drop(run: &Run, h: &super::exec::HeldChunk) -> bool {
    let pending_now = !h.keys.is_empty() && super::images::any_pending() && {
        let keys: Vec<super::images::ImageKey> = h.keys.iter().copied().collect();
        super::images::with(|im| im.clears_pending(&keys) || im.overwrites_pending(&keys))
    };
    let (reads, images) = match run.prior.get() {
        Some((w, k)) => (h.reads.iter().any(|&(a, n)| w.overlaps(a, n)), pending_now || h.keys.iter().any(|x| k.contains(x))),
        None => {
            // (A turn comes only after the run before settled: never here.)
            debug_assert!(false, "a gated chunk's turn before its run's prior");
            (true, true)
        }
    };
    if run.gated == 2 {
        PIPE[12].fetch_add(1, Ordering::Relaxed);
        if reads {
            PIPE[13].fetch_add(1, Ordering::Relaxed);
        } else if images {
            PIPE[14].fetch_add(1, Ordering::Relaxed);
        }
        if pending_now {
            PIPE[15].fetch_add(1, Ordering::Relaxed);
        }
        return pending_now;
    }
    if reads {
        PIPE[7].fetch_add(1, Ordering::Relaxed);
    } else if images {
        PIPE[8].fetch_add(1, Ordering::Relaxed);
    } else if run.gated == 3 {
        PIPE[9].fetch_add(1, Ordering::Relaxed);
    } else {
        PIPE[6].fetch_add(1, Ordering::Relaxed);
        return false;
    }
    true
}

/// Chunk `i` of `run` at its turn, recorded in `cp` (or the run cancelled
/// before its turn: discarded, not posted): submitted and posted, or
/// discarded and posted for the main command processor to record again;
/// one that ran to its end gives the next chunk its turn. A gated run's chunk (`gated`: its
/// record, `Run::gated`) is checked first (`gate_drop`): dropped, it is discarded and posted
/// stopped at its start `from` (`GATED_DROP`); else its image notes go to the image cache and its
/// forwarded copies become everyone's, in turn order, before its batches are submitted.
/// A chunk that split (`tune chunk_steal`; `seg`: its split, the last share it recorded, its
/// recording's TSC cycles and end) posts once its last share is committed (`segment_post`).
#[allow(clippy::too_many_arguments)]
fn commit(run: &Run, i: usize, cp: parking_lot::MutexGuard<'_, Cp>, stopped: Option<u64>, failed: bool, state: Box<ChunkState>, pre: Option<Pre>, from: u64, gated: Option<super::exec::HeldChunk>, seg: Option<(Arc<Steal>, usize, u64, u64)>) {
    // (`tune seam_resume` 4: a group the chunk before it left in the submission hold is handed over at this commit's
    // exit unless it keeps it for the chunk after it, whatever path it takes or whether it panics.)
    struct HoldExit<'a>(&'a Run, &'a std::cell::Cell<bool>);
    impl Drop for HoldExit<'_> {
        fn drop(&mut self) {
            if !self.1.get() {
                super::exec::chunk_hold_end(self.0.id);
            }
        }
    }
    let keep = std::cell::Cell::new(false);
    let _exit = HoldExit(run, &keep);
    commit_inner(run, i, cp, stopped, failed, state, pre, from, gated, seg, &keep)
}

/// `commit`'s body (`keep`: set when the chunk's list stays in the submission hold for the next chunk's commit).
#[allow(clippy::too_many_arguments)]
fn commit_inner(run: &Run, i: usize, mut cp: parking_lot::MutexGuard<'_, Cp>, stopped: Option<u64>, failed: bool, state: Box<ChunkState>, pre: Option<Pre>, from: u64, gated: Option<super::exec::HeldChunk>, seg: Option<(Arc<Steal>, usize, u64, u64)>, keep: &std::cell::Cell<bool>) {
    let mut t = std::time::Instant::now();
    let mut th = ThHold::begin(run, TH_WAIT.with(|c| c.take()));
    let granted = run.turn.load(Ordering::Acquire) > i;
    // (`tune run_events`: at its turn every earlier part's writes are known; a CPU read after an
    // event of what one writes drops the chunk, recorded by the main command processor from its
    // start, `RunWrites`.)
    let ev_drop = granted && !failed && run.ev.is_some() && cp.ev_validate(true);
    let stopped = if ev_drop { Some(from) } else { stopped };
    if run.turn_mode == 2 && run.commit_mode == 0 && granted && !failed && !ev_drop && seg.is_none() && i + 1 < run.chunks.len() && run.words[i + 1].compare_exchange(0, 2, Ordering::AcqRel, Ordering::Acquire).is_ok() {
        // The next chunk spins through this commit and takes its turn without a wake-up.
        let thw = th_t();
        if crate::ginst::on4() {
            run.inst_turn[i + 1].store(crate::ginst::tsc().max(1), Ordering::Relaxed);
        }
        unsafe { windows_sys::Win32::System::Threading::WakeByAddressSingle(run.words[i + 1].as_ptr() as *const core::ffi::c_void) };
        th_add(TH_WAKE, thw);
        TURNQ[7].fetch_add(1, Ordering::Relaxed);
    }
    if !granted || failed || ev_drop {
        // Cancelled before its turn, failed or dropped (the main command
        // processor executes it from its start): never submitted.
        cp.worker_discard();
        if gated.is_some() {
            super::forward::hold_drop();
        }
    }
    if !granted {
        th.discard();
        return;
    }
    // (A gated run never goes across events, `Cp::pipe_not`: never both drops.)
    let dropped = !failed && !ev_drop && gated.as_ref().is_some_and(|h| gate_drop(run, h));
    let done = if failed {
        Done { stopped, state: *state, last: None, why: "failed", costs: Vec::new(), writes: Default::default(), held: None, worker: 0 }
    } else if dropped {
        cp.worker_discard();
        super::forward::hold_drop();
        Done { stopped: Some(from), state: *state, last: None, why: GATED_DROP, costs: Vec::new(), writes: Default::default(), held: None, worker: 0 }
    } else if ev_drop {
        super::cp::RUN_EVENT_READS[1].fetch_add(1, Ordering::Relaxed);
        Done { stopped, state: *state, last: None, why: EV_DROP, costs: Vec::new(), writes: Default::default(), held: None, worker: 0 }
    } else if let Some(p) = pre {
        if let Some(h) = gated.as_ref() {
            gated_commit(h);
        }
        let last = submit_chunk(run, i, &mut cp, stopped, seg.is_none(), keep);
        // (`tune rc3_label`: the labels are posted after the chunk's batches took their sequences, held or not
        // (`seam_resume` 4); the main command processor attaches them behind those sequences.)
        if run.label != 0 {
            let thl = th_t();
            run.post_labels(i, cp.take_labels());
            th_add(TH_LBL, thl);
        }
        Done { stopped, state: p.state, last, why: p.why, costs: p.costs, writes: p.writes, held: None, worker: 0 }
    } else {
        if let Some(h) = gated.as_ref() {
            gated_commit(h);
        }
        let writes = if super::runprobe::on() || super::tune::past_runs() || (run.ev.is_some() && stopped.is_some()) { cp.worker_writes() } else { Default::default() };
        let last = submit_chunk(run, i, &mut cp, stopped, seg.is_none(), keep);
        if run.label != 0 {
            let thl = th_t();
            run.post_labels(i, cp.take_labels());
            th_add(TH_LBL, thl);
        }
        let why = if stopped.is_some() { cp.worker_stop_why() } else { "" };
        let state = cp.chunk_state();
        Done { stopped, state, last, why, costs: cp.chunk_costs.take().unwrap_or_default(), writes, held: None, worker: 0 }
    };
    let stopped = done.stopped;
    drop(cp);
    if let Some((s, last, rec, end)) = seg {
        segment_post(run, i, &s, last, done, rec, end, false);
        lap4(&mut t);
        return;
    }
    // (`tune turn_commit`: the post and the drain behind it under the parked set's lock, one step.)
    let pg = if run.commit_mode != 0 { Some(run.parked.lock()) } else { None };
    if run.commit_mode == 2 {
        run.order_old(i, done.last);
    }
    run.results.lock()[i] = Some(done);
    run.posted.store(i + 1, Ordering::Release);
    // (The next chunk follows this one's end directly; else the notify is main's, for the posting.)
    let thw = th_t();
    if !(stopped.is_none() && run.pass_turn(i + 2, false)) {
        run.notify();
    }
    th_add(TH_WAKE, thw);
    th.finish();
    // (`tune turn_commit`: the chunks parked behind it that its end gave their turn.)
    if let Some(mut g) = pg {
        run.drain_locked(&mut g, false);
    }
    lap4(&mut t);
}

/// A recording of shares [.., `last`] of chunk `i`'s split `s` committed (`done`: what it
/// submitted; `rec`, `end`: its recording's TSC cycles and end; `thief`: an idle recorder's): its
/// costs, writes and last batch join the chunk's. One that ran to its end before the chunk's
/// end passes the shares' turn on; the last share, or one that stopped or failed, posts the
/// chunk: stopped before the chunk's end with shares after it, as `STEAL_DROP` (those shares go,
/// the main command processor records on from the stop and cancels the rest of the run).
#[allow(clippy::too_many_arguments)]
fn segment_post(run: &Run, i: usize, s: &Steal, last: usize, done: Done, rec: u64, end: u64, thief: bool) {
    let final_share = last + 1 >= s.shares.len();
    let mut acc = s.acc.lock();
    acc.costs.extend_from_slice(&done.costs);
    if !done.writes.is_empty() {
        acc.writes.extend(&done.writes);
    }
    acc.last = acc.last.max(done.last);
    acc.rec += rec;
    acc.end = acc.end.max(end);
    if thief {
        acc.moved += rec;
    }
    if done.stopped.is_none() && !final_share {
        drop(acc);
        s.turn.store(last + 1, Ordering::Release);
        run.steal_notify();
        return;
    }
    let a = std::mem::take(&mut *acc);
    drop(acc);
    let why = if final_share {
        done.why
    } else {
        s.abandoned.store(true, Ordering::Release);
        STEAL[9].fetch_add(1, Ordering::Relaxed);
        STEAL_DROP
    };
    let wall = a.end.saturating_sub(s.t0);
    STEAL[4].fetch_add(a.moved, Ordering::Relaxed);
    STEAL[5].fetch_add(a.rec, Ordering::Relaxed);
    STEAL[6].fetch_add(wall, Ordering::Relaxed);
    STEAL[7].fetch_max(a.rec, Ordering::Relaxed);
    STEAL[8].fetch_max(wall, Ordering::Relaxed);
    STEAL[11].fetch_add(1, Ordering::Relaxed);
    super::flightrec::stolen(a.moved);
    let stopped = done.stopped;
    // (`tune turn_commit`: as in `commit`, the post and its drain one step.)
    let pg = if run.commit_mode != 0 { Some(run.parked.lock()) } else { None };
    if run.commit_mode == 2 {
        run.order_old(i, a.last);
    }
    run.results.lock()[i] = Some(Done { stopped, state: done.state, last: a.last, why, costs: a.costs, writes: a.writes, held: None, worker: 0 });
    run.posted.store(i + 1, Ordering::Release);
    if !(stopped.is_none() && run.pass_turn(i + 2, false)) {
        run.notify();
    }
    if let Some(mut g) = pg {
        run.drain_locked(&mut g, false);
    }
    if !final_share {
        run.steal_notify();
    }
}

/// A worker without a chunk of `run` (`tune chunk_steal`): an idle recorder of it, taking the
/// shares chunks split off (`record_share`) until no chunk records any more (none can split
/// then), the run is cancelled or done, another run waits for it, or 50 ms.
fn linger(w: &Worker, run: &Arc<Run>) {
    run.idle.fetch_add(1, Ordering::AcqRel);
    let t = std::time::Instant::now();
    loop {
        if run.cancelled.load(Ordering::Acquire) {
            break;
        }
        if let Some((i, s, b)) = run.take_share() {
            run.idle.fetch_sub(1, Ordering::AcqRel);
            record_share(w, run, i, s, b);
            run.idle.fetch_add(1, Ordering::AcqRel);
            continue;
        }
        if run.recording.load(Ordering::Acquire) == 0 || run.posted.load(Ordering::Acquire) >= run.chunks.len() || w.has_job.load(Ordering::Acquire) || t.elapsed() > std::time::Duration::from_millis(50) {
            break;
        }
        let mut g = run.steal_lock.lock();
        if run.cancelled.load(Ordering::Acquire) || run.recording.load(Ordering::Acquire) == 0 || run.has_open_share() {
            continue;
        }
        let _ = run.steal_cv.wait_for(&mut g, std::time::Duration::from_millis(1));
    }
    run.idle.fetch_sub(1, Ordering::AcqRel);
}

/// Share `b` of chunk `i`'s split `s` recorded by this idle recorder (`tune chunk_steal`) from
/// its walked start state, with the shares after it that no other took (`Splitter::extend`), as
/// its own part of the run (`part_of`); submitted once the shares before it are, then `segment_post`.
fn record_share(w: &Worker, run: &Arc<Run>, i: usize, s: Arc<Steal>, b: usize) {
    let share = &s.shares[b];
    let (from, to) = (share.from, share.to);
    let state = share.state.lock().take().expect("a chunk's share taken twice");
    let mut cp = w.cp.lock();
    cp.set_chunk_state(&state);
    cp.set_hs_seg(run.hs_seg);
    cp.chunk_waits = run.passed_waits.clone();
    // (A run across level 3's markers is not split into shares: `Cp::par_plan`.)
    cp.x3_own = None;
    cp.run_guard_begin(run.guard);
    cp.l3_begin(run.l3, None, i + 1);
    cp.l3_label_begin(0);
    cp.set_run_writes(run.cp_writes.iter().filter(|x| x.0 < from).map(|x| (x.1, x.2)).collect());
    cp.fe2_set_view(run.fe2_view);
    cp.fe2_set_run(run.id, part_of(run, i, b));
    cp.chunk_start();
    cp.ev_chunk_begin(None, i + 1, from);
    cp.chunk_costs = Some(Vec::with_capacity(256));
    cp.chunk_split = Some(Box::new(Splitter::share(run.clone(), i, s.clone(), b)));
    let fr = if super::flightrec::on() { super::flightrec::now() } else { 0 };
    let c0 = tsc();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cp.run_chunk(from, to)));
    if run.guard == 2 && cp.run_guard_would() {
        run.guard_would.fetch_or(1 << i.min(63), Ordering::Release);
    }
    let c1 = tsc();
    let last = cp.chunk_split.take().map_or(b, |sp| sp.last);
    if fr != 0 {
        let (slow, op, _) = cp.chunk_slow;
        let dt = super::flightrec::chunk_detail(fr, super::flightrec::ChunkDetail { cmds: cp.chunk_cmds as u32, first: from, slow_op: op, slow_cyc: slow, expect_cyc: 0, kind: 2 });
        if super::tune::ingest() != 0 {
            run.cen_wk.fetch_add(dt, Ordering::Relaxed);
        }
    }
    STEAL[2].fetch_add(1, Ordering::Relaxed);
    let failed = r.is_err();
    let stopped = r.unwrap_or(Some(from));
    cp.chunk_finish();
    cp.fe2_set_run(0, 0);
    // (Its result before its turn: what reads only this worker's state.)
    let pre = (!failed).then(|| {
        let writes = if super::runprobe::on() || super::tune::past_runs() { cp.worker_writes() } else { Default::default() };
        let why = if stopped.is_some() { cp.worker_stop_why() } else { "" };
        let mut costs = cp.chunk_costs.take().unwrap_or_default();
        // (Its first command carries the recording's setup: the mean of the others in its place.)
        if costs.len() >= 2 {
            let m = costs[1..].iter().map(|&c| c as u64).sum::<u64>() / (costs.len() - 1) as u64;
            costs[0] = m as u32;
        }
        Pre { writes, why, state: cp.chunk_state(), costs }
    });
    run.steal_wait(|| s.turn.load(Ordering::Acquire) >= b || s.abandoned.load(Ordering::Acquire) || run.cancelled.load(Ordering::Acquire));
    if run.cancelled.load(Ordering::Acquire) || s.abandoned.load(Ordering::Acquire) {
        cp.worker_discard();
        return;
    }
    let done = match pre {
        None => {
            cp.worker_discard();
            Done { stopped: Some(from), state: *state, last: None, why: "failed", costs: Vec::new(), writes: Default::default(), held: None, worker: 0 }
        }
        Some(p) => {
            let last_seq = submit_timed(&mut cp);
            Done { stopped, state: p.state, last: last_seq, why: p.why, costs: p.costs, writes: p.writes, held: None, worker: 0 }
        }
    };
    drop(cp);
    segment_post(run, i, &s, last, done, c1.wrapping_sub(c0), c1, true);
}

/// A gated run's chunk kept at its turn: its image notes go to the image cache (in turn order,
/// as a held run's at its commit) and its forwarded copies become everyone's, before its batches
/// are submitted (`forward::submitted` dates them).
fn gated_commit(h: &super::exec::HeldChunk) {
    if !h.clears.is_empty() || !h.over.is_empty() {
        super::images::with(|im| im.apply_held(&h.clears, &h.over));
    }
    super::forward::hold_commit();
}

/// A chunk's commit of its closed batches (`submit_timed`); `tune seam_resume` 4: pushed into the submission hold
/// (`exec::ChunkHold`), and left there for the next chunk's commit when that chunk is closed already (`Run::waiting`)
/// and this one ran to its end (`stopped` none) in a run not cancelled (`keep`; `plain`: not a split chunk's share);
/// else handed over at once. Nothing waits for a chunk that is still recording.
fn submit_chunk(run: &Run, i: usize, cp: &mut Cp, stopped: Option<u64>, plain: bool, keep: &std::cell::Cell<bool>) -> Option<u64> {
    let Some(hold) = super::exec::ChunkHold::begin() else { return submit_timed(cp) };
    let last = submit_timed(cp);
    let next = plain && stopped.is_none() && !run.cancelled.load(Ordering::Acquire) && run.waiting.get(i + 1).is_some_and(|w| w.load(Ordering::Acquire));
    keep.set(next);
    hold.end(last.is_some(), next.then_some(run.id));
    last
}

/// `Cp::worker_submit`, its time counted by the run census.
fn submit_timed(cp: &mut Cp) -> Option<u64> {
    let thm = th_mark();
    let r = submit_timed0(cp);
    th_batch(thm);
    r
}

fn submit_timed0(cp: &mut Cp) -> Option<u64> {
    if super::runcensus::active() {
        let t = std::time::Instant::now();
        let r = cp.worker_submit();
        super::runcensus::note_submit(t.elapsed().as_nanos() as u64);
        r
    } else {
        cp.worker_submit()
    }
}

/// Chunk `i` of a held run (`Run::held`), recorded in `cp`: posted as recorded with what the
/// stretch's checks need, its batches left closed in `cp`'s executor for the stretch's commit
/// (`Cp::held_commit`); cancelled, its batches are dropped and it is not posted; failed, they
/// are dropped and it is posted for the main command processor to record from its start.
#[allow(clippy::too_many_arguments)]
fn post_held(run: &Run, i: usize, mut cp: parking_lot::MutexGuard<'_, Cp>, stopped: Option<u64>, failed: bool, state: Box<ChunkState>, held: super::exec::HeldChunk, worker: usize) {
    let mut t = std::time::Instant::now();
    let cancelled = run.cancelled.load(Ordering::SeqCst);
    if failed || cancelled {
        let keep = cp.closed_count().saturating_sub(held.batches);
        cp.discard_closed_tail(keep);
        if cancelled {
            return;
        }
    }
    let done = if failed {
        Done { stopped, state: *state, last: None, why: "failed", costs: Vec::new(), writes: Default::default(), held: None, worker }
    } else {
        let why = if stopped.is_some() { cp.worker_stop_why() } else { "" };
        let state = cp.chunk_state();
        Done { stopped, state, last: None, why, costs: cp.chunk_costs.take().unwrap_or_default(), writes: Default::default(), held: Some(Box::new(held)), worker }
    };
    drop(cp);
    run.results.lock()[i] = Some(done);
    run.recorded[i].store(true, Ordering::Release);
    run.notify();
    lap4(&mut t);
}

/// A chunk's result built before its turn (turn mode 1 and 2): all but `last`.
struct Pre {
    writes: super::ranges::Ranges,
    why: &'static str,
    state: ChunkState,
    costs: Vec<u32>,
}

/// The result of a chunk that goes the ordinary way, built from its executor as `take_chunks` does
/// before its turn (`tune turn_commit`, where `tune turn_wake` 0 built none).
fn make_pre(cp: &mut Cp, stopped: Option<u64>) -> Pre {
    let writes = if super::runprobe::on() || super::tune::past_runs() { cp.worker_writes() } else { Default::default() };
    let why = if stopped.is_some() { cp.worker_stop_why() } else { "" };
    let state = cp.chunk_state();
    let costs = cp.chunk_costs.take().unwrap_or_default();
    Pre { writes, why, state, costs }
}

fn lap4(t: &mut std::time::Instant) {
    PHASE_NS[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

impl Worker {
    /// Runs `f` on its command processor (waiting while it records a chunk): the commit or
    /// drop of a held run's batches its executor keeps (`Cp::held_commit`). Never while a gated
    /// run (`Run::gated`) has no turn yet: its chunks wait for their turns holding this lock, and
    /// the turn comes from the caller (`Cp::gated_waiting`, asserted at the callers).
    pub fn with_cp<R>(&self, f: impl FnOnce(&mut Cp) -> R) -> R {
        f(&mut self.cp.lock())
    }

    /// Gives it `run` to take chunks of; it starts once its pool wakes
    /// (`Pool::wake`; `Run::active` counts it from then on).
    pub fn give(&self, run: Arc<Run>) {
        let mut job = self.job.lock();
        job.push_back(run);
        self.has_job.store(true, Ordering::Release);
    }
}

/// Clears the statistics (`profile reset`: the status line and the profile
/// report then cover the window).
pub fn reset_stats() {
    for c in [&RUNS, &CHUNKS, &STOPS, &COMMANDS, &WAIT_NS, &TURN_NS, &CANCELLED, &STARTS, &super::cp::PAR_COSTED] {
        c.store(0, Ordering::Relaxed);
    }
    for c in &PHASE_NS {
        c.store(0, Ordering::Relaxed);
    }
    STOP_WHY.lock().clear();
    for c in &super::cp::MAIN_SHARE {
        c.store(0, Ordering::Relaxed);
    }
    super::cp::MAIN_SHARE[10].store(super::FRAMES.load(Ordering::Relaxed), Ordering::Relaxed);
    for c in &PAST {
        c.store(0, Ordering::Relaxed);
    }
    PAST_STOPS.lock().clear();
    PAST_DROPS.lock().clear();
    for c in PIPE.iter().chain(PIPE_GAP.iter()).chain(PIPE_REC.iter()) {
        c.store(0, Ordering::Relaxed);
    }
    PIPE_NOT.lock().clear();
    for c in &TURNQ {
        c.store(0, Ordering::Relaxed);
    }
    for c in &STEAL {
        c.store(0, Ordering::Relaxed);
    }
    for c in COMMIT.iter().chain(ORDER_FAULTS.iter()) {
        c.store(0, Ordering::Relaxed);
    }
    COMMIT[12].store(super::FRAMES.load(Ordering::Relaxed), Ordering::Relaxed);
    CRIT_NS.store(0, Ordering::Relaxed);
    CRIT_RUNS.store(0, Ordering::Relaxed);
    super::exec::PARKED_MAX.store(0, Ordering::Relaxed);
    super::exec::PARKED_READ_STOPS.store(0, Ordering::Relaxed);
    for c in IDLE.iter().flatten() {
        c.store(0, Ordering::Relaxed);
    }
    *IDLE_BASE.lock() = ([super::threadcpu::kind_cycles("par"), super::threadcpu::kind_cycles("cpar")], super::FRAMES.load(Ordering::Relaxed));
    *LENGTHS.lock() = [[0; 2]; 6];
    ENDS.lock().clear();
    *LENGTHS_C.lock() = [[0; 2]; 6];
    ENDS_C.lock().clear();
    ENDS_SHORT.lock().clear();
}

/// The workers' idle census line (`DS_IDLE_CENSUS=1`), per flip since the
/// window's start.
fn idle_line() -> String {
    if !super::threadcpu::idle_census() {
        return String::new();
    }
    let (base, f0) = *IDLE_BASE.lock();
    let flips = super::FRAMES.load(Ordering::Relaxed).saturating_sub(f0).max(1) as f64;
    let now = [super::threadcpu::kind_cycles("par"), super::threadcpu::kind_cycles("cpar")];
    let ms = |c: u64| super::threadcpu::ms(c) / flips;
    let v = |k: usize, i: usize| IDLE[k][i].load(Ordering::Relaxed);
    let thread = [ms(now[0].saturating_sub(base[0])), ms(now[1].saturating_sub(base[1]))];
    let runs = [ms(v(0, 2)), ms(v(1, 2))];
    format!(
        "    chunk workers' CPU (graphics, compute queues' workers; ms a flip over {flips:.0} flips): threads {:.1}, {:.1}; in runs {:.1}, {:.1} (of it waiting for chunks' turns {:.1}, {:.1}); outside runs {:.1}, {:.1}; wake-ups {:.0}, {:.0} a flip ({:.0}, {:.0} finding no run)\n",
        thread[0],
        thread[1],
        runs[0],
        runs[1],
        ms(v(0, 3)),
        ms(v(1, 3)),
        thread[0] - runs[0],
        thread[1] - runs[1],
        v(0, 0) as f64 / flips,
        v(1, 0) as f64 / flips,
        v(0, 1) as f64 / flips,
        v(1, 1) as f64 / flips
    )
}

/// One status line ("" before any parallel run).
pub fn status() -> String {
    let runs = RUNS.load(Ordering::Relaxed);
    if runs == 0 && ENDS.lock().is_empty() && ENDS_C.lock().is_empty() {
        return String::new();
    }
    let names = ["<32", "<64", "<192", "<512", "<2048", ">=2048"];
    let lens_of = |l: &Mutex<[[u64; 2]; 6]>| -> Vec<String> { names.iter().zip(l.lock().iter()).map(|(n, x)| format!("{n} {}/{}", x[0], x[1])).collect() };
    let lens = lens_of(&LENGTHS);
    let lens_c = lens_of(&LENGTHS_C);
    let mut ends = ENDS.lock().clone();
    ends.sort_by(|a, b| b.2.cmp(&a.2));
    let mut ends_c = ENDS_C.lock().clone();
    ends_c.sort_by(|a, b| b.2.cmp(&a.2));
    let mut ends_s = ENDS_SHORT.lock().clone();
    ends_s.sort_by(|a, b| b.2.cmp(&a.2));
    let end_name = |w: usize| match w {
        0x130 => "buffer end".to_string(),
        0x131 => "limit".to_string(),
        0x133 => "predicated".to_string(),
        0x134 => "indirect after an event".to_string(),
        w if w >= 0x200 => format!("event {:#x}", w - 0x200),
        w if w >= 0x100 => format!("private {:#x}", w - 0x100),
        w => format!("{w:#x}"),
    };
    let ends: Vec<String> = ends.iter().take(10).map(|(w, r, c)| format!("{} {r}/{c}", end_name(*w))).collect();
    let ends_c: Vec<String> = ends_c.iter().take(10).map(|(w, r, c)| format!("{} {r}/{c}", end_name(*w))).collect();
    let ends_s: Vec<String> = ends_s.iter().take(10).map(|(w, r, c)| format!("{} {r}/{c}", end_name(*w))).collect();
    let mut why = STOP_WHY.lock().clone();
    why.sort_by(|a, b| b.1.cmp(&a.1));
    let why: Vec<String> = why.iter().map(|(w, n)| format!("{w} {n}")).collect();
    let past = if PAST[0].load(Ordering::Relaxed) > 0 {
        let list = |l: &Mutex<Vec<(&'static str, u64)>>| {
            let mut v = l.lock().clone();
            v.sort_by(|a, b| b.1.cmp(&a.1));
            v.iter().map(|(w, n)| format!("{w} {n}")).collect::<Vec<_>>().join(", ")
        };
        let p = |i: usize| PAST[i].load(Ordering::Relaxed);
        format!(
            "    recording past runs: {} runs gone past, {} committed, {} dropped ({}), {} commands recorded past them ({:.1} each), {:.0} us from going past to the stop, then {:.0} us waited for the chunks; stops: {}\n",
            p(0),
            p(1),
            p(2),
            list(&PAST_DROPS),
            p(3),
            p(3) as f64 / p(0).max(1) as f64,
            p(4) as f64 / 1e3 / p(0).max(1) as f64,
            p(5) as f64 / 1e3 / p(0).max(1) as f64,
            list(&PAST_STOPS)
        )
    } else {
        String::new()
    };
    let turns = {
        let q = |i: usize| TURNQ[i].load(Ordering::Relaxed);
        let w = q(0);
        if w == 0 {
            String::new()
        } else {
            let per = |ns: u64| ns as f64 / 1e3 / w as f64;
            let chunks = CHUNKS.load(Ordering::Relaxed).max(1) as f64;
            format!(
                "    chunk turns (mode {}): waited {w} ({} slept), lag from turn passed to running {:.1} us, waits split: main's part or grant {:.1} us, earlier chunk still recording {:.1} us, chain (commits + wakes) {:.1} us, per waiting chunk; futile wakes {:.2} a chunk; prepared before the turn {:.1} us; pre-wakes {} (spin hit {}, spin {:.0} us); capped waits {}\n",
                super::tune::turn_wake(),
                q(1),
                per(q(2)),
                per(q(3)),
                per(q(4)),
                per(q(11)),
                q(5) as f64 / chunks,
                q(6) as f64 / 1e3 / chunks,
                q(7),
                q(8),
                q(9) as f64 / 1e3,
                q(10)
            )
        }
    };
    let steals = {
        let v = |i: usize| STEAL[i].load(Ordering::Relaxed);
        if super::tune::chunk_steal() == 0 && v(0) == 0 {
            String::new()
        } else {
            let ms = |c: u64| c as f64 * 1e3 / super::threadcpu::tsc_hz();
            let n = v(11).max(1);
            format!(
                "    chunk steals (`tune chunk_steal` {}): {} chunks split past {:.1}x their run's mean ({} shares split off: {} taken by idle recorders, {} merged back into the recording before), {:.1} ms recorded by the idle recorders; split chunks posted {}, dropped {} (a share stopped or failed); a split chunk's length on one recorder {:.2} ms on average (most {:.2}), as recorded {:.2} ms (most {:.2}); splits refused {} (too little left)\n",
                super::tune::chunk_steal(),
                v(0),
                super::tune::chunk_steal() as f64 / 10.0,
                v(1),
                v(2),
                v(3),
                ms(v(4)),
                v(11),
                v(9),
                ms(v(5)) / n as f64,
                ms(v(7)),
                ms(v(6)) / n as f64,
                ms(v(8)),
                v(10)
            )
        }
    };
    let share = {
        let v = |i: usize| super::cp::MAIN_SHARE[i].load(Ordering::Relaxed);
        if v(0) == 0 {
            String::new()
        } else {
            let flips = super::FRAMES.load(Ordering::Relaxed).saturating_sub(v(10)).max(1) as f64;
            let runs = v(0) as f64;
            format!(
                "    the graphics CP's own part of its runs (`tune main_share` {}): {} runs, {:.1} own commands a run as planned ({:.1} by `par_weight` alone; {} runs capped, {} commands handed to the workers), {:.0} us a run from its plan to the own part's end ({:.2} ms a flip over {} parts); workers' cost table: {} runs with none measured (misses: a run not seen before), {} some, {} all; {} unknown commands filled at the high estimate\n",
                super::tune::main_share(),
                v(0),
                v(2) as f64 / runs,
                v(1) as f64 / runs,
                v(3),
                v(1).saturating_sub(v(2)),
                v(8) as f64 / 1e3 / v(9).max(1) as f64,
                v(8) as f64 / 1e6 / flips,
                v(9),
                v(4),
                v(5),
                v(6),
                v(7)
            )
        }
    };
    let commit_line = {
        let v = |i: usize| COMMIT[i].load(Ordering::Relaxed);
        let fa = |i: usize| ORDER_FAULTS[i].load(Ordering::Relaxed);
        let crit_runs = CRIT_RUNS.load(Ordering::Relaxed);
        if crit_runs == 0 && v(0) == 0 {
            String::new()
        } else {
            let pushed = (v(2) + v(3)).max(1) as f64;
            let flips = super::FRAMES.load(Ordering::Relaxed).saturating_sub(v(12)).max(1) as f64;
            let crit_ns = CRIT_NS.load(Ordering::Relaxed) as f64;
            format!(
                "    one committer (`tune turn_commit` {}): {} runs, {} chunks parked ({} pushed by main, {} by a worker), pushes {:.1} us a chunk; old path {} (failed {}, split {}, gated {}, across events {}, refused by the pack {}); dropped at a cancel {}; most batches parked on one worker {}; stops for no batch slot with batches parked {}; reads that met parked batches {}; order faults {} (out of order {}, before an earlier part {}, before its turn {}, before main's work {}, lost commit {}); main's wait from the slowest chunk's recording end to its resume {:.1} us a run ({:.2} ms a flip, {} runs)\n",
                super::tune::turn_commit(),
                v(0),
                v(1),
                v(2),
                v(3),
                v(4) as f64 / 1e3 / pushed,
                v(5) + v(6) + v(7) + v(8) + v(9),
                v(5),
                v(6),
                v(7),
                v(8),
                v(9),
                v(10),
                super::exec::PARKED_MAX.load(Ordering::Relaxed),
                v(11),
                super::exec::PARKED_READ_STOPS.load(Ordering::Relaxed),
                (0..5).map(fa).sum::<u64>(),
                fa(0),
                fa(1),
                fa(2),
                fa(3),
                fa(4),
                crit_ns / 1e3 / crit_runs.max(1) as f64,
                crit_ns / 1e6 / flips,
                crit_runs
            )
        }
    };
    past + &commit_line + &th_line() + &turns + &steals + &share + &format!(
        "    parallel runs: {runs} runs ({} split at equal recording cost), {} chunks to workers ({} commands; {} per recorder), {} stopped early ({}), {} cancelled; main waited {} ms for workers (its chunk {:.2}x a worker's), workers {} ms for their turns ({} batch slots added), per chunk: start latency {:.0} us (first chunks), setup {:.1} us, recording {:.0} us ({:.0} commands), closing {:.0} us, submitting and posting {:.1} us; runs seen by length (runs/commands) {}; by end {}; runs under 32 commands by end {}; compute queues' runs by length {}; by end {}{}\n",
        super::cp::PAR_COSTED.load(Ordering::Relaxed),
        CHUNKS.load(Ordering::Relaxed),
        COMMANDS.load(Ordering::Relaxed),
        split(),
        STOPS.load(Ordering::Relaxed),
        why.join(", "),
        CANCELLED.load(Ordering::Relaxed),
        WAIT_NS.load(Ordering::Relaxed) / 1_000_000,
        main_weight(),
        TURN_NS.load(Ordering::Relaxed) / 1_000_000,
        super::exec::WORKER_SLOTS.load(Ordering::Relaxed),
        PHASE_NS[0].load(Ordering::Relaxed) as f64 / STARTS.load(Ordering::Relaxed).max(1) as f64 / 1e3,
        PHASE_NS[1].load(Ordering::Relaxed) as f64 / CHUNKS.load(Ordering::Relaxed).max(1) as f64 / 1e3,
        PHASE_NS[2].load(Ordering::Relaxed) as f64 / CHUNKS.load(Ordering::Relaxed).max(1) as f64 / 1e3,
        COMMANDS.load(Ordering::Relaxed) as f64 / CHUNKS.load(Ordering::Relaxed).max(1) as f64,
        PHASE_NS[3].load(Ordering::Relaxed) as f64 / CHUNKS.load(Ordering::Relaxed).max(1) as f64 / 1e3,
        PHASE_NS[4].load(Ordering::Relaxed) as f64 / CHUNKS.load(Ordering::Relaxed).max(1) as f64 / 1e3,
        lens.join(", "),
        ends.join(", "),
        ends_s.join(", "),
        lens_c.join(", "),
        ends_c.join(", "),
        super::cp::run_passed_line()
    ) + &super::hscensus::line()
        + &idle_line()
        + &{
            let (lo, hi) = (MIN_LOW.load(Ordering::Relaxed), MIN_HIGH.load(Ordering::Relaxed));
            if lo + hi == 0 {
                String::new()
            } else {
                format!(
                    "    graphics split threshold (automatic, `graphics_min`): 32 for {lo} plans while the GPU waited, the fixed one for {hi}, {} switches; the GPU's busy share of the frames now {:.2}
",
                    MIN_SWITCHES.load(Ordering::Relaxed),
                    super::hitch::gpu_busy_share()
                )
            }
        }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn par_share_starts_equal_counts() {
        let ends: Vec<u64> = (1..=10).map(|k| k * 0x10).collect();
        assert_eq!(share_starts(&ends, 1), vec![0x50]);
        assert_eq!(share_starts(&ends, 3), vec![0x20, 0x40, 0x60]);
        assert!(share_starts(&ends, 0).is_empty());
        assert!(share_starts(&ends[..2], 3).is_empty());
    }

    #[test]
    fn par_steal_share_claimed_once() {
        let run = Arc::new(Run::new(Vec::new()));
        let shares = (0..4u64).map(|b| Share { from: b * 16, to: b * 16 + 16, state: Mutex::new(None) }).collect();
        let s = Arc::new(Steal::new(0, shares));
        // (The chunk's own recording at the end of share 0; an idle recorder took share 2.)
        let mut own = Splitter::share(run.clone(), 0, s.clone(), 0);
        assert!(s.claim[2].compare_exchange(SHARE_OPEN, SHARE_TAKEN, Ordering::AcqRel, Ordering::Acquire).is_ok());
        assert_eq!(own.extend(), Some(32));
        assert_eq!(own.last, 1);
        assert_eq!(own.extend(), None);
        // (The idle recorder of share 2 merges share 3, which no one took.)
        let mut thief = Splitter::share(run.clone(), 0, s.clone(), 2);
        assert_eq!(thief.extend(), Some(64));
        assert_eq!(thief.last, 3);
        assert_eq!(thief.extend(), None);
        assert!(s.claim.iter().all(|c| c.load(Ordering::Acquire) != SHARE_OPEN));
    }

    #[test]
    fn par_steal_parts_in_turn_order() {
        let mut run = Run::new(Vec::new());
        assert_eq!((part_of(&run, 0, 0), part_of(&run, 3, 0)), (1, 4));
        run.steal = 20;
        let mut prev = 0;
        for i in 0..8 {
            for b in 0..=MAX_STOLEN {
                let p = part_of(&run, i, b);
                assert!(p > prev);
                prev = p;
            }
        }
    }
}
