//! gfx10 PM4 command processor.
//!
//! Executes command buffers submitted through libSceAgcDriver on a GPU queue
//! thread: register state (context, SH, uconfig), control flow (indirect
//! buffers, COND_EXEC, REWIND, the Agc branch), synchronisation (WAIT_REG_MEM,
//! RELEASE_MEM labels and end-of-pipe interrupts), memory packets (WRITE_DATA,
//! COPY_DATA, DMA_DATA), flips and the private Agc packets
//! (`hle::libs::agc_cmd`).
//!
//! With `DS_GPU=1`, dispatches run on Vulkan (`exec`); the recorded GPU work
//! is completed before any packet that touches memory or synchronizes, so
//! labels and CPU/GPU synchronisation stay ordered as on hardware. Draws are
//! decoded and counted but not rendered yet.

use crate::gpu::native_observe as obs;
use crate::gpu::native_pass::direct::part::{
    C3Port, Claimed, DrawShPath, Identity, NativeUses, Refusal, ShGlobals, ShSource, Stopped, base_ok, card_check, sh_writes,
};
use crate::hle::libs::agc_cmd::{DS_MAGIC, op, pop};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

pub const CTX_BASE: u32 = 0x28000;
pub const SH_BASE: u32 = 0xB000;
pub const UC_BASE: u32 = 0x30000;
const CTX_DWORDS: usize = 0x2000;
const SH_DWORDS: usize = 0x400;
const UC_DWORDS: usize = 0x4000;

pub static DRAWS: AtomicU64 = AtomicU64::new(0);

/// The `indargs` status line's counters (`indargs_line`; relaxed, always on, count only):
/// [packets 0x24, 0x25, 0x2c, 0x38; multi-draw records read, of them zero; single draws with a zero
/// count or instances 0x24, 0x25; indirect draws drawn 0x24, 0x25, multi records; indexed single
/// draws taking `cpu_args_base`, the register path, the redraw `NEEDS_CPU_ARGS` made; SGPR writes of
/// argument values (vertex, instance, id); sync checks by caller [single, multi count, multi
/// records, run], waits by caller, wait time us; index bytes placed, whole index buffer, indexed
/// indirect draws with INDEX_BUFFER_SIZE 0].
static IA: [AtomicU64; 30] = [const { AtomicU64::new(0) }; 30];
const IA_PK: usize = 0;
const IA_MDI: usize = 4;
const IA_ZERO1: usize = 6;
const IA_DRAWN: usize = 8;
const IA_ARGBASE: usize = 11;
const IA_SGPR: usize = 14;
const IA_SYNC: usize = 18;
const IA_SYNC_WAIT: usize = 22;
const IA_SYNC_US: usize = 26;
const IA_IDX: usize = 27;
/// Callers of the sync before an indirect read (`Cp::sync_reads_ind`).
const IAS_SINGLE: usize = 0;
const IAS_MCOUNT: usize = 1;
const IAS_MREC: usize = 2;
const IAS_RUN: usize = 3;
#[inline(always)]
fn ia(i: usize) {
    IA[i].fetch_add(1, Ordering::Relaxed);
}
/// An indexed indirect draw's index bytes (`IA_IDX`): placed (its count of indices), what binding the
/// whole index buffer (INDEX_BUFFER_SIZE) would be, and a draw whose buffer size is 0.
#[inline]
fn ia_index(count: u32, buffer: u32, size: u32) {
    IA[IA_IDX].fetch_add(count as u64 * size as u64, Ordering::Relaxed);
    IA[IA_IDX + 1].fetch_add(buffer as u64 * size as u64, Ordering::Relaxed);
    if buffer == 0 {
        ia(IA_IDX + 2);
    }
}
static IA_SNAP: [AtomicU64; 30] = [const { AtomicU64::new(0) }; 30];
static IA_PREV: parking_lot::Mutex<(u64, u64)> = parking_lot::Mutex::new((0, 0));
pub static DISPATCHES: AtomicU64 = AtomicU64::new(0);
pub static PACKETS: AtomicU64 = AtomicU64::new(0);
pub static EOP_INTERRUPTS: AtomicU64 = AtomicU64::new(0);
/// GPU completions waited for, by the PM4 opcode that required them.
pub static SYNC_BY_OPCODE: [AtomicU64; 256] = [const { AtomicU64::new(0) }; 256];
/// CP effects deferred until earlier GPU work completed, by opcode and why:
/// [end of pipe, after a sync event, behind an earlier deferred effect].
pub static DEFERRED_BY_OPCODE: [[AtomicU64; 3]; 256] = [const { [const { AtomicU64::new(0) }; 3] }; 256];
/// RELEASE_MEM packets by DATA_SEL and INT_SEL (8 x 8).
pub static RELEASE_KINDS: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];
/// Waits passed on a value the waiting queue's own recording batch writes
/// on the GPU (`tune gpu_cp_writes`).
pub static OPEN_PROMISED: AtomicU64 = AtomicU64::new(0);

/// Most frequent synchronizing opcodes (diagnostics).
pub fn sync_summary() -> String {
    let mut v: Vec<(u64, usize)> = SYNC_BY_OPCODE.iter().enumerate().map(|(i, c)| (c.load(Ordering::Relaxed), i)).filter(|x| x.0 > 0).collect();
    v.sort_by(|a, b| b.cmp(a));
    let waits = v.iter().take(6).map(|(n, op)| format!("{op:#x}: {n}")).collect::<Vec<_>>().join(", ");
    let mut d: Vec<(u64, usize, [u64; 3])> = DEFERRED_BY_OPCODE
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let x = [c[0].load(Ordering::Relaxed), c[1].load(Ordering::Relaxed), c[2].load(Ordering::Relaxed)];
            (x.iter().sum(), i, x)
        })
        .filter(|x| x.0 > 0)
        .collect();
    d.sort_by(|a, b| b.cmp(a));
    let deferred = d.iter().take(6).map(|(_, op, x)| format!("{op:#x}: {} end of pipe / {} after sync / {} behind deferred", x[0], x[1], x[2])).collect::<Vec<_>>().join(", ");
    let kinds: Vec<String> = RELEASE_KINDS.iter().enumerate().filter(|(_, c)| c.load(Ordering::Relaxed) > 0).map(|(i, c)| format!("data {} int {}: {}", i / 8, i % 8, c.load(Ordering::Relaxed))).collect();
    format!(
        "{waits}; deferred CP effects {deferred}; RELEASE_MEM by kind {}; waits passed on the own batch's GPU writes {}; label writes recorded while another queue waited (submitted at once) {}",
        kinds.join(", "),
        OPEN_PROMISED.load(Ordering::Relaxed),
        super::exec::LABEL_EARLY.load(Ordering::Relaxed)
    )
}

/// Register file of one queue.
pub struct Regs {
    pub ctx: Vec<u32>,
    pub sh: Vec<u32>,
    pub uc: Vec<u32>,
    track_validity: bool,
    valid: [Vec<u64>; 3],
}

impl Clone for Regs {
    fn clone(&self) -> Self {
        self.snapshot(self.ctx.len(), self.sh.len(), self.uc.len())
    }
}

impl Regs {
    fn new() -> Regs {
        Regs {
            ctx: vec![0; CTX_DWORDS],
            sh: vec![0; SH_DWORDS],
            uc: vec![0; UC_DWORDS],
            track_validity: super::native_pass::requested_at_boot(),
            valid: Default::default(),
        }
    }

    fn snapshot(&self, ctx: usize, sh: usize, uc: usize) -> Self {
        Self {
            ctx: self.ctx[..ctx].to_vec(),
            sh: self.sh[..sh].to_vec(),
            uc: self.uc[..uc].to_vec(),
            track_validity: self.track_validity,
            valid: if self.track_validity { self.valid.clone() } else { Default::default() },
        }
    }

    fn values_mut(&mut self, space: Space) -> &mut Vec<u32> {
        match space { Space::Ctx => &mut self.ctx, Space::Sh => &mut self.sh, Space::Uc => &mut self.uc }
    }

    fn mark_written(&mut self, space: Space, first: usize, end: usize) {
        let bits = &mut self.valid[space as usize];
        let blocks = end.div_ceil(64);
        if bits.len() < blocks { bits.resize(blocks, 0); }
        for (block, word) in bits.iter_mut().enumerate().take(blocks).skip(first / 64) {
            let low = first.saturating_sub(block * 64);
            let high = (end - block * 64).min(64);
            *word |= (u64::MAX << low) & (u64::MAX >> (64 - high));
        }
    }

    fn forget(&mut self, space: Space, index: u32) {
        if let Some(word) = self.valid[space as usize].get_mut(index as usize / 64) {
            *word &= !(1 << (index % 64));
        }
    }

    fn save_context(&self) -> ContextState {
        ContextState {
            words: self.ctx.clone(),
            valid: if self.track_validity { self.valid[Space::Ctx as usize].clone() } else { Vec::new() },
        }
    }

    fn restore_context(&mut self, saved: ContextState) {
        self.ctx = saved.words;
        if self.track_validity {
            self.valid[Space::Ctx as usize] = saved.valid;
        }
    }

    fn reset_context_validity(&mut self) {
        if !self.track_validity {
            return;
        }
        self.valid[Space::Ctx as usize].clear();
        for def in crate::hle::libs::agc_defaults::PUBLIC.iter().chain(crate::hle::libs::agc_defaults::INTERNAL) {
            if matches!(def.table(), 0 | 3) {
                for &(index, _) in def.regs {
                    if (index as usize) < self.ctx.len() {
                        self.mark_written(Space::Ctx, index as usize, index as usize + 1);
                    }
                }
            }
        }
    }
}

pub struct ContextState {
    words: Vec<u32>,
    valid: Vec<u64>,
}

impl Clone for ContextState {
    fn clone(&self) -> Self {
        Self {
            words: self.words.clone(),
            valid: if self.valid.is_empty() { Vec::new() } else { self.valid.clone() },
        }
    }
}

/// The highest register index written so far plus one, per space (context,
/// SH, UCONFIG), over all command processors and chunk states: every register
/// at or above it is zero everywhere, so state snapshots (`ChunkState`) hold
/// only what lies below (the UCONFIG file alone is 64 KiB; a parallel run
/// copied ~20 whole register files).
static HIGH: [std::sync::atomic::AtomicUsize; 3] = [const { std::sync::atomic::AtomicUsize::new(0) }; 3];

fn note_high(space: Space, index: usize) {
    let h = &HIGH[space as usize];
    if index >= h.load(Ordering::Relaxed) {
        h.fetch_max(index + 1, Ordering::AcqRel);
    }
}

fn high(space: Space, cap: usize) -> usize {
    HIGH[space as usize].load(Ordering::Acquire).min(cap)
}

/// Copies a snapshot's registers into `dst` and zeroes the rest up to `hi`
/// (registers the snapshot does not hold were zero when it was taken).
fn copy_prefix(dst: &mut [u32], src: &[u32], hi: usize) {
    let n = src.len().min(dst.len());
    dst[..n].copy_from_slice(&src[..n]);
    let end = hi.min(dst.len());
    if end > n {
        dst[n..end].fill(0);
    }
}

/// `tune plan_check`: [chunk start states checked, those that differed] (the status line of
/// `tune run_cross` prints the second).
static PLAN_CHECK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `tune plan_check`: logs the first registers where a chunk start state made
/// with `put_regs` differs from the one made a register at a time.
fn plan_check_states(a: &ChunkState, b: &ChunkState, at: u64) {
    let (checked, bad) = (&PLAN_CHECK[0], &PLAN_CHECK[1]);
    let n = checked.fetch_add(1, Ordering::Relaxed) + 1;
    let mut diff = Vec::new();
    for (name, x, y) in [("ctx", &a.regs.ctx, &b.regs.ctx), ("sh", &a.regs.sh, &b.regs.sh), ("uc", &a.regs.uc, &b.regs.uc)] {
        for i in 0..x.len().max(y.len()) {
            let (u, v) = (x.get(i).copied().unwrap_or(0), y.get(i).copied().unwrap_or(0));
            if u != v && diff.len() < 6 {
                diff.push(format!("{name}[{i:#x}] {u:#x} against {v:#x}"));
            }
        }
    }
    let stack_differs = match (&a.stack, &b.stack) {
        (Some(a), Some(b)) => a.len() != b.len() || a.iter().zip(b).any(|(a, b)| a.words != b.words),
        (None, None) => false,
        _ => true,
    };
    let other = (a.index_base, a.index_count, a.num_instances, a.draw_indirect_base, a.dispatch_indirect_base) != (b.index_base, b.index_count, b.num_instances, b.draw_indirect_base, b.dispatch_indirect_base) || stack_differs;
    if !diff.is_empty() || other {
        if bad.fetch_add(1, Ordering::Relaxed) < 20 {
            crate::warn!("gpu: plan_check: chunk start at {at:#x}: {} (other fields differ: {other})", diff.join(", "));
        }
    } else if n % 10000 == 0 {
        crate::info!("gpu: plan_check: {n} chunk start states checked, {} differed", bad.load(Ordering::Relaxed));
    }
}

/// Writes `count` registers of a snapshot from `first` (growing it) with the
/// dwords at `a` (`put_reg` for each, in one copy).
fn put_regs(regs: &mut Regs, space: Space, cap: usize, first: usize, f: &Fetched, a: u64, count: usize) {
    if count == 0 || first >= cap {
        return;
    }
    let end = (first + count).min(cap);
    let v = regs.values_mut(space);
    if end > v.len() {
        v.resize(end, 0);
    }
    let dst = &mut v[first..end];
    match f.slice(a, dst.len()) {
        Some(src) => dst.copy_from_slice(src),
        None => {
            for (j, d) in dst.iter_mut().enumerate() {
                *d = f.rd(a + 4 * j as u64);
            }
        }
    }
    if regs.track_validity {
        regs.mark_written(space, first, end);
    }
    note_high(space, end - 1);
}

/// Writes register `i` of a snapshot (growing it), notes the index.
#[inline]
fn put_reg(regs: &mut Regs, space: Space, cap: usize, i: usize, val: u32) {
    put_reg_with_witness::<true>(regs, space, cap, i, val);
}

// Indirect draws predict SH values from memory. Those writes invalidate any prior witness.
#[inline]
fn put_reg_with_witness<const WITNESSED: bool>(regs: &mut Regs, space: Space, cap: usize, i: usize, val: u32) {
    if i >= cap {
        return;
    }
    let v = regs.values_mut(space);
    if i >= v.len() {
        v.resize(i + 1, 0);
    }
    v[i] = val;
    if regs.track_validity {
        regs.mark_written(space, i, i + 1);
        if !WITNESSED {
            regs.forget(space, i as u32);
        }
    }
    note_high(space, i);
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Space {
    Ctx,
    Sh,
    Uc,
}

/// Draws, those with the last draw's context registers on the same command
/// processor, and of those the ones with its programs and primitive type too
/// (`Cp::draw`; `draw_state_line`).
pub static DRAW_STATE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Runs of draws with the last draw's context registers, programs and
/// primitive type, by length (1, 2, 3-4, 5-8, 9-16, 17-32, more): [runs,
/// draws].
static DRAW_RUNS: [[AtomicU64; 2]; 7] = [const { [const { AtomicU64::new(0) }; 2] }; 7];

fn note_draw_run(n: u32) {
    if n == 0 {
        return;
    }
    let k = match n {
        1 => 0,
        2 => 1,
        3..=4 => 2,
        5..=8 => 3,
        9..=16 => 4,
        17..=32 => 5,
        _ => 6,
    };
    DRAW_RUNS[k][0].fetch_add(1, Ordering::Relaxed);
    DRAW_RUNS[k][1].fetch_add(n as u64, Ordering::Relaxed);
}

/// `profile reset`: `DRAW_STATE` and `DRAW_RUNS`.
pub fn reset_draw_state() {
    for c in DRAW_STATE.iter().chain(DRAW_RUNS.iter().flatten()) {
        c.store(0, Ordering::Relaxed);
    }
}

/// For the status report (`DRAW_STATE`, `DRAW_RUNS`).
pub fn draw_state_line() -> String {
    let d: Vec<u64> = DRAW_STATE.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    if d[0] == 0 {
        return String::new();
    }
    let runs: Vec<String> = ["1", "2", "3-4", "5-8", "9-16", "17-32", ">32"]
        .iter()
        .zip(DRAW_RUNS.iter())
        .map(|(l, r)| format!("{l}: {} runs, {} draws", r[0].load(Ordering::Relaxed), r[1].load(Ordering::Relaxed)))
        .collect();
    format!(
        "    draws with the last draw's context registers: {} of {} ({:.1}%), {} with its programs and primitive type too ({:.1}%); runs of such draws by length: {}\n",
        d[1],
        d[0],
        100.0 * d[1] as f64 / d[0] as f64,
        d[2],
        100.0 * d[2] as f64 / d[0] as f64,
        runs.join(", ")
    )
}

/// Chains of repeatable draws ended, by the opcode of the packet that ended
/// them (`keeps_repeat`; the status line's top ones).
pub static REPEAT_ENDS: [AtomicU64; 256] = [const { AtomicU64::new(0) }; 256];
/// The last value given out as a `Cp::ps_epoch` (unique over all command processors).
static PS_EPOCH: AtomicU64 = AtomicU64::new(0);

/// The opcodes that ended most chains of repeatable draws (`REPEAT_ENDS`).
pub fn repeat_ends_line() -> String {
    let mut v: Vec<(u64, usize)> = REPEAT_ENDS.iter().enumerate().map(|(k, c)| (c.load(Ordering::Relaxed), k)).filter(|x| x.0 > 0).collect();
    v.sort_unstable_by(|a, b| b.cmp(a));
    v.iter().take(6).map(|(c, k)| format!("{k:#x} {c}")).collect::<Vec<_>>().join(", ")
}

type SerialPackets = fn(&mut Cp, u64, u32, Option<&mut super::native_pass::handover::Occurrence>);
type ChunkPackets = fn(&mut Cp, u64, u64, &mut Option<Box<super::par::Splitter>>) -> Option<u64>;

const CAPTURE_NONE: u8 = 0;
const CAPTURE_A7: u8 = 1;
const CAPTURE_SPOT: u8 = 2;

struct PacketLoops {
    serial: SerialPackets,
    serial_marked: SerialPackets,
    chunk: ChunkPackets,
    chunk_bounded: ChunkPackets,
}

impl PacketLoops {
    const fn new<const CAPTURE: u8, const STREAMOUT: bool>() -> Self {
        Self {
            serial: if STREAMOUT { Cp::run_body_with_streamout::<false, CAPTURE> } else { Cp::run_body::<false, CAPTURE, false> },
            serial_marked: if STREAMOUT { Cp::run_body_with_streamout::<true, CAPTURE> } else { Cp::run_body::<true, CAPTURE, false> },
            chunk: if STREAMOUT { Cp::run_chunk_in_with_streamout::<false, CAPTURE> } else { Cp::run_chunk_in::<false, CAPTURE, false> },
            chunk_bounded: if STREAMOUT { Cp::run_chunk_in_with_streamout::<true, CAPTURE> } else { Cp::run_chunk_in::<true, CAPTURE, false> },
        }
    }
}

pub struct Cp {
    handover_rewinds: super::native_pass::handover::Rewinds,
    pub name: String,
    // Chosen from startup state. Each loop calls its specialized packet path directly.
    packet_loops: PacketLoops,
    /// Outcome of the last draw (frame captures; no allocation per draw).
    pub last_draw: std::borrow::Cow<'static, str>,
    /// `DS_ARGS_CHECK`: the address and words the indirect draw being executed read.
    args_checked: Option<(u64, [u32; 5])>,
    /// The last packet was an indexed indirect draw with GPU-read arguments
    /// that the executor can repeat (`tune draw_repeat`): no other packet
    /// (but NOPs) since, so the registers are the same.
    repeat_ok: bool,
    /// A context register changed value since the last draw (measurement:
    /// `DRAW_STATE`), and the last draw's vertex and pixel programs and
    /// primitive type.
    ctx_dirty: bool,
    /// A register of the pixel program (its address, RSRC1/2 or user data: shader registers
    /// 0x08-0x2B) changed value since the last draw.
    ps_dirty: bool,
    /// Names the context registers and the pixel program's registers of the last draw: a
    /// new value from `PS_EPOCH` at each draw that finds one of them changed
    /// (`Exec::ps_epoch`: a pixel stage that reads no memory is then the same stage).
    ps_epoch: u64,
    last_draw_progs: (u64, u64, u32),
    /// Draws in the current run of draws with the last draw's context
    /// registers, programs and primitive type (`note_draw_run`).
    same_run: u32,
    pub compute: bool,
    pub regs: Regs,
    index_base: u64,
    index_count: u32,
    num_instances: u32,
    draw_indirect_base: u64,
    dispatch_indirect_base: u64,
    native_span: super::native_pass::direct::span::SpanRecord,
    /// The whole Spot depth pass (`native_pass::packet::whole`): idle unless an armed window found a pass in this buffer.
    whole: super::native_pass::packet::whole::WholeCp<ChunkState>,
    markers: Vec<String>,
    ctx_stack: Vec<ContextState>,
    /// A worker whose chunk began with a context stack (`ChunkState::stack`): its state at the
    /// chunk's end carries the stack too.
    stack_run: bool,
    /// Address of the packet being executed / address being polled.
    cur_packet: u64,
    /// Opcode of the packet being executed (private packets: 0x100 + op).
    cur_opcode: u32,
    waiting_on: u64,
    /// Set while the CP polls memory (WAIT_REG_MEM): submitters must not
    /// wait for this queue then (the label may come from them).
    pub wait_flag: Option<&'static std::sync::atomic::AtomicBool>,
    unknown_seen: HashSet<u32>,
    notes_seen: HashSet<&'static str>,
    depth: u32,
    /// Vulkan executor (created on the first dispatch when enabled).
    /// Boxed: commands take it out of the processor and put it back (one
    /// pointer moved per draw and dispatch, not the whole executor).
    exec: Option<Box<super::exec::Exec>>,
    exec_failed: bool,
    /// Front end 2's view of this queue (`fe2::views_on`; the graphics
    /// queue's and its workers' with `fe2::gfx_views`): advanced at its
    /// synchronization points (`fe2_sync`), a worker's set from its run.
    fe2_view: Option<Arc<std::sync::atomic::AtomicU32>>,
    /// A partial flush / acquire was requested: the next CP memory write
    /// must wait for the GPU work before it.
    fence_pending: bool,
    /// The last such request: its EVENT_WRITE event type, 64 ACQUIRE_MEM
    /// (diagnosis: `exec::CPW_FENCES`).
    fence_kind: u8,
    /// SET_PREDICATION state for packets with the predicate bit.
    pred: Option<Pred>,
    /// When the title submitted the command buffer being executed.
    pub submitted_at: Option<Instant>,
    /// Another command buffer follows this one at once (the title's
    /// submission holds more, or its next submission is queued): its end
    /// need not submit the batch (`tune cmdbuf_merge`).
    pub more_follows: Option<Box<dyn Fn() -> bool + Send>>,
    pub next_in_submission: bool,
    /// The queue's number of the title submission being run (set by the
    /// queue's worker), and where to run from again when what was recorded
    /// past a label wait in an earlier submission is dropped (`take_rewind_sub`:
    /// submission, buffer, address; the worker keeps the submissions such a
    /// stretch runs through).
    pub sub_index: u64,
    /// `tune ingest`: the open stretch of serial commands (commands, start tick, title submission).
    cen_ser: (u32, u64, u64),
    rewind_sub: Option<(u64, usize, u64)>,
    /// Stage preparations made ahead for the commands after a label wait
    /// (`scan_through`), in packet order.
    ahead: std::collections::VecDeque<AheadCmd>,
    /// The executing command's preparations made ahead (taken by the
    /// executor through `take_ahead`; [vertex, pixel] or [compute, -]).
    cur_ahead: std::cell::RefCell<[Option<Arc<super::ahead::Slot>>; 2]>,
    /// The scan's copies of the SH and context register files (kept to
    /// avoid allocations).
    scan_regs: std::cell::RefCell<(Vec<u32>, Vec<u32>)>,
    /// The fetched buffer's base, the packet after the dispatch about to
    /// execute and the buffer's end (`tune compile_ahead`): scanned when
    /// the dispatch's pipeline is missing (`prefetch_compiles`).
    compile_ctx: std::cell::Cell<Option<(u64, u64, u64, bool, Option<u64>)>>,
    /// The buffer, the packet after it and the buffer's end of the label
    /// wait about to execute (`tune wait_ahead`): scanned if it blocks.
    wait_ctx: Option<(Fetched, u64, u64)>,
    /// A parallel run in progress (`gpu::par`).
    par: Option<ParRun>,
    /// The last WAIT_REG_MEM passed on a GPU queue's write (a promise, an
    /// open promise of this queue, a latched CP write): no CPU write
    /// released it, so it ends no copy-cache epoch (`tune epoch_gpu_waits`).
    last_wait_gpu: bool,
    /// How the last WAIT_REG_MEM passed (its `label_event` kind; diagnostics).
    last_wait_kind: u8,
    /// Its comparison function (diagnostics: `EPOCH_REPEATS`).
    last_wait_func: u32,
    /// Front end 2: per label this queue's waits
    /// passed on as released by the CPU, the value then, the distinct
    /// values seen, and whether each was greater than the one before.
    passed: HashMap<u64, (u64, u32, bool)>,
    /// The view of the writer of the promise the last WAIT_REG_MEM passed on
    /// (0: this queue's own open promise; front end 2).
    last_wait_epoch: u32,
    /// The end of the last run the planner found too short (no new plan
    /// until execution passes it: each command would scan the rest again).
    par_skip: (u64, u64),
    /// Its commands (`tune cp_classes`: serial commands by run length).
    par_skip_n: usize,
    /// Why its scan ended (`PlanScan::why`; `tune cp_phases`: serial commands by why).
    par_skip_why: usize,
    /// The next run planned before the stretch past a run settled (`plan_ahead`).
    pre_plan: Option<Box<PrePlan>>,
    /// `tune pipe_runs`: `par_plan` plans a pipelined next run (`ParRun::gated`; its mode, 1 or
    /// 3; 0: not); the run to be planned at a stop "next run" once settled (`PipeNext`); ns the
    /// last `past_settle` waited for its run's chunks.
    gating: u8,
    pipe_next: Option<Box<PipeNext>>,
    settle_wait_ns: u64,
    /// The serial run being watched (`RUN_EPOCHS`): its end, its epoch when
    /// planned, when.
    run_watch: Option<(u64, u32, Instant)>,
    /// This command processor's chunk workers.
    par_pool: super::par::Pool,
    /// A worker's per-command recording cost in its chunk (`tune par_cost`).
    pub chunk_costs: Option<Vec<u32>>,
    /// `tune chunk_steal`: a worker's split of its chunk once it overruns (`par::Splitter`).
    pub chunk_split: Option<Box<super::par::Splitter>>,
    /// A worker's chunk: its slowest command (TSC cycles with the state packets before it,
    /// opcode, packet) and its commands (the flight recorder's longest chunk of a flip).
    pub chunk_slow: (u64, u32, u64),
    pub chunk_cmds: u64,
    /// A parallel worker: the label waits its run holds (`par::Run::
    /// passed_waits`).
    pub chunk_waits: std::sync::Arc<[u64]>,
    /// A parallel worker (`tune run_cross` 3): the run holds graphics CP writes, release labels
    /// and label waits met by a write earlier in the run; the waits' packets (ascending, the
    /// `own_waits`). None: an ordinary run (`par::Run::x3_own`).
    pub x3_own: Option<std::sync::Arc<[u64]>>,
    /// A parallel worker (`tune rc3_label`, `par::Run::label`): 1 or 2, the run's crossed label writes
    /// are kept as entries for the main command processor (`l3_labels`) instead of written on the GPU.
    l3_label: u8,
    l3_labels: Vec<super::par::LabelEntry>,
    /// The main graphics CP (`tune run_cross`, counters only): the label it wrote last by
    /// WRITE_DATA or RELEASE_MEM (address, `last_seq_now` after it) until its wait or another label.
    self_lbl: Option<(u64, u64)>,
    /// The stretch `handshake_census` scanned last: its buffer's end and
    /// its end.
    hs_until: (u64, u64),
    /// Per-command recording costs of the parallel runs seen, by run
    /// signature (`tune par_cost`).
    run_costs: HashMap<u64, RunCost>,
    /// The frame `run_costs` was last pruned in (at most once a frame: a
    /// vista's runs keep it above its bound).
    run_costs_pruned: u64,
    /// Its state while it records past a run or a label wait into held
    /// batches (`past_start`; None: recording as usual).
    pub(super) held: Option<Box<HeldCp>>,
    /// The graphics queue's command processor (`gpu-gfx`).
    main_gfx: bool,
    /// The scout's command processor (`gpu::scout`, `tune ingest_scout`): plans, never executes.
    scout: bool,
    /// The graphics queue's committer runs this command processor (`gpu::core2`): no parallel
    /// runs, no stretches past waits.
    core2: bool,
    /// Core2: the planner wrote the title's timestamps of the pieces being run.
    core2_ts_planned: bool,
    /// Core2: a recorder's command processor (`gpu::core2::recorder`).
    core2_rec: bool,
    /// Lane RCS2 (`tune core2_rcs` 2): this command processor's packets close record classes (counting only).
    pub(super) rcs_cls: bool,
    /// Core2 lane PASS (`tune core2_pass` 1): the recorder records a mixed piece: its loop goes through events,
    /// acquires, register writes and the title's timestamps, and an event keeps its barrier at a batch's start.
    core2_seg: bool,
    /// Core2: waits this command processor passed without finding the label met or promised at
    /// once: [blocked, passed on a missed write ('M'), passed on a counter that moved on ('K')].
    /// The committer redoes the results recorded ahead when it rises (`planner::redo_after`).
    core2_slow: [u64; 3],
    /// Scout: the timestamp addresses its scan passed, and where its scan broke.
    scout_ts: Vec<u64>,
    scan_brk: u64,
    /// Scout: label waits its scan passed after the run's last command (cut from `passed`).
    scout_trim: Vec<(u64, u64, bool)>,
    /// `tune ingest_scout` 3: the timestamps this command processor's own scan wrote for the run.
    ts_log: Vec<u64>,
    /// When this command processor's last label wait ended (the lead of a run planned after it).
    last_label_end: Option<Instant>,
    /// The check of the scout's plan being used, until its run's chunks are planned.
    scout_cur: Option<Box<ScoutCheck>>,
    /// A scan-only plan of the scout taken at `plan_ahead`, for `par_plan` (the same run).
    scout_keep: Option<Box<ScoutKeep>>,
    /// The key of the last scout lookup (one per run) and what it found.
    scout_looked: (u64, usize, u64),
    scout_look: Option<ScoutLook>,
    /// The label of the wait that ended the scout's plan, as the last take check read it (packet,
    /// value): modes 1 and 3 tell a label released after the check from a differing plan.
    scout_end_seen: Option<(u64, u64)>,
    /// Recording past a parallel run (`tune past_runs`).
    past: Option<Box<Past>>,
    /// Recording past a label wait (`Cp::past_wait_ok`), and whether such a
    /// stretch is settling (its wait is waited for normally then).
    past_wait: Option<Box<PastWait>>,
    settling: bool,
    /// (Saved-frame tool.) The wait recording went on past: (packet, how often this queue had reached it), for its settle.
    rel_nth: Option<(u64, u32)>,
    /// This command processor records a chunk of a held or gated run (its own state is never past a wait): set by
    /// `held_chunk_begin` and `gated_chunk_begin`, cleared by `chunk_start`. The clip stamp refuses its draws.
    held_run: bool,
    /// Wait evidence outlives speculative state, chunk resets and rewinds.
    stamp_timeline: super::native_pass::clip::stamp::pw::Timeline,
    stamp_run: Option<Option<super::native_pass::clip::stamp::pw::RunPrefix>>,
    /// Label waits the stretch past a label wait passed on memory (`held_wait`, a held run's
    /// planning): label, 64-bit, compare function, mask, reference. A write of one by a batch
    /// submitted meanwhile drops the stretch only when the wait no longer passes at the
    /// settle (`past_wait_settle`; since 2026-11-17: 41-79 stretches of ~650 a 13 s turning
    /// window at Castlewall were dropped for such a read, each followed by waits not gone
    /// past, FINDINGS.md).
    held_polls: Vec<(u64, bool, u32, u64, u64)>,
    /// The index of the submission's command buffer being run (set by the
    /// queue's worker), and where the worker is to run from next when what
    /// was recorded past a run is dropped in a later buffer than the run's
    /// (`take_rewind`: buffer, address).
    pub cur_buf: usize,
    rewind: Option<(usize, u64)>,
    /// P3 (`tune overlap`, `exec::overlap`): a compute CP's stretch past a wait for another
    /// queue's batch; the census's would-be stretch (since, commands, kind); when the armed
    /// dispatch began.
    ov: Option<Box<OvStretch>>,
    ov_cen: Option<(Instant, u64, u8)>,
    ov_t: Option<Instant>,
}

/// P3 (`tune overlap`): a compute command processor recording past a wait for another queue's
/// batch (`Cp::ov_started`): where it began (the dispatch packet), what is put back if it is
/// dropped, its journal (`exec::overlap::journal_begin`).
struct OvStretch {
    at: u64,
    state: ChunkState,
    stack: Vec<ContextState>,
    markers: Vec<String>,
    pred: Option<Pred>,
    fence_pending: bool,
    began: Instant,
    jid: u64,
}

/// The recording cost of a parallel run's commands as its workers measured
/// it (TSC cycles, smoothed over the times the run was seen; NaN: not
/// measured yet), and the frame it was last planned in.
struct RunCost {
    costs: Vec<f32>,
    seen: u64,
}

/// Splits commands [main_n, n) into `m` chunks of about equal summed cost
/// (`costs` per command), each of at least `min` commands: the first command
/// of each chunk. None without costs for all of them.
fn cost_firsts(costs: &[f32], main_n: usize, n: usize, m: usize, min: usize) -> Option<Vec<usize>> {
    let region = costs.get(main_n..n)?;
    if m < 2 || region.iter().any(|c| !c.is_finite()) || n - main_n < m * min {
        return None;
    }
    let total: f64 = region.iter().map(|&c| c as f64).sum();
    if total <= 0.0 {
        return None;
    }
    let mut firsts = Vec::with_capacity(m);
    firsts.push(main_n);
    let mut acc = 0.0;
    for (j, &c) in region.iter().enumerate() {
        let k = firsts.len();
        if k == m {
            break;
        }
        acc += c as f64;
        if acc >= total * k as f64 / m as f64 {
            let lo = firsts[k - 1] + min;
            let hi = n - (m - k) * min;
            firsts.push((main_n + j + 1).clamp(lo, hi));
        }
    }
    while firsts.len() < m {
        let k = firsts.len();
        firsts.push((firsts[k - 1] + min).min(n - (m - k) * min));
    }
    firsts.windows(2).all(|w| w[1] >= w[0] + min).then_some(firsts)
}

/// The main command processor's own commands of a run of `n` split for `m` workers' chunks of
/// at least `min` commands (`Cp::plan_chunks`): `w` (`par::main_weight`) times a worker's share
/// by count, at most `cap` with `tune main_share` (0: no cap), and at least one (the command the
/// run is planned at, which this command processor executes next).
fn main_part(n: usize, m: usize, w: f64, min: usize, cap: usize) -> usize {
    let by_weight = ((n as f64 * w / (w + m as f64)).round() as usize).clamp(min, n - m * min);
    if cap > 0 {
        by_weight.min(cap)
    } else {
        by_weight
    }
}

/// The run's costs with its workers' commands [main_n, n) that were never measured (a chunk's
/// rest after a stop, recorded by the main command processor) at 1.25x the mean of those
/// measured: a high estimate, so a chunk with unknown commands gets fewer (`tune main_share`).
fn fill_unknown_costs(costs: &[f32], main_n: usize, n: usize) -> Vec<f32> {
    let mut v = costs.to_vec();
    let Some(region) = v.get_mut(main_n..n) else { return v };
    let (sum, known) = region.iter().filter(|c| c.is_finite()).fold((0.0f64, 0usize), |(s, k), &c| (s + c as f64, k + 1));
    if known == 0 {
        return v;
    }
    let est = (1.25 * sum / known as f64) as f32;
    for c in region.iter_mut().filter(|c| !c.is_finite()) {
        *c = est;
    }
    v
}

/// `tune main_share`'s counters (the graphics command processor): [0 runs planned, 1 its own
/// commands by `par_weight` alone, 2 its own commands as planned, 3 runs whose own part was
/// capped, 4 runs with no workers' command measured (cost-table misses), 5 some measured, 6 all,
/// 7 unknown commands filled at the high estimate, 8 ns from a run's plan to its own part's end,
/// 9 own parts timed so, 10 the flip count at the last reset].
pub static MAIN_SHARE: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

/// The planned recording cost (TSC cycles) of each worker chunk of a run split at `firsts`
/// (`cost_firsts`; `n` commands): the flight recorder's longest chunk against its plan.
fn chunk_cost_sums(costs: &[f32], firsts: &[usize], n: usize) -> Vec<u64> {
    (0..firsts.len())
        .map(|j| {
            let end = firsts.get(j + 1).copied().unwrap_or(n).min(costs.len());
            costs.get(firsts[j]..end).map_or(0.0, |c| c.iter().filter(|x| x.is_finite()).map(|&x| x as f64).sum::<f64>()) as u64
        })
        .collect()
}

/// The commands of a chunk's packets [from, to) (`tune chunk_steal`, `par::Splitter`): the
/// address after each command, as the planner's `ends` (`plan_scan`; multi-draws on the
/// graphics queue, as `run_chunk` counts them).
pub(super) fn chunk_command_ends(from: u64, to: u64, compute: bool) -> Vec<u64> {
    let f = Fetched::new(from, 0);
    let mut ends = Vec::new();
    let mut c = from;
    while c < to && valid(c, 4) {
        let h = f.rd(c);
        match h >> 30 {
            3 => {}
            2 => {
                c += 4;
                continue;
            }
            _ => break,
        }
        let count = (h >> 16) & 0x3FFF;
        if count == 0x3FFF {
            c += 4;
            continue;
        }
        let opc = (h >> 8) & 0xFF;
        let next = c + 4 * (count as u64 + 2);
        if next > to {
            break;
        }
        if is_command(opc) || (!compute && matches!(opc, op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI)) {
            ends.push(next);
        }
        c = next;
    }
    ends
}

/// Walks a chunk's state `st` over the packets [from, to) as the planner walks a run's chunk
/// starts (`Cp::plan_chunks`): the start state of a share split off at `to` (`tune
/// chunk_steal`).
pub(super) fn walk_chunk_state(st: &mut ChunkState, from: u64, to: u64, checked: bool) -> bool {
    if checked { walk_chunk_state_in::<true>(st, from, to) }
    else { walk_chunk_state_in::<false>(st, from, to) }
}

fn walk_chunk_state_in<const CHECKED: bool>(st: &mut ChunkState, from: u64, to: u64) -> bool {
    let f = Fetched::new(from, 0);
    let mut c = from;
    while c < to && valid(c, 4) {
        let h = f.rd(c);
        if CHECKED && (h >> 30 == 0 || !planner_packet_fits(c, to, h)) { return false; }
        if h >> 30 == 2 {
            c += 4;
            continue;
        }
        let count = (h >> 16) & 0x3FFF;
        if count == 0x3FFF {
            c += 4;
            continue;
        }
        let n = count as u64 + 1;
        let at = c;
        let opc = (h >> 8) & 0xFF;
        let regs = match opc {
            op::SET_CONTEXT_REG | op::SET_CONTEXT_REG_INDEX => Some((Space::Ctx, CTX_DWORDS)),
            op::SET_SH_REG | op::SET_SH_REG_INDEX => Some((Space::Sh, SH_DWORDS)),
            op::SET_UCONFIG_REG | op::SET_UCONFIG_REG_INDEX => Some((Space::Uc, UC_DWORDS)),
            _ => None,
        };
        match regs {
            Some((space, cap)) if n >= 2 => {
                put_regs(&mut st.regs, space, cap, (f.rd(at + 4) & 0xFFFF) as usize, &f, at + 8, (n - 1) as usize);
            }
            _ if Cp::acts_on_state(opc) => Cp::apply_state::<false>(st, opc, n, &|i: u64| planner_word::<CHECKED>(&f, at, n, i)),
            _ => {}
        }
        c += 4 * (n + 1);
    }
    !CHECKED || c == to
}

/// The context registers' clear-state values: zero, except the registers
/// with a non-zero Agc register default (see `Cp::clear_context`).
fn context_defaults() -> &'static [(u32, u32)] {
    static DEFAULTS: std::sync::OnceLock<Vec<(u32, u32)>> = std::sync::OnceLock::new();
    DEFAULTS.get_or_init(|| {
        let mut v = Vec::new();
        for def in crate::hle::libs::agc_defaults::PUBLIC.iter().chain(crate::hle::libs::agc_defaults::INTERNAL) {
            if matches!(def.table(), 0 | 3) {
                v.extend(def.regs.iter().filter(|r| r.1 != 0).copied());
            }
        }
        v
    })
}

/// `clear_context` on a walked state.
/// One context-state operation (`pop::CONTEXT_STATE`) on a chunk walk's state and stack, as
/// `Cp::walk_packet` follows it (`tune run_cross` 2; `plan_scan` kept a pop from emptiness).
fn walk_ctx_op(st: &mut ChunkState, stack: &mut Vec<ContextState>, o: u32) {
    match o {
        0 => walk_clear(st),
        1 => stack.push(st.regs.save_context()),
        2 => {
            if let Some(c) = stack.pop() {
                st.regs.restore_context(c);
            }
        }
        3 => {
            stack.push(st.regs.save_context());
            walk_clear(st);
        }
        _ => {}
    }
}

fn walk_clear(st: &mut ChunkState) {
    st.regs.ctx.fill(0);
    st.regs.reset_context_validity();
    for &(i, val) in context_defaults() {
        put_reg(&mut st.regs, Space::Ctx, CTX_DWORDS, i as usize, val);
    }
}

/// A command processor's state as `Cp::walk_state` follows it.
#[derive(Clone)]
pub struct WalkState {
    pub st: ChunkState,
    /// The context-state stack (`pop::CONTEXT_STATE`).
    pub stack: Vec<ContextState>,
    /// SH registers indirect draws set from their arguments.
    pub unknown: Vec<u32>,
    /// Memory writes of the walked packets whose values are known before
    /// they execute (WRITE_DATA, RELEASE_MEM): (address, value, bytes; 0
    /// bytes: a timestamp, value unknown), in order.
    pub labels: Vec<(u64, u64, u8)>,
    /// The FLIP packet the walk stopped before: (address, bytes).
    pub flip: Option<(u64, u64)>,
}

impl WalkState {
    /// Registers that differ from `other`'s: (space 0 ctx / 1 sh / 2 uc,
    /// index), SH registers in `unknown` left out; and whether the CP's own
    /// fields and stack depth agree.
    pub fn diff(&self, other: &WalkState) -> (Vec<(usize, u32)>, bool) {
        let mut out = Vec::new();
        let spaces = [(&self.st.regs.ctx, &other.st.regs.ctx), (&self.st.regs.sh, &other.st.regs.sh), (&self.st.regs.uc, &other.st.regs.uc)];
        for (k, (a, b)) in spaces.iter().enumerate() {
            let n = a.len().max(b.len());
            for i in 0..n {
                let (x, y) = (a.get(i).copied().unwrap_or(0), b.get(i).copied().unwrap_or(0));
                if x != y && !(k == 1 && (self.unknown.contains(&(i as u32)) || other.unknown.contains(&(i as u32)))) {
                    out.push((k, i as u32));
                }
            }
        }
        let fields = self.st.index_base == other.st.index_base
            && self.st.index_count == other.st.index_count
            && self.st.num_instances == other.st.num_instances
            && self.st.draw_indirect_base == other.st.draw_indirect_base
            && self.st.dispatch_indirect_base == other.st.dispatch_indirect_base
            && self.stack.len() == other.stack.len();
        (out, fields)
    }
}

/// The limit the run planners take at `cur` in a buffer whose run limit is `limit`, with the whole Spot pass's state:
/// `live` (a pass is pending or open in this root buffer), `next_bind` (the next pending bind) and `open` (a pass is open).
/// Off (`live` false) the limit is unchanged, so planning is as it was. With a pass open nothing is planned (None): a run
/// across the close would leave a stretch the close could not settle. At depth 1 with a bind ahead of `cur` inside the
/// limit, the limit is the bind (the same clip as the diagnostic handover edge): every planned run ends at or before it, so
/// the CP reaches the bind with at most a settled stretch. A bind at `cur` is the loop-top step's, not a clip.
#[inline]
fn bind_plan_limit(limit: u64, cur: u64, depth: u32, live: bool, next_bind: Option<u64>, open: bool) -> Option<u64> {
    if !live { return Some(limit); }
    if open { return None; }
    match next_bind {
        Some(bind) if depth == 1 && bind > cur && bind < limit => Some(bind),
        _ => Some(limit),
    }
}

/// What the CP does at a pending bind that lies at `cur` (depth 1, a pass pending), before the pass is tried.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BindStop {
    /// Nothing to settle (no bind here, or no stretch): the pass is tried as it is.
    Leave,
    /// A stretch past a parallel run is open: it settles first (the run's chunks collected and checked, the stretch
    /// committed or dropped).
    Settle,
}

/// The stop at a pending bind: only a stretch past a run settles. A label-wait or overlap stretch is not forced (the
/// pass is refused as `pass_cp_not_serial`, as a diagnostic boundary never forces a label wait either).
#[inline]
fn bind_stop(next_bind: Option<u64>, cur: u64, past: bool, past_wait: bool, ov: bool) -> BindStop {
    if next_bind == Some(cur) && past && !past_wait && !ov { BindStop::Settle } else { BindStop::Leave }
}

/// The CP as the whole Spot pass needs it (`native_pass::packet::whole::Port`).
impl super::native_pass::packet::whole::Port for Cp {
    type State = ChunkState;
    type B = super::exec::Exec;

    fn serial(&self) -> Result<(), &'static str> {
        use super::native_pass::packet::whole::name::NOT_SERIAL;
        let plain = self.main_gfx && !self.compute && self.depth == 1 && self.par.is_none() && self.past.is_none()
            && self.past_wait.is_none() && self.ov.is_none() && self.held.is_none() && self.rewind.is_none()
            && self.rewind_sub.is_none() && self.native_span.hi == 0;
        let exec = self.exec.as_ref().filter(|e| !e.stopped && !e.is_deferred());
        if plain && exec.is_some() { Ok(()) } else { Err(NOT_SERIAL) }
    }

    fn place(&self) -> (u32, u32) { (self.cur_buf as u32, current_submission() as u32) }

    fn ctx(&self, index: u32) -> Option<u32> { self.checked_reg(Space::Ctx, index) }

    fn save(&self) -> ChunkState { self.chunk_state() }

    fn restore(&mut self, state: &ChunkState) { self.set_chunk_state(state) }

    fn backend(&mut self) -> Option<&mut super::exec::Exec> { self.exec.as_deref_mut() }

    /// The accepted entry this CP is in: the identity the bind's inputs are built for (F1).
    fn accepted(&self, epoch: u64) -> Option<super::native_pass::packet::depth_pass::Accepted> {
        Some(super::native_pass::packet::depth_pass::Accepted { epoch, queue: super::GFX, submission: current_submission(),
            entry: self.cur_buf as u32 })
    }

    /// The CP's indirect-buffer path at the packet it is on: the root buffer's own words are depth 0 with no callers. A
    /// nested buffer's caller addresses are not kept, so there is no path to give for it.
    fn ib_path(&self) -> Option<(u8, [u64; super::native_pass::clip::stamp::reach::PATH])> {
        (self.depth == 1).then_some((0, [0; super::native_pass::clip::stamp::reach::PATH]))
    }
}

/// The command-processor state a chunk of a parallel run starts from and
/// ends with (`gpu::par`).
#[derive(Clone)]
pub struct ChunkState {
    regs: Regs,
    index_base: u64,
    index_count: u32,
    num_instances: u32,
    draw_indirect_base: u64,
    dispatch_indirect_base: u64,
    /// The context-state stack (`pop::CONTEXT_STATE`), for the runs that cross context pushes and
    /// pops (`tune run_cross` 2); None: the command processor's own stays as it is.
    stack: Option<Vec<ContextState>>,
}

/// A parallel run in progress: chunk i + 1 starts at `starts[i]` and is
/// chunk i of `run` (the workers'); it ends where the next starts (the last
/// at `end`). `next`: the chunk to collect next.
struct ParRun {
    starts: Vec<u64>,
    end: u64,
    next: usize,
    run: Arc<super::par::Run>,
    c3_handoff: Option<super::native_pass::packet::C3Handoff>,
    /// How long the main command processor waited for the workers so far.
    waited_ns: u64,
    /// The run holds flushes or cache actions (`par_event`): later CP
    /// writes follow the GPU work before them.
    sync: bool,
    /// Its signature (`tune par_cost`; 0: not timed).
    sig: u64,
    /// What its chunks' batches write (`DS_RUN_PROBE` only).
    writes: super::ranges::Ranges,
    /// The state at its end, walked when it was planned (`tune
    /// past_runs`), and the SH registers its last chunk's indirect draws set
    /// from their arguments (a draw that hands its start instance to Vulkan,
    /// `tune cpu_args_base`, leaves them as they were: not compared).
    end_state: Option<ChunkState>,
    end_unknown: Vec<u32>,
    /// The command buffer and title submission it lies in.
    buf: usize,
    sub: u64,
    /// Planned inside a stretch past a label wait (`par::Run::held`, `held_collect`).
    held: bool,
    /// Its stretch settled before all its chunks were collected (`past_wait_settle`).
    unheld: Option<Box<Unheld>>,
    /// A pipelined next run (`tune pipe_runs` 1 and 3, `par::Run::gated`): planned at the stop
    /// "next run" of a stretch past a run, the stretch still held; the stretch settles at its
    /// first collect (`Cp::run`) or an earlier stop (`past_settle`), before any turn.
    gated: bool,
    /// A run across events (`par::Run::ev`): the writes of the chunk that stopped last, before
    /// its stop (its part's writes with what this command processor records of it next).
    ev_prefix: Option<super::ranges::Ranges>,
    /// `tune ingest`: its census row, closed when the run goes (`CenRow`'s drop).
    cen: Option<CenRow>,
    /// `tune run_guard`: a chunk collected so far stopped before an image-cache note (its tail,
    /// recorded here, notes), and the run's would-cancel counted (mode 2, once a run).
    guard_stopped: bool,
    guard_counted: bool,
}

/// A run's census row (`flightrec::run_planned`) and the run (for its helpers' recording):
/// closed when its `ParRun` is dropped, on every path a run ends (collected, cancelled, held
/// collect, its past stretch settled or dropped, a gated run cancelled).
struct CenRow(u64, Arc<super::par::Run>);

impl Drop for CenRow {
    fn drop(&mut self) {
        super::flightrec::run_done(self.0, self.1.cen_wk.load(Ordering::Relaxed));
    }
}

/// The run to be planned at a stop "next run" once its stretch settled (`tune pipe_runs`): where
/// (command, buffer, submission), the run before it (`par::Run::prev`) and, for the census
/// (mode 2: `want`), what the stretch's held work wrote and noted before it settled, then what the run
/// before wrote and the images pending once it settled (`par::Run::prior`).
struct PipeNext {
    from: u64,
    buf: usize,
    sub: u64,
    prev: u64,
    want: bool,
    census: Option<(Arc<super::ranges::Ranges>, Arc<HashMap<super::images::ImageKey, u8>>)>,
    prior: Option<(Arc<super::ranges::Ranges>, Arc<HashSet<super::images::ImageKey>>)>,
    /// `tune pipe_cp`'s census: the indirect arguments of the run, counted once at the settle.
    args: Vec<(u64, u64)>,
}

/// `tune run_events`: the main command processor's record of part `part` of the run `pr` ends (its
/// own part, or the rest of a stopped chunk): the part's writes are known (`par::RunWrites`), its
/// executor's note of them begun again for the next part (`keep`) or ended.
fn ev_publish(exec: &mut Option<Box<super::exec::Exec>>, pr: &mut ParRun, part: usize, keep: bool) {
    let Some(reg) = pr.run.ev.as_deref() else { return };
    let mut w = exec.as_mut().and_then(|e| e.ev_acc_take(keep)).unwrap_or_default();
    if let Some(p) = pr.ev_prefix.take() {
        w.extend(&p);
    }
    reg.publish(part, w);
}

/// A held run whose stretch settled before all its chunks were collected (`Cp::
/// past_wait_settle`): its remaining chunks go to the GPU as they are collected, each checked as
/// the stretch was (`Cp::unheld_collect`): its CPU reads against what other queues wrote during
/// the stretch (`writes`), its images' pending clears and reloads, its placed ranges at the
/// label's epoch (`need`; pages the stretch uploaded, `up`, count as current).
struct Unheld {
    writes: super::ranges::Ranges,
    need: Option<u32>,
    up: HashSet<u64>,
}

/// What the planner's scan of a run found (`Cp::plan_scan`): its commands' ends, the
/// indirect arguments read in it, the label waits it holds (packet, label, 64-bit), those a
/// write earlier in the run meets, its CP writes (packet, address, bytes), whether it holds
/// flushes or cache actions, its signature (packet headers), why it ends and where.
struct PlanScan {
    ends: Vec<u64>,
    args: Vec<(u64, u64)>,
    passed: Vec<(u64, u64, bool)>,
    own_waits: Vec<u64>,
    cp_writes: Vec<(u64, u64, u64)>,
    sync: bool,
    sig: u64,
    why: usize,
    run_end: u64,
    /// The events it goes across (`tune run_events`) by `RUN_EVENT_TYPES` kind, and the
    /// commands it holds in stretches between them shorter than a run (each such stretch a
    /// run of its own before, recorded by the command processor alone).
    ev: [u32; RUN_EVENT_KINDS],
    serial: u32,
    /// The first event it goes across (its packet; u64::MAX: none): CPU reads after it are
    /// checked against the GPU writes of the run's earlier parts (`par::RunWrites`).
    first_ev: u64,
    /// What `tune run_cross` let it cross: [ACQUIRE_MEM, PS partial flush, VS partial flush,
    /// context push or pop, DISPATCH_INDIRECT after a crossed event] (counted once it is split).
    xc: [u32; 5],
    /// What `tune run_cross` 3 let it cross: [WRITE_DATA to memory, RELEASE_MEM label write,
    /// RELEASE_MEM without a write, label waits met by a write earlier in the run] (counted once
    /// it is split).
    x3: [u32; 4],
    /// `dumpflip`/cutback: the `why` that ended the scan when the run was cut back to a pended event (0: not).
    cut: usize,
}

/// A split run's chunks (`Cp::plan_chunks`): the main command processor's command count,
/// each worker chunk's first command and start, their start states, the state at the run's
/// end (`tune past_runs`) with the SH registers its indirect draws set, and the signature
/// with the count (`tune par_cost`).
struct PlanChunks {
    main_n: usize,
    firsts: Vec<usize>,
    starts: Vec<u64>,
    states: Vec<Box<ChunkState>>,
    end_state: Option<ChunkState>,
    end_unknown: Vec<u32>,
    sig: u64,
    /// Each worker chunk's planned recording cost (TSC cycles; empty: not split at measured
    /// costs, or the flight recorder off).
    expect: Vec<u64>,
}

/// The next parallel run planned before the run recorded past is collected (`Cp::plan_ahead`,
/// since 2026-11-18): made at the stop "next run" while that run's chunks may still record,
/// taken by `par_plan` when it plans the same run in the same command buffer and submission
/// from the same state.
struct PrePlan {
    from: u64,
    end: u64,
    buf: usize,
    sub: u64,
    start: ChunkState,
    scan: PlanScan,
    chunks: PlanChunks,
    /// Taken from the scout (`gpu::scout`): what the command processor still checks at its use.
    scout: Option<Box<ScoutCheck>>,
}

/// What the command processor checks of a scout's plan before it uses it (`Cp::scout_find`,
/// `Cp::par_plan`): the inputs the scout read when it planned that can have changed since.
pub(super) struct ScoutCheck {
    /// The planner's switches and counts (`Cp::scout_cfg`).
    cfg: u64,
    /// The run's bytes, [from, end of the packet that ended the scan), and their hash.
    range: (u64, u64),
    hash: u64,
    /// The timestamps the scan passed (addresses, in order): written by the command processor.
    ts: Vec<u64>,
    /// The label wait that ended the scan (packet, 64-bit), which must still fail.
    end_wait: Option<(u64, bool)>,
    /// Label waits the scan passed after the run's last command (not in `PlanScan::passed`),
    /// which must still pass.
    trim: Vec<(u64, u64, bool)>,
    /// What the chunk walk read from memory: (address, value).
    reads: Vec<(u64, u32)>,
    /// The SH registers indirect draws set from arguments, in the scout's walk when it planned.
    unknown: Vec<u32>,
    /// When it was filed; whether a label wait before it was not released then.
    filed: Instant,
    spec: bool,
}

/// A run planned by the scout (`gpu::scout`): filed under (submission, command buffer, start).
pub(super) struct ScoutPlan {
    key: (u64, usize, u64),
    end: u64,
    handover_generation: Option<u64>,
    scan: PlanScan,
    /// The split run's chunks and the state it started from (None: not split).
    chunks: Option<PlanChunks>,
    start: Option<ChunkState>,
    /// The indirect bases the scan used.
    bases: (u64, u64),
    check: Box<ScoutCheck>,
    bytes: usize,
}

impl ScoutPlan {
    pub(super) fn key(&self) -> (u64, usize, u64) {
        self.key
    }

    /// Its size in memory, about.
    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(super) fn is_split(&self) -> bool {
        self.chunks.is_some()
    }

    pub(super) fn is_spec(&self) -> bool {
        self.check.spec
    }
}

/// A scan-only plan of the scout taken at the stop "next run" (`Cp::plan_ahead`), kept for
/// `Cp::par_plan`, which plans the same run next.
struct ScoutKeep {
    from: u64,
    end: u64,
    buf: usize,
    sub: u64,
    scan: PlanScan,
    check: Box<ScoutCheck>,
}

/// A scout lookup's result, until the run's split is known (`Cp::scout_look_done`).
struct ScoutLook {
    ready: bool,
    lead_ok: bool,
    margin_us: u32,
}

/// Where the scout's walk of a command buffer stopped (`Cp::scout_buffer`).
pub(super) enum ScoutStop {
    Fence,
    /// The buffer's end.
    End,
    /// Before a FLIP packet; the walk goes on after it, at this address.
    Flip(u64),
    /// A run planned at the packet where the walk goes on.
    Plan(Box<ScoutPlan>, u64),
    /// A packet whose effect cannot be known (the cause).
    Break(&'static str),
}

thread_local! {
    /// The memory words the scout's chunk walk reads (`walk_rd32`; None: not recording).
    static WALK_READS: std::cell::RefCell<Option<Vec<(u64, u32)>>> = const { std::cell::RefCell::new(None) };
    /// Core2 (`tune core2_ind`): the walk leaves the records of eligible indirect draws unread.
    static WALK_IND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether an indirect draw packet names no SGPR the CPU would have to fill from its record: no
/// base-vertex location, the start instance in the vertex stage's user data or not named.
/// (`opcode` one of the four indirect draws; `p` its words.)
fn ind_eligible(st: &ChunkState, opcode: u32, p: &dyn Fn(u64) -> u32) -> bool {
    const GS_USER_DATA: u32 = 0x8C;
    let multi = matches!(opcode, op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI);
    let (vtx_loc, mut inst_loc) = if multi { (p(1) & 0xFFFF, p(2) & 0xFFFF) } else { (p(1) & 0xFFFF, p(1) >> 16) };
    if inst_loc == 0 {
        let r = ScanRegs { sh: &st.regs.sh, ctx: &st.regs.ctx };
        inst_loc = crate::hle::libs::agc::instance_offset_slot(super::shaders::ngg_addr_of(&r)).map_or(0, |s| 0x8C + s);
    }
    vtx_loc == 0 && (inst_loc == 0 || (GS_USER_DATA..GS_USER_DATA + 32).contains(&inst_loc))
}

/// A word of memory the walk of a command stream reads (indirect draws' arguments, loaded
/// registers). The scout's walks (`REC`) read only mapped memory and keep what they read.
#[inline(always)]
unsafe fn walk_rd32<const REC: bool>(a: u64) -> u32 {
    if !REC {
        return unsafe { rd32(a) };
    }
    let v = if guest_readable(a, 4) { unsafe { rd32(a) } } else { 0 };
    WALK_READS.with(|r| {
        if let Some(l) = r.borrow_mut().as_mut() {
            l.push((a, v));
        }
    });
    v
}

/// A hash of command dwords (four lanes of multiply and xor over eight bytes each).
fn hash_dwords(w: &[u32]) -> u64 {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut h = [K, 0xC2B2_AE3D_27D4_EB4F, 0x1656_67B1_9E37_79F9, 0x27D4_EB2F_1656_67C5];
    let mut it = w.chunks_exact(8);
    for c in &mut it {
        for (k, l) in h.iter_mut().enumerate() {
            let v = c[2 * k] as u64 | (c[2 * k + 1] as u64) << 32;
            *l = (*l ^ v).wrapping_mul(K).rotate_left(29);
        }
    }
    let mut t = w.len() as u64;
    for &x in it.remainder() {
        t = (t ^ x as u64).wrapping_mul(K).rotate_left(29);
    }
    (h[0] ^ h[1].rotate_left(13) ^ h[2].rotate_left(27) ^ h[3].rotate_left(41) ^ t).wrapping_mul(K)
}

/// Runs planned ahead (`Cp::plan_ahead`): [made, taken, not taken (another run, a dropped
/// stretch, another state), ns making them].
static PLAN_AHEAD: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The graphics command processor recording past a parallel run before
/// collecting its chunks (`Cp::past_start`): the run, and what is put back
/// if what it recorded past the run is dropped.
struct Past {
    pr: ParRun,
    end_state: ChunkState,
    end_unknown: Vec<u32>,
    /// Whether it may go on into the submission's later command buffers.
    across: bool,
    stack: Vec<ContextState>,
    markers: Vec<String>,
    pred: Option<Pred>,
    fence_pending: bool,
    began: Instant,
}

/// The graphics command processor recording past a wait on a label a
/// compute queue wrote last (`Cp::past_wait_start`): the wait, and what is
/// put back if what it recorded past it is dropped.
struct PastWait {
    control: u32,
    a: u64,
    wide: bool,
    reference: u64,
    mask: u64,
    /// The wait's packet, the command buffer holding it and its
    /// submission.
    at: u64,
    buf: usize,
    sub: u64,
    state: ChunkState,
    stack: Vec<ContextState>,
    markers: Vec<String>,
    pred: Option<Pred>,
    fence_pending: bool,
    began: Instant,
    /// Packets since the label was last looked at.
    ticks: u32,
    /// Held runs (`tune held_runs`): the stretch's share of front end 2's uploads (`par::
    /// new_run_id`; 0: none) and the part the command processor records now (`Exec::
    /// fe2_share`); the commit's segments in program order; per worker (`par::Pool::get`), the
    /// batches of collected chunks its executor holds; held runs planned.
    share: u64,
    part: u32,
    segs: Vec<HeldSeg>,
    counts: Vec<usize>,
    runs: u32,
    /// The share is in use (from the stretch's first held run: `Cp::par_plan`).
    sharing: bool,
}

/// A segment of a stretch's held work, in program order (`Cp::held_commit`): the command
/// processor's closed batches up to this count, or a held run's chunk (its worker and its
/// batches, the first ones that worker's executor holds after earlier segments').
enum HeldSeg {
    Cp(usize),
    Chunk(usize, usize),
}

/// Held runs (`tune held_runs`): [runs planned, worker chunks, chunks stopped, chunk batches
/// submitted at commits, ns waited for chunks, runs cancelled, stretches with held runs
/// committed, dropped, commands planned for the workers, batches left in workers' executors at
/// a commit (none expected), runs not planned (fast clears pending, indirect arguments its held
/// work writes), plannings that stopped the stretch, the stretch's own fast clears applied at a
/// held run's start, chunks collected after their stretch settled, of them dropped, stretches
/// without held runs by the backoff].
pub static HELD_RUNS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];

/// Recording past label waits (`Cp::past_wait_ok`): [stretches begun,
/// committed, dropped, commands recorded past the waits, ns from a wait to
/// its settling, settled once the label was promised, settled at a stop,
/// ns the stops waited for the label].
pub static PAST_WAITS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// Label polls of stretches past label waits kept at their settle (`Cp::past_wait_settle`):
/// [polls kept, stretches they would have dropped].
pub static PAST_POLLS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static PAST_WAIT_STOPS: parking_lot::Mutex<Vec<(&'static str, u64)>> = parking_lot::Mutex::new(Vec::new());
static PAST_WAIT_DROPS: parking_lot::Mutex<Vec<(&'static str, u64)>> = parking_lot::Mutex::new(Vec::new());
/// The graphics CP's waits on labels queue 0x50 wrote last that did not pass at once and were
/// not gone past, by the first condition of `past_wait_ok` that failed (`past_wait_not`).
static PAST_WAIT_NOT: parking_lot::Mutex<Vec<(&'static str, u64)>> = parking_lot::Mutex::new(Vec::new());
/// Held runs' chunks collected after their stretch settled and dropped, by reason (`Cp::unheld_collect`).
static HELD_DROPS: parking_lot::Mutex<Vec<(&'static str, u64)>> = parking_lot::Mutex::new(Vec::new());

fn note_why(l: &parking_lot::Mutex<Vec<(&'static str, u64)>>, why: &'static str) {
    let mut g = l.lock();
    match g.iter_mut().find(|x| x.0 == why) {
        Some(x) => x.1 += 1,
        None => g.push((why, 1)),
    }
}

/// Clears the statistics of recording past label waits (`profile reset`).
pub fn past_wait_reset() {
    for c in PAST_WAITS.iter().chain(PAST_POLLS.iter()) {
        c.store(0, Ordering::Relaxed);
    }
    PAST_SKIPPED.store(0, Ordering::Relaxed);
    PAST_WAIT_STOPS.lock().clear();
    PAST_WAIT_DROPS.lock().clear();
    PAST_WAIT_NOT.lock().clear();
    HELD_DROPS.lock().clear();
    for c in HELD_RUNS.iter().chain(super::exec::HELD_RUN_STOPS.iter()).chain(super::exec::PAST_REPAIRS.iter()) {
        c.store(0, Ordering::Relaxed);
    }
}

/// Per label address gone past: (its stretches' recent drop rate in 1/1024,
/// waits not gone past since the last probe) (`tune past_backoff`).
static PAST_BACKOFF: parking_lot::Mutex<Option<HashMap<u64, (u32, u32)>>> = parking_lot::Mutex::new(None);
/// Waits not gone past because their label's stretches were dropped.
static PAST_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// Whether a wait on label `a` may be gone past: while most of its recent
/// stretches were dropped, only every `past_backoff`-th wait (a probe).
fn past_backoff_pass(a: u64) -> bool {
    let probe = super::tune::past_backoff() as u32;
    if probe == 0 {
        return true;
    }
    let mut g = PAST_BACKOFF.lock();
    let Some(e) = g.as_mut().and_then(|m| m.get_mut(&(a & !7))) else { return true };
    if e.0 < 512 {
        return true;
    }
    e.1 += 1;
    if e.1 >= probe {
        e.1 = 0;
        return true;
    }
    PAST_SKIPPED.fetch_add(1, Ordering::Relaxed);
    false
}

/// Per label address: the recent drop rate of its stretches with held runs (1/1024) and
/// stretches without them since the last probe (`tune held_runs`): a label whose stretches
/// drop with held runs (they read further ahead than the command processor alone, e.g. what
/// queue 0x50 writes before its label at Castlewall Front) goes on without them, probing every
/// 16th stretch.
static HELD_BACKOFF: parking_lot::Mutex<Option<HashMap<u64, (u32, u32)>>> = parking_lot::Mutex::new(None);

/// Whether a stretch past a wait on label `a` may plan held runs (`HELD_BACKOFF`).
fn held_backoff_pass(a: u64) -> bool {
    let mut g = HELD_BACKOFF.lock();
    let Some(e) = g.as_mut().and_then(|m| m.get_mut(&(a & !7))) else { return true };
    if e.0 < 512 {
        return true;
    }
    e.1 += 1;
    if e.1 >= 16 {
        e.1 = 0;
        return true;
    }
    HELD_RUNS[15].fetch_add(1, Ordering::Relaxed);
    false
}

/// A stretch with held runs past a wait on label `a` was dropped or committed (`HELD_BACKOFF`).
fn held_backoff_note(a: u64, dropped: bool) {
    let mut g = HELD_BACKOFF.lock();
    let e = g.get_or_insert_with(HashMap::new).entry(a & !7).or_insert((0, 0));
    e.0 = e.0 * 3 / 4 + if dropped { 256 } else { 0 };
}

/// A stretch past a wait on label `a` was dropped (`dropped`) or committed:
/// the label's drop rate, each outcome weighing a fourth.
fn past_backoff_note(a: u64, dropped: bool) {
    let mut g = PAST_BACKOFF.lock();
    let e = g.get_or_insert_with(HashMap::new).entry(a & !7).or_insert((0, 0));
    e.0 = e.0 * 3 / 4 + if dropped { 256 } else { 0 };
}

/// Per label address gone past: the CPU reads of its dropped stretches that
/// other queues wrote meanwhile (most recent last, at most PAST_CONFLICTS_MAX;
/// e.g. the indirect arguments of particle draws queue 0x50 writes before
/// its label). A later stretch past a wait on that label stops before such
/// a read and settles once the label passes, keeping what it recorded, where
/// reading it would drop the stretch (FINDINGS.md 2026-10-27 late night).
/// Each with the flip it was learned at and its hold's doublings: past its
/// hold (`tune past_conflict_hold` flips, doubled each time the same read
/// drops a stretch again, up to 32x) a stretch goes past it again (a
/// conflict learned once, e.g. during a load, stopped every later stretch:
/// 0-271 stops a window by boot, ~1 ms each, FINDINGS.md 2026-10-29).
static PAST_CONFLICTS: parking_lot::Mutex<Option<HashMap<u64, Vec<PastConflict>>>> = parking_lot::Mutex::new(None);
const PAST_CONFLICTS_MAX: usize = 16;

#[derive(Clone, Copy)]
struct PastConflict {
    read: (u64, u64),
    learned: u64,
    level: u32,
}

fn past_conflicts_note(a: u64, reads: &[(u64, u64)]) {
    if reads.is_empty() {
        return;
    }
    let frame = super::FRAMES.load(Ordering::Relaxed);
    let mut g = PAST_CONFLICTS.lock();
    let v = g.get_or_insert_with(HashMap::new).entry(a & !7).or_default();
    for &r in reads {
        let level = match v.iter().position(|c| c.read == r) {
            Some(i) => (v.remove(i).level + 1).min(5),
            None => 0,
        };
        v.push(PastConflict { read: r, learned: frame, level });
    }
    if v.len() > PAST_CONFLICTS_MAX {
        let n = v.len() - PAST_CONFLICTS_MAX;
        v.drain(..n);
    }
}

/// Whether `reads` overlap a read that dropped a stretch past a wait on
/// label `a` within its hold.
fn past_conflicts_hit(a: u64, reads: &[(u64, u64)]) -> bool {
    let g = PAST_CONFLICTS.lock();
    let Some(v) = g.as_ref().and_then(|m| m.get(&(a & !7))) else { return false };
    let (hold, frame) = (super::tune::past_conflict_hold(), super::FRAMES.load(Ordering::Relaxed));
    reads.iter().any(|&(x, n)| v.iter().any(|c| x < c.read.0 + c.read.1 && c.read.0 < x + n && (hold == 0 || frame < c.learned + (hold << c.level))))
}

/// The counters at the frame window's start (`past_wait_window_clause`).
static PAST_WINDOW: parking_lot::Mutex<Option<[u64; 9]>> = parking_lot::Mutex::new(None);

/// The frame window's stretches past label waits per flip, how many were
/// dropped and settled at a stop, and their commands: one clause of the
/// `frames at` line ("" without stretches).
pub fn past_wait_window_clause(flips: u64) -> String {
    let now: [u64; 9] = std::array::from_fn(|i| if i < 8 { PAST_WAITS[i].load(Ordering::Relaxed) } else { PAST_SKIPPED.load(Ordering::Relaxed) });
    let Some(w0) = PAST_WINDOW.lock().replace(now) else { return String::new() };
    let d: [u64; 9] = std::array::from_fn(|i| now[i].saturating_sub(w0[i]));
    if d[0] == 0 && d[8] == 0 {
        return String::new();
    }
    let flips = flips.max(1) as f64;
    format!(
        "; past label waits per flip: {:.1} stretches ({:.1} dropped, {:.1} settled at a stop), {:.0} commands each, {:.1} waits not gone past after drops",
        d[0] as f64 / flips,
        d[2] as f64 / flips,
        d[6] as f64 / flips,
        d[3] as f64 / d[0].max(1) as f64,
        d[8] as f64 / flips
    )
}

/// One status line ("" before any stretch past a label wait).
pub fn past_wait_status() -> String {
    let p = |i: usize| PAST_WAITS[i].load(Ordering::Relaxed);
    if p(0) == 0 {
        return String::new();
    }
    let list = |l: &parking_lot::Mutex<Vec<(&'static str, u64)>>| {
        let mut v = l.lock().clone();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        v.iter().map(|(w, n)| format!("{w} {n}")).collect::<Vec<_>>().join(", ")
    };
    let n = p(0).max(1) as f64;
    format!(
        "    recording past label waits: {} stretches, {} committed, {} dropped ({}; {} waits not gone past after drops), {} commands recorded past the waits ({:.1} each), {:.0} us from a wait to its settling; settled once promised {}, at a stop {} ({}; {:.0} us waited for the label there on average); checked again at their label for a later epoch {} ({} ranges, {} stale, {:.0} us each); hot pages of small bindings uploaded as they are when the stretch runs: {} runs, {} pages\n",
        p(0),
        p(1),
        p(2),
        list(&PAST_WAIT_DROPS),
        PAST_SKIPPED.load(Ordering::Relaxed),
        p(3),
        p(3) as f64 / n,
        p(4) as f64 / 1e3 / n,
        p(5),
        p(6),
        list(&PAST_WAIT_STOPS),
        p(7) as f64 / 1e3 / p(6).max(1) as f64,
        super::exec::PAST_CHECKS[0].load(Ordering::Relaxed),
        super::exec::PAST_CHECKS[1].load(Ordering::Relaxed),
        super::exec::PAST_CHECKS[2].load(Ordering::Relaxed),
        super::exec::PAST_CHECKS[3].load(Ordering::Relaxed) as f64 / 1e3 / super::exec::PAST_CHECKS[0].load(Ordering::Relaxed).max(1) as f64,
        super::exec::PAST_HOT[0].load(Ordering::Relaxed),
        super::exec::PAST_HOT[1].load(Ordering::Relaxed)
    ) + &{
        let l = list(&PAST_WAIT_NOT);
        if l.is_empty() {
            String::new()
        } else {
            format!("    the graphics CP's waits on queue 0x50's labels not gone past, by why: {l}
")
        }
    } + &{
        let r = |i: usize| super::exec::PAST_REPAIRS[i].load(Ordering::Relaxed);
        if r(0) == 0 {
            String::new()
        } else {
            format!("    stale pages uploaded before their stretch (`tune past_repair`): {} stretches, {} runs, {} pages\n", r(0), r(1), r(2))
        }
    } + &{
        let k = |i: usize| PAST_POLLS[i].load(Ordering::Relaxed);
        if k(1) == 0 {
            String::new()
        } else {
            format!("    label waits passed on memory kept at their stretch's settle: {} waits in {} stretches a batch submitted meanwhile would have dropped\n", k(0), k(1))
        }
    } + &{
        let n = super::exec::COMMITS_AFTER.load(Ordering::Relaxed);
        if n == 0 { String::new() } else { format!("    committed stretches whose first batch waits for their label's writer: {n}\n") }
    } + &held_runs_line()
}

/// The held runs' clause of the status ("" without any).
fn held_runs_line() -> String {
    let h = |i: usize| HELD_RUNS[i].load(Ordering::Relaxed);
    if h(0) == 0 && h(10) == 0 && h(11) == 0 {
        return String::new();
    }
    format!(
        "    held runs (`tune held_runs`): {} runs planned in stretches ({} worker chunks, {} commands planned for them; {:.0} us waited for a chunk on average), {} chunks stopped, {} runs cancelled, {} runs not planned (clears pending or arguments of its held work), {} plannings stopped the stretch; stretches with held runs: {} committed, {} dropped; {} chunk batches submitted at commits ({} left in the workers' executors); chunks stopped reading held work before their run {}, using an image it clears {} or overwrote {} ({} of its fast clears applied at a run's start); chunks collected after their stretch settled {} ({} dropped: {}); stretches without held runs after drops {}\n",
        h(0),
        h(1),
        h(8),
        h(4) as f64 / 1e3 / h(1).max(1) as f64,
        h(2),
        h(5),
        h(10),
        h(11),
        h(6),
        h(7),
        h(3),
        h(9),
        super::exec::HELD_RUN_STOPS[0].load(Ordering::Relaxed),
        super::exec::HELD_RUN_STOPS[1].load(Ordering::Relaxed),
        super::exec::HELD_RUN_STOPS[2].load(Ordering::Relaxed),
        h(12),
        h(13),
        h(14),
        {
            let mut v = HELD_DROPS.lock().clone();
            v.sort_by(|a, b| b.1.cmp(&a.1));
            v.iter().map(|(w, n)| format!("{w} {n}")).collect::<Vec<_>>().join(", ")
        },
        h(15)
    )
}

/// Two command-processor states are the same (registers past the shorter
/// one's held count zero), SH registers `sh_skip` left out.
fn chunk_states_equal(a: &ChunkState, b: &ChunkState, sh_skip: &[u32]) -> bool {
    let same = |x: &[u32], y: &[u32]| {
        let m = x.len().min(y.len());
        x[..m] == y[..m] && x[m..].iter().all(|&v| v == 0) && y[m..].iter().all(|&v| v == 0)
    };
    let sh = if sh_skip.is_empty() {
        same(&a.regs.sh, &b.regs.sh)
    } else {
        let n = a.regs.sh.len().max(b.regs.sh.len());
        (0..n).all(|i| sh_skip.contains(&(i as u32)) || a.regs.sh.get(i).copied().unwrap_or(0) == b.regs.sh.get(i).copied().unwrap_or(0))
    };
    same(&a.regs.ctx, &b.regs.ctx)
        && sh
        && same(&a.regs.uc, &b.regs.uc)
        && a.index_base == b.index_base
        && a.index_count == b.index_count
        && a.num_instances == b.num_instances
        && a.draw_indirect_base == b.draw_indirect_base
        && a.dispatch_indirect_base == b.dispatch_indirect_base
        && match (&a.stack, &b.stack) {
            (Some(x), Some(y)) => x.len() == y.len() && x.iter().zip(y).all(|(u, v)| same(&u.words, &v.words)),
            _ => true,
        }
}

/// Commands per chunk at least (a third of `tune par_min`, the commands a
/// run needs to be split, when that is below 192), and at most per
/// parallel run.
const PAR_CHUNK_MIN: usize = 64;
const PAR_MAX: usize = 8192;

/// `Cp::run_pass`, `Cp::compute_pass`: a timestamp, a label wait (met in
/// memory), a CP write, a label wait met by a write earlier in the run.
const RUN_PASS_TS: u8 = 1;
const RUN_PASS_WAIT: u8 = 2;
const COMPUTE_PASS_WRITE: u8 = 3;
const RUN_PASS_WAIT_OWN: u8 = 4;
/// `Cp::gfx_pass` (`tune run_cross` 3): a RELEASE_MEM label write, a RELEASE_MEM without data or
/// interrupt, a label wait a write earlier in the run does not meet (it ends the run).
const GFX_PASS_LABEL: u8 = 5;
const GFX_PASS_NONE: u8 = 6;
const GFX_PASS_END: u8 = 7;
/// Runs' held packets (`Cp::run_pass`, `Cp::compute_pass`): CP writes
/// workers performed, label waits passed by split runs (their effect
/// applied when planned), timestamps and label waits workers recorded in
/// their chunks.
pub static RUN_PASSED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The status line's part for `RUN_PASSED` (empty while it counted nothing).
pub fn run_passed_line() -> String {
    let v: Vec<u64> = RUN_PASSED.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    if v.iter().all(|&x| x == 0) {
        return run_events_part();
    }
    format!("; runs' held packets: label waits passed when planned {}, timestamps recorded by workers {}, label waits passed by workers {}, CP writes performed by workers {} (chunks stopped reading an earlier chunk's {}); batches of labels and stamps kept open into a run {}", v[1], v[2], v[3], v[0], super::exec::RUN_WRITE_STOPS.load(Ordering::Relaxed), PRE_RUN_KEPT.load(Ordering::Relaxed)) + &plan_ahead_part() + &run_events_part()
}

/// The runs' status line's part for `PLAN_AHEAD` (empty while none was made).
fn plan_ahead_part() -> String {
    let v: Vec<u64> = PLAN_AHEAD.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    if v[0] == 0 {
        return String::new();
    }
    format!("; runs planned ahead {} ({:.1} us each), taken {}, not taken {}", v[0], v[3] as f64 / v[0] as f64 / 1e3, v[1], v[2]) + &super::par::pipe_part()
}

/// Batches with no command, writing labels and stamps only, that went on as
/// the graphics command processor's own part of a run (`Cp::par_plan`).
pub static PRE_RUN_KEPT: AtomicU64 = AtomicU64::new(0);

/// Command-buffer ends that left the batch open (`tune cmdbuf_merge`).
pub static CMDBUF_MERGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn is_command(op: u32) -> bool {
    matches!(op, op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT)
}

/// Packets that leave a run open (state only; see `Cp::scan_commands`).
/// Flushes and cache actions that compute queues' parallel runs keep inside
/// them (front end 2: their chunks keep a barrier in the batch and order
/// later CP writes after the GPU work; the graphics queue's end its runs).
fn par_event(op: u32, compute: bool) -> bool {
    compute && matches!(op, op::EVENT_WRITE | op::ACQUIRE_MEM) && super::fe2::on()
}

/// The EVENT_WRITE types the graphics queue's runs go across (`tune run_events`, `Cp::
/// plan_scan`), each with the least level that crosses it (1 the CS partial flush, 2 the other
/// partial flushes, 3 cache flushes and invalidations). Here each only orders GPU work after GPU
/// work: the packet writes nothing; `Cp::packet` sets `fence_pending` and asks the executor for
/// a full barrier before its next command. A run keeps both: the barrier in its chunk's batch (a
/// chunk's leading barrier it falls on is kept, not cut as a pure part's seam:
/// `Exec::note_sync_seam`), `fence_pending` after the run (`ParRun::sync`). Events that write
/// memory (ZPASS_DONE, pipeline and streamout statistics, end-of-pipe and timestamp kinds, any
/// with an address) still end a run.
const RUN_EVENT_TYPES: [(u32, u64, &str); 9] = [
    (0x07, 1, "CS partial flush"),
    (0x0F, 2, "VS partial flush"),
    (0x10, 2, "PS partial flush"),
    (0x06, 3, "cache flush"),
    (0x16, 3, "cache flush and invalidate"),
    (0x2A, 3, "DB cache flush and invalidate"),
    (0x2C, 3, "DB metadata flush and invalidate"),
    (0x2E, 3, "CB metadata flush and invalidate"),
    (0x31, 3, "CB pixel data flush and invalidate"),
];
/// One kind more than the EVENT_WRITE types: ACQUIRE_MEM (`tune run_cross`).
const RUN_EVENT_KINDS: usize = RUN_EVENT_TYPES.len() + 1;
const RUN_KIND_ACQ: usize = RUN_EVENT_TYPES.len();

/// Whether `tune rc3_mask` lets level 3 cross a label-write packet (`rt_ev`: it follows a render-target
/// change event with no draw or dispatch between): the render-target form follows bit 4 only, WRITE_DATA
/// bit 1, RELEASE_MEM bit 2; waits are not idioms' writes and go on (a wait for a label not crossed is
/// not met by a write of the run, `gfx_pass`).
#[inline]
fn rc3_crosses(mask: u64, opc: u32, rt_ev: bool) -> bool {
    match opc {
        op::WRITE_DATA | op::RELEASE_MEM => {
            let bit = if rt_ev { 4 } else if opc == op::WRITE_DATA { 1 } else { 2 };
            mask & bit != 0
        }
        _ => true,
    }
}

/// The level `tune run_events` crosses at, at least 2 while `tune run_cross` is on (live).
#[inline]
fn cross_level() -> u64 {
    let l = super::tune::run_events();
    if super::tune::run_cross() != 0 { l.max(2) } else { l }
}

/// `tune run_cross`' counters (relaxed; the status line `runcross_line`): markers the split
/// graphics runs crossed thanks to it [ACQUIRE_MEM, PS partial flush, VS partial flush, context
/// push or pop, DISPATCH_INDIRECT after a crossed event]; chunks dropped at their turn [read an
/// earlier part's GPU writes after an event, a share of a split chunk stopped, read the run
/// before].
static RC_CROSSED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static RC_DROPS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// `tune run_cross` 3's counters: [label waits passed by order on the serial path, label waits met by
/// a write earlier in a split run, serial self-waits with a batch closed since the write, submits
/// at a self-wait or between the write and its wait, WRITE_DATA crossed, RELEASE_MEM crossed,
/// hang watchdog trips].
static RC_X3: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
/// `tune rc3_label`'s counters: [crossed label writes handled, written by the GPU in the batch, attached
/// as completion CPU writes, written by the CPU at the chunk's turn].
static RC_LBL: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static RC_LBL_SNAP: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// The hang watchdog tripped (`x3_trip`): level 3's crossing is off for the rest of the session.
static X3_TRIPPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A parallel run across level 3's markers waited more than 3 s for a chunk (`par::Run::collect`):
/// planning takes level 2's path from now on.
pub fn x3_trip() {
    if !X3_TRIPPED.swap(true, Ordering::Relaxed) {
        RC_X3[6].fetch_add(1, Ordering::Relaxed);
        crate::warn!("gpu: `tune run_cross` 3: a run across CP writes, release labels and own label waits waited > 3 s for a chunk; its crossing is off for this session");
    }
}

#[inline]
fn x3_tripped() -> bool {
    X3_TRIPPED.load(Ordering::Relaxed)
}

/// The totals at the last status line, and the frame count then.
static RC_SNAP: [AtomicU64; 17] = [const { AtomicU64::new(0) }; 17];
/// The `tune run_guard` counters (`exec::RUN_GUARD_N`) and the level-3 read census (`exec::L3_READS`,
/// checked and unchecked by site) at the last status line.
static RG_SNAP: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
/// `exec::RC3_N` at the last status line.
static RC3_SNAP: [AtomicU64; 21] = [const { AtomicU64::new(0) }; 21];
static L3_SNAP: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];
/// `exec::RD_N` (the `rdcensus` line's counters) at the last status line.
static RD_SNAP: [AtomicU64; 60] = [const { AtomicU64::new(0) }; 60];

/// Counts a chunk dropped at its turn by its reason.
fn rc_drop(why: &str) {
    let k = if why == super::par::EV_DROP {
        0
    } else if why == super::par::STEAL_DROP {
        1
    } else if why == super::par::GATED_DROP {
        2
    } else {
        return;
    };
    RC_DROPS[k].fetch_add(1, Ordering::Relaxed);
}

/// `tune run_cross`' status line (empty while it is 0): per flip since the last call.
pub fn runcross_line() -> String {
    let mode = super::tune::run_cross();
    if mode == 0 {
        return String::new();
    }
    let ld = |c: &AtomicU64| c.load(Ordering::Relaxed);
    let now: Vec<u64> = RC_CROSSED
        .iter()
        .chain(RC_DROPS.iter())
        .map(ld)
        .chain([ld(&super::par::CANCELLED), ld(&PLAN_CHECK[1]), super::FRAMES.load(Ordering::Relaxed)])
        .chain(RC_X3[..6].iter().map(ld))
        .collect();
    let d: Vec<u64> = now.iter().zip(RC_SNAP.iter()).map(|(&n, s)| n.saturating_sub(s.swap(n, Ordering::Relaxed))).collect();
    let flips = d[10];
    let f = flips.max(1) as f64;
    let r = |i: usize| d[i] as f64 / f;
    let reasons = ["read earlier GPU writes", "split share stopped", "read the run before"];
    let drops: Vec<String> = reasons.iter().enumerate().map(|(i, n)| format!("{n} {:.2}", r(5 + i))).collect();
    let cut: Vec<(usize, u64)> = {
        let mut m = RC_CUT.lock();
        let mut v: Vec<(usize, u64)> = m.take().map(|h| h.into_iter().collect()).unwrap_or_default();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        v
    };
    let cut_n: u64 = cut.iter().map(|c| c.1).sum();
    let cut_top: Vec<String> = cut.iter().take(4).map(|&(w, c)| format!("{w:#x} {:.2}", c as f64 / f)).collect();
    let check = if super::tune::plan_check() { format!(" | plancheck mismatches {:.2}", r(9)) } else { String::new() };
    // (`tune run_guard`'s counters and the level-3 read census, per flip.)
    let rg: Vec<f64> = super::exec::RUN_GUARD_N.iter().zip(RG_SNAP.iter()).map(|(c, s)| {
        let n = c.load(Ordering::Relaxed);
        n.saturating_sub(s.swap(n, Ordering::Relaxed)) as f64 / f
    }).collect();
    let l3: Vec<f64> = super::exec::L3_READS.iter().flatten().zip(L3_SNAP.iter()).map(|(c, s)| {
        let n = c.load(Ordering::Relaxed);
        n.saturating_sub(s.swap(n, Ordering::Relaxed)) as f64 / f
    }).collect();
    let guard = format!(
        " | guard mode {} | guarded {:.2} | stops {:.2} (fill {:.2} dispatch {:.2} storage {:.2} draw {:.2} meta {:.2} resolve {:.2}) | cp notes {:.2} | cancels {:.2} | would stop {:.2} would cancel {:.2} | narrow pass storage {:.2} draw {:.2} dispatch {:.2} | ow would {:.2}",
        super::tune::run_guard(),
        rg[0],
        rg[1..7].iter().sum::<f64>(),
        rg[1],
        rg[2],
        rg[3],
        rg[4],
        rg[5],
        rg[6],
        rg[7],
        rg[8],
        rg[9],
        rg[10],
        rg[11],
        rg[12],
        rg[13],
        rg[14]
    );
    let names = ["ind", "idx", "vtx", "tex", "const", "plan", "other"];
    let reads: Vec<String> = names.iter().enumerate().map(|(i, n)| format!("{n} {:.2}/{:.2}", l3[2 * i], l3[2 * i + 1])).collect();
    let lbl: Vec<f64> = RC_LBL.iter().zip(RC_LBL_SNAP.iter()).map(|(c, s)| {
        let n = c.load(Ordering::Relaxed);
        n.saturating_sub(s.swap(n, Ordering::Relaxed)) as f64 / f
    }).collect();
    // (`tune rc3_label`'s counters, per flip; the times in ms.)
    let r3: Vec<f64> = super::exec::RC3_N.iter().zip(RC3_SNAP.iter()).map(|(c, s)| {
        let n = c.load(Ordering::Relaxed);
        n.saturating_sub(s.swap(n, Ordering::Relaxed)) as f64 / f
    }).collect();
    use super::exec::*;
    let rc3 = format!(
        " | grouped {:.2} turns {:.2} lbl bnd {:.2} | dfr lbl {:.2}/{:.2}ms other {:.2}/{:.2}ms | lbl gpuwait {:.2} (desc {:.2} ind {:.2} fe2 {:.2}) fb {:.2} | bind hits {:.2} sync {:.2} waits {:.2}/{:.2}ms stops {:.2} gpu {:.2} back {:.2} | drains {:.2}/{:.2}ms",
        r3[R3_GROUPED],
        r3[R3_TURNS],
        r3[R3_BND],
        r3[R3_DFR_LBL],
        r3[R3_DFR_LBL_NS] / 1e6,
        r3[R3_DFR_OTH],
        r3[R3_DFR_OTH_NS] / 1e6,
        r3[R3_GPUWAIT],
        r3[R3_HITS],
        r3[R3_HITS + 1],
        r3[R3_HITS + 2],
        r3[R3_FALLBACK],
        r3[R3_BIND_HITS],
        r3[R3_BIND_SYNC],
        r3[R3_BIND_WAITS],
        r3[R3_BIND_WAIT_NS] / 1e6,
        r3[R3_BIND_STOPS],
        r3[R3_BIND_GPU],
        r3[R3_BIND_BACK],
        r3[R3_DRAINS],
        r3[R3_DRAIN_NS] / 1e6
    );
    let l3reads = format!(
        " | l3reads {} | rc3 mask {} | rc3 label {} entries {:.2} gpu {:.2} after {:.2} early {:.2}",
        reads.join(" "),
        super::tune::rc3_mask(),
        super::tune::rc3_label(),
        lbl[0],
        lbl[1],
        lbl[2],
        lbl[3]
    ) + &rc3;
    // (`tune run_cross` 3's read-wait census, per flip: waits / ms, waits that found the words unchanged,
    // waits whose overlapping own writers were all label writes; by caller, for W_READ and W_FOREIGN.)
    let rdv: Vec<f64> = super::exec::RD_N.iter().zip(RD_SNAP.iter()).map(|(c, s)| {
        let n = c.load(Ordering::Relaxed);
        n.saturating_sub(s.swap(n, Ordering::Relaxed)) as f64
    }).collect();
    let g = |k: usize, i: usize| {
        let b = (k * 6 + i) * 4;
        (rdv[b] / f, rdv[b + 1] / 1e6 / f, rdv[b + 2] / f, rdv[b + 3] / f)
    };
    let q = |i: usize| (rdv[super::exec::RD_FQ + 2 * i] / f, rdv[super::exec::RD_FQ + 2 * i + 1] / 1e6 / f);
    let sk = |i: usize| rdv[super::exec::RD_SKIP + i] / f;
    let (rd, rf) = ((0..6).map(|i| g(0, i)).collect::<Vec<_>>(), (0..6).map(|i| g(1, i)).collect::<Vec<_>>());
    let (q0, q1, q2) = (q(0), q(1), q(2));
    let rdline = format!(
        "    rdcensus flips {} | read draw {:.2}/{:.2}ms unch {:.2} lbl {:.2} | read disp {:.2}/{:.2}ms unch {:.2} lbl {:.2} | read fe2 {:.2}/{:.2}ms unch {:.2} lbl {:.2} | read bind {:.2}/{:.2}ms unch {:.2} lbl {:.2} | read ind {:.2}/{:.2}ms unch {:.2} lbl {:.2} | read other {:.2}/{:.2}ms unch {:.2} lbl {:.2} | foreign draw {:.2}/{:.2}ms unch {:.2} lbl {:.2} | foreign disp {:.2}/{:.2}ms unch {:.2} lbl {:.2} | foreign fe2 {:.2}/{:.2}ms unch {:.2} lbl {:.2} | foreign bind {:.2}/{:.2}ms unch {:.2} lbl {:.2} | foreign ind {:.2}/{:.2}ms unch {:.2} lbl {:.2} | foreign other {:.2}/{:.2}ms unch {:.2} lbl {:.2} | fq gfx {:.2}/{:.2}ms acb {:.2}/{:.2}ms other {:.2}/{:.2}ms | rdexact {} skip draw {:.2} disp {:.2} fe2 {:.2} bind {:.2} ind {:.2} other {:.2} | ownlbl {} after {:.2} fold {:.2} sub {:.2}
",
        flips,
        rd[0].0, rd[0].1, rd[0].2, rd[0].3,
        rd[1].0, rd[1].1, rd[1].2, rd[1].3,
        rd[2].0, rd[2].1, rd[2].2, rd[2].3,
        rd[3].0, rd[3].1, rd[3].2, rd[3].3,
        rd[4].0, rd[4].1, rd[4].2, rd[4].3,
        rd[5].0, rd[5].1, rd[5].2, rd[5].3,
        rf[0].0, rf[0].1, rf[0].2, rf[0].3,
        rf[1].0, rf[1].1, rf[1].2, rf[1].3,
        rf[2].0, rf[2].1, rf[2].2, rf[2].3,
        rf[3].0, rf[3].1, rf[3].2, rf[3].3,
        rf[4].0, rf[4].1, rf[4].2, rf[4].3,
        rf[5].0, rf[5].1, rf[5].2, rf[5].3,
        q0.0, q0.1, q1.0, q1.1, q2.0, q2.1,
        if super::tune::run_cross() >= 3 { super::tune::rc3_rdexact() } else { 0 },
        sk(0), sk(1), sk(2), sk(3), sk(4), sk(5),
        // (`tune rc3_ownlbl` is not built: the own-part labels cannot be applied after completion without a submit.)
        0,
        0.0,
        0.0,
        0.0
    );
    format!(
        "    runcross flips {flips} | mode {mode} | crossed acq {:.2} psflush {:.2} vsflush {:.2} ctx {:.2} dind {:.2} | drops {:.2} ({}) | cancelled {:.2}{check} | cutback {:.2} ({}) | selfwait folded {:.2} | closed at selfwait {:.2} | submits at selfwait {:.2} | cpw crossed {:.2} | release crossed {:.2} | watchdog {}{guard}{l3reads}
",
        r(0),
        r(1),
        r(2),
        r(3),
        r(4),
        (d[5] + d[6] + d[7]) as f64 / f,
        drops.join("; "),
        r(8),
        cut_n as f64 / f,
        cut_top.join("; "),
        r(11) + r(12),
        r(13),
        r(14),
        r(15),
        r(16),
        ld(&RC_X3[6])
    ) + &rdline
}

/// The `indargs` status line: the counters of `IA` summed over the window since the last status, and the
/// flips in it (always printed).
pub fn indargs_line() -> String {
    let frames = super::FRAMES.load(Ordering::Relaxed);
    let absurd = super::exec::draw::ABSURD_DROPPED.load(Ordering::Relaxed);
    let (flips, absurd_d) = {
        let mut g = IA_PREV.lock();
        let r = (frames.saturating_sub(g.0), absurd.saturating_sub(g.1));
        *g = (frames, absurd);
        r
    };
    let d: Vec<u64> = IA.iter().zip(IA_SNAP.iter()).map(|(c, s)| {
        let n = c.load(Ordering::Relaxed);
        n.saturating_sub(s.swap(n, Ordering::Relaxed))
    }).collect();
    let sum = |a: usize, n: usize| d[a..a + n].iter().sum::<u64>();
    format!(
        "    indargs flips {flips} | pk 0x24 {} 0x25 {} 0x2c {} 0x38 {} | mdi records {} zero {} | zero single 0x24 {} 0x25 {} | drawn ind {} (0x24 {} 0x25 {} multi {}) | argbase {} reg {} needcpu {} | sgpr vtx {} inst {} id {} | absurd {absurd_d} | sync checks {} waits {} wait_us {} (single {}/{} mcount {}/{} mrec {}/{} run {}/{}) | idxbytes placed {} whole {} nosize {}
",
        d[IA_PK],
        d[IA_PK + 1],
        d[IA_PK + 2],
        d[IA_PK + 3],
        d[IA_MDI],
        d[IA_MDI + 1],
        d[IA_ZERO1],
        d[IA_ZERO1 + 1],
        sum(IA_DRAWN, 3),
        d[IA_DRAWN],
        d[IA_DRAWN + 1],
        d[IA_DRAWN + 2],
        d[IA_ARGBASE],
        d[IA_ARGBASE + 1],
        d[IA_ARGBASE + 2],
        d[IA_SGPR],
        d[IA_SGPR + 1],
        d[IA_SGPR + 2],
        sum(IA_SYNC, 4),
        sum(IA_SYNC_WAIT, 4),
        d[IA_SYNC_US],
        d[IA_SYNC],
        d[IA_SYNC_WAIT],
        d[IA_SYNC + 1],
        d[IA_SYNC_WAIT + 1],
        d[IA_SYNC + 2],
        d[IA_SYNC_WAIT + 2],
        d[IA_SYNC + 3],
        d[IA_SYNC_WAIT + 3],
        d[IA_IDX],
        d[IA_IDX + 1],
        d[IA_IDX + 2]
    )
}

/// Graphics runs cut back to a pended event, by the `why` that ended the scan (`runcross_line`).
static RC_CUT: parking_lot::Mutex<Option<HashMap<usize, u64>>> = parking_lot::Mutex::new(None);

/// `dumpflip 1` (diagnosis; test only): 0 off, 1 armed (the next flip packet of the main graphics
/// CP starts recording), 2 recording (the flip packet after it writes the file).
pub static DUMP_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

struct DumpEntry {
    /// 1 state, 2 direct draw, 0 not collapsed.
    kind: u8,
    sub: u64,
    buf: usize,
    tag: String,
    count: u32,
    dw: u64,
    text: String,
}

struct DumpRec {
    sub0: u64,
    flip: u64,
    entries: Vec<DumpEntry>,
}

static DUMP: parking_lot::Mutex<Option<DumpRec>> = parking_lot::Mutex::new(None);

/// Arms the dump (`dumpflip 1`).
pub fn dump_arm() {
    DUMP_STATE.store(1, Ordering::Relaxed);
    crate::info!("dumpflip: armed at flip {}", super::FRAMES.load(Ordering::Relaxed));
}

fn dump_push_line(sub: u64, buf: usize, text: String) {
    if let Some(r) = DUMP.lock().as_mut() {
        r.entries.push(DumpEntry { kind: 0, sub, buf, tag: String::new(), count: 1, dw: 0, text });
    }
}

/// A flip packet of the main graphics CP: starts or ends the recording.
fn dump_at_flip(sub: u64) {
    match DUMP_STATE.load(Ordering::Relaxed) {
        1 => {
            *DUMP.lock() = Some(DumpRec { sub0: sub, flip: super::FRAMES.load(Ordering::Relaxed) + 1, entries: Vec::new() });
            DUMP_STATE.store(2, Ordering::Relaxed);
        }
        2 => {
            DUMP_STATE.store(0, Ordering::Relaxed);
            let Some(r) = DUMP.lock().take() else { return };
            let mut out = format!("flip {} main graphics CP packet stream (s=submission within the flip, b=buffer, +offset in bytes)\n", r.flip);
            for e in &r.entries {
                let sub = e.sub.wrapping_sub(r.sub0);
                if e.kind != 0 {
                    let nm = if e.kind == 1 { "state" } else { "draw" };
                    out += &format!("s{sub} b{} [{}] {nm} x {} ({} dwords)\n", e.buf, e.tag, e.count, e.dw);
                } else {
                    out += &format!("s{sub} b{} {}\n", e.buf, e.text);
                }
            }
            let Some(dir) = crate::run_dir() else {
                crate::warn!("dumpflip: no run directory");
                return;
            };
            let mut path = dir.join(format!("flipdump-{}.txt", r.flip));
            let mut i = 2;
            while path.exists() {
                path = dir.join(format!("flipdump-{}-{i}.txt", r.flip));
                i += 1;
            }
            match std::fs::write(&path, out) {
                Ok(()) => crate::info!("dumpflip: wrote {} ({} lines)", path.display(), r.entries.len()),
                Err(e) => crate::warn!("dumpflip: {}: {e}", path.display()),
            }
        }
        _ => {}
    }
}

/// The name of a plan scan's `why`.
fn why_name(why: usize) -> String {
    match why {
        0x130 => "buffer end or a packet it cannot read".into(),
        0x131 => "run size limit".into(),
        0x133 => "odd-bit header".into(),
        RUN_END_INDIRECT => "indirect command after a crossed event".into(),
        w if (0x200..0x240).contains(&w) => format!("EVENT_WRITE type {:#x}", w - 0x200),
        w if (0x100..0x130).contains(&w) => format!("private NOP sub-code {:#x}", w - 0x100),
        w => op_name(w as u32),
    }
}

/// RRES.30: command buffers the CP stopped reading part way (a bad header or a packet past its buffer).
pub(in crate::gpu) static CP_ABANDONED: AtomicU64 = AtomicU64::new(0);

impl Cp {
    /// One line (or a collapsed count) of the dump for the packet at `cur`.
    #[allow(clippy::too_many_arguments)]
    fn dump_packet(&self, base: u64, cur: u64, opcode: u32, n: u64, p: &dyn Fn(u64) -> u32, tag: &str, chunk: usize) {
        let off = cur.wrapping_sub(base);
        let mut tag = tag.to_string();
        if tag == "split" {
            tag = format!("split chunk {chunk}");
        }
        let state = is_state(opcode);
        let draw = matches!(opcode, op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2);
        let mut g = DUMP.lock();
        let Some(r) = g.as_mut() else { return };
        let (sub, buf) = (self.sub_index, self.cur_buf);
        let kind = if state { 1 } else if draw { 2 } else { 0 };
        if kind != 0 {
            if let Some(e) = r.entries.last_mut() {
                if e.kind == kind && e.sub == sub && e.buf == buf && e.tag == tag {
                    e.count += 1;
                    e.dw += n + 1;
                    return;
                }
            }
            r.entries.push(DumpEntry { kind, sub, buf, tag, count: 1, dw: n + 1, text: String::new() });
            return;
        }
        let key = match opcode {
            op::EVENT_WRITE => {
                let t = p(0) & 0x3F;
                match RUN_EVENT_TYPES.iter().find(|e| e.0 == t) {
                    Some(e) => format!("event {t:#x} ({})", e.2),
                    None => format!("event {t:#x}"),
                }
            }
            op::NOP if n >= 2 && p(0) == DS_MAGIC && !matches!(p(1), pop::PUSH_MARKER | pop::SET_MARKER | pop::POP_MARKER) => {
                let nm = match p(1) {
                    pop::FLIP => "FLIP",
                    pop::WAIT_SAFE_FOR_RENDERING => "WAIT_SAFE_FOR_RENDERING",
                    pop::WORKLOADS_ACTIVE => "WORKLOADS_ACTIVE",
                    pop::WORKLOAD_COMPLETE => "WORKLOAD_COMPLETE",
                    pop::BRANCH => "BRANCH",
                    pop::DRAW_INDEX_MULTI_INSTANCED => "DRAW_INDEX_MULTI_INSTANCED",
                    pop::LOD_STATS => "LOD_STATS",
                    pop::ACB_RESET => "ACB_RESET",
                    pop::CONTEXT_STATE => "CONTEXT_STATE",
                    _ => "",
                };
                if p(1) == pop::CONTEXT_STATE && n >= 3 {
                    let k = match p(2) {
                        0 => "clear",
                        1 => "push",
                        2 => "pop",
                        3 => "push-keep",
                        _ => "?",
                    };
                    format!("private {:#x} {nm} {k} ({})", p(1), p(2))
                } else {
                    format!("private {:#x} {nm}", p(1))
                }
            }
            op::WRITE_DATA => {
                let c = p(0);
                let dst = match (c >> 8) & 0xF {
                    0 => "register".to_string(),
                    1 => "memory-sync".to_string(),
                    2 => "L2".to_string(),
                    3 => "GDS".to_string(),
                    5 => "memory".to_string(),
                    6 => "tc-l2".to_string(),
                    d => format!("sel{d}"),
                };
                format!("dst {dst} addr {:#x} dwords {}", addr64(p(1), p(2)), n.saturating_sub(3))
            }
            op::RELEASE_MEM => {
                let c = p(1);
                let data = match (c >> 29) & 7 {
                    0 => "none".to_string(),
                    1 => "32-bit".to_string(),
                    2 => "64-bit".to_string(),
                    3 => "timestamp".to_string(),
                    4 => "perf counter".to_string(),
                    d => format!("sel{d}"),
                };
                let int = (c >> 24) & 7;
                format!("data {data} addr {:#x} int {int}{}", addr64(p(2) & !3, p(3)), if int == 0 || int == 3 { "" } else { " (interrupt)" })
            }
            op::ACQUIRE_MEM => format!("dw0 {:#x} dw1 {:#x} dw2 {:#x} dw3 {:#x}", p(0), p(1), p(2), p(3)),
            op::WAIT_REG_MEM | op::WAIT_REG_MEM64 => {
                let wide = opcode == op::WAIT_REG_MEM64;
                let (c, a) = (p(0), addr64(p(1), p(2)));
                let mem = (c >> 4) & 3 == 1;
                let st = if !mem {
                    "register".to_string()
                } else if !valid(a, 8) {
                    "unreadable".to_string()
                } else {
                    let (reference, mask) = if wide { (addr64(p(3), p(4)), addr64(p(5), p(6))) } else { (p(3) as u64, p(4) as u64) };
                    let v = if wide { unsafe { rd64(a) } } else { (unsafe { rd32(a) }) as u64 };
                    if compare(c & 7, v & mask, reference & mask) { format!("held (passes) value {v:#x}") } else { format!("BLOCKS value {v:#x} ref {reference:#x} mask {mask:#x} func {}", c & 7) }
                };
                format!("addr {a:#x} {st}")
            }
            op::COPY_DATA => {
                let c = p(0);
                format!("src {} dst {} {}", c & 0xF, (c >> 8) & 0xF, if (c >> 16) & 1 != 0 { "64-bit" } else { "32-bit" })
            }
            op::DMA_DATA => {
                let (c1, c6) = (p(0), p(5));
                format!("src sel {} dst sel {} bytes {}", (c1 >> 29) & 3, (c1 >> 20) & 3, c6 & 0x03FF_FFFF)
            }
            op::INDIRECT_BUFFER => format!("target {:#x} size {} dwords", addr64(p(0) & !3, p(1)), p(2) & 0xF_FFFF),
            op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT => "indirect".into(),
            op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI => format!("indirect multi (max {})", p(4)),
            _ => String::new(),
        };
        let text = format!("+{off:#x} {} ({opcode:#04x}) {} dw [{tag}] {key}", op_name(opcode), n + 1);
        r.entries.push(DumpEntry { kind: 0, sub, buf, tag, count: 1, dw: n + 1, text });
    }

    /// The packets of a split run, parsed from its buffer (the workers run them, the main CP's
    /// walk does not see them), tagged by chunk.
    fn dump_range(&self, f: &Fetched, from: u64, to: u64, starts: &[u64]) {
        let mut c = from;
        while c < to && valid(c, 4) {
            let h = f.rd(c);
            match h >> 30 {
                3 => {}
                2 => {
                    c += 4;
                    continue;
                }
                _ => return,
            }
            let count = (h >> 16) & 0x3FFF;
            if count == 0x3FFF {
                c += 4;
                continue;
            }
            let n = count as u64 + 1;
            if !valid(c, 4 * (n + 1)) {
                return;
            }
            let at = c;
            let p = |i: u64| f.rd(at + 4 * (1 + i));
            let chunk = starts.iter().filter(|&&s| s <= c).count();
            self.dump_packet(f.base, c, (h >> 8) & 0xFF, n, &p, "split", chunk);
            c += 4 * (n + 1);
        }
    }
}

/// What ended a graphics run in `par::note_run`'s statistics: an indirect command after an event
/// it went across (`tune run_events`).
const RUN_END_INDIRECT: usize = 0x134;

/// The `flightrec::SER_WHY_NAMES` bucket of a run left serial whose scan ended for `why`
/// (`PlanScan::why`) with `n` commands (`tune cp_phases`).
fn serial_why(why: usize, n: usize) -> usize {
    if n >= 32 {
        return 9;
    }
    match why {
        0x207 => 1,
        RUN_END_INDIRECT => 3,
        w if (0x200..0x240).contains(&w) && RUN_EVENT_TYPES.iter().any(|e| e.0 as usize == w - 0x200) => 2,
        w if (0x200..0x240).contains(&w) => 3,
        w if w == op::WAIT_REG_MEM as usize || w == op::WAIT_REG_MEM64 as usize => 4,
        0x10C => 6,
        0x100..=0x12F => 7,
        0x130..=0x13F => 8,
        _ => 5,
    }
}

/// The `RUN_EVENT_TYPES` kind of an EVENT_WRITE with `n` payload dwords, the first `dw0`, that a
/// graphics run goes across at `level` (`tune run_events`); None: it ends the run.
fn run_event_kind_at(level: u64, n: u64, dw0: u32) -> Option<usize> {
    if level == 0 || n != 1 {
        return None;
    }
    let t = dw0 & 0x3F;
    RUN_EVENT_TYPES.iter().position(|&(e, l, _)| e == t && l <= level)
}

/// `run_event_kind_at` now (front end 2 only, as `par_event`).
fn run_event_kind(n: u64, dw0: u32) -> Option<usize> {
    match cross_level() {
        0 => None,
        level if super::fe2::on() => run_event_kind_at(level, n, dw0),
        _ => None,
    }
}

/// Graphics runs across events (`tune run_events`): [runs planned across one or more, of those
/// split among workers, commands those split runs hold in stretches between events shorter than
/// a run (recorded by the command processor alone before), runs ended before an indirect command
/// after an event, events the split runs went across].
pub static RUN_EVENTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// The events the split runs went across, by `RUN_EVENT_TYPES` kind.
static RUN_EVENTS_BY: [AtomicU64; RUN_EVENT_KINDS] = [const { AtomicU64::new(0) }; RUN_EVENT_KINDS];
/// Batches whose leading barrier was kept for an event before their first command
/// (`Exec::note_sync_seam`).
pub static RUN_EVENT_LEADS: AtomicU64 = AtomicU64::new(0);
/// Chunks of runs across events whose CPU read after an event met an earlier part's GPU writes
/// (`par::RunWrites`): [stopped at the read (the writes known then), dropped at their turn (the
/// rest of their run cancelled)].
pub static RUN_EVENT_READS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The runs' status line's part for `RUN_EVENTS` (empty while it counted nothing).
fn run_events_part() -> String {
    let v: Vec<u64> = RUN_EVENTS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    if v[0] == 0 && v[3] == 0 {
        return String::new();
    }
    let by: Vec<String> = RUN_EVENT_TYPES
        .iter()
        .zip(RUN_EVENTS_BY.iter())
        .filter(|(_, c)| c.load(Ordering::Relaxed) > 0)
        .map(|(&(t, _, name), c)| format!("{name} ({t:#x}) {}", c.load(Ordering::Relaxed)))
        .collect();
    format!(
        "; runs across events (tune run_events {}): planned {}, split {} ({} commands no longer recorded serially; {} events crossed: {}), ended before an indirect command after one {}, leading barriers kept for one {}; chunks whose CPU read after one met an earlier part's GPU writes: stopped there {}, dropped at their turn {}",
        super::tune::run_events(),
        v[0],
        v[1],
        v[2],
        v[4],
        if by.is_empty() { "none".to_string() } else { by.join(", ") },
        v[3],
        RUN_EVENT_LEADS.load(Ordering::Relaxed),
        RUN_EVENT_READS[0].load(Ordering::Relaxed),
        RUN_EVENT_READS[1].load(Ordering::Relaxed)
    )
}

/// Parallel workers of a compute queue's command processor for its
/// synchronization-free runs: four under front end 2 (+6-10% at the vista,
/// FINDINGS.md 2026-10-28 night), none in the old front end (a loss there).
fn compute_workers() -> usize {
    if !super::fe2::on() {
        return 0;
    }
    match super::tune::par_compute() {
        1000 => super::par::workers(),
        v => (v as usize).min(16),
    }
}

pub(super) fn is_state(op: u32) -> bool {
    matches!(
        op,
        op::SET_CONTEXT_REG
            | op::SET_CONTEXT_REG_INDEX
            | op::SET_SH_REG
            | op::SET_SH_REG_INDEX
            | op::SET_UCONFIG_REG
            | op::SET_UCONFIG_REG_INDEX
            | op::LOAD_CONTEXT_REG_INDEX
            | op::LOAD_SH_REG_INDEX
            | op::LOAD_UCONFIG_REG
            | op::INDEX_TYPE
            | op::INDEX_BASE
            | op::INDEX_BUFFER_SIZE
            | op::NUM_INSTANCES
            | op::CONTEXT_CONTROL
            | op::SET_BASE
    )
}

/// The old indirect DRAW path was proved during preflight (`part::sh_decide`). In particular the
/// base-argument path is unknown until its need for a CPU fallback is known.
#[derive(Clone, Copy)]
struct SavedDrawSh([Option<(u32, u32)>; 2]);

impl SavedDrawSh {
    fn for_member(path: Option<DrawShPath>, encoded: u32, instance_fallback: u32, words: [u32; 5]) -> Option<Self> {
        Some(Self(sh_writes(path?, encoded, instance_fallback, words)))
    }
}

/// The old arm's path predicates read live, in the order they test them.
struct LiveSh<'a>(&'a Cp);

impl ShSource for LiveSh<'_> {
    #[inline(always)]
    fn card_path(&self) -> bool { self.0.core2 || self.0.core2_rec }
    #[inline(always)]
    fn core2_rec(&self) -> bool { self.0.core2_rec }
    #[inline(always)]
    fn core2_ind(&self) -> bool { super::tune::core2_ind() != 0 }
    #[inline(always)]
    fn cpu_args_tune(&self) -> bool { super::tune::cpu_args_base() }
    #[inline(always)]
    fn capturing(&self) -> bool { super::capture::capturing() }
    #[inline(always)]
    fn args_check_on(&self) -> bool { super::verify::args_check_on() }
    #[inline(always)]
    fn drawring(&self) -> bool { super::drawring::on() }
    #[inline(always)]
    fn trace_args(&self) -> bool { super::exec::draw::trace_args_addr() != 0 }
    #[inline(always)]
    fn exec_failed(&self) -> bool { self.0.exec_failed }
    #[inline(always)]
    fn fe2_on(&self) -> bool { super::fe2::on() }
    #[inline(always)]
    fn exec_enabled(&self) -> bool { super::exec::enabled() }
    #[inline(always)]
    fn draw_parameters(&self) -> bool { super::vk::try_ctx().is_some_and(|c| c.draw_parameters) }
    #[inline(always)]
    fn cpu_args_program(&self) -> bool { super::shaders::cpu_args_program(super::shaders::ngg_addr(self.0)) }
    #[inline(always)]
    fn index(&self) -> (Option<u32>, u32, u64) { (self.0.index_size(), self.0.index_count, self.0.index_base) }
}

/// The native part's side of the claim: this recorder's executor and draw state.
impl C3Port for Cp {
    fn sh_globals(&mut self) -> ShGlobals {
        let live = LiveSh(self);
        ShGlobals {
            card_path: live.card_path(), core2_rec: live.core2_rec(), core2_ind: live.core2_ind(),
            cpu_args_tune: live.cpu_args_tune(), capturing: live.capturing(), args_check_on: live.args_check_on(),
            drawring: live.drawring(), trace_args: live.trace_args(), exec_failed: live.exec_failed(),
            fe2_on: live.fe2_on(), exec_enabled: live.exec_enabled(), draw_parameters: live.draw_parameters(),
        }
    }

    fn fetched_location(&mut self, at: u64, fetch: Option<super::native_pass::direct::span::Fetch<'_>>) -> Option<u32> {
        if self.cur_packet != at || !valid(at.checked_add(8)?, 4) { return None; }
        fetch?.draw_location()
    }

    fn native_executor(&self) -> Option<&super::exec::Exec> { self.exec.as_deref() }

    fn claim_rendering(&mut self, uses: &NativeUses<'_>, writes: [bool; 2]) -> Result<Claimed, Stopped> {
        let Some(mut exec) = self.exec.take() else { return Err(Stopped::Refused(Refusal::Target)) };
        let claimed = exec.claim_native_rendering(self, uses, writes);
        self.exec = Some(exec);
        claimed
    }

    fn identity(&mut self) -> Identity {
        self.exec.as_ref().map_or(Identity { batch: 0, command_buffer: 0, rendering: 0, target: 0 }, |exec| exec.native_identity())
    }

    fn apply_sh(&mut self, writes: [Option<(u32, u32)>; 2]) {
        if self.native_span.staged() && self.native_span.issue_sh(self.cur_packet, writes) { return; }
        self.apply_c3_sh(SavedDrawSh(writes));
    }

    fn open_span(&mut self, record: super::native_pass::direct::span::SpanRecord, at: u64) {
        self.native_span = record;
        self.native_span.open(at);
    }

    fn live_reg(&mut self, space: Space, index: u32) -> u32 { Cp::reg(self, space, index) }

    fn checked_state_word(&self, _: u64, word: super::native_pass::direct::part::StateWord) -> Option<u32> {
        use super::native_pass::direct::part::StateWord;
        match word { StateWord::Register(space, index) => self.checked_reg(space, index), StateWord::Wireframe => None }
    }

    fn span_broken(&mut self) -> bool { self.native_span.broken }

    fn bound_span(&mut self, hi: u64) { self.native_span.shrink(hi); }

    /// C3's half (D140): what the open span holds goes to the CP in packet order, through `set_reg` (ctx_dirty, ps_dirty,
    /// note_high) and the index, instance and base fields. `end` closes the span and returns its record, counts kept.
    fn hand_back(&mut self, end: bool) -> super::native_pass::direct::part::HandBack {
        use super::native_pass::direct::{part::HandBack, span::Op};
        let mut span = std::mem::take(&mut self.native_span);
        let (mut writes, mut packets) = (0, 0);
        for op in span.unapplied() {
            match *op {
                Op::Packet { .. } => packets += 1,
                Op::Reg { space, index, value } => { self.set_reg(space, index, value); writes += 1 }
                Op::IndexBase(value) => { self.index_base = value; writes += 1 }
                Op::IndexCount(value) => { self.index_count = value; writes += 1 }
                Op::Instances(value) => { self.num_instances = value; writes += 1 }
                Op::DrawBase(value) => { self.draw_indirect_base = value; writes += 1 }
                Op::DispatchBase(value) => { self.dispatch_indirect_base = value; writes += 1 }
                Op::Draw { sh, issued: true, .. } => for (register, value) in sh.into_iter().flatten() { self.set_reg(Space::Sh, register, value); writes += 1 },
                Op::Draw { .. } => {}
            }
        }
        span.mark_applied();
        if !end || span.hi == 0 {
            self.native_span = span;
            return HandBack { writes, packets, record: None };
        }
        span.disarm();
        HandBack { writes, packets, record: Some(span) }
    }

    fn issue(&mut self, writes: [bool; 2], record: &mut dyn FnMut(ash::vk::CommandBuffer),
        attach: &mut dyn FnMut(&mut Option<super::native_pass::witness::Batch>),
    ) {
        if let Some(exec) = self.exec.as_mut() { exec.issue_native_member(writes, record, attach); }
    }

    fn close_graphics(&mut self) { self.close_c3_graphics(); }
}

/// A command the scan ahead saw: its packet address and the preparations
/// handed to the workers.
struct AheadCmd {
    at: u64,
    stages: [Option<Arc<super::ahead::Slot>>; 2],
    /// A draw's baked-state registers (scans for `prefetch_gfx` only).
    gfx: Option<super::exec::GfxRegs>,
}


/// Register view of a scan ahead: the command processor's register files
/// with the writes of the packets scanned so far.
struct ScanRegs<'a> {
    sh: &'a [u32],
    ctx: &'a [u32],
}

impl super::shaders::RegRead for ScanRegs<'_> {
    fn sh(&self, i: u32) -> u32 {
        self.sh.get(i as usize).copied().unwrap_or(0)
    }
    fn ctx(&self, a: u32) -> u32 {
        self.ctx.get(((a - 0x28000) / 4) as usize).copied().unwrap_or(0)
    }
}

/// SET_PREDICATION (as Agc encodes it: control = operation << 16 |
/// wait << 12 | condition << 8, address, dwords covered).
#[derive(Clone, Copy, Debug)]
struct Pred {
    op: u32,
    cond: u32,
    /// Bit 12 (`hint`) and bit 31 (`continue_bit`) of the control dword; whether the fourth payload dword was there. Kept for the
    /// save tool's seed only; nothing in the old core reads them.
    hint: u32,
    cont: u32,
    addr: u64,
    count: u32,
    has_count: bool,
}

unsafe fn rd32(a: u64) -> u32 {
    unsafe { std::ptr::read_volatile(a as *const u32) }
}
unsafe fn rd64(a: u64) -> u64 {
    unsafe { std::ptr::read_volatile(a as *const u64) }
}
unsafe fn wr32(a: u64, v: u32) {
    super::precache::invalidate(a, 4);
    unsafe { std::ptr::write_volatile(a as *mut u32, v) }
}
unsafe fn wr64(a: u64, v: u64) {
    super::precache::invalidate(a, 8);
    unsafe { std::ptr::write_volatile(a as *mut u64, v) }
}

pub(super) fn addr64(lo: u32, hi: u32) -> u64 {
    lo as u64 | ((hi as u64 & 0xFFFF_FFFF) << 32)
}

/// Guest addresses the command processor may touch.
pub(crate) fn valid(a: u64, len: u64) -> bool {
    a >= crate::mem::GUEST_BASE && a.checked_add(len).is_some_and(|e| e <= crate::mem::GUEST_END)
}

/// Whether guest memory [a, a+len) is mapped and readable.
pub fn guest_readable(a: u64, len: u64) -> bool {
    valid(a, len) && crate::mem::readable(a, len)
}

/// Compute shaders whose dispatches `DS_TRACE_CS` traces.
fn trace_cs_list() -> &'static [u64] {
    static L: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    L.get_or_init(|| std::env::var("DS_TRACE_CS").map(|v| v.split(',').filter_map(|a| u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok()).collect()).unwrap_or_default())
}

/// The title's timestamp at `a` written now by the CPU (its page never
/// held by front end 4; the store is a CPU write front end 2's takes find).
fn cpu_timestamp(a: u64) {
    if !valid(a, 8) {
        return;
    }
    super::fe2::c4_cp_target(a, 8);
    super::joins::cp_event();
    unsafe { wr64(a, gpu_clock()) };
    TS_CPU.fetch_add(1, Ordering::Relaxed);
}

/// The title's timestamps written (`cpu_timestamp`).
pub static TS_CPU: AtomicU64 = AtomicU64::new(0);

/// GPU timestamp (100 MHz, like the console's GPU clock counter).
pub fn gpu_clock() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let s = START.get_or_init(Instant::now);
    (s.elapsed().as_nanos() / 10) as u64
}

/// Command buffers up to this size are copied when execution starts.
const FETCH_DWORDS: u32 = 512;
/// Payload dwords of each packet of a larger buffer copied when execution
/// reaches the packet (`Cp::run`).
const PACKET_FETCH: usize = 32;

/// A command buffer as the CP fetched it (see `Cp::run`): small buffers are
/// copied, larger ones read from guest memory.
#[derive(Clone)]
struct Fetched {
    base: u64,
    words: Vec<u32>,
    /// Packets the CPU streams behind a REWIND (not scanned ahead).
    live: bool,
    checked: bool,
    fence_epoch: Option<u64>,
}

impl Fetched {
    fn new(base: u64, size: u32) -> Fetched {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| std::env::var("DS_CP_FETCH").ok().as_deref() != Some("0"));
        let n = size as usize;
        let words = if on && size > 0 && size <= FETCH_DWORDS && valid(base, 4 * n as u64) { unsafe { std::slice::from_raw_parts(base as *const u32, n) }.to_vec() } else { Vec::new() };
        Fetched { base, words, live: false, checked: false, fence_epoch: None }
    }

    /// The `len` dwords at `a` when they are all fetched, or all live (none
    /// fetched); None when they straddle the fetched range.
    fn slice(&self, a: u64, len: usize) -> Option<&[u32]> {
        if self.words.is_empty() {
            return valid(a, 4 * len as u64).then(|| unsafe { std::slice::from_raw_parts(a as *const u32, len) });
        }
        let i = (a.checked_sub(self.base)? / 4) as usize;
        self.words.get(i..i + len)
    }

    /// The dword at `a`: fetched, or live memory past the fetched range.
    fn rd(&self, a: u64) -> u32 {
        if a >= self.base {
            if let Some(&w) = self.words.get(((a - self.base) / 4) as usize) {
                return w;
            }
        }
        unsafe { rd32(a) }
    }
}

/// Validate the entire speculative packet before any of its payload is read.
pub(super) fn planner_packet_fits(at: u64, end: u64, header: u32) -> bool {
    let n = u64::from((header >> 16) & 0x3fff) + 1;
    let words = match header >> 30 {
        0 => n + 1,
        2 => 1,
        3 if n == 0x4000 => 1,
        3 if n >= planner_payload_min((header >> 8) & 0xff) => n + 1,
        _ => return false,
    };
    at.checked_add(4 * words).is_some_and(|next| next <= end)
}

fn planner_payload_min(opcode: u32) -> u64 {
    match opcode {
        op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI => 8,
        op::WAIT_REG_MEM64 => 7,
        op::WAIT_REG_MEM => 6,
        op::DRAW_INDEX_2 => 5,
        op::DRAW_INDEX_OFFSET_2 | op::DISPATCH_DIRECT => 4,
        op::SET_BASE | op::LOAD_CONTEXT_REG_INDEX | op::LOAD_SH_REG_INDEX | op::LOAD_UCONFIG_REG
        | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::WRITE_DATA | op::INDIRECT_BUFFER => 3,
        op::INDEX_BASE | op::DRAW_INDEX_AUTO => 2,
        _ => 1,
    }
}

/// The range for a speculative payload is local to its own header.
#[inline]
fn planner_word<const CHECKED: bool>(f: &Fetched, at: u64, n: u64, i: u64) -> u32 {
    if CHECKED && i >= n {
        return 0;
    }
    f.rd(at + 4 * (1 + i))
}

fn compare(func: u32, value: u64, reference: u64) -> bool {
    match func & 7 {
        0 => true,
        1 => value < reference,
        2 => value <= reference,
        3 => value == reference,
        4 => value != reference,
        5 => value >= reference,
        6 => value > reference,
        _ => false,
    }
}

/// Last GPU write to each label-sized address: (queue, value, packet address)
/// for wait diagnostics.
/// (and the exact address written: two 4-byte labels share a slot).
static LAST_WRITE: parking_lot::Mutex<Option<std::collections::HashMap<u64, (String, u64, u64, u64)>>> = parking_lot::Mutex::new(None);

/// Recent CP writes to each polled label (time, value), newest last: a
/// queue that reaches a WAIT_REG_MEM late still sees the writes made after
/// its command buffer was submitted (`missed_write`).
static LABEL_WRITES: parking_lot::Mutex<Option<HashMap<u64, std::collections::VecDeque<(Instant, u64)>>>> = parking_lot::Mutex::new(None);
const LABEL_WRITES_KEEP: usize = 64;

/// `DS_LABEL_HIST_ALL=1`: the values written to every label (the newest `LABEL_WRITES_KEEP`
/// each), read only by the stuck-wait report's text (`label_writes`). No wait rule reads it:
/// `LABEL_WRITES` and `LABEL_WRITES_GEN` are as with the switch off. Cleared at 1 << 14 labels.
static LABEL_WRITES_ALL: parking_lot::Mutex<Option<HashMap<u64, std::collections::VecDeque<u64>>>> = parking_lot::Mutex::new(None);

fn label_writes_all_note(addr: u64, value: u64) {
    let mut g = LABEL_WRITES_ALL.lock();
    let m = g.get_or_insert_with(HashMap::new);
    if m.len() > 1 << 14 {
        m.clear();
    }
    let h = m.entry(addr).or_default();
    if h.len() >= LABEL_WRITES_KEEP {
        h.pop_front();
    }
    h.push_back(value);
}
/// Values added to `LABEL_WRITES`, over all labels: a waiting queue checks `counter_passed` again
/// when it moves. (The history can lag the label's memory: a GPU-performed write reaches it when
/// its batch completes, a CP write just after memory; a check made between them, keyed by the
/// value in memory, came too early and was never made again: the review of 2026-11-24.)
static LABEL_WRITES_GEN: AtomicU64 = AtomicU64::new(0);
/// Waits passed on a write made after their submission (diagnostics).
pub static MISSED: AtomicU64 = AtomicU64::new(0);

/// Whether a CP write to `addr` made at or after `since` satisfies the
/// comparison.
fn missed_write(addr: u64, wide: bool, func: u32, mask: u64, reference: u64, since: Instant) -> bool {
    let g = LABEL_WRITES.lock();
    let Some(h) = g.as_ref().and_then(|m| m.get(&addr)) else { return false };
    h.iter().rev().take_while(|(t, _)| *t >= since).any(|&(_, v)| {
        let v = if wide { v } else { v & 0xFFFF_FFFF };
        compare(func, v & mask, reference & mask)
    })
}

/// Whether an equality wait for `reference` waits on a counter that has
/// moved past it: every recorded write from `reference`'s last one on (or,
/// when the counter passed it before the recorded window, every recorded
/// write; at least three, starting a whole number of steps and less than 64
/// steps above it) kept the value or added one step (1..4, the same
/// throughout; the title's frame counters count by 1 and by 2), and it rose
/// by two steps or more (a frame counter; a flag set from 0 to 1 is not
/// one). Run 20261011-103835: acb0x48 waited for 0x801 at 0x805 after cold
/// pipeline compiles and every queue stopped. `stalled`: the wait has gone on
/// for `STALL_ONE_STEP` (its polling), which also lets one step on pass (below).
fn counter_passed(addr: u64, wide: bool, func: u32, mask: u64, reference: u64, stalled: bool) -> bool {
    if func & 7 != 3 {
        return false;
    }
    let g = LABEL_WRITES.lock();
    let Some(h) = g.as_ref().and_then(|m| m.get(&addr)) else { return false };
    let val = |v: u64| (if wide { v } else { v & 0xFFFF_FFFF }) & mask;
    let r = reference & mask;
    let vals: Vec<u64> = h.iter().map(|&(_, v)| val(v)).collect();
    // (The step of the latest writes.)
    let Some(step) = vals.windows(2).rev().map(|w| w[1].wrapping_sub(w[0])).find(|&d| d != 0) else { return false };
    if !(1..=4).contains(&step) {
        return false;
    }
    // The run of writes since the last one that neither kept the value nor added the step (a
    // reset, a ring's wrap, a flag going back): a counter only when the whole window is one run,
    // or when the run holds 8 steps or more (a ring of fewer values never does; a counter reset
    // at a load is trusted again after 8 steps). (The review of 2026-11-24, once the check ran
    // while waiting too: a ring's queue waiting at 2 for its next 1 must not pass at 3; a whole
    // window without a break, tried first, kept late waits after a reset blocked for 64 writes.)
    let ok = |w: &[u64]| w[1] == w[0] || w[1] == w[0].wrapping_add(step);
    let start = vals.windows(2).rposition(|w| !ok(w)).map_or(0, |i| i + 1);
    let run = &vals[start..];
    if start > 0 && run.windows(2).filter(|w| w[1] != w[0]).count() < 8 {
        return false;
    }
    let (later, written) = match run.iter().rposition(|&v| v == r) {
        Some(i) => (&run[i..], true),
        None if start == 0 && run.len() >= 3 && run[0] > r && (run[0] - r) % step == 0 && run[0] - r < 64 * step => (run, false),
        None => return false,
    };
    // Two steps on; one step on only for a wait that has stalled (`STALL_ONE_STEP`), when the
    // waited value is in the history and the whole recorded window is one run of 8 steps or more:
    // a queue that reaches its wait a frame late (behind a long compile) waits for a value its
    // writer has passed, while the writer waits on that queue through other labels (2026-11-26
    // -060518: acb0x48 waited for 0x140e with the counter at 0x1410, counting by 2 over 12
    // writes, and every queue stopped). (Not at a wait's first check, and not after a break in
    // the window: a label that cycles, reset each frame or a ring, would let a waiter of the next
    // cycle pass at this cycle's next value, and one that cycles within 64 writes shows a break;
    // the review of 2026-11-26, as first written one step on was the rule for every counter.)
    let steps = run.windows(2).filter(|w| w[1] != w[0]).count();
    later.last().is_some_and(|&l| l >= r.wrapping_add(2 * step) || (stalled && written && start == 0 && steps >= 8 && l == r.wrapping_add(step)))
}

/// How long a label wait goes on before `counter_passed` lets one step on pass (a deadlock
/// breaker: a wait of the next cycle on a fast writer is met well within it).
const STALL_ONE_STEP: Duration = Duration::from_secs(1);

/// The recorded writes of a waited-on label (wait reports).
fn label_writes(addr: u64) -> String {
    if label_hist_all() {
        let g = LABEL_WRITES_ALL.lock();
        return match g.as_ref().and_then(|m| m.get(&addr)) {
            Some(h) => h.iter().rev().take(12).rev().map(|v| format!("{v:#x}")).collect::<Vec<_>>().join(" "),
            None => "none".into(),
        };
    }
    let g = LABEL_WRITES.lock();
    let Some(h) = g.as_ref().and_then(|m| m.get(&addr)) else { return "none".into() };
    let v: Vec<String> = h.iter().rev().take(12).rev().map(|&(_, v)| format!("{v:#x}")).collect();
    v.join(" ")
}
/// Equality waits passed because their counter had moved on (diagnostics).
pub static COUNTER_PASSED: AtomicU64 = AtomicU64::new(0);

/// CP memory writes the CPU performed, for the race checks (`tune
/// race_checks`): a global order number and, per 8-byte granule, the last
/// such write's (number, batch it ran after (0: performed on the CP's
/// thread when the CP reached it), queue, packet, opcode).
pub static CPW_SEQ: AtomicU64 = AtomicU64::new(0);
type CpwEntry = (u64, u64, Arc<str>, u64, u32);
static CPW_LOG: parking_lot::Mutex<Option<HashMap<u64, CpwEntry>>> = parking_lot::Mutex::new(None);

thread_local! {
    /// The sizes of the last long run's scan (`Cp::plan_scan`): its commands and its indirect
    /// arguments, to size the next scan's vectors.
    static SCAN_HINT: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

thread_local! {
    /// The batch whose deferred CP effects this thread is performing (the
    /// completion thread; 0 elsewhere).
    static AFTER_BATCH: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The completion thread performs batch `seq`'s CP effects (0: done).
pub fn set_after_batch(seq: u64) {
    AFTER_BATCH.with(|c| c.set(seq));
}

/// The batch whose effects this thread performs (the completion thread's
/// actions; 0 elsewhere).
pub fn after_batch() -> u64 {
    AFTER_BATCH.with(|c| c.get())
}

fn cpw_note(queue: &str, a: u64, n: u64, at: u64, opcode: u32) {
    if !super::tune::race_checks() {
        return;
    }
    let s = CPW_SEQ.fetch_add(1, Ordering::AcqRel) + 1;
    let after = AFTER_BATCH.with(|c| c.get());
    let q: Arc<str> = queue.into();
    let mut g = CPW_LOG.lock();
    let m = g.get_or_insert_with(HashMap::new);
    if m.len() > 1 << 21 {
        m.clear();
    }
    let mut g8 = a & !7;
    while g8 < a + n.min(1 << 16) {
        m.insert(g8, (s, after, q.clone(), at, opcode));
        g8 += 8;
    }
}

/// The latest CPU-performed CP write into [a, a + n) with an order number
/// above `after` (as `cpw_since`).
pub fn cpw_since_range(a: u64, n: u64, after: u64) -> Option<(u64, u64, String, u64, u32)> {
    let g = CPW_LOG.lock();
    let m = g.as_ref()?;
    let mut best: Option<&CpwEntry> = None;
    let mut g8 = a & !7;
    while g8 < a + n {
        if let Some(e) = m.get(&g8).filter(|e| e.0 > after) {
            if best.is_none_or(|b| e.0 > b.0) {
                best = Some(e);
            }
        }
        g8 += 8;
    }
    best.map(|e| (e.0, e.1, e.2.to_string(), e.3, e.4))
}

/// The last CPU-performed CP write to the granule of `addr` with an order
/// number above `after`: (number, batch it ran after, queue, packet, opcode).
pub fn cpw_since(addr: u64, after: u64) -> Option<(u64, u64, String, u64, u32)> {
    let g = CPW_LOG.lock();
    let e = g.as_ref()?.get(&(addr & !7))?;
    (e.0 > after).then(|| (e.0, e.1, e.2.to_string(), e.3, e.4))
}

fn note_write(queue: &str, addr: u64, value: u64, at: u64) {
    super::homes::cpu_written(addr, 8);
    if crate::jobidle::classify() {
        crate::jobidle::lbl_cpu(addr, value);
    }
    if WAITED.lock().as_ref().is_some_and(|w| w.contains(&(addr & !7))) {
        let mut g = LABEL_WRITES.lock();
        let h = g.get_or_insert_with(HashMap::new).entry(addr).or_default();
        // A repeated value refreshes its time: counters several queues
        // write each frame keep their recent frames in the window.
        match h.back_mut() {
            Some(last) if last.1 == value => last.0 = Instant::now(),
            _ => {
                if h.len() >= LABEL_WRITES_KEEP {
                    h.pop_front();
                }
                h.push_back((Instant::now(), value));
                LABEL_WRITES_GEN.fetch_add(1, Ordering::Release);
            }
        }
    }
    if label_hist_all() {
        label_writes_all_note(addr, value);
    }
    {
        let mut g = LAST_WRITE.lock();
        let m = g.get_or_insert_with(Default::default);
        if m.len() > 1 << 16 {
            m.clear();
        }
        m.insert(addr & !7, (queue.to_string(), value, at, addr));
    }
    latch_waits(addr & !7, 8);
    label_event(queue, b'W', addr, value, 0, at);
}

/// A WAIT_REG_MEM in progress. Hardware polls continuously, so a label one
/// queue sets is seen by a queue already waiting on it even if the CPU
/// resets it soon after (the title resets per-frame labels while building
/// the next frame). Our pollers sleep between checks and missed such
/// short-lived values, leaving every queue waiting on another (runs
/// 20261008-185032, -204128, -210312). CP writes therefore evaluate the
/// waits on the written word at once and latch the ones they satisfy.
struct ActiveWait {
    addr: u64,
    wide: bool,
    func: u32,
    mask: u64,
    reference: u64,
    hit: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// When the wait began (`label_sampler` watches waits blocked `SAMPLE_AFTER`).
    since: Instant,
    /// The value the label sampler saw last (`u64::MAX` before its first look).
    seen: AtomicU64,
}

static ACTIVE_WAITS: parking_lot::Mutex<Vec<ActiveWait>> = parking_lot::Mutex::new(Vec::new());
/// Blocking waits in progress (cheap check before taking the lock).
static ACTIVE_COUNT: AtomicU64 = AtomicU64::new(0);

/// A wait on a label a GPU queue writes sleeps on the label's own address
/// (`WaitOnAddress`, `tune label_wake`) instead of polling: a promise for
/// the label, a latched CP write or a GPU-performed write to it wakes the
/// waits on that address (and a change of its value in memory before they
/// sleep). The compute queues wait on the graphics queue's labels 12-23 ms
/// at a time, ~4 times per frame each, and their polls (spins, yields,
/// 100 us sleeps) took the front end's CPUs (FINDINGS.md 2026-10-16).
fn wake_label(addr: u64, bytes: u8) {
    if ACTIVE_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    unsafe { windows_sys::Win32::System::Threading::WakeByAddressAll(addr as *const core::ffi::c_void) };
    if bytes >= 8 {
        // A 32-bit wait on its upper half.
        unsafe { windows_sys::Win32::System::Threading::WakeByAddressAll((addr + 4) as *const core::ffi::c_void) };
    }
}

/// How long a wait blocks before the label sampler watches its word (`label_sampler`).
const SAMPLE_AFTER: Duration = Duration::from_millis(100);
/// Waits the label sampler latched: it read a value satisfying them that their waiter had not
/// polled yet (diagnostics; the waiter may have seen some of them itself an instant later).
pub static SAMPLER_LATCHED: AtomicU64 = AtomicU64::new(0);
/// Value changes the label sampler saw on blocked waits' words that no CP event explains (the
/// CPU's or shader work's writes; diagnostics).
pub static SAMPLER_CHANGES: AtomicU64 = AtomicU64::new(0);

/// Starts the label sampler once (`label_sampler`).
fn ensure_label_sampler() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if let Err(e) = crate::thread::spawn_host("gpu-labelsample", 1 << 20, Box::new(label_sampler)) {
            crate::warn!("gpu: no label sampler ({e})");
        }
    });
}

/// One thread reads the word of every wait blocked `SAMPLE_AFTER` or longer about every 50 us:
/// a change goes to the label log (`V`, a value no CP write made: the CPU's or shader work's),
/// and a value that satisfies the wait latches it (`Q`), as a CP write's does and as a hardware
/// queue polling the label would see it. The waiters sleep up to 1 ms on the label's address,
/// which only CP writes wake, and prepare work ahead between polls: in 2026-11-23 -030658 the
/// compute queues slept through flags set to 1 and reset by the CPU or shader work, 3-5 s
/// stalls each time (FINDINGS.md 2026-11-26). Waits shorter than `SAMPLE_AFTER` (nearly all of
/// them in play) are left to their waiters; with none longer the thread sleeps 5 ms a look.
fn label_sampler() {
    crate::log::set_thread_name("gpu-labelsample");
    loop {
        if crate::gpu::shutting_down() {
            return;
        }
        let mut long = false;
        let mut woke: Vec<(u64, u64, u64, u8)> = Vec::new();
        let mut changed: Vec<(u64, u64)> = Vec::new();
        if ACTIVE_COUNT.load(Ordering::Acquire) != 0 {
            let g = ACTIVE_WAITS.lock();
            for w in g.iter() {
                if w.since.elapsed() < SAMPLE_AFTER || w.hit.load(Ordering::Relaxed) {
                    continue;
                }
                long = true;
                // (Mapped too: the sampler must not fault where a waiter's own read would not run.)
                if !guest_readable(w.addr, if w.wide { 8 } else { 4 }) {
                    continue;
                }
                let v = unsafe { if w.wide { rd64(w.addr) } else { rd32(w.addr) as u64 } };
                let prev = w.seen.swap(v, Ordering::Relaxed);
                if prev != u64::MAX && prev != v {
                    changed.push((w.addr, v));
                }
                if compare(w.func, v & w.mask, w.reference & w.mask) {
                    w.hit.store(true, Ordering::SeqCst);
                    woke.push((w.addr, v, w.reference, if w.wide { 8 } else { 4 }));
                }
            }
        }
        for (a, v) in changed {
            SAMPLER_CHANGES.fetch_add(1, Ordering::Relaxed);
            label_event("gpu-labelsample", b'V', a, v, 0, 0);
        }
        for (a, v, r, bytes) in woke {
            SAMPLER_LATCHED.fetch_add(1, Ordering::Relaxed);
            label_event("gpu-labelsample", b'Q', a, v, r, 0);
            wake_label(a, bytes);
        }
        crate::thread::short_sleep(if long { Duration::from_micros(50) } else { Duration::from_millis(5) });
    }
}

/// Whether a queue blocks on the label-sized word at `a` now.
pub(super) fn waited_now(a: u64) -> bool {
    if ACTIVE_COUNT.load(Ordering::Acquire) == 0 {
        return false;
    }
    let a = a & !7;
    ACTIVE_WAITS.lock().iter().any(|w| w.addr & !7 == a)
}
/// Waits satisfied by a latched CP write whose value was gone by the time
/// the waiter looked again (diagnostics).
pub static LATCHED: AtomicU64 = AtomicU64::new(0);
/// Parallel runs split at equal recording cost (`tune par_cost`).
pub static PAR_COSTED: AtomicU64 = AtomicU64::new(0);
/// Batches the graphics queue ended for `tune split_every` (diagnostics).
pub static SPLITS: AtomicU64 = AtomicU64::new(0);
/// Sleeps of label waits on their label's address (diagnostics).
pub static WAKE_SLEEPS: AtomicU64 = AtomicU64::new(0);

/// Latches the active waits overlapping [addr, addr+bytes) that the
/// current memory contents satisfy (called right after a CP write).
fn latch_waits(addr: u64, bytes: u64) {
    let g = ACTIVE_WAITS.lock();
    let mut hits: Vec<u64> = Vec::new();
    for w in g.iter() {
        let n = if w.wide { 8 } else { 4 };
        if w.addr < addr + bytes && addr < w.addr + n {
            let v = if w.wide { unsafe { rd64(w.addr) } } else { (unsafe { rd32(w.addr) }) as u64 };
            if compare(w.func, v & w.mask, w.reference & w.mask) {
                w.hit.store(true, Ordering::SeqCst);
                hits.push(w.addr);
            }
        }
    }
    drop(g);
    for a in hits {
        wake_label(a, 4);
    }
}

/// A label write the GPU performed in order within a batch
/// (`Exec::gpu_cp_write`), seen once the batch completed: recorded like a
/// CPU-performed CP write (the history late waiters pass on, `missed_write`)
/// and latched for the active waits its value satisfies (by the value: the
/// title may have reset the label since). Without this, a queue reaching its
/// wait after the batch completed and the label was reset blocked forever:
/// run 20261012-141114 stopped at flip 737 with graphics and acb0x50 waiting
/// for 1 at 0x11d37ff7e0, which acb0x20's GPU-side write had set ("recorded
/// writes none").
pub(super) fn gpu_label_written(queue: &str, addr: u64, value: u64, bytes: u8) {
    if WAITED.lock().as_ref().is_some_and(|w| w.contains(&(addr & !7))) {
        let mut g = LABEL_WRITES.lock();
        let h = g.get_or_insert_with(HashMap::new).entry(addr).or_default();
        match h.back_mut() {
            Some(last) if last.1 == value => last.0 = Instant::now(),
            _ => {
                if h.len() >= LABEL_WRITES_KEEP {
                    h.pop_front();
                }
                h.push_back((Instant::now(), value));
                LABEL_WRITES_GEN.fetch_add(1, Ordering::Release);
            }
        }
    }
    if label_hist_all() {
        label_writes_all_note(addr, value);
    }
    let mut woke: Vec<u64> = Vec::new();
    {
        let g = ACTIVE_WAITS.lock();
        for w in g.iter() {
            // The waited word within the written bytes.
            let v = if w.addr == addr {
                if w.wide {
                    if bytes < 8 {
                        continue;
                    }
                    value
                } else {
                    value & 0xFFFF_FFFF
                }
            } else if !w.wide && bytes >= 8 && w.addr == addr + 4 {
                value >> 32
            } else {
                continue;
            };
            if compare(w.func, v & w.mask, w.reference & w.mask) {
                w.hit.store(true, Ordering::SeqCst);
                woke.push(w.addr);
            }
        }
    }
    for a in woke {
        wake_label(a, 4);
    }
    label_event(queue, b'W', addr, value, 0, 0);
}

/// Label activity of all queues (CP writes, waits) on addresses some
/// WAIT_REG_MEM polls: a flight recorder dumped for the label when a wait
/// stalls. A value that changes between CP events was written by the CPU
/// (or by shader work).
struct LabelEvent {
    us: u64,
    queue: String,
    /// W = CP write, I = wait satisfied at once, S = wait blocks, E = wait
    /// satisfied, L = wait satisfied by a latched CP write.
    kind: u8,
    addr: u64,
    value: u64,
    reference: u64,
    packet: u64,
    /// The title submission its command processor was running (`CUR_SUB`).
    sub: u64,
}

thread_local! {
    /// The title submission the calling command processor runs (`Cp::new_submission`;
    /// the label log's events carry it: `label_dump`).
    static CUR_SUB: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The issuing CP's submission ordinal for an armed whole-pass origin.
#[allow(dead_code)] // Called by the whole-pass origin integration.
pub(in crate::gpu) fn current_submission() -> u64 { CUR_SUB.with(std::cell::Cell::get) }

static LABEL_LOG: parking_lot::Mutex<std::collections::VecDeque<LabelEvent>> = parking_lot::Mutex::new(std::collections::VecDeque::new());
static WAITED: parking_lot::Mutex<Option<HashSet<u64>>> = parking_lot::Mutex::new(None);

/// Whether a command processor of ours has waited on the label at `a`
/// (WAIT_REG_MEM on memory: `tune fe2_cpw_waited`).
pub(super) fn cp_waited(a: u64) -> bool {
    WAITED.lock().as_ref().is_some_and(|w| w.contains(&(a & !7)))
}

/// Label values deferred CP writes will store: address -> (batch sequence,
/// value, bytes, whether the CPU stores it after the batch completed rather
/// than the GPU within it, when it was made, its writer's view then: the
/// epoch the CPU writes the title ordered before the write are older than,
/// every earlier wait of the writer having passed). A WAIT_REG_MEM that a promised value satisfies passes at
/// once and orders its queue after that batch (`Exec::depend_on`): its later
/// GPU work follows the batch on the device queue, its CP writes wait for
/// it, its CP reads wait for unfinished writers (`Exec::sync_for_reads`), so
/// the command processors record ahead of the GPU instead of idling until
/// each batch completes. `DS_PROMISES=0` turns this off.
static PROMISES: parking_lot::Mutex<Option<HashMap<u64, (u64, u64, u8, bool, Instant, u32)>>> = parking_lot::Mutex::new(None);
/// Moves with every promise made: a polling wait looks at the promises
/// again only then (one that did not satisfy it cannot start to; it can
/// only go stale). Every poll took PROMISES' lock before: ~6% of the
/// compute queues' busy samples, run 20261013-115322.
static PROMISE_GEN: AtomicU64 = AtomicU64::new(0);
/// Waits passed on a promise (diagnostics).
pub static PROMISED: AtomicU64 = AtomicU64::new(0);
/// Multi-draw packets (DRAW_INDIRECT_MULTI / DRAW_INDEX_INDIRECT_MULTI), the
/// draws they expanded to, and those packets whose count GPU work wrote
/// (diagnostics: how much of the per-draw work they cause).
pub static MDI_PACKETS: AtomicU64 = AtomicU64::new(0);
/// Waits passed on a GPU queue's write that ended no copy-cache epoch
/// (`Cp::last_wait_gpu`).
pub static EPOCH_GPU_WAITS: AtomicU64 = AtomicU64::new(0);
/// Waits that ended no epoch under front end 2: [passed again on
/// a counter's value, gone past].
pub static QUIET_WAITS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
pub static MDI_DRAWS: AtomicU64 = AtomicU64::new(0);
pub static MDI_COUNT_FROM_MEMORY: AtomicU64 = AtomicU64::new(0);
/// Indexed indirect draws whose arguments ran past the bound index buffer
/// (`Cp::checked_index_args`): [dropped, drawn as read again].
pub static ARGS_BEYOND: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

fn promises_on() -> bool {
    super::tune::promises()
}

pub(super) fn promise(seq: u64, addr: u64, value: u64, bytes: u8, by_cpu: bool, view: u32) {
    if !promises_on() {
        return;
    }
    let mut g = PROMISES.lock();
    let m = g.get_or_insert_with(HashMap::new);
    if m.len() > 1 << 14 {
        let done = super::exec::completed_seq();
        m.retain(|_, p| p.0 > done);
    }
    // (Made where its writer's batch was submitted, or for a CP effect
    // recorded by a command processor holding nothing: every wait before
    // the write had passed and its view took them in.)
    m.insert(addr, (seq, value, bytes, by_cpu, Instant::now(), view));
    drop(g);
    PROMISE_GEN.fetch_add(1, Ordering::Release);
    wake_label(addr, bytes);
    // (Core2: a recorder scan may lift a hold the promise meets, `planner::claim`.)
    if super::tune::core2() != 0 {
        super::core2::planner::poke();
    }
}

/// Moves with every promise made (`promise`): core2's claim scan looks at the promises again only
/// when it has moved.
pub(super) fn core2_promise_gen() -> u64 {
    PROMISE_GEN.load(Ordering::Acquire)
}

/// The batch whose promised write to `addr` satisfies the comparison,
/// whether the CPU performs that write, and its writer's view then.
fn promised(addr: u64, wide: bool, func: u32, mask: u64, reference: u64) -> Option<(u64, bool, u32)> {
    let g = PROMISES.lock();
    let &(seq, value, bytes, by_cpu, _, epoch) = g.as_ref()?.get(&addr)?;
    if seq <= super::exec::completed_seq() || (wide && bytes < 8) {
        return None;
    }
    let v = if wide { value } else { value & 0xFFFF_FFFF };
    compare(func, v & mask, reference & mask).then_some((seq, by_cpu, epoch))
}

/// The unfinished batch whose promised write to `addr` is `v` (the value a
/// wait read there: the GPU may have stored it already), for ordered async
/// compute (`Exec::xq_label`).
pub(super) fn promised_writer(addr: u64, v: u64, wide: bool) -> Option<u64> {
    let g = PROMISES.lock();
    let &(seq, value, bytes, _, _, _) = g.as_ref()?.get(&addr)?;
    let same = if wide { bytes >= 8 && value == v } else { value & 0xFFFF_FFFF == v & 0xFFFF_FFFF };
    (same && seq > super::exec::completed_seq()).then_some(seq)
}
const LABEL_LOG_CAP: usize = 1 << 15;

/// `DS_LABEL_HIST_ALL=1` (diagnosis): the label log records every label write, not only those of
/// labels a command processor has waited on, in a ring of 1 << 19 events (a long-wait line then
/// prints the history of a label nobody waited on before).
fn label_hist_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_LABEL_HIST_ALL").ok().as_deref() == Some("1"))
}

fn label_event(queue: &str, kind: u8, addr: u64, value: u64, reference: u64, packet: u64) {
    let a = addr & !7;
    if matches!(kind, b'I' | b'P' | b'M' | b'K' | b'E' | b'L') && queue == "gpu-gfx" && super::drawtrace::mode() != 0 {
        super::drawtrace::note_wait(a, value, kind);
    }
    if kind == b'W' && !label_hist_all() && !WAITED.lock().as_ref().is_some_and(|w| w.contains(&a)) {
        return;
    }
    static T0: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let us = T0.get_or_init(Instant::now).elapsed().as_micros() as u64;
    let mut g = LABEL_LOG.lock();
    let cap = if label_hist_all() { 1 << 19 } else { LABEL_LOG_CAP };
    if g.len() >= cap {
        g.pop_front();
    }
    g.push_back(LabelEvent { us, queue: queue.to_string(), kind, addr: a, value, reference, packet, sub: CUR_SUB.with(|c| c.get()) });
}

/// The last `n` events of the label log, oldest first (control `labels <n>`: the queues'
/// label choreography over a few frames, `tools/labelflow.py`). Kinds beyond `LabelEvent`'s:
/// F a flip (value: the title submission), G a wait gone past (a stretch begins), C / D that
/// stretch committed / dropped, and inside held recording i (memory holds), o (its own held
/// write), p (a promise), m (a missed write or counter), x (the stretch stops there).
pub fn label_dump(n: usize) -> String {
    let g = LABEL_LOG.lock();
    let mut out = String::with_capacity(n.min(g.len()) * 96);
    for e in g.iter().skip(g.len().saturating_sub(n)) {
        let writer = last_write(e.addr).map(|w| w.0).unwrap_or_default();
        out.push_str(&format!("{} {} {} {} {:#x} {:#x} {:#x} {:#x} {}
", e.us, e.queue, e.sub, e.kind as char, e.addr, e.value, e.reference, e.packet, if writer.is_empty() { "-" } else { &writer }));
    }
    out
}

/// The recorded history of one label (newest last).
fn label_history(addr: u64, max: usize) -> String {
    let a = addr & !7;
    let g = LABEL_LOG.lock();
    let ev: Vec<&LabelEvent> = g.iter().filter(|e| e.addr == a).collect();
    let mut out = String::new();
    for e in &ev[ev.len().saturating_sub(max)..] {
        let what = match e.kind {
            b'W' => format!("wrote {:#x}", e.value),
            b'I' => format!("wait ref {:#x}: satisfied at once (value {:#x})", e.reference, e.value),
            b'S' => format!("wait ref {:#x}: blocks (value {:#x})", e.reference, e.value),
            b'L' => format!("wait ref {:#x}: satisfied by a CP write it latched (value now {:#x})", e.reference, e.value),
            b'P' => format!("wait ref {:#x}: passed on a promised write (value now {:#x})", e.reference, e.value),
            b'M' => format!("wait ref {:#x}: passed on a write made after its submission (value now {:#x})", e.reference, e.value),
            b'K' => format!("wait ref {:#x}: passed, its counter moved on past it (value now {:#x})", e.reference, e.value),
            b'V' => format!("changed to {:#x}, seen by the label sampler (no CP wrote it: the CPU or shader work)", e.value),
            b'Q' => format!("a wait for {:#x} latched by the label sampler (value {:#x})", e.reference, e.value),
            _ => format!("wait ref {:#x}: satisfied (value {:#x})", e.reference, e.value),
        };
        out.push_str(&format!("\n    {:>10.3} ms {} {what} (packet {:#x})", e.us as f64 / 1000.0, e.queue, e.packet));
    }
    out
}

/// Records the label-sized words of a block the CP wrote (DMA fills and
/// copies up to 16 KiB; larger blocks are data, not labels).
fn note_block(queue: &str, addr: u64, bytes: u64, at: u64) {
    super::homes::cpu_written(addr, bytes);
    if bytes > 16 << 10 {
        return;
    }
    let mut a = addr & !7;
    while a < addr + bytes {
        let v = if valid(a, 8) { unsafe { std::ptr::read_volatile(a as *const u64) } } else { 0 };
        note_write(queue, a, v, at);
        a += 8;
    }
}

/// Blocking label waits per (waiting queue, queue that last wrote the
/// label): count and nanoseconds (`profile report`).
static WAIT_STATS: parking_lot::Mutex<Option<HashMap<(String, String), (u64, u64)>>> = parking_lot::Mutex::new(None);

pub fn reset_wait_stats() {
    *WAIT_STATS.lock() = None;
    *EPOCH_WAITS.lock() = None;
    *EPOCH_CLASSES.lock() = None;
    *EPOCH_REPEATS.lock() = None;
    *LONG_WAITS.lock() = None;
    LONG_WAITS_LOGGED.store(0, Ordering::Relaxed);
}

/// Waits the CPU released (new copy-cache epochs, DS_PROFILE_GPU): (queue,
/// label, last CP write there) -> count.
static EPOCH_WAITS: parking_lot::Mutex<Option<HashMap<(String, u64, String), u64>>> = parking_lot::Mutex::new(None);
/// The same by (queue, how the wait passed (`Cp::last_wait_kind`), what the
/// label held) -> (count, labels).
static EPOCH_CLASSES: parking_lot::Mutex<Option<HashMap<(String, u8, &'static str), (u64, std::collections::HashSet<u64>)>>> = parking_lot::Mutex::new(None);
/// The same by (queue, label) -> (the value at the last such pass, passes
/// on that same value again, passes on a new one, the comparison).
static EPOCH_REPEATS: parking_lot::Mutex<Option<HashMap<(String, u64), (u64, u64, u64, u32)>>> = parking_lot::Mutex::new(None);

fn epoch_wait_lines() -> String {
    let g = EPOCH_WAITS.lock();
    let Some(m) = g.as_ref() else { return String::new() };
    let mut v: Vec<(&(String, u64, String), &u64)> = m.iter().collect();
    v.sort_by(|a, b| b.1.cmp(a.1));
    let total: u64 = v.iter().map(|x| *x.1).sum();
    let mut s = format!("    waits the CPU released (copy-cache epochs), {total} in all:\n");
    for ((q, a, by), n) in v.iter().take(12) {
        s.push_str(&format!("      {q} label {a:#x} ({by}): {n}\n"));
    }
    drop(g);
    let g = EPOCH_CLASSES.lock();
    if let Some(m) = g.as_ref() {
        let mut v: Vec<_> = m.iter().collect();
        v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
        s.push_str("    the same by queue, how the wait passed (I at once, M a write seen since or a counter past it, E after polling, P/L on a GPU write) and what the label held:\n");
        for ((q, k, what), (n, labels)) in v.iter().take(24) {
            s.push_str(&format!("      {q} {} {what}: {n} ({} labels)\n", *k as char, labels.len()));
        }
    }
    drop(g);
    let g = EPOCH_REPEATS.lock();
    if let Some(m) = g.as_ref() {
        let mut v: Vec<_> = m.iter().collect();
        v.sort_by(|a, b| (b.1 .1 + b.1 .2).cmp(&(a.1 .1 + a.1 .2)));
        let (same, new) = m.values().fold((0u64, 0u64), |(s, n), r| (s + r.1, n + r.2));
        s.push_str(&format!("    the same by label: {same} passed on the value the queue's last such pass there saw, {new} on a new one; by label (same / new, comparison):\n"));
        for ((q, a), (_, same, new, func)) in v.iter().take(16) {
            s.push_str(&format!("      {q} label {a:#x}: {same} / {new} (func {func})\n"));
        }
    }
    s
}

/// The graphics command processor's time by packet class (`tune
/// cp_classes`): [ns without waits, packets, ns of waits] for draws and
/// dispatches of own chunks of parallel runs, draws and dispatches of serial
/// runs, CP effects (other packets), state packets, NOPs and private
/// operations, planning parallel runs, collecting their chunks, submissions
/// at buffer ends.
static CP_CLASSES: [[AtomicU64; 3]; 10] = [const { [const { AtomicU64::new(0) }; 3] }; 10];
/// The graphics command processor's serial commands by why they were not in
/// a parallel run (`tune cp_classes`): `SERIAL_WHY_NAMES`.
static SERIAL_WHY: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];
/// The same for the compute queue `tune cp_classes_acb` names, and its
/// commands recorded in its own chunks of runs (index 14).
static SERIAL_WHY_ACB: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
/// Census (`tune cp_classes`, the queue `cp_classes_acb` names): its runs as
/// they would be if label writes, label waits and flushes did not end them
/// (`Cp::handshake_census`): stretches scanned, their commands, commands in
/// stretches long enough to split, the ends met (other packets, buffer ends).
static HS_CENSUS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// The graphics CP's serial runs (`tune cp_classes`): [runs planned and left
/// serial, commands executed in them, of those with the epoch unchanged since
/// the run was planned, ns from planning to each command summed].
static RUN_EPOCHS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const SERIAL_WHY_NAMES: [&str; 14] = ["small fetched buffers", "streamed", "runs of 1", "runs of 2-7", "runs of 8-31", "runs of 32-127", "runs of 128 or more", "other", "small fetched buffers' count", "past a run", "past a label wait", "predicated", "held otherwise", "no plan made"];
/// FRAMES when the classes were last cleared.
static CP_CLASSES_FROM: AtomicU64 = AtomicU64::new(0);
/// The same per PM4 opcode for the compute queue `tune cp_classes_acb`
/// names: [ns without waits, packets, ns of waits].
static ACB_OPS: [[AtomicU64; 3]; 256] = [const { [const { AtomicU64::new(0) }; 3] }; 256];
/// The graphics command processor's packets recorded past label waits
/// (`tune cp_classes`), per PM4 opcode: [ns without waits, packets, ns of
/// waits].
static STRETCH_OPS: [[AtomicU64; 3]; 256] = [const { [const { AtomicU64::new(0) }; 3] }; 256];

/// The graphics CP's indexed indirect draws by part (`tune cp_classes`):
/// [count, ns] per `IDRAW_PART_NAMES`.
pub static IDRAW_PARTS: [[AtomicU64; 2]; 18] = [const { [const { AtomicU64::new(0) }; 2] }; 18];
const IDRAW_PART_NAMES: [&str; 6] = ["argument sync", "location checks", "repeats", "their index bindings", "indirect drawn in full", "every draw in full"];
const IDRAW_GROUP_NAMES: [&str; 3] = ["the graphics CP outside stretches", "the graphics CP past label waits", "its workers"];

thread_local! {
    /// This thread's `IDRAW_PARTS` group (0 the graphics CP, 1 the same in
    /// a stretch past a label wait, 2 its workers).
    static IDRAW_GROUP: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Adds a part's time since `t` (`IDRAW_PARTS`).
pub fn idraw_part(k: usize, t: Option<Instant>) {
    if let Some(t) = t {
        let k = k + 6 * IDRAW_GROUP.with(|g| g.get());
        IDRAW_PARTS[k][0].fetch_add(1, Ordering::Relaxed);
        IDRAW_PARTS[k][1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// Times every draw recorded in full (`IDRAW_PARTS`) when dropped.
struct EveryLap(Option<Instant>);

impl Drop for EveryLap {
    fn drop(&mut self) {
        idraw_part(5, self.0);
    }
}

/// Times a draw recorded in full (`IDRAW_PARTS`) when dropped.
struct FullLap(Option<Instant>);

impl Drop for FullLap {
    fn drop(&mut self) {
        idraw_part(4, self.0);
    }
}

fn stretch_op_end(opcode: u32, t: Option<(Instant, u64)>) {
    let Some((t0, w0)) = t else { return };
    let waited = super::timeline::waited_ns().saturating_sub(w0);
    let ns = (t0.elapsed().as_nanos() as u64).saturating_sub(waited);
    let c = &STRETCH_OPS[(opcode & 0xFF) as usize];
    c[0].fetch_add(ns, Ordering::Relaxed);
    c[1].fetch_add(1, Ordering::Relaxed);
    c[2].fetch_add(waited, Ordering::Relaxed);
}

fn acb_op_end(opcode: u32, t: Option<(Instant, u64)>) {
    let Some((t0, w0)) = t else { return };
    let waited = super::timeline::waited_ns().saturating_sub(w0);
    let ns = (t0.elapsed().as_nanos() as u64).saturating_sub(waited);
    let c = &ACB_OPS[(opcode & 0xFF) as usize];
    c[0].fetch_add(ns, Ordering::Relaxed);
    c[1].fetch_add(1, Ordering::Relaxed);
    c[2].fetch_add(waited, Ordering::Relaxed);
}

fn op_name(opcode: u32) -> String {
    let n = match opcode {
        op::NOP => "NOP",
        op::SET_BASE => "SET_BASE",
        op::DISPATCH_DIRECT => "DISPATCH_DIRECT",
        op::DISPATCH_INDIRECT => "DISPATCH_INDIRECT",
        op::COND_EXEC => "COND_EXEC",
        op::WRITE_DATA => "WRITE_DATA",
        op::WAIT_REG_MEM => "WAIT_REG_MEM",
        op::INDIRECT_BUFFER => "INDIRECT_BUFFER",
        op::COPY_DATA => "COPY_DATA",
        op::EVENT_WRITE => "EVENT_WRITE",
        op::RELEASE_MEM => "RELEASE_MEM",
        op::DMA_DATA => "DMA_DATA",
        op::ACQUIRE_MEM => "ACQUIRE_MEM",
        op::SET_SH_REG => "SET_SH_REG",
        op::SET_SH_REG_INDEX => "SET_SH_REG_INDEX",
        op::SET_UCONFIG_REG => "SET_UCONFIG_REG",
        op::LOAD_SH_REG_INDEX => "LOAD_SH_REG_INDEX",
        op::WAIT_REG_MEM64 => "WAIT_REG_MEM64",
        op::DRAW_INDEX_2 => "DRAW_INDEX_2",
        op::DRAW_INDEX_AUTO => "DRAW_INDEX_AUTO",
        op::DRAW_INDEX_OFFSET_2 => "DRAW_INDEX_OFFSET_2",
        op::DRAW_INDIRECT => "DRAW_INDIRECT",
        op::DRAW_INDEX_INDIRECT => "DRAW_INDEX_INDIRECT",
        op::SET_CONTEXT_REG => "SET_CONTEXT_REG",
        1 => "label submissions after packets",
        _ => return format!("op {opcode:#04x}"),
    };
    n.to_string()
}
/// The planner's time (`tune cp_classes`; ns): [runs left serial, their
/// count, then for runs split: the scan, setup (fast clears, homes,
/// indirect-argument reads), the chunks' start states, the rest of starting
/// the workers, their count; then of starting: getting the workers and the
/// unsubmitted writes, submitting the batch before the run, making the run,
/// waking the workers].
static PLAN_PHASES: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
/// The chunk start states' and the end state's clones inside `PLAN_PHASES[4]`
/// (ns; `tune cp_classes`).
static PLAN_CLONE_NS: AtomicU64 = AtomicU64::new(0);
/// The chunk start states' walk (`tune cp_classes`): [packets walked, indirect draws among
/// them, ns applying those (their arguments read for the user SGPRs they set)].
static PLAN_WALK: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Runs planned while the batch being recorded had writes (`tune
/// cp_classes`): [such runs, runs whose writes the forwarded copies all
/// cover, the written ranges, the ranges' pieces not covered].
static PLAN_MAIN_WRITES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Lap clock of `par_plan` (`PLAN_PHASES`).
struct PlanLaps(Option<Instant>);

impl PlanLaps {
    fn mark(&mut self, k: usize) {
        if let Some(t) = self.0 {
            let now = Instant::now();
            PLAN_PHASES[k].fetch_add((now - t).as_nanos() as u64, Ordering::Relaxed);
            self.0 = Some(now);
        }
    }
}

const CP_CLASS_NAMES: [&str; 10] = ["own parallel chunks: draws", "own parallel chunks: dispatches", "serial draws", "serial dispatches", "CP effects", "state", "NOPs and private operations", "planning", "collecting", "buffer-end submissions"];

/// A packet class's start (`cp_classes`): the clock and the thread's waits.
fn class_start(on: bool) -> Option<(Instant, u64)> {
    on.then(|| (Instant::now(), super::timeline::waited_ns()))
}

fn class_end(k: usize, t: Option<(Instant, u64)>) {
    let Some((t0, w0)) = t else { return };
    let waited = super::timeline::waited_ns().saturating_sub(w0);
    let ns = (t0.elapsed().as_nanos() as u64).saturating_sub(waited);
    let c = &CP_CLASSES[k];
    c[0].fetch_add(ns, Ordering::Relaxed);
    c[1].fetch_add(1, Ordering::Relaxed);
    c[2].fetch_add(waited, Ordering::Relaxed);
}

/// `DS_OP_CENSUS=1` (diagnosis, 2026-11-16 night): the main graphics command processor's
/// packets outside its own share of runs, by opcode and nesting (top-level buffer, deeper),
/// and those a held recorder refuses (`Cp::held_refuses`) by reason: where a command processor
/// that only walks and plans (its stretches recorded held on the workers) would have to stop.
fn op_census_on() -> bool {
    static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *W.get_or_init(|| std::env::var("DS_OP_CENSUS").ok().as_deref() == Some("1"))
}
static OP_CENSUS: [[AtomicU64; 256]; 2] = [const { [const { AtomicU64::new(0) }; 256] }; 2];
static OP_REFUSED: parking_lot::Mutex<Vec<(&'static str, u64)>> = parking_lot::Mutex::new(Vec::new());

fn op_census(opcode: u32, depth: u32, refused: Option<&'static str>) {
    OP_CENSUS[(depth > 1) as usize][(opcode & 0xFF) as usize].fetch_add(1, Ordering::Relaxed);
    if let Some(why) = refused {
        let mut g = OP_REFUSED.lock();
        match g.iter_mut().find(|e| e.0 == why) {
            Some(e) => e.1 += 1,
            None => g.push((why, 1)),
        }
    }
}

/// The census line (`DS_OP_CENSUS=1`; "" otherwise), per flip since the profile's reset.
pub fn op_census_line() -> String {
    if !op_census_on() {
        return String::new();
    }
    let flips = super::FRAMES.load(Ordering::Relaxed).saturating_sub(CP_CLASSES_FROM.load(Ordering::Relaxed)).max(1) as f64;
    let mut parts = Vec::new();
    for (d, name) in [(0usize, "top level"), (1, "nested")] {
        let mut v: Vec<(usize, u64)> = OP_CENSUS[d].iter().enumerate().map(|(k, c)| (k, c.load(Ordering::Relaxed))).filter(|x| x.1 > 0).collect();
        v.sort_by_key(|x| std::cmp::Reverse(x.1));
        let s: Vec<String> = v.iter().map(|&(k, n)| format!("{} {:.1}", op_name(k as u32), n as f64 / flips)).collect();
        parts.push(format!("{name}: {}", s.join(", ")));
    }
    let mut r = OP_REFUSED.lock().clone();
    r.sort_by_key(|x| std::cmp::Reverse(x.1));
    let rs: Vec<String> = r.iter().map(|&(w, n)| format!("{w} {:.1}", n as f64 / flips)).collect();
    format!("    graphics command processor's own packets per flip outside its run shares (`DS_OP_CENSUS`): {}; held recording refuses: {}\n", parts.join("; "), rs.join(", "))
}

/// Clears the packet classes (`profile reset`).
pub fn reset_classes() {
    PLAN_CLONE_NS.store(0, Ordering::Relaxed);
    for c in OP_CENSUS.iter().flatten() {
        c.store(0, Ordering::Relaxed);
    }
    OP_REFUSED.lock().clear();
    for c in CP_CLASSES.iter().flatten().chain(ACB_OPS.iter().flatten()).chain(STRETCH_OPS.iter().flatten()).chain(IDRAW_PARTS.iter().flatten()).chain(SERIAL_WHY.iter()).chain(SERIAL_WHY_ACB.iter()).chain(HS_CENSUS.iter()).chain(PLAN_PHASES.iter()).chain(PLAN_WALK.iter()).chain(PLAN_MAIN_WRITES.iter()).chain(RUN_EPOCHS.iter()).chain(CB_CENSUS.iter().flatten()) {
        c.store(0, Ordering::Relaxed);
    }
    CP_CLASSES_FROM.store(super::FRAMES.load(Ordering::Relaxed), Ordering::Relaxed);
}

/// `DS_CB_CENSUS=1` (diagnosis): every command buffer a command processor
/// runs (as `Cp::run` enters or chains to it) hashed by its contents, with
/// the registers at its start, and with its address too, against those its
/// command processor ran in the last CB_FLIPS flips: how much of a frame's
/// recording repeats a recent frame's (the reach of reusing recordings
/// across frames, before the memory their commands read).
fn cb_census_on() -> bool {
    static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *W.get_or_init(|| std::env::var("DS_CB_CENSUS").ok().as_deref() == Some("1"))
}

/// Diagnosis (`DS_CB_SHAPE=<flip>`): the graphics command processor's
/// stream during that flip, logged as `cb shape:` lines (buffers entered
/// and left with their depth, top-level packets, runs gone past and the
/// stops of recording past them; at most 1,500 lines).
fn cb_shape_flip() -> u64 {
    static F: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("DS_CB_SHAPE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(u64::MAX))
}

static CB_SHAPE_LINES: AtomicU64 = AtomicU64::new(0);

const CB_FLIPS: u64 = 8;

/// Per kind (the graphics queue's command processor, the compute queues'):
/// [buffers, dwords, buffers with contents one of the last CB_FLIPS flips
/// ran, their dwords, those with the same registers at their start too,
/// their dwords, those at the same address as well, their dwords].
static CB_CENSUS: [[AtomicU64; 8]; 2] = [const { [const { AtomicU64::new(0) }; 8] }; 2];

thread_local! {
    /// This command processor's buffers by hash: the last flip each ran in.
    static CB_SEEN: std::cell::RefCell<HashMap<u64, u64>> = std::cell::RefCell::new(HashMap::new());
}

fn hash_words(h: &mut super::fx::FxHasher, w: &[u32]) {
    use std::hash::Hasher;
    let mut it = w.chunks_exact(2);
    for p in &mut it {
        h.write_u64(p[0] as u64 | (p[1] as u64) << 32);
    }
    for &x in it.remainder() {
        h.write_u32(x);
    }
}

/// The command buffers' census (`DS_CB_CENSUS=1`; "" otherwise).
pub fn cb_census_line() -> String {
    if !cb_census_on() {
        return String::new();
    }
    let flips = super::FRAMES.load(Ordering::Relaxed).saturating_sub(CP_CLASSES_FROM.load(Ordering::Relaxed)).max(1) as f64;
    let parts: Vec<String> = ["the graphics queue's", "the compute queues'"]
        .iter()
        .zip(CB_CENSUS.iter())
        .map(|(name, c)| {
            let v: Vec<u64> = c.iter().map(|x| x.load(Ordering::Relaxed)).collect();
            let pct = |a: u64, b: u64| 100.0 * a as f64 / b.max(1) as f64;
            format!(
                "{name} {:.1} buffers a flip ({:.0} dwords): with contents one its CP ran in the last {CB_FLIPS} flips {:.1}% ({:.1}% of the dwords), with its registers at their start too {:.1}% ({:.1}%), at the same address as well {:.1}% ({:.1}%)",
                v[0] as f64 / flips,
                v[1] as f64 / flips,
                pct(v[2], v[0]),
                pct(v[3], v[1]),
                pct(v[4], v[0]),
                pct(v[5], v[1]),
                pct(v[6], v[0]),
                pct(v[7], v[1])
            )
        })
        .collect();
    format!("    command buffers run (`DS_CB_CENSUS`): {}\n", parts.join("; "))
}

/// The packet classes per flip since they were cleared ("" when none).
pub fn classes_line() -> String {
    let flips = super::FRAMES.load(Ordering::Relaxed).saturating_sub(CP_CLASSES_FROM.load(Ordering::Relaxed)).max(1) as f64;
    let total: u64 = CP_CLASSES.iter().map(|c| c[0].load(Ordering::Relaxed)).sum();
    if total == 0 {
        return String::new();
    }
    let parts: Vec<String> = CP_CLASSES
        .iter()
        .zip(CP_CLASS_NAMES)
        .map(|(c, name)| {
            let (ns, n, w) = (c[0].load(Ordering::Relaxed), c[1].load(Ordering::Relaxed), c[2].load(Ordering::Relaxed));
            format!("{name} {:.2} ms ({:.0} packets, {:.1} us each; waits {:.2} ms)", ns as f64 / flips / 1e6, n as f64 / flips, ns as f64 / n.max(1) as f64 / 1e3, w as f64 / flips / 1e6)
        })
        .collect();
    let mut s = format!("    graphics command processor per flip by packet class (waits apart; {:.2} ms in all): {}\n", total as f64 / flips / 1e6, parts.join("; "));
    let why: Vec<String> = SERIAL_WHY.iter().zip(SERIAL_WHY_NAMES).map(|(c, name)| format!("{name} {:.1}", c.load(Ordering::Relaxed) as f64 / flips)).collect();
    s.push_str(&format!("    its serial commands per flip by why they were not in a parallel run: {}\n", why.join(", ")));
    let re: Vec<u64> = RUN_EPOCHS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    s.push_str(&format!(
        "    its serial runs planned: {:.1} a flip, {:.1} commands a flip run in them, {:.1}% of those at the epoch their run was planned in, {:.0} us after planning on average\n",
        re[0] as f64 / flips,
        re[1] as f64 / flips,
        100.0 * re[2] as f64 / re[1].max(1) as f64,
        re[3] as f64 / re[1].max(1) as f64 / 1e3
    ));
    let ph: Vec<u64> = PLAN_PHASES.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let us = |ns: u64, n: u64| ns as f64 / n.max(1) as f64 / 1e3;
    s.push_str(&format!(
        "    planning per flip: {:.1} runs left serial at {:.1} us each; {:.1} runs split at {:.1} us each (scan {:.1}, setup {:.1}, chunk start states {:.1} (clones {:.1}; {:.0} packets walked a run, {:.0} indirect draws among them taking {:.1} us; register files' high-water marks {}/{}/{} dwords), starting workers {:.1}: getting them and the unsubmitted writes {:.1}, submitting the batch before the run {:.1}, making the run {:.1}, waking them {:.1}, the rest {:.1})\n",
        ph[1] as f64 / flips,
        us(ph[0], ph[1]),
        ph[6] as f64 / flips,
        us(ph[2] + ph[3] + ph[4] + ph[5] + ph[7] + ph[8] + ph[9] + ph[10], ph[6]),
        us(ph[2], ph[6]),
        us(ph[3], ph[6]),
        us(ph[4], ph[6]),
        us(PLAN_CLONE_NS.load(Ordering::Relaxed), ph[6]),
        PLAN_WALK[0].load(Ordering::Relaxed) as f64 / ph[6].max(1) as f64,
        PLAN_WALK[1].load(Ordering::Relaxed) as f64 / ph[6].max(1) as f64,
        us(PLAN_WALK[2].load(Ordering::Relaxed), ph[6]),
        high(Space::Ctx, CTX_DWORDS),
        high(Space::Sh, SH_DWORDS),
        high(Space::Uc, UC_DWORDS),
        us(ph[5] + ph[7] + ph[8] + ph[9] + ph[10], ph[6]),
        us(ph[7], ph[6]),
        us(ph[8], ph[6]),
        us(ph[9], ph[6]),
        us(ph[10], ph[6]),
        us(ph[5], ph[6])
    ));
    let mw: Vec<u64> = PLAN_MAIN_WRITES.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    s.push_str(&format!(
        "    runs planned with the batch's writes unsubmitted: {:.1} per flip, {:.1} of them all covered by forwarded copies ({} written ranges, {} pieces not covered)\n",
        mw[0] as f64 / flips,
        mw[1] as f64 / flips,
        mw[2],
        mw[3]
    ));
    let mut ops: Vec<(usize, u64, u64, u64)> = ACB_OPS
        .iter()
        .enumerate()
        .map(|(k, c)| (k, c[0].load(Ordering::Relaxed), c[1].load(Ordering::Relaxed), c[2].load(Ordering::Relaxed)))
        .filter(|&(_, ns, _, w)| ns + w > 0)
        .collect();
    if !ops.is_empty() {
        let all: u64 = ops.iter().map(|o| o.1).sum();
        ops.sort_by_key(|o| std::cmp::Reverse(o.1));
        let parts: Vec<String> = ops
            .iter()
            .map(|&(k, ns, n, w)| format!("{} {:.2} ms ({:.0} packets, {:.1} us each; waits {:.2} ms)", op_name(k as u32), ns as f64 / flips / 1e6, n as f64 / flips, ns as f64 / n.max(1) as f64 / 1e3, w as f64 / flips / 1e6))
            .collect();
        s.push_str(&format!("    compute queue {:#x} per flip by packet (waits apart; {:.2} ms in all): {}\n", super::tune::cp_classes_acb(), all as f64 / flips / 1e6, parts.join("; ")));
        let why: Vec<String> = SERIAL_WHY_ACB.iter().zip(SERIAL_WHY_NAMES.iter().copied().chain(["in its own chunks of runs"])).map(|(c, name)| format!("{name} {:.1}", c.load(Ordering::Relaxed) as f64 / flips)).collect();
        s.push_str(&format!("    its commands per flip by why they were not in a parallel run: {}\n", why.join(", ")));
        let h: Vec<u64> = HS_CENSUS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        s.push_str(&format!("    its stretches through label writes, label waits and flushes (census): {:.1} a flip, {:.1} commands a flip in them, {:.1} of those in stretches long enough to split\n", h[0] as f64 / flips, h[1] as f64 / flips, h[2] as f64 / flips));
    }
    let mut ops: Vec<(usize, u64, u64, u64)> = STRETCH_OPS
        .iter()
        .enumerate()
        .map(|(k, c)| (k, c[0].load(Ordering::Relaxed), c[1].load(Ordering::Relaxed), c[2].load(Ordering::Relaxed)))
        .filter(|&(_, ns, _, w)| ns + w > 0)
        .collect();
    if !ops.is_empty() {
        let all: u64 = ops.iter().map(|o| o.1).sum();
        ops.sort_by_key(|o| std::cmp::Reverse(o.1));
        let parts: Vec<String> = ops
            .iter()
            .take(14)
            .map(|&(k, ns, n, w)| format!("{} {:.2} ms ({:.0} packets, {:.1} us each; waits {:.2} ms)", op_name(k as u32), ns as f64 / flips / 1e6, n as f64 / flips, ns as f64 / n.max(1) as f64 / 1e3, w as f64 / flips / 1e6))
            .collect();
        s.push_str(&format!("    the graphics command processor past label waits per flip by packet (waits apart; {:.2} ms in all): {}\n", all as f64 / flips / 1e6, parts.join("; ")));
    }
    for (g, gname) in IDRAW_GROUP_NAMES.iter().enumerate() {
        let id: Vec<String> = IDRAW_PARTS[6 * g..6 * g + 6]
            .iter()
            .zip(IDRAW_PART_NAMES)
            .map(|(c, name)| {
                let (n, ns) = (c[0].load(Ordering::Relaxed), c[1].load(Ordering::Relaxed));
                format!("{name} {:.0} a flip at {:.2} us ({:.2} ms)", n as f64 / flips, ns as f64 / n.max(1) as f64 / 1e3, ns as f64 / flips / 1e6)
            })
            .collect();
        s.push_str(&format!("    draws of {gname} by part: {}\n", id.join("; ")));
    }
    s
}

pub fn wait_stats() -> String {
    let mut s = epoch_wait_lines();
    s.push_str(&wait_stats_inner());
    s
}

/// Blocking label waits by waiter and writer, longest total first.
fn wait_stats_inner() -> String {
    let g = WAIT_STATS.lock();
    let Some(m) = g.as_ref() else { return String::new() };
    let mut v: Vec<(&(String, String), &(u64, u64))> = m.iter().collect();
    v.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
    let mut s = format!("    label waits (waiter <- last writer: count, total ms, mean us; {} sleeps on wakes, `label_wake`):\n", WAKE_SLEEPS.load(Ordering::Relaxed));
    for ((w, by), (n, ns)) in v.iter().take(24) {
        s.push_str(&format!("      {w} <- {by}: {n}, {} ms, {} us\n", ns / 1_000_000, ns / 1000 / (*n).max(1)));
    }
    s
}

/// Blocking label waits of 1 ms or more by (waiter, last writer, label):
/// [count, ns, ended in memory with no promise for the label, ended in
/// memory with a promise for it (of a value that did not satisfy the wait or
/// made after the wait ended), passed on a promise, latched]; the first 40
/// are logged in detail (`long_wait`).
static LONG_WAITS: parking_lot::Mutex<Option<HashMap<(String, String, u64), [u64; 7]>>> = parking_lot::Mutex::new(None);
static LONG_WAITS_LOGGED: AtomicU64 = AtomicU64::new(0);

/// A blocking wait on `a` that lasted `ns` and ended as `kind` (b'E': the
/// value in memory, b'P': a promise, b'L': latched).
#[allow(clippy::too_many_arguments)]
fn long_wait(waiter: &str, a: u64, wide: bool, func: u32, mask: u64, reference: u64, at: u64, t0: Instant, kind: u8) {
    let ns = t0.elapsed().as_nanos() as u64;
    if ns < 1_000_000 {
        return;
    }
    let (by, wv, wpk) = last_write(a).unwrap_or_else(|| ("cpu".into(), 0, 0));
    if waiter == "gpu-gfx" {
        super::hitch::note_since(super::hitch::Kind::CpWait, t0, || format!("label {a:#x} written by {by}"));
    }
    let p = PROMISES.lock().as_ref().and_then(|m| m.get(&a).copied());
    let slot = match (kind, p) {
        (b'P', _) => 4,
        (b'L', _) => 5,
        (b'K', _) => 6,
        (_, None) => 2,
        _ => 3,
    };
    {
        let mut g = LONG_WAITS.lock();
        let e = g.get_or_insert_with(HashMap::new).entry((waiter.to_string(), by.clone(), a)).or_default();
        e[0] += 1;
        e[1] += ns;
        e[slot] += 1;
    }
    // DS_TRACE_WAITS=<queue>: that queue's long waits (the first 200), with
    // the same detail, whenever they happen; `tune trace_waits <n>`: the
    // graphics CP's next n.
    static TRACE_Q: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    static TRACED_Q: AtomicU64 = AtomicU64::new(0);
    let traced = (TRACE_Q.get_or_init(|| std::env::var("DS_TRACE_WAITS").ok()).as_deref() == Some(waiter) && TRACED_Q.fetch_add(1, Ordering::Relaxed) < 200) || (waiter == "gpu-gfx" && super::tune::take_trace_waits());
    if traced || LONG_WAITS_LOGGED.fetch_add(1, Ordering::Relaxed) < 40 {
        let promise = match p {
            None => "none".to_string(),
            Some((seq, v, bytes, by_cpu, t, _)) => {
                let since = t.checked_duration_since(t0).map(|d| format!("{:.2} ms into the wait", d.as_secs_f64() * 1e3)).unwrap_or_else(|| format!("{:.2} ms before the wait", t0.duration_since(t).as_secs_f64() * 1e3));
                let vv = if wide { v } else { v & 0xFFFF_FFFF };
                format!("batch {seq} ({}; completed through {}), value {v:#x} ({bytes} bytes{}), made {since}, satisfies: {}", if by_cpu { "CPU after it" } else { "GPU in it" }, super::exec::completed_seq(), "", !(wide && bytes < 8) && compare(func, vv & mask, reference & mask))
            }
        };
        // (Read only under the readers lock and only if the pages are readable now: the title may have
        // unmapped the command buffer the packet address points into, `mem::GUEST_READERS`.)
        let (header, now) = {
            let _readers = crate::mem::GUEST_READERS.read_recursive();
            let header = if wpk != 0 && crate::mem::os_readable(wpk, 4) { unsafe { rd32(wpk) } } else { 0 };
            let len = if wide { 8 } else { 4 };
            let now = if crate::mem::os_readable(a, len) { Some(if wide { unsafe { rd64(a) } } else { (unsafe { rd32(a) }) as u64 }) } else { None };
            (header, now)
        };
        let now = now.map_or_else(|| "unmapped".to_string(), |v| format!("{v:#x}"));
        let op = if header >> 30 == 3 { format!("{:#04x}", (header >> 8) & 0xFF) } else { "?".into() };
        crate::info!(
            "gpu[{waiter}]: label wait {:.2} ms at {at:#x} on [{a:#x}] func {func} ref {reference:#x} mask {mask:#x} ended {} (value now {}); last write {wv:#x} by {by} (packet {wpk:#x}, opcode {op}); promise: {promise}; label history:{}",
            ns as f64 / 1e6,
            match kind {
                b'P' => "on a promise",
                b'L' => "latched",
                b'K' => "as its counter moved on past it",
                _ => "in memory",
            },
            now,
            label_history(a, 10)
        );
    }
}

/// Long label waits by waiter, writer and label (profile report).
pub fn long_waits_line() -> String {
    let g = LONG_WAITS.lock();
    let Some(m) = g.as_ref() else { return String::new() };
    let mut v: Vec<_> = m.iter().collect();
    v.sort_by_key(|(_, e)| std::cmp::Reverse(e[1]));
    let parts: Vec<String> = v
        .iter()
        .take(10)
        .map(|((w, by, a), e)| format!("{w} <- {by} [{a:#x}]: {} waits {:.1} ms (in memory without a promise {}, with one {}, on a promise {}, latched {}, its counter moved on {})", e[0], e[1] as f64 / 1e6, e[2], e[3], e[4], e[5], e[6]))
        .collect();
    format!("    label waits of 1 ms or more: {}\n", parts.join("; "))
}

/// The last CP write to the label-sized word at `addr` (wait traces).
pub fn last_write_info(addr: u64) -> Option<String> {
    last_write(addr).map(|(q, v, pk)| format!("{q} wrote {v:#x} (packet {pk:#x})"))
}

fn last_write(addr: u64) -> Option<(String, u64, u64)> {
    LAST_WRITE.lock().as_ref()?.get(&(addr & !7)).map(|(q, v, pk, _)| (q.clone(), *v, *pk))
}

/// `last_write` with the exact address written.
fn last_write_at(addr: u64) -> Option<(String, u64, u64, u64)> {
    LAST_WRITE.lock().as_ref()?.get(&(addr & !7)).cloned()
}

/// Whether a CP write to exactly `addr` recorded for the label (`LABEL_WRITES`)
/// had value `v` (the low half for 4-byte labels).
fn label_wrote(addr: u64, wide: bool, v: u64) -> bool {
    let g = LABEL_WRITES.lock();
    let Some(h) = g.as_ref().and_then(|m| m.get(&addr)) else { return false };
    h.iter().any(|&(_, w)| if wide { w == v } else { w as u32 == v as u32 })
}

/// What the queue thread is doing (diagnostics).
pub static STATE: parking_lot::Mutex<Vec<(String, String)>> = parking_lot::Mutex::new(Vec::new());

/// A command processor's state while it records past a run or a label
/// wait into held batches (`Cp::held`, `Cp::past_start`).
pub struct HeldCp {
    /// Why and where (packet address) it stopped.
    pub stop: Option<(&'static str, u64)>,
    /// Draws and dispatches recorded.
    pub commands: u64,
}

fn set_state(name: &str, s: String) {
    let mut g = STATE.lock();
    match g.iter_mut().find(|(n, _)| n == name) {
        Some(e) => e.1 = s,
        None => g.push((name.to_string(), s)),
    }
}

impl Cp {
    pub fn new(name: &str, compute: bool) -> Cp {
        Self::build(name, compute, false)
    }

    /// The scout's command processor (`gpu::scout`): a graphics planner that never executes a
    /// packet and makes no executor or workers.
    pub(super) fn new_scout() -> Cp {
        Self::build("gpu-scout", false, true)
    }

    fn build(name: &str, compute: bool, scout: bool) -> Cp {
        use super::native_pass;
        let prepared = native_pass::requested_at_boot();
        let packet_loops = if native_pass::spotcap::requested() {
            if prepared { PacketLoops::new::<CAPTURE_SPOT, true>() } else { PacketLoops::new::<CAPTURE_SPOT, false>() }
        } else {
            match (native_pass::direct::capture::requested_at_startup(), prepared) {
                (false, false) => PacketLoops::new::<CAPTURE_NONE, false>(),
                (true, false) => PacketLoops::new::<CAPTURE_A7, false>(),
                (false, true) => PacketLoops::new::<CAPTURE_NONE, true>(),
                (true, true) => PacketLoops::new::<CAPTURE_A7, true>(),
            }
        };
        Cp {
            name: name.to_string(),
            packet_loops,
            last_draw: std::borrow::Cow::Borrowed(""),
            args_checked: None,
            repeat_ok: false,
            ctx_dirty: true,
            ps_dirty: true,
            ps_epoch: 0,
            last_draw_progs: (0, 0, 0),
            same_run: 0,
            compute,
            regs: Regs::new(),
            index_base: 0,
            index_count: 0,
            num_instances: 1,
            draw_indirect_base: 0,
            dispatch_indirect_base: 0,
            native_span: Default::default(),
            whole: Default::default(),
            markers: Vec::new(),
            ctx_stack: Vec::new(),
            stack_run: false,
            cur_packet: 0,
            cur_opcode: 0,
            waiting_on: 0,
            wait_flag: None,
            unknown_seen: HashSet::new(),
            notes_seen: HashSet::new(),
            depth: 0,
            exec: None,
            exec_failed: false,
            fe2_view: (!scout && super::fe2::wanted() && super::fe2::views_on() && (compute || super::fe2::gfx_views())).then(|| super::fe2::view_cell(name)),
            fence_pending: false,
            fence_kind: 0,
            pred: None,
            submitted_at: None,
            sub_index: 0,
            cen_ser: (0, 0, 0),
            rewind_sub: None,
            more_follows: None,
            next_in_submission: false,
            ahead: std::collections::VecDeque::new(),
            cur_ahead: std::cell::RefCell::new([None, None]),
            scan_regs: std::cell::RefCell::new((Vec::new(), Vec::new())),
            handover_rewinds: Default::default(),
            compile_ctx: std::cell::Cell::new(None),
            wait_ctx: None,
            par: None,
            par_skip: (0, 0),
            par_skip_n: 0,
            par_skip_why: 0,
            pre_plan: None,
            gating: 0,
            pipe_next: None,
            settle_wait_ns: 0,
            run_watch: None,
            par_pool: super::par::Pool::new(),
            chunk_costs: None,
            chunk_split: None,
            chunk_slow: (0, 0, 0),
            chunk_cmds: 0,
            chunk_waits: std::sync::Arc::from(Vec::new()),
            x3_own: None,
            l3_label: 0,
            l3_labels: Vec::new(),
            self_lbl: None,
            hs_until: (0, 0),
            run_costs: HashMap::new(),
            run_costs_pruned: u64::MAX,
            last_wait_gpu: false,
            last_wait_kind: b'-',
            last_wait_func: 0,
            passed: HashMap::new(),
            last_wait_epoch: 0,
            held: None,
            main_gfx: name == "gpu-gfx" || scout,
            scout,
            core2: false,
            core2_ts_planned: false,
            core2_rec: false,
            rcs_cls: false,
            core2_seg: false,
            core2_slow: [0; 3],
            scout_ts: Vec::new(),
            scan_brk: 0,
            scout_trim: Vec::new(),
            ts_log: Vec::new(),
            last_label_end: None,
            scout_cur: None,
            scout_keep: None,
            scout_looked: (0, 0, 0),
            scout_look: None,
            scout_end_seen: None,
            past: None,
            past_wait: None,
            settling: false,
            rel_nth: None,
            held_run: false,
            stamp_timeline: Default::default(),
            stamp_run: None,
            held_polls: Vec::new(),
            cur_buf: 0,
            rewind: None,
            ov: None,
            ov_cen: None,
            ov_t: None,
        }
    }

    /// Where to run from next (buffer index and address) after a stretch
    /// recorded past a run was dropped (`past_settle`).
    pub fn take_rewind(&mut self) -> Option<(usize, u64)> {
        self.rewind.take()
    }

    /// Where to run from after a stretch past a label wait that began in an
    /// earlier submission was dropped: (submission, buffer, address).
    pub fn take_rewind_sub(&mut self) -> Option<(u64, usize, u64)> {
        self.rewind_sub.take()
    }

    /// Whether a rewind into an earlier submission is pending (the queue's
    /// worker stops running the current one).
    pub fn rewind_sub_pending(&self) -> bool {
        self.rewind_sub.is_some()
    }

    /// Whether recording past a run goes on at the end of the command buffer
    /// being run into the submission's next one instead of stopping there,
    /// and past a label wait also into the next title submission when one is
    /// queued. (Past a run into the next submission too, `tune past_subs`,
    /// lost 2.8% in the old front end, FINDINGS.md 2026-10-23: longer
    /// stretches held work back from the GPU; removed on 2026-11-01.)
    fn past_goes_on(&self) -> bool {
        let more = || self.more_follows.as_ref().is_some_and(|f| f());
        self.depth == 1 && (self.past.as_ref().is_some_and(|p| p.across && (self.next_in_submission || (super::tune::past_subs() && more()))) || (self.past_wait.is_some() && (self.next_in_submission || more())))
    }

    /// The last batch the main executor queued (0: no executor yet), for the
    /// starve classifier (`jobidle`).
    pub fn last_batch_seq(&self) -> u64 {
        self.exec.as_ref().map_or(0, |e| e.last_pushed_seq())
    }

    pub(in crate::gpu) fn exec_quiet(&self) -> bool {
        self.exec.as_deref().is_none_or(super::exec::Exec::quiet)
    }

    /// Whether what this command processor records now may be recorded
    /// again from an earlier title submission (a stretch past a label
    /// wait, or past a run with `tune past_subs`): the queue's worker keeps
    /// the submissions it runs through meanwhile (`take_rewind_sub`).
    pub fn holds_across(&self) -> bool {
        self.past_wait.is_some() || (super::tune::past_subs() && self.past.is_some())
    }

    /// The whole pass's loop-top check at `cur` (root buffer ends at `end`).
    fn whole_step(&mut self, cur: u64, end: u64) -> super::native_pass::packet::whole::Step {
        let mut whole = std::mem::take(&mut self.whole);
        let read = |a: u64| valid(a, 4).then(|| unsafe { rd32(a) });
        let step = whole.step(self, &super::native_pass::packet::whole::LiveSource, cur, end, &read);
        self.whole = whole;
        step
    }

    /// A packet while a whole pass is open: a draw or dispatch is suppressed (true), anything else runs as usual.
    fn whole_suppress(&mut self, opcode: u32, at: u64) -> bool {
        match opcode {
            op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT => self.whole.suppress_dispatch(),
            op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT
            | op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDEX_MULTI_AUTO => {
                let mut whole = std::mem::take(&mut self.whole);
                let suppressed = whole.suppress_draw(self, at);
                self.whole = whole;
                suppressed
            }
            _ => false,
        }
    }

    /// The CP leaves its root buffer with a whole pass open: dropped, nothing replays.
    fn whole_abandon(&mut self) {
        let mut whole = std::mem::take(&mut self.whole);
        whole.abandon(self);
        self.whole = whole;
    }

    pub fn chunk_state(&self) -> ChunkState {
        let (c, s, u) = if super::tune::lean_regs() { (high(Space::Ctx, CTX_DWORDS), high(Space::Sh, SH_DWORDS), high(Space::Uc, UC_DWORDS)) } else { (CTX_DWORDS, SH_DWORDS, UC_DWORDS) };
        ChunkState {
            regs: self.regs.snapshot(c, s, u),
            index_base: self.index_base,
            index_count: self.index_count,
            num_instances: self.num_instances,
            draw_indirect_base: self.draw_indirect_base,
            dispatch_indirect_base: self.dispatch_indirect_base,
            stack: self.stack_run.then(|| self.ctx_stack.clone()),
        }
    }

    /// The whole register state for a saved frame (`gpu::replay`'s `Ctl::Seed`): the full arrays (not
    /// `chunk_state`'s high-water trim, which also drops the context stack unless `stack_run` is set), the
    /// fields earlier frames leave for later packets, the context stack and the predicate.
    pub(crate) fn reg_seed(&self) -> super::native_frame::savefmt::RegSeed {
        use super::native_frame::savefmt::{PredSeed, RegSeed};
        RegSeed {
            ctx: self.regs.ctx.clone(),
            sh: self.regs.sh.clone(),
            uc: self.regs.uc.clone(),
            // (A pushed file may be kept shorter than the register file: the words above are zero.)
            stack: self
                .ctx_stack
                .iter()
                .map(|c| {
                    let mut w = c.words.clone();
                    w.resize(CTX_DWORDS, 0);
                    w
                })
                .collect(),
            index_base: self.index_base,
            index_count: self.index_count,
            num_instances: self.num_instances,
            draw_indirect_base: self.draw_indirect_base,
            dispatch_indirect_base: self.dispatch_indirect_base,
            pred: self.pred.map(|p| PredSeed { op: p.op, cond: p.cond, hint: p.hint, cont: p.cont, addr: p.addr, count: p.count, has_count: p.has_count }),
            // (This command processor keeps no SET_BASE base_index 5 base and no undecoded-SET_BASE mark: the seed says so by recording none.)
            indirect: None,
        }
    }

    pub fn set_chunk_state(&mut self, s: &ChunkState) {
        if self.native_span.hi != 0 { let back = C3Port::hand_back(self, true); super::native_pass::direct::span::note_dropped(back); }
        self.repeat_ok = false;
        self.ctx_dirty = true;
        self.ps_dirty = true;
        copy_prefix(&mut self.regs.ctx, &s.regs.ctx, high(Space::Ctx, CTX_DWORDS));
        copy_prefix(&mut self.regs.sh, &s.regs.sh, high(Space::Sh, SH_DWORDS));
        copy_prefix(&mut self.regs.uc, &s.regs.uc, high(Space::Uc, UC_DWORDS));
        // Regs::new fixes this guard from the native-hook startup request.
        if self.regs.track_validity {
            super::native_pass::setters::streamout_gap();
            self.regs.valid.clone_from(&s.regs.valid);
        }
        self.index_base = s.index_base;
        self.index_count = s.index_count;
        self.num_instances = s.num_instances;
        self.draw_indirect_base = s.draw_indirect_base;
        self.dispatch_indirect_base = s.dispatch_indirect_base;
        // (`tune run_cross` 2: a worker's chunk of a run that crosses context pushes and pops
        // begins with the stack the walk of the run made; entries full length, as pushed here.)
        match &s.stack {
            Some(st) => {
                self.ctx_stack = st
                    .iter()
                    .map(|v| {
                        let mut v = v.clone();
                        if v.words.len() < CTX_DWORDS {
                            v.words.resize(CTX_DWORDS, 0);
                        }
                        v
                    })
                    .collect();
                self.stack_run = !self.main_gfx;
            }
            None => self.stack_run = false,
        }
    }

    /// Gives this (worker) command processor a deferred executor.
    pub fn make_worker_exec(&mut self) -> Result<(), String> {
        let mut e = super::exec::Exec::new(&self.name)?;
        e.set_deferred();
        e.set_par_worker();
        self.exec = Some(Box::new(e));
        Ok(())
    }

    /// Whether the shape trace logs now (`DS_CB_SHAPE`).
    fn shape(&self) -> bool {
        self.main_gfx && super::FRAMES.load(Ordering::Relaxed) == cb_shape_flip() && CB_SHAPE_LINES.fetch_add(1, Ordering::Relaxed) < 1500
    }

    fn held_tag(&self) -> &'static str {
        if self.past.is_some() {
            " (past a run)"
        } else if self.past_wait.is_some() {
            " (past a label wait)"
        } else {
            ""
        }
    }

    /// Stops recording ahead at the packet at `at` (it and what follows are
    /// left to the main command processor).
    fn held_stop(&mut self, why: &'static str, at: u64) {
        if self.shape() {
            crate::info!("cb shape: stop {why} at {at:#x}, depth {}{}", self.depth, self.held_tag());
        }
        if let Some(e) = self.exec.as_mut() {
            e.stop_held(why);
        }
        if let Some(h) = self.held.as_mut() {
            if h.stop.is_none() {
                h.stop = Some((why, at));
            }
        }
    }

    /// Whether recording into held batches stops after the packet at `cur`:
    /// it stopped in it (at `cur`).
    fn held_halted(&mut self, cur: u64) -> bool {
        let stopped = self.exec.as_ref().filter(|e| e.stopped).map(|e| e.stop_why);
        let Some(h) = self.held.as_mut() else { return false };
        if h.stop.is_some() {
            return true;
        }
        if let Some(why) = stopped {
            h.stop = Some((if why.is_empty() { "stopped" } else { why }, cur));
            return true;
        }
        false
    }

    /// Packets recording into held batches does not execute: what it cannot
    /// do before the work it comes after is done (a flip, a display buffer
    /// still shown, CP effects other than label writes, branches on memory).
    fn held_refuses(&self, opcode: u32, n: u64, p: &dyn Fn(u64) -> u32) -> Option<&'static str> {
        match opcode {
            op::NOP if n >= 2 && p(0) == DS_MAGIC => match p(1) {
                pop::FLIP => Some("next flip"),
                pop::WAIT_SAFE_FOR_RENDERING if n >= 4 => crate::hle::libs::videoout::buffer_busy(p(2) as i32, p(3) as i32).then_some("display buffer wait"),
                pop::LOD_STATS => Some("LOD statistics"),
                pop::BRANCH => Some("branch"),
                _ => None,
            },
            op::DMA_DATA => Some("DMA_DATA"),
            op::COPY_DATA => Some("COPY_DATA"),
            op::REWIND => Some("REWIND"),
            op::COND_EXEC => Some("COND_EXEC"),
            op::INDIRECT_BUFFER if self.past.is_some() || self.past_wait.is_some() || self.ov.is_some() => Some("indirect buffer"),
            // (P3: a stretch past a foreign wait ends at a label wait, `Cp::ov_settle`.)
            op::WAIT_REG_MEM | op::WAIT_REG_MEM64 if self.ov.is_some() => Some("label wait"),
            _ => None,
        }
    }

    /// WAIT_REG_MEM recorded into held batches (`Cp::past_start`): a wait
    /// passes on its own label writes, else on memory or another queue's
    /// promise; otherwise the stretch stops there.
    fn held_wait(&mut self, control: u32, a: u64, wide: bool, reference: u64, mask: u64) -> Flow {
        let func = control & 7;
        if (control >> 4) & 3 != 1 || !valid(a, 8) {
            return Flow::Next;
        }
        // Past a label wait, a wait for the same value passes when that one
        // does (the stretch settles on it).
        if self.past_wait.as_deref().is_some_and(|w| w.a == a && w.wide == wide && w.control & 7 == func && w.reference == reference && w.mask == mask) {
            return Flow::Next;
        }
        let pass = |v: u64| compare(func, v & mask, reference & mask);
        let read = move || if wide { unsafe { rd64(a) } } else { (unsafe { rd32(a) }) as u64 };
        let at = self.cur_packet;
        // Its own write comes last.
        if let Some((v, bytes)) = self.exec.as_ref().and_then(|e| e.open_promise(a)) {
            let v = if wide { v } else { v & 0xFFFF_FFFF };
            if !(wide && bytes < 8) && pass(v) {
                if let Some(e) = self.exec.as_mut() {
                    e.order_after_open_writes();
                }
                label_event(&self.name, b'o', a, v, reference, at);
                return Flow::Next;
            }
            label_event(&self.name, b'x', a, v, reference, at);
            self.held_stop("label wait (its own value)", at);
            return Flow::Next;
        }
        if pass(read()) {
            if let Some(e) = self.exec.as_mut() {
                e.note_held_reads(&[(a, if wide { 8 } else { 4 })], 3);
            }
            if self.past_wait.is_some() {
                self.held_polls.push((a, wide, func, mask, reference));
            }
            label_event(&self.name, b'i', a, read(), reference, at);
            return Flow::Next;
        }
        if let Some((seq, by_cpu, _)) = promised(a, wide, func, mask, reference) {
            if let Some(e) = self.exec.as_mut() {
                e.depend_on(seq, by_cpu);
            }
            label_event(&self.name, b'p', a, read(), reference, at);
            return Flow::Next;
        }
        if self.submitted_at.is_some_and(|since| missed_write(a, wide, func, mask, reference, since)) || counter_passed(a, wide, func, mask, reference, false) {
            label_event(&self.name, b'm', a, read(), reference, at);
            return Flow::Next;
        }
        label_event(&self.name, b'x', a, read(), reference, at);
        self.held_stop("label wait", at);
        Flow::Next
    }

    /// What the clip stamp is told about this command processor when it looks a draw up.
    #[cfg(test)]
    fn stamp_past(&self) -> super::native_pass::clip::stamp::Past {
        self.stamp_past_at(self.cur_packet)
    }

    fn stamp_past_at(&self, at: u64) -> super::native_pass::clip::stamp::Past {
        use super::native_pass::clip::stamp::Past;
        use super::native_pass::clip::stamp::pw;
        if self.held_run { return Past::HeldRun; }
        if self.past_wait.is_some() || self.held.is_some() || self.past.is_some() || self.settling {
            return Past::Wait;
        }
        let epoch = pw::active_epoch();
        if epoch == 0 { return Past::No; }
        if let Some(prefix) = &self.stamp_run {
            return prefix.as_ref().map_or_else(|| pw::unknown(epoch), |prefix| prefix.past(epoch, at));
        }
        let prefix = self.par.as_ref().map(|run| pw::run_prefix(epoch, run.run.id));
        if let Some(prefix) = prefix {
            return prefix.map_or_else(|| pw::unknown(epoch), |prefix| prefix.past(epoch, at));
        }
        self.stamp_timeline.dependency(epoch).past(epoch)
    }

    pub fn chunk_start(&mut self) {
        self.held_run = false;
        if super::native_pass::clip::stamp::pw::active_epoch() != 0 { self.stamp_run = None; }
        if let Some(e) = self.exec.as_mut() {
            // (`tune turn_commit`: what the pushes of its parked batches left; at once when none.)
            e.apply_parked();
            e.rdw_start();
            e.stopped = false;
            e.stop_why = "";
        }
    }

    /// Closes the batch a chunk recorded into.
    pub fn chunk_finish(&mut self) {
        if let Some(e) = self.exec.as_mut() {
            if super::tune::cold_chunk() != 0 {
                let t = std::time::Instant::now();
                e.close();
                super::exec::cold_note_close(e.cold_kind(), t.elapsed().as_nanos() as u64);
            } else {
                e.close();
            }
        }
    }

    /// Executes the packets in [from, to) of a run (a parallel worker):
    /// returns the address of the packet where the executor stopped (it
    /// and the rest are left to the main command processor), or None.
    pub fn run_chunk(&mut self, from: u64, to: u64) -> Option<u64> {
        self.run_chunk_bounded::<false>(from, to)
    }

    fn run_chunk_bounded<const BOUNDED: bool>(&mut self, from: u64, to: u64) -> Option<u64> {
        // (`tune chunk_steal`: the chunk's split, out of `self` while it records.)
        let mut split = self.chunk_split.take();
        self.chunk_slow = (0, 0, 0);
        self.chunk_cmds = 0;
        // (Lane RCS2, `tune core2_rcs` 2: the chunk's packets close record classes. Counting only. The span
        // ends, also on a panic, when `g` drops.)
        let r = match super::core2::rcsc::want(self.core2_rec, self.compute) {
            None => {
                if self.rcs_cls && !super::core2::rcsc::in_span() {
                    self.rcs_cls = false;
                }
                (if BOUNDED { self.packet_loops.chunk_bounded } else { self.packet_loops.chunk })(self, from, to, &mut split)
            }
            Some(b) => {
                let prev = self.rcs_cls;
                self.rcs_cls = true;
                let g = super::core2::rcsc::chunk_begin(b);
                let price = if b == super::core2::rcsc::B_OLD_WK {
                    super::native_pass::price::Span::begin(super::native_pass::price::WORKER)
                } else { None };
                let r = (if BOUNDED { self.packet_loops.chunk_bounded } else { self.packet_loops.chunk })(self, from, to, &mut split);
                drop(price);
                drop(g);
                self.rcs_cls = prev;
                r
            }
        };
        self.chunk_split = split;
        self.span_chunk_end();
        r
    }

    pub(super) fn run_observed_share(&mut self, from: u64, to: u64, run: &super::par::Run, chunk: usize, share: usize) -> Option<u64> {
        use super::native_pass::clip::stamp::pw;
        let stamp_epoch = pw::active_epoch();
        if stamp_epoch != 0 {
            self.stamp_run = Some(pw::run_prefix(stamp_epoch, run.id));
        }
        let _native = run.native_origin.as_ref().map(super::native_pass::span::OriginGuard::worker);
        let packet = super::native_pass::packet::enter_worker_chunk(
            run.packet_origin.as_ref(), from, to, || run.chunk_commands(chunk, share),
        );
        let _origin = if obs::enabled(obs::group::LOWER) {
            run.observe_origin.map(|origin| origin.share(from, to, run.id, super::par::part_of(run, chunk, share)))
        } else {
            None
        };
        let stopped = if run.handover_bounds {
            self.run_chunk_bounded::<true>(from, to)
        } else {
            self.run_chunk(from, to)
        };
        if stamp_epoch != 0 { self.stamp_run = None; }
        if packet.is_some() && let Some(at) = stopped
            && self.exec.as_ref().is_some_and(|exec| exec.stopped)
        {
            super::native_pass::packet::note_worker_stop(at);
        }
        stopped
    }

    fn run_chunk_in_with_streamout<const BOUNDED: bool, const CAPTURE: u8>(&mut self, from: u64, to: u64, split: &mut Option<Box<super::par::Splitter>>) -> Option<u64> {
        let _streamout = super::native_pass::setters::streamout_scope();
        self.run_chunk_in::<BOUNDED, CAPTURE, true>(from, to, split)
    }

    fn run_chunk_in<const BOUNDED: bool, const CAPTURE: u8, const STREAMOUT: bool>(&mut self, from: u64, to: u64, split: &mut Option<Box<super::par::Splitter>>) -> Option<u64> {
        use super::native_pass::{packet, rres_w};
        let w_chunk = rres_w::chunk(packet::w_epoch(), to);
        let mut f = Fetched::new(from, 0);
        f.checked = BOUNDED;
        let mut to = to;
        let mut cur = from;
        let mut commands = 0u64;
        let mut last = unsafe { core::arch::x86_64::_rdtsc() };
        // (`tune run_cross` 3: a run holding CP writes, release labels and own label waits.)
        let x3 = self.x3_own.is_some() && !self.compute;
        let mut extended = None;
        loop {
            if cur >= to {
                // (`tune chunk_steal`: the next share of its split when no idle recorder took it.)
                match split.as_mut().and_then(|s| s.extend(commands as usize)) {
                    Some(t) if t > cur => {
                        if obs::history(obs::group::LOWER) {
                            drop(extended.take());
                            extended = split.as_ref().and_then(|s| s.observe_share(cur, t));
                        }
                        to = t;
                        if let Some(chunk) = &w_chunk { chunk.bound(to); }
                    }
                    _ => break,
                }
            }
            if super::shutting_down() || !valid(cur, 4) {
                if obs::history(obs::group::LOWER) {
                    Self::observe_packet_disposition(cur, obs::U, obs::U, obs::U, obs::code::disposition::SKIPPED);
                }
                return Some(cur);
            }
            let h = f.rd(cur);
            if BOUNDED && !planner_packet_fits(cur, to, h) {
                self.native_span_unchecked(cur);
                return Some(cur);
            }
            match h >> 30 {
                3 => {}
                2 => {
                    self.native_span_unchecked(cur);
                    if obs::history(obs::group::LOWER) {
                        Self::observe_packet_disposition(cur, 1, h.into(), obs::U, obs::code::disposition::SKIPPED);
                    }
                    cur += 4;
                    continue;
                }
                _ => {
                    self.native_span_unchecked(cur);
                    if obs::history(obs::group::LOWER) {
                        Self::observe_packet_disposition(cur, 1, h.into(), obs::U, obs::code::disposition::INVALID);
                    }
                    return Some(cur);
                }
            }
            let count = (h >> 16) & 0x3FFF;
            let opcode = (h >> 8) & 0xFF;
            if count == 0x3FFF {
                self.native_span_unchecked(cur);
                if obs::history(obs::group::LOWER) {
                    Self::observe_packet_disposition(cur, 1, h.into(), obs::U, obs::code::disposition::SKIPPED);
                }
                cur += 4;
                continue;
            }
            let n = count as u64 + 1;
            let next = cur + 4 * (n + 1);
            let kept = if self.compute { matches!(opcode, op::WRITE_DATA | op::WAIT_REG_MEM | op::WAIT_REG_MEM64) } else { matches!(opcode, op::RELEASE_MEM | op::WAIT_REG_MEM | op::WAIT_REG_MEM64) || (x3 && opcode == op::WRITE_DATA) };
            // (Multi-draws: in a run only where it holds them, `run_multi`.)
            let multi = matches!(opcode, op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI) && !self.compute;
            // (A graphics run's events it goes across, `tune run_events`: `packet` asks for
            // their barrier, `Exec::note_sync_seam`.)
            let crossed = !self.compute
                && ((opcode == op::EVENT_WRITE && n == 1 && next <= to && valid(cur, 8) && run_event_kind(n, f.rd(cur + 4)).is_some())
                    || (opcode == op::ACQUIRE_MEM && super::tune::run_cross() != 0 && super::fe2::on()));
            // (Lane PASS, a recorder of a mixed piece: the packets its segments go through that this loop does not
            // take otherwise: events, acquires, and WRITE_DATA to registers.)
            let through = self.core2_seg && !self.compute && next <= to && valid(cur, 4 * (n + 1)) && (matches!(opcode, op::EVENT_WRITE | op::ACQUIRE_MEM) || (opcode == op::WRITE_DATA && (f.rd(cur + 4) >> 8) & 0xF == 0));
            if next > to || !valid(cur, 4 * (n + 1)) || !(is_command(opcode) || is_state(opcode) || opcode == op::NOP || par_event(opcode, self.compute) || kept || multi || crossed || through) {
                self.native_span_unchecked(cur);
                if obs::history(obs::group::LOWER) {
                    let reason = if next > to || !valid(cur, 4 * (n + 1)) { obs::code::disposition::TRUNCATED } else { obs::code::disposition::SKIPPED };
                    Self::observe_packet_disposition(cur, n + 1, h.into(), Self::observe_kind(opcode), reason);
                }
                return Some(cur);
            }
            PACKETS.fetch_add(1, Ordering::Relaxed);
            self.cur_packet = cur;
            if super::exec::replay_census_on() || super::reuse::on() {
                super::exec::CUR_PACKET.with(|c| c.set(cur));
            }
            self.cur_opcode = opcode;
            if self.rcs_cls {
                super::core2::rcsc::lap(super::core2::rcsc::C_LOOP);
                super::native_pass::price::packet_begin(cur, n + 1, opcode, h);
            }
            let p = |i: u64| planner_word::<BOUNDED>(&f, cur, n, i);
            // (Lane PASS: a title timestamp the planner wrote in stream order, data_sel 3 or 4 without an
            // interrupt: nothing to record; the packet only orders, as `chunk_pass` does it.)
            if self.core2_seg && opcode == op::RELEASE_MEM && !self.compute {
                let c = p(1);
                if matches!((c >> 29) & 7, 3 | 4) && matches!((c >> 24) & 7, 0 | 3) {
                    self.native_span_unchecked(cur);
                    if let Some(e) = self.exec.as_mut() {
                        e.note_sync();
                    }
                    self.fence_pending = false;
                    RUN_PASSED[2].fetch_add(1, Ordering::Relaxed);
                    if self.rcs_cls {
                        super::native_pass::price::packet_end(opcode, false);
                        super::core2::rcsc::pkt_post(opcode, false, false);
                    }
                    cur = next;
                    continue;
                }
            }
            // A timestamp or label wait the run holds (`run_pass`); else it
            // and the rest go to the main command processor.
            if kept {
                self.native_span_unchecked(cur);
                let ok = if obs::history(obs::group::LOWER) {
                    let kind = Self::observe_kind(opcode);
                    let packet = obs::lower::packet(cur, n + 1, h.into(), kind);
                    let _scope = (packet != 0).then(|| obs::scope(packet));
                    let operands = obs::lower::Operands::new(packet);
                    let get = |i| operands.read(i, p(i));
                    let ok = if opcode == op::WRITE_DATA { self.chunk_write_data(n, &get) } else { self.chunk_pass(opcode, cur, &get) };
                    let reason = if ok { obs::code::disposition::OBSERVED } else { obs::code::disposition::SKIPPED };
                    obs::lower::packet_disposition(packet, kind, reason);
                    ok
                } else if opcode == op::WRITE_DATA {
                    self.chunk_write_data(n, &p)
                } else {
                    self.chunk_pass(opcode, cur, &p)
                };
                if !ok {
                    if self.rcs_cls {
                        super::native_pass::price::packet_end(opcode, false);
                    }
                    super::par::COMMANDS.fetch_add(commands, Ordering::Relaxed);
                    self.drop_ahead();
                    return Some(cur);
                }
                // (Its CPU reads from here on are checked against the run's earlier parts' writes.)
                if x3 {
                    if let Some(e) = self.exec.as_mut() {
                        e.ev_crossed();
                    }
                }
                if self.rcs_cls {
                    super::native_pass::price::packet_end(opcode, false);
                    super::core2::rcsc::pkt_post(opcode, false, false);
                }
                cur = next;
                continue;
            }
            // Stages prepared ahead within the chunk, as in `run`.
            let command = is_command(opcode) || multi;
            // (`tune chunk_steal`: past its budget with a recorder of the run idle, what is left
            // is split; this worker records on to the end of its own share.)
            if command && commands >= 2 {
                if let Some(s) = split.as_mut() {
                    if s.want(commands) {
                        let _ = C3Port::hand_back(self, false);
                        if let Some(mid) = s.split(self.chunk_state(), cur, to, commands, self.compute) {
                            to = mid;
                            self.native_span.note_split(mid);
                            if let Some(chunk) = &w_chunk { chunk.bound(to); }
                        }
                    }
                }
            }
            if is_command(opcode) && !self.ahead.is_empty() {
                if self.ahead.front().is_some_and(|c| c.at == cur) {
                    let c = self.ahead.pop_front().unwrap();
                    *self.cur_ahead.borrow_mut() = c.stages;
                } else {
                    self.drop_ahead();
                }
            }
            // A dispatch whose pipeline turns out missing scans the chunk's
            // commands after it for more first uses, as `run` does: without
            // it a chunk compiled its new programs one after another (a 5-3
            // first visit froze 11.1 s, ~15 particle programs of ~0.7 s on
            // one of queue 0x50's workers, 2026-11-01 night).
            if command && ((matches!(opcode, op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT) && super::compile::at_first_uses()) || (matches!(opcode, op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI) && super::compile::gfx_ahead())) {
                self.compile_ctx.set(Some((f.base, next, to, f.checked, None)));
            }
            let flow = if STREAMOUT {
                self.packet_with_streamout::<CAPTURE>(opcode, h, cur, n, &p, to)
            } else {
                self.packet::<CAPTURE, false>(opcode, h, cur, n, &p, to)
            };
            if self.rcs_cls {
                super::native_pass::price::packet_end(opcode, command);
                super::core2::rcsc::pkt_post(opcode, command, super::core2::rcsc::is_draw(opcode));
            }
            self.compile_ctx.set(None);
            if command {
                for s in self.take_ahead().iter().flatten() {
                    s.cancel();
                }
            }
            // (Its CPU reads from here on are checked against the run's earlier parts' writes.)
            if crossed {
                if let Some(e) = self.exec.as_mut() {
                    e.ev_crossed();
                }
            }
            if self.exec.as_ref().is_some_and(|e| e.stopped) {
                super::par::COMMANDS.fetch_add(commands, Ordering::Relaxed);
                self.drop_ahead();
                return Some(cur);
            }
            if !matches!(flow, Flow::Next) {
                self.drop_ahead();
                return Some(next);
            }
            commands += command as u64;
            self.chunk_cmds += command as u64;
            if command {
                if let Some(v) = self.chunk_costs.as_mut() {
                    let now = unsafe { core::arch::x86_64::_rdtsc() };
                    let d = now.wrapping_sub(last);
                    v.push(d.min(u32::MAX as u64) as u32);
                    if d > self.chunk_slow.0 {
                        self.chunk_slow = (d, opcode, cur);
                    }
                    last = now;
                }
            }
            cur = next;
        }
        super::par::COMMANDS.fetch_add(commands, Ordering::Relaxed);
        self.drop_ahead();
        None
    }

    /// A packet the graphics queue's runs hold although it is neither state
    /// nor a command (this queue's main command processor, planning; since
    /// 2026-11-07 evening: the vista +3.7%): `RUN_PASS_TS` the title's GPU
    /// timestamp (RELEASE_MEM of the GPU clock without an interrupt: written
    /// by the planner, `cpu_timestamp`), `RUN_PASS_WAIT` a
    /// label wait that holds in guest memory now (the work that wrote the
    /// label is done; the planner gives the run the view the wait would, a
    /// worker orders its batch after the label's writer, `Exec::xq_label`).
    /// Neither orders the run's later commands after its earlier ones on the
    /// hardware, so no dependency inside the run comes with them. A census of
    /// a vista frame: these ended a third of its serial runs.
    fn run_pass(&mut self, opc: u32, p: &dyn Fn(u64) -> u32) -> Option<u8> {
        // (A run's timestamp is written now, by its planner, in stream
        // order: its values stay monotonic; its chunk passes it.)
        if opc == op::RELEASE_MEM && !self.compute && self.main_gfx {
            let c = p(1);
            if (c >> 29) & 7 == 3 && matches!((c >> 24) & 7, 0 | 3) {
                if super::tune::ingest_scout() == 3 {
                    self.ts_log.push(addr64(p(2) & !3, p(3)));
                }
                cpu_timestamp(addr64(p(2) & !3, p(3)));
            }
        }
        if matches!(opc, op::WAIT_REG_MEM | op::WAIT_REG_MEM64) && !self.compute && self.main_gfx {
            // (Read as `wait` reads it.)
            let a = addr64(p(1), p(2));
            if valid(a, 8) {
                self.before_fetch(a, 8);
            }
        }
        self.run_pass_here(opc, p)
    }

    /// Whether a graphics run holds a multi-draw packet (since 2026-11-07
    /// evening: the vista +6.4%, Doran +0.6%): a chunk's worker reads its
    /// count and records as the main command processor would; the planner
    /// waits for GPU work still writing them first, as for indirect draws'
    /// arguments. Inside a synchronization-free run no earlier command can
    /// have written them (the hardware's fetch needs a sync packet after
    /// such writes).
    fn run_multi(&self, opc: u32) -> bool {
        !self.compute && self.main_gfx && matches!(opc, op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI)
    }

    /// The scan's pass of a packet its run holds: `run_pass`, the scout's without its effects.
    #[inline(always)]
    fn scan_pass(&mut self, opc: u32, p: &dyn Fn(u64) -> u32) -> Option<u8> {
        if self.scout { self.scout_pass(opc, p) } else { self.run_pass(opc, p) }
    }

    /// `run_pass` for the scout's scan: the same answer without the planner's effects (no timestamp
    /// written, no label read prepared); a timestamp's address is kept for the command processor
    /// to write when it uses the plan.
    fn scout_pass(&mut self, opc: u32, p: &dyn Fn(u64) -> u32) -> Option<u8> {
        let k = self.run_pass_here(opc, p);
        if k == Some(RUN_PASS_TS) {
            self.scout_ts.push(addr64(p(2) & !3, p(3)));
        }
        k
    }

    /// `run_pass` without preparing the label's read (the scan ahead).
    fn run_pass_here(&self, opc: u32, p: &dyn Fn(u64) -> u32) -> Option<u8> {
        if self.compute || !self.main_gfx {
            return None;
        }
        match opc {
            op::RELEASE_MEM => {
                let c = p(1);
                ((c >> 29) & 7 == 3 && matches!((c >> 24) & 7, 0 | 3)).then_some(RUN_PASS_TS)
            }
            op::WAIT_REG_MEM | op::WAIT_REG_MEM64 => {
                let (c, a, wide) = (p(0), addr64(p(1), p(2)), opc == op::WAIT_REG_MEM64);
                if (c >> 4) & 3 != 1 || !valid(a, 8) {
                    return None;
                }
                // (The scout reads mapped memory only.)
                if self.scout && !guest_readable(a, 8) {
                    return None;
                }
                let (reference, mask) = if wide { (addr64(p(3), p(4)), addr64(p(5), p(6))) } else { (p(3) as u64, p(4) as u64) };
                let v = if wide { unsafe { rd64(a) } } else { (unsafe { rd32(a) }) as u64 };
                compare(c & 7, v & mask, reference & mask).then_some(RUN_PASS_WAIT)
            }
            _ => None,
        }
    }

    /// A parallel worker meets a packet `run_pass` let into its run: records
    /// a timestamp in its batch, or orders its batch after a passed label's
    /// writer. False: the chunk stops there (the main command processor goes
    /// on from it).
    fn chunk_pass(&mut self, opcode: u32, at: u64, p: &dyn Fn(u64) -> u32) -> bool {
        if opcode == op::RELEASE_MEM {
            Self::stamp_writer(at, opcode);
            let c = p(1);
            if self.x3_own.is_some() {
                if let Some(ok) = self.chunk_release(c, p) {
                    return ok;
                }
            }
            if (c >> 29) & 7 != 3 || !matches!((c >> 24) & 7, 0 | 3) {
                return false;
            }
            // (Its planner wrote it: `run_pass`.)
            let Some(e) = self.exec.as_mut() else { return false };
            e.note_sync();
            self.fence_pending = false;
            RUN_PASSED[2].fetch_add(1, Ordering::Relaxed);
            return true;
        }
        if self.chunk_waits.binary_search(&at).is_err() {
            return false;
        }
        use super::native_pass::clip::stamp::pw::{self, Cause};
        let epoch = pw::active_epoch();
        if epoch != 0 && self.stamp_run.is_none() && self.par.is_none() {
            pw::record_wait(&mut self.stamp_timeline, at, false);
        }
        pw::record_cause(epoch, || Cause::Unknown);
        let (a, wide) = (addr64(p(1), p(2)), opcode == op::WAIT_REG_MEM64);
        // (`tune run_cross` 3: a wait a write earlier in the run meets passes by order: later work
        // follows the write, in this batch (`order_after_open_writes`) or after the batches before
        // it on the queue (a barrier at the next command). Memory is not read: the write may
        // be unsubmitted.)
        if self.x3_own.as_deref().is_some_and(|o| o.binary_search(&at).is_ok()) {
            // (`tune rc3_label` 1 and 2: the label is written by the CPU, no GPU write to follow.)
            if self.l3_label == 0 {
                if let Some(e) = self.exec.as_mut() {
                    if e.open_promise(a).is_some() {
                        e.order_after_open_writes();
                    } else {
                        e.note_sync();
                    }
                }
            }
            RUN_PASSED[3].fetch_add(1, Ordering::Relaxed);
            return true;
        }
        let v = if wide { unsafe { rd64(a) } } else { (unsafe { rd32(a) }) as u64 };
        if let Some(e) = self.exec.as_mut() {
            e.xq_label(a, wide, v);
        }
        RUN_PASSED[3].fetch_add(1, Ordering::Relaxed);
        true
    }

    /// `tune run_cross` 3: a worker performs the RELEASE_MEM its run holds (`gfx_pass`): a label
    /// write by the GPU in its batch as `release_mem` does it, or nothing (no data, no
    /// interrupt). None: not one of these (a timestamp: `chunk_pass`'s own); Some(false): the
    /// chunk stops there.
    fn chunk_release(&mut self, c: u32, p: &dyn Fn(u64) -> u32) -> Option<bool> {
        let (data_sel, int_sel) = ((c >> 29) & 7, (c >> 24) & 7);
        if !matches!(int_sel, 0 | 3) || !matches!(data_sel, 0..=2) {
            return None;
        }
        let Some(e) = self.exec.as_mut() else { return Some(false) };
        e.note_sync();
        if data_sel != 0 {
            let a = addr64(p(2) & !3, p(3));
            if !valid(a, 8) {
                return Some(false);
            }
            let data = addr64(p(4), p(5));
            let (vals, label) = if data_sel == 1 { (vec![data as u32], (data & 0xFFFF_FFFF, 4u8)) } else { (vec![data as u32, (data >> 32) as u32], (data, 8u8)) };
            // (`tune rc3_label` 1 and 2: kept for the main command processor, as `chunk_write_data`.)
            if self.l3_label != 0 {
                RC_LBL[0].fetch_add(1, Ordering::Relaxed);
                self.l3_labels.push(super::par::LabelEntry { observation: obs::sync::Publication::capture(), a, vals, label: Some(label), eop: true, at: self.cur_packet, name: self.name.clone() });
                self.fence_pending = false;
                return Some(true);
            }
            // (Noted before the exec records it: the saved frame keeps the write's contents before and does not take it as a GPU write.)
            super::replay::note_cp_write(a, 4 * vals.len() as u64);
            if !e.gpu_cp_write(a, &vals, Some(label), true) {
                return Some(false);
            }
            RC_LBL[0].fetch_add(1, Ordering::Relaxed);
            RC_LBL[1].fetch_add(1, Ordering::Relaxed);
            let queue = self.name.rsplit_once("-par").map_or(self.name.as_str(), |x| x.0).to_string();
            let mut g = LAST_WRITE.lock();
            let m = g.get_or_insert_with(Default::default);
            if m.len() > 1 << 16 {
                m.clear();
            }
            m.insert(a & !7, (queue, label.0, self.cur_packet, a));
            RUN_PASSED[0].fetch_add(1, Ordering::Relaxed);
        }
        self.fence_pending = false;
        Some(true)
    }

    /// A worker's chunk: its run's segment in the graphics queue's
    /// handshake census (`gpu::hscensus`).
    pub fn set_hs_seg(&mut self, seg: u64) {
        if let Some(e) = self.exec.as_mut() {
            e.hs_seg = seg;
        }
    }

    /// The graphics queue's handshake census (`gpu::hscensus`; the main
    /// command processor at each packet): a packet a run through cache
    /// actions, partial flushes and label handshakes would still end at ends
    /// the stretch; a serial command is a segment of its own.
    fn hs_census_packet(&mut self, opcode: u32, p: &dyn Fn(u64) -> u32, n: u64) {
        let multi = matches!(opcode, op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI);
        let pass = is_state(opcode)
            || is_command(opcode)
            || multi
            || matches!(
                opcode,
                op::SET_BASE
                    | op::INDEX_TYPE
                    | op::INDEX_BASE
                    | op::INDEX_BUFFER_SIZE
                    | op::NUM_INSTANCES
                    | op::CONTEXT_CONTROL
                    | op::INDIRECT_BUFFER
                    | op::ACQUIRE_MEM
                    | op::WRITE_DATA
                    | op::RELEASE_MEM
                    | op::WAIT_REG_MEM
                    | op::WAIT_REG_MEM64
            )
            || (opcode == op::EVENT_WRITE && matches!(p(0) & 0x3F, 7 | 0x10))
            || (opcode == op::NOP && !(n >= 2 && p(0) == DS_MAGIC && !matches!(p(1), pop::PUSH_MARKER | pop::SET_MARKER | pop::POP_MARKER)));
        if !pass {
            super::hscensus::boundary();
        }
        if (is_command(opcode) || multi) && self.par.is_none() {
            let seg = super::hscensus::next_segment();
            if let Some(e) = self.exec.as_mut() {
                e.hs_seg = seg;
            }
        }
    }

    /// A worker's chunk: the guest ranges CP writes of its run's earlier
    /// chunks write (`Exec::run_writes`).
    pub fn set_run_writes(&mut self, w: Vec<(u64, u64)>) {
        if let Some(e) = self.exec.as_mut() {
            e.run_writes = w;
        }
    }

    /// A worker's chunk begins (`tune fwd_par`: `mode` is its run's, 0 off, 1 forwards the copies it records into a view
    /// of its own, 2 counts that): its executor's mode, and its view begun (what an earlier chunk left is dropped).
    pub fn fwd_chunk_begin(&mut self, mode: u8) {
        if let Some(e) = self.exec.as_mut() {
            e.fwd_mode = mode;
            // (Every chunk's start drops what an earlier chunk of this thread left, mode 0 too.)
            super::forward::chunk_begin(mode);
        }
    }

    /// The worker's chunk is over (its turn or its discard): its executor records as before (`tune fwd_par` 0).
    pub fn fwd_chunk_end(&mut self) {
        if let Some(e) = self.exec.as_mut() {
            e.fwd_mode = 0;
        }
    }

    /// A compute queue's packet its run holds through a label handshake
    /// (planning; since 2026-11-07 night: queue 0x50's own work 6.7 -> 3.4
    /// ms a flip, the vista +6.5%, Doran +8.6%): `COMPUTE_PASS_WRITE` a WRITE_DATA
    /// to memory of 1-16 dwords (a worker performs it on the GPU, as this
    /// command processor does after work: `Exec::gpu_cp_write`, its label
    /// promised when its batch is submitted), `RUN_PASS_WAIT` a label wait
    /// that holds in guest memory now or on a value a WRITE_DATA earlier in
    /// the run writes (`writes`: label, value, bytes).
    fn compute_pass(&mut self, opc: u32, n: u64, p: &dyn Fn(u64) -> u32, writes: &[(u64, u64, u8)]) -> Option<u8> {
        if !self.compute || !super::fe2::on() {
            return None;
        }
        match opc {
            op::WRITE_DATA => {
                let c = p(0);
                let (dst, count) = ((c >> 8) & 0xF, n.saturating_sub(3));
                let a = addr64(p(1), p(2));
                (matches!(dst, 1 | 2 | 5) && (1..=16).contains(&count) && a % 4 == 0 && valid(a, 4 * count)).then_some(COMPUTE_PASS_WRITE)
            }
            op::WAIT_REG_MEM | op::WAIT_REG_MEM64 => {
                let (c, a, wide) = (p(0), addr64(p(1), p(2)), opc == op::WAIT_REG_MEM64);
                if (c >> 4) & 3 != 1 || !valid(a, 8) {
                    return None;
                }
                let (reference, mask) = if wide { (addr64(p(3), p(4)), addr64(p(5), p(6))) } else { (p(3) as u64, p(4) as u64) };
                let func = c & 7;
                // A write earlier in the run decides it (the last one there).
                if let Some(&(_, v, bytes)) = writes.iter().rev().find(|w| w.0 == a) {
                    let v = if wide && bytes < 8 { return None } else if wide { v } else { v & 0xFFFF_FFFF };
                    return compare(func, v & mask, reference & mask).then_some(RUN_PASS_WAIT_OWN);
                }
                self.before_fetch(a, 8);
                let v = if wide { unsafe { rd64(a) } } else { (unsafe { rd32(a) }) as u64 };
                compare(func, v & mask, reference & mask).then_some(RUN_PASS_WAIT)
            }
            _ => None,
        }
    }

    /// The graphics queue's packets a run holds at `tune run_cross` 3 (planning; the main CP's
    /// `plan_scan`, after the events and before `run_pass`): `COMPUTE_PASS_WRITE` a WRITE_DATA to
    /// memory of 1-16 dwords, `GFX_PASS_LABEL` a RELEASE_MEM that writes a label (data 1 or 2)
    /// without an interrupt, `GFX_PASS_NONE` one that writes nothing (data 0, no interrupt) (a
    /// worker performs them on the GPU in its batch, `chunk_write_data`, `chunk_release`),
    /// `RUN_PASS_WAIT_OWN` a label wait the last CP write earlier in the run to its address meets
    /// (`writes`: label, value, bytes, an unknown value as 0 bytes; `cpw`: the run's CP writes),
    /// `GFX_PASS_END` a label wait that write does not meet (or a write overlaps in part: the run
    /// ends there, the CP waits as before). None: not for this arm (the timestamps and the waits no
    /// earlier write of the run touches: `run_pass`).
    fn gfx_pass(&self, opc: u32, n: u64, p: &dyn Fn(u64) -> u32, writes: &[(u64, u64, u8)], cpw: &[(u64, u64, u64)]) -> Option<u8> {
        if self.compute || !self.main_gfx {
            return None;
        }
        match opc {
            op::WRITE_DATA => {
                let c = p(0);
                let (dst, count) = ((c >> 8) & 0xF, n.saturating_sub(3));
                let a = addr64(p(1), p(2));
                (matches!(dst, 1 | 2 | 5) && (1..=16).contains(&count) && a % 4 == 0 && valid(a, 4 * count)).then_some(COMPUTE_PASS_WRITE)
            }
            op::RELEASE_MEM => {
                let c = p(1);
                let (data_sel, int_sel) = ((c >> 29) & 7, (c >> 24) & 7);
                if !matches!(int_sel, 0 | 3) {
                    return None;
                }
                match data_sel {
                    0 => Some(GFX_PASS_NONE),
                    1 | 2 => valid(addr64(p(2) & !3, p(3)), 8).then_some(GFX_PASS_LABEL),
                    _ => None,
                }
            }
            op::WAIT_REG_MEM | op::WAIT_REG_MEM64 => {
                let (c, a, wide) = (p(0), addr64(p(1), p(2)), opc == op::WAIT_REG_MEM64);
                if (c >> 4) & 3 != 1 || !valid(a, 8) {
                    return None;
                }
                let len = if wide { 8 } else { 4 };
                // The last CP write of the run that touches the label decides.
                let Some(&(_, wa, _)) = cpw.iter().rev().find(|w| a < w.1 + w.2 && w.1 < a + len) else { return None };
                if wa != a {
                    return Some(GFX_PASS_END);
                }
                let Some(&(_, v, bytes)) = writes.iter().rev().find(|w| w.0 == a) else { return Some(GFX_PASS_END) };
                if bytes == 0 || (wide && bytes < 8) {
                    return Some(GFX_PASS_END);
                }
                let (reference, mask) = if wide { (addr64(p(3), p(4)), addr64(p(5), p(6))) } else { (p(3) as u64, p(4) as u64) };
                let v = if wide { v } else { v & 0xFFFF_FFFF };
                Some(if compare(c & 7, v & mask, reference & mask) { RUN_PASS_WAIT_OWN } else { GFX_PASS_END })
            }
            _ => None,
        }
    }

    /// A compute queue's worker performs a WRITE_DATA its run holds
    /// (`compute_pass`) on the GPU in its batch; false: the chunk stops
    /// there.
    fn chunk_write_data(&mut self, n: u64, p: &dyn Fn(u64) -> u32) -> bool {
        Self::stamp_writer(self.cur_packet, op::WRITE_DATA);
        let c = p(0);
        let (dst, no_incr, count) = ((c >> 8) & 0xF, (c >> 16) & 1 != 0, n.saturating_sub(3));
        let a = addr64(p(1), p(2));
        if !matches!(dst, 1 | 2 | 5) || count == 0 || !valid(a, 4 * count) {
            return false;
        }
        let vals: Vec<u32> = (0..count).map(|i| p(3 + i)).collect();
        let label = match (count, no_incr) {
            (1, _) => Some((vals[0] as u64, 4u8)),
            (2, false) => Some((vals[0] as u64 | (vals[1] as u64) << 32, 8u8)),
            _ => None,
        };
        let gpu_vals = if no_incr { vec![*vals.last().unwrap()] } else { vals.clone() };
        // (`tune rc3_label` 1 and 2: a crossed label write is kept for the main command processor,
        // which does it at this chunk's turn, `Cp::apply_labels`; no GPU write, no write-back, no barrier.)
        if self.l3_label != 0 && self.x3_own.is_some() {
            RC_LBL[0].fetch_add(1, Ordering::Relaxed);
            self.l3_labels.push(super::par::LabelEntry { observation: obs::sync::Publication::capture(), a, vals: gpu_vals, label, eop: false, at: self.cur_packet, name: self.name.clone() });
            self.fence_pending = false;
            RUN_PASSED[0].fetch_add(1, Ordering::Relaxed);
            return true;
        }
        let Some(e) = self.exec.as_mut() else { return false };
        // (Noted before the exec records it, as above.)
        super::replay::note_cp_write(a, 4 * gpu_vals.len() as u64);
        if !e.gpu_cp_write(a, &gpu_vals, label, false) {
            return false;
        }
        if self.x3_own.is_some() {
            RC_LBL[0].fetch_add(1, Ordering::Relaxed);
            RC_LBL[1].fetch_add(1, Ordering::Relaxed);
        }
        self.fence_pending = false;
        // (Its queue's write, as `gpu_cp_write` notes the main command
        // processor's.)
        let queue = self.name.rsplit_once("-par").map_or(self.name.as_str(), |x| x.0).to_string();
        let mut g = LAST_WRITE.lock();
        let m = g.get_or_insert_with(Default::default);
        if m.len() > 1 << 16 {
            m.clear();
        }
        m.insert(a & !7, (queue, label.map(|l| l.0).unwrap_or(gpu_vals[0] as u64), self.cur_packet, a));
        RUN_PASSED[0].fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Why this worker's chunk stopped.
    pub fn worker_stop_why(&self) -> &'static str {
        self.exec.as_ref().map_or("", |e| e.stop_why)
    }

    /// After a label wait of the graphics queue: the CPU may have written
    /// data before releasing it, so shared batch-start copies are dropped
    /// (`gpu::precache`), unless the label holds what a GPU queue's CP wrote
    /// last (the queues synchronize this way ~250 times per frame).
    fn end_copy_scope_after_wait(&mut self, a: u64, wide: bool) {
        if !valid(a, if wide { 8 } else { 4 }) || (self.held.is_some() && self.past.is_none() && self.past_wait.is_none()) {
            // (A compute queue's view: the epoch now, whatever the label.)
            super::subsnap::note_release(!self.compute);
            self.fe2_sync(None);
            return;
        }
        // Front end 2: passed on another queue's promise or a latched CP
        // write, no CPU write released the wait: the CPU writes the title
        // ordered before it came before the writer's synchronization, which
        // the promise's epoch (or the epoch now) covers; no epoch ends.
        if self.last_wait_gpu && super::fe2::on() {
            // (A value not seen here as the CPU's: the counter's history
            // starts again, `passed_again`.)
            self.passed.remove(&(a & !7));
            EPOCH_GPU_WAITS.fetch_add(1, Ordering::Relaxed);
            // (`tune sub_snap`: the writer may have passed a wait the CPU released since.)
            super::subsnap::note_gpu_wait(!self.compute);
            self.fe2_adopt_epoch(if self.last_wait_kind == b'P' { self.last_wait_epoch } else { super::precache::epoch() as u32 });
            return;
        }
        let quiet = super::fe2::on();
        // Front end 2: gone past, the wait released nothing yet; the
        // stretch checks as of the epoch at each check and is checked again
        // at its label, where its view is taken.
        if quiet && self.last_wait_kind == b'G' && self.past_wait.is_some() && super::tune::past_check() {
            QUIET_WAITS[1].fetch_add(1, Ordering::Relaxed);
            return;
        }
        let now = unsafe { if wide { rd64(a) } else { rd32(a) as u64 } };
        let last = last_write(a);
        let by_gpu = last.as_ref().is_some_and(|(q, v, _)| q.starts_with("gpu-") && if wide { *v == now } else { *v as u32 == now as u32 });
        if by_gpu {
            self.passed.remove(&(a & !7));
            // (`tune sub_snap`: another queue's write may follow a wait the CPU released there.)
            if !last.as_ref().is_some_and(|w| w.0 == self.name.rsplit_once("-par").map_or(self.name.as_str(), |x| x.0)) {
                super::subsnap::note_gpu_wait(!self.compute);
            }
            self.fe2_adopt(last.as_ref().map(|w| w.0.as_str()));
        } else if quiet && self.passed_again(a, now) {
            // The value this queue passed on last time at this counter
            // label: the CPU writes the title ordered before that write are
            // older than its view then (no wait can have been released by a
            // later write of the same value).
            QUIET_WAITS[0].fetch_add(1, Ordering::Relaxed);
        } else {
            super::precache::end_scope(1);
            super::subsnap::note_release(!self.compute);
            self.fe2_sync(None);
            if super::exec::profiling_on() {
                let what = match last_write_at(a) {
                    None => "no CP write recorded",
                    Some((q, _, _, at)) if !q.starts_with("gpu-") => if at == a { "last written by a non-GPU queue" } else { "last written by a non-GPU queue (other half)" },
                    Some((_, _, _, at)) if !wide && at != a => if label_wrote(a, wide, now) { "a GPU queue's earlier value (slot's last write to the other half)" } else { "no GPU queue's value (slot's last write to the other half)" },
                    Some(_) => if label_wrote(a, wide, now) { "a GPU queue's earlier value" } else { "no GPU queue's value" },
                };
                let mut g = EPOCH_CLASSES.lock();
                let e = g.get_or_insert_with(HashMap::new).entry((self.name.clone(), self.last_wait_kind, what)).or_default();
                e.0 += 1;
                e.1.insert(a);
                drop(g);
                let mut g = EPOCH_REPEATS.lock();
                let r = g.get_or_insert_with(HashMap::new).entry((self.name.clone(), a)).or_insert((u64::MAX, 0, 0, self.last_wait_func));
                if r.0 == now {
                    r.1 += 1;
                } else {
                    r.2 += 1;
                    r.0 = now;
                }
                drop(g);
                let by = match last {
                    Some((q, v, _)) if (if wide { v == now } else { v as u32 == now as u32 }) => format!("written by {q}"),
                    Some((q, _, _)) => format!("{q} wrote another value"),
                    None => "no CP write recorded".into(),
                };
                *EPOCH_WAITS.lock().get_or_insert_with(HashMap::new).entry((self.name.clone(), a, by)).or_default() += 1;
            }
        }
    }

    /// The epoch the label at `a` that the last wait passed on orders before
    /// the work after it (front end 2), and what wrote
    /// it: a promise (its writer's view then), a latched CP write (the epoch
    /// now), a GPU queue's CP write in memory (that queue's view, the epoch
    /// now without one), else the CPU (later than any check made so far).
    fn label_needs(&self, a: u64, wide: bool) -> (u32, &'static str) {
        let now = super::precache::epoch() as u32;
        match self.last_wait_kind {
            b'P' => (self.last_wait_epoch, "checks older than its label's promise"),
            b'L' => (now, "checks older than its label's latched write"),
            _ if !valid(a, if wide { 8 } else { 4 }) => (now.saturating_add(1), "checks older than its label's CPU write"),
            _ => {
                let v = unsafe { if wide { rd64(a) } else { rd32(a) as u64 } };
                match last_write(a) {
                    Some((q, w, _)) if q.starts_with("gpu-") && (if wide { w == v } else { w as u32 == v as u32 }) => (super::fe2::view_of(&q).unwrap_or(now), "checks older than its label's GPU write"),
                    _ => (now.saturating_add(1), "checks older than its label's CPU write"),
                }
            }
        }
    }

    /// A title submission starts (its command buffers follow): CPU writes
    /// come between submissions, so shared batch-start copies of the
    /// graphics queue are dropped (`gpu::precache`).
    pub fn new_submission(&mut self) {
        use super::native_pass::clip::stamp::pw;
        let epoch = pw::active_epoch();
        if epoch != 0 {
            let queue = pw::queue_id(epoch, &self.name);
            let ordered = self.past_wait.is_none() && self.held.is_none() && self.past.is_none() && !self.settling;
            let clean_start = ordered && queue.is_some_and(|queue| pw::clean_queue_start(epoch, queue, self.sub_index));
            self.stamp_timeline.start_submission(epoch, clean_start);
            if ordered && let Some(queue) = queue {
                pw::advance_boundary(epoch, queue, self.sub_index, &mut self.stamp_timeline);
            }
        }
        self.cen_ser_flush();
        CUR_SUB.with(|c| c.set(self.sub_index));
        if self.main_gfx && super::drawtrace::mode() != 0 {
            super::drawtrace::note_submission(self.sub_index);
        }
        if self.held.is_none() || self.past.is_some() || self.past_wait.is_some() {
            // (Core2: the planner ended the epoch when it reached the submission.)
            if !self.core2 {
                super::precache::end_scope(0);
            }
            self.fe2_sync(None);
        }
    }

    /// Front end 2 (compute queues, `fe2::views_on`): this queue
    /// synchronized; its checks need pages current as of the epoch now, or
    /// as of the view `adopt`.
    fn fe2_sync(&self, adopt: Option<u32>) {
        if let Some(c) = self.fe2_view.as_ref() {
            if super::fe2::sync_view(c, adopt.unwrap_or_else(|| super::precache::epoch() as u32)) {
                super::fe2::note_raise(self.compute);
                if super::fe2census::on() {
                    super::fe2census::note_raise(&self.name);
                }
            }
        }
    }

    /// This command processor records part `chunk` of run `run` (`par::
    /// Run::id`; 0: none): uploads the run's parts share (`Exec::
    /// fe2_share`).
    pub fn fe2_set_run(&mut self, run: u64, chunk: usize) {
        if let Some(e) = self.exec.as_mut() {
            e.fe2_run = (run, chunk.min(super::fe2::RUN_CHUNKS as usize + 1) as u32);
        }
    }

    /// A parallel worker records a chunk of a run planned at view `v`
    /// (`par::Run::fe2_view`).
    pub fn fe2_set_view(&self, v: u32) {
        if let (Some(c), true) = (self.fe2_view.as_ref(), v != super::fe2::NO_VIEW) {
            let _ = super::fe2::sync_view(c, v);
        }
    }

    /// A wait passed on a value the CP of queue `writer` wrote: that
    /// queue's view (the epoch now for queues without one).
    fn fe2_adopt(&self, writer: Option<&str>) {
        if self.fe2_view.is_some() {
            self.fe2_sync(Some(writer.and_then(super::fe2::view_of).unwrap_or_else(|| super::precache::epoch() as u32)));
        }
    }

    /// A wait that passed at once on `now` at label `a` as released by the
    /// CPU: whether this queue passed on that same value last time there and
    /// the label is a counter (at least three values seen, each greater than
    /// the one before); notes the value either way (front end 2).
    fn passed_again(&mut self, a: u64, now: u64) -> bool {
        let at_once = self.last_wait_kind == b'I';
        if self.passed.len() > 4096 {
            self.passed.clear();
        }
        let e = self.passed.entry(a & !7).or_insert((now, 1, true));
        if e.0 == now {
            return at_once && e.2 && e.1 >= 3;
        }
        e.2 &= now > e.0;
        e.1 = e.1.saturating_add(1);
        e.0 = now;
        false
    }

    /// The view a label write recorded now is promised with (`promise`):
    /// this queue's, the epoch now without one.
    fn fe2_promise_view(&self) -> u32 {
        match self.fe2_view.as_ref().map(|c| c.load(Ordering::Acquire)) {
            Some(v) if v != super::fe2::NO_VIEW => v,
            _ => super::precache::epoch() as u32,
        }
    }

    /// This queue's checks need at least epoch `v` from here on (front
    /// end 2); one without a view yet takes the epoch now.
    fn fe2_adopt_epoch(&self, v: u32) {
        if let Some(c) = self.fe2_view.as_ref() {
            let v = if c.load(Ordering::Acquire) == super::fe2::NO_VIEW { super::precache::epoch() as u32 } else { v };
            self.fe2_sync(Some(v));
        }
    }

    /// What the batches this worker closed write (`DS_RUN_PROBE`).
    pub fn worker_writes(&self) -> super::ranges::Ranges {
        self.exec.as_ref().map(|e| e.closed_writes()).unwrap_or_default()
    }

    /// Submits the batches this worker closed (the main command processor,
    /// in program order); the last one's sequence.
    pub fn worker_submit(&mut self) -> Option<u64> {
        self.exec.as_mut().and_then(|e| e.submit_closed())
    }

    /// The batches this worker closed packed for another thread's push (`tune turn_commit`,
    /// `Exec::pack_closed`); None: submit them as before.
    pub(super) fn worker_pack(&mut self) -> Option<super::exec::Packed> {
        self.exec.as_mut().and_then(|e| e.pack_closed())
    }

    /// The last sequence this command processor's executor has applied (`tune turn_commit` 2: the
    /// order check).
    pub fn last_seq_now(&self) -> u64 {
        self.exec.as_ref().map_or(0, |e| e.last_seq_now())
    }

    /// `tune run_cross` counters on (the main graphics CP, not in a held stretch): its label
    /// writes and their waits are followed (`self_lbl`).
    #[inline]
    fn self_lbl_on(&self) -> bool {
        self.main_gfx && !self.compute && self.held.is_none() && super::tune::run_cross() != 0
    }

    /// This command processor wrote label `a` (WRITE_DATA, RELEASE_MEM); `s0`: `last_seq_now`
    /// before the write. A batch closed or submitted by the write itself counts as a submit at
    /// a self-wait.
    fn self_lbl_note(&mut self, a: u64, s0: u64) {
        let now = self.last_seq_now();
        if now != s0 {
            RC_X3[3].fetch_add(1, Ordering::Relaxed);
        }
        self.self_lbl = Some((a, now));
    }

    /// `tune run_guard`: a guarded split graphics run (`par::Run::guard`, 1 or 2) begins on this
    /// command processor's executor (a worker's chunk, or the main command processor's own part),
    /// or ends (0).
    pub fn run_guard_begin(&mut self, mode: u8) {
        if let Some(e) = self.exec.as_mut() {
            e.run_guard_begin(mode);
        }
    }

    /// `tune run_cross` 3's census: a level-3 split run's recording begins on this executor
    /// (`par::Run::l3`; `part`: the chunk's index + 1, 0 the main command processor's own), or ends.
    pub fn l3_begin(&mut self, on: bool, reg: Option<Arc<super::par::RunWrites>>, part: usize) {
        if let Some(e) = self.exec.as_mut() {
            e.l3_begin(on.then_some((reg, part)));
        }
    }

    /// `tune rc3_label`: a chunk of a run with crossed label writes begins on this worker (`mode` 1 or 2:
    /// they are kept as entries; 0 as before); entries of an earlier chunk are dropped.
    pub fn l3_label_begin(&mut self, mode: u8) {
        self.l3_label = mode;
        self.l3_labels.clear();
    }

    /// The label writes the chunk kept (`par::commit` posts them with its result).
    pub fn take_labels(&mut self) -> Vec<super::par::LabelEntry> {
        std::mem::take(&mut self.l3_labels)
    }

    /// `tune rc3_label` for the crossed label write this command processor performs itself, in its own part
    /// of a run or the tail of a stopped chunk (`par::Run::cp_writes` holds its packet): the mode (0 as
    /// before); None: not a crossed write.
    fn l3_label_serial(&self) -> Option<u8> {
        if !self.main_gfx || self.compute || self.held.is_some() {
            return None;
        }
        match self.par.as_ref() {
            Some(pr) if pr.run.x3_own.is_some() && pr.run.cp_writes.binary_search_by_key(&self.cur_packet, |w| w.0).is_ok() => Some(pr.run.label),
            _ => None,
        }
    }

    /// `tune rc3_label`: the label writes chunks kept, done now, after the chunk's batches were submitted
    /// and given their turn (`Run::take_labels`). 1: attached to this queue's batches as CPU writes that
    /// run when they completed, as a serial CP write after a flush (`effect`; a label is promised to the
    /// other queues as that does); 2: written now by the CPU (a test: the GPU work before it may not have
    /// completed).
    fn apply_labels(&mut self, entries: Vec<super::par::LabelEntry>, mode: u8) {
        if mode == 3 {
            return self.apply_labels_grouped(entries);
        }
        if !entries.is_empty() {
            super::exec::RC3_N[super::exec::R3_TURNS].fetch_add(1, Ordering::Relaxed);
        }
        for en in entries {
            let super::par::LabelEntry { a, vals, label, eop, at, name, observation } = en;
            let len = 4 * vals.len() as u64;
            if mode == 2 || mode == 4 {
                super::joins::cp_event();
                super::replay::note_cp_write(a, len);
                super::forward::written(a, len);
                for (i, v) in vals.iter().enumerate() {
                    unsafe { wr32(a + 4 * i as u64, *v) };
                }
                super::fe2::invalidate(a, len);
                note_write(&name, a, label.map_or(vals[0] as u64, |l| l.0), at);
                if let Some(o) = observation {
                    o.completed(a, len, at, if eop { op::RELEASE_MEM } else { op::WRITE_DATA });
                }
                RC_LBL[3].fetch_add(1, Ordering::Relaxed);
                if mode == 4 {
                    self.drain_label();
                }
                continue;
            }
            // (A WRITE_DATA follows the GPU work only after a flush or acquire, which the crossed marker
            // before it was: `fence_pending`, as the serial path has it then.)
            if !eop {
                self.fence_pending = true;
            }
            let nm = name.clone();
            // (Noted in `LBL_WRITES` too, for the counters.)
            if let Some(e) = self.exec.as_mut() {
                e.lbl_mark(true);
            }
            let seq = self.effect_with_publication(
                observation.map(|o| (o, at, if eop { op::RELEASE_MEM } else { op::WRITE_DATA })),
                eop,
                Some((a, len)),
                Box::new(move || {
                    for (i, v) in vals.iter().enumerate() {
                        unsafe { wr32(a + 4 * i as u64, *v) };
                    }
                    note_write(&nm, a, label.map_or(vals[0] as u64, |l| l.0), at);
                }),
            );
            if let Some(e) = self.exec.as_mut() {
                e.lbl_mark(false);
            }
            if seq.is_some() {
                super::exec::RC3_N[super::exec::R3_BND].fetch_add(1, Ordering::Relaxed);
            }
            if let (Some(s), Some((v, bytes))) = (seq, label) {
                promise(s, a, v, bytes, true, self.fe2_promise_view());
            }
            RC_LBL[2].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// `tune rc3_label` 3: the label writes of a chunk's turn (or a stretch's), all attached at once: one
    /// batch boundary and one CPU action, run when the batch completed (`Exec::after_gpu_group`), each
    /// label promised to the other queues as `apply_labels` does. Not busy or held: one by one, as 1.
    fn apply_labels_grouped(&mut self, entries: Vec<super::par::LabelEntry>) {
        use super::exec::*;
        if entries.is_empty() {
            return;
        }
        if self.held.is_some() || !self.exec.as_ref().is_some_and(|e| e.busy()) {
            return self.apply_labels(entries, 1);
        }
        RC3_N[R3_TURNS].fetch_add(1, Ordering::Relaxed);
        RC3_N[R3_GROUPED].fetch_add(entries.len() as u64, Ordering::Relaxed);
        RC_LBL[2].fetch_add(entries.len() as u64, Ordering::Relaxed);
        let mut writes = Vec::with_capacity(entries.len());
        let mut promises = Vec::new();
        let mut acts = Vec::with_capacity(entries.len());
        for en in entries {
            let super::par::LabelEntry { a, vals, label, eop, at, name, observation } = en;
            let len = 4 * vals.len() as u64;
            // (As `effect` does for each write.)
            super::joins::cp_event();
            super::replay::note_cp_write(a, len);
            super::forward::written(a, len);
            if super::smalltrack::on() {
                super::smalltrack::cp_write(a, len, false);
            }
            writes.push((a, len, !eop));
            if let Some((v, bytes)) = label {
                promises.push((a, v, bytes));
            }
            acts.push((a, vals, label, at, name, observation, eop));
        }
        let (mirror, fe2) = (super::resident::mirror_mode(), super::fe2::on());
        let race = super::tune::race_checks().then(|| (self.name.clone(), self.cur_packet, self.cur_opcode));
        let f: Box<dyn FnOnce() + Send> = Box::new(move || {
            for (a, vals, label, at, name, observation, eop) in acts {
                let len = 4 * vals.len() as u64;
                for (i, v) in vals.iter().enumerate() {
                    unsafe { wr32(a + 4 * i as u64, *v) };
                }
                note_write(&name, a, label.map_or(vals[0] as u64, |l| l.0), at);
                if mirror {
                    super::resident::cp_wrote(a, len);
                } else if fe2 {
                    super::fe2::invalidate(a, len);
                }
                if let Some(o) = observation {
                    o.completed(a, len, at, if eop { op::RELEASE_MEM } else { op::WRITE_DATA });
                }
                if let Some((q, pk, op)) = race.as_ref() {
                    cpw_note(q, a, len, *pk, *op);
                }
            }
        });
        self.fence_pending = false;
        let seq = self.exec.as_mut().and_then(|e| e.after_gpu_group(f, &writes));
        if seq.is_some() {
            RC3_N[R3_BND].fetch_add(1, Ordering::Relaxed);
        }
        if let Some(s) = seq {
            for (a, v, bytes) in promises {
                promise(s, a, v, bytes, true, self.fe2_promise_view());
            }
        }
    }

    /// `tune rc3_label` 4: everything submitted so far completes before this command processor goes on.
    fn drain_label(&mut self) {
        if self.held.is_none() {
            if let Some(e) = self.exec.as_mut() {
                e.drain_label();
            }
        }
    }

    /// A worker's chunk passed a command a guarded run (mode 2) would have stopped at.
    pub fn run_guard_would(&self) -> bool {
        self.exec.as_ref().is_some_and(|e| e.run_guard_would())
    }

    /// `tune run_guard`, before chunk `next` of a guarded run is given its turn: this command
    /// processor's part of the run noted into the image cache (`Exec::run_noted`), or a chunk
    /// before stopped for the guard (its tail, recorded here, notes). The chunks after have
    /// recorded meanwhile and may have used what the notes change: the run is cancelled (mode 1)
    /// and their commands recorded here in program order. Mode 2 counts it, once a run. Returns
    /// where to continue when it cancelled.
    fn guard_check(&mut self) -> Option<u64> {
        let pr = self.par.as_ref()?;
        let mode = pr.run.guard;
        if mode == 0 || pr.held {
            return None;
        }
        let i = pr.next;
        let at = *pr.starts.get(i)?;
        let noted = self.exec.as_ref().is_some_and(|e| e.run_noted());
        if mode == 1 || mode == 3 {
            if !(noted || pr.guard_stopped) {
                return None;
            }
            super::exec::RUN_GUARD_N[super::exec::RGN_CANCELS].fetch_add(1, Ordering::Relaxed);
            self.par_cancel();
            return Some(at);
        }
        let before = if i >= 64 { u64::MAX } else { (1u64 << i) - 1 };
        let would = pr.run.guard_would.load(Ordering::Acquire) & before != 0;
        if !(noted || would) || pr.guard_counted {
            return None;
        }
        super::exec::RUN_GUARD_N[super::exec::RGN_WOULD_CANCEL].fetch_add(1, Ordering::Relaxed);
        if let Some(pr) = self.par.as_mut() {
            pr.guard_counted = true;
        }
        None
    }

    /// A chunk `part` (chunk index + 1) of a run begins on this worker from `from`: with `reg`, the
    /// run goes across events (`par::RunWrites`), and its CPU reads after the first are checked.
    pub fn ev_chunk_begin(&mut self, reg: Option<Arc<super::par::RunWrites>>, part: usize, from: u64) {
        if let Some(e) = self.exec.as_mut() {
            e.ev_chunk_begin(reg.map(|r| {
                let after = r.first_event < from;
                (r, part, after)
            }));
        }
    }

    /// This worker's chunk read on the CPU after an event what an earlier part of its run
    /// writes, checked against the parts whose writes are known (`all`: every earlier part's
    /// must be, its turn came; `Exec::ev_validate`).
    pub fn ev_validate(&mut self, all: bool) -> bool {
        self.exec.as_mut().is_some_and(|e| e.ev_validate(all))
    }

    /// Drops the batches this worker closed (a cancelled parallel run).
    pub fn worker_discard(&mut self) {
        if let Some(e) = self.exec.as_mut() {
            e.discard_closed();
        }
    }

    /// A held run's chunk begins on this worker (`Exec::held_chunk_begin`).
    pub fn held_chunk_begin(&mut self, writes: Arc<super::ranges::Ranges>, keys: Arc<HashMap<super::images::ImageKey, u8>>) {
        self.held_run = true;
        if let Some(e) = self.exec.as_mut() {
            e.held_chunk_begin(writes, keys);
        }
    }

    /// A gated run's chunk begins on this worker (`Exec::gated_chunk_begin`, `tune pipe_runs`).
    pub fn gated_chunk_begin(&mut self, writes: Arc<super::ranges::Ranges>, keys: Arc<HashMap<super::images::ImageKey, u8>>) {
        self.held_run = true;
        if let Some(e) = self.exec.as_mut() {
            e.gated_chunk_begin(writes, keys);
        }
    }

    /// The held chunk's end: its record (`Exec::held_chunk_end`).
    pub fn held_chunk_end(&mut self) -> super::exec::HeldChunk {
        self.exec.as_mut().map(|e| e.held_chunk_end()).unwrap_or_default()
    }

    /// Batches its executor closed and holds.
    pub fn closed_count(&self) -> usize {
        self.exec.as_ref().map_or(0, |e| e.closed_count())
    }

    /// Drops its executor's closed batches after the first `keep` (`Exec::discard_closed_tail`).
    pub fn discard_closed_tail(&mut self, keep: usize) {
        if let Some(e) = self.exec.as_mut() {
            e.discard_closed_tail(keep);
        }
    }

    /// Submits its executor's first `n` closed batches (`Exec::submit_closed_first`).
    pub fn submit_closed_first(&mut self, n: usize) -> Option<u64> {
        self.exec.as_mut().and_then(|e| e.submit_closed_first(n))
    }

    /// Applies a state packet of a run to `st` as `packet` would.
    /// Whether `apply_state` changes anything for packets of `opcode` (its match's arms; the
    /// planner's walk calls it for these only).
    #[inline]
    fn acts_on_state(opcode: u32) -> bool {
        matches!(
            opcode,
            op::SET_CONTEXT_REG
                | op::SET_CONTEXT_REG_INDEX
                | op::SET_SH_REG
                | op::SET_SH_REG_INDEX
                | op::SET_UCONFIG_REG
                | op::SET_UCONFIG_REG_INDEX
                | op::LOAD_CONTEXT_REG_INDEX
                | op::LOAD_SH_REG_INDEX
                | op::LOAD_UCONFIG_REG
                | op::INDEX_TYPE
                | op::INDEX_BASE
                | op::INDEX_BUFFER_SIZE
                | op::NUM_INSTANCES
                | op::SET_BASE
                | op::DRAW_INDIRECT
                | op::DRAW_INDEX_INDIRECT
                | op::DRAW_INDEX_INDIRECT_MULTI
                | op::DRAW_INDIRECT_MULTI
        )
    }

    fn apply_state<const REC: bool>(st: &mut ChunkState, opcode: u32, n: u64, p: &dyn Fn(u64) -> u32) {
        let set = |v: &mut Regs, space: Space, cap: usize, first: u32| {
            for i in 1..n {
                put_reg(v, space, cap, (first + (i - 1) as u32) as usize, p(i));
            }
        };
        let load = |v: &mut Regs, space: Space, cap: usize, a: u64, count: u32| {
            if count == 0 || !valid(a, 8 * count as u64) {
                return;
            }
            for i in 0..count as u64 {
                let (o, val) = unsafe { (walk_rd32::<REC>(a + 8 * i), walk_rd32::<REC>(a + 8 * i + 4)) };
                put_reg(v, space, cap, (o & 0xFFFF) as usize, val);
            }
        };
        match opcode {
            op::SET_CONTEXT_REG | op::SET_CONTEXT_REG_INDEX => set(&mut st.regs, Space::Ctx, CTX_DWORDS, p(0) & 0xFFFF),
            op::SET_SH_REG | op::SET_SH_REG_INDEX => set(&mut st.regs, Space::Sh, SH_DWORDS, p(0) & 0xFFFF),
            op::SET_UCONFIG_REG | op::SET_UCONFIG_REG_INDEX => set(&mut st.regs, Space::Uc, UC_DWORDS, p(0) & 0xFFFF),
            op::LOAD_CONTEXT_REG_INDEX => load(&mut st.regs, Space::Ctx, CTX_DWORDS, addr64(p(0), p(1)), p(2)),
            op::LOAD_SH_REG_INDEX => load(&mut st.regs, Space::Sh, SH_DWORDS, addr64(p(0), p(1)), p(2)),
            op::LOAD_UCONFIG_REG => load(&mut st.regs, Space::Uc, UC_DWORDS, addr64(p(0), p(1)), p(2)),
            op::INDEX_TYPE => put_reg(&mut st.regs, Space::Uc, UC_DWORDS, crate::hle::libs::agc_cmd::REG_VGT_INDEX_TYPE as usize, p(0)),
            op::INDEX_BASE => st.index_base = addr64(p(0), p(1)),
            op::INDEX_BUFFER_SIZE => st.index_count = p(0),
            op::NUM_INSTANCES => st.num_instances = p(0).max(1),
            op::SET_BASE => {
                let base = addr64(p(1), p(2));
                if p(0) == 2 {
                    st.dispatch_indirect_base = base
                } else {
                    st.draw_indirect_base = base
                }
            }
            op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT => {
                // (Core2, `tune core2_ind`: the card reads the record; no register is set.)
                if WALK_IND.with(|c| c.get()) && ind_eligible(st, opcode, p) {
                    return;
                }
                // The base vertex and start instance the packet hands to user SGPRs.
                let a = st.draw_indirect_base + p(0) as u64;
                let (bytes, k) = if opcode == op::DRAW_INDEX_INDIRECT { (20, 3) } else { (16, 2) };
                if !valid(a, bytes) {
                    return;
                }
                let index_ok = opcode == op::DRAW_INDIRECT || matches!(st.regs.uc.get(crate::hle::libs::agc_cmd::REG_VGT_INDEX_TYPE as usize).map(|t| t & 3), Some(0 | 1));
                if !index_ok {
                    return;
                }
                let (bv, si) = unsafe { (walk_rd32::<REC>(a + 4 * k), walk_rd32::<REC>(a + 4 * (k + 1))) };
                let (vtx_loc, inst_loc) = (p(1) & 0xFFFF, p(1) >> 16);
                let inst_loc = if inst_loc != 0 {
                    inst_loc
                } else {
                    let r = ScanRegs { sh: &st.regs.sh, ctx: &st.regs.ctx };
                    crate::hle::libs::agc::instance_offset_slot(super::shaders::ngg_addr_of(&r)).map_or(0, |s| 0x8C + s)
                };
                if vtx_loc != 0 {
                    put_reg_with_witness::<false>(&mut st.regs, Space::Sh, SH_DWORDS, vtx_loc as usize, bv);
                }
                if inst_loc != 0 {
                    put_reg_with_witness::<false>(&mut st.regs, Space::Sh, SH_DWORDS, inst_loc as usize, si);
                }
            }
            op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI => {
                // As `draw_indirect_multi` leaves them: each record of the
                // count (from memory) sets the user SGPRs the packet names in
                // turn, up to the first unreadable one; 8-bit indices none.
                let indexed = opcode == op::DRAW_INDEX_INDIRECT_MULTI;
                if indexed && !matches!(st.regs.uc.get(crate::hle::libs::agc_cmd::REG_VGT_INDEX_TYPE as usize).map(|t| t & 3), Some(0 | 1)) {
                    return;
                }
                let (vtx_loc, inst_loc, id_loc) = (p(1) & 0xFFFF, p(2) & 0xFFFF, p(3) & 0xFFFF);
                let id_enable = p(3) & (1 << 31) != 0;
                if WALK_IND.with(|c| c.get()) && ind_eligible(st, opcode, p) {
                    // (The card reads the records: only the draw id is known, the last one.)
                    if id_enable && id_loc != 0 && p(3) & (1 << 30) == 0 && p(4) > 0 {
                        put_reg_with_witness::<false>(&mut st.regs, Space::Sh, SH_DWORDS, id_loc as usize, p(4) - 1);
                    }
                    return;
                }
                let mut count = p(4);
                if p(3) & (1 << 30) != 0 {
                    let ca = addr64(p(5), p(6));
                    count = if valid(ca, 4) { count.min(unsafe { walk_rd32::<REC>(ca) }) } else { 0 };
                }
                let rec: u64 = if indexed { 20 } else { 16 };
                let stride = if p(7) != 0 { p(7) as u64 } else { rec };
                let first = st.draw_indirect_base + p(0) as u64;
                let mut last = None;
                for i in 0..count.min(1 << 16) {
                    if !valid(first + i as u64 * stride, rec) {
                        break;
                    }
                    last = Some(i);
                }
                let Some(i) = last else { return };
                let a = first + i as u64 * stride;
                let (bv, si) = unsafe { if indexed { (walk_rd32::<REC>(a + 12), walk_rd32::<REC>(a + 16)) } else { (walk_rd32::<REC>(a + 8), walk_rd32::<REC>(a + 12)) } };
                let inst_loc = if inst_loc != 0 {
                    inst_loc
                } else {
                    let r = ScanRegs { sh: &st.regs.sh, ctx: &st.regs.ctx };
                    crate::hle::libs::agc::instance_offset_slot(super::shaders::ngg_addr_of(&r)).map_or(0, |s| 0x8C + s)
                };
                if vtx_loc != 0 {
                    put_reg_with_witness::<false>(&mut st.regs, Space::Sh, SH_DWORDS, vtx_loc as usize, bv);
                }
                if inst_loc != 0 {
                    put_reg_with_witness::<false>(&mut st.regs, Space::Sh, SH_DWORDS, inst_loc as usize, si);
                }
                if id_enable && id_loc != 0 {
                    put_reg_with_witness::<false>(&mut st.regs, Space::Sh, SH_DWORDS, id_loc as usize, i);
                }
            }
            _ => {}
        }
    }

    /// Census (`HS_CENSUS`): from `from`, the stretch a compute queue's run
    /// would be if WRITE_DATA, label waits and flushes left it open; counted
    /// once per stretch (`hs_until`).
    fn handshake_census(&mut self, f: &Fetched, from: u64, end: u64) {
        if self.hs_until.0 == end && from < self.hs_until.1 {
            return;
        }
        let mut c = from;
        let mut n = 0u64;
        while c < end && valid(c, 4) {
            let h = f.rd(c);
            match h >> 30 {
                3 => {}
                2 => {
                    c += 4;
                    continue;
                }
                _ => break,
            }
            let count = (h >> 16) & 0x3FFF;
            if count == 0x3FFF {
                c += 4;
                continue;
            }
            if h & 1 != 0 {
                break;
            }
            let opc = (h >> 8) & 0xFF;
            let len = count as u64 + 1;
            let next = c + 4 * (len + 1);
            if next > end || !valid(c, 4 * (len + 1)) {
                break;
            }
            if is_command(opc) {
                n += 1;
            } else if opc == op::NOP {
                if len >= 2 && f.rd(c + 4) == DS_MAGIC && !matches!(f.rd(c + 8), pop::PUSH_MARKER | pop::SET_MARKER | pop::POP_MARKER) {
                    break;
                }
            } else if !(opc == op::SET_BASE || is_state(opc) || matches!(opc, op::EVENT_WRITE | op::ACQUIRE_MEM | op::WAIT_REG_MEM | op::WAIT_REG_MEM64) || (opc == op::WRITE_DATA && len <= 4)) {
                break;
            }
            c = next;
        }
        self.hs_until = (end, c);
        let par_min = (super::tune::par_min_compute() as usize).max(super::par::floor()) as u64;
        HS_CENSUS[0].fetch_add(1, Ordering::Relaxed);
        HS_CENSUS[1].fetch_add(n, Ordering::Relaxed);
        if n >= par_min {
            HS_CENSUS[2].fetch_add(n, Ordering::Relaxed);
        }
    }

    /// The planner's scan of the run at `from` (`par_plan`, `plan_ahead`): its commands up to
    /// the first packet a run cannot hold. Label waits' reads are prepared and runs'
    /// timestamps written as it passes them (`run_pass`).
    fn plan_scan(&mut self, f: &Fetched, from: u64, end: u64) -> PlanScan {
        if f.checked { self.plan_scan_in::<true>(f, from, end) }
        else { self.plan_scan_in::<false>(f, from, end) }
    }

    fn plan_scan_in<const CHECKED: bool>(&mut self, f: &Fetched, from: u64, end: u64) -> PlanScan {
        // The run's commands, its end and the indirect arguments read in it.
        // (Sized as the last long scan's, so they do not grow by doubling.)
        let (ends_hint, args_hint) = SCAN_HINT.with(|h| h.get());
        let mut ends: Vec<u64> = Vec::with_capacity(ends_hint);
        let mut args: Vec<(u64, u64)> = Vec::with_capacity(args_hint);
        let (mut draw_base, mut disp_base) = (self.draw_indirect_base, self.dispatch_indirect_base);
        let mut c = from;
        let mut why = 0x130usize;
        let mut sync = false;
        // Whether the chunks' indirect dispatches read their arguments on
        // the GPU (`Exec::dispatch_gpu_indirect`; every queue's runs since
        // 2026-11-09, the compute queues' since 2026-10-19: the graphics
        // queue's planning waited ~1-3 ms twice a frame at the swamp for
        // the tessellation preparation's arguments, FINDINGS.md; captures
        // and interpreter checks read them here).
        let gpu_dispatch_args = super::tune::gpu_indirect() && !super::capture::capturing() && !super::verify::enabled() && !(super::exec::enabled() && super::emucheck::wanted(self));
        // The run's signature: its packet headers (opcode and size), the
        // same when the title records the same pass again.
        let mut sig = 0xcbf2_9ce4_8422_2325u64;
        // The label waits it holds (`run_pass`): packet, label, 64-bit; those
        // a write earlier in the run meets (`compute_pass`): packets; its
        // CP writes: label, value, bytes (labels) and packet, address, bytes.
        let mut passed: Vec<(u64, u64, bool)> = Vec::new();
        let mut own_waits: Vec<u64> = Vec::new();
        let mut cwrites: Vec<(u64, u64, u8)> = Vec::new();
        let mut cp_writes: Vec<(u64, u64, u64)> = Vec::new();
        // (`tune run_events`: the graphics command processor's runs, not held ones, go across
        // GPU-only events, `RUN_EVENT_TYPES`. `ev` counts those a command came after; `pend`, the
        // first since the last command and the kinds since: the run ends before them unless a
        // command follows. After one, a command whose arguments are read on the CPU ends the
        // run: an earlier chunk may write them, unsubmitted. `seg`: commands since the last
        // event; `serial`: those of stretches shorter than `seg_min`.)
        let cross = !self.compute && self.main_gfx && self.past_wait.is_none() && cross_level() != 0;
        // (`tune run_cross`: also ACQUIRE_MEM (1), DISPATCH_INDIRECT after a crossed event (1),
        // context pushes and pops (2; `depth`: the stack's, so a pop of none ends the run).)
        let xl = if cross { super::tune::run_cross() } else { 0 };
        let xctx = xl >= 2 && super::tune::ingest_scout() == 0;
        // (`tune run_cross` 3: WRITE_DATA to memory after a pended marker, RELEASE_MEM label writes
        // and label waits met by a write earlier in the run cross too, as pended markers: the run
        // goes across them when a command follows. `pend_x3`, `x3c`: what they were, by kind.)
        let x3 = xl >= 3 && super::fe2::on() && super::tune::ingest_scout() == 0 && self.held.is_none() && !x3_tripped();
        let mut pend_x3 = [0u32; 3];
        let mut x3c = [0u32; 4];
        // (`tune rc3_mask`: which label-write idioms level 3 crosses. `rt_ev`: a DB cache or DB metadata
        // flush and invalidate event (0x2a, 0x2c) came after the last draw or dispatch, the render-target
        // change form: such idioms follow bit 4 only, the others bit 1 (WRITE_DATA) or 2 (RELEASE_MEM).)
        let rc3 = if x3 { super::tune::rc3_mask() } else { 7 };
        let mut rt_ev = false;
        let mut xc = [0u32; 5];
        let mut depth = self.ctx_stack.len() as i64;
        let mut ev = [0u32; RUN_EVENT_KINDS];
        let mut crossed = false;
        let mut pend: Option<(u64, [u32; RUN_EVENT_KINDS])> = None;
        let mut first_ev = u64::MAX;
        let (mut seg, mut serial) = (0u32, 0u32);
        let seg_min = if cross { super::par::graphics_min() as u32 } else { 0 };
        let run_end = loop {
            if c >= end || !valid(c, 4) {
                break c;
            }
            let h = f.rd(c);
            if CHECKED && !planner_packet_fits(c, end, h) {
                break c;
            }
            sig = (sig ^ h as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            match h >> 30 {
                3 => {}
                2 => {
                    c += 4;
                    continue;
                }
                _ => break c,
            }
            let count = (h >> 16) & 0x3FFF;
            if count == 0x3FFF {
                c += 4;
                continue;
            }
            if h & 1 != 0 {
                why = 0x133;
                break c;
            }
            let opc = (h >> 8) & 0xFF;
            let n = count as u64 + 1;
            let next = c + 4 * (n + 1);
            if next > end || !valid(c, 4 * (n + 1)) {
                break c;
            }
            // (Register writes, most of a run's packets, are state that no check below takes.)
            if matches!(opc, op::SET_CONTEXT_REG | op::SET_CONTEXT_REG_INDEX | op::SET_SH_REG | op::SET_SH_REG_INDEX | op::SET_UCONFIG_REG | op::SET_UCONFIG_REG_INDEX) {
                c = next;
                continue;
            }
            let at = c;
            let p = |i: u64| planner_word::<CHECKED>(f, at, n, i);
            if x3 && opc == op::EVENT_WRITE && n == 1 && matches!(p(0) & 0x3F, 0x2A | 0x2C) {
                rt_ev = true;
            }
            if is_command(opc) || self.run_multi(opc) {
                rt_ev = false;
                let after = cross && (crossed || pend.is_some());
                if after && (matches!(opc, op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI) || (opc == op::DISPATCH_INDIRECT && !(xl >= 1 && gpu_dispatch_args))) {
                    why = RUN_END_INDIRECT;
                    break c;
                }
                if after && opc == op::DISPATCH_INDIRECT && xl >= 1 {
                    xc[4] += 1;
                }
                if let Some((e_at, k)) = pend.take() {
                    for (a, b) in ev.iter_mut().zip(k) {
                        *a += b;
                    }
                    if xl >= 1 {
                        xc[0] += k[RUN_KIND_ACQ];
                        if super::tune::run_events() < 2 {
                            xc[1] += k[2];
                            xc[2] += k[1];
                        }
                    }
                    for (a, b) in x3c.iter_mut().zip(std::mem::take(&mut pend_x3)) {
                        *a += b;
                    }
                    first_ev = first_ev.min(e_at);
                    crossed = true;
                    sync = true;
                    if seg < seg_min {
                        serial += seg;
                    }
                    seg = 0;
                }
                seg += 1;
                ends.push(next);
                match opc {
                    op::DRAW_INDIRECT => args.push((draw_base + p(0) as u64, 16)),
                    op::DRAW_INDEX_INDIRECT => args.push((draw_base + p(0) as u64, 20)),
                    op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI => {
                        // Its count (from memory) and its records at their
                        // largest count.
                        if p(3) & (1 << 30) != 0 {
                            args.push((addr64(p(5), p(6)), 4));
                        }
                        let rec = if opc == op::DRAW_INDEX_INDIRECT_MULTI { 20 } else { 16 };
                        let stride = if p(7) != 0 { p(7) as u64 } else { rec };
                        let most = p(4).min(1 << 16) as u64;
                        if most > 0 {
                            args.push((draw_base + p(0) as u64, (most - 1) * stride + rec));
                        }
                    }
                    // Dispatch arguments the chunks let the GPU read
                    // (`Exec::dispatch_gpu_indirect`) need no wait here
                    // (one per run start cost queue 0x50's runs a GPU round
                    // trip of ~2.5 ms, twice per flip with parallel runs).
                    op::DISPATCH_INDIRECT if gpu_dispatch_args => {}
                    op::DISPATCH_INDIRECT => args.push((if n >= 3 { addr64(p(0), p(1)) } else { disp_base + p(0) as u64 }, 12)),
                    _ => {}
                }
                if ends.len() >= PAR_MAX {
                    why = 0x131;
                    break next;
                }
            } else if opc == op::NOP {
                if n >= 2 && p(0) == DS_MAGIC && !matches!(p(1), pop::PUSH_MARKER | pop::SET_MARKER | pop::POP_MARKER) {
                    let ctx_ok = xctx
                        && p(1) == pop::CONTEXT_STATE
                        && n >= 3
                        && match p(2) {
                            0 => true,
                            1 | 3 => {
                                depth += 1;
                                true
                            }
                            2 if depth > 0 => {
                                depth -= 1;
                                true
                            }
                            _ => false,
                        };
                    if ctx_ok {
                        xc[3] += 1;
                    } else {
                        why = 0x100 + (p(1) as usize).min(0x2F);
                        break c;
                    }
                }
            } else if opc == op::SET_BASE {
                if p(0) == 2 {
                    disp_base = addr64(p(1), p(2));
                } else {
                    draw_base = addr64(p(1), p(2));
                }
            } else if par_event(opc, self.compute) {
                sync = true;
            } else if let Some(k) = (cross && opc == op::EVENT_WRITE).then(|| run_event_kind(n, p(0))).flatten() {
                pend.get_or_insert((at, [0; RUN_EVENT_KINDS])).1[k] += 1;
            } else if xl >= 1 && opc == op::ACQUIRE_MEM && super::fe2::on() {
                pend.get_or_insert((at, [0; RUN_EVENT_KINDS])).1[RUN_KIND_ACQ] += 1;
            } else if let Some(k) = if x3 && rc3_crosses(rc3, opc, rt_ev) { self.gfx_pass(opc, n, &p, &cwrites, &cp_writes) } else { None } {
                match k {
                    // (A write that follows no pended marker, a wait the run's write does not meet: today's end.)
                    GFX_PASS_END => {
                        why = opc as usize;
                        break c;
                    }
                    COMPUTE_PASS_WRITE if pend.is_none() => {
                        why = opc as usize;
                        break c;
                    }
                    COMPUTE_PASS_WRITE => {
                        let (c0, a) = (p(0), addr64(p(1), p(2)));
                        let (no_incr, count) = ((c0 >> 16) & 1 != 0, n - 3);
                        match (count, no_incr) {
                            (1, _) => cwrites.push((a, p(3) as u64, 4)),
                            (2, false) => cwrites.push((a, p(3) as u64 | (p(4) as u64) << 32, 8)),
                            _ => cwrites.push((a, 0, 0)),
                        }
                        cp_writes.push((at, a, if no_incr { 4 } else { 4 * count }));
                        pend_x3[0] += 1;
                    }
                    GFX_PASS_LABEL => {
                        let (a, data) = (addr64(p(2) & !3, p(3)), addr64(p(4), p(5)));
                        if (p(1) >> 29) & 7 == 1 {
                            cwrites.push((a, data & 0xFFFF_FFFF, 4));
                            cp_writes.push((at, a, 4));
                        } else {
                            cwrites.push((a, data, 8));
                            cp_writes.push((at, a, 8));
                        }
                        pend_x3[1] += 1;
                    }
                    GFX_PASS_NONE => pend_x3[2] += 1,
                    _ => own_waits.push(at),
                }
                pend.get_or_insert((at, [0; RUN_EVENT_KINDS]));
            } else if let Some(k) = self.scan_pass(opc, &p) {
                if k == RUN_PASS_WAIT {
                    passed.push((at, addr64(p(1), p(2)), opc == op::WAIT_REG_MEM64));
                }
            } else if let Some(k) = self.compute_pass(opc, n, &p, &cwrites) {
                match k {
                    COMPUTE_PASS_WRITE => {
                        let (c0, a) = (p(0), addr64(p(1), p(2)));
                        let (no_incr, count) = ((c0 >> 16) & 1 != 0, n - 3);
                        match (count, no_incr) {
                            (1, _) => cwrites.push((a, p(3) as u64, 4)),
                            (2, false) => cwrites.push((a, p(3) as u64 | (p(4) as u64) << 32, 8)),
                            _ => {}
                        }
                        cp_writes.push((at, a, if no_incr { 4 } else { 4 * count }));
                    }
                    RUN_PASS_WAIT => passed.push((at, addr64(p(1), p(2)), opc == op::WAIT_REG_MEM64)),
                    _ => own_waits.push(at),
                }
            } else if !is_state(opc) {
                // EVENT_WRITE by event type (statistics: partial flushes
                // and cache events order only GPU work).
                why = if opc == op::EVENT_WRITE { 0x200 + (p(0) & 0x3F) as usize } else { opc as usize };
                break c;
            }
            c = next;
        };
        if self.scout {
            self.scan_brk = run_end;
        } else if CHECKED && from < end && c == end {
            super::native_pass::handover::bounded_lookahead(f.fence_epoch);
        }
        // (`tune run_events`: events after its last command are left to this command processor,
        // with what follows them; so are label waits passed there.)
        let mut cut = 0usize;
        let run_end = match pend {
            Some((at, _)) => {
                cut = why;
                // (The scout: these are re-tested at take too, so the scan ends where its did.)
                if self.scout {
                    self.scout_trim.extend(passed.iter().filter(|w| w.0 >= at));
                }
                passed.retain(|w| w.0 < at);
                own_waits.retain(|&w| w < at);
                cp_writes.retain(|w| w.0 < at);
                at
            }
            None => run_end,
        };
        x3c[3] = own_waits.len() as u32;
        if crossed && seg < seg_min {
            serial += seg;
        }
        if ends.len() >= 64 {
            SCAN_HINT.with(|h| h.set((ends.len().min(4096), args.len().min(4096))));
        }
        PlanScan { ends, args, passed, own_waits, cp_writes, sync, sig, why, run_end, ev, serial, first_ev, xc, x3: x3c, cut }
    }

    /// A split run's chunks (`par_plan`, `plan_ahead`) and the walks of the command stream for
    /// their start states and the run's end state (`tune past_runs`; not for a held run).
    /// `timing`: `tune cp_classes`' counters.
    #[allow(clippy::too_many_arguments)]
    fn plan_chunks(&mut self, f: &Fetched, from: u64, ends: &[u64], run_end: u64, n: usize, chunks: usize, chunk_min: usize, sig: u64, held_run: bool, timing: bool, ctx: bool) -> Option<PlanChunks> {
        self.plan_chunks_at::<false>(f, from, ends, run_end, n, chunks, chunk_min, sig, held_run, timing, None, ctx)
    }

    /// `plan_chunks` with the chunks' first commands given (`forced`: the scout's check mode
    /// walks the states at its starts) and the walk's memory reads kept for the scout (`REC`).
    #[allow(clippy::too_many_arguments)]
    fn plan_chunks_at<const REC: bool>(&mut self, f: &Fetched, from: u64, ends: &[u64], run_end: u64, n: usize, chunks: usize, chunk_min: usize, sig: u64, held_run: bool, timing: bool, forced: Option<&[usize]>, ctx: bool) -> Option<PlanChunks> {
        if f.checked { self.plan_chunks_in::<REC, true>(f, from, ends, run_end, n, chunks, chunk_min, sig, held_run, timing, forced, ctx) }
        else { self.plan_chunks_in::<REC, false>(f, from, ends, run_end, n, chunks, chunk_min, sig, held_run, timing, forced, ctx) }
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_chunks_in<const REC: bool, const CHECKED: bool>(&mut self, f: &Fetched, from: u64, ends: &[u64], run_end: u64, n: usize, chunks: usize, chunk_min: usize, sig: u64, held_run: bool, timing: bool, forced: Option<&[usize]>, ctx: bool) -> Option<PlanChunks> {
        // The main command processor's chunk first (`par::main_weight`
        // times a worker's), then equal ones for the workers' queue.
        let m = chunks - 1;
        let w = super::par::main_weight();
        // (`tune main_share`: the graphics command processor's own part at most that many
        // commands, the rest to the workers' chunks.)
        let gfx = self.main_gfx && !self.compute;
        let cap = if gfx { super::tune::main_share() as usize } else { 0 };
        // (The scout's plans are not counted as the command processor's.)
        let stats = gfx && !self.scout;
        let by_weight = main_part(n, m, w, chunk_min, 0);
        // (`tune pipe_cp` 1: no own part where the run can go past at once, `pipe_cp_why`.)
        let main_n = if super::tune::pipe_cp() != 0 && self.pipe_cp_why(held_run).is_none() { 0 } else { main_part(n, m, w, chunk_min, cap) };
        if stats {
            MAIN_SHARE[0].fetch_add(1, Ordering::Relaxed);
            MAIN_SHARE[1].fetch_add(by_weight as u64, Ordering::Relaxed);
            MAIN_SHARE[2].fetch_add(main_n as u64, Ordering::Relaxed);
            if main_n < by_weight {
                MAIN_SHARE[3].fetch_add(1, Ordering::Relaxed);
            }
        }
        let per = (n - main_n) / m;
        // At equal recording cost when the run was measured before, else at
        // equal command counts.
        let sig = (sig ^ n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let frame = super::FRAMES.load(Ordering::Relaxed);
        let costed = {
            if self.run_costs.len() > 512 && (self.run_costs_pruned != frame || !super::tune::plan_fast()) {
                self.run_costs_pruned = frame;
                self.run_costs.retain(|_, r| r.seen + 120 >= frame);
            }
            let rc = self.run_costs.entry(sig).or_insert_with(|| RunCost { costs: vec![f32::NAN; n], seen: frame });
            rc.seen = frame;
            if rc.costs.len() == n {
                // (The cost table for the workers' commands: none measured (a run not seen
                // before: its packets' signature or length changed), some, or all.)
                let region = &rc.costs[main_n..n];
                let known = region.iter().filter(|c| c.is_finite()).count();
                if stats {
                    let k = if known == 0 {
                        4
                    } else if known < region.len() {
                        5
                    } else {
                        6
                    };
                    MAIN_SHARE[k].fetch_add(1, Ordering::Relaxed);
                }
                // (`tune main_share`: with half of them measured or more, the others at a high
                // estimate, `fill_unknown_costs`, instead of an equal-count split.)
                let filled = (cap > 0 && known > 0 && known < region.len() && known * 2 >= region.len()).then(|| {
                    if stats {
                        MAIN_SHARE[7].fetch_add((region.len() - known) as u64, Ordering::Relaxed);
                    }
                    fill_unknown_costs(&rc.costs, main_n, n)
                });
                let costs: &[f32] = filled.as_deref().unwrap_or(rc.costs.as_slice());
                cost_firsts(costs, main_n, n, m, chunk_min).map(|fs| {
                    // (The flight recorder's longest chunk against its plan.)
                    let expect = if super::flightrec::on() { chunk_cost_sums(costs, &fs, n) } else { Vec::new() };
                    (fs, expect)
                })
            } else {
                if stats {
                    MAIN_SHARE[4].fetch_add(1, Ordering::Relaxed);
                }
                None
            }
        };
        if costed.is_some() && !self.scout {
            PAR_COSTED.fetch_add(1, Ordering::Relaxed);
        }
        let (costed, expect) = match costed {
            Some((fs, e)) => (Some(fs), e),
            None => (None, Vec::new()),
        };
        let firsts: Vec<usize> = match forced {
            Some(fs) => fs.to_vec(),
            None => costed.unwrap_or_else(|| (0..m).map(|i| main_n + i * per).collect()),
        };
        let expect = if forced.is_some() { Vec::new() } else { expect };
        let starts: Vec<u64> = firsts.iter().map(|&i| if i == 0 { from } else { ends[i - 1] }).collect();
        // The state at each chunk's start.
        let mut st = self.chunk_state();
        let mut states: Vec<Box<ChunkState>> = Vec::with_capacity(starts.len());
        let mut c = from;
        // (`tune plan_check`: the same a register at a time.)
        let mut check = super::tune::plan_check().then(|| self.chunk_state());
        // (`tune run_cross` 2: the run holds context pushes and pops: the stack at each start.)
        let mut stack: Vec<ContextState> = if ctx { self.ctx_stack.clone() } else { Vec::new() };
        let mut cstack = if ctx && check.is_some() { stack.clone() } else { Vec::new() };
        for &s in &starts {
            while c < s {
                let h = f.rd(c);
                if CHECKED && (h >> 30 == 0 || !planner_packet_fits(c, s, h)) {
                    return None;
                }
                if h >> 30 == 2 {
                    c += 4;
                    continue;
                }
                let count = (h >> 16) & 0x3FFF;
                if count == 0x3FFF {
                    c += 4;
                    continue;
                }
                let n = count as u64 + 1;
                let at = c;
                let opc = (h >> 8) & 0xFF;
                if ctx && opc == op::NOP && n >= 3 && f.rd(at + 4) == DS_MAGIC && f.rd(at + 8) == pop::CONTEXT_STATE {
                    let o = f.rd(at + 12);
                    walk_ctx_op(&mut st, &mut stack, o);
                    if let Some(c) = check.as_mut() {
                        walk_ctx_op(c, &mut cstack, o);
                    }
                }
                // Register ranges in one copy (most of a run's packets).
                let regs = match opc {
                    op::SET_CONTEXT_REG | op::SET_CONTEXT_REG_INDEX => Some((Space::Ctx, CTX_DWORDS)),
                    op::SET_SH_REG | op::SET_SH_REG_INDEX => Some((Space::Sh, SH_DWORDS)),
                    op::SET_UCONFIG_REG | op::SET_UCONFIG_REG_INDEX => Some((Space::Uc, UC_DWORDS)),
                    _ => None,
                };
                match regs {
                    Some((space, cap)) if n >= 2 => {
                        put_regs(&mut st.regs, space, cap, (f.rd(at + 4) & 0xFFFF) as usize, f, at + 8, (n - 1) as usize);
                    }
                    _ if timing && matches!(opc, op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI) => {
                        let t = Instant::now();
                        Self::apply_state::<REC>(&mut st, opc, n, &|i: u64| planner_word::<CHECKED>(f, at, n, i));
                        PLAN_WALK[1].fetch_add(1, Ordering::Relaxed);
                        PLAN_WALK[2].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    // (Draws, dispatches, NOPs and events change no chunk state.)
                    _ if Self::acts_on_state(opc) => Self::apply_state::<REC>(&mut st, opc, n, &|i: u64| planner_word::<CHECKED>(f, at, n, i)),
                    _ => {}
                }
                if timing {
                    PLAN_WALK[0].fetch_add(1, Ordering::Relaxed);
                }
                if let Some(st2) = check.as_mut() {
                    Self::apply_state::<REC>(st2, opc, n, &|i: u64| planner_word::<CHECKED>(f, at, n, i));
                }
                c += 4 * (n + 1);
            }
            if ctx {
                st.stack = Some(stack.clone());
            }
            if let Some(st2) = check.as_mut() {
                if ctx {
                    st2.stack = Some(cstack.clone());
                }
                plan_check_states(&st, st2, s);
            }
            if timing {
                let tc = Instant::now();
                states.push(Box::new(st.clone()));
                PLAN_CLONE_NS.fetch_add(tc.elapsed().as_nanos() as u64, Ordering::Relaxed);
            } else {
                states.push(Box::new(st.clone()));
            }
        }
        // The state at the run's end (`tune past_runs`: the graphics command
        // processor goes on from there before collecting the chunks).
        let mut end_unknown: Vec<u32> = Vec::new();
        let end_state = if super::tune::past_runs() && self.main_gfx && !held_run {
            let tc = timing.then(Instant::now);
            let mut st = st.clone();
            let mut stack = stack.clone();
            if let Some(tc) = tc {
                PLAN_CLONE_NS.fetch_add(tc.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            let mut c = c;
            while c < run_end {
                let h = f.rd(c);
                if CHECKED && (h >> 30 == 0 || !planner_packet_fits(c, run_end, h)) {
                    return None;
                }
                if h >> 30 == 2 {
                    c += 4;
                    continue;
                }
                let count = (h >> 16) & 0x3FFF;
                if count == 0x3FFF {
                    c += 4;
                    continue;
                }
                let n = count as u64 + 1;
                let at = c;
                let opc = (h >> 8) & 0xFF;
                let p = |i: u64| planner_word::<CHECKED>(f, at, n, i);
                if ctx && opc == op::NOP && n >= 3 && p(0) == DS_MAGIC && p(1) == pop::CONTEXT_STATE {
                    walk_ctx_op(&mut st, &mut stack, p(2));
                }
                if matches!(opc, op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT) {
                    let (vtx_loc, inst_loc) = (p(1) & 0xFFFF, p(1) >> 16);
                    let inst_loc = if inst_loc != 0 {
                        inst_loc
                    } else {
                        let r = ScanRegs { sh: &st.regs.sh, ctx: &st.regs.ctx };
                        crate::hle::libs::agc::instance_offset_slot(super::shaders::ngg_addr_of(&r)).map_or(0, |s| 0x8C + s)
                    };
                    for r in [vtx_loc, inst_loc] {
                        if r != 0 && !end_unknown.contains(&r) {
                            end_unknown.push(r);
                        }
                    }
                }
                if matches!(opc, op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI) {
                    let (vtx_loc, inst_loc, id_loc) = (p(1) & 0xFFFF, p(2) & 0xFFFF, p(3) & 0xFFFF);
                    let inst_loc = if inst_loc != 0 {
                        inst_loc
                    } else {
                        let r = ScanRegs { sh: &st.regs.sh, ctx: &st.regs.ctx };
                        crate::hle::libs::agc::instance_offset_slot(super::shaders::ngg_addr_of(&r)).map_or(0, |s| 0x8C + s)
                    };
                    for r in [vtx_loc, inst_loc, if p(3) & (1 << 31) != 0 { id_loc } else { 0 }] {
                        if r != 0 && !end_unknown.contains(&r) {
                            end_unknown.push(r);
                        }
                    }
                }
                Self::apply_state::<REC>(&mut st, opc, n, &p);
                c += 4 * (n + 1);
            }
            if ctx {
                st.stack = Some(stack);
            }
            Some(st)
        } else { None };
        Some(PlanChunks { main_n, firsts, starts, states, end_state, end_unknown, sig, expect })
    }

    /// The stop "next run" of a stretch recorded past a run: the next run planned now, before
    /// the run before it is collected (`past_settle` waits for its chunks), as `par_plan`
    /// would plan it then: its scan, its split and its chunks' start states, which read only
    /// the command stream and this command processor's state (exact: a check mode made each
    /// plan again after the collect, 41,473 runs at the heavy Castlewall view, the same chunk
    /// starts and states in all; FINDINGS.md 2026-11-18). What depends on the run before
    /// being collected (label waits' effects on the view, fast clears, homes, indirect
    /// arguments' reads, the batch before the run, the workers) stays in `par_plan`. Returns
    /// whether the run splits (the main graphics command processor's rule).
    fn plan_ahead(&mut self, f: &Fetched, from: u64, end: u64) -> bool {
        let t = Instant::now();
        let ph = self.main_gfx && super::flightrec::phases() != 0;
        if ph {
            super::flightrec::phase(super::flightrec::PH_PLAN);
        }
        self.pre_plan = None;
        // The scout's plan of this run (`tune ingest_scout`): mode 2 uses it; modes 1 and 3 plan as
        // always and compare with it.
        let mode = super::tune::ingest_scout();
        let mut cen: Option<Box<ScoutPlan>> = None;
        let mut kept: Option<Box<ScoutCheck>> = None;
        let mut scan_in: Option<PlanScan> = None;
        if mode != 0 && self.main_gfx && !self.compute {
            self.scout_keep = None;
            if let Some(p) = self.scout_find(f, from, end, false, false) {
                if mode == 2 {
                    let ScoutPlan { scan, chunks, start, check, .. } = *p;
                    match (chunks, start) {
                        (Some(chunks), Some(start)) => {
                            self.scout_look_done(true);
                            self.pre_plan = Some(Box::new(PrePlan { from, end, buf: self.cur_buf, sub: self.sub_index, start, scan, chunks, scout: Some(check) }));
                            super::scout::count(super::scout::C_USED);
                            PLAN_AHEAD[0].fetch_add(1, Ordering::Relaxed);
                            PLAN_AHEAD[3].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                            return true;
                        }
                        _ => {
                            scan_in = Some(scan);
                            kept = Some(check);
                        }
                    }
                } else {
                    cen = Some(p);
                }
            }
        }
        let t_own = cen.is_some().then(Instant::now);
        let scan = match scan_in {
            Some(scan) => {
                super::scout::count(super::scout::C_USED);
                scan
            }
            None => self.plan_scan(f, from, end),
        };
        if let Some(p) = &cen {
            super::scout::cp_ns(super::scout::NS_REPLACEABLE, t_own.map_or(Duration::ZERO, |t| t.elapsed()));
            if self.scout_cmp_scan(p, &scan) {
                cen = None;
            }
        }
        let n = scan.ends.len();
        let par_min = super::par::graphics_min();
        let chunk_min = (par_min / 3).clamp(16, PAR_CHUNK_MIN);
        let chunks = ((super::par::workers() + 1) * super::par::split()).min(n / chunk_min);
        self.scout_look_done(!(n < par_min || chunks < 2));
        if n < par_min || chunks < 2 {
            self.par_skip = (end, scan.run_end);
            self.par_skip_n = n;
            self.par_skip_why = scan.why;
            if ph {
                super::flightrec::count(super::flightrec::C_LEFT);
            }
            // (Kept for `par_plan`, which scans this run next.)
            if let Some(check) = kept {
                self.scout_keep = Some(Box::new(ScoutKeep { from, end, buf: self.cur_buf, sub: self.sub_index, scan, check }));
            }
            return false;
        }
        let start = self.chunk_state();
        let nchunks = chunks;
        let t_own = cen.is_some().then(Instant::now);
        let Some(chunks) = self.plan_chunks(f, from, &scan.ends, scan.run_end, n, nchunks, chunk_min, scan.sig, false, false, scan.xc[3] > 0) else {
            return false;
        };
        if let Some(p) = &cen {
            super::scout::cp_ns(super::scout::NS_REPLACEABLE, t_own.map_or(Duration::ZERO, |t| t.elapsed()));
            self.scout_cmp_chunks(p, &chunks, f, from, &scan.ends, scan.run_end, n, nchunks, chunk_min, scan.sig);
        }
        self.pre_plan = Some(Box::new(PrePlan { from, end, buf: self.cur_buf, sub: self.sub_index, start, scan, chunks, scout: None }));
        PLAN_AHEAD[0].fetch_add(1, Ordering::Relaxed);
        PLAN_AHEAD[3].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        true
    }

    /// The plan made ahead for the run at `from` (`plan_ahead`) if it is this run's: in the
    /// same command buffer and submission, not held, from the same state.
    fn take_pre_plan(&mut self, f: &Fetched, from: u64, end: u64, held_run: bool) -> Option<Box<PrePlan>> {
        let p = self.pre_plan.take()?;
        if p.from == from && p.end == end && p.buf == self.cur_buf && p.sub == self.sub_index && !held_run
            && (!f.checked || from <= p.scan.run_end && p.scan.run_end <= end
                && p.chunks.starts.iter().all(|&at| from <= at && at < p.scan.run_end))
        {
            let cur = self.chunk_state();
            if chunk_states_equal(&p.start, &cur, &[]) {
                // (The scout's plan: its end wait again, at its use. Released since the take at
                // `plan_ahead`, the command processor's own scan would make a longer run.)
                match &p.scout {
                    Some(chk) if !self.scout_end_wait_fails(f, chk) => super::scout::note_rej(super::scout::R_ENDWAIT_USE, chk.spec),
                    _ => {
                        PLAN_AHEAD[1].fetch_add(1, Ordering::Relaxed);
                        return Some(p);
                    }
                }
            } else if let Some(chk) = &p.scout {
                // (The scout's plan from another state: counted by it, and whether only SGPRs an
                // indirect draw set differ.)
                super::scout::note_state_reject(chk.spec, chunk_states_equal(&p.start, &cur, &chk.unknown));
            }
        }
        PLAN_AHEAD[2].fetch_add(1, Ordering::Relaxed);
        None
    }

    /// `tune pipe_cp` 1: why a graphics run keeps its own part (None: none, it goes past at its first
    /// collect, `past_ok`, with its end state walked at any `run_cross`). Not the scout's plan, not a
    /// held run or one planned for a gated stretch, `past_runs` on, nothing waiting on a label.
    fn pipe_cp_why(&self, held_run: bool) -> Option<&'static str> {
        if !self.main_gfx || self.compute {
            Some("not the graphics CP")
        } else if self.scout {
            Some("scout")
        } else if super::tune::ingest_scout() != 0 {
            Some("ingest_scout")
        } else if held_run {
            Some("held run")
        } else if self.gating != 0 {
            Some("gated")
        } else if !super::tune::past_runs() {
            Some("past_runs off")
        } else if self.past_wait.is_some() {
            Some("past wait")
        } else if super::capture::capturing() {
            Some("capturing")
        } else {
            None
        }
    }

    /// `tune pipe_cp`'s census: every refusal of `pipe_not` that holds, counted (no behaviour).
    fn pipe_not_census(&self) {
        let Some(p) = self.pre_plan.as_deref() else { return };
        let n = |w: &'static str| super::par::note_pipe_all(w);
        if !self.main_gfx || self.compute {
            n("not the graphics CP");
        }
        if !p.scan.args.is_empty() {
            n("indirect arguments");
        }
        if !p.scan.passed.is_empty() {
            n("label waits held");
        }
        if !p.scan.own_waits.is_empty() || !p.scan.cp_writes.is_empty() {
            n("CP writes or own waits");
        }
        if p.scan.x3.iter().any(|&k| k > 0) {
            n("level 3 markers");
        }
        if p.scan.ev.iter().any(|&k| k > 0) {
            n("events crossed");
        }
        if super::images::any_pending() {
            n("image notes pending");
        }
        if super::homes::any_watched() {
            n("homes watched");
        }
        if self.held.as_ref().is_none_or(|h| h.stop.is_some()) || self.past_wait.is_some() {
            n("stretch stopped");
        }
        if self.exec.as_ref().is_none_or(|e| e.stopped) {
            n("executor stopped");
        }
        if super::capture::capturing() {
            n("capturing");
        }
        if p.chunks.main_n == 0 {
            n("no own part (pipe_cp)");
        }
    }

    /// Why the run planned ahead at a stop "next run" (`plan_ahead`) is not pipelined (`tune
    /// pipe_runs`; None: it may be). What `par_plan` does for a run only once the run before it
    /// was collected must be empty: indirect arguments read (`sync_reads`), label waits it holds,
    /// CP writes and own waits, fast clears and reloads pending, homes watched; and the stretch
    /// must still be recording (no stop, its executor not stopped), not capturing.
    fn pipe_not(&self) -> Option<&'static str> {
        let Some(p) = self.pre_plan.as_deref() else { return Some("no plan ahead") };
        Some(if !self.main_gfx || self.compute {
            "not the graphics CP"
        } else if !p.scan.args.is_empty() {
            "indirect arguments"
        } else if !p.scan.passed.is_empty() {
            "label waits held"
        } else if !p.scan.own_waits.is_empty() || !p.scan.cp_writes.is_empty() {
            "CP writes or own waits"
        } else if p.scan.x3.iter().any(|&k| k > 0) {
            // (`tune run_cross` 3: release labels and writes held in its chunks.)
            "level 3 markers"
        } else if p.scan.ev.iter().any(|&k| k > 0) {
            // (`tune run_events`: a gated run's chunks are not checked against its earlier parts'
            // GPU writes, `par::RunWrites`; it is planned after the settle, across them, instead.)
            "events crossed"
        } else if super::images::any_pending() {
            "image notes pending"
        } else if super::homes::any_watched() {
            "homes watched"
        } else if self.held.as_ref().is_none_or(|h| h.stop.is_some()) || self.past_wait.is_some() {
            "stretch stopped"
        } else if self.exec.as_ref().is_none_or(|e| e.stopped) {
            "executor stopped"
        } else if super::capture::capturing() {
            "capturing"
        } else if p.chunks.main_n == 0 {
            // (`tune pipe_cp` 1: it has no own part, the stretch goes past it at once; not gated.)
            "no own part (pipe_cp)"
        } else {
            return None;
        })
    }

    /// A pipelined next run's chunks wait for a turn that has not come (`ParRun::gated`): they
    /// hold their workers' command processors, so `par::Worker::with_cp` must not run now.
    fn gated_waiting(&self) -> bool {
        self.par.as_ref().is_some_and(|p| p.gated && p.next == 0)
    }

    /// Splits the synchronization-free run that starts with the command at
    /// `from` into chunks when it is long enough: the first stays here, the
    /// others go to the workers' queue now (`gpu::par`).
    fn par_plan(&mut self, f: &Fetched, from: u64, end: u64) {
        // (The scout's plan of the run before never outlives its call.)
        self.scout_cur = None;
        if self.compute && super::tune::cp_classes() && self.name.strip_prefix("gpu-acb").and_then(|h| u64::from_str_radix(h.trim_start_matches("0x"), 16).ok()) == Some(super::tune::cp_classes_acb()) {
            self.handshake_census(f, from, end);
        }
        // (Profile: `tune cp_classes`, `PLAN_PHASES`.)
        let mut lap = PlanLaps(super::tune::cp_classes().then(Instant::now));
        // (`tune cp_phases`: the flight recorder's split of the graphics CP's time.)
        let ph = self.main_gfx && super::flightrec::phases() != 0;
        if ph {
            super::flightrec::phase(super::flightrec::PH_PLAN);
        }
        let k = if self.compute { compute_workers() } else { super::par::workers() };
        // A pipelined next run (`tune pipe_runs` 1 and 3, the stop "next run"): planned while the
        // stretch past the run before it is held and that run's chunks may still record; what
        // needs that run collected is empty here (`pipe_not`) or not done, its chunks record
        // gated (`par::Run::gated`).
        let gating = self.gating;
        // Inside a stretch past a label wait (`held_runs_ok`): a held run (`par::Run::held`).
        let held_run = self.held.is_some() && gating == 0;
        // (`tune pipe_runs`: the run planned at the stop "next run" just settled, if this one.)
        let pipe_next = self.pipe_next.take().filter(|p| gating == 0 && !held_run && p.from == from && p.buf == self.cur_buf && p.sub == self.sub_index);
        // A plan made ahead at the stop "next run" (`plan_ahead`), taken when it is this run's.
        // (`tune ingest_scout`: the scout's plan of it: mode 2 takes it, modes 1 and 3 compare, `cen`.)
        let mut cen: Option<Box<ScoutPlan>> = None;
        let (scan, mut ahead) = match self.take_pre_plan(f, from, end, held_run) {
            Some(p) => {
                let p = *p;
                self.scout_cur = p.scout;
                (p.scan, Some(p.chunks))
            }
            // (Pipelined only as planned ahead, the plan `pipe_not` looked at.)
            None if gating != 0 => return,
            None if super::tune::ingest_scout() != 0 && self.main_gfx && !self.compute => self.scout_scan(f, from, end, held_run, &mut cen),
            None => (self.plan_scan(f, from, end), None),
        };
        let PlanScan { ends, mut args, passed, own_waits, cp_writes, sync, sig, why, run_end, ev, serial, first_ev, xc, x3, cut } = scan;
        if f.checked && (run_end > end || ends.iter().any(|&at| at > run_end)) { return; }
        let x3_any = x3.iter().any(|&k| k > 0);
        let n = ends.len();
        let dumping = self.main_gfx && !self.compute && DUMP_STATE.load(Ordering::Relaxed) == 2;
        if cut != 0 && self.main_gfx && !self.compute && !self.scout {
            *RC_CUT.lock().get_or_insert_with(HashMap::new).entry(cut).or_insert(0) += 1;
        }
        if dumping {
            dump_push_line(self.sub_index, self.cur_buf, format!("RUN from {:#x} (+{:#x}) to {:#x}: {n} commands, scan ended by {} ({why:#x}), cut back to a pended event: {}", from, from.wrapping_sub(f.base), run_end, why_name(why), if cut != 0 { "yes" } else { "no" }));
        }
        super::par::note_run(n, why, self.compute);
        // (`tune run_events`: its events counted once it is split, below.)
        let ev_n: u32 = ev.iter().sum();
        if gating != 0 && ev_n > 0 {
            // (Never: `pipe_not` keeps a run across events from being pipelined.)
            debug_assert!(false, "a gated run across events");
            return;
        }
        if ev_n > 0 {
            RUN_EVENTS[0].fetch_add(1, Ordering::Relaxed);
        }
        if why == RUN_END_INDIRECT {
            RUN_EVENTS[3].fetch_add(1, Ordering::Relaxed);
        }
        let par_min = if self.compute { (super::tune::par_min_compute() as usize).max(super::par::floor()) } else { super::par::graphics_min() };
        let chunk_min = (par_min / 3).clamp(16, PAR_CHUNK_MIN);
        let chunks = ((k + 1) * super::par::split()).min(n / chunk_min);
        // (A held run's parts within its stretch's share: `fe2::RUN_CHUNKS`.)
        let chunks = if held_run { chunks.min((super::fe2::RUN_CHUNKS as usize).saturating_sub(self.past_wait.as_deref().map_or(0, |w| w.part as usize) + 2)) } else { chunks };
        if self.scout_look.is_some() {
            self.scout_look_done(!(n < par_min || chunks < 2 || (held_run && n < super::tune::held_min())));
        }
        if n < par_min || chunks < 2 || (held_run && n < super::tune::held_min()) {
            // Not again before execution passes this run's end.
            self.par_skip = (end, run_end);
            self.par_skip_n = n;
            self.par_skip_why = why;
            if dumping {
                dump_push_line(self.sub_index, self.cur_buf, format!("RUN serial (commands {n}, chunks {chunks}, min {par_min})"));
            }
            if ph {
                super::flightrec::count(super::flightrec::C_LEFT);
            }
            if self.main_gfx && super::tune::cp_classes() {
                self.run_watch = Some((run_end, super::precache::epoch() as u32, Instant::now()));
                RUN_EPOCHS[0].fetch_add(1, Ordering::Relaxed);
            }
            lap.mark(0);
            PLAN_PHASES[1].fetch_add(1, Ordering::Relaxed);
            return;
        }
        // Held: not planned where planning would stop the stretch (it is recorded by this
        // command processor alone, as before, until its own stop): fast clears pending (a run
        // applies them at its start), indirect arguments its held work writes or that its
        // label's writer wrote before (`past_conflicts_hit`).
        if held_run {
            let a = self.past_wait.as_deref().map_or(0, |w| w.a);
            let skip = super::images::with(|im| !im.pending_clear_keys().is_empty())
                || (!args.is_empty() && (past_conflicts_hit(a, &args) || self.exec.as_ref().is_some_and(|e| e.held_writes_now().overlaps_any(&args))));
            if skip {
                self.par_skip = (end, run_end);
                self.par_skip_n = n;
                // (Serial commands by why: not split for its held work, as not planned.)
                self.par_skip_why = usize::MAX;
                if dumping {
                    dump_push_line(self.sub_index, self.cur_buf, "RUN serial (held run skipped)".into());
                }
                if ph {
                    super::flightrec::count(super::flightrec::C_LEFT);
                }
                HELD_RUNS[10].fetch_add(1, Ordering::Relaxed);
                return;
            }
            // Its own fast clears whose values are known are applied now, before the run (as
            // the pending ones are at a run's start, below: its workers would stop at their
            // images' first uses).
            if let Some(e) = self.exec.as_mut() {
                let n = e.resolve_own_held_clears();
                HELD_RUNS[12].fetch_add(n as u64, Ordering::Relaxed);
            }
        }
        // Pipelined: the stretch's own fast clears whose values are known are applied before the
        // run, as for a held run (its chunks stop on images the held work before them notes).
        if gating != 0 {
            if let Some(e) = self.exec.as_mut() {
                e.resolve_own_held_clears();
            }
        }
        lap.mark(2);
        // The label waits the run holds take their effect on this queue's
        // view now, as each would when reached (`end_copy_scope_after_wait`):
        // the run's commands before one are checked as of a view no older
        // than theirs, and those after it see what the CPU wrote before the
        // label. In the main command processor's own chunk it passes again.
        for &(pk, a, wide) in &passed {
            self.last_wait_kind = b'I';
            self.last_wait_gpu = false;
            self.end_copy_scope_after_wait(a, wide);
            // (Held: read now, checked when the stretch settles, as `held_wait` notes it.)
            if held_run {
                if let Some(e) = self.exec.as_mut() {
                    e.note_held_reads(&[(a, if wide { 8 } else { 4 })], 3);
                }
                if self.past_wait.is_some() {
                    let w = |i: u64| f.rd(pk + 4 * (1 + i));
                    let (reference, mask) = if wide { (addr64(w(3), w(4)), addr64(w(5), w(6))) } else { (w(3) as u64, w(4) as u64) };
                    self.held_polls.push((a, wide, w(0) & 7, mask, reference));
                }
            }
            RUN_PASSED[1].fetch_add(1, Ordering::Relaxed);
        }
        // Pending fast clears are applied now (a worker cannot apply one at
        // the image's first use in program order, so each stopped its chunk:
        // ~4 times per frame in the courtyard). The run's start is a
        // synchronization point; the clear lands before every use in it.
        // (Pipelined: none were pending when it was allowed, `pipe_not`; those the run before
        // notes meanwhile drop the chunks using them at their turn, `par::gate_drop`.)
        let clears = if gating != 0 { Vec::new() } else { super::images::with(|im| im.pending_clear_keys()) };
        if !clears.is_empty() {
            if let Some(e) = self.exec.as_mut() {
                e.resolve_fast_clears(&clears);
            }
        }
        // Indirect arguments are read when the chunks run: GPU work still
        // writing them completes first.
        if gating == 0 && super::homes::any_watched() {
            if let Some(e) = self.exec.as_mut() {
                e.evict_watched_homes();
            }
        }
        // (`tune run_cross` 3's census: the indirect arguments read now that a label write of the run
        // crossed writes; nothing checks them.)
        if !args.is_empty() && !cp_writes.is_empty() && !held_run && gating == 0 && self.main_gfx && !self.compute && super::tune::run_cross() >= 3 {
            for &(a, n) in &args {
                if cp_writes.iter().any(|w| a < w.1 + w.2 && w.1 < a + n) {
                    super::exec::L3_READS[super::exec::L3_PLAN][1].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        if !args.is_empty() && !super::tune::plan_fast() {
            args.sort_unstable();
            let mut merged: Vec<(u64, u64)> = Vec::new();
            for (a, n) in args {
                match merged.last_mut() {
                    Some(m) if a <= m.0 + m.1 + 4096 => m.1 = m.1.max(a + n - m.0),
                    _ => merged.push((a, n)),
                }
            }
            self.sync_reads_ind(&merged, IAS_RUN);
        } else if !args.is_empty() {
            // The records come from a few arrays, interleaved (sorting
            // thousands per run was ~13% of the graphics CP's busy time at
            // a vista): each extends the open range it continues (one per
            // array), then the few ranges left are sorted and merged; the
            // same ranges as sorting them all (gaps of up to 4 KiB closed).
            let mut open: Vec<(u64, u64)> = Vec::new();
            for (a, n) in args {
                let e = a + n;
                match open.iter_mut().rev().take(8).find(|r| a <= r.1 + 4096 && e + 4096 >= r.0) {
                    Some(r) => {
                        r.0 = r.0.min(a);
                        r.1 = r.1.max(e);
                    }
                    None => open.push((a, e)),
                }
            }
            open.sort_unstable();
            let mut merged: Vec<(u64, u64)> = Vec::new();
            for (a, e) in open {
                match merged.last_mut() {
                    Some(m) if a <= m.0 + m.1 + 4096 => m.1 = m.1.max(e - m.0),
                    _ => merged.push((a, e - a)),
                }
            }
            self.sync_reads_ind(&merged, IAS_RUN);
        }
        lap.mark(3);
        // (Held: a fast clear or a read of its own held work stopped the stretch here; it
        // settles before the command, `run`.)
        if held_run && (self.exec.as_ref().is_some_and(|e| e.stopped) || self.held.as_ref().is_some_and(|h| h.stop.is_some())) {
            HELD_RUNS[11].fetch_add(1, Ordering::Relaxed);
            return;
        }
        // (Pipelined: the stretch stopped meanwhile; it settles at the stop "next run" as before.)
        if gating != 0 && (self.exec.as_ref().is_none_or(|e| e.stopped) || self.held.as_ref().is_none_or(|h| h.stop.is_some())) {
            return;
        }
        // (The scout's plan: what its chunk walk read is read again, after the arguments' sync;
        // a word that changed: the chunks are planned now.)
        if let Some(chk) = self.scout_cur.take() {
            if ahead.is_some() && !self.scout_reads_hold(&chk) {
                ahead = None;
            }
        }
        // The chunks: planned ahead, else now.
        let pc = match ahead {
            Some(pc) => pc,
            None => {
                let t_own = cen.is_some().then(Instant::now);
                let Some(pc) = self.plan_chunks(f, from, &ends, run_end, n, chunks, chunk_min, sig, held_run, lap.0.is_some(), xc[3] > 0) else {
                    return;
                };
                if let Some(p) = &cen {
                    super::scout::cp_ns(super::scout::NS_REPLACEABLE, t_own.map_or(Duration::ZERO, |t| t.elapsed()));
                    self.scout_cmp_chunks(p, &pc, f, from, &ends, run_end, n, chunks, chunk_min, sig);
                }
                pc
            }
        };
        let PlanChunks { main_n, firsts, starts, states, end_state, end_unknown, sig, expect } = pc;
        if super::tune::pipe_cp() != 0 && self.main_gfx && !self.compute {
            let c = &super::par::PIPE_CP;
            c[0].fetch_add(1, Ordering::Relaxed);
            if main_n == 0 {
                c[1].fetch_add(1, Ordering::Relaxed);
            } else {
                match self.pipe_cp_why(held_run) {
                    Some("held run") => c[4].fetch_add(1, Ordering::Relaxed),
                    Some("scout" | "ingest_scout") => c[5].fetch_add(1, Ordering::Relaxed),
                    _ => c[6].fetch_add(1, Ordering::Relaxed),
                };
            }
        }
        lap.mark(4);
        // (`tune chunk_steal`: the graphics queue's runs, not held, gated or across events, go to
        // every worker: those without a chunk wait in the run as idle recorders, `par::Splitter`.)
        let steal = if self.main_gfx && !self.compute && !held_run && gating == 0 && ev_n == 0 && !x3_any { super::tune::chunk_steal() } else { 0 };
        let give = if steal != 0 { k } else { k.min(starts.len()) };
        let mut workers = Vec::new();
        for i in 0..give {
            match self.par_pool.worker(i, &self.name, self.compute) {
                Some(w) => workers.push(w),
                None => break,
            }
        }
        if workers.is_empty() {
            return;
        }
        self.drop_ahead();
        // What this queue's batch being recorded writes: the workers cannot
        // see it unsubmitted, so a batch with writes is submitted before
        // they start and they wait for it like for any submitted work (the
        // run handed over first measured level: 2026-10-17, 2026-11-03).
        // (Held: nothing is submitted before the stretch settles; the workers stop on reading
        // what its held work writes, `par::Run::held_writes`.)
        // (Pipelined the same: the stretch is held, its writes stop the chunks, `held_writes`.)
        let main_writes = if held_run || gating != 0 { Default::default() } else { self.exec.as_ref().map(|e| e.unsubmitted_writes()).unwrap_or_default() };
        if lap.0.is_some() && !main_writes.is_empty() {
            // (Profile: how much of them the forwarded copies cover.)
            let ranges: Vec<(u64, u64)> = main_writes.iter().collect();
            let left = super::forward::uncovered(&ranges);
            PLAN_MAIN_WRITES[0].fetch_add(1, Ordering::Relaxed);
            PLAN_MAIN_WRITES[1].fetch_add(left.as_ref().is_some_and(|v| v.is_empty()) as u64, Ordering::Relaxed);
            PLAN_MAIN_WRITES[2].fetch_add(ranges.len() as u64, Ordering::Relaxed);
            PLAN_MAIN_WRITES[3].fetch_add(left.map_or(ranges.len(), |v| v.len()) as u64, Ordering::Relaxed);
        }
        lap.mark(7);
        if !main_writes.is_empty() {
            // (A batch with no command that writes only labels and stamps goes
            // on as this command processor's own part of the run: a batch,
            // its submission and a batch start less; since 2026-11-07 night:
            // the vista x1.006, Doran x1.008, FINDINGS.md.)
            if self.main_gfx && !self.compute && self.exec.as_ref().is_some_and(|e| e.only_effect_writes()) {
                PRE_RUN_KEPT.fetch_add(1, Ordering::Relaxed);
            } else {
                self.submit_gpu("parallel run");
            }
        }
        lap.mark(8);
        let queue = states.into_iter().enumerate().map(|(i, st)| (st, starts[i], if i + 1 < starts.len() { starts[i + 1] } else { run_end })).collect();
        let mut run = super::par::Run::new(queue);
        run.handover_bounds = f.checked;
        if f.checked && run_end == end {
            super::native_pass::handover::split_chunk_plan(f.fence_epoch);
        }
        if obs::enabled(obs::group::LOWER) {
            run.observe_origin = obs::lower::Origin::current().map(obs::lower::Origin::for_share);
        }
        run.native_origin = super::native_pass::span::current_origin();
        // par_plan bounds every chunk by this fetch's command buffer end.
        run.packet_origin = super::native_pass::packet::current_origin();
        let c3_handoff = run.packet_origin.as_ref().and_then(super::native_pass::packet::WorkerCapture::c3_handoff);
        run.firsts = firsts;
        run.n = n;
        run.timed = true;
        run.expect = expect.into_boxed_slice();
        let mut approved: Vec<u64> = passed.iter().map(|w| w.0).chain(own_waits.iter().copied()).collect();
        approved.sort_unstable();
        run.passed_waits = std::sync::Arc::from(approved);
        // Publish before any worker receives the run, including the chunks
        // that can record before the chunk containing the wait.
        use super::native_pass::clip::stamp::pw;
        let stamp_epoch = pw::active_epoch();
        if stamp_epoch != 0 {
            let complete = pw::sealed_parallel_prefix(stamp_epoch, run.id, from..run_end, &run.passed_waits);
            pw::publish_run(stamp_epoch, &mut self.stamp_timeline, run.id, from..run_end, &run.passed_waits, complete);
        }
        // (`tune run_cross` 3: its workers perform the run's CP writes and release labels, and pass
        // the waits the run's writes meet by order.)
        if x3_any {
            let mut own = own_waits;
            own.sort_unstable();
            run.x3_own = Some(std::sync::Arc::from(own));
            // (`tune rc3_label`: how the run's crossed label writes are done; a run with none keeps 0.)
            if !cp_writes.is_empty() {
                run.label = match super::tune::rc3_label() {
                    3 => 3,
                    4 => 4,
                    v => v.min(2) as u8,
                };
            }
        }
        run.cp_writes = std::sync::Arc::from(cp_writes);
        if held_run {
            if let (Some(e), Some(w)) = (self.exec.as_ref(), self.past_wait.as_deref_mut()) {
                // (The stretch's parts share front end 2's uploads from its first held run on,
                // `Exec::fe2_share`: what it uploaded so far is its part's.)
                if !w.sharing {
                    e.claim_held_uploads(w.share, w.part);
                    w.sharing = true;
                }
                run.held = true;
                run.id = w.share;
                run.part_base = w.part;
                run.held_writes = Arc::new(e.held_writes_now());
                run.held_keys = Arc::new(e.held_note_keys());
                w.runs += 1;
            }
            let (share, part) = self.past_wait.as_deref().map_or((0, 0), |w| (w.share, w.part));
            self.fe2_set_run(share, part as usize);
            HELD_RUNS[0].fetch_add(1, Ordering::Relaxed);
            HELD_RUNS[1].fetch_add(starts.len() as u64, Ordering::Relaxed);
            HELD_RUNS[8].fetch_add((n - main_n) as u64, Ordering::Relaxed);
        }
        if gating != 0 {
            // Its chunks stop on reading what the stretch's held work writes or using an image
            // it notes (`Exec::gated_chunk_begin`), and are checked at their turn against what
            // the run before writes and notes (`par::Run::prior`, set when it settles).
            run.gated = gating;
            if let Some(e) = self.exec.as_ref() {
                run.held_writes = Arc::new(e.held_writes_now());
                run.held_keys = Arc::new(e.held_note_keys());
            }
            run.prev = self.past.as_ref().map_or(0, |p| p.pr.run.id);
            super::par::PIPE[1].fetch_add(1, Ordering::Relaxed);
        } else if let Some(pn) = pipe_next.map(|b| *b) {
            run.prev = pn.prev;
            // The census (mode 2): handed out now, as before, its chunks recorded and checked
            // as if pipelined (the stretch's held work and the run before as they were).
            // (Not across events, `tune run_events`: as `pipe_not` keeps it from being pipelined.)
            if let (Some((w, k)), Some((pw, pk)), 0) = (pn.census, pn.prior, ev_n) {
                run.gated = 2;
                run.held_writes = w;
                run.held_keys = k;
                run.set_prior(pw, pk);
                super::par::PIPE[11].fetch_add(1, Ordering::Relaxed);
            }
        }
        if self.main_gfx && !self.compute && super::hscensus::on() && !held_run && gating == 0 {
            run.hs_seg = super::hscensus::next_segment();
            if let Some(e) = self.exec.as_mut() {
                e.hs_seg = run.hs_seg;
            }
        }
        // (Its workers check as of this command processor's view now.)
        run.fe2_view = self.fe2_view.as_ref().map_or(super::fe2::NO_VIEW, |c| c.load(Ordering::Acquire));
        // (`tune run_events`: across events its parts' GPU writes are noted for the later chunks'
        // CPU reads, `par::RunWrites`; this command processor's from its own part on.)
        if (ev_n > 0 || x3_any) && !held_run {
            run.ev = Some(Arc::new(super::par::RunWrites::new(starts.len() + 1, first_ev)));
        }
        if let Some(e) = self.exec.as_mut() {
            e.ev_acc_set(run.ev.is_some());
        }
        // (`tune chunk_steal`: not in a census run of `tune pipe_runs` either.)
        run.steal = if run.gated == 0 && run.ev.is_none() && !run.held { steal as u32 } else { 0 };
        // (`tune run_guard`: a split graphics run of `tune run_cross`, not held or gated: its workers'
        // chunks stop before a note into the image cache and this command processor cancels the run
        // before it grants a chunk after a note, `guard_check`; 2: the same decisions, counted.)
        let guard = if self.main_gfx && !self.compute && !held_run && gating == 0 && run.gated == 0 && !run.held && self.past_wait.is_none() && super::tune::run_cross() != 0 {
            match super::tune::run_guard() {
                1 => 1,
                2 => 2,
                3 => 3,
                _ => 0,
            }
        } else {
            0
        };
        run.guard = guard;
        // (`tune run_cross` 3: the census of the run's CPU reads, `Exec::l3_note`.)
        run.l3 = self.main_gfx && !self.compute && !held_run && gating == 0 && run.gated == 0 && !run.held && self.past_wait.is_none() && super::tune::run_cross() >= 3;
        // (`tune fwd_par`: fixed for the run here, so its chunks never mix modes.)
        run.fwd = if run.l3 && run.ev.is_some() { super::tune::fwd_par() } else { 0 };
        if run.fwd != 0 {
            super::forward::note(super::forward::fp::RUNS);
        }
        let run = Arc::new(run);
        // (Its own part notes as today, and remembers it: the clears pending at its start were
        // applied above.)
        if self.main_gfx && !self.compute {
            if let Some(e) = self.exec.as_mut() {
                e.run_guard_begin(guard);
                e.l3_begin(run.l3.then(|| (run.ev.clone(), 0)));
            }
            if guard != 0 {
                super::exec::RUN_GUARD_N[super::exec::RGN_RUNS].fetch_add(1, Ordering::Relaxed);
            }
        }
        // Its own part, queued before the workers' chunks: part 0 of the run
        // (not past a run or held: then it has none before them).
        if self.past.is_none() && self.held.is_none() {
            self.fe2_set_run(run.id, 0);
        }
        lap.mark(9);
        for w in &workers {
            w.give(run.clone());
        }
        self.par_pool.wake_run(&run, self.compute);
        lap.mark(10);
        super::par::RUNS.fetch_add(1, Ordering::Relaxed);
        super::par::CHUNKS.fetch_add(starts.len() as u64, Ordering::Relaxed);
        if ev_n > 0 {
            RUN_EVENTS[1].fetch_add(1, Ordering::Relaxed);
            RUN_EVENTS[2].fetch_add(serial as u64, Ordering::Relaxed);
            RUN_EVENTS[4].fetch_add(ev_n as u64, Ordering::Relaxed);
            for (c, &k) in RUN_EVENTS_BY.iter().zip(&ev) {
                if k > 0 {
                    c.fetch_add(k as u64, Ordering::Relaxed);
                }
            }
        }
        // (`tune run_cross`: what it let this split run cross.)
        for (c, &k) in RC_CROSSED.iter().zip(&xc) {
            if k > 0 {
                c.fetch_add(k as u64, Ordering::Relaxed);
            }
        }
        if x3_any {
            RC_X3[1].fetch_add(x3[3] as u64, Ordering::Relaxed);
            RC_X3[4].fetch_add(x3[0] as u64, Ordering::Relaxed);
            RC_X3[5].fetch_add((x3[1] + x3[2]) as u64, Ordering::Relaxed);
        }
        let buf = self.cur_buf;
        if dumping {
            dump_push_line(self.sub_index, buf, format!("RUN split into {} chunks (chunk 0 is the main CP's)", starts.len() + 1));
            self.dump_range(f, from, run_end, &starts);
        }
        // (`tune ingest`: a census row for every graphics run, 0 unheld, 2 held, 3 gated.)
        self.cen_ser_flush();
        let cen = if self.main_gfx && super::tune::ingest() != 0 && super::flightrec::on() {
            let kind = if held_run { 2 } else if gating != 0 { 3 } else { 0 };
            Some(CenRow(super::flightrec::run_planned(kind, self.sub_index, n as u32, starts.len() as u32), run.clone()))
        } else {
            None
        };
        self.par = Some(ParRun { starts, end: run_end, next: 0, run, c3_handoff, waited_ns: 0, sync, sig, writes: Default::default(), end_state, end_unknown, buf, sub: self.sub_index, held: held_run, unheld: None, gated: gating != 0, ev_prefix: None, cen, guard_stopped: false, guard_counted: false });
        if ph {
            super::flightrec::count(super::flightrec::C_SPLIT);
        }
        lap.mark(5);
        PLAN_PHASES[6].fetch_add(1, Ordering::Relaxed);
    }

    /// The main command processor reached the next chunk of the parallel
    /// run: its own work so far goes to the GPU, then the chunk's batches
    /// (its worker submits them once given the turn, or did when the chunk
    /// before ran to its end); execution continues with the chunk's end
    /// state from its end, or from the packet where the worker stopped.
    /// Returns where to continue.
    fn par_collect(&mut self) -> u64 {
        if self.main_gfx && super::flightrec::phases() != 0 {
            super::flightrec::phase(super::flightrec::PH_COLLECT);
        }
        if let Some(par) = &self.par {
            if let Some(handoff) = &par.c3_handoff { handoff.fold(); }
            if par.held { return self.held_collect(); }
        }
        // (Its own part of the run ends here.)
        self.fe2_set_run(0, 0);
        // (`tune run_guard`: before any chunk after a note is given its turn, in either path below.)
        if self.par.as_ref().is_some_and(|p| p.run.guard != 0) {
            if let Some(at) = self.guard_check() {
                super::native_pass::packet::mark_replay();
                return at;
            }
        }
        // (`tune pipe_cp` 1: a run with no own part is at its first collect at once.)
        let no_own = super::tune::pipe_cp() != 0 && self.par.as_ref().is_some_and(|p| p.next == 0 && p.run.firsts.first() == Some(&0));
        if self.past_ok() {
            if no_own {
                super::par::PIPE_CP[2].fetch_add(1, Ordering::Relaxed);
            }
            return self.past_start();
        }
        if no_own {
            super::par::PIPE_CP[3].fetch_add(1, Ordering::Relaxed);
            super::par::note_pipe_cp_not(if !super::tune::past_runs() {
                "collect: past_runs off"
            } else if self.held.is_some() {
                "collect: held"
            } else if self.exec.is_none() {
                "collect: no executor"
            } else if super::capture::capturing() {
                "collect: capturing"
            } else if self.par.as_ref().is_some_and(|p| p.end_state.is_none()) {
                "collect: no end state"
            } else {
                "collect: other"
            });
        }
        let (run, i, to, last) = {
            let pr = self.par.as_mut().unwrap();
            let i = pr.next;
            pr.next += 1;
            if pr.sync {
                self.fence_pending = true;
            }
            (pr.run.clone(), i, if i + 1 < pr.starts.len() { pr.starts[i + 1] } else { pr.end }, pr.next == pr.starts.len())
        };
        if i == 0 && super::runcensus::on() {
            run.census_main_end();
        }
        if i == 0 {
            self.note_main_own(&run);
        }
        // (`tune run_events`: what it recorded since the last collect is part i, before the chunk's
        // turn checks its reads.)
        if let Some(pr) = self.par.as_mut() {
            ev_publish(&mut self.exec, pr, i, !last);
            if super::tune::native_pass() != 0 {
                super::native_pass::rres_w2::handoff(|| (pr.starts[i], to));
            }
        }
        self.submit_gpu("par");
        if run.commit_mode() == 2 {
            run.note_main_seq(i, self.last_seq_now());
        }
        run.grant(i);
        let tw = super::timeline::wait_start(super::flightrec::W_WORKERS);
        let (done, waited) = run.collect(i);
        tw.end(&self.name, || "wait: parallel chunk".into());
        // (`run.gated` first: with `tune pipe_runs` 0 no string compare a collect.)
        if run.gated != 0 && done.why == super::par::GATED_DROP {
            // A gated run's chunk dropped at its turn (`tune pipe_runs`): recorded here from its
            // start; the rest of its run goes (later parts may have left pages to its claims).
            super::par::note_stop(done.why);
            rc_drop(done.why);
            super::par::STOPS.fetch_add(1, Ordering::Relaxed);
            super::par::PIPE[10].fetch_add(1, Ordering::Relaxed);
            self.par_cancel();
            self.set_chunk_state(&done.state);
            super::native_pass::packet::mark_replay();
            return done.stopped.unwrap_or(to);
        }
        // (Before the run ends below.)
        let cost_key = self.par.as_ref().filter(|p| p.sig != 0 && !done.costs.is_empty()).and_then(|p| Some((p.sig, p.run.n, *p.run.firsts.get(i)?)));
        match self.par.as_mut() {
            Some(pr) if last => {
                if self.main_gfx && super::runprobe::on() {
                    pr.writes.extend(&done.writes);
                    super::runprobe::run_end(pr.waited_ns + waited, std::mem::take(&mut pr.writes));
                }
                if super::runcensus::on() {
                    run.census_end();
                }
                // (`tune turn_commit`: the figure of the run census's line without it; at 2 nothing
                // may be left parked.)
                run.note_crit();
                if run.commit_mode() == 2 {
                    run.check_empty();
                }
                if run.guard != 0 {
                    self.run_guard_begin(0);
                }
                if run.l3 {
                    self.l3_begin(false, None, 0);
                }
                self.par = None;
            }
            Some(pr) => {
                pr.waited_ns += waited;
                if !done.writes.is_empty() {
                    pr.writes.extend(&done.writes);
                }
            }
            None => {}
        }
        if done.stopped.is_some() {
            super::native_pass::packet::mark_replay();
            super::par::note_stop(done.why);
            // (`tune run_cross` 3's census: what this command processor records on from the stop is
            // the chunk's part.)
            if run.l3 {
                if let Some(e) = self.exec.as_mut() {
                    e.l3_part(i + 1);
                }
            }
            if done.why == super::exec::GUARD_STOP {
                if let Some(pr) = self.par.as_mut() {
                    pr.guard_stopped = true;
                }
            }
        }
        if done.why == super::par::EV_DROP || done.why == super::par::STEAL_DROP {
            // (`tune chunk_steal`: a share of its split stopped or failed before the chunk's end;
            // the shares after it went, later parts may have left pages to their claims.)
            // (`tune run_events`: dropped at its turn. Later chunks may have left pages to its
            // uploads' claims: the rest of the run goes too, recorded here from the chunk's
            // start after the earlier parts, submitted.)
            rc_drop(done.why);
            self.par_cancel();
        } else if done.stopped.is_some() {
            if let Some(pr) = self.par.as_mut().filter(|p| p.run.ev.is_some()) {
                pr.ev_prefix = Some(done.writes.clone());
            }
        }
        if let Some((sig, n, first)) = cost_key {
            self.note_chunk_costs(sig, n, first, &done.costs);
        }
        // This queue's later work and CP effects follow the chunk's batches
        // (a label written after the run must wait for them).
        if let (Some(seq), Some(e)) = (done.last, self.exec.as_mut()) {
            e.depend_on(seq, false);
        }
        // (`tune rc3_label`: the chunk's label writes, done now it was submitted and given its turn.)
        if run.label != 0 {
            let labels = run.take_labels(i);
            if !labels.is_empty() {
                self.apply_labels(labels, run.label);
            }
        }
        self.set_chunk_state(&done.state);
        match done.stopped {
            Some(s) => {
                super::par::STOPS.fetch_add(1, Ordering::Relaxed);
                s
            }
            None => to,
        }
    }

    /// The command processor reached the next chunk of a held run (`par::Run::held`): its own
    /// batch so far is closed (a segment of the stretch's commit, `held_commit`), the chunk's
    /// record awaited (its worker posts it once recorded) and merged into its held executor
    /// (`Exec::merge_held_chunk`); then it goes on as `par_collect` does, as the stretch's next
    /// part (`Exec::fe2_share`). A failed chunk (its batches dropped) is recorded here from its
    /// start, the rest of the run cancelled. Returns where to continue.
    fn held_collect(&mut self) -> u64 {
        let (run, i, from, to, last, unheld) = {
            let pr = self.par.as_mut().unwrap();
            let i = pr.next;
            pr.next += 1;
            (pr.run.clone(), i, pr.starts[i], if i + 1 < pr.starts.len() { pr.starts[i + 1] } else { pr.end }, pr.next == pr.starts.len(), pr.unheld.is_some())
        };
        if i == 0 {
            self.note_main_own(&run);
        }
        // Its own work before the chunk: closed, a segment of the stretch's commit (or, the
        // stretch settled, to the GPU).
        if super::tune::native_pass() != 0 {
            super::native_pass::rres_w2::handoff(|| (from, to));
        }
        let marker = if unheld {
            self.submit_gpu("par");
            0
        } else {
            self.exec.as_mut().map_or(0, |e| e.close_held())
        };
        let tw = super::timeline::wait_start(super::flightrec::W_WORKERS);
        let (done, waited) = run.collect_held(i);
        tw.end(&self.name, || "wait: held chunk".into());
        HELD_RUNS[4].fetch_add(waited, Ordering::Relaxed);
        let cost_key = self.par.as_ref().filter(|p| p.sig != 0 && !done.costs.is_empty()).and_then(|p| Some((p.sig, p.run.n, *p.run.firsts.get(i)?)));
        let mut taken: Option<Box<Unheld>> = None;
        if last {
            taken = self.par.take().and_then(|p| p.unheld);
        } else if let Some(pr) = self.par.as_mut() {
            pr.waited_ns += waited;
        }
        if let Some((sig, n, first)) = cost_key {
            self.note_chunk_costs(sig, n, first, &done.costs);
        }
        if done.stopped.is_some() {
            super::native_pass::packet::mark_replay();
            super::par::note_stop(done.why);
            super::par::STOPS.fetch_add(1, Ordering::Relaxed);
            HELD_RUNS[2].fetch_add(1, Ordering::Relaxed);
        }
        if unheld {
            return self.unheld_collect(&run, i, from, to, done, taken);
        }
        let failed = done.held.is_none();
        if let Some(w) = self.past_wait.as_deref_mut() {
            w.segs.push(HeldSeg::Cp(marker));
            if let Some(h) = done.held.as_deref().filter(|h| h.batches > 0) {
                w.segs.push(HeldSeg::Chunk(done.worker, h.batches));
                if w.counts.len() <= done.worker {
                    w.counts.resize(done.worker + 1, 0);
                }
                w.counts[done.worker] += h.batches;
            }
            w.part = run.part_base + i as u32 + 1;
        }
        if let (Some(h), Some(e)) = (done.held.as_deref(), self.exec.as_mut()) {
            e.merge_held_chunk(h);
        }
        if failed {
            // (Later chunks may have left pages to its claims: they go too, `held_cancelled`
            // takes a new share.)
            if self.par.is_some() {
                self.par_cancel();
            } else {
                self.held_cancelled();
            }
        }
        let (share, part) = self.past_wait.as_deref().map_or((0, 0), |w| (w.share, w.part));
        self.fe2_set_run(share, part as usize);
        self.set_chunk_state(&done.state);
        match done.stopped {
            Some(s) => s,
            None => to,
        }
    }

    /// A chunk of a held run whose stretch settled (`Unheld`), checked as the stretch was: its
    /// CPU reads against what other queues wrote during the stretch, its images' pending clears
    /// and reloads, its placed ranges at the label's epoch (pages written since its checks
    /// uploaded first, `tune past_repair`). Then its batches go to the GPU (its image notes to
    /// the image cache); else they are dropped, the rest of the run cancelled (later chunks may
    /// have left pages to its uploads), and the chunk is recorded here from its start (`from`).
    /// `taken`: the run's state when this was its last chunk. Returns where to continue.
    fn unheld_collect(&mut self, run: &super::par::Run, i: usize, from: u64, to: u64, done: super::par::Done, taken: Option<Box<Unheld>>) -> u64 {
        HELD_RUNS[13].fetch_add(1, Ordering::Relaxed);
        let mut verdict: Result<Vec<(u64, u64)>, &'static str> = Err("failed");
        if let Some(h) = done.held.as_deref() {
            let u: Option<&Unheld> = match taken.as_deref() {
                Some(u) => Some(u),
                None => self.par.as_ref().and_then(|p| p.unheld.as_deref()),
            };
            if let (Some(u), Some(e)) = (u, self.exec.as_mut()) {
                verdict = if h.reads.iter().any(|&(a, n)| u.writes.overlaps(a, n)) {
                    Err("read what other queues wrote")
                } else if !h.keys.is_empty() && super::images::any_pending() && {
                    let keys: Vec<super::images::ImageKey> = h.keys.iter().copied().collect();
                    super::images::with(|im| im.clears_pending(&keys) || im.overwrites_pending(&keys))
                } {
                    Err("images with pending clears or reloads")
                } else if let Some(need) = u.need.filter(|&n| h.want_min < n) {
                    e.chunk_stale_for(&h.ranges, &h.up, &u.up, need).ok_or("a check failed")
                } else {
                    Ok(Vec::new())
                };
            }
        }
        // Pages written since its checks: uploaded first (`tune past_repair`).
        if let Ok(stale) = &verdict {
            if !stale.is_empty() && !(super::tune::past_repair() && self.exec.as_mut().is_some_and(|e| e.repair_now(stale))) {
                verdict = Err("checks older than its label");
            }
        }
        match (verdict, done.held.as_deref()) {
            (Ok(_), Some(h)) => {
                if !h.clears.is_empty() || !h.over.is_empty() {
                    super::images::with(|im| im.apply_held(&h.clears, &h.over));
                }
                debug_assert!(!self.gated_waiting(), "with_cp while a gated run waits for its turn");
                let seq = if h.batches > 0 { self.par_pool.get(done.worker).and_then(|w| w.with_cp(|c| c.submit_closed_first(h.batches))) } else { None };
                if let (Some(s), Some(e)) = (seq, self.exec.as_mut()) {
                    e.depend_on(s, false);
                }
                let part = run.part_base + i as u32 + 1;
                self.fe2_set_run(if self.par.is_some() { run.id } else { 0 }, part as usize);
                self.set_chunk_state(&done.state);
                match done.stopped {
                    Some(s) => s,
                    None => to,
                }
            }
            (r, _) => {
                HELD_RUNS[14].fetch_add(1, Ordering::Relaxed);
                note_why(&HELD_DROPS, match r {
                    Err(w) => w,
                    Ok(_) => "failed",
                });
                // (Its batches: the first ones its worker's executor holds; the rest of the run's
                // follow them.)
                if self.par.is_some() {
                    self.par_cancel();
                } else {
                    self.held_truncate(&[]);
                }
                self.fe2_set_run(0, 0);
                super::native_pass::packet::mark_replay();
                from
            }
        }
    }

    /// Whether a parallel run may be planned while recording past a label wait (`tune
    /// held_runs`): its chunks are recorded held (`par::Run::held`).
    fn held_runs_ok(&self) -> bool {
        super::tune::held_runs()
            && self.past.is_none()
            && self.past_wait.as_deref().is_some_and(|w| w.share != 0 && (w.part as usize) + 4 < super::fe2::RUN_CHUNKS as usize)
            && self.held.as_ref().is_some_and(|h| h.stop.is_none())
            && !self.exec.as_ref().is_some_and(|e| e.stopped)
    }

    /// A held run was cancelled (its workers left it): its chunks posted but not collected
    /// drop their batches (after the collected ones in each worker's executor), and the stretch
    /// takes a new share from here (their claims stay under the old one).
    fn held_cancelled(&mut self) {
        HELD_RUNS[5].fetch_add(1, Ordering::Relaxed);
        let counts = self.past_wait.as_deref().map(|w| w.counts.clone()).unwrap_or_default();
        self.held_truncate(&counts);
        if let Some(w) = self.past_wait.as_deref_mut() {
            w.share = super::par::new_run_id();
            w.part = 0;
        }
        let share = self.past_wait.as_deref().map_or(0, |w| w.share);
        // (What the stretch uploaded so far is the new share's first part.)
        if let Some(e) = self.exec.as_ref() {
            e.claim_held_uploads(share, 0);
        }
        self.fe2_set_run(share, 0);
    }

    /// Drops the closed batches of each worker's executor after the first `counts[i]` (none
    /// kept past `counts`' end).
    fn held_truncate(&self, counts: &[usize]) {
        // (Workers waiting for a gated run's turn hold their command processors: `par::Worker::with_cp`.)
        debug_assert!(!self.gated_waiting(), "with_cp while a gated run waits for its turn");
        for i in 0..self.par_pool.count() {
            let keep = counts.get(i).copied().unwrap_or(0);
            if let Some(w) = self.par_pool.get(i) {
                w.with_cp(|c| {
                    if c.closed_count() > keep {
                        c.discard_closed_tail(keep);
                    }
                });
            }
        }
    }

    /// The stretch's held work goes to the GPU in program order (`Exec::past_commit` with held
    /// runs): the command processor's closed batches up to each marker, each collected chunk's
    /// batches from its worker's executor (this queue's later work follows them), then the
    /// rest of its own.
    fn held_commit(&mut self, segs: &[HeldSeg], counts: &[usize]) {
        debug_assert!(!self.gated_waiting(), "with_cp while a gated run waits for its turn");
        let Some(e) = self.exec.as_mut() else { return };
        e.past_commit_begin();
        e.submit_repair_first();
        let mut own = 0usize;
        for s in segs {
            match *s {
                HeldSeg::Cp(marker) => {
                    if marker > own {
                        if let Some(e) = self.exec.as_mut() {
                            e.submit_closed_first(marker - own);
                        }
                        own = marker;
                    }
                }
                HeldSeg::Chunk(wi, k) => {
                    let seq = self.par_pool.get(wi).and_then(|w| w.with_cp(|c| c.submit_closed_first(k)));
                    HELD_RUNS[3].fetch_add(k as u64, Ordering::Relaxed);
                    if let (Some(s), Some(e)) = (seq, self.exec.as_mut()) {
                        e.depend_on(s, false);
                    }
                }
            }
        }
        if let Some(e) = self.exec.as_mut() {
            e.submit_closed();
        }
        // (Nothing should be left in the workers' executors: a cancelled run's batches were
        // dropped at its cancel. A held run being collected keeps its chunks' there.)
        for (i, &c) in counts.iter().enumerate().filter(|_| self.par.is_none()) {
            if c > 0 {
                if let Some(w) = self.par_pool.get(i) {
                    w.with_cp(|cp| {
                        let left = cp.closed_count();
                        if left > 0 {
                            HELD_RUNS[9].fetch_add(left as u64, Ordering::Relaxed);
                            cp.discard_closed_tail(0);
                        }
                    });
                }
            }
        }
    }

    /// Whether a wait on `a` that does not pass at once is gone past: the
    /// graphics command processor at command-buffer depth 1 with nothing
    /// held, the label last written by queue 0x50 (since 2026-10-27; any
    /// compute queue's, or none, were the switch `past_waits` removed on
    /// 2026-11-01).
    fn past_wait_ok(&self, a: u64) -> bool {
        self.main_gfx
            && !self.core2
            && !self.settling
            && self.held.is_none()
            && self.past.is_none()
            && self.past_wait.is_none()
            && self.par.is_none()
            && self.depth == 1
            && self.exec.is_some()
            && !super::capture::capturing()
            && last_write(a).is_some_and(|(q, _, _)| q == "gpu-acb0x50")
            && past_backoff_pass(a)
    }

    /// Why a wait on a label queue 0x50 wrote last is not gone past (`past_wait_ok`'s first
    /// condition that fails; None: not the graphics CP's, or not 0x50's label).
    fn past_wait_not(&self, a: u64) -> Option<&'static str> {
        if !self.main_gfx || !last_write(a).is_some_and(|(q, _, _)| q == "gpu-acb0x50") {
            return None;
        }
        Some(if self.settling {
            "settling a stretch"
        } else if self.past.is_some() {
            "recording past a run"
        } else if self.past_wait.is_some() {
            "in a stretch already"
        } else if self.held.is_some() {
            "held otherwise"
        } else if self.par.is_some() {
            "in a parallel run"
        } else if self.depth != 1 {
            "nested command buffer"
        } else if self.exec.is_none() || super::capture::capturing() {
            "no executor or capturing"
        } else {
            "backoff after drops"
        })
    }

    /// Goes past a label wait (`past_wait_ok`): this command processor's
    /// work so far to the GPU, its state noted, then on from the packet after
    /// the wait with its executor held (`Exec::past_begin`) until the label
    /// is promised or a stop (`past_wait_settle`).
    fn past_wait_start(&mut self, control: u32, a: u64, wide: bool, reference: u64, mask: u64, at: u64) -> Flow {
        self.submit_gpu("wait");
        self.held_polls.clear();
        self.past_wait = Some(Box::new(PastWait {
            control,
            a,
            wide,
            reference,
            mask,
            at,
            buf: self.cur_buf,
            sub: self.sub_index,
            state: self.chunk_state(),
            stack: self.ctx_stack.clone(),
            markers: self.markers.clone(),
            pred: self.pred.clone(),
            fence_pending: self.fence_pending,
            began: Instant::now(),
            ticks: 0,
            share: if super::tune::held_runs() && held_backoff_pass(a) { super::par::new_run_id() } else { 0 },
            part: 0,
            segs: Vec::new(),
            counts: Vec::new(),
            runs: 0,
            sharing: false,
        }));
        self.held = Some(Box::new(HeldCp { stop: None, commands: 0 }));
        label_event(&self.name, b'G', a, 0, reference, at);
        super::exec::journal_begin();
        if let Some(e) = self.exec.as_mut() {
            e.past_begin_growing();
        }
        PAST_WAITS[0].fetch_add(1, Ordering::Relaxed);
        Flow::Next
    }

    /// Whether the label gone past passes now (in memory or promised).
    fn past_wait_passes(&self) -> bool {
        let Some(w) = self.past_wait.as_deref() else { return false };
        let func = w.control & 7;
        let v = if w.wide { unsafe { rd64(w.a) } } else { (unsafe { rd32(w.a) }) as u64 };
        compare(func, v & w.mask, w.reference & w.mask) || promised(w.a, w.wide, func, w.mask, w.reference).is_some()
    }

    /// Recording past a label wait stopped, or the label was promised: the
    /// label passes (waited for here after a stop), then what was recorded
    /// past the wait is checked: no CPU read of what the batches submitted
    /// and the CP writes recorded meanwhile write (`exec::journal_end`), no
    /// image used with a fast clear or reload pending. Then it goes to the
    /// GPU after the label's writer (`Exec::past_commit`) and execution goes
    /// on at the stop; else it is dropped (`Exec::past_drop`) and execution
    /// goes back to the wait, which passes now. Returns where.
    fn past_wait_settle(&mut self) -> Option<u64> {
        // (A run held planning passed over, `tune held_runs`, may be planned once the stretch
        // settled: its label passed, its clears applied at its start.)
        if super::tune::held_runs() {
            self.par_skip = (0, 0);
        }
        let mut w = self.past_wait.take().unwrap();
        let held = self.held.take();
        let (why, at) = held.as_ref().and_then(|h| h.stop).unwrap_or(("stopped", w.at));
        let commands = held.as_ref().map_or(0, |h| h.commands);
        let promised_first = why == "promised";
        let t = Instant::now();
        self.settling = true;
        let flow = self.wait_with_stamp(w.control, w.a, w.wide, w.reference, w.mask, w.at);
        self.settling = false;
        let waited = t.elapsed();
        // The batch that promised the label, when it is not complete yet: the stretch's first
        // submission waits for it (`exec::commit_after`).
        let writer = promised(w.a, w.wide, w.control & 7, w.mask, w.reference).map_or(0, |p| p.0);
        // Front end 2: the stretch was checked before its label's writer
        // synchronized for the last time ahead of the label, and the CPU may
        // have written pages it bound in between (the title's per-frame
        // blocks, written after the graphics queue's submission and before
        // the compute queue's whose label it waits on): then it is checked
        // again as of the epoch its label needs (`tune past_check`), and
        // recorded again when a page was written since (`DS_FE2_STRETCH_AUDIT=1`:
        // counted, kept).
        let needs = (super::fe2::on() && (super::tune::past_check() || super::fe2::stretch_audit())).then(|| self.label_needs(w.a, w.wide));
        let audit = super::fe2::stretch_audit();
        let writes = super::exec::journal_end();
        PAST_WAITS[3].fetch_add(commands, Ordering::Relaxed);
        PAST_WAITS[4].fetch_add(w.began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if promised_first {
            PAST_WAITS[5].fetch_add(1, Ordering::Relaxed);
        } else {
            PAST_WAITS[6].fetch_add(1, Ordering::Relaxed);
            PAST_WAITS[7].fetch_add(waited.as_nanos() as u64, Ordering::Relaxed);
            note_why(&PAST_WAIT_STOPS, why);
            if PAST_WAITS[6].load(Ordering::Relaxed) <= 40 && valid(at, 4) {
                let op = (unsafe { rd32(at) } >> 8) & 0xFF;
                // The packets from the wait to the stop (same buffer only).
                let mut seq = Vec::new();
                if w.sub == self.sub_index && w.buf == self.cur_buf && w.at < at && at - w.at < 4096 {
                    let mut c = w.at;
                    while c < at && seq.len() < 24 && valid(c, 4) {
                        let h = unsafe { rd32(c) };
                        if h >> 30 != 3 {
                            break;
                        }
                        let n = ((h >> 16) & 0x3FFF) as u64 + 1;
                        let o = (h >> 8) & 0xFF;
                        seq.push(if o == op::WRITE_DATA && valid(c + 8, 8) { format!("WRITE_DATA->{:#x}", addr64(unsafe { rd32(c + 8) }, unsafe { rd32(c + 12) })) } else { op_name(o) });
                        c += 4 * (n + 1);
                    }
                }
                let writer = last_write(w.a).map(|x| x.0).unwrap_or_else(|| "cpu".into());
                crate::info!("gpu[{}]: past the wait at {:#x} on {:#x} (written by {writer}): stopped ({why}) at {at:#x} (opcode {op:#x}) after {commands} commands and {} us, {} submission(s) on; waited {} us for the label; packets: {}", self.name, w.at, w.a, w.began.elapsed().as_micros(), self.sub_index - w.sub, waited.as_micros(), seq.join(" "));
            }
        }
        // Label waits the stretch passed on memory (`held_polls`): a write of such a label by a
        // batch submitted while the stretch ran (the value read after it landed) is no conflict
        // while the wait passes on memory now and nothing unfinished writes the label: the
        // console's command processor, reaching the wait here, passes it the same.
        let polls = std::mem::take(&mut self.held_polls);
        let e = self.exec.as_mut().unwrap();
        let conflict = writes.overlaps_any(e.held_reads()) && {
            let mut kept = 0u64;
            let mut real = false;
            for r in e.held_reads().iter().filter(|r| writes.overlaps(r.0, r.1)) {
                let good = polls.iter().any(|&(a, wide, func, mask, reference)| {
                    a == r.0 && r.1 == if wide { 8 } else { 4 } && valid(a, 8) && {
                        let v = if wide { unsafe { rd64(a) } } else { (unsafe { rd32(a) }) as u64 };
                        compare(func, v & mask, reference & mask) && !super::exec::unfinished_write(a & !3, r.1)
                    }
                });
                if good {
                    kept += 1;
                } else {
                    real = true;
                    break;
                }
            }
            if !real {
                PAST_POLLS[0].fetch_add(kept, Ordering::Relaxed);
                PAST_POLLS[1].fetch_add(1, Ordering::Relaxed);
            }
            real
        };
        let dropped = if matches!(flow, Flow::Stop) {
            Some("shutdown")
        } else if conflict {
            Some("read what other queues wrote")
        } else if e.sw_spec_changed() {
            // (`tune gpu_stage_words` 4: words read with another queue's batch writing them, not
            // the same once it completed.)
            Some("words read on speculation changed")
        } else if !e.held_keys().is_empty() && super::images::any_pending() && {
            let keys: Vec<super::images::ImageKey> = e.held_keys().iter().copied().collect();
            super::images::with(|im| im.clears_pending(&keys) || im.overwrites_pending(&keys))
        } {
            Some("images with pending clears or reloads")
        } else if let Some((_, why)) = needs.filter(|&(n, _)| e.past_checks_want() < n && !e.past_current_for(n) && !audit && !(super::tune::past_repair() && e.past_repair())) {
            Some(why)
        } else if super::tune::past_drop() {
            Some("dropped (past_drop)")
        } else {
            None
        };
        label_event(&self.name, if dropped.is_some() { b'D' } else { b'C' }, w.a, commands, w.reference, at);
        if let Some(d) = dropped {
            note_why(&PAST_WAIT_DROPS, d);
            if d == "read what other queues wrote" {
                // The next stretch on this label stops before these reads.
                let hits: Vec<(u64, u64)> = e.held_reads().iter().copied().filter(|r| writes.overlaps(r.0, r.1)).take(PAST_CONFLICTS_MAX).collect();
                past_conflicts_note(w.a, &hits);
            }
            if d == "read what other queues wrote" && super::exec::trace_past_drops() {
                static N: AtomicU64 = AtomicU64::new(0);
                if N.fetch_add(1, Ordering::Relaxed) < super::exec::trace_past_drops_max() {
                    let hits: Vec<String> = e
                        .held_reads()
                        .iter()
                        .enumerate()
                        .filter(|(_, r)| writes.overlaps(r.0, r.1))
                        .take(3)
                        .map(|(i, r)| format!("{} {:#x}+{:#x} written by {}", e.held_read_kind(i), r.0, r.1, super::exec::journal_writers(r.0, r.1).join(", ")))
                        .collect();
                    crate::info!("gpu[{}]: stretch past the wait at {:#x} on {:#x} dropped after {commands} commands ({} of its {} CPU reads written meanwhile): {}", self.name, w.at, w.a, e.held_reads().iter().filter(|r| writes.overlaps(r.0, r.1)).count(), e.held_reads().len(), hits.join("; "));
                }
            }
            e.past_drop();
            PAST_WAITS[2].fetch_add(1, Ordering::Relaxed);
            // (A held run being collected is cancelled: its chunks lie after the wait. Held
            // runs' chunks: their batches in the workers' executors.)
            if self.par.as_ref().is_some_and(|p| p.held) {
                self.par_cancel();
            }
            if w.counts.iter().any(|&c| c > 0) {
                self.held_truncate(&[]);
            }
            if w.share != 0 {
                self.fe2_set_run(0, 0);
            }
            if w.runs > 0 {
                HELD_RUNS[7].fetch_add(1, Ordering::Relaxed);
            }
            if d != "shutdown" {
                if w.runs > 0 {
                    held_backoff_note(w.a, true);
                } else {
                    past_backoff_note(w.a, true);
                }
            }
            // Back to the wait.
            self.set_chunk_state(&w.state);
            self.ctx_stack = std::mem::take(&mut w.stack);
            self.markers = std::mem::take(&mut w.markers);
            self.pred = w.pred.take();
            self.fence_pending = w.fence_pending;
            self.drop_ahead();
            if w.sub != self.sub_index {
                self.rewind_sub = Some((w.sub, w.buf, w.at));
                return None;
            }
            if w.buf != self.cur_buf {
                self.rewind = Some((w.buf, w.at));
                return None;
            }
            super::native_pass::packet::mark_replay();
            return Some(w.at);
        }
        // The label passed: front end 2's view as after any wait (the
        // writer's, or the epoch now; the stretch checked as of the epoch
        // at each check), taken before its held batches go to the GPU: the
        // label writes among them are promised with it. (The default front
        // end's scopes stay as before.)
        if super::fe2::on() {
            self.end_copy_scope_after_wait(w.a, w.wide);
        }
        // (A held run being collected goes on: its remaining chunks are checked as they are
        // collected, `unheld_collect`; the stretch's uploaded pages are current for them.)
        let up = if self.par.as_ref().is_some_and(|p| p.held) { self.exec.as_ref().map(|e| e.past_up().clone()) } else { None };
        super::exec::commit_after(writer);
        if w.segs.is_empty() && w.counts.iter().all(|&c| c == 0) {
            self.exec.as_mut().unwrap().past_commit();
        } else {
            self.held_commit(&w.segs, &w.counts);
        }
        super::exec::commit_after(0);
        match (self.par.as_mut(), up) {
            (Some(pr), Some(up)) => {
                pr.unheld = Some(Box::new(Unheld { writes, need: needs.map(|x| x.0), up }));
                self.fe2_set_run(w.share, w.part as usize);
            }
            _ => {
                if w.share != 0 {
                    self.fe2_set_run(0, 0);
                }
            }
        }
        if w.runs > 0 {
            HELD_RUNS[6].fetch_add(1, Ordering::Relaxed);
        }
        PAST_WAITS[1].fetch_add(1, Ordering::Relaxed);
        if w.runs > 0 {
            held_backoff_note(w.a, false);
        }
        past_backoff_note(w.a, false);
        if why == "label" {
            self.submit_gpu("label");
        }
        Some(at)
    }

    /// Settles what was recorded past a parallel run or a label wait.
    fn settle_held(&mut self) -> Option<u64> {
        // (P3: a stretch past a foreign wait, `ov_settle`.)
        if self.ov.is_some() {
            return self.ov_settle();
        }
        if self.main_gfx && super::flightrec::phases() != 0 {
            super::flightrec::phase(super::flightrec::PH_COLLECT);
        }
        if self.past_wait.is_some() {
            self.past_wait_settle()
        } else {
            self.past_settle()
        }
    }

    /// Whether to go past the parallel run at its first collect (`tune
    /// past_runs`): the graphics command processor, its end state walked.
    fn past_ok(&self) -> bool {
        super::tune::past_runs()
            && self.main_gfx
            && self.held.is_none()
            && self.exec.is_some()
            && !super::capture::capturing()
            && self.par.as_ref().is_some_and(|p| p.next == 0 && p.end_state.is_some())
    }

    /// Goes past the parallel run: this command processor's work so far to
    /// the GPU and the first chunk's turn given as at a collect, then on
    /// from the run's end with its walked end state, the executor held
    /// (`Exec::past_begin`) until a stop (`past_settle`). Returns the run's
    /// end.
    fn past_start(&mut self) -> u64 {
        let mut pr = self.par.take().unwrap();
        if pr.sync {
            self.fence_pending = true;
        }
        self.note_main_own(&pr.run);
        if self.shape() {
            crate::info!("cb shape: past a run of {} chunks from {:#x} to {:#x}, depth {}", pr.starts.len(), pr.starts.first().copied().unwrap_or(0), pr.end, self.depth);
        }
        // (`tune run_events`: its own part's writes known; what it records past the run comes later.)
        ev_publish(&mut self.exec, &mut pr, 0, false);
        if super::tune::native_pass() != 0 {
            super::native_pass::rres_w2::handoff(|| (pr.starts[0], pr.end));
        }
        self.submit_gpu("par");
        if pr.run.commit_mode() == 2 {
            pr.run.note_main_seq(0, self.last_seq_now());
        }
        pr.run.grant(0);
        let end_state = pr.end_state.take().unwrap();
        let end_unknown = std::mem::take(&mut pr.end_unknown);
        let end = pr.end;
        self.set_chunk_state(&end_state);
        let across = self.depth == 1;
        self.past = Some(Box::new(Past { pr, end_state, end_unknown, across, stack: self.ctx_stack.clone(), markers: self.markers.clone(), pred: self.pred.clone(), fence_pending: self.fence_pending, began: Instant::now() }));
        self.held = Some(Box::new(HeldCp { stop: None, commands: 0 }));
        if let Some(e) = self.exec.as_mut() {
            // (`tune run_guard`: what it records past the run is held, noted when the stretch commits.)
            e.run_guard_begin(0);
            e.l3_begin(None);
            e.past_begin();
        }
        super::par::PAST[0].fetch_add(1, Ordering::Relaxed);
        end
    }

    /// The graphics command processor's own part of `run` ended (its first collect, or going
    /// past the run): its time from the plan (`tune main_share`'s counters; not a pipelined
    /// run's, whose first collect waits for the stretch before it to settle).
    fn note_main_own(&self, run: &super::par::Run) {
        if self.main_gfx && !self.compute && run.gated == 0 {
            MAIN_SHARE[8].fetch_add(run.age_ns(), Ordering::Relaxed);
            MAIN_SHARE[9].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Recording past a run stopped (`HeldCp::stop`): the run's chunks are
    /// collected as `par_collect` does and checked: no chunk stopped, the
    /// end state the same as walked, no CPU read past the run of what the
    /// chunks wrote, no image used past it with a fast clear or reload
    /// pending (the chunks note theirs while they record). Then what was
    /// recorded past the run goes to the GPU after the chunks
    /// (`Exec::past_commit`) and execution goes on at the stop; else it is
    /// dropped (`Exec::past_drop`) and execution goes on from the run's end
    /// (or a stopped chunk's stop, as `par_collect` would). Returns where.
    fn past_settle(&mut self) -> Option<u64> {
        if self.main_gfx && super::flightrec::phases() != 0 {
            super::flightrec::phase(super::flightrec::PH_COLLECT);
        }
        let past = self.past.take().unwrap();
        let held = self.held.take();
        let (why, at) = held.as_ref().and_then(|h| h.stop).unwrap_or(("stopped", past.pr.end));
        // A pipelined next run planned in the stretch (`tune pipe_runs`, `ParRun::gated`): none
        // of its chunks has a turn yet. It goes on if the stretch commits (its chunks checked at
        // their turns against what this run wrote and the images pending now), else it goes.
        let gated = if self.gated_waiting() { self.par.take() } else { None };
        if gated.is_some() && why != "pipelined run" {
            super::par::PIPE[5].fetch_add(1, Ordering::Relaxed);
        }
        let t = Instant::now();
        self.settle_wait_ns = 0;
        let first_start = past.pr.starts.first().copied().unwrap_or(0);
        let mut pr = past.pr;
        let mut writes = super::ranges::Ranges::new();
        let mut end_state: Option<ChunkState> = None;
        let mut stopped: Option<(u64, ChunkState)> = None;
        let mut gated_drop = false;
        let mut ev_drop = false;
        // (`tune rc3_label`: the label writes of the chunks collected here, done once the stretch's held
        // work is committed or dropped: the executor takes no CP effect while it is held.)
        let mut labels: Vec<super::par::LabelEntry> = Vec::new();
        let label_mode = pr.run.label;
        while pr.next < pr.starts.len() {
            let i = pr.next;
            pr.next += 1;
            if pr.run.commit_mode() == 2 {
                pr.run.note_main_seq(i, self.last_seq_now());
            }
            pr.run.grant(i);
            let tw = super::timeline::wait_start(super::flightrec::W_WORKERS);
            let (done, waited) = pr.run.collect(i);
            tw.end(&self.name, || format!("wait: parallel chunk (settling at {why})"));
            pr.waited_ns += waited;
            self.settle_wait_ns += waited;
            // (This run is a gated one, `tune pipe_runs`: a chunk dropped at its turn.)
            gated_drop |= pr.run.gated != 0 && done.why == super::par::GATED_DROP;
            if let (Some(seq), Some(e)) = (done.last, self.exec.as_mut()) {
                e.depend_on(seq, false);
            }
            if pr.sig != 0 && !done.costs.is_empty() {
                if let Some(&first) = pr.run.firsts.get(i) {
                    let (sig, n) = (pr.sig, pr.run.n);
                    self.note_chunk_costs(sig, n, first, &done.costs);
                }
            }
            writes.extend(&done.writes);
            if pr.run.label != 0 {
                labels.extend(pr.run.take_labels(i));
            }
            if let Some(s) = done.stopped {
                super::par::note_stop(done.why);
                super::par::STOPS.fetch_add(1, Ordering::Relaxed);
                // (`tune run_events`: a chunk dropped at its turn ends the run, `par_collect`; a
                // stopped one's writes before its stop are its part's with the rest recorded here.)
                if done.why == super::par::EV_DROP || done.why == super::par::STEAL_DROP {
                    rc_drop(done.why);
                    ev_drop = true;
                } else if pr.run.ev.is_some() {
                    pr.ev_prefix = Some(done.writes.clone());
                }
                if done.why == super::exec::GUARD_STOP {
                    pr.guard_stopped = true;
                }
                stopped = Some((s, done.state));
                break;
            }
            end_state = Some(done.state);
        }
        super::par::PAST[3].fetch_add(held.as_ref().map_or(0, |h| h.commands), Ordering::Relaxed);
        super::par::PAST[4].fetch_add(past.began.elapsed().saturating_sub(t.elapsed()).as_nanos() as u64, Ordering::Relaxed);
        super::par::PAST[5].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let e = self.exec.as_mut().unwrap();
        // (`tune pipe_cp`'s census: the indirect arguments of the run planned at this stop, what wrote them.)
        if let Some(pn) = self.pipe_next.as_deref_mut().filter(|p| !p.args.is_empty() && p.from == at) {
            let args = std::mem::take(&mut pn.args);
            super::par::note_pipe_args(if writes.overlaps_any(&args) {
                0
            } else if e.held_writes_now().overlaps_any(&args) {
                1
            } else {
                2
            });
        }
        let dropped = if stopped.is_some() {
            Some("a chunk stopped")
        } else if !end_state.as_ref().is_some_and(|s| chunk_states_equal(s, &past.end_state, &past.end_unknown)) {
            Some("end state")
        } else if writes.overlaps_any(e.held_reads()) {
            Some("read the run's writes")
        } else if e.sw_spec_changed() {
            // (`tune gpu_stage_words` 4, as `past_wait_settle`.)
            Some("words read on speculation changed")
        } else if !e.held_keys().is_empty() && super::images::any_pending() && {
            let keys: Vec<super::images::ImageKey> = e.held_keys().iter().copied().collect();
            super::images::with(|im| im.clears_pending(&keys) || im.overwrites_pending(&keys))
        } {
            Some("images with pending clears or reloads")
        } else if super::tune::past_drop() {
            Some("dropped (past_drop)")
        } else {
            None
        };
        super::par::note_past(why, dropped);
        if dropped.is_none() {
            // (`tune pipe_runs`' census: what the stretch's held work wrote and noted, as a
            // pipelined run's chunks would have stopped on.)
            if let Some(pn) = self.pipe_next.as_deref_mut().filter(|p| p.want && p.census.is_none() && p.from == at) {
                pn.census = Some((Arc::new(e.held_writes_now()), Arc::new(e.held_note_keys())));
            }
            e.past_commit();
            if !labels.is_empty() {
                self.apply_labels(std::mem::take(&mut labels), label_mode);
            }
            super::par::PAST[1].fetch_add(1, Ordering::Relaxed);
            // What this run wrote and the images with notes pending now (its chunks', the
            // stretch's just applied): a pipelined run's chunks are checked against them at their
            // turn, which comes only now (`par::gate_drop`; the census the same).
            let census = self.pipe_next.as_ref().is_some_and(|p| p.census.is_some());
            if gated.is_some() || census {
                let prior = (Arc::new(writes), Arc::new(super::images::with(|im| im.pending_note_keys())));
                if let Some(g) = gated {
                    g.run.set_prior(prior.0.clone(), prior.1.clone());
                    self.par = Some(g);
                }
                if let Some(pn) = self.pipe_next.as_deref_mut().filter(|p| p.census.is_some()) {
                    pn.prior = Some(prior);
                }
            }
            if why == "label" {
                self.submit_gpu("label");
            }
            return Some(at);
        }
        if let Some(g) = gated {
            // (Planned after this run: it goes with the stretch, its chunks never submitted.)
            g.run.cancel();
            super::par::CANCELLED.fetch_add(1, Ordering::Relaxed);
            super::par::PIPE[10].fetch_add(1, Ordering::Relaxed);
        }
        self.pipe_next = None;
        e.past_drop();
        if !labels.is_empty() {
            self.apply_labels(std::mem::take(&mut labels), label_mode);
        }
        super::par::PAST[2].fetch_add(1, Ordering::Relaxed);
        // (Execution goes on from the run's end: the next run is planned again.)
        self.pre_plan = None;
        // Back to where collecting the run would have left it.
        self.ctx_stack = past.stack;
        self.markers = past.markers;
        self.pred = past.pred;
        self.fence_pending = past.fence_pending;
        self.drop_ahead();
        // (The command buffer and title submission the stop or the last
        // run's end is in.)
        let stopped_buf = stopped.as_ref().map(|_| pr.buf);
        let last_buf = pr.buf;
        let run_sub = pr.sub;
        let to = match stopped {
            Some((s, st)) => {
                self.set_chunk_state(&st);
                if pr.next < pr.starts.len() && (gated_drop || ev_drop) {
                    // (A chunk dropped at its turn: the rest of the run goes, later parts may
                    // have left pages to its claims, as `par_collect` cancels it; a gated run's,
                    // `tune pipe_runs`, or one across events, `tune run_events`.)
                    pr.run.cancel();
                    super::par::CANCELLED.fetch_add(1, Ordering::Relaxed);
                    if gated_drop {
                        super::par::PIPE[10].fetch_add(1, Ordering::Relaxed);
                    }
                } else if pr.next < pr.starts.len() && !ev_drop {
                    // (What it records of the stopped chunk is that chunk's part.)
                    if pr.run.ev.is_some() {
                        if let Some(e) = self.exec.as_mut() {
                            e.ev_acc_set(true);
                        }
                    }
                    // (`tune run_guard`: its tail is recorded here, outside the stretch, as a guarded part.)
                    if pr.run.guard != 0 {
                        if let Some(e) = self.exec.as_mut() {
                            e.run_guard_begin(pr.run.guard);
                        }
                    }
                    if pr.run.l3 {
                        if let Some(e) = self.exec.as_mut() {
                            e.l3_begin(Some((pr.run.ev.clone(), pr.next)));
                        }
                    }
                    self.par = Some(pr);
                }
                s
            }
            None => {
                if let Some(st) = &end_state {
                    self.set_chunk_state(st);
                }
                pr.end
            }
        };
        // The run ended in an earlier command buffer: the worker goes back
        // (into an earlier title submission: a stretch past a run that went
        // on into later submissions, `tune past_subs`).
        let buf = if stopped_buf.is_some() { stopped_buf.unwrap() } else { last_buf };
        if run_sub != self.sub_index {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 40 {
                crate::info!("gpu[{}]: stretch past a run dropped ({}; stop: {why}) back into submission {run_sub} at {to:#x} from submission {} (the run gone past from {first_start:#x})", self.name, dropped.unwrap_or("?"), self.sub_index);
            }
            self.rewind_sub = Some((run_sub, buf, to));
            return None;
        }
        if buf != self.cur_buf {
            self.rewind = Some((buf, to));
            return None;
        }
        super::native_pass::packet::mark_replay();
        Some(to)
    }

    /// Folds the per-command costs a chunk measured (its first command:
    /// `first`) into its run's costs (`tune par_cost`): smoothed; a chunk's
    /// first command (it carries the chunk's setup) only when unknown, as
    /// the mean of the others.
    fn note_chunk_costs(&mut self, sig: u64, n: usize, first: usize, costs: &[u32]) {
        let Some(rc) = self.run_costs.get_mut(&sig) else { return };
        if rc.costs.len() != n || costs.len() < 2 {
            return;
        }
        let mut sum = 0.0f64;
        for (j, &c) in costs.iter().enumerate().skip(1) {
            let Some(slot) = rc.costs.get_mut(first + j) else { break };
            let v = c as f32;
            *slot = if slot.is_finite() { 0.5 * *slot + 0.5 * v } else { v };
            sum += c as f64;
        }
        if let Some(slot) = rc.costs.get_mut(first) {
            if !slot.is_finite() {
                *slot = (sum / (costs.len() - 1) as f64) as f32;
            }
        }
        // (`tune ingest_scout`: the run's last chunk: its costs go to the scout's splits.)
        if self.main_gfx && super::tune::ingest_scout() != 0 && first + costs.len() >= n {
            super::scout::costs_publish(sig, &rc.costs);
        }
    }

    /// The open stretch of serial commands ended (`tune ingest`).
    fn cen_ser_flush(&mut self) {
        if self.cen_ser.0 != 0 {
            super::flightrec::serial_done(self.cen_ser.2, self.cen_ser.0, self.cen_ser.1);
            self.cen_ser = (0, 0, 0);
        }
    }

    /// Abandons the parallel run in progress (execution left it): the
    /// workers drop the batches of chunks whose turn did not come (none had:
    /// execution leaves a run only from the main command processor's own
    /// chunk or the rest of a stopped one); their chunks are executed here.
    fn par_cancel(&mut self) {
        let Some(pr) = self.par.take() else { return };
        if let Some(e) = self.exec.as_mut() {
            e.ev_acc_set(false);
            if pr.run.guard != 0 {
                e.run_guard_begin(0);
            }
            if pr.run.l3 {
                e.l3_begin(None);
            }
        }
        pr.run.cancel();
        super::par::CANCELLED.fetch_add(1, Ordering::Relaxed);
        if pr.held {
            self.held_cancelled();
        }
    }

    /// The executing command's stage preparations made ahead ([vertex,
    /// pixel] for draws, [compute, -] for dispatches), once.
    pub fn take_ahead(&self) -> [Option<Arc<super::ahead::Slot>>; 2] {
        std::mem::take(&mut *self.cur_ahead.borrow_mut())
    }

    /// Drops the preparations made ahead (execution took another path).
    fn drop_ahead(&mut self) {
        for c in self.ahead.drain(..) {
            for s in c.stages.iter().flatten() {
                s.cancel();
            }
        }
    }

    /// The commands after a label wait that blocked (`tune wait_ahead`):
    /// from `from` with this command processor's registers, through
    /// register writes, flushes, cache actions, end-of-pipe events, CP
    /// writes and further label waits (what a stage reads is checked again
    /// when it is used, `ahead::take`), up to any other control packet, the
    /// buffer's end or WAIT_SCAN_MAX commands. A synchronization-free run
    /// long enough for the parallel workers ends it before its first
    /// command (they prepare their own). The stages are prepared by this
    /// command processor while it waits (`wait`), not handed to workers.
    fn scan_through(&mut self, f: &Fetched, from: u64, end: u64) -> Vec<AheadCmd> {
        let (cmds, why, ns) = self.scan_commands(f, from, end, false, false);
        super::ahead::note_wait_scan(cmds.len(), why, ns);
        cmds
    }

    /// A dispatch's pipeline is missing (its program's first use with this
    /// state): the commands after it in its buffer are scanned as at a label
    /// wait (`scan_commands`, through synchronization and long runs) and
    /// their compute stages handed to the compile workers (`gpu::compile`).
    pub fn prefetch_compiles(&self) {
        let Some((base, from, end, checked, fence_epoch)) = self.compile_ctx.take() else { return };
        // Read in place (the scan does not copy the buffer).
        let f = Fetched { base, words: Vec::new(), live: false, checked, fence_epoch };
        let (cmds, why, ns) = self.scan_commands(&f, from, end, true, false);
        super::compile::note_scan_end(why, cmds.len());
        let slots: Vec<Arc<super::ahead::Slot>> = cmds.into_iter().filter_map(|c| c.stages[0].clone()).collect();
        super::compile::submit(slots, ns);
    }

    /// A draw waits for its missing pipeline (`exec::draw`, `compile::gfx_ahead`): the commands
    /// after it in its buffer (a parallel worker's: in its chunk) are scanned as for a
    /// dispatch's first use, and their draws handed to the compile workers, which prepare their
    /// stages from the registers the scan saw and queue the pipelines missing for the
    /// background graphics workers (`compile::submit_draws`), those of draws that always wait
    /// first: the draws after it find theirs made or in flight instead of compiling them one
    /// after another (2026-11-19: a new player's first walk waited 13.1 s at 125 draws, 73 of
    /// them on the graphics command processor in bursts of 10-21).
    pub fn prefetch_gfx(&self) {
        let Some((base, from, end, checked, fence_epoch)) = self.compile_ctx.take() else { return };
        let f = Fetched { base, words: Vec::new(), live: false, checked, fence_epoch };
        let (cmds, why, ns) = self.scan_commands(&f, from, end, true, true);
        let found = cmds.len();
        let draws: Vec<_> = cmds
            .into_iter()
            .filter_map(|c| {
                let [vs, ps] = c.stages;
                match (vs, c.gfx) {
                    (Some(vs), Some(g)) if vs.regs().kind == super::shaders::StageKind::Vertex => Some((vs, ps, g)),
                    _ => None,
                }
            })
            .collect();
        // (`DS_COMPILE_TRACE=1`: the first scans, what they found and why they ended.)
        if super::exec::compile_trace_on() {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 40 {
                crate::info!("compile ahead: scan at a waiting draw on {}: {found} commands, {} draws (ended by {why:#x}, {} bytes to the end)", self.name, draws.len(), end.saturating_sub(from));
            }
        }
        super::compile::submit_draws(draws, ns);
    }

    /// Direct dispatches of program `addr` of 1 to `small` workgroups right
    /// after the current command, up to `max`, before a dispatch of another
    /// program, a draw or a call (`exec`: the first
    /// dispatch of a run of them makes the program batchable, else its
    /// first pipeline is made for the run's first dispatches and again
    /// batched: cs 0x8026f4100 2.1 and 2.7 s in a first session).
    pub fn streak_after(&self, addr: u64, small: u64, max: u32) -> u32 {
        let (n, why) = self.streak_scan(addr, small, max);
        if super::exec::compile_trace_on() {
            crate::info!("streak lookahead: cs {addr:#x} {n} more (ended by {why})");
        }
        n
    }

    fn streak_scan(&self, addr: u64, small: u64, max: u32) -> (u32, String) {
        let Some((_, from, end, checked, epoch)) = self.compile_ctx.get() else { return (0, "no buffer".into()) };
        if checked { self.streak_scan_in::<true>(addr, small, max, from, end, epoch) }
        else { self.streak_scan_in::<false>(addr, small, max, from, end, None) }
    }

    fn streak_scan_in<const CHECKED: bool>(&self, addr: u64, small: u64, max: u32,
        from: u64, end: u64, epoch: Option<u64>,
    ) -> (u32, String) {
        let (mut lo, mut hi) = (self.reg(Space::Sh, 0x20C), self.reg(Space::Sh, 0x20D));
        let (mut cur, mut n) = (from, 0u32);
        for _ in 0..256 {
            if n >= max {
                return (n, "the count".into());
            }
            if cur >= end || !valid(cur, 4) {
                if CHECKED && cur == end && from < end {
                    super::native_pass::handover::bounded_lookahead(epoch);
                }
                return (n, "the buffer's end".into());
            }
            let h = unsafe { rd32(cur) };
            if CHECKED && !planner_packet_fits(cur, end, h) {
                return (n, "a cut packet".into());
            }
            match h >> 30 {
                3 => {}
                2 => {
                    cur += 4;
                    continue;
                }
                _ => return (n, "a header".into()),
            }
            let count = (h >> 16) & 0x3FFF;
            if count == 0x3FFF {
                cur += 4;
                continue;
            }
            let words = count as u64 + 1;
            let next = cur + 4 * (words + 1);
            if h & 1 != 0 || next > end || !valid(cur, 4 * (words + 1)) {
                return (n, "a predicated or cut packet".into());
            }
            let at = cur;
            let p = |i: u64| unsafe { rd32(at + 4 * (1 + i)) };
            let opcode = (h >> 8) & 0xFF;
            match opcode {
                op::SET_SH_REG | op::SET_SH_REG_INDEX => {
                    let first = p(0) & 0xFFFF;
                    for i in 1..words {
                        match first + (i - 1) as u32 {
                            0x20C => lo = p(i),
                            0x20D => hi = p(i),
                            _ => {}
                        }
                    }
                }
                op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT => {
                    let a = ((lo as u64) | ((hi as u64 & 0xFF) << 32)) << 8;
                    if a != addr {
                        return (n, format!("a dispatch of cs {a:#x}"));
                    }
                    if opcode == op::DISPATCH_DIRECT {
                        let g = p(0) as u64 * p(1) as u64 * p(2) as u64;
                        if g > 0 && g <= small {
                            n += 1;
                        }
                    }
                }
                op::LOAD_SH_REG_INDEX => {
                    // As `load_pairs`: memory holds {offset, value} pairs
                    // (the title loads each dispatch's user data this way).
                    let (a, count) = (addr64(p(0), p(1)), p(2) as u64);
                    if count > 0 && !valid(a, 8 * count) {
                        return (n, "a register load's pairs".into());
                    }
                    for i in 0..count {
                        let (o, val) = unsafe { (rd32(a + 8 * i), rd32(a + 8 * i + 4)) };
                        match o & 0xFFFF {
                            0x20C => lo = val,
                            0x20D => hi = val,
                            _ => {}
                        }
                    }
                }
                op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::INDIRECT_BUFFER => return (n, format!("opcode {opcode:#x}")),
                op::NOP if words >= 2 && p(0) == DS_MAGIC && !matches!(p(1), pop::PUSH_MARKER | pop::SET_MARKER | pop::POP_MARKER) => return (n, format!("private packet {:#x}", p(1))),
                _ => {}
            }
            cur = next;
        }
        (n, "the packet limit".into())
    }

    /// The scan of `scan_through` (`whole`: also through runs the parallel
    /// workers would record): the commands, why it ended, its nanoseconds.
    fn scan_commands(&self, f: &Fetched, from: u64, end: u64, whole: bool, want_gfx: bool) -> (Vec<AheadCmd>, usize, u64) {
        if f.checked { self.scan_commands_in::<true>(f, from, end, whole, want_gfx) }
        else { self.scan_commands_in::<false>(f, from, end, whole, want_gfx) }
    }

    fn scan_commands_in<const CHECKED: bool>(&self, f: &Fetched, from: u64, end: u64, whole: bool, want_gfx: bool) -> (Vec<AheadCmd>, usize, u64) {
        use super::ahead::{END_ARGS, END_BUFFER, END_HEADER, END_INVALID, END_MAX, END_PREDICATED};
        const WAIT_SCAN_MAX: usize = 1024;
        let t0 = Instant::now();
        // Runs this command processor would split among parallel workers.
        let par_min = if !whole && f.words.is_empty() && !super::capture::capturing() && (if self.compute { compute_workers() > 0 } else { super::par::workers() > 0 }) {
            if self.compute { (super::tune::par_min_compute() as usize).max(super::par::floor()) } else { super::par::graphics_min() }
        } else {
            usize::MAX
        };
        let mut why = END_BUFFER;
        let (mut sh, mut ctx) = std::mem::take(&mut *self.scan_regs.borrow_mut());
        sh.clear();
        sh.extend_from_slice(&self.regs.sh);
        ctx.clear();
        ctx.extend_from_slice(&self.regs.ctx);
        let mut draw_base = self.draw_indirect_base;
        // VGT_PRIMITIVE_TYPE, for the draws' baked-state registers (`want_gfx`), and the
        // context-state stack a graphics scan follows (`pop::CONTEXT_STATE`, as `walk_state`).
        let mut prim = self.reg(Space::Uc, 0x242);
        let mut stack: Vec<Vec<u32>> = if want_gfx { self.ctx_stack.iter().map(|saved| saved.words.clone()).collect() } else { Vec::new() };
        let mut cmds: Vec<AheadCmd> = Vec::new();
        // The synchronization-free run being scanned: its first command's
        // index and its commands.
        let (mut run_first, mut run_len) = (0usize, 0usize);
        // The program of the last small direct dispatches and how many in a
        // row: a run makes it batchable before the workers prepare it (as
        // execution's `cs_streak` would at the run's fourth dispatch; they
        // compiled it unbatched first, then it was made again batched: 11-25
        // first uses, 5.7-7.5 s in a first session's walk).
        let mut streak = (0u64, 0u32);
        // (`tune run_events`: the events the planner's runs go across leave the run open here
        // too, and an indirect command after one starts a new run, as `plan_scan` decides.)
        let cross = !self.compute && self.main_gfx && self.past_wait.is_none() && cross_level() != 0;
        let mut crossed = false;
        let mut cur = from;
        while cur < end {
            if cmds.len() >= WAIT_SCAN_MAX {
                why = END_MAX;
                break;
            }
            if !valid(cur, 4) {
                why = END_INVALID;
                break;
            }
            let h = f.rd(cur);
            if CHECKED && !planner_packet_fits(cur, end, h) {
                why = END_BUFFER;
                break;
            }
            match h >> 30 {
                3 => {}
                2 => {
                    cur += 4;
                    continue;
                }
                _ => {
                    why = END_HEADER;
                    break;
                }
            }
            let count = (h >> 16) & 0x3FFF;
            if count == 0x3FFF {
                cur += 4;
                continue;
            }
            // Predicated packets may be skipped at execution.
            if h & 1 != 0 {
                why = END_PREDICATED;
                break;
            }
            let opcode = (h >> 8) & 0xFF;
            let n = count as u64 + 1;
            let next = cur + 4 * (n + 1);
            if next > end || !valid(cur, 4 * (n + 1)) {
                why = END_BUFFER;
                break;
            }
            let at = cur;
            let p = |i: u64| planner_word::<CHECKED>(f, at, n, i);
            let set = |v: &mut Vec<u32>, first: u32| {
                for i in 1..n {
                    if let Some(r) = v.get_mut((first + (i - 1) as u32) as usize) {
                        *r = p(i);
                    }
                }
            };
            let mut command: Option<[Option<super::shaders::StageRegs>; 2]> = None;
            let mut gfx: Option<super::exec::GfxRegs> = None;
            // (An indexed indirect draw drawn with its start instance as Vulkan's first instance,
            // as `cpu_args_base_ok` decides: its vertex stage's slot, `want_gfx`.)
            let mut base_inst: Option<u16> = None;
            let mut wave64 = true;
            let mut sync = false;
            if crossed && matches!(opcode, op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI | op::DISPATCH_INDIRECT) {
                crossed = false;
                sync = true;
            }
            match opcode {
                op::NOP => {
                    // Private packets (flips, branches, draws, state) end
                    // the scan; debug markers do not. A graphics scan
                    // (`want_gfx`) follows the context-state stack and passes
                    // the display-buffer wait and workload notes, as
                    // `walk_state` does (its scans ended at them after 9-33
                    // commands with 3-13 KiB of their buffer left, 2026-11-19).
                    if n >= 2 && p(0) == DS_MAGIC && !matches!(p(1), pop::PUSH_MARKER | pop::SET_MARKER | pop::POP_MARKER) {
                        let passed = want_gfx
                            && match p(1) {
                                pop::WAIT_SAFE_FOR_RENDERING | pop::WORKLOADS_ACTIVE | pop::WORKLOAD_COMPLETE | pop::LOD_STATS => true,
                                pop::CONTEXT_STATE if n >= 3 => {
                                    let clear = |c: &mut Vec<u32>| {
                                        c.fill(0);
                                        for &(i, val) in context_defaults() {
                                            if let Some(r) = c.get_mut(i as usize) {
                                                *r = val;
                                            }
                                        }
                                    };
                                    match p(2) {
                                        0 => {
                                            clear(&mut ctx);
                                            true
                                        }
                                        1 => {
                                            stack.push(ctx.clone());
                                            true
                                        }
                                        2 => match stack.pop() {
                                            Some(c) => {
                                                ctx = c;
                                                true
                                            }
                                            None => false,
                                        },
                                        3 => {
                                            stack.push(ctx.clone());
                                            clear(&mut ctx);
                                            true
                                        }
                                        _ => false,
                                    }
                                }
                                _ => false,
                            };
                        if !passed {
                            why = 0x100 + (p(1) as usize).min(0x2F);
                            break;
                        }
                    }
                }
                // GPU-side synchronization, CP writes and label waits:
                // passed (they end synchronization-free runs).
                // (Those a run holds, `run_pass`, `run_multi`, leave it open.)
                op::RELEASE_MEM | op::WAIT_REG_MEM | op::WAIT_REG_MEM64 if self.run_pass_here(opcode, &p).is_some() => {}
                op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI if self.run_multi(opcode) => {}
                op::EVENT_WRITE if cross && run_event_kind(n, p(0)).is_some() => crossed = true,
                op::ACQUIRE_MEM if cross && super::tune::run_cross() != 0 && super::fe2::on() => crossed = true,
                op::EVENT_WRITE | op::ACQUIRE_MEM | op::RELEASE_MEM | op::WRITE_DATA | op::WAIT_REG_MEM | op::WAIT_REG_MEM64 => sync = true,
                op::SET_UCONFIG_REG | op::SET_UCONFIG_REG_INDEX => {
                    // (VGT_PRIMITIVE_TYPE: the draws' baked state, `want_gfx`.)
                    let first = p(0) & 0xFFFF;
                    if n >= 2 && (first..first + (n as u32 - 1)).contains(&0x242) {
                        prim = p(1 + (0x242 - first) as u64);
                    }
                }
                op::LOAD_UCONFIG_REG | op::INDEX_TYPE | op::INDEX_BASE | op::INDEX_BUFFER_SIZE | op::NUM_INSTANCES | op::CONTEXT_CONTROL => {}
                op::SET_CONTEXT_REG | op::SET_CONTEXT_REG_INDEX => set(&mut ctx, p(0) & 0xFFFF),
                op::SET_SH_REG | op::SET_SH_REG_INDEX => set(&mut sh, p(0) & 0xFFFF),
                op::LOAD_CONTEXT_REG_INDEX | op::LOAD_SH_REG_INDEX => {
                    // As `load_pairs`: memory holds {offset, value} pairs.
                    let (a, count) = (addr64(p(0), p(1)), p(2) as u64);
                    if count > 0 && !valid(a, 8 * count) {
                        why = END_ARGS;
                        break;
                    }
                    let v = if opcode == op::LOAD_CONTEXT_REG_INDEX { &mut ctx } else { &mut sh };
                    for i in 0..count {
                        let (o, val) = unsafe { (rd32(a + 8 * i), rd32(a + 8 * i + 4)) };
                        if let Some(r) = v.get_mut((o & 0xFFFF) as usize) {
                            *r = val;
                        }
                    }
                }
                op::SET_BASE => {
                    if p(0) != 2 {
                        draw_base = addr64(p(1), p(2));
                    }
                }
                op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT => {
                    if matches!(opcode, op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT) {
                        // As `packet` does: the base vertex and start instance
                        // go to the user SGPRs the packet names.
                        let a = draw_base + p(0) as u64;
                        let (bytes, k) = if opcode == op::DRAW_INDEX_INDIRECT { (20, 3) } else { (16, 2) };
                        if !valid(a, bytes) {
                            why = END_ARGS;
                            break;
                        }
                        let (bv, si) = unsafe { (rd32(a + 4 * k), rd32(a + 4 * (k + 1))) };
                        let (vtx_loc, inst_loc) = (p(1) & 0xFFFF, p(1) >> 16);
                        let ngg = super::shaders::ngg_addr_of(&ScanRegs { sh: &sh, ctx: &ctx });
                        let inst_loc = if inst_loc != 0 { inst_loc } else { crate::hle::libs::agc::instance_offset_slot(ngg).map_or(0, |s| 0x8C + s) };
                        if want_gfx && opcode == op::DRAW_INDEX_INDIRECT && vtx_loc == 0 && (0x8C..0x8C + 32).contains(&inst_loc) && super::tune::cpu_args_base() && super::vk::try_ctx().is_some_and(|c| c.draw_parameters) && !super::shaders::cpu_args_program(ngg) {
                            base_inst = Some((inst_loc - 0x8C) as u16);
                        }
                        if vtx_loc != 0 {
                            if let Some(r) = sh.get_mut(vtx_loc as usize) {
                                *r = bv;
                            }
                        }
                        if inst_loc != 0 && base_inst.is_none() {
                            if let Some(r) = sh.get_mut(inst_loc as usize) {
                                *r = si;
                            }
                        }
                    }
                    let view = ScanRegs { sh: &sh, ctx: &ctx };
                    let ps = super::shaders::ps_addr_of(&view);
                    command = Some([
                        Some(super::shaders::StageRegs::capture(super::shaders::StageKind::Vertex, &view)),
                        (ps != 0).then(|| super::shaders::StageRegs::capture(super::shaders::StageKind::Pixel, &view)),
                    ]);
                    if want_gfx {
                        gfx = Some(super::exec::GfxRegs::capture(&|a| ctx.get(((a - 0x28000) / 4) as usize).copied().unwrap_or(0), prim).with_base_inst(base_inst));
                    }
                }
                op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT => {
                    let initiator = if opcode == op::DISPATCH_DIRECT { p(3) } else if n >= 3 { p(2) } else { p(1) };
                    wave64 = initiator & (1 << 15) == 0;
                    let groups = if opcode == op::DISPATCH_DIRECT { p(0) as u64 * p(1) as u64 * p(2) as u64 } else { 0 };
                    if super::tune::batch_cs() && groups > 0 && groups <= super::exec::BATCH_SMALL {
                        let a = ((sh.get(0x20C).copied().unwrap_or(0) as u64) | ((sh.get(0x20D).copied().unwrap_or(0) as u64 & 0xFF) << 32)) << 8;
                        streak = if streak.0 == a { (a, streak.1 + 1) } else { (a, 1) };
                        if streak.1 == super::exec::BATCH_STREAK && !super::shaders::batch_marked(a) {
                            if super::shaders::mark_batchable(a) {
                                let view = ScanRegs { sh: &sh, ctx: &ctx };
                                super::compile::submit_batched(super::shaders::StageRegs::capture(super::shaders::StageKind::Compute, &view), wave64);
                            }
                            super::exec::BATCHABLE_AHEAD.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    let view = ScanRegs { sh: &sh, ctx: &ctx };
                    command = Some([Some(super::shaders::StageRegs::capture(super::shaders::StageKind::Compute, &view)), None]);
                }
                _ => {
                    why = opcode as usize;
                    break;
                }
            }
            if sync {
                if run_len >= par_min {
                    break;
                }
                run_len = 0;
                crossed = false;
            }
            if let Some(stages) = command {
                if run_len == 0 {
                    run_first = cmds.len();
                }
                run_len += 1;
                let stages = stages.map(|r| r.map(|r| super::ahead::Slot::new(r, wave64)));
                cmds.push(AheadCmd { at, stages, gfx });
            }
            cur = next;
        }
        // A run the workers will record: its commands are theirs.
        if run_len >= par_min {
            cmds.truncate(run_first);
        }
        *self.scan_regs.borrow_mut() = (sh, ctx);
        if CHECKED && cur == end && from < end && why == END_BUFFER {
            super::native_pass::handover::bounded_lookahead(f.fence_epoch);
        }
        (cmds, why, t0.elapsed().as_nanos() as u64)
    }

    /// A command buffer of `size` dwords at `addr` this command processor
    /// runs (`cb_census_on`).
    fn cb_note(&self, addr: u64, size: u32) {
        use std::hash::Hasher;
        if size == 0 || !valid(addr, 4 * size as u64) {
            return;
        }
        let words = unsafe { std::slice::from_raw_parts(addr as *const u32, size as usize) };
        let mut h = super::fx::FxHasher::default();
        hash_words(&mut h, words);
        let contents = h.finish();
        hash_words(&mut h, &self.regs.sh);
        hash_words(&mut h, &self.regs.ctx);
        hash_words(&mut h, &self.regs.uc);
        let with_regs = h.finish();
        h.write_u64(addr);
        let at = h.finish();
        let flip = super::FRAMES.load(Ordering::Relaxed);
        let (c, r, a) = CB_SEEN.with(|m| {
            let mut m = m.borrow_mut();
            if m.len() > 1 << 20 {
                m.clear();
            }
            let mut recent = |k: u64| m.insert(k, flip).is_some_and(|f| f < flip && flip - f <= CB_FLIPS);
            (recent(contents ^ 1), recent(with_regs ^ 2), recent(at ^ 3))
        });
        let s = &CB_CENSUS[self.compute as usize];
        let n = size as u64;
        s[0].fetch_add(1, Ordering::Relaxed);
        s[1].fetch_add(n, Ordering::Relaxed);
        for (k, hit) in [(2, c), (4, r), (6, a)] {
            if hit {
                s[k].fetch_add(1, Ordering::Relaxed);
                s[k + 1].fetch_add(n, Ordering::Relaxed);
            }
        }
    }

    /// Completes recorded GPU work (at synchronization points: the CP waits
    /// for shader work only where the packet stream asks it to).
    fn sync(&mut self) {
        self.fence_pending = false;
        if let Some(e) = self.exec.as_mut() {
            if e.busy() {
                let k = (self.cur_opcode as usize).min(255);
                SYNC_BY_OPCODE[k].fetch_add(1, Ordering::Relaxed);
            }
            e.flush();
        }
    }

    /// Runs a CP memory effect now, or after this queue's outstanding GPU
    /// work and earlier deferred effects. `end_of_pipe` effects (RELEASE_MEM)
    /// always follow the GPU work; other CP writes follow it only after a
    /// partial flush or acquire (otherwise the CP does not wait for shaders),
    /// and later GPU work then waits for them (it may read what they write).
    /// Returns the batch sequence a deferred effect runs after.
    /// A memory write that would be deferred behind earlier GPU work, done by
    /// the GPU in order with it (`Exec::gpu_cp_write`); false: take the CPU
    /// path (switch off, nothing outstanding, or earlier CPU-side effects
    /// still pending, which it must not overtake).
    fn gpu_cp_write(&mut self, a: u64, data: &[u32], label: Option<(u64, u8)>, end_of_pipe: bool) -> bool {
        // Writes recorded into held batches follow the work before them:
        // always recorded into its batch.
        let held = self.held.is_some();
        if !held {
            super::replay::note_cp_write(a, 4 * data.len() as u64);
        }
        let needs_prior = end_of_pipe || self.fence_pending;
        let Some(e) = self.exec.as_mut() else { return false };
        // Nothing outstanding to follow: the CPU performs the write now.
        let refused = if !held && !(e.busy() && (needs_prior || e.deferred_pending())) {
            Some(0)
        } else if !e.gpu_cp_write(a, data, label, end_of_pipe) {
            Some(2)
        } else {
            None
        };
        if let Some(k) = refused {
            if !held {
                super::exec::GPU_CP_REFUSED[k].fetch_add(1, Ordering::Relaxed);
            }
            return false;
        }
        if !end_of_pipe {
            super::exec::CPW_KINDS[self.compute as usize][(held as usize) << 1 | self.fence_pending as usize].fetch_add(1, Ordering::Relaxed);
            if self.fence_pending {
                super::exec::CPW_FENCES[self.compute as usize][self.fence_kind as usize & 127].fetch_add(1, Ordering::Relaxed);
            }
        }
        self.fence_pending = false;
        if held {
            return true;
        }
        // Diagnostics (no latching: the value is not in memory yet).
        let mut g = LAST_WRITE.lock();
        let m = g.get_or_insert_with(Default::default);
        if m.len() > 1 << 16 {
            m.clear();
        }
        m.insert(a & !7, (self.name.clone(), label.map(|l| l.0).unwrap_or(data[0] as u64), self.cur_packet, a));
        true
    }

    fn effect(&mut self, end_of_pipe: bool, write: Option<(u64, u64)>, f: Box<dyn FnOnce() + Send>) -> Option<u64> {
        let publication = write.and_then(|_| obs::sync::Publication::capture())
            .map(|o| (o, self.cur_packet, self.cur_opcode));
        self.effect_with_publication(publication, end_of_pipe, write, f)
    }

    fn effect_with_publication(&mut self, publication: Option<(obs::sync::Publication, u64, u32)>,
        end_of_pipe: bool, write: Option<(u64, u64)>, f: Box<dyn FnOnce() + Send>) -> Option<u64> {
        // (P2: a CP memory write, done now or queued, ends this thread's draw-join run,
        // `joins::cp_event`.)
        if write.is_some() {
            super::joins::cp_event();
        }
        if self.held.is_some() {
            // Held batches: nothing they do may happen before the work they
            // follow (CPU-side effects are not held).
            drop(f);
            self.held_stop("CP effect", self.cur_packet);
            return None;
        }
        if let Some((a, n)) = write {
            super::replay::note_cp_write(a, n);
            super::forward::written(a, n);
            if super::smalltrack::on() {
                super::smalltrack::cp_write(a, n, false);
            }
        }
        // Mirror mode: the pages it changes are copied into the mirror at
        // the next placement over them (`resident::cp_wrote`).
        let f = match write {
            Some((a, n)) if super::resident::mirror_mode() => Box::new(move || {
                f();
                super::resident::cp_wrote(a, n);
            }) as Box<dyn FnOnce() + Send>,
            // Front end 2: the mirror no longer holds what it changed.
            Some((a, n)) if super::fe2::on() => Box::new(move || {
                f();
                super::fe2::invalidate(a, n);
            }) as Box<dyn FnOnce() + Send>,
            _ => f,
        };
        let needs_prior = end_of_pipe || self.fence_pending;
        match self.exec.as_mut() {
            Some(e) if e.busy() && (needs_prior || e.deferred_pending()) => {
                let k = (self.cur_opcode as usize).min(255);
                let why = if end_of_pipe { 0 } else if self.fence_pending { 1 } else { 2 };
                DEFERRED_BY_OPCODE[k][why].fetch_add(1, Ordering::Relaxed);
                self.fence_pending = false;
                let f = match write {
                    Some((a, n)) if super::tune::race_checks() => {
                        let (q, at, op) = (self.name.clone(), self.cur_packet, self.cur_opcode);
                        Box::new(move || {
                            f();
                            cpw_note(&q, a, n, at, op);
                        }) as Box<dyn FnOnce() + Send>
                    }
                    _ => f,
                };
                let f = match (publication, write) {
                    (Some((o, at, opcode)), Some((a, n))) => Box::new(move || {
                        f();
                        o.completed(a, n, at, opcode);
                    }) as Box<dyn FnOnce() + Send>,
                    _ => f,
                };
                e.after_gpu(f, write, !end_of_pipe)
            }
            _ => {
                if needs_prior {
                    self.fence_pending = false;
                }
                f();
                if let Some((a, n)) = write {
                    if let Some((o, at, opcode)) = publication { o.completed(a, n, at, opcode); }
                    cpw_note(&self.name, a, n, self.cur_packet, self.cur_opcode);
                    super::exec::hist_note_cpu(&self.name, a, n);
                }
                None
            }
        }
    }

    /// Makes memory the CP reads now current: completes this queue's GPU
    /// work (and deferred CP writes) that writes into `reads`. Indirect
    /// arguments are typically written by a culling dispatch shortly before;
    /// the draws after the first then find nothing pending.
    fn sync_reads(&mut self, reads: &[(u64, u64)]) -> bool {
        // Past a label wait, a read that dropped a stretch on this label
        // before: the stretch stops before it (the packet runs again once
        // the label passed), keeping what it recorded.
        if let Some(w) = self.past_wait.as_deref() {
            if past_conflicts_hit(w.a, reads) {
                let at = self.cur_packet;
                self.held_stop("a read its label's writer wrote before", at);
                return false;
            }
        }
        if let (Some(e), true) = (self.exec.as_mut(), self.held.is_some()) {
            e.note_held_reads(reads, 4);
        }
        // (`tune run_cross` 3's census of CPU reads of what the run's earlier GPU work writes.)
        if let Some(e) = self.exec.as_mut() {
            let ind = matches!(self.cur_opcode, op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI | op::DISPATCH_INDIRECT);
            e.l3_note(reads, if ind { super::exec::L3_IND } else { super::exec::L3_OTHER }, true);
        }
        if let Some(e) = self.exec.as_mut() {
            let ind = matches!(self.cur_opcode, op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI | op::DISPATCH_INDIRECT);
            super::exec::rd_cp_ind(ind);
            let w = e.flush_if_writes(reads);
            super::exec::rd_cp_ind(false);
            if w {
                let k = (self.cur_opcode as usize).min(255);
                SYNC_BY_OPCODE[k].fetch_add(1, Ordering::Relaxed);
                return true;
            }
        }
        false
    }

    /// `sync_reads` for indirect arguments, counted by its caller (`IAS_*`) for the `indargs` line:
    /// calls, the calls that waited, and the time they waited.
    fn sync_reads_ind(&mut self, reads: &[(u64, u64)], caller: usize) {
        let t = Instant::now();
        super::flipw::set_kind(super::flipw::K_IND_SINGLE + caller);
        let waited = self.sync_reads(reads);
        super::flipw::set_kind(usize::MAX);
        ia(IA_SYNC + caller);
        if waited {
            ia(IA_SYNC_WAIT + caller);
            IA[IA_SYNC_US].fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
    }

    /// Completes all GPU work recorded so far and its deferred effects.
    pub fn finish(&mut self) {
        self.sync();
    }

    /// Hands recorded GPU work to the device without waiting.
    fn submit_gpu(&mut self, why: &'static str) {
        if let Some(e) = self.exec.as_mut() {
            e.submit_for(why);
        }
    }

    /// Executes a dispatch (when GPU execution is enabled).
    /// An indirect dispatch with the GPU reading its arguments (see
    /// `Exec::dispatch_gpu_indirect`); false: not taken.
    fn dispatch_gpu_indirect(&mut self, args: u64, initiator: u32) -> bool {
        if !super::exec::enabled() || self.exec_failed {
            return false;
        }
        let Some(mut e) = self.exec.take() else { return false };
        if self.rcs_cls {
            super::core2::rcsc::lap(super::core2::rcsc::C_FRONT);
            super::native_pass::price::lap(super::core2::rcsc::C_FRONT);
        }
        let taken = e.dispatch_gpu_indirect(self, args, initiator);
        self.exec = Some(e);
        taken
    }

    fn dispatch(&mut self, groups: [u32; 3], initiator: u32) {
        if super::frameprobe::on() && self.name == "gpu-gfx" {
            super::frameprobe::command();
        }
        self.note_run_epoch();
        if !super::exec::enabled() || self.exec_failed {
            self.note("dispatches are decoded but not executed (set DS_GPU=1 to run them)");
            return;
        }
        if self.exec.is_none() {
            match super::exec::Exec::new(&self.name) {
                Ok(e) => self.exec = Some(Box::new(e)),
                Err(e) => {
                    crate::error!("gpu[{}]: no executor: {e}", self.name);
                    self.exec_failed = true;
                    return;
                }
            }
        }
        let mut e = self.exec.take().unwrap();
        super::xwait::note_command(&self.name);
        if self.rcs_cls {
            super::core2::rcsc::lap(super::core2::rcsc::C_FRONT);
            super::native_pass::price::lap(super::core2::rcsc::C_FRONT);
        }
        e.dispatch(self, groups, initiator);
        self.exec = Some(e);
        self.split_if_due();
    }

    /// Resets the context registers to their clear-state values: zero, except
    /// the registers with a non-zero Agc register default (assumed to be the
    /// hardware clear state; e.g. CB_COLOR_CONTROL = 0x00CC0010, scissor
    /// bottom-right corners 0x40004000: the title leaves these unprogrammed
    /// for ordinary draws).
    fn clear_context(&mut self) {
        self.regs.ctx.fill(0);
        self.regs.reset_context_validity();
        self.ctx_dirty = true;
        for &(i, val) in context_defaults() {
            self.set_reg(Space::Ctx, i, val);
        }
    }

    /// The whole state now, as `walk_state` follows it (`gpu::frameprobe`).
    pub fn walk_start(&self) -> WalkState {
        WalkState { st: self.chunk_state(), stack: self.ctx_stack.clone(), unknown: Vec::new(), labels: Vec::new(), flip: None }
    }

    /// Applies the state effects of the packets in [addr, addr + 4 size) to
    /// `w` as `run` would, without executing anything: Ok(true) at a FLIP
    /// (the walk stops before it), Ok(false) at the buffer's end, Err at a
    /// packet whose effect cannot be known before it executes (COND_EXEC
    /// reads memory GPU work may write, an indirect buffer, a bad packet).
    /// The user SGPRs indirect draws set from their arguments (memory GPU
    /// work writes) are listed in `unknown`.
    pub fn walk_state(w: &mut WalkState, addr: u64, size: u32) -> Result<bool, &'static str> {
        let f = Fetched::new(addr, size);
        let end = addr + 4 * size as u64;
        let mut cur = addr;
        while cur < end {
            if !valid(cur, 4) {
                return Err("outside guest memory");
            }
            let h = f.rd(cur);
            match h >> 30 {
                3 => {}
                2 => {
                    cur += 4;
                    continue;
                }
                0 => {
                    cur += 4 * (((h >> 16) & 0x3FFF) as u64 + 2);
                    continue;
                }
                _ => return Err("bad packet header"),
            }
            let count = (h >> 16) & 0x3FFF;
            let opcode = (h >> 8) & 0xFF;
            if count == 0x3FFF {
                cur += 4;
                continue;
            }
            let n = count as u64 + 1;
            if !valid(cur, 4 * (n + 1)) {
                return Err("packet outside guest memory");
            }
            let at = cur;
            let p = |i: u64| f.rd(at + 4 * (1 + i));
            if Self::walk_packet::<false>(w, opcode, n, at, &p)? {
                return Ok(true);
            }
            cur = at + 4 * (n + 1);
        }
        Ok(false)
    }

    /// One packet of `walk_state`'s walk: Ok(true) at a FLIP (the walk stops before it).
    pub(super) fn walk_packet<const REC: bool>(w: &mut WalkState, opcode: u32, n: u64, at: u64, p: &dyn Fn(u64) -> u32) -> Result<bool, &'static str> {
        {
            match opcode {
                op::NOP if n >= 2 && p(0) == DS_MAGIC => match p(1) {
                    pop::FLIP => {
                        w.flip = Some((at, 4 * (n + 1)));
                        return Ok(true);
                    }
                    pop::CONTEXT_STATE if n >= 3 => match p(2) {
                        0 => walk_clear(&mut w.st),
                        1 => w.stack.push(w.st.regs.save_context()),
                        2 => match w.stack.pop() {
                            Some(c) => w.st.regs.restore_context(c),
                            None => return Err("context state pop without push"),
                        },
                        3 => {
                            w.stack.push(w.st.regs.save_context());
                            walk_clear(&mut w.st);
                        }
                        _ => return Err("unknown context state operation"),
                    },
                    _ => {}
                },
                op::CLEAR_STATE => walk_clear(&mut w.st),
                op::WRITE_DATA => {
                    let c = p(0);
                    let (dst, no_incr, count) = ((c >> 8) & 0xF, (c >> 16) & 1 != 0, n.saturating_sub(3));
                    let a = addr64(p(1), p(2));
                    match dst {
                        0 => return Err("WRITE_DATA to registers"),
                        1 | 2 | 5 if count > 0 => match (count, no_incr) {
                            (1, _) => w.labels.push((a, p(3) as u64, 4)),
                            (2, false) => w.labels.push((a, p(3) as u64 | (p(4) as u64) << 32, 8)),
                            (_, true) => w.labels.push((a, p(2 + count) as u64, 4)),
                            _ => w.labels.extend((0..count).map(|i| (a + 4 * i, p(3 + i) as u64, 4u8))),
                        },
                        _ => {}
                    }
                }
                op::RELEASE_MEM => {
                    let a = addr64(p(2) & !3, p(3));
                    match (p(1) >> 29) & 7 {
                        1 => w.labels.push((a, p(4) as u64, 4)),
                        2 => w.labels.push((a, addr64(p(4), p(5)), 8)),
                        3 | 4 => w.labels.push((a, 0, 0)),
                        _ => {}
                    }
                }
                op::COPY_DATA if (p(0) >> 8) & 0xF == 0 => return Err("COPY_DATA to a register"),
                op::COND_EXEC => return Err("COND_EXEC"),
                op::INDIRECT_BUFFER => return Err("indirect buffer"),
                op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT if WALK_IND.with(|c| c.get()) && ind_eligible(&w.st, opcode, p) => {
                    Self::apply_state::<REC>(&mut w.st, opcode, n, p);
                }
                op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT => {
                    let (vtx_loc, inst_loc) = (p(1) & 0xFFFF, p(1) >> 16);
                    let inst_loc = if inst_loc != 0 {
                        inst_loc
                    } else {
                        let r = ScanRegs { sh: &w.st.regs.sh, ctx: &w.st.regs.ctx };
                        crate::hle::libs::agc::instance_offset_slot(super::shaders::ngg_addr_of(&r)).map_or(0, |s| 0x8C + s)
                    };
                    for r in [vtx_loc, inst_loc] {
                        if r != 0 && !w.unknown.contains(&r) {
                            w.unknown.push(r);
                        }
                    }
                    Self::apply_state::<REC>(&mut w.st, opcode, n, p);
                }
                _ => Self::apply_state::<REC>(&mut w.st, opcode, n, p),
            }
        }
        Ok(false)
    }

    /// Diagnostics (`tune split_every`): ends the graphics queue's batch
    /// after every N commands recorded serially.
    fn split_if_due(&mut self) {
        let n = super::tune::split_every();
        if n == 0 || self.compute || self.par.is_some() {
            return;
        }
        if let Some(e) = self.exec.as_mut() {
            if e.serial_batch_len() as u64 >= n {
                SPLITS.fetch_add(1, Ordering::Relaxed);
                e.submit_for("split (diagnostics)");
            }
        }
    }

    /// Executes a draw (when GPU execution is enabled).
    /// A command of the serial run being watched (`RUN_EPOCHS`).
    fn note_run_epoch(&mut self) {
        if let Some((end, ep, t)) = self.run_watch {
            if self.cur_packet < end {
                RUN_EPOCHS[1].fetch_add(1, Ordering::Relaxed);
                if super::precache::epoch() as u32 == ep {
                    RUN_EPOCHS[2].fetch_add(1, Ordering::Relaxed);
                }
                RUN_EPOCHS[3].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            } else {
                self.run_watch = None;
            }
        }
    }

    fn draw(&mut self, args: super::exec::DrawArgs) {
        if super::frameprobe::on() && self.name == "gpu-gfx" {
            super::frameprobe::command();
        }
        let laps = (!self.compute && super::tune::cp_classes()).then(|| {
            IDRAW_GROUP.with(|g| g.set(if !self.main_gfx { 2 } else if self.past_wait.is_some() { 1 } else { 0 }));
            Instant::now()
        });
        let _every = EveryLap(laps);
        self.note_run_epoch();
        if !super::exec::enabled() || self.exec_failed {
            self.note("draws are decoded but not rendered (set DS_GPU=1 to render them)");
            return;
        }
        if self.exec.is_none() {
            match super::exec::Exec::new(&self.name) {
                Ok(e) => self.exec = Some(Box::new(e)),
                Err(e) => {
                    crate::error!("gpu[{}]: no executor: {e}", self.name);
                    self.exec_failed = true;
                    return;
                }
            }
        }
        // Measurement: draws with the last draw's context registers (and
        // programs and primitive type), as a draw that took its targets,
        // dynamic state and pipeline from the last one could.
        let progs = (super::shaders::ngg_addr(self), super::shaders::ps_addr(self), self.reg(Space::Uc, 0x242));
        DRAW_STATE[0].fetch_add(1, Ordering::Relaxed);
        // (The context registers and the primitive type alone: `Exec::draw_same_ctx`.)
        let same_ctx = !self.ctx_dirty && progs.2 == self.last_draw_progs.2;
        if self.ctx_dirty || std::mem::take(&mut self.ps_dirty) || self.ps_epoch == 0 {
            self.ps_epoch = PS_EPOCH.fetch_add(1, Ordering::Relaxed) + 1;
        }
        let same = same_ctx && progs == self.last_draw_progs;
        if !self.ctx_dirty {
            DRAW_STATE[1].fetch_add(1, Ordering::Relaxed);
            if same {
                DRAW_STATE[2].fetch_add(1, Ordering::Relaxed);
            }
        }
        // Runs of such draws (batching candidates), by length.
        if same {
            self.same_run += 1;
        } else {
            note_draw_run(self.same_run);
            self.same_run = 1;
        }
        self.ctx_dirty = false;
        self.last_draw_progs = progs;
        super::xwait::note_command(&self.name);
        let mut e = self.exec.take().unwrap();
        e.draw_same = same;
        e.draw_same_ctx = same_ctx;
        e.ps_epoch = self.ps_epoch;
        if self.rcs_cls {
            super::core2::rcsc::lap(super::core2::rcsc::C_FRONT);
            super::native_pass::price::lap(super::core2::rcsc::C_FRONT);
        }
        self.last_draw = e.draw(self, args);
        self.exec = Some(e);
        self.split_if_due();
    }

    /// Whether a packet leaves the draw state as the last draw had it (a
    /// repeat of that draw stays possible, `tune draw_repeat`): indexed
    /// indirect draws, plain NOPs, and register writes and loads and index
    /// or base settings that only write the values already there.
    fn keeps_repeat(&self, opcode: u32, n: u64, p: &dyn Fn(u64) -> u32) -> bool {
        let same = |space: Space| {
            let first = p(0) & 0xFFFF;
            (1..n).all(|i| self.reg(space, first + (i - 1) as u32) == p(i))
        };
        // {offset, value} pairs in memory, as `load_pairs` reads them.
        let same_pairs = |space: Space| {
            let (a, k) = (addr64(p(0), p(1)), p(2) as u64);
            k <= 4096 && valid(a, 8 * k.max(1)) && (0..k).all(|i| unsafe { self.reg(space, rd32(a + 8 * i) & 0xFFFF) == rd32(a + 8 * i + 4) })
        };
        match opcode {
            op::DRAW_INDEX_INDIRECT => true,
            op::NOP => !(n >= 2 && p(0) == DS_MAGIC),
            op::SET_CONTEXT_REG => same(Space::Ctx),
            op::SET_SH_REG => same(Space::Sh),
            op::SET_UCONFIG_REG => same(Space::Uc),
            op::LOAD_CONTEXT_REG_INDEX => same_pairs(Space::Ctx),
            op::LOAD_SH_REG_INDEX => same_pairs(Space::Sh),
            op::LOAD_UCONFIG_REG => same_pairs(Space::Uc),
            op::INDEX_BASE => self.index_base == addr64(p(0), p(1)),
            op::INDEX_BUFFER_SIZE => self.index_count == p(0),
            op::NUM_INSTANCES => self.num_instances == p(0).max(1),
            op::SET_BASE => (if p(0) == 2 { self.dispatch_indirect_base } else { self.draw_indirect_base }) == addr64(p(1), p(2)),
            _ => false,
        }
    }

    /// Whether an indexed indirect draw whose arguments the CPU reads hands
    /// the start instance over as Vulkan's first instance (`tune
    /// cpu_args_base`): no base-vertex word, a start-instance word among the
    /// vertex stage's user data, draw parameters, a vertex program not known
    /// to need the word on the CPU; not while a frame is captured.
    #[inline]
    fn cpu_args_base_ok(&self, vtx_loc: u32, inst_loc: u32) -> bool {
        // (The predicate is `part::base_ok`, shared with the native preflight.)
        base_ok(&LiveSh(self), vtx_loc, inst_loc)
    }

    /// Restore CP draw state after a native prefix in this command buffer.
    /// Its register writes have already been applied member by member.
    fn close_c3_graphics(&mut self) {
        self.repeat_ok = false;
        self.ctx_dirty = true;
        self.ps_dirty = true;
        self.same_run = 0;
        self.last_draw_progs = (0, 0, 0);
        if let Some(exec) = &mut self.exec { exec.invalidate_c3_graphics(); }
    }

    /// C2-W: a state packet the open native span owns is skipped here and held in the span's record.
    /// One it does not expect hands back what the span holds, in order, and runs old with the rest.
    /// What the old core then runs inside the range is D1's (`native_span_old`): a skipped packet never gets there.
    fn native_span_skip<const STREAMOUT: bool>(&mut self, at: u64, h: u32, n: u64, p: &dyn Fn(u64) -> u32) -> bool {
        use super::native_pass::direct::span::{Fetch, Op, Own, census_space};
        match self.native_span.own_fetch(at, Fetch { header: h, len: n, payload: p }) {
            Own::No => {}
            Own::Yes(index) => {
                if STREAMOUT {
                    for write in self.native_span.writes_of(index) {
                        if let Op::Reg { space, index, value } = *write {
                            super::native_pass::setters::streamout_write(space, index, Some(value));
                        }
                    }
                }
                if let Some(census) = census_space(h).and_then(|space| self.setter_packet(space)) {
                    for write in self.native_span.writes_of(index) {
                        if let Op::Reg { space, index, value } = *write { census.write(space, index, value); }
                    }
                }
                return true;
            }
            Own::Differs => self.native_span_failed(Refusal::SpanStateDiffers),
            Own::DrawLocation(reason) => self.native_span_failed(reason),
            Own::Unchecked => self.native_span_failed(Refusal::PacketConsumedUnchecked),
        }
        self.native_span_old(at, h, (h >> 8) & 0xff == op::NOP && n >= 2 && p(0) == DS_MAGIC);
        false
    }

    fn native_span_unchecked(&mut self, at: u64) {
        if self.native_span.unchecked(at) { self.native_span_failed(Refusal::PacketConsumedUnchecked); }
    }

    fn native_span_failed(&mut self, reason: Refusal) {
        self.native_span.break_with(reason);
        if !super::native_pass::packet::span_fault(self, reason) {
            let _ = C3Port::hand_back(self, false);
        }
    }

    /// C3: a chunk ends with a span open (a late hand-back): what it holds goes to the CP before the chunk's state is read.
    fn span_chunk_end(&mut self) {
        if self.native_span.hi == 0 { return; }
        let back = C3Port::hand_back(self, true);
        super::native_pass::direct::span::note_late(back);
    }

    /// D1: the old core runs this packet inside the range. `private` is a NOP the old core runs as a private packet.
    fn native_span_old(&mut self, at: u64, h: u32, private: bool) { self.native_span.classify(at, h, private); }

    fn apply_c3_sh(&mut self, writes: SavedDrawSh) {
        for (register, value) in writes.0.into_iter().flatten() {
            self.set_reg(Space::Sh, register, value);
        }
    }

    /// An indexed indirect draw whose arguments the CPU read (`w`): the
    /// start instance as Vulkan's first instance, the vertex stage taking
    /// its user-data word from gl_BaseInstance (`tune cpu_args_base`); a
    /// repeat of the draw before when it can be (`tune draw_repeat`), else
    /// recorded in full; a vertex stage that needs the word on the CPU gets
    /// it in its register as before. The outcome.
    fn draw_cpu_args_base(&mut self, gate: u32, w: [u32; 5], sz: u32, inst_loc: u32, a7: bool) -> std::borrow::Cow<'static, str> {
        const GS_USER_DATA: u32 = 0x8C;
        let index = (self.index_base + w[2] as u64 * sz as u64, sz);
        let laps = (!self.compute && super::tune::cp_classes()).then(Instant::now);
        if std::mem::take(&mut self.repeat_ok) && super::tune::draw_repeat() {
            // (The pass census: a repeat's time by its pass, `exec::pass_note` kind 3.)
            let census = super::exec::prog_census().then(|| (super::exec::pass_key(self), Instant::now()));
            // (L2W witness_b: the repeat has no DecodedDraw; the packet takes the depth format
            // the registers configure and the executor's viewport instead.)
            {
                // (witness_b only: the capture is timed in the compare group, off the B7 sum.)
                let witness = super::native_pass::packet::inherited_witness_cost(||
                    self.exec.as_ref().map(|exec| exec.inherited_raster_depth(self)));
                if witness.is_some() && self.exec.is_some() {
                    super::native_pass::packet::configured_depth(super::exec::depth_surface(self).map(|surface| surface.format.as_raw()));
                    super::native_pass::packet::clip(self.reg(Space::Ctx, 0x204));
                    if let Some(e) = self.exec.as_ref() { e.note_inherited_viewport(); }
                }
            }
            if let Some(e) = self.exec.as_mut() {
                if e.draw_repeat_cpu(index, w[0], w[1], w[3] as i32, w[4], a7) {
                    if gate & super::native_pass::PACKET_WALKS != 0 {
                        super::native_pass::rres_w2::repeat_draw();
                    }
                    if gate & super::native_pass::OLDCORE_WALKS != 0 {
                        super::native_pass::oldcore::repeat_path();
                    }
                    if let Some(((depth, key), t)) = census {
                        super::exec::pass_note(e.prog_class(), depth, key, 3, t.elapsed().as_nanos() as u64);
                    }
                    // (Stage preparations made ahead for it are not used.)
                    let _ = self.take_ahead();
                    self.repeat_ok = true;
                    self.split_if_due();
                    if self.rcs_cls {
                        super::core2::rcsc::lap(super::core2::rcsc::C_IND);
                        super::native_pass::price::lap(super::core2::rcsc::C_IND);
                    }
                    idraw_part(2, laps);
                    return std::borrow::Cow::Borrowed("drawn (repeating the draw before)");
                }
            }
        }
        let _full = FullLap(laps);
        self.draw(super::exec::DrawArgs { a7, count: w[0], instances: w[1], index: Some(index), base_vertex: Some(w[3] as i32), first_instance: w[4], base_inst: Some((inst_loc - GS_USER_DATA) as u16), card: None });
        if self.last_draw == super::exec::NEEDS_CPU_ARGS {
            ia(IA_ARGBASE + 2);
            // The start instance in its register, as before.
            self.set_reg(Space::Sh, inst_loc, w[4]);
            self.draw(super::exec::DrawArgs { a7, count: w[0], instances: w[1], index: Some(index), base_vertex: Some(w[3] as i32), first_instance: 0, base_inst: None, card: None });
            if self.rcs_cls {
                super::core2::rcsc::lap(super::core2::rcsc::C_IND);
                super::native_pass::price::lap(super::core2::rcsc::C_IND);
            }
            return std::mem::take(&mut self.last_draw);
        }
        self.repeat_ok = super::tune::draw_repeat() && self.exec.as_ref().is_some_and(|e| e.repeat_ready());
        if self.rcs_cls {
            super::core2::rcsc::lap(super::core2::rcsc::C_IND);
            super::native_pass::price::lap(super::core2::rcsc::C_IND);
        }
        std::mem::take(&mut self.last_draw)
    }

    /// Whether this (main) command processor is recording its own chunk of a
    /// parallel run (profile: draw kinds).
    pub(super) fn in_parallel_run(&self) -> bool {
        self.par.is_some()
    }

    /// The graphics CP's part of its stream for `tune ballast_at` bits 5-8
    /// (`exec::ballast_cp`): 5 past a label wait, 6 past a parallel run, 7
    /// its own chunk of a run, 8 the rest (serial); other executors none.
    pub(super) fn ballast_part(&self) -> u8 {
        if !self.main_gfx {
            0
        } else if self.past_wait.is_some() {
            5
        } else if self.past.is_some() {
            6
        } else if self.par.is_some() {
            7
        } else {
            8
        }
    }

    /// Whether this is the graphics queue's main command processor (not a
    /// parallel worker or a compute queue's).
    pub(super) fn is_main_gfx(&self) -> bool {
        self.main_gfx
    }

    /// The packet being executed (its address).
    pub(super) fn packet_addr(&self) -> u64 {
        self.cur_packet
    }

    /// START_INST_LOC for an indirect draw packet that names none (our Agc
    /// builders): the SH register of the bound primitive shader's
    /// instance-offset user SGPR (its shader object declares it, see
    /// `agc::instance_offset_slot`), else 0 (none: the start instance then
    /// stays part of the instance id, as in Vulkan).
    fn instance_offset_loc(&self) -> u32 {
        const GS_USER_DATA: u32 = 0x8C;
        crate::hle::libs::agc::instance_offset_slot(super::shaders::ngg_addr(self)).map_or(0, |s| GS_USER_DATA + s)
    }

    /// Whether an indexed indirect draw's arguments (`first` index, `count`
    /// indices) run past the bound index buffer (INDEX_BUFFER_SIZE, in
    /// indices; 0: not set, not checked). No draw the title makes does: past
    /// the buffer the hardware fetches index 0 (degenerate triangles at
    /// best).
    fn index_args_past(&self, w: &[u32; 5]) -> bool {
        self.index_count != 0 && w[2] as u64 + w[0] as u64 > self.index_count as u64
    }

    /// An indexed indirect draw's record at `a` as read (`w`), checked: such
    /// a record running past its index buffer (`index_args_past`) is words
    /// read before the title or the GPU wrote them (0.7-3.2 billion indices
    /// with float bit patterns for counts and base vertices, every time
    /// before a device loss of 2026-11-07 to 11-09: FINDINGS.md 2026-11-09;
    /// drawing them runs past the driver's timeout). It is read again for up
    /// to 2 ms (the title's CPU filling it meanwhile: drawn as it then
    /// reads), else the draw is dropped (None). Both counted, the first 16 of
    /// each logged.
    fn checked_index_args(&self, a: u64, w: [u32; 5]) -> Option<[u32; 5]> {
        if !self.index_args_past(&w) {
            return Some(w);
        }
        super::exec::watch_note(|| format!("{} (a guarded draw record read: {w:?})", self.name), a, 20);
        super::exec::watch_dump(&format!("the guarded record at {a:#x}"));
        let t0 = Instant::now();
        let mut now = w;
        while t0.elapsed() < std::time::Duration::from_millis(2) {
            std::hint::spin_loop();
            now = unsafe { [rd32(a), rd32(a + 4), rd32(a + 8), rd32(a + 12), rd32(a + 16)] };
            if !self.index_args_past(&now) {
                let n = ARGS_BEYOND[1].fetch_add(1, Ordering::Relaxed);
                if n < 16 {
                    crate::warn!(
                        "gpu[{}]: indexed indirect draw's arguments at {a:#x} (packet {:#x}) ran past its index buffer ({:#x}, {} indices) as {w:?} and read {now:?} after {} us: drawn so (the last wait passed: kind {}, function {}, on a GPU write {})",
                        self.name,
                        self.cur_packet,
                        self.index_base,
                        self.index_count,
                        t0.elapsed().as_micros(),
                        self.last_wait_kind as char,
                        self.last_wait_func,
                        self.last_wait_gpu
                    );
                }
                return Some(now);
            }
        }
        let n = ARGS_BEYOND[0].fetch_add(1, Ordering::Relaxed);
        if n < 16 {
            crate::warn!(
                "gpu[{}]: indexed indirect draw dropped at packet {:#x}: arguments at {a:#x} {w:?} (after 2 ms {now:?}) run past its index buffer ({:#x}, {} indices; the last wait passed: kind {}, function {}, on a GPU write {})",
                self.name,
                self.cur_packet,
                self.index_base,
                self.index_count,
                self.last_wait_kind as char,
                self.last_wait_func,
                self.last_wait_gpu
            );
        }
        None
    }

    /// DRAW_INDIRECT_MULTI / DRAW_INDEX_INDIRECT_MULTI: draws described by
    /// consecutive argument records. gfx9+ layout (Mesa radeonsi and the Agc
    /// builders emit it): data offset; BASE_VTX_LOC; START_INST_LOC;
    /// DRAW_INDEX_LOC [15:0] | bit 30 count from memory | bit 31 draw index
    /// enable; count; count address lo/hi; stride; initiator. Each draw gets
    /// its base vertex, start instance and draw index in the user SGPRs the
    /// packet names. Returns the outcome summary.
    fn draw_indirect_multi(&mut self, indexed: bool, p: &dyn Fn(u64) -> u32, a7: bool) -> String {
        if let Some(r) = self.ind_card_multi(indexed, p, a7) {
            return r;
        }
        // (A recorder never reads the records on the CPU: the walk planned this draw as read on the
        // card, so a refusal gives the piece back before any register is set or record read.)
        if self.core2_rec && super::tune::core2_ind() != 0 {
            self.ind_refused();
            return "given back (the card path refused)".into();
        }
        if (self.core2 || self.core2_rec) && super::tune::core2_ind() != 0 {
            super::core2::ind::count(super::core2::ind::I_CPU_READS);
        }
        let (vtx_loc, inst_loc, id_loc) = (p(1) & 0xFFFF, p(2) & 0xFFFF, p(3) & 0xFFFF);
        let inst_loc = if inst_loc != 0 { inst_loc } else { self.instance_offset_loc() };
        let id_enable = p(3) & (1 << 31) != 0;
        let mut count = p(4);
        let mut observed_count = obs::U;
        let mut count_unreadable = false;
        let mut count_src = format!("max {count}");
        MDI_PACKETS.fetch_add(1, Ordering::Relaxed);
        if p(3) & (1 << 30) != 0 {
            MDI_COUNT_FROM_MEMORY.fetch_add(1, Ordering::Relaxed);
            // The count may have been written by earlier GPU work.
            let ca = addr64(p(5), p(6));
            self.sync_reads_ind(&[(ca, 4)], IAS_MCOUNT);
            let mem = if valid(ca, 4) { Some(unsafe { rd32(ca) }) } else { None };
            count_src = format!("max {count}, memory {ca:#x} = {mem:?}");
            count = mem.map_or(0, |m| count.min(m));
            if obs::history(obs::group::LOWER) {
                observed_count = ca;
                count_unreadable = mem.is_none();
            }
        }
        let capturing = super::capture::capturing();
        let mut subs: Vec<String> = Vec::new();
        let rec = if indexed { 20 } else { 16 };
        let stride = if p(7) != 0 { p(7) as u64 } else { rec };
        {
            let first = self.draw_indirect_base + p(0) as u64;
            let ta = super::exec::draw::trace_args_addr();
            if ta != 0 && first & !0xFFF == ta & !0xFFF {
                let w: Vec<u32> = (0..(count.min(4) as u64 * stride / 4).max(5)).map(|k| first + 4 * k).filter(|&x| valid(x, 4)).map(|x| unsafe { rd32(x) }).collect();
                crate::info!("trace args {first:#x} [{}] for flip {}: multi ({count_src}, stride {stride}) {w:?} vs {:#x}", self.name, crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) + 1, super::shaders::ngg_addr(self));
            }
        }
        // So may the arguments.
        if count > 0 {
            let first = self.draw_indirect_base + p(0) as u64;
            self.sync_reads_ind(&[(first, (count.min(1 << 16) as u64 - 1) * stride + rec)], IAS_MREC);
        }
        let size = if indexed { self.index_size() } else { Some(0) };
        let Some(sz) = size else {
            obs::execution::note_disposition(obs::code::kind::DRAW, obs::code::disposition::UNSUPPORTED);
            self.note("draws with 8-bit indices are not rendered yet");
            return "not executed (8-bit indices)".into();
        };
        let (mut drawn, mut outcome) = (0u32, String::new());
        if count == 0 && obs::history(obs::group::LOWER) {
            let parent = obs::current();
            if parent != 0 {
                let _excluded = obs::timing::exclude();
                let (cardinality, disposition) = if count_unreadable {
                    (obs::U, obs::code::disposition::INVALID)
                } else {
                    (0, obs::code::disposition::NO_OP)
                };
                let record = obs::execution::Record { ordinal: obs::U, args: obs::U, arg_bytes: obs::U, count: observed_count, cardinality };
                record.outcome(parent, obs::code::kind::DRAW, disposition, obs::U, obs::U);
            }
        }
        obs::timing::mark_if_enabled(super::core2::rcsc::C_IND);
        for i in 0..count.min(1 << 16) {
            let _timing = if obs::history(obs::group::LOWER) {
                obs::timing::Timer::begin(obs::current(), obs::code::kind::DRAW, i.into(), false)
            } else {
                None
            };
            let a = self.draw_indirect_base + p(0) as u64 + i as u64 * stride;
            let _record = if obs::history(obs::group::LOWER) {
                Some(obs::execution::Record { ordinal: i.into(), args: a, arg_bytes: rec, count: observed_count, cardinality: count.min(1 << 16).into() }.scope())
            } else {
                None
            };
            if !valid(a, rec) {
                obs::timing::mark_if_enabled(super::core2::rcsc::C_IND);
                obs::execution::note_disposition(obs::code::kind::DRAW, obs::code::disposition::INVALID);
                break;
            }
            let w = unsafe { [rd32(a), rd32(a + 4), rd32(a + 8), rd32(a + 12), if indexed { rd32(a + 16) } else { 0 }] };
            ia(IA_MDI);
            if capturing && subs.len() < 8 {
                subs.push(format!("{:?}", &w[..rec as usize / 4]));
            }
            let w = if indexed {
                match self.checked_index_args(a, w) {
                    Some(w) => w,
                    None => {
                        obs::timing::mark_if_enabled(super::core2::rcsc::C_IND);
                        obs::execution::note_disposition(obs::code::kind::DRAW, obs::code::disposition::REJECTED);
                        continue;
                    }
                }
            } else {
                w
            };
            if indexed {
                ia_index(w[0], self.index_count, sz);
            }
            let (args, bv, si) = if indexed {
                (super::exec::DrawArgs { a7, count: w[0], instances: w[1], index: Some((self.index_base + w[2] as u64 * sz as u64, sz)), base_vertex: Some(w[3] as i32), first_instance: w[4], base_inst: None, card: None }, w[3], w[4])
            } else {
                (super::exec::DrawArgs { a7, count: w[0], instances: w[1], index: None, base_vertex: Some(w[2] as i32), first_instance: w[3], base_inst: None, card: None }, w[2], w[3])
            };
            if vtx_loc != 0 {
                self.set_reg(Space::Sh, vtx_loc, bv);
                ia(IA_SGPR);
            }
            let mut args = args;
            if inst_loc != 0 {
                self.set_reg(Space::Sh, inst_loc, si);
                ia(IA_SGPR + 1);
                args.first_instance = 0;
            }
            if id_enable && id_loc != 0 {
                self.set_reg(Space::Sh, id_loc, i);
                ia(IA_SGPR + 2);
            }
            obs::timing::mark_if_enabled(super::core2::rcsc::C_IND);
            if args.count == 0 || args.instances == 0 {
                obs::execution::note_disposition(obs::code::kind::DRAW, obs::code::disposition::NO_OP);
                ia(IA_MDI + 1);
                continue;
            }
            self.draw(args);
            drawn += 1;
            MDI_DRAWS.fetch_add(1, Ordering::Relaxed);
            if self.last_draw == "drawn" {
                ia(IA_DRAWN + 2);
            }
            outcome = std::mem::take(&mut self.last_draw).into_owned();
        }
        let detail = if capturing { format!(" [count {count_src}, stride {stride}, args {}]", subs.join(" ")) } else { String::new() };
        format!("{drawn} of {count} draws ({}){detail}", if drawn > 0 { outcome } else { "none".into() })
    }

    /// Smallest and largest index of `count` indices from `start` of the
    /// bound index buffer, and the first ones (frame captures).
    fn index_range(&self, start: u32, count: u32) -> String {
        let Some(sz) = self.index_size() else { return String::new() };
        let a = self.index_base + start as u64 * sz as u64;
        let n = count.min(1 << 20) as u64;
        if n == 0 || !guest_readable(a, n * sz as u64) {
            return " indices unreadable".into();
        }
        let get = |i: u64| unsafe { if sz == 2 { (rd32((a + 2 * i) & !3) >> (((a + 2 * i) & 2) * 8)) & 0xFFFF } else { rd32(a + 4 * i) } };
        let (mut lo, mut hi) = (u32::MAX, 0);
        for i in 0..n {
            let v = get(i);
            lo = lo.min(v);
            hi = hi.max(v);
        }
        let head: Vec<String> = (0..n.min(6)).map(|i| get(i).to_string()).collect();
        format!(" indices {lo}..{hi} [{}]", head.join(" "))
    }

    /// Whether a packet with the predicate bit executes under the current
    /// SET_PREDICATION state, and what the predicate read (None: no
    /// predication). ZPASS / PRIMCOUNT: begin/end counter pairs (16 bytes per
    /// render backend, bit 63 valid); BOOL64 / BOOL32: a value in memory.
    fn pred_value(&self) -> Option<(bool, String)> {
        let pr = self.pred?;
        let (visible, what) = match pr.op {
            1 | 2 => {
                if !guest_readable(pr.addr, 16 * 16) {
                    return Some((true, format!("zpass {:#x} unreadable", pr.addr)));
                }
                let (mut sum, mut valid) = (0u64, 0);
                for rb in 0..16u64 {
                    let (b, e) = unsafe { (rd64(pr.addr + 16 * rb), rd64(pr.addr + 16 * rb + 8)) };
                    if b >> 63 != 0 && e >> 63 != 0 {
                        valid += 1;
                        sum += (e & !(1 << 63)).wrapping_sub(b & !(1 << 63));
                    }
                }
                (sum > 0, format!("zpass {sum} ({valid} valid pairs)"))
            }
            3 => {
                let v = if guest_readable(pr.addr, 8) { unsafe { rd64(pr.addr) } } else { 0 };
                (v != 0, format!("bool64 {v:#x}"))
            }
            4 => {
                let v = if guest_readable(pr.addr, 4) { unsafe { rd32(pr.addr) } } else { 0 };
                (v != 0, format!("bool32 {v:#x}"))
            }
            o => return Some((true, format!("op {o}"))),
        };
        Some((if pr.cond == 1 { visible } else { !visible }, what))
    }

    /// Index size in bytes (VGT_INDEX_TYPE), None for 8-bit indices.
    fn index_size(&self) -> Option<u32> {
        super::desc::index_element_width(self.reg(Space::Uc, crate::hle::libs::agc_cmd::REG_VGT_INDEX_TYPE))
    }

    fn native_index_operands(&self, offset: u32) {
        use super::native_pass::witness as np;
        np::operands(np::IndirectOperands {
            base: self.draw_indirect_base, offset, index_base: self.index_base,
            index_count: self.index_count, index_width: self.index_size(), instance_location: None,
            words: None,
        });
    }

    fn note(&mut self, what: &'static str) {
        if self.notes_seen.insert(what) {
            crate::info!("gpu[{}]: {what}", self.name);
        }
    }

    fn set_reg(&mut self, space: Space, index: u32, value: u32) {
        if super::frameprobe::on() && self.name == "gpu-gfx" {
            super::frameprobe::reg_written(match space {
                Space::Ctx => 0,
                Space::Sh => 1,
                Space::Uc => 2,
            }, index);
        }
        let (v, n) = match space {
            Space::Ctx => (&mut self.regs.ctx, CTX_DWORDS),
            Space::Sh => (&mut self.regs.sh, SH_DWORDS),
            Space::Uc => (&mut self.regs.uc, UC_DWORDS),
        };
        if (index as usize) < n {
            if space == Space::Ctx && v[index as usize] != value {
                self.ctx_dirty = true;
            }
            if space == Space::Sh && (0x08..0x2C).contains(&index) && v[index as usize] != value {
                self.ps_dirty = true;
            }
            v[index as usize] = value;
            if self.regs.track_validity {
                self.regs.mark_written(space, index as usize, index as usize + 1);
            }
            note_high(space, index as usize);
        }
    }

    pub fn num_instances(&self) -> u32 {
        self.num_instances
    }

    pub fn reg(&self, space: Space, index: u32) -> u32 {
        let v = match space {
            Space::Ctx => &self.regs.ctx,
            Space::Sh => &self.regs.sh,
            Space::Uc => &self.regs.uc,
        };
        v.get(index as usize).copied().unwrap_or(0)
    }

    fn checked_reg(&self, space: Space, index: u32) -> Option<u32> {
        let bits = self.regs.valid[space as usize].get(index as usize / 64)?;
        if bits & (1 << (index % 64)) == 0 { return None; }
        let values = match space {
            Space::Ctx => &self.regs.ctx,
            Space::Sh => &self.regs.sh,
            Space::Uc => &self.regs.uc,
        };
        values.get(index as usize).copied()
    }

    /// Register read by absolute byte address (COPY_DATA/WRITE_DATA register forms).
    fn reg_by_addr(&self, a: u32) -> u32 {
        match a {
            0x28000..=0x2FFFF => self.reg(Space::Ctx, (a - CTX_BASE) / 4),
            0xB000..=0xBFFF => self.reg(Space::Sh, (a - SH_BASE) / 4),
            0x30000..=0x3FFFF => self.reg(Space::Uc, (a - UC_BASE) / 4),
            _ => 0,
        }
    }

    /// Command buffer words or a waited label [a, a+bytes) the command
    /// processor is about to read from guest memory. With homes for reads
    /// (`tune home_reads`) their pages are noted, so that no such home is
    /// made over them (the title's command data shares pools that GPU work
    /// writes: queue 0x50's 4.9 MB particle pools at the 5-3 load, whose
    /// homes held the GPU's writes while the CP ran the guest memory's older
    /// packets and the queues waited on labels in a cycle, 2026-10-24);
    /// GPU-written parts of a home over them are written back first and
    /// waited for.
    fn before_fetch(&mut self, a: u64, bytes: u64) {
        if bytes == 0 {
            return;
        }
        super::homes::note_cp_code(a, bytes);
        if super::homes::any_stale(&[(a, bytes)]) {
            if let Some(e) = self.exec.as_mut() {
                e.flush_if_writes(&[(a, bytes)]);
            }
        }
    }

    /// Executes a command buffer (`size` dwords at `addr`). Small buffers (up
    /// to `FETCH_DWORDS`) are copied when execution starts, as the hardware's
    /// prefetch would have fetched them (a CPU rewrite of a started buffer is
    /// not seen; `DS_CP_FETCH=0` reads them lazily). Larger buffers are read
    /// as they execute: titles patch submitted frame command buffers until
    /// the GPU reaches the patched packets (copying them at submission broke
    /// rendering).
    pub fn run(&mut self, addr: u64, size: u32) {
        self.run_recorded::<false>(addr, size, None);
    }

    fn run_recorded<const MARKED: bool>(&mut self, addr: u64, size: u32,
        occurrence: Option<&mut super::native_pass::handover::Occurrence>,
    ) {
        // (Lane RCS2, `tune core2_rcs` 2: the old core's main graphics command processor closes record
        // classes on its packets. A nested run, an indirect buffer, keeps the outer span. Counting only.)
        if !self.rcs_cls && super::core2::rcsc::want_serial(self.main_gfx, self.compute) {
            self.rcs_cls = true;
            let g = super::core2::rcsc::serial_begin();
            let price = super::native_pass::price::Span::begin(super::native_pass::price::MAIN);
            (if MARKED { self.packet_loops.serial_marked } else { self.packet_loops.serial })(self, addr, size, occurrence);
            drop(price);
            drop(g);
            self.rcs_cls = false;
        } else {
            (if MARKED { self.packet_loops.serial_marked } else { self.packet_loops.serial })(self, addr, size, occurrence);
        }
    }

    pub(super) fn run_handover(&mut self, submission: &Arc<super::native_pass::span::Submitted>,
        ordinal: usize, base: u64, size: u32, start: u64, replay: bool,
    ) -> bool {
        use super::native_pass::handover::Occurrence;
        let remaining = size - ((start - base) / 4) as u32;
        let retained = if replay { self.handover_rewinds.take(submission, ordinal) } else { None };
        let Some(mut occurrence) = retained.or_else(|| Occurrence::new(submission, ordinal, start, !replay && start == base)) else {
            return false;
        };
        if !replay && !self.holds_across() {
            self.handover_rewinds.clear();
        }
        if replay {
            self.clear_handover_plans();
            if super::tune::ingest_scout() != 0 { super::scout::state_jumped(); }
        }
        self.run_recorded::<true>(start, remaining, Some(&mut occurrence));
        if self.rewind_sub.is_some() || self.rewind.is_some() {
            // The rejected stretch can start in an earlier buffer. Keep the
            // decision until that buffer's replay comes back to this one.
            self.handover_rewinds.keep(occurrence);
        }
        true
    }

    fn clear_handover_plans(&mut self) {
        self.drop_ahead();
        self.wait_ctx = None;
        self.compile_ctx.set(None);
        self.pre_plan = None;
        self.pipe_next = None;
        self.scout_cur = None;
        self.scout_keep = None;
        self.scout_look = None;
        self.scout_end_seen = None;
        self.par_skip = (0, 0);
    }

    fn handover_overlap(&self, range: &std::ops::Range<u64>) -> bool {
        let overlaps = |run: &ParRun| {
            run.sub == self.sub_index && run.buf == self.cur_buf
                && run.starts.first().is_some_and(|&start| start < range.end && range.start < run.end)
        };
        self.par.as_ref().is_some_and(overlaps)
            || self.past.as_ref().is_some_and(|past| overlaps(&past.pr))
    }

    fn run_body_with_streamout<const MARKED: bool, const CAPTURE: u8>(&mut self, addr: u64, size: u32,
        handover: Option<&mut super::native_pass::handover::Occurrence>,
    ) {
        let _streamout = super::native_pass::setters::streamout_scope();
        self.run_body::<MARKED, CAPTURE, true>(addr, size, handover);
    }

    fn run_body<const MARKED: bool, const CAPTURE: u8, const STREAMOUT: bool>(&mut self, addr: u64, size: u32,
        mut handover: Option<&mut super::native_pass::handover::Occurrence>,
    ) {
        use super::native_pass::{handover::{HashError, Refusal}, setters};
        if self.depth > 8 {
            crate::error!("gpu[{}]: indirect buffer nesting too deep at {addr:#x}", self.name);
            return;
        }
        self.depth += 1;
        if self.depth == 1 { self.whole.enter(addr, size); }
        // (The whole Spot pass's one per-buffer flag: false off and in a buffer with no pass, so the loop pays one local
        // test, and neither the loop top nor `packet` reads the pass state. A child buffer of an open pass starts true.)
        let mut whole_live = !self.whole.idle();
        let mut cur = addr;
        let mut end = addr + 4 * size as u64;
        let w_chunk = super::native_pass::rres_w::chunk(super::native_pass::packet::w_epoch(), end);
        let mut chain = None;
        let mut native_chain = None;
        let mut packet_chain = None;
        if self.shape() {
            crate::info!("cb shape: enter {addr:#x} ({size} dwords), depth {}, next in submission {}{}", self.depth, self.next_in_submission, self.held_tag());
        }
        self.before_fetch(addr, 4 * size as u64);
        let mut f = Fetched::new(addr, size);
        f.checked = MARKED;
        if super::replay::fetch_recording() {
            // (The saved-frame tool: the command words as this fetch took them; a buffer over `FETCH_DWORDS` is read live, so
            // the words as of now.)
            if !f.words.is_empty() {
                super::replay::note_fetch(addr, &f.words);
            } else if size > 0 && valid(addr, 4 * size as u64) {
                super::replay::note_fetch_live(addr, size);
            }
        }
        if cb_census_on() {
            self.cb_note(addr, size);
        }
        // Time by packet class (the graphics queue; `tune cp_classes`).
        let classes = !self.compute && super::tune::cp_classes();
        if classes && !f.words.is_empty() {
            SERIAL_WHY[8].fetch_add(1, Ordering::Relaxed);
        }
        let acb_ops = self.compute && super::tune::cp_classes() && self.name.strip_prefix("gpu-acb").and_then(|h| u64::from_str_radix(h.trim_start_matches("0x"), 16).ok()) == Some(super::tune::cp_classes_acb());
        // The flight recorder's split of the graphics CP's time by phase (`tune cp_phases`).
        let ph = if self.main_gfx { super::flightrec::phases() } else { 0 };
        // The census of runs and serial stretches (`tune ingest`).
        let cen = self.main_gfx && super::tune::ingest() != 0 && super::flightrec::on();
        loop {
            let mut limit = end;
            if MARKED {
                let occurrence = handover.as_deref_mut().unwrap();
                occurrence.advance_past(cur);
                if occurrence.boundary() == Some(cur) && !super::shutting_down() {
                    let split_time = occurrence.split_time();
                    let exit = occurrence.inside();
                    let range = occurrence.span().unwrap().clone();
                    if self.stretch_open() {
                        // A diagnostic boundary must not force a label wait or collect a worker.
                        occurrence.reached();
                        occurrence.refuse(Refusal::UnsettledLegacy);
                    } else if !exit && self.handover_overlap(&range) {
                        occurrence.reached();
                        occurrence.refuse(Refusal::OverlappingHelper);
                    } else {
                        self.clear_handover_plans();
                        if exit {
                            occurrence.finish();
                            super::scout::at_handover_exit(self, self.sub_index, self.cur_buf, cur);
                            // A touching span has an entry at this same cursor.
                            continue;
                        }
                        occurrence.reached();
                        drop(split_time);
                        occurrence.resolve_at_entry(super::GFX, self.sub_index, |range| {
                            if f.words.is_empty() { return Ok(None); }
                            let words = ((range.end - range.start) / 4) as usize;
                            let offset = (range.start.checked_sub(f.base).ok_or(HashError::ExecutionImage)? / 4) as usize;
                            f.words.get(offset..offset + words).map(Some).ok_or(HashError::ExecutionImage)
                        });
                    }
                    // A refused marker has no exit fence. Its successor may
                    // still be eligible if the decoder reaches it exactly.
                    if occurrence.boundary() == Some(cur) {
                        continue;
                    }
                }
                if let Some(edge) = occurrence.boundary().filter(|&edge| edge < end) {
                    limit = end.min(edge);
                    f.fence_epoch = Some(occurrence.epoch());
                } else {
                    f.fence_epoch = None;
                }
            }
            if whole_live {
                // (The whole Spot pass: its bind opens it, its close records it, a refusal replays from the bind.)
                if self.depth == 1 {
                    // (A stretch past a run settles at a pending bind: the pass binds only in the plain serial state.)
                    if bind_stop(self.whole.next_bind(), cur, self.past.is_some(), self.past_wait.is_some(), self.ov.is_some()) == BindStop::Settle {
                        use super::native_pass::packet::whole;
                        let t = Instant::now();
                        self.held_stop("spot bind", cur);
                        let settled = self.past_settle();
                        whole::count_bind_settle(t.elapsed().as_micros() as u64);
                        match settled {
                            Some(c) if c == cur => {
                                // (A run planned in the stretch, gated, waits at the bind: the interval runs old.)
                                if self.par.is_some() { self.whole.refuse_next(whole::name::BIND_INSIDE_RUN); }
                            }
                            Some(c) if c < cur => {
                                // (The stretch was dropped: the CP walks again from the run's end, its plan clipped at the bind.)
                                cur = c;
                                continue;
                            }
                            Some(c) => {
                                self.whole.refuse_next(whole::name::BIND_SETTLE_PAST);
                                cur = c;
                                continue;
                            }
                            None => break,
                        }
                    }
                    if let super::native_pass::packet::whole::Step::Replay { at } = self.whole_step(cur, end) {
                        cur = at;
                        continue;
                    }
                }
                whole_live = !self.whole.idle();
            }
            if cur >= end {
                // Past a run, the buffer's end is a stop (what was recorded
                // past it may be recorded again, from the run's end), unless
                // the submission's next buffer goes on with it.
                // (P3: a stretch past a foreign wait always stops here; its census window too.)
                if self.ov_cen.is_some() {
                    self.ov_cen_end();
                }
                if self.stretch_open() && !self.past_goes_on() {
                    self.held_stop("buffer end", cur);
                    match self.settle_held() {
                        Some(c) if c < end => {
                            cur = c;
                            continue;
                        }
                        _ => {}
                    }
                }
                break;
            }
            // The next chunk of a parallel run: collected here.
            if let Some(pr) = &self.par {
                if pr.starts[pr.next] == cur {
                    let t = class_start(classes);
                    if pr.gated && pr.next == 0 && self.past.is_some() {
                        // A pipelined next run's first collect (`tune pipe_runs`): the stretch
                        // past the run before it settles first (that run's chunks collected and
                        // checked, its writes and pending images the gated run's `prior`); then
                        // this run is collected as any other, its first chunk's turn given.
                        self.held_stop("pipelined run", cur);
                        match self.past_settle() {
                            Some(c) if c == cur && self.par.is_some() => {
                                let ns = self.settle_wait_ns;
                                super::par::PIPE[2].fetch_add(1, Ordering::Relaxed);
                                super::par::PIPE[3].fetch_add(ns, Ordering::Relaxed);
                                super::par::PIPE[4].fetch_add((ns == 0) as u64, Ordering::Relaxed);
                            }
                            Some(c) => {
                                class_end(8, t);
                                cur = c;
                                continue;
                            }
                            None => {
                                class_end(8, t);
                                break;
                            }
                        }
                    }
                    cur = self.par_collect();
                    class_end(8, t);
                    continue;
                }
                if cur > pr.starts[pr.next] {
                    // Execution left the run's packets.
                    self.par_cancel();
                }
            }
            if super::shutting_down() {
                // Process shutdown releases label waits: the work behind
                // them would run without its inputs. Nothing more runs.
                break;
            }
            if self.held.is_some() && self.held_halted(cur) {
                if self.stretch_open() {
                    match self.settle_held() {
                        Some(c) => {
                            cur = c;
                            continue;
                        }
                        None => break,
                    }
                }
                break;
            }
            // P3 (`tune overlap`): a stretch past a foreign wait settles once its writers completed.
            if self.ov.is_some() && self.ov_due(cur) {
                match self.settle_held() {
                    Some(c) => {
                        cur = c;
                        continue;
                    }
                    None => break,
                }
            }
            if let Some(w) = self.past_wait.as_deref_mut() {
                w.ticks += 1;
                if w.ticks % 8 == 0 && self.past_wait_passes() {
                    self.held_stop("promised", cur);
                    match self.settle_held() {
                        Some(c) => {
                            cur = c;
                            continue;
                        }
                        None => break,
                    }
                }
            }
            if !valid(cur, 4) {
                if obs::history(obs::group::LOWER) {
                    Self::observe_packet_disposition(cur, obs::U, obs::U, obs::U, obs::code::disposition::INVALID);
                }
                crate::error!("gpu[{}]: command pointer {cur:#x} outside guest memory", self.name);
                break;
            }
            let h = f.rd(cur);
            match h >> 30 {
                3 => {}
                2 => {
                    if obs::history(obs::group::LOWER) {
                        Self::observe_packet_disposition(cur, 1, h.into(), obs::U, obs::code::disposition::SKIPPED);
                    }
                    cur += 4;
                    continue;
                }
                0 => {
                    if STREAMOUT { setters::streamout_gap(); }
                    // Type-0: base register + (count + 1) values.
                    let n = ((h >> 16) & 0x3FFF) as u64 + 1;
                    if obs::history(obs::group::LOWER) {
                        Self::observe_packet_disposition(cur, n + 1, h.into(), obs::U, obs::code::disposition::SKIPPED);
                    }
                    cur += 4 * (n + 1);
                    self.note("type-0 packet skipped");
                    continue;
                }
                _ => {
                    if obs::history(obs::group::LOWER) {
                        Self::observe_packet_disposition(cur, 1, h.into(), obs::U, obs::code::disposition::INVALID);
                    }
                    crate::error!("gpu[{}]: bad packet header {h:#010x} at {cur:#x}", self.name);
                    CP_ABANDONED.fetch_add(1, Ordering::Relaxed);
                    break;
                }
            }
            let count = (h >> 16) & 0x3FFF;
            let opcode = (h >> 8) & 0xFF;
            if count == 0x3FFF {
                if obs::history(obs::group::LOWER) {
                    Self::observe_packet_disposition(cur, 1, h.into(), obs::U, obs::code::disposition::SKIPPED);
                }
                cur += 4; // header-only NOP
                continue;
            }
            let n = count as u64 + 1; // payload dwords
            let next = cur + 4 * (n + 1);
            if next > end + 4 * 0x4000 || !valid(cur, 4 * (n + 1)) {
                if obs::history(obs::group::LOWER) {
                    Self::observe_packet_disposition(cur, n + 1, h.into(), Self::observe_kind(opcode), obs::code::disposition::TRUNCATED);
                }
                crate::error!("gpu[{}]: packet {opcode:#x} at {cur:#x} overruns its buffer", self.name);
                CP_ABANDONED.fetch_add(1, Ordering::Relaxed);
                break;
            }
            if MARKED && matches!(opcode, op::INDIRECT_BUFFER | op::REWIND) {
                handover.as_deref_mut().unwrap().invalidate();
                self.clear_handover_plans();
                limit = end;
                f.fence_epoch = None;
            }
            // (The planners' limit: with a whole Spot pass pending it is the next bind, and with one open there is no
            // planning. Off (`whole_live` false) it is `limit` and `plan_ok`, so nothing changes.)
            let (plan_ok, plan_limit) = match bind_plan_limit(limit, cur, self.depth, whole_live, if whole_live { self.whole.next_bind() } else { None }, whole_live && self.whole.open()) {
                Some(l) => (true, l),
                None => (false, limit),
            };
            let clipped = plan_limit < limit;
            let skip = self.par_skip.0 == plan_limit && cur < self.par_skip.1;
            if plan_ok && self.past.is_some() && self.par.is_none() && !skip && is_command(opcode) && h & 1 == 0 && f.words.is_empty() && !f.live && super::par::workers() > 0 && self.plan_ahead(&f, cur, plan_limit) {
                if clipped && self.pre_plan.is_some() && self.par_skip.0 == plan_limit && self.par_skip.1 >= plan_limit {
                    super::native_pass::packet::whole::count_bind_cut();
                }
                // `tune pipe_runs` (read at each stop): 1 and 3 hand the next run out now, gated,
                // while the run before it may still record (`pipe_not`: when nothing it needs
                // waits for that run's collect); 2 the census of it, planned after the settle.
                let mode = super::tune::pipe_runs();
                let pcp = super::tune::pipe_cp() != 0;
                if pcp {
                    self.pipe_not_census();
                }
                if mode != 0 {
                    super::par::PIPE[0].fetch_add(1, Ordering::Relaxed);
                    let not = self.pipe_not();
                    let args_cen = if pcp { self.pre_plan.as_deref().map(|p| p.scan.args.clone()).unwrap_or_default() } else { Vec::new() };
                    let prev = self.past.as_ref().map_or(0, |p| p.pr.run.id);
                    match not {
                        None if matches!(mode, 1 | 3) => {
                            let t = class_start(classes);
                            self.gating = mode as u8;
                            self.par_plan(&f, cur, plan_limit);
                            self.gating = 0;
                            class_end(7, t);
                            if self.par.is_none() {
                                super::par::note_pipe_not("not planned");
                            }
                        }
                        Some(w) => super::par::note_pipe_not(w),
                        None => {}
                    }
                    if self.par.is_none() {
                        self.pipe_next = Some(Box::new(PipeNext { from: cur, buf: self.cur_buf, sub: self.sub_index, prev, want: mode == 2 && not.is_none(), census: None, prior: None, args: args_cen }));
                    }
                }
                // The next parallel run: planned once this one is collected. (Pipelined: the
                // command processor goes on into the run's own part, held with the stretch, and
                // the stretch settles at the run's first collect, below, or an earlier stop.)
                if self.par.is_none() {
                    self.held_stop("next run", cur);
                    match self.past_settle() {
                        Some(c) => {
                            cur = c;
                            continue;
                        }
                        None => break,
                    }
                }
            }
            if plan_ok && self.par.is_none() && !self.core2 && !skip && is_command(opcode) && h & 1 == 0 && f.words.is_empty() && !f.live && self.exec.is_some() && (self.held.is_none() || self.held_runs_ok()) && (if self.compute { compute_workers() > 0 } else { super::par::workers() > 0 }) && !super::capture::capturing() {
                let t = class_start(classes);
                self.par_plan(&f, cur, plan_limit);
                class_end(7, t);
                if clipped && self.par.is_some() && self.par_skip.0 == plan_limit && self.par_skip.1 >= plan_limit {
                    super::native_pass::packet::whole::count_bind_cut();
                }
                // (Held: planning stopped the stretch before this command.)
                if self.held.is_some() && self.par.is_none() && self.held_halted(cur) {
                    match self.settle_held() {
                        Some(c) => {
                            cur = c;
                            continue;
                        }
                        None => break,
                    }
                }
                // (`tune pipe_cp` 1: no own part, the run's first chunk starts at this command: it is
                // collected at the top of the loop, where the stretch goes past the run, not run here.)
                if self.par.as_ref().is_some_and(|p| p.next == 0 && p.starts[0] == cur) {
                    continue;
                }
            }
            PACKETS.fetch_add(1, Ordering::Relaxed);
            if self.main_gfx && !self.compute && self.par.is_none() && op_census_on() {
                let at = cur;
                let p = |i: u64| f.rd(at + 4 * (1 + i));
                op_census(opcode, self.depth, self.held_refuses(opcode, n, &p));
            }
            if self.depth == 1 && self.shape() {
                crate::info!("cb shape: packet {} at {cur:#x}{}", op_name(opcode), self.held_tag());
            }
            self.cur_packet = cur;
            if super::exec::replay_census_on() || super::reuse::on() {
                super::exec::CUR_PACKET.with(|c| c.set(cur));
            }
            self.cur_opcode = opcode;
            if self.main_gfx && !self.compute && super::hscensus::on() {
                let q = |i: u64| f.rd(cur + 4 * (1 + i));
                self.hs_census_packet(opcode, &q, n);
            }
            // The packet as the CP fetches it on reaching it, before it
            // executes: handlers that wait (for GPU work, a label, a display
            // buffer) read their arguments as fetched. Read after the wait,
            // they came from what the title had written into the buffer
            // meanwhile: a FLIP (which waits for the work before it) took its
            // arguments from the rewritten buffer while its first dwords had
            // been read before, the flip failed, and the next frame waited for
            // its display buffer forever (runs 20261012-195508, -191738).
            let mut pk = [0u32; PACKET_FETCH];
            let fetched = if f.words.is_empty() { (n as usize).min(PACKET_FETCH) } else { 0 };
            for (i, w) in pk.iter_mut().enumerate().take(fetched) {
                *w = f.rd(cur + 4 * (1 + i as u64));
            }
            let p = |i: u64| if (i as usize) < fetched { pk[i as usize] } else { f.rd(cur + 4 * (1 + i)) };
            let command = matches!(
                opcode,
                op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT
            );
            if command && !self.ahead.is_empty() {
                // The preparations made ahead for this command (another one
                // first: execution took another path than the scan).
                if self.ahead.front().is_some_and(|c| c.at == cur) {
                    let c = self.ahead.pop_front().unwrap();
                    *self.cur_ahead.borrow_mut() = c.stages;
                } else {
                    self.drop_ahead();
                }
            } else if !command
                && !self.ahead.is_empty()
                && !matches!(
                    opcode,
                    op::NOP
                        | op::SET_CONTEXT_REG
                        | op::SET_CONTEXT_REG_INDEX
                        | op::SET_SH_REG
                        | op::SET_SH_REG_INDEX
                        | op::SET_UCONFIG_REG
                        | op::SET_UCONFIG_REG_INDEX
                        | op::LOAD_UCONFIG_REG
                        | op::LOAD_CONTEXT_REG_INDEX
                        | op::LOAD_SH_REG_INDEX
                        | op::INDEX_TYPE
                        | op::INDEX_BASE
                        | op::INDEX_BUFFER_SIZE
                        | op::NUM_INSTANCES
                        | op::CONTEXT_CONTROL
                        | op::SET_BASE
                )
                // Preparations made past GPU-side synchronization, CP writes
                // and label waits (`scan_through`) are checked when used.
                && !matches!(opcode, op::EVENT_WRITE | op::ACQUIRE_MEM | op::RELEASE_MEM | op::WRITE_DATA | op::WAIT_REG_MEM | op::WAIT_REG_MEM64)
            {
                self.drop_ahead();
            }
            if super::capture::capturing() {
                // Synchronization and memory packets in frame captures.
                let name = match opcode {
                    op::WAIT_REG_MEM => Some("WAIT_REG_MEM"),
                    op::WAIT_REG_MEM64 => Some("WAIT_REG_MEM64"),
                    op::WRITE_DATA => Some("WRITE_DATA"),
                    op::RELEASE_MEM => Some("RELEASE_MEM"),
                    op::EVENT_WRITE => Some("EVENT_WRITE"),
                    op::ACQUIRE_MEM => Some("ACQUIRE_MEM"),
                    op::DMA_DATA => Some("DMA_DATA"),
                    op::COPY_DATA => Some("COPY_DATA"),
                    op::COND_EXEC => Some("COND_EXEC"),
                    op::INDIRECT_BUFFER => Some("INDIRECT_BUFFER"),
                    op::PFP_SYNC_ME => Some("PFP_SYNC_ME"),
                    op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT | op::SET_SH_REG | op::SET_CONTEXT_REG | op::SET_UCONFIG_REG => None,
                    _ if std::env::var("DS_CAPTURE_ALL_PACKETS").ok().as_deref() == Some("1") => Some("PACKET"),
                    _ => None,
                };
                if let Some(name) = name {
                    let args: Vec<String> = (0..n.min(8)).map(|i| format!("{:08x}", p(i))).collect();
                    super::capture::packet(self, &format!("{name} {opcode:#x} @{cur:#x} [{}]", args.join(" ")));
                }
            }
            if acb_ops && command {
                let k = if self.par.is_some() {
                    14
                } else if !f.words.is_empty() {
                    0
                } else if f.live {
                    1
                } else if self.par_skip.0 == plan_limit && cur < self.par_skip.1 {
                    match self.par_skip_n {
                        0 | 1 => 2,
                        2..=7 => 3,
                        8..=31 => 4,
                        32..=127 => 5,
                        _ => 6,
                    }
                } else if self.held.is_some() {
                    12
                } else if !super::capture::capturing() && self.exec.is_some() {
                    13
                } else {
                    7
                };
                SERIAL_WHY_ACB[k].fetch_add(1, Ordering::Relaxed);
            }
            if classes && command && self.par.is_none() {
                let k = if !f.words.is_empty() {
                    0
                } else if f.live {
                    1
                } else if self.par_skip.0 == plan_limit && cur < self.par_skip.1 {
                    match self.par_skip_n {
                        0 | 1 => 2,
                        2..=7 => 3,
                        8..=31 => 4,
                        32..=127 => 5,
                        _ => 6,
                    }
                } else if self.past.is_some() {
                    9
                } else if self.past_wait.is_some() {
                    10
                } else if h & 1 != 0 {
                    11
                } else if self.held.is_some() {
                    12
                } else if !super::capture::capturing() && self.exec.is_some() {
                    13
                } else {
                    7
                };
                SERIAL_WHY[k].fetch_add(1, Ordering::Relaxed);
            }
            let dispatch = matches!(opcode, op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT);
            let class = if command {
                (if self.par.is_some() { 0 } else { 2 }) + dispatch as usize
            } else if is_state(opcode) {
                5
            } else if opcode == op::NOP {
                6
            } else {
                4
            };
            let t = class_start(classes && opcode != op::INDIRECT_BUFFER);
            let ta = class_start(acb_ops && opcode != op::INDIRECT_BUFFER);
            let tw = class_start(classes && self.past_wait.is_some() && opcode != op::INDIRECT_BUFFER);
            // A label wait that blocks prepares the stages after it meanwhile
            // (`tune wait_ahead`).
            if matches!(opcode, op::WAIT_REG_MEM | op::WAIT_REG_MEM64) && !f.live && self.exec.is_some() && self.held.is_none() && super::tune::wait_ahead_for(self.compute) {
                self.wait_ctx = Some((f.clone(), next, limit));
            }
            // A dispatch whose pipeline turns out missing scans the commands
            // after it for more first uses (`tune compile_ahead`).
            // (And a draw whose pipeline turns out missing and waits for it: `prefetch_gfx`.)
            if command && !f.live && ((dispatch && super::compile::at_first_uses()) || (matches!(opcode, op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI) && super::compile::gfx_ahead())) {
                self.compile_ctx.set(Some((f.base, next, limit, f.checked, f.fence_epoch)));
            }
            if self.held.is_some() {
                if let Some(why) = self.held_refuses(opcode, n, &p) {
                    self.held_stop(why, cur);
                    // Past a run or a wait: the packet runs once what was
                    // recorded past it is settled.
                    if self.stretch_open() {
                        match self.settle_held() {
                            Some(c) => {
                                cur = c;
                                continue;
                            }
                            None => break,
                        }
                    }
                    break;
                }
            }
            if cen && (command || matches!(opcode, op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI)) && self.par.is_none() && self.past.is_none() && self.past_wait.is_none() {
                if self.cen_ser.0 == 0 {
                    self.cen_ser = (0, super::flightrec::now(), self.sub_index);
                }
                self.cen_ser.0 += 1;
            }
            if ph != 0 {
                use super::flightrec as fr;
                let cmd = command || matches!(opcode, op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI);
                let (k, c) = if self.par.is_some() {
                    (fr::PH_OWN, fr::C_OWN)
                } else if self.past_wait.is_some() {
                    (fr::PH_PASTWAIT, fr::C_PASTWAIT)
                } else if self.past.is_some() {
                    (fr::PH_PAST, fr::C_PAST)
                } else {
                    let k = if ph < 2 {
                        fr::PH_SERIAL
                    } else if cmd {
                        fr::PH_CMD
                    } else if matches!(opcode, op::EVENT_WRITE | op::ACQUIRE_MEM) {
                        fr::PH_SYNC
                    } else if matches!(opcode, op::WAIT_REG_MEM | op::WAIT_REG_MEM64) {
                        fr::PH_LABEL
                    } else if opcode == op::NOP && n >= 2 && p(0) == DS_MAGIC && !matches!(p(1), pop::PUSH_MARKER | pop::SET_MARKER | pop::POP_MARKER) {
                        fr::PH_PRIV
                    } else if opcode == op::NOP || opcode == op::INDIRECT_BUFFER || is_state(opcode) {
                        fr::PH_SERIAL
                    } else {
                        fr::PH_CPW
                    };
                    if cmd {
                        // (Why its run was left serial: the plan that passed it, if one did.)
                        let planned = self.par_skip.0 == plan_limit && cur < self.par_skip.1 && self.par_skip_why != usize::MAX;
                        fr::count(fr::C_WHY + if planned { serial_why(self.par_skip_why, self.par_skip_n) } else { 0 });
                    }
                    (k, fr::C_SERIAL)
                };
                fr::phase(k);
                if cmd {
                    fr::count(c);
                }
            }
            // P3 (`tune overlap`): a compute CP's dispatch armed to go past a foreign wait.
            let ov_armed = (dispatch || self.ov_cen.is_some()) && self.ov_pre(opcode, n, &p, f.live);
            if let Some(chunk) = &w_chunk { chunk.bound(limit); }
            if DUMP_STATE.load(Ordering::Relaxed) == 2 && self.main_gfx && !self.compute {
                let tag = if self.par_skip.0 == plan_limit && cur < self.par_skip.1 { "serial" } else if self.held.is_some() { "held" } else if self.past_wait.is_some() { "pastwait" } else { "walk" };
                self.dump_packet(f.base, cur, opcode, n, &p, tag, 0);
            }
            let rcs_pkt = self.rcs_cls && opcode != op::INDIRECT_BUFFER;
            if rcs_pkt {
                super::core2::rcsc::pkt_pre_serial();
                super::native_pass::price::packet_begin(cur, n + 1, opcode, h);
            }
            // (An open whole Spot pass runs no draw or dispatch: the close records them, a refusal replays them.)
            let flow = if whole_live && self.whole.open() && self.whole_suppress(opcode, cur) {
                Flow::Next
            } else if STREAMOUT {
                self.packet_with_streamout::<CAPTURE>(opcode, h, cur, n, &p, limit)
            } else {
                self.packet::<CAPTURE, false>(opcode, h, cur, n, &p, limit)
            };
            if rcs_pkt {
                let command = command || matches!(opcode, op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI);
                super::native_pass::price::packet_end(opcode, command);
                super::core2::rcsc::pkt_post_serial(opcode, command, super::core2::rcsc::is_draw(opcode));
            }
            self.wait_ctx = None;
            self.compile_ctx.set(None);
            class_end(class, t);
            acb_op_end(opcode, ta);
            stretch_op_end(opcode, tw);
            // (P3: it stopped for a stretch past its wait: run again, held.)
            if ov_armed && self.ov_started(cur) {
                continue;
            }
            if self.held.is_some() {
                // Stopped inside it: it and what follows are left to the
                // main command processor; done: what follows.
                let stopped = self.exec.as_ref().is_some_and(|e| e.stopped) || self.held.as_ref().is_some_and(|h| h.stop.is_some());
                if command && !stopped {
                    if let Some(h) = self.held.as_mut() {
                        h.commands += 1;
                    }
                }
                if self.held_halted(cur) {
                    if self.stretch_open() {
                        match self.settle_held() {
                            Some(c) => {
                                if self.main_gfx && c == cur { super::native_pass::oldcore::arm_same_packet_retry(cur); }
                                cur = c;
                                continue;
                            }
                            None => break,
                        }
                    }
                    break;
                }
            }
            if command {
                // Preparations of this command that it did not take.
                for s in self.take_ahead().iter().flatten() {
                    s.cancel();
                }
            }
            // (Past a label wait, the queue asking waits for what follows the
            // wait in any case: it gets the label when the stretch settles.)
            // (P3: a stretch past a foreign wait settles when another queue waits for its label.)
            if (self.past.is_some() && self.exec.as_ref().is_some_and(|e| e.submit_requested() || e.held_label_requested())) || (self.ov.is_some() && self.exec.as_ref().is_some_and(|e| e.ov_label_wanted())) {
                // Another queue waits for a label written past the run (in
                // the recording batch or one closed and held since).
                self.held_stop("label", next);
                match self.settle_held() {
                    Some(c) => {
                        cur = c;
                        continue;
                    }
                    None => break,
                }
            }
            if self.held.is_none() && self.exec.as_ref().is_some_and(|e| e.submit_requested()) {
                let ta = class_start(acb_ops);
                if ph != 0 {
                    super::flightrec::phase(super::flightrec::PH_SUBMIT);
                }
                if self.self_lbl.is_some() {
                    RC_X3[3].fetch_add(1, Ordering::Relaxed);
                }
                self.submit_gpu("label");
                acb_op_end(1, ta);
            }
            if opcode == op::REWIND {
                // The CPU streams packets behind a REWIND: read them live.
                f = Fetched::new(next, 0);
                f.live = true;
                f.checked = MARKED;
            }
            match flow {
                Flow::Next => cur = next,
                Flow::Skip(d) => cur = next + 4 * d as u64,
                Flow::Chain(a, s, parent) => {
                    if packet_chain.is_none() {
                        packet_chain = super::native_pass::packet::suspend_origin();
                    }
                    if native_chain.is_none() {
                        native_chain = super::native_pass::span::OriginGuard::unproved_child();
                    }
                    if obs::history(obs::group::LOWER) {
                        let origin = obs::lower::Origin::current();
                        drop(chain.take());
                        chain = origin.map(|o| o.indirect(a, s, parent));
                    }
                    cur = a;
                    end = a + 4 * s as u64;
                    self.before_fetch(a, 4 * s as u64);
                    f = Fetched::new(a, s);
                    f.checked = MARKED;
                    if cb_census_on() {
                        self.cb_note(a, s);
                    }
                }
                Flow::Stop => break,
            }
        }
        // Every stop past a run settles it within its buffer (a stop at the
        // buffer's end included); leaving the buffer with one unsettled
        // would skip the packets after it.
        if self.stretch_open() && !self.past_goes_on() && self.rewind.is_none() {
            // (Waits ended by the shutdown leave it as well.)
            if !crate::gpu::shutting_down() {
                crate::error!("gpu[{}]: left a command buffer at {cur:#x} while recording past a parallel run or label wait (settled here)", self.name);
            }
            let _ = self.settle_held();
            self.rewind = None;
        }
        // A parallel run planned in this buffer ends in it (unless execution
        // goes back into it: `take_rewind`, or into an earlier submission:
        // `take_rewind_sub`, a stretch past a run dropped there, the run kept
        // to collect from a chunk's stop; cancelled, the run was planned
        // again at the stop and its chunk stopped there again, endlessly).
        if self.par.is_some() && self.rewind.is_none() && self.rewind_sub.is_none() {
            self.par_cancel();
        }
        if self.shape() {
            crate::info!("cb shape: leave at {cur:#x}, depth {}{}", self.depth, self.held_tag());
        }
        if self.depth == 1 && self.whole.open() { self.whole_abandon(); }
        self.depth -= 1;
        if self.depth == 0 {
            // The batch stays open into the next command buffer when that one
            // is already here (`tune cmdbuf_merge`): a batch less to begin.
            let mode = super::tune::cmdbuf_merge();
            let merge = (mode >= 2 || (mode == 1 && !self.compute)) && (self.next_in_submission || self.more_follows.as_ref().is_some_and(|f| f()));
            if merge {
                CMDBUF_MERGED.fetch_add(1, Ordering::Relaxed);
            } else {
                let t = class_start(classes);
                if ph != 0 {
                    super::flightrec::phase(super::flightrec::PH_SUBMIT);
                }
                self.submit_gpu("cmdbuf");
                class_end(9, t);
            }
            if ph != 0 {
                super::flightrec::phase(super::flightrec::PH_OUT);
            }
        }
    }

    fn observe_kind(opcode: u32) -> u64 {
        use obs::code::kind::*;
        match opcode {
            op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT
            | op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDEX_MULTI_AUTO => DRAW,
            op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT => DISPATCH,
            op::WRITE_DATA | op::COPY_DATA | op::DMA_DATA | op::RELEASE_MEM | op::WAIT_REG_MEM | op::WAIT_REG_MEM64
            | op::EVENT_WRITE | op::ACQUIRE_MEM | op::PFP_SYNC_ME => SIDE_EFFECT,
            _ => obs::U,
        }
    }

    fn observe_packet_disposition(at: u64, dw: u64, header: u64, kind: u64, disposition: u64) {
        let parent = obs::lower::packet(at, dw, header, kind);
        obs::lower::packet_disposition(parent, kind, disposition);
    }

    fn run_indirect(&mut self, base: u64, size: u32) {
        let _packet = super::native_pass::packet::suspend_origin();
        let _native = super::native_pass::span::OriginGuard::unproved_child();
        let _root = if obs::enabled(obs::group::LOWER) {
            obs::lower::Origin::current().map(|o| o.indirect(base, size, obs::current()))
        } else {
            None
        };
        self.run(base, size);
    }

    #[inline(always)]
    fn a7_indexed_draw<const A7: bool>(opcode: u32, enabled: impl FnOnce() -> bool) -> bool {
        // Direct indexed draws can seed a run whose indirect members have A7 origins.
        A7 && matches!(opcode, op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_2 | op::DRAW_INDEX_OFFSET_2)
            && enabled()
    }

    #[inline]
    fn packet_with_streamout<const CAPTURE: u8>(&mut self, opcode: u32, h: u32, at: u64, n: u64, p: &dyn Fn(u64) -> u32, to: u64) -> Flow {
        use super::native_pass::setters;
        let _streamout = setters::streamout_packet(opcode, h, at);
        self.packet::<CAPTURE, true>(opcode, h, at, n, p, to)
    }

    fn packet<const CAPTURE: u8, const STREAMOUT: bool>(&mut self, opcode: u32, h: u32, at: u64, n: u64, p: &dyn Fn(u64) -> u32, to: u64) -> Flow {
        let gate = super::native_pass::GATE.load(Ordering::Relaxed);
        let _native = super::native_pass::witness::begin_packet(gate, opcode, at, n + 1);
        use super::native_pass::packet::{BeginRoute, StopBefore};
        let (_packet, c2_route) = if opcode == op::DRAW_INDEX_INDIRECT && n == 4 {
            super::native_pass::packet::begin_draw_in(at, !self.main_gfx,
                || self.stamp_past_at(at),
                || self.chunk_cmds as usize, || self.reg(Space::Ctx, 0x204))
        } else { (None, BeginRoute::Old) };
        let spot = if CAPTURE == CAPTURE_SPOT && Self::observe_kind(opcode) == obs::code::kind::DRAW {
            super::native_pass::spotcap::Scope::begin(at)
        } else { None };
        if spot.is_some() { self.repeat_ok = false; }
        let a7 = if CAPTURE == CAPTURE_SPOT { spot.is_some() } else {
            CAPTURE == CAPTURE_A7
                && Self::a7_indexed_draw::<true>(opcode, super::native_pass::direct::capture::enabled)
        };
        let _capture = if CAPTURE == CAPTURE_A7 && a7 && let Some(draw) = _packet.as_ref() && c2_route != BeginRoute::RetryOld {
            super::native_pass::direct::capture::CaptureScope::for_draw(at, draw)
        } else { None };
        let (c2_end, stop_before) = match c2_route {
            BeginRoute::Old | BeginRoute::RetryOld => (0, None),
            BeginRoute::Decide => (to, None),
            BeginRoute::TraceStop => (to, Some(match &self.exec {
                Some(exec) if exec.stopped => StopBefore::Stopped(exec.stop_why),
                Some(_) => StopBefore::Clear,
                None => StopBefore::NoExec,
            })),
            BeginRoute::Replay => (u64::MAX, None),
        };
        if !obs::history(obs::group::LOWER) {
            return self.oldcore_packet_body::<STREAMOUT>(gate, opcode, h, at, n, p, a7, c2_end, stop_before);
        }
        let kind = Self::observe_kind(opcode);
        let packet = obs::lower::packet(at, n + 1, h.into(), kind);
        if packet == 0 {
            return self.oldcore_packet_body::<STREAMOUT>(gate, opcode, h, at, n, p, a7, c2_end, stop_before);
        }
        let _scope = obs::scope(packet);
        let shared = matches!(opcode, op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI);
        let _timing = obs::timing::Timer::begin(packet, kind, if shared { obs::U } else { 0 }, shared);
        let operands = obs::lower::Operands::new(packet);
        let flow = self.oldcore_packet_body::<STREAMOUT>(gate, opcode, h, at, n, &|i| operands.read(i, p(i)), a7, c2_end, stop_before);
        match flow {
            Flow::Skip(_) => obs::lower::packet_disposition(packet, kind, obs::code::disposition::CONDITIONAL),
            Flow::Chain(base, size, _) => return Flow::Chain(base, size, packet),
            Flow::Stop => obs::lower::packet_disposition(packet, kind, obs::code::disposition::SKIPPED),
            Flow::Next => {}
        }
        flow
    }

    #[inline]
    fn oldcore_packet_body<const STREAMOUT: bool>(&mut self, gate: u32, opcode: u32, h: u32, at: u64, n: u64, p: &dyn Fn(u64) -> u32,
        a7: bool, c2_end: u64, stop_before: Option<super::native_pass::packet::StopBefore>) -> Flow
    {
        let _w2_packet = if gate & super::native_pass::PACKET_WALKS != 0 {
            super::native_pass::rres_w2::packet(at, opcode)
        } else { None };
        if gate & super::native_pass::PACKET_WALKS != 0 && at <= self.native_span.hi && self.native_span_skip::<STREAMOUT>(at, h, n, p) { return Flow::Next; }
        let flow = if gate & super::native_pass::OLDCORE_WALKS != 0 {
            super::native_pass::oldcore::packet(opcode, n, at, self.main_gfx, || { let flow = self.packet_body::<STREAMOUT>(gate, opcode, h, at, n, p, a7, c2_end); super::native_pass::oldcore::note_stop(|| (self.exec.as_ref().filter(|e| e.stopped).map(|e| e.stop_why), self.stretch_open())); flow })
        } else { self.packet_body::<STREAMOUT>(gate, opcode, h, at, n, p, a7, c2_end) };
        if c2_end != 0 && c2_end != u64::MAX && let Some(exec) = &self.exec && exec.stopped {
            super::native_pass::packet::old_attempt_stopped();
            if let Some(before) = stop_before {
                super::native_pass::packet::trace_old_stop(before, exec.stop_why, !self.main_gfx, exec.is_deferred());
            }
        }
        flow
    }

    fn packet_body<const STREAMOUT: bool>(&mut self, gate: u32, opcode: u32, h: u32, at: u64, n: u64, p: &dyn Fn(u64) -> u32, a7: bool, c2_end: u64) -> Flow {
        if super::flipw::on() {
            super::flipw::set_packet(at);
        }
        // (Core2: the packet's address, for the version view and the position write log, S3b-2.)
        if self.core2_rec || self.core2 {
            super::forward::set_pos(at);
        }
        // (Core2, `tune core2_cplan`: a compute queue's packet address, for the copy version
        // `core2::cplan` made of this dispatch.)
        if self.compute && super::tune::core2() != 0 && super::tune::core2_cplan() != 0 {
            super::core2::cplan::set_packet(at);
        }
        // (Core2: `tune core2_rec_cmds` 0 is a kill switch: a recorder then gives a draw or
        // dispatch back before it reads or places anything.)
        if self.core2_rec && super::tune::core2_rec_cmds() == 0 && (is_command(opcode) || matches!(opcode, op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI)) {
            if let Some(e) = self.exec.as_mut() {
                e.stop_held("commands in recorders are off (tune core2_rec_cmds 0)");
            }
            return Flow::Next;
        }
        crate::placement::note(&|| crate::log::thread_name());
        if self.repeat_ok && !self.keeps_repeat(opcode, n, p) {
            self.repeat_ok = false;
            REPEAT_ENDS[(opcode & 0xFF) as usize].fetch_add(1, Ordering::Relaxed);
        }
        if self.rcs_cls {
            super::core2::rcsc::lap(super::core2::rcsc::C_LOOP);
            super::native_pass::price::lap(super::core2::rcsc::C_LOOP);
        }
        match opcode {
            op::NOP => {
                if n >= 2 && p(0) == DS_MAGIC {
                    let operation = p(1);
                    if obs::history(obs::group::LOWER) {
                        let parent = obs::current();
                        if parent != 0 {
                            obs::words(parent, obs::code::words::PRIVATE_OP, &[operation.into()]);
                        }
                    }
                    if STREAMOUT && operation == pop::CONTEXT_STATE {
                        super::native_pass::setters::streamout_gap();
                    }
                    return self.private(operation, at, n - 2, &|i| p(2 + i));
                }
            }
            op::SET_CONTEXT_REG | op::SET_CONTEXT_REG_INDEX => self.set_range::<STREAMOUT>(Space::Ctx, p(0) & 0xFFFF, n, p),
            op::SET_SH_REG | op::SET_SH_REG_INDEX => self.set_range::<false>(Space::Sh, p(0) & 0xFFFF, n, p),
            op::SET_UCONFIG_REG | op::SET_UCONFIG_REG_INDEX => self.set_range::<false>(Space::Uc, p(0) & 0xFFFF, n, p),
            op::SET_CONFIG_REG => self.note("SET_CONFIG_REG ignored"),
            op::SET_SH_REG_OFFSET => self.note("SET_SH_REG_OFFSET ignored"),
            op::LOAD_CONTEXT_REG_INDEX => { let copy = self.whole_pairs(at, op::LOAD_CONTEXT_REG_INDEX, addr64(p(0), p(1)), p(2)); self.load_pairs::<STREAMOUT>(Space::Ctx, addr64(p(0), p(1)), p(2), copy.as_deref()) }
            op::LOAD_SH_REG_INDEX => { let copy = self.whole_pairs(at, op::LOAD_SH_REG_INDEX, addr64(p(0), p(1)), p(2)); self.load_pairs::<false>(Space::Sh, addr64(p(0), p(1)), p(2), copy.as_deref()) }
            op::LOAD_UCONFIG_REG => { let copy = self.whole_pairs(at, op::LOAD_UCONFIG_REG, addr64(p(0), p(1)), p(2)); self.load_pairs::<false>(Space::Uc, addr64(p(0), p(1)), p(2), copy.as_deref()) }
            op::CLEAR_STATE => self.clear_context(),
            op::CONTEXT_CONTROL => {}
            op::PFP_SYNC_ME => obs::execution::note_disposition(obs::code::kind::SIDE_EFFECT, obs::code::disposition::NO_OP),
            // Partial flushes, cache actions and acquires order later work
            // after earlier work: GPU work is already ordered by barriers, so
            // only a following CP memory write has to wait (see `fence`).
            op::EVENT_WRITE | op::ACQUIRE_MEM => {
                obs::execution::note_disposition(obs::code::kind::SIDE_EFFECT, obs::code::disposition::OBSERVED);
                self.fence_pending = true;
                self.fence_kind = if opcode == op::ACQUIRE_MEM { 64 } else { (p(0) & 0x3F) as u8 };
                if let Some(e) = self.exec.as_mut() {
                    // (`tune run_events`: an event inside a graphics run may fall on a chunk's
                    // or batch's start, where the leading barrier must stay.)
                    if !self.compute && (self.core2_seg || (opcode == op::EVENT_WRITE && cross_level() != 0) || (opcode == op::ACQUIRE_MEM && super::tune::run_cross() != 0)) {
                        e.note_sync_seam();
                    } else {
                        e.note_sync();
                    }
                }
            }
            op::INDEX_TYPE => self.set_reg(Space::Uc, crate::hle::libs::agc_cmd::REG_VGT_INDEX_TYPE, p(0)),
            op::INDEX_BASE => self.index_base = addr64(p(0), p(1)),
            op::INDEX_BUFFER_SIZE => self.index_count = p(0),
            op::NUM_INSTANCES => self.num_instances = p(0).max(1),
            op::SET_BASE => {
                let base = addr64(p(1), p(2));
                if p(0) == 2 { self.dispatch_indirect_base = base } else { self.draw_indirect_base = base }
            }
            op::SET_PREDICATION => {
                let ctl = p(0);
                let pop = (ctl >> 16) & 7;
                let addr = addr64(p(1), p(2));
                self.pred = (pop != 0).then_some(Pred { op: pop, cond: (ctl >> 8) & 1, hint: (ctl >> 12) & 1, cont: ctl >> 31, addr, count: if n >= 4 { p(3) } else { 0 }, has_count: n >= 4 });
                obs::execution::note_disposition(obs::code::kind::SIDE_EFFECT, obs::code::disposition::UNSUPPORTED);
                self.note("SET_PREDICATION recorded but not applied");
                if super::capture::capturing() {
                    let what = self.pred_value().map(|(d, w)| format!("{w} -> {}", if d { "draw" } else { "skip" })).unwrap_or_else(|| "clear".into());
                    super::capture::packet(self, &format!("SET_PREDICATION op {pop} cond {} wait {} addr {addr:#x} count {}: {what}", (ctl >> 8) & 1, (ctl >> 12) & 1, if n >= 4 { p(3) } else { 0 }));
                }
            }
            op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT
            | op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDEX_MULTI_AUTO => {
                DRAWS.fetch_add(1, Ordering::Relaxed);
                super::native_pass::span::count_decoded(at, n + 1, true);
                if super::native_pass::span::fault_skip(at, n + 1) {
                    if c2_end != 0 && c2_end != u64::MAX { super::native_pass::packet::c3_skipped(self); }
                    return Flow::Next;
                }
                // A replay finder has already poisoned the original proof window.
                if c2_end == u64::MAX { return Flow::Next; }
                if c2_end != 0 {
                    use super::native_pass::direct::part::RuntimeRoute;
                    let fetch = super::native_pass::direct::span::Fetch { header: h, len: n, payload: p };
                    match super::native_pass::packet::issue_native(at, c2_end, !self.main_gfx, (self.chunk_cmds == 0, self as &mut dyn C3Port, fetch)) {
                        RuntimeRoute::Old => self.native_span.note_old_draw(at),
                        RuntimeRoute::Issued => {
                            super::native_pass::packet::c2_given_up();
                            self.split_if_due();
                            return Flow::Next;
                        }
                        _ => return Flow::Next,
                    }
                }
                let (_keymap_old, _old_draw_time) = if gate & super::native_pass::PACKET_WALKS != 0 {
                    let old = super::native_pass::packet::begin_keymap_old(at, opcode == op::DRAW_INDEX_INDIRECT && n == 4);
                    (old, super::native_pass::report::wholepass::enter_old_draw(at))
                } else { (None, None) };
                match opcode {
                    op::DRAW_INDIRECT => ia(IA_PK),
                    op::DRAW_INDEX_INDIRECT => ia(IA_PK + 1),
                    op::DRAW_INDIRECT_MULTI => ia(IA_PK + 2),
                    op::DRAW_INDEX_INDIRECT_MULTI => ia(IA_PK + 3),
                    _ => {}
                }
                super::exec::draw::TRACE_DRAW.with(|c| c.set(false));
                let instances = self.num_instances;
                let mut multi: Option<std::borrow::Cow<'static, str>> = None;
                let mut indirect: Option<String> = None;
                use super::native_pass::witness as np;
                let native_operands = opcode == op::DRAW_INDEX_INDIRECT && np::wants_operands();
                let packet_operands = opcode == op::DRAW_INDEX_INDIRECT
                    && super::native_pass::packet::begin_operands(at, !self.main_gfx, self.exec.as_deref_mut());
                if packet_operands {
                    super::native_pass::packet::operands(np::IndirectOperands {
                        base: self.draw_indirect_base, offset: p(0), index_base: self.index_base,
                        index_count: self.index_count, index_width: self.index_size(),
                        instance_location: None, words: None,
                    }, p(3));
                }
                // (Core2, `tune core2_ind`: the card reads the record; nothing is read here.)
                let (card_single, card_drawn) = if matches!(opcode, op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT) {
                    // (Lane RCS2: the arm's front closes before the indirect arguments begin.)
                    if self.rcs_cls {
                        super::core2::rcsc::lap(super::core2::rcsc::C_FRONT);
                        super::native_pass::price::lap(super::core2::rcsc::C_FRONT);
                    }
                    let r = self.ind_card_single(gate, opcode, p, native_operands, a7);
                    if self.rcs_cls {
                        super::core2::rcsc::lap(super::core2::rcsc::C_IND);
                        super::native_pass::price::lap(super::core2::rcsc::C_IND);
                    }
                    r
                } else {
                    (None, None)
                };
                let was_card = card_single.is_some();
                if card_drawn.is_some() {
                    multi = card_drawn;
                }
                // (A recorder: a single indirect draw the card path refused is given back here, before
                // the CPU path reads its record or sets a register.)
                if self.core2_rec && card_single.is_none() && multi.is_none() && matches!(opcode, op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT) && super::tune::core2_ind() != 0 {
                    self.ind_refused();
                    return Flow::Next;
                }
                let mut _indirect_record = None;
                let args = match opcode {
                    op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT if multi.is_some() => None,
                    op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT if card_single.is_some() => card_single,
                    op::DRAW_INDEX_AUTO => Some(super::exec::DrawArgs { a7, count: p(0), instances, index: None, base_vertex: None, first_instance: 0, base_inst: None, card: None }),
                    op::DRAW_INDEX_2 => self.index_size().map(|sz| super::exec::DrawArgs { a7, count: p(3), instances, index: Some((addr64(p(1), p(2)), sz)), base_vertex: None, first_instance: 0, base_inst: None, card: None }),
                    op::DRAW_INDEX_OFFSET_2 => self.index_size().map(|sz| super::exec::DrawArgs { a7, count: p(2), instances, index: Some((self.index_base + p(1) as u64 * sz as u64, sz)), base_vertex: None, first_instance: 0, base_inst: None, card: None }),
                    op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT => {
                        // Arguments may have been written by earlier GPU work.
                        let offset = p(0);
                        let a = self.draw_indirect_base + u64::from(offset);
                        if native_operands {
                            self.native_index_operands(offset);
                        }
                        if obs::history(obs::group::LOWER) {
                            let arg_bytes = if opcode == op::DRAW_INDEX_INDIRECT { 20 } else { 16 };
                            _indirect_record = Some(obs::execution::Record { args: a, arg_bytes, ..obs::execution::Record::SINGLE }.scope());
                        }
                        let ta = super::exec::draw::trace_args_addr();
                        let traced = ta != 0 && a & !0xFFF == ta & !0xFFF;
                        super::exec::draw::TRACE_DRAW.with(|c| c.set(traced));
                        if traced && valid(a, 20) {
                            let w = unsafe { [rd32(a), rd32(a + 4), rd32(a + 8), rd32(a + 12), rd32(a + 16)] };
                            crate::info!("trace args {a:#x} [{}] for flip {}: {w:?} vs {:#x} ps {:#x} locs {:#x} repeat_ok {}", self.name, crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) + 1, super::shaders::ngg_addr(self), super::shaders::ps_addr(self), p(1), self.repeat_ok);
                        }
                        let laps = (!self.compute && super::tune::cp_classes()).then(|| {
                            IDRAW_GROUP.with(|g| g.set(if !self.main_gfx { 2 } else if self.past_wait.is_some() { 1 } else { 0 }));
                            Instant::now()
                        });
                        if (self.core2 || self.core2_rec) && super::tune::core2_ind() != 0 {
                            super::core2::ind::count(super::core2::ind::I_CPU_READS);
                        }
                        obs::timing::unattributed();
                        self.sync_reads_ind(&[(a, if opcode == op::DRAW_INDEX_INDIRECT { 20 } else { 16 })], IAS_SINGLE);
                        obs::timing::mark_if_enabled(super::core2::rcsc::C_IND);
                        if self.rcs_cls {
                            super::core2::rcsc::lap(super::core2::rcsc::C_IND);
                            super::native_pass::price::lap(super::core2::rcsc::C_IND);
                        }
                        idraw_part(0, laps);
                        let laps = laps.map(|_| Instant::now());
                        // The CP hands the base vertex and start instance to the
                        // shader through the user SGPRs the packet names
                        // (BASE_VTX_LOC [15:0], START_INST_LOC [31:16]: SH
                        // register offsets; as Mesa radeonsi emits them), and
                        // the instance id VGPR then starts at 0. Our Agc
                        // packets name no locations: the start instance goes
                        // to the bound shader's instance-offset slot.
                        let (vtx_loc, inst_loc) = (p(1) & 0xFFFF, p(1) >> 16);
                        let inst_loc = if inst_loc != 0 { inst_loc } else { self.instance_offset_loc() };
                        let args = if opcode == op::DRAW_INDIRECT && valid(a, 16) {
                            let w = unsafe { [rd32(a), rd32(a + 4), rd32(a + 8), rd32(a + 12)] };
                            obs::timing::mark_if_enabled(super::core2::rcsc::C_IND);
                            if w[0] == 0 || w[1] == 0 {
                                ia(IA_ZERO1);
                            }
                            if super::capture::capturing() {
                                indirect = Some(format!("args {w:?} locs {vtx_loc:#x}/{inst_loc:#x}"));
                            }
                            Some((super::exec::DrawArgs { a7, count: w[0], instances: w[1], index: None, base_vertex: Some(w[2] as i32), first_instance: w[3], base_inst: None, card: None }, w[2], w[3]))
                        } else if let Some(w) = (opcode == op::DRAW_INDEX_INDIRECT && valid(a, 20)).then(|| unsafe { [rd32(a), rd32(a + 4), rd32(a + 8), rd32(a + 12), rd32(a + 16)] }).and_then(|w| self.checked_index_args(a, w)) {
                            if native_operands {
                                // The guard may have reread the record.
                                np::raw_words(w, inst_loc);
                            }
                            if packet_operands { super::native_pass::packet::raw_words(w, inst_loc); }
                            if w[0] == 0 || w[1] == 0 {
                                if native_operands {
                                    np::zero_validated();
                                }
                                ia(IA_ZERO1 + 1);
                            }
                            if super::verify::args_check_on() {
                                self.args_checked = Some((a, w));
                            }
                            if super::drawring::on() {
                                super::drawring::note(super::shaders::ngg_addr(self), super::shaders::ps_addr(self), a, w, self.index_base, self.index_count);
                            }
                            if super::capture::capturing() {
                                let ty = self.reg(Space::Uc, crate::hle::libs::agc_cmd::REG_VGT_INDEX_TYPE) & 3;
                                indirect = Some(format!("args {w:?} locs {vtx_loc:#x}/{inst_loc:#x} index {:#x} type {ty} size {}{}", self.index_base, self.index_count, self.index_range(w[2], w[0])));
                            }
                            let sz = self.index_size();
                            let ok = sz.is_some() && self.cpu_args_base_ok(vtx_loc, inst_loc);
                            if self.rcs_cls {
                                super::core2::rcsc::lap(super::core2::rcsc::C_IND);
                                super::native_pass::price::lap(super::core2::rcsc::C_IND);
                            }
                            obs::timing::mark_if_enabled(super::core2::rcsc::C_IND);
                            idraw_part(1, laps);
                            if let Some(s) = sz {
                                ia_index(w[0], self.index_count, s);
                            }
                            match sz {
                                // The start instance as Vulkan's first instance
                                // (`tune cpu_args_base`): drawn here.
                                Some(sz) if ok => {
                                    ia(IA_ARGBASE);
                                    multi = Some(self.draw_cpu_args_base(gate, w, sz, inst_loc, a7));
                                    None
                                }
                                sz => {
                                    if sz.is_some() {
                                        ia(IA_ARGBASE + 1);
                                    }
                                    sz.map(|sz| (super::exec::DrawArgs { a7, count: w[0], instances: w[1], index: Some((self.index_base + w[2] as u64 * sz as u64, sz)), base_vertex: Some(w[3] as i32), first_instance: w[4], base_inst: None, card: None }, w[3], w[4]))
                                }
                            }
                        } else {
                            None
                        };
                        if let Some((_, bv, si)) = args {
                            if vtx_loc != 0 {
                                self.set_reg(Space::Sh, vtx_loc, bv);
                                ia(IA_SGPR);
                            }
                            if inst_loc != 0 {
                                self.set_reg(Space::Sh, inst_loc, si);
                                ia(IA_SGPR + 1);
                            }
                        }
                        args.map(|(mut a, _, _)| {
                            if inst_loc != 0 {
                                a.first_instance = 0;
                            }
                            a
                        })
                    }
                    op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI => {
                        multi = Some(std::borrow::Cow::Owned(self.draw_indirect_multi(opcode == op::DRAW_INDEX_INDIRECT_MULTI, p, a7)));
                        None
                    }
                    _ => {
                        obs::execution::note_disposition(obs::code::kind::DRAW, obs::code::disposition::UNSUPPORTED);
                        self.note("multi-draw packets are not rendered yet");
                        None
                    }
                };
                // (`DS_DRAW_RING`: direct draws too; the opcode stands in the arguments' column.)
                if super::drawring::on() && matches!(opcode, op::DRAW_INDEX_2 | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDEX_AUTO) {
                    if let Some(a) = args.as_ref() {
                        super::drawring::note(super::shaders::ngg_addr(self), super::shaders::ps_addr(self), opcode as u64, [a.count, a.instances, 0, 0, 0], a.index.map_or(0, |i| i.0), self.index_count);
                    }
                }
                self.last_draw = multi.take().unwrap_or(std::borrow::Cow::Borrowed("not executed"));
                let args_checked = self.args_checked.take();
                match args {
                    Some(a) => {
                        self.draw(a);
                        if was_card {
                            self.repeat_ok = super::tune::draw_repeat() && self.exec.as_ref().is_some_and(|e| e.repeat_ready());
                        }
                        if super::capture::draw_dumps() || super::capture::watching() || super::capture::listed_draw(self) {
                            // Per-draw target dumps: complete the draw first.
                            if let Some(e) = self.exec.as_mut() {
                                e.flush();
                            }
                        }
                    }
                    None if matches!(opcode, op::DRAW_INDEX_2 | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDEX_INDIRECT) && self.index_size().is_none() => {
                        obs::execution::note_disposition(obs::code::kind::DRAW, obs::code::disposition::UNSUPPORTED);
                        self.note("draws with 8-bit indices are not rendered yet")
                    }
                    None if _indirect_record.is_some() && self.last_draw == "not executed" => {
                        obs::execution::note_disposition(obs::code::kind::DRAW, obs::code::disposition::REJECTED);
                    }
                    None => {}
                }
                // (The `indargs` line: indirect draws drawn, the repeat of the draw before one too.)
                if opcode == op::DRAW_INDIRECT && self.last_draw.starts_with("drawn") {
                    ia(IA_DRAWN);
                } else if opcode == op::DRAW_INDEX_INDIRECT && self.last_draw.starts_with("drawn") {
                    ia(IA_DRAWN + 1);
                }
                // (`DS_ARGS_CHECK`: the arguments read, checked when the draw's batch completes.)
                if let Some((aa, w)) = args_checked {
                    let vs = super::shaders::ngg_addr(self);
                    if let Some(e) = self.exec.as_mut() {
                        e.add_args_check(aa, &w, vs);
                    }
                }
                if super::capture::capturing() {
                    let what = match opcode {
                        op::DRAW_INDEX_2 => format!(
                            "DRAW_INDEX_2 count {} index {:#x} type {} instances {}",
                            p(3),
                            addr64(p(1), p(2)),
                            self.reg(Space::Uc, crate::hle::libs::agc_cmd::REG_VGT_INDEX_TYPE) & 3,
                            self.num_instances
                        ),
                        op::DRAW_INDEX_AUTO => format!("DRAW_INDEX_AUTO count {} instances {}", p(0), self.num_instances),
                        op::DRAW_INDEX_OFFSET_2 => format!("DRAW_INDEX_OFFSET_2 count {} offset {} base {:#x}", p(2), p(1), self.index_base),
                        _ => format!("indirect draw opcode {opcode:#x} offset {:#x} base {:#x}{}", p(0), self.draw_indirect_base, indirect.take().map(|s| format!(" {s}")).unwrap_or_default()),
                    };
                    let what = match (h & 1 != 0).then(|| self.pred_value()) {
                        Some(Some((d, w))) => format!("{what} predicated ({w}: {})", if d { "draw" } else { "skip" }),
                        Some(None) => format!("{what} predicated (no predication set)"),
                        None => what,
                    };
                    super::capture::draw(self, &what);
                }
            }
            op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT => {
                DISPATCHES.fetch_add(1, Ordering::Relaxed);
                super::native_pass::span::count_decoded(at, n + 1, false);
                let mut indirect_groups = None;
                let mut indirect_extra: Option<[u32; 2]> = None;
                let mut gpu_read = false;
                if opcode == op::DISPATCH_DIRECT {
                    // DS_DELAY_CS=<shader>:<ms>: wait before that shader's
                    // dispatches (diagnosis of CPU/GPU data races).
                    static DELAY: std::sync::OnceLock<Option<(Vec<u64>, u64)>> = std::sync::OnceLock::new();
                    if let Some((list, ms)) = DELAY.get_or_init(|| {
                        let v = std::env::var("DS_DELAY_CS").ok()?;
                        let (a, ms) = v.split_once(':')?;
                        Some((a.split(',').filter_map(|x| u64::from_str_radix(x.trim_start_matches("0x"), 16).ok()).collect(), ms.parse().ok()?))
                    }) {
                        let cs = ((self.reg(Space::Sh, 0x20C) as u64) | ((self.reg(Space::Sh, 0x20D) as u64 & 0xFF) << 32)) << 8;
                        if list.contains(&cs) {
                            std::thread::sleep(std::time::Duration::from_millis(*ms));
                        }
                    }
                    super::emucheck::race_check(self, p(3));
                    super::emucheck::race_watch(self, p(3));
                    // DS_EMU_CHECK: interpret a sample of the groups first.
                    let check = if super::exec::enabled() && super::emucheck::wanted(self) {
                        self.sync();
                        super::emucheck::prepare(self, [p(0), p(1), p(2)], p(3))
                    } else {
                        None
                    };
                    self.dispatch([p(0), p(1), p(2)], p(3));
                    if let Some(c) = check {
                        self.sync();
                        super::emucheck::compare(c);
                    }
                } else {
                    // Graphics ring: [offset from the SET_BASE base, initiator];
                    // compute queues: [address lo, address hi, initiator] (the
                    // form sceAgcAcbDispatchIndirect emits).
                    let (a, initiator) = if n >= 3 { (addr64(p(0), p(1)), p(2)) } else { (self.dispatch_indirect_base + p(0) as u64, p(1)) };
                    // Arguments that GPU work still writes: the GPU reads them
                    // (captures and interpreter checks need the group counts).
                    let _record = if obs::history(obs::group::LOWER) {
                        Some(obs::execution::Record { args: a, arg_bytes: 12, ..obs::execution::Record::SINGLE }.scope())
                    } else {
                        None
                    };
                    let gpu = valid(a, 12) && !super::capture::capturing() && !(super::exec::enabled() && super::emucheck::wanted(self)) && self.dispatch_gpu_indirect(a, initiator);
                    gpu_read = gpu;
                    if !gpu {
                        // Arguments may have been written by earlier GPU work.
                        obs::timing::unattributed();
                        super::flipw::set_kind(super::flipw::K_DISPATCH_ARGS);
                        self.sync_reads(&[(a, 12)]);
                        super::flipw::set_kind(usize::MAX);
                        if !valid(a, 12) {
                            obs::execution::note_disposition(obs::code::kind::DISPATCH, obs::code::disposition::INVALID);
                            crate::warn!("gpu[{}]: DISPATCH_INDIRECT arguments at {a:#x} outside guest memory (dispatch skipped)", self.name);
                        }
                        if valid(a, 12) {
                            let g = unsafe { [rd32(a), rd32(a + 4), rd32(a + 8)] };
                            obs::timing::mark_if_enabled(super::core2::rcsc::C_IND);
                            super::exec::note_cpu_args(self, g);
                            indirect_groups = Some(g);
                            // Captures: the two dwords after the group counts
                            // (titles keep item counts there).
                            if super::capture::capturing() && valid(a + 12, 8) {
                                indirect_extra = Some(unsafe { [rd32(a + 12), rd32(a + 16)] });
                            }
                            // DS_EMU_CHECK: interpret a sample of the groups first
                            // (after the earlier work has completed).
                            let check = if super::exec::enabled() && super::emucheck::wanted(self) {
                                self.sync();
                                super::emucheck::prepare(self, g, initiator)
                            } else {
                                None
                            };
                            super::exec::set_cpu_indirect(true);
                            self.dispatch(g, initiator);
                            super::exec::set_cpu_indirect(false);
                            if let Some(c) = check {
                                self.sync();
                                super::emucheck::compare(c);
                            }
                        }
                    }
                }
                // DS_TRACE_CS=<shader>[,<shader>..]: the first 8 dispatches of
                // each of those compute shaders log their resources and what
                // the image cache holds for each image (diagnostics).
                if !trace_cs_list().is_empty() {
                    let cs = ((self.reg(Space::Sh, 0x20C) as u64) | ((self.reg(Space::Sh, 0x20D) as u64 & 0xFF) << 32)) << 8;
                    if trace_cs_list().contains(&cs) {
                        static SEEN: parking_lot::Mutex<Vec<(u64, u32)>> = parking_lot::Mutex::new(Vec::new());
                        let n = {
                            let mut g = SEEN.lock();
                            match g.iter_mut().find(|e| e.0 == cs) {
                                Some(e) => {
                                    e.1 += 1;
                                    e.1
                                }
                                None => {
                                    g.push((cs, 1));
                                    1
                                }
                            }
                        };
                        if n <= 8 {
                            let mut lines = Vec::new();
                            if let Ok(p) = super::shaders::prepare_compute(self, true) {
                                lines.extend(super::shaders::describe_resources(&p));
                                for r in &p.resources {
                                    if let super::shaders::Resolved::Image(t) = r {
                                        lines.push(format!("image {:#x}: {}", t.base, super::images::with(|im| im.describe(t))));
                                    }
                                }
                            }
                            crate::info!(
                                "gpu[{}]: trace cs {cs:#x} dispatch #{n} {}x{}x{} at flip {}:\n    {}",
                                self.name,
                                p(0),
                                p(1),
                                p(2),
                                super::FRAMES.load(Ordering::Relaxed),
                                lines.join("\n    ")
                            );
                        }
                    }
                }
                if super::capture::dispatch_dumps() || super::capture::watching() {
                    // Per-dispatch image dumps and pixel watches: complete
                    // the dispatch first.
                    if let Some(e) = self.exec.as_mut() {
                        e.flush();
                    }
                }
                if super::capture::capturing() {
                    let what = if opcode == op::DISPATCH_DIRECT {
                        format!("DISPATCH_DIRECT {}x{}x{} initiator {:#x}", p(0), p(1), p(2), p(3))
                    } else {
                        let g = indirect_groups.map(|g| format!(" groups {}x{}x{}", g[0], g[1], g[2])).unwrap_or_else(|| if gpu_read { " (groups read by the GPU)".into() } else { " (skipped)".into() });
                        let g = match indirect_extra {
                            Some(x) => format!("{g} (then {:#x} {:#x})", x[0], x[1]),
                            None => g,
                        };
                        if n >= 3 {
                            format!("DISPATCH_INDIRECT args {:#x}{g}", addr64(p(0), p(1)))
                        } else {
                            format!("DISPATCH_INDIRECT {:#x} base {:#x}{g}", p(0), self.dispatch_indirect_base)
                        }
                    };
                    super::capture::dispatch(self, &what);
                    // DS_REPEAT_CS=<shader>: run that captured direct dispatch
                    // again on the same inputs (determinism checks with
                    // DS_CAPTURE_DISPATCHES).
                    let cs = ((self.reg(Space::Sh, 0x20C) as u64) | ((self.reg(Space::Sh, 0x20D) as u64 & 0xFF) << 32)) << 8;
                    if opcode == op::DISPATCH_DIRECT && std::env::var("DS_REPEAT_CS").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()) == Some(cs) {
                        self.dispatch([p(0), p(1), p(2)], p(3));
                        if let Some(e) = self.exec.as_mut() {
                            e.flush();
                        }
                        super::capture::dispatch(self, &format!("{what} (repeated)"));
                    }
                }
            }
            // CP memory writes wait for shaders only after a partial flush or
            // acquire (titles synchronize with those or RELEASE_MEM first).
            op::WRITE_DATA => {
                Self::stamp_writer(at, opcode);
                self.write_data::<STREAMOUT>(n, p);
            }
            op::COPY_DATA => {
                Self::stamp_writer(at, opcode);
                self.copy_data::<STREAMOUT>(p);
            }
            op::DMA_DATA => {
                Self::stamp_writer(at, opcode);
                self.dma_data::<STREAMOUT>(p);
            }
            op::RELEASE_MEM => {
                Self::stamp_writer(at, opcode);
                self.release_mem(p);
            }
            op::WAIT_REG_MEM => {
                if !super::tune::lazy_wait_submit() && self.held.is_none() {
                    self.submit_gpu("wait");
                }
                let c = p(0);
                let a = addr64(p(1), p(2));
                let flow = self.wait_with_stamp(c, a, false, p(3) as u64, p(4) as u64, at);
                self.end_copy_scope_after_wait(a, false);
                return flow;
            }
            op::WAIT_REG_MEM64 => {
                if !super::tune::lazy_wait_submit() && self.held.is_none() {
                    self.submit_gpu("wait");
                }
                let c = p(0);
                let a = addr64(p(1), p(2));
                let flow = self.wait_with_stamp(c, a, true, addr64(p(3), p(4)), addr64(p(5), p(6)), at);
                self.end_copy_scope_after_wait(a, true);
                return flow;
            }
            op::COND_EXEC => {
                self.sync();
                let a = addr64(p(0), p(1));
                // Another queue's unfinished batch may write it (queues run
                // ahead on promises).
                self.sync_reads(&[(a, 4)]);
                let skip = p(3) & 0x3FFF;
                // DS_TRACE_COND=1 (diagnosis): each COND_EXEC, its word and outcome.
                static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if *TRACE.get_or_init(|| std::env::var("DS_TRACE_COND").is_ok_and(|v| v == "1")) {
                    let v = if valid(a, 4) { unsafe { rd32(a) } } else { 0xdead_beef };
                    crate::info!("trace cond [{}] for flip {}: COND_EXEC at {at:#x} word {a:#x} = {v:#x}, {} dwords {}", self.name, crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed) + 1, skip, if v == 0 { "skipped" } else { "run" });
                }
                let skipped = valid(a, 4) && unsafe { rd32(a) } == 0;
                if obs::history(obs::group::LOWER) {
                    let parent = obs::current();
                    if parent != 0 {
                        let target = at + 4 * (n + 1 + if skipped { u64::from(skip) } else { 0 });
                        obs::words(parent, obs::code::words::BRANCH, &[u64::from(!skipped), target, obs::U]);
                    }
                }
                if skipped {
                    return Flow::Skip(skip);
                }
            }
            op::INDIRECT_BUFFER => {
                let a = addr64(p(0) & !3, p(1));
                let c = p(2);
                let size = c & 0xF_FFFF;
                if c & (1 << 20) != 0 {
                    return Flow::Chain(a, size, 0);
                }
                self.run_indirect(a, size);
            }
            op::REWIND => {
                if !self.compute {
                    super::precache::end_scope(2);
                    super::subsnap::note_release(true);
                    self.fe2_sync(None);
                }
                // The parser stalls until the CPU marks the packet valid.
                if p(0) & (1 << 31) == 0 {
                    return self.poll_until(at, &format!("REWIND at {at:#x} (waiting for the valid bit)"), || unsafe { rd32(at + 4) } & (1 << 31) != 0);
                }
            }
            _ => {
                if self.unknown_seen.insert(opcode) {
                    let words: Vec<String> = (0..n.min(8)).map(|i| format!("{:08x}", p(i))).collect();
                    crate::warn!("gpu[{}]: unhandled PM4 opcode {opcode:#04x} (header {h:#010x}, {n} dwords: {}) at {at:#x}", self.name, words.join(" "));
                }
            }
        }
        Flow::Next
    }

    fn set_range<const STREAMOUT: bool>(&mut self, space: Space, first: u32, n: u64, p: &dyn Fn(u64) -> u32) {
        let Some(census) = self.setter_packet(space) else {
            for i in 1..n {
                let register = first + (i - 1) as u32;
                let value = p(i);
                self.set_reg(space, register, value);
                if STREAMOUT { super::native_pass::setters::streamout_write(space, register, Some(value)); }
            }
            return;
        };
        for i in 1..n {
            let register = first + (i - 1) as u32;
            let value = p(i);
            census.write(space, register, value);
            self.set_reg(space, register, value);
            if STREAMOUT { super::native_pass::setters::streamout_write(space, register, Some(value)); }
        }
    }

    #[inline]
    fn setter_packet(&self, space: Space) -> Option<super::native_pass::setters::Packet> {
        if space == Space::Sh || self.scout || self.core2 || self.core2_rec { return None; }
        super::native_pass::setters::Packet::begin()
    }

    /// Our indirect register packets: memory holds `n` {offset, value} pairs.
    /// A register-pair load inside an open whole pass (F1): the pass's copy of the table, after one live re-read equal to
    /// it. None (no pass open, or the pass is vetoed: no copy for this packet, another opcode, or the table changed): load from memory.
    #[inline]
    fn whole_pairs(&mut self, at: u64, opcode: u32, a: u64, n: u32) -> Option<Vec<u32>> {
        if !self.whole.open() { return None; }
        let read = |a: u64| valid(a, 4).then(|| unsafe { rd32(a) });
        self.whole.pair_load(at, opcode, a, n, &read)
    }

    /// `copy`: the register words (offset, value per pair) a whole pass copied at its bind, in place of the live table.
    fn load_pairs<const STREAMOUT: bool>(&mut self, space: Space, a: u64, n: u32, copy: Option<&[u32]>) {
        if n == 0 {
            return;
        }
        if !valid(a, 8 * n as u64) {
            if STREAMOUT { super::native_pass::setters::streamout_gap(); }
            crate::error!("gpu[{}]: register pairs at {a:#x} ({n}) outside guest memory", self.name);
            return;
        }
        if let (Some(e), true) = (self.exec.as_mut(), self.held.is_some()) {
            e.note_held_reads(&[(a, 8 * n as u64)], 5);
        }
        if super::flipw::on() {
            super::flipw::read(super::flipw::K_REGS, a, 8 * n as u64, false, None);
        }
        let pair = |i: u64| match copy {
            Some(words) => (words[2 * i as usize], words[2 * i as usize + 1]),
            None => unsafe { (rd32(a + 8 * i), rd32(a + 8 * i + 4)) },
        };
        let Some(census) = self.setter_packet(space) else {
            for i in 0..n as u64 {
                let (o, v) = pair(i);
                let register = o & 0xFFFF;
                self.set_reg(space, register, v);
                if STREAMOUT { super::native_pass::setters::streamout_write(space, register, None); }
            }
            return;
        };
        for i in 0..n as u64 {
            let (o, v) = pair(i);
            let register = o & 0xFFFF;
            census.write(space, register, v);
            self.set_reg(space, register, v);
            if STREAMOUT { super::native_pass::setters::streamout_write(space, register, None); }
        }
    }

    #[cfg(test)]
    pub(in crate::gpu) fn load_context_pairs_fixture(&mut self, address: u64) {
        self.load_pairs::<false>(Space::Ctx, address, 1, None);
    }

    fn stamp_writer(at: u64, opcode: u32) {
        use super::native_pass::clip::stamp::pw;
        let epoch = pw::active_epoch();
        if epoch != 0 { pw::record_writer(epoch, at, opcode); }
    }

    fn write_data<const STREAMOUT: bool>(&mut self, n: u64, p: &dyn Fn(u64) -> u32) {
        let c = p(0);
        let dst = (c >> 8) & 0xF;
        let no_incr = (c >> 16) & 1 != 0;
        let a = addr64(p(1), p(2));
        let count = n.saturating_sub(3);
        match dst {
            1 | 2 | 5 => {
                if !valid(a, 4 * count.max(1)) {
                    crate::error!("gpu[{}]: WRITE_DATA to {a:#x} outside guest memory", self.name);
                    return;
                }
                if count == 0 {
                    return;
                }
                let vals: Vec<u32> = (0..count).map(|i| p(3 + i)).collect();
                let (name, at) = (self.name.clone(), self.cur_packet);
                let len = if no_incr { 4 } else { 4 * count };
                let label = match (count, no_incr) {
                    (1, _) => Some((vals[0] as u64, 4u8)),
                    (2, false) => Some((vals[0] as u64 | (vals[1] as u64) << 32, 8u8)),
                    _ => None,
                };
                // Without address increment only the last value stays.
                let gpu_vals = if no_incr { vec![*vals.last().unwrap()] } else { vals.clone() };
                let track = label.is_some() && self.self_lbl_on();
                let s0 = if track { self.last_seq_now() } else { 0 };
                // (`tune rc3_label`: a crossed label write of this command processor's own part is not done by
                // the GPU in 1 and 2: 1 the CP write after the flush it follows (`effect`), 2 written now.)
                let lm = if label.is_some() { self.l3_label_serial() } else { None };
                if lm.is_some() {
                    RC_LBL[0].fetch_add(1, Ordering::Relaxed);
                }
                if matches!(lm, Some(2) | Some(4)) {
                    super::joins::cp_event();
                    super::replay::note_cp_write(a, len);
                    super::forward::written(a, len);
                    for (i, v) in gpu_vals.iter().enumerate() {
                        unsafe { wr32(a + 4 * i as u64, *v) };
                    }
                    super::exec::hist_note_cpu(&self.name, a, len);
                    super::fe2::invalidate(a, len);
                    note_write(&name, a, vals[0] as u64 | (vals.get(1).copied().unwrap_or(0) as u64) << 32, at);
                    RC_LBL[3].fetch_add(1, Ordering::Relaxed);
                    self.fence_pending = false;
                    if lm == Some(4) {
                        self.drain_label();
                    }
                    if track {
                        self.self_lbl_note(a, s0);
                    }
                    return;
                }
                if lm == Some(1) {
                    self.fence_pending = true;
                    RC_LBL[2].fetch_add(1, Ordering::Relaxed);
                }
                if matches!(lm, None | Some(0) | Some(3)) && self.gpu_cp_write(a, &gpu_vals, label, false) {
                    if matches!(lm, Some(0) | Some(3)) {
                        RC_LBL[1].fetch_add(1, Ordering::Relaxed);
                    }
                    if track {
                        self.self_lbl_note(a, s0);
                    }
                    return;
                }
                if lm == Some(1) {
                    if let Some(e) = self.exec.as_mut() {
                        e.lbl_mark(true);
                    }
                }
                let seq = self.effect(
                    false,
                    Some((a, len)),
                    Box::new(move || {
                        for (i, v) in vals.iter().enumerate() {
                            let d = if no_incr { a } else { a + 4 * i as u64 };
                            unsafe { wr32(d, *v) };
                        }
                        if vals.len() <= 4 {
                            note_write(&name, a, vals[0] as u64 | (vals.get(1).copied().unwrap_or(0) as u64) << 32, at);
                        }
                    }),
                );
                if lm == Some(1) {
                    if let Some(e) = self.exec.as_mut() {
                        e.lbl_mark(false);
                    }
                    if seq.is_some() {
                        super::exec::RC3_N[super::exec::R3_BND].fetch_add(1, Ordering::Relaxed);
                    }
                }
                if let (Some(s), Some((v, bytes))) = (seq, label) {
                    promise(s, a, v, bytes, true, self.fe2_promise_view());
                }
                if track {
                    self.self_lbl_note(a, s0);
                }
            }
            0 => {
                let census = self.setter_packet(Space::Ctx);
                for i in 0..count {
                    let r = (a as u32).wrapping_add(if no_incr { 0 } else { 4 * i as u32 });
                    let value = p(3 + i);
                    self.write_reg_addr(r, value, census.as_ref());
                    if STREAMOUT { super::native_pass::setters::streamout_address(r, Some(value)); }
                }
            }
            _ => {
                if self.unknown_seen.insert(0x1_0000 | dst) {
                    let words: Vec<String> = (0..n.min(6)).map(|i| format!("{:08x}", p(i))).collect();
                    crate::warn!("gpu[{}]: WRITE_DATA with dst_sel {dst} ignored (addr {a:#x}; {})", self.name, words.join(" "));
                }
            }
        }
    }

    fn write_reg_addr(&mut self, r: u32, v: u32, census: Option<&super::native_pass::setters::Packet>) {
        let (space, index) = match r {
            0x28000..=0x2FFFF => (Space::Ctx, (r - CTX_BASE) / 4),
            0xB000..=0xBFFF => (Space::Sh, (r - SH_BASE) / 4),
            0x30000..=0x3FFFF => (Space::Uc, (r - UC_BASE) / 4),
            // Dword-index form (MMIO offsets).
            1..=0xFFFF => return self.write_reg_addr(r * 4, v, census),
            _ => return,
        };
        if let Some(packet) = census { packet.write(space, index, v); }
        self.set_reg(space, index, v);
    }

    fn copy_data<const STREAMOUT: bool>(&mut self, p: &dyn Fn(u64) -> u32) {
        let c = p(0);
        let src = c & 0xF;
        let dst = (c >> 8) & 0xF;
        let wide = (c >> 16) & 1 != 0;
        let src_v = addr64(p(1), p(2));
        let dst_a = addr64(p(3), p(4));
        if STREAMOUT && dst == 0 && wide { super::native_pass::setters::streamout_gap(); }
        if matches!(src, 1 | 2) && !valid(src_v, 8) {
            if STREAMOUT && dst == 0 { super::native_pass::setters::streamout_address(dst_a as u32, None); }
            crate::error!("gpu[{}]: COPY_DATA from {src_v:#x} outside guest memory", self.name);
            return;
        }
        if !matches!(src, 0 | 1 | 2 | 5 | 9) {
            self.note("COPY_DATA from GDS/perf counters reads 0");
        }
        let reg = if src == 0 { self.reg_by_addr(src_v as u32) as u64 } else { 0 };
        let read = move || -> u64 {
            match src {
                0 => reg,
                1 | 2 => {
                    if wide { unsafe { rd64(src_v) } } else { (unsafe { rd32(src_v) }) as u64 }
                }
                5 => src_v,
                9 => gpu_clock(),
                _ => 0,
            }
        };
        match dst {
            1 | 2 | 5 => {
                if !valid(dst_a, 8) {
                    crate::error!("gpu[{}]: COPY_DATA to {dst_a:#x} outside guest memory", self.name);
                    return;
                }
                if obs::history(obs::group::LOWER) {
                    obs::execution::side_effect(op::COPY_DATA.into(), &[src.into(), dst.into(), src_v, dst_a, if wide { 8 } else { 4 }]);
                }
                let (name, at) = (self.name.clone(), self.cur_packet);
                let seq = self.effect(
                    false,
                    Some((dst_a, if wide { 8 } else { 4 })),
                    Box::new(move || {
                        let value = read();
                        if wide { unsafe { wr64(dst_a, value) } } else { unsafe { wr32(dst_a, value as u32) } }
                        note_write(&name, dst_a, value, at);
                    }),
                );
                if let (Some(s), true) = (seq, matches!(src, 1 | 2)) {
                    super::exec::note_cp_source(s, (src_v, if wide { 8 } else { 4 }));
                }
            }
            0 => {
                // A register needs the value now: memory sources must be current.
                if matches!(src, 1 | 2) && self.exec.as_ref().is_some_and(|e| e.busy()) {
                    self.sync();
                }
                let v = read();
                if obs::history(obs::group::LOWER) {
                    obs::execution::side_effect(op::COPY_DATA.into(), &[src.into(), dst.into(), src_v, dst_a, 4, v]);
                }
                let census = self.setter_packet(Space::Ctx);
                self.write_reg_addr(dst_a as u32, v as u32, census.as_ref());
                if STREAMOUT {
                    super::native_pass::setters::streamout_address(dst_a as u32, (src == 5).then_some(v as u32));
                }
            }
            _ => {
                obs::execution::note_disposition(obs::code::kind::SIDE_EFFECT, obs::code::disposition::UNSUPPORTED);
                self.note("COPY_DATA to GDS/other ignored");
            }
        }
    }

    fn dma_data<const STREAMOUT: bool>(&mut self, p: &dyn Fn(u64) -> u32) {
        let c1 = p(0);
        let c6 = p(5);
        let src_sel = (c1 >> 29) & 3;
        let dst_sel = (c1 >> 20) & 3;
        let bytes = (c6 & 0x03FF_FFFF) as u64;
        let sas = (c6 >> 26) & 1 != 0;
        let das = (c6 >> 27) & 1 != 0;
        let saic = (c6 >> 28) & 1 != 0;
        let daic = (c6 >> 29) & 1 != 0;
        let src = addr64(p(1), p(2));
        let dst = addr64(p(3), p(4));
        if bytes == 0 {
            return;
        }
        if dst_sel == 1 || das {
            if STREAMOUT && das { super::native_pass::setters::streamout_gap(); }
            self.note("DMA_DATA to GDS/registers ignored");
            return;
        }
        if !valid(dst, if daic { 4 } else { bytes }) {
            crate::error!("gpu[{}]: DMA_DATA to {dst:#x}+{bytes:#x} outside guest memory", self.name);
            return;
        }
        let (name, at) = (self.name.clone(), self.cur_packet);
        let range = Some((dst, if daic { 4 } else { bytes }));
        if obs::history(obs::group::LOWER) {
            obs::execution::side_effect(op::DMA_DATA.into(), &[src_sel.into(), dst_sel.into(), src, dst, bytes, c6.into()]);
        }
        super::precache::invalidate(dst, if daic { 4 } else { bytes });
        super::exec::trace_writes(|| format!("{} DMA_DATA (src_sel {src_sel}, from {src:#x})", self.name), dst, bytes);
        if super::exec::write_journal_on() {
            super::exec::journal_write(dst, if daic { 4 } else { bytes as u64 }, &self.name, src, u32::MAX, "CP DMA", false);
        }
        if super::exec::enabled() {
            // (Held: the packet's effect is dropped and it runs again later, `effect`; its value
            // is noted then, a note now would let another queue's use apply it first.)
            let held = self.held.is_some();
            super::images::with(|im| {
                // A fill of memory with an immediate dword of one byte value (a clear code): a
                // fast clear over metadata it covers has that value, no read after the GPU
                // work; other dwords are other data, read at the image's use (2026-11-18 night).
                // (Its own range noted as the fill alone: `note_meta_writes_but_fill`.)
                let fill = !held && src_sel == 2 && dst_sel == 0 && !das && !daic && super::images::uniform_word(&[src as u32]).is_some();
                if fill {
                    im.note_meta_writes_but_fill(&[(dst, bytes as u64)], dst, bytes as u64);
                } else {
                    im.note_meta_writes(&[(dst, if daic { 4 } else { bytes as u64 })]);
                }
                im.note_overwrites(&[(dst, if daic { 4 } else { bytes as u64 })]);
                if fill {
                    im.note_meta_fill(dst, bytes, src as u32);
                }
            });
        }
        match src_sel {
            2 => {
                // Fill with the immediate dword.
                let v = src as u32;
                self.effect(
                    false,
                    range,
                    Box::new(move || {
                        if daic {
                            unsafe { wr32(dst, v) };
                            note_write(&name, dst, v as u64, at);
                        } else {
                            for i in 0..bytes / 4 {
                                unsafe { wr32(dst + 4 * i, v) };
                            }
                            note_block(&name, dst, bytes, at);
                        }
                    }),
                );
            }
            0 | 3 if !sas => {
                if !valid(src, if saic { 4 } else { bytes }) {
                    crate::error!("gpu[{}]: DMA_DATA from {src:#x}+{bytes:#x} outside guest memory", self.name);
                    return;
                }
                let seq = self.effect(
                    false,
                    range,
                    Box::new(move || {
                        if saic || daic {
                            for i in 0..bytes / 4 {
                                let s = if saic { src } else { src + 4 * i };
                                let d = if daic { dst } else { dst + 4 * i };
                                unsafe { wr32(d, rd32(s)) };
                            }
                        } else {
                            unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, bytes as usize) };
                            // Shared copies checked in this epoch are stale now.
                            super::precache::invalidate(dst, bytes);
                        }
                        note_block(&name, dst, if daic { 4 } else { bytes }, at);
                    }),
                );
                if let Some(s) = seq {
                    super::exec::note_cp_source(s, (src, if saic { 4 } else { bytes }));
                }
            }
            _ => {
                // Register or GDS source: register values / counters.
                let v = if sas { self.reg_by_addr(src as u32) } else { 0 };
                self.note("DMA_DATA from registers/GDS: register value or 0");
                super::replay::note_cp_write(dst, if daic { 4 } else { bytes });
                super::joins::cp_event();
                super::forward::written(dst, if daic { 4 } else { bytes });
                for i in 0..(bytes / 4).max(1) {
                    unsafe { wr32(if daic { dst } else { dst + 4 * i }, v) };
                }
                // (Front end 2: the mirror no longer holds what it changed, as
                // `effect` says for the other forms.)
                if super::fe2::on() {
                    super::fe2::invalidate(dst, if daic { 4 } else { bytes });
                }
                if let Some(o) = obs::sync::Publication::capture() {
                    o.completed(dst, if daic { 4 } else { bytes }, self.cur_packet, self.cur_opcode);
                }
                cpw_note(&self.name, dst, if daic { 4 } else { bytes }, self.cur_packet, self.cur_opcode);
            }
        }
    }

    fn release_mem(&mut self, p: &dyn Fn(u64) -> u32) {
        if let Some(e) = self.exec.as_mut() {
            e.note_sync();
        }
        let data_cntl = p(1);
        let int_sel = (data_cntl >> 24) & 7;
        let data_sel = (data_cntl >> 29) & 7;
        RELEASE_KINDS[(data_sel * 8 + int_sel) as usize].fetch_add(1, Ordering::Relaxed);
        let a = addr64(p(2) & !3, p(3));
        let data = addr64(p(4), p(5));
        let ctx = p(6);
        if data_sel > 4 {
            self.note("RELEASE_MEM with GDS data ignored");
        }
        let write = matches!(data_sel, 1..=4);
        if write && !valid(a, 8) {
            obs::execution::note_disposition(obs::code::kind::SIDE_EFFECT, obs::code::disposition::INVALID);
            crate::error!("gpu[{}]: RELEASE_MEM to {a:#x} outside guest memory", self.name);
            return;
        }
        if obs::history(obs::group::LOWER) {
            let bytes = match data_sel { 1 => 4, 2..=4 => 8, _ => 0 };
            obs::execution::side_effect(op::RELEASE_MEM.into(), &[a, bytes, int_sel.into(), data_sel.into(), ctx.into()]);
        }
        let (name, at) = (self.name.clone(), self.cur_packet);
        let track = matches!(data_sel, 1 | 2) && (int_sel == 0 || int_sel == 3) && self.self_lbl_on();
        let s0 = if track { self.last_seq_now() } else { 0 };
        if matches!(data_sel, 1 | 2) && (int_sel == 0 || int_sel == 3) {
            let (vals, label) = if data_sel == 1 { (vec![data as u32], (data & 0xFFFF_FFFF, 4u8)) } else { (vec![data as u32, (data >> 32) as u32], (data, 8u8)) };
            // (`tune rc3_label`, as at WRITE_DATA: a crossed label write of this command processor's own part.)
            let lm = self.l3_label_serial();
            if lm.is_some() {
                RC_LBL[0].fetch_add(1, Ordering::Relaxed);
            }
            if matches!(lm, Some(2) | Some(4)) {
                let len = 4 * vals.len() as u64;
                super::joins::cp_event();
                super::replay::note_cp_write(a, len);
                super::forward::written(a, len);
                for (i, v) in vals.iter().enumerate() {
                    unsafe { wr32(a + 4 * i as u64, *v) };
                }
                super::exec::hist_note_cpu(&self.name, a, len);
                super::fe2::invalidate(a, len);
                note_write(&name, a, data, at);
                RC_LBL[3].fetch_add(1, Ordering::Relaxed);
                self.fence_pending = false;
                if lm == Some(4) {
                    self.drain_label();
                }
                if track {
                    self.self_lbl_note(a, s0);
                }
                return;
            }
            if lm == Some(1) {
                RC_LBL[2].fetch_add(1, Ordering::Relaxed);
            }
            if matches!(lm, None | Some(0) | Some(3)) && self.gpu_cp_write(a, &vals, Some(label), true) {
                if matches!(lm, Some(0) | Some(3)) {
                    RC_LBL[1].fetch_add(1, Ordering::Relaxed);
                }
                if track {
                    self.self_lbl_note(a, s0);
                }
                return;
            }
        }
        // Neither a write nor an interrupt: nothing the CPU would do after the
        // GPU work (deferring it ended the batch for an empty action).
        if !write && (int_sel == 0 || int_sel == 3) {
            return;
        }
        // The title's GPU timestamps (the GPU clock without an interrupt):
        // written now, in the clock `gpu_clock` gives, by the command
        // processor that meets them (FINDINGS.md 2026-11-10 late morning: the
        // swamp x1.037, the vista x1.026 against bottom-of-pipe queries stored
        // by a kernel; the title does not react to the values, 2026-11-04).
        if matches!(data_sel, 3 | 4) && (int_sel == 0 || int_sel == 3) {
            if self.core2 && self.core2_ts_planned {
                // (Written by the planner, in stream order: `core2_timestamp`.)
                super::joins::cp_event();
            } else {
                cpu_timestamp(a);
            }
            self.fence_pending = false;
            return;
        }
        let seq = self.effect(
            true,
            write.then_some((a, 8)),
            Box::new(move || {
                if write {
                    match data_sel {
                        1 => unsafe { wr32(a, data as u32) },
                        2 => unsafe { wr64(a, data) },
                        _ => unsafe { wr64(a, gpu_clock()) },
                    }
                    note_write(&name, a, data, at);
                }
                // Not for a replayed frame (`gpu::replay`): the title is held.
                if int_sel != 0 && int_sel != 3 && !super::replay::replaying() {
                    EOP_INTERRUPTS.fetch_add(1, Ordering::Relaxed);
                    crate::hle::libs::agcdriver::raise_eop(ctx);
                }
            }),
        );
        if let Some(s) = seq {
            match data_sel {
                1 => promise(s, a, data & 0xFFFF_FFFF, 4, true, self.fe2_promise_view()),
                2 => promise(s, a, data, 8, true, self.fe2_promise_view()),
                _ => {}
            }
        }
        if track {
            self.self_lbl_note(a, s0);
        }
    }

    fn wait_with_stamp(&mut self, control: u32, a: u64, wide: bool, reference: u64, mask: u64, at: u64) -> Flow {
        let epoch = super::native_pass::clip::stamp::pw::record_wait(&mut self.stamp_timeline, at, self.settling);
        self.wait(control, a, wide, reference, mask, at, epoch)
    }

    /// Polls `addr` until the comparison holds (WAIT_REG_MEM).
    fn wait(&mut self, control: u32, a: u64, wide: bool, reference: u64, mask: u64, at: u64, stamp_epoch: u64) -> Flow {
        use super::native_pass::clip::stamp::pw::{self, Cause};
        // (P2: a wait ends this thread's draw-join run, `joins::cp_event`.)
        super::joins::cp_event();
        // (Saved-frame tool: how often this queue reached this packet in the frame, as the walk counts it; the settle of a wait
        // recording went on past is the same packet's.)
        let wait_nth = if (control >> 4) & 3 == 1 && valid(a, 8) {
            if self.settling {
                self.rel_nth.take().filter(|r| r.0 == at).map(|r| r.1)
            } else {
                super::replay::wait_reached(&self.name, self.sub_index, at)
            }
        } else {
            None
        };
        if obs::history(obs::group::LOWER) {
            let opcode = if wide { op::WAIT_REG_MEM64 } else { op::WAIT_REG_MEM };
            obs::execution::side_effect(opcode.into(), &[a, if wide { 8 } else { 4 }, reference, mask, control.into()]);
        }
        if self.held.is_some() {
            pw::record_cause(stamp_epoch, || Cause::HeldSettling);
            return self.held_wait(control, a, wide, reference, mask);
        }
        let func = control & 7;
        let mem = (control >> 4) & 3 == 1;
        if !mem {
            pw::record_cause(stamp_epoch, || Cause::Unknown);
            let v = self.reg_by_addr(a as u32) as u64;
            if !compare(func, v & mask, reference & mask) {
                self.note("WAIT_REG_MEM on a register that does not match: continuing");
            }
            return Flow::Next;
        }
        if !valid(a, 8) {
            pw::record_cause(stamp_epoch, || Cause::Unknown);
            crate::error!("gpu[{}]: WAIT_REG_MEM on {a:#x} outside guest memory", self.name);
            return Flow::Next;
        }
        // (`tune run_cross` counters: a wait for the label this command processor wrote last; a
        // batch closed or submitted since the write counts as closed.)
        let sw = if self.self_lbl.is_some_and(|s| s.0 == a) { self.self_lbl.take() } else { None };
        let sw_clean = sw.is_some_and(|(_, s)| self.last_seq_now() == s);
        if sw.is_some() && !sw_clean {
            RC_X3[2].fetch_add(1, Ordering::Relaxed);
        }
        // The label is read from guest memory: as for command buffers
        // (`before_fetch`), no home for reads goes over it, and GPU-written
        // parts of one already there are written back first.
        self.before_fetch(a, 8);
        let read = move || if wide { unsafe { rd64(a) } } else { (unsafe { rd32(a) }) as u64 };
        WAITED.lock().get_or_insert_with(HashSet::new).insert(a & !7);
        self.last_wait_gpu = false;
        self.last_wait_kind = b'-';
        self.last_wait_func = func;
        let v0 = read();
        if super::flipw::on() {
            super::flipw::read(super::flipw::K_LABEL, a, if wide { 8 } else { 4 }, false, None);
        }
        if compare(func, v0 & mask, reference & mask) {
            pw::record_cause(stamp_epoch, || if self.settling { Cause::HeldSettling } else { Cause::Unknown });
            self.last_wait_kind = b'I';
            if sw_clean {
                RC_X3[0].fetch_add(1, Ordering::Relaxed);
            }
            label_event(&self.name, b'I', a, v0, reference, at);
            if let Some(e) = self.exec.as_mut() {
                e.xq_label(a, wide, v0);
            }
            // (Saved-frame tool: the label was set when the queue got here: the CPU's writes up to now are what the queue sees.)
            if wait_nth == Some(0) {
                super::replay::wait_released(&self.name, at, 0, a, reference);
            }
            return Flow::Next;
        }
        if let Some((seq, by_cpu, epoch)) = promised(a, wide, func, mask, reference) {
            if let Some(e) = self.exec.as_mut() {
                e.depend_on(seq, by_cpu);
                PROMISED.fetch_add(1, Ordering::Relaxed);
                self.last_wait_kind = b'P';
                self.last_wait_epoch = epoch;
                label_event(&self.name, b'P', a, v0, reference, at);
                self.last_wait_gpu = true;
                pw::record_cause(stamp_epoch, || Cause::Promise);
                return Flow::Next;
            }
        }
        // A matching write made after this command buffer was submitted:
        // hardware queues reach their waits at once and would have seen it.
        // Ours fall behind at times (pipeline compilation) and then waited
        // for a value already gone, e.g. a frame counter compared for
        // equality (run 20261011-062446: acb0x48 waited for 0x7d8 at 0x7dc,
        // and every queue stopped).
        if self.submitted_at.is_some_and(|since| missed_write(a, wide, func, mask, reference, since)) {
            pw::record_cause(stamp_epoch, || Cause::MissedCounter);
            MISSED.fetch_add(1, Ordering::Relaxed);
            self.last_wait_kind = b'M';
            self.core2_slow[1] += 1;
            label_event(&self.name, b'M', a, v0, reference, at);
            if let Some(e) = self.exec.as_mut() {
                e.xq_label(a, wide, v0);
            }
            return Flow::Next;
        }
        // A value this queue's recording batch writes on the GPU: its later
        // work follows that write in the batch (`tune gpu_cp_writes`).
        if let Some((v, bytes)) = self.exec.as_ref().and_then(|e| e.open_promise(a)) {
            let v = if wide { v } else { v & 0xFFFF_FFFF };
            if !(wide && bytes < 8) && compare(func, v & mask, reference & mask) {
                OPEN_PROMISED.fetch_add(1, Ordering::Relaxed);
                if sw_clean {
                    RC_X3[0].fetch_add(1, Ordering::Relaxed);
                }
                // Later work follows that write (end-of-pipe writes do not
                // order it by themselves: light end-of-pipe writes, `Exec::gpu_cp_write`).
                if let Some(e) = self.exec.as_mut() {
                    e.order_after_open_writes();
                }
                self.last_wait_kind = b'P';
                self.last_wait_epoch = 0;
                label_event(&self.name, b'P', a, v0, reference, at);
                self.last_wait_gpu = true;
                pw::record_cause(stamp_epoch, || Cause::Promise);
                return Flow::Next;
            }
        }
        // An equality wait on a counter that has moved past the value (its
        // command buffer came after the write: run 20261011-082829, acb0x48
        // waited for 0x706 at 0x70a while pipelines compiled).
        if counter_passed(a, wide, func, mask, reference, false) {
            pw::record_cause(stamp_epoch, || Cause::MissedCounter);
            if COUNTER_PASSED.fetch_add(1, Ordering::Relaxed) < 20 {
                crate::info!("gpu[{}]: WAIT_REG_MEM at {at:#x} for [{a:#x}] == {reference:#x} passed: the counter is at {v0:#x}", self.name);
            }
            // (b'K': passed because its counter moved on; treated as b'M' and b'E' are, named
            // apart in the wait reports since 2026-11-24.)
            self.last_wait_kind = b'K';
            self.core2_slow[2] += 1;
            label_event(&self.name, b'K', a, v0, reference, at);
            if let Some(e) = self.exec.as_mut() {
                e.xq_label(a, wide, v0);
            }
            return Flow::Next;
        }
        // In a replayed frame, a wait the title's CPU released when the frame
        // ran passes (`gpu::replay`).
        if super::replay::pass_wait(at, a) {
            pw::record_cause(stamp_epoch, || Cause::SkipReplay);
            self.last_wait_kind = b'M';
            label_event(&self.name, b'M', a, v0, reference, at);
            return Flow::Next;
        }
        // Measurement only (`tune xwait_skip`, unsafe): the graphics CP does
        // not wait for labels compute queue 0x50 wrote last (an upper bound
        // for recording past them; what follows may read stale data). Before
        // the wait is registered (`ACTIVE_WAITS`): until 2026-10-24 it
        // returned after that, and the never-removed entries made every
        // later lookup slower, so its measurements understated the bound.
        if super::tune::xwait_skip() && self.name == "gpu-gfx" && last_write(a).is_some_and(|(q, _, _)| q == "gpu-acb0x50") {
            pw::record_cause(stamp_epoch, || Cause::SkipReplay);
            self.note("`tune xwait_skip`: label waits for gpu-acb0x50 skipped (measurement; pictures may be wrong)");
            return Flow::Next;
        }
        // Measurement only (`tune xwait_skip 2`, unsafe): queue 0x50 does not
        // wait for labels other queues' GPU work wrote last (an upper bound
        // for its recording past them).
        if super::tune::xwait_skip_acb() && self.name == "gpu-acb0x50" && last_write(a).is_some_and(|(q, _, _)| q.starts_with("gpu-") && q != self.name) {
            pw::record_cause(stamp_epoch, || Cause::SkipReplay);
            self.note("`tune xwait_skip 2`: gpu-acb0x50's waits for other queues' labels skipped (measurement; pictures may be wrong)");
            return Flow::Next;
        }
        // Recording goes on past it, held (`Cp::past_wait_ok`).
        if self.past_wait_ok(a) {
            pw::record_cause(stamp_epoch, || Cause::HeldSettling);
            self.last_wait_kind = b'G';
            self.rel_nth = wait_nth.map(|n| (at, n));
            // (`tune gate_inst` bit 1: a wait on the gate word passed by recording on past it.)
            if crate::ginst::on1() && a & !7 == crate::ginst::gate_addr() {
                let t = crate::ginst::now_us();
                crate::ginst::wait_rec(3, t, t, self.sub_index, crate::jobidle::lbl_seq(a));
            }
            return self.past_wait_start(control, a, wide, reference, mask, at);
        }
        if let Some(why) = self.past_wait_not(a) {
            note_why(&PAST_WAIT_NOT, why);
        }
        label_event(&self.name, b'S', a, v0, reference, at);
        if sw.is_some() {
            RC_X3[3].fetch_add(1, Ordering::Relaxed);
        }
        // Let recorded work and deferred effects progress while polling; a
        // queue holding this label in an unsubmitted batch submits it.
        self.submit_gpu("wait");
        super::exec::request_label_submit(a);
        let what = format!("WAIT_REG_MEM at {at:#x}: [{a:#x}] & {mask:#x} func {func} ref {reference:#x}");
        self.waiting_on = a;
        // (A label our command processors poll is never held.)
        super::fe2::c4_cp_target(a, 8);
        // Submitters stop waiting for this queue only when the label is not
        // written by its own outstanding GPU work (it may come from them).
        let own = self.exec.as_mut().is_some_and(|e| e.will_write(a, if wide { 8 } else { 4 }));
        if let (Some(f), false) = (self.wait_flag, own) {
            f.store(true, Ordering::SeqCst);
        }
        let hit = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        ACTIVE_WAITS.lock().push(ActiveWait { addr: a, wide, func, mask, reference, hit: hit.clone(), since: Instant::now(), seen: AtomicU64::new(u64::MAX) });
        ensure_label_sampler();
        ACTIVE_COUNT.fetch_add(1, Ordering::AcqRel);
        let t0 = Instant::now();
        let tw = super::timeline::wait_start(super::flightrec::W_LABEL);
        let use_promise = self.exec.is_some();
        let promises_seen = std::cell::Cell::new(u64::MAX);
        let promises_moved = || {
            let g = PROMISE_GEN.load(Ordering::Acquire);
            promises_seen.replace(g) != g
        };
        // The stages of the commands after this wait are prepared meanwhile
        // (`tune wait_ahead`; checked when used as any made ahead), those
        // of an earlier wait's scan first.
        let mut pending: Vec<Arc<super::ahead::Slot>> = Vec::new();
        if let Some((f, from, end)) = self.wait_ctx.take() {
            if self.ahead.is_empty() {
                let cmds = self.scan_through(&f, from, end);
                self.ahead.extend(cmds);
            }
            pending = self.ahead.iter().flat_map(|c| c.stages.iter().flatten().cloned()).collect();
        }
        let mut next_slot = 0usize;
        let compile_ahead = super::compile::at_waits();
        let mut work = || {
            while next_slot < pending.len() {
                next_slot += 1;
                let slot = &pending[next_slot - 1];
                if super::ahead::prepare_here(slot) {
                    // A compute stage whose pipeline is missing: its compile
                    // starts now, on a compile worker (`tune compile_ahead`).
                    if compile_ahead {
                        if let Some(p) = super::ahead::prepared_compute(slot) {
                            if !super::exec::compute_pipe_known(&p) {
                                super::compile::submit_prepared(p);
                            }
                        }
                    }
                    return true;
                }
            }
            false
        };
        // A label a GPU queue wrote last: its next value comes with a
        // promise, a latched CP write or a GPU-performed write seen
        // (`wake_label`).
        let gpu_label = last_write(a).is_some_and(|(q, _, _)| q.starts_with("gpu-"));
        let probe = super::xwait::on() && self.name == "gpu-gfx";
        if probe {
            if let Some((q, _, _)) = last_write(a) {
                super::xwait::wait_start(&q);
            }
        }
        // An equality wait whose counter moves past its value while this queue waits passes too
        // (`counter_passed`, checked again whenever the label write history gains a value,
        // `LABEL_WRITES_GEN`; the first poll checks once, for history added since the check
        // above): checked only where the wait began until 2026-11-24, a queue that reached it one
        // step late, or whose preparing ahead here (`work`) kept it from polling while the counter
        // went by, waited forever, and every queue with it (the shader-prep branch's cold new
        // game, 2026-11-23: compute queue 0x48 waited for 0xa20 with the counter at 0xa84).
        let counter_gen = std::cell::Cell::new(u64::MAX);
        let counter_moved = std::cell::Cell::new(false);
        // (Checked again once the wait has stalled, when one step on may pass too.)
        let waited_from = Instant::now();
        let counter_stalled = std::cell::Cell::new(false);
        let observed = obs::sync::WaitClock::start();
        let r = self.poll_until_wake(
            at,
            &what,
            || {
                hit.load(Ordering::SeqCst)
                    || compare(func, read() & mask, reference & mask)
                    || (use_promise && promises_moved() && promised(a, wide, func, mask, reference).is_some())
                    || (func & 7 == 3 && {
                        let g = LABEL_WRITES_GEN.load(Ordering::Acquire);
                        let stalled = waited_from.elapsed() >= STALL_ONE_STEP;
                        let new_writes = counter_gen.replace(g) != g;
                        let newly_stalled = counter_stalled.replace(stalled) != stalled;
                        (new_writes || newly_stalled) && counter_passed(a, wide, func, mask, reference, stalled) && {
                            counter_moved.set(true);
                            true
                        }
                    })
            },
            &mut work,
            (gpu_label && a % if wide { 8 } else { 4 } == 0).then_some((a, wide)),
        );
        if let Some(wait) = observed {
            wait.finish(&[(a, if wide { 8 } else { 4 })], obs::U, obs::code::sync::LABEL, func.into(), u64::from(matches!(r, Flow::Next)));
        }
        if probe {
            super::xwait::wait_end();
        }
        // (`tune gate_inst` bit 1: a wait on the gate word: 1 yields and short sleeps, 2 the sleep on the
        // word's address.)
        if crate::ginst::on1() && a & !7 == crate::ginst::gate_addr() {
            let end = crate::ginst::now_us();
            let aligned = a % (if wide { 8 } else { 4 }) == 0;
            crate::ginst::wait_rec(if gpu_label && aligned { 2 } else { 1 }, end.saturating_sub(t0.elapsed().as_micros() as u64), end, self.sub_index, crate::jobidle::lbl_seq(a));
        }
        {
            let by = last_write(a).map(|w| w.0).unwrap_or_else(|| "cpu".into());
            tw.end(&self.name, || format!("wait: label {a:#x} (written by {by})"));
            let mut g = WAIT_STATS.lock();
            let e = g.get_or_insert_with(HashMap::new).entry((self.name.clone(), by)).or_default();
            e.0 += 1;
            e.1 += t0.elapsed().as_nanos() as u64;
        }
        ACTIVE_WAITS.lock().retain(|w| !std::sync::Arc::ptr_eq(&w.hit, &hit));
        ACTIVE_COUNT.fetch_sub(1, Ordering::AcqRel);
        if self.main_gfx && super::tune::ingest_scout() != 0 {
            // (`tune ingest_scout`: the lead of the runs planned after this wait.)
            self.last_label_end = Some(Instant::now());
            super::scout::kick_label();
        }
        if let Some(f) = self.wait_flag {
            f.store(false, Ordering::SeqCst);
        }
        let in_memory = compare(func, read() & mask, reference & mask);
        let latched = hit.load(Ordering::SeqCst) && !in_memory;
        if latched {
            LATCHED.fetch_add(1, Ordering::Relaxed);
        }
        // Passed on a promise (its batch may have completed meanwhile).
        let mut kind = if latched { b'L' } else { b'E' };
        if !in_memory && !latched {
            // (A promise first, as the poll checks them: its dependency orders this queue after
            // the write; then the counter.)
            if let (Some((seq, by_cpu, epoch)), Some(e)) = (promised(a, wide, func, mask, reference), self.exec.as_mut()) {
                e.depend_on(seq, by_cpu);
                PROMISED.fetch_add(1, Ordering::Relaxed);
                kind = b'P';
                self.last_wait_epoch = epoch;
            } else if counter_moved.get() {
                if COUNTER_PASSED.fetch_add(1, Ordering::Relaxed) < 20 {
                    crate::info!("gpu[{}]: WAIT_REG_MEM at {at:#x} for [{a:#x}] == {reference:#x} passed while waiting: the counter is at {:#x}", self.name, read());
                }
                kind = b'K';
            }
        }
        pw::record_cause(stamp_epoch, || match kind {
            b'P' => Cause::Promise,
            b'K' => Cause::MissedCounter,
            b'L' => Cause::HeldSettling,
            _ if self.settling => Cause::HeldSettling,
            _ => Cause::Unknown,
        });
        self.last_wait_kind = kind;
        self.core2_slow[if kind == b'K' { 2 } else { 0 }] += 1;
        label_event(&self.name, kind, a, read(), reference, at);
        // (Saved-frame tool: the label was released while the queue waited: the CPU's writes up to now.)
        if kind == b'E' && wait_nth == Some(0) {
            super::replay::wait_released(&self.name, at, 0, a, reference);
        }
        if kind != b'P' {
            if let Some(e) = self.exec.as_mut() {
                e.xq_label(a, wide, read());
            }
        }
        self.last_wait_gpu = kind == b'P' || kind == b'L';
        long_wait(&self.name, a, wide, func, mask, reference, at, t0, kind);
        match r {
            Flow::Stop => Flow::Stop,
            _ => Flow::Next,
        }
    }

    /// Spins (then sleeps) until `cond`; reports long waits once.
    fn poll_until(&mut self, at: u64, what: &str, cond: impl Fn() -> bool) -> Flow {
        self.poll_until_wake(at, what, cond, &mut || false, None)
    }

    /// `poll_until`, calling `work` between the checks while it finds
    /// something to do (it returns whether it did).
    /// `wake` (a label's address and width): after its spins the wait sleeps
    /// on the label's address (`wake_label`; at most 1 ms at a time) instead
    /// of yielding and sleeping 100 us between checks.
    fn poll_until_wake(&mut self, at: u64, what: &str, cond: impl Fn() -> bool, work: &mut dyn FnMut() -> bool, wake: Option<(u64, bool)>) -> Flow {
        let start = Instant::now();
        let mut reported = false;
        set_state(&self.name, what.to_string());
        let mut spins = 0u32;
        let yields = 200 + super::tune::wait_yields().min(100_000) as u32;
        while !cond() {
            if crate::gpu::shutting_down() {
                return Flow::Stop;
            }
            if super::replay::force_wait(at, start, what) {
                break;
            }
            if work() {
                continue;
            }
            spins += 1;
            if spins < 200 {
                std::hint::spin_loop();
            } else if let Some((a, wide)) = wake {
                // The value now: a write after this wakes the sleep too.
                let seen: u64 = unsafe { if wide { rd64(a) } else { rd32(a) as u64 } };
                if cond() {
                    break;
                }
                WAKE_SLEEPS.fetch_add(1, Ordering::Relaxed);
                crate::thread::wait_on_address(a as *const core::ffi::c_void, &seen as *const u64 as *const core::ffi::c_void, if wide { 8 } else { 4 }, 1);
            } else if spins < yields {
                std::thread::yield_now();
            } else {
                crate::thread::short_sleep(Duration::from_micros(100));
            }
            if !reported && start.elapsed() > Duration::from_secs(3) {
                reported = true;
                let marker = self.markers.last().cloned().unwrap_or_default();
                let a = self.waiting_on;
                let detail = if a != 0 {
                    let cur = unsafe { rd64(a) };
                    match last_write(a) {
                        Some((q, v, pk)) => format!("; value now {cur:#x}, last GPU write {v:#x} by {q} (packet {pk:#x})"),
                        None => format!("; value now {cur:#x}, never written by the GPU"),
                    }
                } else {
                    String::new()
                };
                let mut history = if a != 0 { format!("; recorded writes {}; label history:{}", label_writes(a), label_history(a, 16)) } else { String::new() };
                // (Every queue's state, and this queue's batch: cycles of
                // label waits, FINDINGS.md 2026-10-30 morning and
                // 2026-11-01.)
                let states: Vec<String> = STATE.lock().iter().map(|(n, s)| format!("{n}: {s}")).collect();
                let own = self.exec.as_ref().map(|e| e.wait_report()).unwrap_or_default();
                history.push_str(&format!("; completed through {}; this queue: {own}; queues: {}", super::exec::completed_seq(), states.join(" | ")));
                crate::warn!("gpu[{}]: waiting > 3 s: {what}{}{detail}{history}", self.name, if marker.is_empty() { String::new() } else { format!(" (marker '{marker}')") });
            }
        }
        set_state(&self.name, "running".into());
        self.waiting_on = 0;
        let _ = at;
        Flow::Next
    }

    fn observe_flip_failure(frame: u64, error: i32) {
        let parent = obs::current();
        if parent != 0 {
            obs::lower::packet_disposition(parent, obs::code::kind::SIDE_EFFECT, obs::code::disposition::FAILED);
            obs::words(parent, obs::code::words::FLIP_FAILURE, &[frame, u64::from(error as u32)]);
        }
    }

    fn record_flip_acceptance(&self, receipt: crate::hle::libs::videoout::FlipReceipt) -> Option<super::flightrec::AcceptedFlip> {
        if self.compute {
            return None;
        }
        if super::flightrec::measurement_on() {
            return (self.main_gfx && !self.scout).then(|| super::flightrec::cp_accepted(self.sub_index, receipt));
        }
        if super::flightrec::on() {
            super::flightrec::cp_flip(crate::hle::libs::videoout::QUEUED_FLIP.load(Ordering::Relaxed), self.sub_index);
        }
        None
    }

    fn private(&mut self, operation: u32, at: u64, n: u64, a: &dyn Fn(u64) -> u32) -> Flow {
        if operation == pop::FLIP && self.main_gfx && !self.compute && DUMP_STATE.load(Ordering::Relaxed) != 0 {
            dump_at_flip(self.sub_index);
        }
        match operation {
            // A replayed frame (`gpu::replay`) is not presented (its work
            // completes here as for a flip).
            pop::FLIP if super::replay::replaying() => self.sync(),
            pop::FLIP if super::tune::flip_async() => {
                if super::itemcensus::on() && self.is_main_gfx() {
                    super::itemcensus::flip();
                }
                label_event(&self.name, b'F', 0, self.sub_index, 0, at);
                // Queued now, shown once this queue's GPU work before it
                // completed (as the hardware's CP queues it) instead of the
                // command processor waiting for that work here.
                let handle = a(0) as i32;
                let index = a(1) as i32;
                let arg = addr64(a(3), a(4)) as i64;
                let len = 4 * (n + 3);
                let mut r = crate::hle::libs::videoout::reserve_flip_receipt(handle, index, arg);
                if r == Err(crate::hle::libs::videoout::ERR_FLIP_QUEUE_FULL) {
                    // (The open batch submitted first: the flips filling the queue commit once
                    // the batches holding them complete, and one may be this one: see below.)
                    if let Some(e) = self.exec.as_mut() {
                        e.submit_for("flip slot wait");
                    }
                    set_state(&self.name, format!("flip of buffer {index}: waiting for a free flip slot"));
                    let fr = super::flightrec::begin();
                    while r == Err(crate::hle::libs::videoout::ERR_FLIP_QUEUE_FULL) && !crate::gpu::shutting_down() {
                        crate::thread::std_sleep(Duration::from_micros(500));
                        r = crate::hle::libs::videoout::reserve_flip_receipt(handle, index, arg);
                    }
                    super::flightrec::end(fr, super::flightrec::W_FLIPQ);
                    set_state(&self.name, "running".into());
                }
                let accepted = match r {
                    Ok(receipt) => {
                        self.cen_ser_flush();
                        let accepted = self.record_flip_acceptance(receipt);
                        let ticket = receipt.ticket.unwrap();
                        self.effect(true, None, Box::new(move || crate::hle::libs::videoout::commit_flip(ticket)));
                        accepted
                    }
                    Err(e) => {
                        crate::warn!("gpu[{}]: flip of buffer {index} (handle {handle:#x}) failed ({e:#x})", self.name);
                        None
                    }
                };
                let n = crate::gpu::FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
                if obs::capture(obs::group::PRODUCERS) && self.name == "gpu-gfx" && !self.compute {
                    match (accepted, r) {
                        (Some(boundary), _) => obs::accepted_flip(boundary),
                        (None, Ok(receipt)) => obs::flip_with_ticket(n, self.sub_index, receipt.ticket.unwrap()),
                        (None, Err(error)) => Self::observe_flip_failure(n, error),
                    }
                }
                super::capture::on_flip(n);
                if !self.compute {
                    super::note_run_ahead();
                    if self.main_gfx && self.depth == 1 && super::tune::ingest_scout() != 0 {
                        let t = Instant::now();
                        super::scout::at_flip(self.walk_start(), self.par_skip, self.sub_index, self.cur_buf, at + len);
                        super::scout::cp_ns(super::scout::NS_PUBLISH, t.elapsed());
                    }
                    if super::frameprobe::on() && self.name == "gpu-gfx" {
                        super::frameprobe::flip([&self.regs.ctx, &self.regs.sh, &self.regs.uc]);
                        super::frameprobe::flip_walk(self.walk_start(), at, len);
                    }
                    if self.name == "gpu-gfx" && super::runprobe::on() {
                        super::runprobe::flip();
                    }
                    if self.name == "gpu-gfx" && super::flipw::on() {
                        super::flipw::flip();
                    }
                }
            }
            pop::FLIP => {
                self.sync();
                label_event(&self.name, b'F', 0, self.sub_index, 0, at);
                let flip_len = 4 * (n + 3);
                let handle = a(0) as i32;
                let index = a(1) as i32;
                let arg = addr64(a(3), a(4)) as i64;
                // A full flip queue stalls the queue (as on hardware), which
                // paces the title through its label waits.
                let mut r = crate::hle::libs::videoout::submit_flip_receipt(handle, index, arg);
                if r == Err(crate::hle::libs::videoout::ERR_FLIP_QUEUE_FULL) {
                    set_state(&self.name, format!("flip of buffer {index}: waiting for a free flip slot"));
                    let fr = super::flightrec::begin();
                    while r == Err(crate::hle::libs::videoout::ERR_FLIP_QUEUE_FULL) && !crate::gpu::shutting_down() {
                        crate::thread::std_sleep(Duration::from_micros(500));
                        r = crate::hle::libs::videoout::submit_flip_receipt(handle, index, arg);
                    }
                    super::flightrec::end(fr, super::flightrec::W_FLIPQ);
                    set_state(&self.name, "running".into());
                }
                self.cen_ser_flush();
                let accepted = r.ok().and_then(|receipt| self.record_flip_acceptance(receipt));
                if let Err(error) = r {
                    // The packet as executed and as it is in memory now (a
                    // command buffer reused before execution shows here).
                    let words: Vec<String> = (0..n.min(9)).map(|k| format!("{:08x}", a(k))).collect();
                    let now: Vec<String> = (0..n.min(9) + 3).map(|k| at + 4 * k).filter(|&w| guest_readable(w, 4)).map(|w| format!("{:08x}", unsafe { rd32(w) })).collect();
                    crate::warn!("gpu[{}]: flip of buffer {index} (handle {handle:#x}) failed ({error:#x}); packet at {at:#x}: args {} (memory now: {}), submitted {} ms ago", self.name, words.join(" "), now.join(" "), self.submitted_at.map_or(0, |t| t.elapsed().as_millis()));
                }
                let n = crate::gpu::FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
                if obs::capture(obs::group::PRODUCERS) && self.name == "gpu-gfx" && !self.compute {
                    match (accepted, r) {
                        (Some(boundary), _) => obs::accepted_flip(boundary),
                        (None, Ok(_)) => obs::flip(n, self.sub_index),
                        (None, Err(error)) => Self::observe_flip_failure(n, error),
                    }
                }
                super::capture::on_flip(n);
                if self.main_gfx && self.depth == 1 && super::tune::ingest_scout() != 0 {
                    let t = Instant::now();
                    super::scout::at_flip(self.walk_start(), self.par_skip, self.sub_index, self.cur_buf, at + flip_len);
                    super::scout::cp_ns(super::scout::NS_PUBLISH, t.elapsed());
                }
            }
            pop::WAIT_SAFE_FOR_RENDERING => {
                let (handle, index) = (a(0) as i32, a(1) as i32);
                if crate::hle::libs::videoout::buffer_busy(handle, index) && !super::replay::replaying() {
                    // (The open batch submitted first. An asynchronous flip commits once the batch
                    // holding it completes (`effect`), and that batch can be this queue's own, still
                    // being recorded: the wait then waited for itself. A self-play part was found
                    // hung so on 2026-11-22 small hours: the GPU done through the last submission,
                    // this queue recording with the flip that queued the buffer in its batch.)
                    if let Some(e) = self.exec.as_mut() {
                        e.submit_for("display buffer wait");
                    }
                    let what = format!("WaitUntilSafeForRendering: display buffer {index} is displayed or queued");
                    let fr = super::flightrec::begin();
                    let flow = self.poll_until(at, &what, || !crate::hle::libs::videoout::buffer_busy(handle, index));
                    super::flightrec::end(fr, super::flightrec::W_DISPLAY);
                    return flow;
                }
            }
            pop::LOD_STATS => {
                // Hardware LOD statistics (texture streaming feedback): the
                // title reads, per counter bank (T# word 6), the 8-byte entry
                // at 0x40 + 8 * bank: bits 56..59 the finest mip sampled (15:
                // none), bits 32..55 a count (eboot+0xac90b0).
                let (buf, size, flags) = (addr64(a(0), a(1)), a(2) as u64, a(3));
                if obs::history(obs::group::LOWER) {
                    obs::execution::side_effect(u64::from(pop::LOD_STATS), &[buf, size, flags.into()]);
                }
                let mode = super::tune::lod_stats();
                if buf != 0 {
                    static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    let n = SEEN.fetch_add(1, Ordering::Relaxed);
                    let writable = size >= super::lodstats::BUFFER_BYTES && guest_readable(buf, super::lodstats::BUFFER_BYTES);
                    if matches!(mode, 3 | 4) && writable && self.exec.is_some() {
                        // Copied after the work recorded so far, written to the
                        // title's buffer once that completed (before the label
                        // writes behind it).
                        let e = self.exec.as_mut().unwrap();
                        let slot = super::lodstats::take_slot();
                        let reset = (flags >> 19) & 1 != 0;
                        e.lod_stats_copy(slot, reset);
                        // (The rotated draws' banks so far: `tune lod_late`.)
                        let carry = if self.name == "gpu-gfx" { super::lodstats::end_report(reset) } else { None };
                        let name = self.name.clone();
                        let log = n < 2 || n.is_power_of_two() || n % 1000 == 0;
                        let f: Box<dyn FnOnce() + Send> = Box::new(move || {
                            let words = super::exec::lod_stats_words(slot);
                            let (sampled, by_mip) = unsafe { super::lodstats::write_measured(buf, &words, slot, carry.as_ref()) };
                            if log {
                                let mips: Vec<String> = by_mip.iter().enumerate().filter(|&(_, &c)| c > 0).map(|(m, c)| format!("{m}:{c}")).collect();
                                crate::info!("gpu[{name}]: GetLodStats #{n} (buffer {buf:#x}, flags {flags:#x}): {sampled} of 256 counter banks sampled (finest mip:banks {}; measured on the GPU)", mips.join(" "));
                            }
                        });
                        e.after_gpu(f, Some((buf, super::lodstats::BUFFER_BYTES)), false);
                    } else if mode != 0 && writable {
                        // Before the label write behind it (a deferred effect).
                        let sampled = unsafe { super::lodstats::report(buf, mode, (flags >> 19) & 1 != 0) };
                        if n < 2 || n.is_power_of_two() {
                            crate::info!("gpu[{}]: GetLodStats #{n} (buffer {buf:#x}, flags {flags:#x}): {sampled} of 256 counter banks reported as sampled at mip 0 (mode {mode}; stand-in for the hardware counters)", self.name);
                        }
                    } else if n < 2 || n.is_power_of_two() {
                        crate::warn!("gpu[{}]: GetLodStats #{n} (buffer {buf:#x} size {size:#x}, flags {flags:#x}) not written (mode {mode}): the title streams no high mips", self.name);
                    }
                }
            }
            pop::WORKLOADS_ACTIVE | pop::WORKLOAD_COMPLETE => {}
            pop::CONTEXT_STATE => match a(0) {
                0 => self.clear_context(),
                1 => self.ctx_stack.push(self.regs.save_context()),
                2 => match self.ctx_stack.pop() {
                    Some(c) => {
                        self.regs.restore_context(c);
                        self.ctx_dirty = true;
                    }
                    None => crate::warn!("gpu[{}]: context state pop without push at {at:#x}", self.name),
                },
                3 => {
                    self.ctx_stack.push(self.regs.save_context());
                    self.clear_context();
                }
                other => crate::warn!("gpu[{}]: unknown context state operation {other}", self.name),
            },
            pop::ACB_RESET => {
                self.regs.sh.fill(0);
                if self.regs.track_validity {
                    self.regs.mark_written(Space::Sh, 0, SH_DWORDS);
                }
            }
            pop::PUSH_MARKER | pop::SET_MARKER => {
                let mut bytes = Vec::new();
                for i in 1..n {
                    bytes.extend_from_slice(&a(i).to_le_bytes());
                }
                let s = String::from_utf8_lossy(&bytes[..bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len())]).into_owned();
                if operation == pop::SET_MARKER {
                    self.markers.pop();
                }
                self.markers.push(s);
                if self.markers.len() > 64 {
                    self.markers.remove(0);
                }
            }
            pop::POP_MARKER => {
                self.markers.pop();
            }
            pop::BRANCH => {
                self.sync();
                let ctl = a(0);
                let cmp = addr64(a(1), a(2));
                self.sync_reads(&[(cmp, 8)]);
                let mask = addr64(a(3), a(4));
                let reference = addr64(a(5), a(6));
                let pass = valid(cmp, 8) && compare((ctl >> 8) & 7, unsafe { rd64(cmp) } & mask, reference & mask);
                let (lo, hi, s) = if pass { (a(7), a(8), a(9)) } else { (a(10), a(11), a(12)) };
                let target = addr64(lo, hi);
                let size = s & 0xF_FFFF;
                if obs::history(obs::group::LOWER) {
                    let parent = obs::current();
                    if parent != 0 {
                        obs::words(parent, obs::code::words::BRANCH, &[u64::from(pass), target, size.into()]);
                    }
                }
                if target != 0 && size != 0 {
                    self.run_indirect(target, size);
                }
            }
            pop::DRAW_INDEX_MULTI_INSTANCED => {
                DRAWS.fetch_add(1, Ordering::Relaxed);
                super::native_pass::span::count_decoded(at, n + 1, true);
                obs::execution::note_disposition(obs::code::kind::DRAW, obs::code::disposition::UNSUPPORTED);
                self.note("multi-instanced draws are not rendered yet");
            }
            _ => {
                crate::warn!("gpu[{}]: unknown private packet op {operation} at {at:#x}", self.name);
            }
        }
        Flow::Next
    }
}

/// Two walked states are the same: registers (SH registers an indirect draw set included), the
/// command processor's own fields and the context stack's depth.
pub(super) fn walk_same(a: &WalkState, b: &WalkState) -> bool {
    chunk_states_equal(&a.st, &b.st, &[]) && a.stack.len() == b.stack.len()
}

/// The first field of two scans of the same run that differs (`tune ingest_scout` 3).
fn scan_diff(a: &PlanScan, b: &PlanScan) -> Option<&'static str> {
    if a.ends != b.ends {
        Some("ends")
    } else if a.args != b.args {
        Some("args")
    } else if a.passed != b.passed {
        Some("passed")
    } else if a.own_waits != b.own_waits {
        Some("own_waits")
    } else if a.cp_writes != b.cp_writes {
        Some("cp_writes")
    } else if a.sync != b.sync {
        Some("sync")
    } else if a.sig != b.sig {
        Some("sig")
    } else if a.why != b.why {
        Some("why")
    } else if a.run_end != b.run_end {
        Some("run_end")
    } else if a.ev != b.ev {
        Some("ev")
    } else if a.serial != b.serial {
        Some("serial")
    } else if a.first_ev != b.first_ev {
        Some("first_ev")
    } else {
        None
    }
}

/// The registers (and fields) where two states differ, up to six: space:index scout -> command
/// processor.
fn state_diff_str(a: &ChunkState, b: &ChunkState) -> String {
    let mut out = Vec::new();
    for (name, x, y) in [("ctx", &a.regs.ctx, &b.regs.ctx), ("sh", &a.regs.sh, &b.regs.sh), ("uc", &a.regs.uc, &b.regs.uc)] {
        for i in 0..x.len().max(y.len()) {
            let (u, v) = (x.get(i).copied().unwrap_or(0), y.get(i).copied().unwrap_or(0));
            if u != v && out.len() < 6 {
                out.push(format!("{name}:{i:#x} {u:#x} -> {v:#x}"));
            }
        }
    }
    if (a.index_base, a.index_count, a.num_instances, a.draw_indirect_base, a.dispatch_indirect_base) != (b.index_base, b.index_count, b.num_instances, b.draw_indirect_base, b.dispatch_indirect_base) {
        out.push("fields".to_string());
    }
    out.join(", ")
}

/// A state's size in memory, about.
fn state_bytes(s: &ChunkState) -> usize {
    4 * (s.regs.ctx.len() + s.regs.sh.len() + s.regs.uc.len()) + 64
}

/// The scout decoder (`gpu::scout`, `tune ingest_scout`): the scout's walk and plans, and the
/// graphics command processor's lookups and checks.
impl Cp {
    pub(super) fn scout_skip(&self) -> (u64, u64) {
        self.par_skip
    }

    pub(super) fn scout_set_skip(&mut self, s: (u64, u64)) {
        self.par_skip = s;
    }

    /// The planner's switches and counts a plan depends on besides the stream and the state: the
    /// scan's `gpu_dispatch_args` (`plan_scan`), the run events level, the split's counts, the
    /// shader objects created (instance-offset slots).
    fn scout_cfg(&self) -> u64 {
        let gpu_dispatch_args = super::tune::gpu_indirect() && !super::capture::capturing() && !super::verify::enabled() && !(super::exec::enabled() && super::emucheck::wanted(self));
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for v in [
            super::tune::run_events(),
            gpu_dispatch_args as u64,
            super::tune::past_runs() as u64,
            super::tune::plan_fast() as u64,
            super::par::workers() as u64,
            super::par::split() as u64,
            super::par::graphics_min() as u64,
            super::tune::main_share(),
            super::par::main_weight().to_bits(),
            super::fe2::on() as u64,
            crate::hle::libs::agc::shader_registrations(),
        ] {
            h = (h ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23);
        }
        h
    }

    /// Whether the label wait holds in memory now.
    fn scout_wait_holds(a: u64, wide: bool, func: u32, mask: u64, reference: u64) -> bool {
        if !guest_readable(a, 8) {
            return false;
        }
        let v = if wide { unsafe { rd64(a) } } else { (unsafe { rd32(a) }) as u64 };
        compare(func, v & mask, reference & mask)
    }

    /// The scout walks the command buffer `buf` of submission `sub` (at `addr`, `size` dwords)
    /// from `from`, following the state in `w`, until it plans a run (the rule of `Cp::run`: at a
    /// command packet, in a buffer over `FETCH_DWORDS`, not before the end of the last scan),
    /// reaches a flip or the buffer's end, or cannot know a packet's effect. `waits`: label waits
    /// the walk passed that were not released.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn scout_buffer(&mut self, w: &mut WalkState, sub: u64, buf: usize, addr: u64, size: u32, from: u64, fence: Option<u64>, waits: &mut Vec<(u64, bool, u32, u64, u64)>) -> ScoutStop {
        if fence.is_some() { self.scout_buffer_in::<true>(w, sub, buf, addr, size, from, fence, waits) }
        else { self.scout_buffer_in::<false>(w, sub, buf, addr, size, from, fence, waits) }
    }

    #[allow(clippy::too_many_arguments)]
    fn scout_buffer_in<const CHECKED: bool>(&mut self, w: &mut WalkState, sub: u64, buf: usize, addr: u64, size: u32, from: u64, fence: Option<u64>, waits: &mut Vec<(u64, bool, u32, u64, u64)>) -> ScoutStop {
        let real_end = addr + 4 * size as u64;
        let end = fence.unwrap_or(real_end);
        let handover_generation = fence.map(|_| super::scout::generation());
        if !guest_readable(addr, 4 * size as u64) {
            return ScoutStop::Break("command buffer not mapped");
        }
        // (A published position outside this buffer: big buffers are read live, unchecked.)
        if from < addr || from > end {
            return ScoutStop::Break("position outside its buffer");
        }
        let mut f = if CHECKED {
            // Copy at most the scout's prefix and retain the original
            // size threshold for live buffers.
            let words = if size <= FETCH_DWORDS { ((end - addr) / 4) as u32 } else { 0 };
            Fetched::new(addr, words)
        } else {
            Fetched::new(addr, size)
        };
        f.checked = CHECKED;
        let big = f.words.is_empty();
        let mut cur = from;
        while cur < end {
            let h = f.rd(cur);
            if CHECKED && !planner_packet_fits(cur, end, h) {
                return ScoutStop::Fence;
            }
            match h >> 30 {
                3 => {}
                2 => {
                    cur += 4;
                    continue;
                }
                0 => {
                    cur += 4 * (((h >> 16) & 0x3FFF) as u64 + 2);
                    continue;
                }
                _ => return ScoutStop::Break("bad packet header"),
            }
            let count = (h >> 16) & 0x3FFF;
            let opcode = (h >> 8) & 0xFF;
            if count == 0x3FFF {
                cur += 4;
                continue;
            }
            let n = count as u64 + 1;
            if cur + 4 * (n + 1) > end {
                return ScoutStop::Break("packet overruns its buffer");
            }
            let at = cur;
            let p = |i: u64| planner_word::<CHECKED>(&f, at, n, i);
            let skip = self.par_skip.0 == end && cur < self.par_skip.1;
            if !skip && big && is_command(opcode) && h & 1 == 0 && super::par::workers() > 0 && !super::capture::capturing() {
                if let Some(plan) = self.scout_plan(&f, w, sub, buf, cur, end, handover_generation, waits) {
                    return ScoutStop::Plan(plan, cur);
                }
            }
            if opcode == op::REWIND {
                // (The CPU streams the packets behind it: read live, not known ahead.)
                return ScoutStop::Break("REWIND");
            }
            if matches!(opcode, op::WAIT_REG_MEM | op::WAIT_REG_MEM64) && waits.len() < 16 {
                let (c0, a) = (p(0), addr64(p(1), p(2)));
                if (c0 >> 4) & 3 == 1 && valid(a, 8) {
                    let wide = opcode == op::WAIT_REG_MEM64;
                    let (reference, mask) = if wide { (addr64(p(3), p(4)), addr64(p(5), p(6))) } else { (p(3) as u64, p(4) as u64) };
                    if !Self::scout_wait_holds(a, wide, c0 & 7, mask, reference) {
                        waits.push((a, wide, c0 & 7, mask, reference));
                    }
                }
            }
            match Self::walk_packet::<true>(w, opcode, n, at, &p) {
                Ok(true) => return ScoutStop::Flip(at + 4 * (n + 1)),
                Ok(false) => {}
                Err(e) => return ScoutStop::Break(e),
            }
            cur = at + 4 * (n + 1);
        }
        if fence.is_some() { ScoutStop::Fence } else { ScoutStop::End }
    }

    /// The plan the command processor would make at `from` from state `w.st`: its scan, and for
    /// a split run its chunks (None: no command to plan).
    #[allow(clippy::too_many_arguments)]
    fn scout_plan(&mut self, f: &Fetched, w: &WalkState, sub: u64, buf: usize, from: u64, end: u64, handover_generation: Option<u64>, waits: &mut Vec<(u64, bool, u32, u64, u64)>) -> Option<Box<ScoutPlan>> {
        waits.retain(|&(a, wide, func, mask, reference)| !Self::scout_wait_holds(a, wide, func, mask, reference));
        let spec = !waits.is_empty();
        self.set_chunk_state(&w.st);
        self.scout_ts.clear();
        self.scout_trim.clear();
        self.scan_brk = from;
        let bases = (self.draw_indirect_base, self.dispatch_indirect_base);
        let cfg = self.scout_cfg();
        let scan = self.plan_scan(f, from, end);
        let n = scan.ends.len();
        // (As the command processor: not again before this run's end; at least this packet.)
        self.par_skip = (end, scan.run_end.max(from + 1));
        if n == 0 {
            return None;
        }
        let par_min = super::par::graphics_min();
        let chunk_min = (par_min / 3).clamp(16, PAR_CHUNK_MIN);
        let nchunks = ((super::par::workers() + 1) * super::par::split()).min(n / chunk_min);
        // The run's bytes: from its start to the end of the packet that ended the scan.
        let brk = self.scan_brk.clamp(from, end);
        let mut rend = brk;
        if brk + 4 <= end {
            let h = f.rd(brk);
            rend = if h >> 30 == 3 && (h >> 16) & 0x3FFF != 0x3FFF { brk + 4 * (((h >> 16) & 0x3FFF) as u64 + 2) } else { brk + 4 };
            rend = rend.min(end);
        }
        let hash = f.slice(from, ((rend - from) / 4) as usize).map(hash_dwords).unwrap_or(0);
        let end_wait = (brk < end && (scan.why == op::WAIT_REG_MEM as usize || scan.why == op::WAIT_REG_MEM64 as usize)).then_some((brk, scan.why == op::WAIT_REG_MEM64 as usize));
        // (A wait whose label a timestamp of this run writes: the command processor's own scan
        // writes the timestamp before it reads the label, the scout's and the take check do not,
        // so they can disagree on it. Not filed.)
        if !self.scout_ts.is_empty() {
            let end_label = end_wait.map(|(at, _)| addr64(f.rd(at + 8), f.rd(at + 12)));
            let near = |a: u64| self.scout_ts.iter().any(|&t| t < a + 8 && a < t + 8);
            if end_label.is_some_and(&near) || scan.passed.iter().chain(self.scout_trim.iter()).any(|w| near(w.1)) {
                super::scout::count(super::scout::C_TS_LABEL);
                return None;
            }
        }
        let (chunks, start, reads) = if n < par_min || nchunks < 2 {
            (None, None, Vec::new())
        } else {
            let start = self.chunk_state();
            // The costs the command processor measured for this run (its key as `plan_chunks`).
            let rsig = (scan.sig ^ n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            match super::scout::costs_get(rsig) {
                Some(c) if c.len() == n => {
                    self.run_costs.insert(rsig, RunCost { costs: c.to_vec(), seen: super::FRAMES.load(Ordering::Relaxed) });
                }
                _ => {
                    self.run_costs.remove(&rsig);
                }
            }
            WALK_READS.with(|r| *r.borrow_mut() = Some(Vec::new()));
            let pc = self.plan_chunks_at::<true>(f, from, &scan.ends, scan.run_end, n, nchunks, chunk_min, scan.sig, false, false, None, false);
            let reads = WALK_READS.with(|r| r.borrow_mut().take()).unwrap_or_default();
            (Some(pc?), Some(start), reads)
        };
        let mut bytes = 512 + scan.ends.capacity() * 8 + scan.args.len() * 16 + scan.passed.len() * 24 + scan.cp_writes.len() * 24 + reads.len() * 8 + self.scout_ts.len() * 8;
        if let (Some(pc), Some(st)) = (&chunks, &start) {
            bytes += state_bytes(st) + pc.states.iter().map(|s| state_bytes(s)).sum::<usize>() + pc.end_state.as_ref().map_or(0, state_bytes) + pc.starts.len() * 16;
        }
        let check = Box::new(ScoutCheck { cfg, range: (from, rend), hash, ts: std::mem::take(&mut self.scout_ts), end_wait, trim: std::mem::take(&mut self.scout_trim), reads, unknown: w.unknown.clone(), filed: Instant::now(), spec });
        Some(Box::new(ScoutPlan { key: (sub, buf, from), end, handover_generation, scan, chunks, start, bases, check, bytes }))
    }

    /// Whether the command processor's lead over the plan is 0.5 ms or more: since it could
    /// have planned this run (the later of the submission's queue time and its last label wait's
    /// end).
    fn scout_lead_ok(&self) -> bool {
        let since = match (self.submitted_at, self.last_label_end) {
            (Some(a), Some(b)) => a.max(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => return true,
        };
        since.elapsed() >= Duration::from_micros(500)
    }

    /// The run being planned is known to split or not: the lookup's result is counted.
    fn scout_look_done(&mut self, split: bool) {
        if let Some(l) = self.scout_look.take() {
            if split {
                super::scout::note_split_run(l.ready, l.lead_ok, l.margin_us);
            }
        }
    }

    /// The scout's plan of the run at `from` of this command buffer (one lookup per run), if it
    /// is filed and every check passes: the same `end`, planner settings, start state (when
    /// `check_state`: else `take_pre_plan` compares it), label waits it passed (still passing) and
    /// the one that ended it (still failing), and the run's bytes (a hash). Modes 2: also writes
    /// its timestamps and touches its run costs. Held runs are not eligible.
    fn scout_find(&mut self, f: &Fetched, from: u64, end: u64, check_state: bool, held_run: bool) -> Option<Box<ScoutPlan>> {
        let t = Instant::now();
        let r = self.scout_find_inner(f, from, end, check_state, held_run);
        super::scout::cp_ns(super::scout::NS_CHECK, t.elapsed());
        r
    }

    fn scout_find_inner(&mut self, f: &Fetched, from: u64, end: u64, check_state: bool, held_run: bool) -> Option<Box<ScoutPlan>> {
        use super::scout as sc;
        let mode = super::tune::ingest_scout();
        if mode == 3 {
            self.ts_log.clear();
        }
        self.scout_look = None;
        self.scout_end_seen = None;
        if !self.main_gfx || self.compute || self.scout {
            return None;
        }
        // (A held run splits by another rule and its scan reads `past_wait`.)
        if held_run || self.past_wait.is_some() {
            sc::count(sc::C_NOT_ELIG);
            return None;
        }
        let key = (self.sub_index, self.cur_buf, from);
        if self.scout_looked == key {
            return None;
        }
        self.scout_looked = key;
        sc::count(sc::C_LOOKUP);
        let lead_ok = self.scout_lead_ok();
        self.scout_look = Some(ScoutLook { ready: false, lead_ok, margin_us: 0 });
        let plan = match sc::take(key) {
            Ok(p) => p,
            Err(m) => {
                sc::note_miss(m);
                return None;
            }
        };
        let spec = plan.check.spec;
        if plan.end != end || f.checked && (
            plan.scan.run_end > end || plan.check.range.1 > end
                || plan.handover_generation.is_some_and(|generation| generation != super::scout::generation())
        ) {
            sc::note_rej(sc::R_END, spec);
            return None;
        }
        if self.scout_cfg() != plan.check.cfg {
            sc::note_rej(sc::R_CONFIG, spec);
            return None;
        }
        match &plan.start {
            Some(st) => {
                // (Modes 1 and 3 check it here also at `plan_ahead`: their plans reach no
                // `take_pre_plan`.)
                if check_state || mode != 2 {
                    let cur = self.chunk_state();
                    if !chunk_states_equal(st, &cur, &[]) {
                        sc::note_state_reject(spec, chunk_states_equal(st, &cur, &plan.check.unknown));
                        return None;
                    }
                }
            }
            None => {
                if (self.draw_indirect_base, self.dispatch_indirect_base) != plan.bases {
                    sc::note_state_reject(spec, false);
                    return None;
                }
            }
        }
        // The label waits its scan passed still pass, and the one that ended it still fails (a
        // longer run than the scout's otherwise): each prepared as the scan's own pass does.
        for &(at, a, wide) in plan.scan.passed.iter().chain(plan.check.trim.iter()) {
            if valid(a, 8) {
                self.before_fetch(a, 8);
            }
            let p = |i: u64| f.rd(at + 4 * (1 + i));
            if self.run_pass_here(if wide { op::WAIT_REG_MEM64 } else { op::WAIT_REG_MEM }, &p) != Some(RUN_PASS_WAIT) {
                sc::note_rej(sc::R_PASSED, spec);
                return None;
            }
        }
        // The run's bytes are as the scout read them (titles patch submitted buffers).
        let th = Instant::now();
        let (a0, a1) = plan.check.range;
        let same = a1 >= a0 && f.slice(a0, ((a1 - a0) / 4) as usize).map(hash_dwords) == Some(plan.check.hash);
        sc::cp_ns(sc::NS_HASH, th.elapsed());
        if !same {
            sc::note_rej(sc::R_BYTES, spec);
            return None;
        }
        // The end wait last: its label is the input most likely to change while the checks run
        // (the label is released around the take), so it is read as late as possible.
        if !self.scout_end_wait_fails(f, &plan.check) {
            sc::note_rej(sc::R_ENDWAIT, spec);
            return None;
        }
        let margin_us = Instant::now().saturating_duration_since(plan.check.filed).as_micros().min(u32::MAX as u128 - 2) as u32;
        if let Some(l) = self.scout_look.as_mut() {
            l.ready = true;
            l.margin_us = margin_us;
        }
        sc::count(sc::C_READY);
        if mode == 2 {
            // As its own scan would have: the timestamps written, the costs entry made.
            for &a in &plan.check.ts {
                cpu_timestamp(a);
            }
            if let Some(pc) = &plan.chunks {
                let (n, frame) = (plan.scan.ends.len(), super::FRAMES.load(Ordering::Relaxed));
                let rc = self.run_costs.entry(pc.sig).or_insert_with(|| RunCost { costs: vec![f32::NAN; n], seen: frame });
                rc.seen = frame;
            }
        }
        Some(plan)
    }

    /// Whether the label wait that ended the scout's plan still fails now (true when the plan
    /// ended otherwise), prepared as the scan's own pass prepares it. The value read is kept
    /// (`scout_end_seen`) for modes 1 and 3. Called at the take and again at the use of a plan
    /// kept for later (`take_pre_plan`, `scout_scan`): a label released in between ends the
    /// command processor's own scan later than the plan, so the plan is refused.
    fn scout_end_wait_fails(&mut self, f: &Fetched, chk: &ScoutCheck) -> bool {
        let Some((at, wide)) = chk.end_wait else { return true };
        if f.checked {
            if at.checked_add(4).is_none_or(|next| next > chk.range.1) { return false; }
            let header = f.rd(at);
            let expected = if wide { op::WAIT_REG_MEM64 } else { op::WAIT_REG_MEM };
            if header >> 30 != 3 || (header >> 8) & 0xff != expected
                || !planner_packet_fits(at, chk.range.1, header)
            {
                return false;
            }
        }
        let p = |i: u64| f.rd(at + 4 * (1 + i));
        let a = addr64(p(1), p(2));
        if valid(a, 8) {
            self.before_fetch(a, 8);
        }
        if self.run_pass_here(if wide { op::WAIT_REG_MEM64 } else { op::WAIT_REG_MEM }, &p).is_some() {
            return false;
        }
        self.scout_end_seen = valid(a, 8).then(|| (at, if wide { unsafe { rd64(a) } } else { (unsafe { rd32(a) }) as u64 }));
        true
    }

    /// The scan for `par_plan`'s plan-it-now arm with the scout switch on: mode 2 takes the
    /// scan-only plan `plan_ahead` took, or the scout's plan (its chunks too, when it split);
    /// else the command processor scans itself, and in modes 1 and 3 compares with the scout's
    /// plan (`cen`).
    fn scout_scan(&mut self, f: &Fetched, from: u64, end: u64, held_run: bool, cen: &mut Option<Box<ScoutPlan>>) -> (PlanScan, Option<PlanChunks>) {
        let mode = super::tune::ingest_scout();
        if mode == 2 {
            if let Some(k) = self.scout_keep.take() {
                // (Held runs are not eligible, as in `scout_find`.)
                if !held_run && self.past_wait.is_none() && k.from == from && k.end == end && k.buf == self.cur_buf && k.sub == self.sub_index {
                    // (Its end wait again, at its use: released since the take, the run is
                    // longer, so the command processor scans itself.)
                    if self.scout_end_wait_fails(f, &k.check) {
                        self.scout_cur = Some(k.check);
                        return (k.scan, None);
                    }
                    super::scout::note_rej(super::scout::R_ENDWAIT_USE, k.check.spec);
                    // (The same key was looked up at `plan_ahead`: no second lookup.)
                    return (self.plan_scan(f, from, end), None);
                }
            }
        }
        match self.scout_find(f, from, end, true, held_run) {
            Some(p) if mode == 2 => {
                let ScoutPlan { scan, chunks, check, .. } = *p;
                self.scout_cur = Some(check);
                super::scout::count(super::scout::C_USED);
                (scan, chunks)
            }
            found => {
                let t = Instant::now();
                let scan = self.plan_scan(f, from, end);
                let mut found = found;
                if let Some(p) = &found {
                    super::scout::cp_ns(super::scout::NS_REPLACEABLE, t.elapsed());
                    if self.scout_cmp_scan(p, &scan) {
                        found = None;
                    }
                }
                *cen = found;
                (scan, None)
            }
        }
    }

    /// What the scout's chunk walk read from memory is read again (after the arguments' sync):
    /// false when any word changed.
    fn scout_reads_hold(&self, chk: &ScoutCheck) -> bool {
        if chk.reads.is_empty() {
            return true;
        }
        let t = Instant::now();
        let ok = Self::walk_reads_first_differ(&chk.reads).is_none();
        super::scout::cp_ns(super::scout::NS_CHECK, t.elapsed());
        if !ok {
            super::scout::note_rej(super::scout::R_READS, chk.spec);
        }
        ok
    }

    /// Modes 1 and 3: the command processor's own scan against the scout's (mode 1: the run's
    /// end, command count, why and signature; mode 3: every field, and the timestamps written).
    /// Returns true when the plan is not compared: the label of the wait that ended it was
    /// released after the take check read it (the command processor's own scan, made after the
    /// check, passed that wait; the label's value now differs from the one the check read). Its
    /// chunks are then not compared either.
    fn scout_cmp_scan(&mut self, p: &ScoutPlan, scan: &PlanScan) -> bool {
        use super::scout as sc;
        // (The check read the label as failing; the own scan passed the same packet; the label
        // holds another value now. Nothing in the own scan before that wait writes the label:
        // the scout files no plan whose waits read a label a timestamp of its run writes.)
        if let (Some((at, wide)), Some((seen_at, seen))) = (p.check.end_wait, self.scout_end_seen) {
            if seen_at == at && scan.passed.iter().any(|w| w.0 == at) {
                let a = scan.passed.iter().find(|w| w.0 == at).map_or(0, |w| w.1);
                let now = if !valid(a, 8) {
                    seen
                } else if wide {
                    unsafe { rd64(a) }
                } else {
                    (unsafe { rd32(a) }) as u64
                };
                if now != seen {
                    sc::count(sc::C_LATE_REL);
                    if sc::late_log_ok() {
                        crate::info!("gpu: scout check: sub {} buf {} from {:#x}: the end wait at {:#x} was released after the take check (label {:#x}: {:#x} -> {:#x}), not compared", p.key.0, p.key.1, p.key.2, at, a, seen, now);
                    }
                    return true;
                }
            }
        }
        sc::count(sc::C_CMP_SCAN);
        if super::tune::ingest_scout() == 3 {
            let d = scan_diff(&p.scan, scan).or_else(|| (p.check.ts != self.ts_log).then_some("timestamps"));
            match d {
                None => sc::count(sc::C_EQ_SCAN),
                Some(field) => {
                    sc::count(sc::C_DIFF_SCAN);
                    if sc::log_ok() {
                        crate::warn!("gpu: scout check: sub {} buf {} from {:#x}: the scans differ in {field} (speculative {}, scout {} commands to {:#x} why {:#x} end wait {}, CP {} to {:#x} why {:#x}, CP passed {})", p.key.0, p.key.1, p.key.2, p.check.spec, p.scan.ends.len(), p.scan.run_end, p.scan.why, p.check.end_wait.map_or("none".to_string(), |w| format!("{:#x}", w.0)), scan.ends.len(), scan.run_end, scan.why, scan.passed.len());
                    }
                }
            }
        } else if scan.run_end == p.scan.run_end && scan.ends.len() == p.scan.ends.len() && scan.why == p.scan.why && scan.sig == p.scan.sig {
            sc::count(sc::C_EQ_SCAN);
        }
        false
    }

    /// Modes 1 and 3: the command processor's own chunks against the scout's (mode 1: the main
    /// part and the starts; mode 3: also the run-cost key, the start states at the scout's
    /// starts, the end state and the SGPRs indirect draws set). Starts that differ are counted
    /// apart ("split differs": the split follows measured costs); the states are then compared at
    /// the scout's starts, walked by the command processor for them.
    #[allow(clippy::too_many_arguments)]
    fn scout_cmp_chunks(&mut self, p: &ScoutPlan, pc: &PlanChunks, f: &Fetched, from: u64, ends: &[u64], run_end: u64, n: usize, chunks: usize, chunk_min: usize, sig: u64) {
        use super::scout as sc;
        let Some(sch) = &p.chunks else {
            sc::count(sc::C_SPLIT_DIFF);
            return;
        };
        sc::count(sc::C_CMP_CH);
        let same_split = sch.firsts == pc.firsts;
        if !same_split {
            sc::count(sc::C_SPLIT_DIFF);
        }
        if super::tune::ingest_scout() != 3 {
            if sch.main_n == pc.main_n && sch.starts == pc.starts {
                sc::count(sc::C_EQ_CH);
            }
            return;
        }
        let mut diffs: Vec<String> = Vec::new();
        if sch.main_n != pc.main_n {
            diffs.push(format!("main_n {} -> {}", sch.main_n, pc.main_n));
        }
        if sch.sig != pc.sig {
            diffs.push("run cost key".to_string());
        }
        // (Starts past the command processor's commands: its scan differs; no walk at them.)
        if !sch.firsts.iter().all(|&i| i <= ends.len()) {
            sc::count(sc::C_DIFF_CH);
            if sc::log_ok() {
                crate::warn!("gpu: scout check: sub {} buf {} from {:#x}: the chunks start past the run's {} commands", p.key.0, p.key.1, p.key.2, ends.len());
            }
            return;
        }
        let alt;
        let cp_states: &[Box<ChunkState>] = if same_split {
            &pc.states
        } else {
            let Some(rebuilt) = self.plan_chunks_at::<false>(f, from, ends, run_end, n, chunks, chunk_min, sig, false, false, Some(&sch.firsts), false) else {
                return;
            };
            alt = rebuilt;
            &alt.states
        };
        if sch.states.len() != cp_states.len() {
            diffs.push("number of chunk states".to_string());
        }
        for (i, (a, b)) in sch.states.iter().zip(cp_states).enumerate() {
            if !chunk_states_equal(a, b, &[]) {
                diffs.push(format!("state at chunk {i}: {}", state_diff_str(a, b)));
            }
        }
        match (&sch.end_state, &pc.end_state) {
            (Some(a), Some(b)) if !chunk_states_equal(a, b, &[]) => diffs.push(format!("end state: {}", state_diff_str(a, b))),
            (Some(_), None) | (None, Some(_)) => diffs.push("end state present".to_string()),
            _ => {}
        }
        if sch.end_unknown != pc.end_unknown {
            diffs.push("end SGPRs set by indirect draws".to_string());
        }
        if diffs.is_empty() {
            sc::count(sc::C_EQ_CH);
        } else {
            sc::count(sc::C_DIFF_CH);
            if sc::log_ok() {
                crate::warn!("gpu: scout check: sub {} buf {} from {:#x}: the chunks differ: {}", p.key.0, p.key.1, p.key.2, diffs.join("; "));
            }
        }
    }
}

enum Flow {
    Next,
    Skip(u32),
    Chain(u64, u32, u64),
    Stop,
}

// ---------------------------------------------------------------------------------------------
// Core2 (`gpu::core2`): the planner's walk and the committer's helpers.

/// A packet the planner's walk meets.
pub(super) struct WalkPkt {
    pub opcode: u32,
    pub n: u64,
    pub at: u64,
    pub next: u64,
}

/// What the planner's sink wants done with a packet.
pub(super) enum Step {
    /// Apply its state effect (`walk_packet`) and go on.
    Go,
    /// The sink handled its state effect: go on.
    Done,
    /// Stop the walk before it.
    Stop,
}

/// The planner's side of a walk: told of each packet before and after its state effect.
pub(super) trait WalkSink {
    fn before(&mut self, pkt: &WalkPkt, p: &dyn Fn(u64) -> u32, w: &mut WalkState) -> Step;
    fn after(&mut self, pkt: &WalkPkt, w: &mut WalkState, reads: Vec<(u64, u32)>);
}

/// What the planner made of a direct dispatch (`Cp::core2_eval_copy`).
pub(super) enum CopyEval {
    /// Not the copy kernel.
    Not,
    Made { dst: u64, words: Vec<u32>, from: super::forward::Inputs, program: u64, hash: u64 },
    /// A copy that left no version: `busy` an input is still written by GPU work (else its
    /// shape); the destination range when known.
    Refused { busy: bool, dst: Option<(u64, u64)> },
}

/// Where a walk of a buffer ended.
pub(super) enum WalkEnd {
    End,
    /// Stopped before the packet at this address.
    Stopped(u64),
    Bad(&'static str, u64),
}

/// How a hold's wait could pass at once (`Cp::core2_wait_ready`).
pub(super) enum Lift {
    /// Memory meets it: (the view of the GPU queue that wrote the label last, whether the CPU wrote it).
    Memory(Option<u32>, bool),
    /// A promised value meets it: (the batch, its writer's view).
    Promise(u64, u32),
}

/// Walk re-reads (the planner's words read again by the committer and the scout's check) that found
/// their page unmapped: counted as differing.
pub static WALK_UNMAPPED: AtomicU64 = AtomicU64::new(0);
/// Walk re-read passes by how the pages were checked: [from the mapping table, by the system query].
pub static WALK_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
/// Reads of the core2 planners and committer (`core2_read_words`, `core2_hash_range`) by how the
/// pages were checked: [from the mapping table, by the system query].
pub static CORE2_READ_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
/// Label reads of the lift path (`core2_wait_memory`, `core2_classify_wait`) by how the page was
/// checked: [from the mapping table, by the system query].
pub static LABEL_READS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

thread_local! {
    /// Mappings this thread found in the table, valid while `MAP_GEN` is the number they were found
    /// under (`guest_pass`).
    static SPAN_CACHE: std::cell::RefCell<(u64, Vec<(u64, u64)>)> = const { std::cell::RefCell::new((u64::MAX, Vec::new())) };
}

/// The guest readers lock held over a read pass, and how its pages were checked.
pub(super) struct GuestPass {
    _readers: parking_lot::RwLockReadGuard<'static, ()>,
    by_table: bool,
}

impl GuestPass {
    /// Whether [a, a + len) may be read now: the table showed it mapped and no mapping or protection
    /// change touched it since (`guest_pass`), else the system is asked (under the lock).
    pub(super) fn readable(&self, a: u64, len: u64) -> bool {
        self.by_table || crate::mem::os_readable(a, len)
    }
}

/// Takes the guest readers lock for reading the words of `ranges` (address, bytes), checked as the
/// bulk readers do (`mem::GUEST_READERS`): each range's mapping is found in the mapping table first,
/// before the lock (the table's lock must not be taken under it: decommits hold it while they wait
/// for the readers), from this thread's list of mappings while `MAP_GEN` has not moved; the table's
/// view is trusted while no mapping or protection change touched those mappings since the
/// generation read before it (`mem::table_view_held`). `Err(a)`: the range at `a` is in no
/// mapping. `counts`: [passes from the table, passes by the system query].
pub(super) fn guest_pass(ranges: &[(u64, u64)], counts: &[AtomicU64; 2]) -> Result<GuestPass, u64> {
    let g0 = crate::mem::MAP_GEN.load(Ordering::SeqCst);
    // (The mappings found; a range inside one needs no lookup. A range over a mapping's end is left
    // to the system query.)
    let mut spans: Vec<(u64, u64)> = Vec::new();
    let mut table_ok = true;
    SPAN_CACHE.with(|c| {
        let mut c = c.borrow_mut();
        if c.0 != g0 {
            c.0 = g0;
            c.1.clear();
        }
        for &(a, len) in ranges {
            if spans.iter().any(|&(s, e)| s <= a && a + len <= e) {
                continue;
            }
            if let Some(&sp) = c.1.iter().find(|&&(s, e)| s <= a && a + len <= e) {
                spans.push(sp);
                continue;
            }
            match crate::mem::mapped_span(a) {
                Some((s, e)) if s <= a && a + len <= e => {
                    spans.push((s, e));
                    if c.1.len() < 16 {
                        c.1.push((s, e));
                    }
                }
                Some(_) => table_ok = false,
                None => return Err(a),
            }
        }
        Ok(())
    })?;
    let readers = crate::mem::GUEST_READERS.read_recursive();
    let by_table = table_ok && (crate::mem::table_view_held(g0) || spans.iter().all(|&(s, e)| crate::mem::table_view_held_for(g0, s, e)));
    counts[usize::from(!by_table)].fetch_add(1, Ordering::Relaxed);
    Ok(GuestPass { _readers: readers, by_table })
}

impl Cp {
    /// A recorder's command processor: its executor takes the recorder mode.
    /// `tune core2_nbs` 2 and 4: the batch slots the recorder's executor has room in (all, with none).
    pub(super) fn core2_slot_room(&mut self) -> usize {
        self.exec.as_mut().map_or(usize::MAX, |e| e.rec2_slot_room())
    }

    pub(super) fn core2_set_rec(&mut self, on: bool) {
        self.core2_rec = on;
        if let Some(e) = self.exec.as_mut() {
            e.set_rec2(on);
        }
    }

    /// A recorder loads the state its piece was planned to start from (draft A1), and the
    /// seamless part id its batches carry (0: none).
    pub(super) fn core2_load(&mut self, w: &WalkState, part: u64) {
        let mut st = w.st.clone();
        st.stack = Some(w.stack.clone());
        self.set_chunk_state(&st);
        if let Some(e) = self.exec.as_mut() {
            e.set_core2_part(part);
        }
    }

    /// Core2: a recorder begins a piece (`Exec::rec2_begin`).
    pub(super) fn core2_rec_begin(&mut self) {
        if let Some(e) = self.exec.as_mut() {
            e.rec2_begin();
        }
    }

    /// Core2 S5: `tune core2_up` as the recorder read it for its piece.
    pub(super) fn core2_set_up(&mut self, up: u64) {
        if let Some(e) = self.exec.as_mut() {
            e.set_core2_up(up);
        }
    }

    /// Core2: what the recorder's piece kept (`Exec::rec2_take`).
    pub(super) fn core2_rec_take(&mut self) -> super::exec::Rec2Kept {
        self.exec.as_mut().map(|e| e.rec2_take()).unwrap_or_default()
    }

    /// The committer took over what a recorder did: the state at its end, and its batches' last
    /// sequence (this queue's later work follows it).
    pub(super) fn core2_adopt(&mut self, st: &ChunkState, last: Option<u64>) {
        self.set_chunk_state(st);
        if let (Some(seq), Some(e)) = (last, self.exec.as_mut()) {
            e.depend_on(seq, false);
        }
    }

    /// Lane PASS: a recorder records a mixed piece (`core2_seg`).
    pub(super) fn core2_set_seg(&mut self, on: bool) {
        self.core2_seg = on;
    }

    /// Lane PASS: this queue's later work follows the batches up to `seq` (the executor's half of
    /// `core2_adopt`, with no state copy: a segment of a mixed piece was pushed).
    pub(super) fn core2_depend(&mut self, seq: u64) {
        if let Some(e) = self.exec.as_mut() {
            e.depend_on(seq, false);
        }
    }

    /// Lane PASS: the batches recorded from now carry no seamless part id (a committer-packet run came
    /// between them and the ones before: a leading barrier must stay).
    pub(super) fn core2_part_off(&mut self) {
        if let Some(e) = self.exec.as_mut() {
            e.set_core2_part(0);
        }
    }

    /// Lane PASS, `core2_pass` 2: whether this command processor's state equals `st`.
    pub(super) fn core2_chunk_same(&self, st: &ChunkState) -> bool {
        chunk_states_equal(st, &self.chunk_state(), &[])
    }

    /// Lane PASS: where the recorder's lists stand (`Exec::rec2_mark`).
    pub(super) fn core2_rec_mark(&self) -> super::exec::Rec2Mark {
        self.exec.as_ref().map(|e| e.rec2_mark()).unwrap_or_default()
    }

    /// The committer submits its own open batch (a recorder's batches come after it).
    pub(super) fn core2_submit(&mut self) {
        self.submit_gpu("core2 piece");
    }

    /// Lane SUB (counting only): what the open batch holds (`Exec::core2_open_mix`); zeros without an executor.
    pub(super) fn core2_open_mix(&self) -> [u64; 5] {
        self.exec.as_ref().map_or([0; 5], |e| e.core2_open_mix())
    }

    /// Lane SUB (counting only): `core2_submit`, with the parts of the call timed (close, deferred-write
    /// wait, push, notes).
    pub(super) fn core2_submit_split(&mut self) -> [u64; 4] {
        if let Some(e) = self.exec.as_mut() {
            e.core2_sub_begin();
        }
        self.submit_gpu("core2 piece");
        self.exec.as_mut().map_or([0; 4], |e| e.core2_sub_take())
    }

    /// Core2 (lane DCL): the committer records the fast clears of a piece it took (`Exec::core2_pre_resolve`); the
    /// caller submits them (`core2_submit`) before the piece's batches are pushed.
    pub(super) fn core2_pre_resolve(&mut self, clears: Vec<super::images::FastClear>) {
        if let Some(e) = self.exec.as_mut() {
            e.core2_pre_resolve(clears);
        }
    }

    /// Core2 (lane PUSH, `tune core2_push` 2 and 4): the pre-resolve of `clears` and its submit, the batch taking its
    /// slot from the committer's executor's side ring. Otherwise exactly the pair `core2_pre_resolve`, `core2_submit`.
    pub(super) fn core2_pre_resolve_submit(&mut self, clears: Vec<super::images::FastClear>) {
        let side = matches!(super::tune::core2_push(), 2 | 4);
        match self.exec.as_mut() {
            Some(e) if side => e.core2_pre_resolve_side(clears),
            _ => {
                self.core2_pre_resolve(clears);
                self.core2_submit();
            }
        }
    }

    /// Whether `core2_submit` would find nothing to submit: no open batch (Y.4).
    pub(super) fn core2_open_empty(&self) -> bool {
        self.exec.as_ref().map_or(true, |e| e.core2_open_empty())
    }

    /// Whether a packet orders the GPU's work or touches state the planner does not track (the
    /// recorders never get a piece that holds one): anything but commands, register state,
    /// plain NOPs and context state operations, and the title's timestamps.
    pub(super) fn core2_is_barrier(opcode: u32, n: u64, p: &dyn Fn(u64) -> u32) -> bool {
        if is_command(opcode) || matches!(opcode, op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI) || is_state(opcode) {
            return false;
        }
        match opcode {
            op::NOP => n >= 2 && p(0) == DS_MAGIC && p(1) != pop::CONTEXT_STATE,
            op::CLEAR_STATE | op::CONTEXT_CONTROL => false,
            op::RELEASE_MEM => {
                let c = p(1);
                !((c >> 29) & 7 == 3 && matches!((c >> 24) & 7, 0 | 3))
            }
            _ => true,
        }
    }

    pub fn set_core2(&mut self, on: bool) {
        self.core2 = on;
        if !on {
            self.core2_ts_planned = false;
        }
    }

    pub(super) fn core2_set_ts_planned(&mut self, on: bool) {
        self.core2_ts_planned = on;
    }

    /// The planner's walk of the command buffer at `addr` (`size` dwords) from `from`: each
    /// packet goes to `sink`; the state effects are those of `walk_packet`.
    pub(super) fn core2_walk(w: &mut WalkState, addr: u64, size: u32, from: u64, sink: &mut dyn WalkSink) -> WalkEnd {
        WALK_IND.with(|c| c.set(super::tune::core2_ind() != 0));
        let end = addr + 4 * size as u64;
        if !guest_readable(addr, 4 * size as u64) {
            return WalkEnd::Bad("command buffer not mapped", from);
        }
        if from < addr || from > end {
            return WalkEnd::Bad("position outside its buffer", from);
        }
        let f = Fetched::new(addr, size);
        let mut cur = from;
        while cur < end {
            let h = f.rd(cur);
            match h >> 30 {
                3 => {}
                2 => {
                    cur += 4;
                    continue;
                }
                0 => {
                    cur += 4 * (((h >> 16) & 0x3FFF) as u64 + 2);
                    continue;
                }
                _ => return WalkEnd::Bad("bad packet header", cur),
            }
            let count = (h >> 16) & 0x3FFF;
            let opcode = (h >> 8) & 0xFF;
            if count == 0x3FFF {
                cur += 4;
                continue;
            }
            let n = count as u64 + 1;
            if cur + 4 * (n + 1) > end {
                return WalkEnd::Bad("packet overruns its buffer", cur);
            }
            let at = cur;
            let pkt = WalkPkt { opcode, n, at, next: at + 4 * (n + 1) };
            let p = |i: u64| f.rd(at + 4 * (1 + i));
            match sink.before(&pkt, &p, w) {
                Step::Stop => return WalkEnd::Stopped(at),
                Step::Done => sink.after(&pkt, w, Vec::new()),
                Step::Go => {
                    WALK_READS.with(|r| *r.borrow_mut() = Some(Vec::new()));
                    let r = Self::walk_packet::<true>(w, opcode, n, at, &p);
                    let mut reads = WALK_READS.with(|r| r.borrow_mut().take()).unwrap_or_default();
                    // (The arguments of indirect draws are written by GPU work: their registers
                    // are `unknown`, not walk reads.)
                    if matches!(opcode, op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI) {
                        reads.clear();
                    }
                    if let Err(e) = r {
                        return WalkEnd::Bad(e, at);
                    }
                    sink.after(&pkt, w, reads);
                }
            }
            cur = pkt.next;
        }
        WalkEnd::End
    }

    /// WRITE_DATA to registers (`dst_sel` 0) in a walk: the values are applied as `write_data`
    /// applies them.
    pub(super) fn core2_walk_write_regs(w: &mut WalkState, n: u64, p: &dyn Fn(u64) -> u32) {
        let c = p(0);
        let no_incr = (c >> 16) & 1 != 0;
        let a = addr64(p(1), p(2));
        for i in 0..n.saturating_sub(3) {
            let r = (a as u32).wrapping_add(if no_incr { 0 } else { 4 * i as u32 });
            Self::core2_walk_reg(&mut w.st, r, p(3 + i));
        }
    }

    fn core2_walk_reg(st: &mut ChunkState, r: u32, v: u32) {
        match r {
            0x28000..=0x2FFFF => put_reg(&mut st.regs, Space::Ctx, CTX_DWORDS, ((r - CTX_BASE) / 4) as usize, v),
            0xB000..=0xBFFF => put_reg(&mut st.regs, Space::Sh, SH_DWORDS, ((r - SH_BASE) / 4) as usize, v),
            0x30000..=0x3FFFF => put_reg(&mut st.regs, Space::Uc, UC_DWORDS, ((r - UC_BASE) / 4) as usize, v),
            _ if r < 0x10000 => Self::core2_walk_reg(st, r * 4, v),
            _ => {}
        }
    }

    /// The class of a WAIT_REG_MEM packet at plan time (`own`: the labels this queue's walk wrote
    /// earlier): its label, the tag, and whether the CPU (not a GPU queue) released it. None: not
    /// a wait on memory.
    pub(super) fn core2_classify_wait(opcode: u32, own: &HashMap<u64, (u64, u8)>, p: &dyn Fn(u64) -> u32) -> Option<super::core2::planner::WaitClass> {
        use super::core2::piece::WaitTag;
        use super::core2::planner::WaitClass;
        let (c, a, wide) = (p(0), addr64(p(1), p(2)), opcode == op::WAIT_REG_MEM64);
        if (c >> 4) & 3 != 1 {
            return None;
        }
        let writer = last_write(a).filter(|(q, _, _)| q.starts_with("gpu-")).map(|w| w.0);
        let gpu_writer = writer.is_some();
        let (reference, mask) = if wide { (addr64(p(3), p(4)), addr64(p(5), p(6))) } else { (p(3) as u64, p(4) as u64) };
        let mk = |tag, cpu, view| Some(WaitClass { addr: a, tag, cpu, view, unreadable: false, wide, func: c & 7, mask, reference });
        // (W1: this queue's walk wrote the label earlier and that value meets the wait; a value not
        // known, or one that does not meet it, is classed as it would be without the write.)
        if let Some(&(v, bytes)) = own.get(&a) {
            let known = if wide { (bytes == 8).then_some(v) } else if bytes != 0 { Some(v & 0xFFFF_FFFF) } else { None };
            if known.is_some_and(|v| compare(c & 7, v & mask, reference & mask)) {
                return mk(WaitTag::W1, !gpu_writer, None);
            }
        }
        // (Read only under the readers lock and only if the page is readable now, `guest_pass`.)
        let v = match guest_pass(&[(a, 8)], &LABEL_READS) {
            Ok(pass) if pass.readable(a, 8) => Some(if wide { unsafe { rd64(a) } } else { (unsafe { rd32(a) }) as u64 }),
            _ => None,
        };
        let Some(v) = v else {
            return Some(WaitClass { addr: a, tag: WaitTag::W5, cpu: true, view: None, unreadable: true, wide, func: c & 7, mask, reference });
        };
        if compare(c & 7, v & mask, reference & mask) {
            let view = writer.and_then(|q| super::fe2::view_of(&q));
            return mk(WaitTag::W2, !gpu_writer, view);
        }
        if promised(a, wide, c & 7, mask, reference).is_some() {
            return mk(WaitTag::W3, false, None);
        }
        mk(if gpu_writer { WaitTag::W4 } else { WaitTag::W5 }, !gpu_writer, None)
    }

    /// Whether the label of a wait already meets it in memory (draft 1j): (its writer's view when a
    /// GPU queue wrote it last, whether the CPU wrote it). Read under the readers lock, only if the
    /// page is readable.
    pub(super) fn core2_wait_memory(a: u64, wide: bool, func: u32, mask: u64, reference: u64) -> Option<(Option<u32>, bool)> {
        let len = if wide { 8 } else { 4 };
        let v = {
            let pass = guest_pass(&[(a, len)], &LABEL_READS).ok()?;
            if !pass.readable(a, len) {
                return None;
            }
            if wide { unsafe { rd64(a) } } else { (unsafe { rd32(a) }) as u64 }
        };
        if !compare(func, v & mask, reference & mask) {
            return None;
        }
        let writer = last_write(a).filter(|(q, _, _)| q.starts_with("gpu-")).map(|w| w.0);
        Some((writer.as_deref().and_then(super::fe2::view_of), writer.is_none()))
    }

    /// The batch whose promised write meets the wait and its writer's view (draft 1j).
    pub(super) fn core2_wait_promise(a: u64, wide: bool, func: u32, mask: u64, reference: u64) -> Option<(u64, u32)> {
        promised(a, wide, func, mask, reference).map(|(seq, _, view)| (seq, view))
    }

    /// Whether a wait could pass at once: memory meets it, or a promised value does (draft 1j).
    pub(super) fn core2_wait_ready(a: u64, wide: bool, func: u32, mask: u64, reference: u64) -> Option<Lift> {
        if let Some((view, cpu)) = Self::core2_wait_memory(a, wide, func, mask, reference) {
            return Some(Lift::Memory(view, cpu));
        }
        Self::core2_wait_promise(a, wide, func, mask, reference).map(|(seq, view)| Lift::Promise(seq, view))
    }

    /// ACB_RESET in a walk: the SH registers are cleared, as `private` clears them.
    pub(super) fn core2_walk_acb_reset(w: &mut WalkState) {
        w.st.regs.sh.fill(0);
    }

    /// The group counts of a DISPATCH_DIRECT packet in a walk, as the executor gets them (sizes in
    /// threads when the initiator says so); None: a zero count, nothing runs.
    pub(super) fn core2_dispatch_groups(w: &WalkState, p: &dyn Fn(u64) -> u32) -> Option<[u32; 3]> {
        let mut groups = [p(0), p(1), p(2)];
        if p(3) & (1 << 5) != 0 {
            let sh = &w.st.regs.sh;
            let g = |i: usize| sh.get(i).copied().unwrap_or(0);
            let local = [g(0x207) & 0xFFFF, g(0x208) & 0xFFFF, g(0x209) & 0xFFFF];
            for k in 0..3 {
                groups[k] = groups[k].div_ceil(local[k].max(1));
            }
        }
        (!groups.contains(&0)).then_some(groups)
    }

    /// Whether a wait with this compare is met by `value` (a label write of the plan): `wide` waits
    /// compare 64 bits, the others the low 32.
    pub(super) fn core2_meets(wide: bool, func: u32, value: u64, mask: u64, reference: u64) -> bool {
        let v = if wide { value } else { value & 0xFFFF_FFFF };
        compare(func, v & mask, reference & mask)
    }

    /// The guest words [a, a + 4 n) as they are now (volatile, a word at a time); None when not
    /// readable. The check and the read are one pass under `mem::GUEST_READERS` (`guest_pass`): the
    /// title may decommit the range between a bare check and the read. None of the callers holds
    /// the lock; the pass takes it once.
    pub(super) fn core2_read_words(a: u64, n: usize) -> Option<Vec<u32>> {
        if n == 0 {
            return None;
        }
        let len = 4 * n as u64;
        let pass = guest_pass(&[(a, len)], &CORE2_READ_PASSES).ok()?;
        if !pass.readable(a, len) {
            return None;
        }
        Some((0..n).map(|i| unsafe { std::ptr::read_volatile((a + 4 * i as u64) as *const u32) }).collect())
    }

    /// Slow waits this command processor has passed (`core2_slow`), summed by kind.
    pub(super) fn core2_slow_waits(&self) -> [u64; 3] {
        self.core2_slow
    }

    /// The sequence of this executor's latest CP effect with a write that the CPU performs after
    /// its batch completes, when that batch is not done (the cpu_fx rule); else 0.
    pub(super) fn core2_cpu_fx(&self) -> u64 {
        self.exec.as_ref().map_or(0, |e| e.core2_cpu_fx())
    }

    /// The ordering left on this executor by waits it passed, taken to move onto the next batch a
    /// recorder made (`Exec::core2_take_deps`).
    pub(super) fn core2_take_deps(&mut self) -> super::exec::Deps {
        self.exec.as_mut().map(|e| e.core2_take_deps()).unwrap_or_default()
    }

    /// The title's timestamp a RELEASE_MEM packet asks for, written now by the CPU (the planner
    /// does it in stream order; the committer's `release_mem` then skips it). True when written.
    pub(super) fn core2_timestamp(opcode: u32, p: &dyn Fn(u64) -> u32) -> bool {
        if opcode != op::RELEASE_MEM {
            return false;
        }
        let c = p(1);
        let (int_sel, data_sel) = ((c >> 24) & 7, (c >> 29) & 7);
        if matches!(data_sel, 3 | 4) && (int_sel == 0 || int_sel == 3) {
            cpu_timestamp(addr64(p(2) & !3, p(3)));
            return true;
        }
        false
    }

    /// The class of an indirect draw packet for `tune core2_ind`: (kind: 1 single indexed, 2 single
    /// non-indexed, 3 multi; 0 none), and whether the card can read its record (false: the
    /// packet names SGPRs the CPU would fill from it, or a multi draw takes its count from memory
    /// and needs a draw id).
    pub(super) fn core2_ind_class(w: &WalkState, opcode: u32, p: &dyn Fn(u64) -> u32) -> (u8, bool) {
        let kind = match opcode {
            op::DRAW_INDEX_INDIRECT => 1,
            op::DRAW_INDIRECT => 2,
            op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI => 3,
            _ => return (0, true),
        };
        let mut ok = ind_eligible(&w.st, opcode, p);
        if kind == 3 && p(3) & (1 << 30) != 0 && p(3) & (1 << 31) != 0 && p(3) & 0xFFFF != 0 {
            ok = false;
        }
        (kind, ok)
    }

    /// Core2 card path (`tune core2_ind`, draft 4.2): whether the card can read the indirect
    /// draw's records (`bytes` from `rec`, in the mirror) and its index buffer. Ok: the index
    /// size (0 for a non-indexed draw). Err: the sub-reason of an IndCpu give-back, nothing
    /// read; `usize::MAX`: the card path is not on.
    #[inline]
    fn ind_card_check(&self, indexed: bool, vtx_loc: u32, inst_loc: u32, rec: u64, bytes: u64) -> Result<u32, usize> {
        // (The predicate is `part::card_check`, shared with the native preflight.)
        card_check(&LiveSh(self), indexed, vtx_loc, inst_loc, rec, bytes)
    }

    /// A recorder's indirect draw the card path refused (any reason): the piece is given back at it.
    fn ind_refused(&mut self) {
        // (An armed old-draw timer for this draw credits nothing: the draw was given back. One relaxed load off.)
        super::native_pass::report::wholepass::cancel_old_draw();
        if let Some(e) = self.exec.as_mut() {
            e.stop_held("indirect draw the card path refused");
        }
    }

    /// Counts an IndCpu give-back (the draw is read on the CPU as before).
    fn ind_cpu(r: usize) {
        if r != usize::MAX {
            super::core2::ind::count(super::core2::ind::I_INDCPU);
            super::core2::ind::count(super::core2::ind::I_SUB + r);
        }
    }

    /// A single indirect draw (0x24, 0x25) the card reads: its arguments, with no record read.
    /// The count and instances are placeholders (1); the card takes them from the record.
    fn ind_card_single(&mut self, gate: u32, opcode: u32, p: &dyn Fn(u64) -> u32, native_operands: bool, a7: bool) -> (Option<super::exec::DrawArgs>, Option<std::borrow::Cow<'static, str>>) {
        let indexed = opcode == op::DRAW_INDEX_INDIRECT;
        let rec = if indexed { 20 } else { 16 };
        let offset = p(0);
        let a = self.draw_indirect_base + u64::from(offset);
        let (vtx_loc, mut inst_loc) = (p(1) & 0xFFFF, p(1) >> 16);
        if inst_loc == 0 {
            inst_loc = self.instance_offset_loc();
        }
        match self.ind_card_check(indexed, vtx_loc, inst_loc, a, rec) {
            Ok(sz) => {
                if native_operands {
                    self.native_index_operands(offset);
                }
                super::core2::ind::count(super::core2::ind::I_CARD);
                let card = super::exec::CardArgs { record: a, indexed, count: 1, stride: rec as u32, count_addr: 0, index_count: self.index_count };
                let args = super::exec::DrawArgs::card_single(
                    a7, card, indexed.then_some((self.index_base, sz)),
                    (indexed && inst_loc != 0).then(|| (inst_loc - 0x8C) as u16),
                );
                // A repeat of the draw before: the same index binding, a new record offset.
                if std::mem::take(&mut self.repeat_ok) && super::tune::draw_repeat() {
                    let (card, index) = (args.card, args.index);
                    {
                        // (witness_b only: the capture is timed in the compare group, off the B7 sum.)
                        let witness = super::native_pass::packet::inherited_witness_cost(||
                            self.exec.as_ref().filter(|_| card.is_some()).map(|exec| exec.inherited_raster_depth(self)));
                        if witness.is_some() && card.is_some() && self.exec.is_some() {
                            super::native_pass::packet::configured_depth(super::exec::depth_surface(self).map(|surface| surface.format.as_raw()));
                            super::native_pass::packet::clip(self.reg(Space::Ctx, 0x204));
                            if let Some(e) = self.exec.as_ref() { e.note_inherited_viewport(); }
                        }
                    }
                    if let (Some(c), Some(e)) = (card, self.exec.as_mut()) {
                        if e.draw_repeat_card(&c, index, args.a7) {
                            if gate & super::native_pass::PACKET_WALKS != 0 {
                                super::native_pass::rres_w2::repeat_draw();
                            }
                            let _ = self.take_ahead();
                            self.repeat_ok = true;
                            self.split_if_due();
                            return (None, Some(std::borrow::Cow::Borrowed("drawn (repeating the draw before)")));
                        }
                    }
                }
                (Some(args), None)
            }
            Err(r) => {
                Self::ind_cpu(r);
                (None, None)
            }
        }
    }

    /// The multi forms on the card: the count from the packet (a draw id register gets the known
    /// value i before each record's draw), or from memory when no draw id is needed. None: IndCpu.
    fn ind_card_multi(&mut self, indexed: bool, p: &dyn Fn(u64) -> u32, a7: bool) -> Option<String> {
        let (vtx_loc, mut inst_loc, id_loc) = (p(1) & 0xFFFF, p(2) & 0xFFFF, p(3) & 0xFFFF);
        if inst_loc == 0 {
            inst_loc = self.instance_offset_loc();
        }
        let id = p(3) & (1 << 31) != 0 && id_loc != 0;
        let from_mem = p(3) & (1 << 30) != 0;
        let count = p(4);
        let rec: u64 = if indexed { 20 } else { 16 };
        let stride = if p(7) != 0 { p(7) as u64 } else { rec };
        let first = self.draw_indirect_base + p(0) as u64;
        let bytes = (count.clamp(1, 1 << 16) as u64 - 1) * stride + rec;
        let r = if !(self.core2 || self.core2_rec) || super::tune::core2_ind() == 0 {
            Err(usize::MAX)
        } else if from_mem && id {
            Err(super::core2::ind::S_COUNTMEM)
        } else if from_mem && !super::vk::try_ctx().is_some_and(|c| c.draw_indirect_count) {
            Err(super::core2::ind::S_UNSUPPORTED)
        } else {
            self.ind_card_check(indexed, vtx_loc, inst_loc, first, bytes)
        };
        let sz = match r {
            Ok(sz) => sz,
            Err(r) => {
                Self::ind_cpu(r);
                return None;
            }
        };
        let (index_base, index_count, base_inst) = (self.index_base, self.index_count, (indexed && inst_loc != 0).then(|| (inst_loc - 0x8C) as u16));
        let mk = |record: u64, n: u32, count_addr: u64| super::exec::DrawArgs {
            a7,
            count: 1,
            instances: 1,
            index: indexed.then_some((index_base, sz)),
            base_vertex: None,
            first_instance: 0,
            base_inst,
            card: Some(super::exec::CardArgs { record, indexed, count: n, stride: stride as u32, count_addr, index_count }),
        };
        let n = count.min(1 << 16);
        if n == 0 {
            return Some("not drawn (count 0)".into());
        }
        if id && !from_mem {
            for i in 0..n {
                self.set_reg(Space::Sh, id_loc, i);
                self.draw(mk(first + i as u64 * stride, 1, 0));
                super::core2::ind::count(super::core2::ind::I_CARD);
            }
        } else {
            self.draw(mk(first, n, if from_mem { addr64(p(5), p(6)) } else { 0 }));
            super::core2::ind::count(super::core2::ind::I_CARD);
        }
        Some(format!("drawn on the card ({n} records)"))
    }

    /// Core2's planner at a direct dispatch: when the program is the copy kernel, the words the
    /// copy will leave (draft 5.1). `memo`: which (program address, shader registrations) are
    /// the copy kernel. `overlay` patches words read through the planner's earlier versions;
    /// `busy`: GPU work or a CP write still writes a range.
    pub(super) fn core2_eval_copy(w: &WalkState, groups: [u32; 3], memo: &mut HashMap<(u64, u64), bool>, overlay: &dyn Fn(u64, &mut [u32]), busy: &dyn Fn(&[(u64, u64)]) -> bool) -> CopyEval {
        let sh = &w.st.regs.sh;
        let g = |i: usize| sh.get(i).copied().unwrap_or(0);
        let addr = ((g(0x20C) as u64) | ((g(0x20D) as u64 & 0xFF) << 32)) << 8;
        if addr == 0 {
            return CopyEval::Not;
        }
        let key = (addr, crate::hle::libs::agc::shader_registrations());
        if memo.get(&key) == Some(&false) {
            return CopyEval::Not;
        }
        let regs = ScanRegs { sh, ctx: &w.st.regs.ctx };
        let Ok(p) = super::shaders::prepare_compute(&regs, true) else {
            memo.insert(key, false);
            return CopyEval::Not;
        };
        if !memo.contains_key(&key) {
            let c = super::forward::is_copy_kernel(&p);
            memo.insert(key, c);
            if !c {
                return CopyEval::Not;
            }
        }
        let local = [g(0x207) & 0xFFFF, g(0x208) & 0xFFFF, g(0x209) & 0xFFFF];
        match super::forward::compute_ov(&p, groups, local, busy, false, Some(overlay)) {
            Ok((dst, words, from)) => CopyEval::Made { dst, words, from, program: p.addr, hash: p.code_hash },
            Err((busy, dst)) => CopyEval::Refused { busy, dst },
        }
    }

    pub(super) fn core2_readable(a: u64, bytes: u64) -> bool {
        guest_readable(a, bytes)
    }

    /// A hash of the command dwords in [addr, addr + 4 dwords) as they are now (0: not mapped).
    pub(super) fn core2_hash_range(addr: u64, dwords: u32) -> u64 {
        if dwords == 0 {
            return 0;
        }
        // (One pass under `mem::GUEST_READERS`, as `walk_reads_first_differ` reads: the check and
        // the read must not be apart. No caller holds the lock; the pass takes it once.)
        let len = 4 * dwords as u64;
        let Ok(pass) = guest_pass(&[(addr, len)], &CORE2_READ_PASSES) else {
            return 0;
        };
        if !pass.readable(addr, len) {
            return 0;
        }
        hash_dwords(unsafe { std::slice::from_raw_parts(addr as *const u32, dwords as usize) })
    }

    /// The words the walk read, as they are now: the first that differs.
    pub(super) fn core2_reads_differ(reads: &[(u64, u32)]) -> Option<u64> {
        Self::walk_reads_first_differ(reads)
    }

    /// The first (address, value) pair whose word differs now. The title may unmap a command
    /// buffer after the walk read the word, so the words are read under `mem::GUEST_READERS`, as the
    /// bulk readers do: each pair's mapping is found in the mapping table first (before the lock,
    /// which must not be held while the table's lock is taken: decommits hold it while they wait for
    /// the readers), and the table's view is trusted while no mapping or protection change touched
    /// those mappings since the generation read before it (`mem::table_view_held`). When one did,
    /// the pass asks the system about each pair under the lock instead. An unreadable pair differs
    /// (counted, `WALK_UNMAPPED`); it never reads as 0.
    fn walk_reads_first_differ(reads: &[(u64, u32)]) -> Option<u64> {
        if reads.is_empty() {
            return None;
        }
        let ranges: Vec<(u64, u64)> = reads.iter().map(|&(a, _)| (a, 4)).collect();
        let pass = match guest_pass(&ranges, &WALK_PASSES) {
            Ok(p) => p,
            Err(a) => {
                WALK_UNMAPPED.fetch_add(1, Ordering::Relaxed);
                return Some(a);
            }
        };
        for &(a, v) in reads {
            if !pass.readable(a, 4) {
                WALK_UNMAPPED.fetch_add(1, Ordering::Relaxed);
                return Some(a);
            }
            if unsafe { rd32(a) } != v {
                return Some(a);
            }
        }
        None
    }

    /// Lane SCK2 (`tune core2_scheck` 4 and up): which kind of register load a packet is, for the count of
    /// the words the planner read: 0 context, 1 sh, 2 uconfig, 3 other.
    pub(super) fn core2_walk_read_kind(opcode: u32) -> usize {
        match opcode {
            op::LOAD_CONTEXT_REG_INDEX => 0,
            op::LOAD_SH_REG_INDEX => 1,
            op::LOAD_UCONFIG_REG => 2,
            _ => 3,
        }
    }

    /// Lane SCK2: `walk_reads_first_differ` with its time split: `tm` gets the cycles to the end of
    /// `guest_pass` (ranges and mapping lookup) in slot 0 and those of the compare loop in slot 1. The same
    /// reads, the same `WALK_PASSES` and `WALK_UNMAPPED` counts and the same result.
    pub(super) fn core2_reads_differ_split(reads: &[(u64, u32)], tm: &mut [u64; 2]) -> Option<u64> {
        if reads.is_empty() {
            return None;
        }
        let t0 = super::core2::tsc();
        let ranges: Vec<(u64, u64)> = reads.iter().map(|&(a, _)| (a, 4)).collect();
        let pass = match guest_pass(&ranges, &WALK_PASSES) {
            Ok(p) => p,
            Err(a) => {
                WALK_UNMAPPED.fetch_add(1, Ordering::Relaxed);
                tm[0] += super::core2::tsc().wrapping_sub(t0);
                return Some(a);
            }
        };
        let t1 = super::core2::tsc();
        tm[0] += t1.wrapping_sub(t0);
        let mut found = None;
        for &(a, v) in reads {
            if !pass.readable(a, 4) {
                WALK_UNMAPPED.fetch_add(1, Ordering::Relaxed);
                found = Some(a);
                break;
            }
            let now = unsafe { Self::core2_walk_word(a) };
            if now != v {
                found = Some(a);
                break;
            }
        }
        tm[1] += super::core2::tsc().wrapping_sub(t1);
        found
    }

    /// A volatile copy of a checked, readable guest word, including unaligned register loads.
    unsafe fn core2_walk_word(addr: u64) -> u32 {
        if addr & 3 == 0 {
            unsafe { rd32(addr) }
        } else {
            u32::from_ne_bytes(unsafe { std::ptr::read_volatile(addr as *const [u8; 4]) })
        }
    }

    /// Lane SCK2 (`tune core2_scheck` 5): the words the walk read, kept as runs (`Piece::walk_runs`), as they
    /// are now: the first address that differs. Under one pass, one range a run: a run unreadable or in no
    /// mapping returns Err(address), counted in `WALK_UNMAPPED`. Ok holds the first differing word, if any.
    /// The guest can write while the map is pinned. Compare volatile copies of four words at a time.
    /// `tm` splits mapping and comparison cycles.
    pub(super) fn core2_runs_differ(runs: &[(u64, u32, u32)], vals: &[u32], tm: &mut [u64; 2]) -> Result<Option<u64>, u64> {
        if runs.is_empty() {
            return Ok(None);
        }
        let t0 = super::core2::tsc();
        let ranges: Vec<(u64, u64)> = runs.iter().map(|&(a, _, n)| (a, 4 * n as u64)).collect();
        let pass = match guest_pass(&ranges, &WALK_PASSES) {
            Ok(p) => p,
            Err(a) => {
                WALK_UNMAPPED.fetch_add(1, Ordering::Relaxed);
                tm[0] += super::core2::tsc().wrapping_sub(t0);
                return Err(a);
            }
        };
        let t1 = super::core2::tsc();
        tm[0] += t1.wrapping_sub(t0);
        let mut result = Ok(None);
        'runs: for &(a, first, n) in runs {
            if !pass.readable(a, 4 * n as u64) {
                WALK_UNMAPPED.fetch_add(1, Ordering::Relaxed);
                result = Err(a);
                break;
            }
            let want = &vals[first as usize..first as usize + n as usize];
            let mut addr = a;
            let tail = if a & 3 == 0 {
                let mut blocks = want.chunks_exact(4);
                for block in &mut blocks {
                    let now = unsafe { std::ptr::read_volatile(addr as *const [u32; 4]) };
                    if now.as_slice() != block {
                        let i = now.iter().zip(block).position(|(x, y)| x != y).unwrap();
                        result = Ok(Some(addr + 4 * i as u64));
                        break 'runs;
                    }
                    addr += 16;
                }
                blocks.remainder()
            } else {
                super::core2::committer::sw_unaligned();
                want
            };
            for &word in tail {
                if unsafe { Self::core2_walk_word(addr) } != word {
                    result = Ok(Some(addr));
                    break 'runs;
                }
                addr += 4;
            }
        }
        tm[1] += super::core2::tsc().wrapping_sub(t1);
        result
    }

    /// The state this command processor is in against the state a piece was planned to start
    /// from: the registers that differ (the first few), and whether the other fields agree.
    /// None: equal (SH registers an indirect draw set are not compared).
    pub(super) fn core2_state_diff(&self, start: &WalkState) -> Option<(Vec<(usize, u32)>, bool)> {
        let (mut d, fields) = start.diff(&self.walk_start());
        if d.is_empty() && fields {
            return None;
        }
        d.truncate(4);
        Some((d, fields))
    }

    /// Whether the state this command processor is in equals the state a piece was planned to start
    /// from: true exactly when `core2_state_diff` says None. The same comparison, made in place on the
    /// live registers (the lean span `chunk_state` copies; beyond it and beyond a shorter side a
    /// register reads as 0), with no copy of the state and the context stack. SH registers in the
    /// planned state's `unknown` are left out; the stack is compared by its depth only.
    pub(super) fn core2_state_matches(&self, start: &WalkState) -> bool {
        let (c, s, u) = if super::tune::lean_regs() { (high(Space::Ctx, CTX_DWORDS), high(Space::Sh, SH_DWORDS), high(Space::Uc, UC_DWORDS)) } else { (CTX_DWORDS, SH_DWORDS, UC_DWORDS) };
        let same = |a: &[u32], b: &[u32]| {
            let m = a.len().min(b.len());
            a[..m] == b[..m] && a[m..].iter().all(|&v| v == 0) && b[m..].iter().all(|&v| v == 0)
        };
        let live_sh = &self.regs.sh[..s];
        let sh = if start.unknown.is_empty() {
            same(&start.st.regs.sh, live_sh)
        } else {
            let a = &start.st.regs.sh;
            (0..a.len().max(live_sh.len())).all(|i| start.unknown.contains(&(i as u32)) || a.get(i).copied().unwrap_or(0) == live_sh.get(i).copied().unwrap_or(0))
        };
        same(&start.st.regs.ctx, &self.regs.ctx[..c])
            && sh
            && same(&start.st.regs.uc, &self.regs.uc[..u])
            && start.st.index_base == self.index_base
            && start.st.index_count == self.index_count
            && start.st.num_instances == self.num_instances
            && start.st.draw_indirect_base == self.draw_indirect_base
            && start.st.dispatch_indirect_base == self.dispatch_indirect_base
            && start.stack.len() == self.ctx_stack.len()
    }

    /// Runs the packets in [addr, addr + 4 dwords) of command buffer `buf` of the submission as
    /// a piece (`depth` 0: top level; the batch is not submitted at its end: `core2_buffer_end`).
    pub(super) fn core2_run(&mut self, addr: u64, dwords: u32, depth: u32, buf: usize, nbufs: usize) {
        self.cur_buf = buf;
        self.next_in_submission = buf + 1 < nbufs;
        self.depth = depth + 1;
        self.run(addr, dwords);
        self.depth = 0;
    }

    /// Runs a remainder of a command buffer at its own depth, as `run` runs a buffer (a horizon).
    pub(super) fn core2_run_rest(&mut self, addr: u64, dwords: u32, depth: u32, buf: usize, nbufs: usize) {
        self.cur_buf = buf;
        self.next_in_submission = buf + 1 < nbufs;
        self.depth = depth;
        self.run(addr, dwords);
        self.depth = 0;
    }

    /// The end of a top-level command buffer the pieces ran (what `run` does at depth 0).
    pub(super) fn core2_buffer_end(&mut self, buf: usize, nbufs: usize) {
        self.cur_buf = buf;
        self.next_in_submission = buf + 1 < nbufs;
        self.depth = 0;
        let mode = super::tune::cmdbuf_merge();
        let merge = (mode >= 2 || (mode == 1 && !self.compute)) && (self.next_in_submission || self.more_follows.as_ref().is_some_and(|f| f()));
        if merge {
            CMDBUF_MERGED.fetch_add(1, Ordering::Relaxed);
        } else {
            self.submit_gpu("cmdbuf");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A command buffer over `FETCH_DWORDS` is read live by the CP, so the saved-frame tool notes its words when the CP
    /// begins it (`note_fetch_live`); a small one is noted as copied. With no tool armed nothing is noted.
    #[test]
    fn the_saved_frame_tool_notes_a_buffer_over_the_fetch_size() {
        let _state = crate::mem::SAVE_STATE_TEST.lock();
        crate::mem::np12_unarmed_fixture(|addr, _| {
            let n = FETCH_DWORDS as usize + 100;
            let words: Vec<u32> = (0..n as u32).map(|i| 0xC000_0000 | i).collect();
            unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), addr as *mut u32, n) };
            super::super::replay::set_fetching_for_test(false);
            super::super::replay::note_fetch_live(addr, n as u32);
            assert_eq!(super::super::replay::fetched_len(), 0, "no tool armed: nothing noted");
            super::super::replay::set_fetching_for_test(true);
            super::super::replay::note_fetch_live(addr, n as u32);
            assert_eq!(super::super::replay::fetched_words_for_test(addr), Some(words), "all the buffer's words, past the fetch size");
            super::super::replay::set_fetching_for_test(false);
        });
        // The run's fetch calls it where the copy was left out (a buffer over the size), and the copy's note stays.
        let src = include_str!("cp.rs");
        let (live, copied) = (["super::replay::note_fetch_", "live(addr, size);"].concat(), ["super::replay::note_fetch(", "addr, &f.words);"].concat());
        assert!(src.contains(&live) && src.contains(&copied));
    }

    // ---- the CP's stop at a pending Spot bind (round 15) ----

    #[test]
    fn a_planned_run_spanning_a_pending_bind_is_clipped_at_the_bind() {
        // Armed, depth 1, a bind ahead of the cursor inside the run's limit: the planners take the bind as their limit.
        assert_eq!(bind_plan_limit(0x400, 0x100, 1, true, Some(0x180), false), Some(0x180));
        // The bind at the limit or past it clips nothing; the bind at the cursor is the loop-top step's.
        assert_eq!(bind_plan_limit(0x400, 0x100, 1, true, Some(0x400), false), Some(0x400));
        assert_eq!(bind_plan_limit(0x400, 0x100, 1, true, Some(0x800), false), Some(0x400));
        assert_eq!(bind_plan_limit(0x400, 0x100, 1, true, Some(0x100), false), Some(0x400));
        assert_eq!(bind_plan_limit(0x400, 0x100, 1, true, None, false), Some(0x400));
        // A child buffer holds no bind (binds lie in root buffers): unchanged at depth 2.
        assert_eq!(bind_plan_limit(0x400, 0x100, 2, true, Some(0x180), false), Some(0x400));
        // An open pass plans nothing, at any depth.
        assert_eq!(bind_plan_limit(0x400, 0x100, 1, true, Some(0x180), true), None);
        assert_eq!(bind_plan_limit(0x400, 0x100, 2, true, None, true), None);
        // The handover edge's own clip is kept: the bind clips the already clipped limit, never widens it.
        assert_eq!(bind_plan_limit(0x140, 0x100, 1, true, Some(0x180), false), Some(0x140));
    }

    #[test]
    fn a_stretch_past_a_run_is_settled_at_a_pending_bind_and_a_label_wait_stretch_is_not() {
        // Past a run, at the bind: settles. (cur, past, past_wait, ov)
        assert_eq!(bind_stop(Some(0x180), 0x180, true, false, false), BindStop::Settle);
        // A label-wait or overlap stretch is never forced here: the pass refuses as `pass_cp_not_serial`.
        assert_eq!(bind_stop(Some(0x180), 0x180, false, true, false), BindStop::Leave);
        assert_eq!(bind_stop(Some(0x180), 0x180, true, true, false), BindStop::Leave);
        assert_eq!(bind_stop(Some(0x180), 0x180, true, false, true), BindStop::Leave);
        // No stretch, no bind, or the bind not at the cursor: nothing to settle.
        assert_eq!(bind_stop(Some(0x180), 0x180, false, false, false), BindStop::Leave);
        assert_eq!(bind_stop(None, 0x180, true, false, false), BindStop::Leave);
        assert_eq!(bind_stop(Some(0x1c0), 0x180, true, false, false), BindStop::Leave);
    }

    #[test]
    fn unarmed_planning_is_what_it_was() {
        // No pass pending or open: the limit is the run's own, for every cursor, depth and bind the CP could hold.
        for depth in [1, 2, 3] {
            for next_bind in [None, Some(0x100), Some(0x180), Some(0x400)] {
                assert_eq!(bind_plan_limit(0x400, 0x100, depth, false, next_bind, false), Some(0x400));
            }
        }
        // A fresh CP holds no pass: its loop never reads the pass state, and the stop at a bind has none.
        let cp = Cp::new("gpu-gfx", false);
        assert!(cp.whole.idle() && cp.whole.next_bind().is_none() && !cp.whole.open());
        assert_eq!(bind_stop(cp.whole.next_bind(), 0x180, true, false, false), BindStop::Leave);
        // The loop reads the pass state only behind `whole_live`, and plans with the limit it computed, never the bind.
        let src = include_str!("cp.rs");
        assert!(src.contains("bind_plan_limit(limit, cur, self.depth, whole_live, if whole_live { self.whole.next_bind() } else { None }"));
        assert!(src.contains("self.plan_ahead(&f, cur, plan_limit)") && src.contains("self.par_plan(&f, cur, plan_limit);"));
    }

    #[test]
    fn native_pass_pw_dispatch_marks_an_unproven_wait_at_both_widths() {
        let _packet = crate::mem::test_state::PACKET.lock();
        use super::super::native_pass::clip::stamp::{self, Past};

        crate::mem::np12_unarmed_fixture(|_, _| {
            stamp::pw::arm_fixture(251);
            for opcode in [op::WAIT_REG_MEM, op::WAIT_REG_MEM64] {
                let mut cp = Cp::new("gpu-gfx", false);
                cp.sub_index = 1;
                cp.new_submission();
                assert_eq!(cp.stamp_past(), Past::No);
                // A register wait exits without entering PastWait or reading a label.
                let _ = cp.packet::<CAPTURE_NONE, false>(opcode, 0, 0x100, 7, &|_| 0, 0x120);
                assert!(cp.past_wait.is_none());
                cp.chunk_start();
                cp.sub_index += 1;
                cp.new_submission();
                assert_ne!(cp.stamp_past(), Past::No, "opcode {opcode:#x} lost its wait");
                cp.held_run = true;
                assert_eq!(cp.stamp_past(), Past::HeldRun);
            }
            stamp::stop();
        });
    }

    #[test]
    fn native_pass_pw_parallel_wait_cannot_escape_the_worker() {
        use super::super::native_pass::clip::stamp::{self, Past};

        crate::mem::np12_unarmed_fixture(|_, _| {
            stamp::pw::arm_fixture(252);
            let mut cp = Cp::new("gpu-gfx-par0", false);
            cp.chunk_waits = Arc::from([0x100, 0x120]);
            cp.cur_packet = 0x140;
            assert_ne!(cp.stamp_past(), Past::No, "the worker has no local CP wait flag");
            cp.held_run = true;
            assert_eq!(cp.stamp_past(), Past::HeldRun);
            stamp::stop();
        });
    }

    /// The clip stamp refuses a draw looked up on a command processor that records a chunk of a held or gated run
    /// (its own name), until the next chunk starts; the main processor's past state keeps its own name.
    #[test]
    fn native_pass_clip_stamp_past_covers_held_and_gated_chunks() {
        use super::super::native_pass::clip::stamp::Past;
        crate::mem::np12_unarmed_fixture(|_, _| {
            let (writes, keys) = (Arc::new(super::super::ranges::Ranges::default()), Arc::new(HashMap::new()));
            let mut cp = Cp::new("stamp-held-fixture", false);
            assert_eq!(cp.stamp_past(), Past::No);
            cp.held_chunk_begin(writes.clone(), keys.clone());
            assert_eq!(cp.stamp_past(), Past::HeldRun);
            cp.chunk_start();
            assert_eq!(cp.stamp_past(), Past::No, "the next chunk starts clean");
            cp.gated_chunk_begin(writes, keys);
            assert_eq!(cp.stamp_past(), Past::HeldRun);
            cp.chunk_start();
            assert_eq!(cp.stamp_past(), Past::No);
            cp.settling = true;
            assert_eq!(cp.stamp_past(), Past::Wait);
        });
    }

    #[test]
    fn native_pass_c3_collect_does_not_look_up_the_packet_origin() {
        let (_, collect) = include_str!("cp.rs").split_once("    fn par_collect(&mut self) -> u64 {").unwrap();
        assert!(!collect.lines().take_while(|line| *line != "    }").any(|line| line.contains("packet_origin")),
            "an ordinary collect must use the handoff selected at run dispatch");
    }

    #[test]
    fn native_pass_c3_sh_writes_survive_split_and_export_snapshots() {
        let mut old = Cp::new("c3-old-fixture", false);
        let mut native = Cp::new("c3-native-fixture", false);
        let words = [3, 2, 9, -7i32 as u32, 0x23abb];
        let mut check = |path, encoded, fallback, expected: [Option<(u32, u32)>; 2]| {
            for (loc, value) in expected.into_iter().flatten() { old.set_reg(Space::Sh, loc, value); }
            native.apply_c3_sh(SavedDrawSh::for_member(Some(path), encoded, fallback, words).unwrap());
            let split = native.chunk_state();
            assert!(chunk_states_equal(&split, &old.chunk_state(), &[]));
            let mut adopted = Cp::new("c3-adopt-fixture", false);
            adopted.set_chunk_state(&split);
            assert!(chunk_states_equal(&adopted.chunk_state(), &old.chunk_state(), &[]));
        };
        check(DrawShPath::Cpu, (0x91 << 16) | 0x90, 0, [Some((0x90, words[3])), Some((0x91, words[4]))]);
        check(DrawShPath::Cpu, 0, 0, [None, None]);
        check(DrawShPath::Cpu, 0, 0x92, [None, Some((0x92, words[4]))]);
        check(DrawShPath::Card, (0x93 << 16) | 0x94, 0, [None, None]);
        check(DrawShPath::BaseInstance { fallback: false }, 0, 0x93, [None, None]);
        check(DrawShPath::BaseInstance { fallback: true }, 0, 0x93, [None, Some((0x93, words[4]))]);
        assert!(SavedDrawSh::for_member(None, 0, 0x97, words).is_none());
        native.repeat_ok = true;
        native.ctx_dirty = false;
        native.ps_dirty = false;
        native.same_run = 8;
        native.last_draw_progs = (1, 2, 3);
        native.close_c3_graphics();
        assert!(!native.repeat_ok && native.ctx_dirty && native.ps_dirty);
        assert_eq!((native.same_run, native.last_draw_progs), (0, (0, 0, 0)));
        assert!(chunk_states_equal(&native.chunk_state(), &old.chunk_state(), &[]));
    }

    // T8 (SPEC-C3-T8): the state a native span owns goes back to the CP, in packet order, at a split, at part end
    // and at a chunk edge. The old Cp `o` runs every packet and member action itself (gate 0); the native Cp `n`
    // watches packets (`PACKET_WALKS`) with a span open. One walk: A 0x1000, S 0x1014 (SET_SH_REG: register 9 gets 77),
    // B 0x1020, C 0x1034.
    const T8_A: u64 = 0x1000;
    const T8_S: u64 = 0x1014;
    const T8_B: u64 = 0x1020;
    const T8_C: u64 = 0x1034;
    const T8_SET_SH: u32 = 0xC001_7600;

    fn t8_pair() -> (Cp, Cp) {
        let (mut old, mut native) = (Cp::new("c3-t8-old", false), Cp::new("c3-t8-native", false));
        for cp in [&mut old, &mut native] { for (r, v) in [(7, 101), (8, 102), (9, 103)] { cp.set_reg(Space::Sh, r, v); } }
        (old, native)
    }

    fn t8_feed(cp: &mut Cp, gate: u32, at: u64, header: u32, payload: &[u32]) {
        let p = |i: u64| payload[i as usize];
        let flow = cp.oldcore_packet_body::<false>(gate, (header >> 8) & 0xff, header, at, payload.len() as u64, &p, false, 0, None);
        assert!(matches!(flow, Flow::Next));
    }

    fn t8_old(cp: &mut Cp, action: [Option<(u32, u32)>; 2]) {
        for (r, v) in action.into_iter().flatten() { cp.set_reg(Space::Sh, r, v); }
    }

    fn t8_issue(cp: &mut Cp, at: u64, action: [Option<(u32, u32)>; 2]) { cp.cur_packet = at; C3Port::apply_sh(cp, action); }

    fn t8_sh(cp: &Cp) -> [u32; 3] { [cp.regs.sh[7], cp.regs.sh[8], cp.regs.sh[9]] }

    fn t8_same(native: &Cp, old: &Cp) {
        let split = native.chunk_state();
        assert!(chunk_states_equal(&split, &old.chunk_state(), &[]));
        let mut adopted = Cp::new("c3-t8-adopt", false);
        adopted.set_chunk_state(&split);
        assert!(chunk_states_equal(&adopted.chunk_state(), &old.chunk_state(), &[]));
    }

    fn t8_sh_a() -> [Option<(u32, u32)>; 2] { sh_writes(DrawShPath::Cpu, (8 << 16) | 7, 0, [3, 1, 0, 11, 22]) }
    fn t8_sh_b(fallback: bool) -> [Option<(u32, u32)>; 2] { sh_writes(DrawShPath::BaseInstance { fallback }, 0, 9, [3, 1, 0, 33, 44]) }
    fn t8_sh_c() -> [Option<(u32, u32)>; 2] { sh_writes(DrawShPath::Cpu, (8 << 16) | 7, 0, [3, 1, 0, 55, 66]) }

    /// The record of one walk: the members at `draws`, with the state packet S after the first.
    fn t8_record(draws: &[u64], hi: u64) -> crate::gpu::native_pass::direct::span::SpanRecord {
        use crate::gpu::native_pass::direct::span::{Op, SpanRecord};
        let draw = |at| Op::Draw { at, sh: [None; 2], issued: false };
        let mut ops = vec![draw(draws[0]), Op::Packet { at: T8_S, header: T8_SET_SH, len: 1 }, Op::Reg { space: Space::Sh, index: 9, value: 77 }];
        ops.extend(draws[1..].iter().map(|&at| draw(at)));
        SpanRecord::fixture(0, hi, ops)
    }

    /// The span opens at A on `n`; A issues on both Cps, S arrives on both. A's action and S are held on `n`.
    fn t8_through_s(o: &mut Cp, n: &mut Cp, record: crate::gpu::native_pass::direct::span::SpanRecord) {
        use crate::gpu::native_pass::PACKET_WALKS as WALKS;
        n.cur_packet = T8_A;
        C3Port::open_span(n, record, T8_A);
        t8_old(o, t8_sh_a());
        t8_issue(n, T8_A, t8_sh_a());
        t8_feed(o, 0, T8_S, T8_SET_SH, &[9, 77]);
        t8_feed(n, WALKS, T8_S, T8_SET_SH, &[9, 77]);
    }

    /// The part ends: hand-back, then the close. The CP's draw flags are as the close leaves them.
    fn t8_end(n: &mut Cp) -> crate::gpu::native_pass::direct::part::HandBack {
        n.repeat_ok = true;
        n.ctx_dirty = false;
        n.ps_dirty = false;
        n.same_run = 8;
        n.last_draw_progs = (1, 2, 3);
        let back = C3Port::hand_back(n, true);
        C3Port::close_graphics(n);
        assert!(!n.repeat_ok && n.ctx_dirty && n.ps_dirty);
        assert_eq!((n.same_run, n.last_draw_progs), (0, (0, 0, 0)));
        back
    }

    #[test]
    fn native_pass_c3_t8_owned_state_hands_back_in_order() {
        // (`fallback: false` is the variant: B's action writes nothing.)
        for fallback in [true, false] {
            let (mut o, mut n) = t8_pair();
            n.cur_packet = T8_A;
            C3Port::open_span(&mut n, t8_record(&[T8_A, T8_B], T8_B), T8_A);
            assert_eq!((n.native_span.lo, n.native_span.hi), (0x1014, 0x1020));
            t8_old(&mut o, t8_sh_a());
            t8_issue(&mut n, T8_A, t8_sh_a());
            assert_eq!(t8_sh(&n), [101, 102, 103], "A is held");
            assert_eq!(t8_sh(&o), [11, 22, 103]);
            t8_feed(&mut o, 0, T8_S, T8_SET_SH, &[9, 77]);
            t8_feed(&mut n, crate::gpu::native_pass::PACKET_WALKS, T8_S, T8_SET_SH, &[9, 77]);
            assert_eq!(t8_sh(&o), [11, 22, 77]);
            assert_eq!(t8_sh(&n), [101, 102, 103], "S is skipped and kept");
            assert_eq!(n.native_span.cursor(), 3);
            // The split at B: what the record holds goes back, the span stays open.
            let back = C3Port::hand_back(&mut n, false);
            assert_eq!((back.writes, back.packets), (3, 1), "fallback {fallback}: split hand-back");
            assert!(back.record.is_none());
            assert_eq!(n.native_span.hi, 0x1020);
            t8_same(&n, &o);
            // B issues; its action is held again.
            t8_old(&mut o, t8_sh_b(fallback));
            t8_issue(&mut n, T8_B, t8_sh_b(fallback));
            assert_eq!(t8_sh(&n), [11, 22, 77]);
            // The part ends.
            let back = t8_end(&mut n);
            assert_eq!((back.writes, back.packets), (u64::from(fallback), 0), "fallback {fallback}: end hand-back");
            let counts = back.record.expect("the record returns at the end").take_counts();
            assert_eq!((counts.packets_owned, counts.writes_owned, counts.sh_slots), (1, 1, 2));
            assert_eq!((counts.old_state_in_covered, counts.old_core_in_covered, counts.differs_at_skip), (0, 0, 0));
            assert_eq!(n.native_span.hi, 0);
            let want = if fallback { [11, 22, 44] } else { [11, 22, 77] };
            assert_eq!((t8_sh(&n), t8_sh(&o)), (want, want));
            t8_same(&n, &o);
            // Nothing is left to give back.
            let back = C3Port::hand_back(&mut n, true);
            assert_eq!((back.writes, back.packets), (0, 0));
            assert!(back.record.is_none());
            // C is fault-skipped: no call, and the states still agree.
            t8_same(&n, &o);
        }
    }

    #[test]
    fn native_pass_c3_t8_differs_hands_back_first() {
        use crate::gpu::native_pass::PACKET_WALKS as WALKS;
        // X (SET_SH_REG [8, 55]) is not in the record: it sits where B would be, and B moves to 0x102C.
        const X: u64 = 0x1020;
        let (mut o, mut n) = t8_pair();
        t8_through_s(&mut o, &mut n, t8_record(&[T8_A, 0x102C], 0x102C));
        t8_feed(&mut o, 0, X, T8_SET_SH, &[8, 55]);
        t8_feed(&mut n, WALKS, X, T8_SET_SH, &[8, 55]);
        assert!(n.native_span.broken);
        assert_eq!(n.native_span.hi, 0x102C, "the classifier saw X: the range stays open");
        // The held writes went back before X ran: X's 55 wins register 8.
        assert_eq!((t8_sh(&n), t8_sh(&o)), ([11, 55, 77], [11, 55, 77]));
        // The part ends at its next member.
        let back = t8_end(&mut n);
        let counts = back.record.expect("the record returns at the end").take_counts();
        assert_eq!((counts.packets_owned, counts.old_state_in_covered, counts.old_core_in_covered, counts.differs_at_skip), (1, 1, 0, 1));
        assert_eq!(counts.first_old, Some((op::SET_SH_REG, X)));
        // B is old on both.
        t8_old(&mut o, t8_sh_b(true));
        t8_old(&mut n, t8_sh_b(true));
        assert_eq!((t8_sh(&n), t8_sh(&o)), ([11, 55, 44], [11, 55, 44]));
        t8_same(&n, &o);
    }

    #[test]
    fn native_pass_c3_t8_early_close_hands_back_before_old_member() {
        // The walk holds C as well; B has issued. (A: held, S: owned, B: held.)
        let issue_b = |o: &mut Cp, n: &mut Cp| {
            t8_old(o, t8_sh_b(true));
            t8_issue(n, T8_B, t8_sh_b(true));
        };
        let (mut o, mut n) = t8_pair();
        t8_through_s(&mut o, &mut n, t8_record(&[T8_A, T8_B, T8_C], T8_C));
        issue_b(&mut o, &mut n);
        // C's recheck fails, so the part ends before it: everything issued goes back, C's slot does not.
        let back = t8_end(&mut n);
        assert_eq!((back.writes, back.packets), (4, 1));
        assert_eq!(back.record.expect("the record returns at the end").take_counts().sh_slots, 2);
        assert_eq!((t8_sh(&n), t8_sh(&o)), ([11, 22, 44], [11, 22, 44]));
        // C is old on both.
        t8_old(&mut o, t8_sh_c());
        t8_old(&mut n, t8_sh_c());
        assert_eq!((t8_sh(&n), t8_sh(&o)), ([55, 66, 44], [55, 66, 44]));
        t8_same(&n, &o);

        // A fault-skipped C: the skip hands back what is held and leaves the span open.
        let (mut o, mut n) = t8_pair();
        t8_through_s(&mut o, &mut n, t8_record(&[T8_A, T8_B, T8_C], T8_C));
        issue_b(&mut o, &mut n);
        let back = C3Port::hand_back(&mut n, false);
        assert_eq!((back.writes, back.packets), (4, 1));
        assert!(back.record.is_none());
        assert_eq!(t8_sh(&n), [11, 22, 44]);
        t8_same(&n, &o);
        let back = t8_end(&mut n);
        assert_eq!((back.writes, back.packets), (0, 0));
        assert!(back.record.is_some());
    }

    #[test]
    fn native_pass_c3_t8_chunk_edges_hand_back() {
        use crate::gpu::native_pass::direct::span::{take_spare, take_stray};
        let _ = take_stray();
        let _ = take_spare();
        // (a) A chunk ends with the span open: what it holds goes back.
        let (mut o, mut n) = t8_pair();
        t8_through_s(&mut o, &mut n, t8_record(&[T8_A, T8_B], T8_B));
        assert_eq!(t8_sh(&n), [101, 102, 103]);
        n.span_chunk_end();
        assert_eq!(n.native_span.hi, 0);
        assert_eq!((t8_sh(&n), t8_sh(&o)), ([11, 22, 77], [11, 22, 77]));
        t8_same(&n, &o);
        // (It is counted as a late hand-back: A's two writes and S's one, from one owned packet.)
        let stray = take_stray();
        assert_eq!((stray.late, stray.dropped, stray.writes, stray.counts.packets_owned, stray.counts.sh_slots), (1, 0, 3, 1, 1));
        // (Its record is kept, cleared, for the recorder's next part: the late close does not drop the Vec.)
        assert!(take_spare().is_some_and(|record| record.room() >= 3 && !record.staged()));

        // (b) A state is adopted over an open span: the span's writes are given back first, then the copy wins.
        let (mut o, mut n) = t8_pair();
        n.cur_packet = T8_A;
        C3Port::open_span(&mut n, t8_record(&[T8_A, T8_B], T8_B), T8_A);
        t8_old(&mut o, t8_sh_a());
        t8_issue(&mut n, T8_A, t8_sh_a());
        n.set_chunk_state(&o.chunk_state());
        assert_eq!(n.native_span.hi, 0);
        t8_same(&n, &o);
        let stray = take_stray();
        assert_eq!((stray.late, stray.dropped, stray.writes, stray.counts.sh_slots), (0, 1, 2, 1));
        assert!(take_spare().is_some_and(|record| record.room() >= 3 && !record.staged()));
        // With no span open, a chunk end and an adopted state count nothing.
        n.span_chunk_end();
        n.set_chunk_state(&o.chunk_state());
        assert_eq!(take_stray(), Default::default());
    }

    /// A packet through the old core's body, as the packet loop hands it over.
    fn feed(cp: &mut Cp, gate: u32, at: u64, code: u32, payload: &[u32]) -> Flow {
        let h = 3 << 30 | (payload.len() as u32 - 1) << 16 | code << 8;
        cp.oldcore_packet_body::<false>(gate, code, h, at, payload.len() as u64, &|i| payload[i as usize], false, 0, None)
    }

    /// The state packets of a part's span, one after another from 0x1014: SH 0x90, INDEX_BASE, context 0x205.
    const SPAN_STATE: [(u64, u32, &[u32]); 3] = [
        (0x1014, op::SET_SH_REG, &[0x90, 7]), (0x1020, op::INDEX_BASE, &[0x2000, 0x10]), (0x102C, op::SET_CONTEXT_REG, &[0x205, 4]),
    ];

    fn span_record() -> crate::gpu::native_pass::direct::span::SpanRecord {
        use crate::gpu::native_pass::direct::span::{Op, SpanRecord};
        let header = |code: u32| 3 << 30 | 1 << 16 | code << 8;
        let mut record = SpanRecord::fixture(0x1014, 0x1038, vec![
            Op::Draw { at: 0x1000, sh: [None; 2], issued: false },
            Op::Packet { at: 0x1014, header: header(op::SET_SH_REG), len: 1 }, Op::Reg { space: Space::Sh, index: 0x90, value: 7 },
            Op::Packet { at: 0x1020, header: header(op::INDEX_BASE), len: 1 }, Op::IndexBase(0x10_0000_2000),
            Op::Packet { at: 0x102C, header: header(op::SET_CONTEXT_REG), len: 1 }, Op::Reg { space: Space::Ctx, index: 0x205, value: 4 },
            Op::Draw { at: 0x1038, sh: [None; 2], issued: false },
        ]);
        assert!(record.open(0x1000));
        record
    }

    /// With C2-W unarmed (no PACKET_WALKS), and armed with no span open, no packet is skipped: the old core
    /// executes every state packet exactly as an old-only core does.
    #[test]
    fn c3_span_unarmed_and_legacy_never_skip() {
        let stream: [(u64, u32, &[u32]); 5] = [SPAN_STATE[0], SPAN_STATE[1], SPAN_STATE[2],
            (0x1038, op::NUM_INSTANCES, &[3]), (0x103C, op::SET_BASE, &[0, 0x5000, 0])];
        let mut old = Cp::new("span-old-fixture", false);
        for &(at, code, payload) in &stream { feed(&mut old, 0, at, code, payload); }
        assert_eq!(old.reg(Space::Sh, 0x90), 7);
        for (gate, open) in [(0, true), (crate::gpu::native_pass::PACKET_WALKS, false)] {
            let mut cp = Cp::new("span-fixture", false);
            // (Unwatched, a record in the field is still never asked.)
            if open { cp.native_span = span_record(); }
            for &(at, code, payload) in &stream { assert!(matches!(feed(&mut cp, gate, at, code, payload), Flow::Next)); }
            assert!(chunk_states_equal(&cp.chunk_state(), &old.chunk_state(), &[]), "gate {gate:#x}");
            let counts = cp.native_span.take_counts();
            assert_eq!((counts.packets_owned, counts.old_state_in_covered, counts.old_core_in_covered), (0, 0, 0), "nothing is counted");
        }
        // Armed with a span open, a packet outside its range runs old: before `lo` and from `hi` on.
        let mut cp = Cp::new("span-range-fixture", false);
        cp.native_span = span_record();
        for &(at, code, payload) in &[(0x1008u64, op::SET_SH_REG, &[0x90u32, 7][..]), (0x1038, op::SET_SH_REG, &[0x91, 8][..]), (0x2000, op::NUM_INSTANCES, &[3][..])] {
            feed(&mut cp, crate::gpu::native_pass::PACKET_WALKS, at, code, payload);
        }
        assert_eq!((cp.reg(Space::Sh, 0x90), cp.reg(Space::Sh, 0x91), cp.num_instances()), (7, 8, 3));
        assert_eq!(cp.native_span.take_counts().packets_owned, 0);
    }

    /// Inside an open span the old core skips the part's state packets and holds their writes, in order,
    /// with the SH slots of issued members; the registers wait for hand-back. A packet the record does not
    /// expect, and everything after it, runs old, counted as old-core state.
    #[test]
    fn c3_span_skip_holds_old_state_until_hand_back() {
        use crate::gpu::native_pass::PACKET_WALKS as WALKS;
        use crate::gpu::native_pass::direct::span::Op;
        let mut cp = Cp::new("span-skip-fixture", false);
        cp.native_span = span_record();
        // The first member issues: its SH action is the record's, not the CP's.
        cp.cur_packet = 0x1000;
        C3Port::apply_sh(&mut cp, [Some((0x91, 5)), None]);
        assert_eq!(cp.reg(Space::Sh, 0x91), 0);
        for &(at, code, payload) in &SPAN_STATE { assert!(matches!(feed(&mut cp, WALKS, at, code, payload), Flow::Next)); }
        // Nothing reached the CP.
        let untouched = Cp::new("span-untouched", false);
        assert!(chunk_states_equal(&cp.chunk_state(), &untouched.chunk_state(), &[]));
        assert_eq!((cp.reg(Space::Sh, 0x90), cp.reg(Space::Ctx, 0x205), cp.index_base), (0, 0, 0));
        // What hand-back gives the CP, in order: the issued SH action and the three packets' writes.
        let given: Vec<_> = cp.native_span.unapplied().iter().filter_map(|op| match *op {
            Op::Draw { sh, issued: true, .. } => Some(format!("sh {sh:?}")),
            Op::Reg { space, index, value } => Some(format!("{space:?} {index:#x}={value}")),
            Op::IndexBase(base) => Some(format!("index_base {base:#x}")),
            _ => None,
        }).collect();
        assert_eq!(given, ["sh [Some((145, 5)), None]", "Sh 0x90=7", "index_base 0x1000002000", "Ctx 0x205=4"]);
        // A packet that is not state is the old core's: counted as an old-core command, never skipped.
        feed(&mut cp, WALKS, 0x1030, op::PFP_SYNC_ME, &[0]);
        feed(&mut cp, WALKS, 0x1034, op::NOP, &[1]);
        let counts = cp.native_span.take_counts();
        assert_eq!((counts.packets_owned, counts.writes_owned, counts.sh_slots, counts.old_state_in_covered, counts.old_core_in_covered), (3, 3, 1, 0, 1));
        assert_eq!(counts.first_old, Some((op::PFP_SYNC_ME, 0x1030)));
        assert!(!C3Port::span_broken(&mut cp));

        // A packet that is not the one expected: it runs old, in order, and so does every state packet after it.
        let mut cp = Cp::new("span-differs-fixture", false);
        cp.native_span = span_record();
        feed(&mut cp, WALKS, 0x1014, op::SET_SH_REG, &[0x90, 7, 8]);
        assert!(C3Port::span_broken(&mut cp));
        assert_eq!((cp.reg(Space::Sh, 0x90), cp.reg(Space::Sh, 0x91)), (7, 8));
        feed(&mut cp, WALKS, 0x1020, op::INDEX_BASE, &[0x2000, 0x10]);
        assert_eq!(cp.index_base, 0x10_0000_2000);
        let counts = cp.native_span.take_counts();
        assert_eq!((counts.packets_owned, counts.old_state_in_covered, counts.differs_at_skip), (0, 2, 1));
        assert_eq!(counts.first_old, Some((op::SET_SH_REG, 0x1014)));
        // A broken span takes no SH action from the part.
        cp.cur_packet = 0x1038;
        C3Port::apply_sh(&mut cp, [Some((0x92, 9)), None]);
        assert_eq!(cp.reg(Space::Sh, 0x92), 9);
    }

    /// D1: what the old core runs inside the open range is counted by class, and the first one is named. The
    /// classifier runs on the skip's false path, in the same line that skips; a packet outside `[lo, hi)` is not asked.
    #[test]
    fn c3_span_classifier_counts_what_the_old_core_runs_inside_the_range() {
        use crate::gpu::native_pass::PACKET_WALKS as WALKS;
        let mut cp = Cp::new("span-classify-fixture", false);
        cp.native_span = span_record();
        // A plain NOP and a member's DRAW are not counted; an unowned state packet, a clear and a pair load are state.
        feed(&mut cp, WALKS, 0x1030, op::NOP, &[1]);
        feed(&mut cp, WALKS, 0x1031, op::LOAD_SH_REG_INDEX, &[0, 0, 0]);
        let counts = cp.native_span.take_counts();
        assert_eq!((counts.old_state_in_covered, counts.old_core_in_covered, counts.first_old), (1, 0, Some((op::LOAD_SH_REG_INDEX, 0x1031))));
        feed(&mut cp, WALKS, 0x1032, op::CLEAR_STATE, &[0]);
        feed(&mut cp, WALKS, 0x1033, op::PFP_SYNC_ME, &[0]);
        // A private NOP is the old core's command: the call sees it through the skip line's `private` flag.
        let private = 3 << 30 | 2 << 16 | op::NOP << 8;
        cp.native_span_old(0x1034, private, true);
        cp.native_span_old(0x1035, private, false);
        let counts = cp.native_span.take_counts();
        assert_eq!((counts.old_state_in_covered, counts.old_core_in_covered, counts.first_old), (1, 2, Some((op::CLEAR_STATE, 0x1032))));
        // From `hi` on, and before `lo`, the line never asks.
        feed(&mut cp, WALKS, 0x1038, op::CLEAR_STATE, &[0]);
        feed(&mut cp, WALKS, 0x1008, op::PFP_SYNC_ME, &[0]);
        // A DRAW in range that took the old route counts; a split whose helper starts inside the range counts.
        cp.native_span.note_old_draw(0x1020);
        cp.native_span.note_split(0x1030);
        let counts = cp.native_span.take_counts();
        assert_eq!((counts.old_state_in_covered, counts.old_core_in_covered, counts.helper_in_covered), (0, 1, 1));
        // Unwatched: the line is not taken, so nothing is counted.
        feed(&mut cp, 0, 0x1030, op::PFP_SYNC_ME, &[0]);
        assert_eq!(cp.native_span.take_counts(), Default::default());
        // A shrink ends the range at the last member that stays.
        C3Port::bound_span(&mut cp, 0x1020);
        feed(&mut cp, WALKS, 0x1030, op::PFP_SYNC_ME, &[0]);
        assert_eq!(cp.native_span.take_counts().old_core_in_covered, 0);
    }

    /// Each path of the old indirect DRAW arm's SH decision, from sealed data: the action it saves,
    /// applied to a Cp, leaves the SH registers, split snapshot and export snapshot the old arm leaves.
    #[test]
    fn native_pass_c3_sh_action_matches_old_arm() {
        use crate::gpu::native_pass::direct::part::{ProgramFacts, ShMember, ShStop, sh_decide};
        use crate::gpu::resident::MIRROR_BASE;
        let words = [4, 2, 3, -7i32 as u32, 0x23abb];
        let on = ShGlobals { card_path: true, core2_ind: true, cpu_args_tune: true, fe2_on: true, exec_enabled: true, draw_parameters: true, ..Default::default() };
        let off = ShGlobals { card_path: false, ..on };
        let facts = |cpu_args, uses_base_word| ProgramFacts { cpu_args, uses_base_word };
        let member = |inst_loc, bits, count, index_base| ShMember { record: words, rec_addr: MIRROR_BASE + 0x1000, index: (index_base, count, bits), inst_loc };
        let (mirror, outside) = (MIRROR_BASE + 0x2000, 0x1000);
        type Decided = Result<[Option<(u32, u32)>; 2], ShStop>;
        let cases: Vec<(&str, ShGlobals, ProgramFacts, ShMember, Decided)> = vec![
            ("card", on, facts(Some(false), None), member(0x90, 16, 100, mirror), Ok([None, None])),
            ("card, program unknown", on, ProgramFacts::UNKNOWN, member(0x90, 16, 100, mirror), Err(ShStop::Unknown)),
            ("card refused by a cpu-args program: the CPU writes", on, facts(Some(true), None), member(0x90, 16, 100, mirror), Ok([None, Some((0x90, words[4]))])),
            ("a recorder stops on a refused card draw", ShGlobals { core2_rec: true, ..on }, facts(Some(true), None), member(0x90, 16, 100, mirror), Err(ShStop::Unknown)),
            ("base instance, no fallback", off, facts(Some(false), Some(false)), member(0x90, 16, 100, mirror), Ok([None, None])),
            ("base instance, fallback", off, facts(Some(false), Some(true)), member(0x90, 16, 100, mirror), Err(ShStop::Unknown)),
            ("base instance, word use unknown", off, facts(Some(false), None), member(0x90, 16, 100, mirror), Err(ShStop::Unknown)),
            ("cpu, base tune off", ShGlobals { cpu_args_tune: false, ..off }, ProgramFacts::UNKNOWN, member(0x91, 16, 100, mirror), Ok([None, Some((0x91, words[4]))])),
            ("cpu, no instance location", ShGlobals { cpu_args_tune: false, ..off }, ProgramFacts::UNKNOWN, member(0, 16, 100, mirror), Ok([None, None])),
            ("cpu, location out of range", off, ProgramFacts::UNKNOWN, member(0xb0, 16, 100, mirror), Ok([None, Some((0xb0, words[4]))])),
            ("cpu, capturing", ShGlobals { capturing: true, ..on }, ProgramFacts::UNKNOWN, member(0x90, 16, 100, mirror), Ok([None, Some((0x90, words[4]))])),
            ("cpu, index outside the mirror", on, facts(Some(false), Some(false)), member(0x90, 16, 100, outside), Ok([None, None])),
            ("8-bit index", off, ProgramFacts::UNKNOWN, member(0x90, 8, 100, mirror), Err(ShStop::IndexBounds)),
            ("past the buffer", off, ProgramFacts::UNKNOWN, member(0x90, 16, 6, mirror), Err(ShStop::IndexBounds)),
        ];
        let mut old = Cp::new("c3-old-arm-fixture", false);
        let mut native = Cp::new("c3-native-arm-fixture", false);
        for (name, globals, facts, member, expected) in cases {
            let decided = sh_decide(&globals, facts, &member);
            assert_eq!(decided, expected, "{name}");
            let Ok(action) = decided else { continue };
            // The old arm writes the location registers its CPU path names, nothing else.
            for (location, value) in action.into_iter().flatten() { old.set_reg(Space::Sh, location, value); }
            native.apply_c3_sh(SavedDrawSh(action));
            let split = native.chunk_state();
            assert!(chunk_states_equal(&split, &old.chunk_state(), &[]), "{name}");
            let mut adopted = Cp::new("c3-adopt-arm-fixture", false);
            adopted.set_chunk_state(&split);
            assert!(chunk_states_equal(&adopted.chunk_state(), &old.chunk_state(), &[]), "{name}");
        }
    }

    /// The saved-frame tool's registers: what the old core holds reaches a native reader through the file, equal.
    #[test]
    fn reg_seed_reaches_a_native_reader_through_the_file() {
        use crate::gpu::native_frame::{savefmt, LabelBook, Reader, SparseHost};
        let mut cp = Cp::new("reg-seed-fixture", false);
        for i in 0..CTX_DWORDS as u32 {
            cp.set_reg(Space::Ctx, i, i.wrapping_mul(2654435761));
        }
        for i in 0..SH_DWORDS as u32 {
            cp.set_reg(Space::Sh, i, i + 7);
        }
        for i in 0..UC_DWORDS as u32 {
            cp.set_reg(Space::Uc, i, !i);
        }
        cp.index_base = 0x4_0030_0000;
        cp.index_count = 123;
        cp.num_instances = 5;
        cp.draw_indirect_base = 0x4_0040_0000;
        cp.dispatch_indirect_base = 0x4_0050_0000;
        // One pushed context file kept short (the old core may keep it trimmed): the words above are zero.
        cp.ctx_stack.push(ContextState { words: vec![9; 100], valid: Vec::new() });
        cp.ctx_stack.push(ContextState { words: vec![8; CTX_DWORDS], valid: Vec::new() });
        cp.pred = Some(Pred { op: 2, cond: 1, hint: 1, cont: 0, addr: 0x4_0060_0000, count: 4, has_count: true });
        let seed = cp.reg_seed();
        assert_eq!((seed.ctx.len(), seed.sh.len(), seed.uc.len()), (CTX_DWORDS, SH_DWORDS, UC_DWORDS), "the full arrays, not a high-water trim");
        assert_eq!(seed.stack.len(), 2);
        assert!(seed.stack[0][..100].iter().all(|&w| w == 9) && seed.stack[0][100..].iter().all(|&w| w == 0));
        let back = savefmt::decode_regs(&savefmt::encode_regs(&[(crate::gpu::GFX, seed.clone())])).unwrap();
        assert_eq!(back, vec![(crate::gpu::GFX, seed.clone())]);
        let host = Arc::new(SparseHost::new());
        let mut r = Reader::new("gfx", crate::gpu::GFX, false, host, Arc::new(LabelBook::default()));
        r.seed(&back[0].1);
        assert!(r.regs.ctx == cp.regs.ctx && r.regs.sh == cp.regs.sh && r.regs.uc == cp.regs.uc);
        let s = r.state();
        assert_eq!((s.ctx, s.sh, s.uc), (seed.ctx.clone(), seed.sh.clone(), seed.uc.clone()));
        assert_eq!(s.stack, seed.stack);
        assert_eq!((s.index_base, s.index_count, s.num_instances, s.draw_indirect_base, s.dispatch_indirect_base), (0x4_0030_0000, 123, 5, 0x4_0040_0000, 0x4_0050_0000));
        assert_eq!(s.pred.map(|p| p.op), Some(2));
    }

    /// The native decision and the old arm's live predicates are one source: on a Cp, for every
    /// location and index state, the decision from sealed data equals what the old arm's own
    /// predicates give when read live.
    #[test]
    fn native_pass_c3_sh_decision_agrees_with_the_live_predicates() {
        use crate::gpu::native_pass::direct::part::{ProgramFacts, ShMember, ShStop, sh_decide, sh_writes};
        use crate::gpu::resident::MIRROR_BASE;
        let words = [4, 2, 3, -7i32 as u32, 0x23abb];
        let mut cp = Cp::new("c3-live-predicates-fixture", false);
        cp.index_base = MIRROR_BASE + 0x2000;
        for (index_type, index_count) in [(0, 100), (1, 100), (2, 100), (0, 6), (1, 0)] {
            cp.set_reg(Space::Uc, crate::hle::libs::agc_cmd::REG_VGT_INDEX_TYPE, index_type);
            cp.index_count = index_count;
            for inst_loc in [0, 0x8c, 0x90, 0xab, 0xac] {
                let member = ShMember { record: words, rec_addr: MIRROR_BASE + 0x1000,
                    index: (cp.index_base, index_count, 8 * cp.index_size().unwrap_or(1)), inst_loc };
                let program = crate::gpu::shaders::cpu_args_program(crate::gpu::shaders::ngg_addr(&cp));
                let globals = C3Port::sh_globals(&mut cp);
                let decided = sh_decide(&globals, ProgramFacts { cpu_args: Some(program), uses_base_word: Some(false) }, &member);
                let live = if cp.ind_card_check(true, 0, inst_loc, member.rec_addr, 20).is_ok() {
                    Ok([None, None])
                } else if cp.core2_rec && globals.core2_ind {
                    Err(ShStop::Unknown)
                } else if cp.index_args_past(&words) || cp.index_size().is_none() {
                    Err(ShStop::IndexBounds)
                } else if cp.cpu_args_base_ok(0, inst_loc) {
                    Ok([None, None])
                } else {
                    Ok(sh_writes(DrawShPath::Cpu, 0, inst_loc, words))
                };
                assert_eq!(decided, live, "index type {index_type} count {index_count} location {inst_loc:#x}");
            }
        }
    }

    #[test]
    fn native_pass_c3_issue_records_through_cmd_and_keeps_last_draw_end() {
        let (_, rest) = include_str!("exec.rs").split_once("    pub(super) fn issue_c3_indexed(").unwrap();
        let body = rest.lines().take_while(|line| *line != "    }").collect::<Vec<_>>().join("\n");
        assert!(body.contains("record(self.cmd())"), "the native issue must take its command buffer through cmd()");
        assert!(!body.contains("last_draw_end"), "the native issue must leave last_draw_end as the old draw left it");
        let (_, rest) = include_str!("exec.rs").split_once("    pub(super) fn invalidate_c3_graphics(").unwrap();
        let body = rest.lines().take_while(|line| *line != "    }").collect::<Vec<_>>().join("\n");
        assert!(!body.contains("self.cmd()") && !body.contains("cmd_uses"), "the close records no command");
    }

    #[test]
    fn a7_indexed_draw_checks_capture_only_on_the_armed_path() {
        for opcode in [op::DRAW_INDEX_2, op::DRAW_INDEX_OFFSET_2, op::DRAW_INDEX_INDIRECT] {
            assert!(!Cp::a7_indexed_draw::<false>(opcode, || panic!("unarmed loop read A7 state")));
            assert!(Cp::a7_indexed_draw::<true>(opcode, || true));
            assert!(!Cp::a7_indexed_draw::<true>(opcode, || false));
        }
        assert!(!Cp::a7_indexed_draw::<true>(op::DRAW_INDEX_AUTO, || panic!("untracked opcode read A7 state")));
    }

    /// `tune cp_phases`: a run left serial goes to the bucket of the packet its scan ended at
    /// (`PlanScan::why`), runs of 32 commands or more to their own.
    #[test]
    fn cp_phases_serial_why_buckets() {
        assert_eq!(serial_why(0x207, 3), 1);
        assert_eq!(serial_why(0x210, 3), 2);
        assert_eq!(serial_why(0x200 + 0x15, 3), 3);
        assert_eq!(serial_why(RUN_END_INDIRECT, 3), 3);
        assert_eq!(serial_why(op::WAIT_REG_MEM as usize, 3), 4);
        assert_eq!(serial_why(op::RELEASE_MEM as usize, 3), 5);
        assert_eq!(serial_why(0x100 + pop::CONTEXT_STATE as usize, 3), 6);
        assert_eq!(serial_why(0x100 + pop::FLIP as usize, 3), 7);
        assert_eq!(serial_why(0x130, 3), 8);
        assert_eq!(serial_why(0x207, 40), 9);
    }

    /// `tune run_events`: each level crosses its partial flushes and cache events only;
    /// events with an address, and those that write memory, end a run at every level.
    #[test]
    fn run_events_cross_only_gpu_ordering_events() {
        // (dw0: event type | event index << 8.)
        let cs = 0x07 | 4 << 8;
        let ps = 0x10 | 4 << 8;
        let cb = 0x2E;
        assert_eq!(run_event_kind_at(0, 1, cs), None);
        assert_eq!(run_event_kind_at(1, 1, cs), Some(0));
        assert_eq!(run_event_kind_at(1, 1, ps), None);
        assert_eq!(run_event_kind_at(2, 1, ps), Some(2));
        assert_eq!(run_event_kind_at(2, 1, cb), None);
        assert_eq!(run_event_kind_at(3, 1, cb), Some(7));
        // With an address (three payload dwords).
        assert_eq!(run_event_kind_at(3, 3, cs), None);
        // ZPASS_DONE, SAMPLE_PIPELINESTAT, CACHE_FLUSH_TS, CACHE_FLUSH_AND_INV_TS, BOTTOM_OF_PIPE_TS,
        // CS_DONE, PS_DONE.
        for t in [0x15u32, 0x1E, 0x04, 0x14, 0x28, 0x2F, 0x30] {
            assert_eq!(run_event_kind_at(3, 1, t), None, "event {t:#x}");
        }
    }

    /// `tune run_events`: a run part's GPU writes are known once (a later publication, the main
    /// command processor's after a chunk that ran to its end and published its own, is ignored);
    /// a part not published, or past the run's parts, is not known.
    #[test]
    fn run_events_part_writes_known_once() {
        use super::super::{par::RunWrites, ranges::Ranges};
        let reg = RunWrites::new(3, 0x100);
        assert!(reg.part(1).is_none());
        let mut w = Ranges::new();
        w.insert(0x1000, 0x100);
        reg.publish(1, w);
        reg.publish(1, Ranges::new());
        assert!(reg.part(1).is_some_and(|w| w.overlaps(0x10f8, 8) && !w.overlaps(0x1100, 8)));
        assert!(reg.part(0).is_none() && reg.part(2).is_none());
        reg.publish(7, Ranges::new());
        assert!(reg.part(7).is_none());
    }

    fn history(addr: u64, values: &[u64]) {
        let mut g = LABEL_WRITES.lock();
        let h = g.get_or_insert_with(HashMap::new).entry(addr).or_default();
        h.clear();
        h.extend(values.iter().map(|&v| (Instant::now(), v)));
    }

    /// Equality waits on frame counters that moved on pass; waits on flags,
    /// on values not yet reached and on counters that jump do not.
    #[test]
    fn counter_passed_rule() {
        let m = 0xFFFF_FFFF;
        history(0x1000, &[0x7fe, 0x7ff, 0x800, 0x801, 0x802, 0x803, 0x804, 0x805]);
        assert!(counter_passed(0x1000, false, 3, m, 0x801, false));
        assert!(!counter_passed(0x1000, false, 3, m, 0x804, false), "one step behind may still come");
        assert!(!counter_passed(0x1000, false, 3, m, 0x806, false), "not reached yet");
        assert!(!counter_passed(0x1000, false, 2, m, 0x801, false), "only equality waits");
        // Counting by 2 (run 20261011-105452: 0x82c 0x82e 0x830 0x832).
        history(0x1008, &[0x82c, 0x82e, 0x830, 0x832, 0x834]);
        assert!(counter_passed(0x1008, false, 3, m, 0x82e, false));
        assert!(!counter_passed(0x1008, false, 3, m, 0x832, false));
        // The waited value before the recorded window.
        history(0x1010, &[0x802, 0x803, 0x803, 0x804, 0x805]);
        assert!(counter_passed(0x1010, false, 3, m, 0x801, false));
        assert!(!counter_passed(0x1010, false, 3, m, 0x700, false), "too far behind the window");
        // A flag (0 -> 1 -> 0) is not a counter.
        history(0x1018, &[0, 1, 0, 1]);
        assert!(!counter_passed(0x1018, false, 3, m, 0, false));
        // A counter that was reset is not trusted, while the reset is in the window (for the
        // values after it too).
        history(0x1020, &[0x10, 0x11, 0x0, 0x1, 0x2, 0x3]);
        assert!(!counter_passed(0x1020, false, 3, m, 0x11, false));
        assert!(!counter_passed(0x1020, false, 3, m, 0x1, false));
        // A ring (values counted modulo 4) is no counter: a queue waiting at 2 for its next 1 is
        // not passed at 3 (the review of 2026-11-24).
        history(0x1030, &[0, 1, 2, 3, 0, 1, 2, 3]);
        assert!(!counter_passed(0x1030, false, 3, m, 1, false));
        // A counter reset (at a load, say) is trusted again once it has counted 8 steps.
        history(0x1038, &[0x10, 0x11, 0x0, 0x1, 0x2, 0x3, 0x4, 0x5, 0x6, 0x7, 0x8, 0x9]);
        assert!(counter_passed(0x1038, false, 3, m, 0x2, false));
        assert!(!counter_passed(0x1038, false, 3, m, 0x11, false), "before the reset");
        // A queue that reaches its wait one step late is not passed then, but once the counter
        // moves on again, which the wait's polling now checks (2026-11-24: acb0x48 waited for
        // 0xa20 while the counter went on to 0xa84, and every queue stopped).
        history(0x1028, &[0xa1c, 0xa1e, 0xa20, 0xa22]);
        assert!(!counter_passed(0x1028, false, 3, m, 0xa20, false), "one step on: may still be a flag");
        history(0x1028, &[0xa1c, 0xa1e, 0xa20, 0xa22, 0xa24]);
        assert!(counter_passed(0x1028, false, 3, m, 0xa20, false));
        // One step on passes only a stalled wait, when the waited value was written and the whole
        // window is one run of 8 steps or more (2026-11-26 -060518: the wait for 0x140e at 0x1410,
        // counting by 2 over 12 writes).
        history(0x1040, &[0x13fa, 0x13fc, 0x13fe, 0x1400, 0x1402, 0x1404, 0x1406, 0x1408, 0x140a, 0x140c, 0x140e, 0x1410]);
        assert!(!counter_passed(0x1040, false, 3, m, 0x140e, false), "one step on: only once stalled");
        assert!(counter_passed(0x1040, false, 3, m, 0x140e, true));
        assert!(!counter_passed(0x1040, false, 3, m, 0x1410, true), "the value now");
        assert!(!counter_passed(0x1040, false, 3, m, 0x1412, true), "not reached yet");
        // Not after a break in the window, stalled or not (a label reset each cycle: a waiter of
        // the next cycle must not pass at this cycle's next value; the review of 2026-11-26).
        history(0x1048, &[0x10, 0x11, 0x0, 0x2, 0x4, 0x6, 0x8, 0xa, 0xc, 0xe, 0x10, 0x12]);
        assert!(!counter_passed(0x1048, false, 3, m, 0x10, true), "one step on after a reset");
        assert!(counter_passed(0x1048, false, 3, m, 0xe, true), "two steps on, as before");
    }

    #[test]
    fn register_snapshots_hold_the_written_part() {
        // A snapshot's registers, then zeros up to the current high mark
        // (written after the snapshot), the rest untouched (never written).
        let mut dst = vec![7u32; 8];
        copy_prefix(&mut dst, &[1, 2, 3], 6);
        assert_eq!(dst, [1, 2, 3, 0, 0, 0, 7, 7]);
        // Writes to a snapshot grow it and raise the mark; beyond the file
        // they are ignored.
        let mut v = Regs { sh: vec![1, 2], ..Regs::new() };
        put_reg(&mut v, Space::Sh, 4, 3, 9);
        assert_eq!(v.sh, [1, 2, 0, 9]);
        assert!(high(Space::Sh, SH_DWORDS) >= 4);
        put_reg(&mut v, Space::Sh, 4, 4, 5);
        assert_eq!(v.sh.len(), 4);
    }

    #[test]
    fn c2w35_unprepared_has_no_register_validity() {
        if !crate::mem::test_state::isolated(concat!(module_path!(), "::c2w35_unprepared_has_no_register_validity")) {
            return;
        }
        use crate::gpu::native_pass::direct::part::StateWord;

        let mut cp = Cp::new("c2w35-unprepared", false);
        assert_eq!(cp.regs.track_validity, crate::gpu::native_pass::requested_at_boot());
        cp.regs.track_validity = false;
        cp.private(pop::ACB_RESET, 0, 0, &|_| 0);
        cp.set_reg(Space::Ctx, 0x1000, 5);
        put_reg(&mut cp.regs, Space::Sh, SH_DWORDS, 65, 4);
        put_reg_with_witness::<false>(&mut cp.regs, Space::Sh, SH_DWORDS, 65, 7);
        let fetch = Fetched { base: 0x1000, words: vec![0, 3], live: false, checked: true, fence_epoch: None };
        put_regs(&mut cp.regs, Space::Uc, UC_DWORDS, 127, &fetch, 0x1000, 2);
        assert_eq!(cp.reg(Space::Sh, 65), 7);
        assert_eq!(cp.reg(Space::Uc, 128), 3);

        let saved = cp.regs.save_context();
        assert!(saved.valid.is_empty());
        assert_eq!(saved.valid.capacity(), 0);
        cp.clear_context();
        assert!(cp.regs.valid.iter().all(|bits| bits.is_empty() && bits.capacity() == 0));
        cp.regs.restore_context(saved);
        assert_eq!(cp.reg(Space::Ctx, 0x1000), 5);
        let snapshot = cp.chunk_state();
        cp.set_chunk_state(&snapshot);
        for regs in [&cp.regs, &snapshot.regs] {
            assert!(regs.valid.iter().all(|bits| bits.is_empty() && bits.capacity() == 0));
        }

        for (space, index) in [(Space::Ctx, 0x1000), (Space::Sh, 65), (Space::Uc, 128), (Space::Sh, 64)] {
            assert_eq!(C3Port::checked_state_word(&mut cp, 0, StateWord::Register(space, index)), None);
        }
    }

    #[test]
    fn c2w35_witness_distinguishes_padding_and_written_zero() {
        let mut cp = Cp::new("c2w35-validity", false);
        cp.regs.track_validity = true;
        assert_eq!(cp.reg(Space::Sh, 65), 0);
        assert_eq!(cp.checked_reg(Space::Sh, 65), None);
        cp.set_reg(Space::Sh, 65, 0);
        assert_eq!(cp.checked_reg(Space::Sh, 65), Some(0));
        assert_eq!(cp.checked_reg(Space::Sh, 64), None);

        let mut snapshot = cp.chunk_state();
        let fetch = Fetched { base: 0x1000, words: vec![0, 3], live: false, checked: true, fence_epoch: None };
        put_regs(&mut snapshot.regs, Space::Sh, SH_DWORDS, 127, &fetch, 0x1000, 2);
        cp.set_reg(Space::Sh, 126, 4);
        cp.set_chunk_state(&snapshot);
        assert_eq!(cp.checked_reg(Space::Sh, 126), None);
        assert_eq!(cp.checked_reg(Space::Sh, 127), Some(0));
        assert_eq!(cp.checked_reg(Space::Sh, 128), Some(3));

        put_reg_with_witness::<false>(&mut cp.regs, Space::Sh, SH_DWORDS, 128, 6);
        assert_eq!(cp.reg(Space::Sh, 128), 6);
        assert_eq!(cp.checked_reg(Space::Sh, 128), None);

        cp.set_reg(Space::Ctx, 0x1000, 5);
        let saved = cp.regs.save_context();
        cp.clear_context();
        assert_eq!(cp.checked_reg(Space::Ctx, 0x1000), None);
        cp.regs.restore_context(saved);
        assert_eq!(cp.checked_reg(Space::Ctx, 0x1000), Some(5));
    }

    #[test]
    fn register_ranges_copy_like_single_writes() {
        // A SET_*_REG payload at 0x1000 (fetched): registers 3.. get 10, 11,
        // 12; a range past the file's end stops at it.
        let f = Fetched { base: 0x1000, words: vec![10, 11, 12, 13, 14], live: false, checked: false, fence_epoch: None };
        let mut a = Regs { ctx: vec![7; 2], track_validity: true, ..Regs::new() };
        put_regs(&mut a, Space::Ctx, 64, 3, &f, 0x1000, 3);
        let mut b = Regs { ctx: vec![7; 2], track_validity: true, ..Regs::new() };
        for j in 0..3 {
            put_reg(&mut b, Space::Ctx, 64, 3 + j, 10 + j as u32);
        }
        assert_eq!(a.ctx, b.ctx);
        assert_eq!(a.valid, b.valid);
        assert_eq!(a.ctx, [7, 7, 0, 10, 11, 12]);
        let mut c = Regs { ctx: Vec::new(), ..Regs::new() };
        put_regs(&mut c, Space::Ctx, 5, 3, &f, 0x1004, 4);
        assert_eq!(c.ctx, [0, 0, 0, 11, 12]);
        assert_eq!(f.slice(0x1008, 3), Some(&[12u32, 13, 14][..]));
        assert_eq!(f.slice(0x1010, 2), None, "straddles the fetched words");
    }

    #[test]
    fn chunks_split_at_equal_cost() {
        // Commands 0..4 are the main command processor's; 4..16 go to three
        // workers. The last four cost three times the others.
        let mut c = vec![1.0f32; 16];
        for x in c.iter_mut().skip(12) {
            *x = 3.0;
        }
        // Total 8 + 12 = 20 over three chunks: cuts where ~6.7 and ~13.3
        // are reached.
        assert_eq!(cost_firsts(&c, 4, 16, 3, 2), Some(vec![4, 11, 14]));
        // Equal costs: equal counts.
        assert_eq!(cost_firsts(&[1.0; 16], 4, 16, 3, 2), Some(vec![4, 8, 12]));
        // Chunks keep their minimum size.
        let mut d = vec![1.0f32; 16];
        d[4] = 100.0;
        assert_eq!(cost_firsts(&d, 4, 16, 3, 3), Some(vec![4, 7, 10]));
        // Unmeasured commands: no split by cost.
        let mut e = vec![1.0f32; 16];
        e[9] = f32::NAN;
        assert_eq!(cost_firsts(&e, 4, 16, 3, 2), None);
        // Main's part may stay unmeasured.
        let mut g = vec![f32::NAN; 16];
        for x in g.iter_mut().skip(4) {
            *x = 1.0;
        }
        assert_eq!(cost_firsts(&g, 4, 16, 3, 2), Some(vec![4, 8, 12]));
    }

    /// `tune main_share`: the main command processor's own part of a long run is capped (the
    /// rest to the workers), a short run's is left as `par_weight` makes it, and 0 changes
    /// nothing.
    #[test]
    fn par_main_share_caps_main_part() {
        // A 1,900-command run, eight workers, weight 0.5: ~112 commands by weight alone.
        assert_eq!(main_part(1900, 8, 0.5, 21, 0), 112);
        assert_eq!(main_part(1900, 8, 0.5, 21, 32), 32);
        // A run whose own part is below the cap, and one at the chunk minimum: as before.
        assert_eq!(main_part(400, 8, 0.5, 21, 32), 24);
        assert_eq!(main_part(64, 2, 0.5, 21, 32), 21);
        // A cap below the chunk minimum still leaves at least one command.
        assert_eq!(main_part(64, 2, 0.5, 21, 1), 1);
        // The workers' chunks keep their minimum size with main's part capped.
        let mut c = vec![1.0f32; 64];
        let fs = cost_firsts(&c, main_part(64, 2, 0.5, 21, 8), 64, 2, 21).unwrap();
        assert_eq!(fs, vec![8, 36]);
        // Unknown commands among measured ones: at 1.25x the mean measured, so the chunk holding
        // them gets fewer; main's own part (unmeasured) stays out of it.
        for x in c.iter_mut().take(8) {
            *x = f32::NAN;
        }
        for x in c.iter_mut().skip(56) {
            *x = f32::NAN;
        }
        assert_eq!(cost_firsts(&c, 8, 64, 2, 21), None, "unknown commands: no split by cost");
        let f = fill_unknown_costs(&c, 8, 64);
        assert!(f[..8].iter().all(|x| x.is_nan()));
        assert!(f[56..].iter().all(|&x| x == 1.25));
        // 48 known at 1 + 8 at 1.25 = 58: the cut at 29.
        assert_eq!(cost_firsts(&f, 8, 64, 2, 21), Some(vec![8, 37]));
    }
}

// ---- P3 frame overlap (`tune overlap`, design-p3.md, `exec::overlap`) ---------------------------

impl Cp {
    /// A stretch is open: past a parallel run, a label wait, or (P3) a foreign wait.
    fn stretch_open(&self) -> bool {
        self.past.is_some() || self.past_wait.is_some() || self.ov.is_some()
    }

    /// P3, before packet `opcode` (`n` payload dwords, `p` its words; `live`: the buffer is read
    /// as it executes): the census window counts it, or ends before a packet a stretch would stop
    /// at; a dispatch that may begin a stretch arms the executor (`Exec::ov_arm`: a compute CP
    /// recording as usual; with mode 1 the graphics CP too, counted only). Whether it armed.
    fn ov_pre(&mut self, opcode: u32, n: u64, p: &dyn Fn(u64) -> u32, live: bool) -> bool {
        let mode = super::tune::overlap();
        if let Some((t, cmds, k)) = self.ov_cen {
            let stop = mode == 0 || matches!(opcode, op::WAIT_REG_MEM | op::WAIT_REG_MEM64 | op::INDIRECT_BUFFER) || self.held_refuses(opcode, n, p).is_some() || cmds >= super::exec::overlap::OV_MAX_CMDS;
            if stop {
                super::exec::overlap::census_window(k, cmds, t.elapsed());
                self.ov_cen = None;
            } else if is_command(opcode) {
                self.ov_cen = Some((t, cmds + 1, k));
            }
        }
        if mode == 0 || !matches!(opcode, op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT) || live {
            return false;
        }
        if self.held.is_some() || self.par.is_some() || self.stretch_open() || self.settling || super::capture::capturing() {
            return false;
        }
        let kind = if self.compute && !self.main_gfx {
            1
        } else if self.main_gfx && mode == 1 {
            2
        } else {
            return false;
        };
        let Some(e) = self.exec.as_mut() else { return false };
        if e.is_deferred() {
            return false;
        }
        e.ov_arm(kind);
        self.ov_t = Some(Instant::now());
        true
    }

    /// P3, after the armed dispatch at `cur`: whether it stopped for a stretch past its wait,
    /// which then begins (true: the dispatch runs again, held). Its work before goes to the GPU
    /// (`submit_gpu`), its state is noted for a drop, its journal opens and the executor is held
    /// (`Exec::ov_begin`). Census: counted, the would-be stretch's window opened.
    fn ov_started(&mut self, cur: u64) -> bool {
        let t = self.ov_t.take();
        let Some(e) = self.exec.as_mut() else { return false };
        let (req, stopped, kind) = e.ov_request();
        if req.is_none() {
            return false;
        }
        let mode = super::tune::overlap();
        if !stopped {
            super::exec::overlap::census_trigger(kind, t.map_or(0, |t| t.elapsed().as_nanos() as u64));
            self.ov_cen_end();
            if mode != 0 {
                self.ov_cen = Some((Instant::now(), 0, kind));
            }
            return false;
        }
        // (Its preparations made ahead: it is prepared again.)
        for s in self.take_ahead().iter().flatten() {
            s.cancel();
        }
        if mode < 2 {
            // (Switched below 2 since it stopped: it runs again as before.)
            super::exec::overlap::note_reexec();
            return true;
        }
        self.submit_gpu("overlap");
        self.ov = Some(Box::new(OvStretch {
            at: cur,
            state: self.chunk_state(),
            stack: self.ctx_stack.clone(),
            markers: self.markers.clone(),
            pred: self.pred,
            fence_pending: self.fence_pending,
            began: Instant::now(),
            jid: super::exec::overlap::journal_begin(),
        }));
        self.held = Some(Box::new(HeldCp { stop: None, commands: 0 }));
        if let Some(e) = self.exec.as_mut() {
            e.ov_begin(req.unwrap_or(0));
        }
        true
    }

    /// P3, at the packet at `cur` of a stretch past a foreign wait: whether it settles here (its
    /// writers completed, `OV_MAX_CMDS` commands held, or the switch went below 2), its stop
    /// noted. Mode 3 hashes the CPU reads of the packets before.
    fn ov_due(&mut self, cur: u64) -> bool {
        let commands = self.held.as_ref().map_or(0, |h| h.commands);
        let mode = super::tune::overlap();
        let Some(e) = self.exec.as_mut() else { return false };
        if mode == 3 {
            e.ov_check_note();
        }
        let why = if e.ov_writers_done() {
            "writers done"
        } else if commands >= super::exec::overlap::OV_MAX_CMDS {
            "commands"
        } else if mode < 2 {
            "switched off"
        } else {
            return false;
        };
        self.held_stop(why, cur);
        true
    }

    /// P3: the census's would-be stretch ends at a buffer's end.
    fn ov_cen_end(&mut self) {
        if let Some((t, cmds, k)) = self.ov_cen.take() {
            super::exec::overlap::census_window(k, cmds, t.elapsed());
        }
    }

    /// P3: the stretch past a foreign wait stopped (`HeldCp::stop`) or its writers completed:
    /// checked (`Exec::ov_check`: the writers waited for if still running, the words read on
    /// speculation compared, its CPU reads against what batches submitted meanwhile wrote, images
    /// with pending clears). Committed (`Exec::past_commit`), execution goes on at the stop; else
    /// dropped (`Exec::past_drop`), the state put back, and the dispatch it began at runs again
    /// unheld. Returns where.
    fn ov_settle(&mut self) -> Option<u64> {
        let w = self.ov.take()?;
        let held = self.held.take();
        let (why, at) = held.as_ref().and_then(|h| h.stop).unwrap_or(("stopped", w.at));
        let commands = held.as_ref().map_or(0, |h| h.commands);
        let writes = super::exec::overlap::journal_end(w.jid);
        let e = self.exec.as_mut()?;
        let dropped = e.ov_check(&writes);
        super::exec::overlap::note_settle(why, dropped, commands, w.began.elapsed());
        if dropped.is_some() {
            e.past_drop();
            e.ov_end(true);
            self.set_chunk_state(&w.state);
            self.ctx_stack = w.stack;
            self.markers = w.markers;
            self.pred = w.pred;
            self.fence_pending = w.fence_pending;
            self.drop_ahead();
            super::native_pass::packet::mark_replay();
            return Some(w.at);
        }
        // (Nothing recorded, stopped at its own dispatch, its writer still running: that dispatch
        // runs again unheld and waits, `Exec::ov_hold_off`; else it would trigger the same empty
        // stretch again, a spin until the writer completed.)
        let empty = commands == 0 && at == w.at && !e.ov_writers_done();
        e.past_commit();
        e.ov_end(false);
        if empty {
            e.ov_hold_off();
        }
        if why == "label" {
            self.submit_gpu("label");
        }
        Some(at)
    }
}
