//! Draw trace (`tune draw_trace`, `DS_DRAW_TRACE`; design-slabspike.md round 2): the next
//! one-frame "slab" spike names the draw and the input that was wrong. A ring of the last 8
//! recording flips holds, per graphics draw with a *volatile* input, what the draw read and
//! three views of each input's bytes: H0 (guest memory at the draw), H1 (guest memory when the
//! batch completed) and Hg (what the GPU read: a copy made at the end of the batch prologue).
//!
//! 0 off (one relaxed load per draw). 1 on: H0 and H1; indices past their vertex buffers' records
//! and GPU writers nothing waits for are logged at once (the first 20 each). 2 as 1 plus Hg: each
//! flagged input of at most 64 KiB is copied by the GPU into a readback ring at the end of the
//! prologue (after the uploads, before the draws). 3 as 2 for every draw (heavy; short checks).
//!
//! Volatile: pages the CPU wrote within 8 flips, a GPU or CP writer still pending, a copy that was
//! refused, or an index buffer that is not a home. Hashes are FxHasher words (the race checks'
//! hash), over the bytes the draw reads when the vertices are bounded, else at most 64 KiB.
//!
//! `DS_DRAW_TRACE_PROGS=<hex,hex,...>` (or `default`; read once, modes >= 1): the listed programs'
//! draws are always kept (all their bindings are noted as in mode 3), with the vertex stage's
//! `Found::reads` and words, its SGPR data, the executor kind, the submission and its age, and
//! the last wait that passed on the graphics queue (design-slabspike.md round 5, 3.A). The spike
//! dump's last section lines the same draw up across flips and flags outlier words.
//!
//! `DS_SPIKE_CAP` spikes write `spike_<flip>_draws.txt` into the run folder (`vk::framewatch`):
//! the draws of recording flips event-3 to event+1 (a copy of the ring is frozen when the spike
//! is found), inputs whose hashes disagree first.

use super::vk::ctx;
use ash::vk;
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Recording flips the ring keeps.
const RING_FLIPS: usize = 8;
/// An input's bytes hashed at most (and copied by the GPU at most), unless the vertices bound it.
const MAX_BYTES: u64 = 64 << 10;
/// The readback ring (`mode` 2): shared by all batches, wrapped; a copy overwritten before it was
/// hashed counts as lost.
const RB_BYTES: u64 = 32 << 20;
/// The GPU copies one batch makes at most (bytes).
const RB_BATCH: u64 = 4 << 20;
/// Lines of one `spike_<flip>_draws.txt` at most.
const DUMP_LINES: usize = 4000;
/// The vertex stage's words kept per draw (the rest is hashed), and its SGPR data's.
const MAX_WORDS: usize = 256;
const MAX_SGPR: usize = 64;
/// Lines of the "same draw across flips" section at most.
const SAME_LINES: usize = 3000;
/// The programs `DS_DRAW_TRACE_PROGS=default` lists.
const DEFAULT_PROGS: [u64; 8] = [0x1843e4c183739599, 0xac757bf840914c7a, 0x01b9d45912dc7237, 0xf610784eb7531dcc, 0xe483874cd58054d7, 0x451fc39002300e1c, 0x22d250101b38605c, 0x2db369df433e82b5];
/// Immediate log lines per kind.
const LOG_MAX: u64 = 20;

/// Input kinds.
pub const FORMATTED: u8 = 0;
pub const RAW: u8 = 1;
pub const INDEX: u8 = 2;

/// Why an input is volatile (`Input::why`).
const W_CPU: u8 = 1;
const W_GPU: u8 = 2;
const W_REFUSED: u8 = 4;
const W_INDEX: u8 = 8;
const W_ALL: u8 = 16;

#[derive(Clone)]
pub struct Input {
    pub kind: u8,
    /// 0 vertex stage, 1 pixel stage (indices: 0).
    pub stage: u8,
    pub prog: u64,
    pub base: u64,
    pub len: u64,
    pub place: String,
    pub why: u8,
    /// The newest recording flip a CPU write to its pages was found at.
    pub cpu_flip: Option<u64>,
    /// The unfinished GPU batch writing it (0: none), a CP write pending on it (0: none), and
    /// whether this batch waits for the writer.
    pub gpu_writer: u64,
    pub cp_writer: u64,
    pub waited: bool,
    pub h0: u64,
    pub h1: Option<u64>,
    /// What the GPU's copy at the end of the prologue held (`mode` 2): the buffer and offset the
    /// draw is bound to, the readback ring's cursor of its copy (0: none), the hash.
    src: Option<(vk::Buffer, u64)>,
    rb_at: u64,
    pub hg: Option<u64>,
    pub hg_lost: bool,
    /// Indexed draws: the largest index and the records of the stream it is read against.
    pub max_index: Option<u64>,
    pub limit: u32,
    pub oor: bool,
}

#[derive(Clone)]
pub struct Draw {
    pub flip: u64,
    pub queue: std::sync::Arc<str>,
    /// The batch (stamped when it is submitted) and the draw's number in it.
    pub seq: u64,
    pub n: u32,
    pub vs: u64,
    pub ps: u64,
    pub depth_only: bool,
    pub count: u32,
    pub instances: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
    pub indexed: bool,
    /// The vertices the draw reads: first and count (the largest index plus one when indexed).
    verts: Option<(u64, u64)>,
    pub inputs: Vec<Input>,
    /// The vertex stage's reads and words, the executor and the submission (`note_stage`).
    pub vstage: Option<Box<VStage>>,
}

/// What the draw's vertex stage read (`Found::reads`, `words`, the SGPR data) and where it ran.
#[derive(Clone, Default)]
pub struct VStage {
    pub prog: u64,
    pub reads: Vec<(u64, u64)>,
    /// The first `MAX_WORDS` words read, their count, and a hash of the rest.
    pub words: Vec<u32>,
    pub words_total: usize,
    pub words_rest: u64,
    pub sgpr: Vec<u32>,
    pub sgpr_total: usize,
    pub sgpr_rest: u64,
    pub kind: &'static str,
    pub sub: u64,
    /// Milliseconds since the submission began when the stage was bound (-1: none seen).
    pub sub_ms: f32,
    /// The last wait that passed on the graphics queue: label, value, kind letter.
    pub wait: Option<(u64, u64, u8)>,
}

impl Draw {
    pub fn new(queue: std::sync::Arc<str>, count: u32, instances: u32, base_vertex: i32, first_instance: u32, indexed: bool, verts: Option<(u64, u64)>) -> Self {
        Draw { flip: super::FRAMES.load(Relaxed), queue, seq: 0, n: 0, vs: 0, ps: 0, depth_only: false, count, instances, base_vertex, first_instance, indexed, verts, inputs: Vec::new(), vstage: None }
    }
}

/// What the binding loop knows of one read-only binding of a graphics stage.
pub struct Bind<'a> {
    pub stage: u8,
    pub prog: u64,
    pub base: u64,
    pub size: u64,
    pub formatted: bool,
    /// A `Resolved::Buffer`'s stride and index limit (0 and u32::MAX otherwise).
    pub stride: u32,
    pub limit: u32,
    pub place: &'a str,
    pub src: Option<(vk::Buffer, u64)>,
    /// A copy was tried and refused.
    pub refused: bool,
    /// `INFLIGHT.latest` and `CP_WRITES.latest` of the range, `Exec::xq_dep` and `submit_after`,
    /// and whether the writer's batch is one of this executor's own (ordered by its barriers).
    pub gpu_writer: u64,
    pub cp_writer: u64,
    pub own_writer: bool,
    pub xq_dep: u64,
    pub submit_after: u64,
}

static LOGGED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
/// [draws kept, inputs kept, indices out of range, writers not waited for, inputs whose H0 and H1
/// differ, inputs whose Hg and H0 differ, copies lost to the readback ring].
pub static STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

struct State {
    /// Batches submitted, not yet complete.
    waiting: Vec<Draw>,
    /// Completed draws by recording flip, the last `RING_FLIPS` flips.
    ring: VecDeque<(u64, Vec<Draw>)>,
    /// Spike copies (event flip, draws of the flips around it), the last 4.
    frozen: VecDeque<(u64, Vec<(u64, Vec<Draw>)>)>,
}

static STATE: Mutex<State> = Mutex::new(State { waiting: Vec::new(), ring: VecDeque::new(), frozen: VecDeque::new() });

/// The graphics queue's submission and last passed wait (set by its command processor).
struct Ctx {
    sub: u64,
    at: Option<std::time::Instant>,
    wait: Option<(u64, u64, u8)>,
}

static CTX: Mutex<Ctx> = Mutex::new(Ctx { sub: 0, at: None, wait: None });

/// The graphics queue starts title submission `sub`.
pub fn note_submission(sub: u64) {
    let mut c = CTX.lock();
    c.sub = sub;
    c.at = Some(std::time::Instant::now());
}

/// A wait on the label at `addr` passed on the graphics queue (`kind` as the label log's).
pub fn note_wait(addr: u64, value: u64, kind: u8) {
    CTX.lock().wait = Some((addr, value, kind));
}

/// `DS_DRAW_TRACE_PROGS`, read once.
fn progs() -> &'static [u64] {
    static P: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    P.get_or_init(|| match std::env::var("DS_DRAW_TRACE_PROGS") {
        Ok(v) if v.trim().eq_ignore_ascii_case("default") => DEFAULT_PROGS.to_vec(),
        Ok(v) => v.split(',').filter_map(|t| u64::from_str_radix(t.trim().trim_start_matches("0x").trim_start_matches("0X"), 16).ok()).collect(),
        Err(_) => Vec::new(),
    })
}

/// Whether `h` is one of `DS_DRAW_TRACE_PROGS`.
#[inline]
pub fn listed(h: u64) -> bool {
    h != 0 && progs().contains(&h)
}

/// Notes the vertex stage the draw is bound with (before its SGPR data is completed): its reads and
/// words as the preparation found them, only for a listed program.
pub fn note_stage(d: &mut Draw, prog: u64, reads: &[(u64, u64)], words: &[u32], sgpr: &[u32], kind: &'static str) {
    if !listed(prog) {
        return;
    }
    let rest = |w: &[u32], cap: usize| {
        let mut h = super::fx::FxHasher::default();
        for x in w.iter().skip(cap) {
            std::hash::Hasher::write_u32(&mut h, *x);
        }
        std::hash::Hasher::finish(&h)
    };
    let c = CTX.lock();
    d.vstage = Some(Box::new(VStage {
        prog,
        reads: reads.to_vec(),
        words: words.iter().take(MAX_WORDS).copied().collect(),
        words_total: words.len(),
        words_rest: rest(words, MAX_WORDS),
        sgpr: sgpr.iter().take(MAX_SGPR).copied().collect(),
        sgpr_total: sgpr.len(),
        sgpr_rest: rest(sgpr, MAX_SGPR),
        kind,
        sub: c.sub,
        sub_ms: c.at.map_or(-1.0, |t| t.elapsed().as_secs_f32() * 1000.0),
        wait: c.wait,
    }));
}

#[inline]
pub fn mode() -> u64 {
    super::tune::draw_trace()
}

/// Hash of `len` bytes at `a` (words, as the race checks).
fn hash_at(a: u64, len: u64) -> u64 {
    let mut h = super::fx::FxHasher::default();
    let mut p = a;
    while p + 8 <= a + len {
        std::hash::Hasher::write_u64(&mut h, unsafe { std::ptr::read_unaligned(p as *const u64) });
        p += 8;
    }
    while p < a + len {
        std::hash::Hasher::write_u8(&mut h, unsafe { *(p as *const u8) });
        p += 1;
    }
    std::hash::Hasher::finish(&h)
}

/// The bytes an input is read over: the vertices of a bounded draw, else `size`, at most 64 KiB.
pub fn span_len(d: &Draw, formatted: bool, stride: u32, size: u64) -> u64 {
    match d.verts {
        Some((first, count)) if formatted && stride != 0 => ((first + count) * stride as u64).min(size).min(MAX_BYTES),
        _ => size.min(MAX_BYTES),
    }
}

/// Notes one read-only binding of the draw being recorded if it is volatile (every one in mode 3).
pub fn note_binding(d: &mut Draw, b: &Bind) {
    let len = span_len(d, b.formatted, b.stride, b.size);
    if len == 0 {
        return;
    }
    // An index past the stream's records reads 0 (a vertex pulled to the origin).
    let mut oor = false;
    if b.formatted && b.stage == 0 && b.stride != 0 && b.limit != u32::MAX && d.instances == 1 {
        if let Some((first, count)) = d.verts {
            if d.indexed && first + count > b.limit as u64 {
                oor = true;
                STATS[2].fetch_add(1, Relaxed);
                if LOGGED[0].fetch_add(1, Relaxed) < LOG_MAX {
                    crate::info!(
                        "draw trace: flip {} {} program {:#018x}: vertices {first}..{} against {} records of {:#x} (indices up to {})",
                        d.flip,
                        d.queue,
                        b.prog,
                        first + count,
                        b.limit,
                        b.base,
                        count.saturating_sub(1)
                    );
                }
            }
        }
    }
    let all = mode() >= 3 || listed(b.prog) || listed(d.vs) || listed(d.ps);
    let cpu = if super::fe2::on() && super::fe2::in_span(b.base, len) { super::fe2::cpu_written_flip(b.base, len, 8) } else { None };
    let mut why = if cpu.is_some() { W_CPU } else { 0 };
    if b.gpu_writer != 0 || b.cp_writer != 0 {
        why |= W_GPU;
    }
    if b.refused {
        why |= W_REFUSED;
    }
    if all {
        why |= W_ALL;
    }
    if why == 0 && !oor {
        return;
    }
    let waited = (b.gpu_writer == 0 || b.own_writer || b.gpu_writer <= b.xq_dep) && (b.cp_writer == 0 || b.cp_writer <= b.submit_after);
    if !waited {
        STATS[3].fetch_add(1, Relaxed);
        if LOGGED[1].fetch_add(1, Relaxed) < LOG_MAX {
            crate::info!(
                "draw trace: flip {} {} program {:#018x} reads {:#x}+{len:#x} with a writer nothing waits for: GPU batch {} CP write {} (cross-queue wait {}, submit after {})",
                d.flip,
                d.queue,
                b.prog,
                b.base,
                b.gpu_writer,
                b.cp_writer,
                b.xq_dep,
                b.submit_after
            );
        }
    }
    let readable = super::cp::guest_readable(b.base, len);
    let h0 = if readable { hash_at(b.base, len) } else { 0 };
    d.inputs.push(Input {
        kind: if b.formatted { FORMATTED } else { RAW },
        stage: b.stage,
        prog: b.prog,
        base: b.base,
        len,
        place: b.place.to_string(),
        why,
        cpu_flip: cpu,
        gpu_writer: b.gpu_writer,
        cp_writer: b.cp_writer,
        waited,
        h0,
        h1: None,
        src: b.src,
        rb_at: 0,
        hg: None,
        hg_lost: false,
        max_index: None,
        limit: b.limit,
        oor,
    });
}

/// Notes the draw's index buffer (`how`: 0 bound in place, 1 a home, 2 a batch-start copy, 3 a
/// snapshot). Volatile unless a home.
pub fn note_index(d: &mut Draw, addr: u64, size: u32, how: u8, src: Option<(vk::Buffer, u64)>, gpu_writer: u64, cp_writer: u64, own_writer: bool, xq_dep: u64, submit_after: u64, max_index: Option<u64>) {
    let len = (d.count as u64 * size as u64).min(MAX_BYTES);
    if len == 0 {
        return;
    }
    let mut why = W_INDEX * (how != 1) as u8;
    if gpu_writer != 0 || cp_writer != 0 {
        why |= W_GPU;
    }
    let cpu = if super::fe2::on() && super::fe2::in_span(addr, len) { super::fe2::cpu_written_flip(addr, len, 8) } else { None };
    if cpu.is_some() {
        why |= W_CPU;
    }
    if mode() >= 3 || listed(d.vs) || listed(d.ps) {
        why |= W_ALL;
    }
    if why == 0 {
        return;
    }
    let waited = (gpu_writer == 0 || own_writer || gpu_writer <= xq_dep) && (cp_writer == 0 || cp_writer <= submit_after);
    if !waited {
        STATS[3].fetch_add(1, Relaxed);
        if LOGGED[1].fetch_add(1, Relaxed) < LOG_MAX {
            crate::info!("draw trace: flip {} {} indices {addr:#x}+{len:#x} with a writer nothing waits for: GPU batch {gpu_writer} CP write {cp_writer} (cross-queue wait {xq_dep}, submit after {submit_after})", d.flip, d.queue);
        }
    }
    let place = ["in place", "home", "batch-start copy", "snapshot"][how.min(3) as usize];
    let h0 = if super::cp::guest_readable(addr, len) { hash_at(addr, len) } else { 0 };
    d.inputs.push(Input {
        kind: INDEX,
        stage: 0,
        prog: 0,
        base: addr,
        len,
        place: place.to_string(),
        why,
        cpu_flip: cpu,
        gpu_writer,
        cp_writer,
        waited,
        h0,
        h1: None,
        src,
        rb_at: 0,
        hg: None,
        hg_lost: false,
        max_index,
        limit: u32::MAX,
        oor: false,
    });
}

/// The draw has been recorded: kept (in `out`) if it has an input. `n` is its number in the batch.
pub fn finish(mut d: Box<Draw>, n: u32, out: &mut Vec<Draw>) {
    if d.inputs.is_empty() && !(listed(d.vs) || listed(d.ps)) {
        return;
    }
    d.n = n;
    STATS[0].fetch_add(1, Relaxed);
    STATS[1].fetch_add(d.inputs.len() as u64, Relaxed);
    out.push(*d);
}

/// The batch `seq` is submitted with these draws.
pub fn submitted(seq: u64, draws: Vec<Draw>) {
    if draws.is_empty() {
        return;
    }
    let mut g = STATE.lock();
    g.waiting.extend(draws.into_iter().map(|d| Draw { seq, ..d }));
    // (Batches that never complete would pile up here.)
    if g.waiting.len() > 20000 {
        let n = g.waiting.len() - 20000;
        g.waiting.drain(..n);
    }
}

fn rb() -> Option<(vk::Buffer, usize)> {
    static RB: std::sync::OnceLock<Option<(vk::Buffer, usize)>> = std::sync::OnceLock::new();
    *RB.get_or_init(|| match ctx().host_buffer(RB_BYTES, vk::BufferUsageFlags::TRANSFER_DST) {
        Ok((b, _, p)) => Some((b, p as usize)),
        Err(e) => {
            crate::warn!("draw trace: no readback buffer ({e}): mode 2 has no GPU hashes");
            None
        }
    })
}

static RB_CUR: AtomicU64 = AtomicU64::new(1);

/// Whether the batch's prologue should be begun for `record` (mode 2 and a copy to make).
pub fn wants_prologue(draws: &[Draw]) -> bool {
    mode() >= 2 && draws.iter().any(|d| d.inputs.iter().any(|i| i.src.is_some() && i.len <= MAX_BYTES))
}

/// Records the GPU's copies of the batch's flagged inputs at the end of its prologue (after the
/// uploads, before the draws): what the draws read.
pub fn record(cmd: vk::CommandBuffer, draws: &mut [Draw]) {
    let Some((rbuf, _)) = rb() else { return };
    let c = ctx();
    let mut used = 0u64;
    let mut barrier_done = false;
    for i in draws.iter_mut().flat_map(|d| d.inputs.iter_mut()) {
        let Some((src, off)) = i.src else { continue };
        let n = i.len.next_multiple_of(16);
        if i.len > MAX_BYTES || used + n > RB_BATCH {
            continue;
        }
        used += n;
        // (The cursor does not cross the end of the buffer.)
        let at = loop {
            let a = RB_CUR.fetch_add(n, Relaxed);
            if a % RB_BYTES + n <= RB_BYTES {
                break a;
            }
        };
        unsafe {
            if !barrier_done {
                // (The prologue's uploads complete before the copies read them.)
                let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
                c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[mb], &[], &[]);
                barrier_done = true;
            }
            c.device.cmd_copy_buffer(cmd, src, rbuf, &[vk::BufferCopy { src_offset: off, dst_offset: at % RB_BYTES, size: i.len }]);
        }
        i.rb_at = at;
    }
    if barrier_done {
        unsafe {
            let hb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[hb], &[], &[]);
        }
    }
}

/// Batches up to `done` completed: the second hash of their draws' inputs, then into the ring.
pub fn completed(done: u64) {
    let due: Vec<Draw> = {
        let mut g = STATE.lock();
        if g.waiting.is_empty() {
            return;
        }
        let (due, keep): (Vec<Draw>, Vec<Draw>) = std::mem::take(&mut g.waiting).into_iter().partition(|d| d.seq <= done);
        g.waiting = keep;
        due
    };
    if due.is_empty() {
        return;
    }
    let cur = RB_CUR.load(Relaxed);
    let mut by_flip: Vec<(u64, Vec<Draw>)> = Vec::new();
    for mut d in due {
        for i in d.inputs.iter_mut() {
            if super::cp::guest_readable(i.base, i.len) {
                let h1 = hash_at(i.base, i.len);
                if h1 != i.h0 {
                    STATS[4].fetch_add(1, Relaxed);
                }
                i.h1 = Some(h1);
            }
            if i.rb_at != 0 {
                match rb() {
                    // (A copy a later batch's overwrote is lost.)
                    Some((_, p)) if cur.saturating_sub(i.rb_at) + i.len.next_multiple_of(16) <= RB_BYTES => {
                        let hg = hash_at(p as u64 + i.rb_at % RB_BYTES, i.len);
                        if hg != i.h0 {
                            STATS[5].fetch_add(1, Relaxed);
                        }
                        i.hg = Some(hg);
                    }
                    _ => {
                        i.hg_lost = true;
                        STATS[6].fetch_add(1, Relaxed);
                    }
                }
            }
        }
        match by_flip.iter_mut().find(|e| e.0 == d.flip) {
            Some(e) => e.1.push(d),
            None => by_flip.push((d.flip, vec![d])),
        }
    }
    let mut g = STATE.lock();
    for (flip, ds) in by_flip {
        match g.ring.iter_mut().find(|e| e.0 == flip) {
            Some(e) => e.1.extend(ds),
            None => {
                let at = g.ring.iter().position(|e| e.0 > flip).unwrap_or(g.ring.len());
                g.ring.insert(at, (flip, ds));
            }
        }
    }
    while g.ring.len() > RING_FLIPS {
        g.ring.pop_front();
    }
}

/// A spike was found at `event`: copies the ring's draws of recording flips `lo..=hi` (the dump
/// comes some flips later; the ring would have moved on).
pub fn freeze(event: u64, lo: u64, hi: u64) {
    if mode() == 0 {
        return;
    }
    let mut g = STATE.lock();
    let copy: Vec<(u64, Vec<Draw>)> = g.ring.iter().filter(|e| e.0 >= lo && e.0 <= hi).cloned().collect();
    g.frozen.push_back((event, copy));
    if g.frozen.len() > 4 {
        g.frozen.pop_front();
    }
}

/// `spike_<event>_draws.txt`'s text for recording flips `lo..=hi`: the frozen copy with the ring's
/// newer completions; None when `draw_trace` is off or nothing was kept.
pub fn dump(event: u64, lo: u64, hi: u64) -> Option<String> {
    if mode() == 0 {
        return None;
    }
    let mut flips: Vec<(u64, Vec<Draw>)> = Vec::new();
    {
        let mut g = STATE.lock();
        if let Some(k) = g.frozen.iter().position(|e| e.0 == event) {
            flips = g.frozen.remove(k).unwrap().1;
        }
        for e in g.ring.iter().filter(|e| e.0 >= lo && e.0 <= hi) {
            match flips.iter_mut().find(|f| f.0 == e.0) {
                Some(f) => {
                    if f.1.len() < e.1.len() {
                        f.1 = e.1.clone();
                    }
                }
                None => flips.push(e.clone()),
            }
        }
    }
    flips.retain(|f| f.0 >= lo && f.0 <= hi);
    flips.sort_by_key(|f| f.0);
    let all: Vec<&Draw> = flips.iter().flat_map(|f| f.1.iter()).collect();
    let mut s = String::new();
    let _ = writeln!(
        s,
        "draw trace (mode {}): spike at flip {event}, recording flips {lo}..={hi}; kept: {}; {} draws with a volatile input (flips with draws: {})",
        mode(),
        flips.iter().map(|f| f.0.to_string()).collect::<Vec<_>>().join(" "),
        all.len(),
        flips.len()
    );
    let _ = writeln!(s, "hashes: H0 guest memory at the draw, H1 guest memory when the batch completed, Hg the GPU's copy at the end of the prologue (mode 2); 0x0 not readable; '-' not taken");
    let _ = writeln!(
        s,
        "totals so far: {} draws, {} inputs, {} indices out of range, {} writers not waited for, {} H0/H1 differ, {} Hg/H0 differ, {} GPU copies lost",
        STATS[0].load(Relaxed),
        STATS[1].load(Relaxed),
        STATS[2].load(Relaxed),
        STATS[3].load(Relaxed),
        STATS[4].load(Relaxed),
        STATS[5].load(Relaxed),
        STATS[6].load(Relaxed)
    );
    let bad = |i: &Input| i.oor || !i.waited || i.h1.is_some_and(|h| h != i.h0) || i.hg.is_some_and(|h| h != i.h0);
    let mut lines = 0usize;
    let mut section = |s: &mut String, title: &str, pick: &dyn Fn(&Draw) -> bool, only_bad: bool| {
        let _ = writeln!(s, "\n== {title}");
        for d in all.iter().filter(|d| pick(**d)) {
            if lines >= DUMP_LINES {
                let _ = writeln!(s, "(cut at {DUMP_LINES} lines)");
                return;
            }
            lines += 1;
            let _ = writeln!(
                s,
                "flip {} {} batch {} draw {}: vs {:#018x} ps {:#018x}{} count {} instances {} base_vertex {} first_instance {}{}",
                d.flip,
                d.queue,
                d.seq,
                d.n,
                d.vs,
                d.ps,
                if d.depth_only { " DEPTH-ONLY" } else { "" },
                d.count,
                d.instances,
                d.base_vertex,
                d.first_instance,
                if d.indexed { " indexed" } else { "" }
            );
            if let Some(v) = d.vstage.as_deref() {
                lines += 1;
                let _ = writeln!(s, "    vertex stage {:#018x}: {}; {}; {} reads {}; {} words (rest hash {:#x}); {} sgpr dwords (rest hash {:#x})", v.prog, exec_line(v), wait_line(v), v.reads.len(), reads_line(&v.reads), v.words_total, v.words_rest, v.sgpr_total, v.sgpr_rest);
            }
            for i in d.inputs.iter().filter(|i| !only_bad || bad(*i)) {
                lines += 1;
                let kind = ["formatted", "raw", "index"][i.kind.min(2) as usize];
                let hs = |h: Option<u64>| h.map_or("-".to_string(), |h| format!("{h:#x}"));
                let mut flags = Vec::new();
                if i.h1.is_some_and(|h| h != i.h0) {
                    flags.push("H0!=H1");
                }
                if i.hg.is_some_and(|h| h != i.h0) {
                    flags.push("Hg!=H0");
                }
                if i.hg_lost {
                    flags.push("Hg lost");
                }
                if i.oor {
                    flags.push("INDEX OUT OF RANGE");
                }
                if !i.waited {
                    flags.push("WRITER NOT WAITED FOR");
                }
                let _ = writeln!(
                    s,
                    "    {kind} stage {} prog {:#018x} {:#x}+{:#x} placed: {}; why {:#x}; cpu wrote flip {}; gpu writer {} cp writer {}; H0 {:#x} H1 {} Hg {}{}{}{}",
                    i.stage,
                    i.prog,
                    i.base,
                    i.len,
                    i.place,
                    i.why,
                    i.cpu_flip.map_or("-".to_string(), |f| f.to_string()),
                    i.gpu_writer,
                    i.cp_writer,
                    i.h0,
                    hs(i.h1),
                    hs(i.hg),
                    i.max_index.map_or(String::new(), |m| format!("; max index {m} of {}", if i.limit == u32::MAX { "-".to_string() } else { i.limit.to_string() })),
                    if flags.is_empty() { "" } else { "  <== " },
                    flags.join(", ")
                );
            }
        }
    };
    section(&mut s, "draws with an input whose hashes disagree, an index out of range or a writer nothing waits for (only those inputs)", &|d| d.inputs.iter().any(bad), true);
    section(&mut s, "depth-only draws (no colour target)", &|d| d.depth_only, false);
    section(&mut s, "the other draws", &|d| !d.depth_only && !d.inputs.iter().any(bad), false);
    same_draw(&mut s, &flips, event);
    Some(s)
}

fn exec_line(v: &VStage) -> String {
    let ms = if v.sub_ms < 0.0 { "-".to_string() } else { format!("{:.2}", v.sub_ms) };
    format!("executor {}, submission {} +{ms} ms", v.kind, v.sub)
}

fn wait_line(v: &VStage) -> String {
    v.wait.map_or("no passed wait seen".to_string(), |(a, val, k)| format!("last passed wait [{a:#x}] = {val:#x} ({})", k as char))
}

fn reads_line(r: &[(u64, u64)]) -> String {
    let mut t: Vec<String> = r.iter().take(12).map(|(a, n)| format!("{a:#x}+{n:#x}")).collect();
    if r.len() > 12 {
        t.push(format!("... {} more", r.len() - 12));
    }
    format!("[{}]", t.join(" "))
}

/// A word as f32 when it looks like one (finite, zero or of ordinary size).
fn as_f(w: u32) -> Option<f32> {
    let f = f32::from_bits(w);
    (f.is_finite() && (f == 0.0 || (f.abs() > 1e-20 && f.abs() < 1e20))).then_some(f)
}

/// Whether `bad` is an outlier of its neighbours `pre` and `post`: it differs from both while they
/// agree, or lies well outside the span of their values.
fn outlier(pre: u32, bad: u32, post: u32) -> bool {
    if bad == pre || bad == post {
        return false;
    }
    if pre == post {
        return true;
    }
    match (as_f(pre), as_f(bad), as_f(post)) {
        (Some(a), Some(b), Some(c)) => {
            let (lo, hi) = (a.min(c), a.max(c));
            let m = 0.1 * a.abs().max(c.abs()).max(1e-3);
            b < lo - m || b > hi + m
        }
        _ => false,
    }
}

fn sgpr_of(v: &VStage) -> &[u32] {
    &v.sgpr
}

fn words_of(v: &VStage) -> &[u32] {
    &v.words
}

/// "Same draw across flips": each listed program's draws matched across the dumped flips by
/// (program, ordinal within the program in the flip, base vertex, count), side by side; words that
/// are outliers in one flip against both neighbours are flagged.
fn same_draw(s: &mut String, flips: &[(u64, Vec<Draw>)], event: u64) {
    let names = if progs().is_empty() { "none: set DS_DRAW_TRACE_PROGS".to_string() } else { progs().iter().map(|p| format!("{p:#x}")).collect::<Vec<_>>().join(" ") };
    let _ = writeln!(s, "\n== same draw across flips (listed programs: {names}; key: program, draw ordinal in the program per flip, base vertex, count)");
    let _ = writeln!(s, "OUT@<flip> marks a word where that flip differs from both neighbours while they agree, or lies outside their span; the spike flip is {event}");
    type Key = (u64, usize, i32, u32);
    let mut groups: std::collections::BTreeMap<Key, Vec<(usize, &Draw)>> = std::collections::BTreeMap::new();
    for (fi, (_, ds)) in flips.iter().enumerate() {
        let mut sorted: Vec<&Draw> = ds.iter().collect();
        sorted.sort_by_key(|d| (d.seq, d.n));
        let mut ord: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
        for d in sorted {
            let prog = if listed(d.vs) {
                d.vs
            } else if listed(d.ps) {
                d.ps
            } else {
                continue;
            };
            let o = ord.entry(prog).or_insert(0);
            groups.entry((prog, *o, d.base_vertex, d.count)).or_default().push((fi, d));
            *o += 1;
        }
    }
    let mut lines = 0usize;
    let mut flagged = 0usize;
    for (key, ds) in &groups {
        if ds.len() < 2 {
            continue;
        }
        if lines >= SAME_LINES {
            let _ = writeln!(s, "(cut at {SAME_LINES} lines)");
            return;
        }
        let fl: Vec<String> = ds.iter().map(|(fi, _)| flips[*fi].0.to_string()).collect();
        let _ = writeln!(s, "program {:#018x} ordinal {} base_vertex {} count {}: flips {}", key.0, key.1, key.2, key.3, fl.join(" "));
        lines += 1;
        for (fi, d) in ds {
            let f = flips[*fi].0;
            let tag = if f == event { " (SPIKE)" } else { "" };
            match d.vstage.as_deref() {
                Some(v) => {
                    let _ = writeln!(s, "  flip {f}{tag}: vs {:#x} ps {:#x}; {}; {}; {} reads {}", d.vs, d.ps, exec_line(v), wait_line(v), v.reads.len(), reads_line(&v.reads));
                }
                None => {
                    let _ = writeln!(s, "  flip {f}{tag}: vs {:#x} ps {:#x}; vertex stage not captured", d.vs, d.ps);
                }
            }
            lines += 1;
        }
        let vs: Vec<Option<&VStage>> = ds.iter().map(|(_, d)| d.vstage.as_deref()).collect();
        type Get = for<'a> fn(&'a VStage) -> &'a [u32];
        let tables: [(&str, Get, fn(&VStage) -> u64); 2] = [("sgpr", sgpr_of, |v| v.sgpr_rest), ("word", words_of, |v| v.words_rest)];
        for (name, get, rest) in tables {
            let cols: Vec<&[u32]> = vs.iter().map(|v| v.map_or(&[][..], get)).collect();
            let n = cols.iter().map(|c| c.len()).max().unwrap_or(0);
            let mut shown = 0usize;
            let mut rows = 0usize;
            for k in 0..n {
                let row: Vec<Option<u32>> = cols.iter().map(|c| c.get(k).copied()).collect();
                if row.iter().all(|w| *w == row[0]) {
                    continue;
                }
                rows += 1;
                let mut outs = Vec::new();
                for j in 1..row.len().saturating_sub(1) {
                    if let (Some(a), Some(b), Some(c)) = (row[j - 1], row[j], row[j + 1]) {
                        if outlier(a, b, c) {
                            outs.push(format!("OUT@{}", flips[ds[j].0].0));
                        }
                    }
                }
                flagged += outs.len();
                if shown < 48 || !outs.is_empty() {
                    shown += 1;
                    let cells: Vec<String> = row.iter().map(|w| w.map_or("-".to_string(), |w| format!("{w:08x}"))).collect();
                    let _ = writeln!(s, "    {name}[{k}]: {}{}{}", cells.join(" "), if outs.is_empty() { "" } else { "  <== " }, outs.join(" "));
                    lines += 1;
                }
            }
            if rows > shown {
                let _ = writeln!(s, "    ({name}: {rows} differing rows, {shown} shown: the first 48 and the flagged ones)");
                lines += 1;
            }
            let hs: Vec<String> = vs.iter().map(|v| v.map_or("-".to_string(), |v| format!("{:x}", rest(v)))).collect();
            if hs.iter().any(|h| *h != hs[0]) {
                let _ = writeln!(s, "    {name} rest hash (beyond the shown words): {}  (differs)", hs.join(" "));
                lines += 1;
            }
        }
        let rs: Vec<String> = vs.iter().map(|v| v.map_or("-".to_string(), |v| format!("{:?}", v.reads))).collect();
        if rs.iter().any(|r| *r != rs[0]) {
            let _ = writeln!(s, "    reads ranges differ between flips (listed above)");
            lines += 1;
        }
        let nin = ds.iter().map(|(_, d)| d.inputs.len()).max().unwrap_or(0);
        for j in 0..nin {
            let hs: Vec<Option<(u64, u64, Option<u64>)>> = ds.iter().map(|(_, d)| d.inputs.get(j).map(|i| (i.base, i.h0, i.hg))).collect();
            if hs.iter().all(|h| *h == hs[0]) {
                continue;
            }
            let i0 = ds.iter().find_map(|(_, d)| d.inputs.get(j)).unwrap();
            let kind = ["formatted", "raw", "index"][i0.kind.min(2) as usize];
            let cells: Vec<String> = hs.iter().map(|h| h.map_or("-".to_string(), |(b, h0, hg)| format!("{b:#x}:{h0:#x}/{}", hg.map_or("-".to_string(), |h| format!("{h:#x}"))))).collect();
            let mut outs = Vec::new();
            for q in 1..hs.len().saturating_sub(1) {
                if let (Some(a), Some(b), Some(c)) = (hs[q - 1], hs[q], hs[q + 1]) {
                    if a.1 == c.1 && b.1 != a.1 {
                        outs.push(format!("H0 OUT@{}", flips[ds[q].0].0));
                    }
                    if a.2.is_some() && a.2 == c.2 && b.2 != a.2 {
                        outs.push(format!("Hg OUT@{}", flips[ds[q].0].0));
                    }
                }
            }
            flagged += outs.len();
            let _ = writeln!(s, "    input {j} ({kind} stage {} prog {:#x} {}) base:H0/Hg: {}{}{}", i0.stage, i0.prog, i0.place, cells.join(" "), if outs.is_empty() { "" } else { "  <== " }, outs.join(" "));
            lines += 1;
        }
    }
    let n = groups.values().filter(|g| g.len() >= 2).count();
    let _ = writeln!(s, "{n} same-draw groups seen in at least two flips; {flagged} outlier flags");
}
