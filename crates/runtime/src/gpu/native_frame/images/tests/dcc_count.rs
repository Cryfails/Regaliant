//! Test tool (CPU only, no GPU device, no game, no replay): how often a draw or dispatch of a saved frame uses a surface with DCC or HTILE
//! after a recorded write over that surface's data bytes. This is the number of new refusals `image_guest_bytes_compressed` the mark of
//! `images/refill.rs` `refill_mark` makes where a compressed surface was not marked before (a write there was neither refilled nor refused).
//!
//! The walk is the census's (`census.rs`): the saved frame's blocks are mapped, the native reader walks every queue, and at each draw and
//! dispatch the native stage decode resolves the descriptors the stages read (the same code the replay runs). The writes the engine is told of
//! (`ImageStore::memory_written`) are the CP writes, DMA copies and fills the reader makes on the host (recorded by `Rec` below) and the buffers
//! a draw's or dispatch's shader writes (a V# or global base the plan marks written, over its extent).
//!
//! What it counts, per frame, and how far it can be trusted:
//! - a surface is compressed when any use of it in the frame is: a colour target with CB_COLORn_INFO bit 28 (DCC), a depth target with
//!   DB_Z_INFO bit 29 (HTILE), a T# with word 6 bit 21 (compression enable, `tsharp.rs` `DCC_ENABLE`). Every use of that base is then a use of the
//!   compressed surface (the store keys surfaces by base, and a mark of the surface refuses any view of a marked cell).
//! - a use is *refused* when some write over the surface's guest range lies between the surface's first use of the frame and this use (the surface
//!   existed when the write was told to the store, so it is marked; a write before the first use is not, the image is made from the arena after it).
//! - a refused use is a *same group candidate* when the surface's previous use was by a draw and every command from it to this one is a draw on the
//!   same queue binding the same targets (the draw lane's group would hold the surface across the write; the lane ends it, `refill_owed`).
//!
//! Rule P1 (`images/refill_overwrite.rs`) is counted too: a dispatch use whose program only stores to the image (no load, no image atomic), whose store
//! proof (`storeproof::dispatch_rects`, a direct launch of whole groups from the origin) covers every texel of the one level and every layer its T#
//! views, and whose surface is that one level (T# `max_mip` 0, base level 0), drops the marks of the writes before it (`p1_cleared`, `live_p1_cleared`):
//! it is not refused, and the later uses are refused only by writes after it. A surface of several levels, a multi-level view or a store the proof
//! does not hold is never counted as cleared (the scan's unit is the surface: fewer clears, more refusals than the engine).
//!
//! Upper bound: the unit is the surface, not the (level, layer) cell (a use whose view misses the written cells is not refused by the engine), a
//! write is told whole by its extent (a V# extent may exceed what the shader writes), and a whole clear of the surface after the write (which
//! clears its mark) is not seen on the CPU. A write by a shader through a global base without a proven extent is counted apart and not placed.
//!
//! Cost: nothing here is in a frame path (test build only).

use crate::gpu::desc::Resolved;
use crate::gpu::native_frame::census::{self, MirrorHost, VersionedBlocks, clean_copy, map_frame};
use crate::gpu::native_frame::effects::{FlipInfo, Host, LabelBook};
use crate::gpu::native_frame::file_host::{FileHost, Save};
use crate::gpu::native_frame::images::target_spec::{color_target_spec, depth_target_spec, target_bytes};
use crate::gpu::native_frame::reader::{CommandCtx, CommandHook, Reader};
use crate::gpu::native_frame::stagedecode::{self, NativeStages};
use crate::gpu::native_frame::trace;
use crate::hle::libs::agc_cmd::op;
use parking_lot::Mutex;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// T# word 6 bit 21: compression enable (`images/tsharp.rs` `DCC_ENABLE`, RDNA2 ISA Table 45).
const T_COMPRESSION: u32 = 1 << 21;

/// One draw or dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Cmd {
    queue: u32,
    dispatch: bool,
    /// The bases of the targets a draw binds (colour slots then depth); empty for a dispatch.
    sig: Vec<u64>,
}

/// One use of a surface by a command: (surface base, the surface's bytes, command index, is a compressed use, rule P1 drops the marks at it).
#[derive(Clone, Copy, Debug)]
pub(super) struct Use {
    base: u64,
    len: u64,
    cmd: usize,
    compressed: bool,
    clears: bool,
}

/// One recorded write over guest memory: (time, base, bytes, by a shader).
#[derive(Clone, Copy, Debug)]
pub(super) struct Write {
    time: u64,
    base: u64,
    len: u64,
    shader: bool,
}

/// The time of a command's uses, and of the writes its shaders make after them.
fn use_time(cmd: usize) -> u64 {
    2 * cmd as u64 + 1
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Counts {
    pub draws: u64,
    pub dispatches: u64,
    pub compressed_surfaces: u64,
    pub uses: u64,
    /// Writes (CP, DMA, fill; shader buffer writes) meeting some compressed surface, after its first use of the frame.
    pub writes_cp: u64,
    pub writes_shader: u64,
    /// Compressed surfaces some write met after their first use / only before it.
    pub surfaces_written_after: u64,
    pub surfaces_written_before_only: u64,
    /// Commands with a refused use.
    pub refused_draws: u64,
    pub refused_dispatches: u64,
    /// Of those, the draws that are a same group candidate.
    pub refused_in_group: u64,
    /// The uses rule P1 cleared that the marks would have refused, and those that would have been refused if every compressed surface already
    /// existed when the frame began.
    pub p1_cleared: u64,
    pub live_p1_cleared: u64,
    /// The commands that would be refused if every compressed surface already existed when the frame began (a frame after the first of a run:
    /// a write before the surface's first use of the frame marks the surface the earlier frame made): draws, dispatches.
    pub live_draws: u64,
    pub live_dispatches: u64,
    /// Per compressed surface: (bytes, uses, writes meeting it, earliest and latest such write's time or u64::MAX, first use time, refused uses,
    /// refused uses if the surface existed before the frame).
    pub per_surface: BTreeMap<u64, (u64, u64, u64, u64, u64, u64, u64, u64)>,
}

/// The counts of one frame's commands, uses and writes (pure).
pub(super) fn count(cmds: &[Cmd], uses: &[Use], writes: &[Write]) -> Counts {
    let mut c = Counts::default();
    for m in cmds {
        if m.dispatch {
            c.dispatches += 1;
        } else {
            c.draws += 1;
        }
    }
    let compressed: BTreeSet<u64> = uses.iter().filter(|u| u.compressed).map(|u| u.base).collect();
    c.compressed_surfaces = compressed.len() as u64;
    let (mut refused, mut in_group, mut live): (HashSet<usize>, HashSet<usize>, HashSet<usize>) = (HashSet::new(), HashSet::new(), HashSet::new());
    for &base in &compressed {
        let mine: Vec<&Use> = uses.iter().filter(|u| u.base == base).collect();
        c.uses += mine.len() as u64;
        let len = mine.iter().map(|u| u.len).max().unwrap_or(0);
        let first = mine.iter().map(|u| use_time(u.cmd)).min().unwrap_or(0);
        let meeting: Vec<&Write> = writes.iter().filter(|w| w.len > 0 && w.base < base.saturating_add(len) && base < w.base.saturating_add(w.len)).collect();
        let after: Vec<&&Write> = meeting.iter().filter(|w| w.time > first).collect();
        if !after.is_empty() {
            c.surfaces_written_after += 1;
        } else if !meeting.is_empty() {
            c.surfaces_written_before_only += 1;
        }
        for w in &after {
            if w.shader {
                c.writes_shader += 1;
            } else {
                c.writes_cp += 1;
            }
        }
        let mut sorted = mine.clone();
        sorted.sort_by_key(|u| u.cmd);
        let (mut hits, mut live_hits) = (0u64, 0u64);
        let earliest = meeting.iter().map(|w| w.time).min().unwrap_or(u64::MAX);
        // The time of the last use that dropped the marks (rule P1): only writes after it are owed.
        let (mut cleared_at, mut live_cleared_at) = (-1i64, -1i64);
        for (k, u) in sorted.iter().enumerate() {
            let t = use_time(u.cmd);
            let live_owed = meeting.iter().any(|w| w.time as i64 > live_cleared_at && w.time < t);
            if live_owed {
                if u.clears {
                    c.live_p1_cleared += 1;
                } else {
                    live_hits += 1;
                    live.insert(u.cmd);
                }
            }
            if u.clears {
                live_cleared_at = t as i64;
            }
            let owed = after.iter().any(|w| w.time as i64 > cleared_at && w.time < t);
            if u.clears {
                cleared_at = t as i64;
            }
            if k == 0 || !owed {
                continue;
            }
            if u.clears {
                c.p1_cleared += 1;
                continue;
            }
            hits += 1;
            refused.insert(u.cmd);
            // The surface's previous use and the commands between: the draw lane's group across the write.
            let prev = sorted[k - 1].cmd;
            let here = &cmds[u.cmd];
            let group = !here.dispatch
                && !cmds[prev].dispatch
                && cmds[prev..=u.cmd].iter().all(|m| !m.dispatch && m.queue == here.queue && m.sig == here.sig)
                && after.iter().any(|w| w.time > use_time(prev) && w.time < t);
            if group {
                in_group.insert(u.cmd);
            }
        }
        let latest = meeting.iter().map(|w| w.time).max().unwrap_or(u64::MAX);
        c.per_surface.insert(base, (len, sorted.len() as u64, meeting.len() as u64, earliest, latest, first, hits, live_hits));
    }
    c.refused_draws = refused.iter().filter(|&&i| !cmds[i].dispatch).count() as u64;
    c.refused_dispatches = refused.iter().filter(|&&i| cmds[i].dispatch).count() as u64;
    c.refused_in_group = in_group.len() as u64;
    c.live_draws = live.iter().filter(|&&i| !cmds[i].dispatch).count() as u64;
    c.live_dispatches = live.iter().filter(|&&i| cmds[i].dispatch).count() as u64;
    c
}

// ---------------------------------------------------------------------------------------------
// The walk
// ---------------------------------------------------------------------------------------------

/// The census's mirror host, noting the writes the reader makes (CP writes, DMA copies and fills) with the number of commands walked so far.
struct Rec {
    inner: MirrorHost,
    walked: Arc<AtomicU64>,
    writes: Arc<Mutex<Vec<Write>>>,
}

impl Rec {
    fn note(&self, base: u64, len: u64) {
        let time = 2 * self.walked.load(Ordering::Relaxed);
        self.writes.lock().push(Write { time, base, len, shader: false });
    }
}

impl Host for Rec {
    fn valid(&self, a: u64, len: u64) -> bool {
        self.inner.valid(a, len)
    }
    fn mapped(&self, a: u64, len: u64) -> bool {
        self.inner.mapped(a, len)
    }
    fn rd32(&self, a: u64) -> u32 {
        self.inner.rd32(a)
    }
    fn rd64(&self, a: u64) -> u64 {
        self.inner.rd64(a)
    }
    fn wr32(&self, a: u64, v: u32) {
        self.note(a, 4);
        self.inner.wr32(a, v);
    }
    fn wr64(&self, a: u64, v: u64) {
        self.note(a, 8);
        self.inner.wr64(a, v);
    }
    fn fill32(&self, a: u64, v: u32, dwords: u64) {
        self.note(a, dwords.saturating_mul(4));
        self.inner.fill32(a, v, dwords);
    }
    fn copy(&self, dst: u64, src: u64, bytes: u64) {
        self.note(dst, bytes);
        self.inner.copy(dst, src, bytes);
    }
    fn clock(&self) -> u64 {
        self.inner.clock()
    }
    fn shutting_down(&self) -> bool {
        self.inner.shutting_down()
    }
    fn eop(&self, ctx: u32) {
        self.inner.eop(ctx)
    }
    fn flip(&self, handle: i32, index: i32, arg: i64) -> Result<FlipInfo, i32> {
        self.inner.flip(handle, index, arg)
    }
    fn display_busy(&self, handle: i32, index: i32) -> bool {
        self.inner.display_busy(handle, index)
    }
    fn note_flip(&self) -> u64 {
        self.inner.note_flip()
    }
    fn pause(&self, spins: u32) {
        self.inner.pause(spins)
    }
    fn wait_budget(&self) -> Duration {
        self.inner.wait_budget()
    }
}

/// For each resource of a dispatch: whether rule P1 would drop the marks at its use (a storage image the program only stores to, whose stores are proven
/// to cover every texel of its one level and each layer of its view; see the module text). `payload`: DISPATCH_DIRECT's dimensions and initiator.
fn p1_clears(d: &stagedecode::DispatchStage, regs: &crate::gpu::native_frame::regs::Regs, payload: &[u32]) -> Vec<bool> {
    use crate::gpu::native_frame::compute::{REG_NUM_THREAD_X, REG_RSRC2, REG_START_X, REG_USER_DATA, INITIATOR_USE_THREAD_DIMENSIONS};
    use crate::gpu::native_frame::regs::Space;
    use crate::gpu::native_frame::storeproof;
    let mut out = vec![false; d.plan.resources.len()];
    // A direct launch only (no arguments buffer): the packet carries the three dimensions and the initiator.
    let (Some(&dx), Some(&dy), Some(&dz), Some(&init)) = (payload.first(), payload.get(1), payload.get(2), payload.get(3)) else { return out };
    let mut local = [0u32; 3];
    for (k, l) in local.iter_mut().enumerate() {
        let w = regs.get(Space::Sh, REG_NUM_THREAD_X + k as u32);
        if w >> 16 != 0 {
            return out;
        }
        *l = w & 0xFFFF;
    }
    let start = [regs.get(Space::Sh, REG_START_X), regs.get(Space::Sh, REG_START_X + 1), regs.get(Space::Sh, REG_START_X + 2)];
    let mut groups = [dx, dy, dz];
    let mut whole_threads = true;
    if init & INITIATOR_USE_THREAD_DIMENSIONS != 0 {
        for k in 0..3 {
            whole_threads &= groups[k] % local[k].max(1) == 0;
            groups[k] = groups[k].div_ceil(local[k].max(1));
        }
    }
    let whole_groups = start == [0, 0, 0] && whole_threads && !groups.contains(&0);
    let rsrc2 = regs.get(Space::Sh, REG_RSRC2);
    let user_sgprs = (rsrc2 >> 1) & 0x1F;
    let user: Vec<u32> = (0..user_sgprs).map(|i| regs.get(Space::Sh, REG_USER_DATA + i)).collect();
    for (i, r) in d.plan.resources.iter().enumerate() {
        if r.kind != rdna::analysis::ResKind::Image || !r.written || r.read || r.atomic {
            continue;
        }
        let Some(Resolved::Image(t)) = d.resources.get(i) else { continue };
        if t.max_mip != 0 || t.base_level != 0 || !matches!(t.ty, 8 | 9 | 12 | 13) {
            continue;
        }
        let Ok(shapes) = storeproof::prove(&d.code.insts, &d.plan, i, rsrc2) else { continue };
        let layers = match t.ty {
            13 | 12 => (t.base_array, t.depth.max(1).saturating_sub(t.base_array).max(1)),
            _ => (0, 1),
        };
        let rects: Vec<(u32, crate::gpu::native_frame::images::CoverRect)> = storeproof::dispatch_rects(&shapes, &user, groups, local, whole_groups, layers).into_iter().filter(|r| r.1 == 0).map(|(y, _, r)| (y, r)).collect();
        let covered = crate::gpu::native_frame::images::covered_layers_of((t.width, t.height), &rects);
        out[i] = (layers.0..layers.0 + layers.1).all(|y| covered.contains(&y));
    }
    out
}

struct Walk {
    stages: NativeStages,
    mem: Arc<VersionedBlocks>,
    headers: HashSet<u64>,
    walked: Arc<AtomicU64>,
    writes: Arc<Mutex<Vec<Write>>>,
    cmds: Vec<Cmd>,
    uses: Vec<Use>,
    /// Shader writes through a global base whose extent is not proven.
    unplaced: u64,
}

impl Walk {
    fn note_header(&mut self, addr: u64) {
        if self.headers.insert(addr) {
            let _ = census::locate_header(addr);
        }
    }

    /// The uses and shader writes of one stage's resolved resources.
    fn resources(&mut self, plan: &rdna::analysis::Plan, resources: &[Resolved], cmd: usize, clears: &[bool]) {
        let time = use_time(cmd) + 1;
        for (i, r) in resources.iter().enumerate() {
            let written = plan.resources.get(i).is_some_and(|p| p.written);
            match r {
                Resolved::Image(t) => self.texture(t, cmd, clears.get(i).copied().unwrap_or(false)),
                Resolved::ImageTable(e) => e.iter().flatten().for_each(|t| self.texture(t, cmd, false)),
                Resolved::Buffer(v) if written => self.writes.lock().push(Write { time, base: v.base, len: v.extent(), shader: true }),
                Resolved::Global(base, n) if written => match n.or(plan.resources.get(i).and_then(|p| p.proven_extent).map(u64::from)) {
                    Some(len) => self.writes.lock().push(Write { time, base: *base, len, shader: true }),
                    None => self.unplaced += 1,
                },
                _ => {}
            }
        }
    }

    fn texture(&mut self, t: &crate::gpu::desc::Tsharp, cmd: usize, clears: bool) {
        if t.base == 0 {
            return;
        }
        if let Ok(range) = crate::gpu::native_frame::images::texture_bytes(&t.raw) {
            self.uses.push(Use { base: range.base, len: range.len, cmd, compressed: t.raw[6] & T_COMPRESSION != 0, clears });
        }
    }

    fn on_command(&mut self, c: &CommandCtx) {
        let cmd = self.cmds.len();
        self.walked.store(cmd as u64 + 1, Ordering::Relaxed);
        let dispatch = matches!(c.opcode, op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT);
        let clean = clean_copy(c.regs);
        let versioned = self.mem.clone();
        let mem = versioned.mem(c.queue, c.submit);
        let mut sig = Vec::new();
        if dispatch {
            let addr = stagedecode::compute_addr(&clean.0);
            if addr != 0 {
                self.note_header(addr);
                if let Ok(d) = self.stages.dispatch_stage(&clean.0, &mem) {
                    let clears = if c.opcode == op::DISPATCH_DIRECT { p1_clears(&d, &clean.0, c.payload) } else { Vec::new() };
                    self.resources(&d.plan, &d.resources, cmd, &clears);
                }
            }
        } else {
            let (es, ps) = (stagedecode::vertex_addr(&clean.0), stagedecode::pixel_addr(&clean.0));
            if es != 0 {
                self.note_header(es);
                if let Ok(s) = self.stages.vertex_stage(&clean.0, &mem, None) {
                    let plan = s.tr.plan.clone();
                    self.resources(&plan, &s.resources, cmd, &[]);
                }
            }
            if ps != 0 {
                self.note_header(ps);
                if let Ok(Some(s)) = self.stages.pixel_stage(&clean.0, &mem) {
                    let plan = s.tr.plan.clone();
                    self.resources(&plan, &s.resources, cmd, &[]);
                }
            }
            // The targets, bound as `census.rs` `targets_of` reads them (a slot with a format and a target mask nibble).
            let raw = |a: u32| c.regs.ctx.get(((a - 0x28000) / 4) as usize).copied().unwrap_or(census::UNSET);
            let mask = raw(0x28238);
            for slot in 0..8u32 {
                let info = raw(0x28C70 + 0x3C * slot);
                if info == census::UNSET || (info >> 2) & 0x1F == 0 || mask != census::UNSET && (mask >> (4 * slot)) & 0xF == 0 {
                    continue;
                }
                if let Ok(spec) = color_target_spec(&clean.0, slot) {
                    if let Ok(r) = target_bytes(&spec, false) {
                        self.uses.push(Use { base: r.base, len: r.len, cmd, compressed: spec.compressed, clears: false });
                        sig.push(r.base);
                    }
                }
            }
            if let Ok(spec) = depth_target_spec(&clean.0) {
                if let Ok(r) = target_bytes(&spec, true) {
                    self.uses.push(Use { base: r.base, len: r.len, cmd, compressed: spec.compressed, clears: false });
                    sig.push(r.base);
                }
            }
        }
        self.cmds.push(Cmd { queue: c.queue, dispatch, sig });
    }
}

struct Hook {
    shared: Arc<Mutex<Walk>>,
}

impl CommandHook for Hook {
    fn command(&mut self, c: &CommandCtx) {
        self.shared.lock().on_command(c);
    }
}

fn walk_records(records: &[trace::Record], host: Arc<dyn Host>, put: &dyn Fn(u64, &[u32]), shared: &Arc<Mutex<Walk>>, seeds: &[(u32, crate::gpu::native_frame::savefmt::RegSeed)]) {
    let book = Arc::new(LabelBook::default());
    let mut readers: Vec<Reader> = Vec::new();
    for r in records {
        let i = match readers.iter().position(|x| x.queue == r.queue) {
            Some(i) => i,
            None => {
                let name = if r.queue == crate::gpu::GFX { "gfx".to_string() } else { format!("acb{:#x}", r.queue) };
                let mut rd = Reader::new(&name, r.queue, r.queue != crate::gpu::GFX, host.clone(), book.clone());
                rd.regs.ctx.fill(census::UNSET);
                rd.regs.sh.fill(census::UNSET);
                rd.regs.uc.fill(census::UNSET);
                if let Some((_, seed)) = seeds.iter().find(|(q, _)| *q == r.queue) {
                    rd.seed(seed);
                }
                rd.hook = Some(Box::new(Hook { shared: shared.clone() }));
                readers.push(rd);
                readers.len() - 1
            }
        };
        match r.kind {
            trace::KIND_SUBMISSION_START => readers[i].counts.submits += 1,
            trace::KIND_INDIRECT_BUFFER | trace::KIND_SUBMISSION_BUFFER => {
                put(r.base, &r.words);
                if r.kind == trace::KIND_SUBMISSION_BUFFER {
                    readers[i].run(r.base, r.words.len() as u32);
                }
            }
            _ => {}
        }
    }
}

/// One frame of a save: the TSV text (a header line is the caller's).
fn scan_frame(dir: &Path, frame: usize) -> Result<String, String> {
    let save = Arc::new(Save::open(dir)?);
    if frame >= save.meta.frames {
        return Err(format!("frame {frame} is not in this save ({} frames)", save.meta.frames));
    }
    let host = Arc::new(FileHost::new(save.clone(), frame)?);
    let (_blocks, _bytes, _problems) = map_frame(&save, frame)?;
    host.reset(frame)?;
    let records = save.records(frame).map_err(|e| format!("trace: {e}"))?;
    let mem = Arc::new(VersionedBlocks::of_frame(&save, frame, &records)?);
    let (walked, writes) = (Arc::new(AtomicU64::new(0)), Arc::new(Mutex::new(Vec::new())));
    let shared = Arc::new(Mutex::new(Walk {
        stages: NativeStages::with_device(false, stagedecode::DeviceFacts::default()),
        mem,
        headers: HashSet::new(),
        walked: walked.clone(),
        writes: writes.clone(),
        cmds: Vec::new(),
        uses: Vec::new(),
        unplaced: 0,
    }));
    let rec: Arc<dyn Host> = Arc::new(Rec { inner: MirrorHost { inner: host.clone() }, walked, writes: writes.clone() });
    let h2 = host.clone();
    let seeds = save.regs(frame)?;
    walk_records(&records, rec, &move |a, w| h2.put(a, w), &shared, seeds.as_deref().unwrap_or(&[]));
    let walk = Arc::try_unwrap(shared).map_err(|_| "walk still shared".to_string())?.into_inner();
    let w = writes.lock().clone();
    let c = count(&walk.cmds, &walk.uses, &w);
    let name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut out = format!(
        "{name}\t{frame}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
        c.draws,
        c.dispatches,
        c.compressed_surfaces,
        c.uses,
        w.len(),
        c.writes_cp,
        c.writes_shader,
        c.surfaces_written_after,
        c.surfaces_written_before_only,
        c.refused_draws,
        c.refused_dispatches,
        c.refused_in_group,
        c.live_draws,
        c.live_dispatches,
        walk.unplaced,
        c.p1_cleared,
        c.live_p1_cleared
    );
    for (base, (len, uses, writes, first_w, last_w, first_use, hits, live_hits)) in &c.per_surface {
        let t = |v: &u64| if *v == u64::MAX { "-".to_string() } else { v.to_string() };
        out.push_str(&format!("#surface\t{name}\t{frame}\t{base:#x}\t{len:#x}\t{uses}\t{writes}\t{}\t{}\t{first_use}\t{hits}\t{live_hits}\n", t(first_w), t(last_w)));
    }
    Ok(out)
}

/// One real frame, only when `DS_DCCCOUNT_SAVE` names a save: `DS_DCCCOUNT_FRAME` (default 0), `DS_DCCCOUNT_OUT` the text file (new). Ignored
/// by default: it maps the frame's blocks into this process (up to a few GB) and takes minutes.
#[test]
#[ignore]
fn dcc_count_run() {
    let save = std::env::var("DS_DCCCOUNT_SAVE").expect("DS_DCCCOUNT_SAVE");
    let frame: usize = std::env::var("DS_DCCCOUNT_FRAME").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let out = std::env::var("DS_DCCCOUNT_OUT").expect("DS_DCCCOUNT_OUT");
    let t = std::time::Instant::now();
    let text = scan_frame(Path::new(&save), frame).expect("scan");
    let tmp = format!("{out}.new");
    std::fs::write(&tmp, format!("{text}#seconds\t{:.1}\n", t.elapsed().as_secs_f64())).expect("write");
    std::fs::rename(&tmp, &out).expect("rename");
}

#[cfg(test)]
mod unit {
    use super::*;

    fn draw(queue: u32, sig: &[u64]) -> Cmd {
        Cmd { queue, dispatch: false, sig: sig.to_vec() }
    }

    fn dispatch() -> Cmd {
        Cmd { queue: 1, dispatch: true, sig: Vec::new() }
    }

    fn u(base: u64, len: u64, cmd: usize, compressed: bool) -> Use {
        Use { base, len, cmd, compressed, clears: false }
    }

    const S: u64 = 0x10_0000;

    #[test]
    fn a_write_after_the_first_use_refuses_the_later_uses_and_one_before_it_refuses_none() {
        let cmds = vec![draw(0, &[S]), draw(0, &[S]), draw(0, &[S])];
        let uses = vec![u(S, 0x1000, 0, true), u(S, 0x1000, 1, true), u(S, 0x1000, 2, true)];
        // A CP write over the surface between the first and second draw (time 2 * 1 = after command 0 walked, before command 1's uses).
        let w = [Write { time: 2, base: S + 0x10, len: 4, shader: false }];
        let c = count(&cmds, &uses, &w);
        assert_eq!((c.draws, c.compressed_surfaces, c.uses, c.surfaces_written_after, c.writes_cp), (3, 1, 3, 1, 1));
        assert_eq!((c.refused_draws, c.refused_dispatches, c.refused_in_group), (2, 0, 1), "draws 1 and 2 are refused; only draw 1 spans the write in a group");
        // Must change nothing: the same write before the first use (the image is made from the arena after it), a write elsewhere, no write.
        for w in [vec![Write { time: 0, base: S, len: 4, shader: false }], vec![Write { time: 2, base: S + 0x1000, len: 4, shader: false }], vec![]] {
            let c = count(&cmds, &uses, &w);
            assert_eq!((c.refused_draws, c.refused_dispatches, c.refused_in_group, c.surfaces_written_after), (0, 0, 0, 0), "{w:?}");
        }
        // A frame after the first of a run: the surface existed, so the write before its first use marked it and all three uses are refused.
        let c = count(&cmds, &uses, &[Write { time: 0, base: S, len: 4, shader: false }]);
        assert_eq!((c.live_draws, c.live_dispatches, c.surfaces_written_before_only), (3, 0, 1));
        assert_eq!(count(&cmds, &uses, &[]).live_draws, 0);
    }

    #[test]
    fn a_use_that_overwrites_the_surface_whole_drops_the_marks_before_it_and_later_writes_mark_again() {
        let cmds = vec![draw(0, &[S]), dispatch(), draw(0, &[S]), draw(0, &[S])];
        let w = [Write { time: 2, base: S + 0x10, len: 4, shader: false }];
        let mut uses = vec![u(S, 0x1000, 0, true), u(S, 0x1000, 1, true), u(S, 0x1000, 2, true), u(S, 0x1000, 3, true)];
        // Without the rule: the three uses after the write are refused (the dispatch, and the draws 2 and 3).
        let c = count(&cmds, &uses, &w);
        assert_eq!((c.refused_draws, c.refused_dispatches, c.p1_cleared), (2, 1, 0));
        // The dispatch use overwrites the surface whole: it is cleared (not refused) and the draws after it are not refused.
        uses[1].clears = true;
        let c = count(&cmds, &uses, &w);
        assert_eq!((c.refused_draws, c.refused_dispatches, c.p1_cleared), (0, 0, 1));
        // A write after the clearing use marks again: the draw after the write is refused, the one before it is not.
        let w2 = [w[0], Write { time: 6, base: S, len: 4, shader: false }];
        let c = count(&cmds, &uses, &w2);
        assert_eq!((c.refused_draws, c.refused_dispatches, c.p1_cleared), (1, 0, 1));
        // Must change nothing: a clearing use with no write before it clears nothing, and a surface that is not compressed is not counted.
        let c = count(&cmds, &uses, &[]);
        assert_eq!((c.refused_draws, c.refused_dispatches, c.p1_cleared, c.live_p1_cleared), (0, 0, 0, 0));
        // A frame after the first of a run: a write before the first use marks the surface the earlier frame made; the clearing use clears it.
        let c = count(&cmds, &uses, &[Write { time: 0, base: S, len: 4, shader: false }]);
        assert_eq!((c.live_draws, c.live_dispatches, c.live_p1_cleared), (1, 0, 1), "the first use is owed the write, the clearing use drops it and the draws after it are not: {c:?}");
    }

    #[test]
    fn a_surface_with_no_compressed_use_is_not_counted_and_a_dispatch_is_never_a_group() {
        let cmds = vec![draw(0, &[S]), dispatch(), draw(0, &[S])];
        let w = [Write { time: 2, base: S, len: 8, shader: true }];
        let plain = vec![u(S, 0x1000, 0, false), u(S, 0x1000, 2, false)];
        assert_eq!(count(&cmds, &plain, &w).refused_draws, 0);
        // One compressed use makes every use of the base a use of the compressed surface; the dispatch between ends the candidate group.
        let mixed = vec![u(S, 0x1000, 0, false), u(S, 0x1000, 1, false), u(S, 0x1000, 2, true)];
        let c = count(&cmds, &mixed, &w);
        assert_eq!((c.refused_draws, c.refused_dispatches, c.refused_in_group, c.writes_shader), (1, 1, 0, 1), "{c:?}");
        let mixed = vec![u(S, 0x1000, 0, false), u(S, 0x1000, 2, true)];
        let c = count(&cmds, &mixed, &w);
        assert_eq!((c.refused_draws, c.refused_in_group), (1, 0));
    }
}
