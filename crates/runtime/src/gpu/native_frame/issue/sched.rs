//! Lane A: the deterministic multi-queue walk (seam walk steps 2 to 5).
//!
//! Every queue's reader runs on its own thread, but only one runs at a time: the baton passes in a fixed order, so
//! the same save gives the same walk every run and the commands reach the recorder in one order. A queue runs until
//! it reaches a wait whose word is not yet written; the baton then goes to the next queue in the trace's order that
//! can go on. A queue can go on when it never ran yet, or when anything was written or recorded since it blocked.
//!
//! The reader's own wait loop is the yield point (`Host::pause`). A reader that needs a shader-written word from
//! the CPU view reports a hole. A queue whose wait cannot be met and that no other queue can help stops by name
//! (`wait_word_unfound`, the word's address); the other queues go on.
//!
//! What the reader writes to guest memory (WRITE_DATA, COPY_DATA, DMA_DATA, labels) goes to the CPU view at once and,
//! at its packet, into the recorder: runs of adjacent dwords are one write. Rendering is closed before it.

use super::arena::{GpuArena, LiveTable, Written};
use super::barrier::VkRecorder;
use super::seam::{Arena, BufRef, Ctx, DispatchConsumer, DrawConsumer, Hole, HoleSink, ImageStore, Io, Reasons, Recorder, ShaderStore, Unrun, hole};
use crate::gpu::native_frame::compute::{At, ComputeBook, DispatchPacket, DispatchSink, GuestRange, Lookup, ProgramRegistry, Verdict};
use crate::gpu::native_frame::effects::{FlipInfo, Host, LabelBook, Words};
use crate::gpu::native_frame::file_host::FileHost;
use crate::gpu::native_frame::reader::{CommandCtx, CommandHook, Reader};
use crate::gpu::native_frame::regs::Regs;
use crate::gpu::native_frame::savefmt::RegSeed;
use crate::hle::libs::agc_cmd::op;
use ash::vk;
use parking_lot::{Condvar, Mutex};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

// ---------------------------------------------------------------------------------------------
// The baton
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueueState {
    Ready,
    /// Blocked on a wait, when this many things had been written or recorded.
    Blocked(u64),
    Done,
    /// Cannot go on: its wait is not met and no other queue can help.
    Dead,
}

struct BatonState {
    turn: usize,
    q: Vec<QueueState>,
}

/// Which queue runs next.
#[derive(Debug, PartialEq, Eq)]
enum Next {
    /// A queue that can go on.
    Run(usize),
    /// Nobody can go on and this queue is blocked: it is declared dead.
    Kill(usize),
    Nobody,
}

pub struct Baton {
    m: Mutex<BatonState>,
    cv: Condvar,
    /// Writes and recorded commands so far: what lets a blocked queue try its wait again.
    epoch: AtomicU64,
}

impl Baton {
    pub fn new(queues: usize) -> Baton {
        Baton { m: Mutex::new(BatonState { turn: 0, q: vec![QueueState::Ready; queues] }), cv: Condvar::new(), epoch: AtomicU64::new(0) }
    }

    /// Something was written or recorded: blocked queues may try again.
    #[inline]
    pub fn progress(&self) {
        self.epoch.fetch_add(1, Ordering::Relaxed);
    }

    fn pick(s: &BatonState, me: usize, epoch: u64, kill: bool) -> Next {
        let n = s.q.len();
        for k in 1..n {
            let j = (me + k) % n;
            match s.q[j] {
                QueueState::Ready => return Next::Run(j),
                QueueState::Blocked(e) if e < epoch => return Next::Run(j),
                _ => {}
            }
        }
        if kill {
            for k in 1..n {
                let j = (me + k) % n;
                if matches!(s.q[j], QueueState::Blocked(_)) {
                    return Next::Kill(j);
                }
            }
        }
        Next::Nobody
    }

    /// Waits until it is queue `me`'s turn (a thread's first call).
    pub fn start(&self, me: usize) {
        let mut s = self.m.lock();
        while s.turn != me {
            self.cv.wait(&mut s);
        }
    }

    /// Queue `me`'s wait is not met: another queue runs. Returns when `me` runs again: true when it may poll its word
    /// again, false when it cannot go on (no queue can help it).
    pub fn block(&self, me: usize) -> bool {
        let mut s = self.m.lock();
        let epoch = self.epoch.load(Ordering::Relaxed);
        s.q[me] = QueueState::Blocked(epoch);
        match Self::pick(&s, me, epoch, false) {
            Next::Run(j) => {
                s.q[j] = QueueState::Ready;
                s.turn = j;
                self.cv.notify_all();
                while s.turn != me {
                    self.cv.wait(&mut s);
                }
                s.q[me] != QueueState::Dead
            }
            _ => {
                s.q[me] = QueueState::Dead;
                false
            }
        }
    }

    /// Queue `me` has no more to do (or cannot go on): the baton goes on. When every queue left is blocked and none
    /// can be helped, the first of them in order is declared dead and runs to its end.
    pub fn finish(&self, me: usize) {
        let mut s = self.m.lock();
        if s.q[me] != QueueState::Dead {
            s.q[me] = QueueState::Done;
        }
        let epoch = self.epoch.load(Ordering::Relaxed);
        match Self::pick(&s, me, epoch, true) {
            Next::Run(j) => {
                s.q[j] = QueueState::Ready;
                s.turn = j;
            }
            Next::Kill(j) => {
                s.q[j] = QueueState::Dead;
                s.turn = j;
            }
            Next::Nobody => {}
        }
        self.cv.notify_all();
    }

    pub fn is_dead(&self, me: usize) -> bool {
        self.m.lock().q[me] == QueueState::Dead
    }
}

// ---------------------------------------------------------------------------------------------
// The world the walk records into
// ---------------------------------------------------------------------------------------------

/// What the consumers did, by verdict.
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct Tally {
    /// Commands that ran with every input proven.
    pub done: u64,
    /// Commands that ran on data nothing proved (`--run-all` only; always 0 otherwise).
    pub tainted: u64,
    pub skipped: BTreeMap<&'static str, u64>,
}

impl Tally {
    pub fn note(&mut self, v: Verdict) {
        match v {
            Verdict::Done => self.done += 1,
            Verdict::Skip(n) | Verdict::SkipDetail(n, _) => *self.skipped.entry(n).or_default() += 1,
        }
    }

    /// [`Tally::note`] for a command the taint book says ran tainted.
    pub fn note_taint(&mut self, v: Verdict, tainted: bool) {
        if tainted && v == Verdict::Done {
            self.tainted += 1;
        } else {
            self.note(v);
        }
    }

    pub fn total(&self) -> u64 {
        self.done + self.tainted + self.skipped.values().sum::<u64>()
    }

    pub fn refused(&self) -> u64 {
        self.skipped.values().sum::<u64>()
    }
}

/// The holes of the frame, in the order they were named.
#[derive(Default)]
pub struct HoleBook(pub Vec<Hole>, pub Vec<(usize, Reasons)>);

impl HoleSink for HoleBook {
    fn hole(&mut self, h: Hole) {
        self.0.push(h);
    }

    fn also(&mut self, reasons: Reasons) {
        if let Some(last) = self.0.len().checked_sub(1) {
            self.1.push((last, reasons));
        }
    }
}

/// The consumers the walk calls: lanes B (draws), D (images), F (shaders) and G (dispatches) supply theirs.
pub struct Consumers {
    pub images: Box<dyn ImageStore>,
    pub shaders: Box<dyn ShaderStore>,
    pub draw: Box<dyn DrawConsumer>,
    pub dispatch: Box<dyn DispatchConsumer>,
}

/// Everything the walk touches, behind one lock. Fields are declared in drop order: the consumers (which may hold
/// device objects) go before the recorder and the arena.
/// RESEARCH PROBE: the USE code of a key-miss descriptor's words (the literal in `rdna::kernels::desc_resolve`).
const USE_KEYMISS_WORDS: u32 = 100;

/// `--run-all` STAND-IN (test side only, `stand_in:gpu_written_descriptor_words`): see `World::preseed`.
/// The rows of a `DS_PRESEED_OUT` file: `<purposes hex> <eight words hex>`, each descriptor once.
fn parse_preseed(text: &str) -> Vec<([u32; 8], u32)> {
    let mut list: Vec<([u32; 8], u32)> = Vec::new();
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let Some(purp) = it.next().and_then(|p| u32::from_str_radix(p.trim_start_matches("0x"), 16).ok()) else { continue };
        let w: Vec<u32> = it.filter_map(|x| u32::from_str_radix(x, 16).ok()).collect();
        if let Ok(w) = <[u32; 8]>::try_from(w) {
            if !list.contains(&(w, purp)) {
                list.push((w, purp));
            }
        }
    }
    list
}

pub struct World {
    pub images: Box<dyn ImageStore>,
    pub shaders: Box<dyn ShaderStore>,
    pub draw: Box<dyn DrawConsumer>,
    pub dispatch: Box<dyn DispatchConsumer>,
    pub rec: VkRecorder,
    pub holes: HoleBook,
    pub draws: Tally,
    pub dispatches: Tally,
    /// What the walk skipped that may have written memory (the consumers add to it; see [`Unrun`]).
    pub unrun: Unrun,
    /// The commands that ran tainted (`--run-all`), in the order they ran: the command and whether it is a dispatch.
    pub tainted_at: Vec<(At, bool)>,
    /// The commands refused (`--run-all` report): the command, whether it is a dispatch, the verdict and the hole it named.
    pub refused_at: Vec<(At, bool, &'static str, String)>,
    /// A CP write run (guest address, dwords) not yet recorded.
    pending: Option<(u64, Vec<u32>)>,
    pub arena: GpuArena,
}

impl World {
    pub fn new(arena: GpuArena, rec: VkRecorder, c: Consumers) -> World {
        World { images: c.images, shaders: c.shaders, draw: c.draw, dispatch: c.dispatch, rec, holes: HoleBook::default(), draws: Tally::default(), dispatches: Tally::default(), unrun: Unrun::default(), tainted_at: Vec::new(), refused_at: Vec::new(), pending: None, arena }
    }

    /// Runs `f` with the seam's context and the two consumers.
    pub fn with_ctx<R>(&mut self, f: impl FnOnce(&mut Ctx<'_>, &mut dyn DrawConsumer, &mut dyn DispatchConsumer) -> R) -> R {
        let World { images, shaders, draw, dispatch, rec, holes, arena, unrun, .. } = self;
        let (unknown, noted) = (unrun.unknown, unrun.log.len());
        let (ring, notes) = (rec.ring().address(), rec.ring().notes());
        let mut cx = Ctx::replay(Io { arena: &*arena, rec: &mut *rec as &mut dyn Recorder, holes: &mut *holes as &mut dyn HoleSink }, &mut **images, &**shaders, unrun);
        cx.ring = ring;
        cx.notes = Some(notes);
        let result = f(&mut cx, &mut **draw, &mut **dispatch);
        if unrun.unknown != unknown {
            images.memory_write_unknown();
        } else {
            for &(base, end, _) in &unrun.log[noted..] {
                images.memory_written(GuestRange { base, len: end - base });
            }
        }
        result
    }

    /// `--run-all` second pass: registers the descriptors of `PRESEED` (see there) in the bindless key table, each as the resolver
    /// looks it up: an S# as a sampler (and a compare sampler), a T# as a sampled view in the layouts of the purposes it asked.
    pub fn preseed(&mut self) {
        let list = std::env::var_os("DS_PRESEED_IN").and_then(|p| std::fs::read_to_string(p).ok()).map(|t| parse_preseed(&t)).unwrap_or_default();
        if list.is_empty() {
            return;
        }
        let mut seeded = Vec::new();
        let (mut ok, mut failed) = (0, 0);
        self.with_ctx(|cx, _, _| {
            for (w, purp) in &list {
                let purposes: Vec<u32> = (0..3).map(|j| (purp >> (8 * j)) & 0xff).filter(|&p| p != 0).collect();
                if matches!(purposes.first(), Some(4 | 5)) {
                    let s4 = [w[0], w[1], w[2], w[3]];
                    for (compare, smp) in [(false, cx.images.sampler(&s4)), (true, cx.images.sampler_compare_stand_in(&s4))] {
                        match (smp, crate::gpu::native_frame::bindless::table()) {
                            (Ok(smp), Ok(mut table)) => {
                                let _ = table.sampler(smp, Some(crate::gpu::native_frame::bindless::Key::ssharp(&s4, compare)));
                                ok += 1;
                            }
                            _ => failed += 1,
                        }
                    }
                } else {
                    let surf = match cx.images.texture(&mut cx.io, w, false) {
                        Ok(s) => s,
                        Err(e) => {
                            eprintln!("nv_preseed T# {w:08x?}: {e}");
                            failed += 1;
                            continue;
                        }
                    };
                    let t = crate::gpu::desc::Tsharp::decode(w);
                    let view_type = match t.ty {
                        10 => vk::ImageViewType::TYPE_3D,
                        11 => vk::ImageViewType::CUBE,
                        12 | 13 | 15 => vk::ImageViewType::TYPE_2D_ARRAY,
                        _ => vk::ImageViewType::TYPE_2D,
                    };
                    let Some(binding) = crate::gpu::native_frame::bindless::binding_of_view(view_type, surf.format, false) else {
                        failed += 1;
                        continue;
                    };
                    let Ok(mut table) = crate::gpu::native_frame::bindless::table() else { continue };
                    for p in purposes {
                        let (purpose, layout) = match p {
                            6 => (crate::gpu::native_frame::bindless::Purpose::SampledReadOnly, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                            1 => (crate::gpu::native_frame::bindless::Purpose::Sampled, vk::ImageLayout::GENERAL),
                            3 if surf.image_aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) => (crate::gpu::native_frame::bindless::Purpose::DepthRead, vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL),
                            _ => continue,
                        };
                        match table.sampled(surf.view, layout, binding, Some(crate::gpu::native_frame::bindless::Key::tsharp(w, purpose))) {
                            Ok(slot) => {
                                table.force_layout_ok(slot);
                                ok += 1;
                            }
                            Err(e) => {
                                eprintln!("nv_preseed T# key {e}");
                                failed += 1;
                            }
                        }
                    }
                }
                seeded.push(*w);
            }
        });
        eprintln!("nv_preseed: {} descriptors from the first pass, {ok} keys registered, {failed} failed", seeded.len());
    }

    /// Ends an open rendering instance (before anything the walk records itself).
    pub fn close_draw(&mut self) {
        self.with_ctx(|cx, draw, _| draw.close(cx));
    }

    /// Records the CP write run held back, at its place in the stream.
    pub fn flush_pending(&mut self) {
        let Some((addr, words)) = self.pending.take() else { return };
        self.close_draw();
        let r = GuestRange { base: addr, len: 4 * words.len() as u64 };
        if let Err(n) = self.cp_op(r, |rec, b| rec.cp_write(b, &words)) {
            self.holes.hole(Hole::new(n, addr));
            // The run is not on the device: what a later command reads of this range is not what the CP wrote.
            self.unrun.cmd = Unrun::NO_CMD;
            self.unrun.note(r);
        }
    }

    /// Runs a CP op on `r`: finds its device place (a new frame-space block is mapped into the recorder), runs `op`,
    /// and notes the bytes as written only after `op` succeeded.
    fn cp_op(&mut self, r: GuestRange, op: impl FnOnce(&mut VkRecorder, BufRef) -> Result<(), &'static str>) -> Result<(), &'static str> {
        // Whatever becomes of the write, a fill proven earlier no longer holds over it.
        self.images.memory_written(r);
        let (b, added) = self.arena.cp_target(r)?;
        if let Some((buffer, base, len)) = added {
            self.rec.add_run(buffer, base, len);
        }
        op(&mut self.rec, b)?;
        self.arena.note_cp_written(r);
        Ok(())
    }

    /// The holes the frame's shaders put in the refusal ring. Called once at frame close, after the final fence (replay
    /// and test builds).
    pub fn holes_after_fence(&mut self) {
        let (found, uses) = self.rec.ring().after_fence();
        self.holes.0.extend(found);
        // RESEARCH PROBE: the descriptors that missed the key table (replay only).
        {
            let mut jobs: BTreeMap<(u32, u32, u64), ([u32; 8], u64, u64)> = BTreeMap::new();
            for u in uses.iter().filter(|u| u.code == USE_KEYMISS_WORDS) {
                let (job, pair) = (u.extra as u32 / 8, u.extra as u32 % 8);
                let e = jobs.entry((u.seq, u.queue, u64::from(job))).or_insert(([0; 8], 0, u.extra >> 32));
                if pair < 4 {
                    e.0[2 * pair as usize] = u.addr as u32;
                    e.0[2 * pair as usize + 1] = (u.addr >> 32) as u32;
                } else {
                    e.1 = u.addr;
                }
            }
            let mut uniq: BTreeMap<[u32; 8], (u32, u32, u64, u64)> = BTreeMap::new();
            for ((seq, queue, _), (w, fa, purp)) in &jobs {
                uniq.entry(*w).or_insert((*seq, *queue, *fa, *purp));
            }
            let diag = std::env::var_os("DS_KEYMISS_DIAG").is_some();
            let all = crate::gpu::native_frame::bindless::existing().map(|tb| tb.probe_keys()).unwrap_or_default();
            // `DS_PRESEED_OUT=<file>` (run-all, test side): the first pass leaves the words for a second process (`DS_PRESEED_IN`).
            if self.unrun.run_all {
                if let Some(path) = std::env::var_os("DS_PRESEED_OUT") {
                    use std::io::Write;
                    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                        for (w, (_, _, _, purp)) in &uniq {
                            let _ = writeln!(f, "{:#x} {}", purp, w.iter().map(|x| format!("{x:08x}")).collect::<Vec<_>>().join(" "));
                        }
                    }
                }
            }
            for (w, (seq, queue, fa, purp)) in &uniq {
                let sampler = matches!(purp & 0xff, 4 | 5);
                if sampler {
                    // An S#: 4 words. The nearest sampler key by differing bits.
                    let near = all.iter().filter(|(_, p)| matches!(p, 4 | 5)).min_by_key(|(k, _)| (0..4).map(|i| (k[i] ^ w[i]).count_ones()).sum::<u32>());
                    if diag { eprintln!("nv_keymiss S# seq={seq} q={queue} at={fa:#x} purposes={purp:#x} words={:08x?} sampler_keys={}", &w[..4], all.iter().filter(|(_, p)| matches!(p, 4 | 5)).count()); }
                    if let Some((k, p)) = near {
                        if diag { eprintln!("nv_keymiss   nearest purpose={p} words={:08x?} xor={:08x?}", &k[..4], (0..4).map(|i| k[i] ^ w[i]).collect::<Vec<_>>()); }
                    }
                    continue;
                }
                let t = crate::gpu::desc::Tsharp::decode(w);
                let surf = self.images.held(t.base).is_some();
                let same: Vec<_> = all.iter().filter(|(k, p)| !matches!(p, 4 | 5) && crate::gpu::desc::Tsharp::decode(k).base == t.base).collect();
                if diag { eprintln!("nv_keymiss T# seq={seq} q={queue} at={fa:#x} purposes={purp:#x} words={:08x?} base={:#x} fmt={} ty={} w={} h={} depth={} dst_sel={:#x} lvl={}..{} sw={} min_lod={} base_array={} max_mip={} surface_held={surf} keys_at_base_after_frame={}", w, t.base, t.format, t.ty, t.width, t.height, t.depth, t.dst_sel, t.base_level, t.last_level, t.sw_mode, t.min_lod, t.base_array, t.max_mip, same.len()); }
                for (k, p) in same.iter().take(6) {
                    let diff: Vec<String> = (0..8).filter(|&i| k[i] != w[i]).map(|i| format!("w{i}:{:08x}^{:08x}", k[i], w[i])).collect();
                    if diag { eprintln!("nv_keymiss   key purpose={p} differs_in=[{}]", diff.join(" ")); }
                }
            }
        }
        // The replay's strict check of what GPU-resolved reads bound, against the books as they were at each command.
        self.holes.0.extend(crate::gpu::native_frame::resolve::strict_check(&uses.iter().copied().filter(|u| u.code != USE_KEYMISS_WORDS).collect::<Vec<_>>(), &self.unrun));
    }

    /// What a session keeps after a frame: the consumers, the recorder and the arena (the frame's holes and tallies are
    /// read before this).
    pub fn into_parts(self) -> (Consumers, VkRecorder, GpuArena) {
        let World { images, shaders, draw, dispatch, rec, arena, .. } = self;
        (Consumers { images, shaders, draw, dispatch }, rec, arena)
    }
    /// Notes a CP write of `words` at `addr`; adjacent dwords join the run held back.
    fn cp_write(&mut self, addr: u64, words: &[u32]) {
        if let Some((a, w)) = &mut self.pending {
            if *a + 4 * w.len() as u64 == addr {
                w.extend_from_slice(words);
                return;
            }
        }
        self.flush_pending();
        self.pending = Some((addr, words.to_vec()));
    }
}

/// `World` holds trait objects of the lanes that are not `Send`. The baton lets one thread at a time run, and every
/// touch of the world is under its mutex, so the world is never used by two threads at once.
struct Guarded(World);
unsafe impl Send for Guarded {}

/// What the queue threads share.
pub struct Shared {
    world: Mutex<Guarded>,
    pub host: Arc<FileHost>,
    pub written: Arc<Written>,
    pub baton: Baton,
    pub book: Arc<LabelBook>,
    pub registry: Arc<SavedRegistry>,
}

impl Shared {
    pub fn new(world: World, host: Arc<FileHost>, queues: usize) -> Arc<Shared> {
        let table = world.arena.table();
        let written = world.arena.written.clone();
        let registry = Arc::new(SavedRegistry::new(host.clone(), table.clone()).with_headerless(world.shaders.headerless_compute()));
        Arc::new(Shared { world: Mutex::new(Guarded(world)), host, written, baton: Baton::new(queues), book: Arc::new(LabelBook::default()), registry })
    }

    /// The world back, once the walk is over. An error when a handle to the shared state outlived the walk (the
    /// session cannot go on without its consumers).
    pub fn into_world(this: Arc<Shared>) -> Result<World, String> {
        take_sole(this).map(|sh| sh.world.into_inner().0)
    }

    pub fn world(&self) -> parking_lot::MappedMutexGuard<'_, World> {
        parking_lot::MutexGuard::map(self.world.lock(), |g| &mut g.0)
    }

}

/// The value out of its `Arc`, when nothing else holds it.
fn take_sole<T>(this: Arc<T>) -> Result<T, String> {
    Arc::try_unwrap(this).map_err(|_| "the walk left a handle to the shared world alive".to_string())
}

// ---------------------------------------------------------------------------------------------
// The host of one queue's reader
// ---------------------------------------------------------------------------------------------

/// The reader's memory: the CPU view of the save, with every write also recorded for the device, and the wait loop's
/// yield into the baton.
pub struct QueueHost {
    sh: Arc<Shared>,
    q: usize,
    /// The address of the last word read (the word a failing wait polled).
    pub last_read: AtomicU64,
}

impl QueueHost {
    fn note_write(&self, a: u64, words: &[u32]) {
        self.sh.baton.progress();
        self.sh.world().cp_write(a, words);
    }
}

impl Host for QueueHost {
    fn valid(&self, a: u64, len: u64) -> bool {
        self.sh.host.valid(a, len)
    }

    fn view(&self, a: u64, dwords: u64) -> Option<Words> {
        self.last_read.store(a, Ordering::Relaxed);
        self.sh.host.view(a, dwords)
    }

    fn mapped(&self, a: u64, len: u64) -> bool {
        self.sh.host.mapped(a, len)
    }

    fn check_read(&self, a: u64, len: u64, name: &'static str) -> bool {
        if self.sh.written.overlaps(a, a.saturating_add(len)) {
            self.sh.world().holes.hole(Hole::new(name, a));
            return false;
        }
        true
    }

    fn rd32(&self, a: u64) -> u32 {
        self.last_read.store(a, Ordering::Relaxed);
        self.sh.host.rd32(a)
    }

    fn rd64(&self, a: u64) -> u64 {
        self.last_read.store(a, Ordering::Relaxed);
        self.sh.host.rd64(a)
    }

    fn wr32(&self, a: u64, v: u32) {
        self.sh.host.wr32(a, v);
        self.note_write(a, &[v]);
    }

    fn wr64(&self, a: u64, v: u64) {
        self.sh.host.wr64(a, v);
        self.note_write(a, &[v as u32, (v >> 32) as u32]);
    }

    fn fill32(&self, a: u64, v: u32, dwords: u64) {
        self.sh.host.fill32(a, v, dwords);
        self.sh.baton.progress();
        let mut w = self.sh.world();
        w.flush_pending();
        w.close_draw();
        let r = GuestRange { base: a, len: 4 * dwords };
        if let Err(n) = w.cp_op(r, |rec, b| rec.cp_fill(b, v)) {
            w.holes.hole(Hole::new(n, a));
            w.unrun.cmd = Unrun::NO_CMD;
            w.unrun.note(r);
        }
    }

    fn copy(&self, dst: u64, src: u64, bytes: u64) {
        self.sh.host.copy(dst, src, bytes);
        self.sh.baton.progress();
        let mut w = self.sh.world();
        w.flush_pending();
        w.close_draw();
        // A copy that is not recorded leaves its destination as the device had it: the range is on the book.
        let not_recorded = match w.arena.locate(GuestRange { base: src, len: bytes }) {
            Err(n) => {
                w.holes.hole(Hole::new(n, src));
                true
            }
            Ok(s) => match w.cp_op(GuestRange { base: dst, len: bytes }, |rec, d| rec.cp_copy(s, d)) {
                Ok(()) => false,
                Err(n) => {
                    w.holes.hole(Hole::new(n, dst));
                    true
                }
            },
        };
        if not_recorded {
            w.unrun.cmd = Unrun::NO_CMD;
            let r = GuestRange { base: dst, len: bytes };
            w.unrun.note(r);
            w.images.memory_written(r);
        }
        // What was copied from a range a shader wrote is that range's device copy, which the CPU view has not seen.
        if self.sh.written.overlaps(src, src + bytes) {
            self.sh.written.add(dst, dst + bytes);
        }
    }

    fn clock(&self) -> u64 {
        self.sh.host.clock()
    }

    fn shutting_down(&self) -> bool {
        self.sh.baton.is_dead(self.q)
    }

    fn eop(&self, ctx: u32) {
        self.sh.host.eop(ctx)
    }

    fn flip(&self, handle: i32, index: i32, arg: i64) -> Result<FlipInfo, i32> {
        self.sh.host.flip(handle, index, arg)
    }

    fn display_busy(&self, handle: i32, index: i32) -> bool {
        self.sh.host.display_busy(handle, index)
    }

    fn note_flip(&self) -> u64 {
        self.sh.host.note_flip()
    }

    /// Called by a failing wait between polls: the baton goes to another queue. When it cannot go on, the queue is
    /// dead and its wait loop ends at its next turn (`shutting_down`).
    fn pause(&self, _spins: u32) {
        {
            let mut w = self.sh.world();
            w.flush_pending();
        }
        self.sh.baton.block(self.q);
    }

    /// Waits end by the baton, not by time.
    fn wait_budget(&self) -> Duration {
        Duration::from_secs(3600)
    }
}

// ---------------------------------------------------------------------------------------------
// Draws and dispatches reach the consumers
// ---------------------------------------------------------------------------------------------

fn is_dispatch(opcode: u32) -> bool {
    matches!(opcode, op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT)
}

/// The reader's command hook: draws go to the draw consumer. A dispatch whose program the registry cannot identify
/// is named here (the compute book does not call its sink for it); the others reach the dispatch consumer through
/// [`DispatchAdapter`].
struct Hook {
    sh: Arc<Shared>,
    host: Arc<QueueHost>,
    book: ComputeBook,
}

impl CommandHook for Hook {
    fn command(&mut self, c: &CommandCtx<'_>) {
        let at = At { queue: c.queue, submit: c.submit, packet: c.at, seq: c.seq };
        self.sh.baton.progress();
        if is_dispatch(c.opcode) {
            let addr = crate::gpu::native_frame::compute::program_address(c.regs);
            if let Err(n) = self.book.identify(&*self.host, addr) {
                let mut w = self.sh.world();
                let mut h = Hole::new(n, addr);
                h.at = Some(at);
                w.holes.hole(h);
                w.dispatches.note(Verdict::Skip(n));
                // What it would have written is noted by the sink's `skipped` (the reader's own book calls it).
            }
            return;
        }
        let mut w = self.sh.world();
        w.flush_pending();
        w.unrun.cmd = at.seq;
        w.images.set_command(at.seq);
        let v = w.with_ctx(|cx, draw, _| draw.draw(&at, c, cx));
        let tainted = w.unrun.taint.is_tainted(at.seq);
        if tainted && v == Verdict::Done {
            w.tainted_at.push((at, false));
        }
        if w.unrun.run_all && let Verdict::Skip(n) | Verdict::SkipDetail(n, _) = v {
            let hole = w.holes.0.iter().rev().take(4).find(|h| h.at.is_some_and(|a| a.seq == at.seq)).map_or_else(|| n.to_string(), |h| h.name.clone());
            w.refused_at.push((at, false, n, hole));
        }
        w.draws.note_taint(v, tainted);
    }
}

/// The compute book's sink: a dispatch of an identified program goes to the dispatch consumer, after the open
/// rendering instance is closed.
struct DispatchAdapter {
    sh: Arc<Shared>,
}

impl DispatchSink for DispatchAdapter {
    fn dispatch(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs) -> Verdict {
        self.sh.baton.progress();
        let mut w = self.sh.world();
        w.flush_pending();
        w.unrun.cmd = at.seq;
        w.images.set_command(at.seq);
        let v = w.with_ctx(|cx, draw, dispatch| {
            draw.close(cx);
            // A skipped dispatch notes the ranges it would have written (the consumer's duty, see `Unrun`).
            dispatch.dispatch(at, d, program, regs, cx)
        });
        let tainted = w.unrun.taint.is_tainted(at.seq);
        if tainted && v == Verdict::Done {
            w.tainted_at.push((*at, true));
        }
        if w.unrun.run_all && let Verdict::Skip(n) | Verdict::SkipDetail(n, _) = v {
            let hole = w.holes.0.iter().rev().take(4).find(|h| h.at.is_some_and(|a| a.seq == at.seq)).map_or_else(|| n.to_string(), |h| h.name.clone());
            w.refused_at.push((*at, true, n, hole));
        }
        w.dispatches.note_taint(v, tainted);
        v
    }

    fn skipped(&mut self, at: &At, addr: u64, regs: &Regs, why: &'static str) {
        let mut w = self.sh.world();
        w.unrun.cmd = at.seq;
        w.with_ctx(|cx, _, dispatch| dispatch.skipped_before(at, addr, regs, why, cx));
    }
}

// ---------------------------------------------------------------------------------------------
// Program identification from the saved memory
// ---------------------------------------------------------------------------------------------

/// The shader objects of the saved frame, as the game registered them (`sceAgcCreateShader` ran before the save): a
/// program address is registered when a header laid out after its code names it. The lookup is `census.rs`'s
/// `find_header` and the agc registry's `register_saved_shader`, over the saved memory instead of mapped memory.
pub struct SavedRegistry {
    host: Arc<FileHost>,
    table: Arc<LiveTable>,
    cache: Mutex<HashMap<u64, Lookup>>,
    next: AtomicU64,
    /// Content hashes of programs the store holds with no shader object (eboot-resident): a program no header names
    /// is accepted if its code hashes to one of them.
    headerless: Vec<u64>,
}

const HEADER_MAGIC: u32 = crate::hle::libs::agc::shader::MAGIC;
const HEADER_VERSION: u32 = crate::hle::libs::agc::shader::VERSION;

impl SavedRegistry {
    pub fn new(host: Arc<FileHost>, table: Arc<LiveTable>) -> SavedRegistry {
        SavedRegistry { host, table, cache: Mutex::new(HashMap::new()), next: AtomicU64::new(1), headerless: Vec::new() }
    }

    pub fn with_headerless(mut self, hashes: Vec<u64>) -> SavedRegistry {
        self.headerless = hashes;
        self
    }

    /// A program with no header laid out after its code (the eboot's own): read as the old core reads an unregistered
    /// program (the words from its address up to its `s_endpgm`), and taken only if its content hash is one the
    /// store built from dispatch registers. Absent otherwise.
    fn find_headerless(&self, code: u64) -> Lookup {
        use super::super::compute::{content_hash, program_extent};
        for words in [128u64, 512, 2048, 8192] {
            if !self.table.contains(code, 4 * words) {
                continue;
            }
            let w: Vec<u32> = (0..words).map(|i| self.host.rd32(code + 4 * i)).collect();
            let Ok(n) = program_extent(&w) else { continue };
            if n as u64 == words {
                // No s_endpgm inside what was read: a longer read may find it.
                continue;
            }
            if !self.headerless.contains(&content_hash(&w[..n])) {
                return Lookup::Absent;
            }
            return Lookup::Registered { number: self.next.fetch_add(1, Ordering::Relaxed), size: 4 * n };
        }
        Lookup::Absent
    }

    /// A dword of the saved memory; None when it is outside the saved blocks (a header search never makes holes).
    fn rd32(&self, a: u64) -> Option<u32> {
        self.table.contains(a, 4).then(|| self.host.rd32(a))
    }

    fn rd64(&self, a: u64) -> Option<u64> {
        self.table.contains(a, 8).then(|| self.host.rd64(a))
    }

    fn rd8(&self, a: u64) -> Option<u8> {
        self.rd32(a & !3).map(|w| (w >> (8 * (a & 3))) as u8)
    }

    fn find(&self, code: u64) -> Lookup {
        use crate::hle::libs::agc::shader::*;
        for k in 1..=0x400u64 {
            let h = code + 256 * k;
            if self.rd32(h) != Some(HEADER_MAGIC) || self.rd32(h + 4) != Some(HEADER_VERSION) {
                continue;
            }
            let Some(size) = self.rd32(h + SHADER_SIZE) else { continue };
            if code + ((size as u64 + 255) & !255) != h {
                continue;
            }
            let Some(stage) = self.rd8(h + TYPE) else { continue };
            // (Only the compute stage's program register is a dispatch's.)
            let Some(lo_reg) = (stage == 0).then_some(0x20Cu32) else { return Lookup::Absent };
            let Some(regs) = self.rd64(h + SH_REGS) else { return Lookup::Absent };
            let Some(n) = self.rd8(h + NUM_SH).map(u64::from) else { return Lookup::Absent };
            for i in 0..n.saturating_sub(1) {
                let e = regs + 8 * i;
                if self.rd32(e) == Some(lo_reg) {
                    let (Some(lo), Some(hi)) = (self.rd32(e + 4), self.rd32(e + 12)) else { return Lookup::Absent };
                    let program = ((lo as u64) << 8) | (((hi & 0xFF) as u64) << 40);
                    if program != code {
                        return Lookup::Absent;
                    }
                    let bytes = (code + size as u64).saturating_sub(program) as usize;
                    if bytes == 0 || bytes >= 1 << 20 {
                        return Lookup::Absent;
                    }
                    let number = self.next.fetch_add(1, Ordering::Relaxed);
                    return Lookup::Registered { number, size: bytes };
                }
            }
            return Lookup::Absent;
        }
        Lookup::Absent
    }
}

impl ProgramRegistry for SavedRegistry {
    fn epoch(&self) -> u64 {
        1
    }

    fn lookup(&self, addr: u64) -> Lookup {
        if let Some(l) = self.cache.lock().get(&addr) {
            return *l;
        }
        let l = match self.find(addr) {
            Lookup::Absent if !self.headerless.is_empty() => self.find_headerless(addr),
            l => l,
        };
        self.cache.lock().insert(addr, l);
        l
    }
}

// ---------------------------------------------------------------------------------------------
// The walk
// ---------------------------------------------------------------------------------------------

/// One thing a queue does, in the trace's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Item {
    /// A title submission starts (the reader's submission count).
    Start,
    /// Walk a submission's command buffer (address, dwords).
    Run(u64, u32),
}

/// A queue's items.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueueWork {
    pub queue: u32,
    pub items: Vec<Item>,
}

/// The queues of a trace in the order they first appear, each with its submissions in file order.
pub fn plan_queues(records: &[crate::gpu::native_frame::trace::Record]) -> Vec<QueueWork> {
    use crate::gpu::native_frame::trace::{KIND_SUBMISSION_BUFFER, KIND_SUBMISSION_START};
    let mut out: Vec<QueueWork> = Vec::new();
    for r in records {
        let i = match out.iter().position(|w| w.queue == r.queue) {
            Some(i) => i,
            None => {
                out.push(QueueWork { queue: r.queue, items: Vec::new() });
                out.len() - 1
            }
        };
        match r.kind {
            KIND_SUBMISSION_START => out[i].items.push(Item::Start),
            KIND_SUBMISSION_BUFFER => out[i].items.push(Item::Run(r.base, r.words.len() as u32)),
            _ => {}
        }
    }
    out
}

pub fn queue_name(id: u32) -> String {
    if id == crate::gpu::GFX { "gfx".to_string() } else { format!("acb{id:#x}") }
}

/// What a queue's walk ended with (its stops and a wait it could not meet are holes).
#[derive(Clone)]
pub struct QueueEnd {
    pub name: String,
}

fn queue_thread(sh: &Arc<Shared>, qi: usize, work: &QueueWork, seed: Option<&RegSeed>) -> QueueEnd {
    sh.baton.start(qi);
    let name = queue_name(work.queue);
    let host = Arc::new(QueueHost { sh: sh.clone(), q: qi, last_read: AtomicU64::new(0) });
    let mut rd = Reader::new(&name, work.queue, work.queue != crate::gpu::GFX, host.clone(), sh.book.clone());
    if let Some(s) = seed {
        rd.seed(s);
    }
    let registry: Arc<dyn ProgramRegistry> = sh.registry.clone();
    rd.hook = Some(Box::new(Hook { sh: sh.clone(), host: host.clone(), book: ComputeBook::new(registry.clone()) }));
    rd.enable_compute(registry);
    if let Some(cs) = rd.cs.as_mut() {
        cs.sink = Some(Box::new(DispatchAdapter { sh: sh.clone() }));
    }
    for item in &work.items {
        if sh.baton.is_dead(qi) {
            break;
        }
        match *item {
            Item::Start => rd.counts.submits += 1,
            Item::Run(a, n) => rd.run(a, n),
        }
    }
    let dead = sh.baton.is_dead(qi);
    let dead_at = dead.then(|| host.last_read.load(Ordering::Relaxed));
    {
        let mut w = sh.world();
        w.flush_pending();
        if let Some(a) = dead_at {
            let mut h = Hole::new(hole::WAIT_WORD_UNFOUND, a);
            h.at = Some(At { queue: work.queue, submit: rd.counts.submits, packet: rd.cur_packet, seq: rd.counts.packets });
            w.holes.hole(h);
        }
        for s in &rd.stops {
            let mut h = Hole::new(*s, rd.cur_packet);
            h.at = Some(At { queue: work.queue, submit: rd.counts.submits, packet: rd.cur_packet, seq: rd.counts.packets });
            w.holes.hole(h);
        }
    }
    let end = QueueEnd { name };
    sh.baton.finish(qi);
    end
}

/// Walks every queue: one thread each, the baton passing in the trace's order. The ends come back in the same order.
pub fn walk(sh: &Arc<Shared>, plan: &[QueueWork], seeds: &[(u32, RegSeed)]) -> Vec<QueueEnd> {
    std::thread::scope(|scope| {
        let handles: Vec<_> = plan
            .iter()
            .enumerate()
            .map(|(qi, w)| {
                let seed = seeds.iter().find(|(q, _)| *q == w.queue).map(|(_, s)| s);
                std::thread::Builder::new().name(format!("issue-{}", queue_name(w.queue))).stack_size(16 << 20).spawn_scoped(scope, move || queue_thread(sh, qi, w, seed)).expect("spawn a queue thread")
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("a queue thread panicked")).collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn run3(f: impl Fn(&Baton, usize, &Mutex<Vec<String>>) + Sync, n: usize) -> Vec<String> {
        let b = Baton::new(n);
        let log = Mutex::new(Vec::new());
        std::thread::scope(|s| {
            for q in 0..n {
                let (b, log, f) = (&b, &log, &f);
                s.spawn(move || {
                    b.start(q);
                    f(b, q, log);
                    b.finish(q);
                });
            }
        });
        log.into_inner()
    }

    #[test]
    fn a_blocked_queue_runs_again_after_another_wrote() {
        let word = AtomicBool::new(false);
        for _ in 0..20 {
            word.store(false, Ordering::SeqCst);
            let log = run3(
                |b, q, log| match q {
                    0 => {
                        log.lock().push("0 start".into());
                        while !word.load(Ordering::SeqCst) {
                            assert!(b.block(0), "queue 1 writes the word");
                        }
                        log.lock().push("0 met".into());
                    }
                    _ => {
                        log.lock().push("1 start".into());
                        word.store(true, Ordering::SeqCst);
                        b.progress();
                        log.lock().push("1 wrote".into());
                    }
                },
                2,
            );
            assert_eq!(log, vec!["0 start", "1 start", "1 wrote", "0 met"], "the same order on every run");
        }
    }

    #[test]
    fn a_wait_nothing_can_meet_ends_by_name_once_the_others_are_done() {
        let log = run3(
            |b, q, log| match q {
                0 => {
                    let ok = b.block(0);
                    log.lock().push(format!("0 block -> {ok}"));
                }
                _ => log.lock().push("1 done".into()),
            },
            2,
        );
        assert_eq!(log, vec!["1 done", "0 block -> false"]);
    }

    #[test]
    fn two_queues_waiting_on_each_other_both_stop() {
        let log = run3(|b, q, log| {
            let ok = b.block(q);
            log.lock().push(format!("{q} -> {ok}"));
        }, 2);
        // Queue 0 blocks, queue 1 runs and blocks (nothing was written since): it is dead, then queue 0 is.
        assert_eq!(log, vec!["1 -> false", "0 -> false"]);
    }

    #[test]
    fn progress_between_two_blocks_lets_the_first_try_again() {
        let step = AtomicU64::new(0);
        let log = run3(
            |b, q, log| match q {
                0 => {
                    // Wants step 2.
                    while step.load(Ordering::SeqCst) < 2 {
                        if !b.block(0) {
                            log.lock().push("0 dead".into());
                            return;
                        }
                    }
                    log.lock().push("0 met".into());
                }
                1 => {
                    // Wants step 1, which queue 2 gives, then gives step 2.
                    while step.load(Ordering::SeqCst) < 1 {
                        if !b.block(1) {
                            log.lock().push("1 dead".into());
                            return;
                        }
                    }
                    step.store(2, Ordering::SeqCst);
                    b.progress();
                    log.lock().push("1 gave 2".into());
                }
                _ => {
                    step.store(1, Ordering::SeqCst);
                    b.progress();
                    log.lock().push("2 gave 1".into());
                }
            },
            3,
        );
        assert_eq!(log, vec!["2 gave 1", "1 gave 2", "0 met"]);
    }

    #[test]
    fn queues_are_planned_in_the_traces_order() {
        use crate::gpu::native_frame::trace::{KIND_INDIRECT_BUFFER, KIND_SUBMISSION_BUFFER, KIND_SUBMISSION_START, Record};
        let rec = |queue, kind, base, n: usize| Record { queue, kind, base, words: vec![0; n] };
        let plan = plan_queues(&[
            rec(u32::MAX, KIND_SUBMISSION_START, 1, 0),
            rec(0x20, KIND_SUBMISSION_START, 1, 0),
            rec(u32::MAX, KIND_INDIRECT_BUFFER, 0x500, 8),
            rec(u32::MAX, KIND_SUBMISSION_BUFFER, 0x1000, 16),
            rec(0x20, KIND_SUBMISSION_BUFFER, 0x2000, 4),
            rec(u32::MAX, KIND_SUBMISSION_START, 2, 0),
        ]);
        assert_eq!(plan.len(), 2);
        assert_eq!(plan[0], QueueWork { queue: u32::MAX, items: vec![Item::Start, Item::Run(0x1000, 16), Item::Start] });
        assert_eq!(plan[1], QueueWork { queue: 0x20, items: vec![Item::Start, Item::Run(0x2000, 4)] });
    }

    #[test]
    fn into_world_after_walk() {
        // The walk's threads are joined and their handles dropped: the world comes back. A handle that outlives it is an error.
        let sh = Arc::new(String::from("world"));
        let other = sh.clone();
        assert!(take_sole(sh).is_err());
        assert_eq!(take_sole(other).unwrap(), "world", "the first call dropped its handle");
    }

    #[test]
    fn verdicts_are_tallied_by_name() {
        let mut t = Tally::default();
        t.note(Verdict::Done);
        t.note(Verdict::Skip("not_drawn_yet"));
        t.note(Verdict::SkipDetail("not_drawn_yet", 3));
        t.note(Verdict::Skip("store_miss"));
        assert_eq!((t.done, t.skipped["not_drawn_yet"], t.skipped["store_miss"], t.total()), (1, 2, 1, 4));
    }

    #[test]
    fn a_preseed_file_gives_each_descriptor_once_and_skips_what_is_not_eight_words() {
        let text = "0x30106 1008a500 cb100000 8007c007 9090022c 0 0 0 0
0x30106 1008a500 cb100000 8007c007 9090022c 0 0 0 0
0x504 8004092 fff000 5000000 40000000 0 0 0 0
bad
0x1 1 2 3
";
        let list = parse_preseed(text);
        assert_eq!(list.len(), 2);
        assert_eq!((list[0].1, list[0].0[0], list[0].0[3]), (0x30106, 0x1008a500, 0x9090022c));
        assert_eq!(list[1].1, 0x504);
    }
}
