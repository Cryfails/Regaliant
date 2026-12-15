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

use super::super::fixcompc as seal;
use rdna::seal::{Evaluation, EvaluationPolicy};
use super::super::prtpics::policy::{Off as PicturesOff, Policy as PicturePolicy};
use super::allwhy::ReplayDiagnostics;
use super::allwhy::what_if::{Outcome as ShadowOutcome, Policy as WhatIfPolicy, Rule as ShadowRule, Scope, wifcomp::{Check as CpCheck, Domain, NativePredicate}};
use super::super::images::NoDiag;
use super::super::ring::USE_KEYMISS_WORDS;
use super::arena::{GpuArena, LiveTable, Written};
use super::barrier::{CpTransfer, VkRecorder};
use super::replay_instance_counter::{Probe as InstanceCounter, Sources as CounterSources};
use super::allwhy::writer_log::{ExecutedWrite, Extent, Origin, Predication, ReadVersion, Reservation, Resource, Strength, WriterFence, WriterOwner};
use super::seam::{Arena, BufRef, CmdNote, Ctx, DispatchConsumer, DrawConsumer, Hole, HoleSink, ImageStore, Io, Reasons, Recorder, ShaderStore, Unrun, hole};
use crate::gpu::native_pass::direct::store::compute::{ReplayExecutable, ReplayForms};
use crate::gpu::native_pass::direct::store::fromsave::PlacedObjects;
use crate::gpu::native_frame::compute::{At, DispatchPacket, DispatchSink, GuestRange, Lookup, ProgramRegistry, ReplayKey, Verdict};
use crate::gpu::native_frame::effects::{FlipInfo, Host, LabelBook, Words};
use crate::gpu::native_frame::file_host::FileHost;
use crate::gpu::native_frame::reader::{CommandCtx, CommandHook, Reader};
use crate::gpu::native_frame::regs::Regs;
use crate::gpu::native_frame::savefmt::RegSeed;
use crate::hle::libs::agc_cmd::op;
use crate::gpu::native_frame::census::instance_slot_with;
use crate::gpu::native_frame::draw::{instance_of_header, refusal};
use crate::gpu::native_frame::stagedecode::{StageObject, StageObjects};
use parking_lot::{Condvar, Mutex, RwLock};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

pub(in crate::gpu::native_frame) mod held_compute;
mod mask8;

#[cfg(test)]
#[path = "fixcompc_fixtures.rs"]
pub(crate) mod fixcompc_fixtures;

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
pub struct HoleBook(Vec<Hole>, Vec<(usize, Reasons)>);

impl HoleBook {
    pub fn holes(&self) -> &[Hole] { &self.0 }
    pub fn reasons(&self) -> &[(usize, Reasons)] { &self.1 }
}

impl HoleSink for HoleBook {
    fn emitted(&self) -> usize { self.0.len() }

    fn hole(&mut self, h: Hole) {
        self.0.push(h);
    }

    #[cfg(feature = "live5-timing")]
    fn wants_reasons(&self) -> bool {
        // Research build: the timing run hands the walk the live engine's sink, which keeps no survey.
        !super::super::live5time::on()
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
pub struct World<D: ReplayDiagnostics = NoDiag, P: PicturePolicy = PicturesOff> {
    pub images: Box<dyn ImageStore>,
    pub shaders: Box<dyn ShaderStore>,
    pub draw: Box<dyn DrawConsumer>,
    pub dispatch: Box<dyn DispatchConsumer>,
    pub rec: VkRecorder<P, D::WriterFence>,
    // The recorder waits for submitted work on drop, before private readback
    // memory is freed after an aborted frame.
    pub(super) allwhy: D::Frame,
    pub(super) prt_pictures: P::Frame,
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
    pending_cp_writes: D::CpWrites,
    pub arena: GpuArena,
    mask_probe: Option<Box<mask8::Probe>>,
    // The recorder precedes this private readback in abort drop order.
    pub(super) instance_counter: Option<Box<InstanceCounter>>,
}

/// What the image store may hold only until a submit has completed before the walk settles (`World::settle_over_budget`): 1 GiB.
/// Measured on frame 3 of the three saves (`memstat` line of the replay): the title uploads 455 MiB in 11 images, 4-2 uploads 1003 MiB
/// in 181, 1-1 uploads 3161 MiB in 813. A smaller budget (256 MiB was tried) makes the title settle once and 4-2 three times where
/// this budget settles on neither, and a settle is a submit and a wait for the GPU in the middle of the walk; the held memory
/// of 1 GiB is the most a frame can hold, and every figure the replay's peak is judged against was made with it.
pub const HELD_BUDGET: u64 = 1 << 30;

/// `DS_HELD_BUDGET_MIB=<n>` (a test: a small budget makes the walk settle often, a huge one never): the budget in MiB.
fn held_budget() -> u64 {
    static B: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *B.get_or_init(|| budget_from_mib(std::env::var("DS_HELD_BUDGET_MIB").ok().as_deref()))
}

/// The budget `DS_HELD_BUDGET_MIB` names (`None`: unset): its value in MiB, or [`HELD_BUDGET`] when unset or not a whole number.
/// A value too large for bytes in a `u64` is the largest budget, never a wrapped small one.
pub(super) fn budget_from_mib(v: Option<&str>) -> u64 {
    v.and_then(|v| v.trim().parse::<u64>().ok()).map_or(HELD_BUDGET, |m| m.saturating_mul(1 << 20))
}

/// The settle rule: the store holds more than the budget (equal is within it).
pub(super) fn over_budget(held: u64, budget: u64) -> bool {
    held > budget
}

/// A settle: the recorder submits what is recorded and waits for it; only when that completed, the store frees what it held
/// only until a submit has completed. Vulkan spec, `vkDestroyBuffer` and `vkFreeMemory` valid usage: a buffer or memory used by
/// submitted commands is destroyed or freed only after they have completed (`vkWaitForFences`). A settle that failed frees nothing.
/// Returns whether the store was told.
pub(super) fn settle_held(images: &mut dyn ImageStore, rec: &mut dyn Recorder) -> bool {
    if rec.settle().is_err() {
        return false;
    }
    images.settled(rec);
    true
}

#[cfg(test)]
impl World {
    pub fn new(arena: GpuArena, rec: VkRecorder, c: Consumers) -> Self {
        Self::with_diagnostics(arena, rec, c, (), ())
    }
}

impl<D: ReplayDiagnostics, P: PicturePolicy> World<D, P> {
    pub(super) fn with_diagnostics(arena: GpuArena, mut rec: VkRecorder<P, D::WriterFence>, c: Consumers, mut allwhy: D::Frame, prt_pictures: P::Frame) -> Self {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            rec.writer_fence.attach(D::collecting(&mut allwhy));
        }
        Self { mask_probe: None, instance_counter: None, allwhy, images: c.images, shaders: c.shaders, draw: c.draw, dispatch: c.dispatch, rec, holes: HoleBook::default(), draws: Tally::default(), dispatches: Tally::default(), unrun: Unrun::default(), prt_pictures, tainted_at: Vec::new(), refused_at: Vec::new(), pending: None, pending_cp_writes: Default::default(), arena }
    }

    /// Runs `f` with the seam's context and the two consumers.
    #[inline]
    pub fn with_ctx<R>(&mut self, f: impl FnOnce(&mut Ctx<'_>, &mut dyn DrawConsumer, &mut dyn DispatchConsumer) -> R) -> R {
        self.with_ctx_and_diagnostics(|cx, draw, dispatch, _| f(cx, draw, dispatch))
    }

    pub(super) fn finish_dispatches(&mut self) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            self.with_ctx_and_diagnostics(|cx, _, dispatch, collected| {
                let shadow = D::what_if(collected);
                if let Some((at, fence)) = dispatch.frame_end_with_fence(cx, shadow) {
                    shadow.cp_readback_fence(at, super::allwhy::what_if::wifcomp::Check::WatchdogFence, fence);
                }
            });
        } else {
            self.with_ctx(|cx, _, dispatch| dispatch.frame_end(cx));
        }
    }

    fn writer_command(&mut self, at: Option<(At, u32)>) {
        let (owner, predication) = at.map_or((None, Predication::Unknown), |(at, opcode)| {
            let scope = D::what_if(&mut self.allwhy);
            (Some(scope.writer_owner(at).unwrap_or(WriterOwner { at, opcode })), scope.writer_predication(at))
        });
        self.rec.writer_fence.command(owner, predication, &self.unrun);
    }

    #[inline]
    fn with_ctx_and_diagnostics<R>(&mut self, f: impl FnOnce(&mut Ctx<'_>, &mut dyn DrawConsumer, &mut dyn DispatchConsumer, &mut D::Frame) -> R) -> R {
        self.with_counter_ctx(|cx, draw, dispatch, diagnostics, _| f(cx, draw, dispatch, diagnostics))
    }

    fn with_counter_ctx<R>(&mut self, f: impl FnOnce(&mut Ctx<'_>, &mut dyn DrawConsumer, &mut dyn DispatchConsumer, &mut D::Frame, Option<&mut InstanceCounter>) -> R) -> R {
        let World { images, shaders, draw, dispatch, rec, holes, arena, unrun, allwhy, instance_counter, .. } = self;
        let (unknown, ranged, noted) = (unrun.unknown, unrun.ranged, unrun.log.len());
        let (ring, notes, gates) = (rec.ring().address(), rec.ring().notes(), rec.ring().gates());
        let mut cx = Ctx::replay(Io { arena: &*arena, rec: &mut *rec as &mut dyn Recorder, holes: &mut *holes as &mut dyn HoleSink }, &mut **images, &**shaders, unrun);
        cx.ring = ring;
        cx.notes = Some(notes);
        cx.gates = gates;
        let result = f(&mut cx, &mut **draw, &mut **dispatch, allwhy, instance_counter.as_deref_mut());
        // A command that ran and wrote where only the device knows (`Unrun::device_ranged`) leaves every fill proof void as an
        // unknown writer does.
        if unrun.unknown != unknown || unrun.ranged != ranged {
            images.memory_write_unknown();
        } else {
            for &(base, end, _, image) in &unrun.log[noted..] {
                let r = GuestRange { base, len: end - base };
                images.skipped_wrote(r, image, &arena.gpu_written_pieces(r));
            }
        }
        result
    }

    fn prt_reads(&mut self, at: At, dispatch: bool, verdict: &Verdict, tainted: bool) {
        use super::super::prtpics::ReferenceTiming;
        use super::allwhy::what_if::{Outcome, wifimg as wi};
        if !P::ENABLED {
            return;
        }
        let reads = self.images.take_prt_reads();
        if reads.resolver && *verdict != Verdict::Done {
            self.close_draw();
            let waited = self.submit_wait();
            self.what_if_picture_wait(at, tainted, waited);
            if let Err(reason) = waited {
                P::collecting(&mut self.prt_pictures).coverage_issue(at, reason);
            }
        }
        if *verdict == Verdict::Done {
            let mut keys: BTreeMap<_, _> = reads.bases.into_iter()
                .filter_map(|base| self.images.prt_picture_key(&self.arena, base).map(|key| (key, false)))
                .collect();
            if reads.resolver {
                self.close_draw();
                let waited = self.submit_wait();
                self.what_if_picture_wait(at, tainted, waited);
                match waited {
                    Ok(()) => {
                        for view in P::collecting(&mut self.prt_pictures).resolved_views(at, &mut self.rec) {
                            if let Some(key) = self.images.prt_picture_slot(&self.arena, view) {
                                keys.insert(key, true);
                            }
                        }
                    }
                    Err(reason) => P::collecting(&mut self.prt_pictures).coverage_issue(at, reason),
                }
            }
            for (key, resolved) in keys {
                if P::collecting(&mut self.prt_pictures).note_read(key, at, dispatch, tainted, resolved) {
                    self.close_draw();
                    if let Some(facts) = self.images.prt_picture_facts(key) {
                        let image_timing = if facts.image_written {
                            ReferenceTiming::BeforeWrite
                        } else if facts.write_unproven {
                            ReferenceTiming::Unproven
                        } else {
                            ReferenceTiming::FrameStart
                        };
                        let timing = facts.backing_ranges.iter()
                            .map(|&(base, bytes)| self.rec.picture_range_timing(base, bytes))
                            .chain([image_timing]).max().unwrap_or(image_timing);
                        let pictures = P::collecting(&mut self.prt_pictures);
                        if <D::WhatIf as WhatIfPolicy>::ENABLED {
                            let shadow = D::what_if(&mut self.allwhy);
                            let mut fences = Vec::new();
                            pictures.capture(key, facts, timing, &mut self.rec, &mut shadow.fixcompc_trace(Some(at)),
                                |fence| fences.push(fence));
                            for fence in fences {
                                shadow.cp_readback_fence(at, CpCheck::PictureFence, fence);
                            }
                        } else {
                            pictures.capture(key, facts, timing, &mut self.rec, &mut seal::Trace::off(&mut ()), |_| {});
                        }
                    }
                }
            }
        }
        if <D::WhatIf as WhatIfPolicy>::ENABLED && !reads.resolver {
            D::what_if(&mut self.allwhy).image_picture(at, wi::PICTURE_FENCE, 0,
                Outcome::NotApplicable("no_device_resolved_picture_reads"), None, None);
        }
    }

    #[inline]
    fn what_if_picture_wait(&mut self, at: At, tainted: bool, waited: Result<(), &'static str>) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            super::super::prtpics::descriptor::observe_fence_result(&mut self.rec, D::what_if(&mut self.allwhy), at, tainted, waited);
        }
    }

    /// Between two commands: when the image store holds more than [`HELD_BUDGET`] only until a submit has completed (host staging
    /// of image uploads, a replaced plane scratch buffer), submits what is recorded, waits for it and lets the store
    /// free them. A frame is one command buffer and its uploads are all in it, so without this a frame holds every upload and every
    /// replaced image until its end. Cost: one load per command; a submit and a wait each time the budget is passed (about every
    /// 256 MiB of uploaded texels). The walk's recorder already submits mid-frame for a read back; its bindings are re-made after one
    /// (`Recorder::recording`).
    pub fn settle_over_budget(&mut self, at: &At) {
        if !over_budget(self.images.held_bytes(), held_budget()) {
            return;
        }
        crate::info!("native issue: settle before command q{} #{} (the store holds {} MiB)", at.queue, at.seq, self.images.held_bytes() >> 20);
        let t = std::time::Instant::now();
        self.close_draw();
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            if self.submit_wait().is_ok() {
                self.images.settled(&mut self.rec);
            }
        } else {
            settle_held(&mut *self.images, &mut self.rec);
        }
        crate::gpu::native_frame::memstat::settle_time(t.elapsed());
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
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let placement = self.arena.what_if_cp_target(r);
            let fits = placement.ok().map(|(offset, _)| super::barrier::cp_write_fits(offset, r.len, words.len()));
            let shadow = D::what_if(&mut self.allwhy);
            for span in D::cp_writes(&mut self.pending_cp_writes).iter() {
                let outcome = if words.is_empty() {
                    ShadowOutcome::NotApplicable("empty_queued_write")
                } else {
                    fits.map_or(ShadowOutcome::WifComp(Domain::DwordOffset), ShadowOutcome::Exact)
                };
                shadow.named(span.at, CpCheck::WriteAlignment.rule(), 0, outcome,
                    placement.ok().map(|(offset, _)| offset), Some(super::barrier::CP_UNALIGNED));
            }
        }
        let at = if <D::WhatIf as WhatIfPolicy>::ENABLED {
            D::cp_writes(&mut self.pending_cp_writes).first().map(|span| span.at)
        } else { None };
        let result = self.cp_op(r, CpTransfer::Write(&words), at);
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            D::collecting(&mut self.allwhy).finish_cp_writes(result.is_ok());
            let shadow = D::what_if(&mut self.allwhy);
            for span in D::cp_writes(&mut self.pending_cp_writes).iter() {
                what_if_cp_record(shadow, span.at, !words.is_empty(), &result);
            }
        }
        if D::ENABLED {
            let spans = D::cp_writes(&mut self.pending_cp_writes).drain(..);
            if let Err(failure) = result {
                let frame = D::collecting(&mut self.allwhy);
                for span in spans {
                    frame.cp_failure(span.at, span.opcode, failure.name, span.span, "queued write range",
                        failure.blocked(), Some(self.holes.0.len()));
                }
            }
        }
        if let Err(failure) = result {
            self.holes.hole(Hole::new(failure.name, addr));
            // The run is not on the device: what a later command reads of this range is not what the CP wrote.
            self.unrun.cmd = Unrun::NO_CMD;
            self.unrun.note(r);
            if <D::WhatIf as WhatIfPolicy>::ENABLED {
                self.observe_writer_notes(None);
            }
        }
    }

    /// Runs a CP op on `r`: finds its device place (a new frame-space block is mapped into the recorder), runs `op`,
    /// and notes the bytes as written only after `op` succeeded.
    #[inline(always)]
    fn cp_op(&mut self, r: GuestRange, command: CpTransfer<'_>, at: Option<At>) -> Result<bool, CpFailure> {
        let World { images, arena, rec, allwhy, .. } = self;
        if <D::WhatIf as WhatIfPolicy>::ENABLED && at.is_some() {
            let shadow = D::what_if(allwhy);
            let result = cp_op_evaluated(&mut **images, arena, rec, r, command, &mut shadow.fixcompc_trace(at));
            if r.len != 0 && result.is_ok() && let Some(at) = at {
                shadow.fixcompc_note_cp(rec.recording(), at);
            }
            result
        } else {
            cp_op_evaluated(&mut **images, arena, rec, r, command, &mut seal::Trace::off(&mut ()))
        }
    }

    pub(super) fn submit_wait(&mut self) -> Result<(), &'static str> {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let visits = if P::ENABLED { self.images.picture_what_if_visits() } else { None };
            let shadow = D::what_if(&mut self.allwhy);
            let epoch = self.rec.recording();
            let (result, predicate) = if let Some(at) = shadow.fixcompc_pending_cp(epoch) {
                let mut batch = rdna::seal::WitnessBatch::default();
                let result = {
                    let mut trace = shadow.fixcompc_trace_in(&mut batch, at);
                    self.rec.submit_wait_draw_observed(shadow, visits, &mut trace.entry(&seal::FENCE, || epoch))
                };
                shadow.sealed.append(batch);
                result
            } else {
                self.rec.submit_wait_draw_observed(shadow, visits, &mut Evaluation::off())
            };
            shadow.cp_native_fence(result, predicate);
            result
        } else {
            self.rec.submit_wait()
        }
    }

    #[inline]
    pub(super) fn cp_readback_fence(&mut self, result: Result<(), &'static str>) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            D::what_if(&mut self.allwhy).cp_fence(result);
        }
    }

    /// The holes the frame's shaders put in the refusal ring. Called once at frame close, after the final fence (replay
    /// and test builds).
    fn observe_writers(&mut self) {
        D::collecting(&mut self.allwhy).checkpoint_writers::<D::WhatIf>(&self.unrun.log);
    }

    fn observe_writer_notes(&mut self, owner: Option<WriterOwner>) {
        D::collecting(&mut self.allwhy).import_writer_notes(&self.unrun, owner);
    }

    fn observe_early_dispatch_notes(&mut self, at: At) {
        let owner = D::what_if(&mut self.allwhy).writer_owner(at);
        self.observe_writer_notes(owner);
    }

    fn reserve_cp_writer(&mut self, packet: Option<(At, u32)>, range: GuestRange, source: Option<GuestRange>, queued: bool) -> Option<Reservation> {
        let extent = Extent::exact(range)?;
        let owner = packet.map(|(at, opcode)| WriterOwner { at, opcode });
        let predication = owner.map_or(Predication::Unknown, |owner| D::what_if(&mut self.allwhy).writer_predication(owner.at));
        let scalar_source = owner.and_then(|owner| D::what_if(&mut self.allwhy).take_writer_source(owner.at));
        let frame = D::collecting(&mut self.allwhy);
        let origin = source.map(|source| Origin {
            prefix: frame.writer_read_prefix(&self.unrun, owner), read: ReadVersion::Ordered(Resource::Buffer), source,
        }).or(scalar_source);
        let write = ExecutedWrite { owner, strength: Strength::Definite, resource: Resource::Buffer, predication, origin };
        frame.reserve_writer(&self.unrun, extent, write, queued)
    }

    pub fn holes_after_fence(&mut self) {
        if D::ENABLED {
            self.observe_writers();
            self.images.finish_image_findings(D::collecting(&mut self.allwhy));
        }
        let (found, uses) = if D::ENABLED {
            let fence_epoch = if <D::WhatIf as WhatIfPolicy>::ENABLED { self.rec.recording() } else { 0 };
            let (found, uses, exact) = self.rec.ring().after_fence_with_diagnostics::<D::WhatIf>(
                fence_epoch, || D::what_if(&mut self.allwhy),
            );
            let observed = D::collecting(&mut self.allwhy);
            observed.include_actual_holes(&self.holes.0);
            for hole in &exact {
                observed.fenced(hole, None);
            }
            (found, uses)
        } else {
            self.rec.ring().after_fence()
        };
        // One line a frame: what the refusal sites' gates took (a command without one names every lane's refusal; the reader folds them).
        let (taken, zeroed, missed) = self.rec.ring().gate_line();
        eprintln!("ring gates: {taken} of {zeroed} blocks taken, commands without a gate {missed}");
        let complete_uses = <D::WhatIf as WhatIfPolicy>::ENABLED
            && found.last().is_none_or(|hole| hole.name != super::super::ring::RING_OVERFLOW);
        self.holes.0.extend(found);
        // The canonical pointers the resolver kernel took at their low 48 bits join the census row `pointer_canonical_high` (a count, not a read).
        crate::gpu::native_frame::guest::add_pointer_canonical_high(uses.iter().filter(|u| u.code == rdna::kernels::USE_POINTER_CANONICAL).count() as u64);
        // The replay's strict check of what GPU-resolved reads bound, against the books as they were at each command.
        let uses: Vec<_> = uses.into_iter().filter(|u| u.code != USE_KEYMISS_WORDS && u.code != rdna::kernels::USE_POINTER_CANONICAL).collect();
        let checked = if D::ENABLED {
            if <D::WhatIf as WhatIfPolicy>::ENABLED {
                let capture = D::what_if(&mut self.allwhy).take_fenced_resolver_uses();
                let observed = D::collecting(&mut self.allwhy);
                let (checked, mut visits, batches) = crate::gpu::native_frame::resolve::strict_check_what_if(
                    &uses, &self.unrun, observed, complete_uses, capture.as_ref(),
                );
                let scope = D::what_if(&mut self.allwhy);
                visits.drain_to(scope);
                if let Some(batches) = batches {
                    for batch in batches { scope.push_image_witness_batch(batch); }
                }
                checked
            } else {
                crate::gpu::native_frame::resolve::strict_check_observed(&uses, &self.unrun, D::collecting(&mut self.allwhy))
            }
        } else {
            crate::gpu::native_frame::resolve::strict_check(&uses, &self.unrun)
        };
        self.holes.0.extend(checked);
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let scope = D::what_if(&mut self.allwhy);
            self.images.finish_image_what_if(scope);
            scope.fence();
        }
    }

    /// What a session keeps after a frame: the consumers, the recorder and the arena (the frame's holes and tallies are
    /// read before this).
    pub(super) fn into_parts(self) -> (Consumers, VkRecorder<P, D::WriterFence>, GpuArena, D::Frame, P::Frame) {
        let World { images, shaders, draw, dispatch, mut rec, arena, allwhy, prt_pictures, .. } = self;
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            rec.writer_fence.detach();
        }
        (Consumers { images, shaders, draw, dispatch }, rec, arena, allwhy, prt_pictures)
    }
    /// Notes a CP write at its place in the stream, holding adjacent dwords back as one run.
    fn cp_write(&mut self, addr: u64, words: &[u32], packet: Option<(At, u32)>) {
        let joins = self.pending.as_ref().is_some_and(|(a, w)| *a + 4 * w.len() as u64 == addr);
        if !joins {
            self.flush_pending();
        }
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let span = GuestRange { base: addr, len: 4 * words.len() as u64 };
            self.reserve_cp_writer(packet, span, None, true);
        }
        if D::ENABLED && let Some((at, opcode)) = packet {
            let span = GuestRange { base: addr, len: 4 * words.len() as u64 };
            D::cp_writes(&mut self.pending_cp_writes).push(super::allwhy::CpWrite { at, opcode, span });
        }
        if let Some((_, pending)) = &mut self.pending {
            pending.extend_from_slice(words);
        } else {
            self.pending = Some((addr, words.to_vec()));
        }
    }
}

#[inline(always)]
fn cp_op_evaluated<P: seal::TracePolicy, Pictures: PicturePolicy, F: WriterFence>(
    images: &mut dyn ImageStore, arena: &mut GpuArena, recorder: &mut VkRecorder<Pictures, F>,
    range: GuestRange, command: CpTransfer<'_>, trace: &mut seal::Trace<'_, P>,
) -> Result<bool, CpFailure> {
    // An earlier fill proof cannot survive an attempted write.
    images.memory_written(range);
    let destination = match command {
        CpTransfer::Write(_) => None,
        CpTransfer::Copy(_) => Some(&seal::COPY_DESTINATION),
        CpTransfer::Fill(_) => Some(&seal::CP_DESTINATION),
    };
    let (dst, added) = arena.cp_target_evaluated(range, destination, trace)
        .map_err(|name| CpFailure { name, placed: false })?;
    let new_run = cp_new_run_with(recorder, added, &mut trace.entry(&seal::CP_NEW_RUN, || 0));
    let recorded = recorder.cp_transfer_with(dst, command, trace);
    cp_written_with(arena, range, recorded, &mut trace.entry(&seal::CP_WRITTEN, || recorder.write_epoch()))
        .map_err(|name| CpFailure { name, placed: true })?;
    Ok(new_run)
}

#[inline(always)]
fn cp_new_run_with<P: EvaluationPolicy, Pictures: PicturePolicy, F: WriterFence>(
    rec: &mut VkRecorder<Pictures, F>, added: Option<(ash::vk::Buffer, u64, u64)>, evaluation: &mut Evaluation<'_, P>,
) -> bool {
    let adopted = decide_cp_new_run(rec, added, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.cp_new_run.use", adopted)
}

#[inline(always)]
fn decide_cp_new_run<P: EvaluationPolicy, Pictures: PicturePolicy, F: WriterFence>(
    rec: &mut VkRecorder<Pictures, F>, added: Option<(ash::vk::Buffer, u64, u64)>, evaluation: &mut Evaluation<'_, P>,
) -> bool {
    if let Some((buffer, base, len)) = added {
        rec.add_run(buffer, base, len);
        return rdna::decide!(P, evaluation, "wifcomp.fixcompc.cp_new_run.added", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fixcompc.cp_new_run.existing", false)
}

#[inline(always)]
fn cp_written_with<P: EvaluationPolicy>(
    arena: &mut GpuArena, range: GuestRange, recorded: Result<(), &'static str>, evaluation: &mut Evaluation<'_, P>,
) -> Result<(), &'static str> {
    let publication = decide_cp_written(arena, range, recorded, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.cp_written.use", publication)
}

#[inline(always)]
fn decide_cp_written<P: EvaluationPolicy>(
    arena: &mut GpuArena, range: GuestRange, recorded: Result<(), &'static str>, evaluation: &mut Evaluation<'_, P>,
) -> Result<(), &'static str> {
    if let Err(name) = recorded {
        return rdna::decide!(P, evaluation, "wifcomp.fixcompc.cp_written.suppressed", Err(name));
    }
    arena.note_cp_written(range);
    rdna::decide!(P, evaluation, "wifcomp.fixcompc.cp_written.published", Ok(()))
}

#[derive(Clone, Copy)]
struct CpFailure {
    name: &'static str,
    placed: bool,
}

impl CpFailure {
    fn blocked(self) -> Option<&'static str> {
        (!self.placed).then_some("cp_record:destination_device_range")
    }
}

/// `World` holds trait objects of the lanes that are not `Send`. The baton lets one thread at a time run, and every
/// touch of the world is under its mutex, so the world is never used by two threads at once.
struct Guarded<D: ReplayDiagnostics, P: PicturePolicy>(World<D, P>);
unsafe impl<D: ReplayDiagnostics, P: PicturePolicy> Send for Guarded<D, P> {}

/// What the queue threads share.
pub struct Shared<D: ReplayDiagnostics = NoDiag, P: PicturePolicy = PicturesOff> {
    world: Mutex<Guarded<D, P>>,
    pub host: Arc<FileHost>,
    pub written: Arc<Written>,
    pub baton: Baton,
    pub book: Arc<LabelBook>,
    pub registry: Arc<SavedRegistry>,
    /// The pages the CPU rewrote in the frame, as each submission sees them (`Reader::cpu_pages`).
    pub cpu_pages: Option<Arc<crate::gpu::native_frame::reader::CpuPages>>,
}

impl<D: ReplayDiagnostics, P: PicturePolicy> Shared<D, P> {
    /// `registry` is the replay's (one for every frame of the session): it starts this frame on the arena's table.
    pub fn new(mut world: World<D, P>, host: Arc<FileHost>, queues: usize, registry: Arc<SavedRegistry>) -> Arc<Self> {
        if !D::ENABLED && !P::ENABLED && !world.unrun.run_all && !cfg!(feature = "loop-watchdog") {
            world.mask_probe = mask8::Probe::request(&host);
        }
        registry.begin_frame(world.arena.table());
        let written = world.arena.written.clone();
        let cpu_pages = world.arena.cpu_pages();
        Arc::new(Shared { world: Mutex::new(Guarded(world)), host, written, baton: Baton::new(queues), book: Arc::new(LabelBook::default()), registry, cpu_pages })
    }

    /// The world back, once the walk is over. An error when a handle to the shared state outlived the walk (the
    /// session cannot go on without its consumers).
    pub fn into_world(this: Arc<Self>) -> Result<World<D, P>, String> {
        take_sole(this).map(|sh| sh.world.into_inner().0)
    }

    pub fn world(&self) -> parking_lot::MappedMutexGuard<'_, World<D, P>> {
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
pub struct QueueHost<D: ReplayDiagnostics, P: PicturePolicy> {
    sh: Arc<Shared<D, P>>,
    q: usize,
    packet: D::CpPacket,
    /// The address of the last word read (the word a failing wait polled).
    pub last_read: AtomicU64,
    /// The game's clear registers for the DMA fill whose `fill32` comes next (`Host::note_clear_regs`): taken by that `fill32`, so a later fill
    /// never reads an earlier packet's.
    clear_regs: Mutex<Option<crate::gpu::native_frame::metaclear::ClearRegs>>,
}

impl<D: ReplayDiagnostics, P: PicturePolicy> QueueHost<D, P> {
    #[cfg(test)]
    pub(super) fn witness_host(sh: Arc<Shared<D, P>>, q: usize) -> Self {
        Self { sh, q, packet: Default::default(), last_read: AtomicU64::new(0), clear_regs: Mutex::new(None) }
    }

    fn cp_packet(&self) -> Option<(At, u32)> {
        if !D::ENABLED {
            return None;
        }
        (*D::cp_packet(&self.packet).lock()).and_then(|(at, opcode, cp)| cp.then_some((at, opcode)))
    }

    fn cp_failure(&self, w: &mut World<D, P>, span: GuestRange, name: &'static str, check: &str, blocked: Option<&str>, actual: bool) {
        if let Some((at, opcode)) = self.cp_packet() {
            D::collecting(&mut w.allwhy).cp_failure(at, opcode, name, span, check, blocked, actual.then_some(w.holes.0.len()));
        }
    }

    fn note_write(&self, a: u64, words: &[u32]) {
        self.sh.baton.progress();
        self.sh.world().cp_write(a, words, self.cp_packet());
    }
}

impl<D: ReplayDiagnostics, P: PicturePolicy> Host for QueueHost<D, P> {
    fn replay_cp_packet(&self, packet: Option<(At, u32, bool)>) {
        if D::ENABLED {
            *D::cp_packet(&self.packet).lock() = packet;
        }
    }

    fn replay_cp_source(&self, base: u64, len: u64) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED && let Some((at, opcode)) = self.cp_packet() {
            let w = &mut *self.sh.world();
            let owner = WriterOwner { at, opcode };
            let prefix = D::collecting(&mut w.allwhy).writer_read_prefix(&w.unrun, Some(owner));
            let origin = Origin { prefix, read: ReadVersion::CpuMirror(Resource::Buffer), source: GuestRange { base, len } };
            D::what_if(&mut w.allwhy).writer_source = Some((at, origin));
        }
    }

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
    fn pointer_extent(&self, base: u64, write: bool) -> Result<u64, &'static str> {
        self.sh.host.pointer_extent(base, write)
    }

    fn check_read(&self, a: u64, len: u64, name: &'static str) -> bool {
        let current = if <D::WhatIf as WhatIfPolicy>::ENABLED && let Some((at, _)) = self.cp_packet() {
            let mut w = self.sh.world();
            let shadow = D::what_if(&mut w.allwhy);
            let current = cpu_current_with(&self.sh.written, a, len,
                &mut shadow.fixcompc_trace(Some(at)).entry(&seal::CPU_CURRENT, || self.sh.written.version()));
            shadow.check(at, CpCheck::CpuRead.rule(), 0, ShadowOutcome::Exact(current), Some(a));
            current
        } else {
            cpu_current_with(&self.sh.written, a, len, &mut Evaluation::off())
        };
        if !current {
            let mut w = self.sh.world();
            if D::ENABLED {
                self.cp_failure(&mut w, GuestRange { base: a, len }, name, "CPU source range", Some("cp_cpu_read:current_bytes"), true);
            }
            w.holes.hole(Hole::new(name, a));
            return false;
        }
        true
    }

    fn what_if_command_word(&self, addr: u64) -> Result<(u32, bool), &'static str> {
        let mut bytes = [0; 4];
        self.sh.host.read_for_what_if(addr, &mut bytes)?;
        let tainted = self.sh.written.overlaps(addr, addr.saturating_add(4))
            || self.sh.host.frame_start_stale(addr, 4);
        Ok((u32::from_le_bytes(bytes), tainted))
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

    fn note_clear_regs(&self, regs: Option<crate::gpu::native_frame::metaclear::ClearRegs>) {
        *self.clear_regs.lock() = regs;
    }

    fn fill32(&self, a: u64, v: u32, dwords: u64) {
        let clear_regs = self.clear_regs.lock().take();
        self.sh.host.fill32(a, v, dwords);
        self.sh.baton.progress();
        let mut w = self.sh.world();
        w.flush_pending();
        w.close_draw();
        let r = GuestRange { base: a, len: 4 * dwords };
        if <D::WhatIf as WhatIfPolicy>::ENABLED && let Some((at, _)) = self.cp_packet() {
            let placed = w.arena.what_if_cp_target(r);
            let shadow = D::what_if(&mut w.allwhy);
            shadow.result(at, ShadowRule::FillTarget, 0, placed.map(|_| ()));
            let empty = super::barrier::cp_fill_empty(r.len);
            shadow.check(at, ShadowRule::FillZero, 0,
                ShadowOutcome::Selector { taken: empty, route: "empty_fill" }, Some(r.len));
            if !empty {
                shadow.check(at, CpCheck::FillWord.rule(), 1, ShadowOutcome::WifComp(Domain::AllFillWords), None);
                let aligned = placed.ok().map(|(offset, _)| super::barrier::cp_fill_aligned(offset, r.len));
                let outcome = aligned.map_or(ShadowOutcome::WifComp(Domain::DwordOffsetAndLength(r.len)), ShadowOutcome::Exact);
                shadow.named(at, ShadowRule::FillAlignment, 0, outcome, placed.ok().map(|(offset, _)| offset),
                    Some(super::barrier::CP_UNALIGNED));
            } else {
                shadow.check(at, CpCheck::FillWord.rule(), 0, ShadowOutcome::NotApplicable("empty_fill"), None);
                shadow.check(at, ShadowRule::FillAlignment, 0, ShadowOutcome::NotApplicable("empty_fill"), None);
            }
        }
        let reservation = if <D::WhatIf as WhatIfPolicy>::ENABLED {
            w.reserve_cp_writer(self.cp_packet(), r, None, false)
        } else { None };
        let at = if <D::WhatIf as WhatIfPolicy>::ENABLED { self.cp_packet().map(|(at, _)| at) } else { None };
        let result = w.cp_op(r, CpTransfer::Fill(v), at);
        // ALIAS-07b: a CP fill is a word written over its range: a depth target's HTILE bound there is cleared by it as by a dispatch fill
        // (`meta_filled`; the memory write itself was reported first, by `cp_op_evaluated`).
        if result.is_ok() && r.len != 0 {
            // The registers are those the command processor held for this packet (`Reader::dma_clear_regs`), not a draw's.
            w.images.meta_filled_with(r, v, clear_regs);
        }
        let predicate = NativePredicate::evaluate(|| result).1;
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            D::collecting(&mut w.allwhy).finish_writer(reservation, result.is_ok());
        }
        if <D::WhatIf as WhatIfPolicy>::ENABLED && let Some((at, _)) = self.cp_packet() {
            what_if_cp_record(D::what_if(&mut w.allwhy), at, r.len != 0, &result);
        }
        if let Err(failure) = result {
            if D::ENABLED {
                self.cp_failure(&mut w, r, failure.name, "fill destination", failure.blocked(), true);
            }
            w.holes.hole(Hole::new(failure.name, a));
            w.unrun.cmd = Unrun::NO_CMD;
            w.unrun.note(r);
            if <D::WhatIf as WhatIfPolicy>::ENABLED {
                w.observe_writer_notes(self.cp_packet().map(|(at, opcode)| WriterOwner { at, opcode }));
            }
        }
    }

    fn copy(&self, dst: u64, src: u64, bytes: u64) {
        self.sh.host.copy(dst, src, bytes);
        self.sh.baton.progress();
        let mut w = self.sh.world();
        w.flush_pending();
        w.close_draw();
        // A copy that is not recorded leaves its destination as the device had it: the range is on the book.
        let source = GuestRange { base: src, len: bytes };
        let target = GuestRange { base: dst, len: bytes };
        let found_source = if <D::WhatIf as WhatIfPolicy>::ENABLED && let Some((at, _)) = self.cp_packet() {
            let World { arena, allwhy, .. } = &mut *w;
            arena.locate_cp(source, &mut D::what_if(allwhy).fixcompc_trace(Some(at)))
        } else {
            w.arena.locate(source)
        };
        if <D::WhatIf as WhatIfPolicy>::ENABLED && let Some((at, _)) = self.cp_packet() {
            let found_target = w.arena.what_if_cp_target(target);
            let shadow = D::what_if(&mut w.allwhy);
            shadow.result(at, ShadowRule::CopySource, 0, found_source.map(|_| ()));
            shadow.result(at, ShadowRule::CopyTarget, 0, found_target.map(|_| ()));
            what_if_copy_checks(shadow, at, bytes, found_source, found_target);
        }
        let not_recorded = match found_source {
            Err(name) => {
                if D::ENABLED {
                    self.cp_failure(&mut w, source, name, "copy source", Some("cp_copy:source_device_range"), true);
                    if let Err(name) = w.arena.check_cp_target(target) {
                        self.cp_failure(&mut w, target, name, "copy destination", Some("cp_copy:destination_device_range"), false);
                    }
                }
                w.holes.hole(Hole::new(name, src));
                true
            }
            Ok(s) => {
                let reservation = if <D::WhatIf as WhatIfPolicy>::ENABLED {
                    w.reserve_cp_writer(self.cp_packet(), target, Some(source), false)
                } else { None };
                let at = if <D::WhatIf as WhatIfPolicy>::ENABLED { self.cp_packet().map(|(at, _)| at) } else { None };
                let result = w.cp_op(target, CpTransfer::Copy(s), at);
                let predicate = NativePredicate::evaluate(|| result).1;
                if <D::WhatIf as WhatIfPolicy>::ENABLED {
                    D::collecting(&mut w.allwhy).finish_writer(reservation, result.is_ok());
                }
                if <D::WhatIf as WhatIfPolicy>::ENABLED && let Some((at, _)) = self.cp_packet() {
                    what_if_cp_record(D::what_if(&mut w.allwhy), at, true, &result);
                }
                match result {
                Ok(_) => false,
                Err(failure) => {
                    if D::ENABLED {
                        self.cp_failure(&mut w, target, failure.name, "copy destination or recording", failure.blocked(), true);
                    }
                    w.holes.hole(Hole::new(failure.name, dst));
                    true
                }
                }
            }
        };
        if not_recorded {
            w.unrun.cmd = Unrun::NO_CMD;
            let r = GuestRange { base: dst, len: bytes };
            w.unrun.note(r);
            if <D::WhatIf as WhatIfPolicy>::ENABLED {
                w.observe_writer_notes(self.cp_packet().map(|(at, opcode)| WriterOwner { at, opcode }));
            }
            w.images.memory_written(r);
        }
        // What was copied from a range a shader wrote is that range's device copy, which the CPU view has not seen.
        let current = if <D::WhatIf as WhatIfPolicy>::ENABLED && let Some((at, _)) = self.cp_packet() {
            let shadow = D::what_if(&mut w.allwhy);
            let current = copy_cpu_current_with(&self.sh.written, src, bytes,
                &mut shadow.fixcompc_trace(Some(at)).entry(&seal::COPY_CPU_CURRENT, || self.sh.written.version()));
            shadow.check(at, CpCheck::CopyCpuStale.rule(), 0,
                ShadowOutcome::Selector { taken: !current, route: "copy_marks_cpu_destination_stale" }, Some(src));
            current
        } else {
            copy_cpu_current_with(&self.sh.written, src, bytes, &mut Evaluation::off())
        };
        if !current {
            self.sh.written.add(dst, dst + bytes);
        }
    }

    fn note_cpu_write(&self, a: u64, bytes: u64) {
        self.sh.host.note_cpu_write(a, bytes);
    }

    fn note_cpu_label(&self, a: u64, bytes: u64) {
        self.sh.host.note_cpu_label(a, bytes);
    }

    fn frame_start_stale(&self, a: u64, len: u64) -> bool {
        self.sh.host.frame_start_stale(a, len)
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


#[inline(always)]
fn cpu_current_with<P: EvaluationPolicy>(written: &Written, base: u64, len: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_cpu_current(written, base, len, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.cpu_current.use", result)
}

#[inline(always)]
fn decide_cpu_current<P: EvaluationPolicy>(written: &Written, base: u64, len: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if !written.overlaps(base, base.saturating_add(len)) {
        return rdna::decide!(P, evaluation, "wifcomp.fixcompc.cpu_current.accepted", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fixcompc.cpu_current.refused", false)
}

#[inline(always)]
fn copy_cpu_current_with<P: EvaluationPolicy>(written: &Written, base: u64, len: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    let result = decide_copy_cpu_current(written, base, len, evaluation);
    rdna::consume_decision!(P, evaluation, "wifcomp.fixcompc.copy_cpu_current.use", result)
}

#[inline(always)]
fn decide_copy_cpu_current<P: EvaluationPolicy>(written: &Written, base: u64, len: u64, evaluation: &mut Evaluation<'_, P>) -> bool {
    if !written.overlaps(base, base + len) {
        return rdna::decide!(P, evaluation, "wifcomp.fixcompc.copy_cpu_current.current", true);
    }
    rdna::decide!(P, evaluation, "wifcomp.fixcompc.copy_cpu_current.stale", false)
}

fn what_if_cp_record(shadow: &mut Scope, at: At, nonempty: bool, result: &Result<bool, CpFailure>) {
    use super::allwhy::what_if::wifcomp::Check;
    let outcome = match result {
        Ok(_) if !nonempty => ShadowOutcome::NotApplicable("empty_cp_operation"),
        Ok(_) => ShadowOutcome::Unresolved("cp_completion_pending"),
        Err(_) => ShadowOutcome::NotApplicable("cp_operation_not_recorded"),
    };
    shadow.cp_completion(at, outcome);
    let placement = match result {
        Err(failure) if !failure.placed => Err(failure.name),
        _ => Ok(()),
    };
    let recorded = match result {
        Err(failure) if !failure.placed => ShadowOutcome::Unresolved(failure.name),
        _ => ShadowOutcome::Exact(result.is_ok()),
    };
    let publication = ShadowOutcome::Exact(result.is_ok());
    let new_run = match result {
        Ok(new_run) => ShadowOutcome::Selector { taken: *new_run, route: "cp_frame_space_run_added" },
        Err(_) => ShadowOutcome::Unresolved("cp_recording_failed_before_write_publication"),
    };
    shadow.result(at, CpCheck::CpPlacement.rule(), 0, placement);
    shadow.check(at, CpCheck::CpWritten.rule(), 0, publication, None);
    shadow.check(at, CpCheck::CpNewRun.rule(), 0, new_run, None);
    shadow.named(at, ShadowRule::CpRecord, 0, recorded, None, result.as_ref().err().map(|failure| failure.name));
}

#[cfg(test)]
pub(super) fn what_if_copy(
    shadow: &mut Scope, at: At, len: u64,
    src: Result<BufRef, &'static str>, dst: Result<(u64, Option<ash::vk::Buffer>), &'static str>,
) {
    shadow.result(at, ShadowRule::CopySource, 0, src.map(|_| ()));
    shadow.result(at, ShadowRule::CopyTarget, 0, dst.map(|_| ()));
    what_if_copy_checks(shadow, at, len, src, dst);
}

fn what_if_copy_checks(
    shadow: &mut Scope, at: At, len: u64,
    src: Result<BufRef, &'static str>, dst: Result<(u64, Option<ash::vk::Buffer>), &'static str>,
) {
    use super::barrier::{cp_copy_length, cp_copy_overlaps, cp_dword_aligned};
    if src.is_err() {
        super::allwhy::what_if::wifcomp::note(shadow, at, super::allwhy::what_if::wifcomp::Check::CpPlacement, 0,
            ShadowOutcome::Unresolved("source_range_unplaced"), None);
        shadow.check(at, ShadowRule::CpRecord, 0, ShadowOutcome::Unresolved("source_range_unplaced"), None);
        shadow.cp_completion(at, ShadowOutcome::NotApplicable("copy_source_unplaced"));
        shadow.check(at, super::allwhy::what_if::wifcomp::Check::CpWritten.rule(), 0, ShadowOutcome::Exact(false), None);
    }
    let length_valid = cp_copy_length(src.map_or(len, |source| source.len), len);
    shadow.check(at, ShadowRule::CopyLength, 0, ShadowOutcome::Exact(length_valid), Some(len));
    if !length_valid {
        for rule in [ShadowRule::CopySourceAlignment, ShadowRule::CopyTargetAlignment, ShadowRule::CopyLengthAlignment, ShadowRule::CopyOverlap] {
            shadow.check(at, rule, 0, ShadowOutcome::NotApplicable("copy_length_refused"), None);
        }
        return;
    }
    shadow.check(at, ShadowRule::CopyLengthAlignment, 0, ShadowOutcome::Exact(cp_dword_aligned(len)), Some(len));
    shadow.named(at, ShadowRule::CopyLengthAlignment, 1, ShadowOutcome::MaskEqual { mask: 3, expected: 0 },
        None, Some(super::barrier::CP_UNALIGNED));
    let src_offset = src.ok().map(|b| b.offset);
    let dst_offset = dst.ok().map(|(offset, _)| offset);
    for (rule, offset, other, proof) in [
        (ShadowRule::CopySourceAlignment, src_offset, dst_offset, "destination_placed_with_same_extent"),
        (ShadowRule::CopyTargetAlignment, dst_offset, src_offset, "source_placed_with_same_extent"),
    ] {
        let outcome = match (offset, other) {
            (None, _) => ShadowOutcome::WifComp(super::allwhy::what_if::wifcomp::Domain::DwordOffset),
            (Some(offset), None) => ShadowOutcome::Assumed { pass: cp_dword_aligned(offset), proof },
            (Some(offset), Some(_)) => ShadowOutcome::Exact(cp_dword_aligned(offset)),
        };
        shadow.check(at, rule, 0, outcome, offset);
    }
    let overlap = match (src, dst) {
        (Ok(src), Ok((offset, Some(buffer)))) =>
            ShadowOutcome::Exact(!cp_copy_overlaps(src, BufRef { buffer, offset, len })),
        (Ok(_), Ok((_, None))) =>
            ShadowOutcome::Assumed { pass: true, proof: "private_frame_space_buffer_allocated" },
        _ => {
            let held = src_offset.or(dst_offset);
            if !cp_dword_aligned(len) || held.is_some_and(|offset| !cp_dword_aligned(offset) || offset.checked_add(len).is_none()) {
                ShadowOutcome::NotApplicable("valid_dword_placement_impossible")
            } else {
                ShadowOutcome::WifComp(super::allwhy::what_if::wifcomp::Domain::CopyPlacement { len, held })
            }
        }
    };
    shadow.check(at, ShadowRule::CopyOverlap, 0, overlap, None);
}

#[cfg(test)]
#[test]
fn what_if_copy_keeps_destination_alignment_after_a_missing_source() {
    use super::allwhy::CollectWithWhatIf as Diagnostics;
    fn report(src_offset: Option<u64>, dst_offset: u64) -> String {
        let mut totals = <Diagnostics as ReplayDiagnostics>::Totals::default();
        let mut frame = Diagnostics::start(&totals, 0);
        let at = At { queue: 1, submit: 0, packet: 16, seq: 2 };
        let src = src_offset.map(|offset| BufRef { buffer: ash::vk::Buffer::null(), offset, len: 4 }).ok_or("fixture_source_missing");
        what_if_copy(Diagnostics::what_if(&mut frame), at, 4, src, Ok((dst_offset, Some(ash::vk::Buffer::null()))));
        Diagnostics::finish(frame, &mut totals).unwrap()
    }
    for residue in 0..4 {
        let blocked = report(None, 16 + residue);
        let real = report(Some(0), 16 + residue);
        let verdict = if residue == 0 { "PASS" } else { "FAIL" };
        assert!(blocked.contains(&format!("mode=ASSUMED(source_placed_with_same_extent) outcome={verdict} reason=cp_unaligned")), "{blocked}");
        assert!(real.contains(&format!("mode=EXACT outcome={verdict} reason=cp_unaligned")), "{real}");
        assert!(blocked.contains("fixture_source_missing"));
        assert!(!real.contains("fixture_source_missing"));
    }
}

#[cfg(test)]
#[test]
fn what_if_cp_copy_and_fill_preserve_recording_and_bytes_in_all_four_cells() {
    let _device = crate::mem::test_state::DEVICE.lock();
    use super::allwhy::{Collect, CollectWithWhatIf, Collector};
    use super::allwhy::what_if::{Off, On};
    use super::super::{images::ImageAllWhyOnly, prtpics::policy::{Off as PicturesOff, Record}};
    use ash::vk;

    fn run<D: ReplayDiagnostics, P: PicturePolicy>() -> (Vec<Result<(), &'static str>>, [u8; 16], u64) {
        let mut totals = D::Totals::default();
        let mut frame = D::start(&totals, 0);
        let ctx = crate::gpu::vk::ctx();
        let (buffer, memory) = ctx.device_buffer(16, vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST).unwrap();
        let mut rec = VkRecorder::<P>::with_pictures(Vec::new(), Arc::new(Default::default())).unwrap();
        let at = At { queue: 1, submit: 0, packet: 16, seq: 2 };
        let source = BufRef { buffer, offset: 0, len: 4 };
        let dst = |offset| BufRef { buffer, offset, len: 4 };
        let mut results = vec![rec.cp_fill(BufRef { len: 16, ..source }, 0x4242_4242)];
        results.push(rec.cp_fill(source, 0x1234_5678));
        for offset in [0, 5, 8, 12] {
            if <D::WhatIf as WhatIfPolicy>::ENABLED {
                what_if_copy(D::what_if(&mut frame), At { seq: offset + 3, ..at }, 4, Ok(source), Ok((offset, Some(buffer))));
            }
            let result = rec.cp_copy(source, dst(offset));
            if <D::WhatIf as WhatIfPolicy>::ENABLED {
                let at = At { seq: offset + 3, ..at };
                let record = result.map(|()| false).map_err(|name| CpFailure { name, placed: true });
                what_if_cp_record(D::what_if(&mut frame), at, true, &record);
            }
            results.push(result);
        }
        let mut bytes = [0u8; 16];
        let read_back = rec.read_back(BufRef { len: 16, ..source }, &mut bytes);
        let submits = rec.submits;
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            D::what_if(&mut frame).cp_fence(read_back);
            let text = D::finish(frame, &mut totals).unwrap();
            assert!(text.contains("check=cp.copy.overlap "));
            assert_eq!(text.matches("check=cp.record.completion ").count(), 4);
            assert!(text.contains("empty_cp_operation") || text.contains("cp_operation_not_recorded"));
            assert!(!text.contains("cp_completion_pending"));
        }
        read_back.unwrap();
        drop(rec);
        unsafe {
            ctx.device.destroy_buffer(buffer, None);
            ctx.device.free_memory(memory, None);
        }
        (results, bytes, submits as u64)
    }

    let _lock = super::super::bindless::one_stream();
    if crate::gpu::vk::init().is_err() {
        return;
    }
    type AllWhyOnly<W> = Collector<NoDiag, ImageAllWhyOnly, W>;
    let expected = run::<Collect, PicturesOff>();
    assert_eq!(expected.0, [Ok(()), Ok(()), Err("cp_copy_overlap"), Err(super::barrier::CP_UNALIGNED), Ok(()), Ok(())]);
    assert_eq!(&expected.1[4..8], &[0x42; 4]);
    assert_eq!(&expected.1[8..12], &0x1234_5678u32.to_le_bytes());
    assert_eq!(expected, run::<CollectWithWhatIf, PicturesOff>());
    assert_eq!(run::<Collect, Record>(), run::<CollectWithWhatIf, Record>());
    assert_eq!(run::<AllWhyOnly<Off>, PicturesOff>(), run::<AllWhyOnly<On>, PicturesOff>());
    assert_eq!(run::<AllWhyOnly<Off>, Record>(), run::<AllWhyOnly<On>, Record>());
}

// ---------------------------------------------------------------------------------------------
// Draws and dispatches reach the consumers
// ---------------------------------------------------------------------------------------------

/// `--compare-gimg` only: what the consumer said of the command (nothing without the table).
fn note_verdict(unrun: &mut Unrun, cmd: u64, v: &Verdict, tainted: bool) {
    if let Some(n) = unrun.notes.as_mut().and_then(|n| n.get_mut(&cmd)) {
        n.verdict = match v {
            Verdict::Done if tainted => "tainted".to_string(),
            Verdict::Done => "done".to_string(),
            Verdict::Skip(name) | Verdict::SkipDetail(name, _) => (*name).to_string(),
        };
    }
}

fn is_dispatch(opcode: u32) -> bool {
    matches!(opcode, op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT)
}

/// The reader's command hook sends draws to the draw consumer. The compute book sends
/// dispatches and their refusals to DispatchAdapter.
struct ReaderSeal {
    run: rdna::seal::Run,
    batch: rdna::seal::WitnessBatch,
}

trait ReaderSealStorage: Send + 'static {
    fn seal(&mut self) -> Option<&mut ReaderSeal>;
}

impl ReaderSealStorage for () {
    fn seal(&mut self) -> Option<&mut ReaderSeal> { None }
}

impl ReaderSealStorage for Option<ReaderSeal> {
    fn seal(&mut self) -> Option<&mut ReaderSeal> { self.as_mut() }
}

struct Hook<D: ReplayDiagnostics, P: PicturePolicy, S: ReaderSealStorage> {
    sh: Arc<Shared<D, P>>,
    reader_seal: S,
}

impl<D: ReplayDiagnostics, P: PicturePolicy, S: ReaderSealStorage> CommandHook for Hook<D, P, S> {
    fn what_if_packet(&mut self, at: At, opcode: u32, header: u32, words: u64, predicated: bool) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let mut w = self.sh.world();
            let scope = D::what_if(&mut w.allwhy);
            // fixm4mem3: the previous command has ended; its seal evidence is folded and dropped.
            scope.command_end();
            scope.packet(at, opcode, header, words, predicated);
        }
    }

    fn what_if_dma_range(&mut self, at: At, base: u64, len: u64, state: super::super::effects::DmaInsert) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let mut w = self.sh.world();
            state.record(D::what_if(&mut w.allwhy), at, base, len);
        }
    }

    fn what_if_dma_timeout(&mut self, at: At, base: u64, len: u64, checks: super::super::effects::dma_ranges::TimeoutChecks) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let mut w = self.sh.world();
            checks.record(D::what_if(&mut w.allwhy), at, base, len);
        }
    }

    fn what_if_dma_check(&mut self, at: At, check: super::allwhy::what_if::wifcomp::Check,
        part: u8, outcome: ShadowOutcome, value: Option<u64>,
    ) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let mut w = self.sh.world();
            super::allwhy::what_if::wifcomp::note(D::what_if(&mut w.allwhy), at, check, part, outcome, value);
        }
    }

    fn what_if_native_dma_check(
        &mut self, at: At, check: CpCheck, part: u8, outcome: ShadowOutcome, value: Option<u64>,
        predicate: NativePredicate,
    ) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let mut w = self.sh.world();
            D::what_if(&mut w.allwhy).native_receipt(at, check.rule(), part, outcome, value, None, predicate);
        }
    }

    fn what_if_dma_form(&mut self, at: At, control: u32, command: u32) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let mut w = self.sh.world();
            super::super::effects::what_if_dma_form(D::what_if(&mut w.allwhy), at, control, command);
        }
    }

    fn what_if_tail(&mut self, at: At, end: Option<u128>, reason: &'static str) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let mut w = self.sh.world();
            D::what_if(&mut w.allwhy).tail(at, end, reason);
        }
    }

    fn what_if_reader(
        &mut self, at: At, check: super::allwhy::what_if::wiftrans::Check,
        outcome: super::allwhy::what_if::Outcome, operand: Option<u64>, reason: &'static str,
    ) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let mut w = self.sh.world();
            super::allwhy::what_if::wiftrans::record(D::what_if(&mut w.allwhy), at, check, 0, outcome, operand, reason);
        }
    }

    fn what_if_reader_predicate(&mut self, at: At, visit: super::super::reader::ReaderPredicateVisit) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let mut w = self.sh.world();
            super::allwhy::what_if::wiftrans::record_reader(D::what_if(&mut w.allwhy), at, visit);
        }
    }

    fn with_what_if_reader_batch(&mut self, evaluate: &mut dyn FnMut(&mut rdna::seal::WitnessBatch, rdna::seal::Run)) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let mut world = self.sh.world();
            let scope = D::what_if(&mut world.allwhy);
            if let Some(run) = scope.shader_checks.seal_run() {
                evaluate(<rdna::seal::On as WhatIfPolicy>::seal_batch(scope), run);
            }
        }
    }

    fn with_what_if_reader_seal(&mut self, evaluate: &mut dyn FnMut(&mut rdna::seal::WitnessBatch, rdna::seal::Run)) {
        if let Some(seal) = self.reader_seal.seal() {
            evaluate(&mut seal.batch, seal.run);
        }
    }

    fn flush_what_if_reader_seal(&mut self) {
        if let Some(seal) = self.reader_seal.seal() && seal.batch.events().next().is_some() {
            let mut world = self.sh.world();
            let scope = D::what_if(&mut world.allwhy);
            <rdna::seal::On as WhatIfPolicy>::seal_batch(scope).append(std::mem::take(&mut seal.batch));
        }
    }

    fn with_what_if_packet_decisions(&mut self, evaluate: &mut dyn FnMut(&mut rdna::seal::WitnessBatch, rdna::seal::Run)) {
        self.with_what_if_reader_batch(evaluate);
    }

    fn supplies_short_packet_finding(&self) -> bool {
        <D::WhatIf as WhatIfPolicy>::ENABLED
    }

    fn what_if_packet_end(&mut self, at: At, flow: super::super::reader::Flow, private_opcode: Option<u32>) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let mut w = self.sh.world();
            D::what_if(&mut w.allwhy).packet_end(at, flow, private_opcode);
            w.observe_writer_notes(None);
        }
    }

    fn command(&mut self, c: &CommandCtx<'_>) {
        let at = At { queue: c.queue, submit: c.submit, packet: c.at, seq: c.seq };
        self.sh.baton.progress();
        if is_dispatch(c.opcode) {
            return;
        }
        let mut w = self.sh.world();
        w.flush_pending();
        w.settle_over_budget(&at);
        w.unrun.cmd = at.cmd();
        w.images.set_command(at.cmd());
        if let Some(n) = w.unrun.notes.as_mut() {
            n.insert(at.cmd(), CmdNote { order: n.len() as u64, kind: "draw", packet: at.packet, ..CmdNote::default() });
        }
        let v = if D::ENABLED {
            let opcode = if c.instance_ids.is_some() { crate::hle::libs::agc_cmd::pop::DRAW_INDEX_MULTI_INSTANCED } else { c.opcode };
            w.observe_writers();
            let start = w.holes.0.len();
            let mut evidence = std::mem::take(D::collecting(&mut w.allwhy).start(at, opcode));
            w.images.observe_image_command(at);
            let verdict = if <D::WhatIf as WhatIfPolicy>::ENABLED {
                w.writer_command(Some((at, opcode)));
                let verdict = w.with_ctx_and_diagnostics(|cx, draw, _, collected| {
                    let capture = super::allwhy::what_if::wifrange::Capture::new(at, D::what_if(collected), cx.io.rec.write_epoch());
                    draw.what_if_binding_ranges(&at, c, cx, &capture);
                    let stage_writers = D::collecting(collected).writer_read_view(
                        cx.unrun.what_if_replay_book(), Some(WriterOwner { at, opcode }),
                    );
                    let scope = D::what_if(collected);
                    scope.attachment_writers = Some(stage_writers.clone());
                    scope.stage_writers = Some(stage_writers);
                    draw.what_if_stages(at, c, cx, scope);
                    scope.stage_writers = None;
                    let verdict = draw.draw_what_if(&at, c, cx, &mut evidence, D::what_if(collected));
                    D::what_if(collected).attachment_writers = None;
                    verdict
                });
                w.writer_command(None);
                verdict
            } else {
                w.with_ctx(|cx, draw, _| draw.draw_observed(&at, c, cx, &mut evidence))
            };
            if <D::WhatIf as WhatIfPolicy>::ENABLED {
                w.observe_writer_notes(Some(WriterOwner { at, opcode }));
            }
            let w = &mut *w;
            let holes = &w.holes.0[start..];
            let first = super::allwhy::first_hole(holes, at, verdict);
            let tainted = w.unrun.taint.is_tainted(at.cmd());
            w.images.observe_image_writes(at.cmd(), verdict == Verdict::Done, &mut evidence, Some(super::allwhy::CommandHoles { at, start, holes }));
            let observed = D::collecting(&mut w.allwhy);
            observed.own_command_holes(start, &w.holes.0[start..]);
            *observed.start(at, opcode) = evidence;
            observed.finish(at, opcode, verdict, first, tainted, false);
            verdict
        } else {
            issue_draw(&mut w, &at, c)
        };
        let tainted = w.unrun.taint.is_tainted(at.cmd());
        note_verdict(&mut w.unrun, at.cmd(), &v, tainted);
        if tainted && v == Verdict::Done {
            w.tainted_at.push((at, false));
        }
        if w.unrun.run_all && let Verdict::Skip(n) | Verdict::SkipDetail(n, _) = v {
            let hole = w.holes.0.iter().rev().take(4).find(|h| h.at.is_some_and(|a| a.seq == at.seq && a.queue == at.queue)).map_or_else(|| n.to_string(), |h| h.name.clone());
            w.refused_at.push((at, false, n, hole));
        }
        if let Some(probe) = w.instance_counter.as_mut() {
            probe.draw(at, c, v, tainted);
        }
        w.prt_reads(at, false, &v, tainted);
        w.draws.note_taint(v, tainted);
    }

    fn replay_dispatch_packet(&mut self, at: At, opcode: u32, regs: &Regs, packet: &Result<DispatchPacket, &'static str>) {
        if !D::ENABLED {
            return;
        }
        let mut w = self.sh.world();
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let limits = w.dispatch.what_if_group_limits();
            super::super::compute::what_if_packet(at, regs, packet, limits, D::what_if(&mut w.allwhy));
        }
        let evidence = D::collecting(&mut w.allwhy).start(at, opcode);
        super::super::regs::regvalid::observe_dispatch(regs, evidence);
        super::super::compute::observe_packet(at, regs, packet, evidence);
    }

    fn replay_reader_finding(&mut self, packet: Option<(At, u32, bool)>, name: &'static str, detail: u32) {
        if D::ENABLED {
            let mut w = self.sh.world();
            D::collecting(&mut w.allwhy).reader_finding(packet, name, detail);
        }
    }

    fn replay_reader_draw(&mut self, at: At, opcode: u32, reason: Option<(&'static str, u32)>) {
        if D::ENABLED {
            let mut w = self.sh.world();
            let observed = D::collecting(&mut w.allwhy);
            let verdict = reason.map_or(Verdict::Done, |(name, detail)| Verdict::SkipDetail(name, detail));
            if reason.is_some() {
                let block = if opcode == crate::hle::libs::agc_cmd::pop::DRAW_INDEX_MULTI_INSTANCED { "multi_instanced_inputs" } else { "command_operands" };
                observed.start(at, opcode).unevaluated(format!("{block}:packet_layout"));
            }
            observed.finish(at, opcode, verdict, reason.map(|(name, _)| name.to_owned()), false, true);
        }
    }
}

fn issue_draw<D: ReplayDiagnostics, P: PicturePolicy>(w: &mut World<D, P>, at: &At, c: &CommandCtx<'_>) -> Verdict {
    #[cfg(not(feature = "live5-timing"))]
    return w.with_ctx(|cx, draw, _| draw.draw(at, c, cx));
    #[cfg(feature = "live5-timing")]
    w.with_ctx(|cx, draw, _| {
            if !super::super::live5time::on() {
                return draw.draw(at, c, cx);
            }
            let log = std::cell::Cell::new(0);
            super::super::live5time::timed(false, || log.get(), |v: &Verdict| match v { Verdict::Skip(n) | Verdict::SkipDetail(n, _) => *n, Verdict::Done => "done" }, || {
                let v = draw.not_run(at, c, cx);
                log.set(cx.unrun.book().map_or(0, |u| u.log_len()));
                v
            })
    })
}

/// The compute book's sink: a dispatch of an identified program goes to the dispatch consumer, after the open
/// rendering instance is closed.
struct DispatchAdapter<D: ReplayDiagnostics, P: PicturePolicy> {
    sh: Arc<Shared<D, P>>,
}

impl<D: ReplayDiagnostics, P: PicturePolicy> DispatchSink for DispatchAdapter<D, P> {
    fn dispatch(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs) -> Verdict {
        self.sh.baton.progress();
        let mut w = self.sh.world();
        w.flush_pending();
        w.settle_over_budget(at);
        w.unrun.cmd = at.cmd();
        w.images.set_command(at.cmd());
        if let Some(n) = w.unrun.notes.as_mut() {
            n.insert(at.cmd(), CmdNote { order: n.len() as u64, kind: "dispatch", packet: at.packet, program: format!("cs={program:x}"), ..CmdNote::default() });
        }
        if let Some(mut probe) = w.mask_probe.take() {
            match probe.before(&mut *w, *at, d, program, regs) {
                Err(reason) => eprintln!("mask8 inconclusive {reason}"),
                Ok(()) if !probe.finished() => w.mask_probe = Some(probe),
                Ok(()) => (),
            }
        }
        let opcode = if D::ENABLED && d.groups.is_none() { op::DISPATCH_INDIRECT } else { op::DISPATCH_DIRECT };
        let mut evidence = D::ENABLED.then(|| {
            w.observe_writers();
            std::mem::take(D::collecting(&mut w.allwhy).start(*at, opcode))
        });
        let mut start = 0;
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            w.writer_command(Some((*at, opcode)));
        }
        let counter_step = w.instance_counter.as_ref().and_then(|probe| probe.dispatch_index(*at));
        let v = w.with_counter_ctx(|cx, draw, dispatch, collected, counter| {
            draw.close(cx);
            if let (Some(step), Some(probe)) = (counter_step, counter) {
                probe.before(step, *at, d, program, regs, cx);
            }
            if <D::WhatIf as WhatIfPolicy>::ENABLED {
                let arguments = super::super::compute::what_if_arguments(
                    *at, d, regs, &cx.io, &*cx.images, cx.unrun.what_if_replay_book(),
                    dispatch.what_if_group_limits(), D::what_if(collected),
                );
                let capture = super::allwhy::what_if::wifrange::Capture::new(*at, D::what_if(collected), cx.io.rec.write_epoch());
                dispatch.what_if_binding_ranges(at, d, program, regs, cx, &capture);
                if let Some(evidence) = evidence.as_mut() {
                    evidence.observe_table_slots = true;
                    evidence.want_table_probe = D::what_if(collected).table_probe_wanted();
                }
                super::allwhy::what_if::shader_probe::dispatch(D::what_if(collected), *at, d, arguments, program, regs, cx, &*self.sh.registry, &*dispatch);
            }
            if D::ENABLED {
                // A hole from closing the previous draw belongs to that draw.
                start = cx.io.holes.emitted();
                cx.images.observe_image_command(*at);
                let evidence = evidence.as_mut().expect("run-all evidence");
                if <D::WhatIf as WhatIfPolicy>::ENABLED {
                    return dispatch.dispatch_what_if(at, d, program, regs, cx, evidence, D::what_if(collected));
                }
                return dispatch.dispatch_observed(at, d, program, regs, cx, evidence);
            }
            // A skipped dispatch notes the ranges it would have written (the consumer's duty, see `Unrun`).
            #[cfg(feature = "live5-timing")]
            if super::super::live5time::on() {
                let log = std::cell::Cell::new(0);
                return super::super::live5time::timed(true, || log.get(), |v: &Verdict| match v { Verdict::Skip(n) | Verdict::SkipDetail(n, _) => *n, Verdict::Done => "done" }, || {
                    super::super::live5time::mark(super::super::live5time::Part::DStore);
                    let v = dispatch.dispatch(at, d, program, regs, cx);
                    super::super::live5time::mark(super::super::live5time::Part::Idle);
                    log.set(cx.unrun.book().map_or(0, |u| u.log_len()));
                    v
                });
            }
            dispatch.dispatch(at, d, program, regs, cx)
        });
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            w.writer_command(None);
            w.observe_writer_notes(Some(WriterOwner { at: *at, opcode }));
        }
        let tainted = w.unrun.taint.is_tainted(at.cmd());
        note_verdict(&mut w.unrun, at.cmd(), &v, tainted);
        if tainted && v == Verdict::Done {
            w.tainted_at.push((*at, true));
        }
        if D::ENABLED {
            let w = &mut *w;
            let holes = &w.holes.0[start..];
            let first = super::allwhy::first_hole(holes, *at, v);
            let mut evidence = evidence.expect("run-all evidence");
            if <D::WhatIf as WhatIfPolicy>::ENABLED {
                let scope = D::what_if(&mut w.allwhy);
                for (resource, outcome) in std::mem::take(&mut evidence.table_slot_domains) {
                    scope.table_slot_domain(*at, resource, outcome);
                }
                if let Some(job) = evidence.table_probe.take() {
                    scope.enqueue_table_probe(*at, job);
                }
            }
            w.images.observe_image_writes(at.cmd(), v == Verdict::Done, &mut evidence, Some(super::allwhy::CommandHoles { at: *at, start, holes }));
            let observed = D::collecting(&mut w.allwhy);
            observed.own_command_holes(start, &w.holes.0[start..]);
            *observed.start(*at, opcode) = evidence;
            observed.finish(*at, opcode, v, first, tainted, false);
        }
        if w.unrun.run_all && let Verdict::Skip(n) | Verdict::SkipDetail(n, _) = v {
            let hole = w.holes.0.iter().rev().take(4).find(|h| h.at.is_some_and(|a| a.seq == at.seq && a.queue == at.queue)).map_or_else(|| n.to_string(), |h| h.name.clone());
            w.refused_at.push((*at, true, n, hole));
        }
        if let Some(mut probe) = w.mask_probe.take() {
            match probe.after(&*w, *at, v, tainted) {
                Err(reason) => eprintln!("mask8 inconclusive {reason}"),
                Ok(()) => w.mask_probe = Some(probe),
            }
        }
        if let Some(step) = counter_step {
            let World { instance_counter, arena, images, unrun, rec, .. } = &mut *w;
            if let Some(probe) = instance_counter {
                let sources = CounterSources { arena, images: &**images, book: super::seam::BookRef::Plain(unrun) };
                probe.after(step, *at, v, tainted, sources, rec);
            }
        }
        w.prt_reads(*at, true, &v, tainted);
        w.dispatches.note_taint(v, tainted);
        v
    }

    /// A dispatch refused before it reached the consumer because its packet did not decode (too short, or an indirect base it stands
    /// on unknown) is a refusal like any other: named with a hole and counted.
    fn packet_refused(&mut self, at: &At, addr: u64, program: u64, regs: &Regs, why: &'static str) {
        {
            let mut w = self.sh.world();
            let mut h = Hole::new(why, at.packet);
            h.at = Some(*at);
            w.holes.hole(h);
            w.dispatches.note(Verdict::Skip(why));
            if w.unrun.run_all {
                w.refused_at.push((*at, true, why, why.to_string()));
            }
        }
        // What the program writes is noted by the registered program, as the consumer's own refusals do.
        let mut w = self.sh.world();
        w.unrun.cmd = at.cmd();
        w.images.set_command(at.cmd());
        w.with_ctx(|cx, _, dispatch| dispatch.packet_refused_before(at, addr, program, regs, why, cx));
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            w.observe_early_dispatch_notes(*at);
        }
        if D::ENABLED {
            finish_early_dispatch(&mut w, *at, why, "dispatch_launch:packet");
        }
    }

    fn skipped(&mut self, at: &At, addr: Option<u64>, regs: &Regs, why: &'static str) {
        let mut w = self.sh.world();
        let mut h = Hole::new(why, addr.unwrap_or(at.packet));
        h.at = Some(*at);
        w.holes.hole(h);
        w.dispatches.note(Verdict::Skip(why));
        if w.unrun.run_all {
            w.refused_at.push((*at, true, why, why.to_string()));
        }
        w.unrun.cmd = at.cmd();
        w.images.set_command(at.cmd());
        if <D::WhatIf as WhatIfPolicy>::ENABLED && let Some(addr) = addr
            && matches!(why, super::super::compute::refusal::PGM_UNREGISTERED | refusal::SHADER_HEADER_UNREAD)
        {
            w.with_ctx_and_diagnostics(|cx, _, _, frame| {
                use super::allwhy::what_if::wiftrans::{Check, record};
                let scope = D::what_if(frame);
                let index = scope.shader_checks.held_compute.get_or_insert_with(|| held_compute::HeldComputeHeaders::scan(&self.sh.host));
                let lookup = match index {
                    Ok(index) => index.resolve(addr, |base, out| held_compute::read_versioned(cx, *at, base, out)),
                    Err(reason) => Err(*reason),
                };
                let (outcome, reason) = match lookup {
                    Ok(header) => {
                        scope.shader_checks.detail(*at, 2, &[format!("held_compute_header={:#x} code_base={:#x} entry_extent={}",
                            header.header, header.base, header.size).into()]);
                        (ShadowOutcome::Exact(true), "held_compute_header_and_program_pair")
                    }
                    Err(reason) => (ShadowOutcome::Unresolved(reason), reason),
                };
                record(scope, *at, Check::Registration, 2, outcome, Some(addr), reason);
            });
        }
        w.with_ctx(|cx, _, dispatch| match addr {
            Some(addr) => dispatch.skipped_before(at, addr, regs, why, cx),
            None => cx.unrun.raise(why),
        });
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            w.observe_early_dispatch_notes(*at);
        }
        if D::ENABLED {
            let missing = if addr.is_some() { "dispatch_shader:registry" } else { "dispatch_shader:register_proof" };
            finish_early_dispatch(&mut w, *at, why, missing);
        }
    }
}

fn finish_early_dispatch<D: ReplayDiagnostics, P: PicturePolicy>(w: &mut World<D, P>, at: At, why: &'static str, missing: &str) {
    if <D::WhatIf as WhatIfPolicy>::ENABLED {
        use super::allwhy::what_if::{Outcome, Rule, wifrange::RangeRule};
        D::what_if(&mut w.allwhy).check(at, Rule::Range(RangeRule::ResourcePlan), 0, Outcome::Unresolved(why), None);
    }
    let observed = D::collecting(&mut w.allwhy);
    let opcode = observed.opcode(at).unwrap_or(op::DISPATCH_DIRECT);
    observed.start(at, opcode).unevaluated(missing);
    observed.finish(at, opcode, Verdict::Skip(why), Some(why.to_owned()), false, true);
}

// ---------------------------------------------------------------------------------------------
// Program identification from the saved memory
// ---------------------------------------------------------------------------------------------

/// The shader objects of the saved frame, as the game registered them (`sceAgcCreateShader` ran before the save): a
/// program address is registered when a header laid out after its code names it. One registry serves a whole replay: the
/// dispatches ask it for compute programs (`ProgramRegistry::lookup`), the draws for the shader object of every graphics
/// stage they run (`StageObjects`, through `DrawPrograms` for the program sizes). It reads the saved memory only, through the
/// host (`census.rs`'s `find_header` and the agc registry's `register_saved_shader`, over the saved memory instead of mapped
/// memory), and only inside the frame's listed blocks: a search never makes holes. Its tables are the frame's: `begin_frame`
/// empties them, because the memory changes from one frame of a session to the next.
pub struct SavedRegistry {
    host: Arc<FileHost>,
    table: RwLock<Arc<LiveTable>>,
    cache: Mutex<HashMap<u64, Lookup>>,
    /// The graphics stages' objects by code address (the draw path's one lookup per stage address and frame).
    stages: Mutex<HashMap<u64, Staged>>,
    next: AtomicU64,
    /// Saved replay only. Shared with the live replay's reader-only pre-pass.
    headerless: std::collections::HashSet<ReplayKey>,
    /// Every (header address, code address) this frame's lookups identified through a header laid out after the code
    /// (`header_after`), never one `find_headerless` accepted: what the game's own registrations of the frame's programs were made from
    /// (`found`). Sorted and without repeats by its type.
    found: Mutex<BTreeSet<(u64, u64)>>,
    /// Saved replay only (`with_forms`): the store's installed compute forms. A program with no header whose content hash they hold is
    /// registered by `find_headerless` with or without module evidence (owner G487: a missing proof of where the code sits does not skip
    /// the dispatch; only a program the store does not hold does).
    forms: Option<ReplayForms>,
    /// Saved replay only (`with_executable`): the game's own executable, which proves the words of a detached built-in program.
    executable: Option<Arc<ReplayExecutable>>,
    /// The objects the game's executable places for graphics code with no object beside it (`with_placed_objects`). The replay's stage
    /// decode (`NativeStages::on_saved`) takes them through `set_placed_objects`. None: the decode reads the live process's own (none in a replay).
    placed: Option<Arc<PlacedObjects>>,
    /// How many programs `find_headerless` registered by the store's forms alone, by whether the executable proves the words:
    /// (proven, unproven). One per distinct address and frame (the lookup cache answers the rest).
    proven: AtomicU64,
    unproven: AtomicU64,
}

/// The program size a registration holds: 1 byte to 1 MiB less one, as the game's registry keeps it (`agc::shader_code_size`
/// answers a size only where `n > 0 && n < 1 << 20`). Any other is the named refusal, never a silent absent. (The header search
/// reaches 1 MiB after the code, so a header declaring exactly 1 MiB is found and refused here; one declaring more is out of the
/// search and no registration, as in the game.)
fn registered_size(bytes: u64) -> Result<usize, &'static str> {
    if bytes == 0 || bytes >= 1 << 20 {
        return Err(refusal::SHADER_PROGRAM_SIZE_OUT_OF_RANGE);
    }
    Ok(bytes as usize)
}

/// How many 256-byte steps after a code address a header can lie: the registry's largest size (1 MiB, see `registered_size`).
const HEADER_SEARCH_STEPS: u64 = (1 << 20) / 256;

const HEADER_MAGIC: u32 = crate::hle::libs::agc::shader::MAGIC;
const HEADER_VERSION: u32 = crate::hle::libs::agc::shader::VERSION;

/// What the registry knows of one graphics stage address: its shader object and the program registration it makes.
#[derive(Clone, Copy)]
struct Staged {
    object: StageObject,
    lookup: Lookup,
}

/// The frame's saved memory through the host, inside the frame's listed blocks only.
struct View<'a> {
    host: &'a FileHost,
    table: &'a LiveTable,
}

impl View<'_> {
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

    /// `out.len()` bytes at `a`; None when any is outside the saved blocks.
    fn read(&self, a: u64, out: &mut [u8]) -> Option<()> {
        self.table.contains(a, out.len() as u64).then(|| self.host.read_bytes(a, out))
    }
}

impl crate::gpu::native_pass::direct::capture::MemRead for View<'_> {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> Option<()> {
        View::read(self, addr, out)
    }
}

/// Both header reads use the game's registration layout. The replay
/// observation can supply exact held bytes from outside the live table.
trait HeaderBytes {
    fn read(&self, addr: u64, out: &mut [u8]) -> Option<()>;

    fn rd32(&self, addr: u64) -> Option<u32> {
        let mut bytes = [0; 4];
        self.read(addr, &mut bytes)?;
        Some(u32::from_le_bytes(bytes))
    }

    fn rd64(&self, addr: u64) -> Option<u64> {
        let mut bytes = [0; 8];
        self.read(addr, &mut bytes)?;
        Some(u64::from_le_bytes(bytes))
    }

    fn rd8(&self, addr: u64) -> Option<u8> {
        self.rd32(addr & !3).map(|word| (word >> (8 * (addr & 3))) as u8)
    }
}

impl HeaderBytes for View<'_> {
    fn read(&self, addr: u64, out: &mut [u8]) -> Option<()> { View::read(self, addr, out) }
    fn rd32(&self, addr: u64) -> Option<u32> { View::rd32(self, addr) }
    fn rd64(&self, addr: u64) -> Option<u64> { View::rd64(self, addr) }
}

impl<F: Fn(u64, &mut [u8]) -> Option<()>> HeaderBytes for F {
    fn read(&self, addr: u64, out: &mut [u8]) -> Option<()> { self(addr, out) }
}

/// A view that notes whether a read fell outside the saved blocks (the record is then unread, not laid out wrongly).
struct Tracked<'a> {
    view: View<'a>,
    missed: bool,
}

impl crate::gpu::native_pass::direct::capture::MemRead for Tracked<'_> {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> Option<()> {
        let got = self.view.read(addr, out);
        self.missed |= got.is_none();
        got
    }
}

/// The header laid out after a stage's code.
struct Header {
    /// Its address.
    at: u64,
    /// The stage kind its type byte names (None: the byte is not in the saved blocks).
    kind: Option<u8>,
    /// The code size in bytes it declares.
    size: u32,
}

struct HeaderView<'a, 'b, const REPLAY: bool> {
    listed: &'a View<'a>,
    extra: Option<&'b dyn Arena>,
}

impl<const REPLAY: bool> HeaderView<'_, '_, REPLAY> {
    fn read(&self, addr: u64, out: &mut [u8]) -> Option<()> {
        if REPLAY {
            if self.listed.host.what_if_metadata(addr, out).is_some() {
                return Some(());
            }
            let extra = self.extra?;
            if out.len() == 1 {
                let range = GuestRange { base: addr, len: out.len() as u64 };
                return extra.read(range, out).ok();
            }
            // A field can cross the end of a saved range. Join only the
            // individual bytes each source actually proves.
            for (i, byte) in out.iter_mut().enumerate() {
                self.read(addr.checked_add(i as u64)?, std::slice::from_mut(byte))?;
            }
            Some(())
        } else {
            self.listed.read(addr, out)
        }
    }

    fn rd32(&self, addr: u64) -> Option<u32> {
        if REPLAY {
            let mut bytes = [0; 4];
            self.read(addr, &mut bytes)?;
            Some(u32::from_le_bytes(bytes))
        } else {
            self.listed.rd32(addr)
        }
    }

    fn rd64(&self, addr: u64) -> Option<u64> {
        if REPLAY {
            let mut bytes = [0; 8];
            self.read(addr, &mut bytes)?;
            Some(u64::from_le_bytes(bytes))
        } else {
            self.listed.rd64(addr)
        }
    }

    fn rd8(&self, addr: u64) -> Option<u8> {
        if REPLAY {
            let mut byte = [0];
            self.read(addr, &mut byte)?;
            Some(byte[0])
        } else {
            self.listed.rd8(addr)
        }
    }
}

impl<const REPLAY: bool> HeaderBytes for HeaderView<'_, '_, REPLAY> {
    fn read(&self, addr: u64, out: &mut [u8]) -> Option<()> { HeaderView::read(self, addr, out) }
    fn rd32(&self, addr: u64) -> Option<u32> { HeaderView::rd32(self, addr) }
    fn rd64(&self, addr: u64) -> Option<u64> { HeaderView::rd64(self, addr) }
    fn rd8(&self, addr: u64) -> Option<u8> { HeaderView::rd8(self, addr) }
}

impl SavedRegistry {
    pub fn new(host: Arc<FileHost>, table: Arc<LiveTable>) -> SavedRegistry {
        SavedRegistry { host, table: RwLock::new(table), cache: Mutex::new(HashMap::new()), stages: Mutex::new(HashMap::new()), next: AtomicU64::new(1), headerless: Default::default(), found: Mutex::new(BTreeSet::new()), forms: None, executable: None, placed: None, proven: AtomicU64::new(0), unproven: AtomicU64::new(0) }
    }

    /// A registry that is not on a frame yet (`begin_frame` puts it on one), with the store's headerless compute programs.
    pub fn unframed(host: Arc<FileHost>, headerless: Vec<ReplayKey>) -> SavedRegistry {
        SavedRegistry::new(host, Arc::new(LiveTable::default())).with_headerless(headerless)
    }

    pub fn with_headerless(mut self, keys: Vec<ReplayKey>) -> SavedRegistry {
        self.headerless = keys.into_iter().collect();
        self
    }

    /// The store's installed compute forms (`ShaderStore::headerless_forms`): a headerless program they hold by content hash is registered
    /// (`find_headerless`). Replay only; a registry without them answers as it always did.
    pub(crate) fn with_forms(mut self, forms: ReplayForms) -> SavedRegistry {
        self.forms = Some(forms);
        self
    }

    /// The game's executable (`hdrless::executable_in`): a headerless program whose words it holds at that address is counted proven.
    pub(crate) fn with_executable(mut self, executable: Option<Arc<ReplayExecutable>>) -> SavedRegistry {
        self.executable = executable;
        self
    }

    /// The executable's placed graphics objects, for the replay's stage decode (`placed_objects`).
    pub(crate) fn with_placed_objects(mut self, placed: Arc<PlacedObjects>) -> SavedRegistry {
        self.placed = Some(placed);
        self
    }

    /// The placed objects this registry carries (None: none were given).
    pub(crate) fn placed_objects(&self) -> Option<Arc<PlacedObjects>> {
        self.placed.clone()
    }

    /// (proven, unproven): the headerless programs registered by the store's forms alone, by whether the game's executable proves their
    /// words (`find_headerless`). Counted once per distinct address and frame.
    pub fn headerless_counts(&self) -> (u64, u64) {
        (self.proven.load(Ordering::Relaxed), self.unproven.load(Ordering::Relaxed))
    }

    /// A frame starts: `table` is its listed blocks. What was found in the last frame's memory is forgotten.
    pub fn begin_frame(&self, table: Arc<LiveTable>) {
        *self.table.write() = table;
        self.cache.lock().clear();
        self.stages.lock().clear();
        self.found.lock().clear();
    }

    /// The (header address, code address) of every program this frame's lookups identified through a header, in address order
    /// without repeats: what the live replay registers again with the game's own registration call (`agc::register_saved_shader`).
    /// A program with no header (the eboot's own, accepted by `find_headerless`) is never listed. Cost: one set insert per code
    /// address and frame (a lookup's cache miss); nothing when the lookup was cached.
    pub fn found(&self) -> Vec<(u64, u64)> {
        self.found.lock().iter().copied().collect()
    }

    fn note_found(&self, header: u64, code: u64) {
        self.found.lock().insert((header, code));
    }

    fn with_view<R>(&self, f: impl FnOnce(&View<'_>) -> R) -> R {
        let table = self.table.read().clone();
        f(&View { host: &self.host, table: &table })
    }

    /// Both saved hosts use the same checked reader and store criteria.
    fn find_headerless(&self, code: u64) -> Lookup {
        let table = self.table.read().clone();
        let Some(p) = super::super::lr::hdrless::read_program(&self.host, &table, code) else { return Lookup::Absent };
        if p.held_by(&self.headerless) {
            return Lookup::Registered { number: self.next.fetch_add(1, Ordering::Relaxed), size: p.bytes };
        }
        // No module or register evidence: the program is the game's own built-in one (its object sits in the executable's data, so no header
        // follows the code). Its identity is the content hash of the words in memory, which is the store's own key. A hash the store holds is
        // registered and runs with the words as they are in the game's memory at that point (owner G487); the executable's match, where
        // there is an executable, only makes the count "proven". A hash the store does not hold stays Absent ("no shader").
        if !self.forms.as_ref().is_some_and(|forms| forms.installed(p.hash)) {
            return Lookup::Absent;
        }
        let counter = if self.executable_holds(code, p.bytes) { &self.proven } else { &self.unproven };
        counter.fetch_add(1, Ordering::Relaxed);
        Lookup::Registered { number: self.next.fetch_add(1, Ordering::Relaxed), size: p.bytes }
    }

    /// Whether the game's executable holds exactly the `bytes` of code now read at `code` (the saved words, read once more here: the
    /// registry's reader keeps no words). No executable, or a read that does not give all the bytes: not proven. One read of at most a
    /// program's bytes per distinct address and frame.
    fn executable_holds(&self, code: u64, bytes: usize) -> bool {
        let Some(executable) = &self.executable else { return false };
        let mut raw = vec![0u8; bytes];
        if self.host.read_saved_exact(code, &mut raw).is_err() {
            return false;
        }
        let words: Vec<u32> = raw.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        executable.matches(code, &words)
    }

    /// The header laid out after the code at `code` (256-byte aligned, magic and version, a size that ends at it). The search covers
    /// every program size the game's registry holds: a header ends the code it follows (`code + (size rounded up to 256)`), and the
    /// registry keeps a size of 1 byte to 1 MiB less one (`agc::shader_code_size`: `n > 0 && n < 1 << 20`), plus the 1 MiB itself,
    /// which is found so that it is refused by its name (`registered_size`) and not read as no header. A program the registry
    /// would not hold (a header more than 1 MiB on) is no registration in the game either (`shader_code_size` answers None).
    /// Cost: up to `HEADER_SEARCH_STEPS` dword reads per code address and frame, the caller's per-frame cache holding the answer.
    fn header_after<const REPLAY: bool>(v: &HeaderView<'_, '_, REPLAY>, code: u64) -> Result<Option<Header>, &'static str> {
        use crate::hle::libs::agc::shader::*;
        let mut incomplete = false;
        for k in 1..=HEADER_SEARCH_STEPS {
            let h = code + 256 * k;
            if v.rd32(h) != Some(HEADER_MAGIC) {
                continue;
            }
            let version = v.rd32(h + 4);
            if version != Some(HEADER_VERSION) {
                incomplete |= REPLAY && version.is_none();
                continue;
            }
            let Some(size) = v.rd32(h + SHADER_SIZE) else {
                incomplete |= REPLAY;
                continue;
            };
            if code + ((size as u64 + 255) & !255) != h {
                continue;
            }
            return Ok(Some(Header { at: h, kind: v.rd8(h + TYPE), size }));
        }
        if incomplete { Err(refusal::SHADER_HEADER_UNREAD) } else { Ok(None) }
    }

    /// A candidate in the replay's held bytes. `sceAgcCreateShader` records CODE
    /// before rebasing the stage's adjacent PGM_LO/PGM_HI pair. The program can
    /// start after CODE, so use CODE for placement and the pair for identity.
    fn held_header_at(v: &impl HeaderBytes, addr: u64, h: u64) -> Result<Option<StageObject>, &'static str> {
        use crate::hle::libs::agc::shader::*;
        if v.rd32(h) != Some(HEADER_MAGIC) || v.rd32(h + 4) != Some(HEADER_VERSION) {
            return Ok(None);
        }
        let unread = refusal::SHADER_HEADER_UNREAD;
        let code = v.rd64(h + CODE).ok_or(unread)?;
        let size = u64::from(v.rd32(h + SHADER_SIZE).ok_or(unread)?);
        if code == 0 || code & 255 != 0 || code > addr || code.checked_add((size + 255) & !255) != Some(h) {
            return Ok(None);
        }
        let kind = v.rd8(h + TYPE).ok_or(unread)?;
        let Some(lo_reg) = program_register(kind) else { return Ok(None) };
        let regs = v.rd64(h + SH_REGS).ok_or(unread)?;
        let n = u64::from(v.rd8(h + NUM_SH).ok_or(unread)?);
        if regs.checked_add(8 * n).is_none() {
            return Ok(None);
        }
        for i in 0..n.saturating_sub(1) {
            let e = regs + 8 * i;
            if v.rd32(e).ok_or(unread)? != lo_reg || v.rd32(e + 8).ok_or(unread)? != lo_reg + 1 {
                continue;
            }
            let lo = v.rd32(e + 4).ok_or(unread)?;
            let hi = v.rd32(e + 12).ok_or(unread)?;
            let program = (u64::from(lo) << 8) | (u64::from(hi & 0xff) << 40);
            if program != addr {
                return Ok(None);
            }
            // AGC registers the bytes from the programmed entry to CODE + SHADER_SIZE.
            if let Err(name) = registered_size((code + size).saturating_sub(program)) {
                return Ok(Some(StageObject::Hole(name)));
            }
            return Ok(Some(StageObject::Found {
                header: h,
                kind,
                instance: instance_of_header(h, kind, &|a| v.rd32(a)),
                slot_check: instance_slot_with(h, |a, out| v.read(a, out)),
            }));
        }
        Ok(None)
    }

    /// The compute stage's registration of a header (a dispatch's program), as `register_saved_shader` makes it. That function reads the
    /// header's words from mapped memory; here a word the saved blocks do not hold is a named refusal (`SHADER_HEADER_UNREAD`), never
    /// an absent: the type byte, the SH register array, its count and every register pair up to the program register's.
    fn find(&self, code: u64) -> Lookup {
        use crate::hle::libs::agc::shader::*;
        self.with_view(|v| {
            let view = HeaderView::<false> { listed: v, extra: None };
            let Ok(Some(hd)) = Self::header_after(&view, code) else { return Lookup::Absent };
            let h = hd.at;
            self.note_found(h, code);
            let unread = Lookup::Refused(refusal::SHADER_HEADER_UNREAD);
            let Some(kind) = hd.kind else { return unread };
            // A stage of a kind the game registers no program for (`program_register`): named, never a silent absent.
            let Some(lo_reg) = program_register(kind) else { return Lookup::Refused(refusal::SHADER_STAGE_WITHOUT_PROGRAM_REGISTER) };
            // The game's registry holds the program of a graphics stage under its address as well, but a dispatch runs a compute
            // program (the stage kind 0, `COMPUTE_PGM_LO`): a dispatch on the program of another kind is not the game's to size.
            if kind != 0 {
                return Lookup::Refused(refusal::SHADER_STAGE_NOT_COMPUTE);
            }
            let (Some(regs), Some(n)) = (v.rd64(h + SH_REGS), v.rd8(h + NUM_SH).map(u64::from)) else { return unread };
            for i in 0..n.saturating_sub(1) {
                let e = regs + 8 * i;
                let Some(reg) = v.rd32(e) else { return unread };
                if reg == lo_reg {
                    let (Some(lo), Some(hi)) = (v.rd32(e + 4), v.rd32(e + 12)) else { return unread };
                    let program = ((lo as u64) << 8) | (((hi & 0xFF) as u64) << 40);
                    if program != code {
                        return Lookup::Absent;
                    }
                    let bytes = match registered_size(code + hd.size as u64 - program) {
                        Ok(b) => b,
                        Err(name) => return Lookup::Refused(name),
                    };
                    let number = self.next.fetch_add(1, Ordering::Relaxed);
                    return Lookup::Registered { number, size: bytes };
                }
            }
            Lookup::Absent
        })
    }

    /// The shader object beside the code of a graphics stage at `code` and the program registration it makes (what the game's
    /// own `sceAgcCreateShader` gave: the program's size), for a stage of any kind with a program register
    /// (`agc::shader::program_register`). A header that is there but whose registers or specials the saved blocks do not hold
    /// is a named hole (`SHADER_HEADER_UNREAD`), one that names another program than the code it follows too
    /// (`SHADER_HEADER_PROGRAM_DIFFERS`); a stage with no header after its code stays unregistered.
    fn find_stage<const OBSERVE: bool>(&self, code: u64) -> Staged {
        self.with_view(|v| {
            let v = HeaderView::<false> { listed: v, extra: None };
            let absent = Staged { object: StageObject::Absent, lookup: Lookup::Absent };
            // A hole in registration refuses both the draw object and the program lookup.
            let refused = |name| Staged { object: StageObject::Hole(name), lookup: Lookup::Refused(name) };
            let hd = match Self::header_after(&v, code) {
                Ok(Some(header)) => header,
                Ok(None) => return absent,
                Err(name) => return refused(name),
            };
            if !OBSERVE {
                self.note_found(hd.at, code);
            }
            Self::decode_stage(&v, code, hd)
        })
    }

    fn decode_stage(v: &impl HeaderBytes, code: u64, hd: Header) -> Staged {
        use crate::hle::libs::agc::shader::*;
        let h = hd.at;
        let hole = |name| Staged { object: StageObject::Hole(name), lookup: Lookup::Absent };
        // A hole in the registration itself: the draw is refused by the name and so is the program's lookup.
        let refused = |name| Staged { object: StageObject::Hole(name), lookup: Lookup::Refused(name) };
        let Some(kind) = hd.kind else { return refused(refusal::SHADER_HEADER_UNREAD) };
        let instance = instance_of_header(h, kind, &|a| v.rd32(a));
        let slot_check = instance_slot_with(h, |a, out| v.read(a, out));
        // The registration the header makes: the size from the program address its program register pair names.
        let Some(lo_reg) = program_register(kind) else { return refused(refusal::SHADER_STAGE_WITHOUT_PROGRAM_REGISTER) };
        let (Some(regs), Some(n)) = (v.rd64(h + SH_REGS), v.rd8(h + NUM_SH).map(u64::from)) else { return refused(refusal::SHADER_HEADER_UNREAD) };
        let mut lookup = Lookup::Absent;
        for i in 0..n.saturating_sub(1) {
            let e = regs + 8 * i;
            let Some(reg) = v.rd32(e) else { return refused(refusal::SHADER_HEADER_UNREAD) };
            if reg != lo_reg {
                continue;
            }
            let (Some(lo), Some(hi)) = (v.rd32(e + 4), v.rd32(e + 12)) else { return refused(refusal::SHADER_HEADER_UNREAD) };
            let program = ((lo as u64) << 8) | (((hi & 0xFF) as u64) << 40);
            if program != code {
                return hole(refusal::SHADER_HEADER_PROGRAM_DIFFERS);
            }
            let bytes = match registered_size(code + hd.size as u64 - program) {
                Ok(b) => b,
                Err(name) => return refused(name),
            };
            // The registration number is the header's address: stable from frame to frame.
            lookup = Lookup::Registered { number: h, size: bytes };
            break;
        }
        Staged { object: StageObject::Found { header: h, kind, instance, slot_check }, lookup }
    }

    fn staged(&self, code: u64) -> Staged {
        if let Some(s) = self.stages.lock().get(&code) {
            return *s;
        }
        let s = self.find_stage::<false>(code);
        self.stages.lock().insert(code, s);
        s
    }

    /// The program registration of the graphics stage at `addr` (`DrawPrograms`). A stage with no shader object is not
    /// registered: the stage decode reads it to its first s_endpgm itself.
    fn stage_lookup(&self, addr: u64) -> Lookup {
        self.staged(addr).lookup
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
            Lookup::Absent if !self.headerless.is_empty() || self.forms.is_some() => self.find_headerless(addr),
            l => l,
        };
        self.cache.lock().insert(addr, l);
        l
    }
}

impl StageObjects for SavedRegistry {
    fn object(&self, addr: u64) -> StageObject {
        self.staged(addr).object
    }

    fn inspect(&self, addr: u64) -> Option<(StageObject, Lookup)> {
        let known = self.stages.lock().get(&addr).copied();
        let stage = known.unwrap_or_else(|| self.find_stage::<true>(addr));
        Some((stage.object, stage.lookup))
    }

    fn inspect_held_header(&self, addr: u64, read: &dyn Fn(u64, &mut [u8]) -> Option<()>) -> Option<StageObject> {
        // CODE and the programmed entry are both 256-byte aligned. The header's
        // distance from the entry is the padded remaining size, even when the
        // whole code allocation is larger. Probe all sizes the registry holds,
        // including the 1 MiB boundary that registered_size refuses by name.
        if addr & 255 != 0 || addr >> 48 != 0 {
            return Some(StageObject::Absent);
        }
        let mut unread = None;
        for k in 1..=HEADER_SEARCH_STEPS {
            let h = addr + 256 * k;
            match Self::held_header_at(&read, addr, h) {
                Ok(Some(object)) => return Some(object),
                Ok(None) => {}
                Err(_) => { unread.get_or_insert(h); }
            }
        }
        // Later probes can miss unrelated memory. Recheck the incomplete
        // candidate so the observer receives its missing byte range.
        unread.map_or(Some(StageObject::Absent), |h| match Self::held_header_at(&read, addr, h) {
            Ok(object) => Some(object.unwrap_or(StageObject::Absent)),
            Err(name) => Some(StageObject::Hole(name)),
        })
    }

    fn record(&self, header: u64, program_lo: u32) -> Result<Vec<u8>, &'static str> {
        let table = self.table.read().clone();
        let mut reads = Tracked { view: View { host: &self.host, table: &table }, missed: false };
        crate::gpu::native_pass::direct::capture::saved_header_with(header, program_lo, &mut reads).ok_or(if reads.missed { refusal::SHADER_HEADER_UNREAD } else { "store_miss" })
    }
}

#[cfg(test)]
pub(crate) use tests::replay_shader_header_fixtures;

/// The graphics stages' program sizes (`ProgramRegistry`) from the replay's registry: the draw's stage decode asks it where a
/// program ends, as the game's registration said.
pub struct DrawPrograms(pub Arc<SavedRegistry>);

impl ProgramRegistry for DrawPrograms {
    fn epoch(&self) -> u64 {
        1
    }

    fn lookup(&self, addr: u64) -> Lookup {
        self.0.stage_lookup(addr)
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

fn queue_thread<D: ReplayDiagnostics, P: PicturePolicy>(sh: &Arc<Shared<D, P>>, qi: usize, work: &QueueWork, seed: Option<&RegSeed>) -> QueueEnd {
    sh.baton.start(qi);
    let name = queue_name(work.queue);
    let host = Arc::new(QueueHost { sh: sh.clone(), q: qi, packet: Default::default(), last_read: AtomicU64::new(0), clear_regs: Mutex::new(None) });
    let mut rd = Reader::<D>::with_diagnostics(&name, work.queue, work.queue != crate::gpu::GFX, host.clone(), sh.book.clone());
    if let Some(s) = seed {
        rd.seed(s);
    }
    rd.cpu_pages = sh.cpu_pages.clone();
    let registry: Arc<dyn ProgramRegistry> = sh.registry.clone();
    rd.hook = Some(if <D::WhatIf as WhatIfPolicy>::ENABLED {
        let reader_seal = {
            let mut world = sh.world();
            let scope = D::what_if(&mut world.allwhy);
            scope.shader_checks.seal_run().map(|run| ReaderSeal { run, batch: Default::default() })
        };
        Box::new(Hook { sh: sh.clone(), reader_seal })
    } else {
        Box::new(Hook { sh: sh.clone(), reader_seal: () })
    });
    rd.enable_compute(registry);
    if let Some(cs) = rd.cs.as_mut() {
        cs.sink = Some(Box::new(DispatchAdapter::<D, P> { sh: sh.clone() }));
    }
    for item in &work.items {
        if sh.baton.is_dead(qi) {
            break;
        }
        match *item {
            Item::Start => {
                if <D::WhatIf as WhatIfPolicy>::ENABLED && let Some(hook) = &mut rd.hook {
                    hook.flush_what_if_reader_seal();
                }
                rd.counts.submits += 1;
            }
            Item::Run(a, n) => rd.run(a, n),
        }
    }
    if <D::WhatIf as WhatIfPolicy>::ENABLED && let Some(hook) = &mut rd.hook {
        hook.flush_what_if_reader_seal();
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
pub fn walk<D: ReplayDiagnostics, P: PicturePolicy>(sh: &Arc<Shared<D, P>>, plan: &[QueueWork], seeds: &[(u32, RegSeed)]) -> Vec<QueueEnd> {
    std::thread::scope(|scope| {
        let handles: Vec<_> = plan
            .iter()
            .enumerate()
            .map(|(qi, w)| {
                let seed = seeds.iter().find(|(q, _)| *q == w.queue).map(|(_, s)| s);
                let name = format!("issue-{}", queue_name(w.queue));
                std::thread::Builder::new().name(name.clone()).stack_size(16 << 20).spawn_scoped(scope, move || {
                    super::super::flipstats::register_other_thread(name);
                    queue_thread::<D, P>(sh, qi, w, seed)
                }).expect("spawn a queue thread")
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

    // ---- the saved frame's shader objects, through the host ----

    const OB: u64 = 0x4_0000_0000;

    /// Stage kinds `agc::shader::program_register` has no register for (it knows 0, 1, 2, 3, 6 and 7).
    const NO_PROGRAM_REGISTER: [u8; 4] = [4, 5, 8, 255];

    /// A shader object header of stage `kind` at `h` (code of `code_bytes` bytes before it, the program at `program`), its SH registers at
    /// `regs`, its specials at `specials` (0: none) with the draw modifier `modifier`.
    #[allow(clippy::too_many_arguments)]
    fn put_header(mem: &mut [u8], base: u64, h: u64, kind: u8, program: u64, code_bytes: u32, regs: u64, specials: u64, modifier: u64) {
        use crate::hle::libs::agc::shader::{CODE, MAGIC, VERSION};
        fn put(mem: &mut [u8], at: usize, bytes: &[u8]) {
            mem[at..at + bytes.len()].copy_from_slice(bytes);
        }
        let (lo_reg, hi_reg) = match kind { 0 => (0x20Cu32, 0x20Du32), 1 => (0x8, 0x9), 3 => (0x148, 0x149), 6 => (0x88, 0x89), 7 => (0x108, 0x109), _ => (0xC8, 0xC9) };
        let at = |a: u64| (a - base) as usize;
        put(mem, at(h), &MAGIC.to_le_bytes());
        put(mem, at(h + 4), &VERSION.to_le_bytes());
        let code = h - ((u64::from(code_bytes) + 255) & !255);
        put(mem, at(h + CODE), &code.to_le_bytes());
        put(mem, at(h + 0x44), &code_bytes.to_le_bytes());
        put(mem, at(h + 0x40), &0x200u32.to_le_bytes());
        put(mem, at(h + 0x58), &0x30u32.to_le_bytes());
        put(mem, at(h + 0x20), &regs.to_le_bytes());
        put(mem, at(h + 0x28), &specials.to_le_bytes());
        mem[at(h + 0x5A)] = kind;
        mem[at(h + 0x5B)] = 0;
        mem[at(h + 0x5C)] = 2;
        // The two SH register pairs (program low, program high) the header's registration is made of.
        let pairs = [(lo_reg, (program >> 8) as u32), (hi_reg, (program >> 40) as u32 & 0xFF)];
        for (i, (reg, val)) in pairs.into_iter().enumerate() {
            if regs >= base && regs < base + mem.len() as u64 {
                put(mem, at(regs) + 8 * i, &reg.to_le_bytes());
                put(mem, at(regs) + 8 * i + 4, &val.to_le_bytes());
            }
        }
        if specials != 0 {
            put(mem, at(specials) + 8, &0x2d5u32.to_le_bytes());
            put(mem, at(specials) + 0x18, &modifier.to_le_bytes());
        }
    }

    /// A saved frame of one 64 KiB block with a vertex stage (code at +0, header at +0x100: start instance in slot 3), a pixel stage
    /// (code at +0x400, header at +0x500), a vertex stage at +0x800 whose SH registers lie in a block the frame does not list and one at
    /// +0xC00 whose header names another program; and the registry over it.
    fn object_rig(tag: &str) -> (Arc<FileHost>, Arc<SavedRegistry>, Vec<u8>) {
        use crate::gpu::native_frame::file_host::testsave::{Deflate, TestFrame, display, temp_dir, write};
        let mut mem = vec![0u8; 0x1_0000];
        put_header(&mut mem, OB, OB + 0x100, 2, OB, 0x100, OB + 0x160, OB + 0x180, 4 | 3 << 19);
        put_header(&mut mem, OB, OB + 0x500, 1, OB + 0x400, 0x100, OB + 0x560, 0, 0);
        // The third object names registers outside the frame's blocks (the header itself is inside).
        put_header(&mut mem, OB, OB + 0x900, 2, OB + 0x800, 0x100, OB + 0x2_0000, OB + 0x980, 0);
        // The fourth names another program than the code it follows.
        put_header(&mut mem, OB, OB + 0xD00, 2, OB + 0xE00, 0x100, OB + 0xD60, 0, 0);
        // Stages of kinds the game registers no program for (code at +0x1000, +0x1400, ..; header 0x100 after each).
        for (i, kind) in NO_PROGRAM_REGISTER.into_iter().enumerate() {
            let code = OB + 0x1000 + 0x400 * i as u64;
            put_header(&mut mem, OB, code + 0x100, kind, code, 0x100, code + 0x160, 0, 0);
        }
        let dir = temp_dir(tag);
        write(&dir, "objects", &[TestFrame { flip: 1, display: display(), trace: Vec::new(), blocks: vec![(OB, mem.clone())] }], Deflate::Zlib);
        let save = Arc::new(crate::gpu::native_frame::file_host::Save::open(&dir).unwrap());
        let host = Arc::new(FileHost::new(save, 0).unwrap());
        let table = Arc::new(LiveTable::new(Arc::new(super::super::arena::RunTable::new(vec![(OB, 0x1_0000)])), {
            let mut live = super::super::arena::RangeSet::default();
            live.add(OB, OB + 0x1_0000);
            live
        }));
        let registry = Arc::new(SavedRegistry::new(host.clone(), table));
        (host, registry, mem)
    }

    /// The bytes of a slice at `base`, read as the header record asks.
    struct SliceMem<'a>(u64, &'a [u8]);

    impl crate::gpu::native_pass::direct::capture::MemRead for SliceMem<'_> {
        fn read(&mut self, addr: u64, out: &mut [u8]) -> Option<()> {
            let at = addr.checked_sub(self.0)? as usize;
            out.copy_from_slice(self.1.get(at..at.checked_add(out.len())?)?);
            Some(())
        }
    }

    #[test]
    fn a_stages_object_is_found_through_the_host_for_every_stage_kind() {
        let (host, reg, mem) = object_rig("regobj");
        // The vertex stage: kind 2, the header after its code, the program the header registers (size from its declared code bytes),
        // the slot its specials name, and the second decode agreeing with the first.
        let StageObject::Found { header, kind, instance, slot_check } = reg.object(OB) else { panic!("the vertex object") };
        assert_eq!((header, kind, instance, slot_check), (OB + 0x100, 2, crate::gpu::native_frame::draw::Instance::Slot(3), Ok(Some(3))));
        assert_eq!(DrawPrograms(reg.clone()).lookup(OB), Lookup::Registered { number: OB + 0x100, size: 0x100 });
        // The pixel stage: kind 1, no start instance, no specials for the second decode.
        let StageObject::Found { header, kind, instance, slot_check } = reg.object(OB + 0x400) else { panic!("the pixel object") };
        assert_eq!((header, kind, instance, slot_check), (OB + 0x500, 1, crate::gpu::native_frame::draw::Instance::Unread, Err("header_specials_absent")));
        assert_eq!(DrawPrograms(reg.clone()).lookup(OB + 0x400), Lookup::Registered { number: OB + 0x500, size: 0x100 });
        // The records are the bytes the same layout code makes over a plain slice of the same memory.
        for (h, lo) in [(OB + 0x100, 0xC8u32), (OB + 0x500, 0x8)] {
            let want = crate::gpu::native_pass::direct::capture::saved_header_with(h, lo, &mut SliceMem(OB, &mem)).expect("the slice holds the record");
            assert_eq!(reg.record(h, lo), Ok(want));
        }
        // The dispatch lookup is compute-only: a graphics header is not a dispatch's program (named, see
        // `a_dispatch_on_a_program_of_another_stage_kind_is_a_named_refusal`).
        assert_eq!(reg.lookup(OB), Lookup::Refused(refusal::SHADER_STAGE_NOT_COMPUTE));
        assert!(host.holes().is_empty());
    }

    #[test]
    fn a_header_whose_words_are_not_in_the_saved_blocks_is_a_named_hole_and_a_search_makes_none() {
        let (host, reg, _) = object_rig("reghole");
        assert_eq!(reg.object(OB + 0x800), StageObject::Hole(refusal::SHADER_HEADER_UNREAD));
        assert_eq!(DrawPrograms(reg.clone()).lookup(OB + 0x800), Lookup::Refused(refusal::SHADER_HEADER_UNREAD));
        // A record whose registers lie outside the blocks is unreadable, not zeros.
        assert_eq!(reg.record(OB + 0x900, 0xC8), Err(refusal::SHADER_HEADER_UNREAD));
        // Words that are all there but do not lay out as the stage's record (a pixel header asked for as the vertex stage) are no record
        // either, and not an unread header.
        assert_eq!(reg.record(OB + 0x500, 0xC8), Err("store_miss"));
        // An address in no listed block, and a code address with no header after it: nothing found, and the host holds no hole.
        assert_eq!(reg.object(OB + 0x4_0000), StageObject::Absent);
        assert_eq!(reg.object(OB + 0xB00), StageObject::Absent);
        assert!(host.holes().is_empty(), "a search of unlisted memory makes no hole: {:?}", host.holes());
    }

    #[test]
    fn a_header_that_names_another_program_is_a_named_hole() {
        let (host, reg, _) = object_rig("regdiff");
        assert_eq!(reg.object(OB + 0xC00), StageObject::Hole(refusal::SHADER_HEADER_PROGRAM_DIFFERS));
        assert_eq!(DrawPrograms(reg.clone()).lookup(OB + 0xC00), Lookup::Absent);
        assert!(host.holes().is_empty());
    }

    #[test]
    fn a_stage_kind_with_no_program_register_is_a_named_hole_for_draws_and_dispatches_alike() {
        let (host, reg, _) = object_rig("regnoreg");
        for kind in NO_PROGRAM_REGISTER {
            assert_eq!(crate::hle::libs::agc::shader::program_register(kind), None, "{kind}");
        }
        for kind in [0u8, 1, 2, 3, 6, 7] {
            assert!(crate::hle::libs::agc::shader::program_register(kind).is_some(), "{kind}");
        }
        let want = refusal::SHADER_STAGE_WITHOUT_PROGRAM_REGISTER;
        assert_eq!(want, "shader_stage_without_program_register");
        for i in 0..NO_PROGRAM_REGISTER.len() as u64 {
            let code = OB + 0x1000 + 0x400 * i;
            assert_eq!(reg.object(code), StageObject::Hole(want), "draw, kind {}", NO_PROGRAM_REGISTER[i as usize]);
            assert_eq!(DrawPrograms(reg.clone()).lookup(code), Lookup::Refused(want));
            assert_eq!(reg.lookup(code), Lookup::Refused(want), "dispatch");
        }
        assert!(host.holes().is_empty());
    }

    #[test]
    fn a_program_size_the_games_registry_does_not_hold_is_a_named_refusal() {
        let name = refusal::SHADER_PROGRAM_SIZE_OUT_OF_RANGE;
        assert_eq!(name, "shader_program_size_out_of_range");
        for bytes in [0u64, 1 << 20, (1 << 20) + 256, u32::MAX as u64] {
            assert_eq!(registered_size(bytes), Err(name), "{bytes}");
        }
        for bytes in [1u64, 256, (1 << 20) - 1] {
            assert_eq!(registered_size(bytes), Ok(bytes as usize));
        }
    }

    /// A registry over `mem` (at `OB`) whose listed blocks are `runs` only (the save holds all of `mem`), and the host.
    fn cut_rig(tag: &str, mem: &[u8], runs: Vec<(u64, u64)>) -> (Arc<FileHost>, Arc<SavedRegistry>) {
        use crate::gpu::native_frame::file_host::testsave::{Deflate, TestFrame, display, temp_dir, write};
        let blocks = mem.chunks(0x1_0000).enumerate().map(|(i, c)| (OB + 0x1_0000 * i as u64, c.to_vec())).collect();
        let dir = temp_dir(tag);
        write(&dir, "objects", &[TestFrame { flip: 1, display: display(), trace: Vec::new(), blocks }], Deflate::Zlib);
        let save = Arc::new(crate::gpu::native_frame::file_host::Save::open(&dir).unwrap());
        let host = Arc::new(FileHost::new(save, 0).unwrap());
        let mut live = super::super::arena::RangeSet::default();
        for &(b, l) in &runs {
            live.add(b, b + l);
        }
        let table = Arc::new(LiveTable::new(Arc::new(super::super::arena::RunTable::new(runs)), live));
        (host.clone(), Arc::new(SavedRegistry::new(host, table)))
    }

    #[test]
    fn a_header_word_the_saved_blocks_do_not_hold_is_a_named_refusal_for_draws_and_dispatches_alike() {
        // Code at OB, its header (kind `kind`, program register pair at +0x160) at OB + 0x100. Each case lists the blocks only up to
        // the word the registration reads last: the type byte, the register count, the pair's high word. The game's registration
        // reads these from mapped memory (`register_saved_shader`); here an unread word is never an absent.
        let want = refusal::SHADER_HEADER_UNREAD;
        assert_eq!(want, "shader_header_unread");
        let h = OB + 0x100;
        let cuts = [("type byte", h + 0x5A), ("register count", h + 0x5C), ("pair high word", OB + 0x160 + 12), ("pair register word", OB + 0x160)];
        for (what, end) in cuts {
            for kind in [0u8, 2] {
                let mut mem = vec![0u8; 0x1_0000];
                put_header(&mut mem, OB, h, kind, OB, 0x100, OB + 0x160, 0, 0);
                let (host, reg) = cut_rig("regunread", &mem, vec![(OB, end - OB)]);
                if kind == 0 {
                    assert_eq!(reg.lookup(OB), Lookup::Refused(want), "dispatch, {what}");
                } else {
                    assert_eq!(DrawPrograms(reg.clone()).lookup(OB), Lookup::Refused(want), "draw, {what}");
                    assert_eq!(reg.object(OB), StageObject::Hole(want), "draw, {what}");
                }
                assert!(host.holes().is_empty(), "a search makes no hole");
            }
        }
    }

    #[test]
    fn replay_header_scans_held_blocks_for_out_of_line_compute_registration() {
        use crate::hle::libs::agc::shader::CODE;
        let entry = OB + 0x100;
        let header = OB + 0x1_0000 + 0x140;
        let mut mem = vec![0u8; 0x2_0000];
        put_header(&mut mem, OB, header, 0, entry, 0x161, header + 0x60, 0, 0);
        let code_field = (header + CODE - OB) as usize;
        mem[code_field..code_field + 8].copy_from_slice(&OB.to_le_bytes());
        let (host, registry) = cut_rig("held-compute-index", &mem, vec![(OB, 0x200)]);
        let original = registry.lookup(entry);
        assert_eq!(original, Lookup::Absent);
        let index = held_compute::HeldComputeHeaders::scan(&host).unwrap();
        let resolved = index.resolve(entry, |addr, out| host.what_if_metadata(addr, out)).unwrap();
        assert_eq!((resolved.header, resolved.base, resolved.size), (header, OB, 0x61));
        assert_eq!(registry.lookup(entry), original);
        assert!(host.holes().is_empty());
    }

    pub(crate) fn replay_shader_header_fixtures() -> [StageObject; 2] {
        use crate::hle::libs::agc::shader::{NUM_SH, SHADER_SIZE, TYPE};

        let header = OB + 0x100;
        let sh = OB + 0x180;
        let mut mem = vec![0; 0x190];
        put_header(&mut mem, OB, header, 1, OB, 0x100, sh, 0, 0);
        let (_, full) = cut_rig("replay-header-full", &mem, vec![(OB, mem.len() as u64)]);
        let (registered, lookup) = full.inspect(OB).unwrap();
        assert!(matches!(registered, StageObject::Found { header: h, kind: 1, .. } if h == header));
        assert_eq!(lookup, Lookup::Registered { number: header, size: 0x100 });
        assert_eq!(registered, full.object(OB));
        assert_eq!(lookup, full.stage_lookup(OB));

        // The backing save retains the entire header and program pair, but
        // replay registration uses exactly the native placement table.
        let unread = StageObject::Hole(refusal::SHADER_HEADER_UNREAD);
        for cut in [header + 4, header + SHADER_SIZE, header + TYPE, header + NUM_SH, sh, sh + 12] {
            let (host, reg) = cut_rig("replay-header-cut", &mem, vec![(OB, cut - OB)]);
            let (object, lookup) = reg.inspect(OB).unwrap();
            assert_eq!((object, lookup), (reg.object(OB), reg.stage_lookup(OB)));
            assert!(!matches!(object, StageObject::Found { .. }));
            if cut == sh + 12 {
                assert_eq!((object, lookup), (unread, Lookup::Refused(refusal::SHADER_HEADER_UNREAD)));
                let mut retained = [0xff; 4];
                host.read_for_what_if(sh + 12, &mut retained).unwrap();
                assert_eq!(retained, [0; 4]);
                assert_eq!(reg.inspect(OB), Some((object, lookup)));
            }
            assert!(host.holes().is_empty());
        }
        [registered, unread]
    }

    #[test]
    fn replay_registration_refuses_the_retained_program_word_native_cannot_read() {
        use crate::gpu::native_frame::{
            draw::{StageMem, Stages},
            issue::{allwhy::what_if::On, seam::fakes::{NoImages, OneRun}},
            stagedecode::{DeviceFacts, NativeStages, descriptor_witness_regs},
        };
        use crate::hle::libs::agc::shader::NUM_SH;

        replay_shader_header_fixtures();
        let header = OB + 0x100;
        let pair = OB + 0x180;
        let mut bytes = vec![0; 0x190];
        put_header(&mut bytes, OB, header, 1, OB, 0x100, pair, 0, 0);
        assert_eq!(bytes[(header + NUM_SH - OB) as usize], 2);
        let (_, registry) = cut_rig("replay-registration-parity", &bytes, vec![(OB, pair + 12 - OB)]);
        let programs = Arc::new(DrawPrograms(registry.clone()));
        let mut stages = NativeStages::<NoDiag>::with_objects(false, DeviceFacts::default(), programs, registry);
        let regs = descriptor_witness_regs(OB, &[]).proven_for_test();
        let held = OneRun { base: pair + 12, bytes: vec![0; 4], save_holes: Vec::new() };
        let mem = StageMem { arena: &held, images: &NoImages, sub: Some(7), shaders: None };
        let at = At { queue: 0, submit: 7, seq: 0, packet: 0 };
        let mut scope = Scope::default();
        scope.shader_checks.start_sealed_replay();

        stages.what_if_stages(at, &regs, &mem, false, None, &mut scope);
        assert_eq!(stages.prepare_stages(&regs, &mem).err(), Some(refusal::SHADER_HEADER_UNREAD));
        let batch = On::seal_batch(&mut scope);
        assert!(batch.events().any(|(event, _, input)| {
            input.row.check == "stage.program.registration" && event.branch() == "translation.stage.object.refused"
        }));
        assert!(!batch.events().any(|(event, _, _)| event.predicate() == "translation.stage.program"));
    }

    #[test]
    fn replay_header_searches_beyond_the_registry_and_rechecks_registration_bytes() {
        let h = OB + 0x200;
        let regs = h + 0x60;
        let mut mem = vec![0; 0x1_0000];
        put_header(&mut mem, OB, h, 2, OB, 0x101, regs, 0, 0);
        mem[0x100..0x104].copy_from_slice(&HEADER_MAGIC.to_le_bytes()); // an earlier magic hit with the wrong version
        let unread = StageObject::Hole(refusal::SHADER_HEADER_UNREAD);
        for (table_end, strict) in [(h, StageObject::Absent), (h + 0x5a, unread)] {
            let (host, reg) = cut_rig("reg-held-header", &mem, vec![(OB, table_end - OB)]);
            assert_eq!(reg.object(OB), strict);
            let recovered = reg.inspect_held_header(OB, &|addr, out| host.read_for_what_if(addr, out).ok());
            assert!(matches!(recovered, Some(StageObject::Found { header, kind: 2, .. }) if header == h));
            assert_eq!(reg.inspect_held_header(OB, &|addr, out| {
                (addr != regs + 12).then(|| host.read_for_what_if(addr, out).ok()).flatten()
            }), Some(unread));
            assert_eq!(reg.object(OB), strict);
            assert!(host.holes().is_empty());
        }
    }

    #[test]
    fn replay_header_finds_offset_entries_after_incomplete_and_mismatching_candidates() {
        use crate::hle::libs::agc::shader::{CODE, NUM_SH, SH_REGS};
        // Nonzero address bits in PGM_HI and unrelated bits above them.
        let code = OB | (0xabu64 << 40);
        let entry = code + 0x100;
        let h = code + 0x500;
        let (_, reg) = cut_rig("reg-held-offset", &vec![0; 0x1_0000], vec![(OB, 256)]);
        for kind in [0, 1, 2, 3, 6, 7] {
            let mut mem = [0; 0x600];
            let put = |mem: &mut [u8], at: u64, value: &[u8]| {
                let at = (at - code) as usize;
                mem[at..at + value.len()].copy_from_slice(value);
            };
            // An incomplete header, a pair naming another entry, and a pair
            // that names this entry but whose recorded base doesn't fit.
            put_header(&mut mem, code, code + 0x200, kind, entry, 0x200, code + 0x260, 0, 0);
            put_header(&mut mem, code, code + 0x300, kind, entry + 0x100, 0x300, code + 0x360, 0, 0);
            put_header(&mut mem, code, code + 0x400, kind, entry, 0x400, code + 0x460, 0, 0);
            put(&mut mem, code + 0x400 + CODE, &entry.to_le_bytes());
            let regs = h + 0x70;
            put_header(&mut mem, code, h, kind, entry, 0x401, regs, 0, 0);
            // An unrelated row can precede the adjacent register pair.
            put(&mut mem, h + SH_REGS, &(regs - 8).to_le_bytes());
            put(&mut mem, h + NUM_SH, &[3]);
            put(&mut mem, regs + 12, &0xface_00abu32.to_le_bytes());
            let read = |at: u64, out: &mut [u8]| {
                if at == code + 0x26c { return None; }
                let at = usize::try_from(at.checked_sub(code)?).ok()?;
                out.copy_from_slice(mem.get(at..at.checked_add(out.len())?)?);
                Some(())
            };
            // This is the predecessor's held lookup predicate and is still
            // the strict path's lookup predicate.
            assert!(reg.with_view(|listed| SavedRegistry::header_after(
                &HeaderView::<false> { listed, extra: None }, entry,
            )).unwrap().is_none());
            assert!(matches!(reg.inspect_held_header(entry, &read),
                Some(StageObject::Found { header, kind: found, .. }) if header == h && found == kind));
        }
    }

    #[test]
    fn replay_header_does_not_credit_wrong_entry_or_register_pair() {
        let h = OB + 0x300;
        let entry = OB + 0x100;
        let regs = h + 0x60;
        for (lo, hi_reg, hi) in [
            ((OB >> 8) as u32, 0xc9u32, 0u32), // wrong low address
            ((entry >> 8) as u32, 0xc9, 1), // wrong high address
            ((entry >> 8) as u32, 0xca, 0), // matching values without the high register
        ] {
            let mut mem = vec![0; 0x1_0000];
            put_header(&mut mem, OB, h, 2, entry, 0x201, regs, 0, 0);
            let values = [lo, hi_reg, hi];
            for (i, value) in values.into_iter().enumerate() {
                let at = (regs + 4 - OB) as usize + i * 4;
                mem[at..at + 4].copy_from_slice(&value.to_le_bytes());
            }
            let (host, reg) = cut_rig("reg-held-wrong-pair", &mem, vec![(OB, 0x1_0000)]);
            assert_eq!(reg.inspect_held_header(entry, &|at, out| host.read_for_what_if(at, out).ok()), Some(StageObject::Absent));
            assert_eq!(reg.object(entry), StageObject::Absent);
            assert!(host.holes().is_empty());
        }
    }

    #[test]
    fn replay_header_checks_every_candidate_up_to_the_registration_limit() {
        use crate::hle::libs::agc::shader::CODE;
        let mem = vec![0; 0x1_0000];
        let (_, reg) = cut_rig("reg-held-header-limit", &mem, vec![(OB, 256)]);
        for (prefix, remaining, want) in [
            (0, 0, Some(StageObject::Absent)),
            (0, 1 << 20, Some(StageObject::Hole(refusal::SHADER_PROGRAM_SIZE_OUT_OF_RANGE))),
            (0x200, (1 << 20) - 1, None),
        ] {
            let entry = OB + prefix;
            let limit = entry + 256 * HEADER_SEARCH_STEPS;
            let mut header = [0; 0x100];
            if remaining != 0 {
                put_header(&mut header, limit, limit, 2, entry, remaining + prefix as u32, limit + 0x60, 0, 0);
                assert_eq!(&header[CODE as usize..CODE as usize + 8], &OB.to_le_bytes());
            }
            let probes = std::cell::Cell::new(0);
            let result = reg.inspect_held_header(entry, &|addr, out| {
                if out.len() == 4 && addr & 255 == 0 {
                    probes.set(probes.get() + 1);
                }
                let at = usize::try_from(addr.checked_sub(limit)?).ok()?;
                out.copy_from_slice(header.get(at..at.checked_add(out.len())?)?);
                Some(())
            });
            assert_eq!(probes.get(), HEADER_SEARCH_STEPS);
            assert_eq!(result, want.or(Some(StageObject::Found {
                header: limit, kind: 2, instance: crate::gpu::native_frame::draw::Instance::Unread,
                slot_check: Err("header_specials_absent"),
            })));
            assert_eq!(reg.object(entry), StageObject::Absent);
        }
    }

    #[test]
    fn a_dispatch_on_a_program_of_another_stage_kind_is_a_named_refusal() {
        let want = refusal::SHADER_STAGE_NOT_COMPUTE;
        assert_eq!(want, "shader_stage_not_compute");
        let mut mem = vec![0u8; 0x1_0000];
        let kinds = [1u8, 2, 3, 6, 7];
        for (i, kind) in kinds.into_iter().enumerate() {
            let code = OB + 0x400 * i as u64;
            put_header(&mut mem, OB, code + 0x100, kind, code, 0x100, code + 0x160, 0, 0);
        }
        // The compute stage's own program register is the dispatch's: registered.
        let code = OB + 0x400 * kinds.len() as u64;
        put_header(&mut mem, OB, code + 0x100, 0, code, 0x100, code + 0x160, 0, 0);
        let (_, reg) = cut_rig("regnotcs", &mem, vec![(OB, 0x1_0000)]);
        for (i, kind) in kinds.into_iter().enumerate() {
            let code = OB + 0x400 * i as u64;
            assert_eq!(reg.lookup(code), Lookup::Refused(want), "dispatch, kind {kind}");
            // The draw path takes the same header as the graphics stage it is.
            assert_eq!(DrawPrograms(reg.clone()).lookup(code), Lookup::Registered { number: code + 0x100, size: 0x100 }, "draw, kind {kind}");
        }
        assert!(matches!(reg.lookup(code), Lookup::Registered { size: 0x100, .. }));
    }

    #[test]
    fn the_header_search_covers_every_program_size_the_registry_holds() {
        // Programs of 300 KiB (past the old 256 KiB search), 1 MiB less one (the largest the registry holds) and 1 MiB (the first it
        // does not): the first two are served, the last is the named size refusal, for draws (kind 2) and dispatches (kind 0).
        let want = refusal::SHADER_PROGRAM_SIZE_OUT_OF_RANGE;
        for kind in [0u8, 2] {
            let (c300, c1m, c1m_plus) = (OB + 0x40_0000, OB + 0x50_0000, OB + 0x70_0000);
            let mut mem = vec![0u8; 0x90_0000];
            for (code, size) in [(c300, 300u32 << 10), (c1m, (1 << 20) - 1), (c1m_plus, 1 << 20)] {
                let h = code + ((size as u64 + 255) & !255);
                put_header(&mut mem, OB, h, kind, code, size, h + 0x60, 0, 0);
            }
            let (host, reg) = cut_rig("regbig", &mem, vec![(OB, 0x90_0000)]);
            let lookup = |code: u64| if kind == 0 { reg.lookup(code) } else { DrawPrograms(reg.clone()).lookup(code) };
            let Lookup::Registered { size, .. } = lookup(c300) else { panic!("300 KiB, kind {kind}: {:?}", lookup(c300)) };
            assert_eq!(size, 300 << 10, "kind {kind}");
            let Lookup::Registered { size, number: n } = lookup(c1m) else { panic!("1 MiB less one, kind {kind}: {:?}", lookup(c1m)) };
            assert_eq!((size, kind == 0 || n == c1m + (1 << 20)), ((1 << 20) - 1, true), "kind {kind}");
            assert_eq!(lookup(c1m_plus), Lookup::Refused(want), "1 MiB, kind {kind}");
            if kind == 2 {
                assert_eq!(reg.object(c1m_plus), StageObject::Hole(want));
                assert!(matches!(reg.object(c300), StageObject::Found { .. }));
            }
            assert!(host.holes().is_empty());
        }
    }

    #[test]
    fn a_registry_forgets_the_last_frames_objects_at_the_next_frame() {
        let (_, reg, _) = object_rig("regframe");
        assert!(matches!(reg.object(OB), StageObject::Found { .. }));
        // The next frame lists no block here: the stage's object is searched again and is not found.
        reg.begin_frame(Arc::new(LiveTable::default()));
        assert_eq!(reg.object(OB), StageObject::Absent);
        assert_eq!(DrawPrograms(reg.clone()).lookup(OB), Lookup::Absent);
    }
    // ---- the (header, code) pairs a frame's lookups identified through a header (`found`)

    /// A frame of three programs: compute A (code at +0, header +0x100) and B (code +0x400, header +0x500), a graphics vertex stage C
    /// (code +0x800, header +0x900), and a headerless program E (an s_endpgm at +0x2000, no header after it), with a registry that
    /// accepts E's content hash as a store's headerless compute program.
    fn found_rig(tag: &str) -> (Arc<FileHost>, Arc<SavedRegistry>) {
        use crate::gpu::native_frame::file_host::testsave::{Deflate, TestFrame, display, temp_dir, write};
        let mut mem = vec![0u8; 0x1_0000];
        put_header(&mut mem, OB, OB + 0x100, 0, OB, 0x100, OB + 0x160, 0, 0);
        put_header(&mut mem, OB, OB + 0x500, 0, OB + 0x400, 0x100, OB + 0x560, 0, 0);
        put_header(&mut mem, OB, OB + 0x900, 2, OB + 0x800, 0x100, OB + 0x960, 0, 0);
        mem[0x2000..0x2004].copy_from_slice(&0xBF81_0000u32.to_le_bytes());
        let dir = temp_dir(tag);
        write(&dir, "found", &[TestFrame { flip: 1, display: display(), trace: Vec::new(), blocks: vec![(OB, mem)] }], Deflate::Zlib);
        let save = Arc::new(crate::gpu::native_frame::file_host::Save::open(&dir).unwrap());
        let host = Arc::new(FileHost::new(save, 0).unwrap());
        let words: Vec<u32> = (0..128u64).map(|i| host.rd32(OB + 0x2000 + 4 * i)).collect();
        let n = crate::gpu::native_frame::compute::program_extent(&words).expect("the program decodes");
        assert_eq!(n, 1, "an s_endpgm alone");
        let headerless = vec![ReplayKey::Registers(crate::gpu::native_frame::compute::content_hash(&words[..n]))];
        let registry = Arc::new(SavedRegistry::unframed(host.clone(), headerless));
        let mut live = super::super::arena::RangeSet::default();
        live.add(OB, OB + 0x1_0000);
        registry.begin_frame(Arc::new(LiveTable::new(Arc::new(super::super::arena::RunTable::new(vec![(OB, 0x1_0000)])), live)));
        (host, registry)
    }

    // ---- CSX: a headerless program (the executable's built-in compute program) the store's forms hold by content hash

    /// The `found_rig` frame (headered compute A at OB, headerless s_endpgm E at OB+0x2000), with a registry that has no headerless keys:
    /// the store's forms (`hashes` installed) and the executable (`exe`: words it holds at E's address) are the only evidence.
    fn csx_rig(tag: &str, installed: Option<&[u64]>, exe: Option<&[u32]>) -> (Arc<SavedRegistry>, u64) {
        use crate::gpu::native_frame::file_host::testsave::{Deflate, TestFrame, display, temp_dir, write};
        let mut mem = vec![0u8; 0x1_0000];
        put_header(&mut mem, OB, OB + 0x100, 0, OB, 0x100, OB + 0x160, 0, 0);
        mem[0x2000..0x2004].copy_from_slice(&0xBF81_0000u32.to_le_bytes());
        let dir = temp_dir(tag);
        write(&dir, "csx", &[TestFrame { flip: 1, display: display(), trace: Vec::new(), blocks: vec![(OB, mem)] }], Deflate::Zlib);
        let save = Arc::new(crate::gpu::native_frame::file_host::Save::open(&dir).unwrap());
        let host = Arc::new(FileHost::new(save, 0).unwrap());
        let hash = crate::gpu::native_frame::compute::content_hash(&[0xBF81_0000]);
        let mut registry = SavedRegistry::unframed(host, Vec::new());
        if let Some(hashes) = installed {
            registry = registry.with_forms(crate::gpu::native_pass::direct::store::compute::ReplayForms::installed_for_test(hashes));
        }
        if let Some(words) = exe {
            registry = registry.with_executable(Some(Arc::new(ReplayExecutable::for_test(OB + 0x2000, words))));
        }
        let registry = Arc::new(registry);
        let mut live = super::super::arena::RangeSet::default();
        live.add(OB, OB + 0x1_0000);
        registry.begin_frame(Arc::new(LiveTable::new(Arc::new(super::super::arena::RunTable::new(vec![(OB, 0x1_0000)])), live)));
        (registry, hash)
    }

    #[test]
    fn csx_detached_eboot_compute_registers_unproven() {
        // No header after the code, no map table, no register form, and no executable: the store's forms hold the content hash, so the
        // program is registered and counted unproven (owner G487), not skipped. Asking again is a cache hit and counts nothing.
        let (reg, hash) = csx_rig("csxunproven", Some(&[hash_of_endpgm()]), None);
        assert_eq!(hash, hash_of_endpgm());
        let first = reg.lookup(OB + 0x2000);
        assert!(matches!(first, Lookup::Registered { size: 4, .. }), "{first:?}");
        assert_eq!(reg.headerless_counts(), (0, 1));
        assert_eq!(reg.lookup(OB + 0x2000), first);
        assert_eq!(reg.headerless_counts(), (0, 1));
        assert_eq!(reg.found(), Vec::<(u64, u64)>::new(), "a headerless program is never listed as header-identified");
    }

    fn hash_of_endpgm() -> u64 {
        crate::gpu::native_frame::compute::content_hash(&[0xBF81_0000])
    }

    #[test]
    fn csx_detached_eboot_compute_proven_by_executable() {
        let (reg, hash) = csx_rig("csxproven", Some(&[hash_of_endpgm()]), Some(&[0xBF81_0000]));
        assert_eq!(hash, hash_of_endpgm());
        assert!(matches!(reg.lookup(OB + 0x2000), Lookup::Registered { size: 4, .. }));
        assert_eq!(reg.headerless_counts(), (1, 0));
        // The executable holds other words at that address: still registered (the store holds the hash), counted unproven.
        let (reg, _) = csx_rig("csxother", Some(&[hash_of_endpgm()]), Some(&[0xBF81_0001]));
        assert!(matches!(reg.lookup(OB + 0x2000), Lookup::Registered { size: 4, .. }));
        assert_eq!(reg.headerless_counts(), (0, 1));
    }

    #[test]
    fn csx_hash_not_in_store_stays_unregistered() {
        // Must change nothing: a program the store does not hold ("no shader") is Absent, which the dispatch names `cs_pgm_unregistered`, even
        // with an executable that holds its words; and a registry with no forms answers as it always did.
        let (reg, _) = csx_rig("csxabsent", Some(&[0xdead_beef]), Some(&[0xBF81_0000]));
        assert_eq!(reg.lookup(OB + 0x2000), Lookup::Absent);
        assert_eq!(reg.headerless_counts(), (0, 0));
        let (reg, _) = csx_rig("csxnoforms", None, Some(&[0xBF81_0000]));
        assert_eq!(reg.lookup(OB + 0x2000), Lookup::Absent);
        assert_eq!(reg.headerless_counts(), (0, 0));
        // An address in no listed block, or one that holds no program, is Absent whatever the forms hold.
        let (reg, _) = csx_rig("csxunlisted", Some(&[hash_of_endpgm()]), None);
        assert_eq!(reg.lookup(OB + 0x10_0000), Lookup::Absent);
        assert_eq!(reg.lookup(OB + 0x3000), Lookup::Absent);
        assert_eq!(reg.headerless_counts(), (0, 0));
    }

    #[test]
    fn csx_headered_program_unchanged() {
        // Must change nothing: a program with a header after its code is identified by the header, as before; the forms are not read for
        // it, nothing is counted, and it is listed as header-identified.
        let (reg, _) = csx_rig("csxheadered", Some(&[hash_of_endpgm()]), Some(&[0xBF81_0000]));
        assert!(matches!(reg.lookup(OB), Lookup::Registered { size: 0x100, .. }));
        assert_eq!(reg.headerless_counts(), (0, 0));
        assert_eq!(reg.found(), vec![(OB + 0x100, OB)]);
    }

    #[test]
    fn csx_s3_registry_placed_objects_reach_the_stage_decode() {
        use crate::gpu::native_frame::stagedecode::{DeviceFacts, NativeStages};
        // S3: the registry carries the executable's placed objects only when the replay gave them; `NativeStages::on_saved` hands them to
        // `set_placed_objects`, so the decode keys headerless stages by them instead of reading the live process's (none in a replay).
        let (reg, _) = csx_rig("csxplaced", None, None);
        assert!(reg.placed_objects().is_none(), "none given: none carried");
        let placed = Arc::new(PlacedObjects::of_entries([(OB + 0x2000, Err("eboot_object_unresolved"))]));
        let with = Arc::new(SavedRegistry::unframed(reg.host.clone(), Vec::new()).with_placed_objects(placed));
        assert_eq!(with.placed_objects().map(|p| p.len()), Some(1));
        let stages = NativeStages::<NoDiag>::on_saved(true, DeviceFacts::default(), with);
        assert_eq!(stages.placed_objects_state(), (1, None), "the decode keys by the registry's objects");
    }

    #[test]
    fn the_registry_lists_every_program_a_header_identified_and_not_the_headerless_one() {
        let (host, reg) = found_rig("regfound");
        assert_eq!(reg.found(), Vec::<(u64, u64)>::new(), "nothing is looked up yet");
        // Two headered compute programs, asked in the reverse of address order: both are listed, by address.
        assert!(matches!(reg.lookup(OB + 0x400), Lookup::Registered { size: 0x100, .. }));
        assert!(matches!(reg.lookup(OB), Lookup::Registered { size: 0x100, .. }));
        assert_eq!(reg.found(), vec![(OB + 0x100, OB), (OB + 0x500, OB + 0x400)]);
        // The headerless program is accepted by its content hash (a registration of the lookup) and is not listed.
        assert!(matches!(reg.lookup(OB + 0x2000), Lookup::Registered { size: 4, .. }));
        // A program no header follows and the store does not hold, and an address in no listed block: absent, not listed.
        assert_eq!(reg.lookup(OB + 0x3000), Lookup::Absent);
        assert_eq!(reg.lookup(OB + 0x10_0000), Lookup::Absent);
        assert_eq!(reg.found(), vec![(OB + 0x100, OB), (OB + 0x500, OB + 0x400)]);
        // A graphics stage found through the draw path is listed too, and asking again (cached, or by the other path) adds no repeat.
        assert!(matches!(reg.object(OB + 0x800), StageObject::Found { .. }));
        assert!(matches!(DrawPrograms(reg.clone()).lookup(OB + 0x800), Lookup::Registered { .. }));
        assert_eq!(reg.lookup(OB + 0x800), Lookup::Refused(refusal::SHADER_STAGE_NOT_COMPUTE));
        assert_eq!(reg.found(), vec![(OB + 0x100, OB), (OB + 0x500, OB + 0x400), (OB + 0x900, OB + 0x800)]);
        assert!(host.holes().is_empty());
        // The next frame forgets the finds with the rest of what it found.
        reg.begin_frame(Arc::new(LiveTable::default()));
        assert_eq!(reg.found(), Vec::<(u64, u64)>::new());
    }

    #[test]
    fn a_header_found_but_refused_is_listed_so_the_registration_names_the_refusal() {
        // Must change nothing: the lookups answer as the tests above assert (the same refusals and holes); the listing only adds the
        // headers they identified: a stage the game registers no program for, headers whose words are not in the blocks, one naming
        // another program. A search that finds no header lists nothing.
        let (host, reg, _) = object_rig("regfoundrefused");
        for kind_at in 0..NO_PROGRAM_REGISTER.len() as u64 {
            let code = OB + 0x1000 + 0x400 * kind_at;
            assert_eq!(DrawPrograms(reg.clone()).lookup(code), Lookup::Refused(refusal::SHADER_STAGE_WITHOUT_PROGRAM_REGISTER));
        }
        assert_eq!(reg.object(OB + 0x800), StageObject::Hole(refusal::SHADER_HEADER_UNREAD));
        assert_eq!(reg.object(OB + 0xC00), StageObject::Hole(refusal::SHADER_HEADER_PROGRAM_DIFFERS));
        assert_eq!(reg.object(OB + 0xB00), StageObject::Absent);
        assert_eq!(reg.object(OB + 0x4_0000), StageObject::Absent);
        let mut want: Vec<(u64, u64)> = (0..NO_PROGRAM_REGISTER.len() as u64).map(|i| (OB + 0x1100 + 0x400 * i, OB + 0x1000 + 0x400 * i)).collect();
        want.extend([(OB + 0x900, OB + 0x800), (OB + 0xD00, OB + 0xC00)]);
        want.sort();
        assert_eq!(reg.found(), want);
        assert!(host.holes().is_empty());
    }

}
#[cfg(test)]
#[path = "allwhy/parity_picture_tests.rs"]
mod parity_pictures;

#[cfg(test)]
mod writer_log_tests {
    use super::*;
    use crate::gpu::native_frame::file_host::testsave::{self, Deflate, TestFrame};
    use crate::gpu::native_frame::issue::allwhy::{Collect, CollectWithWhatIf, StrictCensus, WriterView};
    use crate::gpu::native_frame::issue::allwhy::writer_log::{Attribution, Unrecorded};
    use crate::gpu::native_frame::prtpics::policy::Off;

    const BASE: u64 = 0x4_0000_0000;

    struct Fixture(std::path::PathBuf);

    impl Fixture {
        fn new() -> Self {
            let fixture = Self(testsave::temp_dir("writer-log"));
            testsave::write(&fixture.0, "writer-log", &[TestFrame {
                flip: 1, display: testsave::display(), trace: Vec::new(), blocks: vec![(BASE, vec![0; 0x10000])],
            }], Deflate::Zlib);
            fixture
        }

        fn world<D: ReplayDiagnostics>(&self, queues: usize) -> Arc<Shared<D, Off>> {
            let save = Arc::new(super::super::super::file_host::Save::open(&self.0).unwrap());
            let host = Arc::new(FileHost::new(save, 0).unwrap());
            let arena = GpuArena::build(&host, 0).unwrap();
            let rec = VkRecorder::<Off, D::WriterFence>::with_writer_fences(arena.buffers(), arena.written.clone()).unwrap();
            let registry = Arc::new(SavedRegistry::unframed(host.clone(), Vec::new()));
            let mut world = World::<D, Off>::with_diagnostics(arena, rec, Consumers::not_drawn_yet(), D::start(&Default::default(), 0), ());
            world.unrun.run_all = true;
            Shared::new(world, host, queues, registry)
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            for file in ["frame-0.blocks", "cmd-0.nftrace", "picture-0.png", "blocks.bin", "blocks.idx", "meta.txt"] {
                let _ = std::fs::remove_file(self.0.join(file));
            }
            let _ = std::fs::remove_dir(&self.0);
        }
    }

    fn packet(opcode: u32, payload: &[u32]) -> Vec<u32> {
        let mut words = vec![(3 << 30) | ((payload.len() as u32 - 1) << 16) | (opcode << 8)];
        words.extend_from_slice(payload);
        words
    }

    fn capture(w: &mut World<CollectWithWhatIf, Off>) -> WriterView {
        CollectWithWhatIf::collecting(&mut w.allwhy).writer_read_view(&w.unrun, None)
    }

    fn checked_owner(view: &WriterView, base: u64, len: u64) -> Result<WriterOwner, Unrecorded> {
        let mut result = None;
        view.visit_attribution(base..base + len, ReadVersion::Ordered(Resource::Buffer), |part| {
            let owner = match part.result {
                Attribution::Known(owner, _) => Ok(owner),
                Attribution::Unrecorded(reason) => Err(reason),
                Attribution::Candidates { .. } => panic!("CP writes must have an exact extent"),
            };
            assert!(result.is_none_or(|previous| previous == owner));
            result = Some(owner);
        }).unwrap();
        result.unwrap()
    }

    #[test]
    fn writer_log_batches_follow_baton_order_and_keep_record_and_fence_failures_separate() {
        let _device = crate::mem::test_state::DEVICE.lock();
        let _one = super::super::super::bindless::one_stream();
        if let Err(error) = crate::gpu::vk::init() {
            eprintln!("writer log device fixture unavailable: {error}");
            return;
        }
        let fixture = Fixture::new();
        let sh = fixture.world::<CollectWithWhatIf>(2);
        let a = At { queue: 28, submit: 3, packet: BASE, seq: 12 };
        let b = At { queue: 2, submit: 7, packet: BASE, seq: 1 };
        let c = At { queue: 28, submit: 3, packet: BASE, seq: 13 };
        let b_prefix = Mutex::new(None);
        // The high-numbered queue yields without writing, then queues its next write
        // after the low-numbered queue. Packet addresses repeat across both queues.
        std::thread::scope(|threads| {
            threads.spawn(|| {
                sh.baton.start(0);
                let host = QueueHost::witness_host(sh.clone(), 0);
                host.replay_cp_packet(Some((a, op::WRITE_DATA, true)));
                host.wr32(BASE + 0x100, 1);
                host.pause(0);
                host.replay_cp_packet(Some((c, op::WRITE_DATA, true)));
                host.wr32(BASE + 0x104, 3);
                sh.baton.finish(0);
            });
            threads.spawn(|| {
                sh.baton.start(1);
                let host = QueueHost::witness_host(sh.clone(), 1);
                host.replay_cp_packet(Some((b, op::RELEASE_MEM, true)));
                host.wr32(BASE + 0x100, 2);
                let view = capture(&mut sh.world());
                assert_eq!(checked_owner(&view, BASE + 0x100, 4), Err(Unrecorded::PendingRecord));
                *b_prefix.lock() = Some(view);
                sh.baton.finish(1);
            });
        });
        let view_before_neighbor = b_prefix.into_inner().unwrap();
        let mut w = sh.world();
        let view = capture(&mut w);
        w.flush_pending();
        assert_eq!(checked_owner(&view, BASE + 0x104, 4), Err(Unrecorded::PendingFence));
        w.submit_wait().unwrap();
        assert_eq!(checked_owner(&view, BASE + 0x100, 4).unwrap().at, b);
        assert_eq!(checked_owner(&view, BASE + 0x104, 4).unwrap().at, c);
        assert_eq!(checked_owner(&view_before_neighbor, BASE + 0x104, 4), Err(Unrecorded::NoWriter));
        let refused = At { queue: 0, submit: 3, packet: BASE + 0x300, seq: 1 };
        drop(w);
        DispatchAdapter::<CollectWithWhatIf, Off> { sh: sh.clone() }.packet_refused(&refused, refused.packet, BASE, &Regs::new(), "writer_log_fixture_early_refusal");
        let mut w = sh.world();
        w.cp_write(BASE + 0x101, &[19], None);
        let unrecorded = capture(&mut w);
        assert_eq!(checked_owner(&unrecorded, BASE + 0x101, 3), Err(Unrecorded::PendingRecord));
        w.flush_pending();
        assert_eq!(checked_owner(&unrecorded, BASE + 0x101, 3).unwrap().at, b);
        assert!(w.unrun.log.iter().any(|&(start, end, cmd, _)| (start, end, cmd) == (BASE + 0x101, BASE + 0x105, Unrun::NO_CMD)));
        assert!(w.holes.holes().iter().any(|hole| hole.name == "writer_log_fixture_early_refusal"));
        w.cp_write(BASE + 0x100, &[4], Some((c, op::WRITE_DATA)));
        w.flush_pending();
        w.rec.fail_next_cp_wait();
        assert!(w.submit_wait().is_err());
        let failed = capture(&mut w);
        assert_eq!(checked_owner(&failed, BASE + 0x100, 4), Err(Unrecorded::FailedFence));
        assert_eq!(checked_owner(&view, BASE + 0x100, 4).unwrap().at, b);
    }

    #[test]
    fn writer_log_cp_packet_forms_and_what_if_off_parity() {
        let _device = crate::mem::test_state::DEVICE.lock();
        let _one = super::super::super::bindless::one_stream();
        if let Err(error) = crate::gpu::vk::init() {
            eprintln!("writer log device fixture unavailable: {error}");
            return;
        }
        // PAL WRITE_DATA, COPY_DATA, DMA_DATA and RELEASE_MEM encodings match
        // the production packet decoders in effects.rs and the CP4 fixture.
        let hi = (BASE >> 32) as u32;
        let mut predicated = packet(op::WRITE_DATA, &[1 << 8, 0x144, hi, 11]);
        predicated[0] |= 1;
        let packets = [
            (packet(op::WRITE_DATA, &[5 << 8, 0x100, hi, 1, 2]), Some((0x100, 8))),
            (packet(op::WRITE_DATA, &[(5 << 8) | (1 << 16), 0x108, hi, 3, 4]), Some((0x108, 4))),
            (packet(op::COPY_DATA, &[5 | (5 << 8), 5, 0, 0x10c, hi]), Some((0x10c, 4))),
            (packet(op::COPY_DATA, &[2 | (5 << 8) | (1 << 16), 0x100, hi, 0x110, hi]), Some((0x110, 8))),
            (packet(op::DMA_DATA, &[2 << 29, 7, 0, 0x118, hi, 8]), Some((0x118, 8))),
            (packet(op::DMA_DATA, &[0, 0x118, hi, 0x120, hi, 8]), Some((0x120, 8))),
            (packet(op::DMA_DATA, &[0, 0x108, hi, 0x128, hi, (1 << 28) | 8]), Some((0x128, 8))),
            (packet(op::RELEASE_MEM, &[5 << 8, 2 << 29, 0x130, hi, 8, 9, 0]), Some((0x130, 8))),
            (packet(op::RELEASE_MEM, &[6 << 8, 1 << 29, 0x138, hi, 10, 0, 0]), Some((0x138, 4))),
            (packet(op::RELEASE_MEM, &[5 << 8, 3 << 29, 0x13c, hi, 0, 0, 0]), None),
            (packet(op::DMA_DATA, &[0, 0x118, hi, 0x140, hi, 0]), None),
            (packet(op::WRITE_DATA, &[0, 0x1000, 0, 7]), None),
            (packet(op::SET_PREDICATION, &[4 << 16, 0x500, hi]), None),
            (predicated, Some((0x144, 4))),
        ];
        let fixture = Fixture::new();
        fn run<D: ReplayDiagnostics>(fixture: &Fixture, packets: &[(Vec<u32>, Option<(u64, u64)>)]) -> (Vec<u8>, u64, Vec<(u64,u64,u64,bool)>, Vec<String>) {
            let sh = fixture.world::<D>(1);
            let host = Arc::new(QueueHost::witness_host(sh.clone(), 0));
            let mut reader = Reader::<D>::with_diagnostics("writer-log", crate::gpu::GFX, false, host, sh.book.clone());
            reader.hook = Some(Box::new(Hook { sh: sh.clone(), reader_seal: () }));
            let mut addr = BASE + 0x1000;
            for (words, _) in packets {
                sh.host.put(addr, words);
                reader.run(addr, words.len() as u32);
                addr += 4 * words.len() as u64;
            }
            let mut w = sh.world();
            w.flush_pending();
            let buf = w.arena.locate(GuestRange { base: BASE + 0x100, len: 0x48 }).unwrap();
            let mut bytes = vec![0u8; buf.len as usize];
            w.rec.read_back(buf, &mut bytes).unwrap();
            if <D::WhatIf as WhatIfPolicy>::ENABLED {
                let w = &mut *w;
                let view = D::collecting(&mut w.allwhy).writer_read_view(&w.unrun, None);
                let mut packet_addr = BASE + 0x1000;
                for (seq, (words, range)) in packets.iter().enumerate() {
                    if let Some((base, len)) = range {
                        let owner = checked_owner(&view, BASE + base, *len).unwrap();
                        assert_eq!(owner.at.packet, packet_addr);
                        assert_eq!(owner.at.seq, seq as u64 + 1);
                        assert_eq!(owner.opcode, (words[0] >> 8) & 0xff);
                    }
                    packet_addr += 4 * words.len() as u64;
                }
                assert_eq!(checked_owner(&view, BASE + 0x13c, 8), Err(Unrecorded::NoWriter));
                let mut origin = None;
                view.visit_attribution(BASE + 0x120..BASE + 0x128, ReadVersion::Ordered(Resource::Buffer), |part| {
                    origin = part.base.and_then(|base| base.origin);
                }).unwrap();
                assert_eq!(origin.unwrap().source, GuestRange { base: BASE + 0x118, len: 8 });
                view.visit_attribution(BASE + 0x110..BASE + 0x118, ReadVersion::Ordered(Resource::Buffer), |part| {
                    let origin = part.base.unwrap().origin.unwrap();
                    assert_eq!(origin.read, ReadVersion::CpuMirror(Resource::Buffer));
                    assert_eq!(origin.source, GuestRange { base: BASE + 0x100, len: 8 });
                }).unwrap();
                view.visit_attribution(BASE + 0x144..BASE + 0x148, ReadVersion::Ordered(Resource::Buffer), |part| {
                    assert_eq!(part.base.unwrap().predication, Predication::Unproved);
                }).unwrap();
            }
            (bytes, w.rec.submits, w.unrun.log.clone(), w.holes.holes().iter().map(ToString::to_string).collect())
        }
        let ordinary = run::<Collect>(&fixture, &packets);
        assert_eq!(ordinary, run::<CollectWithWhatIf>(&fixture, &packets));
        assert_eq!(ordinary, run::<NoDiag>(&fixture, &packets));
        assert_eq!(ordinary, run::<StrictCensus>(&fixture, &packets));
        assert_eq!(&ordinary.0[8..12], &4u32.to_le_bytes());
        assert_eq!(&ordinary.0[0x20..0x28], &[7, 0, 0, 0, 7, 0, 0, 0]);
    }

    /// Integration B1a (live17 Z, DMA fills): the DB_DEPTH_CLEAR and DB_STENCIL_CLEAR the command processor holds at a DMA_DATA fill reach the
    /// image store with the fill (`meta_filled_with`), taken by that fill alone: a fill before the game wrote them, and the one after, each get
    /// their own. Needs a device (the walk records the fill), like the tests above.
    #[test]
    fn a_dma_fill_hands_the_registers_of_its_own_packet_to_the_image_store() {
        use crate::gpu::native_frame::issue::seam::Surface;
        use crate::gpu::native_frame::metaclear::ClearRegs;
        use ash::vk;
        type Told = Arc<Mutex<Vec<(GuestRange, u32, Option<ClearRegs>)>>>;
        struct Spy(Told);
        impl ImageStore for Spy {
            fn texture(&mut self, _io: &mut Io<'_>, _t: &[u32; 8], _write: bool) -> Result<Surface, &'static str> { Err("image_unresolved") }
            fn color_target(&mut self, _io: &mut Io<'_>, _regs: &Regs, _slot: u32) -> Result<Surface, &'static str> { Err("image_unresolved") }
            fn depth_target(&mut self, _io: &mut Io<'_>, _regs: &Regs) -> Result<Surface, &'static str> { Err("image_unresolved") }
            fn sampler(&mut self, _s: &[u32; 4]) -> Result<vk::Sampler, &'static str> { Err("sampler_unresolved") }
            fn written(&self, _base: u64) -> Option<Surface> { None }
            fn meta_filled_with(&mut self, r: GuestRange, word: u32, regs: Option<ClearRegs>) {
                self.0.lock().push((r, word, regs));
            }
        }
        let _device = crate::mem::test_state::DEVICE.lock();
        let _one = super::super::super::bindless::one_stream();
        if let Err(error) = crate::gpu::vk::init() {
            eprintln!("writer log device fixture unavailable: {error}");
            return;
        }
        let fixture = Fixture::new();
        let sh = fixture.world::<NoDiag>(1);
        let told = Told::default();
        sh.world().images = Box::new(Spy(told.clone()));
        let host = Arc::new(QueueHost::witness_host(sh.clone(), 0));
        let mut reader = Reader::<NoDiag>::with_diagnostics("clear-regs", crate::gpu::GFX, false, host, sh.book.clone());
        reader.regs = Regs::unwritten();
        reader.hook = Some(Box::new(Hook { sh: sh.clone(), reader_seal: () }));
        let hi = (BASE >> 32) as u32;
        let fill = |at: u32, value: u32| packet(op::DMA_DATA, &[2 << 29, value, 0, at, hi, 8]);
        let context = |register: u32, value: u32| packet(op::SET_CONTEXT_REG, &[(register - 0x28000) / 4, value]);
        let packets = [fill(0x100, 0x11), context(0x2802C, 0.5f32.to_bits()), context(0x28028, 7), fill(0x200, 0x22)];
        let mut addr = BASE + 0x1000;
        for words in &packets {
            sh.host.put(addr, words);
            reader.run(addr, words.len() as u32);
            addr += 4 * words.len() as u64;
        }
        let at = |offset: u64| GuestRange { base: BASE + offset, len: 8 };
        assert_eq!(told.lock().clone(), vec![
            (at(0x100), 0x11, None),
            (at(0x200), 0x22, Some(ClearRegs { depth_bits: 0.5f32.to_bits(), stencil_clear: Some(7) })),
        ]);
    }
}
