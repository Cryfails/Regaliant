//! M1: native issue of a saved frame (no game, `dsport --native-replay`).
//!
//! `seam` is the shared contract every M1 lane codes against (M1-PLAN.md sections 1 and 2): traits and small data
//! types only. Lane A is the spine around it:
//! * `arena`: the frame's saved blocks on the device, in runs of adjacent guest blocks;
//! * `barrier`: the recorder (one command buffer, barriers by use, CP writes, read back);
//! * `sched`: the deterministic walk over every queue (one thread each, the baton passing in the trace's order), the
//!   reader's host that records CP writes, the compute book's program registry over the saved memory;
//! * this file: [`run`], the frame from the save to `native-<i>.png`, `holes-<i>.txt` and `holes-<i>.png`.
//!
//! Until lanes B, D, F and G land their consumers, [`Consumers::not_drawn_yet`] stands in: every draw and every
//! dispatch is the named hole `not_drawn_yet`, no surface exists, and the display buffer is the hole pattern.

pub(crate) mod allwhy;
pub mod arena;
pub mod barrier;
pub mod gputime;
pub mod report;
mod replay_instance_counter;
pub mod sched;
#[cfg(test)]
mod sched_tests;
pub mod seam;
pub mod taint;

use super::prtpics::policy::{Off as PicturesOff, Policy as PicturePolicy};
use super::compute::{At, ComputeId, ComputeStore, CsProgram, DispatchPacket, NoComputeStore, Verdict};
use super::file_host::{Display, FileHost, HOLE_REGS_NOT_SAVED};
use super::offscreen::{self, DisplayLayout, rgb10_probe::Readback as Rgb10Readback};
use super::reader::CommandCtx;
use super::regs::Regs;
use super::trace;
use arena::GpuArena;
use ash::vk;
use barrier::VkRecorder;
use sched::{Consumers, QueueEnd, Shared, World, plan_queues, walk};
use super::images::NoDiag;
use allwhy::{Census, ReplayDiagnostics};
use seam::{Area, Ctx, DispatchConsumer, DrawConsumer, FrameStart, GraphicsKey, GraphicsProgram, Hole, ImageStore, Io, ShaderStore, Surface, hole};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Arc;

pub(super) fn adopt_table_probe(
    observation: &allwhy::what_if::table_readback::FencedSelection,
    predicate: &'static str,
    evaluation: &mut rdna::seal::Evaluation<'_, rdna::seal::On>,
) {
    let (seal, mask) = observation.marker();
    // The observation can only originate from the assigned command region
    // queued by the draw or dispatch that adopted the shader, then read
    // after the shared replay fence.
    unsafe { rdna::seal::stage_table_probe_readback(seal, evaluation, mask, predicate) };
    rdna::consume_decision!(rdna::seal::On, evaluation, "range.shader_table.use", ())
}

/// A draw or a dispatch no consumer has drawn yet (the stand-in consumers).
pub const NOT_DRAWN_YET: &str = "not_drawn_yet";

/// The stand-in draw and dispatch consumer: every command is the hole `not_drawn_yet` at its packet.
pub struct NotDrawnYet;

impl DrawConsumer for NotDrawnYet {
    fn draw(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>) -> Verdict {
        let mut h = Hole::new(NOT_DRAWN_YET, c.at);
        h.at = Some(*at);
        cx.io.holes.hole(h);
        // A draw not drawn may have written (targets, storage buffers): later readers cannot be proven.
        cx.unrun.raise("draw_not_drawn_yet");
        Verdict::Skip(NOT_DRAWN_YET)
    }

    fn close(&mut self, _cx: &mut Ctx<'_>) {}
}

impl DispatchConsumer for NotDrawnYet {
    fn dispatch(&mut self, at: &At, _d: &DispatchPacket, _program: u64, _regs: &Regs, cx: &mut Ctx<'_>) -> Verdict {
        let mut h = Hole::new(NOT_DRAWN_YET, at.packet);
        h.at = Some(*at);
        cx.io.holes.hole(h);
        cx.unrun.raise("dispatch_not_drawn_yet");
        Verdict::Skip(NOT_DRAWN_YET)
    }
}

/// No surface exists until lane D's store is installed.
struct NoImages;

impl ImageStore for NoImages {
    fn texture(&mut self, _io: &mut Io<'_>, _t: &[u32; 8], _write: bool) -> Result<Surface, &'static str> {
        Err("image_unresolved")
    }
    fn color_target(&mut self, _io: &mut Io<'_>, _regs: &Regs, _slot: u32) -> Result<Surface, &'static str> {
        Err("image_unresolved")
    }
    fn depth_target(&mut self, _io: &mut Io<'_>, _regs: &Regs) -> Result<Surface, &'static str> {
        Err("image_unresolved")
    }
    fn sampler(&mut self, _s: &[u32; 4]) -> Result<vk::Sampler, &'static str> {
        Err("sampler_unresolved")
    }
    fn written(&self, _base: u64) -> Option<Surface> {
        None
    }
}

/// No object exists until lane F's store is installed: every lookup is `store_miss`.
struct NoShaders;

impl ComputeStore for NoShaders {
    fn compute(&self, id: &ComputeId) -> Result<CsProgram, &'static str> {
        NoComputeStore.compute(id)
    }
}

impl ShaderStore for NoShaders {
    fn graphics(&self, _key: &GraphicsKey) -> Result<Arc<GraphicsProgram>, &'static str> {
        Err(hole::STORE_MISS)
    }
}

impl Consumers {
    /// What the spine runs with until lanes B, D, F and G install theirs.
    pub fn not_drawn_yet() -> Consumers {
        Consumers { images: Box::new(NoImages), shaders: Box::new(NoShaders), draw: Box::new(NotDrawnYet), dispatch: Box::new(NotDrawnYet) }
    }
}

// ---------------------------------------------------------------------------------------------
// One frame
// ---------------------------------------------------------------------------------------------

/// What the issue of one frame made.
pub struct IssueRun {
    pub holes: Vec<Hole>,
    /// `holes-<i>.txt`.
    pub holes_txt: String,
    pub allreasons_txt: Option<String>,
    /// Set when the what-if part of the report was written to the session's report spool file (`Session::set_report_spill`):
    /// the report is `allreasons_txt` followed by that file.
    pub allreasons_spill: Option<std::path::PathBuf>,
    pub census_holes: String,
    pub census_only: String,
    pub(super) cover_census: String,
    pub(super) pixel_census: String,
    /// `native-<i>.png` (None: the save names no display for the frame).
    pub native_png: Option<Vec<u8>>,
    pub(super) rgb10_readback: Option<Rgb10Readback>,
    /// `holes-<i>.png`.
    pub holes_png: Option<Vec<u8>>,
    /// One line for the replay's text.
    pub summary: String,
    /// What the commands did: ran clean, ran tainted (`--run-all`), refused by name.
    pub draws: sched::Tally,
    pub dispatches: sched::Tally,
    /// The pixels of the display buffer that depend on tainted or refused work (1 each, row after row); None: no display.
    pub taint_map: Option<Vec<u8>>,
    /// The display buffer's surface was written by recorded work (else the picture is the hole pattern).
    pub display_written: bool,
    /// The files `--dump-image` wrote for the frame (none without it).
    pub dumped: Vec<std::path::PathBuf>,
    /// The `gpu_time` lines of the frame (`--gpu-time`; empty without it).
    pub gpu_time: String,
}

/// Counts of the hole names, in name order.
pub fn hole_counts(holes: &[Hole]) -> BTreeMap<&str, usize> {
    let mut m: BTreeMap<&str, usize> = BTreeMap::new();
    for h in holes {
        *m.entry(h.name.as_str()).or_default() += 1;
    }
    m
}

/// The final copy: the display buffer's surface from the image store, read back and converted by the display format
/// word; else, or when the transfer is not proven, the hole pattern (read back the same way) and the named hole.
fn final_copy<D: ReplayDiagnostics, P: PicturePolicy>(
    w: &mut World<D, P>, d: Display, compare_rgb10: bool,
) -> Result<(Vec<u8>, bool, Option<Rgb10Readback>), String> {
    let all = Area { surface: d.address, x: 0, y: 0, w: d.width, h: d.height };
    let named = |w: &mut World<D, P>, name: &str| {
        let mut h = Hole::new(name, d.address);
        h.area = Some(all);
        seam::HoleSink::hole(&mut w.holes, h);
    };
    let source = w.images.display_source(d.address);
    if let Ok(Some(s)) = source {
        // The same decision as the live present's (`offscreen::decide_noted`): the word decoded by field, the layout the image's own. The
        // final copy has no swapchain: the linear word's sRGB encode and a B-first float word's swizzle are done here on the CPU.
        let fits = (s.extent.width, s.extent.height, s.extent.depth) == (d.width, d.height, 1);
        let (decision, notes) = offscreen::decide_noted(d.format, s.format, &offscreen::PICTURE_SPACES);
        if let (Ok(dec), true) = (decision, fits) {
            offscreen::count_notes(notes);
            let bytes = dec.layout.bytes_per_pixel() * d.width as u64 * d.height as u64;
            let raw = w.rec.read_image(s.image, s.aspect, s.extent, bytes).map_err(|e| format!("display read back: {e}"))?;
            let rgba = offscreen::display_rgba8_with(dec.layout, &raw, d.width, d.height, dec.encode_srgb, dec.swap_rb);
            let rgb10 = if compare_rgb10 { Rgb10Readback::from_display(d, dec, raw) } else { None };
            return Ok((rgba, true, rgb10));
        }
        // A surface written, but its size is not the display's (the hole `display_transfer`), or the word cannot be shown for it (the hole
        // `display_transfer:<field>`: an image format with no layout, an HDR word).
        match decision {
            Err(f) => named(w, f.name()),
            Ok(_) => named(w, hole::DISPLAY_TRANSFER),
        }
    } else {
        // Nothing in the frame wrote the display buffer: its contents are not known to native.
        named(w, source.err().unwrap_or(hole::READ_BEFORE_WRITE));
    }
    let layout = DisplayLayout::A2B10G10R10;
    let raw = offscreen::pattern_picture(&mut w.rec, d.width, d.height, layout)?;
    Ok((offscreen::display_rgba8(layout, &raw, d.width, d.height), false, None))
}

/// Issues frame `frame` of the save on the device: the arena, the walk over every queue, the final copy. The holes
/// are named, never guessed. Needs Vulkan up (`gpu::vk::init`). One frame: a session of that frame alone.
pub fn run(host: &Arc<FileHost>, frame: usize, consumers: Consumers) -> Result<IssueRun, String> {
    let registry = Arc::new(sched::SavedRegistry::unframed(host.clone(), consumers.shaders.headerless_compute()));
    Session::new(host, &[frame], consumers, registry)?.frame(host, frame)
}

/// What a session keeps from one frame to the next.
struct Parts<P: PicturePolicy, F: allwhy::writer_log::WriterFence> {
    consumers: Consumers,
    rec: VkRecorder<P, F>,
    arena: GpuArena,
}

/// Frames of one save issued one after the other on one device: the arena, the recorder, the consumers (the image
/// store with its surfaces, the shader store, the draw and dispatch lanes) are made once and carried. Where the save
/// proves bytes it wins (every listed block is sent again when its bytes changed or device work wrote it); what the
/// save names as GPU contents it could not save is filled by what native's own earlier frame drew (images, see
/// `images.rs` `first_touch`).
pub struct Session<D: ReplayDiagnostics = NoDiag, const RUN_ALL: bool = false, P: PicturePolicy = PicturesOff> {
    /// None only while a frame runs (a frame that failed ends the session).
    parts: Option<Parts<P, D::WriterFence>>,
    frames: Vec<usize>,
    /// Frames issued so far.
    done: usize,
    /// Guest ranges the last frame's recorded work wrote.
    dirty: arena::RangeSet,
    /// What the last frame may have written that the image store did not record (see [`seam::PrevWrites`]).
    prev: seam::PrevWrites,
    /// WhatIf only (None otherwise): the frame that ended's executed-write view at its last position, for the
    /// next frame start's carried cover producers. Released at that frame start.
    prev_writers: Option<allwhy::WriterView>,
    /// Per-save diagnostic totals in the selected replay; zero-sized in ordinary replay.
    allwhy: D::Totals,
    /// Where the next frame's what-if report text is written as it grows; none keeps it in memory.
    report_spill: Option<std::path::PathBuf>,
    device_seal: <D::WhatIf as rdna::seal::EvaluationPolicy>::Batch,
    /// `--dump-image` (the replay's test side): the images dumped after each frame's final submit.
    dump: Option<super::dump::DumpPlan>,
    /// `--compare-gimg` (the replay's test side): the saved images compared after each frame's final submit.
    compare: Option<super::gimgcmp::ComparePlan>,
    compare_rgb10: bool,
    prt_pictures: P::Output,
    /// The shader objects of the saved frame, for the dispatch and the draw lanes alike (one for the whole replay; each
    /// frame starts it on its own blocks).
    registry: Arc<sched::SavedRegistry>,
    sparse_replay: Option<super::images::sparse::host::ReplayFeed>,
}

impl Session {
    /// A session over `frames` (in the order they will be issued): the arena holds the union of their blocks, with the
    /// first frame's sent to the device.
    pub fn new(host: &Arc<FileHost>, frames: &[usize], consumers: Consumers, registry: Arc<sched::SavedRegistry>) -> Result<Self, String> {
        Self::with_diagnostics(host, frames, consumers, registry, ())
    }
}

impl<D: ReplayDiagnostics, const RUN_ALL: bool, P: PicturePolicy> Session<D, RUN_ALL, P> {
    pub(super) fn with_diagnostics(host: &Arc<FileHost>, frames: &[usize], consumers: Consumers, registry: Arc<sched::SavedRegistry>, prt_pictures: P::Output) -> Result<Self, String> {
        Self::with_diagnostics_queue(host, frames, consumers, registry, prt_pictures, None)
    }

    pub(super) fn with_diagnostics_queue(
        host: &Arc<FileHost>, frames: &[usize], mut consumers: Consumers, registry: Arc<sched::SavedRegistry>,
        prt_pictures: P::Output, queue: Option<&mut rdna::seal::Evaluation<'_, rdna::seal::On>>,
    ) -> Result<Self, String> {
        if RUN_ALL {
            consumers.images.set_run_all(true);
        }
        let arena = GpuArena::build_run(host, frames)?;
        let rec = if queue.is_some() {
            VkRecorder::<P, D::WriterFence>::with_writer_fences_and_queue(arena.buffers(), arena.written.clone(), queue)
        } else {
            VkRecorder::<P, D::WriterFence>::with_writer_fences(arena.buffers(), arena.written.clone())
        }?;
        Ok(Session { parts: Some(Parts { consumers, rec, arena }), frames: frames.to_vec(), done: 0, dirty: arena::RangeSet::default(), prev: seam::PrevWrites::default(), prev_writers: None, allwhy: D::Totals::default(), report_spill: None, device_seal: Default::default(), dump: None, compare: None, compare_rgb10: false, prt_pictures, registry, sparse_replay: None })
    }

    pub(super) fn attach_sparse_replay(&mut self, host: &FileHost) {
        use super::images::sparse::host::{self as sparse, ReplayBind};
        let parts = self.parts.as_mut().expect("attach sparse residency before issuing frames");
        let offer = crate::gpu::vk::try_ctx().map(|ctx| &ctx.sparse);
        let feed = sparse::attach_replay(&mut *parts.consumers.images, offer, || {
            let binds = ReplayBind::default();
            parts.rec.set_replay_binds(binds.clone());
            binds
        });
        parts.arena.enable_sparse_replay(self.frames[0], host.sparse_map_evidence(&self.frames));
        self.sparse_replay = Some(feed);
    }

    /// `--dump-image` (the replay's test side): see `dump.rs`. Set before the first frame.
    pub fn set_dump(&mut self, plan: super::dump::DumpPlan) {
        self.dump = Some(plan);
    }

    /// `--compare-gimg` (the replay's test side): see `gimgcmp.rs`. Set before the first frame; the image store must keep its writer
    /// log (`NativeImages::log_writers`).
    pub fn set_compare(&mut self, plan: super::gimgcmp::ComparePlan) {
        self.compare = Some(plan);
    }

    pub(super) fn enable_rgb10_compare(&mut self) {
        self.compare_rgb10 = !RUN_ALL;
    }

    /// `--gpu-time` (the replay's test side): every submission of the frame is stamped (`gputime.rs`). Set before the first frame.
    pub fn set_gpu_time(&mut self) -> Result<(), String> {
        self.parts.as_mut().ok_or("session: an earlier frame failed")?.rec.enable_gpu_time()
    }

    pub(super) fn set_device_seal(&mut self, batch: <D::WhatIf as rdna::seal::EvaluationPolicy>::Batch) {
        self.device_seal = batch;
    }

    // Never omit the first frame's origins in a session where a later frame might use them.
    fn omit_all_reasons(&self) -> bool {
        RUN_ALL && !<D::WhatIf as allwhy::what_if::Policy>::ENABLED && self.frames.len() == 1
            && self.dump.as_ref().is_some_and(|plan| plan.no_all_reasons && !plan.what.is_empty())
    }

    pub(crate) fn all_reasons(&self) -> Option<String> {
        if self.omit_all_reasons() { None } else { D::text(&self.allwhy) }
    }

    /// The file the next frame's what-if report text is written to as it is produced (chunks of one MiB, in order),
    /// instead of one String. `IssueRun::allreasons_spill` names it when it was written.
    pub fn set_report_spill(&mut self, path: Option<std::path::PathBuf>) {
        self.report_spill = path;
    }

    pub fn dirty(&self) -> &arena::RangeSet {
        &self.dirty
    }

    /// Issues the session's next frame, which must be `frame`.
    pub fn frame(&mut self, host: &Arc<FileHost>, frame: usize) -> Result<IssueRun, String> {
        if self.frames.get(self.done) != Some(&frame) {
            return Err(format!("session: frame {frame} is not the next of its frames ({:?}, {} done)", self.frames, self.done));
        }
        let first = self.done == 0;
        let Parts { mut consumers, mut rec, mut arena } = self.parts.take().ok_or("session: an earlier frame failed")?;
        let mut trace_indirect = false;
        if first && !RUN_ALL && !D::ENABLED && <D::Census as Census>::ENABLED
            && let Ok(windows) = std::env::var("RPERF_REPLAY_INDIRECT_GFX")
        {
            if self.frames.len() == 1 && consumers.draw.select_indirect_trace(&windows) {
                trace_indirect = true;
            } else {
                println!("INDIRECT_GFX unsupported=need_single_frame_and_sorted_inclusive_gfx_windows");
            }
        }
        let submits_before = rec.submits;
        let t0 = std::time::Instant::now();
        let save = host.save().clone();
        let records = save.records(frame)?;
        let seeds = save.regs(frame)?;
        let instance_counter = replay_instance_counter::Probe::request(
            first && self.frames.len() == 1 && !RUN_ALL && !D::ENABLED && <D::Census as Census>::ENABLED,
            frame,
            save.meta.flip.get(frame).copied(),
            &records,
        );
        let mut diagnostics = D::start(&self.allwhy, frame);
        if <D::WhatIf as allwhy::what_if::Policy>::ENABLED {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT_SEAL_CAPTURE: AtomicU64 = AtomicU64::new(0);
            let capture = NEXT_SEAL_CAPTURE.fetch_add(1, Ordering::Relaxed);
            D::what_if(&mut diagnostics).shader_checks.start_sealed_replay();
            D::what_if(&mut diagnostics).seal_replay = Some((capture, frame as u64));
            D::what_if(&mut diagnostics).start_fixcompc_capture();
            if first {
                use allwhy::what_if::Policy as _;
                D::WhatIf::attach_device_seal(D::what_if(&mut diagnostics), std::mem::take(&mut self.device_seal));
            }
        }
        if !first {
            let changed = arena.begin_frame(frame, &self.dirty)?;
            rec.begin_frame(arena.written.clone());
            let start = FrameStart { frame, changed: Arc::new(changed), prev: self.prev.clone(), memory: arena.carry_memory() };
            if <D::WhatIf as allwhy::what_if::Policy>::ENABLED {
                let prev = self.prev_writers.take();
                consumers.images.what_if_carried_cover(&start, prev.as_ref(), D::what_if(&mut diagnostics));
            }
            consumers.images.begin_frame(&start);
            arena.carry_frame(&self.prev, consumers.images.written_bases(), &consumers.images.written_ranges());
            consumers.draw.begin_frame();
            consumers.dispatch.begin_frame();
        }
        // `--compare-gimg` (test side only): the saved images get a frame-start snapshot when they are made (`gimgcmp.rs`).
        if self.compare.is_some() {
            let bases = save.meta.gimg.get(frame).and_then(|m| m.as_ref()).map(|m| m.recs.iter().map(|r| r.base).collect()).unwrap_or_default();
            rec.set_snapshot_bases(bases);
        }
        if D::ENABLED {
            consumers.images.observe_image_frame(frame);
        }
        if <D::WhatIf as allwhy::what_if::Policy>::ENABLED {
            consumers.images.begin_range_replay(D::what_if(&mut diagnostics).range_replay_identity());
        }
        let stats = arena.stats.clone();
        host.reset(frame)?;
        for r in &records {
            if matches!(r.kind, trace::KIND_SUBMISSION_BUFFER | trace::KIND_INDIRECT_BUFFER) {
                host.put(r.base, &r.words);
            }
        }
        // The save tool's numbering of the frame's submissions (the order of the START records), for its page versions.
        arena.set_submissions(arena::submission_map(&records));
        let plan = plan_queues(&records);
        let mut pictures = P::frame(&self.prt_pictures, &save, frame)?;
        if P::ENABLED {
            rec.reset_picture_descriptors();
            rec.note_picture_setup(&mut pictures);
        }
        let mut world = World::<D, P>::with_diagnostics(arena, rec, consumers, diagnostics, pictures);
        world.unrun.run_all = RUN_ALL;
        world.instance_counter = instance_counter;
        let capture = if <D::WhatIf as allwhy::what_if::Policy>::ENABLED {
            D::what_if(&mut world.allwhy).native_seal_capture.expect("compute replay capture")
        } else {
            0
        };
        if self.compare.is_some() {
            world.unrun.notes = Some(std::collections::BTreeMap::new());
        }
        if seeds.is_none() {
            seam::HoleSink::hole(&mut world.holes, Hole::new(HOLE_REGS_NOT_SAVED, 0));
        }
        for (kind, addr, _) in &stats.problems {
            seam::HoleSink::hole(&mut world.holes, Hole::new(kind.as_str(), *addr));
        }
        let sh = Shared::new(world, host.clone(), plan.len(), self.registry.clone());
        use allwhy::what_if::Policy as _;
        let cp_seal = D::WhatIf::cp_seal_frame(&sh.book, capture);
        if D::WhatIf::ENABLED {
            D::what_if(&mut sh.world().allwhy).cp_seal_source = D::WhatIf::cp_seal_source(&cp_seal);
        }
        let seeds = seeds.as_deref().unwrap_or(&[]);
        let ends = walk(&sh, &plan, seeds);
        if D::WhatIf::ENABLED {
            let batches = D::WhatIf::finish_cp_seal(cp_seal);
            let mut w = sh.world();
            let scope = D::what_if(&mut w.allwhy);
            scope.cp_seal_source = None;
            // Chunks folded at command ends are gone; these are the rest.
            scope.cp_seal_batches.extend(batches);
        }
        let display = save.meta.display[frame];
        let mut picture = None;
        let mut display_written = false;
        let mut rgb10_readback = None;
        {
            let mut w = sh.world();
            w.flush_pending();
            w.close_draw();
            if <D::WhatIf as allwhy::what_if::Policy>::ENABLED {
                let w = &mut *w;
                D::what_if(&mut w.allwhy).shader_probe.record_copies(|| seam::Recorder::cmd(&mut w.rec));
            }
            if let Some(d) = display {
                let copied = final_copy(&mut w, d, self.compare_rgb10);
                w.cp_readback_fence(copied.as_ref().map(|_| ()).map_err(|_| "cp_display_readback_fence_unobserved"));
                if copied.is_err() && let Some(probe) = &w.instance_counter {
                    probe.frame_gap(frame, "display_readback_failed");
                }
                let (rgba, real, rgb10) = copied?;
                picture = Some(rgba);
                display_written = real;
                rgb10_readback = rgb10;
            }
            w.finish_dispatches();
            // Rendering is closed. Copy the immutable resolver ranges into this
            // final command buffer, without inserting a submission or wait.
            let indirect = if trace_indirect {
                w.with_ctx(|cx, draw, _| draw.copy_indirect_trace(cx.io.rec))
            } else { None };
            // Everything recorded is on the card before the arena goes.
            let completed = w.submit_wait();
            if completed.is_err() && let Some(probe) = &w.instance_counter {
                probe.frame_gap(frame, "final_fence_failed");
            }
            completed.map_err(|e| format!("final submit: {e}"))?;
            if let Some(pending) = indirect {
                // The successful final wait above covers the transfer and host barrier.
                unsafe { pending.after_fence(frame) };
            }
            if <D::WhatIf as allwhy::what_if::Policy>::ENABLED {
                let planes = w.images.picture_what_if_visits().map(|v| std::mem::take(&mut v.replay_planes)).unwrap_or_default();
                let lane = self.sparse_replay.as_ref().map(|sparse| &*sparse.lane);
                super::images::sparse::feed::observe_saved_map_changes(host, frame, &planes, lane, D::what_if(&mut w.allwhy));
            }
            let gpu_holes_start = w.holes.holes().len();
            w.holes_after_fence();
            if let Some(probe) = &w.instance_counter {
                probe.after_fence(&w.holes.holes()[gpu_holes_start..]);
            }
            if <D::WhatIf as allwhy::what_if::Policy>::ENABLED {
                use allwhy::writer_log::WriterFence as _;
                // Every write of the frame has completed (the final submit waited): hold its view for the next frame start.
                self.prev_writers = w.rec.writer_fence.writer_log().and_then(|log| log.read_view(&w.unrun));
            }
        }
        // `--gpu-time`: the frame's own submissions are all done (the dump and the comparison below submit more; those are not the frame's).
        let gpu_time = sh.world().rec.take_gpu_time(frame);
        let (holes, also, draws, dispatches, submits, barriers, carry, unrun, fills, tainted_at, refused_at, mut noted) = {
            let w = sh.world();
            (w.holes.holes().to_vec(), w.holes.reasons().to_vec(), w.draws.clone(), w.dispatches.clone(), w.rec.submits, w.rec.buffer_barriers(), w.images.carry_note(), w.unrun.clone(), w.images.fill_notes(), w.tainted_at.clone(), w.refused_at.clone(), w.images.census_names())
        };
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        // The frame's work is complete on the card (the final submit waited on its fence): the replay's image dump.
        let dumped = match &self.dump {
            Some(plan) => {
                let mut w = sh.world();
                let w = &mut *w;
                super::dump::run(plan, frame, display, &*w.images, &mut w.rec, &w.unrun).map_err(|e| format!("frame {frame}: image dump: {e}"))?
            }
            None => Vec::new(),
        };
        if let Some(plan) = &self.compare {
            let mut w = sh.world();
            let w = &mut *w;
            let (path, summary) = super::gimgcmp::run(plan, frame, host.save(), &*w.images, &mut w.rec, &w.unrun, w.holes.holes()).map_err(|e| format!("frame {frame}: gimg compare: {e}"))?;
            println!("frame {frame}: gimg compare: {summary}; wrote {}", path.display());
        }
        // The consumers, the recorder and the arena go on to the next frame.
        let (mut consumers, mut rec, arena, mut collected, pictures) = Shared::into_world(sh)?.into_parts();
        P::finish(pictures, frame)?;
        let mut rows = allwhy::CensusRows::default();
        if let Some(sparse) = &self.sparse_replay && sparse.pending.notes_waiting() {
            let names = sparse.pending.take_notes();
            if <D::Census as Census>::ENABLED {
                noted.extend(names.into_iter().map(|name| (name, 1)));
            }
        }
        if <D::Census as Census>::ENABLED {
            let draw_tables = consumers.draw.take_table_census();
            let dispatch_tables = consumers.dispatch.take_table_census();
            if let Some(mut tables) = draw_tables.or(dispatch_tables) {
                if let (Some(_), Some(dispatch)) = (draw_tables, dispatch_tables) {
                    tables.merge(dispatch);
                }
                noted.extend(tables.rows());
            }
            if draw_tables.is_some() {
                rows = consumers.draw.take_census_rows();
                noted.extend(rows.targets.take());
            }
        }
        let cover_census = count_line(rows.cover);
        let pixel_census = count_line(rows.pixel_words);
        if <D::WhatIf as allwhy::what_if::Policy>::ENABLED {
            let queue = &mut D::what_if(&mut collected).shader_probes;
            if queue.uses_samplers() {
                // Offline replay has one image store and one process-wide
                // bindless table. The table owns exactly its null sampler.
                let canonical = consumers.images.what_if_sampler_count();
                queue.set_sampler_count(canonical.map(|count| count + usize::from(super::bindless::existing().is_some())));
            }
        }
        let mut spill = self.report_spill.as_deref().filter(|_| <D::WhatIf as allwhy::what_if::Policy>::ENABLED)
            .map(|path| crate::seal_audit::spill::Spill::create(path).map_err(|error| format!("report_spill_failed={error}")));
        let spill_error = spill.as_ref().and_then(|spill| spill.as_ref().err().cloned());
        let spill_in_use = spill.as_ref().is_some_and(|spill| spill.is_ok());
        // Keep the collector, final fence, image histories and census identical through this point.
        let mut allreasons_txt = if self.omit_all_reasons() {
            drop(collected);
            println!("frame {frame}: diagnostic replay, allreasons and allwhy omitted, no acceptance verdict");
            None
        } else {
            D::finish_spilled(collected, &mut self.allwhy, spill.as_mut().and_then(|spill| spill.as_mut().ok()))
        };
        // A spool that could not be made or written is a named line in the report, never a silent loss.
        let spill_error = spill_error.or_else(|| match spill.take() {
            Some(Ok(spill)) => spill.finish().err(),
            _ => None,
        });
        if let (Some(text), Some(error)) = (&mut allreasons_txt, &spill_error) {
            let _ = writeln!(text, "{error}");
        }
        let allreasons_spill = self.report_spill.clone().filter(|_| spill_in_use && spill_error.is_none());
        rec.discard_gpu_time();
        // What the device work wrote, and what the walk wrote into the host's memory.
        self.dirty = rec.take_dirty();
        self.dirty.union_with(&host.take_mirrored());
        // The writes the frame's refused and skipped commands may have made, for each surface's carry (`images.rs` `begin_frame`).
        let mut ranges = unrun.ranges.clone();
        ranges.union_with(&unrun.images);
        self.prev = seam::PrevWrites { unknown_writer: unrun.unknown > 0, ranges: Arc::new(ranges), surfaces: Arc::new(unrun.taint.images.keys().copied().collect()) };
        self.parts = Some(Parts { consumers, rec, arena });
        self.done += 1;
        let counts = hole_counts(&holes);
        let mut txt = String::new();
        let _ = writeln!(txt, "# native issue frame {frame} of {} flip {}", save.dir.file_name().and_then(|n| n.to_str()).unwrap_or(""), save.meta.flip[frame]);
        match display {
            Some(d) => {
                let _ = writeln!(txt, "# display {}x{} format word {:#x} at {:#x}", d.width, d.height, d.format, d.address);
            }
            None => {
                let _ = writeln!(txt, "# display: the save names none for this frame (no picture)");
            }
        }
        let _ = writeln!(txt, "# arena {} blocks in {} runs ({:.1} MiB), upload {:.0} ms; walk order: {}", stats.blocks, stats.runs, stats.bytes as f64 / 1048576.0, stats.upload_ms, queue_order(&ends));
        if !first {
            let _ = writeln!(txt, "# session: {} blocks ({:.1} MiB) sent to the device for this frame, the rest as the device held them", stats.uploaded_blocks, stats.uploaded_bytes as f64 / 1048576.0);
            if let Some(c) = &carry {
                let _ = writeln!(txt, "# session: {c}");
            }
        }
        for f in &fills {
            let _ = writeln!(txt, "# {f}");
        }
        let _ = writeln!(txt, "# draws {}: {}; dispatches {}: {}", draws.total(), tally_text(&draws), dispatches.total(), tally_text(&dispatches));
        // A run with bindless programs (`m1-store/bindless-*`) says what its table holds; any other run has no such line.
        if let Some(note) = super::bindless::note() {
            let _ = writeln!(txt, "# {note}");
        }
        if RUN_ALL {
            let _ = writeln!(txt, "# run-all: draws ran clean {}, ran tainted {}, refused {}; dispatches ran clean {}, ran tainted {}, refused {}", draws.done, draws.tainted, draws.refused(), dispatches.done, dispatches.tainted, dispatches.refused());
            let stood: Vec<String> = taint::stand_in_counts(&unrun.taint).iter().map(|(n, c)| format!("{n} {c}")).collect();
            let _ = writeln!(txt, "# run-all stand-ins (commands that used each): {}", if stood.is_empty() { "none".to_string() } else { stood.join(", ") });
        }
        let why: Vec<String> = unrun.why.iter().map(|(n, c)| format!("{n} {c}")).collect();
        let _ = writeln!(txt, "# unrun: {} commands with unknown ranges ({}; the first: {}); noted buffer ranges {}, image ranges {}", unrun.unknown, why.join(", "), unrun.first.unwrap_or("-"), unrun.ranges.len(), unrun.images.len());
        let _ = writeln!(txt, "# recorder: {submits} submits, {barriers} buffer barriers; whole issue {ms:.0} ms");
        let _ = writeln!(txt, "{}", report::SURVEY_LIMITS);
        let _ = writeln!(txt, "holes {}", holes.len());
        let mut also_of = also.iter().peekable();
        for (i, h) in holes.iter().enumerate() {
            match also_of.next_if(|(at, _)| *at == i) {
                Some((_, r)) => {
                    let _ = writeln!(txt, "{h}{} also: {}", r.first_text(), r.text());
                }
                None => {
                    let _ = writeln!(txt, "{h}");
                }
            }
        }
        let _ = writeln!(txt, "hole_names {}", counts.iter().map(|(n, c)| format!("{n}={c}")).collect::<Vec<_>>().join(" "));
        txt.push_str(&report::tables(&holes, &also));
        if RUN_ALL {
            let _ = writeln!(txt, "tainted {}", tainted_at.len());
            for (at, dispatch) in &tainted_at {
                let reasons: Vec<String> = unrun.taint.cmds.get(&at.cmd()).map(|v| v.iter().map(|r| r.text()).collect()).unwrap_or_default();
                let _ = writeln!(txt, "taint {} {:#x} q{} #{} {}", if *dispatch { "dispatch" } else { "draw" }, at.packet, at.queue, at.seq, reasons.join("; "));
            }
            txt.push_str(&taint::tables(&unrun.taint));
            // Every command still refused under `--run-all`, with the verdict and the hole it named.
            let _ = writeln!(txt, "refused_commands {}", refused_at.len());
            for (at, dispatch, verdict, hole) in &refused_at {
                let _ = writeln!(txt, "refused {} {:#x} q{} #{} {} {}", if *dispatch { "dispatch" } else { "draw" }, at.packet, at.queue, at.seq, verdict, hole);
            }
        }
        let areas: Vec<Area> = holes.iter().filter_map(|h| h.area).collect();
        let holes_png = display.map(|d| crate::gpu::png::encode(d.width, d.height, &offscreen::holes_picture(d.width, d.height, d.address, &areas)));
        let native_png = display.zip(picture).map(|(d, rgba)| crate::gpu::png::encode(d.width, d.height, &rgba));
        crate::info!("NFRAME SUBMITS_PER_FRAME frame={frame} vk_submits={} submits_per_frame={}", submits - submits_before, submits - submits_before);
        // Named refusals and counters have separate tables. A counter may share a refusal's name.
        let named: Vec<String> = counts.iter().map(|(n, c)| format!("{n} {c}")).collect();
        let census_only = census_rows(&noted);
        let census_holes = serde_json::to_string(&counts).expect("hole names and integer counts serialize to JSON");
        let summary = format!("native issue: {} holes ({}), {} draws and {} dispatches", holes.len(), named.join(", "), draws.total(), dispatches.total());
        // The display pixels that depend on tainted or refused work: a buffer no recorded command wrote is all of them.
        let taint_map = display.map(|d| if display_written { unrun.taint.map(d.address, d.width, d.height) } else { vec![1u8; d.width as usize * d.height as usize] });
        Ok(IssueRun { holes, holes_txt: txt, allreasons_txt, allreasons_spill, census_holes, census_only, cover_census, pixel_census, native_png, rgb10_readback, holes_png, summary, draws, dispatches, taint_map, display_written, dumped, gpu_time })
    }
}

fn count_line<K: std::fmt::Display>(rows: impl IntoIterator<Item = (K, u64)>) -> String {
    rows.into_iter().map(|(name, count)| format!("{name}={count}")).collect::<Vec<_>>().join(" ")
}

fn census_rows(noted: &[(&str, u64)]) -> String {
    let mut out = String::new();
    for (name, count) in noted {
        let _ = writeln!(out, "census_only {name} {count}");
    }
    out
}

#[test]
fn the_table_census_uses_typed_rows_including_zero_counts() {
    let rows = super::compute::TableExtentCounts::default().rows().collect::<Vec<_>>();
    assert_eq!(census_rows(&rows), concat!(
        "census_only image_table_extent_descriptor 0
",
        "census_only image_table_extent_resource 0
",
        "census_only image_table_extent_shader 0
",
        "census_only image_table_extent_refused 0
",
    ));
    assert_eq!(census_rows(&[]), "");
}

fn queue_order(ends: &[QueueEnd]) -> String {
    ends.iter().map(|e| e.name.clone()).collect::<Vec<_>>().join(" ")
}

fn tally_text(t: &sched::Tally) -> String {
    let mut parts = Vec::new();
    if t.done > 0 {
        parts.push(format!("done {}", t.done));
    }
    for (n, c) in &t.skipped {
        parts.push(format!("{n} {c}"));
    }
    if parts.is_empty() { "none".to_string() } else { parts.join(", ") }
}
