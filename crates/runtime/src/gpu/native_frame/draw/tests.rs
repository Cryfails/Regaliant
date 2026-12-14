//! Tests of the draw lane: fakes of the seam's traits, of the device and of the stage preparation.
//! Nothing here runs on a card.

use super::*;
use crate::gpu::native_frame::resource;
use crate::gpu::desc::{Tsharp, Vsharp};
use crate::gpu::native_frame::compute::{ComputeId, ComputeStore, CsBinding, CsProgram, NoComputeStore, refusal as cs_refusal};
use crate::gpu::native_frame::images::Must;
use crate::gpu::native_frame::issue::seam::fakes::{HoleList, OneRun};
use crate::gpu::native_frame::issue::seam::{self, HoleSink, Io, Recorder, ShaderStore, Unrun, hole};
use crate::gpu::native_frame::regs::Space;
use crate::gpu::native_frame::drawstate as ds;
use ash::vk::Handle;
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

mod parity;
mod color_cover_lane;
#[path = "../issue/allwhy/what_if/wifdraw/witness_survey.rs"]
pub(in crate::gpu::native_frame) mod witness_survey;
#[path = "../issue/allwhy/what_if/wifdraw/witness_draw.rs"]
pub(in crate::gpu::native_frame) mod witness_draw;
#[path = "witness_fixdrawsa.rs"]
pub(crate) mod witness_fixdrawsa;
#[path = "witness_fixm3b3.rs"]
pub(crate) mod witness_fixm3b3;
#[path = "covunk_tests.rs"]
mod covunk_tests;

type Log = Rc<RefCell<Vec<String>>>;

thread_local! {
    /// What the fake store answers a draw's PRT fault question (`ImageStore::prt_fault_pieces`), what it was asked, and the states the fake device was given.
    static FAULT_CUT: RefCell<Result<Option<crate::gpu::native_frame::images::PrtFaultCut>, &'static str>> = const { RefCell::new(Ok(None)) };
    static FAULT_ASKS: RefCell<Vec<crate::gpu::native_frame::images::PrtFaultAsk>> = const { RefCell::new(Vec::new()) };
    /// What `ImageStore::prt_fault_scratch_plan` answers (covdbz6), and what it was asked.
    static FAULT_SCRATCH: RefCell<Result<Option<crate::gpu::native_frame::images::PrtScratchPlan>, &'static str>> = const { RefCell::new(Ok(None)) };
    static SCRATCH_ASKS: RefCell<Vec<crate::gpu::native_frame::images::PrtScratchAsk>> = const { RefCell::new(Vec::new()) };
    static STATES: RefCell<Vec<EmitState>> = const { RefCell::new(Vec::new()) };
    /// The sample-locations ledger calls the fake recorder was given (covdbz7 R4), in order.
    static LOCS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

// ---------------------------------------------------------------------------------------------
// Fakes
// ---------------------------------------------------------------------------------------------

/// A device that writes down what it is asked.
struct FakeDev {
    log: Log,
    passes: Rc<RefCell<Vec<PassViews>>>,
    uploads: Rc<RefCell<Vec<Vec<u32>>>>,
    image_table_jobs: Rc<RefCell<Vec<Job>>>,
    storage_align: u64,
    nulls: Rc<Cell<(bool, bool)>>,
    /// (the multi-draw limit, drawIndirectFirstInstance) the device reports.
    indirect: Rc<Cell<(u32, bool)>>,
    /// The next free byte of the fake indirect ring, and whether the device has drawIndirectCount.
    args_at: u64,
    count_feature: Rc<Cell<bool>>,
    sized_index: Rc<Cell<bool>>,
    null_descriptor: Rc<Cell<bool>>,
    /// The device's (primitiveTopologyListRestart, VK_EXT_depth_bias_control FLOAT, largePoints), all off in the made-up report of a plain device.
    features: Rc<Cell<[bool; 3]>>,
    /// Whether a resolve would join the open batch (record no dispatch, so it may be inside a rendering instance).
    joins: Rc<Cell<bool>>,
    /// The device's maxFramebufferWidth and maxFramebufferHeight.
    max_fb: Rc<Cell<(u32, u32)>>,
    /// `DrawDevice::rendering_open`: whether the instance the device began is still open (a live engine ends one from outside the lane).
    open: Rc<Cell<bool>>,
    pixel_interlock: Rc<Cell<bool>>,
    /// What `DrawDevice::draw_start` answers.
    start: Rc<Cell<Option<&'static str>>>,
    msaa: Rc<Cell<Option<Capabilities>>>,
}

impl DrawDevice for FakeDev {
    fn pixel_interlock(&self) -> bool {
        self.pixel_interlock.get()
    }
    fn rendering_open(&self, _cb: vk::CommandBuffer) -> bool {
        self.open.get()
    }
    fn draw_start(&mut self) -> Result<(), &'static str> {
        match self.start.get() {
            Some(n) => Err(n),
            None => Ok(()),
        }
    }
    fn null_descriptors(&self) -> bool {
        self.null_descriptor.get() && self.nulls.get().0
    }
    fn null_storage(&self) -> bool {
        self.nulls.get().1
    }
    fn has_draw_indirect_count(&self) -> bool {
        self.count_feature.get()
    }
    fn resolve_joins(&self, _cb: vk::CommandBuffer, _stamp: super::super::resolve::Stamp, _jobs: usize, _ring: u64, _runs: &super::super::issue::arena::DeviceRuns, _uses: bool) -> bool {
        self.joins.get()
    }
    fn args_alloc(&mut self, bytes: u64) -> Result<(vk::Buffer, u64, u64), &'static str> {
        let at = self.args_at.next_multiple_of(16);
        self.args_at = at + bytes;
        Ok((vk::Buffer::from_raw(700), at, 0x7000_0000 + at))
    }
    fn address_of(&mut self, buffer: vk::Buffer) -> Result<u64, &'static str> {
        Ok(self.buffer_address(buffer))
    }
    fn buffer_address(&self, buffer: vk::Buffer) -> u64 {
        0x1000_0000 * (buffer.as_raw() + 1)
    }
    fn image_table_slots(&mut self, binding: u32, classed: Option<[u32; 3]>, entries: &[super::super::bindless::TableEntry]) -> Result<(Vec<u32>, Vec<(u32, String, u64)>), &'static str> {
        use super::super::bindless::{Slot, table_block_classed, table_block_with};
        let slot = &mut |view: vk::ImageView, _layout, binding, _key| Ok(Slot { binding, index: view.as_raw() as u32 });
        Ok(match classed {
            Some(classes) => table_block_classed(&classes, entries, slot),
            None => table_block_with(binding, entries, slot),
        })
    }
    fn table_sampler_slot(&mut self, binding: u32, sampler: vk::Sampler, _key: super::super::bindless::Key) -> Result<u32, &'static str> {
        assert_eq!(binding, tr::BINDLESS_SAMPLERS);
        Ok(sampler.as_raw() as u32 - 7000)
    }
    fn zero_page(&mut self) -> Result<u64, &'static str> {
        Ok(0x0F00_0000)
    }
    fn draw_indexed_indirect_count(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count_buffer: vk::Buffer, count_offset: u64, max: u32, stride: u32) {
        self.log.borrow_mut().push(format!("draw_indexed_indirect_count cb{} {} {offset:#x} {} {count_offset:#x} {max} {stride}", cb.as_raw(), buffer.as_raw(), count_buffer.as_raw()));
    }
    fn draw_indirect_count(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count_buffer: vk::Buffer, count_offset: u64, max: u32, stride: u32) {
        self.log.borrow_mut().push(format!("draw_indirect_count cb{} {} {offset:#x} {} {count_offset:#x} {max} {stride}", cb.as_raw(), buffer.as_raw(), count_buffer.as_raw()));
    }
    fn max_framebuffer(&self) -> (u32, u32) {
        self.max_fb.get()
    }
    fn caps(&self) -> Capabilities {
        let [list_restart, depth_bias_float, large_points] = self.features.get();
        Capabilities { list_restart, depth_bias_float, large_points, depth_clamp: true, depth_clip: true, depth_bounds: true, depth_bias_clamp: true, point_size_range: [1.0, 2047.5], max_indirect_count: self.indirect.get().0, draw_indirect_first_instance: self.indirect.get().1, ..self.msaa.get().unwrap_or_default() }
    }
    fn min_storage_alignment(&self) -> u64 {
        self.storage_align
    }
    fn min_uniform_alignment(&self) -> u64 {
        64
    }
    fn upload(&mut self, words: &[u32], _align: u64) -> Result<BufRef, &'static str> {
        self.uploads.borrow_mut().push(words.to_vec());
        let n = self.uploads.borrow().len() as u64;
        Ok(BufRef { buffer: vk::Buffer::from_raw(900 + n), offset: 0, len: 4 * words.len() as u64 })
    }
    fn upload_resolved(&mut self, _cb: vk::CommandBuffer, words: &[u32], align: u64) -> Result<BufRef, &'static str> {
        self.upload(words, align)
    }
    fn resolve_loads(&mut self, _cb: vk::CommandBuffer, jobs: &[Job], _stamp: super::super::resolve::Stamp, _at: &At, _ring: u64, _runs: &super::super::issue::arena::DeviceRuns, _uses: bool) -> Result<bool, &'static str> {
        let blocks = jobs.iter().map(|j| j.block.0.as_raw()).collect::<Vec<_>>();
        self.log.borrow_mut().push(format!("resolve {blocks:?}"));
        for j in jobs {
            if j.flags & rdna::kernels::JOB_FLAG_TABLE_ENTRY != 0 {
                self.image_table_jobs.borrow_mut().push(j.clone());
            }
            match &j.args {
                Some(a) => {
                    // (The ids form carries the draw's index count in its first limit.)
                    let ids = if a.form == rdna::kernels::ARGS_FORM_IDS { format!(" ids_index_count={}", a.limits[0]) }
                        else if a.form == rdna::kernels::ARGS_FORM_INDEX { format!(" index_limits={:?}", a.limits) } else { String::new() };
                    // (A job that adds the draw's vertex offset to its records, and one that closes a line loop, say so: the other jobs print as before.)
                    let add = if a.flags & rdna::kernels::ARGS_ADD_VERTEX != 0 { format!(" add={}", a.limits[1] as i32) } else { String::new() };
                    let close = if a.flags & rdna::kernels::ARGS_CLOSE_LOOP != 0 { format!(" close_index={:#x} width {}", u64::from(a.local[0]) | u64::from(a.local[1]) << 32, a.local[2]) } else { String::new() };
                    self.log.borrow_mut().push(format!("job Args form={} count={} flags={} src_stride={} index_elems={} guest={:#x} count_src={:#x} dst={}+{:#x}{ids}{add}{close}", a.form, a.count, a.flags, a.src_stride, a.index_elems, a.guest, a.count_src, j.block.0.as_raw(), j.block.1))
                }
                None => self.log.borrow_mut().push(format!("job {:?} out={} expect={}", j.kind, j.out, j.expect)),
            }
        }
        Ok(true)
    }
    fn resolve_second_phase(&mut self, cb: vk::CommandBuffer, jobs: &[Job], stamp: super::super::resolve::Stamp, at: &At, ring: u64, runs: &super::super::issue::arena::DeviceRuns, uses: bool) -> Result<bool, &'static str> {
        self.log.borrow_mut().push("resolve_second_phase".to_string());
        self.resolve_loads(cb, jobs, stamp, at, ring, runs, uses)
    }
    fn reserve(&mut self, dwords: usize, _align: u64) -> Result<BufRef, &'static str> {
        self.log.borrow_mut().push(format!("reserve {dwords}"));
        self.uploads.borrow_mut().push(Vec::new());
        let n = self.uploads.borrow().len() as u64;
        Ok(BufRef { buffer: vk::Buffer::from_raw(900 + n), offset: 0, len: 4 * dwords as u64 })
    }
    fn fill(&mut self, at: BufRef, words: &[u32]) {
        self.log.borrow_mut().push(format!("fill {}", at.buffer.as_raw()));
        self.uploads.borrow_mut()[(at.buffer.as_raw() - 901) as usize] = words.to_vec();
    }
    fn begin_rendering(&mut self, cb: vk::CommandBuffer, v: &PassViews) {
        self.passes.borrow_mut().push(v.clone());
        let colors: Vec<String> = v.colors.iter().map(|c| c.map_or("-".into(), |(view, _)| view.as_raw().to_string())).collect();
        let ro = match v.depth_form {
            DepthForm::Attachment => "",
            DepthForm::ReadOnly => " read_only",
            DepthForm::StencilWritable => " stencil_writable",
            DepthForm::DepthWritable => " depth_writable",
            DepthForm::General => " general",
            DepthForm::LoopOptimal => " loop_optimal",
        };
        let layers = if v.layers > 1 { format!(" layers {}", v.layers) } else { String::new() };
        self.log.borrow_mut().push(format!("begin cb{} {}x{} colors[{}] depth {:?}{ro}{layers}", cb.as_raw(), v.area.2 - v.area.0, v.area.3 - v.area.1, colors.join(","), v.depth.map(|d| d.0.as_raw())));
    }
    fn end_rendering(&mut self, cb: vk::CommandBuffer) {
        self.log.borrow_mut().push(format!("end cb{}", cb.as_raw()));
    }
    fn fault_window_fill(&mut self, cb: vk::CommandBuffer, fills: &[(bool, [u32; 4])], layers: u32) {
        self.log.borrow_mut().push(format!("fault_fill cb{} {fills:?} layers {layers}", cb.as_raw()));
    }
    fn fault_window_restore(&mut self, cb: vk::CommandBuffer, fills: &[(bool, [u32; 4])], layers: u32) {
        self.log.borrow_mut().push(format!("fault_restore cb{} {fills:?} layers {layers}", cb.as_raw()));
    }
    fn ds_copy(&mut self, cb: vk::CommandBuffer, src: vk::Image, dst: vk::Image, copies: &[DsCopy]) {
        let regions: Vec<String> = copies.iter().map(|c| if c.mip == 0 { format!("{:?} layer {} {:?}", c.aspect, c.layer, c.rect) } else { format!("{:?} layer {} mip {} {:?}", c.aspect, c.layer, c.mip, c.rect) }).collect();
        self.log.borrow_mut().push(format!("ds_copy cb{} {} -> {} [{}]", cb.as_raw(), src.as_raw(), dst.as_raw(), regions.join("; ")));
    }
    fn fault_clear_values(&mut self, cb: vk::CommandBuffer, stencil: bool, depth: f32, stencil_value: u32, rects: &[(u32, [u32; 4])]) {
        self.log.borrow_mut().push(format!("fault_values cb{} {} {} {rects:?}", cb.as_raw(), if stencil { "stencil" } else { "depth" }, if stencil { stencil_value as f32 } else { depth }));
    }
    fn set_state(&mut self, cb: vk::CommandBuffer, old: Option<&EmitState>, new: &EmitState) {
        STATES.with(|s| s.borrow_mut().push(new.clone()));
        let bias = new.depth_bias.map(f32::from_bits);
        self.log.borrow_mut().push(format!("state cb{} old {} colors {} cull {:?} bias {} {:?} polygon {:?}", cb.as_raw(), old.is_some(), new.color_count, new.cull, new.depth_bias_enable, bias, new.polygon_mode));
        // (The attachment feedback loop's mask, of a device that offers it: what `State::visit` would record when it changes.)
        if self.caps().attachment_feedback_loop {
            self.log.borrow_mut().push(format!("feedback_mask cb{} {:?}", cb.as_raw(), new.feedback));
        }
    }
    fn bind_shaders(&mut self, _cb: vk::CommandBuffer, vertex: vk::ShaderEXT, pixel: Option<vk::ShaderEXT>, geometry: vk::ShaderEXT) {
        if geometry != vk::ShaderEXT::null() {
            self.log.borrow_mut().push(format!("shaders {} {:?} geometry {}", vertex.as_raw(), pixel.map(|p| p.as_raw()), geometry.as_raw()));
            return;
        }
        self.log.borrow_mut().push(format!("shaders {} {:?}", vertex.as_raw(), pixel.map(|p| p.as_raw())));
    }
    fn bind_mesh_shaders(&mut self, _cb: vk::CommandBuffer, mesh: vk::ShaderEXT, pixel: Option<vk::ShaderEXT>) {
        self.log.borrow_mut().push(format!("mesh_shaders {} {:?}", mesh.as_raw(), pixel.map(|p| p.as_raw())));
    }
    fn draw_mesh(&mut self, cb: vk::CommandBuffer, groups: u32, instances: u32) {
        self.log.borrow_mut().push(format!("draw_mesh cb{} {groups} x{instances}", cb.as_raw()));
    }
    fn push_descriptors(&mut self, _cb: vk::CommandBuffer, _layout: vk::PipelineLayout, writes: &[DescWrite]) {
        self.log.borrow_mut().push(format!("desc {writes:?}"));
    }
    fn bind_set(&mut self, _cb: vk::CommandBuffer, _layout: vk::PipelineLayout, set_layout: vk::DescriptorSetLayout, at: u32, writes: &[DescWrite]) -> Result<(), &'static str> {
        self.log.borrow_mut().push(format!("set {} {at} {writes:?}", set_layout.as_raw()));
        Ok(())
    }
    fn push_sgpr_bases(&mut self, _cb: vk::CommandBuffer, _layout: vk::PipelineLayout, bases: [u32; 2]) {
        self.log.borrow_mut().push(format!("sgpr_pc {bases:?}"));
    }
    fn set_attachment_locations(&mut self, _cb: vk::CommandBuffer, locations: &[u32]) {
        self.log.borrow_mut().push(format!("locations {locations:?}"));
    }
    fn draw(&mut self, cb: vk::CommandBuffer, vertices: u32, instances: u32) {
        let x = if instances == 1 { String::new() } else { format!(" x{instances}") };
        self.log.borrow_mut().push(format!("draw cb{} {vertices}{x}", cb.as_raw()));
    }
    fn sized_index_binding(&self) -> bool { self.sized_index.get() }

    fn bind_index(&mut self, cb: vk::CommandBuffer, range: BufRef, ty: vk::IndexType) {
        self.log.borrow_mut().push(format!("bind_index cb{} {} {:#x} {ty:?} size {}", cb.as_raw(), range.buffer.as_raw(), range.offset, range.len));
    }
    fn draw_indexed(&mut self, cb: vk::CommandBuffer, count: u32, instances: u32) {
        let x = if instances == 1 { String::new() } else { format!(" x{instances}") };
        self.log.borrow_mut().push(format!("draw_indexed cb{} {count}{x}", cb.as_raw()));
    }
    fn draw_offset(&mut self, cb: vk::CommandBuffer, indexed: bool, count: u32, instances: u32, first_instance: u32, vertex_offset: i32) {
        let x = if instances == 1 { String::new() } else { format!(" x{instances}") };
        let f = if first_instance == 0 { String::new() } else { format!(" first{first_instance}") };
        self.log.borrow_mut().push(format!("draw_offset cb{} {} {count}{x}{f} offset {vertex_offset}", cb.as_raw(), if indexed { "indexed" } else { "auto" }));
    }
    fn draw_indexed_indirect(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count: u32, stride: u32) {
        self.log.borrow_mut().push(format!("draw_indexed_indirect cb{} {} {offset:#x} {count} {stride}", cb.as_raw(), buffer.as_raw()));
    }
    fn draw_indirect(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count: u32, stride: u32) {
        self.log.borrow_mut().push(format!("draw_indirect cb{} {} {offset:#x} {count} {stride}", cb.as_raw(), buffer.as_raw()));
    }
    #[cfg(feature = "loop-watchdog")]
    fn watchdog(&mut self) -> Result<vk::Buffer, &'static str> {
        Ok(vk::Buffer::from_raw(777))
    }
}

/// Stages scripted by the test.
struct FakeStages(Rc<RefCell<Option<Result<(StageIo, Option<StageIo>), &'static str>>>>, Rc<Cell<Instance>>);

thread_local! {
    /// How many times the lane asked for the stages with their cover proof (`Stages::prepare_depth_cover`).
    static COVER_PREPARED: Cell<u32> = const { Cell::new(0) };
    /// What `Stages::code_only` answers (None: the trait's default, a refusal).
    static CODE_ONLY: RefCell<Option<Result<Vec<CodeStore>, &'static str>>> = const { RefCell::new(None) };
}

impl Stages for FakeStages {
    fn code_only(&mut self, _regs: &Regs, _mem: &StageMem<'_>) -> Result<Vec<CodeStore>, CodeRefusal> {
        CODE_ONLY.with(|c| c.borrow().clone()).unwrap_or(Err("draw_stages_unprepared")).map_err(CodeRefusal::from)
    }
    fn prepare_depth_cover(&mut self, regs: &Regs, mem: &StageMem<'_>) -> Result<StagePair, &'static str> {
        COVER_PREPARED.with(|c| c.set(c.get() + 1));
        self.prepare(regs, mem)
    }
    fn prepare(&mut self, _regs: &Regs, _mem: &StageMem<'_>) -> Result<StagePair, &'static str> {
        match self.0.borrow().clone().expect("a stage script") {
            Ok((vertex, pixel)) => Ok(StagePair { vertex, pixel, instance: self.1.get(), header: None, slot_check: None, key: None, key_indirect: None, key_rt: None, key_rt_indirect: None, deferred: None, presence: u32::MAX, pixel_off: None, copy: false }),
            Err(e) => Err(e),
        }
    }
}

/// A recorder whose command buffer the test can change, noting every use.
struct Rec {
    cb: Rc<RefCell<u64>>,
    /// `Recorder::recording`: another number each time a batch's command buffer is begun again.
    recording: Rc<Cell<u64>>,
    /// The next this many image uses close the batch (another command buffer, another recording), as another queue's image wait does.
    splits: Rc<Cell<u32>>,
    log: Log,
    /// The uses declared since the last `cmd()`: a split carries them into the new batch (as `SpineRecorder::carry` does).
    pending: Vec<String>,
    /// What `would_barrier` answers.
    barrier: Rc<Cell<bool>>,
    /// What a read back returns (the bytes from its start; the rest 0); None: the read back fails.
    readback: Option<Vec<u8>>,
    depth: super::super::issue::barrier::DepthLocations,
    unavailable_image: Option<vk::Image>,
    refused_image_use: bool,
    invalidate_load: Option<Rc<Cell<bool>>>,
    writers: allwhy::writer_log::WriterFences,
    writer_calls: Cell<u32>,
    no_draw: Option<Vec<(At, resource::NoDraw)>>,
}

impl Recorder for Rec {
    fn write_claims(&mut self) -> Result<&mut dyn resource::WriteClaims, &'static str> {
        if self.no_draw.is_some() { Ok(self) } else { Err("resource_write_claims_unavailable") }
    }

    fn writer_log(&self) -> Option<&allwhy::writer_log::WriterFences> {
        use allwhy::writer_log::WriterFence;
        self.writer_calls.set(self.writer_calls.get() + 1);
        self.writers.writer_log()
    }

    fn failed(&self) -> Option<&'static str> {
        self.refused_image_use.then_some("fixture_image_use_unavailable")
    }

    fn cmd(&mut self) -> vk::CommandBuffer {
        self.pending.clear();
        vk::CommandBuffer::from_raw(*self.cb.borrow())
    }
    fn buffer_use(&mut self, b: BufRef, u: Use) {
        let line = format!("use buffer {:#x}+{:#x} {u:?}", b.offset, b.len);
        self.log.borrow_mut().push(line.clone());
        self.pending.push(line);
    }
    fn would_barrier(&self, _b: BufRef, _u: Use) -> bool {
        self.barrier.get()
    }
    fn recording(&self) -> u64 {
        self.recording.get()
    }
    fn image_use(&mut self, image: vk::Image, _aspect: vk::ImageAspectFlags, u: Use) {
        self.refused_image_use |= self.unavailable_image == Some(image);
        if let Some(invalidate) = &self.invalidate_load { invalidate.set(true); }
        if self.splits.get() > 0 {
            self.splits.set(self.splits.get() - 1);
            *self.cb.borrow_mut() += 10;
            self.recording.set(self.recording.get() + 1);
            self.log.borrow_mut().push("batch closed".into());
            // (The recorder declares the command's earlier uses again in the new batch, before this one.)
            for l in self.pending.clone() {
                self.log.borrow_mut().push(l);
            }
        }
        let line = format!("use image {} {u:?}", image.as_raw());
        self.log.borrow_mut().push(line.clone());
        self.pending.push(line);
    }
    fn image_uses(&mut self, uses: &[ImageUse]) {
        for &ImageUse { image, aspect, usage, intent } in uses {
            self.image_use(image, aspect, usage);
            // (A colour attachment held in GENERAL because the draw also samples the image on other cells; no other use is noted.)
            if matches!(intent, super::super::issue::barrier::ImageIntent::ColorAttachment { general: true, .. }) {
                self.log.borrow_mut().push(format!("shared image {}", image.as_raw()));
            }
            // (A depth attachment held in GENERAL because the draw also samples other levels or layers of the image.)
            if matches!(intent, super::super::issue::barrier::ImageIntent::DepthGeneral) {
                self.log.borrow_mut().push(format!("depth general image {}", image.as_raw()));
            }
            // (The attachments held in the feedback loop layout of a device without `unifiedImageLayouts`.)
            if matches!(intent, super::super::issue::barrier::ImageIntent::ColorLoopOptimal { .. }) {
                self.log.borrow_mut().push(format!("loop image {}", image.as_raw()));
            }
            if matches!(intent, super::super::issue::barrier::ImageIntent::DepthLoopOptimal) {
                self.log.borrow_mut().push(format!("depth loop image {}", image.as_raw()));
            }
        }
    }
    fn depth_pattern_check(&self, image: vk::Image, range: Subresources, pattern: DepthPattern, evidence: ClearEvidence) -> Result<Option<f32>, &'static str> {
        self.depth.check(image, range, pattern, evidence)
    }
    fn depth_image_created(&mut self, image: vk::Image, range: Subresources, compatible: bool, initial: Option<DepthPattern>) {
        LOCS.with(|l| l.borrow_mut().push(format!("created {} {range:?} compatible {compatible} initial {}", image.as_raw(), initial.is_some())));
    }
    fn depth_image_copied(&mut self, src: vk::Image, dst: vk::Image, range: Subresources) {
        LOCS.with(|l| l.borrow_mut().push(format!("copied {} -> {} {range:?}", src.as_raw(), dst.as_raw())));
    }
    fn depth_image_rendered(&mut self, image: vk::Image, range: Subresources, _pattern: DepthPattern, written: vk::ImageAspectFlags) {
        LOCS.with(|l| l.borrow_mut().push(format!("rendered {} {range:?} {written:?}", image.as_raw())));
    }
    fn cp_write(&mut self, _dst: BufRef, _words: &[u32]) -> Result<(), &'static str> {
        Ok(())
    }
    fn cp_copy(&mut self, _src: BufRef, _dst: BufRef) -> Result<(), &'static str> {
        Ok(())
    }
    fn cp_fill(&mut self, dst: BufRef, value: u32) -> Result<(), &'static str> {
        self.log.borrow_mut().push(format!("fill buffer {} {:#x}+{:#x} {value}", dst.buffer.as_raw(), dst.offset, dst.len));
        Ok(())
    }
    fn read_back(&mut self, _src: BufRef, out: &mut [u8]) -> Result<(), &'static str> {
        let bytes = self.readback.as_ref().ok_or("no_device")?;
        let n = bytes.len().min(out.len());
        out[..n].copy_from_slice(&bytes[..n]);
        Ok(())
    }
}

impl resource::WriteClaims for Rec {
    fn operation(&self, at: At, ordinal: u32) -> Result<resource::Operation, &'static str> {
        let recording = self.recording.get();
        Ok(resource::Operation {
            at,
            ordinal,
            batch: resource::Batch { timeline: resource::Timeline::Queue(at.queue as usize), value: recording },
            recording,
        })
    }

    fn declare(&mut self, _: resource::WriteDeclaration, _: &resource::BindingProof) -> Result<resource::Claim, &'static str> {
        Err("fixture_draw_claim_unexpected")
    }

    fn reserve(&mut self, _: resource::Claim, _: vk::CommandBuffer, _: &[resource::Backing]) -> Result<(), &'static str> {
        Err("fixture_draw_reserve_unexpected")
    }

    fn carry(&mut self, _: resource::Claim, _: resource::Operation, _: &resource::BindingProof) -> Result<resource::Claim, &'static str> {
        Err("fixture_draw_carry_unexpected")
    }

    fn recorded(&mut self, _: resource::Claim, _: vk::CommandBuffer, _: &[resource::Store], _: &mut Vec<resource::RecordedWrite>) -> Result<(), &'static str> {
        Err("fixture_draw_store_unexpected")
    }

    fn cancel(&mut self, _: resource::Claim) -> Result<(), &'static str> {
        Err("fixture_draw_cancel_unexpected")
    }

    fn no_draw(&mut self, at: At, proof: resource::NoDraw) -> Result<(), &'static str> {
        proof.validate(at)?;
        self.no_draw.as_mut().unwrap().push((at, proof));
        Ok(())
    }
}

/// The arena over one run that notes every CPU read and can name ranges a shader wrote (its CPU read is refused).
struct Spy {
    inner: OneRun,
    reads: RefCell<Vec<GuestRange>>,
    gpu_written: Vec<GuestRange>,
    /// The content stamp, and the (address, stamp) of each rewrite after it was first taken.
    stamp: Cell<u64>,
    rewrites: RefCell<Vec<(u64, u64)>>,
    /// The save's versions of CPU-rewritten pages; with some, the frame's submissions are numbered by their `At::submit`.
    vers: Vec<super::super::savefmt::CpuVer>,
}

impl seam::Arena for Spy {
    fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
        self.inner.locate(r)
    }
    fn buffer_ends_at(&self, r: GuestRange, placed: BufRef) -> bool {
        placed.offset.checked_add(r.len) == Some(self.inner.bytes.len() as u64)
    }
    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.reads.borrow_mut().push(r);
        if self.gpu_written.iter().any(|w| w.base < r.base + r.len && r.base < w.base + w.len) {
            return Err(cs_refusal::DESC_GPU_WRITTEN_LOAD);
        }
        self.inner.read(r, out)
    }
    fn what_if_byte(&self, addr: u64) -> Option<u8> {
        self.inner.bytes.get(usize::try_from(addr.checked_sub(self.inner.base)?).ok()?).copied()
    }
    fn what_if_word(&self, addr: u64) -> Option<u32> {
        let offset = usize::try_from(addr.checked_sub(self.inner.base)?).ok()?;
        let bytes = self.inner.bytes.get(offset..offset.checked_add(4)?)?;
        Some(u32::from_le_bytes(bytes.try_into().ok()?))
    }
    fn what_if_next_span(&self, start: u64, end: u64) -> Option<(u64, u64)> {
        let lo = self.inner.base.max(start);
        let hi = (self.inner.base + self.inner.bytes.len() as u64).min(end);
        (lo < hi).then_some((lo, hi))
    }
    fn read_stand_in(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.reads.borrow_mut().push(r);
        self.inner.read(r, out)
    }
    fn save_hole(&self, r: GuestRange) -> Option<&str> {
        self.inner.save_hole(r)
    }
    fn save_hole_besides(&self, r: GuestRange, kind: &str) -> Option<&str> {
        self.inner.save_holes.iter().find(|(h, n)| n != kind && h.base < r.base + r.len && r.base < h.base + h.len).map(|(_, n)| n.as_str())
    }
    fn submission(&self, _queue: u32, submit: u64) -> Option<u32> {
        (!self.vers.is_empty()).then_some(submit as u32)
    }
    fn cpu_word(&self, sub: u32, addr: u64) -> Option<u32> {
        super::super::issue::arena::cpu_word_of(&self.vers, sub, addr)
    }
    fn cpu_page(&self, sub: u32, page: u64) -> Option<(u32, &[u8])> {
        super::super::issue::arena::cpu_page_of(&self.vers, sub, page)
    }
    fn device_runs(&self) -> Option<super::super::issue::arena::DeviceRuns> {
        use super::super::issue::arena::{DevRun, DeviceRuns};
        let run = DevRun { start: self.inner.base, end: self.inner.base + self.inner.bytes.len() as u64, dev: 0x20_0000 };
        Some(DeviceRuns { version: self.stamp.get(), runs: Arc::new(vec![run]) })
    }
    fn content_stamp(&self) -> Option<u64> {
        Some(self.stamp.get())
    }
    fn unchanged_since(&self, ranges: &[(u64, u64)], stamp: u64) -> bool {
        !self.rewrites.borrow().iter().any(|(a, at)| *at > stamp && ranges.iter().any(|(s, n)| a >= s && *a < s + n))
    }
}

/// Surfaces named by their base: image and view are the base's low bits.
struct Imgs {
    log: Log,
    /// Textures that fail by this name.
    fail_texture: Option<&'static str>,
    /// The strict copy cannot obtain the target plane, but the stand-in can use the arena.
    fail_pre_draw_copy: Option<&'static str>,
    /// The stand-in names to pass back to the draw's taint book.
    stand_ins: Vec<(String, u64)>,
    /// T# words 0 whose texture is a depth image (its depth plane, as the store's view of a depth target).
    depth_words: Vec<u32>,
    /// T# words 0 whose texture is the stencil plane of a depth and stencil image.
    stencil_words: Vec<u32>,
    /// What the lane told the store about writes: ("written" | "refused", base).
    writes: Vec<(&'static str, u64)>,
    /// What the lane told the store a write proved (`mark_written_cover`): (base, the layers, the proof).
    covers: Vec<(u64, (u32, u32), crate::gpu::native_frame::images::Must)>,
    /// The colour slots the lane told the store a recorded draw wrote the DCC words of (`ImageStore::target_meta_written`).
    metas: Vec<u32>,
    initialized: Vec<(u64, (u32, u32), crate::gpu::native_frame::images::Must)>,
    /// The frame-start holes of targets: (base, name).
    start: Vec<(u64, &'static str)>,
    /// Surfaces whose contents nothing proved: (base, the refusal name).
    unproven: Vec<(u64, &'static str)>,
    /// The image uses the lane's group resolve asked for while it watched (`ImageStore::refill_watch_begin`).
    watch: Option<Vec<seam::RefillUse>>,
    /// T# words 0 and target bases whose cells a write left owed a refill: the next resolve of one serves it (logged as `refill`).
    owed_words: Vec<u32>,
    owed_targets: Vec<u64>,
    /// A write left a cell owed in the view of a slot of the bindless table (a descriptor a shader wrote names the image): the next resolve with
    /// such a descriptor serves it (logged as `refill slots`); `fail_slots`: it cannot be given, by this name.
    owed_slots: bool,
    fail_slots: Option<&'static str>,
    /// The buffers the draw told the store it bound by an arena run (`ImageStore::note_arena_runs`).
    arena_runs: u32,
    /// The lowest base at or above the draw's buffer bases of memory that holds a GPU image (`ImageStore::guest_cut`).
    cut: Option<u64>,
    sampler_caps: Option<crate::gpu::native_pass::rres_sampler::SamplerCaps>,
    unavailable_targets: Vec<u64>,
    expired_load: Option<(u64, Rc<Cell<bool>>)>,
    depth_needs_binding: bool,
    /// T# words (0, 2) whose texture has this view handle (a view of its own, not the target view that shares the image).
    views: Vec<((u32, u32), u64)>,
    /// What `ImageStore::uav_span_words` answers (covdesc2t5): the volume a 3D UAV T# of a level above 0 spans, or the named refusal.
    uav_span: Option<Result<[u32; 8], &'static str>>,
    /// What `ImageStore::want_feedback` answers, in order (the last answer repeats; empty: `Unavailable`).
    feedback: Vec<seam::FeedbackAsk>,
    feedback_asked: usize,
    /// ALIAS-07c: what `color_word_partner` answers, the cover each `arm_color_word` was given, and the coverproof names told by `color_cover_why`.
    word_partner: bool,
    armed: Vec<Option<bool>>,
    cover_why: Vec<&'static str>,
}

/// The scratch image of the fault round trip is this plus the depth surface's image.
const SCRATCH_IMAGE: u64 = 0x5C00_0000_0000;

/// The image handle of a pre-draw copy is this plus the T#'s word 0.
const COPY_IMAGE: u64 = 0xC0DE_0000_0000;

fn surface(base: u64, format: vk::Format, aspect: vk::ImageAspectFlags) -> Surface {
    Surface {
        base,
        image: vk::Image::from_raw(base >> 8),
        view: vk::ImageView::from_raw(base >> 8),
        format,
        extent: vk::Extent3D { width: 4, height: 4, depth: 1 },
        aspect,
        image_aspect: aspect,
    }
}

fn target_read_surface(word: u32) -> Surface {
    let mut copy = surface(u64::from(word) << 8, vk::Format::R8_UINT, vk::ImageAspectFlags::COLOR);
    copy.image = vk::Image::from_raw(COPY_IMAGE + u64::from(word));
    copy.view = vk::ImageView::from_raw(COPY_IMAGE + u64::from(word));
    copy
}

impl seam::ImageStore for Imgs {
    fn color_word_partner(&self, _regs: &Regs) -> bool {
        self.word_partner
    }
    fn arm_color_word(&mut self, _regs: &Regs, _slot: u32, _export: (bool, u8, [u32; 4]), cover: Option<bool>) {
        self.armed.push(cover);
    }
    fn color_cover_why(&mut self, why: &'static str) {
        self.cover_why.push(why);
    }
    fn prt_fault_pieces(&self, _arena: &dyn seam::Arena, _base: u64, _layers: (u32, u32), ask: &crate::gpu::native_frame::images::PrtFaultAsk)
        -> Result<Option<crate::gpu::native_frame::images::PrtFaultCut>, &'static str> {
        FAULT_ASKS.with(|a| a.borrow_mut().push(*ask));
        FAULT_CUT.with(|c| c.borrow().clone())
    }
    fn prt_fault_scratch_plan(&self, _arena: &dyn seam::Arena, _base: u64, _layers: (u32, u32), ask: &crate::gpu::native_frame::images::PrtScratchAsk)
        -> Result<Option<crate::gpu::native_frame::images::PrtScratchPlan>, &'static str> {
        SCRATCH_ASKS.with(|a| a.borrow_mut().push(ask.clone()));
        FAULT_SCRATCH.with(|c| c.borrow().clone())
    }
    /// The scratch image and its view: named by the depth surface's base plus 0x5C00_0000_0000.
    fn prt_fault_scratch(&mut self, base: u64, layers: (u32, u32), level: u32) -> Result<Surface, &'static str> {
        self.log.borrow_mut().push(format!("scratch {base:#x} layers {layers:?} level {level}"));
        let mut s = surface(base, vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH);
        s.image = vk::Image::from_raw(SCRATCH_IMAGE + (base >> 8));
        s.view = vk::ImageView::from_raw(SCRATCH_IMAGE + (base >> 8));
        Ok(s)
    }
    fn survey_sampler_branch(&self, words: &[u32; 4], compare: bool, uses: crate::gpu::native_pass::rres_sampler::SampleUses) -> Option<DrawBranch> {
        self.sampler_caps.and_then(|caps| sampler_spec_check::<true>(words, compare, caps, uses).branch)
    }
    fn survey_sampler_compare(&self, words: &[u32; 4], compare: bool, uses: crate::gpu::native_pass::rres_sampler::SampleUses) -> Option<&'static str> {
        use crate::gpu::native_pass::rres_sampler;
        match self.sampler_caps {
            Some(caps) => rres_sampler::decode_for(*words, compare, caps, uses).err().map(rres_sampler::refusal_name),
            None => compare.then_some("compare_sampler_unsupported"),
        }
    }
    fn note_arena_runs(&mut self, n: u32) {
        self.arena_runs += n;
    }
    fn want_feedback(&mut self, base: u64) -> seam::FeedbackAsk {
        self.log.borrow_mut().push(format!("want_feedback {base:#x}"));
        let answer = self.feedback.get(self.feedback_asked).or(self.feedback.last()).copied().unwrap_or(seam::FeedbackAsk::Unavailable);
        self.feedback_asked += 1;
        answer
    }
    fn guest_cut(&self, _arena: &dyn seam::Arena, base: u64) -> Option<u64> {
        self.cut.filter(|&c| c >= base)
    }
    fn uav_span_words(&self, _tsharp: &[u32; 8], write: bool) -> Result<Option<[u32; 8]>, &'static str> {
        match self.uav_span {
            Some(answer) if write => answer.map(Some),
            _ => Ok(None),
        }
    }
    fn texture(&mut self, _io: &mut Io<'_>, t: &[u32; 8], write: bool) -> Result<Surface, &'static str> {
        // A NULL stand-in of an unbound resource names no image, as the image store answers it (covdesc2t4): nothing is made, logged or watched.
        if let Some(null) = crate::gpu::native_frame::images::null_stand_in(t)? {
            return Ok(null);
        }
        self.log.borrow_mut().push(format!("texture {:#x}", t[0]));
        if let Some(w) = self.watch.as_mut() {
            w.push(seam::RefillUse::Texture { tsharp: *t, write, uses: seam::ImageUses::default() });
        }
        // A resolve serves what its use owes (the real store records the copy here, outside any rendering instance).
        if let Some(i) = self.owed_words.iter().position(|w| *w == t[0]) {
            self.owed_words.remove(i);
            self.log.borrow_mut().push(format!("refill texture {:#x}", t[0]));
        }
        if let Some(n) = self.fail_texture {
            return Err(n);
        }
        let mut s = if self.depth_words.contains(&t[0]) {
            surface((t[0] as u64) << 8, vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH)
        } else if self.stencil_words.contains(&t[0]) {
            let mut s = surface((t[0] as u64) << 8, vk::Format::D32_SFLOAT_S8_UINT, vk::ImageAspectFlags::STENCIL);
            s.image_aspect = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
            s
        } else {
            surface((t[0] as u64) << 8, vk::Format::R8G8B8A8_UNORM, vk::ImageAspectFlags::COLOR)
        };
        // (A view of its own for the T#, where a test made one: a plane of a depth image too.)
        if let Some((_, v)) = self.views.iter().find(|(w, _)| *w == (t[0], t[2])) {
            s.view = vk::ImageView::from_raw(*v);
        }
        Ok(s)
    }
    /// The image of a pre-draw copy: its own image, named by the T#'s word 0, a plain colour image (the copy of the 8-bit stencil plane).
    fn texture_pre_draw_copy(&mut self, _io: &mut Io<'_>, t: &[u32; 8], _uses: seam::ImageUses) -> Result<Surface, &'static str> {
        self.log.borrow_mut().push(format!("pre_draw_copy {:#x}", t[0]));
        if let Some(name) = self.fail_pre_draw_copy {
            return Err(name);
        }
        Ok(target_read_surface(t[0]))
    }
    fn texture_copy(&mut self, _io: &mut Io<'_>, t: &[u32; 8], _uses: seam::ImageUses) -> Result<Surface, &'static str> {
        self.log.borrow_mut().push(format!("target_read_copy {:#x}", t[0]));
        let c = target_read_surface(t[0]);
        let kind = if self.fail_pre_draw_copy.is_some() { "stand_in:alias_arena" } else { "stand_in:alias_copy" };
        self.stand_ins.extend([(kind.to_string(), c.base), ("texture_is_target".to_string(), c.base)]);
        Ok(c)
    }
    fn take_stand_ins(&mut self) -> Vec<(String, u64)> {
        std::mem::take(&mut self.stand_ins)
    }
    fn color_target(&mut self, _io: &mut Io<'_>, regs: &Regs, slot: u32) -> Result<Surface, &'static str> {
        let base = ((targets::ctx(regs, 0x28C60 + 0x3C * slot) as u64) << 8) | ((targets::ctx(regs, 0x28E40 + 4 * slot) as u64 & 0xFF) << 40);
        self.log.borrow_mut().push(format!("color_target {slot} {base:#x}"));
        if let Some(w) = self.watch.as_mut() {
            w.push(seam::RefillUse::Target { base, level: 0, layers: (0, 1) });
        }
        if let Some(i) = self.owed_targets.iter().position(|b| *b == base) {
            self.owed_targets.remove(i);
            self.log.borrow_mut().push(format!("refill target {base:#x}"));
        }
        let spec = super::super::images::color_target_spec(regs, slot)?;
        if self.unavailable_targets.contains(&base) {
            return Err("fixture_target_backing_unavailable");
        }
        let mut target = surface(base, spec.format, vk::ImageAspectFlags::COLOR);
        target.extent.width = spec.width;
        target.extent.height = spec.height;
        Ok(target)
    }
    fn depth_preflight(&self, rec: &dyn Recorder, regs: &Regs, range: Subresources, pattern: DepthPattern, _custom: bool, _caps: Capabilities) -> Result<(), &'static str> {
        let t = super::super::images::depth_target_spec(regs)?;
        rec.depth_pattern_check(vk::Image::from_raw(t.base >> 8), range, pattern, ClearEvidence::Recorded)?;
        Ok(())
    }
    fn depth_target(&mut self, _io: &mut Io<'_>, regs: &Regs) -> Result<Surface, &'static str> {
        let base = ((targets::ctx(regs, 0x28048) as u64) << 8) | ((targets::ctx(regs, 0x28068) as u64 & 0xFF) << 40);
        if self.unavailable_targets.contains(&base) {
            return Err("fixture_target_backing_unavailable");
        }
        self.depth_needs_binding = false;
        let (first, last) = crate::gpu::native_frame::images::depth_view_slices(targets::ctx(regs, 0x28008));
        self.log.borrow_mut().push(format!("depth_target {base:#x} slices {first}..={last}"));
        let mut depth = surface(base, vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH);
        depth.view = vk::ImageView::from_raw(depth.view.as_raw() + ((first as u64) << 32) + ((last as u64) << 45));
        Ok(depth)
    }
    fn depth_planned(&self, _: &Regs) -> bool {
        !self.depth_needs_binding
    }
    /// The plane view of a copy draw (covdbs4): the depth attachment's own image, the view named by the aspect and layers asked for.
    fn depth_plane_view(&mut self, base: u64, aspect: vk::ImageAspectFlags, layers: (u32, u32), arrayed: bool) -> Result<Surface, &'static str> {
        self.log.borrow_mut().push(format!("plane_view {base:#x} {aspect:?} {layers:?} {arrayed}"));
        let mut s = surface(base, if aspect == vk::ImageAspectFlags::DEPTH { vk::Format::D32_SFLOAT } else { vk::Format::S8_UINT }, aspect);
        s.view = vk::ImageView::from_raw(0x5000_0000 + aspect.as_raw() as u64);
        Ok(s)
    }
    fn sampler(&mut self, s: &[u32; 4]) -> Result<vk::Sampler, &'static str> {
        Ok(vk::Sampler::from_raw(7000 + s[0] as u64))
    }
    /// A different handle when the draw proved a plain 2D use, so a test sees the flag arrive.
    fn sampler_used(&mut self, s: &[u32; 4], uses: crate::gpu::native_pass::rres_sampler::SampleUses) -> Result<vk::Sampler, &'static str> {
        Ok(vk::Sampler::from_raw(if uses.plain_2d_only { 8000 } else { 7000 } + s[0] as u64))
    }
    fn sampler_compare(&mut self, s: &[u32; 4], compare: bool, uses: crate::gpu::native_pass::rres_sampler::SampleUses) -> Result<vk::Sampler, &'static str> {
        if compare && *s != super::super::bindless::EMPTY_TABLE_COMPARE_SAMPLER {
            return Err("compare_sampler_unsupported");
        }
        self.sampler_used(s, uses)
    }
    fn written(&self, _base: u64) -> Option<Surface> {
        None
    }
    fn mark_written(&mut self, base: u64) {
        self.writes.push(("written", base));
    }
    fn refused_storage_write(&mut self, t: &Tsharp) {
        self.log.borrow_mut().push(format!("storage refusal {:?}", t.raw));
        self.refused_write(t.base);
    }
    fn refused_write(&mut self, base: u64) {
        self.writes.push(("refused", base));
    }
    fn target_meta_written(&mut self, _regs: &Regs, slot: u32) {
        self.metas.push(slot);
    }
    fn record_color_stores(&mut self, writes: &[Option<color_pass::Read>], end: &Arc<color_pass::End>, at: At) {
        for w in writes.iter().flatten() {
            self.mark_written_cover(w.surface.base, w.level, w.level, w.layers, end.first_cover(at, w));
        }
    }
    fn mark_written_cover(&mut self, base: u64, _lo: u32, _hi: u32, layers: (u32, u32), must: crate::gpu::native_frame::images::Must) {
        self.covers.push((base, layers, must));
        self.writes.push(("written", base));
    }
    fn unproven_contents(&self, base: u64, lo: u32, _hi: u32, layers: (u32, u32)) -> Option<(&'static str, u32)> {
        self.unproven.iter().find(|(b, _)| *b == base).map(|(_, n)| (*n, lo)).or_else(|| {
            if lo == 0 && (layers.0..layers.0.saturating_add(layers.1.max(1))).all(|layer| self.color_cover(base, layer, (3840, 2160)).is_some_and(|c| c.is_full())) {
                return None;
            }
            self.start.iter().find(|(b, _)| *b == base).map(|(_, n)| (*n, lo))
        })
    }
    fn color_load_holes(&self, s: &Surface, (first, count): (u32, u32), rect: super::super::images::CoverRect) -> Vec<Hole> {
        let extent = (s.extent.width, s.extent.height);
        let expired = self.expired_load.as_ref().is_some_and(|(base, expired)| *base == s.base && expired.get());
        let full = !expired && (first..first + count).all(|layer| self.color_cover(s.base, layer, extent).is_some_and(|c| c.covers(rect, extent)));
        if full {
            return Vec::new();
        }
        let start = self.start_holes(s.base);
        if !start.is_empty() {
            return start;
        }
        self.unproven.iter().filter(|(b, _)| *b == s.base).map(|(b, n)| Hole::new(*n, *b)).collect()
    }
    fn refill_watch_begin(&mut self) {
        self.watch = Some(Vec::new());
    }
    fn refill_watch_end(&mut self) -> Vec<seam::RefillUse> {
        self.watch.take().unwrap_or_default()
    }
    fn refill_owed(&self, uses: &[seam::RefillUse]) -> bool {
        uses.iter().any(|u| match u {
            seam::RefillUse::Texture { tsharp, .. } => self.owed_words.contains(&tsharp[0]),
            seam::RefillUse::Target { base, .. } => self.owed_targets.contains(base),
            seam::RefillUse::ColorMeta { .. } => false,
            seam::RefillUse::Slots { .. } => self.owed_slots,
        })
    }
    fn refill_for_slots(&mut self, _io: &mut Io<'_>) -> Result<(), &'static str> {
        self.log.borrow_mut().push("slots".to_string());
        if let Some(w) = self.watch.as_mut() {
            w.push(seam::RefillUse::Slots { epoch: 0 });
        }
        if self.owed_slots {
            if let Some(n) = self.fail_slots {
                return Err(n);
            }
            self.owed_slots = false;
            self.log.borrow_mut().push("refill slots".to_string());
        }
        Ok(())
    }
    fn start_holes(&self, base: u64) -> Vec<Hole> {
        let area = Some(Area { surface: base, x: 0, y: 0, w: 3840, h: 2160 });
        self.start.iter().filter(|(b, _)| *b == base).map(|(b, n)| Hole { name: n.to_string(), addr: *b, at: None, area, detail: None, span: None }).collect()
    }
}

impl Imgs {
    fn initialize_color(&mut self, base: u64, layer: u32, rect: Option<super::super::images::CoverRect>) {
        use super::super::images::Must;
        let must = rect.map_or(Must::Whole, |rect| Must::Rect { rect, extent: (0, 0) });
        self.initialized.push((base, (layer, 1), must));
    }

    fn color_cover(&self, base: u64, layer: u32, extent: (u32, u32)) -> Option<super::super::images::TestCover> {
        use super::super::images::{Must, TestCover};
        self.covers.iter().chain(&self.initialized).filter(|(b, (first, count), _)| *b == base && (*first..first.saturating_add(*count)).contains(&layer)).fold(None, |cover, (_, _, must)| {
            let must = match *must {
                Must::Rect { rect, .. } => Must::Rect { rect, extent },
                other => other,
            };
            TestCover::with(cover, &must)
        })
    }
}

struct Store(Result<Arc<GraphicsProgram>, &'static str>);

impl ComputeStore for Store {
    fn compute(&self, id: &ComputeId) -> Result<CsProgram, &'static str> {
        NoComputeStore.compute(id)
    }
}

thread_local! {
    /// The start-instance slot of every key the test's store was asked for, in order.
    static ASKED_SLOTS: RefCell<Vec<Option<u8>>> = const { RefCell::new(Vec::new()) };
    /// The pixel hash of every key the test's store was asked for, in order.
    static ASKED_PIXELS: RefCell<Vec<Option<u64>>> = const { RefCell::new(Vec::new()) };
}

thread_local! {
    /// The answer of the test store's `rect_form`, and the number of times it was asked.
    static RECT_ANSWER: RefCell<Option<super::super::forms::Form>> = const { RefCell::new(None) };
    static ASKED_RECTS: RefCell<usize> = const { RefCell::new(0) };
}

thread_local! {
    /// The answer of the test store's `copy_form`, and the (rect, kernel) of every request it was asked.
    static COPY_ANSWER: RefCell<Option<super::super::forms::Form>> = const { RefCell::new(None) };
    static ASKED_COPIES: RefCell<Vec<(bool, rdna::kernels::plane_copy::CopyKernel, rdna::translate::PaForm, bool)>> = const { RefCell::new(Vec::new()) };
}

thread_local! {
    /// The answer of the test store's `second_form`, and the keys it was asked for.
    static FORM_ANSWER: RefCell<Option<super::super::forms::Form>> = const { RefCell::new(None) };
    static ASKED_FORMS: RefCell<Vec<super::super::forms::FormKey>> = const { RefCell::new(Vec::new()) };
}

impl ShaderStore for Store {
    fn rect_form(&self, _req: &super::super::forms::RectRequest<'_>) -> super::super::forms::Form {
        ASKED_RECTS.with(|a| *a.borrow_mut() += 1);
        RECT_ANSWER.with(|a| a.borrow().clone()).unwrap_or(super::super::forms::Form::Refused(super::super::forms::refusal::NO_SOURCE))
    }
    fn copy_form(&self, req: &super::super::forms::CopyRequest<'_>) -> super::super::forms::Form {
        ASKED_COPIES.with(|a| a.borrow_mut().push((req.rect, req.kernel, req.pa, req.provoking_last)));
        COPY_ANSWER.with(|a| a.borrow().clone()).unwrap_or(super::super::forms::Form::Refused(super::super::forms::refusal::NO_SOURCE))
    }
    fn second_form(&self, req: &super::super::forms::FormRequest<'_>) -> super::super::forms::Form {
        ASKED_FORMS.with(|a| a.borrow_mut().push(req.key));
        FORM_ANSWER.with(|a| a.borrow().clone()).unwrap_or(super::super::forms::Form::Refused(refusal::MRT_CLASS_MISMATCH))
    }
    fn graphics(&self, key: &GraphicsKey) -> Result<Arc<GraphicsProgram>, &'static str> {
        ASKED_SLOTS.with(|a| a.borrow_mut().push(key.instance_slot));
        ASKED_PIXELS.with(|a| a.borrow_mut().push(key.pixel));
        self.0.clone()
    }
}

fn program(bindings: Vec<(GfxStage, CsBinding)>, pixel: bool) -> Arc<GraphicsProgram> {
    Arc::new(GraphicsProgram {
        vertex: vk::ShaderEXT::from_raw(11),
        pixel: pixel.then(|| vk::ShaderEXT::from_raw(12)),
        set_layout: vk::DescriptorSetLayout::null(),
        pipeline_layout: vk::PipelineLayout::from_raw(5),
        bindings,
        bindless: false,
        bindless_slots: Vec::new(),
        buffer_slots: Vec::new(),
        addressed: Vec::new(),
        #[cfg(feature = "loop-watchdog")]
        watchdogs: Vec::new(),
        storage_images: Vec::new(),
        compare_samplers: Vec::new(),
        ps_early_tests: false,
        ps_tests_declare: rdna::translate::TestsDeclare::Nothing,
        ps_pops_interlock: false, pops_delivery_mask: 0,
        denorm32_left: [false; 2],
        push: true,
        mrt: [None; 8],
        objects: None,
        form: None,
        generated: Default::default(),
        geometry: None,
        copy: None,
    })
}

/// A bindless program (`GraphicsProgram::bindless`): `slots` are the arrays of its images and samplers (stage, resource,
/// binding), `buffers` the push bindings of its buffers.
fn bindless_program(bindings: Vec<(GfxStage, CsBinding)>, slots: Vec<(GfxStage, u32, u32)>, buffers: Vec<(GfxStage, u32, u32)>) -> Arc<GraphicsProgram> {
    let mut p = program(bindings, true);
    let m = Arc::get_mut(&mut p).expect("one owner");
    m.bindless = true;
    m.bindless_slots = slots;
    m.buffer_slots = buffers;
    p
}

// ---------------------------------------------------------------------------------------------
// A frame of the lane
// ---------------------------------------------------------------------------------------------

struct Rig<C: allwhy::Census = super::super::images::NoDiag, P: PicturePolicy = PicturesOff,
    W: allwhy::what_if::Policy = allwhy::what_if::Off,
> {
    lane: DrawLane<C, P, W>,
    passes: Rc<RefCell<Vec<PassViews>>>,
    log: Log,
    uploads: Rc<RefCell<Vec<Vec<u32>>>>,
    nulls: Rc<Cell<(bool, bool)>>,
    image_table_jobs: Rc<RefCell<Vec<Job>>>,
    script: Rc<RefCell<Option<Result<(StageIo, Option<StageIo>), &'static str>>>>,
    cb: Rc<RefCell<u64>>,
    arena: Spy,
    rec: Rec,
    holes: HoleList,
    imgs: Imgs,
    store: Store,
    /// What the walk's book says was skipped.
    unrun: Unrun,
    /// Draw through the live context (no unrun book) instead of the replay's.
    live: bool,
    /// Draw through the running game's shared-book context.
    live_book: Option<seam::LiveBook>,
    /// The vertex stage's start-instance slot the fake stages report.
    instance: Rc<Cell<Instance>>,
    /// What the recorder's `would_barrier` answers.
    barrier: Rc<Cell<bool>>,
    /// What the device reports: (the multi-draw limit, drawIndirectFirstInstance).
    indirect: Rc<Cell<(u32, bool)>>,
    /// Whether the device has drawIndirectCount.
    count_feature: Rc<Cell<bool>>,
    sized_index: Rc<Cell<bool>>,
    null_descriptor: Rc<Cell<bool>>,
    /// The made-up device report of `FakeDev::features`.
    features: Rc<Cell<[bool; 3]>>,
    pixel_interlock: Rc<Cell<bool>>,
    /// What `DrawDevice::resolve_joins` answers.
    joins: Rc<Cell<bool>>,
    /// What `DrawDevice::max_framebuffer` answers (both limits).
    max_fb: Rc<Cell<(u32, u32)>>,
    /// `DrawDevice::rendering_open`, `DrawDevice::draw_start`, and the recorder's batch splits (`Rec::splits`).
    open: Rc<Cell<bool>>,
    start: Rc<Cell<Option<&'static str>>>,
    splits: Rc<Cell<u32>>,
    msaa: Rc<Cell<Option<Capabilities>>>,
    /// INDEX_BASE, INDEX_BUFFER_SIZE and the SET_BASE of draw arguments, as the reader holds them.
    index_base: u64,
    index_count: u32,
    draw_indirect_base: u64,
    /// `CommandCtx::bases_unknown`.
    bases_unknown: u8,
    /// The refusal ring's address the walk's context carries.
    ring: u64,
    /// The command number of the next draw.
    seq: u64,
    live_log: Option<Arc<parking_lot::Mutex<super::super::live::HoleLog>>>,
}

const PS_INVOKE_DISABLE: u32 = super::super::targetstate::PS_INVOKE_DISABLE;

fn rig() -> Rig {
    rig_with::<super::super::images::NoDiag, PicturesOff>()
}

fn rig_with<C: allwhy::Census, P: PicturePolicy>() -> Rig<C, P> {
    rig_with_writer::<C, P, allwhy::what_if::Off>()
}

fn rig_with_writer<C: allwhy::Census, P: PicturePolicy, W: allwhy::what_if::Policy>() -> Rig<C, P, W> {
    let log: Log = Default::default();
    let uploads: Rc<RefCell<Vec<Vec<u32>>>> = Default::default();
    let image_table_jobs: Rc<RefCell<Vec<Job>>> = Default::default();
    let script = Rc::new(RefCell::new(None));
    let cb = Rc::new(RefCell::new(1u64));
    let instance = Rc::new(Cell::new(Instance::NoSlot));
    let barrier = Rc::new(Cell::new(true));
    let indirect = Rc::new(Cell::new((64u32, true)));
    let count_feature = Rc::new(Cell::new(true));
    let sized_index = Rc::new(Cell::new(true));
    let null_descriptor = Rc::new(Cell::new(true));
    let features = Rc::new(Cell::new([false; 3]));
    let pixel_interlock = Rc::new(Cell::new(false));
    let msaa = Rc::new(Cell::new(None));
    let joins = Rc::new(Cell::new(false));
    let max_fb = Rc::new(Cell::new((16384, 16384)));
    let (open, start, splits) = (Rc::new(Cell::new(true)), Rc::new(Cell::new(None)), Rc::new(Cell::new(0u32)));
    let passes = Rc::new(RefCell::new(Vec::new()));
    let nulls = Rc::new(Cell::new((true, true)));
    Rig {
        lane: DrawLane::with_census(
            Box::new(FakeDev {
                log: log.clone(),
                passes: passes.clone(),
                uploads: uploads.clone(),
                image_table_jobs: image_table_jobs.clone(),
                storage_align: 256,
                nulls: nulls.clone(),
                indirect: indirect.clone(),
                args_at: 0,
                count_feature: count_feature.clone(),
                sized_index: sized_index.clone(),
                null_descriptor: null_descriptor.clone(),
                features: features.clone(),
                pixel_interlock: pixel_interlock.clone(),
                joins: joins.clone(),
                max_fb: max_fb.clone(),
                open: open.clone(),
                start: start.clone(),
                msaa: msaa.clone(),
            }),
            Box::new(FakeStages(script.clone(), instance.clone())),
        ),
        log: log.clone(),
        passes,
        uploads,
        nulls,
        image_table_jobs,
        script,
        cb: cb.clone(),
        arena: Spy { inner: OneRun { base: 0x10_0000, bytes: vec![0; 0x4000], save_holes: Vec::new() }, reads: Default::default(), gpu_written: Vec::new(), stamp: Cell::new(1), rewrites: Default::default(), vers: Vec::new() },
        rec: Rec { cb, recording: Rc::new(Cell::new(1)), splits: splits.clone(), log: log.clone(), pending: Vec::new(), barrier: barrier.clone(), readback: None, depth: Default::default(), unavailable_image: None, refused_image_use: false, invalidate_load: None, writers: Default::default(), writer_calls: Cell::new(0), no_draw: Some(Vec::new()) },
        holes: HoleList::default(),
        imgs: Imgs { log, fail_texture: None, fail_pre_draw_copy: None, stand_ins: Vec::new(), depth_words: Vec::new(), stencil_words: Vec::new(), writes: Vec::new(), covers: Vec::new(), metas: Vec::new(), initialized: Vec::new(), start: Vec::new(), unproven: Vec::new(), watch: None, owed_words: Vec::new(), owed_targets: Vec::new(), owed_slots: false, fail_slots: None, arena_runs: 0, cut: None, sampler_caps: None, unavailable_targets: Vec::new(), expired_load: None, depth_needs_binding: false, views: Vec::new(), uav_span: None, feedback: Vec::new(), feedback_asked: 0, word_partner: false, armed: Vec::new(), cover_why: Vec::new() },
        store: Store(Ok(program(vec![], true))),
        unrun: Unrun::default(),
        live: false,
        live_book: None,
        instance,
        barrier,
        indirect,
        count_feature,
        sized_index,
        null_descriptor,
        features,
        pixel_interlock,
        joins,
        max_fb,
        open,
        start,
        splits,
        msaa,
        index_base: 0,
        index_count: 0,
        draw_indirect_base: 0,
        bases_unknown: 0,
        ring: 0,
        seq: 3,
        live_log: None,
    }
}

impl<C: allwhy::Census, P: PicturePolicy, W: allwhy::what_if::Policy> Rig<C, P, W> {
    fn shadow_draw(&mut self, regs: &Regs, opcode: u32, payload: &[u32]) -> (Verdict, At, allwhy::what_if::Scope) {
        self.shadow_draw_with(regs, opcode, payload, false, true)
    }

    fn shadow_draw_with(&mut self, regs: &Regs, opcode: u32, payload: &[u32], predicated: bool, run_all: bool) -> (Verdict, At, allwhy::what_if::Scope) {
        let at = At { queue: 0, submit: 1, packet: 0x2000, seq: self.seq };
        let c = CommandCtx {
            queue: at.queue, submit: at.submit, seq: at.seq, opcode, at: at.packet, payload, regs,
            index_base: self.index_base, index_count: self.index_count, draw_indirect_base: self.draw_indirect_base,
            dispatch_indirect_base: 0, bases_unknown: self.bases_unknown,
            num_instances: 1, num_instances_set: true, predicated, instance_ids: None,
        };
        self.unrun.cmd = at.cmd();
        self.unrun.run_all = run_all;
        let mut cx = Ctx::replay(Io { arena: &self.arena, rec: &mut self.rec, holes: &mut self.holes }, &mut self.imgs, &self.store, &mut self.unrun);
        cx.ring = self.ring;
        let mut scope = allwhy::what_if::Scope::seal_fixture();
        let verdict = self.lane.draw_what_if(&at, &c, &mut cx, &mut allwhy::Evidence::default(), &mut scope);
        (verdict, at, scope)
    }

    fn draw(&mut self, regs: &Regs, opcode: u32, payload: &[u32], instances: u32, predicated: bool) -> Verdict {
        self.draw_ids(regs, opcode, payload, instances, predicated, None)
    }

    /// `draw` with the ids table of a private multi-instanced draw (`CommandCtx::instance_ids`).
    fn draw_ids(&mut self, regs: &Regs, opcode: u32, payload: &[u32], instances: u32, predicated: bool, instance_ids: Option<u64>) -> Verdict {
        self.draw_ids_with(regs, opcode, payload, instances, predicated, instance_ids, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_ids_with(&mut self, regs: &Regs, opcode: u32, payload: &[u32], instances: u32, predicated: bool,
        instance_ids: Option<u64>, scope: Option<&mut allwhy::what_if::Scope>,
    ) -> Verdict {
        let at = At { queue: 0, submit: 1, packet: 0x2000, seq: self.seq };
        let c = CommandCtx {
            queue: at.queue,
            submit: at.submit,
            seq: at.seq,
            opcode,
            at: 0x2000,
            payload,
            regs,
            index_base: self.index_base,
            index_count: self.index_count,
            draw_indirect_base: self.draw_indirect_base,
            dispatch_indirect_base: 0,
            bases_unknown: self.bases_unknown,
            num_instances: instances,
            num_instances_set: true,
            predicated,
            instance_ids,
        };
        let mut live_holes = self.live_log.clone().map(super::super::live::LiveHoles::new);
        let holes: &mut dyn HoleSink = match &mut live_holes {
            Some(holes) => holes,
            None => &mut self.holes,
        };
        let io = Io { arena: &self.arena, rec: &mut self.rec, holes };
        let shared = seam::LiveBook::default();
        let mut delta = Unrun { cmd: at.seq, ..Unrun::default() };
        let mut cx = if let Some(book) = &self.live_book {
            Ctx::live_call(io, &mut self.imgs, &self.store, seam::UnrunBook::live_call(book, &mut self.unrun))
        } else if self.live_log.is_some() {
            Ctx::live_call(io, &mut self.imgs, &self.store, seam::UnrunBook::live_call(&shared, &mut delta))
        } else if self.live {
            Ctx::live(io, &mut self.imgs, &self.store)
        } else {
            Ctx::replay(io, &mut self.imgs, &self.store, &mut self.unrun)
        };
        cx.ring = self.ring;
        if let Some(scope) = scope {
            self.lane.draw_what_if(&at, &c, &mut cx, &mut allwhy::Evidence::default(), scope)
        } else {
            self.lane.draw(&at, &c, &mut cx)
        }
    }

    fn auto(&mut self, regs: &Regs) -> Verdict {
        self.draw(regs, op::DRAW_INDEX_AUTO, &[3, 2], 1, false)
    }

    fn close(&mut self) {
        let mut cx = Ctx::replay(Io { arena: &self.arena, rec: &mut self.rec, holes: &mut self.holes }, &mut self.imgs, &self.store, &mut self.unrun);
        self.lane.close(&mut cx);
    }

    fn take(&self) -> Vec<String> {
        std::mem::take(&mut *self.log.borrow_mut())
    }
}

fn set(r: &mut Regs, a: u32, v: u32) {
    r.set(Space::Ctx, (a - 0x28000) / 4, v);
}

/// The raster state registers the engine accepts (`drawstate::FIELDS`, round R7): every field that must hold one value holds it, and the guard
/// band words 1.0 where the rig set none (the rigs of these tests were made before the table).
fn accept_raster(r: &mut Regs) {
    for f in ds::FIELDS {
        if let ds::Kind::Is(v) = f.kind {
            let cur = r.ctx[((f.addr - 0x28000) / 4) as usize];
            set(r, f.addr, cur | v << f.lo);
        }
    }
    for a in [0x28BE8, 0x28BEC, 0x28BF0, 0x28BF4] {
        if r.ctx[((a - 0x28000) / 4) as usize] == 0 {
            set(r, a, 1f32.to_bits());
        }
    }
    // PA_SU_VTX_CNTL.PIX_CENTER (bit 0), the game's value 1: Vulkan's pixel centre (no half pixel in the viewport, `pastate::geometry`).
    set(r, 0x28BE4, 1);
}

/// The registers of a plain UI-like draw: triangle list, 3840x2160 viewport, RG16F colour 0 at `base`.
fn regs_with(base: u64) -> Regs {
    let mut r = Regs::new();
    r.set(Space::Uc, 0x242, 4);
    set(&mut r, 0x28400, u32::MAX);
    // PA_CL_VTE_CNTL: the viewport transform on (bits 0-5) and VTX_W0_FMT (bit 10), which the raster state table holds at 1.
    set(&mut r, 0x28818, 0x43F);
    accept_raster(&mut r);
    for (a, v) in [(0x2843C, 1920.0f32), (0x28440, 1920.0), (0x28444, 1080.0), (0x28448, 1080.0), (0x2844C, 1.0), (0x28450, 0.0)] {
        set(&mut r, a, v.to_bits());
    }
    set(&mut r, 0x28C38, !0);
    set(&mut r, 0x28C3C, !0);
    set(&mut r, 0x28808, 0x00CC0010);
    // PA_CL_CLIP_CNTL: DX_CLIP_SPACE_DEF (bit 19), the z clip on.
    set(&mut r, 0x28810, 1 << 19);
    // PA_SC_VPORT_ZMIN_0 and ZMAX_0: the viewport's own range [0, 1] (the game writes them with the viewport; covdbs2 reads them for the clamp).
    set(&mut r, 0x282D0, 0);
    set(&mut r, 0x282D4, 1f32.to_bits());
    // PA_SC_CLIPRECT_RULE: every clip rectangle combination passes.
    set(&mut r, 0x2820C, 0xFFFF);
    set(&mut r, 0x28238, 0xF);
    set(&mut r, 0x2823C, 0xF);
    set(&mut r, 0x28714, 0x4);
    set(&mut r, 0x28C60, (base >> 8) as u32);
    set(&mut r, 0x28E40, (base >> 40) as u32);
    set(&mut r, 0x28C70, (5 << 2) | (7 << 8) | (1 << 18));
    set(&mut r, 0x28EC0, ((3840 - 1) << 14) | (2160 - 1));
    set(&mut r, 0x28EE0, 27 << 14);
    // VGT_SHADER_STAGES_EN of the saved draws (PRIMGEN_EN and PRIMGEN_PASSTHRU_EN: the merged NGG stage, no tessellation or geometry
    // stage) and VGT_GS_OUT_PRIM_TYPE TRISTRIP for the triangle list: the form `vgt::gate` draws.
    set(&mut r, 0x28B54, 0x0200_2000);
    set(&mut r, 0x28A6C, 2);
    // The raster state table (`drawstate::raster_registers`): PA_SU_VTX_CNTL.PIX_CENTER (bit 0) held at 1 and the four guard band
    // factors at 1.0 (the factors that keep the viewport's whole extent).
    set(&mut r, 0x28BE4, 1);
    for a in [0x28BE8, 0x28BEC, 0x28BF0, 0x28BF4] {
        set(&mut r, a, 1f32.to_bits());
    }
    r
}

fn vsharp(base: u64, bytes: u32) -> Resolved {
    Resolved::Buffer(Vsharp { base, stride: 4, num_records: bytes, dst_sel: 0, format: 0, add_tid: false, deferred: 0, oob_select: 3, raw: [0; 4] })
}

fn tsharp(word0: u32) -> Resolved {
    Resolved::Image(Tsharp::decode(&[word0, 0, 0, 9 << 28 | 0x924, 0, 0, 0, 0]))
}

fn bind(binding: u32, kind: BindingKind) -> tr::Binding {
    tr::Binding { binding, kind }
}

fn io(code_hash: u64, bindings: Vec<tr::Binding>, resources: Vec<Resolved>) -> StageIo {
    let n = resources.len();
    StageIo {
        code_hash,
        border_tables: Vec::new(),
        fetch: Default::default(),
        bindings,
        resources,
        written: vec![false; n],
        read: Vec::new(),
        reads: Vec::new(),
        sgpr_data: vec![0; 64],
        gpu_loads: Vec::new(),
        gpu_res: Vec::new(),
        res_info: 32,
        sgpr_pc: None,
        hw_bounds: false,
        unchecked_res: 0,
        mrt_mask: 1,
        writes_sample_mask: false,
        writes_stencil: false,
        address_mode: false,
        addressing: Default::default(),
        batched: false,
        sample_uses: Vec::new(),
        sample_forms: Vec::new(),
        image_uses: Vec::new(),
        compare_pairs: Vec::new(),
        pairs: Vec::new(),
        unbounded_store: None,
        ring_global: false,
        ring_buffer: false,
        null_reads: Vec::new(),
        map_extent: Vec::new(),
        reach: Vec::new(),
        swz_use: Vec::new(),
        wave64: false,
        input_limit: None,
        class_agnostic: std::sync::Arc::from([]),
        clip_info: None,
        fixed_end: 0,
        presence_at: None,
        mrt_split: 0,
        form: None,
        mrt_classes: [0; 8],
        mrt_at: [0; 8],
        mrt_count: 0,
        fmt: Default::default(),
        cover: Default::default(),
        ps_exports: None,
        writes_memory: Some(false),
        lod_feed: None,
        lod_forms: std::sync::Arc::from([]),
        table_layouts: Default::default(),
        mrtz_alpha: false,
        export_no_write: false,
        mesh: None,
    }
}

fn named(stage: GfxStage, res: u32, kind: BindKind) -> (GfxStage, CsBinding) {
    (stage, CsBinding { res, kind, writes: false })
}

/// A vertex stage with an SGPR block and one buffer, a pixel stage with a texture and a sampler.
fn textured(texture_word: u32, buffer_at: u64) -> (StageIo, Option<StageIo>, Vec<(GfxStage, CsBinding)>) {
    let mut vs = io(0xaa, vec![bind(0, BindingKind::SgprData), bind(1, BindingKind::Buffer(0))], vec![vsharp(buffer_at, 64)]);
    vs.sgpr_pc = Some(0);
    let mut ps = io(0xbb, vec![bind(2, BindingKind::SgprData), bind(3, BindingKind::Image(0)), bind(4, BindingKind::Sampler(1))], vec![tsharp(texture_word), Resolved::Sampler([2, 0, 0, 0])]);
    // The draw cover proof (`coverproof`) of the stand-in stages: the big triangle of three vertices over the viewport, and a pixel
    // stage that kills nothing, so a draw of the rig covers what its scissor and viewport bound (a stage with no proof is `Deferred`).
    vs.cover = StageCover::Vertex(Ok(Arc::new(coverproof::tests::big_triangle())));
    ps.cover = StageCover::Pixel(Ok(coverproof::Pixel::test_mrt0()));
    let named = vec![named(GfxStage::Vertex, 0, BindKind::Buffer), named(GfxStage::Pixel, 0, BindKind::Image), named(GfxStage::Pixel, 1, BindKind::Sampler)];
    (vs, Some(ps), named)
}

fn script_textured<C: allwhy::Census, P: PicturePolicy, W: allwhy::what_if::Policy>(r: &mut Rig<C, P, W>, texture_word: u32, buffer_at: u64) {
    let (vs, ps, named) = textured(texture_word, buffer_at);
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    r.store = Store(Ok(program(named, true)));
}

fn count(log: &[String], prefix: &str) -> usize {
    log.iter().filter(|l| l.starts_with(prefix)).count()
}

// ---------------------------------------------------------------------------------------------
// The draw
// ---------------------------------------------------------------------------------------------

/// A pixel stage that samples a table of two T#s, in a program whose layout is not a push layout.
fn script_table(r: &mut Rig, entries: Vec<Option<Tsharp>>) {
    let vs = io(0xaa, vec![bind(0, BindingKind::SgprData)], vec![]);
    let ps = io(0xbb, vec![bind(2, BindingKind::SgprData), bind(3, BindingKind::ImageArray(0))], vec![Resolved::ImageTable(entries)]);
    *r.script.borrow_mut() = Some(Ok((vs, Some(ps))));
    let mut p = Arc::try_unwrap(program(vec![named(GfxStage::Pixel, 0, BindKind::ImageTable)], true)).unwrap();
    p.push = false;
    p.set_layout = vk::DescriptorSetLayout::from_raw(77);
    r.store = Store(Ok(Arc::new(p)));
}

fn table_entry(word0: u32) -> Option<Tsharp> {
    Some(Tsharp::decode(&[word0, 0, 0, 9 << 28, 0, 0, 0, 0]))
}

/// An image table is one bindless array (set 0): a program of the plain form has no binding for it, so the draw is refused by the
/// binding's name and nothing is bound (nw1's per-draw array write through an ordinary set is gone with the plain form of tables).
#[test]
fn an_image_table_in_a_program_that_is_not_bindless_is_refused_by_name_and_binds_nothing() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    script_table(&mut r, vec![table_entry(0x1000), table_entry(0x2000)]);
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(refusal::binding_kind(BindingKind::ImageArray(0))));
    assert_eq!(count(&r.take(), "draw "), 0);
}

#[test]
fn a_program_with_a_push_layout_still_pushes_its_descriptors() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
    r.close();
    let log = r.take();
    assert_eq!((count(&log, "desc "), count(&log, "set ")), (1, 0), "{log:#?}");
}

#[test]
fn a_store_miss_skips_the_draw_and_names_its_hole_with_the_screen_area() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.store = Store(Err(hole::STORE_MISS));
    let v = r.auto(&regs_with(0x10d0980000));
    assert_eq!(v, Verdict::Skip(hole::STORE_MISS));
    assert_eq!(r.holes.0.len(), 1);
    // The draw's packet address, its command, nothing recorded.
    assert_eq!(r.holes.0[0].to_string(), "hole store_miss 0x2000 q0 #3");
    assert!(r.take().is_empty() && !r.lane.is_open());
}

#[test]
fn a_hole_after_a_store_hit_carries_the_targets_base_and_scissor() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.fail_texture = Some("texture_unmapped");
    let mut regs = regs_with(0x10d0980000);
    // A scissor: x 100..300, y 50..90.
    set(&mut regs, 0x28204, (50 << 16) | 100);
    set(&mut regs, 0x28208, (90 << 16) | 300);
    assert_eq!(r.auto(&regs), Verdict::Skip("texture_unmapped"));
    let h = &r.holes.0[0];
    assert_eq!(h.name, "texture_unmapped");
    assert_eq!(h.area, Some(Area { surface: 0x10d0980000, x: 100, y: 50, w: 200, h: 40 }));
    // Nothing is left open by a draw that failed before its rendering began.
    assert!(!r.lane.is_open());
}

#[test]
fn consecutive_draws_with_the_same_targets_share_one_rendering_instance() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let regs = regs_with(0x10d0980000);
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert!(r.lane.is_open());
    r.close();
    let log = r.take();
    assert_eq!((count(&log, "begin"), count(&log, "end"), count(&log, "draw")), (1, 1, 2), "{log:#?}");
    // The first draw sets all state, the second the changes from it; shaders and descriptors each draw.
    assert_eq!(count(&log, "state cb1 old false"), 1);
    assert_eq!(count(&log, "state cb1 old true"), 1);
    assert_eq!((count(&log, "shaders"), count(&log, "desc")), (2, 2));
    // The uses were declared once, before the rendering began.
    let begin = log.iter().position(|l| l.starts_with("begin")).unwrap();
    let uses: Vec<usize> = log.iter().enumerate().filter(|(_, l)| l.starts_with("use ")).map(|(i, _)| i).collect();
    assert_eq!(uses.len(), 3, "buffer, texture, colour target: {log:#?}");
    assert!(uses.iter().all(|&i| i < begin));
    assert!(log.iter().any(|l| l == "use image 282105856 Color"), "{log:#?}");
}

#[test]
fn a_draw_resolves_both_stages_in_separate_blocks_outside_rendering() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    use resolve::{Chain, Src};
    let mut r = rig();
    r.live = true;
    r.ring = 1;
    let regs = regs_with(0x10d0980000);
    script_textured(&mut r, 0x1000, 0x10_0100);
    assert_eq!(r.auto(&regs), Verdict::Done);
    let job = |base, out| Job::load(Src::Chain(Chain { base, ops: Vec::new() }), 0, out, 1);
    if let Some(Ok((vs, Some(ps)))) = r.script.borrow_mut().as_mut() {
        vs.gpu_loads.push(job(0x10_0000, 16));
        ps.gpu_loads.push(job(0x10_0004, 23));
    } else {
        panic!("expected both stages");
    }
    assert_eq!(r.auto(&regs), Verdict::Done);
    let log = r.take();
    let end = log.iter().position(|x| x.starts_with("end ")).unwrap();
    let resolve = log.iter().position(|x| x == "resolve [903, 904]").unwrap();
    let next = log.iter().rposition(|x| x.starts_with("begin ")).unwrap();
    assert!(end < resolve && resolve < next, "{log:#?}");
    assert_eq!(count(&log, "resolve "), 1);
}

/// An image and a sampler whose descriptor words a shader of the frame wrote are bound by no CPU resource: the device resolves them
/// into the pixel stage's bind block, with the stored program's own arrays as the bindings to expect, outside the rendering
/// instance and once for the draw (one dispatch for the stage's jobs).
#[test]
fn an_image_and_a_sampler_a_shader_wrote_are_resolved_on_the_device_into_the_bind_block() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    use resolve::{Chain, Kind, Op, Src};
    let mut r = rig();
    r.live = true;
    r.ring = 1;
    let regs = regs_with(0x10d0980000);
    // The fixed layout has no descriptor write for a buffer: the vertex stage reads only its SGPR block (by address).
    let (_, ps, mut named) = textured(0x1000, 0x10_0100);
    let mut vs = io(0xaa, vec![bind(0, BindingKind::SgprData)], vec![]);
    vs.sgpr_pc = Some(0);
    named.retain(|(stage, _)| *stage != GfxStage::Vertex);
    let mut ps = ps.unwrap();
    let words = |n: u32| (0..n).map(|k| Src::Chain(Chain { base: 0x10_0000, ops: vec![Op::Deref32(4 * k)] })).collect::<Vec<_>>();
    ps.gpu_res = vec![GpuRes { res: 0, kind: Kind::Image, words: words(8), table: false, written: false }, GpuRes { res: 1, kind: Kind::Sampler, words: words(4), table: false, written: false }];
    *r.script.borrow_mut() = Some(Ok((vs, Some(ps))));
    r.store = Store(Ok(bindless_program(named, vec![(GfxStage::Pixel, 0, 7), (GfxStage::Pixel, 1, 8)], vec![])));
    assert_eq!(r.auto(&regs), Verdict::Done);
    let log = r.take();
    let bind = tr::BIND_INFO_DWORDS as usize;
    assert!(log.contains(&format!("job Image out={} expect=7", 64)), "{log:#?}");
    assert!(log.contains(&format!("job Sampler out={} expect=8", 64 + bind)), "{log:#?}");
    assert_eq!(count(&log, "resolve "), 1, "{log:#?}");
    // The instance begins after the resolve, never before it.
    let resolve = log.iter().position(|x| x.starts_with("resolve ")).unwrap();
    let begin = log.iter().position(|x| x.starts_with("begin ")).unwrap();
    assert!(resolve < begin, "{log:#?}");
    // The CPU bound neither the image nor the sampler: the fixed layout pushes no descriptor at all.
    assert!(!log.iter().any(|l| l.starts_with("use image") && !l.ends_with(" Color")), "{log:#?}");
}

/// A GPU-written image in a program that is not in the bindless form is a named refusal (its image would be a descriptor of its
/// own set, which the CPU would have to write).
#[test]
fn a_gpu_written_image_in_a_program_that_is_not_bindless_is_refused_by_name() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    use resolve::{Chain, Kind, Op, Src};
    let mut r = rig();
    r.live = true;
    r.ring = 1;
    let regs = regs_with(0x10d0980000);
    script_textured(&mut r, 0x1000, 0x10_0100);
    if let Some(Ok((_, Some(ps)))) = r.script.borrow_mut().as_mut() {
        ps.gpu_res.push(GpuRes { res: 0, kind: Kind::Image, words: (0..8).map(|k| Src::Chain(Chain { base: 0x10_0000, ops: vec![Op::Deref32(4 * k)] })).collect(), table: false, written: false });
    }
    assert_eq!(r.auto(&regs), Verdict::Skip(resolve::refusal::NOT_BINDLESS));
    let log = r.take();
    assert!(count(&log, "begin ") == 0 && count(&log, "draw") == 0 && !r.lane.is_open(), "{log:#?}");
}

#[test]
fn a_draw_with_other_targets_ends_the_instance_and_begins_another() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
    assert_eq!(r.auto(&regs_with(0x10bf900000)), Verdict::Done);
    r.close();
    let log = r.take();
    assert_eq!((count(&log, "begin"), count(&log, "end"), count(&log, "draw")), (2, 2, 2), "{log:#?}");
    let end0 = log.iter().position(|l| l.starts_with("end")).unwrap();
    let begin1 = log.iter().rposition(|l| l.starts_with("begin")).unwrap();
    assert!(end0 < begin1);
}

#[test]
fn a_batch_that_closes_while_the_uses_are_declared_has_the_draw_recorded_in_the_new_one() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    // F1 of the live plan: an image use that waits on another queue closes the batch; the draw must be recorded into the batch that is open
    // after the uses, not into the (ended) one it took first.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.splits.set(1);
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
    r.close();
    let log = r.take();
    assert_eq!(count(&log, "batch closed"), 1, "{log:#?}");
    // (The first use is the one that waited: nothing was declared before it, so there is nothing to carry.)
    assert_eq!(log.iter().filter(|l| l.starts_with("use image")).count(), 2, "{log:#?}");
    let closed = log.iter().position(|l| l == "batch closed").unwrap();
    let begin = log.iter().position(|l| l.starts_with("begin")).unwrap();
    assert!(closed < begin, "the instance begins after the close: {log:#?}");
    assert!(log.iter().any(|l| l.starts_with("begin cb11 ")), "the rendering instance is in the new command buffer: {log:#?}");
    assert!(!log.iter().any(|l| l.starts_with("state cb1 ") || l.starts_with("draw cb1 ") || l.starts_with("end cb1 ")), "nothing is recorded into the old one: {log:#?}");
}

#[test]
fn a_batch_that_closes_again_carries_the_uses_again_and_the_draw_is_recorded_in_the_last_batch() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    // Two image uses (the texture and the colour target), both wait: the batch closes at each, the second carries the first.
    r.splits.set(2);
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
    r.close();
    let log = r.take();
    assert_eq!(count(&log, "batch closed"), 2, "{log:#?}");
    assert_eq!(log.iter().filter(|l| l.starts_with("use image")).count(), 3, "the texture is declared again with the second close: {log:#?}");
    assert!(log.iter().any(|l| l.starts_with("begin cb21 ")), "the instance is in the last batch: {log:#?}");
    assert!(!log.iter().any(|l| l.starts_with("draw cb1 ") || l.starts_with("draw cb11 ")), "{log:#?}");
}

#[test]
fn a_rendering_instance_ended_from_outside_the_lane_is_not_joined() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    // F2: a CP operation, a barrier or a batch end ended the instance (`DrawDevice::rendering_open`): the next draw begins another, it is
    // not recorded into the dead one.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let regs = regs_with(0x10d0980000);
    assert_eq!(r.auto(&regs), Verdict::Done);
    r.open.set(false);
    assert_eq!(r.auto(&regs), Verdict::Done);
    r.close();
    let log = r.take();
    assert_eq!(count(&log, "begin"), 2, "{log:#?}");
}

#[test]
fn a_device_that_cannot_start_a_draw_refuses_it_by_name_before_anything_is_recorded() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.start.set(Some("draw_ring_full"));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip("draw_ring_full"));
    let log = r.take();
    assert!(!log.iter().any(|l| l.starts_with("begin") || l.starts_with("draw") || l.starts_with("use ")), "{log:#?}");
}

#[test]
fn a_texture_the_instance_has_not_declared_splits_it() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    let regs = regs_with(0x10d0980000);
    script_textured(&mut r, 0x1000, 0x10_0100);
    assert_eq!(r.auto(&regs), Verdict::Done);
    // The same texture again goes on; another one cannot be declared inside a rendering instance.
    assert_eq!(r.auto(&regs), Verdict::Done);
    script_textured(&mut r, 0x2000, 0x10_0100);
    assert_eq!(r.auto(&regs), Verdict::Done);
    r.close();
    let log = r.take();
    assert_eq!((count(&log, "begin"), count(&log, "end"), count(&log, "draw")), (2, 2, 3), "{log:#?}");
    assert_eq!(count(&log, "texture"), 2, "a texture is resolved once per instance: {log:#?}");
}

#[test]
fn close_ends_the_instance_and_the_next_draw_begins_again() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let regs = regs_with(0x10d0980000);
    r.auto(&regs);
    r.close();
    r.close();
    assert!(!r.lane.is_open());
    r.auto(&regs);
    let log = r.take();
    assert_eq!((count(&log, "begin"), count(&log, "end")), (2, 1), "{log:#?}");
}

#[test]
fn a_new_command_buffer_starts_the_state_from_nothing() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let regs = regs_with(0x10d0980000);
    r.auto(&regs);
    r.close();
    // A read back made a new command buffer: nothing is known to be set in it.
    *r.cb.borrow_mut() = 2;
    r.auto(&regs);
    let log = r.take();
    assert_eq!(count(&log, "state cb1 old false"), 1);
    assert_eq!(count(&log, "state cb2 old false"), 1, "{log:#?}");
    assert!(log.iter().any(|l| l.starts_with("begin cb2")));
}

#[test]
fn close_forgets_the_emitted_state() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let regs = regs_with(0x10d0980000);
    r.auto(&regs);
    r.close();
    // The same command buffer handle, but recording was begun again after a submit: its state is undefined (Vulkan spec),
    // so the next draw sets all state from nothing.
    r.auto(&regs);
    r.close();
    let log = r.take();
    assert_eq!(count(&log, "state cb1 old false"), 2, "{log:#?}");
    assert_eq!(count(&log, "state cb1 old true"), 0, "{log:#?}");
}

#[test]
fn a_stage_whose_code_changed_in_a_later_frame_is_refused() {
    use super::code_changed;
    assert!(!code_changed(None, 7, 0), "first sight");
    assert!(!code_changed(Some((7, 0)), 9, 0), "another hash in the same frame is what a one-frame run always allowed");
    assert!(!code_changed(Some((7, 0)), 7, 3), "the same code in a later frame");
    assert!(code_changed(Some((7, 0)), 9, 3), "other code in a later frame");
}

#[test]
fn buffers_are_aligned_down_and_their_info_block_holds_the_bias() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    // The V# at guest 0x100110: arena offset 0x110, device alignment 256: bound at 0x100 with bias 0x10.
    script_textured(&mut r, 0x1000, 0x10_0110);
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
    let log = r.take();
    let desc = log.iter().find(|l| l.starts_with("desc")).unwrap();
    assert!(desc.contains("binding: 1") && desc.contains("offset: 256") && desc.contains("range: 80"), "{desc}");
    // The vertex stage's SGPR block: 32 user dwords, then block of resource 0 = [bias, stride, size, limit].
    let up = r.uploads.borrow()[0].clone();
    assert_eq!(&up[32..36], &[0x10, 4, 64, u32::MAX], "{up:?}");
    assert!(log.iter().any(|l| l == "sgpr_pc [0, 0]"), "{log:#?}");
    // The sampler and the view reach their bindings (S# word 0 is 2, ClampLastTexel: the fake store makes 7000 + word 0).
    assert!(desc.contains("Sampler { binding: 4, sampler: 0x1b5a }"), "{desc}");
    assert!(desc.contains("Image { binding: 3"), "{desc}");
}

/// A stage with one image (res 0, type 9 unless `ty` says otherwise) and one sampler (res 1), and these sampling uses.
fn uses_io(ty: u32, uses: Vec<(usize, usize, bool, u32)>) -> StageIo {
    let t = Resolved::Image(Tsharp::decode(&[0x1000, 0, 0, ty << 28, 0, 0, 0, 0]));
    let mut s = io(0xbb, vec![], vec![t, Resolved::Sampler([2, 0, 0, 0])]);
    s.sample_uses = uses;
    s
}

#[test]
fn sampler_uses_prove_plain_2d_only_when_every_use_is() {
    let plain = |s: &StageIo| s.uses_of(1, false, true).unwrap().plain_2d_only;
    assert!(plain(&uses_io(9, vec![(0, 1, true, 1)])));
    assert!(plain(&uses_io(9, vec![(0, 1, true, 1), (0, 1, true, 1)])));
    // A gather4 (not a plain image_sample), a dim other than 2D, a T# type other than 2D, and no use at all: no proof.
    assert!(!plain(&uses_io(9, vec![(0, 1, false, 1)])));
    assert!(!plain(&uses_io(9, vec![(0, 1, true, 1), (0, 1, false, 1)])));
    assert!(!plain(&uses_io(9, vec![(0, 1, true, 5)])));
    assert!(!plain(&uses_io(13, vec![(0, 1, true, 1)])));
    assert!(!plain(&uses_io(9, vec![])));
    // A use that is not in the stage's table (an instruction the plan could not place) gives no proof either.
    assert!(!plain(&uses_io(9, vec![(0, 1, true, u32::MAX)])));
    // Another sampler's uses do not count for this one.
    assert!(!plain(&uses_io(9, vec![(0, 0, true, 1)])));
    // The image resource is not a T# at all.
    assert!(!plain(&uses_io(9, vec![(1, 1, true, 1)])));
}

/// `non_volume` (the proof the z filter of an aniso S# is inert): every use samples a resolved T# that is not type 10 (3D) with an
/// instruction whose MIMG dim is not 3D (2); any other use, an unplaced instruction, an unresolved image or no use gives no proof.
#[test]
fn sampler_uses_prove_non_volume_when_every_use_is() {
    let nv = |s: &StageIo| s.uses_of(1, false, true).unwrap().non_volume;
    // 2D, 2D array and cube T#s with their own dims; a gather (not plain) is still a view that is not a volume.
    assert!(nv(&uses_io(9, vec![(0, 1, true, 1)])));
    assert!(nv(&uses_io(13, vec![(0, 1, true, 5)])));
    assert!(nv(&uses_io(11, vec![(0, 1, false, 3)])));
    assert!(nv(&uses_io(9, vec![(0, 1, true, 1), (0, 1, false, 1)])));
    // A volume T#, or an instruction with the 3D dim, is the proof's end.
    assert!(!nv(&uses_io(10, vec![(0, 1, true, 2)])));
    assert!(!nv(&uses_io(10, vec![(0, 1, true, 1)])));
    assert!(!nv(&uses_io(9, vec![(0, 1, true, 2)])));
    assert!(!nv(&uses_io(9, vec![(0, 1, true, 1), (0, 1, true, 2)])));
    // No use, an unplaced instruction, another sampler's use, and an image resource that is not a T#: no proof.
    assert!(!nv(&uses_io(9, vec![])));
    assert!(!nv(&uses_io(9, vec![(0, 1, true, u32::MAX)])));
    assert!(!nv(&uses_io(9, vec![(0, 0, true, 1)])));
    assert!(!nv(&uses_io(9, vec![(1, 1, true, 1)])));
    // Must change nothing: the plain 2D proof and the border mapping are what they were.
    let u = uses_io(9, vec![(0, 1, true, 1)]).uses_of(1, false, true).unwrap();
    assert!(u.plain_2d_only && u.border_dst_sel.is_none());
    // An image table: every resolved entry decides; a table with no resolved entry gives no proof.
    let table_io = |types: &[Option<u32>]| {
        let entries = types.iter().map(|t| t.map(|ty| Tsharp::decode(&[0x1000, 0, 0, ty << 28, 0, 0, 0, 0]))).collect();
        let mut s = io(0xbb, vec![], vec![Resolved::ImageTable(entries), Resolved::Sampler([2, 0, 0, 0])]);
        s.sample_uses = vec![(0, 1, true, 1)];
        s
    };
    assert!(table_io(&[Some(9), None, Some(13)]).uses_of(1, false, true).unwrap().non_volume);
    assert!(!table_io(&[Some(9), Some(10)]).uses_of(1, false, true).unwrap().non_volume);
    assert!(!table_io(&[None, None]).uses_of(1, false, true).unwrap().non_volume);
}

/// `border_table` (the colour of a type 3 S#, PAL `SQ_TEX_BORDER_COLOR_REGISTER`): nothing for any S# that is not type 3 (so every other sampler keeps its memo
/// entry), `Unneeded` for a type 3 S# that never clamps to its border, else what the stage read of the table entry (`StageIo::border_tables`) joined with the
/// views' one format and the made-up device report; an entry the reader did not give is `Unproven` (the decode then refuses `border_color_type`).
#[test]
fn sampler_uses_carry_the_border_table_only_for_a_type_3_sampler_that_clamps_to_its_border() {
    use crate::gpu::native_pass::rres_sampler::{BorderTable, TableColour};
    let rgba = [0x3f80_0000, 0, 0, 0x3f80_0000];
    let stage = |sampler: [u32; 4], entry: Option<Result<[u32; 4], BorderTable>>| {
        let mut s = uses_io(9, vec![(0, 1, true, 1)]);
        // (The identity DST_SEL: the border colour needs no component mapping, so no device swizzle report enters.)
        s.resources[0] = Resolved::Image(Tsharp::decode(&[0x1000, 0, 0, (9 << 28) | 0xfac, 0, 0, 0, 0]));
        s.resources[1] = Resolved::Sampler(sampler);
        s.border_tables = entry.map(|e| vec![(1, e)]).unwrap_or_default();
        s
    };
    let table = |s: &StageIo| s.uses_of(1, false, true).unwrap().border_table;
    let clamp = [6 | (6 << 3) | (6 << 6), 0, 0, 3 << 30];
    let wrap = [0, 0, 0, 3 << 30];
    // Every other border: nothing proved and nothing asked (must change nothing).
    for kind in 0..3u32 {
        assert_eq!(table(&stage([6, 0, 0, kind << 30], None)), BorderTable::Unproven);
    }
    assert_eq!(table(&stage(wrap, None)), BorderTable::Unneeded);
    // No entry from the reader: unproven.
    assert_eq!(table(&stage(clamp, None)), BorderTable::Unproven);
    // The made-up device decides the rest: absent, offered without a format, offered with the view format (the T# above is format 0, which has none).
    {
        let _g = crate::mem::test_state::device_report::set_custom_border(false, false, 0);
        assert_eq!(table(&stage(clamp, Some(Ok(rgba)))), BorderTable::NoDevice);
    }
    {
        let _g = crate::mem::test_state::device_report::set_custom_border(true, true, 4);
        assert_eq!(table(&stage(clamp, Some(Ok(rgba)))), BorderTable::Colour(TableColour { rgba, format: ash::vk::Format::UNDEFINED.as_raw() }));
        assert_eq!(table(&stage(clamp, Some(Err(BorderTable::NoBase)))), BorderTable::NoBase);
        assert_eq!(table(&stage(clamp, Some(Err(BorderTable::Unread)))), BorderTable::Unread);
        // The mapping of the border (`border_for`) follows the proof: a proven custom border is mapped as the opaque black one is.
        assert!(stage(clamp, Some(Ok(rgba))).uses_of(1, false, true).is_ok());
    }
    {
        let _g = crate::mem::test_state::device_report::set_custom_border(true, false, 4);
        assert_eq!(table(&stage(clamp, Some(Ok(rgba)))), BorderTable::FormatMixed, "no format-free feature and no known view format");
    }
}

/// `perf_mod` (the scale of the S# secondary LOD bias, RDNA2 ISA Table 46 "lod bias sec ... scaled by T#.perf_modulation"; T# word 5 bits
/// 22:20): asked of the resolved T#s only when the S# has a secondary bias; one value across every image of the sampler, else none; no
/// use or an unresolved image gives none. A sampler without a secondary bias keeps `perf_mod` None whatever its images hold, so its memo
/// entry is the one it always had (the must-change-nothing case).
#[test]
fn sampler_uses_carry_the_perf_mod_only_when_the_sampler_has_a_secondary_bias() {
    let t = |k: u32| Tsharp::decode(&[0x1000, 0, 0, 9 << 28, 0, k << 20, 0, 0]);
    let with_table = |sampler: [u32; 4], ks: &[Option<u32>]| {
        let mut s = io(0xbb, vec![], vec![Resolved::ImageTable(ks.iter().map(|k| k.map(t)).collect()), Resolved::Sampler(sampler)]);
        s.sample_uses = vec![(0, 1, true, 1)];
        s
    };
    let (sec, none) = ([2u32, 0, 1 << 14, 0], [2u32, 0, 0, 0]);
    let pm = |s: &StageIo| s.uses_of(1, false, true).unwrap().perf_mod;
    assert_eq!(pm(&with_table(sec, &[Some(7)])), Some(7));
    assert_eq!(pm(&with_table(sec, &[Some(0), None, Some(0)])), Some(0));
    assert_eq!(pm(&with_table(sec, &[Some(7), Some(6)])), None);
    assert_eq!(pm(&with_table(sec, &[None])), None);
    // A single image resource: its own T#.
    let mut one = io(0xbb, vec![], vec![Resolved::Image(t(5)), Resolved::Sampler(sec)]);
    one.sample_uses = vec![(0, 1, true, 1)];
    assert_eq!(pm(&one), Some(5));
    // No use of the sampler: nothing known.
    one.sample_uses = vec![];
    assert_eq!(pm(&one), None);
    // The same images under an S# without a secondary bias: None, and the rest of the uses are what they were.
    assert_eq!(pm(&with_table(none, &[Some(7)])), None);
    assert_eq!(pm(&with_table(none, &[Some(7), Some(6)])), None);
    let u = with_table(none, &[Some(7)]).uses_of(1, false, true).unwrap();
    assert!(u.non_volume && u.plain_2d_only == false);
}

/// A sampler held per pair (the translation reads its index from the pair's row: one S# with two image resources or an image table) scales
/// its secondary LOD bias (RDNA2 ISA Table 46: "lod bias sec ... scaled by T#.perf_modulation") by the perf_mod of each image's own T#
/// (T# word 5 bits 22:20): one sampler object for each (border mapping, perf_mod) its images need, whatever mix of perf_mods they hold; the
/// S# as a whole has no one value (a bind row's sampler of the fixed layout refuses by name). An image table's null slot (an entry with no
/// T#) takes the perf_mod of the table's first entry with one. The must-change-nothing case: an S# without a secondary bias has no perf_mod
/// anywhere and the keys it had.
#[test]
fn a_sampler_held_per_pair_takes_the_perf_mod_of_each_image() {
    let t = |k: u32| Tsharp::decode(&[0x1000, 0, 0, 9 << 28, 0, k << 20, 0, 0]);
    let (sec, none) = ([2u32, 0, 1 << 14, 0], [2u32, 0, 0, 0]);
    let build = |s: [u32; 4], table: Vec<Option<Tsharp>>| {
        let mut io = io(0xbb, vec![], vec![Resolved::Image(t(7)), Resolved::Image(t(0)), Resolved::ImageTable(table), Resolved::Sampler(s)]);
        io.sample_uses = vec![(0, 3, true, 1), (1, 3, true, 1), (2, 3, true, 1)];
        io.pairs = (0..3).map(|img| PairRow { img, smp: 3, at: 100 + 2 * img, table: img == 2, over_column: 1, plain: true, compare: true }).collect();
        io
    };
    let keys = |io: &StageIo, p: usize| io.pair_uses(&io.pairs[p]).unwrap().into_iter().map(|(k, u)| {
        assert_eq!((u.perf_mod, u.border_dst_sel), (k.1, k.0), "the key is what the sampler is made under");
        k
    }).collect::<Vec<_>>();
    let io = build(sec, vec![Some(t(5)), None, Some(t(3)), Some(t(5))]);
    assert!(io.paired(true, 3));
    assert_eq!(io.uses_of(3, false, true).unwrap().perf_mod, None, "no one value for the S# across images of 7, 0, 5 and 3");
    assert_eq!(keys(&io, 0), vec![(None, Some(7), 0)]);
    assert_eq!(keys(&io, 1), vec![(None, Some(0), 0)]);
    assert_eq!(keys(&io, 2), vec![(None, Some(5), 0), (None, Some(3), 0)], "the null slot takes the first entry's perf_mod");
    assert_eq!(io.null_perf(3, io.table(2).unwrap()), Some(5));
    // Entries that agree: one object. A table with no entry that has a T#: the null slot has none to take (the decode refuses by name).
    assert_eq!(keys(&build(sec, vec![Some(t(2)), None, Some(t(2))]), 2), vec![(None, Some(2), 0)]);
    assert_eq!(keys(&build(sec, vec![None, None]), 2), vec![(None, None, 0)]);
    // An S# without a secondary bias: no perf_mod anywhere, one key for each pair.
    let io = build(none, vec![Some(t(5)), None, Some(t(3))]);
    for p in 0..3 {
        assert_eq!(keys(&io, p), vec![(None, None, 0)], "pair {p}");
    }
    // An image the device reads (no T# here) has no perf_mod to give: its sampler refuses by name where it is made.
    let mut io = build(sec, vec![Some(t(5))]);
    io.resources[1] = Resolved::Image(t(0));
    io.resources[0] = Resolved::Sampler(sec);
    assert_eq!(keys(&io, 0), vec![(None, None, 0)]);
}

/// `force_degamma` (S# word 0 bit 20, RDNA2 ISA Table 46: "force format to srgb if data_format allows") is read by the sampler of a stage only when
/// every image resource it samples is read through force-degamma samplers alone (`ImageUses::srgb_view`: the view is the sRGB twin of the
/// format); an image that is also read another way is `texture_force_degamma_mixed_uses`, and so is a sampler no instruction uses. An S#
/// without the bit has `degamma_view` false whatever its images are (the must-change-nothing case: the proof is read for the bit only).
#[test]
fn a_force_degamma_sampler_is_read_only_when_all_its_images_are_viewed_as_srgb() {
    let t = || Tsharp::decode(&[0x1000, 0, 0, 9 << 28, 0, 0, 0, 0]);
    let (set, clear) = ([2u32 | (1 << 20), 0, 0, 0], [2u32, 0, 0, 0]);
    let srgb = ImageUses { sample: true, degamma: true, ..Default::default() };
    let mixed = ImageUses { no_degamma: true, ..srgb };
    let plain = ImageUses { sample: true, ..Default::default() };
    let build = |s: [u32; 4], uses: [ImageUses; 2]| {
        let mut io = io(0xbb, vec![], vec![Resolved::Image(t()), Resolved::Image(t()), Resolved::Sampler(s)]);
        io.sample_uses = vec![(0, 2, true, 1), (1, 2, true, 1)];
        io.image_uses = uses.to_vec();
        io
    };
    let degamma = |io: &StageIo| io.uses_of(2, false, true).map(|u| u.degamma_view);
    assert_eq!(degamma(&build(set, [srgb, srgb])), Ok(true));
    assert_eq!(degamma(&build(set, [srgb, mixed])), Err(crate::gpu::native_frame::images::name::TEXTURE_DEGAMMA_MIXED));
    assert_eq!(degamma(&build(set, [srgb, plain])), Err(crate::gpu::native_frame::images::name::TEXTURE_DEGAMMA_MIXED));
    assert_eq!(degamma(&build(set, [plain, plain])), Err(crate::gpu::native_frame::images::name::TEXTURE_DEGAMMA_MIXED));
    let mut unused = build(set, [srgb, srgb]);
    unused.sample_uses.clear();
    assert_eq!(degamma(&unused), Err(crate::gpu::native_frame::images::name::TEXTURE_DEGAMMA_MIXED));
    // No bit: false, whatever the images are, and the rest of the uses are what they were.
    for uses in [[srgb, srgb], [srgb, mixed], [plain, plain]] {
        assert_eq!(degamma(&build(clear, uses)), Ok(false));
    }
    let u = build(clear, [plain, plain]).uses_of(2, false, true).unwrap();
    assert!(u.non_volume && !u.degamma_view && u.perf_mod.is_none());
    // A paired sampler is read the same way (every image resource of the S#).
    let mut paired = build(set, [srgb, srgb]);
    paired.pairs = (0..2).map(|img| PairRow { img, smp: 2, at: 100 + 2 * img, table: false, over_column: 0, plain: true, compare: false }).collect();
    assert!(paired.pair_uses(&paired.pairs[0]).unwrap().iter().all(|(_, u)| u.degamma_view));
    paired.image_uses[1] = plain;
    assert_eq!(paired.pair_uses(&paired.pairs[0]).unwrap_err(), crate::gpu::native_frame::images::name::TEXTURE_DEGAMMA_MIXED);
}

/// One image (res 0) whose T# has `dst_sel` and one sampler (res 1) of this border type (S# word 3, bits 30 and 31), one plain sample.
fn border_io(dst_sel: u32, border: u32) -> StageIo {
    let t = Resolved::Image(Tsharp::decode(&[0x1000, 0, 0, (9 << 28) | dst_sel, 0, 0, 0, 0]));
    let mut s = io(0xbb, vec![], vec![t, Resolved::Sampler([2, 0, 0, border << 30])]);
    s.sample_uses = vec![(0, 1, true, 1)];
    s
}

/// Vulkan leaves an opaque black border undefined under a view whose components are not the identity unless the sampler carries the
/// view's mapping (`borderColorSwizzle`): the sampler a plain or a comparing use takes names the view's DST_SEL (the sampler object is
/// made by the images, which refuses by name on a device without the feature). A border that is not opaque black, and the identity
/// DST_SEL, need nothing.
#[test]
fn an_opaque_black_border_under_a_swizzled_view_needs_the_border_mapping() {
    // A device that reads the view's own mapping needs none from the sampler: the report is made up false for this test.
    let _device = crate::mem::test_state::device_report::set_border_from_image(false);
    const IDENTITY: u32 = 0xfac;
    for compare in [false, true] {
        assert_eq!(border_io(0x1a4, 1).uses_of(1, compare, true).unwrap().border_dst_sel, Some((0x1a4, false)));
        for border in [0, 2] {
            assert_eq!(border_io(0x1a4, border).uses_of(1, compare, true).unwrap().border_dst_sel, None);
        }
        assert_eq!(border_io(IDENTITY, 1).uses_of(1, compare, true).unwrap().border_dst_sel, None);
    }
}

/// Two image resources (res 0 and 1) and an image table (res 2) of entries with three different DST_SELs, one sampler (res 3) of this
/// border type, used with all three: the translation holds the sampler per pair.
fn pair_io(border: u32) -> StageIo {
    let image = |dst: u32| Tsharp::decode(&[0x1000, 0, 0, (9 << 28) | dst, 0, 0, 0, 0]);
    let table = vec![Some(image(0xfac)), None, Some(image(0x1a4)), Some(image(0xfac)), Some(image(0x1a4))];
    let mut s = io(0xbb, vec![], vec![Resolved::Image(image(0xfac)), Resolved::Image(image(0x1a4)), Resolved::ImageTable(table), Resolved::Sampler([2, 0, 0, border << 30])]);
    s.sample_uses = vec![(0, 3, true, 1), (1, 3, true, 1), (2, 3, true, 1)];
    s.pairs = (0..3).map(|img| PairRow { img, smp: 3, at: 100 + 2 * img, table: img == 2, over_column: 1, plain: true, compare: true }).collect();
    s
}

/// The same opaque black S# on two images whose views need different border mappings (the 4-2 compare sampler of two views, R,0,0,1 and
/// R,R,R,R) takes a sampler object of each mapping, for the plain and the comparing form alike; a table takes one for each mapping among
/// its entries, and none for an entry with no T#. A border that is not opaque black needs the unmapped sampler alone.
#[test]
fn a_sampler_held_per_pair_takes_the_mapping_of_each_use() {
    // A device that reads the view's own mapping needs none from the sampler: the report is made up false for this test.
    let _device = crate::mem::test_state::device_report::set_border_from_image(false);
    let io = pair_io(1);
    assert!(io.paired(true, 3) && !io.paired(true, 0) && !io.paired(false, 3));
    // Not a bind row's: every S# border mapping comes from its pair.
    assert_eq!(io.uses_of(3, true, true).unwrap().border_dst_sel, None);
    let maps = |io: &StageIo, p: &PairRow| io.pair_uses(p).unwrap().into_iter().map(|(m, u)| (m.0, u.border_dst_sel)).collect::<Vec<_>>();
    assert_eq!(maps(&io, &io.pairs[0]), vec![(None, None)]);
    assert_eq!(maps(&io, &io.pairs[1]), vec![(Some((0x1a4, false)), Some((0x1a4, false)))]);
    assert_eq!(maps(&io, &io.pairs[2]), vec![(None, None), (Some((0x1a4, false)), Some((0x1a4, false)))]);
    for border in [0, 2] {
        let io = pair_io(border);
        for p in &io.pairs {
            assert_eq!(maps(&io, p).len(), 1, "border {border}");
        }
        assert_eq!(io.pair_uses(&io.pairs[1]).unwrap()[0].0, (None, None, 0));
    }
}

/// An opaque black S# with an image whose T# the device reads has no mapping the CPU can choose: the named refusal, never an unmapped
/// sampler; with another border colour no mapping is needed. An S# the device reads is no `Resolved::Sampler`: it needs the refusal too
/// only when an image is not the identity (the draw lane checks that where it writes the resolver's jobs).
#[test]
fn a_border_mapping_for_an_image_the_device_reads_is_the_named_refusal() {
    let io = pair_io(1);
    assert_eq!(io.border_for(3, None), Err(refusal::SAMPLER_BORDER_MAP_GPU_RESOLVED));
    assert_eq!(pair_io(2).border_for(3, None), Ok(None));
    assert_eq!(pair_io(0).border_for(3, None), Ok(None));
    // A sampler that is not a CPU-read S# (`io.sampler` fails for it): nothing here maps.
    assert_eq!(io.border_for(0, None), Ok(None));
}

/// A stage in the fixed layout (no pair rows: one binding for an S#) whose images need different mappings of it is the named refusal;
/// images that agree, or one image, take the one mapping.
#[test]
fn a_fixed_layout_sampler_whose_images_need_different_mappings_is_refused() {
    // A device that reads the view's own mapping needs none from the sampler: the report is made up false for this test.
    let _device = crate::mem::test_state::device_report::set_border_from_image(false);
    let mut io = pair_io(1);
    io.pairs.clear();
    io.sample_uses = vec![(0, 3, true, 1), (1, 3, true, 1)];
    assert_eq!(io.uses_of(3, false, false).unwrap_err(), refusal::SAMPLER_BORDER_FIXED_LAYOUT);
    io.sample_uses = vec![(1, 3, true, 1)];
    assert_eq!(io.uses_of(3, false, false).unwrap().border_dst_sel, Some((0x1a4, false)));
    io.sample_uses = vec![(0, 3, true, 1)];
    assert_eq!(io.uses_of(3, false, false).unwrap().border_dst_sel, None);
}

#[test]
fn the_sampler_store_sees_the_draws_proof() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    for (proved, want) in [(true, "Sampler { binding: 4, sampler: 0x1f42 }"), (false, "Sampler { binding: 4, sampler: 0x1b5a }")] {
        let mut r = rig();
        let (vs, mut ps, named) = textured(0x1000, 0x10_0100);
        if proved {
            ps.as_mut().unwrap().sample_uses = vec![(0, 1, true, 1)];
        }
        *r.script.borrow_mut() = Some(Ok((vs, ps)));
        r.store = Store(Ok(program(named, true)));
        assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
        let log = r.take();
        let desc = log.iter().find(|l| l.starts_with("desc")).unwrap();
        assert!(desc.contains(want), "{desc}");
    }
}

#[test]
fn hw_bounds_ends_an_unchecked_buffer_where_its_checks_did() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    let (mut vs, ps, named) = textured(0x1000, 0x10_0110);
    vs.hw_bounds = true;
    vs.unchecked_res = 1;
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    r.store = Store(Ok(program(named, true)));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
    let log = r.take();
    let desc = log.iter().find(|l| l.starts_with("desc")).unwrap();
    // bias 0x10: range (0x10 + 64) = 80, exact = (0x10 & !3) + 64 = 80.
    assert!(desc.contains("range: 80"), "{desc}");
}

/// A draw on a queue whose NUM_INSTANCES was never set (`CommandCtx::num_instances_set` false) is refused by name before it plans or prepares anything and
/// records nothing; the same draw with it set is drawn.
#[test]
fn a_draw_on_a_queue_whose_num_instances_was_never_set_is_refused_by_name_and_draws_nothing() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let regs = regs_with(0x10d0980000);
    for opcode in [op::DRAW_INDEX_AUTO, op::DRAW_INDEX_2, op::DRAW_INDEX_OFFSET_2, op::DRAW_INDIRECT, op::DRAW_INDEX_INDIRECT] {
        let at = At { queue: 0, submit: 1, packet: 0x2000, seq: r.seq };
        let c = CommandCtx {
            queue: at.queue,
            submit: at.submit,
            seq: at.seq,
            opcode,
            at: 0x2000,
            payload: &[3, 2],
            regs: &regs,
            index_base: 0,
            index_count: 0,
            draw_indirect_base: 0,
            dispatch_indirect_base: 0,
            bases_unknown: 0,
            num_instances: 1,
            num_instances_set: false,
            predicated: false,
            instance_ids: None,
        };
        let io = Io { arena: &r.arena, rec: &mut r.rec, holes: &mut r.holes };
        let mut cx = Ctx::replay(io, &mut r.imgs, &r.store, &mut r.unrun);
        let verdict = r.lane.draw(&at, &c, &mut cx);
        assert_eq!(verdict, Verdict::Skip(refusal::NUM_INSTANCES_UNSET), "{opcode:#x}");
    }
    assert_eq!(count(&r.take(), "draw cb"), 0, "nothing drawn");
    // Must change nothing: with the flag set the same draw is drawn.
    assert_eq!(r.auto(&regs), Verdict::Done);
}

#[test]
fn only_draw_index_auto_with_one_instance_and_no_predicate_is_drawn() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let regs = regs_with(0x10d0980000);
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_2, &[3, 0], 1, false), Verdict::SkipDetail(refusal::DRAW_OPCODE_UNSUPPORTED, op::DRAW_INDEX_2));
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_AUTO, &[3, 2], 1, true), Verdict::Skip(refusal::DRAW_PREDICATED));
    // Two instances are vkCmdDraw's instance count: NUM_INSTANCES is RADV's instanceCount.
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_AUTO, &[3, 2], 2, false), Verdict::Done);
    r.close();
    assert!(r.take().iter().any(|l| l.starts_with("draw cb") && l.ends_with(" 3 x2")));
    // The other forms refuse by name, with the opcode.
    for opcode in [op::DRAW_INDEX_MULTI_AUTO, op::DRAW_INDIRECT_MULTI] {
        assert_eq!(r.draw(&regs, opcode, &[3, 2], 1, false), Verdict::SkipDetail(refusal::DRAW_OPCODE_UNSUPPORTED, opcode));
    }
    assert_eq!(r.holes.0.len(), 4);
    // A draw of no vertices records nothing and is no hole.
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_AUTO, &[0, 2], 1, false), Verdict::Done);
    assert_eq!(r.holes.0.len(), 4);
    assert!(r.take().is_empty());
}

#[test]
fn a_stage_that_does_not_prepare_is_named() {
    let mut r = rig();
    *r.script.borrow_mut() = Some(Err(refusal::STAGE_PREPARE_FAILED));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(refusal::STAGE_PREPARE_FAILED));
}

#[test]
fn bindings_this_lane_does_not_bind_refuse_by_name() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    for (kind, name) in [
        (BindingKind::Gds, "binding_kind_unsupported:gds"),
        (BindingKind::CompareSampler(0), refusal::COMPARE_SAMPLER),
        (BindingKind::StorageImageMips(0), "binding_kind_unsupported:storage_image_mips"),
        (BindingKind::ImageAlt(0), "binding_kind_unsupported:image_alt"),
    ] {
        let mut r = rig();
        let vs = io(0xaa, vec![bind(0, kind)], vec![]);
        *r.script.borrow_mut() = Some(Ok((vs, Some(io(0xbb, vec![], vec![])))));
        assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(name), "{kind:?}");
    }
    let mut r = rig();
    let mut vs = io(0xaa, vec![], vec![]);
    vs.address_mode = true;
    *r.script.borrow_mut() = Some(Ok((vs, Some(io(0xbb, vec![], vec![])))));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(refusal::ADDRESS_MODE));
}

#[test]
fn compare_sampler_requires_a_pair_and_the_exact_store_slot() {
    let mut stage = io(0, vec![bind(3, BindingKind::CompareSampler(0))], vec![]);
    assert_eq!(stage.items().unwrap_err(), refusal::COMPARE_SAMPLER);
    stage.compare_pairs.push((1, 0));
    let items = stage.items().unwrap();
    assert!(matches!(items.as_slice(), [Item::CompareSampler { binding: 3, res: 0 }]));

    let mut program = program(vec![named(GfxStage::Pixel, 0, BindKind::Sampler)], true);
    assert_eq!(check_program(&program, GfxStage::Pixel, &items), Err(refusal::STORE_BINDINGS_DIFFER));
    Arc::get_mut(&mut program).unwrap().compare_samplers.push((GfxStage::Pixel, 0, 3));
    assert_eq!(check_program(&program, GfxStage::Pixel, &items), Ok(()));
}

/// A bindless program's comparing sampler is an element of the table's sampler array, as a plain sampler is: the stage's own
/// binding number (the push-set form's) names nothing of it, the stored row of the array does.
#[test]
fn a_bindless_comparing_sampler_is_named_by_its_stored_array_row() {
    let mut stage = io(0, vec![bind(55, BindingKind::CompareSampler(13))], vec![]);
    stage.compare_pairs.push((1, 13));
    let items = stage.items().unwrap();
    assert!(matches!(items.as_slice(), [Item::CompareSampler { binding: 55, res: 13 }]));
    // The array's row for resource 13 (binding 0, not the stage's 55): named.
    let program = bindless_program(Vec::new(), vec![(GfxStage::Pixel, 13, 0)], Vec::new());
    assert_eq!(check_program(&program, GfxStage::Pixel, &items), Ok(()));
    // A row of another resource, or of the other stage: the store does not name this one.
    let other = bindless_program(Vec::new(), vec![(GfxStage::Pixel, 12, 0), (GfxStage::Vertex, 13, 0)], Vec::new());
    assert_eq!(check_program(&other, GfxStage::Pixel, &items), Err(refusal::STORE_BINDINGS_DIFFER));
}

/// A pixel stage with a loop: its SGPR block and the translation's watchdog binding.
fn looped(binding: u32) -> (StageIo, Option<StageIo>) {
    (io(0xaa, vec![], vec![]), Some(io(0xbb, vec![bind(2, BindingKind::SgprData), bind(binding, BindingKind::Watchdog)], vec![])))
}

#[cfg(feature = "loop-watchdog")]
fn watchdog_descs(log: &[String]) -> Vec<String> {
    log.iter().filter(|l| l.starts_with("desc ") && l.contains("binding: 3")).cloned().collect()
}

#[test]
#[cfg(feature = "loop-watchdog")]
fn a_stage_with_a_loop_takes_a_zeroed_slot_of_the_lanes_watchdog_buffer_for_each_draw() {
    let mut r = rig();
    let mut p = (*program(vec![], true)).clone();
    p.watchdogs = vec![(GfxStage::Pixel, 3)];
    r.store = Store(Ok(Arc::new(p)));
    *r.script.borrow_mut() = Some(Ok(looped(3)));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
    let log = r.take();
    let whole = WATCHDOG_SLOTS * WATCHDOG_SLOT_BYTES;
    // Zeroed once, before the first rendering instance; declared written when the instance begins.
    let fills: Vec<&String> = log.iter().filter(|l| l.starts_with("fill ")).collect();
    assert_eq!(fills, [&format!("fill buffer 777 0x0+{whole:#x} 0")]);
    assert!(log.iter().position(|l| l.starts_with("fill ")) < log.iter().position(|l| l.starts_with("begin ")));
    assert_eq!(log.iter().filter(|l| **l == format!("use buffer 0x0+{whole:#x} Write")).count(), 1, "one declaration for the instance both draws share");
    let descs = watchdog_descs(&log);
    assert_eq!(descs.len(), 2);
    assert!(descs[0].contains("offset: 0, range: 144"), "{}", descs[0]);
    assert!(descs[1].contains(&format!("offset: {WATCHDOG_SLOT_BYTES}, range: 144")), "{}", descs[1]);
    // A stopped loop is named at the frame's end by its slot's draw and the program address its record holds.
    let mut bytes = vec![0u8; 2 * WATCHDOG_SLOT_BYTES as usize];
    let at = WATCHDOG_SLOT_BYTES as usize;
    bytes[at..at + 4].copy_from_slice(&3u32.to_le_bytes());
    bytes[at + 4..at + 8].copy_from_slice(&0x89be_d400u32.to_le_bytes());
    bytes[at + 8..at + 12].copy_from_slice(&0x10u32.to_le_bytes());
    r.rec.readback = Some(bytes);
    let mut cx = Ctx::replay(Io { arena: &r.arena, rec: &mut r.rec, holes: &mut r.holes }, &mut r.imgs, &r.store, &mut r.unrun);
    r.lane.frame_end(&mut cx);
    let holes: Vec<String> = r.holes.0.iter().map(|h| h.to_string()).collect();
    assert_eq!(holes, ["hole loop_watchdog_stopped 0x1089bed400 q0 #3"]);
}

#[test]
fn a_frame_with_no_loop_has_no_watchdog_buffer_use_and_no_readback() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    *r.script.borrow_mut() = Some(Ok((io(0xaa, vec![], vec![]), Some(io(0xbb, vec![bind(2, BindingKind::SgprData)], vec![])))));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
    let log = r.take();
    assert!(!log.iter().any(|l| l.starts_with("fill ") || l.contains("Write")), "{log:?}");
    let mut cx = Ctx::replay(Io { arena: &r.arena, rec: &mut r.rec, holes: &mut r.holes }, &mut r.imgs, &r.store, &mut r.unrun);
    r.lane.frame_end(&mut cx);
    assert!(r.holes.0.is_empty());
}

#[test]
#[cfg(feature = "loop-watchdog")]
fn a_watchdog_binding_the_store_did_not_name_is_store_bindings_differ_and_a_readback_that_fails_is_a_hole() {
    let mut r = rig();
    *r.script.borrow_mut() = Some(Ok(looped(3)));
    // The program names none (no watchdog row in its recipe).
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(refusal::STORE_BINDINGS_DIFFER));
    // Named at another slot: the same refusal.
    let mut p = (*program(vec![], true)).clone();
    p.watchdogs = vec![(GfxStage::Pixel, 4)];
    r.store = Store(Ok(Arc::new(p.clone())));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(refusal::STORE_BINDINGS_DIFFER));
    p.watchdogs = vec![(GfxStage::Pixel, 3)];
    r.store = Store(Ok(Arc::new(p)));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
    // No read back possible (the fake's default): the frame names it.
    let mut cx = Ctx::replay(Io { arena: &r.arena, rec: &mut r.rec, holes: &mut r.holes }, &mut r.imgs, &r.store, &mut r.unrun);
    r.lane.frame_end(&mut cx);
    assert_eq!(r.holes.0.last().map(|h| h.name.as_str()), Some("loop_watchdog_unread"));
}

/// A default build binds no watchdog and reads none back: a stage whose translation has one is refused by name, with
/// nothing recorded for it.
#[test]
#[cfg(not(feature = "loop-watchdog"))]
fn a_stage_with_a_watchdog_binding_is_refused_by_name_in_a_default_build() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    *r.script.borrow_mut() = Some(Ok(looped(3)));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(cs_refusal::LOOP_WATCHDOG_NOT_BUILT));
    let log = r.take();
    assert!(!log.iter().any(|l| l.starts_with("fill ") || l.starts_with("desc ")), "{log:?}");
}

/// A pixel stage that stores to one image (res 0, binding 3).
fn storing(texture_word: u32) -> (StageIo, Option<StageIo>) {
    let mut ps = io(0xbb, vec![bind(2, BindingKind::SgprData), bind(3, BindingKind::StorageImage(0))], vec![tsharp(texture_word)]);
    ps.written = vec![true];
    (io(0xaa, vec![], vec![]), Some(ps))
}

fn storing_rig(early_tests: bool) -> Rig {
    storing_rig_declaring(early_tests, rdna::translate::TestsDeclare::Nothing)
}

/// `storing_rig` whose stored pixel stage declares the order of the tests `declares` (`Spec::tests_declare`).
fn storing_rig_declaring(early_tests: bool, declares: rdna::translate::TestsDeclare) -> Rig {
    let mut r = rig();
    let mut p = (*program(vec![], true)).clone();
    p.storage_images = vec![(GfxStage::Pixel, 0, 3)];
    p.ps_early_tests = early_tests;
    p.ps_tests_declare = declares;
    r.store = Store(Ok(Arc::new(p)));
    *r.script.borrow_mut() = Some(Ok(storing(0x1234)));
    r
}

#[test]
fn skipped_draw_storage_requires_one_proven_output_including_cleanup() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = 0x30_0000;
    let words = good_t(base);
    let marker = format!("storage refusal {words:?}");
    for case in ["sole", "target", "vertex", "second", "stale", "stale_vertex", "unknown"] {
        let mut r = storing_rig(true);
        let mut regs = regs_with(0x10d0980000);
        if case != "target" { set(&mut regs, 0x28238, 0); }
        let (mut vs, ps) = storing(0);
        let mut ps = ps.unwrap();
        ps.resources[0] = Resolved::Image(Tsharp::decode(&words));
        match case {
            "vertex" => vs.unbounded_store = Some("store_global_vaddr"),
            "second" => {
                ps.resources.push(vsharp(0x10_0100, 16));
                ps.written.push(true);
            }
            "unknown" => { r.unrun.raise("unknown_writer"); }
            "stale" | "stale_vertex" => {
                let stage = if case == "stale" { &mut ps } else { &mut vs };
                stage.reads.push((0x10_0100, 32));
                r.unrun.note(GuestRange { base: 0x10_0100, len: 4 });
            }
            _ => {}
        }
        *r.script.borrow_mut() = Some(Ok((vs, Some(ps))));
        r.store = Store(Err(hole::STORE_MISS));
        assert_eq!(r.auto(&regs), Verdict::Skip(hole::STORE_MISS), "{case}");
        assert_eq!(r.imgs.writes.iter().filter(|&&w| w == ("refused", base)).count(), 2, "{case}");
        assert_eq!(r.take().iter().filter(|s| **s == marker).count(), if case == "sole" { 2 } else { 0 }, "{case}");
        assert!(r.unrun.images.overlaps(base, base + 1), "{case}");
    }
    // Replay without a prepared pair must prove all words, even when the missing trailing word would be zero.
    for n in [7, 8] {
        let mut r = indexed_rig();
        let mut regs = regs_with(0x10d0980000);
        set(&mut regs, 0x28238, 0);
        *r.script.borrow_mut() = Some(Err(refusal::STAGE_PREPARE_FAILED));
        let mut store = code_buffer_store();
        store.kind = rdna::analysis::ResKind::Image;
        store.dwords = words[..n].iter().copied().map(rdna::analysis::Prov::Const).collect();
        CODE_ONLY.with(|c| *c.borrow_mut() = Some(Ok(vec![store])));
        let result = r.auto(&regs);
        CODE_ONLY.with(|c| *c.borrow_mut() = None);
        assert!(matches!(result, Verdict::Skip(_)));
        assert_eq!(r.take().contains(&marker), n == 8);
        assert!(r.imgs.writes.contains(&("refused", base)));
    }
}

#[test]
fn a_pixel_stage_that_stores_to_an_image_binds_it_for_writing_and_the_store_hears_of_it() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = storing_rig(true);
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x2880C, 1 << 12);
    set(&mut regs, 0x28800, 1);
    assert_eq!(r.auto(&regs), Verdict::Done);
    let log = r.take();
    assert!(log.contains(&"texture 0x1234".to_string()), "{log:?}");
    assert!(log.contains(&format!("use image {} Write", 0x1234)), "{log:?}");
    assert!(log.iter().any(|l| l.starts_with("desc ") && l.contains("StorageImage { binding: 3, view: 0x1234 }")), "{log:?}");
    assert!(r.imgs.writes.contains(&("written", 0x1234 << 8)), "{:?}", r.imgs.writes);
}

#[test]
fn a_store_to_an_image_without_the_early_tests_needs_tests_that_cannot_reject() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    // No early tests built, none asked: depth and stencil tests off, or depth ALWAYS, can reject nothing.
    for dctl in [0u32, 2 | (7 << 4)] {
        let mut r = storing_rig(false);
        let mut regs = regs_with(0x10d0980000);
        set(&mut regs, 0x28800, dctl);
        assert_eq!(r.auto(&regs), Verdict::Done, "dctl {dctl:#x}");
    }
    // A stencil test, a depth test that is not ALWAYS, depth bounds, over the planes they test: refused by name, and the image is named
    // refused. (With no plane bound they test nothing: `a_draw_with_no_attachment_...`.)
    for (dctl, stencil) in [(1u32, true), (2 | (3 << 4), false), (8, false)] {
        let mut r = storing_rig(false);
        let regs = regs_with_depth(0x10d0980000, dctl, stencil);
        assert_eq!(r.auto(&regs), Verdict::Skip(refusal::PS_STORE_TEST_ORDER), "dctl {dctl:#x}");
        assert!(r.imgs.writes.contains(&("refused", 0x1234 << 8)), "{:?}", r.imgs.writes);
    }
    // Must change nothing for a colour draw with no plane bound: the tests that cannot reject nothing now.
    for dctl in [1u32, 2 | (3 << 4), 8] {
        let mut r = storing_rig(false);
        let mut regs = regs_with(0x10d0980000);
        set(&mut regs, 0x28800, dctl);
        assert_eq!(r.auto(&regs), Verdict::Done, "dctl {dctl:#x}, no plane bound");
    }
    // The draw's own DEPTH_BEFORE_SHADER must be what the stored stage was built with, either way.
    let mut r = storing_rig(false);
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x2880C, 1 << 12);
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::PS_EARLY_TESTS_DIFFER));
    let mut r = storing_rig(true);
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(refusal::PS_EARLY_TESTS_DIFFER));
}

/// The order of the depth and stencil tests against a pixel program that writes memory (`targets::ps_order`, cgimgpsorder): a store to an image that
/// the tests may reject is judged by the order the program carries. LATE_Z, RE_Z and EXEC_ON_HIER_FAIL give the late order (Vulkan's default, which
/// is the hardware's), and an early-then-late order the program declares gives the hardware's order too (its early form must be what the draw's own
/// word makes: `ps_shader_control_differs`). A program that writes no memory is judged as it was, and a stage whose memory writes are not known
/// is refused by name.
#[test]
fn a_pixel_program_that_writes_memory_takes_the_order_of_the_tests_its_word_names() {
    use rdna::translate::TestsDeclare;
    let run = |writes: Option<bool>, shader: u32, declares: TestsDeclare| {
        let mut r = storing_rig_declaring(false, declares);
        let (vs, ps) = storing(0x1234);
        let mut ps = ps.unwrap();
        ps.writes_memory = writes;
        *r.script.borrow_mut() = Some(Ok((vs, Some(ps))));
        let mut regs = regs_with_depth(0x10d0980000, 1, true);
        set(&mut regs, 0x2880C, shader);
        r.auto(&regs)
    };
    // (Z_ORDER bits 5:4, EXEC_ON_HIER_FAIL bit 9, EXEC_ON_NOOP bit 10, KILL_ENABLE bit 6.)
    let late = 0u32;
    let early_then_late = (1 << 4) | (1 << 10);
    let rez = (2 << 4) | (1 << 10);
    let early_then_rez = (3 << 4) | (1 << 10);
    let hier_fail = (1 << 4) | (1 << 9) | (1 << 10);
    let kill = early_then_late | (1 << 6);
    let nothing = TestsDeclare::Nothing;
    // Must change nothing: a program that writes no memory under any Z_ORDER still has its store to an image refused for the tests that may reject.
    for w in [late, early_then_late, rez, early_then_rez, hier_fail] {
        assert_eq!(run(Some(false), w, nothing), Verdict::Skip(refusal::PS_STORE_TEST_ORDER), "word {w:#x}");
    }
    // The late order for a program that writes memory: LATE_Z, RE_Z and EXEC_ON_HIER_FAIL with any Z_ORDER, nothing declared, no refusal.
    for w in [late, rez, hier_fail, hier_fail | (3 << 4)] {
        assert_eq!(run(Some(true), w, nothing), Verdict::Done, "word {w:#x}");
    }
    // Early then late (Z_ORDER 1 and 3, EXEC_ON_HIER_FAIL clear): the declaration the program carries is the hardware's order. (No device is up in
    // a unit test, so the offer is absent: the early form where the program cannot kill, else the late fallback with nothing declared, counted.)
    for w in [early_then_late, early_then_rez, 1 << 4] {
        assert_eq!(run(Some(true), w, TestsDeclare::EarlyFragmentTests), Verdict::Done, "word {w:#x}");
        // A program that declares what the draw's word does not give: one program met with two order values.
        assert_eq!(run(Some(true), w, nothing), Verdict::Skip(crate::gpu::native_frame::targets::refusal::PS_SHADER_CONTROL_DIFFERS), "word {w:#x}");
        assert_eq!(run(Some(true), w, TestsDeclare::EarlyAndLateFragmentTests), Verdict::Skip(crate::gpu::native_frame::targets::refusal::PS_SHADER_CONTROL_DIFFERS), "word {w:#x}");
    }
    assert_eq!(run(Some(true), kill, nothing), Verdict::Done);
    assert_eq!(run(Some(true), kill, TestsDeclare::EarlyFragmentTests), Verdict::Skip(crate::gpu::native_frame::targets::refusal::PS_SHADER_CONTROL_DIFFERS));
    // A program built under the late order met in a draw whose word is the early-then-late one (and the other way) differs too.
    assert_eq!(run(Some(true), late, TestsDeclare::EarlyFragmentTests), Verdict::Skip(crate::gpu::native_frame::targets::refusal::PS_SHADER_CONTROL_DIFFERS));
    // A stage known only by its analysis has no answer: refused by name.
    assert_eq!(run(None, late, nothing), Verdict::Skip(crate::gpu::native_frame::targets::refusal::PIXEL_WRITES_MEMORY_UNKNOWN));
}

/// A draw with EXEC_ON_NOOP clear and no consumer of its pixel program is built with no fragment stage (`targets::ps_no_consumer`); every consumer, and
/// EXEC_ON_NOOP set, keep the stage; the census counts it (`ps_noop_no_fragment_stage`).
#[test]
fn a_draw_with_exec_on_noop_clear_and_no_consumer_binds_no_fragment_stage() {
    let run_with = |shader: u32, dctl: u32, targets_mask: u32, alpha_to_mask: u32| {
        let mut r = rig();
        *r.script.borrow_mut() = Some(Ok((io(0xaa, vec![], vec![]), Some(io(0xbb, vec![bind(2, BindingKind::SgprData)], vec![])))));
        let mut regs = regs_with_depth(0x10d0980000, dctl, false);
        set(&mut regs, 0x2880C, shader);
        set(&mut regs, 0x28238, targets_mask);
        set(&mut regs, 0x28B70, alpha_to_mask);
        let v = r.auto(&regs);
        let log = r.take();
        let shaders: Vec<String> = log.iter().filter(|l| l.starts_with("shaders ")).cloned().collect();
        (v, shaders)
    };
    let run = |shader: u32, dctl: u32, targets_mask: u32| run_with(shader, dctl, targets_mask, 0);
    let zwrite = 0x2 | 0x4 | (1 << 4);
    let (with_stage, without) = (vec!["shaders 11 Some(12)".to_string()], vec!["shaders 11 None".to_string()]);
    // No colour slot written (CB_TARGET_MASK 0), EXEC_ON_NOOP clear: no stage, whatever Z_ORDER and the depth state say.
    for z in 0..4u32 {
        assert_eq!(run(z << 4, zwrite, 0), (Verdict::Done, without.clone()), "z {z}");
    }
    // A colour slot written is a consumer; EXEC_ON_NOOP set keeps the stage with no consumer.
    assert_eq!(run(1 << 4, zwrite, 0xF), (Verdict::Done, with_stage.clone()));
    assert_eq!(run((1 << 4) | (1 << 10), zwrite, 0), (Verdict::Done, with_stage.clone()));
    // A kill is a consumer when the draw writes depth (when it only tests it nothing is drawn at all: the draw is inert,
    // and `targets::ps_no_consumer` is tested for that case beside the rule).
    assert_eq!(run((1 << 4) | (1 << 6), zwrite, 0), (Verdict::Done, with_stage.clone()));
    // DB_SHADER_CONTROL bit 7 (COVERAGE_TO_MASK_ENABLE) has its own refusal with the alpha to mask on; with it off the bit is read by nothing, and the
    // program that can change the depth write by it (`ps_no_consumer`'s `changes_write`) keeps the stage.
    assert_eq!(run_with((1 << 4) | (1 << 7), zwrite, 0, 1).0, Verdict::Skip(crate::gpu::native_frame::drawstate::refusal::PS_COVERAGE_TO_MASK));
    assert_eq!(run_with((1 << 4) | (1 << 7), zwrite, 0, 0), (Verdict::Done, with_stage.clone()));
    // ALPHA_TO_MASK_DISABLE (bit 11) with the enable set: no alpha to mask, so nothing can change the write and a no-consumer draw has no stage.
    assert_eq!(run_with((1 << 4) | (1 << 11), zwrite, 0, 1), (Verdict::Done, without.clone()));
    // The enable set, bit 11 clear: alpha to mask can drop a sample, so it is a consumer of a depth write.
    assert_eq!(run_with(1 << 4, zwrite, 0, 1), (Verdict::Done, with_stage.clone()));
    // Bit 8 (MASK_EXPORT_ENABLE) requires an actual shader export when the fragment stage is used.
    assert_eq!(run((1 << 4) | (1 << 8), zwrite, 0xF).0, Verdict::Skip(crate::gpu::native_frame::drawstate::refusal::PS_MASK_EXPORT));
    // The default word with a colour slot: nothing changes for a draw.
    assert_eq!(run(0, zwrite, 0xF), (Verdict::Done, with_stage));
}

/// DEPTH_BEFORE_SHADER with a depth or stencil export (bits 0 to 2, every combination): the console forces early Z, so the export reaches no
/// test and the draw keeps the early tests (cgshdpsorderjoin; radeonsi `si_state_shaders.cpp`: "HW will force Z_ORDER to EarlyZ regardless").
/// The store's stage carries them (`Spec::early_tests`), so a draw that stores to an image is built as before and no longer refused.
#[test]
fn a_store_to_an_image_with_early_tests_and_a_depth_or_stencil_export_keeps_the_early_tests() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    for export in 1u32..8 {
        for dctl in [0u32, 2 | (3 << 4), 1] {
            let mut r = storing_rig(true);
            let mut regs = regs_with(0x10d0980000);
            set(&mut regs, 0x2880C, (1 << 12) | export);
            set(&mut regs, 0x28800, dctl);
            assert_eq!(r.auto(&regs), Verdict::Done, "export {export} dctl {dctl:#x}");
        }
    }
    // The draw's own bit must still be what the stored stage was built with: the export does not hide a mismatch.
    for export in [1u32, 2, 4] {
        let mut r = storing_rig(false);
        let mut regs = regs_with(0x10d0980000);
        set(&mut regs, 0x2880C, (1 << 12) | export);
        assert_eq!(r.auto(&regs), Verdict::Skip(refusal::PS_EARLY_TESTS_DIFFER), "export {export}");
    }
    // Must change nothing: no export bit, early tests on, still draws; an export with no early tests is the order it was (no early declared).
    let mut r = storing_rig(true);
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x2880C, 1 << 12);
    assert_eq!(r.auto(&regs), Verdict::Done);
    let mut r = storing_rig(false);
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x2880C, 1);
    assert_eq!(r.auto(&regs), Verdict::Done);
}

fn pops_report(extension: bool, feature: bool) -> crate::gpu::offer_modes::Modes {
    use crate::gpu::{offer::{Offer, Report}, offer_modes, spirv_code::FloatFacts};
    let mut report = Report::everything();
    if !extension {
        report.extensions.remove("VK_EXT_fragment_shader_interlock");
    }
    report.features.fragment_shader_pixel_interlock = feature;
    offer_modes::modes(&Offer::from_report(report), &FloatFacts::NONE)
}

#[test]
fn pops_stored_shader_checks_the_live_wave_producer_before_recording() {
    let required = rdna::translate::pops::WAVE_DELIVERY;
    for load in 0..4 {
        let mut r = storing_rig(false);
        r.live = true;
        r.pixel_interlock.set(true);
        let mut p = (*r.store.0.as_ref().unwrap().as_ref()).clone();
        p.ps_pops_interlock = true;
        p.pops_delivery_mask = required;
        p.pixel = Some(vk::ShaderEXT::from_raw(41));
        r.store = Store(Ok(Arc::new(p)));
        let mut regs = regs_with(0x10d0980000);
        set(&mut regs, 0x2880C, 1 << 16);
        set(&mut regs, targets::PA_SC_SHADER_CONTROL, load << 2);
        let verdict = r.auto(&regs);
        let issued = r.take().iter().any(|c| c.starts_with("draw "));
        assert_eq!(issued, load & 1 != 0);
        let want = if issued { Verdict::Done } else { Verdict::Skip(rdna::translate::pops::INPUT_UNAVAILABLE) };
        assert_eq!(verdict, want);
    }
}

#[test]
fn primitive_ordered_pixel_shading_records_only_with_the_offered_ordered_module() {
    use targets::refusal as ps;
    let mut ordinary_commands = None;
    for extension in [false, true] {
        for feature in [false, true] {
            let mode = pops_report(extension, feature);
            assert_eq!(mode.pixel_interlock, extension && feature);
            let run = |shader: u32, ordered_module: bool| {
                let mut r = storing_rig(false);
                r.live = true;
                r.pixel_interlock.set(mode.pixel_interlock);
                if ordered_module {
                    let mut p = (*r.store.0.as_ref().unwrap().as_ref()).clone();
                    p.ps_pops_interlock = true;
                    p.pixel = Some(vk::ShaderEXT::from_raw(41));
                    r.store = Store(Ok(Arc::new(p)));
                }
                let mut regs = regs_with(0x10d0980000);
                set(&mut regs, 0x2880C, shader);
                let verdict = r.auto(&regs);
                (verdict, r.take())
            };
            for samples in 0..8 {
                let shader = (1 << 16) | (samples << 20);
                for ordered_module in [false, true] {
                    let (verdict, commands) = run(shader, ordered_module);
                    // Covdbs2 row 82: the encodings 5 to 7 are the same ordered form as 0 to 4.
                    let expected = if !mode.pixel_interlock {
                        Verdict::Skip(ps::PS_OVERLAP_ORDER_UNOFFERED)
                    } else if !ordered_module {
                        Verdict::Skip(ps::PS_SHADER_CONTROL_DIFFERS)
                    } else {
                        Verdict::Done
                    };
                    assert_eq!(verdict, expected, "{samples}, {mode:?}, module {ordered_module}");
                    if verdict == Verdict::Done {
                        assert_eq!(commands.iter().filter(|c| c.starts_with("draw ")).count(), 1);
                        assert!(commands.iter().any(|c| c == "shaders 11 Some(41)"), "{commands:?}");
                    } else if !mode.pixel_interlock {
                        assert!(commands.is_empty(), "{verdict:?}: {commands:?}");
                    }
                }
            }
            let (verdict, commands) = run(7 << 20, false);
            assert_eq!(verdict, Verdict::Done);
            assert_eq!(commands.iter().filter(|c| c.starts_with("draw ")).count(), 1);
            let expected = ordinary_commands.get_or_insert_with(|| commands.clone());
            assert_eq!(commands.as_slice(), expected.as_slice());
            assert_eq!(run(0, true).0, Verdict::Skip(ps::PS_SHADER_CONTROL_DIFFERS));
        }
    }
}

/// EXEC_IF_OVERLAPPED (bit 17) is a run-anyway bit (`exec_if_overlapped_is_a_run_anyway_bit`): the draw is built as the word without it, for
/// every pixel consumer, order bit and fixed resolve, on a device that offers the interlock and on one that does not.
#[test]
fn exec_if_overlapped_is_drawn_as_the_word_without_it() {
    for (interlock, ordered_unoffered) in [(true, false), (false, true)] {
        for pixel_consumer in [false, true] {
            for order in [0, 1 << 16] {
                for fixed_resolve in [false, true] {
                    let run = |word: u32| {
                        let mut r = storing_rig(false);
                        r.live = true;
                        r.pixel_interlock.set(pops_report(interlock, interlock).pixel_interlock);
                        let mut regs = regs_with(0x10d0980000);
                        if !pixel_consumer {
                            set(&mut regs, 0x28238, 0);
                            // The preparation failure would otherwise reach code-only inert recovery.
                            *r.script.borrow_mut() = Some(Err("no_stage_for_inert_draw"));
                            CODE_ONLY.with(|code| *code.borrow_mut() = Some(Ok(Vec::new())));
                        }
                        if fixed_resolve {
                            set(&mut regs, 0x28808, 0x00CC0000 | (targets::CB_MODE_RESOLVE << 4));
                        }
                        set(&mut regs, 0x2880C, word);
                        let verdict = r.auto(&regs);
                        CODE_ONLY.with(|code| *code.borrow_mut() = None);
                        (verdict, r.take())
                    };
                    let with = run((1 << 17) | order);
                    let without = run(order);
                    assert_eq!(with, without, "interlock {interlock}, consumer {pixel_consumer}, order {order:#x}, resolve {fixed_resolve}");
                    // The word no longer carries the old name; a device without the interlock still stops an ordered draw by its own name.
                    assert_ne!(with.0, Verdict::Skip(targets::refusal::DB_SHADER_ORDER_UNMODELED));
                    if ordered_unoffered && order != 0 && pixel_consumer && !fixed_resolve {
                        assert_eq!(with.0, Verdict::Skip(targets::refusal::PS_OVERLAP_ORDER_UNOFFERED));
                    }
                }
            }
        }
    }
}

#[test]
fn pops_survey_names_the_refusal_even_without_stages_or_a_store_program() {
    use targets::refusal as ps;
    for (shader, want) in [
        (1 << 16, ps::PS_OVERLAP_ORDER_UNOFFERED),
        ((1 << 17) | (1 << 16), ps::PS_OVERLAP_ORDER_UNOFFERED),
        ((1 << 17) | (1 << 16) | (5 << 20), ps::PS_OVERLAP_ORDER_UNOFFERED),
    ] {
        for stage_prepared in [false, true] {
            let mut r = storing_rig(false);
            if !stage_prepared {
                *r.script.borrow_mut() = Some(Err("some_stage_refusal"));
            }
            r.store = Store(Err("store_miss"));
            let mut regs = regs_with(0x10d0980000);
            set(&mut regs, 0x2880C, shader);
            assert_eq!(r.auto(&regs), Verdict::Skip(want));
            assert_eq!(r.holes.0.last().unwrap().name, want);
            let reasons = r.holes.1.last().unwrap();
            // The survey folds any duplicate into the primary reason.
            assert!(!reasons.also.iter().any(|r| r.name == want || r.name == ps::PS_SHADER_CONTROL_DIFFERS));
            let at = At { queue: 0, submit: 1, packet: 0x2000, seq: 3 };
            let cmd = CommandCtx {
                queue: at.queue, submit: at.submit, seq: at.seq, opcode: op::DRAW_INDEX_AUTO,
                at: at.packet, payload: &[3, 2], regs: &regs, index_base: 0, index_count: 0,
                draw_indirect_base: 0, dispatch_indirect_base: 0, bases_unknown: 0,
                num_instances: 1, num_instances_set: true, predicated: false, instance_ids: None,
            };
            let io = Io { arena: &r.arena, rec: &mut r.rec, holes: &mut r.holes };
            let mut cx = Ctx::replay(io, &mut r.imgs, &r.store, &mut r.unrun);
            let reasons = r.lane.survey(&at, &cmd, &mut cx, None, None, "some_earlier_failure");
            assert_eq!(reasons.also.iter().filter(|r| r.name == want).count(), 1);
        }
    }
}

#[test]
fn a_storage_image_the_store_did_not_name_or_a_vertex_stage_one_or_a_read_only_one_is_refused() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = storing_rig(true);
    let mut p = (*program(vec![], true)).clone();
    p.ps_early_tests = true;
    r.store = Store(Ok(Arc::new(p)));
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x2880C, 1 << 12);
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::STORE_BINDINGS_DIFFER));
    let mut r = storing_rig(true);
    let (vs, mut ps) = storing(0x1234);
    let mut ps = ps.take().unwrap();
    ps.written = vec![false];
    *r.script.borrow_mut() = Some(Ok((vs, Some(ps))));
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::BINDING_MISMATCH));
    let mut r = storing_rig(true);
    let mut p = (*program(vec![], true)).clone();
    p.storage_images = vec![(GfxStage::Vertex, 0, 1)];
    r.store = Store(Ok(Arc::new(p)));
    let mut vs = io(0xaa, vec![bind(1, BindingKind::StorageImage(0))], vec![tsharp(0x99)]);
    vs.written = vec![true];
    *r.script.borrow_mut() = Some(Ok((vs, Some(io(0xbb, vec![], vec![])))));
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::STORAGE_IMAGE_VERTEX));
}

#[test]
fn the_store_must_name_every_resource_the_translation_binds() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    let (vs, ps, mut named) = textured(0x1000, 0x10_0100);
    named.retain(|(s, _)| *s == GfxStage::Vertex);
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    r.store = Store(Ok(program(named, true)));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(refusal::STORE_BINDINGS_DIFFER));
    // A store pair with no pixel stage for a draw that has one.
    let (vs, ps, named) = textured(0x1000, 0x10_0100);
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    r.store = Store(Ok(program(named, false)));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(refusal::STORE_BINDINGS_DIFFER));
}

#[test]
fn an_arena_gap_names_the_hole_and_unbounded_buffers_refuse() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    // Outside the arena run.
    script_textured(&mut r, 0x1000, 0x20_0000);
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(hole::ARENA_GAP));
    assert!(!r.lane.is_open());
    // A global with no known extent.
    let vs = io(0xaa, vec![bind(1, BindingKind::Buffer(0))], vec![Resolved::Global(0x10_0100, None)]);
    *r.script.borrow_mut() = Some(Ok((vs, Some(io(0xbb, vec![], vec![])))));
    r.store = Store(Ok(program(vec![named(GfxStage::Vertex, 0, BindKind::Buffer)], true)));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(refusal::BUFFER_UNBOUNDED_GLOBAL));
    // A V# with no range check.
    let v = Resolved::Buffer(Vsharp { base: 0x10_0100, stride: 4, num_records: 4, dst_sel: 0, format: 0, add_tid: false, deferred: 0, oob_select: 2, raw: [0; 4] });
    let vs = io(0xaa, vec![bind(1, BindingKind::Buffer(0))], vec![v]);
    *r.script.borrow_mut() = Some(Ok((vs, Some(io(0xbb, vec![], vec![])))));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(refusal::BUFFER_UNBOUNDED));
}

#[test]
fn draw_storage_range_reports_the_branch_that_controls_its_descriptor() {
    use super::allwhy::what_if::{Outcome, wifrange::{PredicateEdge, PredicateVisit, RangeRule}};

    #[derive(Clone, Copy)]
    struct Limit<'a>(&'a Cell<Option<(PredicateVisit, Outcome)>>);
    impl RangeWatch for Limit<'_> {
        const ENABLED: bool = true;

        fn record(self, _: RangeRule, _: u8, _: Outcome, _: Option<u64>, _: Option<&'static str>) {}

        fn record_predicate(self, rule: RangeRule, _: u8, outcome: Outcome, _: Option<u64>,
            _: Option<&'static str>, evidence: PredicateVisit,
        ) {
            if rule == RangeRule::StorageLimit {
                self.0.set(Some((evidence, outcome)));
            }
        }
    }

    let io = io(0, vec![], vec![]);
    let placed = BufRef { buffer: vk::Buffer::from_raw(4), offset: 16, len: 16 };
    for (cap, fits) in [(31, false), (32, true)] {
        let trace = Cell::default();
        let mut data = vec![0; io.res_info + 4];
        let mut strict = data.clone();
        let result = place_buffer(&io, 0, 16, placed, 256, cap, 0, u32::MAX, &mut data, Limit(&trace));
        assert_eq!(result, place_buffer(&io, 0, 16, placed, 256, cap, 0, u32::MAX, &mut strict, ()));
        assert_eq!(result, if fits { Ok((placed.buffer, 0, 32)) } else { Err("buffer_over_device_range") });
        assert_eq!(data, strict);
        assert_eq!(trace.get(), Some((PredicateVisit::StorageBinding {
            id: "storage_range_fits_device_limit", edge: PredicateEdge::of(fits),
        }, Outcome::Exact(fits))));
    }
}

pub(in crate::gpu::native_frame) fn witness_storage_binding(
    offset: u64, len: u64, align: u64, cap: u64, watch: impl RangeWatch,
) -> Result<(u64, u64, u32), &'static str> {
    witness_storage_binding_evaluated(offset, len, align, cap, watch, &mut rdna::seal::Evaluation::off())
}

pub(in crate::gpu::native_frame) fn witness_storage_binding_evaluated<P: rdna::seal::EvaluationPolicy>(
    offset: u64, len: u64, align: u64, cap: u64, watch: impl RangeWatch, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<(u64, u64, u32), &'static str> {
    assert_ne!(len, 0, "zero lengths must enter through the draw's group preparation");
    let io = io(0, vec![], vec![]);
    let placed = BufRef { buffer: vk::Buffer::from_raw(4), offset, len };
    let mut data = vec![0; io.res_info + 4];
    let (buffer, offset, range) = place_buffer_evaluated(&io, 0, len, placed, align, cap, 0, u32::MAX, &mut data, watch, evaluation)?;
    assert_eq!(buffer, placed.buffer);
    Ok((offset, range, data[io.res_info]))
}

#[test]
fn wifrange_abandoned_storage_window_does_not_commit() {
    use super::allwhy::what_if::wifrange::seal_fixtures::varied;
    use rdna::seal::{Evaluation, On, WitnessBatch};

    let io = io(0, vec![], vec![]);
    let buffer = vk::Buffer::from_raw(1);
    let placed = BufRef { buffer, offset: 4, len: 8 };
    let mut batch = WitnessBatch::default();
    {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || varied(
            "range.storage.limit", "biased-range-fits", "positive placed size", "same buffer and device offer", 1,
        ));
        // The native window passes. A malformed SGPR block refuses before
        // its offset and range become a storage descriptor.
        assert_eq!(
            place_buffer_evaluated(&io, 0, 8, placed, 256, 1 << 27, 0, u32::MAX, &mut [], (), &mut evaluation),
            Err(refusal::BINDING_MISMATCH),
        );
    }
    assert_eq!(batch.events().count(), 0);

    let mut data = vec![0; io.res_info + 4];
    {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || varied(
            "range.storage.limit", "biased-range-fits", "positive placed size", "same buffer and device offer", 2,
        ));
        assert_eq!(
            place_buffer_evaluated(&io, 0, 8, placed, 256, 1 << 27, 0, u32::MAX, &mut data, (), &mut evaluation),
            Ok((buffer, 0, 12)),
        );
    }
    assert_eq!(data[io.res_info], 4);
    assert!(batch.events().any(|(event, _, input)| {
        event.branch() == "range.storage.limit.fits_offer" && input.occurrence.command == 2
    }));
}

#[test]
fn wifrange_draw_empty_binding_bypasses_storage_window() {
    use allwhy::{CollectWithWhatIf, ReplayDiagnostics};

    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = regs_with(0x10d0980000);
    for global in [false, true] {
        for (len, nulls, addressed, expected) in [
            (0, (false, false), false, Verdict::Skip(refusal::BUFFER_EMPTY)),
            (0, (false, true), false, Verdict::Skip(refusal::BUFFER_EMPTY)),
            (0, (true, false), false, Verdict::Skip("buffer_null_descriptor_unavailable")),
            (0, (true, true), false, Verdict::Done),
            (0, (false, false), true, Verdict::Done),
            (1, (false, false), false, Verdict::Done),
        ] {
            let setup = || {
                let mut r = rig();
                r.nulls.set(nulls);
                // A zero-length binding needs no arena mapping. A positive
                // control uses a mapped base with a nonzero alignment bias.
                let base = if len == 0 { 0x20_0004 } else { 0x10_0104 };
                let resource = if global { Resolved::Global(base, Some(u64::from(len))) } else { vsharp(base, len) };
                let vs = if addressed {
                    use rdna::translate::ResSpec;
                    let spec = if global { ResSpec::Global } else { ResSpec::Buffer { format: 0, dst_sel: 0 } };
                    let mut vs = io(0xaa, vec![bind(0, BindingKind::SgprData), bind(1, BindingKind::Address(0))], vec![resource]);
                    vs.addressing = Addressing { on: true, addr_info: 16, specs: vec![spec], formatted: vec![false] };
                    let mut p = bindless_program(Vec::new(), Vec::new(), Vec::new());
                    Arc::get_mut(&mut p).unwrap().addressed = vec![(GfxStage::Vertex, 0)];
                    r.store = Store(Ok(p));
                    vs
                } else {
                    r.store = Store(Ok(program(vec![named(GfxStage::Vertex, 0, BindKind::Buffer)], true)));
                    io(0xaa, vec![bind(1, BindingKind::Buffer(0))], vec![resource])
                };
                *r.script.borrow_mut() = Some(Ok((vs, Some(io(0xbb, vec![], vec![])))));
                r
            };
            let mut strict = setup();
            assert_eq!(strict.auto(&regs), expected);
            let mut replay = setup();
            let mut totals = <CollectWithWhatIf as ReplayDiagnostics>::Totals::default();
            let mut frame = CollectWithWhatIf::start(&totals, 0);
            let verdict = replay.draw_ids_with(&regs, op::DRAW_INDEX_AUTO, &[3, 2], 1, false, None,
                Some(CollectWithWhatIf::what_if(&mut frame)));
            assert_eq!(verdict, expected, "global={global}, len={len}, device={nulls:?}");
            assert_eq!(*replay.log.borrow(), *strict.log.borrow());
            assert_eq!(*replay.uploads.borrow(), *strict.uploads.borrow());
            let report = CollectWithWhatIf::finish(frame, &mut totals).unwrap();
            assert_eq!(report.contains("check=range.storage."), len > 0, "{report}");
            if addressed {
                let row = 16 + tr::ADDR_HEADER_DWORDS as usize;
                assert_eq!(&replay.uploads.borrow()[0][row..row + 3], &[0x0F00_0000, 0, 0]);
            } else if len == 0 && verdict == Verdict::Done {
                let null = DescWrite::Buffer { binding: 1, uniform: false, buffer: vk::Buffer::null(), offset: 0, range: vk::WHOLE_SIZE };
                assert!(replay.log.borrow().iter().any(|line| line.contains(&format!("{null:?}"))));
            }
        }
    }
}

#[test]
fn draw_bindings_require_a_range_even_with_the_refusal_ring() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = regs_with(0x10d0980000);
    let run = |resource: Resolved, spec, reach, cut| {
        let mut r = rig();
        r.ring = 1;
        r.imgs.cut = cut;
        let mut vs = io(0xaa, vec![bind(0, BindingKind::SgprData), bind(1, BindingKind::Address(0))], vec![resource]);
        vs.addressing = Addressing { on: true, addr_info: 16, specs: vec![spec], formatted: vec![false] };
        vs.ring_global = true;
        vs.ring_buffer = true;
        vs.reach = vec![reach];
        *r.script.borrow_mut() = Some(Ok((vs, Some(io(0xbb, vec![], vec![])))));
        let mut p = bindless_program(Vec::new(), Vec::new(), Vec::new());
        Arc::get_mut(&mut p).unwrap().addressed = vec![(GfxStage::Vertex, 0)];
        r.store = Store(Ok(p));
        let verdict = r.auto(&regs);
        let len = r.uploads.borrow().first().and_then(|block| block.get(16 + tr::ADDR_HEADER_DWORDS as usize + 2).copied());
        (verdict, r.imgs.arena_runs, len)
    };
    use rdna::translate::ResSpec;
    let base = 0x10_0100;
    for cut in [None, Some(base + 0x100)] {
        assert_eq!(run(Resolved::Global(base, None), ResSpec::Global, None, cut),
            (Verdict::Skip(refusal::BUFFER_UNBOUNDED_GLOBAL), 0, None));
        assert_eq!(run(Resolved::Global(base, Some(20)), ResSpec::Global, None, cut),
            (Verdict::Done, 0, Some(20)));
        for oob in 0u8..4 {
            let v = Vsharp { base, stride: 4, num_records: 32, dst_sel: 0, format: 0, add_tid: false, deferred: 0, oob_select: oob, raw: [0; 4] };
            let spec = ResSpec::Buffer { format: 0, dst_sel: 0 };
            let expected = match oob {
                0 => (Verdict::Done, 0, Some(128)),
                3 => (Verdict::Done, 0, Some(32)),
                _ => (Verdict::Skip(refusal::BUFFER_UNBOUNDED), 0, None),
            };
            assert_eq!(run(Resolved::Buffer(v), spec, None, cut), expected, "select {oob}");
            if v.unchecked() {
                assert_eq!(run(Resolved::Buffer(v), spec, Some((8, 3)), cut), (Verdict::Done, 0, Some(20)));
            }
        }
    }
}

#[test]
fn a_buffer_v_sharp_of_no_records_binds_the_null_descriptor_and_a_size_of_zero() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    // (Vulkan robustness2 `nullDescriptor`: reads return zero, writes are discarded; RDNA 2 ISA Tables 33 and 35: every access of a
    // V# of no records is out of range.)
    let (mut vs, ps, named) = textured(0x1000, 0x10_0110);
    vs.resources = vec![vsharp(0x10_0110, 0)];
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    r.store = Store(Ok(program(named, true)));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
    let log = r.take();
    let desc = log.iter().find(|l| l.starts_with("desc")).unwrap();
    assert!(desc.contains("binding: 1") && desc.contains("0x0") && desc.contains("range: 18446744073709551615"), "{desc}");
    let up = r.uploads.borrow()[0].clone();
    assert_eq!(&up[32..36], &[0, 4, 0, u32::MAX], "{up:?}");
}

#[test]
fn a_texture_that_is_the_draws_own_target_refuses() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    // The texture's image is the colour target's: base 0x10d0980000 >> 8.
    script_textured(&mut r, 0x10d09800, 0x10_0100);
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(refusal::TEXTURE_IS_TARGET));
}

/// `regs_with(base)` with a D32 depth target at DEPTH_BASE (3840x2160) tested with ZFUNC 3 and DB_DEPTH_CONTROL `dctl`;
/// `stencil` binds the stencil aspect too, with a write mask and a stencil operation (so a set bit 0 of `dctl` writes it). The stencil
/// plane's base is where the game lays it, right after the depth plane (`stencil_base_after`).
const DEPTH_BASE: u64 = 0x1102590000;
/// The bytes of the game's 3840x2160 D32 plane and of its stencil plane in 64 KiB Z_X (the sizes `depth_planes_are_laid_end_to_end_as_the_game_lays_them` proves
/// against the layout): the planes of the game's target are laid end to end, depth, then stencil, then HTILE.
const DEPTH_PLANE_BYTES: u64 = 0x1fe_0000;
const STENCIL_PLANE_BYTES: u64 = 0x87_0000;
/// The base of the stencil plane of a 3840x2160 target whose depth plane is at `depth`: its first byte after the depth plane.
fn stencil_base_after(depth: u64) -> u64 {
    depth + DEPTH_PLANE_BYTES
}
fn regs_with_depth(color: u64, dctl: u32, stencil: bool) -> Regs {
    let mut r = regs_with(color);
    let sbase = stencil_base_after(DEPTH_BASE);
    set(&mut r, 0x28040, 3);
    set(&mut r, 0x28044, stencil as u32);
    set(&mut r, 0x2801C, ((2160 - 1) << 16) | (3840 - 1));
    set(&mut r, 0x28048, (DEPTH_BASE >> 8) as u32);
    set(&mut r, 0x28068, (DEPTH_BASE >> 40) as u32);
    set(&mut r, 0x2804C, (sbase >> 8) as u32);
    set(&mut r, 0x2806C, (sbase >> 40) as u32);
    // The write bases are the read bases (DB_Z_WRITE_BASE, DB_STENCIL_WRITE_BASE and their HI words; `targets::decode`).
    set(&mut r, 0x28050, (DEPTH_BASE >> 8) as u32);
    set(&mut r, 0x28070, (DEPTH_BASE >> 40) as u32);
    set(&mut r, 0x28054, (sbase >> 8) as u32);
    set(&mut r, 0x28074, (sbase >> 40) as u32);
    set(&mut r, 0x28430, 0x00FF_00FF);
    set(&mut r, 0x28434, 0x00FF_00FF);
    set(&mut r, 0x2842C, 0x11);
    set(&mut r, 0x28800, dctl);
    r
}

const DEPTH_WORD: u32 = (DEPTH_BASE >> 8) as u32;
const DEPTH_IMAGE: u64 = DEPTH_BASE >> 8;

#[test]
fn depthslice_draws_rebind_each_changed_range_and_reuse_the_same_range() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let mut regs = regs_with_depth(0x10d0980000, zctl(1), false);
    let ranges = [(0, 0), (3, 3), (3, 5), (4, 5), (2048, 4096), (8191, 8191)];
    for (first, last) in ranges {
        set(&mut regs, 0x28008, first | ((last & 0x7FF) << 13) | ((last >> 11) << 30));
        assert_eq!(r.auto(&regs), Verdict::Done);
        assert_eq!(r.auto(&regs), Verdict::Done);
    }
    r.close();
    let log = r.take();
    let bound: Vec<_> = log.iter().filter(|l| l.starts_with("depth_target ")).cloned().collect();
    let expected: Vec<_> = ranges.iter().map(|(first, last)| format!("depth_target {DEPTH_BASE:#x} slices {first}..={last}")).collect();
    assert_eq!(bound, expected);
    assert_eq!((count(&log, "begin "), count(&log, "end "), count(&log, "draw ")), (ranges.len(), ranges.len(), 2 * ranges.len()));
    let begins: std::collections::HashSet<_> = log.iter().filter(|l| l.starts_with("begin ")).collect();
    assert_eq!(begins.len(), ranges.len(), "{log:#?}");
}

#[test]
fn depthslice_key_tracks_both_bound_plane_layouts() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut regs = regs_with_depth(0x10d0980000, zctl(1), true);
    let key = |regs: &Regs| targets::decode(regs, ColorSelect::of(regs, 1)).unwrap().0;
    let initial = key(&regs);
    for (addr, format) in [(0x28040, 3), (0x28044, 1)] {
        for mode in 1..32 {
            set(&mut regs, addr, format | (mode << 4));
            assert_ne!(key(&regs), initial, "{addr:#x}, SW_MODE {mode}");
        }
        set(&mut regs, addr, format);
        assert_eq!(key(&regs), initial);
    }
    set(&mut regs, 0x28044, 0);
    let depth_only = key(&regs);
    set(&mut regs, 0x28044, 31 << 4);
    assert_eq!(key(&regs), depth_only);
}

#[test]
fn depthslice_stencil_and_htile_changes_split_open_groups() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let mut regs = regs_with_depth(0x10d0980000, zctl(1), true);
    // TILE_SURFACE_ENABLE, TILE_STENCIL_DISABLE, HTILE base low/high, PIPE_ALIGNED, stencil SW_MODE.
    let cases = [
        (false, false, 0, 0, false, 24, true),
        (false, true, 1, 1, true, 24, false), // Disabled HTILE names no backing.
        (true, true, 1, 1, true, 24, true),   // Depth-only HTILE.
        (true, false, 1, 1, true, 24, true),  // HTILE also backs stencil.
        (true, false, 2, 1, true, 24, true),
        (true, false, 2, 2, true, 24, true),
        (true, false, 2, 2, false, 24, true),
        (false, false, 2, 2, false, 24, true),
        (false, false, 2, 2, false, 27, true),
        (false, false, 2, 2, false, 27, false),
    ];
    let mut groups = 0;
    for (enabled, disabled, lo, hi, aligned, sw, rebind) in cases {
        set(&mut regs, 0x28040, 3 | (u32::from(enabled) << 29));
        set(&mut regs, 0x28044, 1 | (sw << 4) | (u32::from(disabled) << 29));
        set(&mut regs, 0x28014, lo);
        set(&mut regs, 0x28078, hi);
        set(&mut regs, 0x28ABC, u32::from(aligned) << 18);
        assert_eq!(r.auto(&regs), Verdict::Done);
        assert_eq!(r.auto(&regs), Verdict::Done);
        groups += rebind as usize;
        assert_eq!(count(&r.imgs.log.borrow(), "depth_target "), groups);
    }
    r.close();
    let log = r.take();
    assert_eq!((count(&log, "begin "), count(&log, "end "), count(&log, "draw ")), (groups, groups, 2 * cases.len()));
}

#[test]
fn depthslice_color_already_rebinds_each_changed_range() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let mut regs = regs_with(0x10d0980000);
    let last = 1 | (2 << 13);
    for view in [0, 2 << 13, last, last] {
        set(&mut regs, 0x28C6C, view);
        assert_eq!(r.auto(&regs), Verdict::Done);
    }
    // The fields select the same slice range, but the draw still proves the
    // whole register. AMD gfx103 CB_COLOR0_VIEW leaves bits 31:30 reserved.
    for reserved in 1..=3 {
        set(&mut regs, 0x28C6C, last | (reserved << 30));
        assert_eq!(r.auto(&regs), Verdict::Skip("reserved_bits:CB_COLORn_VIEW"));
    }
    r.close();
    let log = r.take();
    assert_eq!((count(&log, "color_target "), count(&log, "begin "), count(&log, "draw ")), (3, 3, 4), "{log:#?}");
}

#[test]
fn depthslice_an_open_group_cannot_bypass_the_target_view_refusal() {
    use crate::gpu::native_frame::images::name::{TARGET_MIP_CHAIN_PAST_EXTENT, TARGET_MIP_OUTSIDE_CHAIN, TARGET_VIEW};
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let check_all = |edits: &[(u32, u32)], want| {
        let mut regs = regs_with_depth(0x10d0980000, zctl(1), false);
        let mut r = rig();
        script_textured(&mut r, 0x1000, 0x10_0100);
        assert_eq!(r.auto(&regs), Verdict::Done);
        assert!(r.lane.is_open());
        for &(addr, bits) in edits {
            let saved = targets::ctx(&regs, addr);
            set(&mut regs, addr, saved | bits);
        }
        assert_eq!(r.auto(&regs), Verdict::Skip(want), "{edits:#x?}");
        r.close();
        let log = r.take();
        assert_eq!((count(&log, "begin "), count(&log, "draw ")), (1, 1), "{log:#?}");
    };
    let check = |addr, bits, want| check_all(&[(addr, bits)], want);
    // covcb2t2m: a level outside the chain (the chain is one level here) and a chain longer than the 3840 x 2160 extent holds (12 levels,
    // so MAX_MIP / MAXMIP 12..15) keep their own names; the slice and resource fields keep `target_view_unmodeled`.
    for (addr, shift, first, want) in [(0x28008, 26, 1, TARGET_MIP_OUTSIDE_CHAIN), (0x28C6C, 26, 1, TARGET_MIP_OUTSIDE_CHAIN),
        (0x28040, 16, 12, TARGET_MIP_CHAIN_PAST_EXTENT), (0x28EC0, 28, 12, TARGET_MIP_CHAIN_PAST_EXTENT)] {
        for value in first..=15 {
            check(addr, value << shift, want);
        }
    }
    for (addr, bits) in [(0x28008, 1), (0x28C6C, 1)] {
        check(addr, bits, TARGET_VIEW);
    }
    // RESOURCE_TYPE 2 is a volume since covcb2t2r2a (19ccee6f6): the one-slice view is accepted (`a_volume_colour_target_leaves_an_open_group`), a
    // slice past the volume's depth (SLICE_START 1 of MIP0_DEPTH 0) keeps `target_view_unmodeled`, and RESOURCE_TYPE 3 names no image type.
    check_all(&[(0x28EE0, 2 << 24), (0x28C6C, 1)], TARGET_VIEW);
    check(0x28EE0, 3 << 24, crate::gpu::native_frame::targets::refusal::TARGET_RESOURCE_TYPE_UNMODELED);
}

/// Must change what it did: the volume form of the same target (RESOURCE_TYPE 2, covcb2t2r2a) is a different image view, so the open group
/// ends and a new pass begins for it; nothing is refused.
#[test]
fn a_volume_colour_target_leaves_an_open_group() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut regs = regs_with_depth(0x10d0980000, zctl(1), false);
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert!(r.lane.is_open());
    let a3 = targets::ctx(&regs, 0x28EE0);
    set(&mut regs, 0x28EE0, a3 | (2 << 24));
    assert_eq!(r.auto(&regs), Verdict::Done);
    r.close();
    let log = r.take();
    assert_eq!((count(&log, "begin "), count(&log, "draw ")), (2, 2), "{log:#?}");
}

#[test]
fn depthslice_view_refusals_keep_the_binds_format_precedence() {
    use crate::gpu::native_frame::images::name::{TARGET_ENDIAN, TARGET_MIP_OUTSIDE_CHAIN, TARGET_VIEW, TARGET_ZS_FORMAT};
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let sel = |r: &Regs| ColorSelect::of(r, 1);
    let mut color = regs_with(0x10d0980000);
    let info = targets::ctx(&color, 0x28C70);
    set(&mut color, 0x28C70, info | 3);
    set(&mut color, 0x28C6C, 1 << 26);
    assert_eq!(targets::decode(&color, sel(&color)), Err(TARGET_ENDIAN));
    // Stencil alone (Z_INVALID with stencil) is S8_UINT (covdbz4) and Z_16 with stencil is D16_UNORM_S8_UINT (covdbz2), so only the view is left.
    // DB_DEPTH_VIEW bit 26 is MIPID (not a slice bit): a level past DB_Z_INFO.MAXMIP 0 is the chain's refusal, and SLICE_MAX (bits 23:13) below
    // SLICE_START (bits 10:0) is the view's own, so the two words name the two refusals apart.
    for zfmt in [0, 1] {
        for (view, want) in [(1u32, TARGET_VIEW), (1 << 26, TARGET_MIP_OUTSIDE_CHAIN)] {
            let mut ds = regs_with_depth(0x10d0980000, zctl(1) | 1, true);
            set(&mut ds, 0x28040, zfmt);
            set(&mut ds, 0x28008, view);
            assert_eq!(targets::decode(&ds, sel(&ds)), Err(want), "zfmt {zfmt} view {view:#x}");
        }
        // The control: the first slice alone, level 0, is a view neither refusal names (the decode may stop on another rule, never on the view).
        let mut ds = regs_with_depth(0x10d0980000, zctl(1) | 1, true);
        set(&mut ds, 0x28040, zfmt);
        set(&mut ds, 0x28008, 0);
        let got = targets::decode(&ds, sel(&ds)).map(|_| ());
        assert!(!matches!(got, Err(TARGET_VIEW | TARGET_MIP_OUTSIDE_CHAIN)), "zfmt {zfmt} view 0: {got:?}");
    }
}

#[test]
fn a_texture_that_is_the_draws_read_only_depth_target_draws_with_one_depth_read_descriptor() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    r.imgs.depth_words.push(DEPTH_WORD);
    script_textured(&mut r, DEPTH_WORD, 0x10_0100);
    // Depth test on (ZFUNC 3), depth write off, no stencil.
    assert_eq!(r.auto(&regs_with_depth(0x10d0980000, 2 | (3 << 4), false)), Verdict::Done);
    r.close();
    let log = r.take();
    assert!(log.iter().any(|l| l == &format!("use image {DEPTH_IMAGE} Depth {{ write: false }}")), "{log:#?}");
    assert!(!log.iter().any(|l| l.starts_with(&format!("use image {DEPTH_IMAGE} Read"))), "{log:#?}");
    let descs: Vec<&String> = log.iter().filter(|l| l.starts_with("desc ")).collect();
    assert_eq!(descs.len(), 1, "{log:#?}");
    assert_eq!(descs[0].matches("DepthRead").count(), 1, "{descs:?}");
    assert_eq!(descs[0].matches("Image {").count(), 0, "{descs:?}");
    // The attachment is read-only too (the layout the probe measured).
    assert_eq!(log.iter().filter(|l| l.starts_with("begin") && l.ends_with(" read_only")).count(), 1, "{log:#?}");
}

/// `regs_with_depth` with the stencil bound and tested, depth not written, and the write masks of the front and back faces `front` and `back`.
fn regs_stencil_masks(front: u32, back: u32) -> Regs {
    let mut regs = regs_with_depth(0x10d0980000, 1 | 2 | (3 << 4), true);
    set(&mut regs, 0x28430, (front << 16) | 0xFF);
    set(&mut regs, 0x28434, (back << 16) | 0xFF);
    regs
}

/// `regs_with_depth` with the stencil bound and tested, depth not written, and the write masks of both faces `mask`.
fn regs_stencil_mask(mask: u32) -> Regs {
    regs_stencil_masks(mask, mask)
}

/// A draw of `regs` that samples the plane of its own depth target through `script_textured`, the plane the T# names (`depth`: the depth
/// plane, else the stencil plane), the log of the draw closed.
fn plane_draw(depth: bool, regs: &Regs) -> (Verdict, Vec<String>) {
    let mut r = rig();
    if depth {
        r.imgs.depth_words.push(DEPTH_WORD);
    } else {
        r.imgs.stencil_words.push(DEPTH_WORD);
    }
    script_textured(&mut r, DEPTH_WORD, 0x10_0100);
    let v = r.auto(regs);
    r.close();
    (v, r.take())
}

/// What a draw that samples a plane it writes must record: one plane copy before the rendering begins, the sampled view of the copy (not of
/// the attachment), the depth target a plain writable attachment, and nothing of the plane read through a depth descriptor.
fn assert_samples_the_copy(log: &[String], what: &str) {
    let copy_at = log.iter().position(|l| l.starts_with("pre_draw_copy")).unwrap_or_else(|| panic!("{what}: a copy\n{log:#?}"));
    let begin_at = log.iter().position(|l| l.starts_with("begin")).expect("a rendering instance");
    assert_eq!(count(log, "pre_draw_copy"), 1, "{what}: {log:#?}");
    assert!(copy_at < begin_at, "{what}: {log:#?}");
    assert!(log.iter().any(|l| l == &format!("use image {} Read", COPY_IMAGE + u64::from(DEPTH_WORD))), "{what}: {log:#?}");
    assert!(log.iter().any(|l| l == &format!("use image {DEPTH_IMAGE} Depth {{ write: true }}")), "{what}: {log:#?}");
    assert_eq!(log.iter().filter(|l| l.starts_with("begin") && l.contains("read_only")).count(), 0, "{what}: {log:#?}");
    let descs: Vec<&String> = log.iter().filter(|l| l.starts_with("desc ")).collect();
    assert_eq!((descs.len(), descs[0].matches("DepthRead").count()), (1, 0), "{what}: {descs:?}");
}

#[test]
fn raproof_run_all_uses_the_strict_depth_and_stencil_bindings() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let depth_write = 2 | 4 | (3 << 4);
    for (sample_depth, write_stencil, want_copy) in [(false, false, false), (false, true, true), (true, false, true)] {
        let mut regs = regs_with_depth(0x10d0980000, depth_write | u32::from(write_stencil), true);
        if !write_stencil {
            set(&mut regs, 0x28430, 0);
            set(&mut regs, 0x28434, 0);
        }
        let draw = |run_all| {
            let mut r = rig();
            r.unrun.run_all = run_all;
            if sample_depth {
                r.imgs.depth_words.push(DEPTH_WORD);
            } else {
                r.imgs.stencil_words.push(DEPTH_WORD);
            }
            script_textured(&mut r, DEPTH_WORD, 0x10_0100);
            assert_eq!(r.auto(&regs), Verdict::Done);
            assert!(r.unrun.taint.cmds.is_empty(), "{:?}", r.unrun.taint.cmds);
            r.close();
            r.take()
        };
        let strict = draw(false);
        let run_all = draw(true);
        assert_eq!(run_all, strict);
        assert_eq!(count(&run_all, "target_read_copy"), 0);
        if want_copy {
            assert_samples_the_copy(&run_all, "written plane");
        } else {
            assert_eq!(count(&run_all, "pre_draw_copy"), 0);
            assert!(run_all.iter().any(|l| l.starts_with("desc ") && l.contains("DepthRead")), "{run_all:#?}");
        }
    }
}

#[test]
fn raproof_run_all_keeps_the_labelled_fallback_when_no_native_binding_is_available() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    const PLANE_COPY_UNAVAILABLE: &str = "texture_is_target:depth_written:plane_copy_unavailable";
    let writes_depth = regs_with_depth(0x10d0980000, 2 | 4 | (3 << 4), false);
    let cases = [
        (regs_with(DEPTH_BASE), refusal::TEXTURE_IS_TARGET, false, "stand_in:alias_copy"),
        (writes_depth.clone(), refusal::TEXTURE_IS_TARGET_DEPTH_WRITTEN, false, "stand_in:alias_copy"),
        (writes_depth, PLANE_COPY_UNAVAILABLE, true, "stand_in:alias_arena"),
    ];
    for (regs, refusal, copy_unavailable, stand_in) in cases {
        for run_all in [false, true] {
            let mut r = rig();
            r.unrun.run_all = run_all;
            if copy_unavailable {
                r.imgs.depth_words.push(DEPTH_WORD);
                r.imgs.fail_pre_draw_copy = Some(refusal);
            }
            script_textured(&mut r, DEPTH_WORD, 0x10_0100);
            let verdict = r.auto(&regs);
            if run_all {
                assert_eq!(verdict, Verdict::Done);
                let reasons = &r.unrun.taint.cmds[&r.seq];
                let notes: Vec<_> = reasons.iter().map(|reason| (reason.kind.as_str(), reason.addr)).collect();
                assert_eq!(notes, [(stand_in, DEPTH_BASE), ("texture_is_target", DEPTH_BASE)]);
            } else {
                assert_eq!(verdict, Verdict::Skip(refusal));
                assert!(r.unrun.taint.cmds.is_empty());
            }
            r.close();
            let log = r.take();
            assert_eq!(count(&log, "pre_draw_copy"), usize::from(copy_unavailable), "{log:#?}");
            assert_eq!(count(&log, "target_read_copy"), usize::from(run_all), "{log:#?}");
        }
    }
}

#[test]
fn a_plane_the_draw_writes_is_sampled_from_a_pre_draw_copy_whatever_it_reads() {
    assert_eq!(refusal::TEXTURE_IS_TARGET_DEPTH_WRITTEN, "texture_is_target:depth_written");
    // The depth plane, depth written (the draw's write and every bit of a depth value overlap: the case R498 refused by name).
    let (v, log) = plane_draw(true, &regs_with_depth(0x10d0980000, 2 | 4 | (3 << 4), false));
    assert_eq!(v, Verdict::Done);
    assert_samples_the_copy(&log, "depth plane");
    // The depth plane, depth and stencil both written.
    let (v, log) = plane_draw(true, &regs_with_depth(0x10d0980000, 1 | 2 | 4 | (3 << 4), true));
    assert_eq!(v, Verdict::Done);
    assert_samples_the_copy(&log, "depth plane, stencil written too");
    // The stencil plane, every shape of the write mask: the bits the stage may read overlap the written ones (R498 refused these as
    // read_bits_overlap_written, or as pixel_reads_unproven when no analysis ran); both faces, the front face alone, the back face alone, every bit.
    for (front, back) in [(0x80, 0x80), (0x80, 0), (0, 0x80), (0xFF, 0xFF), (0x01, 0x04), (0x84, 0x04)] {
        let (v, log) = plane_draw(false, &regs_stencil_masks(front, back));
        assert_eq!(v, Verdict::Done, "front {front:#x} back {back:#x}");
        assert_samples_the_copy(&log, &format!("stencil plane, masks {front:#x} {back:#x}"));
    }
}

/// The stage's one sampled image and its sampler (`script_textured`'s resources 0 and 1): the T#'s DST_SEL (word 3 bits 11:0; 0x924 is X in
/// every channel, RDNA2 ISA T# table: 0 is 0, 1 is 1, 4 to 7 are R, G, B, A) and the S# words of the sample (`sample_uses`: image, sampler,
/// plain sample, MIMG dim).
fn sample_case(r: &mut Rig, dst_sel: u32, sampler: [u32; 4]) {
    if let Some(Ok((_, Some(ps)))) = r.script.borrow_mut().as_mut() {
        ps.resources[0] = Resolved::Image(Tsharp::decode(&[DEPTH_WORD, 0, 0, 9 << 28 | dst_sel, 0, 0, 0, 0]));
        ps.resources[1] = Resolved::Sampler(sampler);
        ps.sample_uses = vec![(0, 1, true, 1)];
    }
}

#[test]
fn a_filtered_or_constant_component_read_of_a_written_plane_takes_the_copy_too() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    // S# word 2 bits 21:20 are the magnification filter and 23:22 the minification filter (`rres_sampler::decode`): bit 0 of each is linear.
    // R498 refused the linear ones as filtered_read; the copy is an ordinary sampled image, read as any texture of its format is.
    for (depth, regs) in [(false, regs_stencil_mask(0x80)), (true, regs_with_depth(0x10d0980000, 2 | 4 | (3 << 4), false))] {
        for s in [[2u32, 0, 0, 0], [2, 0, 1 << 20, 0], [2, 0, 1 << 22, 0], [2, 0, (1 << 20) | (1 << 22), 0]] {
            // DST_SEL X in every channel, and 0 in every channel (a constant component carries no bit of the plane).
            for sel in [0x924u32, 0] {
                let mut r = rig();
                if depth {
                    r.imgs.depth_words.push(DEPTH_WORD);
                } else {
                    r.imgs.stencil_words.push(DEPTH_WORD);
                }
                script_textured(&mut r, DEPTH_WORD, 0x10_0100);
                sample_case(&mut r, sel, s);
                assert_eq!(r.auto(&regs), Verdict::Done, "depth {depth} {s:?} {sel:#x}");
                r.close();
                assert_samples_the_copy(&r.take(), &format!("depth {depth} {s:?} {sel:#x}"));
            }
        }
    }
}

#[test]
fn a_view_that_is_neither_plane_of_a_written_target_is_still_the_named_refusal() {
    // A view that stands for the whole image has no one plane to copy (`own_plane`).
    let both = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    for a in [both, vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::empty()] {
        assert_eq!(own_plane(a), Err(refusal::TEXTURE_IS_TARGET_DEPTH_WRITTEN), "{a:?}");
    }
    // Every other form is a plane, copied.
    assert_eq!(own_plane(vk::ImageAspectFlags::DEPTH), Ok(()));
    assert_eq!(own_plane(vk::ImageAspectFlags::STENCIL), Ok(()));
}

#[test]
fn a_plane_the_draw_does_not_write_is_still_read_through_the_descriptor_and_no_copy_is_taken() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    // Must change nothing: the same stencil bound and tested but not written (a zero write mask) draws read-only, as before.
    let (v, log) = plane_draw(false, &regs_stencil_mask(0));
    assert_eq!(v, Verdict::Done);
    assert_eq!(count(&log, "pre_draw_copy"), 0, "{log:#?}");
    assert!(log.iter().any(|l| l == &format!("use image {DEPTH_IMAGE} Depth {{ write: false }}") || l == &format!("use image {DEPTH_IMAGE} DepthSplit {{ depth_writes: false }}")), "{log:#?}");
    // The depth plane sampled with depth tested and not written.
    let (v, log) = plane_draw(true, &regs_with_depth(0x10d0980000, 2 | (3 << 4), false));
    assert_eq!((v, count(&log, "pre_draw_copy")), (Verdict::Done, 0), "{log:#?}");
    // The depth plane sampled, only stencil written: the plane sampled is not the one written.
    let (v, log) = plane_draw(true, &regs_with_depth(0x10d0980000, 1 | 2 | (3 << 4), true));
    assert_eq!((v, count(&log, "pre_draw_copy")), (Verdict::Done, 0), "{log:#?}");
    // The stencil plane sampled, only depth written (a zero stencil write mask).
    let mut regs = regs_with_depth(0x10d0980000, 2 | 4 | (3 << 4), true);
    set(&mut regs, 0x28430, 0);
    set(&mut regs, 0x28434, 0);
    let (v, log) = plane_draw(false, &regs);
    assert_eq!((v, count(&log, "pre_draw_copy")), (Verdict::Done, 0), "{log:#?}");
    // A texture of another image than the depth target's, with the depth written, is not a target at all.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    assert_eq!(r.auto(&regs_with_depth(0x10d0980000, 2 | 4 | (3 << 4), false)), Verdict::Done);
    assert_eq!(count(&r.take(), "pre_draw_copy"), 0);
}

#[test]
fn the_group_of_a_copy_is_not_joined_by_a_draw_that_reads_the_same_plane() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    // Two draws that sample the stencil plane and write it: the second must read the plane as the first left it, so it takes
    // a copy of its own in a group of its own.
    let mut r = rig();
    r.imgs.stencil_words.push(DEPTH_WORD);
    script_textured(&mut r, DEPTH_WORD, 0x10_0100);
    assert_eq!(r.auto(&regs_stencil_mask(0x80)), Verdict::Done);
    assert_eq!(r.auto(&regs_stencil_mask(0x80)), Verdict::Done);
    r.close();
    let log = r.take();
    assert_eq!((count(&log, "pre_draw_copy"), count(&log, "begin"), count(&log, "draw")), (2, 2, 2), "{log:#?}");
    // A draw of the group that reads another texture joins it (the group is not broken for the draws that need no copy).
    let mut r = rig();
    r.imgs.stencil_words.push(DEPTH_WORD);
    script_textured(&mut r, DEPTH_WORD, 0x10_0100);
    assert_eq!(r.auto(&regs_stencil_mask(0x80)), Verdict::Done);
    script_textured(&mut r, 0x1000, 0x10_0100);
    assert_eq!(r.auto(&regs_stencil_mask(0x80)), Verdict::Done);
    r.close();
    let log = r.take();
    assert_eq!((count(&log, "pre_draw_copy"), count(&log, "draw")), (1, 2), "{log:#?}");
}

#[test]
fn a_depth_read_group_is_joined_only_by_draws_that_write_no_depth() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    r.imgs.depth_words.push(DEPTH_WORD);
    script_textured(&mut r, DEPTH_WORD, 0x10_0100);
    assert_eq!(r.auto(&regs_with_depth(0x10d0980000, 2 | (3 << 4), false)), Verdict::Done);
    // Another draw of the same read-only depth form joins the group.
    assert_eq!(r.auto(&regs_with_depth(0x10d0980000, 2 | (3 << 4), false)), Verdict::Done);
    r.close();
    let log = r.take();
    assert_eq!((count(&log, "begin"), count(&log, "end"), count(&log, "draw")), (1, 1, 2), "{log:#?}");
    assert_eq!(log.iter().filter(|l| l.contains("DepthRead")).count(), 2, "{log:#?}");
    assert_eq!(log.iter().filter(|l| l.starts_with("begin") && l.ends_with(" read_only")).count(), 1, "{log:#?}");
    // The same texture with the depth written does not join the open group (not drawn into a read-only attachment): it opens its own,
    // writable group and reads a copy of the plane taken before it.
    let mut r = rig();
    r.imgs.depth_words.push(DEPTH_WORD);
    script_textured(&mut r, DEPTH_WORD, 0x10_0100);
    assert_eq!(r.auto(&regs_with_depth(0x10d0980000, 2 | (3 << 4), false)), Verdict::Done);
    assert_eq!(r.auto(&regs_with_depth(0x10d0980000, 2 | 4 | (3 << 4), false)), Verdict::Done);
    r.close();
    let log = r.take();
    assert_eq!((count(&log, "begin"), count(&log, "end"), count(&log, "draw"), count(&log, "pre_draw_copy")), (2, 2, 2, 1), "{log:#?}");
    assert_eq!(log.iter().filter(|l| l.starts_with("begin") && l.ends_with(" read_only")).count(), 1, "{log:#?}");
    // A draw of another texture that writes depth opens its own, writable group.
    let mut r = rig();
    r.imgs.depth_words.push(DEPTH_WORD);
    script_textured(&mut r, DEPTH_WORD, 0x10_0100);
    assert_eq!(r.auto(&regs_with_depth(0x10d0980000, 2 | (3 << 4), false)), Verdict::Done);
    script_textured(&mut r, 0x1000, 0x10_0100);
    assert_eq!(r.auto(&regs_with_depth(0x10d0980000, 2 | 4 | (3 << 4), false)), Verdict::Done);
    r.close();
    let log = r.take();
    assert_eq!((count(&log, "begin"), count(&log, "end"), count(&log, "draw")), (2, 2, 2), "{log:#?}");
    assert_eq!(log.iter().filter(|l| l.starts_with("begin") && l.ends_with(" read_only")).count(), 1, "{log:#?}");
    assert!(log.iter().any(|l| l == &format!("use image {DEPTH_IMAGE} Depth {{ write: true }}")), "{log:#?}");
}

#[test]
fn a_sampled_depth_plane_with_stencil_written_is_the_split_layout_and_the_other_way_round() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    // The depth plane sampled, depth not written, stencil written (bound, tested, a write mask and an operation).
    let mut r = rig();
    r.imgs.depth_words.push(DEPTH_WORD);
    script_textured(&mut r, DEPTH_WORD, 0x10_0100);
    assert_eq!(r.auto(&regs_with_depth(0x10d0980000, 1 | 2 | (3 << 4), true)), Verdict::Done);
    // A second draw of the group that writes the stencil joins it; one that writes depth does not.
    assert_eq!(r.auto(&regs_with_depth(0x10d0980000, 1 | 2 | (3 << 4), true)), Verdict::Done);
    r.close();
    let log = r.take();
    assert_eq!((count(&log, "begin"), count(&log, "end"), count(&log, "draw")), (1, 1, 2), "{log:#?}");
    assert!(log.iter().any(|l| l == &format!("use image {DEPTH_IMAGE} DepthSplit {{ depth_writes: false }}")), "{log:#?}");
    assert_eq!(log.iter().filter(|l| l.starts_with("begin") && l.ends_with(" stencil_writable")).count(), 1, "{log:#?}");
    assert_eq!(log.iter().filter(|l| l.contains("DepthRead")).count(), 2, "{log:#?}");
    let mut r = rig();
    r.imgs.depth_words.push(DEPTH_WORD);
    script_textured(&mut r, DEPTH_WORD, 0x10_0100);
    assert_eq!(r.auto(&regs_with_depth(0x10d0980000, 1 | 2 | (3 << 4), true)), Verdict::Done);
    // The depth plane sampled and depth written is the feedback loop: a group of its own that reads the copy.
    assert_eq!(r.auto(&regs_with_depth(0x10d0980000, 1 | 2 | 4 | (3 << 4), true)), Verdict::Done);
    r.close();
    let log = r.take();
    assert_eq!((count(&log, "begin"), count(&log, "pre_draw_copy")), (2, 1), "{log:#?}");
    // The stencil plane sampled, stencil not written (a zero write mask), depth written: the other split layout.
    let mut r = rig();
    r.imgs.stencil_words.push(DEPTH_WORD);
    script_textured(&mut r, DEPTH_WORD, 0x10_0100);
    let mut regs = regs_with_depth(0x10d0980000, 2 | 4 | (3 << 4), true);
    set(&mut regs, 0x28430, 0);
    set(&mut regs, 0x28434, 0);
    assert_eq!(r.auto(&regs), Verdict::Done);
    r.close();
    let log = r.take();
    assert!(log.iter().any(|l| l == &format!("use image {DEPTH_IMAGE} DepthSplit {{ depth_writes: true }}")), "{log:#?}");
    assert_eq!(log.iter().filter(|l| l.starts_with("begin") && l.ends_with(" depth_writable")).count(), 1, "{log:#?}");
}

#[test]
fn a_depth_only_draw_has_no_colour_attachment_and_no_pixel_stage() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    let vs = io(0xaa, vec![bind(1, BindingKind::SgprData)], vec![]);
    *r.script.borrow_mut() = Some(Ok((vs, None)));
    r.store = Store(Ok(program(vec![], false)));
    let mut regs = regs_with(0x10d0980000);
    // No colour; D32 + depth test and write at 0x1102590000, 1024x512.
    set(&mut regs, 0x28238, 0);
    set(&mut regs, 0x28040, 3);
    set(&mut regs, 0x28800, 2 | 4 | (1 << 4));
    set(&mut regs, 0x2801C, (511 << 16) | 1023);
    set(&mut regs, 0x28048, (0x1102590000u64 >> 8) as u32);
    set(&mut regs, 0x28068, (0x1102590000u64 >> 40) as u32);
    set(&mut regs, 0x28050, (0x1102590000u64 >> 8) as u32);
    set(&mut regs, 0x28070, (0x1102590000u64 >> 40) as u32);
    set(&mut regs, 0x28818, 0x43F);
    accept_raster(&mut regs);
    for (a, v) in [(0x2843C, 512.0f32), (0x28440, 512.0), (0x28444, 256.0), (0x28448, 256.0)] {
        set(&mut regs, a, v.to_bits());
    }
    assert_eq!(r.auto(&regs), Verdict::Done);
    let log = r.take();
    assert!(log.iter().any(|l| l.starts_with("begin cb1 1024x512 colors[] depth Some(")), "{log:#?}");
    assert!(log.iter().any(|l| l == "use image 285366528 Depth { write: true }"), "{log:#?}");
    assert!(log.iter().any(|l| l == "shaders 11 None"), "{log:#?}");
}

/// One depth-only draw (D32, depth test LESS and write, 1024 x 512) whose DB_Z_INFO has PARTIALLY_RESIDENT `resident` and FAULT_BEHAVIOR `fault`,
/// against a store that answers `cut`: the verdict, the device's log, the states it was given and what the store was asked.
fn fault_draw(resident: bool, fault: u32, cut: Result<Option<crate::gpu::native_frame::images::PrtFaultCut>, &'static str>, vertex_writes: bool)
    -> (Verdict, Vec<String>, Vec<EmitState>, Vec<crate::gpu::native_frame::images::PrtFaultAsk>) {
    FAULT_CUT.with(|c| *c.borrow_mut() = cut);
    FAULT_ASKS.with(|a| a.borrow_mut().clear());
    STATES.with(|s| s.borrow_mut().clear());
    let mut r = fault_rig(vertex_writes);
    let regs = fault_regs(resident, fault);
    let verdict = r.auto(&regs);
    let log = r.take();
    (verdict, log, STATES.with(|s| s.borrow().clone()), FAULT_ASKS.with(|a| a.borrow().clone()))
}

fn fault_rig(vertex_writes: bool) -> Rig {
    let mut r = rig();
    let mut vs = io(0xaa, vec![bind(1, BindingKind::SgprData)], vec![]);
    if vertex_writes {
        vs.written = vec![true];
    }
    *r.script.borrow_mut() = Some(Ok((vs, None)));
    r.store = Store(Ok(program(vec![], false)));
    r
}

/// The registers of the depth-only draw of `fault_draw`; `dctl` is DB_DEPTH_CONTROL (test LESS and write by default: 2 | 4 | 1 << 4).
fn fault_regs(resident: bool, fault: u32) -> Regs {
    fault_regs_with(resident, fault, 2 | 4 | (1 << 4))
}

fn fault_regs_with(resident: bool, fault: u32, dctl: u32) -> Regs {
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x28238, 0);
    set(&mut regs, 0x28040, 3 | (u32::from(resident) << 12) | (fault << 9));
    set(&mut regs, 0x28800, dctl);
    set(&mut regs, 0x2801C, (511 << 16) | 1023);
    set(&mut regs, 0x28048, (0x1102590000u64 >> 8) as u32);
    set(&mut regs, 0x28068, (0x1102590000u64 >> 40) as u32);
    set(&mut regs, 0x28050, (0x1102590000u64 >> 8) as u32);
    set(&mut regs, 0x28070, (0x1102590000u64 >> 40) as u32);
    set(&mut regs, 0x28818, 0x43F);
    accept_raster(&mut regs);
    for (a, v) in [(0x2843C, 512.0f32), (0x28440, 512.0), (0x28444, 256.0), (0x28448, 256.0)] {
        set(&mut regs, a, v.to_bits());
    }
    regs
}

/// covdbz4, rows COVDBZ-0005, 0007, 0016, 0018 in the draw lane: a draw whose plane is not partially resident asks the store nothing and records the one
/// draw it always did; one the store does not cut is that same draw; one it cuts is the draw again for each piece with the piece's scissor and, where
/// the plane's test passes by the fault behaviour, that test forced to pass; a cut with no piece is a draw with no pixel; the pixels that read one are
/// filled before every draw of the command; a draw whose vertex stage stores is never issued twice.
#[test]
fn covdbz4_a_draw_over_a_partially_resident_depth_surface_is_recorded_per_piece() {
    use crate::gpu::native_frame::images::{PrtFault, PrtFaultCut as Cut, PrtFaultFill as Fill, PrtFaultPiece as Piece, PrtFaultPx as Px};
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let draws = |log: &[String]| log.iter().filter(|l| l.starts_with("draw cb")).count();
    // Not partially resident (every draw of the saved frames): the store is not asked, one draw, one state.
    let (v, log, states, asks) = fault_draw(false, 3, Ok(None), false);
    assert_eq!((v, draws(&log), states.len(), asks.len()), (Verdict::Done, 1, 1, 0), "{log:#?}");
    let base = states[0].clone();
    assert!(base.depth_test && base.depth_write && base.depth_compare != vk::CompareOp::ALWAYS);
    // Partially resident, FAULT_PASS, nothing cut: the store is asked once, with the registers' words, and the draw is as before.
    let (v, log, states, asks) = fault_draw(true, 3, Ok(None), false);
    assert_eq!((v, draws(&log), asks.len()), (Verdict::Done, 1, 1), "{log:#?}");
    assert_eq!(states, vec![base.clone()]);
    assert_eq!((asks[0].z, asks[0].z_test, asks[0].z_compare, asks[0].s, asks[0].s_test), (Some(PrtFault::Pass), true, base.depth_compare, None, false));
    // Each value reaches the store as the value the register holds.
    for (fault, want) in [(0, PrtFault::Zero), (1, PrtFault::One), (2, PrtFault::Fail), (3, PrtFault::Pass)] {
        let (_, _, _, asks) = fault_draw(true, fault, Ok(None), false);
        assert_eq!(asks.iter().map(|a| a.z).collect::<Vec<_>>(), [Some(want)], "fault {fault}");
    }
    // Two pieces: the draw twice, each with its scissor; the second passes the depth test.
    let left = Piece { rect: Px { x0: 0, y0: 0, x1: 512, y1: 512 }, z_pass: false, s_pass: false, z_keep: false, s_faces: None, z_fail: false, s_fail: false };
    let right = Piece { rect: Px { x0: 512, y0: 0, x1: 1024, y1: 512 }, z_pass: true, s_pass: false, z_keep: false, s_faces: None, z_fail: false, s_fail: false };
    let (v, log, states, _) = fault_draw(true, 3, Ok(Some(Cut { pieces: vec![left, right], fills: vec![], mirror: false, acts: [true, false] })), false);
    assert_eq!((v, draws(&log), states.len()), (Verdict::Done, 2, 2), "{log:#?}");
    assert_eq!(states[0], base.cut_to([0, 0, 512, 512]));
    assert_eq!(states[1], base.cut_to([512, 0, 1024, 512]).forced_pass(true, false));
    assert_eq!((states[1].depth_compare, states[1].depth_write), (vk::CompareOp::ALWAYS, false));
    // FAULT_FAIL over the whole surface: the one draw with no pixel.
    let (v, log, states, _) = fault_draw(true, 2, Ok(Some(Cut { pieces: vec![], fills: vec![], mirror: false, acts: [true, false] })), false);
    assert_eq!((v, draws(&log), states.len()), (Verdict::Done, 1, 1), "{log:#?}");
    assert!(states[0].scissors_empty());
    // FAULT_ONE: the fill, clipped by the lane to the render area, before the draw (and before each piece's draw).
    let whole = Piece { rect: Px { x0: 0, y0: 0, x1: 1024, y1: 512 }, z_pass: false, s_pass: false, z_keep: true, s_faces: None, z_fail: false, s_fail: false };
    let fill = Fill { stencil: false, rect: Px { x0: 100, y0: 50, x1: 4000, y1: 300 } };
    let (v, log, _, _) = fault_draw(true, 1, Ok(Some(Cut { pieces: vec![whole], fills: vec![fill], mirror: false, acts: [true, false] })), false);
    assert_eq!((v, draws(&log)), (Verdict::Done, 1), "{log:#?}");
    let at = log.iter().position(|l| l.starts_with("fault_fill cb")).unwrap_or_else(|| panic!("{log:#?}"));
    assert!(log[at].contains("[(false, [100, 50, 1024, 300])]"), "{}", log[at]);
    assert!(log[at + 1..].iter().any(|l| l.starts_with("draw cb")) && !log[..at].iter().any(|l| l.starts_with("draw cb")), "{log:#?}");
    let (_, log, _, _) = fault_draw(true, 1, Ok(Some(Cut { pieces: vec![left, right], fills: vec![fill], mirror: false, acts: [true, false] })), false);
    assert_eq!((draws(&log), log.iter().filter(|l| l.starts_with("fault_fill cb")).count()), (2, 1), "one window for the instance, not a fill per draw: {log:#?}");
    // A vertex stage that stores is never issued twice: where the scratch round trip cannot serve it either (covdbz6: here the store has no value for the plane)
    // it is the named stop, nothing recorded. (With a scratch plan it is one draw: `covdbz6_former_stops_take_the_scratch`.)
    FAULT_SCRATCH.with(|c| *c.borrow_mut() = Err("no_stored_depth"));
    let (v, log, _, _) = fault_draw(true, 3, Ok(Some(Cut { pieces: vec![left, right], fills: vec![], mirror: false, acts: [true, false] })), true);
    assert_eq!(v, Verdict::Skip("target_prt_fault_split_vertex_writes"), "{log:#?}");
    assert_eq!(draws(&log), 0);
    // One piece is one draw even then.
    let (v, log, _, _) = fault_draw(true, 3, Ok(Some(Cut { pieces: vec![right], fills: vec![], mirror: false, acts: [true, false] })), true);
    assert_eq!((v, draws(&log)), (Verdict::Done, 1), "{log:#?}");
    // The store's own stops are the draw's.
    let (v, _, _, _) = fault_draw(true, 3, Err("target_prt_fault_layers_differ"), false);
    assert_eq!(v, Verdict::Skip("target_prt_fault_layers_differ"));
}

/// covdbz5, rows COVDBZ-0005, 0007, 0016, 0018: the fault window in the draw lane. The first draw that reads the one opens it (one fill of the rectangles
/// clipped to the render area, before the draw), a second draw in the same instance asks for the same rectangles and fills nothing, a draw that writes
/// the plane's pages without being cut closes it first (the restore is recorded before that draw), and the next draw that asks opens it again. The
/// piece that reads the one keeps the compare and has the depth write off. Every draw beyond the first of a cut is counted. A plane the instance holds
/// read only is a named stop. Must change nothing: no cut, no window call.
#[test]
fn covdbz5_the_window_opens_once_per_instance_and_closes_before_a_draw_that_writes() {
    use crate::gpu::native_frame::images::{PrtFaultCut as Cut, PrtFaultFill as Fill, PrtFaultPiece as Piece, PrtFaultPx as Px};
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let whole = Piece { rect: Px { x0: 0, y0: 0, x1: 1024, y1: 512 }, z_pass: false, s_pass: false, z_keep: true, s_faces: None, z_fail: false, s_fail: false };
    let fill = Fill { stencil: false, rect: Px { x0: 256, y0: 128, x1: 512, y1: 256 } };
    let one = Cut { pieces: vec![whole], fills: vec![fill], mirror: false, acts: [true, false] };
    let calls = |log: &[String], what: &str| log.iter().filter(|l| l.starts_with(what)).count();
    let mut r = fault_rig(false);
    let regs = fault_regs(true, 1);
    STATES.with(|s| s.borrow_mut().clear());
    FAULT_CUT.with(|c| *c.borrow_mut() = Ok(Some(one.clone())));
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert_eq!(r.auto(&regs), Verdict::Done);
    let log = r.take();
    assert_eq!((calls(&log, "draw cb"), calls(&log, "fault_fill"), calls(&log, "fault_restore")), (2, 1, 0), "{log:#?}");
    let at = log.iter().position(|l| l.starts_with("fault_fill")).unwrap();
    assert!(log[at].contains("[(false, [256, 128, 512, 256])]") && !log[..at].iter().any(|l| l.starts_with("draw cb")), "{log:#?}");
    let states = STATES.with(|s| s.borrow().clone());
    assert!(states.iter().all(|s| s.depth_test && !s.depth_write && s.depth_compare != vk::CompareOp::ALWAYS), "the compare is kept and the write is off: {states:?}");
    // A draw the store does not cut, that writes depth: the window is closed before it.
    FAULT_CUT.with(|c| *c.borrow_mut() = Ok(None));
    let writes = fault_regs_with(true, 1, 2 | 4 | (7 << 4));
    assert_eq!(r.auto(&writes), Verdict::Done);
    let log = r.take();
    assert_eq!((calls(&log, "fault_restore"), calls(&log, "draw cb")), (1, 1), "{log:#?}");
    let (restore, draw) = (log.iter().position(|l| l.starts_with("fault_restore")).unwrap(), log.iter().position(|l| l.starts_with("draw cb")).unwrap());
    assert!(restore < draw && log[restore].contains("[(false, [256, 128, 512, 256])]"), "{log:#?}");
    // The window is empty now: another uncut draw closes nothing, the next one that asks opens it again.
    assert_eq!(r.auto(&writes), Verdict::Done);
    assert_eq!(calls(&r.take(), "fault_restore"), 0);
    FAULT_CUT.with(|c| *c.borrow_mut() = Ok(Some(one.clone())));
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert_eq!(calls(&r.take(), "fault_fill"), 1);
    // F1 (covdbz5c): a draw that only TESTS the plane and writes nothing in it is a draw `fault_window` closes the window for unless its cut serves the
    // plane (a plane marked FAULT_ZERO reads zero from a missing page where the window holds the one). The rig has no colour target, so such a draw
    // is inert and records nothing; the rule is checked on what it is made of: `ds_touches` against `ds_writes` for every plane and every use.
    let base = DsFacts { has_z: true, has_s: true, z_test: false, z_write: false, s_test: false, s_write: false, clear_z: false, clear_s: false, refm: 0, refm_bf: 0 };
    assert_eq!((ds_touches(&base), ds_writes(&base)), ((false, false), (false, false)), "a draw that uses neither plane touches neither");
    for (name, f, touches, writes) in [
        ("z test", DsFacts { z_test: true, ..base }, (true, false), (false, false)),
        ("z write", DsFacts { z_write: true, ..base }, (true, false), (true, false)),
        ("z clear", DsFacts { clear_z: true, ..base }, (true, false), (true, false)),
        ("s test", DsFacts { s_test: true, ..base }, (false, true), (false, false)),
        ("s write", DsFacts { s_write: true, ..base }, (false, true), (false, true)),
        ("s clear", DsFacts { clear_s: true, ..base }, (false, true), (false, true)),
        ("both tested", DsFacts { z_test: true, s_test: true, ..base }, (true, true), (false, false)),
    ] {
        assert_eq!((ds_touches(&f), ds_writes(&f)), (touches, writes), "{name}");
    }
    // Pieces beyond the first are counted.
    let before = crate::gpu::native_frame::images::PRT_FAULT_EXTRA_DRAWS.load(std::sync::atomic::Ordering::Relaxed);
    let (left, right) = (Piece { rect: Px { x0: 0, y0: 0, x1: 512, y1: 512 }, ..whole }, Piece { rect: Px { x0: 512, y0: 0, x1: 1024, y1: 512 }, ..whole });
    let (v, log, _, _) = fault_draw(true, 1, Ok(Some(Cut { pieces: vec![left, right], fills: vec![fill], mirror: false, acts: [true, false] })), false);
    assert_eq!((v, calls(&log, "draw cb")), (Verdict::Done, 2), "{log:#?}");
    assert!(crate::gpu::native_frame::images::PRT_FAULT_EXTRA_DRAWS.load(std::sync::atomic::Ordering::Relaxed) > before);
    // The mirrored compare (a draw with no bias, bounds test, clamp range or depth export): no window, the piece's state has the viewport's depth range and
    // the compare op mirrored, and the store was told the draw allows it.
    let (v, log, states, asks) = fault_draw(true, 1, Ok(Some(Cut { pieces: vec![whole], fills: vec![], mirror: true, acts: [true, false] })), false);
    assert_eq!((v, calls(&log, "draw cb"), calls(&log, "fault_fill"), asks.iter().all(|a| a.mirror_ok)), (Verdict::Done, 1, 0, true), "{log:#?}");
    let vp = vk::Viewport::from(states[0].viewport);
    assert_eq!((vp.min_depth, vp.max_depth, states[0].depth_compare, states[0].depth_write), (1.0, 0.0, vk::CompareOp::GREATER, false));
    // A pixel stage that exports depth (DB_SHADER_CONTROL bit 0) is not one the mirror serves: the store is told so, and the window is the form.
    FAULT_CUT.with(|c| *c.borrow_mut() = Ok(None));
    FAULT_ASKS.with(|a| a.borrow_mut().clear());
    let mut exporting = fault_regs(true, 1);
    set(&mut exporting, 0x2880C, 1);
    let mut r = fault_rig(false);
    let _ = r.auto(&exporting);
    let asks = FAULT_ASKS.with(|a| a.borrow().clone());
    assert!(asks.len() == 1 && !asks[0].mirror_ok, "{asks:?}");
    // Must change nothing: a plane that is not partially resident asks for no window.
    let (v, log, _, _) = fault_draw(false, 1, Ok(None), false);
    assert_eq!((v, calls(&log, "fault_fill"), calls(&log, "fault_restore")), (Verdict::Done, 0, 0), "{log:#?}");
}

/// covdbz5c, R6 (`target_prt_fault_split_vertex_writes`): a vertex stage that stores runs once per piece of a cut draw. A second run stores the same
/// values to the same places when the stage never reads what it writes: every written resource a buffer or pointer of a known extent that the stage
/// does not read, no read resource and no prepared guest read overlapping a written extent, no store beyond a descriptor's bounds. A load after a store,
/// an atomic (a read), an unknown read set, an unknown extent and an overlap keep the named stop. Must change nothing: a stage that stores nothing.
#[test]
fn covdbz5c_a_second_run_of_a_vertex_stage_is_the_same_only_where_it_reads_nothing_it_writes() {
    let g = |base: u64, n: u64| Resolved::Global(base, Some(n));
    let stage = |resources: Vec<Resolved>, written: Vec<bool>, read: Vec<bool>| {
        let mut s = io(1, vec![], resources);
        s.written = written;
        s.read = read;
        s
    };
    // One written buffer the stage does not read: the second run stores the same values.
    assert!(stage(vec![g(0x1000, 256)], vec![true], vec![false]).rerun_is_same());
    // A load after a store, or an atomic (counted as a read) of the written buffer: not idempotent.
    assert!(!stage(vec![g(0x1000, 256)], vec![true], vec![true]).rerun_is_same());
    // The stage does not say what it reads (empty): every resource counts as read, so the stop stays.
    assert!(!stage(vec![g(0x1000, 256)], vec![true], vec![]).rerun_is_same());
    // A written pointer with no known extent: nothing says where it stores.
    assert!(!stage(vec![Resolved::Global(0x1000, None)], vec![true], vec![false]).rerun_is_same());
    // A second resource that is read: disjoint from the written extent it is fine; overlapping it (or of unknown extent) is not.
    assert!(stage(vec![g(0x1000, 256), g(0x2000, 64)], vec![true, false], vec![false, true]).rerun_is_same());
    assert!(!stage(vec![g(0x1000, 256), g(0x10F0, 64)], vec![true, false], vec![false, true]).rerun_is_same());
    assert!(!stage(vec![g(0x1000, 256), Resolved::Global(0x2000, None)], vec![true, false], vec![false, true]).rerun_is_same());
    // A second resource neither written nor read does not matter.
    assert!(stage(vec![g(0x1000, 256), g(0x1000, 256)], vec![true, false], vec![false, false]).rerun_is_same());
    // The guest memory the preparation read (constants, descriptors): an overlap with a written extent is a read of it.
    let mut s = stage(vec![g(0x1000, 256)], vec![true], vec![false]);
    s.reads = vec![(0x4000, 16)];
    assert!(s.rerun_is_same());
    s.reads = vec![(0x10FC, 8)];
    assert!(!s.rerun_is_same());
    // A store beyond any descriptor's bounds.
    let mut s = stage(vec![g(0x1000, 256)], vec![true], vec![false]);
    s.unbounded_store = Some("unbounded");
    assert!(!s.rerun_is_same());
    // Must change nothing: no store is the same on a second run, with or without a known read set.
    assert!(stage(vec![g(0x1000, 256)], vec![false], vec![]).rerun_is_same());
    assert!(stage(vec![], vec![], vec![]).rerun_is_same());
}

/// One scratch draw of `fault_rig` (D32, LESS, write): the store's cut stops by `stop`, its scratch plan answers `plan`; the verdict, the log and the asks.
fn scratch_draw(fault: u32, stop: &'static str, plan: Result<Option<crate::gpu::native_frame::images::PrtScratchPlan>, &'static str>, vertex_writes: bool, dctl: u32)
    -> (Verdict, Vec<String>, Vec<crate::gpu::native_frame::images::PrtScratchAsk>) {
    FAULT_CUT.with(|c| *c.borrow_mut() = Err(stop));
    FAULT_SCRATCH.with(|c| *c.borrow_mut() = plan);
    SCRATCH_ASKS.with(|a| a.borrow_mut().clear());
    STATES.with(|s| s.borrow_mut().clear());
    let mut r = fault_rig(vertex_writes);
    let regs = fault_regs_with(true, fault, dctl);
    let verdict = r.auto(&regs);
    (verdict, r.take(), SCRATCH_ASKS.with(|a| a.borrow().clone()))
}

fn scratch_plan_of(holes: Vec<crate::gpu::native_frame::images::PrtFaultPx>, depth: Option<f32>, copy_out: bool) -> crate::gpu::native_frame::images::PrtScratchPlan {
    use crate::gpu::native_frame::images::{PrtScratchPlan, PrtStored};
    PrtScratchPlan {
        region: crate::gpu::native_frame::images::PrtFaultPx { x0: 0, y0: 0, x1: 1024, y1: 512 }, first_layer: 0, layers: 1, level: 0, sub: Default::default(), shape: Default::default(),
        values: PrtStored { depth, stencil: None }, holes: [vec![holes], vec![vec![]]], copy_in: [true, false], copy_out: [copy_out, false],
    }
}

/// covdbz6, rows COVDBZ-0005, 0007, 0016, 0018: the scratch round trip in the draw lane. The draw is recorded ONCE, in this order: the scratch image, the
/// real image read and the scratch written by the copy in (the region, every plane the draw uses), the scratch as the instance's depth attachment, the
/// value over each hole, the draw, the end of the instance, the scratch read and the real image written by the copy back (the region without the
/// holes, only for a plane the draw writes). A read-only draw (no depth write) copies nothing back.
#[test]
fn covdbz6_scratch_draw_order() {
    use crate::gpu::native_frame::images::PrtFaultPx as Px;
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let hole = Px { x0: 256, y0: 128, x1: 512, y1: 256 };
    let real = 0x1102590000u64 >> 8;
    let scratch = SCRATCH_IMAGE + real;
    let (v, log, asks) = scratch_draw(1, "target_prt_fault_one_compare", Ok(Some(scratch_plan_of(vec![hole], Some(1.0), true))), true, 2 | 4 | (1 << 4));
    assert_eq!(v, Verdict::Done, "{log:#?}");
    assert_eq!(asks.len(), 1, "{log:#?}");
    let pos = |what: &str| log.iter().position(|l| l.contains(what)).unwrap_or_else(|| panic!("{what} not in {log:#?}"));
    let calls = |what: &str| log.iter().filter(|l| l.starts_with(what)).count();
    // The draw once, though its vertex stage stores.
    assert_eq!(calls("draw cb"), 1, "{log:#?}");
    let order = [
        format!("use image {real} TransferSrc"), format!("use image {scratch} TransferDst"), "ds_copy".to_string(), format!("use image {scratch} Depth {{ write: true }}"),
        "begin cb".to_string(), "fault_values".to_string(), "draw cb".to_string(), "end cb".to_string(), format!("use image {scratch} TransferSrc"), format!("use image {real} TransferDst"),
    ];
    let at: Vec<usize> = order.iter().map(|o| pos(o)).collect();
    let copy_back = log.iter().rposition(|l| l.starts_with("ds_copy")).unwrap();
    assert!(at[0] < at[1] && at[1] < at[2] && at[2] < at[3] && at[3] < at[4] && at[4] < at[5] && at[5] < at[6] && at[6] < at[7] && at[7] < at[8] && at[8] < at[9] && at[9] < copy_back, "{at:?} {log:#?}");
    // The instance is begun on the scratch's view, and the value one is put in the hole.
    assert!(log[at[4]].contains(&format!("depth Some({scratch})")), "{}", log[at[4]]);
    assert!(log[at[5]].contains("depth 1") && log[at[5]].contains("[(0, [256, 128, 512, 256])]"), "{}", log[at[5]]);
    // The copy in is the whole region; the copy back is the region without the hole (no rectangle meets it).
    assert!(log[at[2]].contains(&format!("{real} -> {scratch}")) && log[at[2]].contains("DEPTH layer 0 [0, 0, 1024, 512]"), "{}", log[at[2]]);
    let back = &log[copy_back];
    assert!(back.contains(&format!("{scratch} -> {real}")), "{back}");
    let mut covered = 0u64;
    for r in back.split("DEPTH layer 0 [").skip(1) {
        let n: Vec<u32> = r.split(']').next().unwrap().split(", ").map(|v| v.parse().unwrap()).collect();
        assert!(n[2] <= hole.x0 || n[0] >= hole.x1 || n[3] <= hole.y0 || n[1] >= hole.y1, "{back}");
        covered += u64::from(n[2] - n[0]) * u64::from(n[3] - n[1]);
    }
    assert_eq!(covered, 1024 * 512 - 256 * 128, "{back}");
    // The ask carries what the draw is: the compare, the bounds test, the planes it uses and the region it reaches.
    assert_eq!(asks[0].z_bounds, None);
    assert_eq!((asks[0].touch, asks[0].write), ([true, false], [true, false]));
    assert_eq!(asks[0].region, Px { x0: 0, y0: 0, x1: 1024, y1: 512 });
    let read_only = 2 | (1 << 4);
    let stop = "target_prt_fault_one_read_only";
    let plan = || Ok(Some(scratch_plan_of(vec![hole], Some(1.0), false)));
    // With no attachment or shader writes, the draw is inert before it asks for a scratch image.
    let (v, log, asks) = scratch_draw(1, stop, plan(), false, read_only);
    assert_eq!((v, log.len(), asks.len()), (Verdict::Done, 0, 0), "{log:#?}");
    // A vertex store keeps the draw active. Read-only depth needs the copy in and no copy back.
    let (v, log, asks) = scratch_draw(1, stop, plan(), true, read_only);
    assert_eq!((v, asks.len()), (Verdict::Done, 1), "{log:#?}");
    assert_eq!((asks[0].touch, asks[0].write), ([true, false], [false, false]));
    assert_eq!(log.iter().filter(|l| l.starts_with("ds_copy")).count(), 1, "only the copy in: {log:#?}");
    assert_eq!(log.iter().filter(|l| l.starts_with("draw cb")).count(), 1, "{log:#?}");
    let copy_in = log.iter().position(|l| l.starts_with("ds_copy")).unwrap();
    let draw = log.iter().position(|l| l.starts_with("draw cb")).unwrap();
    assert!(copy_in < draw && log[copy_in].contains(&format!("{real} -> {scratch}")), "{log:#?}");
    // The scratch instance ends the group: the next draw begins its own, against the real image.
    let mut r = fault_rig(false);
    FAULT_CUT.with(|c| *c.borrow_mut() = Err("target_prt_fault_one_compare"));
    FAULT_SCRATCH.with(|c| *c.borrow_mut() = Ok(Some(scratch_plan_of(vec![hole], Some(1.0), true))));
    let regs = fault_regs(true, 1);
    assert_eq!(r.auto(&regs), Verdict::Done);
    FAULT_CUT.with(|c| *c.borrow_mut() = Ok(None));
    assert_eq!(r.auto(&regs), Verdict::Done);
    let log = r.take();
    let begins: Vec<&String> = log.iter().filter(|l| l.starts_with("begin cb")).collect();
    assert_eq!(begins.len(), 2, "{log:#?}");
    assert!(begins[0].contains(&format!("depth Some({scratch})")) && !begins[1].contains(&format!("Some({scratch})")), "{begins:?}");
}

/// covdbz6: every stop the cut returns that the scratch serves (a z-dependent ONE with no form, layers whose holes differ, a vertex stage that stores,
/// a plane the instance samples or holds read only) is Done with the scratch, once; a plan that cannot be made keeps the cut's own name; no hole in the
/// region is the draw as it is; any other stop of the cut is the store's own; a draw with no pixel is one draw with no pixel.
#[test]
fn covdbz6_former_stops_take_the_scratch() {
    use crate::gpu::native_frame::images::PrtFaultPx as Px;
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let hole = Px { x0: 0, y0: 0, x1: 512, y1: 512 };
    let dctl = 2 | 4 | (1 << 4);
    for stop in ["target_prt_fault_one_compare", "target_prt_fault_layers_differ", "target_prt_fault_split_vertex_writes", "target_prt_fault_one_sampled", "target_prt_fault_one_read_only"] {
        let (v, log, asks) = scratch_draw(1, stop, Ok(Some(scratch_plan_of(vec![hole], Some(1.0), true))), true, dctl);
        assert_eq!((v, asks.len()), (Verdict::Done, 1), "{stop}: {log:#?}");
        assert_eq!(log.iter().filter(|l| l.starts_with("draw cb")).count(), 1, "{stop}: {log:#?}");
        assert!(log.iter().any(|l| l.starts_with("ds_copy")) && log.iter().any(|l| l.starts_with("fault_values")), "{stop}: {log:#?}");
        // No stored value for a plane that acts over a hole: the stop is the cut's own, nothing is recorded.
        let (v, log, _) = scratch_draw(1, stop, Err("no_stored_depth"), true, dctl);
        assert_eq!(v, Verdict::Skip(stop), "{stop}: {log:#?}");
        assert_eq!(log.iter().filter(|l| l.starts_with("draw cb") || l.starts_with("ds_copy")).count(), 0, "{stop}: {log:#?}");
        // No hole in the draw's region: the draw as it is (no copy, no scratch image).
        let (v, log, _) = scratch_draw(1, stop, Ok(None), true, dctl);
        assert_eq!(v, Verdict::Done, "{stop}: {log:#?}");
        assert_eq!((log.iter().filter(|l| l.starts_with("draw cb")).count(), log.iter().filter(|l| l.starts_with("ds_copy") || l.starts_with("scratch")).count()), (1, 0), "{stop}: {log:#?}");
    }
    // The cut's other stops are the store's own, and the scratch is not asked.
    let (v, _, asks) = scratch_draw(1, "target_prt_fault_layout_unmodeled", Ok(Some(scratch_plan_of(vec![hole], Some(1.0), true))), false, dctl);
    assert_eq!((v, asks.len()), (Verdict::Skip("target_prt_fault_layout_unmodeled"), 0));
    // Must change nothing: a plane that is not partially resident asks the scratch nothing and records no scratch call.
    FAULT_CUT.with(|c| *c.borrow_mut() = Ok(None));
    SCRATCH_ASKS.with(|a| a.borrow_mut().clear());
    let mut r = fault_rig(false);
    assert_eq!(r.auto(&fault_regs(false, 1)), Verdict::Done);
    let log = r.take();
    assert!(SCRATCH_ASKS.with(|a| a.borrow().is_empty()));
    assert!(!log.iter().any(|l| l.starts_with("ds_copy") || l.starts_with("scratch") || l.starts_with("fault_values")), "{log:#?}");
    assert_eq!(log.iter().filter(|l| l.starts_with("draw cb")).count(), 1);
}

/// covdbz7 R3, rows COVDBZ-0005, 0007, 0016, 0018: a batch that closes inside the scratch round trip (the recorder starts another command buffer at one of the
/// image uses of the copy in) is followed, not refused: the draw, the instance it is in, the value clears, the state and the copy back all land in the
/// command buffer that is current, once, and `DRAW_BATCH_SPLIT` is no longer the answer. Each split moves the buffer on by the same step as without it
/// (the recorder's fake adds 10 per closed batch).
#[test]
fn covdbz7_scratch_follows_a_new_recording() {
    use crate::gpu::native_frame::images::PrtFaultPx as Px;
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let hole = Px { x0: 256, y0: 128, x1: 512, y1: 256 };
    let cb_of = |line: &str| -> u64 { line.split("cb").nth(1).unwrap().split(' ').next().unwrap().parse().unwrap() };
    // How many image uses come before the copy in (the group's own declarations): the splits that follow them are the round trip's.
    let scratch_run = |splits: u32| {
        FAULT_CUT.with(|c| *c.borrow_mut() = Err("target_prt_fault_one_compare"));
        FAULT_SCRATCH.with(|c| *c.borrow_mut() = Ok(Some(scratch_plan_of(vec![hole], Some(1.0), true))));
        SCRATCH_ASKS.with(|a| a.borrow_mut().clear());
        let mut r = fault_rig(false);
        r.splits.set(splits);
        let regs = fault_regs_with(true, 1, 2 | 4 | (1 << 4));
        let v = r.auto(&regs);
        (v, r.take())
    };
    let (v, plain) = scratch_run(0);
    assert_eq!(v, Verdict::Done, "{plain:#?}");
    let first_copy = plain.iter().position(|l| l.starts_with("ds_copy")).expect("a copy in");
    let before = plain[..first_copy].iter().filter(|l| l.starts_with("use image")).count().saturating_sub(2) as u32;
    let base = cb_of(plain.iter().rev().find(|l| l.starts_with("draw cb")).unwrap());
    // The copy in declares three image uses (the real image read, the scratch written, the scratch as the attachment): a split at each.
    for k in 1..=3u32 {
        let splits = before + k;
        let (v, log) = scratch_run(splits);
        assert_eq!(v, Verdict::Done, "splits {splits} ({k} inside the round trip): {log:#?}");
        assert_eq!(log.iter().filter(|l| l.starts_with("batch closed")).count(), splits as usize, "{log:#?}");
        let last = |p: &str| log.iter().rposition(|l| l.starts_with(p)).unwrap_or_else(|| panic!("splits {splits}: no {p}: {log:#?}"));
        assert_eq!(log.iter().filter(|l| l.starts_with("draw cb")).count(), 1, "one draw: {log:#?}");
        let draw = cb_of(&log[last("draw cb")]);
        // The state, the instance, the value clears, the draw and its end are in one buffer; the buffer moves on by one step per closed batch.
        for what in ["state cb", "begin cb", "fault_values cb", "end cb"] {
            assert_eq!(cb_of(&log[last(what)]), draw, "splits {splits}: {what}: {log:#?}");
        }
        assert_eq!(draw, base + 10 * u64::from(splits), "splits {splits}: {log:#?}");
        // The copy back follows the draw in the buffer that is current; the copy in is in the buffer the second use left (the third use closes after it).
        let copies: Vec<usize> = (0..log.len()).filter(|&i| log[i].starts_with("ds_copy")).collect();
        assert_eq!(copies.len(), 2, "{log:#?}");
        assert!(copies[0] < last("draw cb") && last("draw cb") < copies[1] && cb_of(&log[copies[1]]) == draw, "{log:#?}");
        assert_eq!(cb_of(&log[copies[0]]), draw - if k == 3 { 10 } else { 0 }, "splits {splits}: {log:#?}");
    }
}

/// covdbz7 R4: a multisampled depth image's sample locations are the recorder's to know (`VK_IMAGE_CREATE_SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_BIT_EXT`: a
/// transition of such an image names them). The scratch of the round trip gets its history once (created over the whole image, once per lane), takes the real
/// image's with the copy in, is the image the draw renders (the ledger names the scratch, not the real image), and gives it back with the copy back. A draw
/// that is not multisampled makes none of these calls (must change nothing).
#[test]
fn covdbz7_scratch_registers_its_locations() {
    use crate::gpu::native_frame::images::PrtFaultPx as Px;
    use super::super::msaa;
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let hole = Px { x0: 256, y0: 128, x1: 512, y1: 256 };
    let real = 0x1102590000u64 >> 8;
    let scratch = SCRATCH_IMAGE + real;
    let four = vk::SampleCountFlags::TYPE_4;
    let run = |multisampled: bool, draws: usize| -> Vec<String> {
        FAULT_CUT.with(|c| *c.borrow_mut() = Err("target_prt_fault_one_compare"));
        FAULT_SCRATCH.with(|c| *c.borrow_mut() = Ok(Some(scratch_plan_of(vec![hole], Some(1.0), true))));
        LOCS.with(|l| l.borrow_mut().clear());
        let mut r = fault_rig(false);
        let mut regs = fault_regs_with(true, 1, 2 | 4 | (1 << 4));
        if multisampled {
            r.msaa.set(Some(Capabilities {
                color_sample_counts: four, depth_sample_counts: four, sample_location_counts: four,
                standard_sample_locations: true, sample_locations: true, variable_sample_locations: true,
                sample_location_grid: [2, 2], sample_location_grids: [[2, 2]; 5], sample_location_range: [0.0, 0.9375], sample_location_bits: 4,
                ..Default::default()
            }));
            msaa::radv_words(&mut regs, 2);
            set(&mut regs, 0x28040, 3 | (2 << 2) | (1 << 12) | (1 << 9));
            set(&mut regs, 0x28C74, (2 << 12) | (2 << 15));
        }
        for _ in 0..draws {
            assert_eq!(r.auto(&regs), Verdict::Done, "{:#?}", r.take());
        }
        LOCS.with(|l| l.borrow().clone())
    };
    let calls = run(true, 2);
    let at = |p: &str| calls.iter().position(|l| l.starts_with(p)).unwrap_or_else(|| panic!("no {p}: {calls:#?}"));
    let created: Vec<&String> = calls.iter().filter(|l| l.starts_with(&format!("created {scratch}"))).collect();
    assert_eq!(created.len(), 1, "once per lane, not once per draw: {calls:#?}");
    assert!(created[0].contains("mip: 0, levels: 1, layer: 0, layers: 1") && created[0].contains("compatible false"), "{created:?}");
    let (copy_in, copy_out) = (at(&format!("copied {real} -> {scratch}")), at(&format!("copied {scratch} -> {real}")));
    let rendered = at(&format!("rendered {scratch}"));
    assert!(at("created") < copy_in && copy_in < rendered && rendered < copy_out, "{calls:#?}");
    assert!(!calls.iter().any(|l| l.starts_with(&format!("rendered {real}"))), "the ledger names the scratch, not the real image: {calls:#?}");
    assert!(calls[rendered].contains("DEPTH"), "{}", calls[rendered]);
    // Two draws: two copies each way, one creation.
    assert_eq!(calls.iter().filter(|l| l.starts_with("copied")).count(), 4, "{calls:#?}");
    // Not multisampled: no ledger call at all.
    assert!(run(false, 1).is_empty());
}

// ---------------------------------------------------------------------------------------------
// State from the registers
// ---------------------------------------------------------------------------------------------

fn state(regs: &Regs, pixel_mrt: u32) -> Result<EmitState, &'static str> {
    let sel = ColorSelect::of(regs, pixel_mrt);
    let (t, facts) = targets::decode(regs, sel)?;
    state_of(regs, &t, &facts, sel, false)
}

#[test]
fn the_viewport_is_the_transform_and_the_scissor_the_intersection() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = regs_with(0x10d0980000);
    let s = state(&regs, 1).unwrap();
    let v = vk::Viewport::from(s.viewport);
    assert_eq!((v.x, v.y, v.width, v.height, v.min_depth, v.max_depth), (0.0, 0.0, 3840.0, 2160.0, 0.0, 1.0));
    assert_eq!((s.scissor.offset.x, s.scissor.offset.y, s.scissor.extent.width, s.scissor.extent.height), (0, 0, 3840, 2160));
    assert_eq!(s.topology, vk::PrimitiveTopology::TRIANGLE_LIST);
    assert_eq!(s.color_count, 1);
    assert_eq!(s.colors[0].write_mask, vk::ColorComponentFlags::from_raw(0xF));
    assert!(!s.colors[0].enable && !s.depth_test && !s.rasterizer_discard);
    assert_eq!(s.blend_constants, Some([0; 4]));
}

#[test]
fn blend_comes_from_the_blend_control_through_the_native_table() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut regs = regs_with(0x10d0980000);
    // Enable, src alpha / one minus src alpha, add; separate alpha: one / zero.
    let control = (1 << 30) | (1 << 29) | 4 | (5 << 8) | (1 << 16) | (0 << 24);
    set(&mut regs, 0x28780, control);
    let s = state(&regs, 1).unwrap();
    let b = s.colors[0];
    assert!(b.enable);
    assert_eq!(b.color, (vk::BlendFactor::SRC_ALPHA, vk::BlendFactor::ONE_MINUS_SRC_ALPHA, vk::BlendOp::ADD));
    assert_eq!(b.alpha, (vk::BlendFactor::ONE, vk::BlendFactor::ZERO, vk::BlendOp::ADD));
    // BOTH_SRC_ALPHA in the source field is the D3D9 pair (SRC_ALPHA, ONE_MINUS_SRC_ALPHA); a BOTH factor in a destination field alone
    // has no source and stays refused (covcb2b).
    set(&mut regs, 0x28780, (1 << 30) | 11);
    let b = state(&regs, 1).unwrap().colors[0];
    assert_eq!(b.color, (vk::BlendFactor::SRC_ALPHA, vk::BlendFactor::ONE_MINUS_SRC_ALPHA, vk::BlendOp::ADD));
    set(&mut regs, 0x28780, (1 << 30) | (11 << 8));
    assert_eq!(state(&regs, 1), Err(refusal::BLEND_UNSUPPORTED).map(|_: ()| unreachable!()));
}

/// Made-up words for `targetstate`: the target state rules, over the rig's one written slot.
#[test]
fn a_bypass_or_integer_slot_is_drawn_with_blend_off_and_any_other_slot_blends() {
    // CB_BLENDn_CONTROL: ENABLE, COLOR_SRCBLEND SRC_ALPHA, COLOR_DESTBLEND ONE_MINUS_SRC_ALPHA, ADD (the equation a blend over uses).
    let over = (1u32 << 30) | 4 | (5 << 8);
    let slot = |info: u32| {
        let mut regs = regs_with(0x10d0980000);
        set(&mut regs, 0x28C70, info);
        set(&mut regs, 0x28780, over);
        state(&regs, 1)
    };
    // R32_UINT and R32_SINT (format 4, number types 4 and 5): the blend equation is not used.
    for ntype in [4u32, 5] {
        let s = slot((4 << 2) | (ntype << 8)).unwrap_or_else(|e| panic!("number type {ntype}: {e}"));
        assert!(!s.colors[0].enable, "number type {ntype}");
        assert_eq!(s.colors[0].write_mask, vk::ColorComponentFlags::from_raw(0xF));
    }
    // BLEND_BYPASS (INFO bit 16) on a float slot, with and without SIMPLE_FLOAT (bit 17).
    for extra in [1u32 << 16, (1 << 16) | (1 << 17)] {
        assert!(!slot((5 << 2) | (7 << 8) | extra).unwrap().colors[0].enable, "INFO bits {extra:#x}");
    }
    // Must change nothing: the float slot blends as it did, with SIMPLE_FLOAT 0 or 1; so does a UNORM one (number type 0).
    for info in [(5 << 2) | (7 << 8), (5 << 2) | (7 << 8) | (1 << 17), (10 << 2), (10 << 2) | (1 << 17)] {
        let s = slot(info).unwrap();
        assert!(s.colors[0].enable, "INFO {info:#x}");
        assert_eq!(s.colors[0].color, (vk::BlendFactor::SRC_ALPHA, vk::BlendFactor::ONE_MINUS_SRC_ALPHA, vk::BlendOp::ADD));
    }
}

#[test]
fn ps_invoke_disable_with_no_plane_bound_is_a_rasterizer_discard_and_with_a_plane_a_refusal() {
    let mut regs = regs_with(0x10d0980000);
    assert!(!state(&regs, 1).unwrap().rasterizer_discard);
    // PS_INVOKE_DISABLE (DB_RENDER_CONTROL bit 13), no depth or stencil plane: the pixel stage never runs.
    set(&mut regs, 0x28000, 1 << 13);
    assert!(state(&regs, 1).unwrap().rasterizer_discard);
    // A depth clear and every copy bit beside it on a draw with no plane: they act on no surface, and the draw is not a discard.
    for bit in [1u32, 2, 4, 8, 0x80, 0xF00, 0x1000] {
        set(&mut regs, 0x28000, bit);
        assert!(!state(&regs, 1).unwrap().rasterizer_discard, "bit {bit:#x}");
    }
    // The clip's own kill is still a discard, and the two together are one.
    set(&mut regs, 0x28810, (1 << 19) | (1 << 22));
    set(&mut regs, 0x28000, 1 << 13);
    assert!(state(&regs, 1).unwrap().rasterizer_discard);
    // A depth plane bound: DEPTH_COPY keeps its refusal; PS_INVOKE_DISABLE is no discard (depth is still written) but a depth-only draw
    // (`ps_invoke_disable_with_a_depth_plane_binds_no_fragment_shader_and_runs_depth_only`).
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x28040, 1);
    set(&mut regs, 0x2801C, (2159 << 16) | 3839);
    set(&mut regs, 0x28000, 1 << 2);
    // (A copy draw of the bound plane is covdbs4's: it is no longer a DB_RENDER_CONTROL refusal, `targets::depth_block::copy_of` names what it lacks.)
    assert_ne!(state(&regs, 1).err(), Some(targets::refusal::DB_RENDER_CONTROL_UNSUPPORTED));
    set(&mut regs, 0x28000, PS_INVOKE_DISABLE);
    assert!(!state(&regs, 1).unwrap().rasterizer_discard);
}

/// PS_INVOKE_DISABLE (DB_RENDER_CONTROL bit 13) with a depth or stencil plane bound: the draw runs depth and stencil only. The pixel stage
/// is dropped from the pair, the store is asked for the program by the pixel hash the game made it with, no fragment shader object is bound,
/// no colour attachment is begun, no pixel resource is bound, and the depth test and write are the registers'.
#[test]
fn ps_invoke_disable_with_a_depth_plane_binds_no_fragment_shader_and_runs_depth_only() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    // Depth test on (ZFUNC 3), depth write on, no stencil: DB_DEPTH_CONTROL bits 1 and 2.
    let dctl = 2 | 4 | (3 << 4);
    let run = |db: u32, stencil: bool, dctl: u32| {
        let mut r = rig();
        script_textured(&mut r, 0x1000, 0x10_0100);
        ASKED_PIXELS.with(|a| a.borrow_mut().clear());
        let mut regs = regs_with_depth(0x10d0980000, dctl, stencil);
        set(&mut regs, 0x28000, db);
        let verdict = r.auto(&regs);
        r.close();
        let asked = ASKED_PIXELS.with(|a| a.borrow().clone());
        (verdict, r.take(), asked)
    };
    // Must change nothing: the same draw without the bit binds the fragment shader, begins its colour attachment, pushes the pixel texture.
    let (verdict, log, asked) = run(0, false, dctl);
    assert_eq!(verdict, Verdict::Done, "{log:#?}");
    assert_eq!(asked, vec![Some(0xbb)]);
    assert!(log.iter().any(|l| l == "shaders 11 Some(12)"), "{log:#?}");
    assert!(log.iter().any(|l| l.starts_with("begin") && !l.contains("colors[]")), "{log:#?}");
    assert_eq!(log.iter().filter(|l| l.starts_with("desc ")).map(|l| l.matches("Image {").count()).sum::<usize>(), 1, "{log:#?}");
    // Every plane combination: depth only, depth and stencil, and the stencil plane alone (DB_Z_INFO invalid, DB_STENCIL_INFO bound).
    for (stencil, z, dctl) in [(false, 3u32, dctl), (true, 3, dctl | 1), (true, 0, 1 | (3 << 8))] {
        let mut r = rig();
        script_textured(&mut r, 0x1000, 0x10_0100);
        ASKED_PIXELS.with(|a| a.borrow_mut().clear());
        let mut regs = regs_with_depth(0x10d0980000, dctl, stencil);
        set(&mut regs, 0x28040, z);
        set(&mut regs, 0x28000, PS_INVOKE_DISABLE);
        assert_eq!(r.auto(&regs), Verdict::Done, "plane z {z} stencil {stencil}");
        r.close();
        let log = r.take();
        assert_eq!(ASKED_PIXELS.with(|a| a.borrow().clone()), vec![Some(0xbb)], "the stored program is asked for as the game made it");
        assert!(log.iter().any(|l| l == "shaders 11 None"), "{log:#?}");
        assert!(!log.iter().any(|l| l.starts_with("shaders") && l.contains("Some")), "{log:#?}");
        // No colour attachment of the pixel stage's slot: the instance has the depth plane only.
        let begins: Vec<&String> = log.iter().filter(|l| l.starts_with("begin")).collect();
        assert_eq!(begins.len(), 1, "{log:#?}");
        assert!(begins[0].contains("colors[]") || !begins[0].contains("colors[1"), "{begins:?}");
        // No pixel resource: the texture of the pixel stage is not bound.
        assert_eq!(log.iter().filter(|l| l.starts_with("desc ")).map(|l| l.matches("Image {").count()).sum::<usize>(), 0, "{log:#?}");
        assert_eq!(count(&log, "draw"), 1, "{log:#?}");
    }
    // The depth test and write are the registers' (state_of): the pixel stage's absence does not touch them.
    let mut regs = regs_with_depth(0x10d0980000, dctl, false);
    set(&mut regs, 0x28000, PS_INVOKE_DISABLE);
    let (t, f) = targets::decode(&regs, ColorSelect::of(&regs, 0)).expect("PS_INVOKE_DISABLE with a plane bound is no refusal");
    let s = state_of(&regs, &t, &f, ColorSelect::of(&regs, 0), false).unwrap();
    assert!(s.depth_test && s.depth_write && !s.rasterizer_discard, "the draw is not a discard: depth is written");
    assert_eq!(s.color_count, 0);
    // The DB copy bits and a depth clear beside it stay refused (never loosened), and a bit above 13 too. The copy parameters (bits 7 to 11) are read
    // only by a copy (`depth_block::render_control_allowed`): alone they are no refusal, with a copy bit they are.
    for bit in [1u32 << 2, 1 << 3, (1 << 7) | (1 << 2), (1 << 8) | (1 << 3), (1 << 11) | (1 << 2), 1 << 14, 1 << 31] {
        let (verdict, log, _) = run(PS_INVOKE_DISABLE | bit, false, dctl);
        assert!(matches!(verdict, Verdict::Skip(_)), "bit {bit:#x} {log:#?}");
        assert_eq!(count(&log, "draw"), 0);
    }
    let (verdict, ..) = run(PS_INVOKE_DISABLE | 1, false, dctl);
    assert_eq!(verdict, Verdict::Skip(targets::refusal::DEPTH_CLEAR_UNSUPPORTED));
    // The attachless discard of the piece before is unchanged: no plane bound, the pixel stage kept, the draw a rasterizer discard.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    ASKED_PIXELS.with(|a| a.borrow_mut().clear());
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x28000, PS_INVOKE_DISABLE);
    assert_eq!(r.auto(&regs), Verdict::Done);
    r.close();
    let log = r.take();
    assert!(log.iter().any(|l| l == "shaders 11 Some(12)"), "{log:#?}");
    assert_eq!(ASKED_PIXELS.with(|a| a.borrow().clone()), vec![Some(0xbb)]);
}

#[test]
fn a_draw_with_no_pixel_stage_and_the_bit_set_keeps_its_pair() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    // A game draw that binds no pixel program (`pixel` None) with the bit and a plane: nothing to drop, the store asked with no pixel hash.
    let mut r = rig();
    let (vs, _, _) = textured(0x1000, 0x10_0100);
    *r.script.borrow_mut() = Some(Ok((vs, None)));
    r.store = Store(Ok(program(vec![named(GfxStage::Vertex, 0, BindKind::Buffer)], false)));
    ASKED_PIXELS.with(|a| a.borrow_mut().clear());
    let mut regs = regs_with_depth(0x10d0980000, 2 | 4 | (3 << 4), false);
    set(&mut regs, 0x28000, PS_INVOKE_DISABLE);
    assert_eq!(r.auto(&regs), Verdict::Done);
    r.close();
    assert!(r.take().iter().any(|l| l == "shaders 11 None"));
    assert_eq!(ASKED_PIXELS.with(|a| a.borrow().clone()), vec![None]);
}

#[test]
fn a_bypassed_slot_never_picks_the_dual_source_form_and_is_not_refused_for_its_equation() {
    // CB_BLENDn_CONTROL: ENABLE, COLOR_SRCBLEND SRC1_COLOR (15), COLOR_DESTBLEND INV_SRC1_COLOR (16), ADD; alpha the same factors (ALPHA_* at 20:16, 28:24).
    let src1 = (1u32 << 30) | (1 << 29) | 15 | (16 << 8) | (15 << 16) | (16 << 24);
    let slot = |info: u32, control: u32| {
        let mut regs = regs_with(0x10d0980000);
        set(&mut regs, 0x28C70, info);
        set(&mut regs, 0x28780, control);
        state(&regs, 1)
    };
    // A float slot with the SRC1 equation blends: the factors are the state's and `form_need` reads the second source.
    let s = slot((5 << 2) | (7 << 8), src1).unwrap();
    assert!(s.colors[0].enable);
    assert!([s.colors[0].color.0, s.colors[0].color.1].into_iter().any(ds::dual_source));
    // The same equation on a bypass slot, an integer slot of either kind: blend off, the default factors, and no dual-source factor anywhere.
    for info in [(5 << 2) | (7 << 8) | (1 << 16), (4 << 2) | (4 << 8), (4 << 2) | (5 << 8), (5 << 2) | (7 << 8) | (1 << 16) | (1 << 17)] {
        let s = slot(info, src1).unwrap_or_else(|e| panic!("INFO {info:#x}: {e}"));
        let c = s.colors[0];
        assert!(!c.enable, "INFO {info:#x}");
        assert!(![c.color.0, c.color.1, c.alpha.0, c.alpha.1].into_iter().any(ds::dual_source), "INFO {info:#x}");
    }
    // An equation the native table has no form for is no refusal on a slot that does not use it, and stays one on a slot that blends.
    let unmapped = (1u32 << 30) | (31 << 0);
    assert!(tables::blend_equation(unmapped).is_err(), "the made-up control must be one the table refuses");
    assert_eq!(slot((5 << 2) | (7 << 8), unmapped).err(), Some(refusal::BLEND_UNSUPPORTED));
    assert!(!slot((5 << 2) | (7 << 8) | (1 << 16), unmapped).unwrap().colors[0].enable);
    assert!(!slot((4 << 2) | (4 << 8), unmapped).unwrap().colors[0].enable);
}

#[test]
fn what_the_registers_cannot_prove_refuses_by_name() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = regs_with(0x10d0980000);
    let expect = |f: &dyn Fn(&mut Regs), name: &'static str| {
        let mut r = base.clone();
        f(&mut r);
        assert_eq!(state(&r, 1).err(), Some(name));
    };
    // The rectangle types (7 and 17) are the triangle list of their three vertices: the geometry stage of the rect form adds the fourth corner.
    for ty in [7, 0x11] {
        let mut r = base.clone();
        r.set(Space::Uc, 0x242, ty);
        assert_eq!(state(&r, 1).map(|s| s.topology), Ok(vk::PrimitiveTopology::TRIANGLE_LIST), "type {ty}");
    }
    expect(&|r| { r.set(Space::Uc, 0x242, 20); }, ds::refusal::PRIMITIVE_QUAD);
    // The transform enables clear are a transform of their own (covpa2v, `pastate::vte_words`); a window-space vertex format bit (VTX_XY_FMT) is the
    // vertex form's position transform since covpa2v2 (ddf10eaac, `pastate::pa_form`), whose clip volume is the stage's ClipDistance: the draw state
    // names what the device lacks (these tests hold no device, so the report offers no ClipDistance; a device that offers it takes the form,
    // `pastate_tests::covpa2v2_*`).
    expect(&|r| set(r, 0x28818, 0x100), crate::gpu::native_frame::pastate::form_refusal::DEVICE_CLIP);
    // The dual mode with both types points: the point size is the register's (the rig's size words are zero: a point of no size is named).
    expect(&|r| set(r, 0x28814, 1 << 3), ds::refusal::POINT_SIZE_ZERO);
    // ... and the vertex stage's own size (USE_VTX_POINT_SIZE) is the program's, whatever the size words hold (`the_vertex_stages_own_point_size_...`).
    // The dual mode with another type for each face is not one Vulkan polygon mode.
    expect(&|r| set(r, 0x28814, (1 << 3) | (2 << 5) | (1 << 8)), ds::refusal::POLYGON_FACES);
    // The dual mode with triangles for both faces (the title frame's 0x1000248) is the fill.
    let mut dual = base.clone();
    set(&mut dual, 0x28814, (1 << 3) | (2 << 5) | (2 << 8));
    assert!(state(&dual, 1).is_ok());
    // PA_SC_AA_MASK words that differ between the pixels of a quad are not a refusal of the state (covpa2r2): the draw's Vulkan mask is all ones and the pixel
    // stage's form writes each pixel's own.
    let mut aa = base.clone();
    set(&mut aa, 0x28C38, 0xFFFF);
    assert!(state(&aa, 1).is_ok());
    // The clip volume: the -1..1 clip space, a user clip plane, one Z clip disabled with the clamp off.
    expect(&|r| set(r, 0x28810, 1 << 26), ds::refusal::CLIP_SPACE);
    // A user clip plane is the vertex form's ClipDistance since covpa2v2 (ddf10eaac): the draw state asks the device for it, and the test's empty report
    // offers none (a device that offers it takes the draw, `pastate_tests`).
    expect(&|r| set(r, 0x28810, (1 << 19) | 1), crate::gpu::native_frame::pastate::form_refusal::DEVICE_CLIP);
    // Stream output.
    expect(&|r| set(r, 0x28B94, 1), ds::refusal::STREAMOUT);
    // The edge flag with a polygon mode other than fill (the mode word's front type, bits 5..7: 1 = lines).
    expect(&|r| { set(r, 0x2881C, 1 << 17); set(r, 0x28814, (1 << 3) | (1 << 5) | (1 << 8)); }, ds::refusal::VS_OUT_EDGE_FLAG);
    // A viewport index output whose viewport 3 (programmed) has a clamp range other than the one Vulkan clamps it to: viewport 0's registers say
    // the clamp is [0, 1] and the viewport's own range, viewport 3's ZMIN and ZMAX say [0, 0.5].
    expect(&|r| {
        set(r, 0x2881C, 1 << 21 | 1 << 19);
        set(r, 0x28810, (1 << 19) | (3 << 26));
        set(r, 0x282D0, 0f32.to_bits());
        set(r, 0x282D4, 1f32.to_bits());
        for (k, v) in [100.0f32, 300.0, -50.0, 150.0, 1.0, 0.0].into_iter().enumerate() {
            set(r, 0x2843C + 0x18 * 3 + 4 * k as u32, v.to_bits());
        }
        set(r, 0x282D0 + 8 * 3, 0f32.to_bits());
        set(r, 0x282D4 + 8 * 3, 0.5f32.to_bits());
    }, ds::refusal::VS_OUT_VIEWPORT_CLAMP);
    // The same viewport with a scale of zero on a line draw (a triangle draw draws nothing through it, `pastate::geometry`): its own refusal, as for viewport 0.
    expect(&|r| {
        r.set(Space::Uc, 0x242, 2);
        set(r, 0x28A08, 8);
        set(r, 0x2881C, 1 << 21 | 1 << 19);
        for k in 0..6u32 {
            set(r, 0x2843C + 0x18 * 5 + 4 * k, if k == 0 { 0 } else { 0x3F80_0000 });
        }
    }, crate::gpu::native_frame::pastate::form_refusal::TRANSFORM_BY_VIEWPORT_INDEX);
}

#[test]
fn a_viewport_index_draw_sets_sixteen_viewports_and_scissors() {
    let base = regs_with(0x10d0980000);
    // A draw without the output has one viewport: viewports 1 to 15 are not read (a value in viewport 3's words changes nothing).
    let one = state(&base, 1).unwrap();
    assert!(one.extra.is_empty());
    let mut plain = base.clone();
    set(&mut plain, 0x2843C + 0x18 * 3, 0x3F80_0000);
    set(&mut plain, 0x28250 + 8 * 3, 0x1234_5678);
    assert_eq!(state(&plain, 1).unwrap(), one, "viewports above zero are read only by a draw that writes the index");
    // The index bit alone, without the misc vector, writes nothing: no viewport set either.
    let mut bit_only = base.clone();
    set(&mut bit_only, 0x2881C, 1 << 19);
    assert!(state(&bit_only, 1).unwrap().extra.is_empty());
    // With the misc vector and the index: sixteen viewports. Viewport 3 is programmed (a 200 by 100 rectangle at (200, 200), flipped in y, depth
    // 0 to 1) with its own scissor; the others were never programmed.
    let mut r = base.clone();
    set(&mut r, 0x2881C, 1 << 21 | 1 << 19);
    for (k, v) in [100.0f32, 300.0, -50.0, 150.0, 1.0, 0.0].into_iter().enumerate() {
        set(&mut r, 0x2843C + 0x18 * 3 + 4 * k as u32, v.to_bits());
    }
    set(&mut r, 0x28A48, 2);
    set(&mut r, 0x28250 + 8 * 3, (10 << 16) | 20);
    set(&mut r, 0x28254 + 8 * 3, (110 << 16) | 220);
    let s = state(&r, 1).unwrap();
    // (Viewport 0 and everything else about the draw is what it was.)
    assert_eq!((s.viewport, s.scissor), (one.viewport, one.scissor));
    assert_eq!(s.extra.len(), ds::VIEWPORTS - 1);
    let v3 = vk::Viewport::from(s.extra[2].0);
    assert_eq!((v3.x, v3.y, v3.width, v3.height, v3.min_depth, v3.max_depth), (200.0, 200.0, 200.0, -100.0, 0.0, 1.0));
    assert_eq!((s.extra[2].1.offset.x, s.extra[2].1.offset.y, s.extra[2].1.extent.width, s.extra[2].1.extent.height), (20, 10, 200, 100));
    // A slot never programmed has viewport 0's values and no pixel; the draw draws through viewport 0 and 3.
    for n in (1..ds::VIEWPORTS).filter(|&n| n != 3) {
        let (v, sc) = s.extra[n - 1];
        assert_eq!(v, s.viewport, "slot {n}");
        assert_eq!((sc.extent.width, sc.extent.height), (0, 0), "slot {n}");
    }
    assert!(!s.scissors_empty());
    // The bounding box of the scissors is viewport 0's (the whole target) here; with viewport 0's scissor empty it is viewport 3's.
    assert_eq!(s.scissor_bounds(), (0, 0, 3840, 2160));
    let mut only3 = s.clone();
    only3.scissor.extent = vk::Extent2D { width: 0, height: 0 };
    assert!(!only3.scissors_empty());
    assert_eq!(only3.scissor_bounds(), (20, 10, 220, 110));
    let mut none = only3.clone();
    none.extra[2].1.extent = vk::Extent2D { width: 0, height: 0 };
    assert!(none.scissors_empty());
    // Viewport 1 programmed as well, with a viewport scissor that does not reach: its scissor is the framebuffer clamp, and an empty scissor
    // word (bottom-right at the origin) is ignored as for viewport 0.
    for (k, v) in [10.0f32, 20.0, -10.0, 20.0, 1.0, 0.0].into_iter().enumerate() {
        set(&mut r, 0x2843C + 0x18 + 4 * k as u32, v.to_bits());
    }
    let s1 = state(&r, 1).unwrap();
    assert_eq!(vk::Viewport::from(s1.extra[0].0).width, 20.0);
    assert_eq!((s1.extra[0].1.extent.width, s1.extra[0].1.extent.height), (3840, 2160));
    // A slot whose words are not a viewport (a zero x scale with other words set) draws nothing through it on a triangle draw (an empty scissor,
    // `pastate::geometry`) and is refused by the viewport's own name on a line draw, not made a hole.
    let mut bad = r.clone();
    set(&mut bad, 0x2843C + 0x18 * 7 + 4, 0x3F80_0000);
    let sb = state(&bad, 1).unwrap();
    assert_eq!((sb.extra[6].1.extent.width, sb.extra[6].1.extent.height), (0, 0));
    assert!(!sb.rasterizer_discard, "the other viewports still draw");
    bad.set(Space::Uc, 0x242, 2);
    set(&mut bad, 0x28A08, 8);
    // covpa2v2 (ddf10eaac): a zero scale of a line draw is the vertex form's position transform of viewport 0, so on a viewport the stage can pick
    // (viewport 7) it is the named stop `vertex_transform_by_viewport_index`, not `viewport_scale_unusable`.
    assert_eq!(state(&bad, 1).err(), Some(crate::gpu::native_frame::pastate::form_refusal::TRANSFORM_BY_VIEWPORT_INDEX));
    // The depth clamp: the viewport's own range for every programmed viewport, or the draw's one user range for all.
    let mut clamp = r.clone();
    set(&mut clamp, 0x28810, (1 << 19) | (3 << 26));
    set(&mut clamp, 0x282D0, 0f32.to_bits());
    set(&mut clamp, 0x282D4, 1f32.to_bits());
    for n in [1u32, 3] {
        set(&mut clamp, 0x282D0 + 8 * n, 0f32.to_bits());
        set(&mut clamp, 0x282D4 + 8 * n, 1f32.to_bits());
    }
    assert!(state(&clamp, 1).is_ok());
    set(&mut clamp, 0x282D4 + 8, 0.75f32.to_bits());
    assert_eq!(state(&clamp, 1).err(), Some(ds::refusal::VS_OUT_VIEWPORT_CLAMP));
    // (An unprogrammed slot's clamp registers are not read.)
    let mut unread = clamp.clone();
    set(&mut unread, 0x282D4 + 8, 1f32.to_bits());
    set(&mut unread, 0x282D4 + 8 * 9, 0x7FC0_0000);
    assert!(state(&unread, 1).is_ok());
}

#[test]
fn a_layer_output_draw_begins_a_rendering_of_the_slice_count_every_attachment_views() {
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    // The colour slot views slices 0 to 3 (CB_COLOR0_VIEW SLICE_MAX bits 25:13); the vertex stage writes the layer.
    let mut layered = regs_with(0x10d0980000);
    set(&mut layered, 0x28C6C, 3 << 13);
    let mut writes_layer = layered.clone();
    set(&mut writes_layer, 0x2881C, 1 << 21 | 1 << 18);
    let sel = ColorSelect::of(&writes_layer, 1);
    let (t, _) = targets::decode(&writes_layer, sel).unwrap();
    assert_eq!(t.layered, Some(4));
    let (t_plain, _) = targets::decode(&layered, sel).unwrap();
    assert_eq!(t_plain.layered, None, "without the output the draw is one layer, as it was");
    assert_ne!(t, t_plain, "a layered draw is not in a one-layer rendering instance");
    assert_eq!(r.auto(&writes_layer), Verdict::Done);
    assert_eq!(r.auto(&writes_layer), Verdict::Done);
    // A draw of the same slices without the output ends the layered instance and begins a one-layer one.
    assert_eq!(r.auto(&layered), Verdict::Done);
    r.close();
    let log = r.take();
    let begins: Vec<&String> = log.iter().filter(|l| l.starts_with("begin")).collect();
    assert_eq!(begins.len(), 2, "{log:#?}");
    assert!(begins[0].ends_with(" layers 4"), "{begins:?}");
    assert!(!begins[1].contains("layers"), "{begins:?}");
    // One slice: the layer output changes nothing (the rendering is one layer, the group is the plain one).
    let mut one = regs_with(0x10d0980000);
    set(&mut one, 0x2881C, 1 << 21 | 1 << 18);
    let (t1, _) = targets::decode(&one, sel).unwrap();
    assert_eq!(t1, targets::decode(&regs_with(0x10d0980000), sel).unwrap().0);
    // Attachments that view different slice counts, with the layer output: refused by name.
    let mut r2 = regs_with_depth(0x10d0980000, 2 | (3 << 4), false);
    set(&mut r2, 0x28C6C, 3 << 13);
    set(&mut r2, 0x2881C, 1 << 21 | 1 << 18);
    assert_eq!(targets::decode(&r2, sel).err(), Some(ds::refusal::VS_OUT_LAYER_COUNTS));
    // The depth view over the same four slices (DB_DEPTH_VIEW SLICE_MAX bits 23:13): the same count, a layered rendering.
    set(&mut r2, 0x28008, 3 << 13);
    assert_eq!(targets::decode(&r2, sel).unwrap().0.layered, Some(4));
    // Without the output the same attachments are the draws they were.
    set(&mut r2, 0x28008, 0);
    set(&mut r2, 0x2881C, 0);
    assert_eq!(targets::decode(&r2, sel).unwrap().0.layered, None);
}

#[test]
fn a_draw_touches_the_layers_named_by_its_view_without_initializing_them() {
    use crate::gpu::native_frame::images::Must;
    let base = 0x10d0980000;
    // The plain draw potentially writes the first layer. Geometry supplies no initialization proof.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let mut regs = regs_with(base);
    set(&mut regs, 0x28204, (10 << 16) | 20);
    set(&mut regs, 0x28208, (90 << 16) | 100);
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert_eq!(proved_covers(&r, base), [((0, 1), Must::Nothing)]);
    // The same draw with the layer output over four slices: the layers are touched, no texel proved (the layer is the data's).
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let mut layered = regs.clone();
    set(&mut layered, 0x28C6C, 3 << 13);
    set(&mut layered, 0x2881C, 1 << 21 | 1 << 18);
    assert_eq!(r.auto(&layered), Verdict::Done);
    assert_eq!(proved_covers(&r, base), [((0, 4), Must::Nothing)]);
    // With the viewport index: the first layer only, no texel proved (the viewport is the data's).
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let mut viewports = regs.clone();
    set(&mut viewports, 0x2881C, 1 << 21 | 1 << 19);
    assert_eq!(r.auto(&viewports), Verdict::Done);
    assert_eq!(proved_covers(&r, base), [((0, 1), Must::Nothing)]);
    // One slice with the layer output: the only layer is 0, the draw is the plain draw.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let mut one = regs.clone();
    set(&mut one, 0x2881C, 1 << 21 | 1 << 18);
    assert_eq!(r.auto(&one), Verdict::Done);
    assert_eq!(proved_covers(&r, base), [((0, 1), Must::Nothing)]);
}

#[test]
fn the_clip_space_and_the_provoking_vertex_are_states_of_the_draw() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = regs_with(0x10d0980000);
    // The rig's viewport: z scale 1.0, offset 0.0, clip word with DX_CLIP_SPACE_DEF set.
    let plain = state(&base, 1).unwrap();
    assert!(!plain.clip_negative_one && !plain.provoking_last);
    assert_eq!(plain.viewport.0.map(f32::from_bits)[4..], [0.0, 1.0]);
    // DX_CLIP_SPACE_DEF clear: the clip volume is -w <= z <= w, and the transform is z = scale * z + offset with scale and
    // offset the halves of the depth range: scale 0.5, offset 0.5 is the range [0, 1].
    let mut neg = base.clone();
    set(&mut neg, 0x28810, 0);
    set(&mut neg, 0x2844C, 0.5f32.to_bits());
    set(&mut neg, 0x28450, 0.5f32.to_bits());
    let s = state(&neg, 1).unwrap();
    assert!(s.clip_negative_one);
    assert_eq!(s.viewport.0.map(f32::from_bits)[4..], [0.0, 1.0]);
    // The provoking vertex.
    let mut last = base.clone();
    set(&mut last, 0x28814, targets::ctx(&base, 0x28814) | (1 << 19));
    assert!(state(&last, 1).unwrap().provoking_last);
}

#[test]
fn the_line_rasterization_mode_is_a_state_of_the_line_draw() {
    use vk::LineRasterizationModeEXT as M;
    let base = regs_with(0x10d0980000);
    // A triangle draw: the default mode whatever PA_SC_LINE_CNTL holds (must change nothing).
    for word in [0, 0x1000, 0x800, 0x1800] {
        let mut r = base.clone();
        set(&mut r, 0x28BDC, word);
        assert_eq!(state(&r, 1).unwrap().line_mode, M::DEFAULT, "{word:#x}");
    }
    // A line list with its width: the console default 0x1000 is the Bresenham mode (the diamond-exit rule), 0 the default mode, the
    // perpendicular end caps the rectangular mode; the two together are refused by name.
    let mut lines = base.clone();
    lines.set(Space::Uc, 0x242, 2);
    set(&mut lines, 0x28A08, 8);
    for (word, want) in [(0, Ok(M::DEFAULT)), (0x1000, Ok(M::BRESENHAM)), (0x800, Ok(M::RECTANGULAR)), (0x1800, Err(ds::refusal::LINE_MODE_COMBINED))] {
        let mut r = lines.clone();
        set(&mut r, 0x28BDC, word);
        assert_eq!(state(&r, 1).map(|s| s.line_mode), want, "{word:#x}");
    }
    // The state's other fields are the same as before for the field 0 and the field 1 (only the mode differs).
    let (mut zero, mut one) = (lines.clone(), lines.clone());
    set(&mut zero, 0x28BDC, 0);
    set(&mut one, 0x28BDC, 0x1000);
    let (a, mut b) = (state(&zero, 1).unwrap(), state(&one, 1).unwrap());
    assert_eq!((a.topology, a.line_width), (vk::PrimitiveTopology::LINE_LIST, 1f32.to_bits()));
    b.line_mode = a.line_mode;
    assert_eq!(a, b);
    // A line draw still refuses the fields no mode covers.
    let mut r = lines.clone();
    set(&mut r, 0x28BDC, 1 << 10);
    assert_eq!(state(&r, 1).map(|s| s.line_mode), Err("raster_state:PA_SC_LINE_CNTL.LAST_PIXEL"));
}

/// covpa2v, through the draw's own state (`state_of_faces_inner`): the window offset, the transform enables, the pixel centre, the degenerate scales, the
/// guard band and CLIP_DISABLE reach the Vulkan state, and the rig's own words change nothing.
#[test]
fn covpa2v_the_second_pass_reaches_the_draws_state() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = regs_with(0x10d0980000);
    let plain = state(&base, 1).unwrap();
    let rect = |s: &EmitState| (s.scissor.offset.x, s.scissor.offset.y, s.scissor.extent.width, s.scissor.extent.height);
    let view = |s: &EmitState| vk::Viewport::from(s.viewport);
    // The window scissor (0x28204), the generic scissor and the screen scissor of the rig: a rectangle 100, 50 to 1100, 650; the window offset 7, 9.
    let mut offset = base.clone();
    set(&mut offset, 0x28204, 100 | (50 << 16));
    set(&mut offset, 0x28208, 1100 | (650 << 16));
    assert_eq!(rect(&state(&offset, 1).unwrap()), (100, 50, 1000, 600), "no offset");
    set(&mut offset, 0x28200, 7 | (9 << 16));
    assert_eq!(rect(&state(&offset, 1).unwrap()), (107, 59, 1000, 600), "the window scissor takes the offset");
    set(&mut offset, 0x28204, 100 | (50 << 16) | (1 << 31));
    assert_eq!(rect(&state(&offset, 1).unwrap()), (100, 50, 1000, 600), "WINDOW_OFFSET_DISABLE: not moved");
    // The vertices take it with VTX_WINDOW_OFFSET_ENABLE: the viewport moves; the scissor does not move by it.
    let mut vertex = base.clone();
    set(&mut vertex, 0x28200, 7 | (9 << 16));
    set(&mut vertex, 0x28814, targets::ctx(&base, 0x28814) | 1 << 16);
    let v = view(&state(&vertex, 1).unwrap());
    assert_eq!((v.x, v.y, v.width, v.height), (7.0, 9.0, 3840.0, 2160.0));
    // The transform enables: scale and offset of x disabled is the viewport -1, 2 wide; the others stay.
    let mut vte = base.clone();
    set(&mut vte, 0x28818, 0x43C);
    let v = view(&state(&vte, 1).unwrap());
    assert_eq!((v.x, v.width, v.y, v.height), (-1.0, 2.0, 0.0, 2160.0));
    // PIX_CENTER clear: the half pixel; set: the rig's viewport.
    let mut centre = base.clone();
    set(&mut centre, 0x28BE4, 0);
    let v = view(&state(&centre, 1).unwrap());
    assert_eq!((v.x, v.y, v.width, v.height), (0.5, 0.5, 3840.0, 2160.0));
    assert_eq!(state(&base, 1).unwrap(), plain, "the rig again: nothing changed");
    // A non-finite scale draws nothing; a zero scale of a triangle list too; a line list with a zero scale is the named refusal as before.
    for (word, value) in [(0x2843Cu32, f32::NAN), (0x28444, f32::INFINITY), (0x2843C, 0.0), (0x28444, 0.0)] {
        let mut r = base.clone();
        set(&mut r, word, value.to_bits());
        let s = state(&r, 1).unwrap();
        assert!(s.rasterizer_discard, "{word:#x} = {value}");
        let v = view(&s);
        assert_eq!((v.x, v.y, v.width, v.height), (0.0, 0.0, 3840.0, 2160.0), "the render area");
    }
    let mut zero_lines = base.clone();
    set(&mut zero_lines, 0x2843C, 0f32.to_bits());
    zero_lines.set(Space::Uc, 0x242, 2);
    // covpa2v2: the zero scale of a line list is the vertex form's position transform on the render area (no longer `viewport_scale_unusable`); the rig's own line width
    // (zero) is the draw's other, unrelated refusal.
    match state(&zero_lines, 1) {
        Ok(s) => assert!(s.pa.form.xform),
        Err(name) => assert_ne!(name, ds::refusal::VIEWPORT_SCALE),
    }
    // The guard band below one: the scissor of the band around the viewport's centre (1920, 1080), half width 0.5 * 1920 = 960.
    let mut band = base.clone();
    set(&mut band, 0x28BF0, 0.5f32.to_bits());
    set(&mut band, 0x28BF4, 0.5f32.to_bits());
    assert_eq!(rect(&state(&band, 1).unwrap()), (960, 0, 1920, 2160));
    set(&mut band, 0x28BF4, 0.25f32.to_bits());
    assert_eq!(state(&band, 1).err(), Some(crate::gpu::native_frame::pastate::note::GUARD_BAND_DISCARD));
    // CLIP_DISABLE: no depth clip, the depth clamped; the word as the rig had it clips in z.
    assert!(plain.depth_clip && !plain.depth_clamp);
    let mut off = base.clone();
    set(&mut off, 0x28810, (1 << 19) | (1 << 16));
    let s = state(&off, 1).unwrap();
    assert!(s.depth_clamp && !s.depth_clip);
}

/// covpa2v3, through the draw's own state: a zero viewport scale under the conservative overestimate mode is the vertex form's transform with the degenerate
/// primitives named for the device (`PaEmit::degenerate`); the underestimate keeps `viewport_scale_unusable`; with the mode off the triangle draw draws nothing as
/// before (must change nothing).
#[test]
fn covpa2v3_zero_scale_under_overestimate_reaches_the_draws_state() {
    use crate::gpu::native_frame::pastate::{self, Degenerate};
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = regs_with(0x10d0980000);
    let with = |word: u32, prim: u32, scale: f32| {
        let mut r = base.clone();
        set(&mut r, 0x2843C, scale.to_bits());
        r.set(Space::Uc, 0x242, prim);
        set(&mut r, 0x28C4C, word);
        if word != 0 {
            set(&mut r, 0x28804, 4 << 24);
            set(&mut r, 0x28BE0, 1 << 4);
        }
        state(&r, 1)
    };
    // The overrasterization amount of DB_EQAA is the conservative mode's companion word: with the mode it is served, without it the draw is refused as before.
    let mut amount = base.clone();
    set(&mut amount, 0x28804, 4 << 24);
    assert_eq!(state(&amount, 1).err(), Some("target_eqaa_unmodeled"));
    // Triangles with the overestimate: the transform, the triangles named degenerate, the draw still rasterizes.
    let s = with(pastate::OVER_WORD, 4, 0.0).expect("the zero scale is served");
    assert!(s.pa.form.xform && s.pa.degenerate == Degenerate::Triangles && !s.rasterizer_discard);
    assert!(matches!(s.pa.conservative, crate::gpu::native_frame::pastate::Conservative::Over));
    // The same state with a scale: nothing degenerate, no transform.
    let s = with(pastate::OVER_WORD, 4, 960.0).unwrap();
    assert!(!s.pa.form.xform && s.pa.degenerate == Degenerate::None);
    // Underestimate: the refusal stays. Off: a triangle draw draws nothing, as before.
    assert_eq!(with(pastate::UNDER_WORD, 4, 0.0).err(), Some(ds::refusal::VIEWPORT_SCALE));
    let s = with(0, 4, 0.0).unwrap();
    assert!(s.rasterizer_discard && !s.pa.form.xform && s.pa.degenerate == Degenerate::None);
}

#[test]
fn a_depth_clamp_range_that_is_not_the_viewports_is_the_draws_own() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = regs_with(0x10d0980000);
    // Both Z clip disables: the clamp is on. PA_SC_VPORT_ZMIN_0 and ZMAX_0 as the rig's viewport range [0, 1]: the viewport's.
    let mut clamp = base.clone();
    set(&mut clamp, 0x28810, (1 << 19) | (3 << 26));
    set(&mut clamp, 0x282D0, 0f32.to_bits());
    set(&mut clamp, 0x282D4, 1f32.to_bits());
    let s = state(&clamp, 1).unwrap();
    assert!(s.depth_clamp && s.clamp_range.is_none());
    // Another range: the draw's own, in the units of the registers.
    set(&mut clamp, 0x282D0, 0.25f32.to_bits());
    let s = state(&clamp, 1).unwrap();
    assert_eq!(s.clamp_range.map(|r| r.map(f32::from_bits)), Some([0.25, 1.0]));
    // An unordered range is taken ordered (covpa2v, `pastate::clamp_words`); the clamp off in DB_RENDER_OVERRIDE is still refused.
    // An unordered range is not one. The clamp off in DB_RENDER_OVERRIDE on a draw with no depth test is the same state as the clamp on
    // (`viewport_clamp::decide`: the depth is not consumed; the rules with a depth test are that module's tests).
    set(&mut clamp, 0x282D0, 2f32.to_bits());
    let range = state(&clamp, 1).unwrap().clamp_range.expect("the draw's own range").map(f32::from_bits);
    assert!(range[0] <= range[1], "{range:?}");
    assert_eq!(state(&clamp, 1).unwrap().clamp_range, state(&clamp, 1).unwrap().clamp_range);
    set(&mut clamp, 0x282D0, 0f32.to_bits());
    let on = state(&clamp, 1).unwrap();
    set(&mut clamp, 0x2800C, 1 << 16);
    assert_eq!(state(&clamp, 1).unwrap(), on);
}

#[test]
fn a_logic_op_is_vulkans_on_a_target_that_takes_one_and_a_named_refusal_elsewhere() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut regs = regs_with(0x10d0980000);
    // ROP3 AND (0x88) on the unorm target of the rig: Vulkan's AND for the draw.
    set(&mut regs, 0x28808, 0x00880010);
    let s = state(&regs, 1);
    match s {
        Ok(s) => assert!(s.logic_enable && s.logic_op == Some(vk::LogicOp::AND)),
        Err(e) => assert_eq!(e, ds::refusal::LOGIC_OP_FLOAT, "the rig's target is a float one"),
    }
    // With a blend enabled on the slot the logic op replaces it: refused.
    set(&mut regs, 0x28780, (1 << 30) | 1 | (1 << 8));
    assert!(matches!(state(&regs, 1), Err(e) if e == ds::refusal::LOGIC_OP_BLEND || e == ds::refusal::LOGIC_OP_FLOAT));
}

#[test]
fn raster_kill_discards_and_depth_tests_follow_the_registers() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x28810, (1 << 19) | (1 << 22));
    assert!(state(&regs, 1).unwrap().rasterizer_discard);
    set(&mut regs, 0x28810, 1 << 19);
    // Depth: D16, test + write, GREATER_OR_EQUAL (6), reversed Z.
    set(&mut regs, 0x28040, 1);
    set(&mut regs, 0x2801C, (2159 << 16) | 3839);
    set(&mut regs, 0x28800, 2 | 4 | (6 << 4));
    let s = state(&regs, 1).unwrap();
    assert!(s.depth_test && s.depth_write);
    assert_eq!(s.depth_compare, vk::CompareOp::GREATER_OR_EQUAL);
    // Culling: back faces, clockwise front.
    set(&mut regs, 0x28814, 2 | 4);
    let s = state(&regs, 1).unwrap();
    assert_eq!((s.cull, s.front), (vk::CullModeFlags::BACK, vk::FrontFace::CLOCKWISE));
}

#[test]
fn the_scissor_outside_the_target_draws_no_pixel() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x28204, (500 << 16) | 500);
    set(&mut regs, 0x28208, (500 << 16) | 500);
    // An empty rectangle is unprogrammed (ignored): the whole target.
    assert_eq!(state(&regs, 1).unwrap().scissor.extent.width, 3840);
    // A scissor wholly right of the target: nothing to draw, nothing recorded, no hole.
    set(&mut regs, 0x28204, (10 << 16) | 5000);
    set(&mut regs, 0x28208, (20 << 16) | 6000);
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert!(r.take().is_empty() && r.holes.0.is_empty());
}

#[test]
fn fixtrem8_empty_scissor_consumes_the_selected_base_shader_receipts() {
    use allwhy::what_if::translation_seal::{Adopted, test_lowering_receipt};
    use allwhy::{CollectWithWhatIf, ReplayDiagnostics};
    use rdna::translate::Stage;

    struct ReceiptStore<'a> {
        base: &'a Store,
        vertex: Arc<Adopted>,
    }

    impl ComputeStore for ReceiptStore<'_> {
        fn compute(&self, id: &ComputeId) -> Result<CsProgram, &'static str> {
            self.base.compute(id)
        }
    }

    impl ShaderStore for ReceiptStore<'_> {
        fn graphics(&self, key: &GraphicsKey) -> Result<Arc<GraphicsProgram>, &'static str> {
            self.base.graphics(key)
        }

        fn what_if_bound_graphics(&self, key: &GraphicsKey, stage: GfxStage, shader: vk::ShaderEXT) -> Result<Arc<Adopted>, &'static str> {
            let program = self.base.0.as_ref().unwrap();
            assert_eq!((key.vertex, key.pixel), (self.vertex.identity().0, Some(0xbb)));
            match stage {
                GfxStage::Vertex => {
                    assert_eq!(shader, program.vertex);
                    Ok(Arc::clone(&self.vertex))
                }
                GfxStage::Pixel => {
                    assert_eq!(Some(shader), program.pixel);
                    Err("fixture_fragment_receipt_absent")
                }
            }
        }
    }

    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x28204, (10 << 16) | 5000);
    set(&mut regs, 0x28208, (20 << 16) | 6000);
    let mut strict = rig();
    script_textured(&mut strict, 0x1000, 0x10_0100);
    assert_eq!(strict.auto(&regs), Verdict::Done);
    assert!(strict.take().is_empty() && strict.holes.0.is_empty());

    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let spec = super::super::stagedecode::common_spec_of(&Default::default(), Stage::Vertex);
    let (vertex_hash, vertex) = test_lowering_receipt(
        &[0xf800_08cf, 0x0302_0100, 0xbf81_0000], spec, r.store.0.as_ref().unwrap().vertex,
    );
    r.script.borrow_mut().as_mut().unwrap().as_mut().unwrap().0.code_hash = vertex_hash;
    let store = ReceiptStore { base: &r.store, vertex };
    let mut totals = <CollectWithWhatIf as ReplayDiagnostics>::Totals::default();
    let mut frame = CollectWithWhatIf::start(&totals, 0);
    let at = At { queue: 0, submit: 1, packet: 0x2000, seq: 3 };
    let mut c = CommandCtx {
        queue: at.queue, submit: at.submit, seq: at.seq, opcode: op::DRAW_INDEX_AUTO,
        at: at.packet, payload: &[3, 2], regs: &regs, index_base: 0, index_count: 0,
        draw_indirect_base: 0, dispatch_indirect_base: 0, bases_unknown: 0,
        num_instances: 1, num_instances_set: true, predicated: false, instance_ids: None,
    };
    r.unrun.run_all = true;
    r.unrun.cmd = at.cmd();
    let mut cx = Ctx::replay(Io { arena: &r.arena, rec: &mut r.rec, holes: &mut r.holes }, &mut r.imgs, &store, &mut r.unrun);
    let scope = CollectWithWhatIf::what_if(&mut frame);
    assert_eq!(r.lane.draw_what_if(&at, &c, &mut cx, &mut allwhy::Evidence::default(), scope), Verdict::Done);
    // A zero-count draw exits during issue planning, before the store selection.
    let next = At { seq: at.seq + 1, ..at };
    c.seq = next.seq;
    c.payload = &[0, 2];
    assert_eq!(r.lane.draw_what_if(&next, &c, &mut cx, &mut allwhy::Evidence::default(), scope), Verdict::Done);
    let report = CollectWithWhatIf::finish(frame, &mut totals).unwrap();
    // The check lines (`sealed_check=`) name each decision once; the catalogue lines (`seal_`) name the same decisions again by their own row.
    let checks = |branch: &str| report.lines().filter(|l| !l.starts_with("seal_") && l.contains(branch)).count();
    assert_eq!(checks("branch=shader.receipt.lookup.present"), 1, "{report}");
    assert_eq!(checks("branch=shader.receipt.lookup.absent"), 1, "{report}");
    // Both decisions reach the catalogue audit under the row's own provider: the row is witnessed by both branches, not an unwitnessed gap.
    let row = "row=wiftrans | crates/runtime/src/gpu/native_frame/receipt_selection.rs::lookup | shader.receipt.lookup | part=0";
    let events = |branch: &str| report.lines().filter(|l| l.starts_with("seal_event=prescribed provider=native_reader_or_stage") && l.contains(row) && l.contains(branch)).count();
    assert_eq!(events("branch=shader.receipt.lookup.present"), 1, "{report}");
    assert_eq!(events("branch=shader.receipt.lookup.absent"), 1, "{report}");
    assert!(!report.lines().any(|l| l.starts_with("seal_gap") && l.contains(row)), "the row is no gap: {report}");
    assert!(report.lines().any(|l| l.starts_with("seal_row=witnessed") && l.contains(row) && l.ends_with("replay_observed=2")), "{report}");
    assert!(report.contains(&format!("stage=Vertex program={vertex_hash:016x}")), "{report}");
    assert!(report.contains("stage=Fragment refusal=lowering_receipts_absent cause=fixture_fragment_receipt_absent"), "{report}");
    assert!(r.take().is_empty() && r.holes.0.is_empty());
}

/// The registers of the title's HTILE decompress draws: DB_RENDER_CONTROL 0x60, no depth test, no colour, no export.
fn decompress_regs() -> Regs {
    let mut r = regs_with(0x10d0980000);
    set(&mut r, 0x28000, 0x60);
    set(&mut r, 0x28800, 0);
    set(&mut r, 0x28808, 0x00CC0000);
    set(&mut r, 0x28238, 0);
    set(&mut r, 0x28714, 0);
    r
}

/// The title's resummarize draw: DB_RENDER_CONTROL 0x10, depth test ALWAYS with the write off, a depth plane and no stencil plane.
fn resummarize_regs() -> Regs {
    let mut r = regs_with(0x10d0980000);
    set(&mut r, 0x28000, 0x10);
    set(&mut r, 0x28040, 3);
    set(&mut r, 0x28044, 0);
    set(&mut r, 0x28800, 0x7007f3);
    set(&mut r, 0x28714, 0);
    r
}

#[test]
fn a_draw_that_writes_nothing_is_inert_and_draws_no_pixel_and_asks_no_store() {
    for regs in [decompress_regs(), resummarize_regs()] {
        let mut r = rig();
        script_textured(&mut r, 0x1000, 0x10_0100);
        r.store = Store(Err(hole::STORE_MISS));
        assert_eq!(r.auto(&regs), Verdict::Done);
        assert!(r.take().is_empty() && r.holes.0.is_empty());
        let (vs, ps, _) = textured(0x1000, 0x10_0100);
        assert!(inert(&regs, &[&vs, ps.as_ref().unwrap()]));
        assert!(inert(&regs, &[&vs]));
    }
}

#[test]
fn a_metadata_draw_whose_stages_did_not_prepare_is_inert_when_its_code_stores_nothing() {
    // The stages' descriptors cannot be read (a block the GPU wrote this frame): the registers write nothing and the code
    // stores nothing, so the draw is as inert as the one whose stages prepared.
    CODE_ONLY.with(|c| *c.borrow_mut() = Some(Ok(vec![])));
    let mut r = rig();
    *r.script.borrow_mut() = Some(Err(refusal::STAGE_PREPARE_FAILED));
    assert_eq!(r.auto(&decompress_regs()), Verdict::Done);
    assert!(r.take().is_empty() && r.holes.0.is_empty());
    // Must change nothing: an ordinary draw (a colour slot written) that does not prepare is still refused,
    let mut r = rig();
    *r.script.borrow_mut() = Some(Err(refusal::STAGE_PREPARE_FAILED));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(refusal::STAGE_PREPARE_FAILED));
    // and so is a draw with no effect in its registers whose code stores, or whose code is not known.
    for code in [Ok(vec![code_buffer_store()]), Err("store_flat"), Err("draw_stages_unprepared")] {
        CODE_ONLY.with(|c| *c.borrow_mut() = Some(code));
        let mut r = rig();
        *r.script.borrow_mut() = Some(Err(refusal::STAGE_PREPARE_FAILED));
        assert_eq!(r.auto(&decompress_regs()), Verdict::Skip(refusal::STAGE_PREPARE_FAILED));
    }
    CODE_ONLY.with(|c| *c.borrow_mut() = None);
}

#[test]
fn what_if_inert_code_and_refused_writer_visits_follow_real_stage_results() {
    use allwhy::what_if::{Outcome, wifdraw::test_checks};
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    for (code, expected, verdict) in [
        (Ok(Vec::new()), Outcome::Exact(true), Verdict::Done),
        (Ok(vec![code_buffer_store()]), Outcome::Exact(false), Verdict::Skip(refusal::STAGE_PREPARE_FAILED)),
        (Err("game_program_bytes_missing"), Outcome::Unresolved("game_program_bytes_missing"), Verdict::Skip(refusal::STAGE_PREPARE_FAILED)),
    ] {
        CODE_ONLY.with(|c| *c.borrow_mut() = Some(code));
        let mut real = rig();
        *real.script.borrow_mut() = Some(Err(refusal::STAGE_PREPARE_FAILED));
        let regs = decompress_regs();
        assert_eq!(real.auto(&regs), verdict);
        let mut shadow = rig();
        *shadow.script.borrow_mut() = Some(Err(refusal::STAGE_PREPARE_FAILED));
        let (actual, at, scope) = shadow.shadow_draw(&regs, op::DRAW_INDEX_AUTO, &[3, 2]);
        assert_eq!(actual, verdict);
        assert_eq!(test_checks(&scope, at, "draw.inert_stage_code"), [(0, expected, None)]);
        assert_eq!(test_checks(&scope, at, "draw.refused_writer_set").is_empty(), actual == Verdict::Done);
        if actual == Verdict::Done {
            assert!(!test_checks(&scope, at, "draw.inert_depth_setup").is_empty());
        }
        assert_eq!(shadow.take(), real.take());
    }
    CODE_ONLY.with(|c| *c.borrow_mut() = None);
}

#[test]
fn what_if_indirect_rare_late_record_and_fabricated_device_limits() {
    what_if_indirect_witnesses(&mut |_| {});
}

pub(in crate::gpu::native_frame) fn what_if_indirect_witnesses(record_scope: &mut dyn FnMut(&allwhy::what_if::Scope)) {
    use allwhy::what_if::{Outcome, wifdraw::{RecordExecution, test_checks, test_record_execution, test_records}};
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = regs_with(0x10d0980000);
    let mut bytes = vec![0; 0x4000];
    let record = [4096u32, 1, 0, 0, 0];
    const COUNT: u32 = 300;
    const LATE: u32 = 275;
    for i in 0..COUNT as usize {
        for (j, value) in record.into_iter().enumerate() {
            let offset = i * 20 + j * 4;
            bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    let late = LATE as usize * 20;
    bytes[late + 8..late + 12].copy_from_slice(&1u32.to_le_bytes());
    bytes[late + 12..late + 16].copy_from_slice(&0x8000_0000u32.to_le_bytes());
    bytes[late + 16..late + 20].copy_from_slice(&0x74d0_2e37u32.to_le_bytes());
    let payload = [0, 0, 0, 1 << 30, COUNT, 0x102000, 0, 20, 0];
    for (limit, offered, selected) in [(COUNT, true, COUNT), (COUNT - 1, false, COUNT), (COUNT, true, 11), (COUNT, true, 0)] {
        let mut r = rig();
        script_textured(&mut r, 0x1000, 0x10_0100);
        r.index_base = r.arena.inner.base + 0x1000;
        r.index_count = 4096;
        r.draw_indirect_base = r.arena.inner.base;
        r.arena.inner.bytes.copy_from_slice(&bytes);
        put(&mut r, 0x102000, &[selected]);
        r.ring = 1;
        r.indirect.set((limit, offered));
        r.count_feature.set(offered);
        let (_, at, scope) = r.shadow_draw(&regs, op::DRAW_INDEX_INDIRECT_MULTI, &payload);
        assert_eq!(test_checks(&scope, at, "draw.indirect.max_draw_count"), [(0, Outcome::Exact(offered), Some(u64::from(COUNT)))]);
        assert_eq!(test_checks(&scope, at, "draw.indirect.count_feature"), [(0, Outcome::Exact(offered), None)]);
        assert_eq!(test_checks(&scope, at, "draw.indirect.first_instance_offer"), [(0, Outcome::Exact(offered), None)]);
        let checks = test_records(&scope, at, "draw.indirect.record_index_end");
        assert_eq!(checks.len(), COUNT as usize);
        let execution = test_record_execution(&scope, at, "draw.indirect.record_index_end");
        assert_eq!(execution.len(), COUNT as usize);
        for (ordinal, (first, end, outcome, value)) in checks.into_iter().enumerate() {
            let i = ordinal as u32;
            assert_eq!((first, end), (i, Some(i + 1)));
            assert_eq!(execution[ordinal], (i, Some(i + 1),
                if i < selected { RecordExecution::Selected } else { RecordExecution::NotSelected }));
            assert_eq!(outcome, Outcome::Exact(i != LATE));
            assert_eq!(value, Some(if i == LATE { (1 << 32) | 4096 } else { 4096 }));
        }
        for (id, failed) in [("draw.indirect.record_vertex_word", 0x8000_0000), ("draw.indirect.record_instance_word", 0x74d0_2e37)] {
            let values = test_records(&scope, at, id);
            assert_eq!(values.len(), COUNT as usize);
            assert_eq!(values[LATE as usize], (LATE, Some(LATE + 1), Outcome::Exact(false), Some(failed)));
            assert_eq!(values[LATE as usize + 1], (LATE + 1, Some(LATE + 2), Outcome::Exact(true), Some(0)));
        }
        record_scope(&scope);
    }
}

#[test]
fn what_if_known_indirect_prefix_splits_a_wholly_missing_record_span() {
    use allwhy::what_if::wifdraw::{RecordExecution, test_record_execution};
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = indexed_rig();
    r.draw_indirect_base = r.arena.inner.base + r.arena.inner.bytes.len() as u64;
    put(&mut r, ARGS_AT, &[123]);
    let payload = [0, 0, 0, 1 << 30, 300, ARGS_AT as u32, 0, 20, 0];
    let (_, at, scope) = r.shadow_draw(&index_regs(0), op::DRAW_INDEX_INDIRECT_MULTI, &payload);
    assert_eq!(test_record_execution(&scope, at, "draw.indirect.record_index_end"),
        [(0, Some(123), RecordExecution::Selected), (123, Some(300), RecordExecution::NotSelected)]);
}

#[test]
fn what_if_argument_array_skips_absent_ordinal_spans_and_keeps_later_records() {
    let r = rig();
    let base = r.arena.inner.base - 100;
    let mut calls = Vec::new();
    survey::walk_argument_array(&r.arena, base, 20, 20, u32::MAX, |first, end, address| {
        calls.push((first, end, address));
    });
    let bytes = r.arena.inner.bytes.len() as u32;
    let first_after = 5 + bytes.div_ceil(20);
    assert_eq!(calls[0], (0, 5, None));
    assert_eq!(calls[1], (5, 6, Some(r.arena.inner.base)));
    assert_eq!(calls.last(), Some(&(first_after, u32::MAX, None)));
    assert_eq!(calls.len(), bytes.div_ceil(20) as usize + 2);
}

#[test]
fn a_draw_with_any_effect_is_not_inert() {
    let (vs, ps, _) = textured(0x1000, 0x10_0100);
    let ps = ps.unwrap();
    let base = decompress_regs();
    assert!(inert(&base, &[&vs, &ps]));
    // A stage that stores to a resource, or reads through the page table.
    let mut writes = ps.clone();
    writes.written[0] = true;
    assert!(!inert(&base, &[&vs, &writes]));
    let mut marks = ps.clone();
    marks.address_mode = true;
    assert!(!inert(&base, &[&vs, &marks]));
    // DB_RENDER_CONTROL bits outside 4 to 6: a clear (0, 1), a copy, DECOMPRESS_ENABLE (12).
    for bit in [0x1, 0x2, 0x4, 0x8, 0x1000, 0x80] {
        let mut regs = decompress_regs();
        set(&mut regs, 0x28000, 0x60 | bit);
        assert!(!inert(&regs, &[&vs, &ps]), "DB_RENDER_CONTROL {bit:#x}");
    }
    // A colour channel: the ordinary draw (CB_NORMAL, masks 0xF, col_format 4), and CB modes other than 0, 1, 2, 4, 5 and 6 (CB_DECOMPRESS 4 is the
    // in-place metadata pass of the eliminate family since covcb2b, 12254777a: RESOLVE 3 and RESERVED 7 stay refused).
    assert!(!inert(&regs_with(0x10d0980000), &[&vs, &ps]));
    let mut regs = decompress_regs();
    for mode in [3u32, 7] {
        set(&mut regs, 0x28808, 0x00CC0000 | (mode << 4));
        assert!(!inert(&regs, &[&vs, &ps]), "CB mode {mode}");
    }
    // CB_ELIMINATE_FAST_CLEAR (2) and CB_DCC_DECOMPRESS (6) rewrite how a surface is stored: the native image holds plain colours, so the draw has
    // nothing to do (the guard for a register clear expanded with other words is `eliminate_words_changed`); with an effect of its own it stays refused.
    for mode in [2u32, 4, 6] {
        let mut regs = decompress_regs();
        set(&mut regs, 0x28808, 0x00CC0000 | (mode << 4));
        assert!(inert(&regs, &[&vs, &ps]), "CB mode {mode}");
        set(&mut regs, 0x28B94, 1);
        assert!(!inert(&regs, &[&vs, &ps]), "CB mode {mode} with streamout");
    }
    // FMASK_DECOMPRESS (5) rewrites a multisampled surface's fragment mask, which a native surface does not have: the draw has nothing to do. With
    // a colour slot written or a depth write it still has an effect of its own to refuse, as before.
    set(&mut regs, 0x28808, 0x00CC0000 | (5 << 4));
    assert!(inert(&regs, &[&vs, &ps]));
    set(&mut regs, 0x28B94, 1);
    assert!(!inert(&regs, &[&vs, &ps]));
    let mut regs = decompress_regs();
    set(&mut regs, 0x28808, 0x00CC0000 | (5 << 4));
    set(&mut regs, 0x28000, 0x60 | 0x1000);
    assert!(!inert(&regs, &[&vs, &ps]));
    // CB_NORMAL with a slot written, and with none written.
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x28238, 0);
    assert!(inert(&regs, &[&vs, &ps]));
    set(&mut regs, 0x28238, 0x10);
    set(&mut regs, 0x2823C, 0x10);
    set(&mut regs, 0x28714, 0x40);
    assert!(!inert(&regs, &[&vs, &ps]));
    // A depth write, a stencil write, streamout.
    let mut regs = resummarize_regs();
    set(&mut regs, 0x28800, 0x7007f3 | 4);
    assert!(!inert(&regs, &[&vs, &ps]));
    let mut regs = resummarize_regs();
    set(&mut regs, 0x28044, 1);
    set(&mut regs, 0x2842C, 0x00_0000_07);
    set(&mut regs, 0x28430, 0x00FF_0000);
    assert!(!inert(&regs, &[&vs, &ps]));
    let mut regs = decompress_regs();
    set(&mut regs, 0x28B94, 1);
    assert!(!inert(&regs, &[&vs, &ps]));
}

#[test]
fn compare_samples_are_not_plain() {
    // AMD's driver sets trunc_coord only when the compare function is Never: a compare use proves nothing for it.
    for n in ["image_sample", "image_sample_l", "image_sample_lz", "image_sample_b", "image_sample_d", "image_sample_cl", "image_sample_cd", "image_sample_cd_cl", "image_sample_b_o", "image_sample_cl_o", "image_sample_d_g16"] {
        assert!(is_plain_sample(n), "{n}");
    }
    for n in ["image_sample_c", "image_sample_c_l", "image_sample_c_lz", "image_sample_c_cl", "image_sample_c_d", "image_sample_c_b_o", "image_sample_c_cd", "image_sample_c_lz_o", "image_sample_c_d_g16"] {
        assert!(!is_plain_sample(n), "{n}");
    }
    for n in ["image_gather4", "image_load", "image_get_lod", "image_store"] {
        assert!(!is_plain_sample(n), "{n}");
    }
}

// ---------------------------------------------------------------------------------------------
// Indexed and indirect draws (M2)
// ---------------------------------------------------------------------------------------------

/// Index base, args base: guest 0x101000 and 0x102000 in the rig's run.
const INDEX_AT: u64 = 0x10_1000;
const ARGS_AT: u64 = 0x10_2000;

fn put(r: &mut Rig, addr: u64, words: &[u32]) {
    let off = (addr - r.arena.inner.base) as usize;
    for (i, w) in words.iter().enumerate() {
        r.arena.inner.bytes[off + 4 * i..off + 4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
}

/// The registers of an indexed draw: index type 0 (16 bit), 1 (32 bit) or 2 (8 bit).
fn index_regs(ty: u32) -> Regs {
    let mut regs = regs_with(0x10d0980000);
    regs.set(Space::Uc, 0x243, ty);
    regs
}

/// A rig with textured stages and the index buffer and argument base set as the reader would hold them.
fn indexed_rig() -> Rig {
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.index_base = INDEX_AT;
    r.index_count = 64;
    r.draw_indirect_base = ARGS_AT;
    // An indirect draw has an args job: it needs the refusal ring (any nonzero address in the fake).
    r.ring = 1;
    r
}

impl Rig {
    fn offset2(&mut self, regs: &Regs, max: u32, offset: u32, count: u32) -> Verdict {
        self.draw(regs, op::DRAW_INDEX_OFFSET_2, &[max, offset, count, 0], 1, false)
    }
    fn indexed_indirect(&mut self, regs: &Regs, data_offset: u32) -> Verdict {
        self.draw(regs, op::DRAW_INDEX_INDIRECT, &[data_offset, 0, 0, 0], 1, false)
    }
    fn array_indirect(&mut self, regs: &Regs, data_offset: u32) -> Verdict {
        self.draw(regs, op::DRAW_INDIRECT, &[data_offset, 0, 0, 2], 1, false)
    }
    fn multi_indexed(&mut self, regs: &Regs, data_offset: u32, flags: u32, count: u32, stride: u32) -> Verdict {
        self.draw(regs, op::DRAW_INDEX_INDIRECT_MULTI, &[data_offset, 0, 0, flags, count, 0, 0, stride, 0], 1, false)
    }
    fn last_hole(&self) -> String {
        self.holes.0.last().map(|h| h.name.clone()).unwrap_or_default()
    }
}

#[test]
fn n17fix_a_guarded_draw_leaves_the_target_marks_of_an_ordinary_draw() {
    // A guarded draw has no opening overwrite, so its end holds no cover. The lane records its colour stores and target metadata
    // exactly as an ordinary draw with that end does: every written slot is marked written with no cover, and its DCC words marked.
    let at = At { queue: 0, submit: 1, seq: 2, packet: 0x20 };
    let base = 0x10d0980000;
    let surface = |base: u64, handle: u64| Surface {
        base,
        image: vk::Image::from_raw(handle),
        view: vk::ImageView::from_raw(handle + 1),
        format: vk::Format::R8G8B8A8_UNORM,
        extent: vk::Extent3D { width: 16, height: 16, depth: 1 },
        aspect: vk::ImageAspectFlags::COLOR,
        image_aspect: vk::ImageAspectFlags::COLOR,
    };
    let read = |base, handle| color_pass::Read { surface: surface(base, handle), level: 0, layers: (0, 1), samples: 1 };
    let writes = [Some(read(base, 4)), None, Some(read(base + 0x10000, 6))];
    let end = Arc::new(color_pass::End::new(at, 9));
    let regs = Regs::new();
    let mut ordinary = rig();
    let cb = vk::CommandBuffer::null();
    seam::ImageStore::record_draw_stores(&mut ordinary.imgs, &mut ordinary.rec, cb, &writes, &end, at);
    color_pass::target_metas(&mut ordinary.imgs, &regs, &writes);
    let mut guarded = rig();
    seam::ImageStore::record_color_stores(&mut guarded.imgs, &writes, &end, at);
    color_pass::target_metas(&mut guarded.imgs, &regs, &writes);
    assert_eq!(guarded.imgs.writes, [("written", base), ("written", base + 0x10000)]);
    assert_eq!(guarded.imgs.writes, ordinary.imgs.writes);
    assert_eq!(guarded.imgs.covers, ordinary.imgs.covers);
    assert!(guarded.imgs.covers.iter().all(|(_, _, must)| *must == Must::Nothing), "{:?}", guarded.imgs.covers);
    // The DCC words of every written slot are marked, and of no empty slot.
    assert_eq!(guarded.imgs.metas, [0, 2]);
    assert_eq!(guarded.imgs.metas, ordinary.imgs.metas);
}

#[test]
fn a_target_counts_as_written_only_when_its_draw_was_recorded() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = 0x10d0980000;
    // Recorded: the colour target is written.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    assert_eq!(r.auto(&regs_with(base)), Verdict::Done);
    assert_eq!(r.imgs.writes, [("written", base)]);
    // Refused after its target was made (the texture is the target itself): nothing recorded, so nothing written, and
    // the surface is named to the store as a refused write.
    let mut r = rig();
    script_textured(&mut r, 0x10d09800, 0x10_0100);
    assert_eq!(r.auto(&regs_with(base)), Verdict::Skip(refusal::TEXTURE_IS_TARGET));
    assert!(r.take().iter().any(|l| l.starts_with("color_target")));
    assert_eq!(r.imgs.writes, [("refused", base)]);
    // Refused before any target was made (a store miss): still named as a refused write.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.store = Store(Err("store_miss"));
    assert_eq!(r.auto(&regs_with(base)), Verdict::Skip("store_miss"));
    assert_eq!(r.imgs.writes, [("refused", base)]);
    // Not drawn at all (an inert draw or an empty scissor): no write and no refusal.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    assert_eq!(r.auto(&decompress_regs()), Verdict::Done);
    assert!(r.imgs.writes.is_empty());
}

#[test]
fn a_colour_slot_with_no_channel_written_is_not_a_write() {
    let base = 0x10d0980000;
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let mut regs = regs_with(base);
    set(&mut regs, 0x28238, 0);
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert!(r.imgs.writes.is_empty(), "{:?}", r.imgs.writes);
}

#[test]
fn an_ordinary_colour_draw_is_still_drawn() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
    assert_eq!(count(&r.take(), "draw"), 1);
}

#[test]
fn an_export_class_the_target_does_not_have_is_refused_by_name() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    use crate::gpu::native_pass::direct::store_id::MrtClass;
    let uint_program = |r: &mut Rig| {
        script_textured(r, 0x1000, 0x10_0100);
        let (_, _, named) = textured(0x1000, 0x10_0100);
        let mut p = (*program(named, true)).clone();
        p.mrt[0] = Some(MrtClass::Uint);
        r.store = Store(Ok(Arc::new(p)));
    };
    // Slot 0 is R16G16_SFLOAT in `regs_with`: a uint export does not fit it.
    let mut r = rig();
    uint_program(&mut r);
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip("mrt_class_mismatch"));
    assert!(!r.lane.is_open());
    // COLOR_32 (format 4) with NUMBER_TYPE 4 (UINT) is R32_UINT: it fits.
    let mut r = rig();
    uint_program(&mut r);
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x28C70, (4 << 2) | (4 << 8) | (1 << 18));
    assert_eq!(r.auto(&regs), Verdict::Done);
    // A slot the store does not export is not checked.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
}

#[test]
fn offset_2_binds_the_index_range_and_draws_its_count() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    for (ty, width, name) in [(0u32, 2u64, "UINT16"), (1, 4, "UINT32")] {
        let mut r = indexed_rig();
        // Offset 8 indices into the buffer, 6 of them, in a buffer of 64.
        assert_eq!(r.offset2(&index_regs(ty), 64, 8, 6), Verdict::Done);
        r.close();
        let log = r.take();
        let at = 0x1000 + 8 * width;
        assert!(log.contains(&format!("bind_index cb1 0 {at:#x} {name} size {}", 6 * width)), "{log:#?}");
        assert!(log.contains(&"draw_indexed cb1 6".to_string()), "{log:#?}");
        assert!(log.contains(&format!("use buffer {at:#x}+{:#x} Read", 6 * width)), "{log:#?}");
        // The use is declared before the rendering begins; the index is bound before the draw.
        let begin = log.iter().position(|l| l.starts_with("begin")).unwrap();
        let used = log.iter().position(|l| l.starts_with(&format!("use buffer {at:#x}"))).unwrap();
        let bind = log.iter().position(|l| l.starts_with("bind_index")).unwrap();
        let draw = log.iter().position(|l| l.starts_with("draw_indexed")).unwrap();
        assert!(used < begin && begin < bind && bind < draw, "{log:#?}");
        assert!(r.holes.0.is_empty());
        // Nothing of the index data was read on the CPU.
        assert!(r.arena.reads.borrow().is_empty());
    }
}

#[test]
fn offset_2_with_no_indices_is_nothing_and_a_second_draw_binds_again_only_when_it_changes() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = indexed_rig();
    assert_eq!(r.offset2(&index_regs(0), 0, 0, 0), Verdict::Done);
    assert!(r.take().is_empty() && r.holes.0.is_empty());
    assert_eq!(r.offset2(&index_regs(0), 64, 0, 6), Verdict::Done);
    assert_eq!(r.offset2(&index_regs(0), 64, 0, 6), Verdict::Done);
    assert_eq!(r.offset2(&index_regs(0), 64, 6, 6), Verdict::Done);
    r.close();
    let log = r.take();
    // The same range twice binds once; the next range binds again; one rendering instance (the uses were free).
    assert_eq!((count(&log, "bind_index"), count(&log, "draw_indexed")), (2, 3), "{log:#?}");
}

#[test]
fn offset_2_refuses_what_it_cannot_prove_by_name() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let go = |regs: &Regs, max, offset, count, name: &'static str| {
        let mut r = indexed_rig();
        assert_eq!(r.offset2(regs, max, offset, count), Verdict::Skip(name), "{name}");
        assert_eq!(r.last_hole(), name);
        assert!(!r.lane.is_open());
        let log = r.take();
        assert!(!log.iter().any(|l| l.starts_with("draw_indexed") || l.starts_with("begin")), "{log:#?}");
    };
    // 8-bit indices: a device without `indexTypeUint8` stops by its own name; the undefined encoding 3 is unsupported on every device.
    go(&index_regs(2), 64, 0, 6, refusal::INDEX_TYPE_UINT8_UNOFFERED);
    go(&index_regs(3), 64, 0, 6, refusal::INDEX_TYPE_UNSUPPORTED);
    go(&index_regs(1), 64, 60, 6, refusal::INDEX_PAST_MAX_SIZE);
    // offset + count past 2^32 does not wrap.
    go(&index_regs(1), 64, u32::MAX, 6, refusal::INDEX_PAST_MAX_SIZE);
    let mut regs = index_regs(1);
    set(&mut regs, 0x28408, 4);
    go(&regs, 64, 0, 6, refusal::INDEX_OFFSET_UNSUPPORTED);
    // Restart on a strip with a compare value that is not all ones of the index width: the range is rewritten (`indexform`, see
    // `a_custom_reset_index_is_rewritten_by_the_device_and_the_draw_binds_the_32_bit_range`), the 32-bit one too.
    // A save hole under the index range, and a range outside the arena.
    let mut r = indexed_rig();
    r.arena.inner.save_holes.push((GuestRange { base: INDEX_AT, len: 0x10 }, "cpu_write_during_frame".into()));
    assert_eq!(r.offset2(&index_regs(1), 64, 0, 6), Verdict::Skip("cpu_write_during_frame"));
    r.arena.inner.save_holes.push((GuestRange { base: INDEX_AT + 0x80, len: 0x10 }, "gpu_image_contents".into()));
    assert_eq!(r.offset2(&index_regs(1), 64, 32, 6), Verdict::Skip(hole::READ_BEFORE_WRITE));
    r.index_base = 0x20_0000;
    assert_eq!(r.offset2(&index_regs(1), 64, 0, 6), Verdict::Skip(hole::ARENA_GAP));
    r.arena.inner.save_holes.clear();
    // A misaligned INDEX_BASE, and a draw initiator that is not the plain one.
    r.index_base = INDEX_AT + 2;
    assert_eq!(r.offset2(&index_regs(1), 64, 0, 6), Verdict::Skip(refusal::INDEX_BASE_MISALIGNED));
    assert_eq!(r.offset2(&index_regs(0), 64, 0, 6), Verdict::Done);
    r.index_base = INDEX_AT;
    assert_eq!(r.draw(&index_regs(0), op::DRAW_INDEX_OFFSET_2, &[64, 0, 6, 2], 1, false), Verdict::Skip("draw_initiator_unsupported:source_select"));
    // One instance and no predicate, as for DRAW_INDEX_AUTO.
    assert_eq!(r.draw(&index_regs(0), op::DRAW_INDEX_OFFSET_2, &[64, 0, 6, 0], 2, false), Verdict::Done);
    assert_eq!(r.draw(&index_regs(0), op::DRAW_INDEX_OFFSET_2, &[64, 0, 6, 0], 1, true), Verdict::Skip(refusal::DRAW_PREDICATED));
}

#[test]
fn draw_index_2_is_the_offset_draw_over_the_index_base_it_carries() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = indexed_rig();
    let regs = index_regs(0);
    let (lo, hi) = (INDEX_AT as u32, (INDEX_AT >> 32) as u32);
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_2, &[64, lo, hi, 6, 0], 1, false), Verdict::Done);
    r.close();
    assert_eq!(count(&r.take(), "draw_indexed"), 1);
    // A count past the max size, a base that is not a multiple of the index width, and a draw initiator that is not the plain one.
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_2, &[4, lo, hi, 6, 0], 1, false), Verdict::Skip(refusal::INDEX_PAST_MAX_SIZE));
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_2, &[64, lo + 1, hi, 6, 0], 1, false), Verdict::Skip(refusal::INDEX_BASE_MISALIGNED));
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_2, &[64, lo, hi, 6, 2], 1, false), Verdict::Skip("draw_initiator_unsupported:source_select"));
    // No indices: nothing to draw, nothing refused.
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_2, &[64, lo, hi, 0, 0], 1, false), Verdict::Done);
}

#[test]
fn draw_with_clear_image_index_state_and_eqaa_matches_the_programmed_draw() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let programmed = index_regs(0);
    let mut cleared = programmed.clone();
    let color_control = 0x28808;
    let eqaa = 0x28804;
    let keep_clear = [0x28400, 0x28404, 0x28408, eqaa, color_control];
    cleared.clear_context();
    // Bind the fixture's pipeline and attachments, leaving the index transform, EQAA and CB_COLOR_CONTROL at their AGC values.
    for (i, &v) in programmed.ctx.iter().enumerate() {
        if !keep_clear.contains(&(0x28000 + 4 * i as u32)) {
            cleared.set(Space::Ctx, i as u32, v);
        }
    }
    for (addr, value) in keep_clear.into_iter().zip([u32::MAX, 0, 0, 1 << 16, programmed.by_addr(color_control)]) {
        assert!(cleared.proven_addr(addr), "{addr:#x}");
        assert_eq!(cleared.by_addr(addr), value, "{addr:#x}");
    }

    let mut ordinary = indexed_rig();
    assert_eq!(ordinary.offset2(&programmed, 64, 0, 6), Verdict::Done);
    ordinary.close();
    let log = ordinary.take();
    assert_eq!(count(&log, "draw_indexed"), 1);
    let mut resolved = indexed_rig();
    assert_eq!(resolved.offset2(&cleared, 64, 0, 6), Verdict::Done);
    resolved.close();
    assert_eq!(resolved.take(), log);

    cleared.unprove_addr(color_control);
    assert_eq!(resolved.offset2(&cleared, 64, 0, 6), Verdict::Skip("register_unwritten:CB_COLOR_CONTROL"));
}

#[test]
fn cp3resid3_successful_live_draw_leaves_the_hole_log_empty() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut regs = index_regs(0);
    let address = 0x28408;
    let label = "register_queue_start_default:VGT_INDX_OFFSET";
    let first = Regs::fresh();
    let index = (address - 0x28000) / 4;
    assert!(first.proof.start_test(index));
    assert_eq!(regs.by_addr(address), first.by_addr(address));
    regs.unprove_addr(address);
    regs.proof.ctx_start = first.proof.ctx_start;
    regs.proof.start_live = true;

    let mut live = indexed_rig();
    let hole_log = Arc::new(parking_lot::Mutex::new(super::super::live::HoleLog::default()));
    live.live_log = Some(hole_log.clone());
    assert_eq!(live.offset2(&regs, 64, 0, 6), Verdict::Done);
    live.close();
    assert!(live.take().iter().any(|event| event.starts_with("draw_indexed")));
    assert_eq!(hole_log.lock().take().values().sum::<u64>(), 0);

    let mut replay = indexed_rig();
    assert_eq!(replay.offset2(&regs, 64, 0, 6), Verdict::Done);
    assert_eq!(replay.holes.0.iter().filter(|hole| hole.name == label).count(), 1);

    regs.unprove_addr(address);
    let reason = "register_unwritten:VGT_INDX_OFFSET";
    assert_eq!(live.offset2(&regs, 64, 0, 6), Verdict::Skip(reason));
    assert_eq!(hole_log.lock().take().get(reason), Some(&1));
}

#[test]
fn cp3resid_real_indexed_issue_refuses_lost_proof_for_every_draw_form() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let (lo, hi) = (INDEX_AT as u32, (INDEX_AT >> 32) as u32);
    for (addr, reason) in [
        (0x28408, "register_unwritten:VGT_INDX_OFFSET"),
        (0x28A94, "register_unwritten:VGT_MULTI_PRIM_IB_RESET_EN"),
    ] {
        for form in 0..5 {
            let (mut rig, mut regs) = (indexed_rig(), index_regs(0));
            let issue = |r: &mut Rig, regs: &Regs| match form {
                0 => r.draw(regs, op::DRAW_INDEX_2, &[64, lo, hi, 6, 0], 1, false),
                1 => r.offset2(regs, 64, 0, 6),
                2 => r.indexed_indirect(regs, 0x40),
                3 => r.multi_indexed(regs, 0x40, 0, 3, 20),
                _ => r.draw_ids(regs, op::DRAW_INDEX_2, &[64, lo, hi, 6, 0], 3, false, Some(0)),
            };
            for stale in [0, 2] {
                set(&mut regs, addr, stale);
                regs.unprove_addr(addr);
                assert_eq!(issue(&mut rig, &regs), Verdict::Skip(reason), "form {form}, bits {stale}");
                assert!(!rig.take().iter().any(|l| l.starts_with("draw") || l.starts_with("bind_index")));
            }
            // Use a clean issue rig: refused commands can taint later consumers.
            let mut rig = indexed_rig();
            set(&mut regs, addr, 0);
            assert_eq!(issue(&mut rig, &regs), Verdict::Done, "form {form}");
            rig.close();
            assert!(rig.take().iter().any(|l| l.starts_with("draw_indexed")), "form {form}");
        }
    }
    let mut regs = index_regs(0);
    set(&mut regs, 0x28408, 1);
    assert_eq!(indexed_rig().offset2(&regs, 64, 0, 6), Verdict::Skip(refusal::INDEX_OFFSET_UNSUPPORTED));
    assert_eq!(indexed_rig().auto(&regs), Verdict::Skip(refusal::INDEX_OFFSET_UNSUPPORTED));
    assert!(matches!(
        indexed_rig().draw(&regs, op::DRAW_INDEX_MULTI_AUTO, &[1, 0], 1, false),
        Verdict::SkipDetail(refusal::DRAW_OPCODE_UNSUPPORTED, _)
    ));
    regs.unprove_addr(0x28408);
    let offset_proof = Verdict::Skip("register_unwritten:VGT_INDX_OFFSET");
    assert_eq!(indexed_rig().auto(&regs), offset_proof);
    assert_eq!(indexed_rig().array_indirect(&regs, 0x40), offset_proof);
    set(&mut regs, 0x28408, 0);
    set(&mut regs, 0x28A94, 2);
    let mut rig = indexed_rig();
    // MATCH_ALL_BITS compares an index: a draw that is not indexed has none, so the bit is read by no auto draw (`vgt::restart_bits`, the first pass of
    // covvgt); an indexed draw takes it (`cp3resid_index_restart_and_zero_only_values_have_named_dispositions`).
    assert_eq!(rig.auto(&regs), Verdict::Done);
    regs.unprove_addr(0x28A94);
    assert_eq!(indexed_rig().auto(&regs), Verdict::Done);
    assert_eq!(indexed_rig().array_indirect(&regs, 0x40), Verdict::Done);
}

#[test]
fn cp3resid_index_restart_and_zero_only_values_have_named_dispositions() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let reason = "vgt_state_unproven:VGT_MULTI_PRIM_IB_RESET_EN";
    // Bit 1 (MATCH_ALL_BITS) is a field the engine takes (`drawstate::restart_mode`); every other bit above bit 0 is not.
    for unsupported in (2..32).map(|bit| 1u32 << bit) {
        for enabled in 0..=1 {
            let mut regs = index_regs(0);
            set(&mut regs, 0x28A94, unsupported | enabled);
            regs.unprove_addr(0x2840C);
            assert_eq!(indexed_rig().offset2(&regs, 64, 0, 6), Verdict::Skip(reason));
        }
    }
    for (ty, sentinel) in [(0, 0xffff), (1, 0xffff_ffff)] {
        let mut regs = index_regs(ty);
        regs.set(Space::Uc, 0x242, 6);
        set(&mut regs, 0x28A94, 1);
        set(&mut regs, 0x2840C, sentinel);
        assert_eq!(indexed_rig().offset2(&regs, 64, 0, 6), Verdict::Done);
        regs.unprove_addr(0x2840C);
        assert_eq!(indexed_rig().offset2(&regs, 64, 0, 6),
            Verdict::Skip("register_unwritten:VGT_MULTI_PRIM_IB_RESET_INDX"));
        set(&mut regs, 0x28A94, 0);
        assert_eq!(indexed_rig().offset2(&regs, 64, 0, 6), Verdict::Done);
    }
    for (addr, accepted, unproven, bad) in [
        (0x28400, u32::MAX, "register_unwritten:VGT_MAX_VTX_INDX", "vgt_state_unproven:VGT_MAX_VTX_INDX"),
        (0x28404, 0, "register_unwritten:VGT_MIN_VTX_INDX", "vgt_state_unproven:VGT_MIN_VTX_INDX"),
        (0x28A14, 0, "register_unwritten:VGT_HOS_CNTL", "vgt_state_unproven:VGT_HOS_CNTL"),
    ] {
        let mut regs = index_regs(0);
        for bit in 0..32 {
            assert!(regs.write_by_addr(addr, 1 << bit));
            assert_eq!(indexed_rig().auto(&regs), Verdict::Skip(bad), "{addr:#x} bit {bit}");
        }
        regs.unprove_addr(addr);
        assert_eq!(indexed_rig().auto(&regs), Verdict::Skip(unproven));
        assert!(regs.write_by_addr(addr, accepted));
        assert_eq!(indexed_rig().auto(&regs), Verdict::Done);
    }
    // GE_INDX_OFFSET (covvgt2a): every value is the draw's index offset (`index_offset_of`), so no bit refuses; the register still has to be written.
    let mut regs = index_regs(0);
    for bit in 0..32 {
        assert!(regs.write_by_addr(0x30928, 1 << bit));
        assert_eq!(indexed_rig().auto(&regs), Verdict::Done, "GE_INDX_OFFSET bit {bit}");
    }
    regs.unprove_addr(0x30928);
    assert_eq!(indexed_rig().auto(&regs), Verdict::Skip("register_unwritten:GE_INDX_OFFSET"));
}

fn resolve_regs() -> Regs {
    let mut regs = Regs::new();
    for (slot, samples_log2) in [(0, 2), (1, 0)] {
        let base = 0x28c60 + 0x3c * slot;
        set(&mut regs, base, 0x1000 + slot * 0x1000);
        set(&mut regs, base + 0x10, 10 << 2);
        set(&mut regs, base + 0x14, samples_log2 << 12 | samples_log2 << 15);
        set(&mut regs, 0x28ec0 + 4 * slot, (255 << 14) | 127);
        set(&mut regs, 0x28ee0 + 4 * slot, 27 << 14);
    }
    set(&mut regs, targets::CB_COLOR_CONTROL, 0x00cc0030);
    set(&mut regs, 0x28238, 0xf0);
    regs.unprove(Space::Sh);
    regs.unprove(Space::Uc);
    regs.unprove_addr(0x28408);
    regs.unprove_addr(0x28a94);
    regs
}

#[test]
fn cp3resid_cb_resolve_proves_surfaces_with_geometry_and_shaders_unavailable() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut regs = resolve_regs();
    for (addr, why) in [(0x28c74, "register_unwritten:CB_COLOR0_ATTRIB"), (0x28784, "register_unwritten:CB_BLEND1_CONTROL")] {
        let mut missing = regs.clone();
        missing.unprove_addr(addr);
        let mut r = rig();
        assert_eq!(r.auto(&missing), Verdict::Skip(why));
        assert!(!r.take().iter().any(|event| event.starts_with("begin") || event.starts_with("color_target")));
    }
    let mut r = rig();
    assert_eq!(r.auto(&regs), Verdict::Done);
    let events = r.take();
    assert_eq!(count(&events, "color_target"), 2);
    assert_eq!(count(&events, "begin"), 1);
    assert_eq!(count(&events, "draw"), 0);

    // The resolve reads the whole render area even with no fragments. Only a complete source
    // LOAD can prove the selected destination layer.
    use super::super::images::Must;
    let pair = targets::decode_resolve(&regs).unwrap();
    let (width, height) = (pair.source.width, pair.source.height);
    for cb in [0, 1] {
        use allwhy::what_if::{Outcome, wifdraw::test_checks};
        let mut real = rig();
        *real.cb.borrow_mut() = cb;
        let verdict = real.auto(&regs);
        let mut diagnostic = rig();
        *diagnostic.cb.borrow_mut() = cb;
        let (observed, at, scope) = diagnostic.shadow_draw(&regs, op::DRAW_INDEX_AUTO, &[3, 2]);
        assert_eq!(observed, verdict);
        let recording = test_checks(&scope, at, "draw.resolve.recording");
        assert_eq!(recording[0], (0, Outcome::Exact(true), None));
        assert_eq!(recording[1], (1, Outcome::Exact(cb != 0), None));
        assert_eq!(recording.len(), if cb == 0 { 2 } else { 3 });
        let unreached = test_checks(&scope, at, "draw.resolve.unreached_environment");
        if cb == 0 {
            assert_eq!(unreached, [(2, Outcome::Unresolved("resolve_begin_pass_result_absent"), None)]);
        } else {
            assert!(unreached.is_empty());
        }
        assert_eq!(diagnostic.take(), real.take());
    }
    for covered in [0, width - 1, width] {
        let mut r = rig();
        r.imgs.start = vec![(0x10_0000, hole::IMAGE_CONTENTS_UNPROVEN)];
        if covered != 0 {
            r.imgs.covers.push((0x10_0000, (0, 1), Must::Rect { rect: (0, 0, covered, height), extent: (width, height) }));
        }
        if covered == width {
            assert_eq!(r.auto(&regs), Verdict::Done);
            assert_eq!(proved_covers(&r, 0x20_0000), [((0, 1), Must::Whole)]);
        } else {
            assert_eq!(r.auto(&regs), Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
            assert!(proved_covers(&r, 0x20_0000).is_empty());
            assert_eq!(count(&r.take(), "begin"), 0);
            assert!(r.imgs.writes.contains(&("refused", 0x20_0000)));
            assert!(!r.imgs.writes.contains(&("refused", 0x10_0000)));
        }
    }

    // Live and run-all use the same complete source rectangle even with a narrow scissor.
    covpairs_scissor(&mut regs, (0, 0, 1, 1));
    for (live, run_all, covered) in [(true, false, width - 1), (true, false, width), (false, true, width - 1)] {
        let mut r = rig();
        r.live = live;
        r.unrun.run_all = run_all;
        r.imgs.start = vec![(pair.source.base, hole::IMAGE_CONTENTS_UNPROVEN)];
        r.imgs.covers.push((pair.source.base, (0, 1), Must::Rect { rect: (0, 0, covered, height), extent: (width, height) }));
        let verdict = r.auto(&regs);
        if live && covered != width {
            assert_eq!(verdict, Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
            assert!(r.passes.borrow().is_empty());
        } else {
            assert_eq!(verdict, Verdict::Done);
            let pass = &r.passes.borrow()[0];
            assert_eq!(pass.area, (0, 0, width, height));
            assert_eq!(pass.colors[0].unwrap().1, if run_all { ColorLoad::Diagnostic } else { ColorLoad::Load });
        }
        if run_all {
            assert!(r.unrun.taint.cmds[&3].iter().any(|reason| reason.kind == refusal::COLOR_LOAD_UNPROVEN));
            assert!(r.imgs.writes.contains(&("refused", pair.dest.base)));
            assert!(proved_covers(&r, pair.dest.base).is_empty());
        }
    }

    // Source and destination select unrelated array slices.
    let mut sliced = regs.clone();
    set(&mut sliced, 0x28C6C, (2 << 13) | 2);
    set(&mut sliced, 0x28C6C + 0x3C, (4 << 13) | 4);
    let mut r = rig();
    r.imgs.start = vec![(pair.source.base, hole::IMAGE_CONTENTS_UNPROVEN)];
    r.imgs.initialize_color(pair.source.base, 2, None);
    assert_eq!(r.auto(&sliced), Verdict::Done);
    assert_eq!(proved_covers(&r, pair.dest.base), [((4, 1), Must::Whole)]);
    let events = r.take();
    assert_eq!(count(&events, "draw"), 0);
    assert_eq!(count(&events, "begin"), 1);

    // A writer with unknown reach also invalidates a previously complete
    // source. Strict stops before begin; run-all taints the resolve by name.
    for run_all in [false, true] {
        let mut r = rig();
        r.unrun.run_all = run_all;
        r.unrun.raise("unknown_color_writer");
        r.imgs.initialize_color(pair.source.base, 2, None);
        assert_eq!(r.auto(&sliced), if run_all { Verdict::Done } else { Verdict::Skip(refusal::UNRUN_WRITER_READ) });
        assert!(proved_covers(&r, pair.dest.base).is_empty());
        assert!(r.imgs.writes.contains(&("refused", pair.dest.base)));
        let span = r.holes.0.iter().find(|h| h.name == refusal::UNRUN_WRITER_READ && h.addr == pair.source.base)
            .and_then(|h| h.span.as_ref()).expect("the resolve's source layers are named");
        assert_eq!((span.first, span.count), (2, 1));
        if run_all {
            assert_eq!(r.passes.borrow()[0].colors[0].unwrap().1, ColorLoad::Diagnostic);
            assert!(r.unrun.taint.cmds[&3].iter().any(|reason| reason.kind == refusal::UNRUN_WRITER_READ));
        } else {
            assert!(r.passes.borrow().is_empty());
        }
    }

    // The fixed resolve still validates POPS fields. Valid fields do not require an interlock on a draw with no fragments.
    for samples in 0..=7 {
        let mut ordered = regs.clone();
        set(&mut ordered, targets::DB_SHADER_CONTROL, (1 << 16) | (samples << 20));
        let mut resolve = rig();
        assert!(!resolve.pixel_interlock.get());
        // Covdbs2 row 82: every sample encoding is the same ordered form, so a resolve with no fragments is done for all of them.
        let verdict = resolve.auto(&ordered);
        let events = resolve.take();
        assert_eq!(verdict, Verdict::Done, "POPS sample encoding {samples}");
        assert_eq!(count(&events, "color_target"), 2);
        assert_eq!(count(&events, "draw"), 0);
    }

    // Use an actual queue-start default in the resolve's applied inputs.
    let address = 0x28758;
    let start = Regs::fresh();
    assert!(start.proof.start_test((address - 0x28000) / 4));
    assert_eq!(regs.by_addr(address), start.by_addr(address));
    regs.unprove_addr(address);
    regs.proof.ctx_start = start.proof.ctx_start;
    regs.proof.start_live = true;

    let mut live = rig();
    let hole_log = Arc::new(parking_lot::Mutex::new(super::super::live::HoleLog::default()));
    live.live_log = Some(hole_log.clone());
    assert_eq!(live.auto(&regs), Verdict::Done);
    assert_eq!(count(&live.take(), "color_target"), 2);
    assert!(hole_log.lock().take().is_empty());

    let mut replay = rig();
    let label = "register_queue_start_default:SX_BLEND_OPT_EPSILON";
    assert_eq!(replay.auto(&regs), Verdict::Done);
    assert_eq!(replay.holes.0.iter().filter(|hole| hole.name == label).count(), 1);

    regs.unprove_addr(address);
    let reason = "register_unwritten:SX_BLEND_OPT_EPSILON";
    assert_eq!(live.auto(&regs), Verdict::Skip(reason));
    assert_eq!(hole_log.lock().take().get(reason), Some(&1));
}

#[test]
fn a_restart_with_the_reset_index_of_the_width_is_the_vulkan_restart() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = indexed_rig();
    let mut regs = index_regs(0);
    regs.set(Space::Uc, 0x242, 6);
    set(&mut regs, 0x28A94, 1);
    set(&mut regs, 0x2840C, 0xFFFF);
    assert_eq!(r.offset2(&regs, 64, 0, 6), Verdict::Done);
    // A list with the restart bit on and the reset index of the width: Vulkan's restart for a list needs primitiveTopologyListRestart. A device
    // without it is a named device fallback; a device that offers it draws the list with the restart.
    let mut regs = index_regs(0);
    set(&mut regs, 0x28A94, 1);
    set(&mut regs, 0x2840C, 0xFFFF);
    assert_eq!(r.offset2(&regs, 64, 0, 6), Verdict::Skip("primitive_restart_list_unoffered"));
    r.features.set([true, false, false]);
    assert_eq!(r.offset2(&regs, 64, 0, 6), Verdict::Done);
    // A custom reset index of a list is rewritten like a strip's (`indexform`): Done on a device that offers the list restart.
    set(&mut regs, 0x2840C, 0x1234);
    assert_eq!(r.offset2(&regs, 64, 0, 6), Verdict::Done);
    r.features.set([false; 3]);
    let mut regs = index_regs(0);
    set(&mut regs, 0x28A94, 1);
    set(&mut regs, 0x2840C, 0xFFFF);
    // The restart bit off on a list: nothing to prove.
    set(&mut regs, 0x28A94, 0);
    assert_eq!(r.offset2(&regs, 64, 0, 6), Verdict::Done);
}

/// Every compare word of the reset index register against the index widths: with MATCH_ALL_BITS clear the low `width` bytes are the compare
/// value (all ones is Vulkan's restart: Mesa `radv_emit_primitive_restart`, "GFX9+: Default is same as GFX8 [only index type bits are
/// compared], MATCH_ALL_BITS=1 selects GFX6-7 behavior"), set the whole word is (a word above all ones matches no index: no restart). Any other
/// compare value is the named stop. A restart bit that is clear compares nothing, whatever the word.
#[test]
fn restart_width_masked_all_ones_is_the_vulkan_restart_and_match_all_bits_turns_it_off_or_stops_by_name() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = indexed_rig();
    r.msaa.set(Some(Capabilities { index_uint8: true, ..Default::default() }));
    let words = [0u32, 1, 0x1234, 0xFE, 0xFF, 0x100, 0xFFFE, 0xFFFF, 0x1_0000, 0x1234_FFFF, 0xFFFF_0000, 0xFFFF_FFFE, 0xFFFF_FFFF];
    for (ty, ones) in [(0u32, 0xFFFFu32), (1, 0xFFFF_FFFF), (2, 0xFF)] {
        for en in 0..4u32 {
            for word in words {
                let mut regs = index_regs(ty);
                regs.set(Space::Uc, 0x242, 6);
                set(&mut regs, 0x28A94, en);
                set(&mut regs, 0x2840C, word);
                let admitted = en & 1 == 0 || if en & 2 == 0 { word & ones == ones } else { word >= ones };
                // A custom compare value is rewritten at every width (`indexform`): no compare value of any width stops the draw.
                let _ = admitted;
                assert_eq!(r.offset2(&regs, 64, 0, 6), Verdict::Done, "type {ty} restart word {en:#x} compare {word:#x}");
            }
        }
    }
    // A list on a device without the list restart: a compare value no index can match is no restart at all, so the draw needs no feature; the
    // all-ones one is a restart and does.
    let mut regs = index_regs(0);
    set(&mut regs, 0x28A94, 3);
    set(&mut regs, 0x2840C, 0x1_0000);
    assert_eq!(r.offset2(&regs, 64, 0, 6), Verdict::Done);
    set(&mut regs, 0x2840C, 0xFFFF);
    assert_eq!(r.offset2(&regs, 64, 0, 6), Verdict::Skip("primitive_restart_list_unoffered"));
    set(&mut regs, 0x28A94, 1);
    set(&mut regs, 0x2840C, 0x1234_FFFF);
    assert_eq!(r.offset2(&regs, 64, 0, 6), Verdict::Skip("primitive_restart_list_unoffered"));
}

/// A custom reset index at 8 and 16 bits (RESET_EN with a compare value that is not all ones of the width) is made Vulkan's all-ones restart on the
/// device: one args job of the index form per 256 indices, the draw binds the ring range as 32-bit indices and draws the same count with the restart
/// on. MATCH_ALL_BITS clear compares the low `width` bytes of the word, set the whole word. A range that needs no rewrite (all ones, no restart, the
/// restart off) makes no job and binds the index buffer as before (must change nothing); an indirect draw rewrites the whole bound range.
#[test]
fn a_custom_reset_index_is_rewritten_by_the_device_and_the_draw_binds_the_32_bit_range() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    for (ty, width, word, match_all, compare) in [(0u32, 2u64, 0x1234u32, 0u32, 0x1234u32), (0, 2, 0xABCD_1234, 0, 0x1234), (0, 2, 0x1234, 2, 0x1234), (2, 1, 0x7F, 0, 0x7F), (2, 1, 0xFFFF_FF12, 0, 0x12)] {
        let mut r = indexed_rig();
        r.msaa.set(Some(Capabilities { index_uint8: true, ..Default::default() }));
        let mut regs = index_regs(ty);
        regs.set(Space::Uc, 0x242, 6);
        set(&mut regs, 0x28A94, 1 | match_all);
        set(&mut regs, 0x2840C, word);
        assert_eq!(r.offset2(&regs, 64, 0, 6), Verdict::Done, "width {width} word {word:#x}");
        r.close();
        let log = r.take();
        let job = format!("job Args form=4 count=6 flags=16 src_stride={width} index_elems=0");
        let at = log.iter().position(|l| l.starts_with(&job) && l.ends_with(&format!("index_limits=[{compare}, 6, 0]"))).unwrap_or_else(|| panic!("{job} {compare:#x} in {log:#?}"));
        let bind = log.iter().position(|l| l.starts_with("bind_index") && l.contains("UINT32") && l.contains("700")).unwrap_or_else(|| panic!("a 32-bit bind of the ring in {log:#?}"));
        let draw = log.iter().position(|l| l == "draw_indexed cb1 6").unwrap_or_else(|| panic!("draw in {log:#?}"));
        assert!(at < bind && bind < draw, "{log:#?}");
        assert_eq!(count(&log, "job Args"), 1, "{log:#?}");
    }
    // Must change nothing: the restart off, all ones of the width, and a word no index can match bind the source range with no job.
    for (ty, ones, reset_en, word) in [(0u32, 0xFFFFu32, 0u32, 0x1234u32), (0, 0xFFFF, 1, 0xFFFF), (0, 0xFFFF, 1, 0x1234_FFFF), (0, 0xFFFF, 3, 0x1_0000), (1, u32::MAX, 1, u32::MAX)] {
        let _ = ones;
        let mut r = indexed_rig();
        let mut regs = index_regs(ty);
        regs.set(Space::Uc, 0x242, 6);
        set(&mut regs, 0x28A94, reset_en);
        set(&mut regs, 0x2840C, word);
        assert_eq!(r.offset2(&regs, 64, 0, 6), Verdict::Done, "type {ty} word {word:#x}");
        r.close();
        let log = r.take();
        assert_eq!(count(&log, "job Args"), 0, "{log:#?}");
        assert!(log.iter().any(|l| l.starts_with("bind_index") && !l.contains("UINT32") == (ty == 0)), "{log:#?}");
    }
    // 257 indices: two jobs, the second one starting at the 256th output.
    let mut r = indexed_rig();
    let mut regs = index_regs(0);
    regs.set(Space::Uc, 0x242, 6);
    set(&mut regs, 0x28A94, 1);
    set(&mut regs, 0x2840C, 0x1234);
    assert_eq!(r.offset2(&regs, 400, 0, 257), Verdict::Done);
    r.close();
    let log = r.take();
    assert!(log.iter().any(|l| l.contains("count=256") && l.ends_with("index_limits=[4660, 257, 0]")), "{log:#?}");
    assert!(log.iter().any(|l| l.contains("count=1 ") && l.ends_with("index_limits=[4660, 257, 256]")), "{log:#?}");
}

/// A line loop (type 18) is drawn as the line strip over its indices and the first one again: one more index than the draw has, made by the same
/// device job; fewer than two indices draw nothing; a restart on it closes every segment on its own first index (one walking job); a draw that is not
/// indexed has its indices generated on the device; an indirect draw has one closing line per record from a second args job. Nothing refuses.
#[test]
fn a_line_loop_draws_its_indices_and_the_first_again_in_every_draw_form() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    for ty in [0u32, 1] {
        for n in [2u32, 3, 5] {
            let mut r = indexed_rig();
            let mut regs = index_regs(ty);
            regs.set(Space::Uc, 0x242, 18);
            set(&mut regs, 0x28A08, 8);
            assert_eq!(r.offset2(&regs, 64, 0, n), Verdict::Done, "n {n}");
            r.close();
            let log = r.take();
            assert!(log.iter().any(|l| l.starts_with(&format!("job Args form=4 count={} flags=32", n + 1)) && l.ends_with(&format!("index_limits=[0, {n}, 0]"))), "{log:#?}");
            assert!(log.contains(&format!("draw_indexed cb1 {}", n + 1)), "{log:#?}");
            assert!(log.iter().any(|l| l.starts_with("bind_index") && l.contains("UINT32")), "{log:#?}");
        }
        // One vertex and none: nothing is drawn, no job.
        let mut r = indexed_rig();
        let mut regs = index_regs(ty);
        regs.set(Space::Uc, 0x242, 18);
        set(&mut regs, 0x28A08, 8);
        assert_eq!(r.offset2(&regs, 64, 0, 1), Verdict::Done);
        r.close();
        let log = r.take();
        assert!(!log.iter().any(|l| l.starts_with("job Args") || l.starts_with("draw")), "{log:#?}");
        // The restart on a line loop: one walking job over the slots (n + n / 2), the compare value of the register, and the draw's strip has the restart.
        let mut r = indexed_rig();
        let mut regs = index_regs(ty);
        regs.set(Space::Uc, 0x242, 18);
        set(&mut regs, 0x28A08, 8);
        set(&mut regs, 0x28A94, 1);
        set(&mut regs, 0x2840C, 0x1234_5678);
        assert_eq!(r.offset2(&regs, 64, 0, 4), Verdict::Done);
        r.close();
        let log = r.take();
        let compare = if ty == 0 { 0x5678u32 } else { 0x1234_5678 };
        // (RESTART 16 + WALK_LOOP 128; a 32-bit compare value is rebased by the compare plus one.)
        let want = format!("job Args form=4 count=6 flags=144 src_stride={} index_elems={}", if ty == 0 { 2 } else { 4 }, if ty == 0 { 0 } else { compare + 1 });
        assert!(log.iter().any(|l| l.starts_with(&want) && l.ends_with(&format!("index_limits=[{compare}, 4, 0]"))), "{want} in {log:#?}");
        assert!(log.contains(&"draw_indexed cb1 6".to_string()) || log.iter().any(|l| l.starts_with("draw_offset cb1 indexed 6")), "{log:#?}");
    }
    // A draw that is not indexed: its indices are generated (ordinals 0 .. n-1 and 0 again, flags GENERATE 64 + APPEND_FIRST 32), drawn indexed.
    let mut regs = regs_with(0x10d0980000);
    regs.set(Space::Uc, 0x242, 18);
    set(&mut regs, 0x28A08, 8);
    let mut r = indexed_rig();
    assert_eq!(r.auto(&regs), Verdict::Done);
    r.close();
    let log = r.take();
    assert!(log.iter().any(|l| l.starts_with("job Args form=4 count=4 flags=96 src_stride=4") && l.ends_with("index_limits=[0, 3, 0]")), "{log:#?}");
    assert!(log.contains(&"draw_indexed cb1 4".to_string()), "{log:#?}");
    assert!(!log.iter().any(|l| l.starts_with("draw cb1")), "{log:#?}");
    // ... with GE_INDX_OFFSET as the vertex offset the hardware counts from.
    regs.set(Space::Uc, 0x24A, 5);
    let mut r = indexed_rig();
    assert_eq!(r.auto(&regs), Verdict::Done);
    r.close();
    let log = r.take();
    assert!(log.contains(&"draw_offset cb1 indexed 4 offset 5".to_string()), "{log:#?}");
    // An indirect draw: the records' own strips, then one closing line per record from the second args job (ARGS_CLOSE_LOOP 1024, the bound index
    // range's address and width in its local words) drawn from its own pairs of indices.
    let mut r = indexed_rig();
    put(&mut r, ARGS_AT + 0x40, &[300, 7, 9, 0, 0]);
    let mut regs = index_regs(1);
    regs.set(Space::Uc, 0x242, 18);
    set(&mut regs, 0x28A08, 8);
    assert_eq!(r.indexed_indirect(&regs, 0x40), Verdict::Done);
    r.close();
    let log = r.take();
    assert!(log.iter().any(|l| l.starts_with("job Args form=1 count=1 flags=1027 src_stride=20") && l.contains(" close_index=0x") && l.ends_with(" width 4")), "{log:#?}");
    assert!(log.iter().any(|l| l.starts_with("job Args form=1 count=1 flags=3 src_stride=20")), "{log:#?}");
    let strips = log.iter().position(|l| l == "draw_indexed_indirect cb1 700 0x10 1 20").unwrap_or_else(|| panic!("strips in {log:#?}"));
    let pairs = log.iter().position(|l| l.starts_with("bind_index cb1 700") && l.contains("UINT32") && l.ends_with("size 8")).unwrap_or_else(|| panic!("pairs in {log:#?}"));
    let closes = log.iter().rposition(|l| l.starts_with("draw_indexed_indirect cb1 700")).unwrap();
    assert!(strips < pairs && pairs < closes, "{log:#?}");
    // A draw that is not indexed has the vertex numbers themselves (no index range).
    let mut r = indexed_rig();
    put(&mut r, ARGS_AT + 0x40, &[300, 7, 0, 0]);
    let mut regs = regs_with(0x10d0980000);
    regs.set(Space::Uc, 0x242, 18);
    set(&mut regs, 0x28A08, 8);
    assert_eq!(r.array_indirect(&regs, 0x40), Verdict::Done);
    r.close();
    let log = r.take();
    assert!(log.iter().any(|l| l.starts_with("job Args form=0 count=1") && l.contains(" close_index=0x0 width 0")), "{log:#?}");
    assert!(log.iter().any(|l| l.starts_with("draw_indirect cb1 700")), "{log:#?}");
    assert!(log.iter().any(|l| l.starts_with("draw_indexed_indirect cb1 700")), "{log:#?}");
    // The restart on an indirect indexed line loop: no closing job; the scanning index form over the record's range (a first phase with the draw's other
    // jobs, a second phase as a batch of its own), each segment closed inside the rewritten range, the draw bound to the 32-bit indices the device made.
    let mut r = indexed_rig();
    put(&mut r, ARGS_AT + 0x40, &[300, 7, 9, 0, 0]);
    let mut regs = index_regs(1);
    regs.set(Space::Uc, 0x242, 18);
    set(&mut regs, 0x28A08, 8);
    set(&mut regs, 0x28A94, 1);
    set(&mut regs, 0x2840C, u32::MAX);
    assert_eq!(r.indexed_indirect(&regs, 0x40), Verdict::Done);
    r.close();
    let log = r.take();
    assert!(!log.iter().any(|l| l.contains(" close_index=")), "{log:#?}");
    let count_flag = rdna::kernels::ARGS_SCAN_COUNT;
    let write_flag = rdna::kernels::ARGS_SCAN_WRITE;
    let flags_of = |l: &String| -> u32 { l.split("flags=").nth(1).and_then(|t| t.split(' ').next()).and_then(|t| t.parse().ok()).unwrap_or(0) };
    let scans: Vec<u32> = log.iter().filter(|l| l.starts_with("job Args form=5")).map(flags_of).collect();
    assert!(scans.iter().any(|f| f & count_flag != 0) && scans.iter().any(|f| f & write_flag != 0), "{log:#?}");
    assert!(scans.iter().all(|f| f & rdna::kernels::ARGS_SCAN_RECORDS != 0 && f & rdna::kernels::ARGS_INDEX_WALK_LOOP != 0 && f & rdna::kernels::ARGS_INDEX_RESTART != 0), "{log:#?}");
    let second = log.iter().position(|l| l == "resolve_second_phase").unwrap_or_else(|| panic!("second phase in {log:#?}"));
    assert!(log[..second].iter().any(|l| l.starts_with("job Args form=1 count=1")), "the record copy is in the first batch: {log:#?}");
    assert!(log[second..].iter().all(|l| !l.starts_with("job Args form=1")) && log[second..].iter().any(|l| l.starts_with("job Args form=5")), "{log:#?}");
    assert_eq!(count(&log, "draw_indexed_indirect"), 1, "one indirect draw over the rewritten range: {log:#?}");
    assert!(log.iter().any(|l| l.starts_with("bind_index cb1") && l.contains("UINT32")), "{log:#?}");
    // The restart on a draw that is not indexed restarts nothing: the strip and its closing line records, no scan.
    let mut r = indexed_rig();
    put(&mut r, ARGS_AT + 0x40, &[300, 7, 0, 0]);
    let mut regs = regs_with(0x10d0980000);
    regs.set(Space::Uc, 0x242, 18);
    set(&mut regs, 0x28A08, 8);
    set(&mut regs, 0x28A94, 1);
    set(&mut regs, 0x2840C, u32::MAX);
    assert_eq!(r.array_indirect(&regs, 0x40), Verdict::Done);
    r.close();
    let log = r.take();
    assert!(log.iter().any(|l| l.starts_with("job Args form=0 count=1") && l.contains(" close_index=0x0 width 0")), "{log:#?}");
    assert!(!log.iter().any(|l| l.starts_with("job Args form=5") || l == "resolve_second_phase"), "{log:#?}");
    // Must change nothing: a strip (not a loop) draws no closing records.
    let mut r = indexed_rig();
    put(&mut r, ARGS_AT + 0x40, &[300, 7, 9, 0, 0]);
    assert_eq!(r.indexed_indirect(&index_regs(1), 0x40), Verdict::Done);
    r.close();
    let log = r.take();
    assert_eq!(count(&log, "job Args"), 1, "{log:#?}");
    assert_eq!(count(&log, "draw_indexed_indirect"), 1, "{log:#?}");
}

/// A range of any length is rewritten (the cap is gone): a draw of 70000 indices makes jobs that grow with it (`indexform`), one job's count above
/// 256, and the draw's index count is the output's.
#[test]
fn a_rewrite_over_a_million_indices_is_made_by_fewer_larger_jobs_and_stops_nothing() {
    let r = indexform::IndexRewrite::parallel(u32::MAX / 8, 2, None, true, 0);
    assert!(r.jobs() as u32 <= indexform::MAX_JOBS);
    assert!(u64::from(r.per_job()) * r.jobs() as u64 >= u64::from(r.out_elems()));
    assert_eq!(r.ring_bytes(), 4 * u64::from(u32::MAX / 8 + 1));
}

/// GE_INDX_OFFSET (uconfig 0x30928) is the draw's index offset: Vulkan's `vertexOffset` for an indexed draw and `firstVertex` for a draw that is not
/// (`index_offset_of`), every 32-bit value taken as the same bits; 0 records the calls the draw made before the register was read (nothing added).
/// An indirect draw and an ids-table draw take it through their args job (`ARGS_ADD_VERTEX`, the value in the job's second limit).
#[test]
fn ge_indx_offset_is_the_vertex_offset_or_first_vertex() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    for v in [0u32, 1, 0x7FFF_FFFF, 0x8000_0000, u32::MAX] {
        // Indexed: DRAW_INDEX_OFFSET_2.
        let mut r = indexed_rig();
        let mut regs = index_regs(1);
        regs.set(Space::Uc, 0x24A, v);
        assert_eq!(r.offset2(&regs, 64, 8, 6), Verdict::Done, "indexed {v:#x}");
        r.close();
        let log = r.take();
        if v == 0 {
            assert!(log.contains(&"draw_indexed cb1 6".to_string()), "{log:#?}");
            assert!(!log.iter().any(|l| l.starts_with("draw_offset")), "{log:#?}");
        } else {
            assert!(log.contains(&format!("draw_offset cb1 indexed 6 offset {}", v as i32)), "{log:#?}");
            assert!(!log.iter().any(|l| l.starts_with("draw_indexed ")), "{log:#?}");
        }
        // Not indexed: DRAW_INDEX_AUTO (3 vertices).
        let mut r = indexed_rig();
        let mut regs = regs_with(0x10d0980000);
        regs.set(Space::Uc, 0x24A, v);
        assert_eq!(r.auto(&regs), Verdict::Done, "auto {v:#x}");
        r.close();
        let log = r.take();
        if v == 0 {
            assert!(log.contains(&"draw cb1 3".to_string()), "{log:#?}");
            assert!(!log.iter().any(|l| l.starts_with("draw_offset")), "{log:#?}");
        } else {
            assert!(log.contains(&format!("draw_offset cb1 auto 3 offset {}", v as i32)), "{log:#?}");
        }
        // Indirect: the offset is added to every record by the args job (flag 512, the value in limit y); zero is as before (flags 3, no value).
        let mut r = indexed_rig();
        put(&mut r, ARGS_AT + 0x40, &[300, 7, 9, 0, 0]);
        assert_eq!(r.indexed_indirect(&regs_with_offset(1, v), 0x40), Verdict::Done, "indirect {v:#x}");
        r.close();
        let log = r.take();
        let job = if v == 0 { "job Args form=1 count=1 flags=3 src_stride=20".to_string() } else { "job Args form=1 count=1 flags=515 src_stride=20".to_string() };
        assert!(log.iter().any(|l| l.starts_with(&job) && (v == 0 || l.ends_with(&format!(" add={}", v as i32)))), "{job} in {log:#?}");
    }
}

fn regs_with_offset(ty: u32, v: u32) -> Regs {
    let mut regs = index_regs(ty);
    regs.set(Space::Uc, 0x24A, v);
    regs
}

/// VGT_INDEX_TYPE 2 (VGT_INDEX_8) is Vulkan's 8-bit index type where the device offers `indexTypeUint8`, and a named stop where not (made-up
/// device reports both ways); 16 and 32-bit indices bind as before on either device.
#[test]
fn index_8_uses_uint8_when_offered_and_stops_by_name_when_not() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = indexed_rig();
    assert_eq!(r.offset2(&index_regs(2), 64, 8, 6), Verdict::Skip(refusal::INDEX_TYPE_UINT8_UNOFFERED));
    assert_eq!(r.last_hole(), refusal::INDEX_TYPE_UINT8_UNOFFERED);
    assert_eq!(r.offset2(&index_regs(3), 64, 8, 6), Verdict::Skip(refusal::INDEX_TYPE_UNSUPPORTED));
    for offered in [false, true] {
        let mut r = indexed_rig();
        r.msaa.set(Some(Capabilities { index_uint8: offered, ..Default::default() }));
        for (ty, width, name) in [(0u32, 2u64, "UINT16"), (1, 4, "UINT32")] {
            assert_eq!(r.offset2(&index_regs(ty), 64, 8, 6), Verdict::Done);
            r.close();
            let log = r.take();
            assert!(log.contains(&format!("bind_index cb1 0 {:#x} {name} size {}", 0x1000 + 8 * width, 6 * width)), "{log:#?}");
        }
    }
    let mut r = indexed_rig();
    r.msaa.set(Some(Capabilities { index_uint8: true, ..Default::default() }));
    assert_eq!(r.offset2(&index_regs(2), 64, 8, 6), Verdict::Done);
    r.close();
    let log = r.take();
    assert!(log.contains(&"bind_index cb1 0 0x1008 UINT8_KHR size 6".to_string()), "{log:#?}");
    assert!(log.contains(&"draw_indexed cb1 6".to_string()), "{log:#?}");
    assert!(log.contains(&"use buffer 0x1008+0x6 Read".to_string()), "{log:#?}");
    // The max size check counts 8-bit indices too.
    assert_eq!(r.offset2(&index_regs(2), 64, 60, 6), Verdict::Skip(refusal::INDEX_PAST_MAX_SIZE));
    // The indexed indirect form: the index range is the 64 one-byte elements.
    let mut r = indexed_rig();
    r.msaa.set(Some(Capabilities { index_uint8: true, ..Default::default() }));
    put(&mut r, ARGS_AT + 0x40, &[300, 7, 9, 0, 0]);
    assert_eq!(r.indexed_indirect(&index_regs(2), 0x40), Verdict::Done);
    r.close();
    let log = r.take();
    assert!(log.contains(&"bind_index cb1 0 0x1000 UINT8_KHR size 64".to_string()), "{log:#?}");
    let job = "job Args form=1 count=1 flags=3 src_stride=20 index_elems=64 guest=0x102040 count_src=0x0 dst=700+0x10";
    assert!(log.iter().any(|l| l == job), "{job} in {log:#?}");
}

#[test]
fn an_indexed_indirect_draw_copies_its_records_on_the_device_and_reads_none_of_its_words() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = indexed_rig();
    // count, instances, first index: GPU-driven values the CPU does not read; vertex offset 0; start instance 0.
    put(&mut r, ARGS_AT + 0x40, &[300, 7, 9, 0, 0]);
    assert_eq!(r.indexed_indirect(&index_regs(1), 0x40), Verdict::Done);
    r.close();
    let log = r.take();
    // The draw reads the engine's ring (the fake's buffer 700, records 16 bytes past the count word's place), not the arena.
    assert!(log.contains(&"draw_indexed_indirect cb1 700 0x10 1 20".to_string()), "{log:#?}");
    assert!(log.contains(&"bind_index cb1 0 0x1000 UINT32 size 256".to_string()), "{log:#?}");
    // The args job: the indexed form, no slot for the start instance (flags 3: vertex word and start instance must be 0), the
    // 64 elements of the 32-bit index buffer, the guest address of the record, the ring place.
    let job = "job Args form=1 count=1 flags=3 src_stride=20 index_elems=64 guest=0x102040 count_src=0x0 dst=700+0x10";
    let at = log.iter().position(|l| l == job).unwrap_or_else(|| panic!("{job} in {log:#?}"));
    // Arguments declared as an indirect read, the index range as a read, both before the rendering begins; the job before the draw.
    let begin = log.iter().position(|l| l.starts_with("begin")).unwrap();
    for u in ["use buffer 0x2040+0x14 Indirect", "use buffer 0x1000+0x100 Read"] {
        let at = log.iter().position(|l| l == u).unwrap_or_else(|| panic!("{u} in {log:#?}"));
        assert!(at < begin);
    }
    assert!(at < log.iter().position(|l| l.starts_with("draw_indexed_indirect")).unwrap());
    // No CPU read of any record word.
    assert!(r.arena.reads.borrow().is_empty(), "{:?}", r.arena.reads.borrow());
    assert!(r.holes.0.is_empty());
}

#[test]
fn a_multi_draw_copies_its_count_at_the_packets_stride_into_a_packed_ring_and_reads_no_record() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = indexed_rig();
    assert_eq!(r.multi_indexed(&index_regs(1), 0x40, 0, 3, 20), Verdict::Done);
    r.close();
    let log = r.take();
    assert!(log.contains(&"draw_indexed_indirect cb1 700 0x10 3 20".to_string()), "{log:#?}");
    assert!(log.contains(&"job Args form=1 count=3 flags=3 src_stride=20 index_elems=64 guest=0x102040 count_src=0x0 dst=700+0x10".to_string()), "{log:#?}");
    // The args range is (count - 1) * stride + record.
    assert!(log.contains(&"use buffer 0x2040+0x3c Indirect".to_string()), "{log:#?}");
    // A stride past the record is the packet's stride for the source only: Vulkan is given the packed record size.
    assert_eq!(r.multi_indexed(&index_regs(1), 0x40, 0, 2, 32), Verdict::Done);
    let log = r.take();
    assert!(log.contains(&"draw_indexed_indirect cb1 700 0x60 2 20".to_string()), "{log:#?}");
    assert!(log.iter().any(|l| l.starts_with("job Args form=1 count=2 flags=3 src_stride=32")), "{log:#?}");
    // No records: nothing.
    assert_eq!(r.multi_indexed(&index_regs(1), 0x40, 0, 0, 0), Verdict::Done);
    assert!(r.take().is_empty());
    assert!(r.arena.reads.borrow().is_empty());
}

#[test]
fn a_non_indexed_indirect_draw_has_no_index_buffer_and_a_16_byte_record_and_its_words_are_not_read() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = indexed_rig();
    put(&mut r, ARGS_AT + 0x40, &[300, 7, 0, 0]);
    assert_eq!(r.array_indirect(&regs_with(0x10d0980000), 0x40), Verdict::Done);
    r.close();
    let log = r.take();
    assert!(log.contains(&"draw_indirect cb1 700 0x10 1 16".to_string()), "{log:#?}");
    assert!(log.contains(&"use buffer 0x2040+0x10 Indirect".to_string()), "{log:#?}");
    assert!(log.contains(&"job Args form=0 count=1 flags=3 src_stride=16 index_elems=0 guest=0x102040 count_src=0x0 dst=700+0x10".to_string()), "{log:#?}");
    assert!(!log.iter().any(|l| l.starts_with("bind_index")), "{log:#?}");
    // A start vertex or start instance is the device's to refuse (the args job names it after the fence), not the CPU's.
    put(&mut r, ARGS_AT + 0x40, &[300, 7, 5, 1]);
    assert_eq!(r.array_indirect(&regs_with(0x10d0980000), 0x40), Verdict::Done);
    assert!(r.arena.reads.borrow().is_empty());
}

#[test]
fn the_non_indexed_multi_draw_and_the_count_forms_go_to_vulkans_count_calls() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = regs_with(0x10d0980000);
    let mut r = indexed_rig();
    // DRAW_INDIRECT_MULTI: [offset, start vertex loc, start instance loc, flags, count, count address lo, hi, stride, initiator].
    assert_eq!(r.draw(&regs, op::DRAW_INDIRECT_MULTI, &[0x40, 0, 0, 0, 4, 0, 0, 16, 2], 1, false), Verdict::Done);
    // The count word at ARGS_AT + 0x200 (COUNT_INDIRECT_ENABLE, bit 30): the call is the count form, the job reads the word.
    let pkt = [0x40, 0, 0, 1 << 30, 4, (ARGS_AT + 0x200) as u32, 0, 16, 2];
    assert_eq!(r.draw(&regs, op::DRAW_INDIRECT_MULTI, &pkt, 1, false), Verdict::Done);
    let ireg = index_regs(1);
    let ipkt = [0x40, 0, 0, 1 << 30, 3, (ARGS_AT + 0x200) as u32, 0, 20, 0];
    assert_eq!(r.draw(&ireg, op::DRAW_INDEX_INDIRECT_MULTI, &ipkt, 1, false), Verdict::Done);
    r.close();
    let log = r.take();
    assert!(log.iter().any(|l| l.starts_with("draw_indirect cb1 700 0x10 4 16")), "{log:#?}");
    // The count word is the first 4 bytes of the job's place; the records follow it.
    let count_form = log.iter().find(|l| l.starts_with("draw_indirect_count")).unwrap_or_else(|| panic!("{log:#?}"));
    assert!(count_form.ends_with(" 700 0x70 700 0x60 4 16") || count_form.contains(" 4 16"), "{count_form}");
    assert!(log.iter().any(|l| l.starts_with("draw_indexed_indirect_count cb1 700") && l.ends_with(" 3 20")), "{log:#?}");
    assert!(log.iter().any(|l| l.contains("form=0 count=4 flags=11") && l.contains("count_src=0x")), "{log:#?}");
    assert!(r.arena.reads.borrow().is_empty());
    // The count word is a read the draw declares like its arguments.
    assert!(log.iter().any(|l| l == "use buffer 0x2200+0x4 Indirect"), "{log:#?}");
    // Without drawIndirectCount on the device the count form refuses by name; a count address that is not 4-byte aligned too.
    r.count_feature.set(false);
    assert_eq!(r.draw(&regs, op::DRAW_INDIRECT_MULTI, &pkt, 1, false), Verdict::Skip(refusal::DRAW_INDIRECT_COUNT_UNAVAILABLE));
    r.count_feature.set(true);
    let mut odd = pkt;
    odd[5] |= 2;
    assert_eq!(r.draw(&regs, op::DRAW_INDIRECT_MULTI, &odd, 1, false), Verdict::Skip(refusal::INDIRECT_ARGS_MISALIGNED));
    // Bit 28 of a non-indexed multi packet is reserved (no start index to enable).
    let mut b28 = [0x40, 0, 0, 1 << 28, 4, 0, 0, 16, 2];
    assert_eq!(r.draw(&regs, op::DRAW_INDIRECT_MULTI, &b28, 1, false), Verdict::Skip(refusal::MULTI_RESERVED_BITS));
    b28[3] = 1 << 31;
    assert_eq!(r.draw(&regs, op::DRAW_INDIRECT_MULTI, &b28, 1, false), Verdict::Skip(refusal::MULTI_DRAW_INDEX));
    // A SET_BASE the reader does not decode came since the draw's base was set.
    r.bases_unknown = 1;
    assert_eq!(r.draw(&regs, op::DRAW_INDIRECT, &[0x40, 0, 0, 2], 1, false), Verdict::Skip(refusal::SET_BASE_UNKNOWN));
    r.bases_unknown = 2;
    assert_eq!(r.draw(&regs, op::DRAW_INDIRECT, &[0x40, 0, 0, 2], 1, false), Verdict::Done);
}

#[test]
fn indirect_packets_that_name_registers_or_flags_native_does_not_issue_refuse() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = index_regs(1);
    let mut r = indexed_rig();
    for payload in [[0x40, 1, 0, 0], [0x40, 0x10000, 0, 0], [0x40, 0, 4, 0]] {
        assert_eq!(r.draw(&regs, op::DRAW_INDEX_INDIRECT, &payload, 1, false), Verdict::Skip(refusal::INDIRECT_SGPR_LOCS), "{payload:?}");
    }
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_INDIRECT, &[0x40, 0, 0, 2], 1, false), Verdict::Skip("draw_initiator_unsupported:source_select"));
    assert_eq!(r.draw(&regs, op::DRAW_INDIRECT, &[0x40, 0, 0, 0], 1, false), Verdict::Skip("draw_initiator_unsupported:source_select"));
    for (flags, name) in [
        (1, refusal::INDIRECT_SGPR_LOCS),
        (1 << 28, refusal::INDIRECT_SGPR_LOCS),
        (1 << 31, refusal::MULTI_DRAW_INDEX),
        (1 << 27, refusal::MULTI_USE_VGPRS),
    ] {
        assert_eq!(r.multi_indexed(&regs, 0x40, flags, 3, 20), Verdict::Skip(name), "{flags:#x}");
    }
    // More draws than the device's multi-draw limit, and a stride that is not a multiple of 4 or is under the record.
    assert_eq!(r.multi_indexed(&regs, 0x40, 0, 65, 20), Verdict::Skip(refusal::MULTI_DRAW_INDIRECT_UNAVAILABLE));
    r.indirect.set((1, true));
    assert_eq!(r.multi_indexed(&regs, 0x40, 0, 2, 20), Verdict::Skip(refusal::MULTI_DRAW_INDIRECT_UNAVAILABLE));
    r.indirect.set((64, true));
    assert_eq!(r.multi_indexed(&regs, 0x40, 0, 3, 18), Verdict::Skip(refusal::MULTI_STRIDE));
    assert_eq!(r.multi_indexed(&regs, 0x40, 0, 3, 16), Verdict::Skip(refusal::MULTI_STRIDE));
    // Without drawIndirectFirstInstance a record's start instance would be invalid.
    r.indirect.set((64, false));
    assert_eq!(r.indexed_indirect(&regs, 0x40), Verdict::Skip(refusal::INDIRECT_FIRST_INSTANCE_UNAVAILABLE));
    r.indirect.set((64, true));
    // Index state Vulkan does not express, as for the direct form; 8-bit indices.
    assert_eq!(r.indexed_indirect(&index_regs(2), 0x40), Verdict::Skip(refusal::INDEX_TYPE_UINT8_UNOFFERED));
    assert_eq!(r.indexed_indirect(&index_regs(3), 0x40), Verdict::Skip(refusal::INDEX_TYPE_UNSUPPORTED));
    let mut off = index_regs(1);
    set(&mut off, 0x28408, 1);
    assert_eq!(r.indexed_indirect(&off, 0x40), Verdict::Skip(refusal::INDEX_OFFSET_UNSUPPORTED));
    // No index buffer set, an index range outside the arena, a save hole under the arguments, args outside the arena.
    r.index_count = 0;
    assert_eq!(r.indexed_indirect(&regs, 0x40), Verdict::Skip(refusal::BUFFER_EMPTY));
    r.index_count = 64;
    r.index_base = 0x20_0000;
    assert_eq!(r.indexed_indirect(&regs, 0x40), Verdict::Skip(hole::ARENA_GAP));
    r.index_base = INDEX_AT;
    r.arena.inner.save_holes.push((GuestRange { base: ARGS_AT + 0x40, len: 4 }, "cp_write_not_undone".into()));
    assert_eq!(r.indexed_indirect(&regs, 0x40), Verdict::Skip("cp_write_not_undone"));
    r.arena.inner.save_holes.clear();
    r.draw_indirect_base = 0x20_0000;
    assert_eq!(r.indexed_indirect(&regs, 0x40), Verdict::Skip(hole::ARENA_GAP));
    r.draw_indirect_base = ARGS_AT;
    // Arguments that are not 4-byte aligned on the device.
    assert_eq!(r.indexed_indirect(&regs, 0x42), Verdict::Skip(refusal::INDIRECT_ARGS_MISALIGNED));
    // Nothing of any of these recorded a draw.
    assert!(!r.take().iter().any(|l| l.starts_with("draw_indexed_indirect") || l.starts_with("begin")));
}

#[test]
fn an_indirect_draw_asks_the_store_for_the_form_its_vertex_header_names_and_an_unread_header_refuses_by_its_own_name() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let asked = || ASKED_SLOTS.with(|a| std::mem::take(&mut *a.borrow_mut()));
    let mut r = indexed_rig();
    asked();
    // A slot: the base-instance form with that slot, for both indirect shapes.
    r.instance.set(Instance::Slot(2));
    assert_eq!(r.indexed_indirect(&index_regs(1), 0x40), Verdict::Done);
    assert_eq!(r.array_indirect(&regs_with(0x10d0980000), 0x40), Verdict::Done);
    assert_eq!(asked(), vec![Some(2), Some(2)]);
    // No slot: the plain form.
    r.instance.set(Instance::NoSlot);
    assert_eq!(r.indexed_indirect(&index_regs(1), 0x40), Verdict::Done);
    assert_eq!(asked(), vec![None]);
    // An unread header is refused before the store is asked.
    r.instance.set(Instance::Unread);
    assert_eq!(r.indexed_indirect(&index_regs(1), 0x40), Verdict::Skip(refusal::INSTANCE_SLOT_UNREAD));
    assert!(asked().is_empty());
    // The direct forms ask for the same form: the one form is the base-instance form whenever the header names a slot, and the
    // draw passes its first instance (the register file's 0 for these).
    r.instance.set(Instance::Slot(2));
    assert_eq!(r.offset2(&index_regs(1), 64, 0, 6), Verdict::Done);
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
    assert_eq!(asked(), vec![Some(2), Some(2)]);
    // The refusal carries the draw's screen area.
    assert!(r.holes.0.iter().any(|h| h.name == refusal::INSTANCE_SLOT_UNREAD && h.area.is_some()));
}

#[test]
fn a_start_instance_slot_gets_the_base_instance_form_for_location_0_or_its_own_register_and_a_live_draw_reads_no_record() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = index_regs(1);
    let asked = || ASKED_SLOTS.with(|a| std::mem::take(&mut *a.borrow_mut()));
    // Live context, no slot: drawn, and not one arena read.
    let mut r = indexed_rig();
    r.live = true;
    assert_eq!(r.indexed_indirect(&regs, 0x40), Verdict::Done);
    assert_eq!(r.array_indirect(&regs_with(0x10d0980000), 0x40), Verdict::Done);
    assert!(r.arena.reads.borrow().is_empty(), "{:?}", r.arena.reads.borrow());
    assert!(r.take().iter().any(|l| l.starts_with("draw_indexed_indirect")));
    // A slot, live or in a replay: location 0 and the slot's own register (0x8C + 2) both get the base-instance form
    // with that slot; the record words are read in a replay only.
    for live in [true, false] {
        let mut r = indexed_rig();
        r.live = live;
        r.instance.set(Instance::Slot(2));
        asked();
        assert_eq!(r.draw(&regs, op::DRAW_INDEX_INDIRECT, &[0x40, 0, 0, 0], 1, false), Verdict::Done, "live {live}");
        assert_eq!(r.draw(&regs, op::DRAW_INDEX_INDIRECT, &[0x40, 0, 0x8C + 2, 0], 1, false), Verdict::Done, "live {live}");
        assert_eq!(asked(), vec![Some(2), Some(2)]);
        assert!(r.arena.reads.borrow().is_empty(), "live {live}");
        assert!(r.take().iter().any(|l| l.starts_with("draw_indexed_indirect")));
        // Any other register is not what the slot names; a nonzero base vertex location is as before.
        assert_eq!(r.draw(&regs, op::DRAW_INDEX_INDIRECT, &[0x40, 0, 0x8C + 3, 0], 1, false), Verdict::Skip(refusal::INDIRECT_START_INSTANCE_LOC_MISMATCH));
        assert_eq!(r.draw(&regs, op::DRAW_INDEX_INDIRECT, &[0x40, 0, 0x8C + 32, 0], 1, false), Verdict::Skip(refusal::INDIRECT_SGPR_LOCS));
        assert_eq!(r.draw(&regs, op::DRAW_INDEX_INDIRECT, &[0x40, 1, 0, 0], 1, false), Verdict::Skip(refusal::INDIRECT_SGPR_LOCS));
        assert!(r.holes.0.iter().any(|h| h.name == refusal::INDIRECT_START_INSTANCE_LOC_MISMATCH && h.area.is_some()));
    }
    // A register with no slot to receive it is refused by the same name.
    let mut r = indexed_rig();
    r.instance.set(Instance::NoSlot);
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_INDIRECT, &[0x40, 0, 0x8C + 2, 0], 1, false), Verdict::Skip(refusal::INDIRECT_START_INSTANCE_LOC_MISMATCH));
    // A slotted draw takes a record's start instance (that is the slot's value): its job does not ask for a zero start instance
    // (flags 1: only the vertex word must be 0), and the record is not read on the CPU either way.
    let mut r = indexed_rig();
    r.instance.set(Instance::Slot(2));
    put(&mut r, ARGS_AT + 0x40, &[10, 1, 0, 3, 5]);
    assert_eq!(r.indexed_indirect(&regs, 0x40), Verdict::Done);
    assert!(r.take().iter().any(|l| l.starts_with("job Args form=1 count=1 flags=1 ")));
    assert!(r.arena.reads.borrow().is_empty());
}

#[test]
fn a_skipped_command_that_may_have_written_refuses_the_draws_that_read_its_output() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = index_regs(1);
    // An unknown writer: refuses, naming how many there are.
    let mut r = indexed_rig();
    r.unrun.unknown = 3;
    assert_eq!(r.indexed_indirect(&regs, 0x40), Verdict::SkipDetail(refusal::INDIRECT_ARGS_UNRUN_WRITER, 3));
    assert_eq!(r.array_indirect(&regs_with(0x10d0980000), 0x40), Verdict::SkipDetail(refusal::INDIRECT_ARGS_UNRUN_WRITER, 3));
    // A writer of a known range: only a range that meets the arguments or the index refuses.
    let mut r = indexed_rig();
    r.unrun.ranges.add(ARGS_AT + 0x100, ARGS_AT + 0x200);
    assert_eq!(r.indexed_indirect(&regs, 0x40), Verdict::Done);
    r.unrun.ranges.add(ARGS_AT + 0x48, ARGS_AT + 0x50);
    assert_eq!(r.indexed_indirect(&regs, 0x40), Verdict::SkipDetail(refusal::INDIRECT_ARGS_UNRUN_WRITER, 0));
    let mut r = indexed_rig();
    r.unrun.ranges.add(INDEX_AT + 0x20, INDEX_AT + 0x24);
    assert_eq!(r.indexed_indirect(&regs, 0x40), Verdict::SkipDetail(refusal::INDEX_UNRUN_WRITER, 0));
    // The non-indexed form has no index range to name.
    assert_eq!(r.array_indirect(&regs_with(0x10d0980000), 0x40), Verdict::Done);
}

/// A T# of a 64x32 RGBA8 2D surface in the 64 KiB S swizzle mode at `base` (64 KiB of memory).
fn good_t(base: u64) -> [u32; 8] {
    let dst = 4 | (5 << 3) | (6 << 6) | (7 << 9);
    [(base >> 8) as u32, (56 << 20) | (3 << 30) | (base >> 40) as u32, 15 | (31 << 14) | (1 << 31), dst | (9 << 20) | (9 << 28), 0, 0, 0, 0]
}

/// The draw as `indexed_rig` scripts it (a vertex buffer at 0x10_0100, 64 bytes), with `setup` run on the book first.
fn auto_log(setup: impl FnOnce(&mut Unrun)) -> (Verdict, Vec<String>) {
    let mut r = indexed_rig();
    setup(&mut r.unrun);
    let v = r.auto(&regs_with(0x10d0980000));
    r.close();
    (v, r.take())
}

#[test]
fn a_vertex_buffer_read_after_a_skipped_writer_of_its_range_is_refused() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let none = auto_log(|_| {});
    assert_eq!(none.0, Verdict::Done);
    // Where it must change nothing: a skipped writer of a range the draw reads nothing of (the buffer is 0x10_0100..0x10_0140).
    for far in [GuestRange { base: 0x10_0140, len: 0x100 }, GuestRange { base: 0x10_00C0, len: 0x40 }, GuestRange { base: 0x10_3000, len: 0x80 }] {
        assert_eq!(auto_log(|u| u.note(far)), none, "{far:?}");
    }
    // Where it must change: a range that meets the buffer, by one byte at either end, and image memory over it.
    for near in [GuestRange { base: 0x10_013F, len: 0x10 }, GuestRange { base: 0x10_00F0, len: 0x11 }, GuestRange { base: 0x10_0000, len: 0x4000 }] {
        let (v, log) = auto_log(|u| u.note(near));
        assert_eq!(v, Verdict::Skip(refusal::UNRUN_WRITER_READ), "{near:?}");
        assert!(!log.iter().any(|l| l.starts_with("draw ")), "nothing is drawn: {log:#?}");
    }
    assert_eq!(auto_log(|u| u.note_image(GuestRange { base: 0x10_0120, len: 8 })).0, Verdict::Skip(refusal::UNRUN_WRITER_READ));
    // A buffer the stage's code does not read (a store only) is not a read.
    let mut r = indexed_rig();
    let (mut vs, ps, named) = textured(0x1000, 0x10_0100);
    vs.written = vec![true];
    vs.read = vec![false];
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    r.store = Store(Ok(program(named, true)));
    r.unrun.note(GuestRange { base: 0x10_0100, len: 0x40 });
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
}

#[test]
fn the_memory_a_stage_was_prepared_from_is_checked_against_the_ranges_skipped_writers_noted() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    // The stage read its descriptor words at 0x10_0200..0x10_0210 and a constant at 0x10_0300..0x10_0304 (not the buffer
    // it binds, which sits at 0x10_0100..0x10_0140).
    let go = |stage: usize, note: Option<GuestRange>| {
        let mut r = indexed_rig();
        let (mut vs, mut ps, named) = textured(0x1000, 0x10_0100);
        let reads = vec![(0x10_0200u64, 16u64), (0x10_0300, 4)];
        if stage == 0 {
            vs.reads = reads;
        } else if let Some(p) = ps.as_mut() {
            p.reads = reads;
        }
        *r.script.borrow_mut() = Some(Ok((vs, ps)));
        r.store = Store(Ok(program(named, true)));
        if let Some(n) = note {
            r.unrun.note(n);
        }
        r.auto(&regs_with(0x10d0980000))
    };
    for stage in [0, 1] {
        assert_eq!(go(stage, None), Verdict::Done);
        // Where it must change nothing: ranges beside the words, by one byte either side.
        for far in [GuestRange { base: 0x10_0210, len: 0x40 }, GuestRange { base: 0x10_01F0, len: 0x10 }, GuestRange { base: 0x10_0304, len: 4 }] {
            assert_eq!(go(stage, Some(far)), Verdict::Done, "{far:?}");
        }
        // Where it must change: one byte of the descriptor words, one byte of the constant.
        for near in [GuestRange { base: 0x10_020F, len: 1 }, GuestRange { base: 0x10_01F0, len: 0x11 }, GuestRange { base: 0x10_0303, len: 4 }] {
            assert_eq!(go(stage, Some(near)), Verdict::Skip(refusal::UNRUN_WRITER_READ), "stage {stage} {near:?}");
        }
    }
}

#[test]
fn an_unknown_writer_refuses_every_draw_after_it_and_the_refusal_keeps_the_names_before_it() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let (v, log) = auto_log(|u| u.raise("test"));
    assert_eq!(v, Verdict::Skip(refusal::UNRUN_WRITER_READ));
    assert!(!log.iter().any(|l| l.starts_with("draw ")), "{log:#?}");
    // A refusal the draw has of its own comes first: a store miss stays a store miss.
    let mut r = indexed_rig();
    r.unrun.raise("test");
    r.store = Store(Err(hole::STORE_MISS));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(hole::STORE_MISS));
    // The direct indexed draw too: the index range is checked, and an unknown reaches it.
    let mut r = indexed_rig();
    r.unrun.note(GuestRange { base: INDEX_AT + 4, len: 4 });
    assert_eq!(r.offset2(&index_regs(1), 64, 0, 6), Verdict::Skip(refusal::UNRUN_WRITER_READ));
    // 6 indices of 4 bytes from the offset 0: 0x10_1000..0x10_1018; a range just past is not read.
    let mut r = indexed_rig();
    r.unrun.note(GuestRange { base: INDEX_AT + 0x18, len: 4 });
    assert_eq!(r.offset2(&index_regs(1), 64, 0, 6), Verdict::Done);
    let mut r = indexed_rig();
    r.unrun.raise("test");
    assert_eq!(r.offset2(&index_regs(1), 64, 0, 6), Verdict::Skip(refusal::UNRUN_WRITER_READ));
}

#[test]
fn a_live_context_keeps_no_book_and_a_draw_after_a_skipped_writer_is_not_checked() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = index_regs(1);
    // The replay's answers, on the same book: an unknown writer refuses the direct draw and the indirect draw's arguments.
    let mut r = indexed_rig();
    r.unrun.raise("test");
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(refusal::UNRUN_WRITER_READ));
    assert_eq!(r.indexed_indirect(&regs, 0x40), Verdict::SkipDetail(refusal::INDIRECT_ARGS_UNRUN_WRITER, 1));
    // The live context over the same book: nothing is looked at, so both draws run.
    let mut r = indexed_rig();
    r.live = true;
    r.unrun.raise("test");
    r.unrun.note(GuestRange { base: 0x10_0100, len: 0x40 });
    r.unrun.ranges.add(ARGS_AT, ARGS_AT + 0x100);
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
    assert_eq!(r.indexed_indirect(&regs, 0x40), Verdict::Done);
    // A draw skipped through the live context adds nothing to the book.
    let mut r = indexed_rig();
    r.live = true;
    r.store = Store(Err(hole::STORE_MISS));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(hole::STORE_MISS));
    assert_eq!((r.unrun.unknown, r.unrun.ranges.len(), r.unrun.images.len()), (0, 0, 0));
}

#[test]
fn a_texture_over_memory_a_skipped_buffer_write_covers_is_refused_as_read_before_write() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = 0x20_0000u64;
    let go = |setup: &dyn Fn(&mut Unrun)| {
        let mut r = indexed_rig();
        let (vs, mut ps, named) = textured(0x1000, 0x10_0100);
        if let Some(Resolved::Image(t)) = ps.as_mut().map(|p| &mut p.resources[0]) {
            *t = Tsharp::decode(&good_t(base));
        }
        *r.script.borrow_mut() = Some(Ok((vs, ps)));
        r.store = Store(Ok(program(named, true)));
        setup(&mut r.unrun);
        r.auto(&regs_with(0x10d0980000))
    };
    assert_eq!(go(&|_| {}), Verdict::Done);
    // The texture is 64 KiB at `base`: a buffer write inside it refuses, one beside it does not.
    assert_eq!(go(&|u| u.note(GuestRange { base: base + 0xFFFC, len: 8 })), Verdict::Skip(hole::READ_BEFORE_WRITE));
    assert_eq!(go(&|u| u.note(GuestRange { base: base + 0x1_0000, len: 8 })), Verdict::Done);
    assert_eq!(go(&|u| u.note(GuestRange { base: base - 8, len: 8 })), Verdict::Done);
    // An image a skipped command would have written is the image store's (by base), not this check's.
    assert_eq!(go(&|u| u.note_image(GuestRange { base, len: 0x1_0000 })), Verdict::Done);
}

#[test]
fn a_texture_of_unproven_contents_is_refused_and_its_target_becomes_unrun() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let (base, target) = (0x20_0000u64, 0x10d0980000u64);
    let go = |unproven: Vec<(u64, &'static str)>| {
        let mut r = indexed_rig();
        let (vs, mut ps, named) = textured(0x1000, 0x10_0100);
        if let Some(Resolved::Image(t)) = ps.as_mut().map(|p| &mut p.resources[0]) {
            *t = Tsharp::decode(&good_t(base));
        }
        *r.script.borrow_mut() = Some(Ok((vs, ps)));
        r.store = Store(Ok(program(named, true)));
        r.imgs.unproven = unproven;
        let v = r.auto(&regs_with(target));
        (v, r)
    };
    // Where it matters: the sampled image holds the hole pattern or was only written by skipped commands. The reader
    // is refused by the store's name, nothing is recorded, and its target is named refused and goes on the book
    // (the reader's own readers are refused in turn).
    for name in [hole::READ_BEFORE_WRITE, hole::IMAGE_CONTENTS_UNPROVEN] {
        let (v, mut r) = go(vec![(base, name)]);
        assert_eq!(v, Verdict::Skip(name));
        assert_eq!(r.imgs.writes, [("refused", target)]);
        assert!(r.unrun.images.overlaps(target, target + 1));
        assert_eq!(count(&r.take(), "draw "), 0);
    }
    // Where it must change nothing: an image the store proves (written by a draw that ran, or saved) is read, and
    // another image's contents being unproven does not matter.
    let (v, r) = go(vec![]);
    assert_eq!(v, Verdict::Done);
    assert!(r.unrun.images.overlaps(target, target + 1) == false);
    let (v, _) = go(vec![(base + 0x10_0000, hole::READ_BEFORE_WRITE)]);
    assert_eq!(v, Verdict::Done);
}

#[test]
fn a_skipped_draw_notes_the_ranges_it_would_have_written() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = regs_with(0x10d0980000);
    // A stage that stores to its buffer: the V# range goes on the book, nothing is unknown.
    let mut r = indexed_rig();
    r.store = Store(Err(hole::STORE_MISS));
    let (mut vs, ps, _) = textured(0x1000, 0x10_0100);
    vs.written = vec![true];
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    assert_eq!(r.auto(&regs), Verdict::Skip(hole::STORE_MISS));
    assert_eq!(r.unrun.unknown, 0, "{:?}", r.unrun.why);
    assert!(r.unrun.ranges.overlaps(0x10_0100, 0x10_0140) && !r.unrun.ranges.overlaps(0x10_0140, 0x10_0200) && !r.unrun.ranges.overlaps(0x10_0000, 0x10_0100));
    // Its target: named to the image store, and its memory (3840x2160 RG16F, mode 27) is on the book as an image range.
    assert_eq!(r.imgs.writes, [("refused", 0x10d0980000)]);
    assert!(r.unrun.images.overlaps(0x10d0980000, 0x10d0980001));
    assert!(r.unrun.images.overlaps(0x10d0980000 + 3840 * 2160 * 4 - 1, 0x10d0980000 + 3840 * 2160 * 4));
    assert!(!r.unrun.images.overlaps(0x10d0980000 - 1, 0x10d0980000));
    // The same draw refused before its stages were looked at (a draw form not drawn) is noted from the stages all the same.
    let mut r = indexed_rig();
    let (mut vs, ps, _) = textured(0x1000, 0x10_0100);
    vs.written = vec![true];
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_2, &[3, 0], 1, false), Verdict::SkipDetail(refusal::DRAW_OPCODE_UNSUPPORTED, op::DRAW_INDEX_2));
    assert_eq!(r.unrun.unknown, 0);
    assert!(r.unrun.ranges.overlaps(0x10_0100, 0x10_0140));
    // A stage that stores to a storage image: the image is named, its extent (64 KiB) is on the book.
    let mut r = indexed_rig();
    r.store = Store(Err(hole::STORE_MISS));
    let (mut vs, ps, _) = textured(0x1000, 0x10_0100);
    vs.resources.push(Resolved::Image(Tsharp::decode(&good_t(0x30_0000))));
    vs.written = vec![false, true];
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    assert_eq!(r.auto(&regs), Verdict::Skip(hole::STORE_MISS));
    assert_eq!(r.unrun.unknown, 0, "{:?}", r.unrun.why);
    assert!(r.imgs.writes.contains(&("refused", 0x30_0000)));
    assert!(r.unrun.images.overlaps(0x30_0000, 0x31_0000) && !r.unrun.images.overlaps(0x31_0000, 0x32_0000));
    // A draw that goes through notes nothing, and a skipped draw whose stages write nothing notes only its targets.
    let mut r = indexed_rig();
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert_eq!(r.offset2(&index_regs(1), 64, 0, 6), Verdict::Done);
    assert_eq!((r.unrun.unknown, r.unrun.ranges.len(), r.unrun.images.len()), (0, 0, 0));
    r.store = Store(Err(hole::STORE_MISS));
    r.auto(&regs);
    assert_eq!((r.unrun.unknown, r.unrun.ranges.len(), r.unrun.images.len()), (0, 0, 1));
}

#[test]
fn a_skipped_draw_whose_writes_cannot_be_bounded_raises_unknown_once_with_its_cause() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = regs_with(0x10d0980000);
    // Stages that do not prepare.
    let mut r = indexed_rig();
    *r.script.borrow_mut() = Some(Err(refusal::STAGE_PREPARE_FAILED));
    r.auto(&regs);
    assert_eq!((r.unrun.unknown, r.unrun.why.get("draw_stages_unprepared")), (1, Some(&1)));
    // A pointer store and an unbounded buffer are two things about one draw: one unknown.
    let mut r = indexed_rig();
    r.store = Store(Err(hole::STORE_MISS));
    let (mut vs, ps, _) = textured(0x1000, 0x10_0100);
    vs.resources = vec![Resolved::Global(0x10_0000, None), Resolved::Buffer(Vsharp { base: 0x10_0200, stride: 0, num_records: 0, dst_sel: 0, format: 0, add_tid: false, deferred: 0, oob_select: 3, raw: [0; 4] })];
    vs.written = vec![true, true];
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    r.auto(&regs);
    assert_eq!(r.unrun.unknown, 1);
    assert_eq!(r.unrun.why.get("stage_store_pointer"), Some(&1));
    // A target whose layout is not modelled (an unmapped swizzle mode) is unknown by the layout's own name.
    let mut r = indexed_rig();
    r.store = Store(Err(hole::STORE_MISS));
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x28EE0, 3 << 14);
    r.auto(&regs);
    assert_eq!(r.unrun.unknown, 1, "{:?}", r.unrun.why);
    // A draw nothing of which is inside the scissor still runs its vertex stage's stores (owner G487: it is never skipped for a proof it lacks):
    // it is recorded with the rasterizer discarded, so the stores run on the game GPU and are not booked as unrun or unknown.
    let mut r = indexed_rig();
    let (mut vs, ps, named) = textured(0x1000, 0x10_0100);
    vs.written = vec![true];
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    r.store = Store(Ok(program(named, true)));
    let mut empty = regs_with(0x10d0980000);
    set(&mut empty, 0x28204, (10 << 16) | 5000);
    set(&mut empty, 0x28208, (20 << 16) | 6000);
    assert_eq!(r.auto(&empty), Verdict::Done);
    let log = r.take();
    assert_eq!(count(&log, "draw "), 1, "the draw is recorded: {log:#?}");
    assert!(!r.unrun.ranges.overlaps(0x10_0100, 0x10_0140), "its stores run, they are not an unrun range: {log:#?}");
    assert_eq!(r.unrun.unknown, 0, "{:?}", r.unrun.why);
}

#[test]
fn words_a_shader_wrote_are_drawn_without_a_note_because_the_device_checks_them() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = index_regs(1);
    // The arguments a shader of the frame wrote: the same job, no CPU read, no hole named with the draw.
    let mut r = indexed_rig();
    r.arena.gpu_written.push(GuestRange { base: ARGS_AT, len: 0x1000 });
    assert_eq!(r.indexed_indirect(&regs, 0x40), Verdict::Done);
    assert!(r.holes.0.is_empty(), "{:?}", r.holes.0);
    assert!(r.arena.reads.borrow().is_empty());
    r.close();
    assert!(r.take().contains(&"draw_indexed_indirect cb1 700 0x10 1 20".to_string()));
}

#[test]
fn indirect_draws_whose_ranges_need_no_barrier_share_one_rendering_instance() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = index_regs(1);
    for (barrier, begins) in [(false, 1), (true, 2)] {
        let mut r = indexed_rig();
        // The args jobs join the open batch (no dispatch of their own, so they may be recorded inside the instance).
        r.joins.set(true);
        r.barrier.set(barrier);
        assert_eq!(r.indexed_indirect(&regs, 0x40), Verdict::Done);
        // Other arguments: a new range the instance has not declared.
        assert_eq!(r.indexed_indirect(&regs, 0x80), Verdict::Done);
        // The same arguments again: already declared, whatever the recorder says.
        assert_eq!(r.indexed_indirect(&regs, 0x80), Verdict::Done);
        r.close();
        let log = r.take();
        assert_eq!((count(&log, "begin"), count(&log, "draw_indexed_indirect")), (begins, 3), "barrier {barrier}: {log:#?}");
        if !barrier {
            // The second draw's arguments were declared inside the open instance, after its begin.
            let begin = log.iter().position(|l| l.starts_with("begin")).unwrap();
            let used = log.iter().position(|l| l == "use buffer 0x2080+0x14 Indirect").unwrap();
            assert!(begin < used, "{log:#?}");
            assert_eq!(count(&log, "use buffer 0x2080"), 1, "{log:#?}");
        }
    }
}

#[test]
fn viewport_reads_the_transform_register_not_the_restart_index() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    // PA_CL_VTE_CNTL 0x28818 decides; 0x2840C (the reset index) does not.
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x2840C, 0xFFFF_FFFF);
    assert!(state(&regs, 1).is_ok());
    set(&mut regs, 0x28818, 0x43F);
    assert!(state(&regs, 1).is_ok());
    set(&mut regs, 0x28818, 0x100);
    set(&mut regs, 0x2840C, 0x3F);
    // VTX_XY_FMT is the vertex form's window-space position since covpa2v2 (ddf10eaac): the draw asks the device for ClipDistance, which the
    // test's empty report lacks. The register decides it whatever the reset index holds.
    assert_eq!(state(&regs, 1).err(), Some(crate::gpu::native_frame::pastate::form_refusal::DEVICE_CLIP));
    set(&mut regs, 0x2840C, 0);
    assert_eq!(state(&regs, 1).err(), Some(crate::gpu::native_frame::pastate::form_refusal::DEVICE_CLIP));
}

#[test]
fn the_instance_slot_is_the_header_modifiers_when_it_names_one() {
    use std::collections::HashMap;
    // A relocated vertex header at h: kind 2, specials 0x30 bytes at h + 0x60 (an absolute pointer at +0x28).
    let h = 0x7000_0000u64;
    let build = |modifier: u64, pointer: u64, word8: u32, kind: u8| {
        let mut m: HashMap<u64, u32> = HashMap::new();
        m.insert(h + 0x40, 0x100);
        m.insert(h + 0x58, 0x30 | (u32::from(kind) << 16));
        m.insert(h + 0x28, pointer as u32);
        m.insert(h + 0x2c, (pointer >> 32) as u32);
        m.insert(h + 0x60 + 8, word8);
        m.insert(h + 0x60 + 0x18, modifier as u32);
        m.insert(h + 0x60 + 0x1c, (modifier >> 32) as u32);
        m
    };
    let decode = |m: HashMap<u64, u32>, kind: u8| instance_of_header(h, kind, &|a| m.get(&a).copied());
    // modifier & 0x14 == 4: the slot is bits 23:19.
    assert_eq!(decode(build(0x0040_0100 | 4, h + 0x60, 0x2d5, 2), 2), Instance::Slot(8));
    assert_eq!(decode(build(0x0010_0000 | 4, h + 0x60, 0x2d5, 2), 2), Instance::Slot(2));
    // The same through a relative pointer (the header as registered, before the save relocated it).
    assert_eq!(decode(build(0x0010_0000 | 4, 0x38, 0x2d5, 2), 2), Instance::Slot(2));
    // No slot named: the stage reads none.
    assert_eq!(decode(build(0x0010_0000, h + 0x60, 0x2d5, 2), 2), Instance::NoSlot);
    assert_eq!(decode(build(0x14, h + 0x60, 0x2d5, 2), 2), Instance::NoSlot);
    // Anything the decode cannot prove is unread: another kind, a specials word that is not the title's, a pointer
    // outside the header, a missing word.
    assert_eq!(decode(build(4, h + 0x60, 0x2d5, 1), 1), Instance::Unread);
    assert_eq!(decode(build(4, h + 0x60, 0x2d6, 2), 2), Instance::Unread);
    assert_eq!(decode(build(4, h + 0x200, 0x2d5, 2), 2), Instance::Unread);
    assert_eq!(decode(build(4, 0, 0x2d5, 2), 2), Instance::Unread);
    let mut m = build(4, h + 0x60, 0x2d5, 2);
    m.remove(&(h + 0x60 + 0x1c));
    assert_eq!(decode(m, 2), Instance::Unread);
}

#[allow(dead_code)]
fn _uses(_: &dyn HoleSink, _: &dyn Fn(&str) -> &'static str) {
    let _ = cs_refusal::STORE_MISS;
}

// ---------------------------------------------------------------------------------------------
// Frame-start holes of a target: named when a draw reads the target's old contents
// ---------------------------------------------------------------------------------------------

/// Colour 0 blends with the usual alpha equation.
fn blend_on(r: &mut Regs) {
    // COLOR_SRCBLEND 4 (src alpha), COLOR_COMB_FCN 0 (add), COLOR_DESTBLEND 5 (one minus src alpha); bit 30 enables.
    set(r, 0x28780, 4 | (5 << 8) | (1 << 30));
}

fn start_names(r: &Rig, base: u64) -> Vec<String> {
    r.holes.0.iter().filter(|h| h.addr == base && h.at.is_none()).map(|h| h.name.clone()).collect()
}

#[test]
fn a_blending_draw_names_the_start_holes_of_its_target_and_is_refused() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = 0x10d0980000;
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(base, "read_before_write"), (base, "target_dcc")];
    let mut regs = regs_with(base);
    blend_on(&mut regs);
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
    // Each start hole is named with the surface's whole area, and the draw's own hole is there too.
    assert_eq!(start_names(&r, base), ["read_before_write", "target_dcc"]);
    assert!(r.holes.0.iter().any(|h| h.name == refusal::COLOR_LOAD_UNPROVEN && h.at.is_some()));
    assert_eq!(r.holes.0.iter().find(|h| h.name == "target_dcc").unwrap().area, Some(Area { surface: base, x: 0, y: 0, w: 3840, h: 2160 }));
    // Nothing was recorded for it, and the target is named as a refused write.
    assert_eq!(r.imgs.writes, [("refused", base)]);
    assert_eq!(count(&r.take(), "draw "), 0);
}

#[test]
fn colorload_deferred_opening_needs_both_stage_proofs_and_all_bound_inputs() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    struct Late {
        stages: FakeStages,
        requests: Rc<Cell<u32>>,
        evidence: Option<(StageCover, StageCover)>,
    }
    impl Stages for Late {
        fn prepare(&mut self, regs: &Regs, mem: &StageMem<'_>) -> Result<StagePair, &'static str> {
            let mut pair = self.stages.prepare(regs, mem)?;
            let ps = pair.pixel.as_mut().unwrap();
            self.evidence = Some((std::mem::take(&mut pair.vertex.cover), std::mem::take(&mut ps.cover)));
            Ok(pair)
        }
        fn color_opening_cover(&mut self, _: &StagePair) -> Option<(StageCover, StageCover)> {
            self.requests.set(self.requests.get() + 1);
            self.evidence.clone()
        }
    }
    let base = 0x10d0980000;
    for live in [true, false] {
        for case in ["whole", "blend", "partial", "geometry", "export", "input", "unavailable",
            "fetched", "fetched_offset", "fetched_partial", "fetched_unbound"] {
            if !live && case == "fetched_unbound" {
                continue;
            }
            let mut r = rig();
            r.live = live;
            let mut regs = regs_with(base);
            let bound = if case == "fetched_unbound" { 0x10_0400 } else { 0x10_0100 };
            let (mut vs, mut ps, named) = textured(0x1000, bound);
            match case {
                "fetched" | "fetched_offset" | "fetched_partial" | "fetched_unbound" => {
                    let positions = if case == "fetched_partial" {
                        [-1.0f32, -1.0, 0.0, 0.0, -1.0, 0.0, -1.0, 0.0, 0.0]
                    } else {
                        [-1.0f32, -1.0, 0.0, 3.0, -1.0, 0.0, -1.0, 3.0, 0.0]
                    };
                    let first = if case == "fetched_offset" { 3 } else { 0 };
                    // The position V# in s[8:11] supplies six 32_32_32_FLOAT records.
                    if live {
                        r.live_book = Some(seam::LiveBook::default());
                    }
                    let descriptor = [0x10_0100, 12 << 16, 6, 4 | 5 << 3 | 6 << 6 | 74 << 12];
                    regs.set(Space::Sh, 0x8b, 4 << 1); // SPI_SHADER_PGM_RSRC2_GS.USER_SGPR
                    for (word, data) in descriptor.into_iter().enumerate() {
                        regs.set(Space::Sh, 0x8c + word as u32, data);
                    }
                    regs.set(Space::Uc, GE_INDX_OFFSET_INDEX, first);
                    let address = 0x100 + first as usize * 12;
                    for (i, position) in positions.into_iter().enumerate() {
                        let word = address + i * 4;
                        r.arena.inner.bytes[word..word + 4].copy_from_slice(&position.to_le_bytes());
                    }
                    let mut placed = descriptor;
                    placed[0] = bound as u32;
                    vs.resources[0] = Resolved::Buffer(Vsharp::decode(&placed));
                    vs.cover = StageCover::Vertex(Ok(Arc::new(coverproof::tests::fetch_vs())));
                }
                "blend" => blend_on(&mut regs),
                "partial" => set(&mut regs, 0x28238, 1),
                "geometry" => vs.cover = StageCover::Vertex(Err(coverproof::name::VS_LOAD)),
                "export" => ps.as_mut().unwrap().cover = StageCover::Pixel(Err(coverproof::name::PS_EXEC)),
                "input" => r.imgs.fail_texture = Some("texture_unmapped"),
                "unavailable" => {
                    vs.cover = StageCover::Deferred;
                    ps.as_mut().unwrap().cover = StageCover::Deferred;
                }
                _ => {}
            }
            *r.script.borrow_mut() = Some(Ok((vs, ps)));
            r.store = Store(Ok(program(named, true)));
            let requests = Rc::new(Cell::new(0));
            r.lane.stages = Box::new(Late {
                stages: FakeStages(r.script.clone(), Rc::new(Cell::new(Instance::NoSlot))),
                requests: requests.clone(), evidence: None,
            });
            r.imgs.start = vec![(base, hole::READ_BEFORE_WRITE)];
            let verdict = r.auto(&regs);
            let want = match case {
                "whole" | "fetched" | "fetched_offset" => Verdict::Done,
                "input" => Verdict::Skip("texture_unmapped"),
                _ => Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN),
            };
            assert_eq!(verdict, want, "live={live}, {case}");
            if case.starts_with("fetched") {
                let first = if case == "fetched_offset" { 3 * 12 } else { 0 };
                let read = GuestRange { base: 0x10_0100 + first, len: 12 };
                assert_eq!(r.arena.reads.borrow().contains(&read), case != "fetched_unbound");
            }
            assert_eq!(requests.get(), u32::from(!matches!(case, "input" | "blend" | "partial")), "live={live}, {case}");
            if want == Verdict::Done {
                assert_eq!(r.passes.borrow()[0].colors[0].unwrap().1, ColorLoad::DontCare);
                r.close();
                r.seq += 1;
                blend_on(&mut regs);
                assert_eq!(r.auto(&regs), Verdict::Done);
                assert_eq!(r.passes.borrow()[1].colors[0].unwrap().1, ColorLoad::Load);
                assert_eq!(requests.get(), 1, "the later blend needs the recorded pixels");
            } else {
                assert!(r.passes.borrow().is_empty(), "live={live}, {case}");
            }
        }
    }
}

#[test]
fn full_and_partial_channel_masks_require_initial_contents() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = 0x10d0980000;
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(base, "read_before_write")];
    // The fullscreen triangle has every channel enabled and nothing that keeps an old byte: since fixm6a1 (6c4af6e48, `color_cover`) it overwrites
    // its whole target, so the pass opens DONT_CARE (Vulkan Render Pass, Load Operations) and names no hole. The partial mask below still LOADs.
    assert_eq!(r.auto(&regs_with(base)), Verdict::Done);
    assert_eq!(r.passes.borrow()[0].colors[0].unwrap().1, ColorLoad::DontCare);
    assert!(r.holes.0.is_empty());
    // Only red written: green keeps the old value, which is read.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(base, "read_before_write")];
    let mut regs = regs_with(base);
    set(&mut regs, 0x28238, 0x1);
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
    assert_eq!(start_names(&r, base), ["read_before_write"]);
    // A target with no start holes (proven contents): a reading draw is not refused.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let mut regs = regs_with(base);
    blend_on(&mut regs);
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert!(r.holes.0.is_empty());
}

#[test]
fn a_partial_draw_preserves_the_initial_color_for_the_next_draw() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = 0x10d0980000;
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(base, "read_before_write")];
    r.imgs.initialize_color(base, 0, None);
    assert_eq!(r.auto(&regs_with(base)), Verdict::Done);
    let mut regs = regs_with(base);
    blend_on(&mut regs);
    set(&mut regs, 0x28204, (50 << 16) | 100);
    set(&mut regs, 0x28208, (90 << 16) | 300);
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert!(r.holes.0.is_empty());
    // Another slice of the surface (the view word differs) was not overwritten: refused.
    let mut regs = regs_with(base);
    blend_on(&mut regs);
    set(&mut regs, 0x28C6C, 1 << 13 | 1);
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
}

#[test]
fn covpairs_layered_blend_requires_prior_validity_on_each_rendering_layer() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = 0x10d0980000;
    let mut plain = regs_with(base);
    set(&mut plain, 0x28C6C, (3 << 13) | 1);
    blend_on(&mut plain);
    let mut layered = plain.clone();
    set(&mut layered, 0x2881C, 1 << 21 | 1 << 18);
    for missing in [None, Some(1), Some(2), Some(3)] {
        let mut r = rig();
        script_textured(&mut r, 0x1000, 0x10_0100);
        r.imgs.start = vec![(base, hole::IMAGE_CONTENTS_UNPROVEN)];
        for layer in (1..=3).filter(|&layer| Some(layer) != missing) {
            r.imgs.initialize_color(base, layer, None);
        }
        if missing != Some(1) {
            assert_eq!(r.auto(&plain), Verdict::Done, "one-layer pass reads only the view's first slice");
        }
        let expected = if missing.is_none() { Verdict::Done } else { Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN) };
        assert_eq!(r.auto(&layered), expected, "missing layer: {missing:?}");
    }
}

#[test]
fn covpairs_a_full_scissor_with_failed_geometry_cannot_prove_a_blend() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = 0x10d0980000;
    let mut r = rig();
    let (mut vs, ps, named) = textured(0x1000, 0x10_0100);
    vs.cover = StageCover::Vertex(Err(coverproof::name::VS_LOAD));
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    r.store = Store(Ok(program(named, true)));
    r.imgs.start = vec![(base, hole::IMAGE_CONTENTS_UNPROVEN)];
    assert_eq!(r.auto(&regs_with(base)), Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
    assert!(proved_covers(&r, base).is_empty());
    assert!(r.passes.borrow().is_empty());
    let mut regs = regs_with(base);
    blend_on(&mut regs);
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
    assert_eq!(start_names(&r, base), [hole::IMAGE_CONTENTS_UNPROVEN]);
}

fn covpairs_scissor(regs: &mut Regs, (x0, y0, x1, y1): (u32, u32, u32, u32)) {
    set(regs, 0x28204, y0 << 16 | x0);
    set(regs, 0x28208, y1 << 16 | x1);
}

#[test]
fn two_initialized_halves_make_the_whole_for_a_blend_and_a_sampled_read() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = 0x10d0980000;
    for (right, full) in [(Some((1920, 0, 3840, 2160)), true), (Some((1920, 0, 3840, 2159)), false), (None, false)] {
        let mut r = rig();
        script_textured(&mut r, 0x1000, 0x10_0100);
        r.imgs.start = vec![(base, hole::IMAGE_CONTENTS_UNPROVEN)];
        r.imgs.initialize_color(base, 0, Some((0, 0, 1920, 2160)));
        let mut left = regs_with(base);
        covpairs_scissor(&mut left, (0, 0, 1920, 2160));
        assert_eq!(r.auto(&left), Verdict::Done);
        assert_eq!(r.auto(&left), Verdict::Done, "a duplicate does not add area");
        let mut inside = regs_with(base);
        blend_on(&mut inside);
        covpairs_scissor(&mut inside, (100, 100, 200, 200));
        assert_eq!(r.auto(&inside), Verdict::Done, "a blend inside the proved half can read it");
        if let Some(rect) = right {
            r.imgs.initialize_color(base, 0, Some(rect));
        }
        script_textured(&mut r, (base >> 8) as u32, 0x10_0100);
        // The reader writes a distinct, properly aligned backing image.
        assert_eq!(r.auto(&regs_with(base + 0x0400_0000)), if full { Verdict::Done } else { Verdict::Skip(hole::IMAGE_CONTENTS_UNPROVEN) });
        script_textured(&mut r, 0x1000, 0x10_0100);
        let mut blend = regs_with(base);
        blend_on(&mut blend);
        assert_eq!(r.auto(&blend), if full { Verdict::Done } else { Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN) });
        assert_eq!(start_names(&r, base).contains(&hole::IMAGE_CONTENTS_UNPROVEN.to_owned()), !full);
    }
}

#[test]
fn covpairs_one_disabled_sample_or_missing_export_leaves_the_alias_unproved() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    use super::super::images::Must;
    let base = 0x10d0980000;
    for (fixed_mask, ps_mask, exports) in [(false, false, true), (true, true, true), (true, false, false)] {
        let mut r = rig();
        r.imgs.start = vec![(base, hole::IMAGE_CONTENTS_UNPROVEN)];
        script_textured(&mut r, 0x1000, 0x10_0100);
        r.imgs.initialize_color(base, 0, Some((0, 0, 1920, 2160)));
        let mut left = regs_with(base);
        covpairs_scissor(&mut left, (0, 0, 1920, 2160));
        assert_eq!(r.auto(&left), Verdict::Done);
        // The first accepted draw proved the left half. No disabled or
        // non-exporting right-hand draw may turn it into a full image.
        let left_only = [((0, 1), Must::Rect { rect: (0, 0, 1920, 2160), extent: (3840, 2160) })];
        assert_eq!(proved_covers(&r, base), left_only);
        let (vs, mut ps, named) = textured(0x1000, 0x10_0100);
        let p = ps.as_mut().unwrap();
        p.writes_sample_mask = ps_mask;
        if !exports {
            p.cover = StageCover::Pixel(Ok(coverproof::Pixel::default()));
        }
        *r.script.borrow_mut() = Some(Ok((vs, ps)));
        r.store = Store(Ok(program(named, true)));
        let mut regs = regs_with(base);
        covpairs_scissor(&mut regs, (1920, 0, 3840, 2160));
        if !fixed_mask {
            set(&mut regs, 0x28C38, 0xfffe_fffe);
            set(&mut regs, 0x28C3C, 0xfffe_fffe);
        }
        if ps_mask {
            set(&mut regs, 0x2880C, 1 << 8);
        }
        assert_eq!(r.auto(&regs), Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
        assert_eq!(proved_covers(&r, base), left_only);
        script_textured(&mut r, 0x1000, 0x10_0100);
        let mut blend = regs_with(base);
        blend_on(&mut blend);
        assert_eq!(r.auto(&blend), Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
    }
}

#[test]
fn covpairs_every_enabled_blend_equation_uses_prior_contents() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = 0x10d0980000;
    // CB_BLEND0_CONTROL's color/alpha combine functions and SEPARATE_ALPHA_BLEND, including their reserved codes.
    for enabled in [false, true] {
        for separate in [false, true] {
            for color in 0..8u32 {
                for alpha in 0..8u32 {
                    let mut regs = regs_with(base);
                    set(&mut regs, 0x28780, (u32::from(enabled) << 30) | (u32::from(separate) << 29) | (alpha << 21) | (1 << 16) | (color << 5) | 1);
                    let sel = ColorSelect::of(&regs, 1);
                    let (tgt, facts) = targets::decode(&regs, sel).unwrap();
                    let state = state_of(&regs, &tgt, &facts, sel, false);
                    if enabled && (color > 4 || separate && alpha > 4) {
                        assert_eq!(state.unwrap_err(), refusal::BLEND_UNSUPPORTED);
                    } else {
                        let state = state.unwrap();
                        assert_eq!(state.colors[0].enable, enabled);
                    }
                }
            }
        }
    }
}

#[test]
fn covpairs_a_partial_blend_uses_valid_prior_contents_and_never_extends_cover() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = 0x10d0980000;
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let mut regs = regs_with(base);
    blend_on(&mut regs);
    set(&mut regs, 0x28238, 1);
    covpairs_scissor(&mut regs, (100, 100, 200, 200));
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert_eq!(proved_covers(&r, base), [((0, 1), crate::gpu::native_frame::images::Must::Nothing)]);
    assert!(r.holes.0.is_empty());
    // A bound attachment still needs a LOAD when its write mask names only an absent channel.
    r.close();
    r.imgs.unproven.push((base, hole::IMAGE_CONTENTS_UNPROVEN));
    set(&mut regs, 0x28238, 8);
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
    assert_eq!(proved_covers(&r, base).len(), 1);
    // An invalid cell can need its alias name even when the image has no pending start names.
    set(&mut regs, 0x28238, 1);
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
    assert_eq!(start_names(&r, base), [hole::IMAGE_CONTENTS_UNPROVEN]);
}

/// What a draw told the image store it proved (`coverproof`), by the first layer of its view.
fn proved_covers(r: &Rig, base: u64) -> Vec<((u32, u32), crate::gpu::native_frame::images::Must)> {
    r.imgs.covers.iter().filter(|(b, _, _)| *b == base).map(|(_, l, m)| (*l, *m)).collect()
}

#[test]
fn colorload_live_and_replay_both_preserve_the_proved_contents() {
    use crate::gpu::native_frame::images::Must;

    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = 0x10d0980000;
    let regs = regs_with(base);
    for live in [true, false] {
        let mut r = rig();
        r.live = live;
        script_textured(&mut r, 0x1000, 0x10_0100);
        r.imgs.start = vec![(base, hole::IMAGE_CONTENTS_UNPROVEN)];
        // A draw that reads the old contents (it blends) over bytes nothing proved is refused. (The same draw without the blend
        // overwrites its whole target: it opens DONT_CARE, `color_cover_lane`.)
        let mut reader = regs.clone();
        blend_on(&mut reader);
        assert_eq!(r.auto(&reader), Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
        assert!(r.passes.borrow().is_empty());
        let mut r = rig();
        r.live = live;
        script_textured(&mut r, 0x1000, 0x10_0100);
        r.imgs.start = vec![(base, hole::IMAGE_CONTENTS_UNPROVEN)];
        r.imgs.initialize_color(base, 0, None);
        let mut left = regs.clone();
        covpairs_scissor(&mut left, (0, 0, 100, 100));
        assert_eq!(r.auto(&left), Verdict::Done);
        let mut blend = regs_with(base);
        blend_on(&mut blend);
        assert_eq!(r.auto(&blend), Verdict::Done);
        assert_eq!(proved_covers(&r, base)[1].1, Must::Nothing);
        assert_eq!(r.passes.borrow().len(), 1, "compatible scissors share the full proved area");
        let pass = &r.passes.borrow()[0];
        assert_eq!(pass.area, (0, 0, 3840, 2160));
        assert_eq!(pass.colors[0].unwrap().1, ColorLoad::Load);
    }
}

#[test]
fn colorload_checks_the_scissor_derived_render_area_before_recording_a_load() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = 0x10d0980000;
    let covered = (110, 40, 300, 200);
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(base, hole::IMAGE_CONTENTS_UNPROVEN)];

    r.imgs.initialize_color(base, 0, Some(covered));
    let mut writer = regs_with(base);
    covpairs_scissor(&mut writer, covered);
    assert_eq!(r.auto(&writer), Verdict::Done);
    r.close();

    // The intersection of SCREEN, WINDOW and the enabled VPORT scissor leaves precisely the
    // written rectangle. Earlier code would open a 3840x2160 LOAD for this successful blend.
    let mut reader = regs_with(base);
    blend_on(&mut reader);
    covpairs_scissor(&mut reader, (50, 40, 500, 500));
    set(&mut reader, 0x28030, 110);
    set(&mut reader, 0x28034, (200 << 16) | 600);
    set(&mut reader, 0x28250, 0);
    set(&mut reader, 0x28254, (600 << 16) | 300);
    let sc_mode = targets::ctx(&reader, 0x28A48);
    set(&mut reader, 0x28A48, sc_mode | 2);
    assert_eq!(r.auto(&reader), Verdict::Done);
    let loaded = r.passes.borrow()[1].clone();
    assert_eq!(loaded.area, covered);
    let (view, load) = loaded.colors[0].unwrap();
    assert_eq!(load.attachment(view, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, None).load_op, vk::AttachmentLoadOp::LOAD);

    // A single extra column is outside the old area and has no proof. No Vulkan pass starts.
    set(&mut reader, 0x28254, (600 << 16) | 301);
    assert_eq!(r.auto(&reader), Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
    assert_eq!(r.passes.borrow().len(), 2);
}

pub(in crate::gpu::native_frame) fn package_g_partial_color_coverage() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = 0x10d0980000;
    let covered = (0, 0, 515, 73);
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start.push((base, hole::IMAGE_CONTENTS_UNPROVEN));
    let mut regs = regs_with(base);
    set(&mut regs, 0x28EC0, ((1920 - 1) << 14) | (540 - 1));
    let viewport = |regs: &mut Regs, w: f32, h: f32| {
        for (addr, value) in [(0x2843C, w / 2.0), (0x28440, w / 2.0), (0x28444, h / 2.0), (0x28448, h / 2.0)] {
            set(regs, addr, value.to_bits());
        }
    };
    viewport(&mut regs, 1920.0, 540.0);
    let mut writer = regs.clone();
    covpairs_scissor(&mut writer, covered);
    assert_eq!(r.auto(&writer), Verdict::Done);
    r.close();
    assert_eq!(r.passes.borrow()[0].colors[0].unwrap().1, ColorLoad::DontCare);

    let (mut vs, ps, _) = textured(0x1000, 0x10_0100);
    vs.cover = StageCover::Deferred;
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    blend_on(&mut regs);
    covpairs_scissor(&mut regs, (0, 0, 1920, 540));
    viewport(&mut regs, 515.0, 73.0);
    set(&mut regs, 0x28238, 1);
    let blend = |r: &mut Rig, regs: &Regs| r.draw(regs, op::DRAW_INDEX_AUTO, &[84, 2], 1, false);
    assert_eq!(blend(&mut r, &regs), Verdict::Done);
    let pass = r.passes.borrow()[1].clone();
    assert_eq!(pass.area, covered);
    assert_eq!(pass.colors[0].unwrap().1, ColorLoad::Load);
    assert_eq!(proved_covers(&r, base).last().unwrap().1, super::super::images::Must::Nothing);
    r.close();

    let mut outside = regs.clone();
    covpairs_scissor(&mut outside, covered);
    set(&mut outside, 0x28440, 857.5f32.to_bits());
    assert_eq!(blend(&mut r, &outside), Verdict::Done);
    assert_eq!(r.passes.borrow().len(), 2, "the viewport misses the scissor");

    // An extra pixel of reach is outside the initialized rectangle.
    viewport(&mut regs, 516.0, 73.0);
    assert_eq!(blend(&mut r, &regs), Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
    assert_eq!(r.passes.borrow().len(), 2);

    covpairs_layered_blend_requires_prior_validity_on_each_rendering_layer();
    colorload_plans_all_mrt_locations_before_admitting_a_pass();

    // Padded intervals from the postprocessing trace. The fog case starts at
    // slice 48; the R32 case spans the boundary between slices 0 and 1.
    const EXTENT: (u32, u32) = (1280, 720);
    let full = (0, 0, EXTENT.0, EXTENT.1);
    for (base, previous, stride, old_layer, crosses_layer, shader_control) in [
        (0x10cb4f0000u64, 0x10ca8f0000, 0x4_0000, 48, true, 0x50),
        (0x10cc3f0000u64, 0x10cbb00000, 0xf0_0000, 0, true, 0x10),
    ] {
        assert_eq!((base - previous) / stride, old_layer);
        assert_eq!(base + 0x78_0000 > previous + (old_layer + 1) * stride, crosses_layer);
        let mut regs = regs_with(base);
        set(&mut regs, 0x28C70, (12 << 2) | (7 << 8) | (1 << 18));
        set(&mut regs, 0x28EC0, ((EXTENT.0 - 1) << 14) | (EXTENT.1 - 1));
        set(&mut regs, 0x2880C, shader_control);
        covpairs_scissor(&mut regs, full);
        viewport(&mut regs, 1280.0, 720.0);
        let run = |regs: &Regs, old| {
            let mut rig = rig();
            script_textured(&mut rig, 0x1000, 0x10_0100);
            rig.imgs.start.push((base, hole::IMAGE_CONTENTS_UNPROVEN));
            // The overlapping old resource is valid. It cannot load the new one.
            rig.imgs.initialize_color(previous, old_layer as u32, None);
            if let Some(rect) = old {
                rig.imgs.initialize_color(base, 0, Some(rect));
            }
            let verdict = rig.auto(regs);
            let load = rig.passes.borrow().first().and_then(|pass| pass.colors[0].map(|(_, load)| load));
            (verdict, load)
        };
        let refused = (Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN), None);
        if shader_control & 0x40 != 0 {
            assert_eq!(run(&regs, None), refused);
        }
        // Control with a discard-free executable and its corresponding state.
        set(&mut regs, 0x2880C, 0x10);
        assert_eq!(run(&regs, None), (Verdict::Done, Some(ColorLoad::DontCare)));
        let mut masked = regs.clone();
        set(&mut masked, 0x28238, 7);
        let mut blended = regs.clone();
        blend_on(&mut blended);
        let mut samples = regs.clone();
        set(&mut samples, 0x28C38, 0xfffe_fffe);
        set(&mut samples, 0x28C3C, 0xfffe_fffe);
        for partial in [&masked, &blended, &samples] {
            assert_eq!(run(partial, None), refused);
            assert_eq!(run(partial, Some(full)), (Verdict::Done, Some(ColorLoad::Load)));
        }
        let patch = (10, 0, 1279, 720);
        viewport(&mut blended, 1279.0, 720.0);
        covpairs_scissor(&mut blended, (10, 0, 1280, 720));
        assert_eq!(run(&blended, Some(patch)), (Verdict::Done, Some(ColorLoad::Load)));
        assert_eq!(run(&blended, Some((10, 0, 1278, 720))), refused);
    }
}

pub(in crate::gpu::native_frame) fn package_g_lighting_outputs() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = storing_rig(true);
    let mut regs = regs_with(0x10bf900000);
    set(&mut regs, 0x2880C, 1 << 12);
    set(&mut regs, 0x28800, 1);
    assert_eq!(r.auto(&regs), Verdict::Done);
    let mem = StageMem { arena: &r.arena, images: &r.imgs, sub: None, shaders: None };
    let mut pair = r.lane.stages.prepare(&regs, &mem).unwrap();
    let group = r.lane.group.as_mut().unwrap();
    let pixel = pair.pixel.as_mut().unwrap();
    let hdr = 0x10bf9000;
    let half = 0x10d31c00;
    let mask = 0x10d26800;
    group.storage.clear();
    pixel.resources = [hdr, half, mask].map(tsharp).into();
    pixel.written = vec![true; 3];
    pixel.read = vec![true, false, false];
    for index in 0..3 {
        let raw = pixel.storage_texture(index).unwrap();
        group.storage.push(((raw, crate::gpu::native_frame::issue::seam::ViewForm::Unset), surface(u64::from(raw[0]) << 8,
            vk::Format::R8_UNORM, vk::ImageAspectFlags::COLOR)));
    }
    let mut outputs = Vec::new();
    let mut collect = |out, write, read| {
        let ShaderStoreWrite::Image(read_view) = write else { panic!("expected an image") };
        outputs.push((out, read_view.surface.base, reads::storage_load(read)));
        Ok(())
    };
    shader_stores(group, &pair, false, &mut collect).unwrap();
    assert_eq!(outputs, [
        (10, u64::from(hdr) << 8, resource::Coverage::Whole),
        (11, u64::from(half) << 8, resource::Coverage::None),
        (12, u64::from(mask) << 8, resource::Coverage::None),
    ]);
    group.storage.pop();
    assert_eq!(shader_stores(group, &pair, false, |_, _, _| Ok(())), Err(refusal::BINDING_MISMATCH));

    let t = |last: u32| Tsharp::decode(&[half, 0, 0, (9 << 28) | (last << 16), 0, last << 4, 0, 0]);
    for last in [3, 5] {
        let mut view = t(last);
        view.width = 128;
        view.height = 128;
        assert_eq!(reads::image_levels(&view, Some(ImageUses { reach: LevelReach::WHOLE, ..Default::default() })), (0, last));
        assert_eq!(reads::image_levels(&view, None), (0, 0));
    }
}

pub(in crate::gpu::native_frame) fn package_g_both_color_outputs() {
    let area = (0, 0, 4, 4);
    let bases = [0x10bf900000, 0x10c4590000];
    let requests = std::array::from_fn::<_, 2, _>(|slot| Some(color_pass::Read {
        surface: surface(bases[slot], [vk::Format::R16G16B16A16_SFLOAT, vk::Format::R8G8B8A8_UNORM][slot], vk::ImageAspectFlags::COLOR),
        level: 0, layers: (0, 1), samples: 1,
    }));
    let mut state = EmitState::default();
    state.colors[0].write_mask = vk::ColorComponentFlags::RGBA;
    state.colors[1].write_mask = vk::ColorComponentFlags::RGBA;
    let run = |exports, locations: Option<&[u32]>| {
        let mut r = rig();
        let outputs = color_outputs(&state, exports, locations, 2);
        for (slot, base) in bases.into_iter().enumerate() {
            r.imgs.start.push((base, hole::IMAGE_CONTENTS_UNPROVEN));
            if outputs & (1 << slot) != 0 {
                r.imgs.initialize_color(base, 0, Some(area));
            }
        }
        let io = Io { arena: &r.arena, rec: &mut r.rec, holes: &mut r.holes };
        let mut cx = Ctx::replay(io, &mut r.imgs, &r.store, &mut r.unrun);
        // Check independent consumers, as the compute reduction and temporal
        // draw cannot infer RGBA8 from the existence of the HDR sibling.
        requests.map(|read| color_pass::Plan::open::<false>(&mut cx, &mut BTreeSet::new(), &[read], &[None], area, area, None, None)
            .map(|plan| plan.colors[0].unwrap().1))
    };
    assert_eq!(run(3, Some(&[0, 1])), [Ok(ColorLoad::Load); 2]);
    assert_eq!(run(3, None), [Ok(ColorLoad::Load); 2]);
    assert_eq!(run(1, None), [Ok(ColorLoad::Load), Err(refusal::COLOR_LOAD_UNPROVEN)]);
    assert_eq!(run(3, Some(&[u32::MAX, 1])), [Err(refusal::COLOR_LOAD_UNPROVEN), Ok(ColorLoad::Load)]);
}

pub(in crate::gpu::native_frame) fn package_g_positive_lookup() {
    use resource::{Batch, Input, LookupResult, LookupTicket, LookupValidity, Operation, TableVersion, Timeline};
    let consumer = Operation {
        at: At { queue: u32::MAX, submit: 8, packet: 64, seq: 2 },
        batch: Batch { timeline: Timeline::Queue(0), value: 3 },
        recording: 5,
        ordinal: 1,
    };
    let resolver = Operation { ordinal: 0, ..consumer };
    let old = TableVersion { table: 2, generation: 3, owner: resolver };
    let new = TableVersion { generation: 4, ..old };
    let ticket = LookupTicket { consumer, resolver, generation: 29, required: 2, tables: Arc::from([old]) };
    let mut result = LookupResult { ticket: ticket.clone(), validity: LookupValidity::Pending };
    assert_eq!(draw_lookup_proof(consumer, 2, ticket.clone(), &result), Err("lookup_pending"));
    result.validity = LookupValidity::Failed {
        binding: 1,
        dependency: Input { producer: resolver.at, bytes: GuestRange { base: 128, len: 16 }, op: Some(resolver), version: None },
        why: "graphics_comparison_sampler_unresolved",
    };
    assert_eq!(draw_lookup_proof(consumer, 2, ticket.clone(), &result), Err("graphics_comparison_sampler_unresolved"));
    result.validity = LookupValidity::Valid { resolved: 1 };
    assert_eq!(draw_lookup_proof(consumer, 2, ticket.clone(), &result), Err("lookup_incomplete"));
    result.validity = LookupValidity::Valid { resolved: 2 };
    // Replacing the lookup must not change the version pinned by this consumer.
    result.ticket.tables = Arc::from([new]);
    assert_eq!(draw_lookup_proof(consumer, 2, ticket.clone(), &result), Err("lookup_stale_or_invalid"));
    result.ticket.tables = Arc::from([old]);
    assert_eq!(draw_lookup_proof(consumer, 3, ticket.clone(), &result), Err("lookup_incomplete"));
    assert_eq!(draw_lookup_proof(Operation { recording: 6, ..consumer }, 2, ticket.clone(), &result), Err("lookup_wrong_consumer"));
    assert_eq!(draw_lookup_proof(consumer, 2, ticket.clone(), &result), Ok(resource::BindingProof::Dynamic(ticket)));
}

#[test]
fn fix2_guarded_graphics_keeps_direct_draw_arguments() {
    use resolve::validation::GuardArgs;
    let array = guarded_draw_args(&Issue::Auto(6), 3, 2, 4).unwrap();
    assert!(matches!(array, GuardArgs::Draw([6, 3, 4, 2])));
    let buffer = Place {
        range: GuestRange { base: 0x1000, len: 8 },
        buf: BufRef { buffer: vk::Buffer::from_raw(7), offset: 0, len: 8 },
    };
    let indexed = Issue::Indexed { ty: vk::IndexType::UINT16, index: buffer, count: 4, ids: None, rewrite: None };
    let indexed = guarded_draw_args(&indexed, 2, 0, -1).unwrap();
    assert!(matches!(indexed, GuardArgs::DrawIndexed([4, 2, 0, u32::MAX, 0])));
    let indirect = Issue::Indirect { indexed: false, args: buffer, count: 1, stride: 16,
        index: None, start_loc: 0, count_word: None, rewrite: None };
    assert!(matches!(guarded_draw_args(&indirect, 1, 0, 0), Err("draw_lookup_launch_unproved")));
}

pub(in crate::gpu::native_frame) fn package_g_alternative_controls() {
    let mut regs = regs_with(0x10bf900000);
    set(&mut regs, 0x28A94, 1);
    set(&mut regs, 0x2840C, 0x12ff);
    let wide = indexform::widen_if_needed(&regs, 1, 9, false, None).unwrap();
    assert_eq!((wide.width, wide.out_elems(), wide.reset, wide.vertex_offset()), (1, 9, Some(0xff), 0));
    assert_eq!(indexform::widen_if_needed(&regs, 1, 9, true, None), None);
    set(&mut regs, 0x28A94, 3);
    let wide = indexform::widen_if_needed(&regs, 1, 9, false, None).unwrap();
    assert_eq!(wide.reset, None);

    let mut state = EmitState::default();
    state.colors[0].enable = true;
    state.colors[0].write_mask = vk::ColorComponentFlags::RGBA;
    state.colors[0].color = (vk::BlendFactor::SRC1_COLOR, vk::BlendFactor::ONE, vk::BlendOp::MIN);
    state.colors[0].alpha = (vk::BlendFactor::SRC1_ALPHA, vk::BlendFactor::ONE, vk::BlendOp::ADD);
    state.depth_write = true;
    drop_inactive_dual_sources(&mut state);
    assert_eq!(state.colors[0].color.0, vk::BlendFactor::ONE);
    assert_eq!(state.colors[0].alpha.0, vk::BlendFactor::SRC1_ALPHA);
    let mut selected = ColorSelect::of(&regs, 1);
    assert_eq!(selected.mask(0), 15);
    suppress_draw_color(&mut state, &mut selected);
    assert_eq!(color_outputs(&state, 1, None, 1), 0);
    assert_eq!(selected.mask(0), 0);
    assert!(state.depth_write);
}

pub(in crate::gpu::native_frame) fn package_g_accepted_without_draw() {
    use resource::NoDraw;

    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    r.live_book = Some(seam::LiveBook::default());
    r.rec.no_draw = None;
    *r.script.borrow_mut() = Some(Err(refusal::STAGE_PREPARE_FAILED));
    let regs = regs_with(0x10d0980000);
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_AUTO, &[0, 2], 1, false),
        Verdict::Skip("resource_write_claims_unavailable"));

    let mut r = rig();
    r.live_book = Some(seam::LiveBook::default());
    r.rec.no_draw = Some(Vec::new());
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_AUTO, &[0, 2], 1, false), Verdict::Done);
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_AUTO, &[3, 2], 0, false), Verdict::Done);
    script_textured(&mut r, 0x1000, 0x10_0100);
    assert_eq!(r.auto(&decompress_regs()), Verdict::Done);
    CODE_ONLY.with(|c| *c.borrow_mut() = Some(Ok(vec![])));
    *r.script.borrow_mut() = Some(Err(refusal::STAGE_PREPARE_FAILED));
    let inert_code = r.auto(&decompress_regs());
    CODE_ONLY.with(|c| *c.borrow_mut() = None);
    assert_eq!(inert_code, Verdict::Done);
    assert!(r.take().is_empty());

    let mut regs = regs;
    set(&mut regs, 0x28204, 0);
    set(&mut regs, 0x28208, (10 << 16) | 10);
    set(&mut regs, 0x28240, (20 << 16) | 20);
    set(&mut regs, 0x28244, (30 << 16) | 30);
    script_textured(&mut r, 0x1000, 0x10_0100);
    assert_eq!(r.auto(&regs), Verdict::Done);

    let (mut vs, ps, _) = textured(0x1000, 0x10_0100);
    vs.unbounded_store = Some("store_flat");
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    // G487: an empty scissor and a vertex stage that stores where no descriptor bounds it: the draw is recorded with the rasterizer discarded
    // (the vertex stage still runs on the game GPU), never skipped for a proof of its effects it lacks. It adds no no-draw proof.
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert_eq!(count(&r.take(), "draw "), 1);
    let proofs = r.rec.no_draw.as_ref().unwrap();
    assert_eq!(proofs.len(), 5);
    assert_eq!(proofs[0].1, NoDraw::ZeroCount { elements: 0, instances: 1 });
    assert_eq!(proofs[1].1, NoDraw::ZeroCount { elements: 3, instances: 0 });
    assert_eq!(proofs[2].1, NoDraw::InertStages);
    assert_eq!(proofs[3].1, NoDraw::InertCode);
    assert!(matches!(proofs[4].1, NoDraw::EmptyScissor { .. }));

    let mut resolve = rig();
    resolve.live_book = Some(seam::LiveBook::default());
    resolve.lane.publish_writes = true;
    *resolve.script.borrow_mut() = Some(Err(refusal::STAGE_PREPARE_FAILED));
    resolve.rec.no_draw = Some(Vec::new());
    assert_eq!(resolve.auto(&resolve_regs()), Verdict::Skip("resource_history_unavailable"));
    assert!(resolve.passes.borrow().is_empty());
    assert!(resolve.rec.no_draw.as_ref().unwrap().is_empty());
}

#[test]
fn colorload_a_sample_on_an_outer_pixel_edge_cannot_prove_a_full_overwrite() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = regs_with(0x10d0980000);
    let (vertex, pixel, _) = textured(0x1000, 0x10_0100);
    let mut stages = FakeStages(Rc::new(RefCell::new(Some(Ok((vertex, pixel))))), Rc::new(Cell::new(Instance::NoSlot)));
    let r = rig();
    let mem = StageMem { arena: &r.arena, images: &r.imgs, sub: None, shaders: None };
    let pair = stages.prepare(&regs, &mem).unwrap();
    let sel = ColorSelect::of(&regs, 1);
    let (tgt, facts) = targets::decode(&regs, sel).unwrap();
    let mut state = state_of(&regs, &tgt, &facts, sel, false).unwrap();
    let prove = |state: &EmitState| cover_of(&pair, &regs, &Issue::Auto(3), 1, state, &tgt, false, None);
    assert!(prove(&state).is_ok());
    for grid2 in [false, true] {
        state.samples = vk::SampleCountFlags::TYPE_4;
        for (sample, expected) in [(0x11, Ok((0, 0, 3840, 2160))), (0x18, Err(coverproof::name::SAMPLE_EDGE)), (0x81, Err(coverproof::name::SAMPLE_EDGE))] {
            let mut packed = [0; 32];
            packed[if grid2 { 27 } else { 3 }] = sample;
            state.sample_locations = super::super::msaa::Locations::Custom { grid2, packed };
            assert_eq!(prove(&state), expected);
        }
    }
}

#[test]
fn colorload_plans_all_mrt_locations_before_admitting_a_pass() {
    for all in [false, true] {
        let mut r = rig();
        let area = (0, 0, 4, 4);
        let requests: [Option<color_pass::Read>; 8] = std::array::from_fn(|i| (i != 2).then(|| {
            let surface = surface(0x10000 + i as u64 * 0x10000, vk::Format::R8G8B8A8_UNORM, vk::ImageAspectFlags::COLOR);
            color_pass::Read { surface, level: 0, layers: (0, 1), samples: 1 }
        }));
        let bad = requests[7].unwrap().surface.base;
        r.imgs.start.push((bad, hole::IMAGE_CONTENTS_UNPROVEN));
        r.unrun.run_all = all;
        let mut clear = [None; 8];
        clear[1] = Some([1, 2, 3, 4]);
        let io = Io { arena: &r.arena, rec: &mut r.rec, holes: &mut r.holes };
        let mut cx = Ctx::replay(io, &mut r.imgs, &r.store, &mut r.unrun);
        let mut evidence = allwhy::Evidence::default();
        let result = color_pass::Plan::open::<true>(&mut cx, &mut BTreeSet::new(), &requests, &clear, area, area, Some(&mut evidence), None);
        assert!(evidence.contains(refusal::COLOR_LOAD_UNPROVEN));
        assert!(evidence.contains(hole::IMAGE_CONTENTS_UNPROVEN));
        assert!(!evidence.contains(refusal::UNRUN_WRITER_READ));
        if all {
            let plan = result.unwrap();
            assert_eq!(plan.colors.len(), 8);
            assert!(plan.colors[2].is_none());
            assert_eq!(plan.colors[1].unwrap().1, ColorLoad::Clear([1, 2, 3, 4]));
            assert_eq!(plan.colors[7].unwrap().1, ColorLoad::Diagnostic);
            for slot in [0, 3, 4, 5, 6] {
                assert_eq!(plan.colors[slot].unwrap().1, ColorLoad::Load);
            }
        } else {
            assert_eq!(result.err(), Some(refusal::COLOR_LOAD_UNPROVEN));
        }
    }
}

/// A real pass cannot bind a diagnostic zero in place of an unknown prior attachment.
#[test]
fn live_multiple_color_loads_never_clear_an_unproven_neighbor() {
    let area = (0, 0, 4, 4);
    let read = |base: u64| Some(color_pass::Read {
        surface: surface(base, vk::Format::R8G8B8A8_UNORM, vk::ImageAspectFlags::COLOR), level: 0, layers: (0, 1), samples: 1,
    });
    let (good, bad) = (0x10000, 0x20000);
    let run = |requests: &[Option<color_pass::Read>], unproven: &[u64]| {
        let mut r = rig();
        for &base in unproven { r.imgs.start.push((base, hole::IMAGE_CONTENTS_UNPROVEN)); }
        let clears: Vec<Option<[u32; 4]>> = vec![None; requests.len()];
        let io = Io { arena: &r.arena, rec: &mut r.rec, holes: &mut r.holes };
        let mut cx = Ctx::replay(io, &mut r.imgs, &r.store, &mut r.unrun);
        color_pass::Plan::open_proved::<false>(&mut cx, &mut BTreeSet::new(), requests, &clears, area, area,
            color_cover::Overwrite::NONE, None, None, None)
            .map(|plan| plan.colors.iter().map(|c| c.map(|(_, load)| load)).collect::<Vec<_>>())
    };
    let pair = [read(good), read(bad)];
    assert_eq!(run(&pair, &[bad]), Err(refusal::COLOR_LOAD_UNPROVEN));
    assert_eq!(run(&pair, &[good]), Err(refusal::COLOR_LOAD_UNPROVEN));
    assert_eq!(run(&pair, &[good, bad]), Err(refusal::COLOR_LOAD_UNPROVEN));
    assert_eq!(run(&[read(bad)], &[bad]), Err(refusal::COLOR_LOAD_UNPROVEN));
    assert_eq!(run(&[read(good), read(bad), read(bad)], &[bad]), Err(refusal::COLOR_LOAD_UNPROVEN));
    assert_eq!(run(&pair, &[]), Ok(vec![Some(ColorLoad::Load), Some(ColorLoad::Load)]));
    assert_eq!(run(&[read(good), None, read(bad)], &[]), Ok(vec![Some(ColorLoad::Load), None, Some(ColorLoad::Load)]));
}

#[test]
fn what_if_color_load_assumption_matches_the_same_cells_after_a_real_producer() {
    use allwhy::{CollectWithWhatIf as D, ReplayDiagnostics};
    let at = At { queue: 0, submit: 0, seq: 2, packet: 0x2000 };
    let area = (0, 0, 4, 4);
    let base = 0x10_0000;
    let requests = [Some(color_pass::Read {
        surface: surface(base, vk::Format::R8G8B8A8_UNORM, vk::ImageAspectFlags::COLOR), level: 0, layers: (0, 1), samples: 1,
    })];
    let run = |produced: Option<super::super::images::CoverRect>, shadow: bool| {
        let mut r = rig();
        r.imgs.start.push((base, hole::READ_BEFORE_WRITE));
        if let Some(rect) = produced { r.imgs.initialize_color(base, 0, Some(rect)); }
        r.unrun.run_all = shadow;
        let mut totals = <D as ReplayDiagnostics>::Totals::default();
        let mut frame = D::start(&totals, 0);
        let mut visit = DrawVisit { at, scope: D::what_if(&mut frame) };
        let mut cx = Ctx::replay(Io { arena: &r.arena, rec: &mut r.rec, holes: &mut r.holes }, &mut r.imgs, &r.store, &mut r.unrun);
        let mut evidence = allwhy::Evidence::default();
        let result = color_pass::Plan::open::<true>(&mut cx, &mut BTreeSet::new(), &requests, &[None], area, area, Some(&mut evidence), shadow.then_some(&mut visit));
        (result.map(|plan| plan.colors[0].unwrap().1), D::finish(frame, &mut totals).unwrap())
    };
    let (canonical, report) = run(None, true);
    assert_eq!(canonical, Ok(ColorLoad::Diagnostic));
    assert!(report.contains("ASSUMED(ordered_store_covers_same_attachment_cells) outcome=PASS"));
    assert_eq!(run(Some(area), false).0, Ok(ColorLoad::Load));
    assert_eq!(run(Some((0, 0, 3, 4)), false).0, Err(refusal::COLOR_LOAD_UNPROVEN));
}

#[test]
fn colorload_run_all_uses_a_tainted_defined_clear_for_a_missing_load() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = 0x10d0980000;
    let mut r = rig();
    r.unrun.run_all = true;
    r.imgs.start = vec![(base, hole::IMAGE_CONTENTS_UNPROVEN)];
    script_textured(&mut r, 0x1000, 0x10_0100);
    let mut regs = regs_with(base);
    blend_on(&mut regs);
    assert_eq!(r.auto(&regs), Verdict::Done);
    let (view, load) = r.passes.borrow()[0].colors[0].unwrap();
    assert_eq!(load.attachment(view, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, None).load_op, vk::AttachmentLoadOp::CLEAR);
    assert!(r.unrun.taint.cmds[&3].iter().any(|reason| reason.kind == refusal::COLOR_LOAD_UNPROVEN));
    assert!(r.imgs.writes.contains(&("refused", base)));
    assert!(proved_covers(&r, base).iter().all(|&(_, must)| must == super::super::images::Must::Nothing));
    assert!(!r.lane.is_open());
}

#[test]
fn all_raster_color_writes_are_touches() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    use crate::gpu::native_frame::images::Must;
    let base = 0x10d0980000;
    // The rig draws a big triangle over the viewport into an initialized target.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let mut regs = regs_with(base);
    set(&mut regs, 0x28204, (10 << 16) | 20);
    set(&mut regs, 0x28208, (90 << 16) | 100);
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert_eq!(proved_covers(&r, base), [((0, 1), Must::Nothing)]);
    // Blend on: the old contents are read, nothing is overwritten and nothing is proved.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let mut regs = regs_with(base);
    blend_on(&mut regs);
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert_eq!(proved_covers(&r, base), [((0, 1), Must::Nothing)]);
    // Only red written: the same.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let mut regs = regs_with(base);
    set(&mut regs, 0x28238, 0x1);
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert_eq!(proved_covers(&r, base), [((0, 1), Must::Nothing)]);
    // A stage with no proof (the stand-in of a draw known only by its analysis): touched, proving nothing.
    let mut r = rig();
    let (mut vs, ps, named) = textured(0x1000, 0x10_0100);
    vs.cover = StageCover::Deferred;
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    r.store = Store(Ok(program(named, true)));
    assert_eq!(r.auto(&regs_with(base)), Verdict::Done);
    assert_eq!(proved_covers(&r, base), [((0, 1), Must::Nothing)]);
    // A pixel stage the proof refused: the same.
    let mut r = rig();
    let (vs, mut ps, named) = textured(0x1000, 0x10_0100);
    ps.as_mut().unwrap().cover = StageCover::Pixel(Err(coverproof::name::PS_EXEC));
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    r.store = Store(Ok(program(named, true)));
    assert_eq!(r.auto(&regs_with(base)), Verdict::Done);
    assert_eq!(proved_covers(&r, base), [((0, 1), Must::Nothing)]);
}

#[test]
fn an_initialized_rectangle_cannot_serve_a_full_area_load() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = 0x10d0980000;
    // An exact clear or copy initialized x 0..100, y 0..100 only.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(base, "read_before_write")];
    r.imgs.initialize_color(base, 0, Some((0, 0, 100, 100)));
    let mut regs = regs_with(base);
    set(&mut regs, 0x28204, 0);
    set(&mut regs, 0x28208, (100 << 16) | 100);
    assert_eq!(r.auto(&regs), Verdict::Done);
    let mut regs = regs_with(base);
    blend_on(&mut regs);
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
    // The same blend inside that scissor is covered.
    let mut regs = regs_with(base);
    blend_on(&mut regs);
    set(&mut regs, 0x28204, (10 << 16) | 10);
    set(&mut regs, 0x28208, (20 << 16) | 20);
    assert_eq!(r.auto(&regs), Verdict::Done);
}

#[test]
fn the_frame_start_clears_what_was_overwritten_and_named() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = 0x10d0980000;
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(base, "read_before_write")];
    let mut regs = regs_with(base);
    blend_on(&mut regs);
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
    // The surface's start hole is named once in the frame, though two draws were refused.
    assert_eq!(start_names(&r, base), ["read_before_write"]);
    r.lane.begin_frame();
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
    assert_eq!(start_names(&r, base), ["read_before_write", "read_before_write"]);
    // A backing change invalidates the initialized contents.
    r.lane.begin_frame();
    r.holes.0.clear();
    r.imgs.initialize_color(base, 0, None);
    assert_eq!(r.auto(&regs_with(base)), Verdict::Done);
    r.lane.begin_frame();
    // A frame boundary by itself leaves a completed draw on the same
    // backing valid. This fixture stores those writes separately from
    // initialization. Replacing the backing invalidates both histories.
    r.imgs.initialized.retain(|(b, _, _)| *b != base);
    assert!(r.imgs.color_cover(base, 0, (3840, 2160)).is_some_and(|c| c.is_full()));
    r.imgs.covers.retain(|(b, _, _)| *b != base);
    assert!(!r.imgs.color_cover(base, 0, (3840, 2160)).is_some_and(|c| c.is_full()));
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
}

/// D32 at `base` (with the stencil plane bound when `stencil`, at the base after the depth plane, read and write bases alike), 3840x2160,
/// over the colour draw of `regs_with`.
fn depth_regs(base: u64, stencil: bool) -> Regs {
    let mut r = regs_with(0x10d0980000);
    let sbase = stencil_base_after(base);
    set(&mut r, 0x28040, 3);
    set(&mut r, 0x28044, stencil as u32);
    set(&mut r, 0x2801C, ((2160 - 1) << 16) | (3840 - 1));
    set(&mut r, 0x28048, (base >> 8) as u32);
    set(&mut r, 0x28068, (base >> 40) as u32);
    set(&mut r, 0x28050, (base >> 8) as u32);
    set(&mut r, 0x28070, (base >> 40) as u32);
    if stencil {
        set(&mut r, 0x2804C, (sbase >> 8) as u32);
        set(&mut r, 0x2806C, (sbase >> 40) as u32);
        set(&mut r, 0x28054, (sbase >> 8) as u32);
        set(&mut r, 0x28074, (sbase >> 40) as u32);
    }
    r
}

/// The two rigs lay their planes as the game lays its 3840x2160 target (the game's own words: DB_Z_INFO 0xA0000183, DB_STENCIL_INFO
/// 0x20000181, both planes in 64 KiB Z_X, HTILE pipe aligned), end to end: put the game's swizzle modes and an HTILE right after the
/// stencil plane on a rig and the depth target's own rules (`depth_target_spec`: bases on their blocks, the three ranges disjoint)
/// accept it, with the sizes the constants name. The rigs themselves bind the planes linear (DB_Z_INFO 3), where only the bases are asked.
#[test]
fn the_depth_rigs_lay_their_planes_end_to_end_as_the_game_lays_them() {
    use crate::gpu::native_frame::images::{depth_target_spec, stencil_bytes, target_bytes};
    for (rig, depth) in [(regs_with_depth(0x10d0980000, 1, true), DEPTH_BASE), (depth_regs(0x1102590000, true), 0x1102590000)] {
        // As the rig is: bases only (linear planes have no proven extent), accepted.
        assert!(depth_target_spec(&rig).is_ok());
        let sbase = stencil_base_after(depth);
        let htile = sbase + STENCIL_PLANE_BYTES;
        let mut game = rig.clone();
        set(&mut game, 0x28040, 0xA000_0183);
        set(&mut game, 0x28044, 0x2000_0181);
        set(&mut game, 0x28014, (htile >> 8) as u32);
        set(&mut game, 0x28078, (htile >> 40) as u32);
        set(&mut game, 0x28ABC, 1 << 18);
        let t = depth_target_spec(&game).expect("the rig's planes, in the game's modes, are laid end to end");
        assert_eq!((t.base, t.stencil_base), (depth, sbase));
        assert_eq!(target_bytes(&t, true).unwrap().len, DEPTH_PLANE_BYTES);
        assert_eq!(stencil_bytes(&t, 0x181, t.stencil_base).unwrap().len, STENCIL_PLANE_BYTES);
        // One 64 KiB block of the depth plane over the stencil plane, and the rig's old 2 MiB gap, are overlaps the rules refuse.
        for gap in [DEPTH_PLANE_BYTES - 0x1_0000, 0x20_0000] {
            let mut bad = game.clone();
            let moved = depth + gap;
            set(&mut bad, 0x2804C, (moved >> 8) as u32);
            set(&mut bad, 0x2806C, (moved >> 40) as u32);
            assert_eq!(depth_target_spec(&bad).unwrap_err(), "depth_ranges_overlap", "stencil {gap:#x} after the depth plane");
        }
    }
    // The rig without a stencil plane has no stencil words to be wrong: its stencil bases are not asked.
    assert!(depth_target_spec(&depth_regs(0x1102590000, false)).is_ok());
}

/// DB_DEPTH_CONTROL: depth test and write (bits 1 and 2) with compare `zfunc` (bits 4 to 6).
fn zctl(zfunc: u32) -> u32 {
    2 | 4 | (zfunc << 4)
}

#[test]
fn msaa_depth_pattern_refusal_precedes_draw_setup_in_live_and_replay() {
    use super::super::issue::barrier::PATTERN_CHANGE;
    use super::super::msaa::{self, Locations};
    let base = 0x1102590000;
    let image = vk::Image::from_raw(base >> 8);
    let range = Subresources { mip: 0, levels: 1, layer: 0, layers: 1 };
    let four = vk::SampleCountFlags::TYPE_4;
    let standard = msaa::depth_pattern(4, &Locations::Standard).unwrap();
    let mut pixels = msaa::standard(4).unwrap();
    pixels.swap(0, 1);
    let mut packed = [0; 32];
    packed[..4].copy_from_slice(&pixels[..4]);
    let custom = (4, false, packed);
    for live in [false, true] {
        for (prior, requested) in [(standard, custom), (custom, standard)] {
            let mut r = rig();
            r.live = live;
            r.msaa.set(Some(Capabilities {
                color_sample_counts: four, depth_sample_counts: four, sample_location_counts: four,
                standard_sample_locations: true, sample_locations: true, variable_sample_locations: true,
                sample_location_grid: [2, 2], sample_location_grids: [[2, 2]; 5],
                sample_location_range: [0.0, 0.9375], sample_location_bits: 4,
                ..Default::default()
            }));
            script_textured(&mut r, 0x1000, 0x10_0100);
            let mut regs = depth_regs(base, false);
            if requested == standard {
                msaa::radv_words(&mut regs, 2);
            } else {
                msaa::custom_words(&mut regs, 2, &|_| pixels);
            }
            set(&mut regs, 0x28040, 3 | (2 << 2));
            set(&mut regs, 0x28C74, (2 << 12) | (2 << 15));
            // Even ALWAYS plus depth writes cannot establish a full game clear.
            set(&mut regs, 0x28800, zctl(7));
            r.rec.depth.register(image, range, true, Some(prior));
            r.rec.depth.rendered(image, range, prior, vk::ImageAspectFlags::DEPTH);
            assert_eq!(r.auto(&regs), Verdict::Skip(PATTERN_CHANGE));
            assert!(r.take().is_empty(), "the refused draw must not bind, transition or draw");
            assert_eq!(r.rec.depth.check(image, range, prior, ClearEvidence::Recorded), Ok(None));
            assert_eq!(r.rec.depth.check(image, range, requested, ClearEvidence::Recorded), Err(PATTERN_CHANGE));
        }
    }
}

#[test]
fn msaa_layered_depth_history_checks_every_rendered_layer() {
    use super::super::issue::barrier::PATTERN_CHANGE;
    use super::super::msaa::{self, Locations};
    let base = 0x1102590000;
    let image = vk::Image::from_raw(base >> 8);
    let view = Subresources { mip: 0, levels: 1, layer: 0, layers: 4 };
    let last = Subresources { layer: 3, layers: 1, ..view };
    let standard = msaa::depth_pattern(4, &Locations::Standard).unwrap();
    let mut custom = standard;
    custom.2.swap(0, 1);
    let mut plain = depth_regs(base, false);
    msaa::radv_words(&mut plain, 2);
    set(&mut plain, 0x28040, 3 | (2 << 2));
    set(&mut plain, 0x28C74, (2 << 12) | (2 << 15));
    set(&mut plain, 0x28800, zctl(7));
    set(&mut plain, 0x28008, 3 << 13);
    set(&mut plain, 0x28C6C, 3 << 13);
    let mut layered = plain.clone();
    set(&mut layered, 0x2881C, 1 << 21 | 1 << 18);
    for live in [false, true] {
        // A refused writer taints subsequent reads, so give each form its own replay state.
        for (regs, expected) in [(&plain, Verdict::Done), (&layered, Verdict::Skip(PATTERN_CHANGE))] {
            let mut r = rig();
            r.live = live;
            r.msaa.set(Some(Capabilities {
                color_sample_counts: vk::SampleCountFlags::TYPE_4,
                depth_sample_counts: vk::SampleCountFlags::TYPE_4,
                standard_sample_locations: true,
                ..Default::default()
            }));
            script_textured(&mut r, 0x1000, 0x10_0100);
            r.rec.depth.register(image, view, true, Some(custom));
            r.rec.depth.rendered(image, last, custom, vk::ImageAspectFlags::DEPTH);
            assert_eq!(r.auto(regs), expected);
            if matches!(expected, Verdict::Skip(_)) {
                assert!(r.take().is_empty());
            }
            // The one-layer draw and the refused draw both leave the last slice alone.
            assert_eq!(r.rec.depth.check(image, last, standard, ClearEvidence::Recorded), Err(PATTERN_CHANGE));
        }
    }
}

#[test]
fn a_depth_test_reads_the_depth_plane_and_names_its_holes_but_not_the_stencil_plane() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let (cbase, dbase) = (0x10d0980000, 0x1102590000);
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(dbase, "target_depth"), (dbase, "target_htile"), (dbase, "target_stencil")];
    let mut regs = depth_regs(dbase, true);
    set(&mut regs, 0x28800, zctl(1));
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::TARGET_READ));
    assert_eq!(start_names(&r, dbase), ["target_depth", "target_htile"]);
    // The colour target has no holes: it names nothing.
    assert!(start_names(&r, cbase).is_empty());
}

#[test]
fn a_depth_write_under_always_overwrites_the_depth_plane_and_covers_a_later_test() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let dbase = 0x1102590000;
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(dbase, "target_depth"), (dbase, "target_htile")];
    // ALWAYS passes whatever the buffer holds: no read, nothing named.
    let mut regs = depth_regs(dbase, false);
    set(&mut regs, 0x28800, zctl(7));
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert!(r.holes.0.is_empty());
    // A LESS test over the plane it overwrote is not refused; a depth bounds test is a read of the same plane.
    let mut regs = depth_regs(dbase, false);
    set(&mut regs, 0x28800, zctl(1));
    assert_eq!(r.auto(&regs), Verdict::Done);
    // Another view (slice) of the depth surface: refused.
    let mut regs = depth_regs(dbase, false);
    set(&mut regs, 0x28800, zctl(1));
    set(&mut regs, 0x28008, (1 << 13) | 1);
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::TARGET_READ));
    // Depth bounds on with ALWAYS: the stored depth is compared, a read, on a surface nothing overwrote.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(dbase, "target_depth")];
    let mut regs = depth_regs(dbase, false);
    set(&mut regs, 0x28800, zctl(7) | (1 << 3));
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::TARGET_READ));
}

#[test]
fn a_stencil_test_reads_the_stencil_plane_unless_every_operation_writes_a_value_of_its_own() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let dbase = 0x1102590000;
    // Stencil on (bit 0), depth off, compare ALWAYS (STENCILFUNC bits 8 to 10), write mask 0xFF (STENCILREFMASK 23:16).
    let regs_of = |ops: u32, mask: u32| {
        let mut regs = depth_regs(dbase, true);
        set(&mut regs, 0x28800, 1 | (7 << 8));
        set(&mut regs, 0x2842C, ops);
        set(&mut regs, 0x28430, mask << 16);
        regs
    };
    let start = vec![(dbase, "target_stencil"), (dbase, "target_depth"), (dbase, "target_htile")];
    // REPLACE (3) on fail, pass and depth fail: the old stencil is not read.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = start.clone();
    assert_eq!(r.auto(&regs_of(0x333, 0xFF)), Verdict::Done);
    assert!(r.holes.0.is_empty());
    // A write mask of less than eight bits keeps old bits: read; the depth plane is not.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = start.clone();
    assert_eq!(r.auto(&regs_of(0x333, 0x0F)), Verdict::Skip(refusal::TARGET_READ));
    assert_eq!(start_names(&r, dbase), ["target_stencil", "target_htile"]);
    // INVERT (7) on pass reads the old value, whatever the mask.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = start.clone();
    assert_eq!(r.auto(&regs_of(0x373, 0xFF)), Verdict::Skip(refusal::TARGET_READ));
}

#[test]
fn a_surface_without_start_holes_is_never_refused() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let dbase = 0x1102590000;
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let mut regs = depth_regs(dbase, false);
    set(&mut regs, 0x28800, zctl(1));
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert!(r.holes.0.is_empty());
}

// The pure decision.

#[test]
fn the_channels_of_a_colour_format() {
    use reads::format_channels as ch;
    assert_eq!((ch(vk::Format::R8_UNORM), ch(vk::Format::R32_SFLOAT)), (1, 1));
    assert_eq!((ch(vk::Format::R16G16_SFLOAT), ch(vk::Format::R8G8_UNORM)), (3, 3));
    assert_eq!((ch(vk::Format::B10G11R11_UFLOAT_PACK32), ch(vk::Format::B5G6R5_UNORM_PACK16)), (7, 7));
    assert_eq!((ch(vk::Format::R8G8B8A8_UNORM), ch(vk::Format::B8G8R8A8_SRGB), ch(vk::Format::A2B10G10R10_UNORM_PACK32)), (15, 15, 15));
}

#[test]
fn plane_names_split_the_two_planes_of_a_depth_surface() {
    let all = || ["target_depth", "target_stencil", "target_htile", "read_before_write"].map(String::from);
    assert_eq!(reads::plane_names(all(), false), ["target_depth", "target_htile", "read_before_write"]);
    assert_eq!(reads::plane_names(all(), true), ["target_stencil", "target_htile", "read_before_write"]);
}

#[test]
fn what_an_earlier_overwrite_covers() {
    use reads::{Plane, Wrote};
    let mut w = Wrote::default();
    w.add(0x100, Plane::Color, 0, (0, 0, 100, 50));
    assert!(w.covers(0x100, Plane::Color, 0, (10, 10, 100, 50)));
    assert!(!w.covers(0x100, Plane::Color, 0, (10, 10, 101, 50)));
    // Another surface, plane or view is not covered; an empty rectangle is.
    assert!(!w.covers(0x200, Plane::Color, 0, (0, 0, 1, 1)));
    assert!(!w.covers(0x100, Plane::Depth, 0, (0, 0, 1, 1)));
    assert!(!w.covers(0x100, Plane::Color, 7, (0, 0, 1, 1)));
    assert!(w.covers(0x300, Plane::Color, 0, (5, 5, 5, 9)));
    // Two halves do not make a whole: one rectangle must hold it all.
    w.add(0x100, Plane::Color, 0, (100, 0, 200, 50));
    assert!(!w.covers(0x100, Plane::Color, 0, (0, 0, 200, 50)));
    w.clear();
    assert!(!w.covers(0x100, Plane::Color, 0, (0, 0, 1, 1)));
}

#[test]
fn a_draw_whose_test_can_discard_pixels_overwrites_nothing() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let (cbase, dbase) = (0x10d0980000, 0x1102590000);
    // Colour written whole under a depth test of LESS: pixels failing the test keep their old colour, so it covers nothing.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(cbase, "read_before_write")];
    let mut regs = depth_regs(dbase, false);
    set(&mut regs, 0x28800, zctl(1));
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::COLOR_LOAD_UNPROVEN));
    let mut blend = regs_with(cbase);
    blend_on(&mut blend);
    assert_eq!(r.auto(&blend), Verdict::Skip(refusal::UNRUN_WRITER_READ));
    // When LESS can LOAD known contents it still proves no new coverage.
    let mut covered = rig();
    script_textured(&mut covered, 0x1000, 0x10_0100);
    assert_eq!(covered.auto(&regs), Verdict::Done);
    assert_eq!(covered.passes.borrow()[0].colors[0].unwrap().1, ColorLoad::Load);
    assert_eq!(proved_covers(&covered, cbase), [((0, 1), super::super::images::Must::Nothing)]);
    // The same draw under ALWAYS (ZFUNC 7) drops no pixel: since fixm6a1 (6c4af6e48, `color_cover::draw_facts`, every other compare is
    // `depth_stencil_test`) it overwrites its whole target and opens DONT_CARE, with no colour producer needed.
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    r.imgs.start = vec![(cbase, "read_before_write")];
    let mut regs = depth_regs(dbase, false);
    set(&mut regs, 0x28800, zctl(7));
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert_eq!(r.passes.borrow()[0].colors[0].unwrap().1, ColorLoad::DontCare);
}

// ---------------------------------------------------------------------------------------------
// --run-all: commands whose input data is unproven run on what the arena holds and are marked tainted
// ---------------------------------------------------------------------------------------------

#[test]
fn run_all_runs_a_reader_of_an_unrun_writers_range_taints_it_with_that_root_and_taints_its_readers() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let target = 0x10d0980000u64;
    let mut r = indexed_rig();
    r.unrun.run_all = true;
    // Command 1 should have written the vertex buffer the draw reads (0x10_0100..0x10_0140).
    r.unrun.cmd = 1;
    r.unrun.note(GuestRange { base: 0x10_0100, len: 0x40 });
    r.seq = 3;
    assert_eq!(r.auto(&regs_with(target)), Verdict::Done);
    let reasons = r.unrun.taint.cmds.get(&3).expect("the draw ran tainted");
    let kinds: Vec<&str> = reasons.iter().map(|t| t.kind.as_str()).collect();
    assert_eq!(kinds, [refusal::UNRUN_WRITER_READ]);
    assert_eq!(reasons[0].roots, vec![1]);
    assert!(!r.holes.0.iter().any(|h| h.name == refusal::UNRUN_WRITER_READ), "no refusal is named");
    // Its colour target is tainted for every later reader, by surface and by memory range.
    assert!(r.unrun.taint.images.contains_key(&target));
    // A later draw that samples that surface runs, tainted: its origin is command 1, not the tainted draw 3.
    let mut later = indexed_rig();
    later.unrun = std::mem::take(&mut r.unrun);
    later.seq = 7;
    later.unrun.cmd = 7;
    let (vs, mut ps, named) = textured(0x1000, 0x10_0200);
    if let Some(Resolved::Image(t)) = ps.as_mut().map(|p| &mut p.resources[0]) {
        *t = Tsharp::decode(&good_t(target));
    }
    *later.script.borrow_mut() = Some(Ok((vs, ps)));
    later.store = Store(Ok(program(named, true)));
    assert_eq!(later.auto(&regs_with(0x20_0000)), Verdict::Done);
    assert!(later.unrun.taint.is_tainted(7), "{:?}", later.unrun.taint.cmds);
    assert_eq!(later.unrun.taint.origin[&7], std::collections::BTreeSet::from([1]));
    // Where it must change nothing: the same book without run-all refuses the first draw by name.
    let mut r = indexed_rig();
    r.unrun.cmd = 1;
    r.unrun.note(GuestRange { base: 0x10_0100, len: 0x40 });
    assert_eq!(r.auto(&regs_with(target)), Verdict::Skip(refusal::UNRUN_WRITER_READ));
    assert!(r.unrun.taint.cmds.is_empty());
}

#[test]
fn run_all_does_not_run_a_command_that_cannot_be_recorded() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = indexed_rig();
    r.unrun.run_all = true;
    r.unrun.cmd = 1;
    r.unrun.note(GuestRange { base: 0x10_0100, len: 0x40 });
    r.store = Store(Err(hole::STORE_MISS));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(hole::STORE_MISS));
    assert!(r.unrun.taint.cmds.is_empty(), "a refused command is not marked tainted");
    assert_eq!(r.holes.0[0].name, hole::STORE_MISS);
}

#[test]
fn a_command_blocked_by_an_unrun_writer_that_also_misses_the_store_lists_both_reasons() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = indexed_rig();
    r.unrun.cmd = 1;
    r.unrun.note(GuestRange { base: 0x10_0100, len: 0x40 });
    r.store = Store(Err(hole::STORE_MISS));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Skip(hole::STORE_MISS));
    assert_eq!(r.holes.1.len(), 1);
    let also = &r.holes.1[0].also;
    let c = also.iter().find(|a| a.name == refusal::UNRUN_WRITER_READ).unwrap_or_else(|| panic!("{also:?}"));
    assert!(c.cascade && c.roots == vec![1], "{c:?}");
}

/// A buffer store of a refused stage's code: V# words given as constants (base 0x100100, stride 4, 16 records, FORMAT 3: a V# of FORMAT 0 is an
/// unbound resource and holds no records, `Vsharp::decode_bound`).
fn code_buffer_store() -> CodeStore {
    use rdna::analysis::{Prov, ResKind};
    CodeStore { kind: ResKind::Buffer, proven_extent: None, proven_index: 0, dwords: vec![Prov::Const(0x10_0100), Prov::Const(4 << 16), Prov::Const(16), Prov::Const(3 << 12)], user: Vec::new(), code_base: 0 }
}

#[test]
fn a_skipped_draw_whose_stages_did_not_prepare_is_bounded_by_what_its_code_writes() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = regs_with(0x10d0980000);
    let refused = || {
        let mut r = indexed_rig();
        *r.script.borrow_mut() = Some(Err(refusal::STAGE_PREPARE_FAILED));
        r
    };
    // Code that stores nothing: nothing is unknown, the targets are noted.
    CODE_ONLY.with(|c| *c.borrow_mut() = Some(Ok(vec![])));
    let mut r = refused();
    r.auto(&regs);
    assert_eq!((r.unrun.unknown, r.unrun.images.len()), (0, 1), "{:?}", r.unrun.why);
    // Code that stores to a buffer: its V# range is on the book.
    CODE_ONLY.with(|c| *c.borrow_mut() = Some(Ok(vec![code_buffer_store()])));
    let mut r = refused();
    r.auto(&regs);
    assert_eq!(r.unrun.unknown, 0, "{:?}", r.unrun.why);
    assert!(r.unrun.ranges.overlaps(0x10_0100, 0x10_0101));
    // Where it must change nothing: a store no descriptor bounds, a descriptor word that is not a constant or user
    // word (unresolved), and a pointer store each still raise, once, under their own names.
    CODE_ONLY.with(|c| *c.borrow_mut() = Some(Err("store_flat")));
    let mut r = refused();
    r.auto(&regs);
    assert_eq!((r.unrun.unknown, r.unrun.why.get("store_flat")), (1, Some(&1)));
    let mut unproven = code_buffer_store();
    unproven.dwords[2] = rdna::analysis::Prov::Unknown;
    CODE_ONLY.with(|c| *c.borrow_mut() = Some(Ok(vec![unproven])));
    let mut r = refused();
    r.auto(&regs);
    assert_eq!(r.unrun.unknown, 1, "{:?}", r.unrun.why);
    let pointer = CodeStore { kind: rdna::analysis::ResKind::Global, proven_extent: None, proven_index: 0, dwords: vec![rdna::analysis::Prov::Const(0x1000), rdna::analysis::Prov::Const(0)], user: Vec::new(), code_base: 0 };
    CODE_ONLY.with(|c| *c.borrow_mut() = Some(Ok(vec![pointer])));
    let mut r = refused();
    r.auto(&regs);
    assert_eq!((r.unrun.unknown, r.unrun.why.get("stage_store_pointer")), (1, Some(&1)));
    // A prepared stage whose code has an unbounded write raises too.
    CODE_ONLY.with(|c| *c.borrow_mut() = None);
    let mut r = indexed_rig();
    r.store = Store(Err(hole::STORE_MISS));
    let (mut vs, ps, _) = textured(0x1000, 0x10_0100);
    vs.unbounded_store = Some("store_global_vaddr");
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    r.auto(&regs);
    assert_eq!((r.unrun.unknown, r.unrun.why.get("store_global_vaddr")), (1, Some(&1)));
}

#[test]
fn a_depth_comparison_takes_2d_cube_and_array_views_and_nothing_else() {
    // 2D, cube (and cube array), 2D array: taken. 3D, multisampled, buffer and the 1D kinds: not.
    for ty in [9, 11, 13] {
        assert!(compare_view_type(ty), "TYPE {ty}");
    }
    for ty in [0, 8, 10, 12, 14, 15] {
        assert!(!compare_view_type(ty), "TYPE {ty}");
    }
}

#[test]
fn a_class_agnostic_image_gets_the_class_of_its_t_sharp_in_its_info_block_and_nothing_else_does() {
    // FORMAT (word 1, bits 28:20): 20 is 32_UINT, 21 is 32_SINT, 22 is 32_FLOAT.
    let raw = |format: u32| [0x1000, format << 20, 0, 9 << 28, 0, 0, 0, 0];
    let mut s = io(0xcc, vec![], vec![Resolved::Image(Tsharp::decode(&raw(20))), Resolved::Image(Tsharp::decode(&raw(21))), Resolved::Image(Tsharp::decode(&raw(22)))]);
    s.class_agnostic = std::sync::Arc::from([0usize, 1, 2]);
    let mut data = vec![7u32; 64];
    for res in 0..3 {
        put_image_class(&s, res, &s.texture(res).unwrap(), &mut data).unwrap();
    }
    let at = |res: usize| 32 + tr::RES_INFO_DWORDS as usize * res + tr::IMAGE_CLASS_INFO as usize;
    assert_eq!((data[at(0)], data[at(1)], data[at(2)]), (2, 1, 0));
    // Only the class word is written: the rest of each block is as it was.
    assert_eq!(data.iter().filter(|&&w| w != 7).count(), 3);
    // An image the stage's code samples with a filter is not class-agnostic: nothing is written.
    s.class_agnostic = std::sync::Arc::from([]);
    let mut other = vec![7u32; 64];
    put_image_class(&s, 0, &s.texture(0).unwrap(), &mut other).unwrap();
    assert!(other.iter().all(|&w| w == 7));
}

#[test]
fn a_class_agnostic_image_takes_the_array_of_its_t_sharps_class_and_a_plain_one_its_only_array() {
    use rdna::translate::NumClass::{Float, Sint, Uint};
    let [f, i, u] = [Float, Sint, Uint].map(|c| tr::bindless_sampled_binding(0, c));
    let slots = vec![(GfxStage::Vertex, 0, f), (GfxStage::Vertex, 0, i), (GfxStage::Vertex, 0, u), (GfxStage::Vertex, 1, f), (GfxStage::Pixel, 0, u)];
    assert_eq!(bindless_binding_of(&slots, GfxStage::Vertex, 0, Some(0)), Some(f));
    assert_eq!(bindless_binding_of(&slots, GfxStage::Vertex, 0, Some(1)), Some(i));
    assert_eq!(bindless_binding_of(&slots, GfxStage::Vertex, 0, Some(2)), Some(u));
    // A plain resource has one array: a T# of another class still names it (the table's own check refuses the view).
    assert_eq!(bindless_binding_of(&slots, GfxStage::Vertex, 1, Some(2)), Some(f));
    assert_eq!(bindless_binding_of(&slots, GfxStage::Pixel, 0, None), Some(u));
    assert_eq!(bindless_binding_of(&slots, GfxStage::Pixel, 1, Some(0)), None);
}

/// The clip word of a vertex stage and the presence word of a pixel stage are the one dword after all the stage's blocks: the SGPR
/// data alone in the plain form, with the bind and table blocks in the fixed layout. A stage is decoded in the plain form, so
/// `StageIo::clip_info` and `presence_at` are the plain form's; `StageIo::fixed_end` is the fixed layout's, where a draw writes both
/// (written at the plain form's place they land on the bind block and the shader reads past the data).
#[test]
fn the_clip_and_presence_words_of_the_fixed_layout_are_after_every_block() {
    // v_interp_p1_f32 v10, v0, attr0.z; v_interp_p2_f32 v10, v1, attr0.z; exp mrt0 v10 done vm; s_endpgm
    let code = rdna::decode_program(&[0xc8280200, 0xc8290201, 0xf800180f, 0x0b0b0b0a, 0xbf810000]).unwrap();
    let plan = rdna::analysis::analyze(&code, 0, 0);
    let io = StageIo::of_plan(0, &plan, false);
    assert_eq!(io.fixed_end as u32, tr::sgpr_data_dwords_bindless(&plan));
    assert_eq!(tr::presence_info_offset(&plan, true), io.fixed_end as u32);
    assert_eq!(tr::clip_info_offset(&plan, true), io.fixed_end as u32);
    assert_eq!(tr::presence_info_offset(&plan, false), tr::sgpr_data_dwords(&plan));
    assert_eq!(tr::ps_data_dwords(&plan, true), io.fixed_end as u32 + 1);
    assert!(io.fixed_end as u32 >= tr::sgpr_data_dwords(&plan) + tr::BIND_INFO_DWORDS * plan.resources.len() as u32);
}

// ---------------------------------------------------------------------------------------------
// The two faces of one draw (`drawstate::faces_differ`, `faces_commute`)
// ---------------------------------------------------------------------------------------------

/// A shadow-style depth-only draw: depth tested and written under `zfunc`, no colour written, polygon offset on both faces with
/// another slope scale for the back face, no culling, D32 float depth (the registers of the saves' 4-2 frame, whose DB_DEPTH_CONTROL
/// is 0x7007e7 and PA_SU_SC_MODE_CNTL 0x1001a48).
fn two_face_regs(zfunc: u32) -> Regs {
    let mut r = regs_with_depth(0x10d0980000, 2 | 4 | (zfunc << 4), false);
    set(&mut r, 0x28238, 0);
    // Dual polygon mode with triangles for both faces, the polygon offset of both faces, no culling.
    set(&mut r, 0x28814, (1 << 3) | (2 << 5) | (2 << 8) | (3 << 11));
    set(&mut r, 0x28B78, 0xE9 | (1 << 8));
    set(&mut r, 0x28B7C, 0);
    set(&mut r, 0x28B80, (-32f32).to_bits());
    set(&mut r, 0x28B84, (-1.1f32).to_bits());
    set(&mut r, 0x28B88, (-17.6f32).to_bits());
    set(&mut r, 0x28B8C, (-1.1f32).to_bits());
    r
}

#[test]
fn a_draw_whose_faces_have_other_state_is_two_draws_when_no_order_of_their_fragments_can_show() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    // The rule: no colour written, the depth under an order-free compare (GREATER_OR_EQUAL is ZFUNC 6), the stencil unchanged.
    let regs = two_face_regs(6);
    assert!(ds::faces_differ(&regs, targets::ctx(&regs, 0x28814), Some(vk::Format::D32_SFLOAT)));
    let sel = ColorSelect::of(&regs, 0);
    let (t, facts) = targets::decode(&regs, sel).unwrap();
    let front = state_of_faces(&regs, &t, &facts, sel, false, Some(ds::FRONT_FACES_ONLY)).unwrap();
    let back = state_of_faces(&regs, &t, &facts, sel, false, Some(ds::BACK_FACES_ONLY)).unwrap();
    assert_eq!((front.cull, back.cull), (vk::CullModeFlags::BACK, vk::CullModeFlags::FRONT));
    assert_eq!((front.depth_bias_enable, back.depth_bias_enable), (true, true));
    // The slope factor is the scale / 16 of each face; the constant factor is the offset word.
    assert_eq!(front.depth_bias.map(f32::from_bits), [-1.1, 0.0, -2.0]);
    assert_eq!(back.depth_bias.map(f32::from_bits), [-1.1, 0.0, -1.1]);
    assert!(ds::faces_commute(&front) && ds::faces_commute(&back));
    // The one-state forms still refuse or approximate: the draw's own state is the front face's bias, and the dual types differ.
    assert_eq!(state(&regs, 0).map(|s| s.cull), Ok(vk::CullModeFlags::NONE));
    let mut lines = regs.clone();
    set(&mut lines, 0x28814, (1 << 3) | (2 << 5) | (1 << 8));
    // PA_SU_LINE_CNTL: a line width of one pixel (8 eighths).
    set(&mut lines, 0x28A08, 8);
    assert!(ds::faces_differ(&lines, targets::ctx(&lines, 0x28814), Some(vk::Format::D32_SFLOAT)));
    assert_eq!(state(&lines, 0).err(), Some(ds::refusal::POLYGON_FACES));
    let lines_back = state_of_faces(&lines, &t, &facts, sel, false, Some(ds::BACK_FACES_ONLY)).unwrap();
    assert_eq!(lines_back.polygon_mode, vk::PolygonMode::LINE);
    // Only one face rasterizing, or the same state for both: one draw.
    let mut culled = regs.clone();
    set(&mut culled, 0x28814, targets::ctx(&regs, 0x28814) | 1);
    assert!(!ds::faces_differ(&culled, targets::ctx(&culled, 0x28814), Some(vk::Format::D32_SFLOAT)));
    let mut same = regs.clone();
    set(&mut same, 0x28B88, (-32f32).to_bits());
    assert!(!ds::faces_differ(&same, targets::ctx(&same, 0x28814), Some(vk::Format::D32_SFLOAT)));
    // No depth attachment: nothing to bias.
    assert!(!ds::faces_differ(&regs, targets::ctx(&regs, 0x28814), None));
}

#[test]
fn the_faces_of_a_draw_commute_only_when_the_state_cannot_show_their_order() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let commute = |regs: &Regs| {
        let sel = ColorSelect::of(regs, 0);
        let (t, facts) = targets::decode(regs, sel).unwrap();
        ds::faces_commute(&state_of_faces(regs, &t, &facts, sel, false, Some(ds::FRONT_FACES_ONLY)).unwrap())
    };
    // The depth compare: the four ordered ones, EQUAL and NEVER leave the same depth whatever the order; ALWAYS and NOT_EQUAL do not.
    for (zfunc, ok) in [(0, true), (1, true), (2, true), (3, true), (4, true), (5, false), (6, true), (7, false)] {
        assert_eq!(commute(&two_face_regs(zfunc)), ok, "zfunc {zfunc}");
    }
    // A fixed-point depth format (D16): the stored value is the format's conversion of the fragment's, which is non-decreasing and
    // leaves the format's own values alone, so the same compares leave the same value whatever the order.
    for (zfunc, ok) in [(0, true), (1, true), (2, true), (3, true), (4, true), (5, false), (6, true), (7, false)] {
        let mut d16 = two_face_regs(zfunc);
        set(&mut d16, 0x28040, 1);
        set(&mut d16, 0x28B78, 0xF0);
        assert!(ds::faces_differ(&d16, targets::ctx(&d16, 0x28814), Some(vk::Format::D16_UNORM)));
        assert_eq!(commute(&d16), ok, "D16 zfunc {zfunc}");
    }
    // A depth that is tested and not written changes nothing at all.
    let mut no_write = two_face_regs(7);
    set(&mut no_write, 0x28800, 2 | (7 << 4));
    assert!(commute(&no_write));
    // A colour written: the last fragment's, or a blend in order.
    let mut colour = two_face_regs(6);
    set(&mut colour, 0x28238, 0xF);
    set(&mut colour, 0x2823C, 0xF);
    set(&mut colour, 0x28714, 0x4);
    let sel = ColorSelect::of(&colour, 1);
    let (t, facts) = targets::decode(&colour, sel).unwrap();
    assert!(!ds::faces_commute(&state_of_faces(&colour, &t, &facts, sel, false, Some(ds::FRONT_FACES_ONLY)).unwrap()));
    // The depth bounds test reads the depth the draw changes.
    let mut bounds = two_face_regs(6);
    set(&mut bounds, 0x28800, 2 | 4 | (6 << 4) | (1 << 3));
    set(&mut bounds, 0x28020, 0f32.to_bits());
    set(&mut bounds, 0x28024, 1f32.to_bits());
    assert!(!commute(&bounds));
    // The stencil: a draw that changes it does not commute (the rig's stencil operations are not KEEP), one that cannot does.
    let mut stencil = regs_with_depth(0x10d0980000, 1 | 2 | 4 | (6 << 4), true);
    for (a, v) in [(0x28238, 0), (0x28814, (1 << 3) | (2 << 5) | (2 << 8) | (3 << 11)), (0x28B78, 0xE9 | (1 << 8)), (0x28B80, 32f32.to_bits()), (0x28B88, 16f32.to_bits())] {
        set(&mut stencil, a, v);
    }
    assert!(!commute(&stencil));
    set(&mut stencil, 0x2842C, 0);
    assert!(commute(&stencil), "all KEEP");
    // A stencil that changes commutes only when the depth is not written, the compares read no stencil, and the operations are
    // of one commuting class: wrapping increments and decrements, inverts, or sets of one value.
    let ops = |front: u32, back: u32, dctl: u32, refm: u32| {
        let mut r = stencil.clone();
        set(&mut r, 0x28800, dctl);
        set(&mut r, 0x2842C, front | (back << 12));
        set(&mut r, 0x28430, refm);
        set(&mut r, 0x28434, refm);
        commute(&r)
    };
    // STENCIL_ENABLE, Z_ENABLE with ZFUNC GREATER_OR_EQUAL, no depth write, back face enabled, both compares ALWAYS.
    let always = 1 | 2 | (6 << 4) | (1 << 7) | (7 << 8) | (7 << 20);
    let (keep, inc_wrap, dec_wrap, inc_clamp, invert, zero, replace) = (0x000, 0x080, 0x090, 0x050, 0x070, 0x010, 0x030);
    assert!(ops(inc_wrap, dec_wrap, always, 0x00FF_00FF), "wrapping add commutes");
    assert!(ops(inc_wrap, keep, always, 0x00FF_00FF));
    assert!(!ops(inc_clamp, dec_wrap, always, 0x00FF_00FF), "a clamp saturates");
    assert!(!ops(inc_wrap, dec_wrap, always, 0x000F_00FF), "a partial write mask: the add carries through bits the mask leaves alone");
    assert!(ops(invert, invert, always, 0x00FF_00FF));
    assert!(!ops(invert, inc_wrap, always, 0x00FF_00FF));
    assert!(!ops(inc_wrap, dec_wrap, always | (1 << 2), 0x00FF_00FF), "the depth is written: which fragments pass depends on the order");
    assert!(!ops(inc_wrap, dec_wrap, (always & !(7 << 8)) | (1 << 8), 0x00FF_00FF), "a LESS compare reads the stencil the draw changes");
    assert!(ops(zero, replace, always, 0x00FF_0000), "ZERO and REPLACE of 0 write the same value");
    assert!(!ops(zero, replace, always, 0x00FF_00FF), "ZERO and REPLACE of 0xFF write different values");
}

#[test]
fn a_draw_with_two_face_states_is_recorded_once_for_each_face_or_once_with_a_named_hole() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let run = |regs: &Regs| {
        let mut r = rig();
        script_textured(&mut r, 0x1000, 0x10_0100);
        assert_eq!(r.auto(regs), Verdict::Done);
        r.close();
        (r.take(), r.holes.0.iter().map(|h| h.name.to_string()).collect::<Vec<_>>())
    };
    // Depth only, GREATER_OR_EQUAL: the draw call twice, with the state of each face in between and none after.
    let (log, holes) = run(&two_face_regs(6));
    assert!(holes.is_empty(), "{holes:?}");
    let at = |what: &str| log.iter().position(|l| l.starts_with(what)).unwrap_or(usize::MAX);
    assert_eq!(count(&log, "draw"), 2, "{log:#?}");
    assert_eq!(count(&log, "state cb1 old false"), 1);
    assert_eq!(count(&log, "state cb1 old true"), 1);
    assert!(log.iter().any(|l| l.starts_with("state cb1 old false") && l.contains("cull BACK") && l.contains("-2.0")), "{log:#?}");
    assert!(log.iter().any(|l| l.starts_with("state cb1 old true") && l.contains("cull FRONT") && l.contains("-1.1")), "{log:#?}");
    assert!(at("state cb1 old false") < at("draw") && at("draw") < at("state cb1 old true"), "{log:#?}");
    assert_eq!(count(&log, "shaders"), 1, "the stages, the bindings and the index are set once");
    // ALWAYS with depth write is order-dependent: one draw (the front face's state) and the named hole.
    let (log, holes) = run(&two_face_regs(7));
    assert_eq!(count(&log, "draw"), 1, "{log:#?}");
    assert_eq!(holes, vec![ds::refusal::DEPTH_BIAS_FACES.to_string()]);
    // A single bias for both faces is one draw and no hole.
    let mut same = two_face_regs(6);
    set(&mut same, 0x28B88, (-32f32).to_bits());
    let (log, holes) = run(&same);
    assert_eq!((count(&log, "draw"), holes.len()), (1, 0), "{log:#?}");
}

/// The colour write conversion bits (CB_COLOR0_INFO BLEND_CLAMP bit 15 and ROUND_MODE bit 18) are not a refusal: the draw is made, with a named
/// hole only where the word differs from the AMD driver rule for the format (`targets::conversion_holes`).
#[test]
fn a_colour_slot_off_the_amd_conversion_rule_is_drawn_with_a_named_hole_and_one_on_the_rule_with_none() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let run = |info: u32, blend: u32| {
        let mut r = rig();
        script_textured(&mut r, 0x1000, 0x10_0100);
        let mut regs = regs_with(0x10d0980000);
        set(&mut regs, 0x28C70, info);
        set(&mut regs, 0x28780, blend);
        assert_eq!(r.auto(&regs), Verdict::Done);
        r.close();
        (count(&r.take(), "draw"), r.holes.0.iter().map(|h| h.name.to_string()).collect::<Vec<_>>())
    };
    let (float, unorm) = ((5 << 2) | (7 << 8), 5 << 2);
    // Float with ROUND_MODE 1 (the game's word): drawn, no hole. With ROUND_MODE 0: drawn, the round hole.
    assert_eq!(run(float | (1 << 18), 0), (1, vec![]));
    assert_eq!(run(float, 0), (1, vec![targets::refusal::ROUND_MODE_OFF.to_string()]));
    // UNORM with ROUND_MODE 0 and the blend on: clamp 1 is the rule; clamp 0 is the hole; the blend off has no clamp to read.
    let blend_on = 1 << 30;
    assert_eq!(run(unorm | (1 << 15), blend_on), (1, vec![]));
    assert_eq!(run(unorm, blend_on), (1, vec![targets::refusal::BLEND_CLAMP_OFF.to_string()]));
    assert_eq!(run(unorm, 0), (1, vec![]));
}

#[test]
fn unchecked_v_sharp_access_forms_share_the_proven_reach() {
    use rdna::translate::fmtplan::Form;
    let make = |oob, forms, proof| {
        let v = Vsharp { base: 0x1000, stride: 16, num_records: 8, dst_sel: 0, format: 0, add_tid: false, deferred: 0, oob_select: oob, raw: [0; 4] };
        let mut s = io(1, Vec::new(), vec![Resolved::Buffer(v)]);
        s.fmt = Arc::new(rdna::translate::fmtplan::FormatPlan { forms, ..Default::default() });
        s.ring_buffer = true;
        s.addressing.on = true;
        s.reach = vec![proof];
        s
    };
    let bound = |s: &StageIo| s.buffer(0).map(|(r, stride, _)| (r.base, r.len, stride));
    for oob in [1, 2] {
        for forms in [vec![], vec![(0, Form::Texel)], vec![(0, Form::Attribute)], vec![(0, Form::Unpacked)]] {
            assert_eq!(bound(&make(oob, forms.clone(), None)), Err(refusal::BUFFER_UNBOUNDED));
            assert_eq!(bound(&make(oob, forms, Some((4, 4)))), Ok((0x1000, 68, 16)));
        }
        let mut read = make(oob, vec![], None);
        let mut notes = Vec::new();
        read.use_null_reads(&mut notes);
        assert_eq!(bound(&read), Ok((0x1000, 0, 16)));
        assert_eq!(notes[0].hole, refusal::BUFFER_UNBOUNDED);
        let mut write = make(oob, vec![], None);
        write.written = vec![true];
        notes.clear();
        write.use_null_reads(&mut notes);
        assert!(notes.is_empty());
        assert_eq!(bound(&write), Err(refusal::BUFFER_UNBOUNDED));
    }
    assert_eq!(bound(&make(3, vec![(0, Form::Texel)], None)), Ok((0x1000, 8, 16)));
}

/// A V# in AMD's swizzled layout (ADD_TID_ENABLE or SWIZZLE_ENABLE: another address formula than the linear one the translated accesses
/// compute, RDNA 2 ISA 8.1, "Swizzled Buffer Addressing") is refused by name in every access form, never bound as a linear one; the same V#
/// with neither bit is bound as it was.
#[test]
fn a_swizzled_v_sharp_is_refused_by_name_never_read_as_a_linear_one() {
    let v = |add_tid: bool, swizzle_en: bool| {
        let mut raw = [0u32; 4];
        raw[1] = u32::from(swizzle_en) << 31;
        Resolved::Buffer(Vsharp { base: 0x1000, stride: 16, num_records: 8, dst_sel: 0, format: 0, add_tid, deferred: 0, oob_select: 3, raw })
    };
    let bound = |r: Resolved| io(1, Vec::new(), vec![r]).buffer(0).map(|(g, s, _)| (g.base, g.len, s));
    assert_eq!(bound(v(false, false)), Ok((0x1000, 8, 16)));
    for (add_tid, swizzle_en) in [(true, false), (false, true), (true, true)] {
        assert_eq!(bound(v(add_tid, swizzle_en)), Err(super::super::fmtbuf::refusal::SWIZZLED_ADDRESSING), "add_tid {add_tid} swizzle_en {swizzle_en}");
    }
}

/// A V# that does not check the byte offset whose stage accesses the analysis bounds (`reach`, from the code's own address math: RDNA2 ISA
/// 8.1.5) is bound as those bytes (`proven_reach`), not as the arena run; a V# that checks the offset, one in AMD's swizzled layout (another
/// address formula) and a resource with no proof get none.
#[test]
fn an_unchecked_v_sharp_whose_accesses_are_bounded_takes_that_reach() {
    let v = |oob: u8, add_tid: bool| Vsharp { base: 0x1000, stride: 16, num_records: 8, dst_sel: 0, format: 0, add_tid, deferred: 0, oob_select: oob, raw: [0; 4] };
    let stage = |reach: Option<(u32, u32)>| {
        let mut s = io(1, Vec::new(), vec![Resolved::Buffer(v(1, false))]);
        s.reach = vec![reach];
        s
    };
    assert_eq!(stage(Some((16, 0))).proven_reach(0, &v(1, false)), Some(16));
    assert_eq!(stage(Some((16, 0))).proven_reach(0, &v(2, false)), Some(16));
    // An access with an index adds the index times the V#'s stride (16 here): 3 * 16 + 8.
    assert_eq!(stage(Some((8, 3))).proven_reach(0, &v(1, false)), Some(56));
    assert_eq!(stage(None).proven_reach(0, &v(1, false)), None);
    assert_eq!(stage(Some((16, 0))).proven_reach(0, &v(3, false)), None);
    assert_eq!(stage(Some((16, 0))).proven_reach(0, &v(0, false)), None);
    assert_eq!(stage(Some((16, 0))).proven_reach(0, &v(1, true)), None);
    assert_eq!(stage(Some((16, 0))).proven_reach(1, &v(1, false)), None);
}

/// The vertex binding of an attribute V# that does not check the byte offset (RDNA2 ISA 8.1, Table 35, OOB_SELECT 1 and 2) is the arena run
/// the draw bound (`unchecked_runs`), whatever bytes the V# states; a V# that checks the offset binds its stated bytes.
#[test]
fn an_unchecked_v_sharps_vertex_binding_ends_at_its_proven_reach() {
    use rdna::translate::fmtplan::{AttrFetch, Form, FormatPlan};
    let stage = |oob: u8, reach: Option<u32>| {
        // Two records of 16 bytes (32 stated bytes for select 0 and 1), format 56 (4 bytes an element).
        let v = Vsharp { base: 0x1000, stride: 16, num_records: 2, dst_sel: 0xFAC, format: 56, add_tid: false, deferred: 0, oob_select: oob, raw: [0; 4] };
        let mut s = io(1, Vec::new(), vec![Resolved::Buffer(v)]);
        let a = AttrFetch { pc: 0, res: 0, location: 0, class: rdna::translate::NumClass::Float, comps: 4, instance: false, base: None, offset: 0, own_format: None };
        s.fmt = std::sync::Arc::new(FormatPlan { forms: vec![(0, Form::Attribute)], attrs: vec![a], ..Default::default() });
        s.ring_buffer = true;
        s.addressing.on = true;
        s.reach = vec![reach.map(|end| (end, 0))];
        s
    };
    let placed = |base: u64, len: u64| (base == 0x1000).then_some(BufRef { buffer: vk::Buffer::null(), offset: 256, len });
    let bound = |s: &StageIo| super::super::vtxin::of_stage(s, &super::super::fmtbuf::Limits::GUARANTEED, None, &placed, &|_| true, false).map(|i| i.buffers);
    for oob in [1u8, 2] {
        assert_eq!(bound(&stage(oob, Some(4096))), Ok(vec![(vk::Buffer::null(), 256, 4096)]), "oob {oob}");
        // A known zero-length view stays empty.
        assert_eq!(bound(&stage(oob, Some(0))), Ok(vec![(vk::Buffer::null(), 256, 0)]), "oob {oob}");
        assert_eq!(bound(&stage(oob, None)), Err(refusal::BUFFER_UNBOUNDED), "no run: oob {oob}");
    }
    assert_eq!(bound(&stage(0, None)), Ok(vec![(vk::Buffer::null(), 256, 32)]));
}

#[path = "../readinplace_draw_tests.rs"]
mod readinplace_draw_tests;

/// Vertex pulling (`vtxin`): a vertex fetch the vertex input unit cannot serve is not refused when the raw route has the V#'s layout: the
/// resource is a raw buffer by device address (`VertexInput::raw`, the layout and the byte-position info block), its Locations are
/// described by one-byte attributes of their class on one binding of no bytes, and the fetches the unit serves keep their input exactly.
mod vertex_pulling {
    use super::*;
    use rdna::translate::fmtplan::{raw_word_of, AttrFetch, Form, FormatPlan};
    use rdna::translate::NumClass;

    const FLOAT4_8: u16 = 56; // four 8-bit components, one dword an element
    fn attr(res: usize, location: u32, class: NumClass, offset: u32) -> AttrFetch {
        AttrFetch { pc: location * 8, res, location, class, comps: 4, instance: false, base: None, offset, own_format: None }
    }
    fn stage(vs: Vec<Vsharp>, attrs: Vec<AttrFetch>) -> StageIo {
        let n = vs.len();
        let mut s = io(1, Vec::new(), vs.into_iter().map(Resolved::Buffer).collect());
        s.fmt = std::sync::Arc::new(FormatPlan { forms: (0..n).map(|r| (r, Form::Attribute)).collect(), attrs, ..Default::default() });
        s
    }
    fn v(base: u64, stride: u32, records: u32, format: u16) -> Vsharp {
        Vsharp { base, stride, num_records: records, dst_sel: 0xFAC, format: format as u8, add_tid: false, deferred: 0, oob_select: 0, raw: [0; 4] }
    }
    fn run(s: &StageIo, l: &super::super::super::fmtbuf::Limits, first: Option<u32>, offset: u64, raw_ok: bool) -> Result<super::super::super::vtxin::VertexInput, &'static str> {
        let placed = move |base: u64, len: u64| (base >= 0x1000).then_some(BufRef { buffer: vk::Buffer::null(), offset: offset + (base - 0x1000), len });
        super::super::super::vtxin::of_stage(s, l, first, &placed, &|_| true, raw_ok)
    }
    fn limits() -> super::super::super::fmtbuf::Limits {
        super::super::super::fmtbuf::Limits::GUARANTEED
    }

    #[test]
    fn a_fetch_the_unit_serves_is_the_unit_input_with_no_raw_resource() {
        let s = stage(vec![v(0x1000, 16, 8, FLOAT4_8)], vec![attr(0, 0, NumClass::Float, 4)]);
        for raw_ok in [false, true] {
            let i = run(&s, &limits(), Some(0), 256, raw_ok).unwrap();
            assert!(i.raw.is_empty(), "raw_ok {raw_ok}");
            assert_eq!(i.bindings.len(), 1);
            assert_eq!(i.attrs.len(), 1);
            assert_eq!(i.buffers, vec![(vk::Buffer::null(), 256 + 4, 128 - 4)]);
        }
    }

    #[test]
    fn a_stride_over_the_devices_limit_is_a_raw_resource_where_the_stage_reads_by_address() {
        let big = limits().max_binding_stride + 4;
        let s = stage(vec![v(0x1000, big, 4, FLOAT4_8)], vec![attr(0, 3, NumClass::Float, 0)]);
        assert_eq!(run(&s, &limits(), Some(0), 256, false).map(|_| ()), Err("vertex_stride_over_limit"));
        let i = run(&s, &limits(), Some(0), 256, true).unwrap();
        let (layout, _) = raw_word_of(FLOAT4_8).unwrap();
        assert_eq!(i.raw.len(), 1);
        assert_eq!((i.raw[0].res, i.raw[0].layout, i.raw[0].info.stride, i.raw[0].info.count), (0, layout, big, 4));
        // The Location is described by a one-byte attribute of its class on a binding of no bytes with stride 0.
        assert_eq!(i.attrs.iter().map(|a| (a.location, a.format, a.offset)).collect::<Vec<_>>(), vec![(3, vk::Format::R8_UNORM, 0)]);
        assert_eq!(i.bindings, vec![super::super::super::vtxin::Binding { binding: 0, stride: 0, instance: false }]);
        assert_eq!(i.buffers, vec![(vk::Buffer::null(), 256, 0)]);
    }

    #[test]
    fn each_refusal_of_the_vertex_input_unit_is_served_by_the_raw_route() {
        let l = limits();
        // A fetch of a class the V#'s format does not have (the code uses the float format's value as an integer).
        let s = stage(vec![v(0x1000, 16, 8, FLOAT4_8)], vec![attr(0, 0, NumClass::Uint, 0)]);
        assert_eq!(run(&s, &l, Some(0), 256, false).map(|_| ()), Err("vertex_attr_class_mismatch"));
        let i = run(&s, &l, Some(0), 256, true).unwrap();
        assert_eq!((i.raw.len(), i.attrs[0].format), (1, vk::Format::R8_UINT));
        // An address that is not a multiple of the component size (a 4-byte component at byte 2 of a range at a multiple of 4).
        let s = stage(vec![v(0x1000, 16, 8, 0x16)], vec![attr(0, 0, NumClass::Float, 2)]);
        if let Err(why) = run(&s, &l, Some(0), 256, false) {
            assert_eq!(why, "vertex_fetch_misaligned");
            assert_eq!(run(&s, &l, Some(0), 256, true).map(|i| i.raw.len()), Ok(1));
        }
        // An instance-rate fetch whose first instance the draw does not know (the GPU reads the arguments).
        let mut a = attr(0, 0, NumClass::Float, 0);
        a.instance = true;
        let s = stage(vec![v(0x1000, 16, 8, FLOAT4_8)], vec![a]);
        assert_eq!(run(&s, &l, None, 256, false).map(|_| ()), Err("vertex_first_instance"));
        assert_eq!(run(&s, &l, None, 256, true).map(|i| i.raw.len()), Ok(1));
        // An id plus a user word that is negative as an `i32`.
        let mut a = attr(0, 0, NumClass::Float, 0);
        a.base = Some(rdna::translate::export_class::IX_USER_BASE + 2);
        let mut s = stage(vec![v(0x1000, 16, 8, FLOAT4_8)], vec![a]);
        s.sgpr_data[2] = 0xFFFF_FFFB;
        assert_eq!(run(&s, &l, Some(0), 256, false).map(|_| ()), Err("vertex_base_negative"));
        assert_eq!(run(&s, &l, Some(0), 256, true).map(|i| i.raw.len()), Ok(1));
    }

    #[test]
    fn a_class_of_no_one_kind_describes_all_three_locations_of_a_raw_resource() {
        let big = limits().max_binding_stride + 4;
        let s = stage(vec![v(0x1000, big, 4, FLOAT4_8)], vec![attr(0, 0, NumClass::Any, 0)]);
        let i = run(&s, &limits(), Some(0), 256, true).unwrap();
        assert_eq!(i.attrs.iter().map(|a| (a.location, a.format)).collect::<Vec<_>>(), vec![(0, vk::Format::R8_UNORM), (1, vk::Format::R8_SINT), (2, vk::Format::R8_UINT)]);
    }

    #[test]
    fn more_bindings_than_the_device_takes_move_resources_to_the_raw_route_until_the_rest_fit() {
        let mut l = limits();
        l.max_bindings = 1;
        let vs: Vec<_> = (0..2).map(|k| v(0x1000 + 0x1000 * k, 16, 8, FLOAT4_8)).collect();
        let s = stage(vs, (0..2).map(|k| attr(k as usize, k, NumClass::Float, 0)).collect());
        assert_eq!(run(&s, &l, Some(0), 256, false).map(|_| ()), Err("vertex_input_over_limit"));
        // The resources with the highest numbers go raw first; the one binding the device allows is then the fake attributes' (no bytes).
        let i = run(&s, &l, Some(0), 256, true).unwrap();
        assert_eq!(i.raw.iter().map(|r| r.res).collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(i.bindings.len(), 1);
        assert_eq!(i.attrs.len(), 2);
        // One binding is enough for the second resource when the first is the one the unit keeps: only the last goes raw.
        let mut l = limits();
        l.max_bindings = 2;
        let s = stage((0..3).map(|k| v(0x1000 + 0x1000 * k, 16, 8, FLOAT4_8)).collect(), (0..3).map(|k| attr(k as usize, k, NumClass::Float, 0)).collect());
        let i = run(&s, &l, Some(0), 256, true).unwrap();
        assert_eq!(i.raw.iter().map(|r| r.res).collect::<Vec<_>>(), vec![1, 2]);
        assert_eq!(i.bindings.len(), 2);
    }

    /// A stage translated for no device limit (`StageIo::input_limit` None, or one above the device's) that has an attribute past the device's
    /// vertex input Locations is refused by name: its shader declares an input there, which Vulkan does not allow (Location below
    /// `maxVertexInputAttributes`).
    #[test]
    fn a_stage_translated_for_no_limit_with_more_attributes_than_the_device_takes_is_refused_by_name() {
        let mut l = limits();
        l.max_attributes = 2;
        let mut s = stage((0..3).map(|k| v(0x1000 + 0x1000 * k, 16, 8, FLOAT4_8)).collect(), (0..3).map(|k| attr(k as usize, k, NumClass::Float, 0)).collect());
        for limit in [None, Some(3)] {
            s.input_limit = limit;
            for raw_ok in [false, true] {
                assert_eq!(run(&s, &l, Some(0), 256, raw_ok).map(|_| ()), Err("vertex_input_over_limit"), "limit {limit:?} raw_ok {raw_ok}");
            }
        }
    }

    /// A stage translated for the device's limit (`Spec::vertex_input_limit`) has no input variable past it: the resources with such an
    /// attribute are raw buffers (the whole resource), the ones whose attributes all fit keep the unit, and no Location at or past the limit
    /// is described.
    #[test]
    fn attributes_past_the_device_locations_are_pulled_by_device_address() {
        let mut l = limits();
        l.max_attributes = 3;
        // Resource 0 has Locations 0 and 1 (both under the limit), resource 1 has Locations 2 and 3 (the second is past it), resource 2 has
        // Location 4 (past it).
        let attrs = vec![attr(0, 0, NumClass::Float, 0), attr(0, 1, NumClass::Float, 4), attr(1, 2, NumClass::Float, 0), attr(1, 3, NumClass::Float, 4), attr(2, 4, NumClass::Float, 0)];
        let mut s = stage((0..3).map(|k| v(0x1000 + 0x1000 * k, 16, 8, FLOAT4_8)).collect(), attrs);
        s.input_limit = Some(3);
        assert_eq!(run(&s, &l, Some(0), 256, false).map(|_| ()), Err("vertex_input_over_limit"));
        let i = run(&s, &l, Some(0), 256, true).unwrap();
        assert_eq!(i.raw.iter().map(|r| r.res).collect::<Vec<_>>(), vec![1, 2]);
        // The unit keeps resource 0 (Locations 0 and 1); the raw resource 1's Location 2 is described by a one-byte attribute on the shared
        // binding of no bytes; Locations 3 and 4 are no input of the shader and so no description.
        assert_eq!(i.attrs.iter().map(|a| a.location).collect::<Vec<_>>(), vec![0, 1, 2]);
        assert!(i.attrs.iter().all(|a| a.location < 3));
        assert_eq!(i.bindings.len(), 2);
        assert_eq!(i.attrs[2].format, vk::Format::R8_UNORM);
        // A stage whose attributes are all past the limit describes nothing for them and binds nothing extra.
        let s2 = {
            let mut s = stage(vec![v(0x1000, 16, 8, FLOAT4_8)], vec![attr(0, 3, NumClass::Float, 0)]);
            s.input_limit = Some(3);
            s
        };
        let i = run(&s2, &l, Some(0), 256, true).unwrap();
        assert_eq!((i.raw.len(), i.attrs.len(), i.bindings.len()), (1, 0, 0));
        // A class of no one kind takes three Locations; one of them past the limit takes the whole access out of the inputs.
        let mut s3 = stage(vec![v(0x1000, 16, 8, FLOAT4_8)], vec![attr(0, 1, NumClass::Any, 0)]);
        s3.input_limit = Some(3);
        let i = run(&s3, &l, Some(0), 256, true).unwrap();
        assert_eq!((i.raw.len(), i.attrs.len()), (1, 0));
    }

    /// The same stage on a device with room for all of its attributes is the unit's, exactly as before (must change nothing).
    #[test]
    fn a_stage_whose_attributes_all_fit_is_unchanged_by_the_limit() {
        let attrs: Vec<_> = (0..3).map(|k| attr(k as usize, k, NumClass::Float, 0)).collect();
        let mut s = stage((0..3).map(|k| v(0x1000 + 0x1000 * k, 16, 8, FLOAT4_8)).collect(), attrs);
        let none = run(&s, &limits(), Some(0), 256, true).unwrap();
        s.input_limit = Some(limits().max_attributes);
        assert_eq!(run(&s, &limits(), Some(0), 256, true).unwrap(), none);
        assert!(none.raw.is_empty());
        assert_eq!(none.attrs.len(), 3);
    }

    #[test]
    fn a_format_with_no_form_keeps_the_name_the_unit_gave() {
        use super::super::super::fmtbuf::{map, IDENTITY};
        // (Every format the unit maps has a raw layout, and so has every packed one, covdesc2v2: what is left of a 7-bit FORMAT is the ids no source names.)
        let id = (0u16..128).find(|&id| rdna::format::gfx10(id).is_none() && id != 0 && map(id, IDENTITY).is_err() && raw_word_of(id).is_none()).expect("a format neither route has");
        let s = stage(vec![v(0x1000, 16, 8, id)], vec![attr(0, 0, NumClass::Float, 0)]);
        for raw_ok in [false, true] {
            assert_eq!(run(&s, &limits(), Some(0), 256, raw_ok).map(|_| ()), Err("buffer_format_unsupported"), "raw_ok {raw_ok}");
        }
    }

    #[test]
    fn a_format_the_card_has_no_vertex_buffer_for_is_a_raw_resource() {
        let s = stage(vec![v(0x1000, 16, 8, FLOAT4_8)], vec![attr(0, 0, NumClass::Float, 0)]);
        let placed = |base: u64, len: u64| (base >= 0x1000).then_some(BufRef { buffer: vk::Buffer::null(), offset: 256, len });
        let none = |_: vk::Format| false;
        let of = |raw_ok| super::super::super::vtxin::of_stage(&s, &limits(), Some(0), &placed, &none, raw_ok);
        assert_eq!(of(false).map(|_| ()), Err("buffer_format_unsupported"));
        let i = of(true).unwrap();
        assert_eq!(i.raw.len(), 1);
        assert_eq!(i.raw[0].layout, raw_word_of(FLOAT4_8).unwrap().0);
    }

    #[test]
    fn a_base_that_is_not_a_dword_multiple_keeps_the_name() {
        let big = limits().max_binding_stride + 4;
        let s = stage(vec![v(0x1000, big, 4, FLOAT4_8)], vec![attr(0, 0, NumClass::Float, 0)]);
        assert_eq!(run(&s, &limits(), Some(0), 258, true).map(|_| ()), Err("vertex_stride_over_limit"));
    }
}

/// VUID-vkCmdDraw-None-08687: a draw binds the geometry stage too (null: the programs have none) when the device enables
/// geometryShader, and binds two stages when it does not.
#[test]
fn a_draw_binds_the_geometry_stage_empty_when_the_device_has_it() {
    let (vs, ps) = (vk::ShaderEXT::from_raw(1), vk::ShaderEXT::from_raw(2));
    let (stages, shaders, len) = graphics_binds(vs, Some(ps), true, vk::ShaderEXT::null(), false);
    assert_eq!(len, 3);
    assert_eq!(&stages[..len], &[vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT, vk::ShaderStageFlags::GEOMETRY]);
    assert_eq!(&shaders[..len], &[vs, ps, vk::ShaderEXT::null()]);
    let (_, shaders, len) = graphics_binds(vs, None, false, vk::ShaderEXT::null(), false);
    assert_eq!((len, shaders[1]), (2, vk::ShaderEXT::null()));
}

/// A device that enables the mesh stage binds it too (null) for a draw that is not a mesh draw, and a mesh draw binds the mesh object with the vertex
/// and geometry stages empty; a device without the mesh stage binds exactly what it did (`vertex_binds_unchanged_without_mesh`).
#[test]
fn the_mesh_stage_is_bound_empty_for_a_vertex_draw_and_by_object_for_a_mesh_draw() {
    use vk::ShaderStageFlags as S;
    let (vs, ps, ms) = (vk::ShaderEXT::from_raw(1), vk::ShaderEXT::from_raw(2), vk::ShaderEXT::from_raw(3));
    let null = vk::ShaderEXT::null();
    // A vertex draw.
    for (geometry, want_stages, want_shaders) in [
        (true, vec![S::VERTEX, S::FRAGMENT, S::GEOMETRY, S::MESH_EXT], vec![vs, ps, null, null]),
        (false, vec![S::VERTEX, S::FRAGMENT, S::MESH_EXT], vec![vs, ps, null]),
    ] {
        let (stages, shaders, len) = graphics_binds(vs, Some(ps), geometry, vk::ShaderEXT::null(), true);
        assert_eq!((&stages[..len], &shaders[..len]), (&want_stages[..], &want_shaders[..]), "geometry {geometry}");
    }
    // A mesh draw: the vertex stage (and the geometry stage) null, the mesh stage the object.
    let (stages, shaders, len) = mesh_binds(ms, Some(ps), true);
    assert_eq!((&stages[..len], &shaders[..len]), (&[S::VERTEX, S::FRAGMENT, S::GEOMETRY, S::MESH_EXT][..], &[null, ps, null, ms][..]));
    let (stages, shaders, len) = mesh_binds(ms, None, false);
    assert_eq!((&stages[..len], &shaders[..len]), (&[S::VERTEX, S::FRAGMENT, S::MESH_EXT][..], &[null, null, ms][..]));
    // Without the mesh stage the lists are the vertex draw's of before.
    let (stages, shaders, len) = graphics_binds(vs, Some(ps), false, vk::ShaderEXT::null(), false);
    assert_eq!((&stages[..len], &shaders[..len]), (&[S::VERTEX, S::FRAGMENT][..], &[vs, ps][..]));
}

/// With tessellationShader enabled a draw binds the control and evaluation stages too, null for every draw that is not a tessellation draw; with it off
/// the call is as it was (`graphics_binds`' stages and shaders). The bind the draw records is `Capabilities::bind_list` (one rule for the walk and the lane).
#[test]
fn graphics_binds_add_empty_tess_stages_only_where_enabled() {
    use crate::gpu::native_pass::direct::device::Capabilities;
    let (vs, ps) = (vk::ShaderEXT::from_raw(1), vk::ShaderEXT::from_raw(2));
    let (tcs, tes) = (vk::ShaderEXT::from_raw(3), vk::ShaderEXT::from_raw(4));
    let null = vk::ShaderEXT::null();
    for geometry in [false, true] {
        for pixel in [Some(ps), None] {
            let (old_stages, old_shaders, old_len) = graphics_binds(vs, pixel, geometry, null, false);
            let off = Capabilities { geometry_shader: geometry, tessellation: false, ..Capabilities::OFF };
            let (stages, shaders, len) = off.bind_list(vs, pixel.unwrap_or_default(), null, (null, null), null);
            assert_eq!((&stages[..len], &shaders[..len]), (&old_stages[..old_len], &old_shaders[..old_len]), "tessellation off is the old call");
            let on = Capabilities { geometry_shader: geometry, tessellation: true, ..Capabilities::OFF };
            let (stages, shaders, len) = on.bind_list(vs, pixel.unwrap_or_default(), null, (null, null), null);
            assert_eq!(len, old_len + 2);
            assert_eq!(&stages[old_len..len], &[vk::ShaderStageFlags::TESSELLATION_CONTROL, vk::ShaderStageFlags::TESSELLATION_EVALUATION]);
            assert_eq!(&stages[..old_len], &old_stages[..old_len]);
            assert_eq!(&shaders[old_len..len], &[null, null], "every draw that is not a tessellation draw binds them empty");
            let (_, shaders, len) = on.bind_list(vs, pixel.unwrap_or_default(), null, (tcs, tes), null);
            assert_eq!(&shaders[len - 2..len], &[tcs, tes]);
        }
    }
}

/// VUID-vkCmdBeginRendering-pRenderingInfo-09592 (and 09588, 09590): the rendering info's layouts are the recorder's own for the
/// uses the instance declares, never another value.
#[test]
fn the_rendering_layouts_are_the_recorders_layouts() {
    use crate::gpu::native_frame::issue::barrier::layout_of;
    let both = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    let color = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
    assert_eq!(rendering_layouts(DepthForm::Attachment), (color, vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL));
    assert_eq!(rendering_layouts(DepthForm::ReadOnly), (color, vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL));
    assert_eq!(rendering_layouts(DepthForm::StencilWritable), (color, vk::ImageLayout::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL));
    assert_eq!(rendering_layouts(DepthForm::DepthWritable), (color, vk::ImageLayout::DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL));
    for form in [DepthForm::Attachment, DepthForm::ReadOnly, DepthForm::StencilWritable, DepthForm::DepthWritable] {
        assert_eq!(rendering_layouts(form).0, layout_of(Use::Color, vk::ImageAspectFlags::COLOR));
        assert_eq!(rendering_layouts(form).1, layout_of(depth_use(form), both));
        // The form's own layout (`DepthForm::layout`, None: the plain attachment) is the one the rendering info names.
        assert_eq!(form.layout().unwrap_or(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL), rendering_layouts(form).1);
    }
}

// ---------------------------------------------------------------------------------------------
// Second forms of the pixel program (`forms`)
// ---------------------------------------------------------------------------------------------

/// A pixel stage that exports slots 0 and 1, with slot 0 written by the stored form as float or unsigned only (the signed class
/// was dropped to fit the device's Locations, `rdna::translate::mrt_fit`), and the source a second form is made from.
fn splitting_stage(dual_slot1: bool) -> StageIo {
    let mut ps = io(0xbb, Vec::new(), Vec::new());
    ps.mrt_mask = if dual_slot1 { 0b11 } else { 0b1 };
    ps.mrt_split = 1;
    ps.mrt_classes[0] = 0b101;
    ps.mrt_at = [0, 2, 3, 4, 5, 6, 7, 8];
    ps.mrt_count = 2;
    ps.form = Some(super::super::forms::tests::exporting([rdna::translate::MrtSpec::default(); 8]));
    ps
}

fn script_form(r: &mut Rig, ps: StageIo) {
    let vs = io(0xaa, Vec::new(), Vec::new());
    *r.script.borrow_mut() = Some(Ok((vs, Some(ps))));
    r.store = Store(Ok(program(Vec::new(), true)));
    ASKED_FORMS.with(|a| a.borrow_mut().clear());
}

fn a_form(pixel: u64, map: super::super::forms::MrtMap, mrt: crate::gpu::native_pass::direct::store_id::MrtClasses) -> super::super::forms::Form {
    let mut p = (*program(Vec::new(), true)).clone();
    p.pixel = Some(vk::ShaderEXT::from_raw(pixel));
    p.form = Some(map);
    p.mrt = mrt;
    super::super::forms::Form::Ready(Arc::new(p))
}

#[test]
fn a_sint_target_on_a_slot_the_stored_form_dropped_draws_through_its_second_form() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    use super::super::forms::{FormKey, MrtMap};
    use crate::gpu::native_pass::direct::store_id::MrtClass;
    let mut r = rig();
    script_form(&mut r, splitting_stage(false));
    let mut regs = regs_with(0x10d0980000);
    // CB_COLOR0_INFO: FORMAT 4 (32 bit), NUMBER_TYPE 5 (SINT).
    set(&mut regs, 0x28C70, (4 << 2) | (5 << 8) | (1 << 18));
    // The form writes slot 0 as the one signed output at Location 0.
    let map = MrtMap { split: 0, classes: [0b010, 0, 0, 0, 0, 0, 0, 0], at: [0, 1, 2, 3, 4, 5, 6, 7], count: 1, dual: false };
    FORM_ANSWER.with(|a| *a.borrow_mut() = Some(a_form(77, map, [Some(MrtClass::Sint), None, None, None, None, None, None, None])));
    assert_eq!(r.auto(&regs), Verdict::Done);
    r.close();
    let log = r.take();
    assert!(log.iter().any(|l| l == "shaders 11 Some(77)"), "the form's pixel object is bound: {log:#?}");
    assert!(log.iter().any(|l| l == "locations [0]"), "{log:#?}");
    let asked = ASKED_FORMS.with(|a| a.borrow().clone());
    assert_eq!(asked.len(), 1);
    assert_eq!((asked[0].classes, asked[0].dual, asked[0].pixel), (FormKey::pack([(0, 1)]), false, 0xbb));
    // A form still being built holds the draw back by name; a refused one is refused by its name; neither records anything.
    for (answer, name) in [(super::super::forms::Form::Pending, "form_pending"), (super::super::forms::Form::Refused("second_form_translate_failed"), "second_form_translate_failed")] {
        let mut r = rig();
        script_form(&mut r, splitting_stage(false));
        FORM_ANSWER.with(|a| *a.borrow_mut() = Some(answer));
        assert_eq!(r.auto(&regs), Verdict::Skip(name));
        assert!(r.take().iter().all(|l| !l.starts_with("shaders") && !l.starts_with("draw")));
    }
    // A target of a class the stored form kept (float, unsigned) asks for no form and uses the stored objects with its Location map.
    for info in [(5 << 2) | (7 << 8) | (1 << 18), (4 << 2) | (4 << 8) | (1 << 18)] {
        let mut regs = regs.clone();
        set(&mut regs, 0x28C70, info);
        let mut r = rig();
        script_form(&mut r, splitting_stage(false));
        assert_eq!(r.auto(&regs), Verdict::Done);
        r.close();
        let log = r.take();
        assert!(log.iter().any(|l| l == "shaders 11 Some(12)"), "{info:#x}: {log:#?}");
        assert!(ASKED_FORMS.with(|a| a.borrow().is_empty()));
    }
}

/// covcb2t2r2b: a packed colour target (8_8_8_8 USCALED: no Vulkan format has its bytes) draws through the pixel stage's second form whose key
/// carries the CB's pack code for its slot, the form writes one unsigned output; data of the class its number type does not read is
/// `mrt_class_mismatch`; a target of a Vulkan format asks for no form (the draw as it was).
#[test]
fn a_packed_target_draws_through_the_form_that_packs_its_bytes() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    use super::super::forms::MrtMap;
    use crate::gpu::native_pass::direct::store_id::MrtClass;
    let regs = {
        let mut regs = regs_with(0x10d0980000);
        // CB_COLOR0_INFO: FORMAT 10 (8_8_8_8), NUMBER_TYPE 2 (USCALED).
        set(&mut regs, 0x28C70, (10 << 2) | (2 << 8) | (1 << 18));
        regs
    };
    let mut r = rig();
    script_form(&mut r, splitting_stage(false));
    let map = MrtMap { split: 0, classes: [0b100, 0, 0, 0, 0, 0, 0, 0], at: [0, 1, 2, 3, 4, 5, 6, 7], count: 1, dual: false };
    FORM_ANSWER.with(|a| *a.borrow_mut() = Some(a_form(79, map, [Some(MrtClass::Uint), None, None, None, None, None, None, None])));
    assert_eq!(r.auto(&regs), Verdict::Done);
    r.close();
    let log = r.take();
    assert!(log.iter().any(|l| l == "shaders 11 Some(79)"), "the form's pixel object is bound: {log:#?}");
    let asked = ASKED_FORMS.with(|a| a.borrow().clone());
    assert_eq!(asked.len(), 1);
    assert_eq!((asked[0].classes, asked[0].dual), (0, false));
    assert_eq!(asked[0].swz[0], rdna::translate::cbpack::code_of(10, 2, 0, 0));
    assert_eq!(asked[0].swz[1..], [0u32; 7]);
    // A SINT 10_10_10_2 target reads signed data; the program's slot writes float or unsigned only.
    let mut sint = regs.clone();
    set(&mut sint, 0x28C70, (8 << 2) | (5 << 8) | (1 << 18));
    let mut r = rig();
    script_form(&mut r, splitting_stage(false));
    assert_eq!(r.auto(&sint), Verdict::Skip("mrt_class_mismatch"));
    assert!(ASKED_FORMS.with(|a| a.borrow().is_empty()));
    // Must change nothing: an 8_8_8_8 UNORM target (a Vulkan format) asks for no form.
    let mut plain = regs.clone();
    set(&mut plain, 0x28C70, (10 << 2) | (1 << 18));
    let mut r = rig();
    script_form(&mut r, splitting_stage(false));
    assert_eq!(r.auto(&plain), Verdict::Done);
    assert!(ASKED_FORMS.with(|a| a.borrow().is_empty()));
}

/// The CB_BLEND0_CONTROL of a draw whose blend is `ONE` over `SRC1_COLOR` (selector 15), enabled.
const DUAL_BLEND: u32 = 1 | (15 << 8) | (1 << 30);

#[test]
fn a_blend_that_reads_the_second_source_draws_through_the_dual_source_form() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    use super::super::forms::MrtMap;
    let mut r = rig();
    script_form(&mut r, splitting_stage(true));
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x28780, DUAL_BLEND);
    let map = MrtMap { split: 0, classes: [1, 1, 0, 0, 0, 0, 0, 0], at: [0, 0, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX], count: 1, dual: true };
    FORM_ANSWER.with(|a| *a.borrow_mut() = Some(a_form(78, map, [None; 8])));
    assert_eq!(r.auto(&regs), Verdict::Done);
    r.close();
    let log = r.take();
    assert!(log.iter().any(|l| l == "shaders 11 Some(78)"), "{log:#?}");
    // Only attachment 0 is read, at Location 0.
    assert!(log.iter().any(|l| l == "locations [0]"), "{log:#?}");
    let asked = ASKED_FORMS.with(|a| a.borrow().clone());
    // Slot 0 of the stored form is a split slot: the draw's target class (float) types it.
    assert_eq!((asked.len(), asked[0].dual, asked[0].class_of(0)), (1, true, Some(0)));
}

/// covcb2b2: a draw whose FORCE_DST_ALPHA_1 alpha equation is not a Vulkan equation alone (here ONE over ONE_MINUS_SRC_ALPHA, ADD, beside a colour
/// equation that reads no source alpha) asks the store for the alpha fold form of the program with the fold the equation gives (`fold_need`), the
/// slot typed float; with the bit clear, or an equation Vulkan serves, the stored form serves it and no form is asked for.
#[test]
fn a_forced_alpha_equation_no_equation_serves_draws_through_the_fold_form() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    use super::super::forms::{FormKey, MrtMap};
    use crate::gpu::native_pass::direct::store_id::MrtClass;
    use rdna::translate::{AlphaFold, FoldFactor, FoldOp, FoldRgb};
    let rgba = (10 << 2) | (1 << 15);
    // ENABLE (bit 30), SEPARATE_ALPHA_BLEND (bit 29); colour ONE / ZERO / ADD; alpha ONE / ONE_MINUS_SRC_ALPHA (5) / ADD.
    let over_alpha = (1 << 30) | (1 << 29) | 1 | (1 << 16) | (5 << 24);
    let run = |attrib: u32, control: u32, mask: u32, rop3: u32, degamma: bool| {
        let mut r = rig();
        script_form(&mut r, splitting_stage(false));
        let mut regs = regs_with(0x10d0980000);
        set(&mut regs, 0x28C70, rgba);
        set(&mut regs, 0x28C74, attrib);
        set(&mut regs, 0x28780, control);
        set(&mut regs, 0x28808, 0x0000_0010 | (rop3 << 16) | (u32::from(degamma) << 3));
        set(&mut regs, 0x28238, mask);
        set(&mut regs, 0x2823C, mask);
        let map = MrtMap { split: 0, classes: [0b001, 0, 0, 0, 0, 0, 0, 0], at: [0, 1, 2, 3, 4, 5, 6, 7], count: 1, dual: false };
        FORM_ANSWER.with(|a| *a.borrow_mut() = Some(a_form(79, map, [Some(MrtClass::Float), None, None, None, None, None, None, None])));
        let verdict = r.auto(&regs);
        r.close();
        (verdict, r.take(), ASKED_FORMS.with(|a| a.borrow().clone()))
    };
    let one = FoldFactor { constant: 1f32.to_bits(), slope: 0, second: 0 };
    let one_minus_a = FoldFactor { constant: 1f32.to_bits(), slope: (-1f32).to_bits(), second: 0 };
    let slot0 = |k: &super::super::forms::FormKey| k.fold.and_then(|s| s.get(0));
    let (verdict, log, asked) = run(1 << 17, over_alpha, 0xF, 0xCC, false);
    assert_eq!(verdict, Verdict::Done, "{log:#?}");
    assert!(log.iter().any(|l| l == "shaders 11 Some(79)"), "the fold form's pixel object is bound: {log:#?}");
    assert_eq!(asked.len(), 1);
    assert_eq!((asked[0].classes, asked[0].dual, asked[0].pixel), (FormKey::pack([(0, 0)]), false, 0xbb));
    assert_eq!(slot0(&asked[0]), Some(AlphaFold { slot: 0, clamp: 1, op: FoldOp::Add, src: one, dst: one_minus_a, rgb_saturate: false, srgb: 0, carry: false, rgb_mul: FoldRgb::None }));
    // Must change nothing: the bit clear, the alpha not written, or no blend asks for no fold and draws with the stored objects.
    for (attrib, control, mask) in [(0, over_alpha, 0xF), (1 << 17, over_alpha, 0x7), (1 << 17, 0, 0xF)] {
        let (verdict, log, asked) = run(attrib, control, mask, 0xCC, false);
        assert_eq!(verdict, Verdict::Done, "{attrib:#x} {control:#x} {mask:#x}");
        assert!(log.iter().any(|l| l == "shaders 11 Some(12)"), "{attrib:#x} {control:#x} {mask:#x}: {log:#?}");
        assert!(asked.iter().all(|k| k.fold.is_none()), "{attrib:#x} {control:#x} {mask:#x}: {asked:?}");
    }
    // The program's own second source beside an alpha fold (colour ONE / SRC1_COLOR, alpha ONE / ONE_MINUS_SRC_ALPHA): the dual-source form with the
    // fold on slot 0 (the key is the program's own dual, not a carry).
    {
        let mut r = rig();
        script_form(&mut r, splitting_stage(true));
        let mut regs = regs_with(0x10d0980000);
        set(&mut regs, 0x28C70, rgba);
        set(&mut regs, 0x28C74, 1 << 17);
        set(&mut regs, 0x28780, DUAL_BLEND | (1 << 29) | (1 << 16) | (5 << 24));
        let map = MrtMap { split: 0, classes: [1, 1, 0, 0, 0, 0, 0, 0], at: [0, 0, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX], count: 1, dual: true };
        FORM_ANSWER.with(|a| *a.borrow_mut() = Some(a_form(78, map, [None; 8])));
        assert_eq!(r.auto(&regs), Verdict::Done);
        let asked = ASKED_FORMS.with(|a| a.borrow().clone());
        assert_eq!(asked.len(), 1);
        assert_eq!((asked[0].dual, slot0(&asked[0]).map(|f| (f.slot, f.carry, f.op))), (true, Some((0, false, FoldOp::Add))));
    }
    // A colour factor that reads the source alpha beside an alpha fold (the common over blend: SRC_ALPHA, ONE_MINUS_SRC_ALPHA): the fold form
    // carries the source alpha as the second source (`AlphaFold::carry`), the slot is the dual-source layout, and the key is not the program's own dual.
    let reads_alpha = (1 << 30) | (1 << 29) | 4 | (5 << 8) | (1 << 16) | (5 << 24);
    let (verdict, log, asked) = run(1 << 17, reads_alpha, 0xF, 0xCC, false);
    assert_eq!(verdict, Verdict::Done, "{log:#?}");
    assert_eq!(asked.len(), 1);
    assert_eq!((asked[0].dual, slot0(&asked[0]).map(|f| (f.carry, f.op, f.rgb_mul))), (false, Some((true, FoldOp::Add, FoldRgb::SrcAlpha))));
    // An alpha that is not written carries nothing (the colour factors read the program's own alpha); a fold of an equation with no source-alpha
    // colour factor carries nothing either (the first case above: carry false).
    let (_, _, asked) = run(1 << 17, reads_alpha, 0x7, 0xCC, false);
    assert!(asked.iter().all(|k| k.fold.is_none()), "{asked:?}");
    // The carry form is the dual-source layout of slot 0: a later target the draw writes is refused by the dual-source name, no form asked for.
    {
        let mut r = rig();
        let mut ps = splitting_stage(true);
        ps.mrt_mask = 0b11;
        script_form(&mut r, ps);
        let mut regs = regs_with(0x10d0980000);
        bind_slots(&mut regs, 2);
        set(&mut regs, 0x28C70, rgba);
        set(&mut regs, 0x28C74, 1 << 17);
        set(&mut regs, 0x28780, reads_alpha);
        assert_eq!(r.auto(&regs), Verdict::Skip(ds::refusal::BLEND_DUAL_OTHER_TARGET_WRITTEN));
        assert!(ASKED_FORMS.with(|a| a.borrow().is_empty()));
    }
    // covcb2b3: a colour factor that reads the source alpha on the SOURCE side (SRC_ALPHA, ONE) is made in the pixel stage (`AlphaFold::rgb_mul`): no carry,
    // no second source, the stored layout (key not dual).
    let premult = (1 << 30) | (1 << 29) | 4 | (1 << 8) | (1 << 16) | (5 << 24);
    let (verdict, log, asked) = run(1 << 17, premult, 0xF, 0xCC, false);
    assert_eq!(verdict, Verdict::Done, "{log:#?}");
    assert_eq!(asked.len(), 1);
    assert_eq!((asked[0].dual, slot0(&asked[0]).map(|f| (f.carry, f.rgb_mul, f.second_used()))), (false, Some((false, FoldRgb::SrcAlpha, false))));
    // covcb2b3 case 2: an alpha factor that reads the second source (alpha ONE / SRC1_ALPHA, ADD): the fold reads the program's export 1 in the pixel stage
    // (`AlphaFold::second_used`), the draw's equation reads no second source, and the key is not the program's own dual.
    {
        let mut r = rig();
        script_form(&mut r, splitting_stage(true));
        let mut regs = regs_with(0x10d0980000);
        set(&mut regs, 0x28C70, rgba);
        set(&mut regs, 0x28C74, 1 << 17);
        set(&mut regs, 0x28780, (1 << 30) | (1 << 29) | 1 | (1 << 16) | (17 << 24));
        let map = MrtMap { split: 0, classes: [1, 1, 0, 0, 0, 0, 0, 0], at: [0, 0, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX], count: 1, dual: true };
        FORM_ANSWER.with(|a| *a.borrow_mut() = Some(a_form(77, map, [None; 8])));
        assert_eq!(r.auto(&regs), Verdict::Done);
        let asked = ASKED_FORMS.with(|a| a.borrow().clone());
        assert_eq!(asked.len(), 1);
        assert_eq!((asked[0].dual, slot0(&asked[0]).map(|f| (f.carry, f.second_used(), f.op))), (false, Some((false, true, FoldOp::Add))));
    }
    // covcb2b3 case 3: colour factors that read the source alpha AND the program's own second source in one draw. The source alpha on the source side
    // (SRC_ALPHA, SRC1_COLOR) is made in the pixel stage and the dual form stays the program's own; the second source on the source side with the source
    // alpha on the destination side (SRC1_COLOR, ONE_MINUS_SRC_ALPHA) makes the second source the carry and reads the program's export 1 in the pixel stage.
    for (control, own_dual, mul, carry) in [
        ((1 << 30) | (1 << 29) | 4 | (15 << 8) | (1 << 16) | (5 << 24), true, FoldRgb::SrcAlpha, false),
        ((1 << 30) | (1 << 29) | 15 | (5 << 8) | (1 << 16) | (5 << 24), false, FoldRgb::Src1Color, true),
    ] {
        let mut r = rig();
        script_form(&mut r, splitting_stage(true));
        let mut regs = regs_with(0x10d0980000);
        set(&mut regs, 0x28C70, rgba);
        set(&mut regs, 0x28C74, 1 << 17);
        set(&mut regs, 0x28780, control);
        let map = MrtMap { split: 0, classes: [1, 1, 0, 0, 0, 0, 0, 0], at: [0, 0, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX], count: 1, dual: true };
        FORM_ANSWER.with(|a| *a.borrow_mut() = Some(a_form(76, map, [None; 8])));
        assert_eq!(r.auto(&regs), Verdict::Done, "{control:#x}");
        let asked = ASKED_FORMS.with(|a| a.borrow().clone());
        assert_eq!(asked.len(), 1);
        assert_eq!((asked[0].dual, slot0(&asked[0]).map(|f| (f.carry, f.rgb_mul))), (own_dual, Some((carry, mul))), "{control:#x}");
    }
    // covcb2b3 case 1: a slot the draw writes no channel of (the program exports no slot 1: its mask nibble is zero) with FORCE_DST_ALPHA_1 and a blend the
    // fold cannot serve (SRC_ALPHA_SATURATE as the destination colour factor on an SNORM attachment) is not refused: nothing is written there.
    {
        let mut r = rig();
        script_form(&mut r, splitting_stage(false));
        let mut regs = regs_with(0x10d0980000);
        bind_slots(&mut regs, 2);
        set(&mut regs, 0x28C70, rgba);
        set(&mut regs, 0x28C70 + 0x3C, rgba | (1 << 8));
        set(&mut regs, 0x28C74 + 0x3C, 1 << 17);
        set(&mut regs, 0x28784, (1 << 30) | 1 | (10 << 8));
        set(&mut regs, 0x28238, 0xF);
        set(&mut regs, 0x2823C, 0xFF);
        set(&mut regs, 0x28714, 0x44);
        assert_eq!(r.auto(&regs), Verdict::Done);
        assert!(ASKED_FORMS.with(|a| a.borrow().is_empty()));
        // The same slot written is the refusal it was.
        let mut r = rig();
        let mut ps = splitting_stage(false);
        ps.mrt_mask = 0b11;
        script_form(&mut r, ps);
        let mut regs = regs_with(0x10d0980000);
        bind_slots(&mut regs, 2);
        set(&mut regs, 0x28C70, rgba);
        set(&mut regs, 0x28C70 + 0x3C, rgba | (1 << 8));
        set(&mut regs, 0x28C74 + 0x3C, 1 << 17);
        set(&mut regs, 0x28784, (1 << 30) | 1 | (10 << 8));
        assert_eq!(r.auto(&regs), Verdict::Skip(ds::refusal::FORCE_DST_ALPHA_UNEXPRESSIBLE));
    }
    // covcb2b3 case 4: two slots that need a fold in one draw are one form with a fold each.
    {
        let mut r = rig();
        let mut ps = splitting_stage(false);
        ps.mrt_mask = 0b11;
        script_form(&mut r, ps);
        let mut regs = regs_with(0x10d0980000);
        bind_slots(&mut regs, 2);
        set(&mut regs, 0x28C70, rgba);
        set(&mut regs, 0x28C74, 1 << 17);
        set(&mut regs, 0x28780, over_alpha);
        set(&mut regs, 0x28C70 + 0x3C, rgba);
        set(&mut regs, 0x28C74 + 0x3C, 1 << 17);
        set(&mut regs, 0x28784, over_alpha);
        let map = MrtMap { split: 0, classes: [1, 1, 0, 0, 0, 0, 0, 0], at: [0, 1, 2, 3, 4, 5, 6, 7], count: 2, dual: false };
        FORM_ANSWER.with(|a| *a.borrow_mut() = Some(a_form(75, map, [Some(crate::gpu::native_pass::direct::store_id::MrtClass::Float), Some(crate::gpu::native_pass::direct::store_id::MrtClass::Float), None, None, None, None, None, None])));
        assert_eq!(r.auto(&regs), Verdict::Done);
        let asked = ASKED_FORMS.with(|a| a.borrow().clone());
        assert_eq!(asked.len(), 1);
        assert_eq!(asked[0].fold.map(|s| (s.slots(), s.get(0).map(|f| f.op), s.get(1).map(|f| f.op))), Some((0b11, Some(FoldOp::Add), Some(FoldOp::Add))));
    }
    // covcb2b3 case 5: a carry on a slot after the first, or beside another written target, has no Vulkan route (the second source is Location 0's)
    // and keeps its dual-source refusal; the same fold needing no carry (a source factor) is served on the later slot.
    {
        let mut ps = splitting_stage(false);
        ps.mrt_mask = 0b11;
        let mut later = |control: u32| {
            let mut r = rig();
            script_form(&mut r, ps.clone());
            let mut regs = regs_with(0x10d0980000);
            bind_slots(&mut regs, 2);
            set(&mut regs, 0x28C70, rgba);
            set(&mut regs, 0x28C70 + 0x3C, rgba);
            set(&mut regs, 0x28C74 + 0x3C, 1 << 17);
            set(&mut regs, 0x28784, control);
            let map = MrtMap { split: 0, classes: [1, 1, 0, 0, 0, 0, 0, 0], at: [0, 1, 2, 3, 4, 5, 6, 7], count: 2, dual: false };
            FORM_ANSWER.with(|a| *a.borrow_mut() = Some(a_form(74, map, [None; 8])));
            r.auto(&regs)
        };
        assert_eq!(later(reads_alpha), Verdict::Skip(ds::refusal::BLEND_DUAL_NOT_TARGET0));
        assert_eq!(later(premult), Verdict::Done);
    }
    // DEGAMMA_ENABLE beside a logic operation (AND 0x88): the UNORM attachment, an sRGB-encoding pixel stage (the fold form's `srgb` mask).
    // (The rig's device offers no logic operation: the draw stops at the device's feature check, after the form was asked for.)
    let (verdict, log, asked) = run(0, 0, 0xF, 0x88, true);
    assert!(matches!(verdict, Verdict::Done | Verdict::Skip("state_feature_disabled")), "{verdict:?} {log:#?}");
    assert_eq!(asked.len(), 1);
    assert_eq!(slot0(&asked[0]).map(|f| (f.srgb, f.op, f.rgb_saturate)), Some((1, FoldOp::Pass, false)));
    // The bit with no logic operation (COPY: an sRGB attachment, no form), the logic operation without the bit, and DISABLE_ROP3 on the slot.
    for (control, rop3, degamma) in [(0, 0xCC, true), (0, 0x88, false), (1 << 31, 0x88, true)] {
        let (_, log, asked) = run(0, control, 0xF, rop3, degamma);
        assert!(asked.is_empty(), "{control:#x} {rop3:#x} {degamma}: {asked:?}");
        let _ = log;
    }
}

/// Binds `n` colour targets: slot 0's registers copied to the slots after it, each with a base of its own, every slot drawn to.
fn bind_slots(regs: &mut Regs, n: u32) {
    for slot in 1..n {
        for k in (0..0x3C).step_by(4) {
            let v = targets::ctx(regs, 0x28C60 + k) + if k == 0 { 0x1000 * slot } else { 0 };
            set(regs, 0x28C60 + 0x3C * slot + k, v);
        }
        let ext = targets::ctx(regs, 0x28E40);
        set(regs, 0x28E40 + 4 * slot, ext);
    }
    set(regs, 0x28238, (1 << (4 * n)) - 1);
    set(regs, 0x2823C, (1 << (4 * n)) - 1);
    set(regs, 0x28714, 0x4444 & ((1 << (4 * n)) - 1));
}

#[test]
fn each_dual_source_refusal_names_its_cause_and_asks_for_no_form() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    // The program exports no slot 1.
    let mut r = rig();
    script_form(&mut r, splitting_stage(false));
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x28780, DUAL_BLEND);
    assert_eq!(r.auto(&regs), Verdict::Skip("blend_dual_source_no_second_export"));
    // The second source on the blend of attachment 1: two targets bound, the second one blending with it.
    let mut r = rig();
    script_form(&mut r, splitting_stage(true));
    let mut regs = regs_with(0x10d0980000);
    bind_slots(&mut regs, 2);
    set(&mut regs, 0x28784, DUAL_BLEND);
    assert_eq!(r.auto(&regs), Verdict::Skip("blend_dual_source_not_target0"));
    // A later target is bound, exported and written.
    let mut r = rig();
    let mut ps = splitting_stage(true);
    ps.mrt_mask = 0b111;
    script_form(&mut r, ps);
    let mut regs = regs_with(0x10d0980000);
    bind_slots(&mut regs, 3);
    set(&mut regs, 0x28780, DUAL_BLEND);
    assert_eq!(r.auto(&regs), Verdict::Skip("blend_dual_source_other_target_written"));
    assert!(ASKED_FORMS.with(|a| a.borrow().is_empty()));
}

/// `--run-all`: the words a stage was prepared from (its descriptors, pointers and constants) in a page the CPU rewrote
/// between reads are the version the draw's submission sees, as `Guest::word` reads them (strict too), so they taint
/// nothing; a page with no version for the submission, another hole kind, or both kinds over one word keep their names.
#[test]
fn run_all_reads_of_a_rewritten_page_with_the_submissions_version_taint_nothing() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    use super::super::savefmt::CpuVer;
    const PAGE: u64 = 0x10_2000;
    const REWROTE: &str = "cpu_rewrote_between_reads";
    // The stage's reads: its descriptor words (16 bytes) and a constant, all inside the page.
    let go = |holes: Vec<(GuestRange, String)>, vers: Vec<CpuVer>, run_all: bool| {
        let mut r = indexed_rig();
        let (mut vs, ps, named) = textured(0x1000, 0x10_0100);
        vs.reads = vec![(PAGE + 0x200, 16), (PAGE + 0x300, 4)];
        *r.script.borrow_mut() = Some(Ok((vs, ps)));
        r.store = Store(Ok(program(named, true)));
        r.arena.inner.save_holes = holes;
        r.arena.vers = vers;
        r.unrun.run_all = run_all;
        let v = r.auto(&regs_with(0x10d0980000));
        let kinds: Vec<String> = r.unrun.taint.cmds.get(&3).map(|t| t.iter().map(|t| t.kind.clone()).collect()).unwrap_or_default();
        (v, kinds)
    };
    let hole = |kind: &str| (GuestRange { base: PAGE, len: 0x1000 }, kind.to_string());
    // The draw is in submission 1 (`At::submit`): a version for submissions 0 to 2 is the one it sees.
    let seen = CpuVer { page: PAGE, first_sub: 0, last_sub: 2, bytes: vec![0; 4096] };
    let other = CpuVer { page: PAGE, first_sub: 5, last_sub: 6, bytes: vec![0; 4096] };
    // The version: the reads are not named.
    assert_eq!(go(vec![hole(REWROTE)], vec![seen.clone()], true), (Verdict::Done, vec![]));
    // The page has no version for this submission: the hole is named.
    assert_eq!(go(vec![hole(REWROTE)], vec![other], true), (Verdict::Done, vec![REWROTE.to_string()]));
    // The save holds no versions at all (no submission numbering): named.
    assert_eq!(go(vec![hole(REWROTE)], vec![], true), (Verdict::Done, vec![REWROTE.to_string()]));
    // Another hole kind: named, a version or not.
    assert_eq!(go(vec![hole("cpu_write_during_frame")], vec![seen.clone()], true), (Verdict::Done, vec!["cpu_write_during_frame".to_string()]));
    // Another kind beside the rewritten one: over no word of the reads it lifts nothing and names nothing; over a word of them the version is not lifted.
    let beside = (GuestRange { base: PAGE + 0x304, len: 4 }, "cp_write_not_undone".to_string());
    assert_eq!(go(vec![hole(REWROTE), beside], vec![seen.clone()], true), (Verdict::Done, vec![]), "the hole beside the reads is not theirs");
    let on_a_word = (GuestRange { base: PAGE + 0x208, len: 4 }, "cp_write_not_undone".to_string());
    assert_eq!(go(vec![hole(REWROTE), on_a_word], vec![seen.clone()], true), (Verdict::Done, vec![REWROTE.to_string()]), "named by the first hole, as `Guest::word` names it");
    // Where it must change nothing: without run-all the draw is not tainted either way (the reads were the stage's, read by the walk).
    assert_eq!(go(vec![hole(REWROTE)], vec![seen], false), (Verdict::Done, vec![]));
}

// ---------------------------------------------------------------------------------------------
// A draw with no attachment
// ---------------------------------------------------------------------------------------------

/// The title's two attachless draws: a pixel stage that only stores to an image, no colour slot written, no plane bound, DB_DEPTH_CONTROL
/// 0x007007f3, a 3840x2160 screen scissor, EXEC_ON_NOOP set (the stage stays: it has memory writes and no other consumer).
fn attachless_regs() -> Regs {
    let mut r = regs_with(0x10d0980000);
    set(&mut r, 0x2880C, 1 << 10);
    set(&mut r, 0x28238, 0);
    set(&mut r, 0x28800, 0x007007f3);
    set(&mut r, 0x28030, 0);
    set(&mut r, 0x28034, (2160 << 16) | 3840);
    r
}

#[test]
fn a_draw_with_no_attachment_records_one_rendering_instance_with_no_colour() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = storing_rig(false);
    assert_eq!(r.auto(&attachless_regs()), Verdict::Done);
    r.close();
    let log = r.take();
    let begins: Vec<&String> = log.iter().filter(|l| l.starts_with("begin ")).collect();
    assert_eq!(begins.len(), 1, "{log:?}");
    assert!(begins[0].contains("3840x2160 colors[] depth None"), "{begins:?}");
    assert_eq!(log.iter().filter(|l| l.starts_with("end ")).count(), 1, "{log:?}");
    assert!(r.holes.0.is_empty(), "{:?}", r.holes.0);
}

#[test]
fn draws_with_one_attachless_area_share_one_instance_and_another_area_opens_another() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = storing_rig(false);
    for _ in 0..2 {
        assert_eq!(r.auto(&attachless_regs()), Verdict::Done);
    }
    let mut narrow = attachless_regs();
    set(&mut narrow, 0x28034, (1080 << 16) | 1920);
    assert_eq!(r.auto(&narrow), Verdict::Done);
    r.close();
    let log = r.take();
    let begins: Vec<&String> = log.iter().filter(|l| l.starts_with("begin ")).collect();
    assert_eq!(begins.len(), 2, "{log:?}");
    assert!(begins[0].contains("3840x2160") && begins[1].contains("1920x1080"), "{begins:?}");
}

#[test]
fn an_attachless_draw_with_an_empty_scissor_records_nothing() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = storing_rig(false);
    let mut regs = attachless_regs();
    // The window scissor and the generic scissor do not meet.
    set(&mut regs, 0x28204, 0);
    set(&mut regs, 0x28208, (10 << 16) | 10);
    set(&mut regs, 0x28240, (20 << 16) | 20);
    set(&mut regs, 0x28244, (30 << 16) | 30);
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert!(!r.take().iter().any(|l| l.starts_with("begin ")));
}

#[test]
fn an_attachless_area_over_the_device_limit_refuses_by_name() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = storing_rig(false);
    r.max_fb.set((2048, 2048));
    assert_eq!(r.auto(&attachless_regs()), Verdict::Skip(targets::refusal::ATTACHLESS_AREA_OVER_DEVICE));
    // At the limit it is drawn (a fresh frame: the refused draw's image is unrun in the first); an area with an attachment is not asked
    // about the limit.
    let mut r = storing_rig(false);
    r.max_fb.set((3840, 3840));
    assert_eq!(r.auto(&attachless_regs()), Verdict::Done);
    let mut r = storing_rig(true);
    r.max_fb.set((16, 16));
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x2880C, (1 << 12) | (1 << 10));
    assert_eq!(r.auto(&regs), Verdict::Done);
}

#[test]
fn an_attachless_draw_still_refuses_a_test_order_it_cannot_prove_and_its_other_refusals() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    // With no plane bound, no test can reject, whatever DB_DEPTH_CONTROL asks: every value of the word draws.
    for dctl in [0u32, 1, 2, 8, 2 | (3 << 4), 0x007007f3, 0x007007fb, 0xFFFF_FFFF] {
        let mut r = storing_rig(false);
        let mut regs = attachless_regs();
        set(&mut regs, 0x28800, dctl);
        assert_eq!(r.auto(&regs), Verdict::Done, "dctl {dctl:#x}");
    }
    // The early-test bit the stored stage was not built with is still refused.
    let mut r = storing_rig(false);
    let mut regs = attachless_regs();
    set(&mut regs, 0x2880C, (1 << 12) | (1 << 10));
    assert_eq!(r.auto(&regs), Verdict::Skip(refusal::PS_EARLY_TESTS_DIFFER));
    // EXEC_ON_NOOP clear with no consumer: the stage is gone, so there is nothing for its early tests to differ from.
    let mut r = storing_rig(false);
    let mut regs = attachless_regs();
    set(&mut regs, 0x2880C, 1 << 12);
    assert_eq!(r.auto(&regs), Verdict::Done);
    // Several samples with the rest of the multisample state a draw has to carry (`msaa::decide`) are refused by name, with or without an attachment:
    // here MSAA_ENABLE is clear (sixteen samples are decided as the others are); a count the register database does not name has no layout.
    let mut r = storing_rig(false);
    let mut regs = attachless_regs();
    set(&mut regs, 0x28BE0, 2);
    // (MSAA_ENABLE clear is the pixel-centre rasterization, covpa2r: the draw stops at the next field, the exposed sample count.)
    assert_eq!(r.auto(&regs), Verdict::Skip(super::super::msaa::refusal::EXPOSED_SAMPLES));
    let mut r = storing_rig(false);
    set(&mut regs, 0x28BE0, 4);
    assert_eq!(r.auto(&regs), Verdict::Skip(super::super::msaa::refusal::EXPOSED_SAMPLES));
    let mut r = storing_rig(false);
    set(&mut regs, 0x28BE0, 5);
    assert_eq!(r.auto(&regs), Verdict::Skip(targets::refusal::MSAA_UNSUPPORTED));
}

#[test]
fn the_reads_of_a_draw_with_no_attachment_are_empty() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = attachless_regs();
    let sel = ColorSelect::of(&regs, 1);
    let (t, facts) = targets::decode(&regs, sel).unwrap();
    let state = state_of(&regs, &t, &facts, sel, false).unwrap();
    assert!(!reads::reads_of(&state, &t).any());
    assert_eq!(state.color_count, 0);
}

#[test]
fn a_fetch_is_proven_for_the_prt_zero_only_as_a_sampler_fetch_with_the_bit_and_no_status() {
    // The bit set, a plain sample or a non-compare gather, TFE and LWE clear: proven.
    for n in ["image_sample", "image_sample_l", "image_sample_lz", "image_sample_d", "image_gather4_lz"] {
        assert_eq!(prt_fetch(Some(n), 0, true), PrtFetch::Proven, "{n}");
        // The bit clear (the S# says nothing of a non-resident texel): not proven.
        assert_eq!(prt_fetch(Some(n), 0, false), PrtFetch::Unproven, "{n} with the bit clear");
        // TFE (bit 16) or LWE (bit 17) set, MIMG dword 0: a status the engine does not give.
        assert_eq!(prt_fetch(Some(n), 1 << 16, true), PrtFetch::Unproven, "{n} TFE");
        assert_eq!(prt_fetch(Some(n), 1 << 17, true), PrtFetch::Unproven, "{n} LWE");
        // Other dword 0 bits are not the status bits.
        assert_eq!(prt_fetch(Some(n), 0xFFFC_FFFF | (1 << 15), true), PrtFetch::Proven, "{n} other bits");
    }
    // No sampler on a load or a store (the bit is a sampler field), a compare, an atomic, an unnamed opcode.
    for n in ["image_load", "image_load_mip", "image_store", "image_sample_c_lz", "image_gather4_c_lz_o", "image_atomic_add"] {
        assert_eq!(prt_fetch(Some(n), 0, true), PrtFetch::Unproven, "{n}");
    }
    assert_eq!(prt_fetch(None, 0, true), PrtFetch::Unproven);
    // A query of the size or the lod fetches no texel.
    assert_eq!(prt_fetch(Some("image_get_resinfo"), 1 << 16, false), PrtFetch::NoTexel);
    assert_eq!(prt_fetch(Some("image_get_lod"), 0, false), PrtFetch::NoTexel);
}

// ---------------------------------------------------------------------------------------------
// Round R9: the hardware stages and the draw initiator (`vgt`)
// ---------------------------------------------------------------------------------------------

#[test]
fn a_draw_under_stage_registers_the_engine_has_no_form_for_refuses_by_name() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let regs = regs_with(0x10d0980000);
    // The registers of the saved draws, a size field at another value, and the index type register's disable-packing bit: drawn.
    let mut sized = regs.clone();
    set(&mut sized, 0x28A44, !0);
    sized.set(Space::Uc, 0x243, 1 << 14);
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_AUTO, &[3, 2], 1, false), Verdict::Done);
    assert_eq!(r.draw(&sized, op::DRAW_INDEX_AUTO, &[3, 2], 1, false), Verdict::Done);
    // A geometry stage, a tessellation stage, the primitive generator off, stream output buffers, stereo, a primitive class that is
    // not the draw's: each a named refusal and the draw is not recorded.
    let refuse = |r: &mut Rig, f: &dyn Fn(&mut Regs), name: &'static str| {
        let mut x = regs.clone();
        f(&mut x);
        assert_eq!(r.draw(&x, op::DRAW_INDEX_AUTO, &[3, 2], 1, false), Verdict::Skip(name));
    };
    refuse(&mut r, &|x| set(x, 0x28B54, 0x0200_2000 | 1 << 5), "vgt_stage_unsupported:gs_en");
    refuse(&mut r, &|x| set(x, 0x28B54, 0x0200_2000 | 1 << 2), "vgt_stage_unsupported:hs_en");
    refuse(&mut r, &|x| set(x, 0x28B54, 0x0200_0000), "vgt_stage_unsupported:primgen_off");
    refuse(&mut r, &|x| set(x, 0x28B98, 1), "vgt_state_unproven:VGT_STRMOUT_BUFFER_CONFIG");
    refuse(&mut r, &|x| { x.set(Space::Uc, (0x3097C - 0x30000) / 4, 1 << 8); }, "vgt_state_unproven:GE_STEREO_CNTL");
    refuse(&mut r, &|x| set(x, 0x28A6C, 0), super::vgt::OUT_PRIM_DIFFERS);
    // DRAW_INDEX_AUTO's draw initiator is the plain auto-index form: another source, or a set field, is named.
    for (initiator, name) in [(0, "source_select"), (1, "source_select"), (2 | 0x40, "use_opaque"), (2 | 4, "major_mode")] {
        let want = match name {
            "source_select" => "draw_initiator_unsupported:source_select",
            "use_opaque" => "draw_initiator_unsupported:use_opaque",
            _ => "draw_initiator_unsupported:major_mode",
        };
        assert_eq!(r.draw(&regs, op::DRAW_INDEX_AUTO, &[3, initiator], 1, false), Verdict::Skip(want));
    }
    // NOT_EOP only lets the hardware merge draws into one wave: the same draw.
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_AUTO, &[3, 2 | 0x20], 1, false), Verdict::Done);
    // A packet without its initiator word is no draw of the form.
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_AUTO, &[3], 1, false), Verdict::Skip(refusal::DRAW_OPCODE_UNSUPPORTED));
}

/// The geometry set (round covvgt3g): a draw whose stage word is an NGG ES+GS program (ES_STAGE_REAL, GS_EN, primitive generation, no passthrough) takes the
/// mesh form of its stage: the shader object is bound as the mesh stage, the draw words go after the stage's user words in its SGPR data, and the draw is one
/// `vkCmdDrawMeshTasksEXT` of the groups of input primitives and the instances. The device's own limits stop it by name; the draw forms the mesh route has no
/// form for are named. A draw of the vertex stage is the same as before (`the_mesh_stage_is_bound_empty_for_a_vertex_draw_and_by_object_for_a_mesh_draw`).
#[test]
fn a_geometry_set_draw_is_one_mesh_launch_of_its_groups_and_every_stop_is_named() {
    use crate::gpu::offer_mesh::MeshOffer;
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    // The first stage is the mesh form of a program with no user words, 2432 dwords of exchange memory and 8 parameter exports.
    if let Some(Ok((vs, _))) = r.script.borrow_mut().as_mut() {
        vs.mesh = Some(MeshStage { out: tr::MeshOut::Triangles, user_sgprs: 0, lds_dwords: 2432, params: 8 });
        vs.sgpr_data.resize(vs.sgpr_data.len().max(32), 0);
    }
    let mut regs = regs_with(0x10d0980000);
    // ES_STAGE_REAL (bits 4:3 = 2), GS_EN and PRIMGEN_EN, no passthrough (radv's geometry set); gs_main's subgroup sizing: VGT_GS_MAX_VERT_OUT 12,
    // GE_NGG_SUBGRP_CNTL PRIM_AMP_FACTOR 10, VGT_GS_ONCHIP_CNTL ES_VERTS 24 and GS_PRIMS 21, GE_MAX_OUTPUT_PER_SUBGROUP 252; triangle list in, strips out.
    set(&mut regs, 0x28B54, 0x10 | 0x20 | 0x2000);
    set(&mut regs, 0x28A6C, 2);
    set(&mut regs, 0x28B38, 12);
    set(&mut regs, 0x28B4C, 10);
    set(&mut regs, 0x28A44, 24 | 21 << 11);
    set(&mut regs, 0x287FC, 252);
    let msaa = r.msaa.clone();
    let device = move |mesh: MeshOffer| msaa.set(Some(Capabilities { mesh, ..Default::default() }));
    // The device that offers the mesh stage: P = min(21, 24/3, 32/3, 32/12, 32/10, 252/12) = 2 at 32 lanes, so 300 vertices (100 triangles) are 50 groups.
    device(MeshOffer::everything());
    r.take();
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_AUTO, &[300, 2], 1, false), Verdict::Done);
    let log = r.take();
    assert_eq!(count(&log, "mesh_shaders"), 1, "{log:?}");
    assert_eq!(count(&log, "shaders "), 0, "a mesh draw binds no vertex shader: {log:?}");
    assert!(log.iter().any(|l| l.starts_with("draw_mesh") && l.ends_with(" 50 x1")), "{log:?}");
    assert_eq!(count(&log, "draw cb"), 0, "{log:?}");
    // The draw words follow the stage's user words (none): the 32-dword user area's first ten dwords. 100 primitives, 2 a group, K 3, plain list stride 3.
    let words = r.uploads.borrow().iter().find(|u| u.len() >= 10 && u[0] == 100).cloned().expect("the stage's data with the draw words");
    assert_eq!((words[0], words[1], words[2] & 0xF, words[2] >> 8 & 0xF), (100, 2, 3, 3), "primitives, P, vertex stride and corners: {words:?}");
    // Two instances are the launch's second dimension.
    r.take();
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_AUTO, &[300, 2], 2, false), Verdict::Done);
    assert!(r.take().iter().any(|l| l.starts_with("draw_mesh") && l.ends_with(" 50 x2")));
    // Each stop is a name: a device with no mesh stage, a group count past the device's, adjacency the closed forms have no strip for, restart, a
    // sizing that has no group, a polygon mode that is not fill.
    device(MeshOffer::NONE);
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_AUTO, &[300, 2], 1, false), Verdict::Skip("ngg_gs_mesh_extension_not_offered"));
    device(MeshOffer { max_work_group_count: [49, 65535, 65535], ..MeshOffer::everything() });
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_AUTO, &[300, 2], 1, false), Verdict::Skip("ngg_gs_mesh_group_count"));
    device(MeshOffer { max_shared_memory_size: 1024, ..MeshOffer::everything() });
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_AUTO, &[300, 2], 1, false), Verdict::Skip("ngg_gs_mesh_shared_memory"));
    device(MeshOffer::everything());
    let mut stripadj = regs.clone();
    stripadj.set(Space::Uc, 0x242, 0x0D);
    assert_eq!(r.draw(&stripadj, op::DRAW_INDEX_AUTO, &[300, 2], 1, false), Verdict::Skip("ngg_gs_input_topology:tristrip_adj"));
    let mut huge = regs.clone();
    set(&mut huge, 0x28B38, 40);
    assert_eq!(r.draw(&huge, op::DRAW_INDEX_AUTO, &[300, 2], 1, false), Verdict::Skip("ngg_gs_subgroup_over_one_wave"));
    let mut sizeless = regs.clone();
    set(&mut sizeless, 0x28A44, 0);
    assert_eq!(r.draw(&sizeless, op::DRAW_INDEX_AUTO, &[300, 2], 1, false), Verdict::Skip("ngg_gs_subgroup_sizing_zero"));
    // A vertex draw on the same device is not a mesh draw.
    let mut vertex = regs.clone();
    set(&mut vertex, 0x28B54, 0x0200_2000);
    set(&mut vertex, 0x28A6C, 2);
    r.take();
    if let Some(Ok((vs, _))) = r.script.borrow_mut().as_mut() {
        vs.mesh = None;
    }
    assert_eq!(r.draw(&vertex, op::DRAW_INDEX_AUTO, &[3, 2], 1, false), Verdict::Done);
    let log = r.take();
    assert_eq!((count(&log, "shaders "), count(&log, "mesh_shaders"), count(&log, "draw_mesh")), (1, 0, 0), "{log:?}");
}

/// The rig and registers of a geometry-set draw (as `a_geometry_set_draw_is_one_mesh_launch_of_its_groups_and_every_stop_is_named`), on a device that offers the
/// mesh stage: 300 vertices of a triangle list are 50 groups.
fn geometry_set_rig() -> (Rig, Regs) {
    use crate::gpu::offer_mesh::MeshOffer;
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    if let Some(Ok((vs, _))) = r.script.borrow_mut().as_mut() {
        vs.mesh = Some(MeshStage { out: tr::MeshOut::Triangles, user_sgprs: 0, lds_dwords: 2432, params: 8 });
        vs.sgpr_data.resize(vs.sgpr_data.len().max(32), 0);
    }
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x28B54, 0x10 | 0x20 | 0x2000);
    set(&mut regs, 0x28A6C, 2);
    set(&mut regs, 0x28B38, 12);
    set(&mut regs, 0x28B4C, 10);
    set(&mut regs, 0x28A44, 24 | 21 << 11);
    set(&mut regs, 0x287FC, 252);
    r.msaa.set(Some(Capabilities { mesh: MeshOffer::everything(), ..Default::default() }));
    r.take();
    (r, regs)
}

/// GE_INDX_OFFSET (`index_offset_of`) is added to every vertex index (gc_10_3_0_sh_mask.h INDX_OFFSET 31:0; Vulkan `firstVertex`): the geometry set's draw words
/// carry it as the first vertex of a draw with no index buffer (and as the base vertex of an indexed one, `mesh_launch`), every value as a wrapped 32-bit word. Zero
/// is the words as they were before the register was read.
#[test]
fn mesh_launch_words_take_the_index_offset() {
    use rdna::translate::meshgs::word;
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    for v in [0u32, 1, 0xFFFF_FFFB, 0x7FFF_FFFF, 0x8000_0000, u32::MAX] {
        let (mut r, mut regs) = geometry_set_rig();
        regs.set(Space::Uc, 0x24A, v);
        assert_eq!(r.draw(&regs, op::DRAW_INDEX_AUTO, &[300, 2], 1, false), Verdict::Done, "offset {v:#x}");
        let words = r.uploads.borrow().iter().find(|u| u.len() >= 10 && u[0] == 100).cloned().expect("the stage's data with the draw words");
        assert_eq!(words[word::FIRST as usize], v, "FIRST is the offset: {words:?}");
    }
}

/// A geometry-set draw of a rectangle list (types 7 and 17) is not drawn as a rect through the rect form (its vertex object and rect geometry object): the
/// mesh route refuses the type by name (`gs::input`), and the rect form is never asked for a geometry program.
#[test]
fn a_geometry_rect_draw_is_refused_not_rect_formed() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    for (ty, want) in [(7, "ngg_gs_input_topology:7"), (17, "ngg_gs_input_topology:17")] {
        let (mut r, mut regs) = geometry_set_rig();
        regs.set(Space::Uc, 0x242, ty);
        // A device that has the geometry stage too, so the rect-list admission is not what stops the draw.
        r.msaa.set(Some(Capabilities { mesh: crate::gpu::offer_mesh::MeshOffer::everything(), geometry_shader: true, ..Default::default() }));
        let asked = ASKED_RECTS.with(|a| *a.borrow());
        assert_eq!(r.draw(&regs, op::DRAW_INDEX_AUTO, &[4, 2], 1, false), Verdict::Skip(want), "type {ty}");
        assert_eq!(ASKED_RECTS.with(|a| *a.borrow()), asked, "no rect form for a geometry program");
    }
}

/// The rects, restart and a rewritten index range of a geometry-set draw have a name each (`ngg_gs_index_rewrite` is the one a rewritten range gets past the
/// input checks; restart and the line loop stop earlier, `ngg_gs_input_restart` and the topology name).
#[test]
fn the_index_rewrite_stop_has_its_own_name() {
    assert_eq!(super::vgt_gs::INDEX_REWRITE, "ngg_gs_index_rewrite");
    assert!(super::vgt_gs::input(2, true).is_err_and(|e| e == super::vgt_gs::INPUT_RESTART));
    assert!(super::vgt_gs::input(0x12, false).is_err_and(|e| e == "ngg_gs_input_topology:18"));
}

/// Rows COVVGT-0007 (LS_EN), 0008 (HS_EN), 0012 (DYNAMIC_HS): a draw of the tessellation set takes the route in the lane, and each step before the stages has its
/// own name. The device's report decides (`TessDevice::of`): none offered, a level limit under the hull program's, then the draw's own halves (the game ships
/// no first stage), then the stage preparation (the fixture's stages offer none). The vertex draw is the same under the same device.
#[test]
fn a_tessellation_draw_takes_the_route_and_each_step_keeps_its_name() {
    use super::tess_form::{HS_PROGRAM_MISSING, LEVEL_OVER_DEVICE, LS_PROGRAM_UNREGISTERED, STAGE_NOT_OFFERED};
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig();
    script_textured(&mut r, 0x1000, 0x10_0100);
    let regs = regs_with(0x10d0980000);
    // The registers of the game's hull program (`hs_main`: TF_PARAM 0x40069, LS_HS_CONFIG 0xC355, tess levels 1 to 64), the stage word of the set with
    // passthrough, a patch list and OUTPRIM_TYPE TRISTRIP.
    let mut tess = regs.clone();
    for (a, v) in [(0x28B54, 0x0200_2000 | 1 | 1 << 2 | 1 << 3 | 1 << 8), (0x28B6C, 0x40069), (0x28B58, 0xC355), (0x28A18, 64f32.to_bits()), (0x28A1C, 1f32.to_bits()), (0x28A6C, 2)] {
        set(&mut tess, a, v);
    }
    tess.set(Space::Uc, 0x242, 9);
    let draw = |r: &mut Rig, regs: &Regs| r.draw(regs, op::DRAW_INDEX_AUTO, &[9, 2], 1, false);
    let offers = |level| Capabilities { tessellation: true, tess_max_level: level, tess_max_patch: 32, compute_group_max: 1024, ..Default::default() };
    // A device that reports no tessellation shader: the stage is not offered, by name.
    assert_eq!(draw(&mut r, &tess), Verdict::Skip(STAGE_NOT_OFFERED));
    // A report with a level limit under the program's maximum.
    r.msaa.set(Some(offers(16)));
    assert_eq!(draw(&mut r, &tess), Verdict::Skip(LEVEL_OVER_DEVICE));
    // A report that offers it: no hull program; the game's own draw (a hull program and no first stage); with both, the stage preparation (the fixture has none).
    r.msaa.set(Some(offers(64)));
    assert_eq!(draw(&mut r, &tess), Verdict::Skip(HS_PROGRAM_MISSING));
    let mut with_hs = tess.clone();
    with_hs.set(Space::Sh, 264, 0x20);
    assert_eq!(draw(&mut r, &with_hs), Verdict::Skip(LS_PROGRAM_UNREGISTERED));
    let mut with_ls = with_hs.clone();
    with_ls.set(Space::Sh, 328, 0x10);
    assert_eq!(draw(&mut r, &with_ls), Verdict::Skip("tess_stages_unavailable"));
    // An indirect draw of the set: the count is on the GPU.
    let indirect = r.draw(&with_ls, op::DRAW_INDIRECT, &[0, 0, 0, 0], 1, false);
    assert!(matches!(indirect, Verdict::Skip(_)), "{indirect:?}");
    // The vertex draw under the same report: drawn, and nothing of the tessellation route recorded.
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_AUTO, &[3, 2], 1, false), Verdict::Done);
    assert!(!r.log.borrow().iter().any(|l| l.contains("hull") || l.contains("tess")), "{:?}", r.log.borrow());
}

mod refill;

fn check_draw_lod_address(kind: tr::Stage) {
    use super::super::lodfeed::StageLod;
    use super::super::stagedecode::{DeviceFacts, common_spec_of, translated};
    use rdna::analysis::{Plan, Ptr, ScalarLoad};

    const FEED: u64 = 0x1234_5678_9abc_def0;
    let insts = rdna::decode_program(&[0xbf81_0000]).unwrap();
    let plan = Arc::new(Plan {
        loads: [(0, 16), (64, 16), (128, 16), (192, 8)].into_iter().map(|(offset, dwords)| ScalarLoad { ptr: Ptr::User(0), offset, dwords }).collect(),
        ..Plan::default()
    });
    let mut spec = common_spec_of(&DeviceFacts::default(), kind);
    spec.clip_planes = kind == tr::Stage::Vertex;
    let out = tr::translate(&insts, &plan, &spec).unwrap();
    let fixed_end = tr::sgpr_data_dwords_bindless(&plan) as usize;
    let control = if kind == tr::Stage::Vertex { tr::clip_info_offset(&plan, true) } else { tr::presence_info_offset(&plan, true) } as usize;
    let at = tr::lod_feed_offset(&plan) as usize;
    assert_eq!(fixed_end + 2, 96, "the undersized compute block at this boundary");
    assert_eq!(at + 1, 96);
    let base = vec![0xa5; control + 1];
    let make_io = |spec| {
        let decoded = translated(&insts, out.clone(), &plan, 0, 0, spec);
        StageIo::build(&insts, &decoded, 0, Vec::new(), Vec::new(), Vec::new(), false)
    };
    let mut data = base.clone();
    let plain = make_io(spec.clone());
    assert!(matches!(put_lod_stage(&plain, kind, true, &mut data, || panic!("plain stage asked for feedback"), true), StageLod::Off { .. }));
    assert_eq!(data, base);

    spec.lod_stats = true;
    let io = make_io(spec);
    for (feed, standing) in [(FEED, StageLod::On), (0, StageLod::NoFeed)] {
        let mut data = base.clone();
        assert_eq!(put_lod_stage(&io, kind, true, &mut data, || feed, true), standing);
        assert_eq!(data.len(), at + 2);
        assert_eq!(data[..at], base);
        assert_eq!(data[at..], [feed as u32, (feed >> 32) as u32]);
    }
    let mut data = base.clone();
    assert_eq!(put_lod_stage(&io, kind, false, &mut data, || panic!("non-bindless stage asked for feedback"), true), StageLod::Off { offered: false });
    assert_eq!(data, base);
}

#[test]
fn vertex_lod_address_fits_after_clip_control_at_the_96_dword_boundary() {
    check_draw_lod_address(tr::Stage::Vertex);
}

#[test]
fn draw_gpu_sampler_lod_requires_current_uncounted_descriptors_for_all_uses() {
    let texture = |flags| Tsharp::decode(&[0x800, 1 << 20, 0, 9 << 28 | 0xfac, 0, flags, 0, 0]);
    let mut stage = io(0, Vec::new(), vec![
        Resolved::Image(texture(0)),
        Resolved::ImageTable(vec![Some(texture(0))]),
        Resolved::Sampler([0; 4]),
    ]);
    stage.sample_uses = vec![(0, 2, true, 1), (1, 2, true, 1)];
    assert!(!draw_gpu_sampler_needs_lod(&stage, 2));
    assert!(draw_gpu_sampler_needs_lod(&stage, 3), "no use information");
    stage.resources[1] = Resolved::ImageTable(vec![Some(texture(0)), Some(texture(1 << 25))]);
    assert!(draw_gpu_sampler_needs_lod(&stage, 2), "one table entry counts");
    stage.resources[1] = Resolved::ImageTable(vec![None]);
    assert!(draw_gpu_sampler_needs_lod(&stage, 2), "an unproved table entry");
    stage.resources[1] = Resolved::ImageTable(vec![Some(texture(0))]);
    stage.gpu_res.push(GpuRes {
        res: 0, kind: resolve::Kind::Image, words: Vec::new(), table: false, written: false,
    });
    assert!(draw_gpu_sampler_needs_lod(&stage, 2), "GPU-owned descriptor supersedes the CPU placeholder");
}

#[test]
fn fragment_lod_address_fits_after_presence_at_the_96_dword_boundary() {
    check_draw_lod_address(tr::Stage::Fragment);
}

/// Issue the real draw through the test device. Read the uploaded block by the shader's row contract (`mem::table_entry` and
/// `mem::table_pair_slot`), independently of the Rust helpers that write the rows. Apply the recorded resolver destinations to a
/// copy of that block for a device-written table.
fn check_draw_image_table(n: usize, gpu_image: bool, gpu_sampler: bool, classed: bool) {
    use rdna::analysis::{Plan, ResKind, Resource};
    use resolve::Src;

    let mut r = rig();
    r.live = true;
    r.ring = 1;
    let resource = |kind| Resource {
        kind, dwords: Vec::new(), read: true, written: false, formatted: false, atomic: false,
        table: None, extent: None, proven_extent: None, proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: false,
    };
    let mut plan = Plan { resources: vec![resource(ResKind::ImageTable)], ..Plan::default() };
    let words = (0..n).map(|i| [0x800 + i as u32, if classed && i == n - 1 { 5 << 20 } else { 1 << 20 }, 0, 9 << 28 | 0x924, 0, 0, 0, 0]).collect::<Vec<_>>();
    let entries = if gpu_image { Vec::new() } else { words.iter().map(|w| Some(Tsharp::decode(w))).collect() };
    let mut bindings = vec![bind(0, BindingKind::SgprData), bind(1, BindingKind::ImageArray(0))];
    let mut named_bindings = vec![named(GfxStage::Pixel, 0, BindKind::ImageTable)];
    let float = tr::bindless_sampled_binding(0, tr::NumClass::Float);
    let mut slots = vec![(GfxStage::Pixel, 0, float)];
    if classed {
        for c in [tr::NumClass::Sint, tr::NumClass::Uint] {
            let binding = tr::bindless_sampled_binding(0, c);
            slots.push((GfxStage::Pixel, 0, binding));
            bindings.push(bind(binding, BindingKind::ImageArray(0)));
        }
    }
    let sampler = [2, 0, 0, 0];
    let mut resources = vec![Resolved::ImageTable(entries)];
    if !classed {
        plan.resources.push(resource(ResKind::Sampler));
        plan.inst_res.insert(0, (0, Some(1)));
        resources.push(Resolved::Sampler(if gpu_sampler { [0; 4] } else { sampler }));
        slots.push((GfxStage::Pixel, 1, tr::BINDLESS_SAMPLERS));
        bindings.push(bind(2, BindingKind::Sampler(1)));
        named_bindings.push(named(GfxStage::Pixel, 1, BindKind::Sampler));
    }
    let vs = io(0xaa, vec![bind(0, BindingKind::SgprData)], vec![]);
    let mut ps = io(0xbb, bindings, resources);
    let pairs = tr::sampler_pairs(&plan);
    let bind_at = tr::bind_info_offset(&plan) as usize;
    let fixed_end = tr::presence_info_offset(&plan, true) as usize;
    let table_at = tr::table_block_offset(&plan) as usize;
    let fixed = tr::IMAGE_TABLE_LEN as usize;
    let pair_at = tr::pair_block_offset(&plan) as usize;
    ps.sgpr_data = vec![0x1234; bind_at];
    ps.fixed_end = fixed_end;
    ps.presence_at = Some(tr::presence_info_offset(&plan, false) as usize);
    ps.table_layouts = plan.resources.iter().enumerate().map(|(i, r)| {
        (r.kind == ResKind::ImageTable).then(|| super::super::bindless::TableLayout::of(&plan, &pairs, i))
    }).collect();
    if !classed {
        ps.pairs.push(PairRow { img: 0, smp: 1, at: pair_at, table: true, over_column: 1, plain: true, compare: n == 0 });
        ps.sample_uses.push((0, 1, true, 1));
    }
    if gpu_image {
        ps.gpu_res.push(GpuRes { res: 0, kind: resolve::Kind::Image, words: words.iter().flatten().copied().map(Src::Known).collect(), table: true, written: false });
    }
    if gpu_sampler {
        ps.gpu_res.push(GpuRes { res: 1, kind: resolve::Kind::Sampler, words: sampler.into_iter().map(Src::Known).collect(), table: false, written: false });
    }
    *r.script.borrow_mut() = Some(Ok((vs, Some(ps))));
    r.store = Store(Ok(bindless_program(named_bindings, slots, vec![])));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done, "{:?}", r.holes.0);
    let mut data = r.uploads.borrow().last().unwrap().clone();
    let over = data[bind_at + tr::TABLE_ROW_OVERFLOW as usize] as usize;
    assert_eq!(data[bind_at + tr::TABLE_ROW_LEN as usize] as usize, n);
    assert_eq!(over, if n > fixed { fixed_end + 1 } else { 0 });
    let columns = if classed { 1 } else { 3 };
    assert_eq!(data.len(), fixed_end + 1 + columns * n.saturating_sub(fixed));
    if n == 0 {
        assert_eq!(data[table_at], 0);
        assert_eq!(data[pair_at], 0);
        assert_eq!(data[pair_at + fixed], super::super::bindless::EMPTY_TABLE_COMPARE_SAMPLER[0]);
        assert!(r.image_table_jobs.borrow().is_empty());
        assert!(!r.take().iter().any(|line| line.starts_with("texture ")));
        return;
    }
    let image_index = |i| if i < fixed { table_at + i } else { over + i - fixed };
    let pair_index = |i| if i < fixed { pair_at + i } else { over + (n - fixed) + i - fixed };
    let jobs = r.image_table_jobs.borrow();
    assert_eq!(jobs.len(), if gpu_image { n } else { 0 });
    for (i, job) in jobs.iter().enumerate() {
        assert_eq!(job.block.0, vk::Buffer::from_raw(902));
        assert_eq!((job.out as usize, job.expect), (image_index(i), float));
        assert_eq!(job.words, words[i].map(Src::Known));
        assert_eq!(job.flags & rdna::kernels::JOB_FLAG_TABLE_CLASSED != 0, classed);
        assert_eq!(data[job.out as usize], 0);
        let class = if classed { super::super::compute::num_class(Tsharp::decode(&words[i]).format).code() } else { 0 };
        data[job.out as usize] = words[i][0] | (class << tr::TABLE_CLASS_SHIFT);
    }
    if gpu_sampler {
        let log = r.take();
        assert_eq!(count(&log, "job Sampler "), n + 1);
        assert!(log.contains(&format!("job Sampler out={} expect={}", pair_index(n - 1), tr::BINDLESS_SAMPLERS)));
    } else if !classed {
        assert_eq!(data[pair_index(n - 1)], sampler[0]);
    }
    let last_class = if classed { tr::NumClass::Uint.code() } else { 0 };
    assert_eq!(data[image_index(n - 1)], words[n - 1][0] | (last_class << tr::TABLE_CLASS_SHIFT));
    if n == fixed {
        let mut baseline = vec![0; fixed_end + 1];
        baseline[..bind_at].fill(0x1234);
        baseline[bind_at + tr::TABLE_ROW_LEN as usize] = fixed as u32;
        baseline[fixed_end] = u32::MAX;
        for (dst, src) in baseline[table_at..table_at + fixed].iter_mut().zip(&words) {
            *dst = src[0];
        }
        baseline[pair_at..pair_at + fixed].fill(sampler[0]);
        assert_eq!(data, baseline, "the legacy 64-entry block, including the sampler and presence rows");
    }
}

#[test]
fn cpu_draw_image_tables_reach_entries_64_and_199() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    for n in [65, 200] {
        check_draw_image_table(n, false, false, false);
        check_draw_image_table(n, false, false, true);
        check_draw_image_table(n, false, true, false);
    }
}

#[test]
fn gpu_draw_image_tables_reach_entries_64_and_199() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    for n in [65, 200] {
        check_draw_image_table(n, true, false, false);
        check_draw_image_table(n, true, false, true);
    }
}

#[test]
fn the_64_entry_draw_image_table_block_is_unchanged() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    check_draw_image_table(64, false, false, false);
    check_draw_image_table(64, true, false, false);
}

#[test]
fn a_draw_with_an_empty_image_table_uploads_null_image_and_comparing_sampler_slots() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    check_draw_image_table(0, false, true, false);
}

/// The info word of a bound T# (`put_lod_info`): a counted T# (word 5 bit 25) with the feedback on gets bank, level count and view minimum LOD in
/// the stage's data and no taint; a T# that does not count (bit 25 clear, whatever its bank field and other bits hold) leaves the data as it was.
#[test]
fn lodfeed_a_counted_t_sharp_gets_its_info_word_and_a_plain_one_changes_nothing() {
    use crate::gpu::native_frame::lodfeed::{ResForm, StageLod};
    let mut stage = io(0xbb, vec![], vec![]);
    stage.lod_forms = Arc::from(vec![ResForm { handled: true, chain: false, image_used: true }]);
    // T# words: base level 0, last level `levels - 1` (word 3 bits 16..19), word 5 bit 25 and the bank in word 6 bits 7:0.
    let raw = |w5: u32, w6: u32, levels: u32| [0x1000, 0, 0, 9 << 28 | 0x924 | (levels - 1) << 16, 0, w5, w6, 0];
    for bank in 0..=255u32 {
        let mut data = vec![0xDEAD_BEEF_u32; 8];
        put_lod_info(&stage, 0, &raw(1 << 25, bank, 4), 3, &mut data, StageLod::On).unwrap();
        assert_eq!(data[3], rdna::translate::lodfeed::info_word(bank, 0, 4, 0), "bank {bank}");
        assert!(data.iter().enumerate().all(|(k, w)| k == 3 || *w == 0xDEAD_BEEF), "only its own word is written");
        // Must change nothing: counting off, and other bits of words 5 and 6 set.
        let mut data = vec![0xDEAD_BEEF_u32; 8];
        put_lod_info(&stage, 0, &raw(!(1 << 25), bank | 0xFFFF_FF00, 4), 3, &mut data, StageLod::On).unwrap();
        assert!(data.iter().all(|w| *w == 0xDEAD_BEEF), "bank {bank}");
    }
    // Where the word is out of the block: the draw's own named refusal.
    assert_eq!(put_lod_info(&stage, 0, &raw(1 << 25, 1, 1), 99, &mut [0u32; 8], StageLod::On), Err(refusal::BINDING_MISMATCH));
}

/// A draw whose stage binds a counted T# is run (a verdict `Done`, no hole, nothing booked as an unrun writer): it was left out before. In a
/// program of the plain form (no feedback in the stage) the T# is tainted by name and its info word stays 0; with the bit clear the data is
/// what it always was. (The bindless form needs the process's descriptor table, a device: the info word itself is the test above.)
#[test]
fn lodfeed_a_draw_whose_stage_counts_runs_and_writes_the_info_word() {
    use crate::gpu::native_frame::lodfeed::ResForm;
    let run = |w5: u32, bank: u32| -> (Verdict, Vec<Vec<u32>>, usize) {
        let mut r = rig();
        let regs = regs_with(0x10d0980000);
        let (vs, ps, named) = textured(0x1000, 0x10_0100);
        let mut ps = ps.unwrap();
        ps.resources[0] = Resolved::Image(Tsharp::decode(&[0x1000, 0, 0, 9 << 28 | 0x924, 0, w5, bank, 0]));
        ps.lod_feed = Some(super::super::lodfeed::FeedSlot::at(0));
        ps.lod_forms = Arc::from(vec![ResForm { handled: true, chain: false, image_used: true }, ResForm::default()]);
        *r.script.borrow_mut() = Some(Ok((vs, Some(ps))));
        r.store = Store(Ok(program(named, true)));
        let v = r.auto(&regs);
        let holes = r.holes.0.len();
        let up = r.uploads.borrow().clone();
        (v, up, holes)
    };
    let at = 32; // `io()`'s res_info, the first image's block
    let (v, up, holes) = run(1 << 25, 7);
    assert_eq!((v, holes), (Verdict::Done, 0));
    assert!(up.iter().filter_map(|u| u.get(at)).all(|w| *w == 0), "{up:?}");
    // Not counted: the same draw, the same data.
    let (v2, up2, holes2) = run(0, 7);
    assert_eq!((v2, holes2), (Verdict::Done, 0));
    assert_eq!(up.len(), up2.len());
}

// ---------------------------------------------------------------------------------------------
// Raster state from the game's registers: the depth bias word, the point size, the gfx10-only registers
// ---------------------------------------------------------------------------------------------

#[test]
fn the_depth_bias_word_is_the_unit_of_the_draws_state_for_every_class_of_word() {
    use crate::gpu::native_pass::direct::part::BiasUnit as U;
    let with = |fmt: u32, d16: bool| {
        let mut r = two_face_regs(6);
        let (scale, offset) = (targets::ctx(&r, 0x28B80), targets::ctx(&r, 0x28B84));
        set(&mut r, 0x28B88, scale);
        set(&mut r, 0x28B8C, offset);
        set(&mut r, 0x28B78, fmt);
        if d16 {
            set(&mut r, 0x28040, 1);
        }
        state(&r, 0)
    };
    // The saves' word for D32 float (-23, float): Vulkan's own unit, the factor as it is.
    assert_eq!(with(0xE9 | (1 << 8), false).map(|s| (s.bias_unit, s.depth_bias_enable)), Ok((U::Format, true)));
    // D16 with (-16, 0): the same, and (-24, 0) on a D32 float: a constant unit; a float word on D16 is the named Vulkan gap.
    assert_eq!(with(0xF0, true).map(|s| s.bias_unit), Ok(U::Format));
    assert_eq!(with(0xE8, false).map(|s| s.bias_unit), Ok(U::Constant { exp: -24, bits: 0 }));
    assert_eq!(with(0xE9, true).map(|s| s.bias_unit), Ok(U::Constant { exp: -23, bits: 16 }));
    assert_eq!(with(0xEC | (1 << 8), false).map(|s| s.bias_unit), Ok(U::Mantissa { exp: -20 }));
    assert_eq!(with(0xE9 | (1 << 8), true).err(), Some(ds::refusal::DEPTH_BIAS_FLOAT_ON_UNORM));
}

#[test]
fn a_constant_depth_bias_unit_is_exact_where_the_device_offers_the_float_representation() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let run = |fmt: u32, feature: bool| {
        let mut r = rig();
        script_textured(&mut r, 0x1000, 0x10_0100);
        r.features.set([false, feature, false]);
        let mut regs = two_face_regs(6);
        let (scale, offset) = (targets::ctx(&regs, 0x28B80), targets::ctx(&regs, 0x28B84));
        set(&mut regs, 0x28B88, scale);
        set(&mut regs, 0x28B8C, offset);
        set(&mut regs, 0x28B78, fmt);
        let v = r.auto(&regs);
        (v, r.take())
    };
    // (-24, 0) on a D32 float: refused without VK_EXT_depth_bias_control (Vulkan's r is not constant there), drawn with it.
    assert_eq!(run(0xE8, false).0, Verdict::Skip("depth_bias_unorm_word_on_float"));
    assert_eq!(run(0xE8, true).0, Verdict::Done);
    // (-23, 1) on a D32 float: Vulkan's own unit on any device, the same draw.
    for feature in [false, true] {
        let (v, log) = run(0xE9 | (1 << 8), feature);
        assert_eq!(v, Verdict::Done, "{feature}");
        assert!(log.iter().any(|l| l.starts_with("state cb1") && l.contains("bias true")), "{log:#?}");
    }
}

/// The vertex stage's control dword of a draw: bits 0..1 the clip planes, bits 16..31 the point size (`Spec::clip_planes`).
#[test]
fn the_vertex_stages_control_dword_holds_the_point_size_of_the_registers() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    const AT: usize = 48;
    let run = |setup: &dyn Fn(&mut Regs), features: [bool; 3]| {
        let mut r = rig();
        let (mut vs, ps, named) = textured(0x1000, 0x10_0110);
        vs.clip_info = Some(AT);
        *r.script.borrow_mut() = Some(Ok((vs, ps)));
        r.store = Store(Ok(program(named, true)));
        r.features.set(features);
        let mut regs = regs_with(0x10d0980000);
        setup(&mut regs);
        let v = r.auto(&regs);
        let word = r.uploads.borrow().first().map(|u| u[AT]);
        (v, word, regs, r.holes.0.iter().map(|h| h.name.to_string()).collect::<Vec<_>>())
    };
    let points = |size: u32, minmax: u32| move |r: &mut Regs| {
        r.set(Space::Uc, 0x242, 1);
        // (A point list's draw is of the point class: VGT_GS_OUT_PRIM_TYPE 0.)
        set(r, 0x28A6C, 0);
        set(r, 0x28A00, size);
        set(r, 0x28A04, minmax);
    };
    // A triangle list: one pixel (8) in bits 16..31, whatever the point registers say; no large point is asked of the device.
    let (v, word, regs, _) = run(&|r| set(r, 0x28A00, 40 | (40 << 16)), [false; 3]);
    assert_eq!(v, Verdict::Done);
    assert_eq!(word, Some(ds::clip_plane_bits(targets::ctx(&regs, 0x28810)) | 8 << 16));
    // A point list of one pixel needs nothing of the device; a size of 16 (two pixels) is PointSize 2.0 in the dword and needs largePoints.
    let (v, word, regs, _) = run(&points(8 | (8 << 16), 0xFFFF_0000), [false; 3]);
    assert_eq!((v, word), (Verdict::Done, Some(ds::clip_plane_bits(targets::ctx(&regs, 0x28810)) | 8 << 16)));
    assert_eq!(run(&points(16 | (16 << 16), 0xFFFF_0000), [false; 3]).0, Verdict::Skip("point_size_unoffered"));
    let (v, word, regs, _) = run(&points(16 | (16 << 16), 0xFFFF_0000), [false, false, true]);
    assert_eq!((v, word), (Verdict::Done, Some(ds::clip_plane_bits(targets::ctx(&regs, 0x28810)) | 16 << 16)));
    assert_eq!(f32::from(16u16) / 8.0, 2.0);
    // The limits clamp it (min 24: three pixels); the point polygon mode (a triangle list) takes the same size.
    let (_, word, _, _) = run(&points(16 | (16 << 16), 24 | (64 << 16)), [false, false, true]);
    assert_eq!(word.map(|w| w >> 16), Some(24));
    let mut poly = regs_with(0x10d0980000);
    let mode = targets::ctx(&poly, 0x28814) | (1 << 3);
    set(&mut poly, 0x28814, mode);
    set(&mut poly, 0x28A00, 32 | (32 << 16));
    set(&mut poly, 0x28A04, 0xFFFF_0000);
    assert_eq!(state(&poly, 1).map(|s| (s.polygon_mode, s.point_size)), Ok((vk::PolygonMode::POINT, 32)));
    // The refusals of the fields.
    assert_eq!(run(&points(8 | (16 << 16), 0xFFFF_0000), [false, false, true]).0, Verdict::Skip("point_size_not_square"));
    assert_eq!(run(&points(8 | (8 << 16), 16 | (8 << 16)), [false, false, true]).0, Verdict::Skip("point_size_limits_inverted"));
    assert_eq!(run(&points(0, 0xFFFF_0000), [false, false, true]).0, Verdict::Skip("point_size_zero"));
    // The vertex stage's own size (PA_CL_VS_OUT_CNTL bit 16) is the program's `PointSize` (`rdna::translate::posexport`), not the dword's: the size words are
    // not read (a rectangle, zero), the device needs largePoints (the program's value is data, so a size of 1.0 included), and the limits must cover the
    // device's pointSizeRange ([1, 2047.5] in the rig: 8 and 16380 in the unit).
    let vertex = |size: u32, minmax: u32| move |r: &mut Regs| {
        points(size, minmax)(r);
        set(r, 0x2881C, 1 << 16);
    };
    for size in [8 | (8 << 16), 0, 8 | (16 << 16)] {
        assert_eq!(run(&vertex(size, 0xFFFF_0000), [false; 3]).0, Verdict::Skip("point_size_unoffered"), "size {size:#x}");
        let (v, word, regs, _) = run(&vertex(size, 0xFFFF_0000), [false, false, true]);
        assert_eq!((v, word), (Verdict::Done, Some(ds::clip_plane_bits(targets::ctx(&regs, 0x28810)))), "size {size:#x}");
    }
    for (limits, ok) in [(8 | (16380 << 16), true), (9 | (16380 << 16), false), (8 | (16379 << 16), false), (0xFFFF_0000, true)] {
        let v = run(&vertex(8 | (8 << 16), limits), [false, false, true]).0;
        assert_eq!(v, if ok { Verdict::Done } else { Verdict::Skip("point_size_vertex_limits_narrower") }, "limits {limits:#x}");
    }
    assert_eq!(run(&vertex(8 | (8 << 16), 16 | (8 << 16)), [false, false, true]).0, Verdict::Skip("point_size_limits_inverted"));
    // Bit 16 on a triangle list asks nothing of the device: the draw has no point.
    let (v, word, regs, _) = run(&|r| set(r, 0x2881C, 1 << 16), [false; 3]);
    assert_eq!((v, word), (Verdict::Done, Some(ds::clip_plane_bits(targets::ctx(&regs, 0x28810)) | 8 << 16)));
    // A register the console's layout does not have: counted as a hole, drawn.
    let (v, _, _, holes) = run(&|r| set(r, 0x283A8, 0x0100), [false; 3]);
    assert_eq!((v, holes), (Verdict::Done, vec!["register_layout_gfx10_only:PA_SC_HORIZ_GRID".to_string()]));
    let (v, _, _, holes) = run(&|_| {}, [false; 3]);
    assert_eq!((v, holes.len()), (Verdict::Done, 0));
}

/// What the vertex stage of the rig's script says about the instance id: it names the instance-id VGPR (`Ok(true)`), names no such VGPR
/// (`Ok(false)`), or cannot say (`Err`).
fn script_names_instance_id(r: &Rig, v: Result<bool, &'static str>) {
    let mut script = r.script.borrow_mut();
    let Some(Ok((vs, _))) = script.as_mut() else { panic!("a stage script") };
    vs.fetch = FetchProof::default().with_instance_id(v);
}

/// The private multi-instanced draw (the reader hands it over as a DRAW_INDEX_2 whose instance count is the packet's): `count` indices from
/// the packet's index address, drawn `instances` times (Vulkan `vkCmdDrawIndexed`, `instanceCount`); every value of the ids field has its
/// own outcome. Must change nothing: a DRAW_INDEX_2 of the same instance count draws the same and names nothing.
#[test]
fn a_multi_instanced_draw_is_one_indexed_draw_of_count_indices_instances_times() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = index_regs(0);
    let (lo, hi) = (INDEX_AT as u32, (INDEX_AT >> 32) as u32);
    let payload = [6, lo, hi, 6, 0];
    // No ids table: drawn 3 times, nothing named (the table has nothing to be read by).
    let mut r = indexed_rig();
    assert_eq!(r.draw_ids(&regs, op::DRAW_INDEX_2, &payload, 3, false, Some(0)), Verdict::Done);
    r.close();
    let log = r.take();
    assert_eq!(log.iter().filter(|l| l.starts_with("draw_indexed") && l.ends_with(" 6 x3")).count(), 1, "{log:#?}");
    assert!(r.holes.0.is_empty(), "{:?}", r.holes.0.iter().map(|h| h.to_string()).collect::<Vec<_>>());
    // One instance is the plain draw.
    assert_eq!(r.draw_ids(&regs, op::DRAW_INDEX_2, &payload, 1, false, Some(0)), Verdict::Done);
    r.close();
    assert!(r.take().iter().any(|l| l.starts_with("draw_indexed") && l.ends_with(" 6")));
    // Must change nothing: a DRAW_INDEX_2 of the walk's 3 instances draws the same and names nothing.
    let mut same = indexed_rig();
    assert_eq!(same.draw(&regs, op::DRAW_INDEX_2, &payload, 3, false), Verdict::Done);
    same.close();
    assert_eq!(same.take().iter().filter(|l| l.starts_with("draw_indexed") && l.ends_with(" 6 x3")).count(), 1);
    assert!(same.holes.0.is_empty());
    // The initiator and the index checks are the DRAW_INDEX_2 consumer's: a source select that is not the DMA one, a base the index width does
    // not divide and a count past the max size are its named refusals.
    let mut bad = indexed_rig();
    assert_eq!(bad.draw_ids(&regs, op::DRAW_INDEX_2, &[6, lo, hi, 6, 2], 3, false, Some(0)), Verdict::Skip("draw_initiator_unsupported:source_select"));
    assert_eq!(bad.draw_ids(&regs, op::DRAW_INDEX_2, &[6, lo + 1, hi, 6, 0], 3, false, Some(0)), Verdict::Skip(refusal::INDEX_BASE_MISALIGNED));
    // A predicated one is refused as every predicated draw.
    assert_eq!(bad.draw_ids(&regs, op::DRAW_INDEX_2, &payload, 3, true, Some(0)), Verdict::Skip(refusal::DRAW_PREDICATED));
}

/// The ids of a multi-instanced draw (a range of the rig's arena, in dwords: one per instance).
const IDS_AT: u64 = 0x10_3000;

/// An ids table whose vertex program names no instance-id VGPR is not read: drawn as one draw of its instances, with the label
/// `draw_multi_instanced_ids_unread` once and no args job. Must change nothing: the same stages with no ids table (address 0) and a
/// DRAW_INDEX_2 name nothing and draw the same.
#[test]
fn a_multi_instanced_ids_table_the_vertex_program_does_not_name_is_labelled_unread_and_drawn_plain() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = index_regs(0);
    let payload = [6, INDEX_AT as u32, (INDEX_AT >> 32) as u32, 6, 0];
    let names = |r: &Rig| r.holes.0.iter().map(|h| h.name.clone()).collect::<Vec<_>>();
    let mut r = indexed_rig();
    script_names_instance_id(&r, Ok(false));
    assert_eq!(r.draw_ids(&regs, op::DRAW_INDEX_2, &payload, 2, false, Some(IDS_AT)), Verdict::Done);
    r.close();
    let log = r.take();
    assert!(log.iter().any(|l| l.starts_with("draw_indexed") && l.ends_with(" 6 x2")), "{log:#?}");
    assert!(!log.iter().any(|l| l.starts_with("job Args") || l.starts_with("draw_indexed_indirect")), "{log:#?}");
    assert_eq!(names(&r), vec![refusal::MULTI_INSTANCED_IDS_UNREAD.to_string()]);
    // The same stage, no ids table and then a plain DRAW_INDEX_2: nothing more is named and the draw is the same.
    let before = r.holes.0.len();
    assert_eq!(r.draw_ids(&regs, op::DRAW_INDEX_2, &payload, 2, false, Some(0)), Verdict::Done);
    assert_eq!(r.draw(&regs, op::DRAW_INDEX_2, &payload, 2, false), Verdict::Done);
    assert_eq!(r.holes.0.len(), before);
    // A stage of the form that subtracts the start instance never reads the table either: still the label, not the form's refusal.
    r.instance.set(Instance::Slot(2));
    assert_eq!(r.draw_ids(&regs, op::DRAW_INDEX_2, &payload, 2, false, Some(IDS_AT)), Verdict::Done);
}

/// An ids table whose vertex program names the instance-id VGPR (or whose code the stage cannot say) is bound with no form of the program of
/// its own: the args job makes one indexed record per instance (`rdna::kernels::ARGS_FORM_IDS`: the draw's index count, one instance, first
/// instance = the table's dword) and one indirect draw runs them, `firstInstance` giving the plain form's `InstanceIndex` the id. No CPU
/// read of the table (it may be a shader's output). Every value of each field: 1 and many instances, a table the GPU wrote, a device limited
/// to one draw per call, a device without `drawIndirectFirstInstance` (a made-up device report).
#[test]
fn a_multi_instanced_ids_table_the_vertex_program_names_is_bound_by_an_args_job_and_one_indirect_draw() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = index_regs(0);
    let payload = [6, INDEX_AT as u32, (INDEX_AT >> 32) as u32, 6, 0];
    for (stage, instances) in [(Ok(true), 2u32), (Err("vgpr_vop3_interp_unsized"), 3), (Ok(true), 1)] {
        let mut r = indexed_rig();
        script_names_instance_id(&r, stage);
        assert_eq!(r.draw_ids(&regs, op::DRAW_INDEX_2, &payload, instances, false, Some(IDS_AT)), Verdict::Done, "{stage:?}");
        r.close();
        let log = r.take();
        let job = format!("job Args form=3 count={instances} flags=0 src_stride=4 index_elems=0 guest={IDS_AT:#x} count_src=0x0 dst=700+0x10 ids_index_count=6");
        let at = log.iter().position(|l| *l == job).unwrap_or_else(|| panic!("{job} in {log:#?}"));
        let draw = format!("draw_indexed_indirect cb1 700 0x10 {instances} 20");
        assert!(at < log.iter().position(|l| *l == draw).unwrap_or_else(|| panic!("{draw} in {log:#?}")), "{stage:?}: the job before the draw");
        // The table is declared as read by the device (an indirect use) before the rendering begins, the index range as a read.
        let begin = log.iter().position(|l| l.starts_with("begin")).unwrap();
        let used = format!("use buffer 0x3000+{:#x} Indirect", 4 * instances);
        assert!(log.iter().position(|l| *l == used).unwrap_or_else(|| panic!("{used} in {log:#?}")) < begin);
        assert!(!log.iter().any(|l| l.starts_with("draw_indexed ")), "no direct draw: {log:#?}");
        // The vertex stage keeps its one form: no start-instance slot.
        assert!(r.holes.0.is_empty(), "{:?}", r.holes.0.iter().map(|h| h.to_string()).collect::<Vec<_>>());
        // No CPU read of the table.
        assert!(r.arena.reads.borrow().iter().all(|g| g.base != IDS_AT), "{:?}", r.arena.reads.borrow());
    }
    // A table a shader wrote this frame is bound the same (no byte of it is read on the CPU).
    let mut gpu = indexed_rig();
    gpu.arena.gpu_written.push(GuestRange { base: IDS_AT, len: 0x100 });
    assert_eq!(gpu.draw_ids(&regs, op::DRAW_INDEX_2, &payload, 2, false, Some(IDS_AT)), Verdict::Done);
    gpu.close();
    assert!(gpu.take().contains(&"draw_indexed_indirect cb1 700 0x10 2 20".to_string()));
    // A device that draws one record per call (no multiDrawIndirect): one call each, the records 20 bytes apart.
    let mut one = indexed_rig();
    one.indirect.set((1, true));
    assert_eq!(one.draw_ids(&regs, op::DRAW_INDEX_2, &payload, 3, false, Some(IDS_AT)), Verdict::Done);
    one.close();
    let log = one.take();
    for at in ["0x10", "0x24", "0x38"] {
        assert!(log.contains(&format!("draw_indexed_indirect cb1 700 {at} 1 20")), "{at} in {log:#?}");
    }
    // A device that lists drawIndirectFirstInstance off cannot draw a record's first instance: named, nothing recorded.
    let mut off = indexed_rig();
    off.indirect.set((64, false));
    assert_eq!(off.draw_ids(&regs, op::DRAW_INDEX_2, &payload, 2, false, Some(IDS_AT)), Verdict::Skip(refusal::INDIRECT_FIRST_INSTANCE_UNAVAILABLE));
    // Must change nothing: with the feature off, no table (address 0) and a DRAW_INDEX_2 draw directly as before.
    assert_eq!(off.draw_ids(&regs, op::DRAW_INDEX_2, &payload, 2, false, Some(0)), Verdict::Done);
    assert_eq!(off.draw(&regs, op::DRAW_INDEX_2, &payload, 2, false), Verdict::Done);
    off.close();
    assert_eq!(off.take().iter().filter(|l| l.starts_with("draw_indexed ") && l.ends_with(" 6 x2")).count(), 2);
}

/// The vertex stage of the form that counts the instance id from 0 (`Spec::base_instance_sgpr`: a start-instance slot; `Spec::clip_planes`)
/// subtracts `firstInstance`, so no first instance gives it the table's id: the draw is refused by name. A table address that is not a
/// multiple of 4 is named. Must change nothing: the same stages draw a table-less draw as any other.
#[test]
fn a_multi_instanced_ids_table_for_the_form_that_subtracts_the_start_instance_is_refused_by_name() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = index_regs(0);
    let payload = [6, INDEX_AT as u32, (INDEX_AT >> 32) as u32, 6, 0];
    let mut slot = indexed_rig();
    script_names_instance_id(&slot, Ok(true));
    slot.instance.set(Instance::Slot(2));
    assert_eq!(slot.draw_ids(&regs, op::DRAW_INDEX_2, &payload, 2, false, Some(IDS_AT)), Verdict::Skip(refusal::MULTI_INSTANCED_IDS_BASE_FORM));
    assert_eq!(slot.draw_ids(&regs, op::DRAW_INDEX_2, &payload, 2, false, Some(0)), Verdict::Done);
    let mut clip = indexed_rig();
    script_names_instance_id(&clip, Ok(true));
    {
        let mut script = clip.script.borrow_mut();
        let Some(Ok((vs, _))) = script.as_mut() else { panic!("a stage script") };
        vs.clip_info = Some(0);
    }
    assert_eq!(clip.draw_ids(&regs, op::DRAW_INDEX_2, &payload, 2, false, Some(IDS_AT)), Verdict::Skip(refusal::MULTI_INSTANCED_IDS_BASE_FORM));
    let mut odd = indexed_rig();
    assert_eq!(odd.draw_ids(&regs, op::DRAW_INDEX_2, &payload, 2, false, Some(IDS_AT + 2)), Verdict::Skip(refusal::MULTI_INSTANCED_IDS_MISALIGNED));
}

#[test]
fn allwhy_a_predicated_draw_also_names_unset_instances_and_keeps_its_verdict() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = regs_with(0x10d0980000);
    let at = At { queue: 0, submit: 1, packet: 0x2000, seq: 3 };
    let c = CommandCtx {
        queue: at.queue, submit: at.submit, seq: at.seq, opcode: op::DRAW_INDEX_AUTO, at: at.packet,
        payload: &[3, 2], regs: &regs, index_base: 0, index_count: 0, draw_indirect_base: 0,
        dispatch_indirect_base: 0, bases_unknown: 0, num_instances: 1, num_instances_set: false,
        predicated: true, instance_ids: None,
    };
    let run = |run_all, observe| {
        let mut r = rig();
        script_textured(&mut r, 0x1000, 0x10_0100);
        r.unrun.run_all = run_all;
        let io = Io { arena: &r.arena, rec: &mut r.rec, holes: &mut r.holes };
        let mut cx = Ctx::replay(io, &mut r.imgs, &r.store, &mut r.unrun);
        let mut evidence = allwhy::Evidence::default();
        let verdict = if observe { r.lane.draw_observed(&at, &c, &mut cx, &mut evidence) } else { r.lane.draw(&at, &c, &mut cx) };
        assert_eq!(verdict, Verdict::Skip(refusal::DRAW_PREDICATED));
        assert_eq!(count(&r.log.borrow(), "draw cb"), 0);
        assert_eq!(r.holes.0.last().map(|h| h.name.as_str()), Some(refusal::DRAW_PREDICATED));
        assert_eq!(evidence.contains(refusal::DRAW_PREDICATED), observe);
        assert_eq!(evidence.contains(refusal::NUM_INSTANCES_UNSET), observe);
        let mut tally = super::super::issue::sched::Tally::default();
        tally.note_taint(verdict, r.unrun.taint.is_tainted(at.cmd()));
        let mut clean_rig = rig();
        script_textured(&mut clean_rig, 0x1000, 0x10_0100);
        clean_rig.unrun.run_all = run_all;
        let clean_at = At { packet: at.packet + 32, seq: at.seq + 1, ..at };
        let clean = CommandCtx { predicated: false, num_instances_set: true, at: clean_at.packet, seq: clean_at.seq, ..c };
        let mut cx = Ctx::replay(Io { arena: &clean_rig.arena, rec: &mut clean_rig.rec, holes: &mut clean_rig.holes },
            &mut clean_rig.imgs, &clean_rig.store, &mut clean_rig.unrun);
        let mut clean_evidence = allwhy::Evidence::default();
        let clean = if observe { clean_rig.lane.draw_observed(&clean_at, &clean, &mut cx, &mut clean_evidence) } else { clean_rig.lane.draw(&clean_at, &clean, &mut cx) };
        assert_eq!(clean, Verdict::Done);
        tally.note_taint(clean, clean_rig.unrun.taint.is_tainted(clean_at.cmd()));
        r.close();
        clean_rig.close();
        let holes = r.holes.0.iter().chain(&clean_rig.holes.0).map(ToString::to_string).collect::<Vec<_>>();
        let operations = r.log.borrow().iter().chain(clean_rig.log.borrow().iter()).cloned().collect::<Vec<_>>();
        (tally, holes, operations, r.unrun.log, r.unrun.taint)
    };
    let strict = run(false, false);
    let baseline = run(true, false);
    assert_eq!(strict.0.refused(), 1);
    assert_eq!(strict.0.total(), 2);
    assert_eq!(strict, run(false, true));
    assert_eq!(baseline, run(true, true));
}

struct DrawParity { depth: bool }

impl allwhy::ParityFixture for DrawParity {
    type Outcome = (Vec<Verdict>, Vec<Hole>, Vec<(String, String)>, Vec<String>,
        Vec<(&'static str, u64)>, Vec<(u64, (u32, u32), super::super::images::Must)>, super::super::issue::taint::Taint,
        Vec<PassViews>, Vec<Vec<u32>>);

    fn run<D: allwhy::ReplayDiagnostics, P: PicturePolicy>(&self, run_all: bool) -> Self::Outcome {
        use allwhy::what_if::Policy;
        use allwhy::writer_log::{Predication, WriterFence, WriterOwner};
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let regs = if self.depth { regs_with_depth(0x10d0980000, zctl(7), false) } else { regs_with(0x10d0980000) };
        let mut r = rig_with_writer::<D::Census, P, D::WhatIf>();
        script_textured(&mut r, 0x1000, 0x10_0100);
        r.lane.set_run_all(run_all);
        r.unrun.run_all = run_all;
        let mut totals = D::Totals::default();
        let mut frame = D::start(&totals, 0);
        if D::WhatIf::ENABLED { r.rec.writers.attach(D::collecting(&mut frame)); }
        let mut verdicts = Vec::new();
        // The clean control precedes the predicated command. A later draw of
        // the same attachment can legitimately need the skipped writer.
        for (seq, predicated) in [(1, false), (2, true)] {
            let at = At { queue: 0, submit: 1, packet: 0x2000 + 4 * seq, seq };
            let c = CommandCtx { queue: at.queue, submit: at.submit, seq, opcode: op::DRAW_INDEX_AUTO, at: at.packet,
                payload: &[3, 2], regs: &regs, index_base: 0, index_count: 0, draw_indirect_base: 0, dispatch_indirect_base: 0,
                bases_unknown: 0, num_instances: 1, num_instances_set: !predicated, predicated, instance_ids: None };
            let start = r.holes.0.len();
            r.unrun.cmd = at.cmd();
            if D::WhatIf::ENABLED {
                r.rec.writers.command(Some(WriterOwner { at, opcode: c.opcode }),
                    if predicated { Predication::Unproved } else { Predication::Unconditional }, &r.unrun);
            }
            let io = Io { arena: &r.arena, rec: &mut r.rec, holes: &mut r.holes };
            let mut cx = Ctx::replay(io, &mut r.imgs, &r.store, &mut r.unrun);
            let verdict = if D::ENABLED {
                use allwhy::what_if::Policy;
                let mut evidence = std::mem::take(D::collecting(&mut frame).start(at, c.opcode));
                let verdict = if D::WhatIf::ENABLED {
                    r.lane.draw_what_if(&at, &c, &mut cx, &mut evidence, D::what_if(&mut frame))
                } else {
                    r.lane.draw_observed(&at, &c, &mut cx, &mut evidence)
                };
                let holes = &r.holes.0[start..];
                evidence.actual_holes(at, holes);
                let frame = D::collecting(&mut frame);
                *frame.start(at, c.opcode) = evidence;
                frame.finish(at, c.opcode, verdict, allwhy::first_hole(holes, at, verdict), r.unrun.taint.is_tainted(at.cmd()), false);
                verdict
            } else {
                r.lane.draw(&at, &c, &mut cx)
            };
            verdicts.push(verdict);
        }
        assert_eq!(verdicts, [Verdict::Done, Verdict::Skip(refusal::DRAW_PREDICATED)]);
        assert_eq!(r.rec.writer_calls.get() != 0, D::WhatIf::ENABLED);
        let report = D::finish(frame, &mut totals);
        assert_eq!(report.is_some(), D::ENABLED);
        if let Some(report) = report {
            use allwhy::what_if::Policy;
            assert!(report.contains(refusal::NUM_INSTANCES_UNSET));
            if D::WhatIf::ENABLED {
                assert!(report.contains("check=draw.packet.required_words"));
                assert!(report.contains("check=draw.color_pass.load_contents"));
                assert!(report.contains("check=draw.depth.load_contents"));
            }
        }
        r.close();
        let census = r.lane.take_census_rows();
        if !<D::Census as allwhy::Census>::ENABLED { assert!(census.cover.is_empty()); }
        if self.depth {
            assert!(r.imgs.covers.iter().any(|(base, _, must)| *base == DEPTH_BASE && matches!(must, Must::Rect { .. })), "depth overwrite coverage: {:?}", r.imgs.covers);
        }
        let operations = r.take();
        let reasons = r.holes.1.iter().map(|reason| (reason.first_text(), reason.text())).collect();
        let passes = r.passes.borrow().clone();
        let uploads = r.uploads.borrow().clone();
        (verdicts, r.holes.0, reasons, operations, r.imgs.writes, r.imgs.covers, r.unrun.taint, passes, uploads)
    }
}

#[test]
fn allwhy_draw_and_depth_preserve_recorded_work_across_replay_policies() {
    allwhy::check_parity(DrawParity { depth: false });
    allwhy::check_parity(DrawParity { depth: true });
}

#[test]
fn writer_log_joined_draws_keep_both_writers_and_indirect_stays_conditional() {
    use allwhy::{CollectWithWhatIf, ReplayDiagnostics};
    use allwhy::writer_log::{Attribution, Predication, ReadVersion, Resource, Unrecorded, WriterFence, WriterOwner};
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig_with_writer::<super::super::images::NoDiag, PicturesOff, allwhy::what_if::On>();
    let mut frame = CollectWithWhatIf::start(&Default::default(), 0);
    let frame = CollectWithWhatIf::collecting(&mut frame);
    r.rec.writers.attach(frame);
    r.barrier.set(false);
    let regs = regs_with(0x10d0980000);
    let base = 0x10_0100;
    let (mut vs, ps, named) = textured(0x1000, base);
    vs.written[0] = true;
    *r.script.borrow_mut() = Some(Ok((vs.clone(), ps.clone())));
    r.store = Store(Ok(program(named, true)));
    for seq in [3, 4] {
        r.seq = seq;
        let at = At { queue: 0, submit: 1, packet: 0x2000, seq };
        r.rec.writers.command(Some(WriterOwner { at, opcode: op::DRAW_INDEX_AUTO }), Predication::Unconditional, &r.unrun);
        assert_eq!(r.auto(&regs), Verdict::Done);
    }
    assert_eq!(r.passes.borrow().len(), 1);
    assert_eq!(count(&r.log.borrow(), "draw cb"), 2);
    r.seq = 5;
    r.ring = 0xABCD;
    r.draw_indirect_base = 0x10_2000;
    let opcode = op::DRAW_INDIRECT;
    let at = At { queue: 0, submit: 1, packet: 0x2000, seq: r.seq };
    r.rec.writers.command(Some(WriterOwner { at, opcode }), Predication::Unconditional, &r.unrun);
    assert_eq!(r.draw(&regs, opcode, &[0x40, 0, 0, 2], 1, false), Verdict::Done);
    assert_eq!(count(&r.log.borrow(), "draw_indirect"), 1);
    r.seq = 6;
    let null_base = base + 0x200;
    vs.resources[0] = vsharp(null_base, 0);
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    r.rec.writers.command(Some(WriterOwner { at: At { seq: r.seq, ..at }, opcode: op::DRAW_INDEX_AUTO }), Predication::Unconditional, &r.unrun);
    assert_eq!(r.auto(&regs), Verdict::Done);
    r.rec.writers.finish(true);
    let view = frame.writer_read_view(&r.unrun, None);
    view.visit_attribution(base..base + 64, ReadVersion::Ordered(Resource::Buffer), |part| {
        let Attribution::Candidates { base: None, later } = part.result else { panic!("{part:?}") };
        assert_eq!(later.iter().map(|p| p.owner.unwrap().at.seq).collect::<Vec<_>>(), [3, 4, 5]);
    }).unwrap();
    view.visit_attribution(null_base..null_base + 4, ReadVersion::Ordered(Resource::Buffer), |part| {
        assert_eq!(part.result, Attribution::Unrecorded(Unrecorded::NoWriter));
    }).unwrap();
}

#[test]
fn writer_log_two_face_draw_has_one_publication_batch() {
    use allwhy::{CollectWithWhatIf, ReplayDiagnostics};
    use allwhy::writer_log::{Predication, WriterFence, WriterOwner};
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut r = rig_with_writer::<super::super::images::NoDiag, PicturesOff, allwhy::what_if::On>();
    let mut frame = CollectWithWhatIf::start(&Default::default(), 0);
    r.rec.writers.attach(CollectWithWhatIf::collecting(&mut frame));
    let at = At { queue: 0, submit: 1, packet: 0x2000, seq: r.seq };
    r.rec.writers.command(Some(WriterOwner { at, opcode: op::DRAW_INDEX_AUTO }), Predication::Unconditional, &r.unrun);
    script_textured(&mut r, 0x1000, 0x10_0100);
    assert_eq!(r.auto(&two_face_regs(6)), Verdict::Done);
    assert_eq!(count(&r.log.borrow(), "draw cb"), 2);
    assert_eq!(r.rec.writer_calls.get(), 1);
}

#[test]
fn what_if_draw_tainted_depth_does_not_publish_overwrite_coverage() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = regs_with_depth(0x10d0980000, zctl(7), false);
    for tainted in [false, true] {
        let mut r = rig();
        script_textured(&mut r, 0x1000, 0x10_0100);
        r.unrun.run_all = true;
        r.unrun.cmd = 1;
        if tainted { r.unrun.note(GuestRange { base: 0x10_0100, len: 0x40 }); }
        r.seq = 3;
        assert_eq!(r.auto(&regs), Verdict::Done);
        assert_eq!(r.unrun.taint.is_tainted(3), tainted);
        let cover = proved_covers(&r, DEPTH_BASE);
        assert_eq!(cover.len(), 1);
        assert_eq!(matches!(cover[0].1, Must::Rect { .. }), !tainted);
    }
}

pub(in crate::gpu::native_frame) fn seal_exact_draw_guards_fixture() -> rdna::seal::WitnessBatch {
    let at = At { queue: 0, submit: 1, seq: 2, packet: 0x20 };
    let mut scope = allwhy::what_if::Scope::seal_fixture();
    let mut visit = DrawVisit { at, scope: &mut scope };
    let words = [0; 10];
    for (opcode, required) in [
        (op::DRAW_INDEX_AUTO, 2),
        (op::DRAW_INDEX_2, 5),
        (op::DRAW_INDEX_OFFSET_2, 4),
        (op::DRAW_INDEX_INDIRECT, 4),
        (op::DRAW_INDIRECT, 4),
        (op::DRAW_INDEX_INDIRECT_MULTI, 9),
        (op::DRAW_INDIRECT_MULTI, 9),
    ] {
        for size in 0..=words.len() {
            let mut evaluation = visit.exact_guard_evaluation("draw.packet.required_words", 0, packet_form(opcode)).unwrap();
            assert_eq!(admit_draw_packet_payload(&mut evaluation, opcode, &words[..size]), words[..size].get(..required));
        }
    }

    for offered in [false, true] {
        {
            let mut evaluation = visit.exact_guard_evaluation("draw.indirect.count_feature", u64::from(offered), None).unwrap();
            assert_eq!(admit_indirect_count_feature(&mut evaluation, offered), offered);
        }
        {
            let mut evaluation = visit.exact_guard_evaluation("draw.indirect.first_instance_offer", u64::from(offered), None).unwrap();
            assert_eq!(admit_indirect_instance_feature(&mut evaluation, offered), offered);
        }
        for per_sample in [false, true] {
            let caps = Capabilities { sample_rate_shading: offered, ..Default::default() };
            let mut evaluation = visit.exact_guard_evaluation("draw.state.sample_shading_offer", u64::from(offered), None).unwrap();
            assert_eq!(super::super::msaa::admit_sample_shading(&mut evaluation, per_sample, caps).is_ok(), !per_sample || offered);
        }
    }

    let limits = (37, 53);
    for (extent, fits) in [((37, 53), true), ((38, 53), false), ((37, 54), false), ((38, 54), false)] {
        let mut evaluation = visit.exact_guard_evaluation("draw.state.attachless_extent", 37_u64 << 32 | 53, None).unwrap();
        assert_eq!(admit_attachless_extent(&mut evaluation, extent, limits), fits);
    }

    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let regs = regs_with(0x10d0980000);
    let mut emit = state(&regs, 1).unwrap();
    for (area, empty) in [(vk::Extent2D { width: 1, height: 1 }, false),
                          (vk::Extent2D { width: 0, height: 1 }, true),
                          (vk::Extent2D { width: 1, height: 0 }, true)] {
        emit.scissor.extent = area;
        let mut evaluation = visit.exact_guard_evaluation("draw.state.scissors", 0, None).unwrap();
        assert_eq!(admit_scissor_route(&mut evaluation, &emit), empty);
    }
    scope.take_sealed()
}

pub(in crate::gpu::native_frame) fn seal_draw_recording_guards_fixture() -> rdna::seal::WitnessBatch {
    let at = At { queue: 0, submit: 1, seq: 2, packet: 0x20 };
    let mut scope = allwhy::what_if::Scope::seal_fixture();
    let mut visit = DrawVisit { at, scope: &mut scope };
    for (jobs, fit) in [(0, true), (resolve::MAX_JOBS, true), (resolve::MAX_JOBS + 1, false)] {
        let mut eval = visit.exact_guard_evaluation("draw.program.resolver_capacity", 0, None).unwrap();
        assert_eq!(admit_resolver_jobs(&mut eval, jobs), fit);
    }
    for ring in [0, 4096] {
        let mut eval = visit.exact_guard_evaluation("draw.program.resolver_available", 0, None).unwrap();
        assert_eq!(admit_resolver_ring(&mut eval, ring), ring != 0);
    }
    let mut program = program(Vec::new(), true);
    for interlock in [false, true] {
        Arc::get_mut(&mut program).unwrap().ps_pops_interlock = interlock;
        for form in [targets::PopsForm::Off, targets::PopsForm::Interlock] {
            let mut eval = visit.exact_guard_evaluation("draw.program.pixel_interlock_declaration", 0, None).unwrap();
            assert_eq!(admit_pops_declaration(&mut eval, &program, form), interlock == (form == targets::PopsForm::Interlock));
        }
    }
    for range_free in [false, true] {
        for (range, expected) in [(None, true), (Some([0.0, 1.0]), true), (Some([-0.5, 0.5]), false),
            (Some([0.5, 1.5]), false), (Some([0.0, f32::NAN]), false), (Some([f32::NEG_INFINITY, f32::INFINITY]), false)] {
            let mut eval = visit.exact_guard_evaluation("draw.state.clamp_range", 0, None).unwrap();
            assert_eq!(admit_clamp_range(&mut eval, range_free, range.map(|r| r.map(f32::to_bits))), range_free || expected);
        }
    }
    for enabled in [false, true] {
        for disabled in [false, true] {
            let mut eval = visit.exact_guard_evaluation("draw.state.logic_mixed_slots", 0, None).unwrap();
            assert_eq!(admit_logic_slots(&mut eval, enabled, disabled), !(enabled && disabled));
        }
        for slot in LOGIC_BLEND_SLOTS {
            let mut eval = visit.exact_guard_evaluation("draw.state.logic_blend", 0, Some(slot)).unwrap();
            assert_eq!(admit_logic_blend(&mut eval, enabled), !enabled);
        }
    }
    scope.take_sealed()
}

pub(in crate::gpu::native_frame) fn seal_indirect_saved_version_fixture() -> rdna::seal::WitnessBatch {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut scope = allwhy::what_if::Scope::seal_fixture();
    let regs = index_regs(1);
    let range = GuestRange { base: ARGS_AT + 0x40, len: record_bytes(true) };
    for missing in [false, true] {
        let mut r = indexed_rig();
        if missing {
            r.arena.inner.save_holes.push((range, "cp_write_not_undone".into()));
        }
        let verdict = r.draw_ids_with(&regs, op::DRAW_INDEX_INDIRECT, &[0x40, 0, 0, 0], 1, false, None, Some(&mut scope));
        assert_eq!(verdict, if missing { Verdict::Skip("cp_write_not_undone") } else { Verdict::Done });
        let at = At { queue: 0, submit: 1, seq: r.seq, packet: 0x2000 };
        let mut visit = DrawVisit { at, scope: &mut scope };
        let result = survey::saved_indirect_record_version(&mut visit, &r.arena, None, range, 0,
            "saved_version_partition", rdna::seal::Provenance::Varied {
                domain: "placed records with an available version or a saved page hole",
                representative: if missing { "save_hole" } else { "available" },
                preserved: "the same addressable argument record and native draw packet",
            });
        assert_eq!(result, missing.then_some("cp_write_not_undone"));
        r.close();
    }
    let batch = scope.take_sealed();
    for scenario in ["addressable_argument_record", "saved_version_partition"] {
        let outcomes = batch.events().filter(|(_, _, input)| input.row == survey_seal::INDIRECT_SAVED_VERSION && input.scenario == scenario)
            .map(|(event, _, _)| event.outcome()).collect::<Vec<_>>();
        assert_eq!(outcomes, [rdna::seal::Outcome::Pass, rdna::seal::Outcome::Fail], "{scenario}");
    }
    batch
}

pub(in crate::gpu::native_frame) fn seal_decoded_draw_state_fixture() -> Vec<rdna::seal::WitnessBatch> {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut scope = allwhy::what_if::Scope::seal_fixture();
    for mask in [u32::MAX, 1] {
        let mut r = rig();
        script_textured(&mut r, 0x1000, 0x10_0100);
        let mut regs = regs_with(0x10d0980000);
        // A state the native decode refuses (stream output: no Vulkan form of it) and one it takes. (A raster op the register database does not name is no
        // longer a refusal: every ROP3 byte is named, covcb2b2.)
        if mask != u32::MAX {
            set(&mut regs, 0x28B94, 1);
        }
        let verdict = r.draw_ids_with(&regs, op::DRAW_INDEX_AUTO, &[3, 2], 1, false, None, Some(&mut scope));
        assert_eq!(verdict, if mask == u32::MAX { Verdict::Done } else { Verdict::Skip(ds::refusal::STREAMOUT) });
        r.close();
    }
    let batches = scope.take_target_sealed();
    let outcomes = batches.iter().flat_map(|batch| batch.events())
        .filter(|(_, _, input)| input.row == survey_seal::STATE_DECODED)
        .map(|(event, _, _)| event.outcome()).collect::<Vec<_>>();
    assert_eq!(outcomes, [rdna::seal::Outcome::Pass, rdna::seal::Outcome::Fail]);
    batches
}

pub(in crate::gpu::native_frame) fn seal_fixed_draw_state_fixture() -> rdna::seal::WitnessBatch {
    use super::super::drawstate as ds;
    let at = At { queue: 0, submit: 1, seq: 2, packet: 0x20 };
    let mut scope = allwhy::what_if::Scope::seal_fixture();
    let mut visit = DrawVisit { at, scope: &mut scope };

    for (w0, w1, valid) in [(0, 0, true), (u32::MAX, u32::MAX, true),
        (0x8000_8000, 0x8000_8000, true), (1, 0, false), (1 << 16, 0, false), (0, 1, false), (0, 1 << 16, false)] {
        let mut evaluation = visit.exact_guard_evaluation("draw.state.sample_mask", 0, None).unwrap();
        assert_eq!(ds::admit_sample_mask(&mut evaluation, w0, w1, 16).is_ok(), valid);
    }
    let valid_dither = 0x18700;
    for (word, shader, expected) in [(0, 0, false), (u32::MAX & !1, 0, false), (valid_dither | 1, 0, true), (1, 0, true),
        ((valid_dither ^ 0x100) | 1, 0, true), (valid_dither | 1, 1 << 11, false), (u32::MAX, u32::MAX, false)] {
        let mut evaluation = visit.exact_guard_evaluation("draw.state.alpha_to_coverage", 0, None).unwrap();
        assert_eq!(ds::admit_alpha_to_coverage(&mut evaluation, word, shader), Ok(expected));
    }
    for (word, a2m) in [(0, 1), (0x100, 1), (0x80, 1), (u32::MAX, 1), (0x80, 0), (u32::MAX, 0), (0x80 | 1 << 11, 1), (u32::MAX, u32::MAX)] {
        let mut evaluation = visit.exact_guard_evaluation("draw.state.shader_control", 0, None).unwrap();
        assert_eq!(ds::admit_shader_control(&mut evaluation, word, a2m).is_ok(), !(word & 0x80 != 0 && ds::alpha_to_mask_on(a2m, word)));
    }
    for active in [false, true] {
        for (lo, hi) in [(0.0, 1.0), (-1.0, 2.0), (f32::NEG_INFINITY, f32::INFINITY), (f32::NAN, 1.0), (0.0, -f32::NAN)] {
            let mut evaluation = visit.exact_guard_evaluation("draw.state.depth_bounds", 0, None).unwrap();
            let bounds = ds::admit_depth_bounds(&mut evaluation, u32::from(active) << 3, lo.to_bits(), hi.to_bits());
            assert_eq!(bounds.is_ok(), !active || (!lo.is_nan() && !hi.is_nan()));
        }
    }
    for lines in [false, true] {
        let class = Some(if lines { "lines" } else { "non_line" });
        for bits in 0..4 {
            let mut evaluation = visit.exact_guard_evaluation("draw.state.line_mode", 0, class).unwrap();
            let expected = if lines {
                [Ok(vk::LineRasterizationModeEXT::DEFAULT), Ok(vk::LineRasterizationModeEXT::RECTANGULAR),
                 Ok(vk::LineRasterizationModeEXT::BRESENHAM), Err(ds::refusal::LINE_MODE_COMBINED)][bits]
            } else { Ok(vk::LineRasterizationModeEXT::DEFAULT) };
            assert_eq!(ds::admit_line_mode(&mut evaluation, (bits as u32) << 11, lines), expected);
        }
        for width in [0, 1, 8, 0xffff, 0xffff_0000] {
            let mut evaluation = visit.exact_guard_evaluation("draw.state.line_width", 0, class).unwrap();
            assert_eq!(ds::admit_line_width(&mut evaluation, width, lines).is_ok(), !lines || width & 0xffff != 0);
        }
    }
    for rop3 in 0..256 {
        let mut evaluation = visit.exact_guard_evaluation("draw.state.logic_operation", 0, None).unwrap();
        let op = ds::admit_logic_op(&mut evaluation, rop3);
        // Every byte (covcb2b2): the two-operand bytes, the pattern-and-destination ones and the rest, none refused.
        assert!(op.is_ok(), "{rop3:#x}");
        if rop3 == 0xCC { assert_eq!(op, Ok(None)); }
    }
    for class in LOGIC_BLEND_SLOTS {
        for (format, valid) in [(vk::Format::R8G8B8A8_UNORM, true), (vk::Format::R8_UINT, true),
            (vk::Format::R8G8B8A8_SRGB, false), (vk::Format::R32_SFLOAT, false)] {
            let mut evaluation = visit.exact_guard_evaluation("draw.state.logic_format", 0, Some(class)).unwrap();
            assert_eq!(ds::admit_logic_format(&mut evaluation, format), valid);
        }
    }
    scope.take_sealed()
}

pub(in crate::gpu::native_frame) fn seal_draw_geometry_state_fixture() -> rdna::seal::WitnessBatch {
    use super::super::drawstate as ds;
    let at = At { queue: 0, submit: 1, seq: 2, packet: 0x20 };
    let mut scope = allwhy::what_if::Scope::seal_fixture();
    let mut visit = DrawVisit { at, scope: &mut scope };
    for mode in 0..2048 {
        let mut evaluation = visit.exact_guard_evaluation("draw.state.polygon", 0, None).unwrap();
        assert_eq!(ds::admit_polygon_mode(&mut evaluation, mode, false), ds::polygon_mode(mode, false));
    }

    let whole = 24 << 16;
    let equal_size = 8 << 16 | 8;
    for (topology, polygon, out, size, limits, expected) in [
        (vk::PrimitiveTopology::TRIANGLE_LIST, vk::PolygonMode::FILL, 0, 0, 1, true),
        (vk::PrimitiveTopology::POINT_LIST, vk::PolygonMode::FILL, 0, equal_size, whole, true),
        (vk::PrimitiveTopology::TRIANGLE_LIST, vk::PolygonMode::POINT, 1 << 16, 1, whole, true),
        (vk::PrimitiveTopology::POINT_LIST, vk::PolygonMode::FILL, 0, equal_size, 1, false),
        (vk::PrimitiveTopology::TRIANGLE_LIST, vk::PolygonMode::POINT, 0, 1, whole, false),
        (vk::PrimitiveTopology::TRIANGLE_LIST, vk::PolygonMode::POINT, 0, 0, whole, false),
    ] {
        let mut evaluation = visit.exact_guard_evaluation("draw.state.point_size", 0, None).unwrap();
        assert_eq!(ds::admit_points(&mut evaluation, topology, polygon, out, size, limits).is_ok(), expected);
    }

    for edge in [false, true] {
        for fill in [false, true] {
            let mut evaluation = visit.exact_guard_evaluation("draw.state.vertex_outputs", 0, None).unwrap();
            assert_eq!(ds::admit_vs_out_outputs(&mut evaluation, u32::from(edge) << 17, fill).is_ok(), fill || !edge);
        }
    }

    let mut regs = regs_with(0x10d0980000);
    // 90ba0b112: a face whose scale and offset are both zero has no bias (so no unit is read), and the reserved bits of PA_SU_POLY_OFFSET_DB_FMT_CNTL
    // (above bit 8) are ignored. Give the front face a bias so the unit is decided; the one refusal left is the unit's own, a float word on a
    // fixed-point attachment (`depth_bias_float_word_on_unorm`).
    set(&mut regs, 0x28B80, 1.0f32.to_bits());
    set(&mut regs, 0x28B84, 1.0f32.to_bits());
    let depth = Some(vk::Format::D32_SFLOAT);
    let unorm = Some(vk::Format::D16_UNORM);
    for (word, cull, format, expected) in [(0, 1 << 11, None, true), (0, 3, depth, true), (0, 0, depth, true),
        (0x1e9, 1 << 11, depth, true), (1 << 9, 1 << 11, depth, true), (0x1f0, 1 << 11, unorm, false)] {
        set(&mut regs, 0x28B78, word);
        let mut evaluation = visit.exact_guard_evaluation("draw.state.depth_bias", 0, None).unwrap();
        assert_eq!(ds::admit_depth_bias(&mut evaluation, &regs, cull, false, format).is_ok(), expected);
    }

    let good_view = [10.0f32, 10.0, 10.0, 10.0, 1.0, 0.0].map(f32::to_bits);
    let bad_scale = [0, good_view[1], good_view[2], good_view[3], good_view[4], good_view[5]];
    let too_deep = [good_view[0], good_view[1], good_view[2], good_view[3], 2.0f32.to_bits(), 0];
    for (n, _) in VIEWPORT_CLASSES.iter().enumerate() {
        for (vte, view, free, negative_one, accepted) in [
            (0x3f, good_view, false, false, true),
            (0x3f, too_deep, true, false, true),
            (0x3f, good_view, true, true, true),
            (0x3e, good_view, false, false, false),
            (0x13f, good_view, false, false, false),
            (0x3f, bad_scale, false, false, false),
            (0x3f, too_deep, false, false, false),
        ] {
            assert_eq!(state_viewport::<true>(vte, view, free, negative_one, n, Some(&mut visit)).is_ok(), accepted);
        }
    }

    let z = [0, 1.0f32.to_bits()];
    for (clip, override_word, min, max, accepted) in [
        (0, 0, z[0], z[1], true), (3 << 26, 0, z[0], z[1], true),
        (1 << 26, 0, z[0], z[1], false), (1 << 16, 0, z[0], z[1], false),
        (1, 0, z[0], z[1], false), (1 << 18, 0, z[0], z[1], false),
        (3 << 26, 1 << 16, z[0], z[1], true), (3 << 26, 0, z[1], z[0], false),
    ] {
        let mut evaluation = visit.exact_guard_evaluation("draw.state.clip_volume", 0, None).unwrap();
        assert_eq!(ds::admit_clip_volume(&mut evaluation, clip, override_word, min, max, z).is_ok(), accepted);
    }

    for class in VIEWPORT_CLASSES.into_iter().skip(1) {
        for (clip, min, max, user, accepted) in [
            (0, z[1], z[0], None, true), (3 << 26, z[0], z[1], None, true),
            (3 << 26, z[0], z[1], Some(z), true), (3 << 26, z[1], z[0], None, false),
            (3 << 26, z[0], z[1], Some([z[0], z[0]]), false),
        ] {
            let mut evaluation = visit.exact_guard_evaluation("draw.state.viewport_clamp", 0, Some(class)).unwrap();
            assert_eq!(ds::admit_viewport_clamp_matches(&mut evaluation, clip, min, max, z, user), accepted);
        }
    }
    scope.take_sealed()
}

pub(in crate::gpu::native_frame) fn seal_depth_and_draw_state_inputs_fixture() -> rdna::seal::WitnessBatch {
    let at = At { queue: 0, submit: 1, seq: 2, packet: 0x20 };
    let mut scope = allwhy::what_if::Scope::seal_fixture();
    let mut visit = DrawVisit { at, scope: &mut scope };
    for plane in [reads::Plane::Depth, reads::Plane::Stencil] {
        survey::depth_writer_partition(&mut visit, DEPTH_BASE, plane, 7, (0, 0, 8, 8));
    }
    assert!(depth_plane_load_proved(true, || panic!("already-proved image LOAD never reads overwrite coverage")));

    for prim in 0..64 {
        for varied in [false, true] {
            let mut evaluation = if varied {
                visit.packet_range_evaluation("draw.state.topology", "primitive_encoding")
            } else {
                visit.exact_guard_evaluation("draw.state.topology", 0, None)
            }.unwrap();
            assert_eq!(admit_draw_topology(&mut evaluation, prim), state_predicate::topology::<false>(prim).value);
        }
    }

    use tr::TestsDeclare;
    let mut program = program(Vec::new(), true);
    for decl in [TestsDeclare::Nothing, TestsDeclare::EarlyFragmentTests, TestsDeclare::EarlyAndLateFragmentTests] {
        Arc::get_mut(&mut program).unwrap().ps_tests_declare = decl;
        for (shader, early) in [(0x10, false), (0x10, true), (0, true), (1 << 12, false)] {
            let expected = u64::from(decl == TestsDeclare::Nothing)
                | (u64::from(decl == targets::tests_declare_of(shader, true, early)) << 1);
            assert_eq!(survey::pixel_test_partition(&mut visit, &program, shader, early), expected);
            for writes in [false, true] {
                let mut evaluation = visit.exact_guard_evaluation("draw.program.pixel_tests_declaration", u64::from(early), None).unwrap();
                assert_eq!(admit_tests_declaration(&mut evaluation, &program, shader, writes, early),
                           expected & (1 << u32::from(writes)) != 0);
            }
        }
    }
    scope.take_sealed()
}

pub(in crate::gpu::native_frame) fn seal_raster_assembly_fixture() -> rdna::seal::WitnessBatch {
    use super::super::drawstate as ds;
    let at = At { queue: 0, submit: 1, seq: 2, packet: 0x20 };
    let mut scope = allwhy::what_if::Scope::seal_fixture();
    let mut visit = DrawVisit { at, scope: &mut scope };

    for (mode, window, out, stream, clips, lines, accepted) in [
        (0, 0, 0, 0, 0xffff, false, true),
        (0, 0, 0, 1, 0xffff, false, false),
        (0, 0, 0, 0, 0xfffe, false, false),
        (1 << 20, 0, 0, 0, 0xffff, false, false),
        (1 << 16, 1, 0, 0, 0xffff, false, false),
        (0, 0, 1 << 20, 0, 0xffff, false, false),
        (0, 0, 1 << 28, 0, 0xffff, false, true),
        (0, 0, 1 << 27, 0, 0xffff, true, false),
        (0, 0, 1 << 27, 0, 0xffff, false, true),
    ] {
        let mut evaluation = visit.exact_guard_evaluation("draw.state.assembly", 0, None).unwrap();
        assert_eq!(ds::admit_assembly(&mut evaluation, mode, window, out, stream, clips, lines).is_ok(), accepted);
    }

    for (dctl, sctl, test, accepted) in [(0, 0, false, true), (0, 0, true, true),
        (0, 13, true, false), (1 << 7, 13 << 12, true, false), (0, 13 << 12, true, true)] {
        let mut evaluation = visit.exact_guard_evaluation("draw.state.stencil", 0, None).unwrap();
        assert_eq!(ds::admit_stencil(&mut evaluation, dctl, sctl, 0x55ff_0000, 0x55ff_0000, test, false).is_ok(), accepted);
    }

    let regs = regs_with(0x10d0980000);
    for (field, bits, accepted) in [(0x28848, targets::ctx(&regs, 0x28848) | 1, false),
        (0x28200, 1, false), (0x28BE8, f32::NAN.to_bits(), false),
        (0x28BE8, 3.0f32.to_bits(), true)] {
        let mut candidate = regs.clone();
        set(&mut candidate, field, bits);
        let mut evaluation = visit.exact_guard_evaluation("draw.state.raster_registers", 0, None).unwrap();
        assert_eq!(ds::admit_raster_registers_ms(&mut evaluation, &candidate, false, false, false, ds::Handled::NONE).is_ok(), accepted, "{field:#x}");
    }
    scope.take_sealed()
}

pub(in crate::gpu::native_frame) fn seal_storage_and_instance_table_fixture() -> rdna::seal::WitnessBatch {
    let at = At { queue: 0, submit: 1, seq: 2, packet: 0x20 };
    let mut scope = allwhy::what_if::Scope::seal_fixture();
    let mut visit = DrawVisit { at, scope: &mut scope };
    for (invalid, table, offered, accepted) in [
        (true, 4096, true, false), (false, 4097, true, false),
        (false, 4096, false, false), (false, 4096, true, true),
    ] {
        let mut evaluation = visit.exact_guard_evaluation("draw.stage.instance_table", 0, None).unwrap();
        assert_eq!(admit_instance_table(&mut evaluation, invalid, table, || Capabilities {
            draw_indirect_first_instance: offered, ..Default::default()
        }).is_ok(), accepted);
    }

    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    for rejects in [false, true] {
        let mut regs = regs_with_depth(0x10d0980000, if rejects { 2 | (1 << 4) } else { 2 | (7 << 4) }, false);
        let (tgt, _) = targets::decode(&regs, ColorSelect::of(&regs, 1)).unwrap();
        assert_eq!(targets::tests_can_reject(targets::ctx(&regs, 0x28800), &tgt).any(), rejects);
        set(&mut regs, targets::DB_SHADER_CONTROL, 0);
        assert_eq!(survey::pixel_storage_partition(&mut visit, &regs, &tgt, false, false), if rejects { 2 } else { 3 });
        for (early, order, accepted) in [(true, Some(targets::PsOrder::Late), false),
            (false, Some(targets::PsOrder::Unseen), !rejects), (false, Some(targets::PsOrder::Late), true)] {
            let mut evaluation = visit.exact_guard_evaluation("draw.program.pixel_storage_order", 0, None).unwrap();
            assert_eq!(admit_pixel_storage(&mut evaluation, &regs, &tgt, early, order).is_ok(), accepted);
        }
    }
    scope.take_sealed()
}

/// A draw stage's pointer with no proven extent, read by address with the ring that names a lane past the bound length, is bound by the
/// game's own GPU-visible mapping that holds its base (`ptrext`); a written one needs PROT_GPU_WRITE; a base the rule refuses keeps the
/// refusal (strict) and names the rule in the run-all stand-in; a stage whose globals are all proven binds exactly as before.
#[test]
fn draw_pointer_extent_from_the_games_map_table() {
    use crate::gpu::native_frame::ptrext::{fixture::{MapArena, rec}, name};
    use crate::mem::{PROT_CPU_READ, PROT_GPU_READ, PROT_GPU_WRITE};
    const A: u64 = 0x10_0000_0000;
    let images = crate::gpu::native_frame::images::NativeImages::new();
    let arena = MapArena { recs: Some(vec![rec(A, 0x4000, PROT_GPU_READ | PROT_CPU_READ), rec(A + 0x4000, 0x4000, PROT_GPU_READ | PROT_GPU_WRITE)]), run: (0, u64::MAX), image: None };
    let stage = |r: Resolved| {
        let mut s = io(1, Vec::new(), vec![r]);
        s.ring_global = true;
        s.ring_buffer = true;
        s.addressing.on = true;
        s
    };
    let bound = |s: &StageIo| s.buffer(0).map(|(r, _, _)| (r.base, r.len));
    // Read: the whole GPU-readable run from the base.
    let mut read = stage(Resolved::Global(A + 0x100, None));
    assert_eq!(bound(&read), Err(refusal::BUFFER_UNBOUNDED_GLOBAL), "before the rule: refused");
    assert_eq!(read.bind_map_extents(&arena, &images), 1);
    assert_eq!(bound(&read), Ok((A + 0x100, 0x8000 - 0x100)));
    let mut notes = Vec::new();
    read.use_null_reads(&mut notes);
    assert!(notes.is_empty(), "a bound pointer is no stand-in");
    assert_eq!(bound(&read), Ok((A + 0x100, 0x8000 - 0x100)));
    // Written: only the GPU-writable map counts.
    let mut write = stage(Resolved::Global(A + 0x4000, None));
    write.written = vec![true];
    assert_eq!(write.bind_map_extents(&arena, &images), 1);
    assert_eq!(bound(&write), Ok((A + 0x4000, 0x4000)));
    let mut write_ro = stage(Resolved::Global(A, None));
    write_ro.written = vec![true];
    assert_eq!(write_ro.bind_map_extents(&arena, &images), 0);
    assert_eq!(bound(&write_ro), Err(refusal::BUFFER_UNBOUNDED_GLOBAL), "strict keeps the refusal");
    // A base in a gap: refused, and the run-all stand-in names the rule.
    let mut gap = stage(Resolved::Global(A + 0x9000, None));
    assert_eq!(gap.bind_map_extents(&arena, &images), 0);
    assert_eq!(bound(&gap), Err(refusal::BUFFER_UNBOUNDED_GLOBAL));
    gap.use_null_reads(&mut notes);
    assert_eq!((notes.len(), notes[0].hole), (1, name::GLOBAL_BASE_UNMAPPED));
    // Without the ring (no lane check) nothing is bound.
    let mut no_ring = stage(Resolved::Global(A, None));
    no_ring.ring_global = false;
    assert_eq!(no_ring.bind_map_extents(&arena, &images), 0);
    assert_eq!(bound(&no_ring), Err(refusal::BUFFER_UNBOUNDED_GLOBAL));
    // Must change nothing: a proven global binds exactly as before.
    let mut proven = stage(Resolved::Global(A + 0x100, Some(0x40)));
    let before = bound(&proven);
    assert_eq!(proven.bind_map_extents(&arena, &images), 0);
    assert_eq!((bound(&proven), before), (Ok((A + 0x100, 0x40)), Ok((A + 0x100, 0x40))));
    // An unchecked V# (OOB_SELECT 1) takes the same rule.
    let v = Vsharp { base: A + 0x200, stride: 16, num_records: 8, dst_sel: 0, format: 0, add_tid: false, deferred: 0, oob_select: 1, raw: [0; 4] };
    let mut vs = stage(Resolved::Buffer(v));
    vs.reach = vec![None];
    assert_eq!(bound(&vs), Err(refusal::BUFFER_UNBOUNDED));
    assert_eq!(vs.bind_map_extents(&arena, &images), 1);
    assert_eq!(bound(&vs), Ok((A + 0x200, 0x8000 - 0x200)));
}

// ---- covcb: colour targets and blend state ----

/// CB_COLOR_CONTROL.MODE (bits 6:4), every value 0 to 7. The register half of `inert` takes the modes that only change how a surface is stored
/// (CB_DISABLE 0, CB_NORMAL 1 with no slot written, CB_ELIMINATE_FAST_CLEAR 2, CB_DECOMPRESS 4 (covcb2b), CB_FMASK_DECOMPRESS 5,
/// CB_DCC_DECOMPRESS 6: PAL `gfx9GraphicsPipeline.cpp`); CB_RESOLVE 3 is the resolve route and CB_RESERVED 7 is reserved (refused).
/// The target decode keeps its one rule (modes 0 and 1) for every draw that is not inert, and the draw with an effect of its own stays refused
/// in modes 2, 5 and 6.
#[test]
fn covcb_cb_mode_every_value() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let (vs, ps, _) = textured(0x1000, 0x10_0100);
    let ps = ps.unwrap();
    for mode in 0..8u32 {
        let mut regs = decompress_regs();
        set(&mut regs, 0x28808, 0x00CC0000 | (mode << 4));
        let inert_mode = matches!(mode, 0 | 1 | 2 | 4 | 5 | 6);
        assert_eq!(inert_regs(&regs), inert_mode, "mode {mode}");
        assert_eq!(inert(&regs, &[&vs, &ps]), inert_mode, "mode {mode}");
        // The changed-clear-word check (`fast_clear_eliminate_word_changed`) is asked in modes 2, 4 and 6 only.
        assert_eq!(eliminate_mode(&regs), matches!(mode, 2 | 4 | 6), "mode {mode}");
        // Any effect of its own keeps the draw out of the inert route, in every mode.
        let mut effect = regs.clone();
        set(&mut effect, 0x28B94, 1);
        assert!(!inert_regs(&effect), "mode {mode} with streamout");
        let mut stores = ps.clone();
        stores.written[0] = true;
        assert!(!inert(&regs, &[&vs, &stores]), "mode {mode} with a store");
        // The decode: modes 0 and 1 are the applied ones, every other mode is the one named refusal.
        let all = ColorSelect::of(&regs, 0xFF);
        let decoded = targets::decode(&regs, all);
        if mode < 2 { assert!(decoded.is_ok(), "mode {mode}"); } else { assert_eq!(decoded.err(), Some(targets::refusal::CB_MODE_UNSUPPORTED), "mode {mode}"); }
        assert_eq!(targets::geometry_mode_supported(mode), mode < 2);
    }
    // CB_NORMAL with a slot written is a draw with an effect.
    assert!(!inert_regs(&regs_with(0x10d0980000)));
    // Modes 2, 5 and 6 take no slot test (the pass binds its target with the target mask of the ordinary draw; the card ignores the colours the
    // program exports and rewrites the storage), unlike CB_NORMAL.
    for mode in [2u32, 4, 5, 6] {
        let mut regs = regs_with(0x10d0980000);
        set(&mut regs, 0x28808, 0x00CC0000 | (mode << 4));
        assert!(inert_regs(&regs), "mode {mode} with a slot selected");
    }
}

/// CB_COLORn_ATTRIB.FORCE_DST_ALPHA_1 (bit 17) through the draw's state, for the slot formats of the saves and for the forms the equation rule names.
/// A format with no A component is the draw it was; one with an A component reads the destination alpha as 1 where that is exact and is refused
/// by name where it is not (`tables::force_dst_alpha_one`); a logic operation beside the bit is refused; with the bit clear nothing changes.
#[test]
fn covcb_force_dst_alpha_through_the_draw_state() {
    use vk::BlendFactor as B;
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let rgba = (10 << 2) | (1 << 15);
    let rg16f = (5 << 2) | (7 << 8) | (1 << 18);
    let run = |info: u32, attrib: u32, control: u32, mask: u32, rop3: u32| {
        let mut regs = regs_with(0x10d0980000);
        set(&mut regs, 0x28C70, info);
        set(&mut regs, 0x28C74, attrib);
        set(&mut regs, 0x28780, control);
        set(&mut regs, 0x28808, 0x0000_0010 | (rop3 << 16));
        set(&mut regs, 0x28238, mask);
        set(&mut regs, 0x2823C, mask);
        state(&regs, 1)
    };
    // ENABLE (bit 30), SEPARATE_ALPHA_BLEND (bit 29); colour DST_ALPHA / ONE_MINUS_DST_ALPHA / ADD; alpha ZERO / ZERO / ADD.
    let reads_dst_alpha = (1 << 30) | (1 << 29) | 6 | (7 << 8);
    // A format with no alpha component: the bit changes nothing.
    let plain = run(rg16f, 0, reads_dst_alpha, 0x3, 0xCC).unwrap();
    assert_eq!((plain.colors[0].color.0, plain.colors[0].color.1), (B::DST_ALPHA, B::ONE_MINUS_DST_ALPHA));
    assert_eq!(run(rg16f, 1 << 17, reads_dst_alpha, 0x3, 0xCC).unwrap().colors[0], plain.colors[0]);
    // A format with alpha and the bit clear: the equation as written. With the bit: the destination alpha is 1 (DST_ALPHA is ONE, ONE_MINUS is ZERO).
    let normal = run(rgba, 0, reads_dst_alpha, 0xF, 0xCC).unwrap();
    assert_eq!((normal.colors[0].color.0, normal.colors[0].color.1), (B::DST_ALPHA, B::ONE_MINUS_DST_ALPHA));
    let forced = run(rgba, 1 << 17, reads_dst_alpha, 0xF, 0xCC).unwrap();
    assert!(forced.colors[0].enable);
    assert_eq!((forced.colors[0].color.0, forced.colors[0].color.1), (B::ONE, B::ZERO));
    assert_eq!(forced.colors[0].alpha, normal.colors[0].alpha, "an alpha equation without the destination term is the draw's own");
    // Blend off with the bit: the draw is the one without it.
    assert_eq!(run(rgba, 1 << 17, 0, 0xF, 0xCC).unwrap().colors[0], run(rgba, 0, 0, 0xF, 0xCC).unwrap().colors[0]);
    // An alpha equation that adds the stored destination alpha (alpha ONE / ONE_MINUS_SRC_ALPHA / ADD, "over"): covcb2b2: served by the fold form
    // where alpha is written (the alpha equation becomes ONE, ZERO, ADD on the folded alpha; the colour factor that read the source alpha reads
    // the second source, `AlphaFold::carry`), the draw's own where it is not written.
    let over = (1 << 30) | (1 << 29) | 1 | (5 << 8) | (1 << 16) | (5 << 24);
    let carried = run(rgba, 1 << 17, over, 0xF, 0xCC).unwrap();
    assert_eq!((carried.colors[0].color.0, carried.colors[0].color.1), (B::ONE, B::ONE_MINUS_SRC1_ALPHA));
    assert_eq!(carried.colors[0].alpha, (B::ONE, B::ZERO, vk::BlendOp::ADD));
    assert!(run(rgba, 0, over, 0xF, 0xCC).is_ok());
    let no_alpha_written = run(rgba, 1 << 17, over, 0x7, 0xCC).unwrap();
    assert_eq!(no_alpha_written.colors[0].alpha, run(rgba, 0, over, 0x7, 0xCC).unwrap().colors[0].alpha);
    // SRC_ALPHA_SATURATE (10) as a colour factor: ZERO on UNORM (source alpha clamped to [0, 1]), refused on a float attachment with alpha.
    let saturate = (1 << 30) | 10 | (1 << 8);
    // (Alpha not written here: the alpha equation of this word adds the stored alpha, the case above.)
    assert_eq!(run(rgba, 1 << 17, saturate, 0x7, 0xCC).unwrap().colors[0].color.0, B::ZERO);
    // covcb2b2: on a float attachment the factor is min(A, 0) of the exported alpha: the pixel stage's colour times it (the fold form) with the colour
    // factor ONE; the alpha equation of the word (ADD, SATURATE and ONE) folds too where alpha is written (UNORM: SATURATE as an alpha factor is ONE).
    let float_sat = run((12 << 2) | (7 << 8), 1 << 17, saturate, 0x7, 0xCC).unwrap();
    assert_eq!(float_sat.colors[0].color.0, B::ONE);
    let folded = run(rgba, 1 << 17, saturate, 0xF, 0xCC).unwrap();
    assert_eq!((folded.colors[0].color.0, folded.colors[0].alpha), (B::ZERO, (B::ONE, B::ZERO, vk::BlendOp::ADD)));
    // A logic operation (ROP3 AND 0x88) on a slot with the bit: covcb2b2: taken (the alpha of a bit-set format is not data, `forced_dst_alpha_logic`);
    // DISABLE_ROP3 (bit 31 of the blend word) keeps the slot out of it; the bit clear is the logic draw it was.
    assert!(run(rgba, 0, 0, 0xF, 0x88).is_ok());
    assert!(run(rgba, 1 << 17, 0, 0xF, 0x88).is_ok());
    assert!(run(rgba, 1 << 17, 1 << 31, 0xF, 0x88).is_ok());
    // covcb2b: an op that reads no destination (COPY_INVERTED 0x33), alpha not written, or no A in the format: the bit changes nothing.
    assert!(run(rgba, 1 << 17, 0, 0xF, 0x33).is_ok());
    assert!(run(rgba, 1 << 17, 0, 0x7, 0x88).is_ok());
    assert!(run(rg16f, 1 << 17, 0, 0x3, 0x88).is_err(), "a float attachment takes no logic op (its own refusal)");
}

// ---------------------------------------------------------------------------------------------
// covcb2t2m2f: a draw that samples one level or layer of an image while it renders into another
// ---------------------------------------------------------------------------------------------

mod covcb2t2m2f {
    use super::*;
    use crate::gpu::native_frame::bindless::{ViewInfo, note_view};

    pub(super) fn info(word: u32, levels: (u32, u32), layers: (u32, u32), volume: bool) -> ViewInfo {
        ViewInfo { image: vk::Image::from_raw(u64::from(word)), base: u64::from(word) << 8, levels, layers, aspect: vk::ImageAspectFlags::COLOR.as_raw(), volume }
    }

    /// One draw of the rig: colour target `n` (an image of its own, so the view table the tests write never meets another test's), level
    /// `level` of a chain of `max_mip + 1` levels, slices `slices`; the T# names levels `t.0..=t.1` and the view the store made for it holds
    /// `tex_levels` and `tex_layers`; the stage's reach is `reach`. Returns the verdict, the log and the passes begun.
    pub(super) struct Case {
        pub(super) n: u64,
        pub(super) level: u32,
        pub(super) slices: (u32, u32),
        pub(super) t: (u32, u32),
        pub(super) tex_levels: (u32, u32),
        pub(super) tex_layers: (u32, u32),
        pub(super) reach: Option<LevelReach>,
        pub(super) volume: bool,
        /// The device offers the attachment feedback loop, and what `want_feedback` answers (`Imgs::feedback`).
        pub(super) loop_on: bool,
        /// With `loop_on`, a device without `unifiedImageLayouts` (`Capabilities::feedback_loop_optimal`): the layout route.
        pub(super) optimal: bool,
        pub(super) ask: Vec<seam::FeedbackAsk>,
    }

    impl Case {
        pub(super) fn new(n: u64, level: u32, t: (u32, u32)) -> Self {
            Case { n, level, slices: (0, 0), t, tex_levels: (t.0, t.1 - t.0 + 1), tex_layers: (0, 1), reach: None, volume: false, loop_on: false, optimal: false, ask: Vec::new() }
        }
        pub(super) fn word(&self) -> u32 {
            0x2000_0000 + (self.n as u32) * 0x100 // (a base on the 64 KiB block of the target's swizzle mode: `target_base_unproven:colour`)
        }
        pub(super) fn run(&self) -> (Verdict, Vec<String>, Vec<PassViews>) {
            self.run_n(1)
        }
        /// `run` with `draws` identical draws one after another (an instance a draw may join stays open between them); the verdict is the last one's.
        pub(super) fn run_n(&self, draws: usize) -> (Verdict, Vec<String>, Vec<PassViews>) {
            let _modes = crate::gpu::offer_modes::test_scope::without_device();
            let word = self.word();
            let base = u64::from(word) << 8;
            let tex_view = 0xA000_0000 + self.n;
            let mut r = rig();
            if self.loop_on {
                r.msaa.set(Some(Capabilities { attachment_feedback_loop: true, feedback_loop_optimal: self.optimal, ..Default::default() }));
            }
            r.imgs.feedback = self.ask.clone();
            script_textured(&mut r, word, 0x10_0100);
            if let Some(Ok((_, Some(ps)))) = r.script.borrow_mut().as_mut() {
                ps.resources[0] = Resolved::Image(Tsharp::decode(&[word, 0, 0, 9 << 28 | 0x924 | (self.t.0 << 12) | (self.t.1 << 16), 0, 0, 0, 0]));
                if let Some(reach) = self.reach {
                    ps.image_uses = vec![ImageUses { reach, ..Default::default() }];
                }
            }
            r.imgs.views.push(((word, 0), tex_view));
            note_view(vk::ImageView::from_raw(tex_view), info(word, self.tex_levels, self.tex_layers, self.volume));
            let slice_count = self.slices.1 - self.slices.0 + 1;
            // (The store's attachment view of the target: its one level and its slices.)
            note_view(vk::ImageView::from_raw(u64::from(word)), info(word, (self.level, 1), (self.slices.0, slice_count), self.volume));
            let mut regs = regs_with(base);
            set(&mut regs, 0x28C6C, (self.level << 26) | self.slices.0 | (self.slices.1 << 13));
            set(&mut regs, 0x28EC0, ((3840 - 1) << 14) | (2160 - 1) | (7 << 28));
            r.rec.barrier.set(draws == 1);
            let mut verdict = r.auto(&regs);
            for _ in 1..draws {
                verdict = r.auto(&regs);
            }
            let passes = r.passes.borrow().clone();
            (verdict, r.take(), passes)
        }
    }

    fn shared(log: &[String], passes: &[PassViews], word: u32) -> bool {
        let at = log.iter().any(|l| *l == format!("shared image {word}"));
        assert_eq!(at, passes.first().is_some_and(|p| p.general[0]), "the recorder's use and the rendering's layout agree: {log:?}");
        at
    }

    const WHOLE_LOD_ZERO: LevelReach = LevelReach { known: true, whole: false, gather: false, lo: 0, hi: 0 };

    /// R1: every target level 0..8 against every T# level range, the stage's reach whole: the draw is taken exactly when the target's level
    /// lies outside the T#'s levels, and then the texture is read in GENERAL while the attachment is held in GENERAL; a meeting one is refused.
    #[test]
    fn covcb2t2m2f_every_target_level_against_every_t_sharp_range() {
        let mut n = 0;
        let (mut taken, mut refused) = (0, 0);
        for level in 0..8u32 {
            for lo in 0..8u32 {
                for hi in lo..8u32 {
                    n += 1;
                    let case = Case::new(n, level, (lo, hi));
                    let (verdict, log, passes) = case.run();
                    let word = case.word();
                    if (lo..=hi).contains(&level) {
                        assert_eq!(verdict, Verdict::Skip(refusal::TEXTURE_IS_TARGET), "level {level} T# {lo}..={hi}");
                        refused += 1;
                    } else {
                        assert_eq!(verdict, Verdict::Done, "level {level} T# {lo}..={hi}");
                        assert!(shared(&log, &passes, word), "{log:?}");
                        let desc = log.iter().find(|l| l.starts_with("desc")).unwrap();
                        assert!(desc.contains("layout: GENERAL"), "{desc}");
                        // The image's one use of the instance is the attachment's (a second, a read, would leave it in the read's layout).
                        assert!(log.contains(&format!("use image {word} Color")), "{log:?}");
                        assert!(!log.contains(&format!("use image {word} Read")), "{log:?}");
                        taken += 1;
                    }
                }
            }
        }
        assert!(taken > 0 && refused > 0, "{taken} {refused}");
    }

    /// R1: the reach narrows a T# that names more levels than the stage can sample; a linear filter's second level counts, since the access is
    /// made even where its weight is 0 (Vulkan, "Image Level(s) Selection": d_lo = min(d_hi + 1, level_base + q)).
    #[test]
    fn covcb2t2m2f_reach_counts_the_zero_weight_level() {
        // T# levels 0..=3, reach 0..=0 (a whole LOD 0): level 1 is the second level of a linear filter, level 2 and 3 are not read.
        let mut c = Case::new(100, 1, (0, 3));
        c.reach = Some(WHOLE_LOD_ZERO);
        assert_eq!(c.run().0, Verdict::Skip(refusal::TEXTURE_IS_TARGET));
        for (n, level) in [(101, 2), (102, 3)] {
            let mut c = Case::new(n, level, (0, 3));
            c.reach = Some(WHOLE_LOD_ZERO);
            let (verdict, log, passes) = c.run();
            assert_eq!(verdict, Verdict::Done, "level {level}");
            assert!(shared(&log, &passes, c.word()));
        }
        // Without a reach the whole view is read: every level of it meets.
        for (n, level) in [(103, 1), (104, 2), (105, 3)] {
            assert_eq!(Case::new(n, level, (0, 3)).run().0, Verdict::Skip(refusal::TEXTURE_IS_TARGET), "level {level}");
        }
        // A reach above the view's base: the T# names 2..=5, the stage reaches its offsets 1..=1, so levels 3 and 4: target 2 and 5 are free.
        for (n, level, taken) in [(106, 2, true), (107, 3, false), (108, 4, false), (109, 5, true)] {
            let mut c = Case::new(n, level, (2, 5));
            c.reach = Some(LevelReach { known: true, whole: false, gather: false, lo: 1, hi: 1 });
            assert_eq!(c.run().0 == Verdict::Done, taken, "level {level}");
        }
        // A view clamped to fewer levels than its T# names is read whole (nothing is assumed).
        let mut c = Case::new(110, 3, (0, 3));
        c.tex_levels = (0, 2);
        c.reach = Some(WHOLE_LOD_ZERO);
        assert_eq!(c.run().0, Verdict::Done, "level 3 is outside the view's two levels");
        let mut c = Case::new(111, 1, (0, 3));
        c.tex_levels = (0, 2);
        c.reach = Some(WHOLE_LOD_ZERO);
        assert_eq!(c.run().0, Verdict::Skip(refusal::TEXTURE_IS_TARGET));
    }

    /// R1 layers: the target is slice 2..=2; a T# view of layers 0..=1 is another subresource, 0..=2 meets it; a volume has one layer.
    #[test]
    fn covcb2t2m2f_colour_other_layer_binds_in_general() {
        let mut c = Case::new(120, 0, (0, 0));
        c.slices = (2, 2);
        c.tex_layers = (0, 2);
        let (verdict, log, passes) = c.run();
        assert_eq!(verdict, Verdict::Done);
        assert!(shared(&log, &passes, c.word()));
        let mut c = Case::new(121, 0, (0, 0));
        c.slices = (2, 2);
        c.tex_layers = (0, 3);
        assert_eq!(c.run().0, Verdict::Skip(refusal::TEXTURE_IS_TARGET));
        // The same layers of another level are disjoint.
        let mut c = Case::new(122, 1, (0, 0));
        c.slices = (2, 2);
        c.tex_layers = (0, 3);
        assert_eq!(c.run().0, Verdict::Done);
        // A volume: slice 2 of level 0 and slices 0..=1 of level 0 are one subresource.
        let mut c = Case::new(123, 0, (0, 0));
        c.slices = (2, 2);
        c.tex_layers = (0, 2);
        c.volume = true;
        assert_eq!(c.run().0, Verdict::Skip(refusal::TEXTURE_IS_TARGET));
        let mut c = Case::new(124, 1, (0, 0));
        c.slices = (2, 2);
        c.tex_layers = (0, 2);
        c.volume = true;
        assert_eq!(c.run().0, Verdict::Done);
    }

    /// R1: a view the table does not know (the store makes every view and notes it; a fixture that does not) meets: the refusal stays.
    #[test]
    fn covcb2t2m2f_a_view_without_a_record_meets() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut r = rig();
        script_textured(&mut r, 0x2d09_8000, 0x10_0100);
        assert_eq!(r.auto(&regs_with(0x2d09_8000 << 8)), Verdict::Skip(refusal::TEXTURE_IS_TARGET));
    }

    /// R4: the image table, one entry that names levels `t.0..=t.1` of the target's image (the view the store made for it holds `view_levels`),
    /// the target rendering level 1. Returns the log of the draw.
    fn table_draw(n: u64, t: (u32, u32), view_levels: (u32, u32)) -> Vec<String> {
        table_draw_with(n, t, view_levels, false, &[]).0
    }

    /// `table_draw` on a device that offers the attachment feedback loop (`loop_on`), whose store answers `want_feedback` as `ask` says; also the passes begun.
    pub(super) fn table_draw_with(n: u64, t: (u32, u32), view_levels: (u32, u32), loop_on: bool, ask: &[seam::FeedbackAsk]) -> (Vec<String>, Vec<PassViews>) {
        use rdna::analysis::{Plan, ResKind, Resource};
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let word = 0x2000_0000 + (n as u32) * 0x100;
        let base = u64::from(word) << 8;
        let mut r = rig();
        if loop_on {
            r.msaa.set(Some(Capabilities { attachment_feedback_loop: true, ..Default::default() }));
        }
        r.imgs.feedback = ask.to_vec();
        r.live = true;
        r.ring = 1;
        let resource = |kind| Resource {
            kind, dwords: Vec::new(), read: true, written: false, formatted: false, atomic: false,
            table: None, extent: None, proven_extent: None, proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: false,
        };
        let mut plan = Plan { resources: vec![resource(ResKind::ImageTable)], ..Plan::default() };
        let view = 0xB000_0000 + n;
        r.imgs.views = vec![((word, 0), view)];
        note_view(vk::ImageView::from_raw(view), info(word, view_levels, (0, 1), false));
        note_view(vk::ImageView::from_raw(u64::from(word)), info(word, (1, 1), (0, 1), false));
        let words = [word, 0, 0, 9 << 28 | 0x924 | (t.0 << 12) | (t.1 << 16), 0, 0, 0, 0];
        let float = tr::bindless_sampled_binding(0, tr::NumClass::Float);
        let slots = vec![(GfxStage::Pixel, 0, float), (GfxStage::Pixel, 1, tr::BINDLESS_SAMPLERS)];
        let bindings = vec![bind(0, BindingKind::SgprData), bind(1, BindingKind::ImageArray(0)), bind(2, BindingKind::Sampler(1))];
        let named_bindings = vec![named(GfxStage::Pixel, 0, BindKind::ImageTable), named(GfxStage::Pixel, 1, BindKind::Sampler)];
        plan.resources.push(resource(ResKind::Sampler));
        plan.inst_res.insert(0, (0, Some(1)));
        let vs = io(0xaa, vec![bind(0, BindingKind::SgprData)], vec![]);
        let mut ps = io(0xbb, bindings, vec![Resolved::ImageTable(vec![Some(Tsharp::decode(&words))]), Resolved::Sampler([2, 0, 0, 0])]);
        let pairs = tr::sampler_pairs(&plan);
        let bind_at = tr::bind_info_offset(&plan) as usize;
        ps.sgpr_data = vec![0x1234; bind_at];
        ps.fixed_end = tr::presence_info_offset(&plan, true) as usize;
        ps.presence_at = Some(tr::presence_info_offset(&plan, false) as usize);
        ps.table_layouts = plan.resources.iter().enumerate().map(|(i, r)| {
            (r.kind == ResKind::ImageTable).then(|| crate::gpu::native_frame::bindless::TableLayout::of(&plan, &pairs, i))
        }).collect();
        ps.pairs.push(PairRow { img: 0, smp: 1, at: tr::pair_block_offset(&plan) as usize, table: true, over_column: 1, plain: true, compare: false });
        ps.sample_uses.push((0, 1, true, 1));
        *r.script.borrow_mut() = Some(Ok((vs, Some(ps))));
        r.store = Store(Ok(bindless_program(named_bindings, slots, vec![])));
        let mut regs = regs_with(base);
        set(&mut regs, 0x28C6C, 1 << 26);
        set(&mut regs, 0x28EC0, ((3840 - 1) << 14) | (2160 - 1) | (7 << 28));
        assert_eq!(r.auto(&regs), Verdict::Done, "{:?}", r.holes.0);
        let passes = r.passes.borrow().clone();
        (r.take(), passes)
    }

    /// R4: a table entry on another level than the target's is bound (the instance holds the image in GENERAL); one that meets the target's
    /// level is a failed entry (a null slot with its reason), the draw is taken either way, and the image is not shared for it.
    #[test]
    fn covcb2t2m2f_table_entry_disjoint_and_overlap() {
        let shared = |log: &[String], n: u64| log.iter().any(|l| *l == format!("shared image {}", 0x2000_0000 + n * 0x100));
        assert!(shared(&table_draw(300, (0, 0), (0, 1)), 300));
        assert!(shared(&table_draw(301, (2, 3), (2, 2)), 301));
        assert!(!shared(&table_draw(302, (0, 1), (0, 2)), 302), "level 1 is read and written");
        assert!(!shared(&table_draw(303, (1, 1), (1, 1)), 303));
    }

    /// R3: a stage that stores to level 1 of an image and samples levels `sampled` of it. Disjoint: the draw is taken, the sampled view is read in
    /// GENERAL and the image's one use is the storage write; meeting: `storage_image_aliased`, as before.
    fn storage_draw(n: u64, sampled: (u32, u32)) -> (Verdict, Vec<String>) {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let word = 0x3000_0000 + (n as u32) * 0x100;
        let mut r = rig();
        let mut p = (*program(vec![named(GfxStage::Pixel, 1, BindKind::Image), named(GfxStage::Pixel, 2, BindKind::Sampler)], true)).clone();
        p.storage_images = vec![(GfxStage::Pixel, 0, 3)];
        p.ps_early_tests = true;
        r.store = Store(Ok(Arc::new(p)));
        let words = |w2: u32, base: u32, last: u32| Tsharp::decode(&[word, 0, w2, 9 << 28 | 0x924 | (base << 12) | (last << 16), 0, 0, 0, 0]);
        let mut ps = io(0xbb, vec![bind(2, BindingKind::SgprData), bind(3, BindingKind::StorageImage(0)), bind(4, BindingKind::Image(1)), bind(5, BindingKind::Sampler(2))],
            vec![Resolved::Image(words(1, 1, 1)), Resolved::Image(words(0, sampled.0, sampled.0 + sampled.1 - 1)), Resolved::Sampler([2, 0, 0, 0])]);
        ps.written = vec![true, false, false];
        *r.script.borrow_mut() = Some(Ok((io(0xaa, vec![], vec![]), Some(ps))));
        let (store_view, tex_view) = (0xC000_0000 + n * 2, 0xC000_0000 + n * 2 + 1);
        r.imgs.views = vec![((word, 1), store_view), ((word, 0), tex_view)];
        note_view(vk::ImageView::from_raw(store_view), info(word, (1, 1), (0, 1), false));
        note_view(vk::ImageView::from_raw(tex_view), info(word, sampled, (0, 1), false));
        let mut regs = regs_with(0x10d0980000);
        set(&mut regs, 0x2880C, 1 << 12);
        set(&mut regs, 0x28800, 1);
        let verdict = r.auto(&regs);
        (verdict, r.take())
    }

    #[test]
    fn covcb2t2m2f_storage_other_level_binds_in_general() {
        let (verdict, log) = storage_draw(400, (0, 1));
        assert_eq!(verdict, Verdict::Done, "{log:?}");
        let image = 0x3000_0000 + 400 * 0x100;
        assert!(log.contains(&format!("use image {image} Write")), "{log:?}");
        assert!(!log.contains(&format!("use image {image} Read")), "the image's one use is the write: {log:?}");
        let desc = log.iter().find(|l| l.starts_with("desc ")).unwrap();
        assert!(desc.contains("Image { binding: 4") && desc.contains("layout: GENERAL"), "{desc}");
        // Levels 1..=2 of the image meet the stored level 1: covcb2t2m3 (R1) holds the image in GENERAL for them as well, the read and the store of
        // one cell racing as they do on the console, with the store as the image's one use.
        for (n, sampled) in [(401, (1, 2)), (402, (1, 1)), (403, (2, 3))] {
            let (verdict, log) = storage_draw(n, sampled);
            assert_eq!(verdict, Verdict::Done, "{n}: {log:?}");
            let image = 0x3000_0000 + n * 0x100;
            assert!(log.contains(&format!("use image {image} Write")) && !log.contains(&format!("use image {image} Read")), "{n}: {log:?}");
            assert!(log.iter().find(|l| l.starts_with("desc ")).unwrap().contains("layout: GENERAL"), "{n}: {log:?}");
        }
    }

    /// Must change nothing: an unrelated texture is read in SHADER_READ_ONLY_OPTIMAL with its Read use, the attachment is in the colour layout.
    #[test]
    fn covcb2t2m2f_unrelated_texture_changes_nothing() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut r = rig();
        script_textured(&mut r, 0x1000, 0x10_0100);
        assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
        assert!(r.passes.borrow().iter().all(|p| p.general == [false; 8]));
        let log = r.take();
        assert!(!log.iter().any(|l| l.starts_with("shared image")), "{log:?}");
        assert!(log.contains(&"use image 4096 Read".to_string()), "{log:?}");
        assert!(log.iter().find(|l| l.starts_with("desc")).unwrap().contains("SHADER_READ_ONLY_OPTIMAL"));
    }
}

/// Covdbs2 (rows 70, 71, 73, 74, 83): the depth-block kinds of a draw's second form follow its registers (`dbforms::kinds`): the sample mask exported under a
/// clear MASK_EXPORT_ENABLE, the coverage input under PRE_SHADER_DEPTH_COVERAGE_ENABLE on a multisampled draw, a stencil export no reader reads, and the
/// MRTZ alpha under COVERAGE_TO_MASK_ENABLE where nothing else reads the colour output's alpha.
#[test]
fn covdbs2_the_depth_block_kinds_follow_the_registers() {
    use super::dbforms::kinds;
    use crate::gpu::native_frame::forms::kind;
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let none = crate::gpu::offer_modes::Modes::NONE;
    let (_, ps, _) = textured(0x1000, 0x10_0100);
    let ps = ps.unwrap();
    let base = 0x10d0980000;
    let decode = |regs: &Regs, alpha_l0: bool| {
        let sel = ColorSelect::of(regs, 1);
        let (tgt, facts) = targets::decode(regs, sel).unwrap();
        let state = state_of_faces_inner::<false, false>(regs, &tgt, &facts, sel, false, None, alpha_l0, None).unwrap();
        (tgt, facts, state, sel)
    };
    let run = |regs: &Regs, p: &StageIo, modes: &crate::gpu::offer_modes::Modes, alpha_l0: bool, samples: u32| {
        let (mut tgt, facts, state, sel) = decode(regs, alpha_l0);
        tgt.raster.samples = samples;
        kinds(regs, p, &tgt, &facts, &state, sel, modes)
    };
    // Row 74: the program exports a mask and the bit is clear: the form without it; a set bit, or a program with no export, the stored form.
    let mut p = ps.clone();
    p.writes_sample_mask = true;
    let mut regs = regs_with(base);
    assert_eq!(run(&regs, &p, &none, false, 1), Ok(kind::MASK_DROP));
    set(&mut regs, 0x2880C, 1 << 8);
    assert_eq!(run(&regs, &p, &none, false, 1), Ok(0));
    assert_eq!(run(&regs_with(base), &ps, &none, false, 1), Ok(0));
    // Row 83: bit 23 with the early tests and the coverage input: nothing for one sample; the form on a device that offers the extension; a named stop where not.
    let mut regs = regs_with(base);
    set(&mut regs, 0x2880C, (1 << 23) | (1 << 12));
    set(&mut regs, 0x286CC, 1 << 14);
    set(&mut regs, 0x286D0, 1 << 14);
    let offered = crate::gpu::offer_modes::Modes { post_depth_coverage: true, ..none };
    assert_eq!(run(&regs, &ps, &offered, false, 1), Ok(0));
    assert_eq!(run(&regs, &ps, &offered, false, 4), Ok(kind::POST_DEPTH_COV));
    assert_eq!(run(&regs, &ps, &none, false, 4), Err(targets::refusal::POST_DEPTH_COVERAGE_UNOFFERED));
    set(&mut regs, 0x286CC, 0);
    set(&mut regs, 0x286D0, 0);
    assert_eq!(run(&regs, &ps, &none, false, 4), Ok(0), "a program that does not receive the coverage has nothing the bit changes");
    // Rows 70 and 71: a stencil export that no reader reads is dropped where the device offers the extension.
    let mut p = ps.clone();
    p.writes_stencil = true;
    let mut regs = regs_with_depth(base, 1 | (2 << 8), true);
    set(&mut regs, 0x2880C, 4);
    assert_eq!(run(&regs, &p, &none, false, 1), Ok(kind::STENCIL_DROP), "the compare reads the register's test value");
    set(&mut regs, 0x2880C, 2);
    assert_eq!(run(&regs, &p, &none, false, 1), Ok(0), "the compare reads the exported test value: the stored form");
    set(&mut regs, 0x2880C, 4);
    let withheld = crate::gpu::offer_modes::Modes { stencil_export: false, ..none };
    assert_eq!(run(&regs, &p, &withheld, false, 1), Ok(0), "no export in any module on a device without the extension");
    assert_eq!(run(&regs, &ps, &none, false, 1), Ok(0), "a program with no stencil export");
    // Row 73: COVERAGE_TO_MASK_ENABLE with alpha to mask on and the program that can take the form, with nothing else reading the colour alpha.
    let mut p = ps.clone();
    (p.mrtz_alpha, p.mrt_mask, p.mrt_split, p.mrt_classes[0]) = (true, 1, 0, 1);
    let mut regs = regs_with(base);
    set(&mut regs, 0x2880C, 1 << 7);
    set(&mut regs, 0x28B70, 1);
    set(&mut regs, 0x28238, 0x7);
    set(&mut regs, 0x2823C, 0x7);
    assert_eq!(run(&regs, &p, &none, true, 1), Ok(kind::MRTZ_ALPHA_L0));
    assert_eq!(run(&regs, &ps, &none, true, 1), Err(crate::gpu::native_frame::drawstate::refusal::PS_COVERAGE_TO_MASK), "the program exports no MRTZ alpha");
    set(&mut regs, 0x28238, 0xF);
    set(&mut regs, 0x2823C, 0xF);
    assert_eq!(run(&regs, &p, &none, true, 1), Err(crate::gpu::native_frame::drawstate::refusal::PS_COVERAGE_TO_MASK), "the colour alpha is written");
    // The state decode alone (no program that can take the form) keeps `ps_coverage_to_mask`; with alpha to mask off the bit is read by nothing.
    set(&mut regs, 0x28B70, 0);
    assert_eq!(run(&regs, &ps, &none, false, 1), Ok(0));
}

/// The draw state of the second-pass depth rows: the DB_RENDER_CONTROL clears (rows 1 and 2) and the colour write on a depth fail (rows 68 and 69).
fn covdbs2_state(regs: &Regs) -> Result<EmitState, &'static str> {
    let sel = ColorSelect::of(regs, 1);
    let (tgt, facts) = targets::decode(regs, sel)?;
    state_of_faces_inner::<false, false>(regs, &tgt, &facts, sel, false, None, false, None)
}

#[test]
fn covdbs2_the_db_render_control_clears_are_draw_state() {
    use super::super::targets::depth_block::{DB_DEPTH_CLEAR, DB_STENCIL_CLEAR};
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = 0x10d0980000;
    let at = |regs: &Regs| covdbs2_state(regs);
    // Must change nothing: no clear bit, the state is the game's (depth test off, no stencil test).
    let mut r = regs_with_depth(base, 0, true);
    set(&mut r, DB_DEPTH_CLEAR, 0.5f32.to_bits());
    let plain = at(&r).unwrap();
    assert!(!plain.depth_test && !plain.depth_write && !plain.stencil_test);
    // Row 1: the depth clear. Every c in [0, 1] is the viewport's depth range [c, c], the test on with ALWAYS and the write on.
    for c in [0.0f32, 0.25, 0.5, 1.0] {
        for dctl in [0u32, 2 | (7 << 4), 2 | 4 | (7 << 4)] {
            let mut r = regs_with_depth(base, dctl, false);
            set(&mut r, 0x28000, 1);
            set(&mut r, DB_DEPTH_CLEAR, c.to_bits());
            let s = at(&r).unwrap();
            assert_eq!((s.viewport.0[4], s.viewport.0[5]), (c.to_bits(), c.to_bits()), "c {c} dctl {dctl:#x}");
            assert!(s.depth_test && s.depth_write && s.depth_compare == vk::CompareOp::ALWAYS && !s.stencil_test, "c {c} dctl {dctl:#x}");
        }
    }
    // The domain: a depth outside [0, 1], a test that can fail, a bounds test, a bias, a depth export and a read-only view are `depth_clear_unsupported`.
    let refused = |edit: &dyn Fn(&mut Regs)| {
        let mut r = regs_with_depth(base, 0, false);
        set(&mut r, 0x28000, 1);
        set(&mut r, DB_DEPTH_CLEAR, 0.5f32.to_bits());
        edit(&mut r);
        at(&r)
    };
    assert_eq!(refused(&|r| set(r, DB_DEPTH_CLEAR, 2.0f32.to_bits())), Err(targets::refusal::DEPTH_CLEAR_UNSUPPORTED));
    assert_eq!(refused(&|r| set(r, DB_DEPTH_CLEAR, f32::NAN.to_bits())), Err(targets::refusal::DEPTH_CLEAR_UNSUPPORTED));
    assert_eq!(refused(&|r| set(r, 0x28800, 2 | (1 << 4))), Err(targets::refusal::DEPTH_CLEAR_UNSUPPORTED));
    assert_eq!(refused(&|r| set(r, 0x28800, 1 << 3)), Err(targets::refusal::DEPTH_CLEAR_UNSUPPORTED));
    assert_eq!(refused(&|r| set(r, 0x2880C, 1)), Err(targets::refusal::DEPTH_CLEAR_UNSUPPORTED));
    assert_eq!(refused(&|r| set(r, 0x28008, 1 << 24)), Err(targets::refusal::DEPTH_CLEAR_UNSUPPORTED));
    let mode = targets::ctx(&regs_with_depth(base, 0, false), 0x28814);
    assert_eq!(refused(&|r| set(r, 0x28814, mode | (1 << 11))), Err(targets::refusal::DEPTH_CLEAR_UNSUPPORTED));
    // Row 2: the stencil clear: both faces REPLACE under ALWAYS with the reference CLEAR (bits 7:0), both masks 0xFF; the depth state is the game's.
    for value in [0u32, 0x5A, 0xFF] {
        for dctl in [0u32, 1 | (1 << 7) | (7 << 8) | (7 << 20)] {
            let mut r = regs_with_depth(base, dctl, true);
            set(&mut r, 0x28430, 0x00FF_0000);
            set(&mut r, 0x28434, 0x00FF_0000);
            set(&mut r, 0x28000, 2);
            set(&mut r, DB_STENCIL_CLEAR, 0xFFFF_FF00 | value);
            let s = at(&r).unwrap();
            let face = ((vk::StencilOp::REPLACE, vk::StencilOp::REPLACE, vk::StencilOp::REPLACE, vk::CompareOp::ALWAYS), 0xFF, 0xFF, value);
            assert!(s.stencil_test && s.stencil_values() == [face, face] && !s.depth_test, "value {value:#x} dctl {dctl:#x}");
        }
    }
    // A stencil test that can fail, or a partial write mask, is outside the domain.
    let mut r = regs_with_depth(base, 1 | (2 << 8), true);
    set(&mut r, 0x28000, 2);
    assert_eq!(at(&r), Err(targets::refusal::DEPTH_CLEAR_UNSUPPORTED));
    let mut r = regs_with_depth(base, 1 | (7 << 8), true);
    set(&mut r, 0x28000, 2);
    set(&mut r, 0x28430, 0x00F0_00FF);
    assert_eq!(at(&r), Err(targets::refusal::DEPTH_CLEAR_UNSUPPORTED));
    set(&mut r, 0x28430, 0x00FF_00FF);
    set(&mut r, 0x28800, 1 | (7 << 8) | (1 << 7));
    set(&mut r, 0x28434, 0x00F0_00FF);
    assert_eq!(at(&r), Err(targets::refusal::DEPTH_CLEAR_UNSUPPORTED), "the back face's own function and mask");
}

#[test]
fn covdbs2_a_colour_write_on_a_depth_fail_is_the_failing_fragments_draw_state() {
    use super::dbforms::split_depth_result;
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = 0x10d0980000;
    let state = |dctl: u32| covdbs2_state(&regs_with_depth(base, dctl, true));
    const TEST: u32 = 2;
    const WRITE: u32 = 4;
    const ON_FAIL: u32 = 1 << 30;
    const NOT_ON_PASS: u32 = 1 << 31;
    // Bit 30 alone, no depth write: every fragment writes colour, the depth test is off.
    for func in 0..8u32 {
        let s = state(TEST | (func << 4) | ON_FAIL).unwrap();
        assert!(!s.depth_test && !s.depth_write, "func {func}");
    }
    // Bits 30 and 31, no depth write: the colour of the failing fragments, the opposite compare (`CompareFrag` f ^ 7).
    let want = |f: u32| tables::compare_op(f).unwrap();
    for func in 0..8u32 {
        let s = state(TEST | (func << 4) | ON_FAIL | NOT_ON_PASS).unwrap();
        assert!(s.depth_test && !s.depth_write, "func {func}");
        assert_eq!(s.depth_compare, want(func ^ 7), "func {func}");
    }
    // Bit 30 alone with the depth write on: the draw state stays the game's (the split is two states, `split_depth_result`).
    let game = state(TEST | WRITE | (1 << 4)).unwrap();
    let with = state(TEST | WRITE | (1 << 4) | ON_FAIL).unwrap();
    assert_eq!(game, with);
    let (colour, depth) = split_depth_result(with.clone());
    assert!(!colour.depth_test && !colour.depth_write && colour.colors == with.colors);
    assert!(depth.depth_test && depth.depth_write && depth.depth_compare == with.depth_compare);
    assert!(depth.colors.iter().all(|c| c.write_mask.is_empty()));
    // Bits 30 and 31 with a depth write, any stencil test and a bounds test have no form.
    for dctl in [TEST | WRITE | ON_FAIL | NOT_ON_PASS, TEST | ON_FAIL | 1, TEST | ON_FAIL | (1 << 3)] {
        assert_eq!(state(dctl), Err(targets::refusal::DEPTH_RESULT_COLOR_WRITE_UNSUPPORTED), "{dctl:#x}");
    }
    // Must change nothing: no test, bit 30 clear, and bit 31 alone (a killed colour, no slot written).
    for dctl in [0u32, ON_FAIL, NOT_ON_PASS | ON_FAIL, TEST | (1 << 4), TEST | WRITE | NOT_ON_PASS] {
        let s = state(dctl);
        if dctl & ON_FAIL == 0 || dctl & (TEST | 1) == 0 {
            let s = s.unwrap();
            assert_eq!((s.depth_test, s.depth_write), (dctl & TEST != 0, dctl & TEST != 0 && dctl & WRITE != 0), "{dctl:#x}");
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Rect lists (VGT_PRIMITIVE_TYPE 7 and 17): the rect form
// ---------------------------------------------------------------------------------------------

/// The textured stages with their translations kept (the rect form is made from the vertex stage's, the pixel stage's inputs ride along).
fn script_rect(r: &mut Rig) {
    let (mut vs, mut ps, named) = textured(0x1000, 0x10_0100);
    vs.form = Some(super::super::forms::tests::exporting([rdna::translate::MrtSpec::default(); 8]));
    if let Some(ps) = ps.as_mut() {
        ps.form = Some(super::super::forms::tests::exporting([rdna::translate::MrtSpec::default(); 8]));
    }
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    r.store = Store(Ok(program(named.clone(), true)));
    ASKED_RECTS.with(|a| *a.borrow_mut() = 0);
    let mut p = (*program(named, true)).clone();
    p.vertex = vk::ShaderEXT::from_raw(66);
    p.geometry = Some(vk::ShaderEXT::from_raw(88));
    RECT_ANSWER.with(|a| *a.borrow_mut() = Some(super::super::forms::Form::Ready(Arc::new(p))));
}

/// A rectangle list (type 7 or 17) draws the rect form of its program: the vertex object and the geometry object are bound in place of the stored
/// vertex object, with the stored pixel object, three vertices a rectangle; a device without the geometry stage (its own report, made up both ways)
/// stops the draw by name before the form is asked for; a form still being built holds it back and a refused one names itself. A draw that is not a
/// rectangle list never asks for a form.
#[test]
fn rect_list_draws_through_the_geometry_form_and_stops_by_name_without_geometry_shader() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    for ty in [7u32, 17] {
        let mut regs = regs_with(0x10d0980000);
        regs.set(Space::Uc, 0x242, ty);
        // VGT_GS_OUT_PRIM_TYPE names the class of the primitive the hardware emits: RECT_2D (3) for type 7, RECTLIST (4) for type 17.
        set(&mut regs, 0x28A6C, if ty == 7 { 3 } else { 4 });
        // The geometry stage offered: drawn through the form.
        let mut r = rig();
        script_rect(&mut r);
        r.msaa.set(Some(Capabilities { geometry_shader: true, ..Default::default() }));
        assert_eq!(r.auto(&regs), Verdict::Done, "type {ty}");
        r.close();
        let log = r.take();
        assert!(log.iter().any(|l| l == "shaders 66 Some(12) geometry 88"), "type {ty}: {log:#?}");
        assert!(log.iter().any(|l| l == "draw cb1 3"), "type {ty}: {log:#?}");
        assert_eq!(ASKED_RECTS.with(|a| *a.borrow()), 1);
        // Not offered: named, nothing recorded, the store not asked.
        let mut r = rig();
        script_rect(&mut r);
        r.msaa.set(Some(Capabilities { geometry_shader: false, ..Default::default() }));
        assert_eq!(r.auto(&regs), Verdict::Skip(refusal::RECT_LIST_GEOMETRY), "type {ty}");
        assert!(r.take().iter().all(|l| !l.starts_with("shaders") && !l.starts_with("draw")));
        assert_eq!(ASKED_RECTS.with(|a| *a.borrow()), 0);
        // Still being built, and refused by the builder.
        for (answer, name) in [(super::super::forms::Form::Pending, "form_pending"), (super::super::forms::Form::Refused("rect_list_vs_batched"), "rect_list_vs_batched")] {
            let mut r = rig();
            script_rect(&mut r);
            r.msaa.set(Some(Capabilities { geometry_shader: true, ..Default::default() }));
            RECT_ANSWER.with(|a| *a.borrow_mut() = Some(answer));
            assert_eq!(r.auto(&regs), Verdict::Skip(name), "type {ty}");
            assert!(r.take().iter().all(|l| !l.starts_with("shaders") && !l.starts_with("draw")));
        }
    }
    // A triangle list asks for no form.
    let mut r = rig();
    script_rect(&mut r);
    r.msaa.set(Some(Capabilities { geometry_shader: true, ..Default::default() }));
    assert_eq!(r.auto(&regs_with(0x10d0980000)), Verdict::Done);
    assert_eq!(ASKED_RECTS.with(|a| *a.borrow()), 0);
}

/// A rectangle list with the primitive restart on is drawn through the walking index form: a restart ends the current rectangle, so only the complete
/// groups of three of each segment are drawn (7 elements: two rectangles, 6 slots, one job). The rect form is asked for as before, and the restart off
/// is the plain range (must change nothing: no job).
#[test]
fn a_rect_list_with_the_restart_on_draws_its_complete_rectangles_through_the_walking_form() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    for ty in [17u32, 7] {
        let mut regs = index_regs(0);
        regs.set(Space::Uc, 0x242, ty);
        set(&mut regs, 0x28A6C, if ty == 7 { 3 } else { 4 });
        set(&mut regs, 0x28A94, 1);
        set(&mut regs, 0x2840C, 0xFFFF);
        let mut r = indexed_rig();
        script_rect(&mut r);
        r.msaa.set(Some(Capabilities { geometry_shader: true, ..Default::default() }));
        assert_eq!(r.offset2(&regs, 64, 0, 7), Verdict::Done, "type {ty}");
        r.close();
        let log = r.take();
        // (RESTART 16 + WALK_RECT 256.)
        assert!(log.iter().any(|l| l.starts_with("job Args form=4 count=6 flags=272 src_stride=2") && l.ends_with("index_limits=[65535, 7, 0]")), "type {ty}: {log:#?}");
        assert!(log.contains(&"draw_indexed cb1 6".to_string()), "type {ty}: {log:#?}");
        assert!(log.iter().any(|l| l == "shaders 66 Some(12) geometry 88"), "type {ty}: {log:#?}");
        assert_eq!(ASKED_RECTS.with(|a| *a.borrow()), 1);
        // The restart off: the range as it is.
        set(&mut regs, 0x28A94, 0);
        let mut r = indexed_rig();
        script_rect(&mut r);
        r.msaa.set(Some(Capabilities { geometry_shader: true, ..Default::default() }));
        assert_eq!(r.offset2(&regs, 64, 0, 6), Verdict::Done, "type {ty}");
        r.close();
        let log = r.take();
        assert_eq!(count(&log, "job Args"), 0, "type {ty}: {log:#?}");
        assert!(log.contains(&"draw_indexed cb1 6".to_string()), "type {ty}: {log:#?}");
    }
    // An indirect indexed packet with the restart on: the scanning index form over the records (each record's complete rectangles, a restart ending the
    // rectangle it is in), the geometry stage as for a direct draw, one indirect draw over the rewritten range.
    let mut regs = index_regs(0);
    regs.set(Space::Uc, 0x242, 17);
    set(&mut regs, 0x28A6C, 4);
    set(&mut regs, 0x28A94, 1);
    set(&mut regs, 0x2840C, 0xFFFF);
    let mut r = indexed_rig();
    script_rect(&mut r);
    r.msaa.set(Some(Capabilities { geometry_shader: true, ..Default::default() }));
    put(&mut r, ARGS_AT + 0x40, &[300, 7, 9, 0, 0]);
    assert_eq!(r.indexed_indirect(&regs, 0x40), Verdict::Done);
    r.close();
    let log = r.take();
    assert!(log.iter().any(|l| l.starts_with("job Args form=5") && l.contains("flags=") && !l.contains("close_index")), "{log:#?}");
    assert!(log.iter().any(|l| l == "resolve_second_phase"), "{log:#?}");
    assert!(log.iter().any(|l| l.starts_with("shaders ") && l.contains("geometry")), "{log:#?}");
    assert_eq!(count(&log, "draw_indexed_indirect"), 1, "{log:#?}");
    // Must change nothing: the restart off over the same indirect packet is the records as they are, no scan.
    set(&mut regs, 0x28A94, 0);
    let mut r = indexed_rig();
    script_rect(&mut r);
    r.msaa.set(Some(Capabilities { geometry_shader: true, ..Default::default() }));
    put(&mut r, ARGS_AT + 0x40, &[300, 7, 9, 0, 0]);
    assert_eq!(r.indexed_indirect(&regs, 0x40), Verdict::Done);
    r.close();
    let log = r.take();
    assert!(!log.iter().any(|l| l.starts_with("job Args form=5") || l == "resolve_second_phase"), "{log:#?}");
}

/// What comes before a rect form: the primitive restart on an indexed draw (made into complete rectangles by the walking index form), a vertex stage that
/// writes `Layer` or `ViewportIndex` (PA_CL_VS_OUT_CNTL bits 18 and 19, passed by the rect form's geometry stage) and a pixel stage fed by the barycentric
/// geometry stage (made by the same geometry stage) stop nothing; only a device without the geometry stage does, by its own name.
#[test]
fn rect_list_restart_layer_and_viewport_no_longer_stop_and_a_missing_geometry_stage_does() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let mut plain = index_regs(0);
    plain.set(Space::Uc, 0x242, 17);
    assert_eq!(rect_list_admitted(&plain, true, true), Ok(()));
    assert_eq!(rect_list_admitted(&plain, true, false), Err(refusal::RECT_LIST_GEOMETRY));
    let mut restart = plain.clone();
    set(&mut restart, 0x28A94, 1);
    set(&mut restart, 0x2840C, 0xFFFF);
    assert_eq!(rect_list_admitted(&restart, true, true), Ok(()));
    assert_eq!(rect_list_admitted(&restart, false, true), Ok(()));
    for bit in [18u32, 19] {
        let mut out = plain.clone();
        // The misc vector (bit 21) carries the layer and the viewport index.
        set(&mut out, 0x2881C, 1 << 21 | 1 << bit);
        assert_eq!(rect_list_admitted(&out, true, true), Ok(()), "PA_CL_VS_OUT_CNTL bit {bit}");
        assert_eq!(rect_list_admitted(&out, true, false), Err(refusal::RECT_LIST_GEOMETRY), "PA_CL_VS_OUT_CNTL bit {bit}");
    }
    assert!(is_rect_list(&plain));
    assert!(!is_rect_list(&index_regs(0)));
}

// ---------------------------------------------------------------------------------------------
// covdesc2t5: the draw's NULL stand-in path, at draw level
// ---------------------------------------------------------------------------------------------

/// The pixel stage of one NULL stand-in form (covdesc2t4 R3c): `form` names the instructions that make an unbound T# (all zeros) a null stand-in, and the words come from
/// `stagedecode::bound_image_words`, as the stage preparation binds them. Returns the stage, the program's bindings and the T# words.
fn null_form_stage(form: &str, bindless: bool) -> (StageIo, Arc<GraphicsProgram>, [u32; 8]) {
    use rdna::translate::{MimgFacts, NumClass};
    let facts = |dims: &[u8]| MimgFacts { dims: dims.iter().copied().collect(), ..Default::default() };
    // (facts, written, read) as the stage's resource says.
    let (f, written, read) = match form {
        // An atomic that returns the value the memory held: the unbound resource returns zero.
        "returning_atomic" => (MimgFacts { atomic: Some(NumClass::Uint), atomic_returns: true, ..facts(&[1]) }, true, false),
        // A store beside a load of one unbound resource: the load reads zero, not what the store wrote.
        "store_beside_load" => (facts(&[1]), true, true),
        // A depth comparison of a 3D resource: no Dref sample of a colour 3D image is valid in Vulkan.
        "compare_3d" => (MimgFacts { compared: true, ..facts(&[2]) }, false, true),
        other => panic!("{other}"),
    };
    let words = super::super::stagedecode::bound_image_words([0; 8], Some(&f), written, read);
    assert!(super::super::images::is_null_stand_in(Tsharp::decode(&words).base), "{form}: the stage binds the NULL stand-in");
    let compared = form == "compare_3d";
    let mut ps;
    let mut p;
    if compared {
        ps = io(0xbb, vec![bind(2, BindingKind::SgprData), bind(3, BindingKind::Image(0)), bind(4, BindingKind::CompareSampler(1))], vec![Resolved::Image(Tsharp::decode(&words)), Resolved::Sampler(super::super::bindless::EMPTY_TABLE_COMPARE_SAMPLER)]);
        ps.compare_pairs.push((0, 1));
        let named = vec![named(GfxStage::Pixel, 0, BindKind::Image)];
        p = if bindless { bindless_program(named, vec![(GfxStage::Pixel, 0, 7), (GfxStage::Pixel, 1, 8)], vec![]) } else { program(named, true) };
        Arc::get_mut(&mut p).unwrap().compare_samplers.push((GfxStage::Pixel, 1, 4));
    } else {
        ps = io(0xbb, vec![bind(2, BindingKind::SgprData), bind(3, BindingKind::StorageImage(0))], vec![Resolved::Image(Tsharp::decode(&words))]);
        ps.written = vec![true];
        ps.read = vec![read];
        p = if bindless { bindless_program(vec![], vec![(GfxStage::Pixel, 0, 7)], vec![]) } else { program(vec![], true) };
        Arc::get_mut(&mut p).unwrap().storage_images = vec![(GfxStage::Pixel, 0, 3)];
    }
    // The tests that cannot reject nothing: a store in the pixel stage needs no early order.
    Arc::get_mut(&mut p).unwrap().ps_early_tests = true;
    (ps, p, words)
}

/// covdesc2t5 (COVDESC-0003e, 0003f, 0003g at draw level): a draw whose pixel stage does a returning atomic, a store beside a load, or a 3D depth compare on an unbound T# binds the null
/// descriptor of the device (VK_EXT_robustness2 `nullDescriptor`: a load or returned value is zero, a store and an atomic write nothing). The bound slot is the null one (a null view in a
/// push descriptor, element 0 of a bindless array), the draw declares no use of any image for it (so no barrier, no layout), keeps no ledger entry (no write marked, no cover), and the
/// image store is not asked for a texture. A device without the feature refuses the draw by the named `texture_null_descriptor_unavailable`; a bound T# beside it still declares its use
/// (must change nothing).
#[test]
fn covdesc2t5_a_draw_binds_the_null_descriptor_for_an_unbound_resource_and_declares_nothing() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    // (The stored pixel stage was built with the early tests: the draw's DEPTH_BEFORE_SHADER agrees, as `a_pixel_stage_that_stores_to_an_image_binds_it_for_writing` has it.)
    let mut regs = regs_with(0x10d0980000);
    set(&mut regs, 0x2880C, 1 << 12);
    set(&mut regs, 0x28800, 1);
    let is_null = |b: &u64| super::super::images::is_null_stand_in(*b);
    for form in ["returning_atomic", "store_beside_load", "compare_3d"] {
        for bindless in [false, true] {
            // (A bindless comparing sampler is a slot of the real table, which needs a device: the compare form is the push one here.)
            if bindless && form == "compare_3d" {
                continue;
            }
            // A device that offers nullDescriptor.
            crate::gpu::vk::made_up_null_descriptor(Some(true));
            let (ps, p, _) = null_form_stage(form, bindless);
            let mut r = rig();
            r.live = true;
            *r.script.borrow_mut() = Some(Ok((io(0xaa, vec![], vec![]), Some(ps))));
            r.store = Store(Ok(p));
            assert_eq!(r.auto(&regs), Verdict::Done, "{form} bindless {bindless}: {:?}", r.holes.0);
            let log = r.take();
            // No use of an image the null descriptor names, so no barrier and no layout change for it; the draw's own colour target is the only image use.
            assert!(!log.iter().any(|l| l.starts_with("use image") && !l.ends_with(" Color")), "{form} bindless {bindless}: {log:#?}");
            assert!(!log.iter().any(|l| l.starts_with("texture ") || l.starts_with("pre_draw_copy") || l.starts_with("target_read_copy")), "{form} bindless {bindless}: {log:#?}");
            // No ledger entry: the draw marks no write and no cover of a null base.
            assert!(r.imgs.writes.iter().all(|(_, b)| !is_null(b)), "{form} bindless {bindless}: {:?}", r.imgs.writes);
            assert!(r.imgs.covers.iter().all(|(b, ..)| !is_null(b)), "{form} bindless {bindless}: {:?}", r.imgs.covers);
            assert!(r.imgs.take_stand_ins().is_empty(), "{form} bindless {bindless}: no stand-in image is noted");
            // The bound slot is the null one.
            if bindless {
                let up = r.uploads.borrow()[0].clone();
                // (The pixel stage's block is the last upload; the bind row of resource 0 follows its 64 SGPR dwords.)
                let row = r.uploads.borrow().last().unwrap()[64].clone();
                assert_eq!(row, 0, "{form}: element 0 of the array, the null descriptor ({up:?})");
                assert!(!log.iter().any(|l| l.starts_with("desc ") && (l.contains("StorageImage") || l.contains("Image {"))), "{form}: {log:#?}");
            } else if form == "compare_3d" {
                assert!(log.iter().any(|l| l.starts_with("desc ") && l.contains("Image { binding: 3, view: 0x0")), "{form}: {log:#?}");
            } else {
                assert!(log.iter().any(|l| l.starts_with("desc ") && l.contains("StorageImage { binding: 3, view: 0x0 }")), "{form}: {log:#?}");
            }
            // A device without the feature: the named refusal, nothing recorded.
            crate::gpu::vk::made_up_null_descriptor(Some(false));
            let (ps, p, _) = null_form_stage(form, bindless);
            let mut r = rig();
            r.live = true;
            *r.script.borrow_mut() = Some(Ok((io(0xaa, vec![], vec![]), Some(ps))));
            r.store = Store(Ok(p));
            let verdict = r.auto(&regs);
            assert!(matches!(verdict, Verdict::Skip(n) if n.contains("texture_null_descriptor_unavailable")), "{form} bindless {bindless}: {verdict:?}");
            assert!(!r.take().iter().any(|l| l.starts_with("use image") && !l.ends_with(" Color")), "{form}");
            crate::gpu::vk::made_up_null_descriptor(None);
        }
    }
    // Must change nothing: the same stores to a bound T# declare their write and mark it (the harness sees what the null path leaves out).
    let mut r = storing_rig(true);
    let mut regs2 = regs_with(0x10d0980000);
    set(&mut regs2, 0x2880C, 1 << 12);
    set(&mut regs2, 0x28800, 1);
    assert_eq!(r.auto(&regs2), Verdict::Done);
    let log = r.take();
    assert!(log.contains(&format!("use image {} Write", 0x1234)), "{log:?}");
    assert!(r.imgs.writes.contains(&("written", 0x1234 << 8)), "{:?}", r.imgs.writes);
}

/// covdesc2t5 (COVDESC-0017): a skipped draw's store through a 3D UAV T# of a level above 0 notes the memory of the volume the image store holds (`images::texture_write_span`), not the
/// window of one level the T# names; where the store holds no such volume the draw's stores cannot be bounded and the stage names it (`texture_3d_uav_depth_unknown`). A stored T# of
/// any other kind is noted by its own geometry as before (must change nothing).
#[test]
fn covdesc2t5_a_skipped_draw_notes_the_volume_a_3d_uav_of_a_level_above_0_stores_into() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = 0x40_0000u64;
    // The volume as an SRV: 16x16x16, RGBA8 (format 56), five levels; and the UAV T# of its level 1 (BASE_LEVEL 1, DEPTH the last of its 8 slices, ARRAY_PITCH bit 0 = UAV).
    let mut srv = good_t(base);
    srv[2] = 15 | (15 << 14);
    srv[3] = (srv[3] & 0x0fff_ffff) | (10 << 28) | (4 << 16);
    srv[4] = 15;
    srv[5] = 4 << 4;
    let mut uav = srv;
    uav[3] = (uav[3] & !((0xf << 12) | (0xf << 16))) | (1 << 12) | (1 << 16);
    uav[4] = 7;
    uav[5] = 1;
    let want = super::super::images::texture_write_bytes(&srv).expect("the volume's span");
    let own = super::super::images::texture_write_bytes(&uav).expect("the T#'s own geometry");
    assert_ne!(own, want, "the T#'s own geometry is not the volume's span");
    let note = |span: Option<Result<[u32; 8], &'static str>>, t: [u32; 8]| {
        let mut r = rig();
        r.imgs.uav_span = span;
        let mut ps = io(0xbb, vec![], vec![Resolved::Image(Tsharp::decode(&t))]);
        ps.written = vec![true];
        let mut unknown = super::super::issue::seam::Unknowns::default();
        {
            let mut cx = Ctx::replay(Io { arena: &r.arena, rec: &mut r.rec, holes: &mut r.holes }, &mut r.imgs, &r.store, &mut r.unrun);
            note_stage_writes(&ps, DrawStorage::Direct, &mut cx, &mut unknown);
        }
        let covered = |range: GuestRange| r.unrun.images.overlaps(range.base, range.base + range.len);
        (unknown.cause(), covered(GuestRange { base: want.base + want.len - 4, len: 4 }), covered(GuestRange { base: own.base + own.len, len: 4 }))
    };
    // The store holds the volume: its whole span is the skipped draw's write.
    let (unknown, volume_end, past_window) = note(Some(Ok(srv)), uav);
    assert_eq!((unknown, volume_end), (None, true));
    assert_eq!(past_window, want.len > own.len, "the bytes past the T#'s own window are the volume's");
    // The store holds none: the write cannot be bounded, by the name.
    let (unknown, ..) = note(Some(Err(super::super::images::name::TEXTURE_3D_UAV_DEPTH)), uav);
    assert_eq!(unknown, Some(super::super::images::name::TEXTURE_3D_UAV_DEPTH));
    // Must change nothing: a T# the store resolves to nothing (every other T#) is noted by its own geometry.
    let (unknown, end, _) = note(None, srv);
    assert_eq!((unknown, end), (None, true));
}

/// covdesc2t6 R1 (COVDESC-0002b): the T# MIN_LOD past a multi-level view is the sampler's clamp (`images::sampler_lod_floor`: `minLod` and `maxLod` the view's last level, in view
/// space), taken from each image's own T#. A sampler held per pair has one object for each floor its images need (the key's third part, `SampleUses::lod_floor`); a table's null slot
/// has none. In the fixed layout (one object for the binding) images that need different floors of one S# are the named refusal `sampler_min_lod_fixed_layout`; images that agree take
/// the one floor. The must-change-nothing cases: a MIN_LOD within the view (at its last level, or 0) has floor 0 and the keys the sampler always had.
#[test]
fn a_sampler_takes_the_t_min_lod_clamp_of_each_image_it_is_used_with() {
    // A 2D T# of 61 texels (a chain of 6 levels) viewed as levels 0..=3 (LAST_LEVEL 3, MAX_MIP 3) with MIN_LOD `lod` (4.8 fixed point, word 1 bits 19:8).
    let t = |lod: u32| Tsharp::decode(&[0x1000, lod << 8, 15, (9 << 28) | (3 << 16), 0, 3 << 4, 0, 0]);
    let s = [2u32, 0, 0, 0];
    // The fixed layout: one image, then two that agree, then two that differ.
    let fixed = |lods: &[u32]| {
        let mut resources: Vec<Resolved> = lods.iter().map(|&l| Resolved::Image(t(l))).collect();
        resources.push(Resolved::Sampler(s));
        let smp = lods.len();
        let mut io = io(0xbb, vec![], resources);
        io.sample_uses = (0..lods.len()).map(|i| (i, smp, true, 1)).collect();
        io.uses_of(smp, false, false)
    };
    assert_eq!(fixed(&[0xfff]).unwrap().lod_floor, 3 * 256);
    assert_eq!(fixed(&[0x301]).unwrap().lod_floor, 3 * 256, "one step past the last level");
    assert_eq!(fixed(&[0xfff, 0x500]).unwrap().lod_floor, 3 * 256, "images that agree take the one floor");
    assert_eq!(fixed(&[0xfff, 0]).unwrap_err(), refusal::SAMPLER_MIN_LOD_FIXED_LAYOUT);
    assert_eq!(fixed(&[0, 0x301]).unwrap_err(), refusal::SAMPLER_MIN_LOD_FIXED_LAYOUT);
    // Must change nothing: a MIN_LOD within the view (the view carries it) or none has no floor, one image or two.
    for lods in [&[0u32][..], &[0x180], &[0x300], &[0, 0x300], &[0x180, 0x300, 0]] {
        assert_eq!(fixed(lods).unwrap().lod_floor, 0, "{lods:?}");
    }
    // Held per pair: image 0 within the view, image 1 past it, a table of entries with and without a T#.
    let table = vec![Some(t(0xfff)), None, Some(t(0)), Some(t(0x401))];
    let mut io = io(0xbb, vec![], vec![Resolved::Image(t(0)), Resolved::Image(t(0xfff)), Resolved::ImageTable(table), Resolved::Sampler(s)]);
    io.sample_uses = vec![(0, 3, true, 1), (1, 3, true, 1), (2, 3, true, 1)];
    io.pairs = (0..3).map(|img| PairRow { img, smp: 3, at: 100 + 2 * img, table: img == 2, over_column: 1, plain: true, compare: true }).collect();
    assert!(io.paired(true, 3));
    assert_eq!(io.uses_of(3, false, true).unwrap().lod_floor, 0, "a sampler held per pair has no floor of its own: its pairs have");
    let keys = |p: usize| io.pair_uses(&io.pairs[p]).unwrap().into_iter().map(|(k, u)| {
        assert_eq!((u.perf_mod, u.border_dst_sel, u.lod_floor), (k.1, k.0, k.2), "the key is what the sampler is made under");
        k
    }).collect::<Vec<_>>();
    assert_eq!(keys(0), vec![(None, None, 0)]);
    assert_eq!(keys(1), vec![(None, None, 3 * 256)]);
    assert_eq!(keys(2), vec![(None, None, 0), (None, None, 3 * 256)], "the null slot has no floor; entries past the view share one object");
}

// ---------------------------------------------------------------------------------------------
// covcb2t2m3: the same cell read and written (the attachment feedback loop), and a depth mip chain sampled at another level
// ---------------------------------------------------------------------------------------------

mod covcb2t2m3 {
    use super::covcb2t2m2f::{Case, info, table_draw_with};
    use super::*;
    use crate::gpu::native_frame::bindless::{ViewInfo, note_view};
    use seam::FeedbackAsk::{Ready, Remake, Unavailable};

    pub(super) fn color_case(n: u64, loop_on: bool, ask: &[seam::FeedbackAsk]) -> Case {
        // The target renders level 1; the T# names level 1 only: the cell is read and written.
        let mut c = Case::new(n, 1, (1, 1));
        c.loop_on = loop_on;
        c.ask = ask.to_vec();
        c
    }

    pub(super) fn asked(log: &[String]) -> usize {
        count(log, "want_feedback")
    }

    /// R3: the same cell, a device with the loop and an image that has the usage: the draw is taken, the texture is read in GENERAL, the attachment is held in
    /// GENERAL with the loop enabled, the colour mask of the draw is set, and the image's one use is the attachment's.
    #[test]
    fn covcb2t2m3_colour_same_cell_runs_with_feedback() {
        let c = color_case(500, true, &[Ready]);
        let (verdict, log, passes) = c.run();
        assert_eq!(verdict, Verdict::Done, "{log:?}");
        let word = c.word();
        assert_eq!((passes.len(), passes[0].general[0], passes[0].feedback[0]), (1, true, true), "{log:?}");
        assert!(log.contains(&format!("shared image {word}")) && log.contains(&format!("use image {word} Color")), "{log:?}");
        assert!(!log.contains(&format!("use image {word} Read")), "{log:?}");
        assert!(log.iter().find(|l| l.starts_with("desc")).unwrap().contains("layout: GENERAL"), "{log:?}");
        assert!(log.iter().any(|l| l.starts_with("feedback_mask") && l.contains("COLOR")), "{log:?}");
        assert_eq!(asked(&log), 1);
    }

    /// R3, the named stop: a device without the loop (any of its three features missing leaves `attachment_feedback_loop` false), or an image that cannot
    /// have the usage, keeps `texture_is_target`; the store is not even asked without the loop.
    #[test]
    fn covcb2t2m3_colour_same_cell_without_feature_refuses() {
        let (verdict, log, _) = color_case(501, false, &[Ready]).run();
        assert_eq!(verdict, Verdict::Skip(refusal::TEXTURE_IS_TARGET));
        assert_eq!(asked(&log), 0, "{log:?}");
        assert!(!log.iter().any(|l| l.starts_with("feedback_mask")), "no loop, no mask: {log:?}");
        let (verdict, log, _) = color_case(502, true, &[Unavailable]).run();
        assert_eq!(verdict, Verdict::Skip(refusal::TEXTURE_IS_TARGET));
        assert_eq!(asked(&log), 1, "{log:?}");
    }

    /// R4: an image without the usage is made again once: the first answer is `Remake` (the draw is prepared a second time, the second answer is `Ready`);
    /// a second `Remake` is the named refusal `texture_is_target:feedback_remake`.
    #[test]
    fn covcb2t2m3_first_feedback_remakes_once() {
        let (verdict, log, passes) = color_case(503, true, &[Remake, Ready]).run();
        assert_eq!(verdict, Verdict::Done, "{log:?}");
        assert_eq!((asked(&log), passes.len(), count(&log, "begin ")), (2, 1, 1), "{log:?}");
        assert!(passes[0].feedback[0]);
        let (verdict, log, passes) = color_case(504, true, &[Remake, Remake]).run();
        assert_eq!(verdict, Verdict::Skip(refusal::FEEDBACK_REMAKE), "{log:?}");
        assert_eq!((asked(&log), passes.len()), (2, 0));
        assert_eq!(refusal::FEEDBACK_REMAKE, "texture_is_target:feedback_remake");
    }

    /// Must change nothing: a draw whose texture is on other cells needs no loop (the store is not asked, the mask is empty, the attachment is in GENERAL only
    /// because the texture is beside it, as before); with the loop off no mask is recorded at all.
    #[test]
    fn covcb2t2m3_no_feedback_draw_state_unchanged() {
        for loop_on in [false, true] {
            let mut c = Case::new(505, 1, (0, 0));
            c.loop_on = loop_on;
            c.ask = vec![Ready];
            let (verdict, log, passes) = c.run();
            assert_eq!(verdict, Verdict::Done, "{log:?}");
            assert_eq!((passes[0].general[0], passes[0].feedback[0]), (true, false), "{log:?}");
            assert_eq!(asked(&log), 0, "{log:?}");
            let masks: Vec<&String> = log.iter().filter(|l| l.starts_with("feedback_mask")).collect();
            assert_eq!(masks.len(), usize::from(loop_on), "{log:?}");
            assert!(masks.iter().all(|m| !m.contains("COLOR")), "{log:?}");
        }
    }

    /// R3: a draw that feeds a cell back never joins an open instance: two such draws are two instances (the break records the barrier that orders the first
    /// draw's write before the second's read), each with the loop enabled; two draws on other cells still join.
    #[test]
    fn covcb2t2m3_feedback_draw_never_joins() {
        let begins = |c: Case, draws: usize| {
            let (verdict, log, _) = c.run_n(draws);
            assert_eq!(verdict, Verdict::Done, "{log:?}");
            count(&log, "begin ")
        };
        assert_eq!(begins(color_case(506, true, &[Ready]), 2), 2);
        let mut beside = Case::new(507, 1, (0, 0));
        beside.loop_on = true;
        assert_eq!(begins(beside, 2), 1);
    }

    /// R3, the image table: an entry on the target's own cell is bound (the loop) where the device offers it; the entry that meets without the loop keeps its failed null slot.
    #[test]
    fn covcb2t2m3_table_entry_same_cell() {
        let (log, passes) = table_draw_with(510, (1, 1), (1, 1), true, &[Ready]);
        assert!(passes[0].feedback[0] && passes[0].general[0], "{log:?}");
        assert!(log.iter().any(|l| l == &format!("shared image {}", 0x2000_0000 + 510 * 0x100)), "{log:?}");
        assert_eq!(asked(&log), 1);
        let (log, passes) = table_draw_with(511, (1, 1), (1, 1), false, &[Ready]);
        assert!(!passes[0].feedback[0] && !passes[0].general[0], "{log:?}");
        assert_eq!(asked(&log), 0);
        let (_, passes) = table_draw_with(512, (1, 1), (1, 1), true, &[Remake, Ready]);
        assert!(passes[0].feedback[0], "the entry's remake prepares the draw again");
    }

    /// R2: a stage that stores to `store` levels of the very image the colour target (level 0) renders into, and samples level 5 of it.
    pub(super) fn storage_on_colour(n: u64, store: (u32, u32), loop_on: bool, optimal: bool, ask: &[seam::FeedbackAsk]) -> (Verdict, Vec<String>, Vec<PassViews>) {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let word = 0x4000_0000 + (n as u32) * 0x100;
        let mut r = rig();
        if loop_on {
            r.msaa.set(Some(Capabilities { attachment_feedback_loop: true, feedback_loop_optimal: optimal, ..Default::default() }));
        }
        r.imgs.feedback = ask.to_vec();
        let mut p = (*program(vec![named(GfxStage::Pixel, 1, BindKind::Image), named(GfxStage::Pixel, 2, BindKind::Sampler)], true)).clone();
        p.storage_images = vec![(GfxStage::Pixel, 0, 3)];
        p.ps_early_tests = true;
        r.store = Store(Ok(Arc::new(p)));
        let words = |w2: u32, base: u32, last: u32| Tsharp::decode(&[word, 0, w2, 9 << 28 | 0x924 | (base << 12) | (last << 16), 0, 0, 0, 0]);
        let mut ps = io(0xbb, vec![bind(2, BindingKind::SgprData), bind(3, BindingKind::StorageImage(0)), bind(4, BindingKind::Image(1)), bind(5, BindingKind::Sampler(2))],
            vec![Resolved::Image(words(1, store.0, store.0 + store.1 - 1)), Resolved::Image(words(0, 5, 5)), Resolved::Sampler([2, 0, 0, 0])]);
        ps.written = vec![true, false, false];
        *r.script.borrow_mut() = Some(Ok((io(0xaa, vec![], vec![]), Some(ps))));
        let (store_view, tex_view) = (0xE000_0000 + n * 2, 0xE000_0000 + n * 2 + 1);
        r.imgs.views = vec![((word, 1), store_view), ((word, 0), tex_view)];
        note_view(vk::ImageView::from_raw(store_view), info(word, store, (0, 1), false));
        note_view(vk::ImageView::from_raw(tex_view), info(word, (5, 1), (0, 1), false));
        // The colour target of the draw is this image's level 0 (its attachment view, `Group::colors`).
        note_view(vk::ImageView::from_raw(u64::from(word)), info(word, (0, 1), (0, 1), false));
        let mut regs = regs_with(u64::from(word) << 8);
        set(&mut regs, 0x2880C, 1 << 12);
        set(&mut regs, 0x28800, 1);
        let verdict = r.auto(&regs);
        let passes = r.passes.borrow().clone();
        (verdict, r.take(), passes)
    }

    /// R2: a storage view on another level than the attachment's is held in GENERAL beside it (the attachment's use is the image's one use); on the same cell it
    /// is the feedback loop where the device offers it, else the refusal it was.
    #[test]
    fn covcb2t2m3_storage_on_colour_disjoint_and_meeting() {
        let (verdict, log, passes) = storage_on_colour(600, (1, 1), false, false, &[]);
        let word = 0x4000_0000 + 600 * 0x100;
        assert_eq!(verdict, Verdict::Done, "{log:?}");
        assert!(passes[0].general[0] && !passes[0].feedback[0], "{log:?}");
        assert!(log.contains(&format!("use image {word} Color")) && !log.contains(&format!("use image {word} Write")), "{log:?}");
        let (verdict, log, _) = storage_on_colour(601, (0, 1), false, false, &[Ready]);
        assert_eq!(verdict, Verdict::Skip(refusal::STORAGE_IMAGE_ALIASED), "{log:?}");
        assert_eq!(asked(&log), 0);
        let (verdict, log, passes) = storage_on_colour(602, (0, 1), true, false, &[Ready]);
        assert_eq!(verdict, Verdict::Done, "{log:?}");
        let word = 0x4000_0000 + 602 * 0x100;
        assert!(passes[0].general[0] && passes[0].feedback[0], "{log:?}");
        assert!(log.contains(&format!("use image {word} Color")) && !log.contains(&format!("use image {word} Write")), "{log:?}");
        assert!(log.iter().any(|l| l.starts_with("feedback_mask") && l.contains("COLOR")), "{log:?}");
        let (verdict, log, _) = storage_on_colour(603, (0, 1), true, false, &[Unavailable]);
        assert_eq!(verdict, Verdict::Skip(refusal::STORAGE_IMAGE_ALIASED), "{log:?}");
        let (verdict, _, passes) = storage_on_colour(604, (0, 1), true, false, &[Remake, Ready]);
        assert_eq!((verdict, passes[0].feedback[0]), (Verdict::Done, true));
    }

    /// R2: a storage view of the depth attachment's image has no PC way (a depth image is made without STORAGE): the name stays, loop or not.
    #[test]
    fn covcb2t2m3_storage_on_depth_stays_refused() {
        for loop_on in [false, true] {
            let _modes = crate::gpu::offer_modes::test_scope::without_device();
            let mut r = rig();
            if loop_on {
                r.msaa.set(Some(Capabilities { attachment_feedback_loop: true, ..Default::default() }));
            }
            let mut p = (*program(vec![named(GfxStage::Pixel, 1, BindKind::Image), named(GfxStage::Pixel, 2, BindKind::Sampler)], true)).clone();
            p.storage_images = vec![(GfxStage::Pixel, 0, 3)];
            p.ps_early_tests = true;
            r.store = Store(Ok(Arc::new(p)));
            let word = DEPTH_WORD;
            let mut ps = io(0xbb, vec![bind(2, BindingKind::SgprData), bind(3, BindingKind::StorageImage(0)), bind(4, BindingKind::Image(1)), bind(5, BindingKind::Sampler(2))],
                vec![Resolved::Image(Tsharp::decode(&[word, 0, 1, 9 << 28 | 0x924, 0, 0, 0, 0])), Resolved::Image(Tsharp::decode(&[0x1000, 0, 0, 9 << 28 | 0x924, 0, 0, 0, 0])), Resolved::Sampler([2, 0, 0, 0])]);
            ps.written = vec![true, false, false];
            *r.script.borrow_mut() = Some(Ok((io(0xaa, vec![], vec![]), Some(ps))));
            let mut regs = regs_with_depth(0x10d0980000, zctl(3), false);
            // (The early-test bit the program's `ps_early_tests` is checked against; DB_DEPTH_CONTROL stays the depth test and write of `zctl`.)
            set(&mut regs, 0x2880C, 1 << 12);
            assert_eq!(r.auto(&regs), Verdict::Skip(refusal::STORAGE_IMAGE_ALIASED));
        }
    }

    /// R5: a depth target whose level 1 is rendered while level 0 is sampled (a Hi-Z chain), the plane written: no pre-draw copy; the depth image is held in
    /// GENERAL for the instance, the texture is read in GENERAL by an ordinary descriptor, and the image's one use is the attachment's.
    pub(super) const HIZ_BASE: u64 = 0x1202590000;
    pub(super) const HIZ_WORD: u32 = (HIZ_BASE >> 8) as u32;

    pub(super) fn hiz_regs(write: bool) -> Regs {
        let mut r = regs_with_depth(0x10d0980000, if write { zctl(3) } else { 2 | (3 << 4) }, false);
        for (addr, v) in [(0x28048, HIZ_WORD), (0x28068, (HIZ_BASE >> 40) as u32), (0x28050, HIZ_WORD), (0x28070, (HIZ_BASE >> 40) as u32)] {
            set(&mut r, addr, v);
        }
        r
    }

    fn hiz_draw(n: u64, sampled_level: u32, write: bool) -> (Verdict, Vec<String>) {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut r = rig();
        r.imgs.depth_words.push(HIZ_WORD);
        script_textured(&mut r, HIZ_WORD, 0x10_0100);
        let tex_view = 0xD000_0000 + n;
        r.imgs.views.push(((HIZ_WORD, 0), tex_view));
        let depth = |levels| ViewInfo { image: vk::Image::from_raw(u64::from(HIZ_WORD)), base: HIZ_BASE, levels, layers: (0, 1), aspect: vk::ImageAspectFlags::DEPTH.as_raw(), volume: false };
        note_view(vk::ImageView::from_raw(tex_view), depth((sampled_level, 1)));
        // (The attachment view of the depth target: level 1. Each case of this module has its own attachment view number, as the fake's is the image's.)
        note_view(vk::ImageView::from_raw(u64::from(HIZ_WORD)), depth((1, 1)));
        let v = r.auto(&hiz_regs(write));
        r.close();
        (v, r.take())
    }

    #[test]
    fn covcb2t2m3_depth_other_level_written_general() {
        let (verdict, log) = hiz_draw(700, 0, true);
        assert_eq!(verdict, Verdict::Done, "{log:#?}");
        let id = u64::from(HIZ_WORD);
        assert_eq!(count(&log, "pre_draw_copy"), 0, "{log:#?}");
        assert!(log.contains(&format!("depth general image {id}")), "{log:#?}");
        assert!(log.iter().any(|l| l.starts_with("begin") && l.ends_with(" general")), "{log:#?}");
        let desc = log.iter().find(|l| l.starts_with("desc ")).unwrap();
        assert!(desc.contains("layout: GENERAL") && !desc.contains("DepthRead"), "{desc}");
        assert!(log.contains(&format!("use image {id} Depth {{ write: true }}")) && !log.contains(&format!("use image {id} Read")), "{log:#?}");
    }

    /// R5, what stays on the copy route: the same cell (the view the store made for the T# holds the attachment's level): the pre-draw copy of the plane.
    #[test]
    fn covcb2t2m3_depth_same_cell_keeps_copy() {
        let (verdict, log) = hiz_draw(701, 1, true);
        assert_eq!(verdict, Verdict::Done, "{log:#?}");
        assert_eq!(count(&log, "pre_draw_copy"), 1, "{log:#?}");
        assert!(!log.iter().any(|l| l.starts_with("depth general")), "{log:#?}");
    }

    /// Must change nothing: a plane the draw does not write is sampled read-only on another level, the form it has always had.
    #[test]
    fn covcb2t2m3_depth_plane_not_written_unchanged() {
        let (verdict, log) = hiz_draw(702, 0, false);
        assert_eq!(verdict, Verdict::Done, "{log:#?}");
        assert!(!log.iter().any(|l| l.starts_with("depth general")) && count(&log, "pre_draw_copy") == 0, "{log:#?}");
        assert!(log.iter().any(|l| l.starts_with("begin") && l.ends_with(" read_only")), "{log:#?}");
        assert!(log.iter().find(|l| l.starts_with("desc ")).unwrap().contains("DepthRead"));
    }

    #[test]
    fn covcb2t2m3_general_depth_form_layouts() {
        assert_eq!(rendering_layouts(DepthForm::General).1, vk::ImageLayout::GENERAL);
        assert_eq!(DepthForm::General.layout(), Some(vk::ImageLayout::GENERAL));
        assert!(DepthForm::General.admits((true, true)) && DepthForm::General.admits((false, false)));
        assert_eq!(depth_use(DepthForm::General), Use::Depth { write: true });
    }
}

/// covcb2t2m4: the second pass of render target sampling. The attachment feedback loop of a device without `unifiedImageLayouts` (the layout route), the depth
/// attachment feedback loop in place of the pre-draw plane copy, and the multisampled and volume images (`images/tests/evict.rs`, `createinfo.rs`).
mod covcb2t2m4 {
    use super::covcb2t2m2f::Case;
    use super::covcb2t2m3::{HIZ_BASE, HIZ_WORD, asked, color_case, hiz_regs, storage_on_colour};
    use super::*;
    use crate::gpu::native_frame::bindless::{Purpose, ViewInfo, note_view};
    use seam::FeedbackAsk::{Ready, Remake, Unavailable};

    const LOOP_LAYOUT: vk::ImageLayout = vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;

    /// The device reports a loop without `unifiedImageLayouts` (`optimal`) or with it.
    fn caps(optimal: bool) -> Capabilities {
        Capabilities { attachment_feedback_loop: true, feedback_loop_optimal: optimal, ..Default::default() }
    }

    /// Row FBL-OPTIMAL-COLOUR (Vulkan, Render Pass: "The corresponding attachment is in the VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT layout"): the same
    /// cell on a device without `unifiedImageLayouts`: the attachment and the sampled view are in the loop layout, no structure is asked for (the pass says so:
    /// `loop_optimal`), the image's one use is the attachment's, the colour mask of the draw is set, the key purpose is the loop's own.
    #[test]
    fn covcb2t2m4_colour_same_cell_layout_route() {
        let mut c = color_case(800, true, &[Ready]);
        c.optimal = true;
        let (verdict, log, passes) = c.run();
        let word = c.word();
        assert_eq!(verdict, Verdict::Done, "{log:?}");
        assert!(passes[0].feedback[0] && passes[0].general[0] && passes[0].loop_optimal && !passes[0].depth_feedback, "{log:?}");
        assert!(log.contains(&format!("loop image {word}")) && log.contains(&format!("use image {word} Color")), "{log:?}");
        assert!(!log.contains(&format!("shared image {word}")) && !log.contains(&format!("use image {word} Read")), "{log:?}");
        let desc = log.iter().find(|l| l.starts_with("desc")).unwrap();
        assert!(desc.contains("layout: ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT"), "{desc}");
        assert!(log.iter().any(|l| l.starts_with("feedback_mask") && l.contains("COLOR")), "{log:?}");
        // The remake of an image without the usage: the same two answers as the GENERAL route (the draw is prepared again).
        let mut c = color_case(801, true, &[Remake, Ready]);
        c.optimal = true;
        let (verdict, log, passes) = c.run();
        assert_eq!((verdict, asked(&log), passes.len()), (Verdict::Done, 2, 1), "{log:?}");
        let mut c = color_case(802, true, &[Remake, Remake]);
        c.optimal = true;
        assert_eq!(c.run().0, Verdict::Skip(refusal::FEEDBACK_REMAKE));
    }

    /// Must change nothing: with `unifiedImageLayouts` the same draw is in GENERAL with the structure's route (the pass says `loop_optimal` false); another cell of the
    /// image on the layout route is a disjoint read, GENERAL and not the loop layout, with no store question and no mask bit.
    #[test]
    fn covcb2t2m4_unified_route_and_disjoint_cells_unchanged() {
        let (verdict, log, passes) = color_case(803, true, &[Ready]).run();
        assert_eq!(verdict, Verdict::Done, "{log:?}");
        assert!(!passes[0].loop_optimal && passes[0].feedback[0], "{log:?}");
        assert!(log.iter().find(|l| l.starts_with("desc")).unwrap().contains("layout: GENERAL"), "{log:?}");
        let mut beside = Case::new(804, 1, (0, 0));
        beside.loop_on = true;
        beside.optimal = true;
        beside.ask = vec![Ready];
        let (verdict, log, passes) = beside.run();
        assert_eq!(verdict, Verdict::Done, "{log:?}");
        assert_eq!((passes[0].general[0], passes[0].feedback[0]), (true, false), "{log:?}");
        assert!(log.contains(&format!("shared image {}", beside.word())) && !log.iter().any(|l| l.starts_with("loop image")), "{log:?}");
        assert!(log.iter().find(|l| l.starts_with("desc")).unwrap().contains("layout: GENERAL"), "{log:?}");
        assert_eq!(asked(&log), 0, "{log:?}");
    }

    /// Row FBL-OPTIMAL-STORAGE: the loop layout allows only "read-only access in a shader as a sampled image, combined image/sampler, or input attachment"
    /// (Vulkan, Image Layouts), so on the layout route a storage view on the attachment's cell has no PC way and keeps `storage_image_aliased`, the store not asked;
    /// a storage view on another level is GENERAL beside the attachment, as before.
    #[test]
    fn covcb2t2m4_storage_on_the_loop_cell_is_refused_on_the_layout_route() {
        let (verdict, log, _) = storage_on_colour(810, (0, 1), true, true, &[Ready]);
        assert_eq!(verdict, Verdict::Skip(refusal::STORAGE_IMAGE_ALIASED), "{log:?}");
        assert_eq!(asked(&log), 0, "{log:?}");
        let (verdict, log, passes) = storage_on_colour(811, (1, 1), true, true, &[Ready]);
        assert_eq!(verdict, Verdict::Done, "{log:?}");
        assert!(passes[0].general[0] && !passes[0].feedback[0], "{log:?}");
        // (And on the unified route the meeting storage view is the loop, as in covcb2t2m3.)
        let (verdict, _, passes) = storage_on_colour(812, (0, 1), true, false, &[Ready]);
        assert_eq!((verdict, passes[0].feedback[0]), (Verdict::Done, true));
    }

    /// A draw of the depth target `HIZ_WORD` (levels `view`: the attachment's, `sampled`: the texture's) on a device `caps`, the store answering `ask`.
    fn hiz_loop_draw(n: u64, sampled_level: u32, write: bool, caps: Option<Capabilities>, ask: &[seam::FeedbackAsk]) -> (Verdict, Vec<String>, Vec<PassViews>) {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut r = rig();
        if let Some(c) = caps {
            r.msaa.set(Some(c));
        }
        r.imgs.feedback = ask.to_vec();
        r.imgs.depth_words.push(HIZ_WORD);
        script_textured(&mut r, HIZ_WORD, 0x10_0100);
        let tex_view = 0xD100_0000 + n;
        r.imgs.views.push(((HIZ_WORD, 0), tex_view));
        let depth = |levels| ViewInfo { image: vk::Image::from_raw(u64::from(HIZ_WORD)), base: HIZ_BASE, levels, layers: (0, 1), aspect: vk::ImageAspectFlags::DEPTH.as_raw(), volume: false };
        note_view(vk::ImageView::from_raw(tex_view), depth((sampled_level, 1)));
        note_view(vk::ImageView::from_raw(u64::from(HIZ_WORD)), depth((1, 1)));
        let v = r.auto(&hiz_regs(write));
        r.close();
        let passes = r.passes.borrow().clone();
        (v, r.take(), passes)
    }

    /// Row DEPTH-SAME-CELL (Vulkan, Render Pass: a feedback loop attachment may be a depth-stencil attachment, enabled by `vkCmdSetAttachmentFeedbackLoopEnableEXT`
    /// with the aspect, and by VkAttachmentFeedbackLoopInfoEXT in GENERAL): the plane the draw writes is read on the cell the attachment renders into: no pre-draw
    /// copy, the depth image in GENERAL for the instance with the loop on its attachment, the descriptor a plain GENERAL one, the depth bit in the mask.
    #[test]
    fn covcb2t2m4_depth_same_cell_runs_the_feedback_loop() {
        let (verdict, log, passes) = hiz_loop_draw(900, 1, true, Some(caps(false)), &[Ready]);
        assert_eq!(verdict, Verdict::Done, "{log:#?}");
        let id = u64::from(HIZ_WORD);
        assert_eq!((count(&log, "pre_draw_copy"), asked(&log)), (0, 1), "{log:#?}");
        assert!(log.contains(&format!("depth general image {id}")), "{log:#?}");
        assert!(passes[0].depth_feedback && !passes[0].loop_optimal && passes[0].depth_form == DepthForm::General, "{log:#?}");
        assert!(log.iter().any(|l| l.starts_with("begin") && l.ends_with(" general")), "{log:#?}");
        let desc = log.iter().find(|l| l.starts_with("desc ")).unwrap();
        assert!(desc.contains("layout: GENERAL") && !desc.contains("DepthRead"), "{desc}");
        assert!(log.contains(&format!("use image {id} Depth {{ write: true }}")) && !log.contains(&format!("use image {id} Read")), "{log:#?}");
        assert!(log.iter().any(|l| l.starts_with("feedback_mask") && l.contains("DEPTH") && !l.contains("COLOR")), "{log:#?}");
    }

    /// The same on a device without `unifiedImageLayouts`: the depth image is held in the loop layout (`DepthForm::LoopOptimal`), the descriptor names it, and the
    /// pass says it is the layout that enables the loop.
    #[test]
    fn covcb2t2m4_depth_same_cell_layout_route() {
        let (verdict, log, passes) = hiz_loop_draw(901, 1, true, Some(caps(true)), &[Ready]);
        assert_eq!(verdict, Verdict::Done, "{log:#?}");
        let id = u64::from(HIZ_WORD);
        assert_eq!(count(&log, "pre_draw_copy"), 0, "{log:#?}");
        assert!(log.contains(&format!("depth loop image {id}")) && !log.iter().any(|l| l.starts_with("depth general")), "{log:#?}");
        assert!(passes[0].depth_feedback && passes[0].loop_optimal && passes[0].depth_form == DepthForm::LoopOptimal, "{log:#?}");
        assert!(log.iter().any(|l| l.starts_with("begin") && l.ends_with(" loop_optimal")), "{log:#?}");
        let desc = log.iter().find(|l| l.starts_with("desc ")).unwrap();
        assert!(desc.contains("layout: ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT") && !desc.contains("DepthRead"), "{desc}");
        assert!(log.iter().any(|l| l.starts_with("feedback_mask") && l.contains("DEPTH")), "{log:#?}");
    }

    /// The store's answers for the depth image: `Unavailable` (the shape has no usage, a multisampled image, a device that does not list it) keeps the copy route
    /// with no mask bit; `Remake` prepares the draw again and a second `Remake` is `texture_is_target:feedback_remake`; a device without the loop never asks.
    #[test]
    fn covcb2t2m4_depth_same_cell_store_answers() {
        let (verdict, log, passes) = hiz_loop_draw(902, 1, true, Some(caps(false)), &[Unavailable]);
        assert_eq!(verdict, Verdict::Done, "{log:#?}");
        assert_eq!((count(&log, "pre_draw_copy"), asked(&log)), (1, 1), "{log:#?}");
        assert!(!passes[0].depth_feedback && !log.iter().any(|l| l.starts_with("feedback_mask") && l.contains("DEPTH")), "{log:#?}");
        let (verdict, log, passes) = hiz_loop_draw(903, 1, true, Some(caps(false)), &[Remake, Ready]);
        assert_eq!((verdict, asked(&log), passes.len(), passes[0].depth_feedback), (Verdict::Done, 2, 1, true), "{log:#?}");
        let (verdict, log, passes) = hiz_loop_draw(904, 1, true, Some(caps(false)), &[Remake, Remake]);
        assert_eq!((verdict, passes.len()), (Verdict::Skip(refusal::FEEDBACK_REMAKE), 0), "{log:#?}");
        let (verdict, log, _) = hiz_loop_draw(905, 1, true, None, &[Ready]);
        assert_eq!((verdict, count(&log, "pre_draw_copy"), asked(&log)), (Verdict::Done, 1, 0), "{log:#?}");
    }

    /// Must change nothing: a plane on another level is the GENERAL form with no loop (the store is not asked, no mask bit); a plane the draw does not write is
    /// read read-only; on either device.
    #[test]
    fn covcb2t2m4_depth_other_level_and_unwritten_plane_unchanged() {
        for optimal in [false, true] {
            let (verdict, log, passes) = hiz_loop_draw(906, 0, true, Some(caps(optimal)), &[Ready]);
            assert_eq!(verdict, Verdict::Done, "{log:#?}");
            assert_eq!((asked(&log), count(&log, "pre_draw_copy")), (0, 0), "{log:#?}");
            assert!(!passes[0].depth_feedback && passes[0].depth_form == DepthForm::General, "{log:#?}");
            assert!(!log.iter().any(|l| l.starts_with("feedback_mask") && l.contains("DEPTH")), "{log:#?}");
            let (verdict, log, passes) = hiz_loop_draw(907, 1, false, Some(caps(optimal)), &[Ready]);
            assert_eq!(verdict, Verdict::Done, "{log:#?}");
            assert_eq!((asked(&log), count(&log, "pre_draw_copy")), (0, 0), "{log:#?}");
            assert_eq!(passes[0].depth_form, DepthForm::ReadOnly, "{log:#?}");
        }
    }

    /// The stencil plane of the attachment's image read while the draw writes stencil: the stencil bit of the mask, and the depth bit when the depth plane is the
    /// one read; a T# that is neither plane (no plane answer from the store) keeps `texture_is_target:depth_written` and the store is not asked.
    #[test]
    fn covcb2t2m4_depth_plane_masks_and_a_view_of_both_aspects() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        for (sample_depth, regs, bit) in [
            (true, regs_with_depth(0x10d0980000, 2 | 4 | (3 << 4), false), "DEPTH"),
            (false, regs_stencil_masks(0x80, 0x80), "STENCIL"),
        ] {
            let mut r = rig();
            r.msaa.set(Some(caps(false)));
            r.imgs.feedback = vec![Ready];
            if sample_depth {
                r.imgs.depth_words.push(DEPTH_WORD);
            } else {
                r.imgs.stencil_words.push(DEPTH_WORD);
            }
            script_textured(&mut r, DEPTH_WORD, 0x10_0100);
            assert_eq!(r.auto(&regs), Verdict::Done);
            r.close();
            let log = r.take();
            assert_eq!(count(&log, "pre_draw_copy"), 0, "{bit}: {log:#?}");
            let mask = log.iter().find(|l| l.starts_with("feedback_mask")).unwrap_or_else(|| panic!("{bit}: {log:#?}"));
            assert!(mask.contains(bit) && !mask.contains(if sample_depth { "STENCIL" } else { "DEPTH" }) && !mask.contains("COLOR"), "{bit}: {mask}");
        }
        let mut r = rig();
        r.msaa.set(Some(caps(false)));
        r.imgs.feedback = vec![Ready];
        script_textured(&mut r, DEPTH_WORD, 0x10_0100);
        let verdict = r.auto(&regs_with_depth(0x10d0980000, 2 | 4 | (3 << 4), false));
        r.close();
        assert_eq!(verdict, Verdict::Skip(refusal::TEXTURE_IS_TARGET_DEPTH_WRITTEN));
        assert_eq!(asked(&r.take()), 0);
    }

    /// The pure eligibility of the depth loop, every value of what it reads: only one plane (DEPTH or STENCIL, never both nor none), one sample, no clear
    /// pending, the plane written.
    #[test]
    fn covcb2t2m4_depth_loop_shape_every_value() {
        let (d, s) = (vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::STENCIL);
        for aspect in [d, s, d | s, vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::empty()] {
            for samples in [1u32, 2, 4, 8] {
                for clear in [false, true] {
                    for written in [false, true] {
                        let expect = (aspect == d || aspect == s) && samples == 1 && !clear && written;
                        assert_eq!(depth_loop_shape(aspect, samples, clear, written), expect, "{aspect:?} x{samples} clear {clear} written {written}");
                    }
                }
            }
        }
    }

    /// The descriptor layout and key purpose of a sampled view: not shared, the read-only ones as ever; held in GENERAL, `Sampled`; held in the loop layout, its
    /// own purpose, with an array and an sRGB form each (one key names one layout).
    #[test]
    fn covcb2t2m4_sampled_layout_and_loop_purposes() {
        let g = Some(vk::ImageLayout::GENERAL);
        let l = Some(LOOP_LAYOUT);
        assert_eq!(sampled_layout(false, None), (vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, Purpose::SampledReadOnly));
        assert_eq!(sampled_layout(true, None), (vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL, Purpose::DepthRead));
        for depth in [false, true] {
            assert_eq!(sampled_layout(depth, g), (vk::ImageLayout::GENERAL, Purpose::Sampled));
            assert_eq!(sampled_layout(depth, l), (LOOP_LAYOUT, Purpose::SampledLoop));
        }
        assert_eq!(Purpose::SampledLoop.array_of(), Purpose::SampledLoopArray);
        assert_eq!(Purpose::SampledLoop.srgb_of(), Purpose::SampledLoopSrgb);
        assert_eq!(Purpose::SampledLoop.array_of().srgb_of(), Purpose::SampledLoopArraySrgb);
        let all = [Purpose::Sampled, Purpose::SampledReadOnly, Purpose::DepthRead, Purpose::SampledLoop, Purpose::SampledLoopArray, Purpose::SampledLoopSrgb, Purpose::SampledLoopArraySrgb];
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                assert_ne!(*a as u32, *b as u32);
            }
        }
    }

    /// The rendering info of a pass (`pass_attachments`): the GENERAL route chains the feedback structure on a fed-back colour slot and on both depth and stencil infos
    /// of a fed-back depth attachment, in GENERAL; the layout route chains nothing (VUID-VkAttachmentFeedbackLoopInfoEXT-unifiedImageLayouts-10782) and names the loop
    /// layout; a slot that is not fed back, in either route, has no chain and the layout it always had.
    #[test]
    fn covcb2t2m4_pass_attachments_layouts_and_chains() {
        let colors = vec![Some((vk::ImageView::from_raw(1), ColorLoad::Load)), Some((vk::ImageView::from_raw(2), ColorLoad::Load)), None];
        let on = targets::AttachmentFeedbackLoopInfo::ENABLED;
        let marker: *const targets::AttachmentFeedbackLoopInfo = &on;
        let views = |optimal: bool, depth_feedback: bool, form: DepthForm| PassViews {
            area: (0, 0, 4, 4), layers: 1, colors: colors.clone(), general: [true, true, false, false, false, false, false, false],
            feedback: [true, false, false, false, false, false, false, false], depth_feedback, loop_optimal: optimal, resolves: Vec::new(),
            depth: Some((vk::ImageView::from_raw(9), true, true)), depth_load: DepthLoad::default(), depth_form: form, vrs: None,
        };
        // GENERAL route.
        let (c, d) = pass_attachments(&views(false, true, DepthForm::General), marker);
        assert_eq!((c[0].image_layout, c[0].p_next.cast::<targets::AttachmentFeedbackLoopInfo>()), (vk::ImageLayout::GENERAL, marker));
        assert_eq!((c[1].image_layout, c[1].p_next.is_null()), (vk::ImageLayout::GENERAL, true), "shared, not fed back: no chain");
        assert!(c[2].p_next.is_null());
        let ([depth, stencil], _, _) = d.unwrap();
        assert_eq!((depth.image_layout, stencil.image_layout), (vk::ImageLayout::GENERAL, vk::ImageLayout::GENERAL));
        assert!(depth.p_next.cast::<targets::AttachmentFeedbackLoopInfo>() == marker && stencil.p_next.cast::<targets::AttachmentFeedbackLoopInfo>() == marker);
        // Layout route.
        let (c, d) = pass_attachments(&views(true, true, DepthForm::LoopOptimal), marker);
        assert_eq!((c[0].image_layout, c[0].p_next.is_null()), (LOOP_LAYOUT, true));
        assert_eq!((c[1].image_layout, c[1].p_next.is_null()), (vk::ImageLayout::GENERAL, true), "the other cell's slot stays GENERAL");
        let ([depth, stencil], _, _) = d.unwrap();
        assert_eq!((depth.image_layout, stencil.image_layout), (LOOP_LAYOUT, LOOP_LAYOUT));
        assert!(depth.p_next.is_null() && stencil.p_next.is_null());
        // No loop anywhere: nothing chained, the layouts of before.
        let mut v = views(false, false, DepthForm::Attachment);
        v.feedback = [false; 8];
        let (c, d) = pass_attachments(&v, marker);
        assert!(c.iter().all(|a| a.p_next.is_null()));
        let ([depth, _], _, _) = d.unwrap();
        assert_eq!((depth.image_layout, depth.p_next.is_null()), (vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, true));
    }

    /// The depth forms of the loop: the layout route's form names the loop layout and joins any draw; `rendering_layouts` and `depth_use` agree with it.
    #[test]
    fn covcb2t2m4_loop_depth_form_layouts() {
        assert_eq!(rendering_layouts(DepthForm::LoopOptimal).1, LOOP_LAYOUT);
        assert_eq!(DepthForm::LoopOptimal.layout(), Some(LOOP_LAYOUT));
        assert!(DepthForm::LoopOptimal.admits((true, true)) && DepthForm::LoopOptimal.admits((false, false)));
        assert_eq!(depth_use(DepthForm::LoopOptimal), Use::Depth { write: true });
        assert_eq!(rendering_layouts(DepthForm::General).1, vk::ImageLayout::GENERAL);
    }
}

// ---- ALIAS-07c: the cover proof of a colour draw, live and replay --------------------------------------------------------------------------

/// A pixel stage that exports the constant 1 to slot 0 (`psfillproof::PsExports`).
fn constant_export() -> Arc<crate::gpu::native_frame::psfillproof::PsExports> {
    use crate::gpu::native_frame::psfillproof::{PsExports, SlotExport, Word};
    let mut slots = [None; 8];
    slots[0] = Some(SlotExport { compr: false, en: 0xF, srcs: [Some(Word::Const(1)), None, None, None] });
    Arc::new(PsExports { slots })
}

fn cover_draw(live: bool, partner: bool, vs_cover: Option<StageCover>) -> (Verdict, Vec<Option<bool>>, Vec<&'static str>, u32) {
    let base = 0x10d0980000;
    let mut r = rig();
    r.live = live;
    r.imgs.word_partner = partner;
    let (mut vs, ps, named) = textured(0x1000, 0x10_0100);
    let mut ps = ps.unwrap();
    ps.ps_exports = Some(constant_export());
    if let Some(c) = vs_cover {
        vs.cover = c;
    }
    *r.script.borrow_mut() = Some(Ok((vs, Some(ps))));
    r.store = Store(Ok(program(named, true)));
    let before = COVER_PREPARED.with(|c| c.get());
    let v = r.auto(&regs_with(base));
    let asked = COVER_PREPARED.with(|c| c.get()) - before;
    (v, r.imgs.armed.clone(), r.imgs.cover_why.clone(), asked)
}

#[test]
fn alias07c_live_a_full_screen_triangle_arms_the_word_in_live_and_in_replay() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    for live in [true, false] {
        let (v, armed, why, asked) = cover_draw(live, true, None);
        assert_eq!(v, Verdict::Done, "live {live}");
        assert_eq!(asked, 1, "live {live}: a colour slot with an HTILE partner asks the stages for their cover proof");
        assert_eq!(armed, vec![Some(true)], "live {live}: the big triangle covers the whole target, from the draw's own state");
        assert!(why.is_empty(), "live {live}");
    }
}

#[test]
fn alias07c_live_a_draw_the_proof_cannot_give_is_cover_unproven_with_its_coverproof_name() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    // A vertex program whose position needs a fetch the live path cannot read (`cover_vs_load`) keeps the refusal and names it.
    let (v, armed, why, _) = cover_draw(true, true, Some(StageCover::Vertex(Err(coverproof::name::VS_LOAD))));
    assert_eq!(v, Verdict::Done);
    assert_eq!(armed, vec![None]);
    assert_eq!(why, vec![coverproof::name::VS_LOAD]);
}

#[test]
fn alias07c_live_no_htile_partner_asks_no_cover_and_changes_nothing() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    // Live, no partner: the stages are prepared without the cover proof (the draw is exactly the draw it was), so a colour draw's cover is unproven.
    let (v, armed, _, asked) = cover_draw(true, false, None);
    assert_eq!(v, Verdict::Done);
    assert_eq!(asked, 0, "no partner, no cover proof asked of the stages");
    assert_eq!(armed.len(), 1, "the arm call is still made; the store ignores a target with no partner");
}

// ---------------------------------------------------------------------------------------------
// Depth and stencil copies (covdbs4): DB_RENDER_CONTROL.DEPTH_COPY and STENCIL_COPY through the copy form
// ---------------------------------------------------------------------------------------------

/// The copy form the fake store answers: vertex 77, plane fetch fragment 78, the plane set's layouts 21 and 22.
fn copy_answer(r: &Rig, plane: rdna::kernels::plane_copy::Plane, geometry: Option<u64>) -> super::super::forms::Form {
    // The copy form keeps the stored program's vertex bindings (the copy replaces the pixel stage only).
    let base = r.store.0.clone().expect("the rig's stored program");
    let bind = super::super::issue::seam::CopyBind { layout: vk::PipelineLayout::from_raw(21), set_layout: vk::DescriptorSetLayout::from_raw(22) };
    let mut p = super::super::forms_copy::copy_program(&base, plane, vk::ShaderEXT::from_raw(77), geometry.map(vk::ShaderEXT::from_raw), vk::ShaderEXT::from_raw(78), bind, false);
    super::super::forms::Form::Ready(Arc::new(p))
}

/// The registers of a depth copy: the rig's draw, a one-component float colour slot 0, a depth plane that is neither tested nor written, DEPTH_COPY or
/// STENCIL_COPY (`db`).
fn copy_regs(db: u32) -> Regs {
    let mut regs = regs_with_depth(0x10d0980000, 0, false);
    // COLOR_32, FLOAT: the one-component colour surface the depth copy writes.
    set(&mut regs, 0x28C70, (4 << 2) | (7 << 8) | (1 << 18));
    set(&mut regs, 0x28000, db);
    regs
}

/// A depth copy draw is drawn through the copy form: the form is asked for once with the plane's kernel, its vertex and fragment objects are bound in
/// place of the stored program's, the game's pixel textures are not bound, the plane's view is set 1 of the form's extended layout, and the depth image is
/// held read-only while it is sampled. Must change nothing: the same draw without the copy bit asks for no form, binds the stored program and sets no set 1.
#[test]
fn covdbs4_copy_draw_binds_kernel_and_plane_set() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    use rdna::kernels::plane_copy::{CopyKernel, Plane};
    let run = |db: u32| {
        let mut r = rig();
        script_rect(&mut r);
        ASKED_COPIES.with(|a| a.borrow_mut().clear());
        COPY_ANSWER.with(|a| *a.borrow_mut() = Some(copy_answer(&r, Plane::Depth, None)));
        let regs = copy_regs(db);
        let verdict = r.auto(&regs);
        r.close();
        (verdict, r.take())
    };
    let (verdict, log) = run(0x10 | 4);
    assert_eq!(verdict, Verdict::Done, "{log:#?}");
    let kernel = CopyKernel { plane: Plane::Depth, ms: false, arrayed: false, float32_exact: super::super::images::plane_float32_exact() };
    assert_eq!(ASKED_COPIES.with(|a| a.borrow().clone()), vec![(false, kernel, rdna::translate::PaForm::default(), false)]);
    assert!(log.iter().any(|l| l == "shaders 77 Some(78)"), "{log:#?}");
    assert!(log.iter().any(|l| l.starts_with("plane_view") && l.contains("DEPTH")), "{log:#?}");
    // Set 1 of the extended layout holds the plane's view; the game's pixel textures are not bound.
    assert_eq!(log.iter().filter(|l| l.starts_with("set 22 1 ") && l.contains("DepthRead")).count(), 1, "{log:#?}");
    assert_eq!(log.iter().filter(|l| l.starts_with("desc ")).map(|l| l.matches("Image {").count()).sum::<usize>(), 0, "{log:#?}");
    assert_eq!(count(&log, "draw"), 1, "{log:#?}");
    // Two copy draws of the same plane are one rendering instance and bind the plane each.
    let mut r = rig();
    script_rect(&mut r);
    COPY_ANSWER.with(|a| *a.borrow_mut() = Some(copy_answer(&r, Plane::Depth, None)));
    let regs = copy_regs(0x10 | 4);
    assert_eq!(r.auto(&regs), Verdict::Done);
    assert_eq!(r.auto(&regs), Verdict::Done);
    r.close();
    let log = r.take();
    assert_eq!(count(&log, "draw"), 2, "{log:#?}");
    assert_eq!(log.iter().filter(|l| l.starts_with("set 22 1 ")).count(), 2, "{log:#?}");
    assert_eq!(log.iter().filter(|l| l.starts_with("begin")).count(), 1, "{log:#?}");
    // The stencil copy asks for the stencil kernel.
    let mut r = rig();
    script_rect(&mut r);
    ASKED_COPIES.with(|a| a.borrow_mut().clear());
    COPY_ANSWER.with(|a| *a.borrow_mut() = Some(copy_answer(&r, Plane::Stencil, None)));
    let mut regs = regs_with_depth(0x10d0980000, 0, true);
    set(&mut regs, 0x28C70, (1 << 2) | (4 << 8) | (1 << 18));
    set(&mut regs, 0x28000, 0x10 | 8);
    let verdict = r.auto(&regs);
    let log = r.take();
    assert_eq!(verdict, Verdict::Done, "{log:#?}");
    assert_eq!(ASKED_COPIES.with(|a| a.borrow().clone()), vec![(false, CopyKernel { plane: Plane::Stencil, ms: false, arrayed: false, float32_exact: kernel.float32_exact }, rdna::translate::PaForm::default(), false)]);
    assert!(log.iter().any(|l| l.starts_with("plane_view") && l.contains("STENCIL")), "{log:#?}");
    // A form still being built holds the draw back; one the builder refused names itself. Nothing is drawn.
    for (answer, name) in [(super::super::forms::Form::Pending, "form_pending"), (super::super::forms::Form::Refused("copy_layered_unoffered"), "copy_layered_unoffered")] {
        let mut r = rig();
        script_rect(&mut r);
        COPY_ANSWER.with(|a| *a.borrow_mut() = Some(answer));
        assert_eq!(r.auto(&copy_regs(0x10 | 4)), Verdict::Skip(name));
        assert!(r.take().iter().all(|l| !l.starts_with("draw")));
    }
    // Must change nothing: the same draw without a copy bit (and with the copy parameters set) asks for no form and binds the stored program.
    for db in [0x10u32, 0x10 | 0xF80] {
        ASKED_COPIES.with(|a| a.borrow_mut().clear());
        let (verdict, log) = run(db);
        assert_eq!(verdict, Verdict::Done, "{log:#?}");
        assert!(ASKED_COPIES.with(|a| a.borrow().is_empty()));
        assert!(log.iter().any(|l| l == "shaders 11 Some(12)"), "{log:#?}");
        assert!(!log.iter().any(|l| l.starts_with("plane_view") || l.starts_with("set 22")), "{log:#?}");
    }
}

/// A copy replaces the game's pixel stage, so the stage must have no effect but its colour: the exports and kill of DB_SHADER_CONTROL, alpha to mask, a
/// memory write (or one not shown) and a pixel stage that is not invoked each stop the draw by name; a plain one passes. WhatIf names itself.
#[test]
fn covdbs4_copy_program_effects() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let pair = |_: u64| {
        let (vertex, pixel, _) = textured(0x1000, 0x10_0100);
        StagePair { vertex, pixel, instance: Instance::NoSlot, header: None, slot_check: None, key: None, key_indirect: None, key_rt: None, key_rt_indirect: None, deferred: None, presence: u32::MAX, pixel_off: None, copy: false }
    };
    let regs_of = |shader: u32, db: u32| {
        let mut r = regs_with_depth(0x10d0980000, 0, false);
        set(&mut r, 0x2880C, shader);
        set(&mut r, 0x28000, db);
        r
    };
    // A plain pixel stage passes, takes the stage out of the pair and keeps its hash for the store's key.
    let mut p = pair(0);
    assert_eq!(dbcopy::take_pixel::<false>(&mut p, &regs_of(0, 0x10 | 4)), Ok(()));
    assert!(p.copy && p.pixel.is_none() && p.pixel_off == Some(0xbb));
    // Each effect bit: Z_EXPORT 0, STENCIL_TEST_VAL 1, STENCIL_OP_VAL 2, KILL 6, COVERAGE_TO_MASK 7, MASK_EXPORT 8.
    for bit in [0u32, 1, 2, 6, 7, 8] {
        let mut p = pair(0);
        assert_eq!(dbcopy::take_pixel::<false>(&mut p, &regs_of(1 << bit, 0x10 | 4)), Err(targets::refusal::DB_COPY_PROGRAM_EFFECTS), "DB_SHADER_CONTROL bit {bit}");
        assert!(!p.copy);
    }
    // A memory write, or a program whose writes are not shown.
    for writes in [Some(true), None] {
        let mut p = pair(0);
        p.pixel.as_mut().unwrap().writes_memory = writes;
        assert_eq!(dbcopy::take_pixel::<false>(&mut p, &regs_of(0, 0x10 | 4)), Err(targets::refusal::DB_COPY_PROGRAM_EFFECTS), "{writes:?}");
    }
    // A pixel stage that is not invoked (PS_INVOKE_DISABLE with the plane bound) leaves nothing to write the colour.
    let mut p = pair(0);
    assert_eq!(dbcopy::take_pixel::<false>(&mut p, &regs_of(0, PS_INVOKE_DISABLE | 4)), Err(targets::refusal::DB_COPY_PROGRAM_EFFECTS));
    // WhatIf has no receipt for the copy form.
    let mut p = pair(0);
    assert_eq!(dbcopy::take_pixel::<true>(&mut p, &regs_of(0, 0x10 | 4)), Err(targets::refusal::DB_COPY_WHAT_IF));
    // Must change nothing: a draw with no copy bit keeps its pixel stage whatever its program does, WhatIf included.
    for shader in [0u32, 1, 1 << 6, 0x1C7] {
        for what_if in [false, true] {
            let mut p = pair(0);
            let r = regs_of(shader, 0x10 | 0xF80);
            let done = if what_if { dbcopy::take_pixel::<true>(&mut p, &r) } else { dbcopy::take_pixel::<false>(&mut p, &r) };
            assert_eq!(done, Ok(()));
            assert!(!p.copy && p.pixel.is_some() && p.pixel_off.is_none());
        }
    }
}

/// covdbs4c: the game's own export is what the copy replaces. The game's pixel stage must write colour slot 0 (its export mask and SPI_SHADER_COL_FORMAT's
/// nibble 0) and no other written slot, as radeonsi's copy program exports MRT0 alone; a draw with no pixel program has no export at all. Each is
/// `db_copy_target`. Must change nothing: slot 0 alone passes, and a second export whose format nibble is 0 is no written slot.
#[test]
fn covdbs4_copy_game_export() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let pair = |mrt_mask: u32| {
        let (vertex, mut pixel, _) = textured(0x1000, 0x10_0100);
        pixel.as_mut().unwrap().mrt_mask = mrt_mask;
        StagePair { vertex, pixel, instance: Instance::NoSlot, header: None, slot_check: None, key: None, key_indirect: None, key_rt: None, key_rt_indirect: None, deferred: None, presence: u32::MAX, pixel_off: None, copy: false }
    };
    let regs_of = |col_format: u32| {
        let mut r = regs_with_depth(0x10d0980000, 0, false);
        // Every slot's channels are enabled (CB_TARGET_MASK and CB_SHADER_MASK), so the export mask and the format nibbles alone say which slots the game writes.
        set(&mut r, 0x28238, 0xFFFF_FFFF);
        set(&mut r, 0x2823C, 0xFFFF_FFFF);
        set(&mut r, 0x28714, col_format);
        set(&mut r, 0x28000, 0x10 | 4);
        r
    };
    let target = Err(targets::refusal::DB_COPY_TARGET);
    // Slot 0 alone.
    let mut p = pair(0b1);
    assert_eq!(dbcopy::take_pixel::<false>(&mut p, &regs_of(0x4)), Ok(()));
    assert!(p.copy);
    // The game exports slot 1 only, or slots 0 and 1 with both formats set: the copy would write a slot the game does not, or leave one the game writes.
    for (mask, col) in [(0b10, 0x40u32), (0b10, 0x44), (0b11, 0x44), (0b110, 0x444)] {
        let mut p = pair(mask);
        assert_eq!(dbcopy::take_pixel::<false>(&mut p, &regs_of(col)), target, "export mask {mask:#b}, SPI_SHADER_COL_FORMAT {col:#x}");
        assert!(!p.copy);
    }
    // SPI_SHADER_COL_FORMAT's nibble 0 is ZERO: the game exports nothing from slot 0.
    let mut p = pair(0b1);
    assert_eq!(dbcopy::take_pixel::<false>(&mut p, &regs_of(0x0)), target);
    // A second export whose format nibble is ZERO is no written slot: slot 0 alone.
    let mut p = pair(0b11);
    assert_eq!(dbcopy::take_pixel::<false>(&mut p, &regs_of(0x4)), Ok(()));
    // No pixel program at all: no export, no source says the colour block receives the copy.
    let mut p = pair(0b1);
    p.pixel = None;
    assert_eq!(dbcopy::take_pixel::<false>(&mut p, &regs_of(0x4)), target);
    assert!(!p.copy);
    // Must change nothing: no copy bit, any export, any pixel stage.
    for (mask, col, none) in [(0b10u32, 0x40u32, false), (0b11, 0x44, false), (0b1, 0x0, false), (0b1, 0x4, true)] {
        let mut p = pair(mask);
        if none {
            p.pixel = None;
        }
        let mut r = regs_of(col);
        set(&mut r, 0x28000, 0x10 | 0xF80);
        assert_eq!(dbcopy::take_pixel::<false>(&mut p, &r), Ok(()));
        assert!(!p.copy && p.pixel.is_some() != none && p.pixel_off.is_none());
    }
}

/// covdbs4c: a rect-list copy asks the store's copy form with `rect` and the draw's provoking vertex (the rect geometry stage's layer and viewport index); a
/// copy that also needs a generated pixel-stage output (the depth offset of a point or line, POLY_OFFSET_PARA_ENABLE with a depth plane) stops by name before any
/// form is asked (`db_copy_pixel_output`). Must change nothing: the same point draw with no offset words asks the plain form.
#[test]
fn covdbs4_copy_rect_and_pixel_output() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    use rdna::kernels::plane_copy::{CopyKernel, Plane};
    use rdna::translate::PaForm;
    let kernel = CopyKernel { plane: Plane::Depth, ms: false, arrayed: false, float32_exact: super::super::images::plane_float32_exact() };
    let run = |setup: &dyn Fn(&mut Regs)| {
        let mut r = rig();
        script_rect(&mut r);
        // The geometry stage (the rect form) and the last provoking vertex (the device states `provoking_last` offers).
        r.msaa.set(Some(Capabilities { geometry_shader: true, provoking_last: true, ..Default::default() }));
        ASKED_COPIES.with(|a| a.borrow_mut().clear());
        COPY_ANSWER.with(|a| *a.borrow_mut() = Some(copy_answer(&r, Plane::Depth, Some(88))));
        let mut regs = copy_regs(0x10 | 4);
        setup(&mut regs);
        let verdict = r.auto(&regs);
        (verdict, ASKED_COPIES.with(|a| a.borrow().clone()), r.take())
    };
    // A rect list (type 17, and type 7), the first provoking vertex and the last.
    for ty in [17u32, 7] {
        for last in [false, true] {
            let (verdict, asked, log) = run(&|regs| {
                regs.set(Space::Uc, 0x242, ty);
                set(regs, 0x28A6C, if ty == 7 { 3 } else { 4 });
                let mode = targets::ctx(regs, 0x28814);
                set(regs, 0x28814, if last { mode | 1 << 19 } else { mode & !(1 << 19) });
            });
            assert_eq!(verdict, Verdict::Done, "type {ty} last {last}: {log:#?}");
            assert_eq!(asked, vec![(true, kernel, PaForm::default(), last)], "type {ty} last {last}");
        }
    }
    // A triangle list is no rect form.
    let (verdict, asked, _) = run(&|_| {});
    assert_eq!(verdict, Verdict::Done);
    assert_eq!(asked, vec![(false, kernel, PaForm::default(), false)]);
    // A point list with the parallel depth offset (a nonzero front scale) and a depth plane: the offset is a pixel-stage output the copy has no form of.
    let points = |offset: bool| move |regs: &mut Regs| {
        regs.set(Space::Uc, 0x242, 1);
        set(regs, 0x28A6C, 0);
        let mode = targets::ctx(regs, 0x28814);
        set(regs, 0x28814, mode | 1 << 13);
        // One pixel (8 by 8 eighths, limits wide): a size of zero is its own refusal.
        set(regs, 0x28A00, 8 | (8 << 16));
        set(regs, 0x28A04, 0xFFFF_0000);
        if offset {
            set(regs, 0x28B80, 1.0f32.to_bits());
        }
    };
    let (verdict, asked, log) = run(&points(true));
    assert_eq!(verdict, Verdict::Skip(targets::refusal::DB_COPY_PIXEL_OUTPUT), "{log:#?}");
    assert!(asked.is_empty());
    // Must change nothing: the offset words zero (the bit alone is no output).
    let (verdict, asked, log) = run(&points(false));
    assert_eq!(verdict, Verdict::Done, "{log:#?}");
    assert_eq!(asked.len(), 1);
}

/// `form_uses` records the dimension a stage's spec declares each plain image as where it is not the T#'s own (`ImageUses::form`) and its two old cases,
/// and the draw keys the T#'s view by the form or, with none, its own (`ImageUses::key_form`; `array_form` alone is the 2D-array key, as the bool was).
/// Where it must change nothing: a resource that is no plain image (a sampler), a stage that agrees with its T# (a cube and a cube array are one case),
/// and a T# of no known type keep the T#'s own key.
#[test]
fn form_uses_records_the_declared_dimension_where_it_is_not_the_t_sharps_own() {
    use rdna::tables::MIMG;
    use crate::gpu::native_frame::issue::seam::ViewForm;
    use tr::ImageDim::*;
    let op = MIMG.iter().find(|(_, x)| x.split('/').next() == Some("image_load")).unwrap().0 as u32;
    // image_load v[4:7], v[8:10], s[0:7] dmask 0xF dim 2D-array; s_endpgm
    let words = [(0x3Cu32 << 26) | (op << 18) | (0xF << 8) | (5 << 3), 8 | (4 << 8), 0xBF81_0000];
    let code = rdna::decode_program(&words).unwrap();
    let plan = rdna::analysis::analyze(&code, 16, 0);
    assert_eq!(plan.resources.len(), 1);
    let tsharp = |ty: u32, depth: u32| {
        let mut t = Tsharp::decode(&[0; 8]);
        (t.ty, t.depth) = (ty, depth);
        Resolved::Image(t)
    };
    // (T# type, its depth, the spec's dimension, the form recorded, the key, array_form, plain_form)
    for (ty, depth, dim, form, key, array, plain) in [
        // The T#'s own dimension: no form; only the old cases speak.
        (9, 0, D2, ViewForm::Unset, ViewForm::Unset, false, true),
        (13, 4, D2Array, ViewForm::Unset, ViewForm::As(D2Array), true, false),
        (8, 0, D1, ViewForm::Unset, ViewForm::Unset, false, false),
        (12, 4, D1Array, ViewForm::Unset, ViewForm::Unset, false, false),
        (10, 4, D3, ViewForm::Unset, ViewForm::Unset, false, false),
        (11, 6, Cube, ViewForm::Unset, ViewForm::Unset, false, false),
        (11, 12, CubeArray, ViewForm::Unset, ViewForm::Unset, false, false),
        (11, 6, CubeArray, ViewForm::Unset, ViewForm::Unset, false, false),
        (14, 0, D2Msaa, ViewForm::Unset, ViewForm::Unset, false, false),
        // Another dimension than the T#'s: the form is the key (a view of its own).
        (9, 0, D2Array, ViewForm::As(D2Array), ViewForm::As(D2Array), true, false),
        (8, 0, D1Array, ViewForm::As(D1Array), ViewForm::As(D1Array), false, false),
        (14, 0, D2MsaaArray, ViewForm::As(D2MsaaArray), ViewForm::As(D2MsaaArray), false, false),
        (13, 4, D2, ViewForm::As(D2), ViewForm::As(D2), false, true),
        (11, 6, D2, ViewForm::As(D2), ViewForm::As(D2), false, true),
        (11, 12, D2Array, ViewForm::As(D2Array), ViewForm::As(D2Array), true, false),
        (13, 12, CubeArray, ViewForm::As(CubeArray), ViewForm::As(CubeArray), false, false),
        (10, 4, D2, ViewForm::As(D2), ViewForm::As(D2), false, true),
        // A T# of no known type has no own dimension to differ from: nothing is recorded.
        (3, 0, D2Array, ViewForm::Unset, ViewForm::As(D2Array), true, false),
    ] {
        let specs = [tr::ResSpec::Image { dim, class: tr::NumClass::Float, depth: false }];
        let uses = form_uses(crate::gpu::native_frame::images::image_uses(&code, &plan), &specs, &plan, &[tsharp(ty, depth)]);
        assert_eq!(uses[0].view_form(), form, "T# type {ty} as {dim:?}");
        assert_eq!((uses[0].array_form, uses[0].plain_form), (array, plain), "T# type {ty} as {dim:?}");
        assert_eq!(uses[0].key_form(), key, "T# type {ty} as {dim:?}");
        assert!(uses[0].fetch, "T# type {ty} as {dim:?}: the use itself is untouched");
    }
    // No spec for the resource, a spec that is no image, or a resource that is no T#: the use stays unrecorded.
    let resources = [tsharp(9, 0)];
    let uses = form_uses(crate::gpu::native_frame::images::image_uses(&code, &plan), &[tr::ResSpec::Sampler], &plan, &resources);
    assert_eq!((uses[0].view_form(), uses[0].array_form, uses[0].plain_form), (ViewForm::Unset, false, false));
    assert_eq!(form_uses(crate::gpu::native_frame::images::image_uses(&code, &plan), &[], &plan, &resources)[0].view_form(), ViewForm::Unset);
    let spec = [tr::ResSpec::Image { dim: D2Array, class: tr::NumClass::Float, depth: false }];
    assert_eq!(form_uses(crate::gpu::native_frame::images::image_uses(&code, &plan), &spec, &plan, &[])[0].view_form(), ViewForm::Unset);
}
