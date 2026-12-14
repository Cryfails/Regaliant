//! L4 (live draws): the draw device of a live engine, and the rendering-instance leaf the gfx queue's recorder shares with it.
//!
//! The replay's `VkDraw` assumes one recorder and one frame: it ends no instance but through the draw lane, and starts its data
//! ring, set pool and resolver over at every frame, when the earlier frame is done. A live engine has neither. Three rules:
//!
//! * **The leaf.** One rendering instance is open at a time, on the gfx queue's open command buffer ([`RenderLeaf`]). Everything that
//!   cannot be recorded inside one ends it first: a batch end (`Spine::set_batch_end`, before the images go to their home layout), a
//!   CP operation and an image or buffer barrier (`live::SpineRecorder`), a dispatch on the gfx queue (`live::LiveDispatch`).
//!   Vulkan: vkCmdDispatch, vkCmdCopyBuffer and the other transfer commands "must be called outside of a render pass instance"
//!   (VUID-vkCmdDispatch-renderpass-10672 and its siblings); vkEndCommandBuffer needs "no active render pass instance"
//!   (VUID-vkEndCommandBuffer-commandBuffer-00060). The draw lane asks [`DrawDevice::rendering_open`] before it joins an instance and
//!   begins a new one when this one was ended.
//! * **Frames in flight.** [`LiveDrawDev`] holds three [`Segment`]s (each its own data ring, set pool and resolver), tagged with the
//!   last gfx batch value that used them. A segment is started over only once the queue's done value has passed its tag: Vulkan
//!   (vkResetDescriptorPool): "All uses of descriptorPool (and its sets) must have completed execution"; a data ring is host memory the
//!   device reads until the batch is done. The rotation happens at a flip, or at a draw's start when the segment is past three quarters
//!   full. It never holds a command buffer. A segment the device has not freed within `gpu_stall` refuses the draw by name.
//! * **The tag** is the batch value a draw call is recorded in (`Timeline::open_value`, one queue lock per draw call and per resolve).

use super::compute::At;
use super::draw::{DescWrite, DrawDevice, VkDraw};
use super::issue::seam::BufRef;
use super::resolve::{self, Job};
use super::submit::Spine;
use super::targets::PassViews;
use crate::gpu::native_pass::direct::device::Capabilities;
use crate::gpu::native_pass::direct::part::EmitState;
use ash::vk::{self, Handle};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Refusal names of live draws.
pub mod name {
    /// The next set of per-frame draw resources is still in use by the device: the draw is refused rather than started over a
    /// ring the device reads (Vulkan, vkResetDescriptorPool: all uses must have completed execution).
    pub const DRAW_RING_FULL: &str = "draw_ring_full";
    /// A draw on a queue that is not the graphics queue: the live draw lane records on the gfx spine only.
    pub const DRAW_NOT_ON_GRAPHICS_QUEUE: &str = "draw_not_on_graphics_queue";
    /// Compute runs on its own queue family: an image one queue family used and another uses next needs an ownership transfer or
    /// concurrent sharing (Vulkan, VkSharingMode: without it the contents are undefined), which the engine's images do not have yet.
    pub const IMAGE_FAMILY_TRANSFER_MISSING: &str = "image_family_transfer_missing";
}

// ---------------------------------------------------------------------------------------------
// The leaf
// ---------------------------------------------------------------------------------------------

/// The one rendering instance of the gfx queue's open command buffer. A raw command-buffer handle (0: none open). Shared by the draw
/// device (which begins and ends instances for the draw lane) and the queue's recorder (which ends one before anything that cannot sit
/// inside it). Every user is the gfx queue's reader thread; the atomics are for the batch-end hook, which runs under the queue's lock.
pub struct RenderLeaf {
    open: AtomicU64,
    end: Box<dyn Fn(vk::CommandBuffer) + Send + Sync>,
    ended: AtomicU64,
    color: parking_lot::Mutex<Option<Arc<super::draw::color_pass::End>>>,
    /// The fault window's rectangles of the open instance (covdbz5) and their layer count: cleared back to the value of a missing page by whoever
    /// ends the instance, before it ends (`close_if`).
    window: parking_lot::Mutex<(Vec<(bool, [u32; 4])>, u32)>,
}

impl RenderLeaf {
    pub fn new(end: Box<dyn Fn(vk::CommandBuffer) + Send + Sync>) -> RenderLeaf {
        RenderLeaf { open: AtomicU64::new(0), end, ended: AtomicU64::new(0), color: parking_lot::Mutex::new(None), window: parking_lot::Mutex::new((Vec::new(), 1)) }
    }

    /// The leaf of the process's device (`vkCmdEndRendering`).
    pub fn vk() -> RenderLeaf {
        RenderLeaf::new(Box::new(|cb| unsafe { crate::gpu::vk::ctx().device.cmd_end_rendering(cb) }))
    }

    /// An instance began in `cb`.
    pub fn begin(&self, cb: vk::CommandBuffer) {
        debug_assert_eq!(self.open.load(Ordering::Relaxed), 0, "a rendering instance began inside another");
        self.open.store(cb.as_raw(), Ordering::Release);
    }

    pub fn is_open(&self, cb: vk::CommandBuffer) -> bool {
        cb != vk::CommandBuffer::null() && self.open.load(Ordering::Acquire) == cb.as_raw()
    }

    /// Ends the instance if it is open in `cb`. True: it was.
    pub fn close_if(&self, cb: vk::CommandBuffer) -> bool {
        if cb != vk::CommandBuffer::null() && self.open.compare_exchange(cb.as_raw(), 0, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            let (window, layers) = std::mem::take(&mut *self.window.lock());
            if !window.is_empty() {
                super::draw::record_fault_clear(cb, &window, layers, 0.0, 0);
            }
            (self.end)(cb);
            if let Some(end) = self.color.lock().take() {
                end.finish();
            }
            self.ended.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        false
    }

    /// The window of the open instance holds `fills` more (cleared back when the instance ends).
    pub fn window_add(&self, fills: &[(bool, [u32; 4])], layers: u32) {
        let mut w = self.window.lock();
        w.0.extend_from_slice(fills);
        w.1 = layers;
    }

    /// `fills` left the window (they were cleared back by the caller).
    pub fn window_remove(&self, fills: &[(bool, [u32; 4])]) {
        self.window.lock().0.retain(|w| !fills.contains(w));
    }

    /// Ends whatever instance is open. True: there was one. (One atomic load when none is.)
    pub fn close(&self) -> bool {
        let raw = self.open.load(Ordering::Acquire);
        raw != 0 && self.close_if(vk::CommandBuffer::from_raw(raw))
    }

    /// Instances ended so far.
    pub fn ended(&self) -> u64 {
        self.ended.load(Ordering::Relaxed)
    }
}

// ---------------------------------------------------------------------------------------------
// The timeline and the segments
// ---------------------------------------------------------------------------------------------

/// What the device needs of the gfx queue's timeline.
pub trait Timeline {
    /// The batch value the open batch signals when it closes: the value a command recorded now completes at.
    fn open_value(&self) -> u64;
    /// The newest batch value the device has finished.
    fn done_value(&self) -> u64;
    /// Submits what the queue holds and waits (at most `gpu_stall`) until `value` is done. False: it was not.
    fn settle(&self, value: u64) -> bool;
}

/// The gfx slot of the process's spine.
pub struct SpineTimeline {
    pub spine: Arc<Spine>,
    pub slot: usize,
}

impl Timeline for SpineTimeline {
    fn open_value(&self) -> u64 {
        self.spine.open_value(self.slot)
    }

    fn done_value(&self) -> u64 {
        self.spine.done_value(self.slot)
    }

    fn settle(&self, value: u64) -> bool {
        // (What the queue holds is submitted first: a value that is only in the open or a closed batch is never done by waiting.)
        if self.spine.flush(self.slot).is_err() {
            return false;
        }
        self.spine.wait_done_at(self.slot, value, self.spine.cfg().gpu_stall, super::flipstats::SITE_DONE_DRAW_RING)
    }
}

/// One set of per-frame draw resources: a draw device with its own data ring, set pool and resolver. `begin_frame` starts it over.
pub trait Segment: DrawDevice {
    /// Whether more than three quarters of a ring this segment fills is used.
    fn pressed(&self) -> bool;
}

impl Segment for VkDraw {
    fn pressed(&self) -> bool {
        self.ring_pressed()
    }
}

/// Segments the device rotates through (frames in flight).
pub const SEGMENTS: usize = 3;

static ROTATIONS: AtomicU64 = AtomicU64::new(0);
static ROTATE_WAITS: AtomicU64 = AtomicU64::new(0);
static RING_FULL: AtomicU64 = AtomicU64::new(0);
/// Vulkan draw calls (vkCmdDraw*) the device recorded: recorded into the open batch, not submitted and not finished.
static CALLS_RECORDED: AtomicU64 = AtomicU64::new(0);
/// Recorded draw calls whose batch the gfx timeline was seen to have passed, at a segment rotation (no wait is added for it).
static CALLS_COMPLETE_SEEN: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// This thread's running count of recorded draw calls: the reader's draw hook takes the difference across one command.
    static THREAD_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Draw calls recorded on this thread so far. A draw command that records geometry raises it (one call, or several for split faces and
/// tessellation chunks); one that is accepted without a call (zero count, empty scissor, inert state, a resolve) leaves it where it was.
pub fn thread_calls_recorded() -> u64 {
    THREAD_CALLS.with(|c| c.get())
}

/// A fake lane's stand-in for one recorded draw call (the hook's classification is tested without a device).
#[cfg(test)]
pub(super) fn note_thread_call_for_test() {
    THREAD_CALLS.with(|c| c.set(c.get() + 1));
}

/// The `NFRAME LIVE` row's draw device part: rotations, rotations that had to wait for the device, draws refused for want of a free segment,
/// the Vulkan draw calls recorded, and those the timeline was seen to have finished (a lower bound: seen only when a segment is reused).
pub fn row() -> String {
    format!(
        "draw_rotations={} draw_rotation_waits={} draw_ring_full={} draw_calls_recorded={} draw_calls_complete_seen={}",
        ROTATIONS.load(Ordering::Relaxed),
        ROTATE_WAITS.load(Ordering::Relaxed),
        RING_FULL.load(Ordering::Relaxed),
        CALLS_RECORDED.load(Ordering::Relaxed),
        CALLS_COMPLETE_SEEN.load(Ordering::Relaxed)
    )
}

/// The live draw device: [`Segment`]s in rotation, the leaf, and the gfx timeline. Every other call goes to the current segment.
pub struct LiveDrawDev<S: Segment> {
    segs: Vec<S>,
    /// The newest gfx batch value that used each segment (0: none).
    tags: Vec<u64>,
    /// Draw calls recorded in each segment since it was started over: they finish with its tag.
    calls: Vec<u64>,
    /// Recorded draw calls this device has seen the timeline pass (tests).
    complete_seen: u64,
    cur: usize,
    leaf: Arc<RenderLeaf>,
    clock: Box<dyn Timeline>,
    /// The flip's rotation did not find the next segment free: it is tried again at the next draw.
    blocked: bool,
}

impl<S: Segment> LiveDrawDev<S> {
    pub fn new(segs: Vec<S>, leaf: Arc<RenderLeaf>, clock: Box<dyn Timeline>) -> LiveDrawDev<S> {
        assert!(segs.len() >= 2, "frames in flight need two segments at least");
        let tags = vec![0; segs.len()];
        let calls = vec![0; segs.len()];
        LiveDrawDev { segs, tags, calls, complete_seen: 0, cur: 0, leaf, clock, blocked: false }
    }

    /// The next segment, started over, once the device has finished its last use. Holds no command buffer.
    fn rotate(&mut self) -> Result<(), &'static str> {
        let next = (self.cur + 1) % self.segs.len();
        let tag = self.tags[next];
        if tag > self.clock.done_value() {
            ROTATE_WAITS.fetch_add(1, Ordering::Relaxed);
            if !self.clock.settle(tag) {
                return Err(name::DRAW_RING_FULL);
            }
        }
        // The segment's last use is done (the done value passed its tag, or the wait that was needed anyway finished): the draw calls
        // recorded in it have finished on the device. Nothing is polled for this.
        let finished = std::mem::take(&mut self.calls[next]);
        self.complete_seen += finished;
        CALLS_COMPLETE_SEEN.fetch_add(finished, Ordering::Relaxed);
        self.cur = next;
        self.tags[next] = 0;
        self.segs[next].begin_frame();
        ROTATIONS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// A call that records a command which reads the current segment: its tag is the batch value the command completes at.
    #[inline]
    fn touch(&mut self) {
        self.tags[self.cur] = self.tags[self.cur].max(self.clock.open_value());
    }

    /// A call that records a Vulkan draw call: `touch`, and the call is counted as recorded (and, later, as finished with its segment).
    #[inline]
    fn drew(&mut self) {
        self.touch();
        self.calls[self.cur] += 1;
        CALLS_RECORDED.fetch_add(1, Ordering::Relaxed);
        THREAD_CALLS.with(|c| c.set(c.get() + 1));
    }

    /// Draw calls recorded in any segment that the timeline has not been seen to pass (tests).
    #[cfg(test)]
    pub fn calls_pending(&self) -> u64 {
        self.calls.iter().sum()
    }

    /// Draw calls this device has seen finish (tests).
    #[allow(dead_code)]
    pub fn calls_complete_seen(&self) -> u64 {
        self.complete_seen
    }

    #[inline]
    fn seg(&mut self) -> &mut S {
        &mut self.segs[self.cur]
    }

    #[inline]
    fn segr(&self) -> &S {
        &self.segs[self.cur]
    }

    /// The current segment's index (tests).
    pub fn current(&self) -> usize {
        self.cur
    }

    /// The tag of segment `i` (tests).
    pub fn tag(&self, i: usize) -> u64 {
        self.tags[i]
    }
}

#[cfg(test)]
pub(super) fn draw_witness_with_busy_segment(segs: Vec<VkDraw>, timeline: SpineTimeline, words: usize) -> LiveDrawDev<VkDraw> {
    let mut dev = LiveDrawDev::new(segs, Arc::new(RenderLeaf::vk()), Box::new(timeline));
    // The open graphics batch still owns segment 0. Segment 1 is already
    // pressed when the next draw tries to rotate back into segment 0.
    dev.touch();
    dev.flipped();
    // Rotation resets its selected segment. Fill the ring in that segment.
    dev.seg().reserve(words, 16).unwrap();
    assert!(dev.segr().pressed());
    assert_eq!(dev.current(), 1);
    dev
}

impl<S: Segment> DrawDevice for LiveDrawDev<S> {
    fn caps(&self) -> Capabilities {
        self.segr().caps()
    }
    fn max_framebuffer(&self) -> (u32, u32) {
        self.segr().max_framebuffer()
    }
    fn min_storage_alignment(&self) -> u64 {
        self.segr().min_storage_alignment()
    }
    fn null_storage(&self) -> bool {
        self.segr().null_storage()
    }
    fn max_storage_range(&self) -> u64 {
        self.segr().max_storage_range()
    }
    fn min_uniform_alignment(&self) -> u64 {
        self.segr().min_uniform_alignment()
    }
    fn upload(&mut self, words: &[u32], align: u64) -> Result<BufRef, &'static str> {
        self.seg().upload(words, align)
    }
    fn upload_resolved(&mut self, cb: vk::CommandBuffer, words: &[u32], align: u64) -> Result<BufRef, &'static str> {
        self.seg().upload_resolved(cb, words, align)
    }
    fn resolve_joins(&self, cb: vk::CommandBuffer, stamp: resolve::Stamp, jobs: usize, ring: u64, runs: &super::issue::arena::DeviceRuns, uses: bool) -> bool {
        self.segr().resolve_joins(cb, stamp, jobs, ring, runs, uses)
    }
    fn resolve_loads(&mut self, cb: vk::CommandBuffer, jobs: &[Job], stamp: resolve::Stamp, at: &At, ring: u64, runs: &super::issue::arena::DeviceRuns, uses: bool) -> Result<bool, &'static str> {
        self.touch();
        self.seg().resolve_loads(cb, jobs, stamp, at, ring, runs, uses)
    }
    fn address_of(&mut self, buffer: vk::Buffer) -> Result<u64, &'static str> {
        self.seg().address_of(buffer)
    }
    fn set_vertex_input(&mut self, cb: vk::CommandBuffer, input: &super::vtxin::VertexInput) -> Result<(), &'static str> {
        self.seg().set_vertex_input(cb, input)
    }
    fn fmt_limits(&self) -> super::fmtbuf::Limits {
        self.segr().fmt_limits()
    }
    fn buffer_format_supports(&self, format: vk::Format, features: vk::FormatFeatureFlags) -> bool {
        self.segr().buffer_format_supports(format, features)
    }
    fn zero_page(&mut self) -> Result<u64, &'static str> {
        self.seg().zero_page()
    }
    fn null_descriptors(&self) -> bool {
        self.segr().null_descriptors()
    }
    fn begin_rendering(&mut self, cb: vk::CommandBuffer, views: &PassViews) {
        self.leaf.begin(cb);
        self.seg().begin_rendering(cb, views);
    }
    fn end_rendering(&mut self, cb: vk::CommandBuffer) {
        // (The leaf ends it, once: the instance may have been ended already by a batch end, a CP operation or a barrier.)
        self.leaf.close_if(cb);
    }
    fn begin_tracked_rendering(&mut self, cb: vk::CommandBuffer, views: &PassViews, end: Option<&Arc<super::draw::color_pass::End>>) {
        if let Some(end) = end {
            *self.leaf.color.lock() = Some(end.clone());
        }
        self.begin_rendering(cb, views);
    }
    fn end_tracked_rendering(&mut self, cb: vk::CommandBuffer, _end: Option<&Arc<super::draw::color_pass::End>>) {
        self.end_rendering(cb);
    }
    fn fault_window_fill(&mut self, cb: vk::CommandBuffer, fills: &[(bool, [u32; 4])], layers: u32) {
        super::draw::record_fault_clear(cb, fills, layers, 1.0, 0xFF);
        self.leaf.window_add(fills, layers);
    }
    fn fault_window_restore(&mut self, cb: vk::CommandBuffer, fills: &[(bool, [u32; 4])], layers: u32) {
        super::draw::record_fault_clear(cb, fills, layers, 0.0, 0);
        self.leaf.window_remove(fills);
    }
    fn ds_copy(&mut self, cb: vk::CommandBuffer, src: vk::Image, dst: vk::Image, copies: &[super::draw::DsCopy]) {
        super::draw::record_ds_copy(cb, src, dst, copies);
    }
    fn fault_clear_values(&mut self, cb: vk::CommandBuffer, stencil: bool, depth: f32, stencil_value: u32, rects: &[(u32, [u32; 4])]) {
        super::draw::record_fault_values(cb, stencil, depth, stencil_value, rects);
    }
    fn rendering_open(&self, cb: vk::CommandBuffer) -> bool {
        self.leaf.is_open(cb)
    }
    fn draw_start(&mut self) -> Result<(), &'static str> {
        if self.blocked && self.rotate().is_ok() {
            self.blocked = false;
        }
        if self.segr().pressed() {
            self.rotate().inspect_err(|_| {
                RING_FULL.fetch_add(1, Ordering::Relaxed);
            })?;
            self.blocked = false;
        }
        Ok(())
    }
    fn leaf(&self) -> Option<Arc<RenderLeaf>> {
        Some(self.leaf.clone())
    }
    fn flipped(&mut self) {
        // A flip: the next frame's segment. Not free yet: tried again at the next draw (the current one goes on while it has room).
        self.blocked = self.rotate().is_err();
    }
    fn set_state(&mut self, cb: vk::CommandBuffer, old: Option<&EmitState>, new: &EmitState) {
        self.seg().set_state(cb, old, new)
    }
    fn bind_shaders(&mut self, cb: vk::CommandBuffer, vertex: vk::ShaderEXT, pixel: Option<vk::ShaderEXT>, geometry: vk::ShaderEXT) {
        self.seg().bind_shaders(cb, vertex, pixel, geometry)
    }
    fn bind_mesh_shaders(&mut self, cb: vk::CommandBuffer, mesh: vk::ShaderEXT, pixel: Option<vk::ShaderEXT>) {
        self.seg().bind_mesh_shaders(cb, mesh, pixel)
    }
    fn draw_mesh(&mut self, cb: vk::CommandBuffer, groups: u32, instances: u32) {
        // Like indexed and direct draws, a mesh launch consumes its segment.
        // Device creation drops the mesh capability without a usable entry point.
        self.drew();
        self.seg().draw_mesh(cb, groups, instances)
    }
    fn tess_rings(&mut self) -> Result<u64, &'static str> {
        self.seg().tess_rings()
    }
    fn tess_object(&mut self, kind: super::draw::tess::ObjectKind, words: &[u32], wave64: bool) -> Result<vk::ShaderEXT, &'static str> {
        self.seg().tess_object(kind, words, wave64)
    }
    fn bind_tess_shaders(&mut self, cb: vk::CommandBuffer, vertex: vk::ShaderEXT, pixel: Option<vk::ShaderEXT>, control: vk::ShaderEXT, evaluation: vk::ShaderEXT) {
        self.seg().bind_tess_shaders(cb, vertex, pixel, control, evaluation)
    }
    fn tess_state(&mut self, cb: vk::CommandBuffer) {
        self.seg().tess_state(cb)
    }
    fn hull_dispatch(&mut self, cb: vk::CommandBuffer, shader: vk::ShaderEXT, layout: vk::PipelineLayout, groups: u32) {
        self.touch();
        self.seg().hull_dispatch(cb, shader, layout, groups)
    }
    fn tess_barrier(&mut self, cb: vk::CommandBuffer, barrier: super::draw::tess::Barrier) {
        self.seg().tess_barrier(cb, barrier)
    }
    fn push_descriptors(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, writes: &[DescWrite]) {
        self.seg().push_descriptors(cb, layout, writes)
    }
    fn bind_set(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, set_layout: vk::DescriptorSetLayout, at: u32, writes: &[DescWrite]) -> Result<(), &'static str> {
        self.seg().bind_set(cb, layout, set_layout, at, writes)
    }
    fn push_sgpr_bases(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, bases: [u32; 2]) {
        self.seg().push_sgpr_bases(cb, layout, bases)
    }
    fn bind_bindless_set(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout) {
        self.seg().bind_bindless_set(cb, layout)
    }
    fn push_descriptors_bindless(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, writes: &[DescWrite]) {
        self.seg().push_descriptors_bindless(cb, layout, writes)
    }
    #[allow(clippy::too_many_arguments)]
    fn push_bindless_constants(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, bases: [u32; 2], seq: u32, queue: u32, ring: u64, gate: u64, sgpr: [u64; 2]) {
        self.seg().push_bindless_constants(cb, layout, bases, seq, queue, ring, gate, sgpr)
    }
    fn draw(&mut self, cb: vk::CommandBuffer, vertices: u32, instances: u32) {
        self.drew();
        self.seg().draw(cb, vertices, instances)
    }
    fn draw_first(&mut self, cb: vk::CommandBuffer, vertices: u32, instances: u32, first_instance: u32) {
        self.drew();
        self.seg().draw_first(cb, vertices, instances, first_instance)
    }
    fn draw_offset(&mut self, cb: vk::CommandBuffer, indexed: bool, count: u32, instances: u32, first_instance: u32, vertex_offset: i32) {
        self.drew();
        self.seg().draw_offset(cb, indexed, count, instances, first_instance, vertex_offset)
    }
    fn sized_index_binding(&self) -> bool {
        self.segr().sized_index_binding()
    }
    fn bind_index(&mut self, cb: vk::CommandBuffer, range: BufRef, ty: vk::IndexType) {
        self.seg().bind_index(cb, range, ty)
    }
    fn draw_indexed(&mut self, cb: vk::CommandBuffer, count: u32, instances: u32) {
        self.drew();
        self.seg().draw_indexed(cb, count, instances)
    }
    fn draw_indexed_first(&mut self, cb: vk::CommandBuffer, count: u32, instances: u32, first_instance: u32) {
        self.drew();
        self.seg().draw_indexed_first(cb, count, instances, first_instance)
    }
    fn set_attachment_locations(&mut self, cb: vk::CommandBuffer, locations: &[u32]) {
        self.seg().set_attachment_locations(cb, locations)
    }
    fn locations_ok(&self, count: u32) -> Result<(), &'static str> {
        self.segr().locations_ok(count)
    }
    fn dual_source_ok(&self) -> Result<(), &'static str> {
        self.segr().dual_source_ok()
    }
    fn draw_indexed_indirect(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count: u32, stride: u32) {
        self.drew();
        self.seg().draw_indexed_indirect(cb, buffer, offset, count, stride)
    }
    fn draw_indirect(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count: u32, stride: u32) {
        self.drew();
        self.seg().draw_indirect(cb, buffer, offset, count, stride)
    }
    #[allow(clippy::too_many_arguments)]
    fn draw_indexed_indirect_count(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count_buffer: vk::Buffer, count_offset: u64, max: u32, stride: u32) {
        self.drew();
        self.seg().draw_indexed_indirect_count(cb, buffer, offset, count_buffer, count_offset, max, stride)
    }
    #[allow(clippy::too_many_arguments)]
    fn draw_indirect_count(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count_buffer: vk::Buffer, count_offset: u64, max: u32, stride: u32) {
        self.drew();
        self.seg().draw_indirect_count(cb, buffer, offset, count_buffer, count_offset, max, stride)
    }
    fn has_draw_indirect_count(&self) -> bool {
        self.segr().has_draw_indirect_count()
    }
    fn args_alloc(&mut self, bytes: u64) -> Result<(vk::Buffer, u64, u64), &'static str> {
        self.seg().args_alloc(bytes)
    }
    fn buffer_address(&self, buffer: vk::Buffer) -> u64 {
        self.segr().buffer_address(buffer)
    }
    // The lane's own frame start is the replay's (a ring starts over): a live engine rotates in `flipped` and `draw_start`.
    fn begin_frame(&mut self) {}
    fn reserve(&mut self, dwords: usize, align: u64) -> Result<BufRef, &'static str> {
        self.seg().reserve(dwords, align)
    }
    fn fill(&mut self, at: BufRef, words: &[u32]) {
        self.seg().fill(at, words)
    }
    #[cfg(feature = "loop-watchdog")]
    fn watchdog(&mut self) -> Result<vk::Buffer, &'static str> {
        self.seg().watchdog()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parking_lot::Mutex;
    use std::sync::atomic::AtomicBool;

    /// What a fake segment was asked: (segment id, what).
    type Log = Arc<Mutex<Vec<(usize, String)>>>;

    struct Seg {
        id: usize,
        log: Log,
        pressed: Arc<AtomicBool>,
    }

    impl DrawDevice for Seg {
        fn caps(&self) -> Capabilities {
            Capabilities::default()
        }
        fn max_framebuffer(&self) -> (u32, u32) {
            (16384, 16384)
        }
        fn min_storage_alignment(&self) -> u64 {
            16
        }
        fn min_uniform_alignment(&self) -> u64 {
            16
        }
        fn upload(&mut self, words: &[u32], _align: u64) -> Result<BufRef, &'static str> {
            self.log.lock().push((self.id, "upload".into()));
            Ok(BufRef { buffer: vk::Buffer::from_raw(900 + self.id as u64), offset: 0, len: 4 * words.len() as u64 })
        }
        fn begin_rendering(&mut self, cb: vk::CommandBuffer, _v: &PassViews) {
            self.log.lock().push((self.id, format!("begin cb{}", cb.as_raw())));
        }
        fn end_rendering(&mut self, _cb: vk::CommandBuffer) {}
        fn set_state(&mut self, _cb: vk::CommandBuffer, _old: Option<&EmitState>, _new: &EmitState) {}
        fn bind_shaders(&mut self, _cb: vk::CommandBuffer, _v: vk::ShaderEXT, _p: Option<vk::ShaderEXT>, _g: vk::ShaderEXT) {}
        fn push_descriptors(&mut self, _cb: vk::CommandBuffer, _l: vk::PipelineLayout, _w: &[DescWrite]) {}
        fn push_sgpr_bases(&mut self, _cb: vk::CommandBuffer, _l: vk::PipelineLayout, _b: [u32; 2]) {}
        fn draw_mesh(&mut self, _cb: vk::CommandBuffer, _groups: u32, _instances: u32) {
            self.log.lock().push((self.id, "mesh".into()));
        }
        fn draw(&mut self, _cb: vk::CommandBuffer, _v: u32, _i: u32) {
            self.log.lock().push((self.id, "draw".into()));
        }
        fn sized_index_binding(&self) -> bool { true }
        fn bind_index(&mut self, _cb: vk::CommandBuffer, _range: BufRef, _t: vk::IndexType) {}
        fn draw_indexed(&mut self, _cb: vk::CommandBuffer, _c: u32, _i: u32) {}
        fn draw_offset(&mut self, _cb: vk::CommandBuffer, _indexed: bool, _c: u32, _i: u32, _f: u32, _o: i32) {}
        fn draw_indexed_indirect(&mut self, _cb: vk::CommandBuffer, _b: vk::Buffer, _o: u64, _c: u32, _s: u32) {}
        fn draw_indirect(&mut self, _cb: vk::CommandBuffer, _b: vk::Buffer, _o: u64, _c: u32, _s: u32) {}
        fn draw_indexed_indirect_count(&mut self, _cb: vk::CommandBuffer, _b: vk::Buffer, _o: u64, _cbuf: vk::Buffer, _co: u64, _m: u32, _s: u32) {}
        fn draw_indirect_count(&mut self, _cb: vk::CommandBuffer, _b: vk::Buffer, _o: u64, _cbuf: vk::Buffer, _co: u64, _m: u32, _s: u32) {}
        fn begin_frame(&mut self) {
            self.log.lock().push((self.id, "begin_frame".into()));
        }
    }

    impl Segment for Seg {
        fn pressed(&self) -> bool {
            self.pressed.load(Ordering::SeqCst)
        }
    }

    /// A timeline the test moves: the open batch's value, the device's done value, and whether a wait would finish.
    struct Clock {
        open: Arc<AtomicU64>,
        done: Arc<AtomicU64>,
        /// The value a settle brings the device to (0: the wait times out).
        settles_to: Arc<AtomicU64>,
        settles: Arc<AtomicU64>,
    }

    impl Timeline for Clock {
        fn open_value(&self) -> u64 {
            self.open.load(Ordering::SeqCst)
        }
        fn done_value(&self) -> u64 {
            self.done.load(Ordering::SeqCst)
        }
        fn settle(&self, value: u64) -> bool {
            self.settles.fetch_add(1, Ordering::SeqCst);
            let to = self.settles_to.load(Ordering::SeqCst);
            if to >= value {
                self.done.store(to, Ordering::SeqCst);
                true
            } else {
                false
            }
        }
    }

    struct Rig {
        dev: LiveDrawDev<Seg>,
        log: Log,
        open: Arc<AtomicU64>,
        done: Arc<AtomicU64>,
        settles_to: Arc<AtomicU64>,
        settles: Arc<AtomicU64>,
        pressed: Vec<Arc<AtomicBool>>,
        ended: Arc<AtomicU64>,
        leaf: Arc<RenderLeaf>,
    }

    fn rig() -> Rig {
        let log: Log = Default::default();
        let pressed: Vec<Arc<AtomicBool>> = (0..SEGMENTS).map(|_| Arc::new(AtomicBool::new(false))).collect();
        let segs: Vec<Seg> = (0..SEGMENTS).map(|id| Seg { id, log: log.clone(), pressed: pressed[id].clone() }).collect();
        let (open, done, settles_to, settles) = (Arc::new(AtomicU64::new(1)), Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
        let ended = Arc::new(AtomicU64::new(0));
        let e = ended.clone();
        let leaf = Arc::new(RenderLeaf::new(Box::new(move |_| {
            e.fetch_add(1, Ordering::SeqCst);
        })));
        let clock = Clock { open: open.clone(), done: done.clone(), settles_to: settles_to.clone(), settles: settles.clone() };
        let dev = LiveDrawDev::new(segs, leaf.clone(), Box::new(clock));
        Rig { dev, log, open, done, settles_to, settles, pressed, ended, leaf }
    }

    #[test]
    fn a_segment_is_not_started_over_before_its_batch_value_is_done() {
        let mut r = rig();
        let cb = vk::CommandBuffer::from_raw(5);
        // Frame 1 draws in batch 3 (segment 0), the flip moves to segment 1 (never used: free at once).
        r.open.store(3, Ordering::SeqCst);
        r.dev.draw(cb, 3, 1);
        assert_eq!(r.dev.tag(0), 3);
        r.dev.flipped();
        assert_eq!(r.dev.current(), 1);
        // Frame 2 in batch 4; the flip moves to segment 2.
        r.open.store(4, Ordering::SeqCst);
        r.dev.draw(cb, 3, 1);
        r.dev.flipped();
        assert_eq!(r.dev.current(), 2);
        // Frame 3 in batch 5; the next segment is segment 0, tagged 3, and the device has finished nothing: the flip cannot start it over.
        r.open.store(5, Ordering::SeqCst);
        r.dev.draw(cb, 3, 1);
        r.log.lock().clear();
        r.dev.flipped();
        assert_eq!(r.dev.current(), 2, "still on the segment it was on");
        assert!(!r.log.lock().iter().any(|(_, w)| w == "begin_frame"), "nothing was started over");
        assert_eq!(r.settles.load(Ordering::SeqCst), 1, "one wait, for batch 3");
        // The next draw tries again, and the wait times out: the draw is refused by name; nothing is started over.
        assert_eq!(r.dev.draw_start(), Ok(()), "the current segment has room: the draw goes on in it");
        r.pressed[2].store(true, Ordering::SeqCst);
        assert_eq!(r.dev.draw_start(), Err(name::DRAW_RING_FULL));
        assert!(!r.log.lock().iter().any(|(_, w)| w == "begin_frame"));
        // The device finishes batch 3: the draw's start moves to segment 0, started over, and its tag is clear.
        r.settles_to.store(3, Ordering::SeqCst);
        assert_eq!(r.dev.draw_start(), Ok(()));
        assert_eq!(r.dev.current(), 0);
        assert_eq!(*r.log.lock(), vec![(0, "begin_frame".to_string())]);
        assert_eq!(r.dev.tag(0), 0);
    }

    #[test]
    fn recorded_draw_calls_count_as_finished_only_when_the_timeline_passes_their_segment() {
        let mut r = rig();
        let cb = vk::CommandBuffer::from_raw(5);
        let start = thread_calls_recorded();
        // Frame 1 (batch 3): two draw calls, one indexed. Frame 2 (batch 4) and frame 3 (batch 5): one each.
        r.open.store(3, Ordering::SeqCst);
        r.dev.draw(cb, 3, 1);
        r.dev.draw_indexed(cb, 3, 1);
        assert_eq!(thread_calls_recorded() - start, 2, "each Vulkan draw call is counted when it is recorded");
        r.dev.flipped();
        r.open.store(4, Ordering::SeqCst);
        r.dev.draw(cb, 3, 1);
        r.dev.flipped();
        r.open.store(5, Ordering::SeqCst);
        r.dev.draw(cb, 3, 1);
        assert_eq!(thread_calls_recorded() - start, 4);
        // Recorded is not finished: the device has passed nothing, and the flip to the segment tagged 3 cannot start it over.
        r.dev.flipped();
        assert_eq!((r.dev.calls_pending(), r.dev.calls_complete_seen()), (4, 0), "nothing recorded is counted finished while the device has not passed it");
        r.pressed[2].store(true, Ordering::SeqCst);
        assert_eq!(r.dev.draw_start(), Err(name::DRAW_RING_FULL));
        assert_eq!((r.dev.calls_pending(), r.dev.calls_complete_seen()), (4, 0), "a refused rotation finishes nothing");
        // The device passes batch 3: the two calls recorded in that segment are seen finished, the later two are not.
        r.settles_to.store(3, Ordering::SeqCst);
        assert_eq!(r.dev.draw_start(), Ok(()));
        assert_eq!((r.dev.calls_pending(), r.dev.calls_complete_seen()), (2, 2));
    }

    #[test]
    fn a_mesh_launch_consumes_the_open_segment_once() {
        let mut r = rig();
        let start = thread_calls_recorded();
        r.open.store(3, Ordering::SeqCst);
        r.dev.draw_mesh(vk::CommandBuffer::from_raw(5), 3, 2);
        assert_eq!(thread_calls_recorded() - start, 1);
        assert_eq!(r.dev.tags[r.dev.cur], 3);
        assert_eq!((r.dev.calls_pending(), r.dev.calls_complete_seen()), (1, 0));
        assert_eq!(r.log.lock().iter().filter(|(_, op)| op == "mesh").count(), 1);
    }

    #[test]
    fn work_that_records_no_draw_call_is_not_a_recorded_draw_call() {
        let mut r = rig();
        let cb = vk::CommandBuffer::from_raw(5);
        let start = thread_calls_recorded();
        // An upload, a pass begin and end, and a flip are recorded work (or none), but none of them is a draw call.
        r.open.store(3, Ordering::SeqCst);
        r.dev.upload(&[1, 2, 3, 4], 16).unwrap();
        r.dev.end_rendering(cb);
        r.dev.flipped();
        assert_eq!(thread_calls_recorded() - start, 0);
        assert_eq!((r.dev.calls_pending(), r.dev.calls_complete_seen()), (0, 0));
    }

    #[test]
    fn a_segment_the_device_has_finished_is_taken_without_a_wait() {
        let mut r = rig();
        let cb = vk::CommandBuffer::from_raw(5);
        r.open.store(2, Ordering::SeqCst);
        r.dev.draw(cb, 3, 1);
        r.dev.flipped();
        r.open.store(3, Ordering::SeqCst);
        r.dev.draw(cb, 3, 1);
        r.dev.flipped();
        r.open.store(4, Ordering::SeqCst);
        r.dev.draw(cb, 3, 1);
        // The device has finished batches up to 2 by the third flip: segment 0 (tag 2) is free, no wait.
        r.done.store(2, Ordering::SeqCst);
        r.dev.flipped();
        assert_eq!(r.dev.current(), 0);
        assert_eq!(r.settles.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_pressed_segment_rotates_at_the_start_of_a_draw_and_a_resolve_or_a_draw_tags_it() {
        let mut r = rig();
        assert_eq!(r.dev.current(), 0);
        r.pressed[0].store(true, Ordering::SeqCst);
        assert_eq!(r.dev.draw_start(), Ok(()));
        assert_eq!(r.dev.current(), 1, "past three quarters full: the next segment");
        // The tag is the batch the draw call is recorded in.
        r.open.store(9, Ordering::SeqCst);
        r.dev.draw_indexed(vk::CommandBuffer::from_raw(5), 3, 1);
        assert_eq!(r.dev.tag(1), 9);
        r.open.store(11, Ordering::SeqCst);
        r.dev.draw_indirect(vk::CommandBuffer::from_raw(5), vk::Buffer::from_raw(1), 0, 1, 16);
        assert_eq!(r.dev.tag(1), 11);
    }

    #[test]
    fn the_leaf_ends_an_instance_once_whoever_asks() {
        let mut r = rig();
        let cb = vk::CommandBuffer::from_raw(5);
        let views = PassViews { area: (0, 0, 4, 4), layers: 1, colors: vec![], general: [false; 8], feedback: [false; 8], depth_feedback: false, loop_optimal: false, resolves: vec![], depth: None, depth_load: Default::default(), depth_form: super::super::targets::DepthForm::Attachment, vrs: None };
        let first = At { queue: 0, submit: 2, packet: 0, seq: 3 };
        let store = Arc::new(super::super::draw::color_pass::End::new(first, 7));
        r.dev.begin_tracked_rendering(cb, &views, Some(&store));
        assert!(!store.finished());
        assert!(r.dev.rendering_open(cb));
        assert!(!r.dev.rendering_open(vk::CommandBuffer::from_raw(6)), "another command buffer's instance is not this one");
        // A batch end ends it from outside the lane; the lane's own end afterwards is nothing.
        assert!(r.leaf.close_if(cb));
        assert!(store.finished());
        assert!(!r.dev.rendering_open(cb));
        r.dev.end_rendering(cb);
        assert_eq!(r.ended.load(Ordering::SeqCst), 1, "one vkCmdEndRendering");
        // The lane's own end, when nothing ended it first.
        r.dev.begin_rendering(cb, &views);
        r.dev.end_rendering(cb);
        assert_eq!(r.ended.load(Ordering::SeqCst), 2);
        assert!(!r.leaf.close());
    }
}
