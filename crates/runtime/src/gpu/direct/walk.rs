//! Recorder-owned command sink and per-member native draw emission.

use ash::vk;

use super::bindings::*;
#[cfg(test)]
use super::plan::SgprIface;
use super::counts::{C2Phase, C2Price};
#[cfg(test)]
use super::counts::*;
#[cfg(test)]
use super::derive::{DerivedMember, DerivedRun, DerivedState, derive};
use super::device::{Capabilities, Device};
use super::draw::Draw;
#[cfg(test)]
use super::draw::draws;
use super::emit::{Command, State};
use super::record::*;
use super::ring::Uploaded;
#[cfg(test)]
use super::ring::{RING_BYTES, Upload};
use super::shaders::GraphicsShaders;
use crate::gpu::vk::defer;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
#[cfg(test)]
pub enum Mode {
    CardRead = 1,
    Expanded = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(test)]
pub enum Outcome {
    OtherFamily,
    NotOwned(NotOwned),
    Owned,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct IndexBinding {
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub format: vk::IndexType,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rendering {
    pub depth_stencil: Option<(ResolvedView, vk::ImageAspectFlags)>,
    pub colors: [Option<ResolvedView>; COLOR_SLOTS],
    pub color_count: u8,
    pub samples: vk::SampleCountFlags,
    pub area: vk::Rect2D,
    pub layers: u32,
    pub load_store: LoadStore,
}

#[cfg(test)]
fn rendering(state: &DerivedState, resolver: &impl ResourceResolver) -> Result<Rendering, NotOwned> {
    if state.resolve
        || state.layers == 0
        || state.area.extent.width == 0
        || state.area.extent.height == 0
        || state.area.offset.x < 0
        || state.area.offset.y < 0
    {
        return Err(NotOwned::reason("rendering_shape"));
    }
    let attachment = |view| {
        resolver
            .attachment(view)
            .filter(|v| v.handle != vk::ImageView::null() && v.layout != vk::ImageLayout::UNDEFINED)
            .ok_or(NotOwned::reason("resolver_attachment"))
    };
    let mut colors = [None; COLOR_SLOTS];
    for (out, input) in colors.iter_mut().zip(state.attachments.colors) {
        *out = input.map(attachment).transpose()?;
    }
    let depth_stencil = state
        .attachments
        .depth_stencil
        .map(|view| attachment(view).map(|resolved| (resolved, view.aspects)))
        .transpose()?;
    let aspects = depth_stencil.map_or(vk::ImageAspectFlags::empty(), |(_, flags)| flags);
    if (state.depth_test && !aspects.contains(vk::ImageAspectFlags::DEPTH))
        || (state.stencil_test && !aspects.contains(vk::ImageAspectFlags::STENCIL))
    {
        return Err(NotOwned::reason("pass.attachments.aspects"));
    }
    Ok(Rendering {
        depth_stencil,
        colors,
        samples: state.samples,
        area: state.area,
        layers: state.layers,
        load_store: state.load_store,
        color_count: state.color_count,
    })
}

pub(super) trait Sink {
    fn open_rendering(&self) -> Option<Rendering>;
    fn room(&self, ops: usize, words: usize) -> Result<(), NotOwned>;
    fn begin_rendering(&mut self, rendering: Rendering);
    fn bind(&mut self, shaders: GraphicsShaders);
    fn state(&mut self, command: Command);
    fn descriptors(&mut self, layout: vk::PipelineLayout, descriptors: &[Descriptor], uploaded: Uploaded);
    fn push_bases(&mut self, layout: vk::PipelineLayout, bases: [u32; 2]);
    fn index(&mut self, index: IndexBinding);
    fn draw(&mut self, draw: Draw);
    fn invalidate_graphics_binds(&mut self);
}

/// C3 passes the shimmed device and the settled, thread-owned command buffer.
/// C3 also retains every resolved resource through GPU completion.
pub struct DeferSink<'a, F> {
    cb: vk::CommandBuffer,
    device: &'a ash::Device,
    direct: &'a Device,
    open: &'a mut Option<Rendering>,
    invalidate: Option<F>,
}

impl<'a, F: FnOnce()> DeferSink<'a, F> {
    /// The device must be the shimmed device for this command buffer. The
    /// caller owns the claim and preserves its rendering and resource order.
    pub unsafe fn new(
        cb: vk::CommandBuffer,
        device: &'a ash::Device,
        direct: &'a Device,
        open: &'a mut Option<Rendering>,
        invalidate: F,
    ) -> Self {
        Self {
            cb,
            device,
            direct,
            open,
            invalidate: Some(invalidate),
        }
    }
}

impl<F: FnOnce()> Sink for DeferSink<'_, F> {
    fn open_rendering(&self) -> Option<Rendering> {
        *self.open
    }

    fn room(&self, ops: usize, words: usize) -> Result<(), NotOwned> {
        if self.invalidate.is_none() {
            return Err(NotOwned::reason("sink_used"));
        }
        match defer::native_room(self.cb, ops, words) {
            defer::NativeRoom::Available => Ok(()),
            defer::NativeRoom::Unheld => Err(NotOwned::reason("unheld")),
            defer::NativeRoom::Full => Err(NotOwned::reason("defer_capacity")),
        }
    }

    fn begin_rendering(&mut self, rendering: Rendering) {
        fn info(v: Option<ResolvedView>, operations: LoadStore) -> vk::RenderingAttachmentInfo<'static> {
            let (handle, layout) = v.map_or((vk::ImageView::null(), vk::ImageLayout::UNDEFINED), |v| {
                (v.handle, v.layout)
            });
            vk::RenderingAttachmentInfo::default()
                .image_view(handle)
                .image_layout(layout)
                .load_op(operations.load)
                .store_op(operations.store)
        }
        let operations = rendering.load_store;
        let colors = rendering.colors.map(|view| info(view, operations));
        let ds = info(rendering.depth_stencil.map(|(view, _)| view), operations);
        let mut begin = vk::RenderingInfo::default()
            .render_area(rendering.area)
            .layer_count(rendering.layers)
            .color_attachments(&colors[..usize::from(rendering.color_count)]);
        if let Some((_, aspects)) = rendering.depth_stencil {
            if aspects.contains(vk::ImageAspectFlags::DEPTH) {
                begin = begin.depth_attachment(&ds);
            }
            if aspects.contains(vk::ImageAspectFlags::STENCIL) {
                begin = begin.stencil_attachment(&ds);
            }
        }
        unsafe {
            if self.open.is_some() {
                self.device.cmd_end_rendering(self.cb);
            }
            self.device.cmd_begin_rendering(self.cb, &begin);
        }
        *self.open = Some(rendering);
    }

    fn bind(&mut self, shaders: GraphicsShaders) {
        use vk::ShaderStageFlags as Stage;
        let caps = self.direct.capabilities;
        let mut stages = [Stage::VERTEX, Stage::FRAGMENT, Stage::GEOMETRY, Stage::MESH_EXT];
        let mut handles = [shaders.vertex, shaders.fragment, shaders.geometry, vk::ShaderEXT::null()];
        let mut len = 2 + usize::from(caps.geometry_shader);
        // The mesh stage, where the device enables it, is bound empty (this walker draws no mesh): the stage after the ones it binds.
        if caps.mesh.offered() {
            stages[len] = Stage::MESH_EXT;
            handles[len] = vk::ShaderEXT::null();
            len += 1;
        }
        unsafe {
            defer::bind_shaders(self.cb, self.direct.shaders.fp(), &stages[..len], &handles[..len]);
        }
    }

    fn state(&mut self, command: Command) {
        unsafe {
            command.record(self.cb, self.device, self.direct.shaders.fp());
        }
    }

    fn descriptors(&mut self, layout: vk::PipelineLayout, descriptors: &[Descriptor], uploaded: Uploaded) {
        let mut buffers = [vk::DescriptorBufferInfo::default(); MAX_PUSH];
        let mut images = [vk::DescriptorImageInfo::default(); MAX_PUSH];
        for ((buf, img), desc) in buffers.iter_mut().zip(&mut images).zip(descriptors) {
            match *desc {
                Descriptor::Sgpr(_, block) => *buf = sgpr_buffer(block, uploaded).1,
                Descriptor::Buffer(_, info) => *buf = info,
                Descriptor::Image(_, view) => *img = img.image_view(view.handle).image_layout(view.layout),
                Descriptor::Sampler(_, sampler) => *img = img.sampler(sampler),
            }
        }
        let mut writes = [vk::WriteDescriptorSet::default(); MAX_PUSH];
        for (i, &desc) in descriptors.iter().enumerate() {
            let write = vk::WriteDescriptorSet::default().dst_binding(desc.binding());
            use vk::DescriptorType as Ty;
            writes[i] = match desc {
                Descriptor::Sgpr(_, block) => write
                    .descriptor_type(sgpr_buffer(block, uploaded).0)
                    .buffer_info(&buffers[i..i + 1]),
                Descriptor::Buffer(..) => write
                    .descriptor_type(Ty::STORAGE_BUFFER)
                    .buffer_info(&buffers[i..i + 1]),
                Descriptor::Image(..) => write.descriptor_type(Ty::SAMPLED_IMAGE).image_info(&images[i..i + 1]),
                Descriptor::Sampler(..) => write.descriptor_type(Ty::SAMPLER).image_info(&images[i..i + 1]),
            };
        }
        let held = defer::push_descriptors(
            self.cb,
            vk::PipelineBindPoint::GRAPHICS,
            layout,
            0,
            &writes[..descriptors.len()],
        );
        debug_assert!(held);
    }

    fn push_bases(&mut self, layout: vk::PipelineLayout, bases: [u32; 2]) {
        let bytes = unsafe { std::slice::from_raw_parts(bases.as_ptr().cast::<u8>(), 8) };
        let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        unsafe {
            self.device.cmd_push_constants(self.cb, layout, stages, 0, bytes);
        }
    }

    fn index(&mut self, index: IndexBinding) {
        unsafe {
            self.device
                .cmd_bind_index_buffer(self.cb, index.buffer, index.offset, index.format);
        }
    }

    fn draw(&mut self, draw: Draw) {
        unsafe {
            draw.record(self.cb, self.device);
        }
    }

    fn invalidate_graphics_binds(&mut self) {
        (self.invalidate.take().expect("native walk sink already used"))();
    }
}

/// The descriptor type and buffer range of an SGPR block over the part's upload. A storage block is
/// the whole ring from 0 (the stage reads from its pushed base). A uniform block is its own range:
/// `sgpr_base` plus its relative byte offset, and no push constant.
fn sgpr_buffer(block: SgprBlock, uploaded: Uploaded) -> (vk::DescriptorType, vk::DescriptorBufferInfo) {
    if block.uniform {
        (vk::DescriptorType::UNIFORM_BUFFER, vk::DescriptorBufferInfo {
            buffer: uploaded.sgpr,
            offset: uploaded.sgpr_base + u64::from(block.offset),
            range: u64::from(block.range),
        })
    } else {
        (vk::DescriptorType::STORAGE_BUFFER, vk::DescriptorBufferInfo {
            buffer: uploaded.sgpr,
            offset: 0,
            range: uploaded.sgpr_range,
        })
    }
}

#[derive(Clone)]
pub(in crate::gpu::native_pass) struct PreparedRun {
    shaders: GraphicsShaders,
    layout: vk::PipelineLayout,
    descriptors: Descriptors,
    relative_bases: [u32; 2],
    /// The pair pushes its blocks' bases. A uniform pair (`SgprIface::Uniform`) has no push constant range.
    push: bool,
    index: IndexBinding,
}

impl PreparedRun {
    /// A run's bindings: its shader objects and pipeline layout, its push descriptors, the SGPR block offsets
    /// (in words, from the part's block base) of its two stages, whether it pushes them (a push pair; a
    /// uniform pair's descriptors carry its offsets), and its index binding.
    pub(in crate::gpu::native_pass) fn new(shaders: GraphicsShaders, layout: vk::PipelineLayout, descriptors: Descriptors,
        relative_bases: [u32; 2], push: bool, index: IndexBinding,
    ) -> Self {
        Self { shaders, layout, descriptors, relative_bases, push, index }
    }

    /// The same run as a uniform pair binds it.
    #[cfg(test)]
    pub(super) fn without_push(mut self) -> Self {
        self.push = false;
        self
    }
}

/// Recorder-local state for a prepared part. A cut starts with no inherited
/// shader-object state, even when the first member is in the middle of a run.
pub(super) struct PartEmitter {
    state: Option<State>,
    run: Option<usize>,
    caps: Capabilities,
}

impl PartEmitter {
    pub(super) fn new(caps: Capabilities) -> Self { Self { state: None, run: None, caps } }

    pub(super) fn issue(&mut self, sink: &mut impl Sink, ordinal: usize, state: &State, run: &PreparedRun,
        sgpr: Uploaded, draw: Draw, price: &mut C2Price,
    ) {
        if self.run != Some(ordinal) {
            price.phase(C2Phase::Bindings, |price| {
                sink.bind(run.shaders);
                price.phase(C2Phase::State, |_| state.visit(self.state.as_ref(), self.caps, |command| sink.state(command)));
                let base = (sgpr.sgpr_base / 4) as u32;
                let mut push = run.relative_bases.map(|relative| base + relative);
                if run.shaders.fragment == vk::ShaderEXT::null() { push[1] = 0; }
                sink.descriptors(run.layout, run.descriptors.items(), sgpr);
                // A uniform pair's pipeline layout has no push constant range.
                if run.push { sink.push_bases(run.layout, push); }
                sink.index(run.index);
            });
            self.state = Some(state.clone());
            self.run = Some(ordinal);
        }
        sink.draw(draw);
    }

    pub(super) fn close(&mut self, sink: &mut impl Sink, price: &mut C2Price) {
        if self.run.take().is_some() {
            price.phase(C2Phase::Close, |_| {
                sink.invalidate_graphics_binds();
                self.state = None;
            });
        }
    }

    /// The executor reset its binds (the part's prefix was closed by the owner): the next member binds again.
    pub(super) fn reset(&mut self) {
        self.run = None;
        self.state = None;
    }
}

/// Price the state commands through exactly the same visit used by PartEmitter.
fn opener_budget(state: &State, previous: Option<&State>, caps: Capabilities, bindings: usize) -> defer::NativeBudget {
    let mut words = bindings;
    let calls = state.visit(previous, caps, |command| {
        words += match command {
            Command::Viewports(..) => 3,
            Command::Scissors(..) => 2,
            _ => 0,
        };
    });
    defer::NativeBudget { ops: 4 + calls.recorded as usize, words }
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct RunBudget {
    pub cold: defer::NativeBudget,
    pub changed: defer::NativeBudget,
}

/// One run of a part as the emitter binds it: its graphics state and its prepared bindings.
struct PartRun {
    state: State,
    run: PreparedRun,
}

/// The emission of one native part, owned by the recorder: the emitter, the part's runs in order and the SGPR
/// block they share. It builds the sink over the executor's command buffer for each member and records nothing
/// but what `PartEmitter::issue` records: a run's first member binds (shaders, state, descriptors, push
/// constants, index), every other member of the run only draws.
pub(in crate::gpu::native_pass) struct PartRecorder {
    emitter: PartEmitter,
    runs: Vec<PartRun>,
    uploaded: Uploaded,
}

impl PartRecorder {
    pub(in crate::gpu::native_pass) fn new(caps: Capabilities) -> Self {
        Self { emitter: PartEmitter::new(caps), runs: Vec::new(), uploaded: Uploaded::default() }
    }

    /// A new part over the SGPR block `uploaded`: no runs, nothing bound. The run list keeps its capacity.
    pub(in crate::gpu::native_pass) fn start(&mut self, uploaded: Uploaded) {
        self.runs.clear();
        self.uploaded = uploaded;
        self.emitter.reset();
    }

    /// The next run of the part, with the graphics state its first member binds.
    pub(in crate::gpu::native_pass) fn push(&mut self, state: State, run: PreparedRun) { self.runs.push(PartRun { state, run }); }

    /// Bind, descriptors, push bases and index, followed by the actual state delta.
    /// Price a cold cut from the same absolute run even if its first draw was skipped.
    pub(in crate::gpu::native_pass) fn budget(&self, out: &mut Vec<RunBudget>) {
        out.clear();
        let caps = self.emitter.caps;
        let slots = 2 + usize::from(caps.geometry_shader) + usize::from(caps.mesh.offered());
        let mut previous = None;
        for part in &self.runs {
            let bindings = super::plan::run_words(slots, part.run.descriptors.items().len(), part.run.push);
            let cold = opener_budget(&part.state, None, caps, bindings);
            let changed = previous.map_or(cold, |previous|
                opener_budget(&part.state, Some(previous), caps, bindings));
            out.push(RunBudget { cold, changed });
            previous = Some(&part.state);
        }
    }

    pub(in crate::gpu::native_pass) fn check_samples(&self, samples: vk::SampleCountFlags) -> bool {
        self.runs.iter().all(|run| run.state.samples == samples)
    }

    /// Records member `draw` of run `run` into `cb`: false, and nothing recorded, for a run the part does not have.
    ///
    /// # Safety
    /// `device` is the shimmed device for `cb`, and this thread has claimed `cb` (`defer::claim`) with room
    /// reserved for the part, as `DeferSink::new` requires.
    pub(super) unsafe fn issue(&mut self, cb: vk::CommandBuffer, device: &ash::Device, direct: &Device, run: usize,
        draw: Draw, price: &mut C2Price,
    ) -> bool {
        let Some(part) = self.runs.get(run) else { return false };
        let mut open = None;
        let mut sink = unsafe { DeferSink::new(cb, device, direct, &mut open, || {}) };
        self.emitter.issue(&mut sink, run, &part.state, &part.run, self.uploaded, draw, price);
        true
    }

    /// The owner closed the part's prefix: the next member binds again.
    pub(super) fn closed(&mut self) { self.emitter.reset(); }
}

/// Construct once per recorder, before any measured work.
#[cfg(test)]
pub struct Scratch {
    runs: Box<[DerivedRun]>,
    members: Box<[DerivedMember]>,
    pub(super) prepared: Vec<PreparedRun>,
    pub(super) sgpr: Vec<u32>,
}

#[cfg(test)]
impl Scratch {
    pub fn new() -> Self {
        Self {
            runs: vec![DerivedRun::default(); MAX_MEMBERS].into_boxed_slice(),
            members: vec![DerivedMember::default(); MAX_MEMBERS].into_boxed_slice(),
            prepared: Vec::with_capacity(MAX_MEMBERS),
            sgpr: Vec::with_capacity(RING_BYTES / 4),
        }
    }
}

#[derive(Clone, Copy)]
#[cfg(test)]
pub struct Window {
    pub flip: u64,
    pub priced: bool,
    pub max_push: usize,
    /// The ring's alignment of a uniform block, in bytes (`ring::ubo_align`).
    pub ubo_align: u32,
}

#[cfg(test)]
pub(super) fn record_selected(
    walk: &NativeWalk<'_>,
    table: &[DefaultRow; 10],
    window: Window,
    mode: Mode,
    caps: Capabilities,
    store: &impl ProgramSource,
    resolver: &impl ResourceResolver,
    sink: &mut impl Sink,
    scratch: &mut Scratch,
    upload: &mut impl Upload,
    counts: &mut ThreadCounts,
) -> Outcome {
    if !walk.family.fits() {
        return Outcome::OtherFamily;
    }
    let mut price = Price::new(window.priced);
    let mut missed = None;
    let result = prepare(
        walk,
        table,
        window,
        mode,
        caps,
        store,
        resolver,
        sink,
        scratch,
        upload,
        &mut price,
        &mut missed,
    );
    match result {
        Ok(ready) => {
            let walked = WalkEmitter::new(sink, caps).emit(walk, scratch, ready, mode, &mut price);
            counts.owned(walk.family, walked, price);
            Outcome::Owned
        }
        Err(reason) => {
            counts.returned(reason, missed);
            Outcome::NotOwned(reason)
        }
    }
}

#[cfg(test)]
pub(super) struct Ready {
    pub(super) state: State,
    begin: Option<Rendering>,
    pub(super) uploaded: Uploaded,
}

#[cfg(test)]
pub(super) fn prepare(
    walk: &NativeWalk<'_>,
    table: &[DefaultRow; 10],
    window: Window,
    mode: Mode,
    caps: Capabilities,
    store: &impl ProgramSource,
    resolver: &impl ResourceResolver,
    sink: &impl Sink,
    scratch: &mut Scratch,
    upload: &mut impl Upload,
    price: &mut Price,
    missed: &mut Option<super::derive::ProgramShape>,
) -> Result<Ready, NotOwned> {
    let state = price.phase(DERIVE, || derive(walk, table, &mut scratch.runs, &mut scratch.members))?;
    let members = &scratch.members[..walk.members.len()];
    if mode != Mode::Expanded && !caps.draw_indirect_first_instance {
        return Err(NotOwned::at(
            "first_instance",
            "drawIndirectFirstInstance_unavailable",
            0,
        ));
    }
    let open = sink.open_rendering();
    let rendering = price.phase(BINDINGS, || rendering(&state, resolver))?;
    let begin = (Some(rendering) != open).then_some(rendering);
    if begin.is_some()
        && (state.load_store.load != vk::AttachmentLoadOp::LOAD
            || state.load_store.store != vk::AttachmentStoreOp::STORE)
    {
        return Err(NotOwned::reason("pass.attachments.load_store"));
    }
    let state = price.phase(DERIVE, || State::from_derived(&state, scratch.runs[0]));
    scratch.prepared.clear();
    scratch.sgpr.clear();
    let mut found: Option<(u16, Program<'_>)> = None;
    for (i, (input, &run)) in walk.runs.iter().zip(scratch.runs.iter()).enumerate() {
        let program = if let Some((_, program)) = found.filter(|(id, _)| *id == input.material) {
            program
        } else {
            super::counts::note_key(super::counts::key::PROGRAM_SHAPE);
            let Some(program) = price.phase(DERIVE, || store.lookup(run.key)) else {
                *missed = Some(run.key);
                return Err(NotOwned::reason("store_miss"));
            };
            price.phase(DERIVE, || {
                validate_program(program, run.key.ps_hash != 0)?;
                if i == 0 {
                    state.validate(caps, program.shaders).map_err(NotOwned::reason)?;
                }
                Ok(())
            })?;
            found = Some((input.material, program));
            program
        };
        let prepared = price.phase(BINDINGS, || {
            prepare_run(input, run, program, resolver, &mut scratch.sgpr, window.max_push, window.ubo_align)
        })?;
        scratch.prepared.push(prepared);
    }
    price.phase(DERIVE, || {
        // Reserve room for the complete walk, including both rendering
        // commands, base state, and two changed raster commands per material.
        let ops = 72 + 3 * walk.materials.len() + 3 * walk.runs.len() + members.len();
        let base_words = 16 + (COLOR_SLOTS + 2) * std::mem::size_of::<vk::RenderingAttachmentInfo<'_>>().div_ceil(8);
        let descriptor_words = std::mem::size_of::<vk::WriteDescriptorSet<'_>>().div_ceil(8)
            + std::mem::size_of::<vk::DescriptorBufferInfo>()
                .max(std::mem::size_of::<vk::DescriptorImageInfo>())
                .div_ceil(8);
        let descriptors = scratch
            .prepared
            .iter()
            .map(|r| r.descriptors.items().len())
            .sum::<usize>();
        let words = base_words + 5 * walk.materials.len() + walk.runs.len() + descriptor_words * descriptors;
        sink.room(ops, words)
    })?;
    let card = (mode != Mode::Expanded).then_some(members);
    let uploaded = upload.stage(window.flip, &scratch.sgpr, card, price)?;
    Ok(Ready { state, begin, uploaded })
}

#[cfg(test)]
fn validate_program(program: Program<'_>, has_pixel: bool) -> Result<(), NotOwned> {
    if program.shaders.vertex == vk::ShaderEXT::null()
        || program.shaders.geometry != vk::ShaderEXT::null()
        || (program.shaders.fragment != vk::ShaderEXT::null()) != has_pixel
        || program.plan.pixel.is_some() != has_pixel
    {
        return Err(NotOwned::reason("foreign_shader"));
    }
    if !program.plan.empty_vertex_input
        || program.set_layout == vk::DescriptorSetLayout::null()
        || program.pipeline_layout == vk::PipelineLayout::null()
    {
        return Err(NotOwned::reason("program_interface"));
    }
    Ok(())
}

#[cfg(test)]
fn prepare_run(
    input: &StateRun<'_>,
    run: DerivedRun,
    program: Program<'_>,
    resolver: &impl ResourceResolver,
    sgpr: &mut Vec<u32>,
    max_push: usize,
    ubo_align: u32,
) -> Result<PreparedRun, NotOwned> {
    let info = resolver
        .index(run.index)
        .filter(|info| {
            info.buffer != vk::Buffer::null()
                && info.offset % u64::from(run.index.width) == 0
                && info.range >= u64::from(run.index.count) * u64::from(run.index.width)
        })
        .ok_or(NotOwned::reason("resolver_index"))?;
    let index = IndexBinding {
        buffer: info.buffer,
        offset: info.offset,
        format: if run.index.width == 4 {
            vk::IndexType::UINT32
        } else {
            vk::IndexType::UINT16
        },
    };
    let mut descriptors = Descriptors::new();
    let mut relative_bases = [0; 2];
    // The pair has one pipeline layout: its stages share an interface.
    let uniform = program.plan.vertex.iface.is_uniform();
    if program.plan.pixel.is_some_and(|pixel| pixel.iface.is_uniform() != uniform) {
        return Err(NotOwned::reason("program_sgpr_layout"));
    }
    for (i, stage) in [Some(program.plan.vertex), program.plan.pixel].into_iter().enumerate() {
        let Some(stage) = stage else { continue };
        if u32::from(stage.dwords) < rdna::translate::SGPR_DATA_USER
            || matches!(stage.iface, SgprIface::Push { pc } if usize::from(pc) != i * 4)
        {
            return Err(NotOwned::reason("program_sgpr_layout"));
        }
        // A uniform block starts on the ubo alignment and takes whole uvec4s, so its range ends
        // inside the words the walk reserves; a push block follows the last.
        let dwords = usize::from(stage.dwords);
        let (start, end, block) = match stage.iface {
            SgprIface::Push { .. } => (sgpr.len(), sgpr.len() + dwords, SgprBlock::STORAGE),
            SgprIface::Uniform => {
                let start = sgpr.len().next_multiple_of((ubo_align as usize / 4).max(4));
                let block = SgprBlock { uniform: true, offset: start as u32 * 4, range: (stage.dwords as u32 * 4).next_multiple_of(16) };
                (start, start + dwords.next_multiple_of(4), block)
            }
        };
        if end > RING_BYTES / 4 {
            return Err(NotOwned::reason("sgpr_walk_capacity"));
        }
        sgpr.resize(end, 0);
        lower_stage(
            input,
            run,
            stage,
            resolver,
            &mut sgpr[start..start + dwords],
            block,
            &mut descriptors,
            max_push,
        )?;
        relative_bases[i] = start as u32;
    }
    Ok(PreparedRun::new(program.shaders, program.pipeline_layout, descriptors, relative_bases, !uniform, index))
}

#[cfg(test)]
struct WalkEmitter<'a, S> {
    sink: &'a mut S,
    caps: Capabilities,
    state: Option<State>,
    shaders: Option<GraphicsShaders>,
    binding_key: Option<(u64, usize)>,
    index: Option<IndexBinding>,
}

#[cfg(test)]
impl<'a, S: Sink> WalkEmitter<'a, S> {
    fn new(sink: &'a mut S, caps: Capabilities) -> Self {
        Self {
            sink,
            caps,
            state: None,
            shaders: None,
            binding_key: None,
            index: None,
        }
    }

    fn bind_changed(&mut self, shaders: GraphicsShaders) -> u64 {
        if self.shaders == Some(shaders) {
            return 0;
        }
        self.sink.bind(shaders);
        self.shaders = Some(shaders);
        1
    }

    fn apply(&mut self, state: State) -> u64 {
        let calls = state.visit(self.state.as_ref(), self.caps, |cmd| self.sink.state(cmd));
        self.state = Some(state);
        calls.recorded
    }

    fn bind_run(&mut self, i: usize, run: &PreparedRun, uploaded: Uploaded, counts: &mut WalkCounts) {
        // Key on the walk's SGPR block and run number. Indirect offsets are
        // individual draw arguments and never enter this comparison.
        let key = (uploaded.sgpr_base, i);
        if self.binding_key != Some(key) {
            let base = (uploaded.sgpr_base / 4) as u32;
            let mut push = run.relative_bases.map(|relative| base + relative);
            if run.shaders.fragment == vk::ShaderEXT::null() {
                push[1] = 0;
            }
            self.sink.descriptors(run.layout, run.descriptors.items(), uploaded);
            if run.push { self.sink.push_bases(run.layout, push); }
            counts.push_desc += 1;
            self.binding_key = Some(key);
        }
        if self.index != Some(run.index) {
            self.sink.index(run.index);
            counts.index_binds += 1;
            self.index = Some(run.index);
        }
    }

    fn emit(
        mut self,
        walk: &NativeWalk<'_>,
        scratch: &Scratch,
        ready: Ready,
        mode: Mode,
        price: &mut Price,
    ) -> WalkCounts {
        let mut counts = WalkCounts {
            split_draws: walk.members.len() as u64,
            sgpr_bytes: std::mem::size_of_val(scratch.sgpr.as_slice()) as u64,
            copied_records: ready.uploaded.copied_records,
            copy_bytes: ready.uploaded.copy_bytes,
            uploads: u64::from(mode != Mode::Expanded),
            ring_bytes_walk_max: ready.uploaded.copy_bytes,
            ring_bytes_flip_max: ready.uploaded.flip_bytes,
            ..WalkCounts::default()
        };
        if let Some(rendering) = ready.begin {
            price.phase(STATE, || self.sink.begin_rendering(rendering));
            counts.rendering_begun += 1;
        } else {
            counts.rendering_reused += 1;
        }
        let mut material = None;
        for (i, (input, run)) in walk.runs.iter().zip(&scratch.prepared).enumerate() {
            let derived = scratch.runs[i];
            if material != Some(input.material) {
                counts.binds += price.phase(BINDS, || self.bind_changed(run.shaders));
                let mut state = ready.state.clone();
                state.cull = derived.cull;
                state.front = derived.front;
                let n = price.phase(STATE, || self.apply(state));
                if i == 0 {
                    counts.state_calls_walk += n;
                } else {
                    counts.state_calls_member += n;
                }
                material = Some(input.material);
            }
            price.phase(BINDINGS, || self.bind_run(i, run, ready.uploaded, &mut counts));
            let members = &scratch.members[usize::from(derived.start)..usize::from(derived.end)];
            counts.draw_calls += price.phase(DRAW, || {
                draws(members, mode, ready.uploaded, |draw| self.sink.draw(draw))
            });
        }
        self.sink.invalidate_graphics_binds();
        counts
    }
}

/// C2W.26: the part's emission over a real `DeferSink` on a claimed list, through a device whose command table is the
/// shims alone (`defer::test_device`): no Vulkan, and a command that went to the driver would stop the test.
#[cfg(test)]
mod part_tests {
    use std::cell::Cell;

    use ash::{ext, vk::{self, Handle}};

    use super::super::derive::{DerivedMember, Index, ProgramShape};
    use super::super::emit::Viewport;
    use super::super::part::{self, ClearState, Identity, Live, Preflight, Refusal, Room, RuntimeRoute, Tag};
    use super::super::record_tests::{Fixture, resolved_defaults, title};
    use super::*;
    use crate::gpu::vk::defer::ShaderState;

    const CAPS: Capabilities = Capabilities {
        geometry_shader: true,
        depth_bounds: true,
        depth_clamp: true,
        depth_bias_clamp: true,
        depth_clip: true,
        alpha_to_one: true,
        logic_op: true,
        max_indirect_count: 64,
        draw_indirect_first_instance: true,
        fill_mode_non_solid: true,
        wide_lines: true,
        legacy_vertex_attributes: false, depth_range_unrestricted: true, depth_clip_control: false, provoking_last: false, depth_clamp_control: false, list_restart: false, index_uint8: false, depth_bias_float: false, large_points: false, point_size_range: [1.0, 1.0], line_bresenham: false, line_rectangular: false,
        ..Capabilities::OFF
    };
    const WINDOW: Window = Window { flip: 25, priced: false, max_push: 32, ubo_align: 64 };
    const CBS: [u64; 2] = [0x71, 0x72];
    const ID: Identity = Identity { batch: 1, command_buffer: 0x71, rendering: 3, target: 4 };
    const TAG: Tag = Tag { slot: 2, serial: 9, recording: 12 };
    const HANDLES: u64 = 9;
    const MEMBERS: usize = 4;
    /// The part: members 0 and 1 are in run 0, members 2 and 3 in run 1.
    const RUN_OF: [usize; MEMBERS] = [0, 0, 1, 1];
    const WORDS: DrawWords = DrawWords([6, 2, 0, (-5i32) as u32, 0x20011]);

    struct Store;

    impl ProgramSource for Store {
        fn lookup(&self, key: ProgramShape) -> Option<Program<'_>> {
            let vertex = StagePlan {
                code_hash: 0x1000,
                dwords: 40,
                iface: SgprIface::Push { pc: 0 },
                sgpr_binding: 0,
                words: &[SgprWord { dst: 0, src: Word::Slot { bit: 1, byte: 0 } }],
                resources: &[ResourceRead {
                    kind: ResourceKind::Buffer,
                    location: ResourceLocation::Stream { entry: 0 },
                    binding: 1,
                    info_dst: Some(32),
                    written: Some(false),
                    global: Some(false),
                }],
            };
            Some(Program {
                shaders: GraphicsShaders {
                    vertex: vk::ShaderEXT::from_raw(key.vs_hash),
                    geometry: vk::ShaderEXT::null(),
                    fragment: vk::ShaderEXT::from_raw(key.ps_hash),
                },
                set_layout: vk::DescriptorSetLayout::from_raw(100),
                pipeline_layout: vk::PipelineLayout::from_raw(101),
                plan: ProgramPlan { vertex, pixel: None, empty_vertex_input: true, reads_draw_index: false },
            })
        }
    }

    struct Resources;

    impl ResourceResolver for Resources {
        fn buffer(&self, _: [u32; 4]) -> Option<Resolved<vk::DescriptorBufferInfo>> {
            Some(Resolved {
                descriptor: vk::DescriptorBufferInfo { buffer: vk::Buffer::from_raw(99), offset: 0, range: 512 },
                info: [10, 20, 30, 40],
            })
        }
        fn index(&self, _: Index) -> Option<vk::DescriptorBufferInfo> {
            Some(vk::DescriptorBufferInfo { buffer: vk::Buffer::from_raw(12), offset: 32, range: 512 })
        }
        fn attachment(&self, view: View) -> Option<ResolvedView> {
            Some(ResolvedView { handle: vk::ImageView::from_raw(view.view), layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL })
        }
    }

    struct Staged;

    impl Upload for Staged {
        fn stage(&mut self, _: u64, _: &[u32], _: Option<&[DerivedMember]>, _: &mut Price) -> Result<Uploaded, NotOwned> {
            Ok(Uploaded { sgpr: vk::Buffer::from_raw(3), sgpr_base: 128, sgpr_range: 65536, ..Uploaded::default() })
        }
    }

    /// The part's own commands are the only ones recorded: nothing here opens or closes a rendering instance.
    struct NoSink;

    impl Sink for NoSink {
        fn open_rendering(&self) -> Option<Rendering> { None }
        fn room(&self, _: usize, _: usize) -> Result<(), NotOwned> { Ok(()) }
        fn begin_rendering(&mut self, _: Rendering) { unreachable!() }
        fn bind(&mut self, _: GraphicsShaders) { unreachable!() }
        fn state(&mut self, _: Command) { unreachable!() }
        fn descriptors(&mut self, _: vk::PipelineLayout, _: &[Descriptor], _: Uploaded) { unreachable!() }
        fn push_bases(&mut self, _: vk::PipelineLayout, _: [u32; 2]) { unreachable!() }
        fn index(&mut self, _: IndexBinding) { unreachable!() }
        fn draw(&mut self, _: Draw) { unreachable!() }
        fn invalidate_graphics_binds(&mut self) { unreachable!() }
    }

    /// The test `direct::Device`: the shader-object table is ash's, loaded with every entry missing, so a call
    /// through it (a command for an unclaimed buffer) panics. Claimed buffers never reach it.
    fn direct_device(device: &ash::Device) -> Device {
        unsafe extern "system" fn no_proc(_: vk::Device, _: *const std::ffi::c_char) -> vk::PFN_vkVoidFunction { None }
        let proc: vk::PFN_vkGetDeviceProcAddr = no_proc;
        let instance = unsafe {
            ash::Instance::load_with(
                |name| if name == c"vkGetDeviceProcAddr" { proc as *const std::ffi::c_void } else { std::ptr::null() },
                vk::Instance::null(),
            )
        };
        Device { shaders: ext::shader_object::Device::new(&instance, device), capabilities: CAPS, cache: Default::default(), store: None }
    }

    /// Four members in two runs of the same material, as W's own lowering prepares them.
    fn recorder() -> PartRecorder {
        let mut f = Fixture::new(MEMBERS);
        let mut next = Fixture::new(1);
        let mut run = next.runs.pop().unwrap();
        run.state_address = title(0x1020u64);
        run.material = f.runs[0].material;
        for member in &mut f.members[2..] { member.run = 1; }
        f.runs.push(run);
        let mut scratch = Scratch::new();
        let ready = prepare(&f.walk(), &resolved_defaults(), WINDOW, Mode::Expanded, CAPS, &Store, &Resources, &NoSink,
            &mut scratch, &mut Staged, &mut Price::new(false), &mut None).unwrap();
        let mut later = ready.state.clone();
        later.depth_bias_enable = true;
        later.depth_bias = [2.0f32.to_bits(), 0, (-8.0f32).to_bits()];
        let mut recorder = PartRecorder::new(CAPS);
        recorder.start(ready.uploaded);
        let mut prepared = scratch.prepared.drain(..);
        recorder.push(ready.state.clone(), prepared.next().unwrap());
        recorder.push(later, prepared.next().unwrap());
        assert!(prepared.next().is_none());
        recorder
    }

    fn claim() -> vk::CommandBuffer {
        defer::claim(CBS.map(vk::CommandBuffer::from_raw));
        vk::CommandBuffer::from_raw(CBS[0])
    }

    fn fill() -> defer::RoomSnap { defer::native_snapshot().unwrap() }

    /// Plays the four members into the claimed list, returning what each moved: arena words and ops.
    fn play(rec: &mut PartRecorder, device: &ash::Device, direct: &Device, cb: vk::CommandBuffer) -> [(usize, usize); MEMBERS] {
        let mut price = C2Price::new(false);
        RUN_OF.map(|run| {
            let before = fill();
            assert!(unsafe { rec.issue(cb, device, direct, run, Draw::Expanded(6, 2, 0, -5, 0x20011), &mut price) });
            let after = fill();
            (after.words_len - before.words_len, after.ops_len - before.ops_len)
        })
    }

    #[test]
    fn p7_run_openers_push_arena_words_and_later_members_one_op_and_no_driver_call() {
        if !crate::mem::test_state::isolated(concat!(module_path!(), "::p7_run_openers_push_arena_words_and_later_members_one_op_and_no_driver_call")) {
            return;
        }
        let device = defer::test_device();
        let direct = direct_device(&device);
        let stats = defer::test_stats();
        let mut rec = recorder();
        let cb = claim();
        // Only a run's first member binds. Its words are measured here, not computed: the walk's SGPR block,
        // the state arrays and the push descriptors all go through the arena. The next member of the run adds
        // exactly the draw: no words, one op.
        let moved = play(&mut rec, &device, &direct, cb);
        assert!(moved[0].0 > 0 && moved[0].1 > 1, "{moved:?}");
        assert!(moved[2].0 > 0 && moved[2].1 > 1, "{moved:?}");
        assert_eq!((moved[1], moved[3]), ((0, 1), (0, 1)), "{moved:?}");
        assert_eq!(defer::test_stats(), stats, "a form the lists do not hold, or a command that left the thread");
        // A cut rebinds, even in the middle of a run: the first member after `closed` moves the list as an opener,
        // and the same sequence on a fresh claim moves it by the same words again.
        rec.closed();
        let before = fill();
        assert!(unsafe { rec.issue(cb, &device, &direct, 1, Draw::Expanded(6, 2, 0, -5, 0x20011), &mut C2Price::new(false)) });
        let rebound = fill();
        assert!(rebound.words_len - before.words_len > 0);
        let _ = defer::release();
        let cb = claim();
        let mut again = recorder();
        assert_eq!(play(&mut again, &device, &direct, cb), moved, "the words are a property of the run, not of the list");
        // A run the part does not have records nothing.
        let before = fill();
        assert!(!unsafe { again.issue(cb, &device, &direct, 2, Draw::Expanded(1, 1, 0, 0, 0), &mut C2Price::new(false)) });
        assert_eq!(fill(), before);
        assert_eq!(defer::test_stats(), stats);
        let _ = defer::release();
    }

    /// Whether a state command writes arena words, written as an exhaustive match: a new `Command` is a compile
    /// error here until its words are classified, and the test below measures the classification.
    fn pushes_words(command: &Command) -> bool {
        match command {
            Command::Viewports(..) | Command::Scissors(..) => true,
            Command::Topology(_) | Command::PrimitiveRestart(_) | Command::RasterizerDiscard(_) | Command::Cull(_)
            | Command::Front(_) | Command::LineWidth(_) | Command::DepthBiasEnable(_) | Command::DepthBias(_)
            | Command::DepthTest(_) | Command::DepthWrite(_) | Command::DepthCompare(_) | Command::DepthBoundsTest(_)
            | Command::DepthBounds(_) | Command::StencilTest(_) | Command::StencilOps(..) | Command::StencilCompareMask(..)
            | Command::StencilWriteMask(..) | Command::StencilReference(..) | Command::BlendConstants(_) => false,
            // Empty vertex input: two zero-length arrays.
            Command::VertexInput => false,
            Command::Extension(state) => match state {
                ShaderState::PolygonMode(_) | ShaderState::DepthClamp(_) | ShaderState::DepthClip(_)
                | ShaderState::RasterSamples(_) | ShaderState::SampleMask(..) | ShaderState::AlphaToCoverage(_)
                | ShaderState::AlphaToOne(_) | ShaderState::LogicOpEnable(_) | ShaderState::LogicOp(_)
                | ShaderState::BlendEnable(..) | ShaderState::BlendEquation(..) | ShaderState::ColorWriteMask(..)
                | ShaderState::DepthClipNegativeOneToOne(_) | ShaderState::ProvokingVertex(_) | ShaderState::DepthClampRange(_) | ShaderState::LineRasterizationMode(_)
                | ShaderState::SampleLocationsEnable(_) | ShaderState::SampleLocations { .. } | ShaderState::DepthBiasFloat(_)
                | ShaderState::LineStippleEnable(_) | ShaderState::LineStipple { .. } | ShaderState::DiscardEnable(_) | ShaderState::DiscardMode(_)
                | ShaderState::DiscardRectangles { .. } | ShaderState::ConservativeMode(_) | ShaderState::ExtraOverestimation(_) | ShaderState::DrawMesh(_) => false,
            },
        }
    }

    #[test]
    fn p7_only_the_viewport_and_scissor_arrays_of_the_state_commands_push_arena_words() {
        if !crate::mem::test_state::isolated(concat!(module_path!(), "::p7_only_the_viewport_and_scissor_arrays_of_the_state_commands_push_arena_words")) {
            return;
        }
        let device = defer::test_device();
        let direct = direct_device(&device);
        let face = vk::StencilFaceFlags::FRONT;
        let ops = (vk::StencilOp::KEEP, vk::StencilOp::REPLACE, vk::StencilOp::ZERO, vk::CompareOp::ALWAYS);
        let samples = vk::SampleCountFlags::TYPE_1;
        let commands = [
            Command::Viewports(Viewport::default(), Vec::new()), Command::Scissors(vk::Rect2D::default(), Vec::new()),
            Command::Topology(vk::PrimitiveTopology::TRIANGLE_LIST), Command::PrimitiveRestart(false),
            Command::RasterizerDiscard(false), Command::Cull(vk::CullModeFlags::BACK), Command::Front(vk::FrontFace::CLOCKWISE),
            Command::LineWidth(1f32.to_bits()), Command::DepthBiasEnable(true), Command::DepthBias([1, 2, 3]),
            Command::DepthTest(true), Command::DepthWrite(true), Command::DepthCompare(vk::CompareOp::LESS),
            Command::DepthBoundsTest(false), Command::DepthBounds([0, 1]), Command::StencilTest(true),
            Command::StencilOps(face, ops), Command::StencilCompareMask(face, 0xFF), Command::StencilWriteMask(face, 0xFF),
            Command::StencilReference(face, 1), Command::BlendConstants([0; 4]), Command::VertexInput,
            Command::Extension(ShaderState::PolygonMode(vk::PolygonMode::FILL)), Command::Extension(ShaderState::DepthClamp(0)),
            Command::Extension(ShaderState::DepthClip(1)), Command::Extension(ShaderState::RasterSamples(samples)),
            Command::Extension(ShaderState::SampleMask(samples, [!0; 2])), Command::Extension(ShaderState::AlphaToCoverage(0)),
            Command::Extension(ShaderState::AlphaToOne(0)), Command::Extension(ShaderState::LogicOpEnable(0)),
            Command::Extension(ShaderState::LogicOp(vk::LogicOp::COPY)), Command::Extension(ShaderState::BlendEnable(0, 0)),
            Command::Extension(ShaderState::BlendEquation(0, vk::ColorBlendEquationEXT::default())),
            Command::Extension(ShaderState::ColorWriteMask(0, vk::ColorComponentFlags::RGBA)),
        ];
        let cb = claim();
        let stats = defer::test_stats();
        for command in commands {
            let (expected, before) = (pushes_words(&command), fill());
            unsafe { command.record(cb, &device, direct.shaders.fp()) };
            let after = fill();
            assert_eq!(after.words_len > before.words_len, expected);
            assert_eq!(after.ops_len - before.ops_len, 1);
        }
        assert_eq!(defer::test_stats(), stats);
        let _ = defer::release();
    }

    #[test]
    fn p7_a_reserve_of_exactly_the_measured_words_never_grows_and_one_extra_label_closes_the_part() {
        if !crate::mem::test_state::isolated(concat!(module_path!(), "::p7_a_reserve_of_exactly_the_measured_words_never_grows_and_one_extra_label_closes_the_part")) {
            return;
        }
        let device = defer::test_device();
        let direct = direct_device(&device);
        let stats = defer::test_stats();
        // Measure the part's words once, on a list of its own.
        let cb = claim();
        let moved = play(&mut recorder(), &device, &direct, cb);
        let _ = defer::release();
        let total: usize = moved.iter().map(|(words, _)| words).sum();
        let left = |member: usize| moved[member..].iter().map(|(words, _)| words).sum::<usize>();

        let run = |extra: Option<usize>| {
            let cb = claim();
            let mut rec = recorder();
            let mut price = C2Price::new(false);
            let family = Family { rva: SHADOW_WALK, kind: 0, mask: 1, single_mask: true, draw_index: 0 };
            let Preflight::Prepared(mut prepared) = part::preflight(TAG, family, 0..MEMBERS, ID, ClearState { substitutes_draw: false, pending: false },
                &mut price, |_| Ok((ID, Some(Room::reserve(ID, HANDLES, MEMBERS, total).map_err(part::Stopped::Refused)?))))
            else { panic!("not prepared") };
            let reserved = fill();
            let start = fill();
            let held = Cell::new(0);
            let mut routes = Vec::new();
            for member in 0..MEMBERS {
                // Old traffic spends every spare word of the reservation (a label of 8k - 1 bytes is k words), then one
                // more label is past it and the arena grows.
                if extra == Some(member) {
                    loop {
                        let snap = fill();
                        let spare = snap.words_cap - snap.words_len;
                        if spare == 0 { break; }
                        assert!(defer::label_begin(cb, &"x".repeat(8 * spare.min(1 << 20) - 1)));
                    }
                    assert_eq!((fill().ops_cap, fill().words_cap), (reserved.ops_cap, reserved.words_cap), "the filler outgrew the list");
                    assert!(defer::label_begin(cb, "one more"));
                }
                let words = DrawWords([6, 2, member as u32, (-5i32) as u32, 0x20011]);
                let route = prepared.issue(TAG, member, words, &mut price, |room| {
                    let now = Live { identity: ID, handles: HANDLES, snap: defer::native_snapshot(), words_left: left(member) };
                    room.hold(&now, MEMBERS, member)?;
                    held.set(held.get() + 1);
                    Ok(())
                }, || {
                    assert!(extra.is_none() || member < 2, "a member claimed after the list grew");
                    true
                }, |_, draw, price| {
                    assert!(unsafe { rec.issue(cb, &device, &direct, RUN_OF[member], draw, price) });
                });
                routes.push(route);
                if route == RuntimeRoute::Issued && extra.is_none() {
                    let now = fill();
                    assert_eq!((now.ops_cap, now.words_cap), (reserved.ops_cap, reserved.words_cap), "member {member} grew the list");
                }
            }
            let end = fill();
            let close = prepared.early_close();
            let _ = defer::release();
            (routes, held.get(), end.words_len - start.words_len, close)
        };
        // Reserved exactly: every member issues, the capacities stay the reserve's at each hold, and the list's
        // words moved by exactly what was measured.
        let (routes, held, moved_words, close) = run(None);
        assert_eq!(routes, [RuntimeRoute::Issued; MEMBERS]);
        assert_eq!((held, moved_words, close), (MEMBERS, total, None));
        // One extra label after member 1 spends the spare room and grows the list: the next hold gives `room_grew`,
        // the part closes early by that name, and the claim closure (which now would take a member) is never called.
        let (routes, held, _, close) = run(Some(2));
        assert_eq!(routes[..2], [RuntimeRoute::Issued; 2]);
        assert_eq!(routes[2..], [RuntimeRoute::Old; 2]);
        assert_eq!((held, close), (2, Some(Refusal::RoomGrew)));
        assert_eq!(defer::test_stats(), stats);
    }

    #[test]
    fn an_sgpr_descriptor_is_the_whole_ring_or_a_uniform_range_at_its_offset() {
        let uploaded = Uploaded { sgpr: vk::Buffer::from_raw(3), sgpr_base: 256, sgpr_range: RING_BYTES as u64, ..Uploaded::default() };
        // The storage path is as it was: type, base 0, the whole ring.
        let (ty, info) = sgpr_buffer(SgprBlock::STORAGE, uploaded);
        assert_eq!((ty, info.buffer, info.offset, info.range), (vk::DescriptorType::STORAGE_BUFFER, uploaded.sgpr, 0, 65536));
        // A uniform block: the walk's base plus the stage's byte offset, and its own range.
        let (ty, info) = sgpr_buffer(SgprBlock { uniform: true, offset: 4 * 64, range: 288 }, uploaded);
        assert_eq!((ty, info.buffer, info.offset, info.range), (vk::DescriptorType::UNIFORM_BUFFER, uploaded.sgpr, 256 + 256, 288));
    }
}
