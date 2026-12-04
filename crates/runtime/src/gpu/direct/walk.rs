//! Recorder-owned command sink and per-member native draw emission.

use ash::vk;

use super::bindings::*;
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
pub(super) struct IndexBinding {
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
        fn info(v: Option<ResolvedView>) -> vk::RenderingAttachmentInfo<'static> {
            let (handle, layout) = v.map_or((vk::ImageView::null(), vk::ImageLayout::UNDEFINED), |v| {
                (v.handle, v.layout)
            });
            vk::RenderingAttachmentInfo::default()
                .image_view(handle)
                .image_layout(layout)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
        }
        let colors = rendering.colors.map(info);
        let ds = info(rendering.depth_stencil.map(|(view, _)| view));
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
        let stages = [Stage::VERTEX, Stage::FRAGMENT, Stage::GEOMETRY];
        let handles = [shaders.vertex, shaders.fragment, shaders.geometry];
        let len = 2 + usize::from(self.direct.capabilities.geometry_shader);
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
                Descriptor::Sgpr(_) => {
                    *buf = vk::DescriptorBufferInfo {
                        buffer: uploaded.sgpr,
                        offset: 0,
                        range: uploaded.sgpr_range,
                    }
                }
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
                Descriptor::Sgpr(_) | Descriptor::Buffer(..) => write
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

pub(super) struct PreparedRun {
    shaders: GraphicsShaders,
    layout: vk::PipelineLayout,
    descriptors: Descriptors,
    relative_bases: [u32; 2],
    index: IndexBinding,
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
                sink.push_bases(run.layout, push);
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
}

/// Construct once per recorder, before any measured work.
#[cfg(test)]
pub struct Scratch {
    runs: Box<[DerivedRun]>,
    members: Box<[DerivedMember]>,
    pub(super) prepared: Vec<PreparedRun>,
    sgpr: Vec<u32>,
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
            prepare_run(input, run, program, resolver, &mut scratch.sgpr, window.max_push)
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
    for (i, stage) in [Some(program.plan.vertex), program.plan.pixel].into_iter().enumerate() {
        let Some(stage) = stage else { continue };
        if usize::from(stage.sgpr_pc) != i * 4 || u32::from(stage.dwords) < rdna::translate::SGPR_DATA_USER {
            return Err(NotOwned::reason("program_sgpr_layout"));
        }
        let start = sgpr.len();
        let end = start + usize::from(stage.dwords);
        if end > RING_BYTES / 4 {
            return Err(NotOwned::reason("sgpr_walk_capacity"));
        }
        sgpr.resize(end, 0);
        lower_stage(
            input,
            run,
            stage,
            resolver,
            &mut sgpr[start..end],
            &mut descriptors,
            max_push,
        )?;
        relative_bases[i] = start as u32;
    }
    Ok(PreparedRun {
        shaders: program.shaders,
        layout: program.pipeline_layout,
        descriptors,
        relative_bases,
        index,
    })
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
            self.sink.push_bases(run.layout, push);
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
