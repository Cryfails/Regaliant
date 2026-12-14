//! The game's temporal resource associations and optional camera analysis.

#![allow(dead_code)] // Phase A interfaces. The original renderer never calls them.

use super::{Bound, ComputeId};
use crate::gpu::native_frame::{
    images, ranges,
    issue::seam::{BufRef, Ctx, Generated, GraphicsKey, GraphicsProgram, Surface, Use},
    resolve::{self, TemporalResource},
    resource::{Access, Content, Dependency, Evidence, ImageId, Operation, Producer, RecordedWrite, Region, Resource, VersionId, checked_end},
};
use ash::vk;
use rdna::analysis::{Plan, ResKind};

/// Identities supplied by the camera/submit path, independent of flips.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ViewFrame {
    pub(crate) view: u64,
    pub(crate) rendered_frame: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TaaProgram {
    pub(crate) id: ComputeId,
    pub(crate) store_key: u64,
}

// The decoded interface of the observed game TAA family. These are plan
// resource indices, independent of descriptor bindings and program identity.
// Documented in the PC additions plan and the TAA mask source investigation.
const EXPOSURE: usize = 0;
const SCENE: usize = 1;
const DEPTH: usize = 2;
const STENCIL: usize = 3;
const MOTION: usize = 4;
const HISTORY: usize = 5;
const PARTICLES: usize = 8;
const OUTPUT: usize = 9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HistoryPass {
    Colour,
    Mask,
}

impl HistoryPass {
    pub(super) fn identify(plan: &Plan) -> Option<Self> {
        use ResKind::{Buffer, Image, Sampler};
        const COLOUR: &[ResKind] = &[Buffer, Image, Image, Image, Image, Image, Sampler, Sampler, Image, Image];
        const MASK: &[ResKind] = &[Image, Image, Sampler, Image, Sampler, Image, Image, Image];
        let pass = [Self::Colour, Self::Mask].into_iter().find(|pass| {
            let interface = match pass { Self::Colour => COLOUR, Self::Mask => MASK };
            plan.errors.is_empty() && plan.resources.len() == interface.len()
                && plan.resources.iter().zip(interface).enumerate().all(|(slot, (resource, &kind))| {
                    let written = pass.outputs().contains(&slot);
                    resource.kind == kind && resource.written == written
                        && resource.read == (!written && kind != Sampler) && !resource.atomic
                        && !resource.formatted && resource.table.is_none()
                })
        })?;
        (pass != Self::Colour || plan.resources[EXPOSURE].scalar).then_some(pass)
    }

    fn outputs(self) -> &'static [usize] {
        match self {
            Self::Colour => &[OUTPUT],
            Self::Mask => &[6, 7],
        }
    }

    fn reads(self) -> &'static [usize] {
        match self {
            Self::Colour => &[EXPOSURE, SCENE, DEPTH, STENCIL, MOTION, HISTORY, PARTICLES],
            Self::Mask => &[0, 1, 3, HISTORY],
        }
    }

    fn format(self) -> vk::Format {
        match self {
            Self::Colour => vk::Format::R16G16B16A16_SFLOAT,
            Self::Mask => vk::Format::R8G8_UNORM,
        }
    }
}

#[derive(Debug)]
struct OutputVersion {
    region: Region,
    versions: Vec<VersionId>,
}

impl OutputVersion {
    fn check_view(&self, request: Region) -> Result<(), &'static str> {
        let Resource::Image { id, surface, span } = request.resource else {
            return Err("temporal_history_view_changed");
        };
        let Resource::Image { id: expected, surface: prior, span: prior_span } = self.region.resource else {
            return Err("temporal_history_view_changed");
        };
        if id != expected || span != prior_span || surface.format != prior.format
            || surface.aspect != prior.aspect || surface.extent != prior.extent
            || request.bytes != self.region.bytes || request.rect != self.region.rect
            || request.z != self.region.z || request.samples != self.region.samples
        {
            return Err("temporal_history_view_changed");
        }
        Ok(())
    }

    fn check_versions(&self, versions: &[VersionId]) -> Result<(), &'static str> {
        (self.versions == versions).then_some(()).ok_or("temporal_history_version_changed")
    }
}

/// One chain per ordered temporal stream. A new stream still has to prove its
/// initial input. Thereafter only the immediately preceding picture can seed
/// the temporal read. A camera ID does not take part in this proof.
#[derive(Default)]
pub(in crate::gpu::native_frame) struct TemporalChain {
    colour: Option<PublishedTemporal>,
    mask: Option<PublishedTemporal>,
}

struct PublishedTemporal {
    picture: u64,
    operation: Operation,
    inputs: Vec<(usize, Vec<VersionId>)>,
    outputs: Vec<(usize, OutputVersion)>,
}

pub(super) struct TemporalDispatch {
    picture: u64,
    operation: Operation,
    pass: HistoryPass,
    inputs: Vec<(usize, Vec<VersionId>)>,
    history: Region,
}

pub(super) struct RecordedTemporal {
    dispatch: TemporalDispatch,
    expected_ids: usize,
    outputs: Vec<(usize, Region, Vec<usize>)>,
}

impl TemporalChain {
    fn previous(&self, pass: HistoryPass) -> &Option<PublishedTemporal> {
        match pass {
            HistoryPass::Colour => &self.colour,
            HistoryPass::Mask => &self.mask,
        }
    }

    fn previous_output(&self, pass: HistoryPass, picture: u64) -> Result<Option<&OutputVersion>, &'static str> {
        let Some(previous) = self.previous(pass) else { return Ok(None) };
        if previous.picture.checked_add(1) != Some(picture) {
            return Err("temporal_previous_picture_missing");
        }
        Ok(Some(&previous.outputs[0].1))
    }

    /// Call on the actual prepared bindings before recording the dispatch.
    /// The picture ordinal identifies the engine's rendered picture, even
    /// when the window drops it. It is never inferred from a guest address.
    pub(super) fn begin(
        &self, cx: &mut Ctx<'_>, plan: &Plan, bound: &[Bound], operation: Operation, picture: u64,
    ) -> Result<Option<TemporalDispatch>, &'static str> {
        let Some(pass) = HistoryPass::identify(plan) else { return Ok(None) };
        let history = binding_region(cx, bound, HISTORY)?;
        validate_colour(history, pass.format())?;
        let previous = self.previous_output(pass, picture)?;
        let mut inputs = Vec::with_capacity(pass.reads().len());
        for &slot in pass.reads() {
            let region = if slot == HISTORY { history } else { binding_region(cx, bound, slot)? };
            let versions = if slot == HISTORY && previous.is_some() {
                self.pin_output(cx, pass, picture - 1, pass.outputs()[0], region, operation)?
            } else {
                pin_read(cx, operation, region, None)?
            };
            inputs.push((slot, versions));
        }
        Ok(Some(TemporalDispatch { picture, operation, pass, inputs, history }))
    }

    /// Commit only after the common publication transaction succeeds. IDs
    /// use the order of the exact recorded pieces, including split backing.
    pub(super) fn published(&mut self, recorded: RecordedTemporal, ids: &[VersionId]) -> Result<(), &'static str> {
        let TemporalDispatch { picture, operation, pass, inputs, .. } = recorded.dispatch;
        self.previous_output(pass, picture)?;
        if ids.len() != recorded.expected_ids || ids.iter().any(|id| id.0 == 0) {
            return Err("temporal_output_publication_incomplete");
        }
        let outputs = recorded.outputs.into_iter().map(|(slot, region, indices)| {
            let mut versions: Vec<_> = indices.into_iter().map(|index| ids[index]).collect();
            versions.sort_unstable_by_key(|id| id.0);
            versions.dedup();
            (slot, OutputVersion { region, versions })
        }).collect();
        let published = Some(PublishedTemporal { picture, operation, inputs, outputs });
        match pass {
            HistoryPass::Colour => self.colour = published,
            HistoryPass::Mask => self.mask = published,
        }
        Ok(())
    }

    /// Pin the selected sibling for an immediate downstream reader, such
    /// as the colour downsample or the first mask reduction.
    pub(super) fn pin_output(
        &self, cx: &mut Ctx<'_>, pass: HistoryPass, picture: u64, slot: usize,
        region: Region, reader: Operation,
    ) -> Result<Vec<VersionId>, &'static str> {
        let frame = self.previous(pass).as_ref().filter(|frame| frame.picture == picture)
            .ok_or("temporal_output_picture_missing")?;
        let output = frame.outputs.iter().find(|(index, _)| *index == slot)
            .map(|(_, output)| output).ok_or("temporal_output_missing")?;
        pin_read(cx, reader, region, Some(output))
    }

    pub(in crate::gpu::native_frame) fn expected_output(
        &self, picture: u64, surface: Surface, span: super::super::issue::seam::Span,
    ) -> Result<Option<Vec<VersionId>>, &'static str> {
        for frame in [&self.colour, &self.mask].into_iter().flatten().filter(|frame| frame.picture == picture) {
            for (_, output) in &frame.outputs {
                let Resource::Image { surface: prior, span: prior_span, .. } = output.region.resource else { continue };
                if prior_span != span || prior.aspect != surface.aspect || prior.format != surface.format {
                    continue;
                }
                if prior.image != surface.image || prior.extent != surface.extent {
                    return Err("temporal_history_view_changed");
                }
                return Ok(Some(output.versions.clone()));
            }
        }
        Ok(None)
    }
}

impl TemporalDispatch {
    pub(super) fn recorded(self, writes: &[RecordedWrite]) -> Result<RecordedTemporal, &'static str> {
        let mut outputs = Vec::new();
        for &slot in self.pass.outputs() {
            let mut pieces = writes.iter().enumerate().filter(|(_, write)| write.declaration().output as usize == slot);
            let (first, write) = pieces.next().ok_or("temporal_output_missing")?;
            let declaration = write.declaration();
            let region = declaration.reach;
            let surface = validate_colour(region, self.pass.format())?;
            let Resource::Image { id, .. } = region.resource else { unreachable!() };
            let Resource::Image { id: prior, surface: history, .. } = self.history.resource else { unreachable!() };
            if id == prior || (slot == self.pass.outputs()[0] && surface.extent != history.extent)
                || outputs.iter().any(|(_, other, _)| matches!(other, Region { resource: Resource::Image { id: sibling, .. }, .. } if *sibling == id))
                || declaration.op != self.operation
            {
                return Err("temporal_history_or_output_unproved");
            }
            let mut indices = vec![first];
            for (index, write) in pieces {
                if write.declaration().op != self.operation || write.declaration().reach != region {
                    return Err("temporal_output_view_unproved");
                }
                indices.push(index);
            }
            outputs.push((slot, region, indices));
        }
        Ok(RecordedTemporal { dispatch: self, expected_ids: writes.len(), outputs })
    }
}

fn validate_colour(region: Region, format: vk::Format) -> Result<Surface, &'static str> {
    match region.resource {
        Resource::Image { surface, .. } if surface.format == format && surface.aspect == vk::ImageAspectFlags::COLOR => Ok(surface),
        _ => Err("temporal_image_format_unproved"),
    }
}

fn binding_region(cx: &mut Ctx<'_>, bound: &[Bound], slot: usize) -> Result<Region, &'static str> {
    for binding in bound {
        match binding {
            Bound::Buffer { res, placed, written: false, .. } if *res == slot => {
                let versioned = placed.buf.ok_or("temporal_exposure_buffer_missing")?;
                let bytes = placed.range;
                let buffer = ranges::command_buffer_clip(placed.range, versioned, bytes)
                    .ok_or("temporal_exposure_word_unproved")?;
                return Ok(Region { resource: Resource::Buffer(buffer), bytes, rect: None, z: None, samples: None });
            }
            Bound::Image { res, surface, words, written: false, runtime_word: None, .. } if *res == slot => {
                let texture = crate::gpu::desc::Tsharp::decode(words);
                let mip = images::view_base_level(&texture);
                let (layer, count) = images::texture_layers(words);
                if texture.base_level != texture.last_level || count != 1 || surface.is_null()
                    || surface.view == vk::ImageView::null() || surface.extent.depth != 1
                {
                    return Err("temporal_image_view_unproved");
                }
                let mut region = None;
                cx.images.with_history(&mut |history| {
                    let id = history.identity(*surface)?;
                    let layout = history.layout(id, surface.aspect)?;
                    region = Some(ranges::image_cell(id, layout, *surface, mip, layer)?);
                    Ok(())
                })?;
                return region.ok_or("temporal_image_view_unproved");
            }
            _ => {}
        }
    }
    Err("temporal_binding_missing")
}

fn pin_read(
    cx: &mut Ctx<'_>, reader: Operation, region: Region, expected: Option<&OutputVersion>,
) -> Result<Vec<VersionId>, &'static str> {
    if let Some(expected) = expected {
        expected.check_view(region)?;
    }
    let arena = cx.io.arena;
    let access = Access::Gpu { op: reader, usage: Use::Read };
    let runs = resolve::resident_runs(arena, &*cx.images, region)?;
    if arena.visibility()?.check(access, region, &runs)? != Dependency::Ready {
        return Err("temporal_resource_order_pending");
    }
    let mut pieces = Vec::new();
    cx.images.with_history(&mut |history| {
        let mut visit = |piece, version: &super::super::resource::ResourceVersion| {
            let writer = match &version.producer {
                Producer::Gpu { write, .. } => Some(write.declaration().op),
                Producer::Host { .. } => None,
            };
            pieces.push((piece, version.id, writer));
            Ok(())
        };
        if matches!(region.resource, Resource::Image { .. }) {
            history.inspect_image(region, &runs, access, expected.map(|output| output.versions.as_slice()), &mut visit)
        } else {
            history.inspect(region, &runs, access, &mut |piece, evidence| match evidence {
                Evidence::Version(version) => match version.content {
                    Content::Pending { .. } => Err("temporal_resource_pending"),
                    Content::Unknown(why) => Err(why),
                    _ => visit(piece, version),
                },
                Evidence::Blocked(_) => Err("temporal_resource_blocked"),
                Evidence::Missing(why) => Err(why),
            })
        }
    })?;
    if pieces.is_empty() {
        return Err("temporal_resource_version_missing");
    }
    let order = arena.queue_order()?;
    let mut versions: Vec<_> = pieces.iter().map(|&(_, id, _)| id).collect();
    versions.sort_unstable_by_key(|id| id.0);
    versions.dedup();
    if let Some(expected) = expected {
        expected.check_versions(&versions)?;
    }
    for &(_, _, writer) in &pieces {
        if let Some(writer) = writer && order.dependency(writer, access).map_err(|stop| stop.0)? != Dependency::Ready {
            return Err("temporal_resource_order_pending");
        }
    }
    cx.images.with_history(&mut |history| {
        for &(piece, id, _) in &pieces {
            let end = checked_end(piece.bytes)?;
            for &run in &runs {
                let bytes = resolve::backing_bytes(run);
                let base = piece.bytes.base.max(bytes.base);
                let end = end.min(checked_end(bytes)?);
                if base < end {
                    let bytes = super::GuestRange { base, len: end - base };
                    history.revalidate(id, Region { bytes, ..piece }, run.clip(bytes)?, access)?;
                }
            }
            history.retain(id, reader.batch)?;
        }
        Ok(())
    })?;
    Ok(versions)
}

impl TaaProgram {
    pub(super) fn identify(
        id: ComputeId,
        store_key: u64,
        plan: &Plan,
    ) -> Result<Self, &'static str> {
        if HistoryPass::identify(plan) != Some(HistoryPass::Colour) {
            return Err("temporal_program_interface_unknown");
        }
        Ok(Self { id, store_key })
    }

    pub(super) fn recorded_output(
        self, writes: &[crate::gpu::native_frame::resource::RecordedWrite],
    ) -> Option<(Operation, Vec<usize>)> {
        let writer = writes.first()?.declaration().op;
        let positions: Vec<_> = writes.iter().enumerate().filter_map(|(index, write)| {
            let declaration = write.declaration();
            (declaration.op == writer && declaration.output == OUTPUT as u32).then_some(index)
        }).collect();
        (!positions.is_empty()).then_some((writer, positions))
    }

    /// `bound` is indexed by the decoded plan. The output is supplied after
    /// publication, through a proved read of the version this dispatch made.
    /// `exposure_base` is the resolved V# base, before any Vulkan alignment.
    pub(crate) fn inputs<'a>(
        self,
        view: ViewFrame,
        dispatch: Operation,
        bound: &[Option<&'a TemporalResource>],
        exposure_base: u64,
        output: &'a TemporalResource,
    ) -> Result<TemporalInputs<'a>, &'static str> {
        let read = |slot| {
            let resource = binding(bound, slot)?;
            if resource.reader() != dispatch {
                return Err("temporal_binding_wrong_reader");
            }
            Ok(resource)
        };
        let scene = Image::colour(read(SCENE)?, vk::Format::R16G16B16A16_SFLOAT)?;
        let depth = Image::new(read(DEPTH)?, vk::ImageAspectFlags::DEPTH)?;
        let stencil = Image::new(read(STENCIL)?, vk::ImageAspectFlags::STENCIL)?;
        let motion = Image::colour(read(MOTION)?, vk::Format::R16G16_SFLOAT)?;
        let particle_mask = Image::colour(read(PARTICLES)?, vk::Format::R8G8B8A8_UNORM)?;
        let history = Image::colour(read(HISTORY)?, vk::Format::R16G16B16A16_SFLOAT)?;
        let current = Image::colour(output, vk::Format::R16G16B16A16_SFLOAT)?;
        if !matches!(
            depth.surface.format,
            vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT
        ) || stencil.id != depth.id
        {
            return Err("temporal_depth_stencil_unproved");
        }
        if [depth, stencil, motion, particle_mask]
            .iter()
            .any(|image| image.surface.extent != scene.surface.extent)
            || history.surface.extent != current.surface.extent
        {
            return Err("temporal_extent_mismatch");
        }
        if output.producer() != Some((dispatch, OUTPUT as u32))
            || [scene, depth, stencil, motion, particle_mask, history]
                .iter()
                .any(|image| image.id.logical == current.id.logical)
            || scene.id.logical == history.id.logical
        {
            return Err("temporal_history_or_output_unproved");
        }
        let exposure = read(EXPOSURE)?;
        let region = exposure.region();
        let Resource::Buffer(word) = region.resource else {
            return Err("temporal_exposure_buffer_missing");
        };
        let size = size_of::<f32>() as u64;
        if region.bytes.base != exposure_base
            || region.bytes.len != size
            || word.len != size
            || word.buffer == vk::Buffer::null()
            || word.offset.checked_add(size).is_none()
        {
            return Err("temporal_exposure_word_unproved");
        }
        Ok(TemporalInputs {
            program: self,
            view,
            scene_colour: scene,
            depth,
            stencil,
            motion,
            particle_mask,
            exposure: Exposure {
                word,
                resource: exposure,
            },
            history,
            current,
        })
    }
}

fn binding<'a>(
    bound: &[Option<&'a TemporalResource>],
    index: usize,
) -> Result<&'a TemporalResource, &'static str> {
    bound
        .get(index)
        .copied()
        .flatten()
        .ok_or("temporal_binding_missing")
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Image<'a> {
    pub(crate) resource: &'a TemporalResource,
    pub(crate) id: ImageId,
    pub(crate) surface: Surface,
}

impl<'a> Image<'a> {
    fn new(
        resource: &'a TemporalResource,
        aspect: vk::ImageAspectFlags,
    ) -> Result<Self, &'static str> {
        let region = resource.region();
        let Resource::Image { id, surface, span } = region.resource else {
            return Err("temporal_image_binding_missing");
        };
        if surface.image == vk::Image::null()
            || surface.view == vk::ImageView::null()
            || surface.aspect != aspect
            || span.lo != span.hi
            || span.count != 1
            || surface.extent.depth != 1
            || surface.extent.width == 0
            || surface.extent.height == 0
            || region.rect.is_some()
            || region.z.is_some()
            || region.samples.is_some_and(|mask| mask != 1)
        {
            return Err("temporal_image_view_unproved");
        }
        Ok(Self {
            resource,
            id,
            surface,
        })
    }

    fn colour(resource: &'a TemporalResource, format: vk::Format) -> Result<Self, &'static str> {
        let image = Self::new(resource, vk::ImageAspectFlags::COLOR)?;
        if image.surface.format != format {
            return Err("temporal_image_format_unproved");
        }
        Ok(image)
    }
}

/// F32 in the game's current constant buffer. The preparation stage may
/// copy it to a 1x1 texture on the GPU using the same version dependency.
#[derive(Debug)]
pub(crate) struct Exposure<'a> {
    pub(crate) word: BufRef,
    pub(crate) resource: &'a TemporalResource,
}

#[derive(Debug)]
pub(crate) struct TemporalInputs<'a> {
    pub(crate) program: TaaProgram,
    pub(crate) view: ViewFrame,
    pub(crate) scene_colour: Image<'a>,
    pub(crate) depth: Image<'a>,
    pub(crate) stencil: Image<'a>,
    pub(crate) motion: Image<'a>,
    pub(crate) particle_mask: Image<'a>,
    pub(crate) exposure: Exposure<'a>,
    pub(crate) history: Image<'a>,
    pub(crate) current: Image<'a>,
}

impl TemporalInputs<'_> {
    pub(crate) fn continues(&self, previous: &Self) -> bool {
        self.view.view == previous.view.view
            && previous.view.rendered_frame.checked_add(1) == Some(self.view.rendered_frame)
            && self.scene_colour.surface.extent == previous.scene_colour.surface.extent
            && self
                .history
                .resource
                .same_image_contents(previous.current.resource)
    }
}

/// Pixel-stage evidence from the strict graphics selection. `reads` is
/// indexed by the pixel program's plan. The other stages and attachments
/// remain subject to the ordinary draw validation.
pub(crate) struct PixelPass<'a> {
    pub(crate) key: GraphicsKey,
    pub(crate) selected: &'a GraphicsProgram,
    pub(crate) plan: &'a Plan,
    pub(crate) operation: Operation,
    pub(crate) reads: &'a [Option<&'a TemporalResource>],
    pub(crate) output: &'a TemporalResource,
}

impl PixelPass<'_> {
    fn validate(&self) -> Result<usize, &'static str> {
        if self.key.pixel.is_none_or(|pixel| pixel == 0)
            || self
                .selected
                .pixel
                .is_none_or(|pixel| pixel == vk::ShaderEXT::null())
            || self.selected.generated != Generated::No
            || !self.plan.errors.is_empty()
        {
            return Err("temporal_pixel_program_unproved");
        }
        let output = Image::new(self.output, vk::ImageAspectFlags::COLOR)?;
        if self
            .output
            .producer()
            .is_none_or(|(writer, _)| writer != self.operation)
        {
            return Err("temporal_composite_output_unproved");
        }
        let mut images = 0;
        for (index, resource) in self.plan.resources.iter().enumerate() {
            if resource.written || resource.kind == ResKind::ImageTable {
                return Err("temporal_pixel_program_interface_unknown");
            }
            if resource.kind == ResKind::Image && resource.read {
                let read = binding(self.reads, index)?;
                let Resource::Image { id, .. } = read.region().resource else {
                    return Err("temporal_composite_binding_unproved");
                };
                if read.reader() != self.operation || id.logical == output.id.logical {
                    return Err("temporal_composite_binding_unproved");
                }
                images += 1;
            }
        }
        Ok(images)
    }

    fn reads(&self, source: &TemporalResource) -> bool {
        self.plan
            .resources
            .iter()
            .zip(self.reads)
            .any(|(resource, bound)| {
                resource.kind == ResKind::Image
                    && resource.read
                    && bound.is_some_and(|read| read.same_image_contents(source))
            })
    }
}

/// Proven sources supplied by the post-processing producers. A format or
/// a same-sized input alone cannot tell bloom, depth of field and UI apart.
pub(crate) struct PostProcessSources<'a> {
    pub(crate) bloom: &'a TemporalResource,
    pub(crate) depth_of_field: &'a TemporalResource,
    pub(crate) ui_layer: &'a TemporalResource,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct DisplayPasses {
    pub(crate) temporal: TaaProgram,
    pub(crate) scene_composite: GraphicsKey,
    pub(crate) final_composite: GraphicsKey,
}

pub(crate) fn identify_display(
    inputs: &TemporalInputs<'_>,
    display_view: ViewFrame,
    scene: &PixelPass<'_>,
    final_pass: &PixelPass<'_>,
    sources: PostProcessSources<'_>,
    presented: &TemporalResource,
) -> Result<DisplayPasses, &'static str> {
    if inputs.view != display_view {
        return Err("temporal_display_view_mismatch");
    }
    let scene_inputs = [
        inputs.current.resource,
        sources.bloom,
        sources.depth_of_field,
    ];
    if scene.validate()? < scene_inputs.len()
        || scene_inputs[0].same_image_contents(scene_inputs[1])
        || scene_inputs[0].same_image_contents(scene_inputs[2])
        || scene_inputs[1].same_image_contents(scene_inputs[2])
        || !scene_inputs.iter().all(|resource| scene.reads(resource))
    {
        return Err("temporal_scene_composite_unproved");
    }
    if final_pass.validate()? != 2
        || scene.output.same_image_contents(sources.ui_layer)
        || !final_pass.reads(scene.output)
        || !final_pass.reads(sources.ui_layer)
        || !final_pass.output.same_image_contents(presented)
    {
        return Err("temporal_final_composite_unproved");
    }
    Ok(DisplayPasses {
        temporal: inputs.program,
        scene_composite: scene.key,
        final_composite: final_pass.key,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::{
        compute::{At, ComputeSpec, GuestRange},
        forms,
        issue::seam::Span,
        resource::{Batch, Region, Timeline, VersionId},
    };
    use ash::vk::Handle;
    use std::num::NonZeroU64;

    const HDR: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
    const DEPTH_STENCIL: vk::Format = vk::Format::D32_SFLOAT_S8_UINT;
    const COLOR: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;

    fn resource_plan(kind: ResKind, written: bool) -> rdna::analysis::Resource {
        rdna::analysis::Resource {
            kind,
            dwords: Vec::new(),
            written,
            read: !written && kind != ResKind::Sampler,
            formatted: false,
            atomic: false,
            table: None,
            extent: None,
            proven_extent: None,
            proven_index: 0,
            proven_voffset: 0,
            proven_soffset: 0,
            scalar: kind == ResKind::Buffer,
        }
    }

    fn plan() -> Plan {
        use ResKind::{Buffer, Image, Sampler};
        let resources = [
            Buffer, Image, Image, Image, Image, Image, Sampler, Sampler, Image, Image,
        ]
        .into_iter()
        .enumerate()
        .map(|(i, kind)| resource_plan(kind, i == 9))
        .collect();
        Plan {
            resources,
            ..Default::default()
        }
    }

    fn program(n: u64, plan: &Plan) -> Result<TaaProgram, &'static str> {
        TaaProgram::identify(
            ComputeId {
                cs: NonZeroU64::new(n).unwrap(),
                spec: ComputeSpec { wave64: false },
            },
            n + 10,
            plan,
        )
    }

    fn op(seq: u64) -> Operation {
        Operation {
            at: At {
                queue: 0,
                submit: seq,
                packet: 0,
                seq,
            },
            batch: Batch {
                timeline: Timeline::Queue(0),
                value: seq,
            },
            recording: seq,
            ordinal: 0,
        }
    }

    fn image(
        id: u64,
        version: u64,
        reader: Operation,
        producer: Option<(Operation, u32)>,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
    ) -> TemporalResource {
        let base = id * 4096;
        let span = Span {
            base,
            lo: 0,
            hi: 0,
            first: 0,
            count: 1,
        };
        let surface = Surface {
            base,
            image: vk::Image::from_raw(id),
            view: vk::ImageView::from_raw(version),
            format,
            aspect,
            extent: vk::Extent3D {
                width: 160,
                height: 90,
                depth: 1,
            },
            image_aspect: aspect,
        };
        let request = Region {
            resource: Resource::Image {
                id: ImageId {
                    logical: id,
                    incarnation: 1,
                },
                surface,
                span,
            },
            bytes: GuestRange { base, len: 4096 },
            rect: None,
            z: None,
            samples: None,
        };
        TemporalResource::fixture(request, reader, producer, vec![VersionId(version)])
    }

    fn colour(
        id: u64,
        version: u64,
        reader: Operation,
        producer: Option<(Operation, u32)>,
    ) -> TemporalResource {
        image(id, version, reader, producer, HDR, COLOR)
    }

    #[test]
    fn w8_temporal_links_two_output_slots_across_rotating_pictures() {
        use ResKind::{Image, Sampler};
        use crate::gpu::native_frame::{
            issue::seam::RangeMark,
            resource::{Backing, Coverage, Storage, Store, WriteDeclaration},
        };
        let plan = Plan {
            resources: [Image, Image, Sampler, Image, Sampler, Image, Image, Image]
                .into_iter().enumerate().map(|(slot, kind)| resource_plan(kind, slot >= 6)).collect(),
            ..Default::default()
        };
        assert_eq!(HistoryPass::identify(&plan), Some(HistoryPass::Mask));
        let region = |id| image(id, 1, op(1), None, vk::Format::R8G8_UNORM, COLOR).region();
        let make_write = |operation, output, region: Region| {
            let backing = Backing {
                allocation: region.bytes.base,
                storage: Storage::Owned { bytes: region.bytes, offset: 0, lifetime: 1 },
                mark: RangeMark { touched: 0, image: 0, cp: 0, map: 0, copies: 0 },
                watch: 0,
            };
            let declaration = WriteDeclaration {
                op: operation, output, usage: Use::Write, reach: region,
                load: Coverage::None, overwrite: Coverage::Whole,
            };
            RecordedWrite::fixture(declaration, backing, Store { region, overwrite: Coverage::Whole, content: Content::Native, origin: None })
        };
        let mut chain = TemporalChain::default();
        for picture in 1..=3 {
            let operation = op(picture);
            let input = region(1 + picture % 2);
            let next = region(2 - picture % 2);
            let reduce = region(3);
            let prior = chain.previous_output(HistoryPass::Mask, picture).unwrap();
            if let Some(prior) = prior {
                prior.check_view(input).unwrap();
                prior.check_versions(&[VersionId((picture - 1) * 10)]).unwrap();
                assert_eq!(prior.check_versions(&[VersionId(picture * 10)]), Err("temporal_history_version_changed"));
                let Resource::Image { id, surface, span } = input.resource else { unreachable!() };
                let replacement = Region {
                    resource: Resource::Image { id: ImageId { incarnation: 2, ..id }, surface, span },
                    ..input
                };
                assert_eq!(prior.check_view(replacement), Err("temporal_history_view_changed"));
            }
            let make_dispatch = || TemporalDispatch {
                picture, operation, pass: HistoryPass::Mask, history: input,
                inputs: vec![(HISTORY, vec![VersionId((picture - 1) * 10)])],
            };
            assert_eq!(
                make_dispatch().recorded(&[make_write(operation, 6, next)]).err(),
                Some("temporal_output_missing"),
            );
            // Output order in the recorder does not determine which output is history.
            let writes = [make_write(operation, 7, reduce), make_write(operation, 6, next)];
            let ids = [VersionId(picture * 10 + 1), VersionId(picture * 10)];
            assert_eq!(
                chain.published(make_dispatch().recorded(&writes).unwrap(), &ids[..1]),
                Err("temporal_output_publication_incomplete"),
            );
            chain.published(make_dispatch().recorded(&writes).unwrap(), &ids).unwrap();
            let published = chain.mask.as_ref().unwrap();
            assert_eq!(published.operation, operation);
            assert_eq!(published.inputs[0].0, HISTORY);
            assert_eq!(published.outputs[0].0, 6);
            assert_eq!(published.outputs[0].1.versions, [ids[1]]);
            assert_eq!(published.outputs[1].0, 7);
            assert_eq!(published.outputs[1].1.versions, [ids[0]]);
            assert_eq!(chain.previous_output(HistoryPass::Mask, picture + 2).err(), Some("temporal_previous_picture_missing"));
        }
    }

    struct TaaFixture {
        view: ViewFrame,
        dispatch: Operation,
        exposure: TemporalResource,
        scene: TemporalResource,
        depth: TemporalResource,
        stencil: TemporalResource,
        motion: TemporalResource,
        history: TemporalResource,
        particles: TemporalResource,
        output: TemporalResource,
    }

    impl TaaFixture {
        fn new(frame: u64, history: (u64, u64), output: (u64, u64)) -> Self {
            let dispatch = op(frame * 10);
            let exposure = TemporalResource::fixture(
                Region {
                    resource: Resource::Buffer(BufRef {
                        buffer: vk::Buffer::from_raw(1),
                        offset: 12,
                        len: 4,
                    }),
                    bytes: GuestRange { base: 100, len: 4 },
                    rect: None,
                    z: None,
                    samples: None,
                },
                dispatch,
                None,
                vec![VersionId(40)],
            );
            Self {
                view: ViewFrame {
                    view: 1,
                    rendered_frame: frame,
                },
                dispatch,
                exposure,
                scene: colour(1, 41, dispatch, None),
                depth: image(
                    2,
                    42,
                    dispatch,
                    None,
                    DEPTH_STENCIL,
                    vk::ImageAspectFlags::DEPTH,
                ),
                stencil: image(
                    2,
                    43,
                    dispatch,
                    None,
                    DEPTH_STENCIL,
                    vk::ImageAspectFlags::STENCIL,
                ),
                motion: image(4, 44, dispatch, None, vk::Format::R16G16_SFLOAT, COLOR),
                history: colour(history.0, history.1, dispatch, None),
                particles: image(8, 45, dispatch, None, vk::Format::R8G8B8A8_UNORM, COLOR),
                output: colour(output.0, output.1, op(frame * 10 + 1), Some((dispatch, 9))),
            }
        }

        fn bound(&self) -> [Option<&TemporalResource>; 9] {
            [
                Some(&self.exposure),
                Some(&self.scene),
                Some(&self.depth),
                Some(&self.stencil),
                Some(&self.motion),
                Some(&self.history),
                None,
                None,
                Some(&self.particles),
            ]
        }

        fn inputs(&self, taa: TaaProgram) -> TemporalInputs<'_> {
            taa.inputs(self.view, self.dispatch, &self.bound(), 100, &self.output)
                .unwrap()
        }
    }

    #[test]
    fn taa_interface_and_ping_pong_follow_resource_versions() {
        let mut layout = plan();
        let first_program = program(1, &layout).unwrap();
        let second_program = program(2, &layout).unwrap();
        layout.resources[8].written = true;
        assert_eq!(
            program(3, &layout),
            Err("temporal_program_interface_unknown")
        );

        let first = TaaFixture::new(1, (5, 50), (9, 51));
        let second = TaaFixture::new(2, (9, 51), (5, 52));
        let a = first.inputs(first_program);
        let b = second.inputs(second_program);
        assert_eq!(b.exposure.word.offset, 12);
        assert_eq!(b.motion.surface.format, vk::Format::R16G16_SFLOAT);
        assert_eq!(b.particle_mask.surface.format, vk::Format::R8G8B8A8_UNORM);
        assert!(b.continues(&a));
        assert!(!b.continues(&b));
        let stale = TaaFixture::new(2, (9, 49), (5, 52));
        assert!(!stale.inputs(second_program).continues(&a));
        assert_eq!(
            second_program
                .inputs(
                    second.view,
                    second.dispatch,
                    &second.bound(),
                    104,
                    &second.output
                )
                .unwrap_err(),
            "temporal_exposure_word_unproved"
        );
    }

    fn graphics_key(pixel: u64) -> GraphicsKey {
        GraphicsKey {
            vertex: 1,
            pixel: Some(pixel),
            instance_slot: None,
            key: Some(pixel + 100),
            rt: None,
        }
    }

    #[test]
    fn final_variants_follow_display_edges_and_ignore_a_preview() {
        let fixture = TaaFixture::new(1, (5, 50), (9, 51));
        let inputs = fixture.inputs(program(3, &plan()).unwrap());
        let scene_op = op(11);
        let final_op = op(12);
        let bloom = colour(10, 60, scene_op, None);
        let dof = colour(11, 61, scene_op, None);
        let scene_output = colour(12, 62, final_op, Some((scene_op, 0)));
        let ui_layer = colour(13, 63, final_op, None);
        let final_output = colour(14, 64, op(13), Some((final_op, 0)));
        let wrong_display = colour(14, 65, op(13), Some((final_op, 0)));
        let selected = forms::tests::base();
        let scene_plan = Plan {
            resources: vec![resource_plan(ResKind::Image, false); 3],
            ..Default::default()
        };
        let final_plan = Plan {
            resources: vec![resource_plan(ResKind::Image, false); 2],
            ..Default::default()
        };
        let scene = PixelPass {
            key: graphics_key(8),
            selected: &selected,
            plan: &scene_plan,
            operation: scene_op,
            reads: &[Some(&dof), Some(&fixture.output), Some(&bloom)],
            output: &scene_output,
        };
        let sources = || PostProcessSources {
            bloom: &bloom,
            depth_of_field: &dof,
            ui_layer: &ui_layer,
        };
        for (pixel, reads) in [
            (9, [Some(&ui_layer), Some(&scene_output)]),
            (10, [Some(&scene_output), Some(&ui_layer)]),
        ] {
            let final_pass = PixelPass {
                key: graphics_key(pixel),
                selected: &selected,
                plan: &final_plan,
                operation: final_op,
                reads: &reads,
                output: &final_output,
            };
            let result = identify_display(
                &inputs,
                inputs.view,
                &scene,
                &final_pass,
                sources(),
                &final_output,
            )
            .unwrap();
            assert_eq!(result.final_composite, graphics_key(pixel));
            let preview = ViewFrame {
                view: 2,
                ..inputs.view
            };
            assert_eq!(
                identify_display(
                    &inputs,
                    preview,
                    &scene,
                    &final_pass,
                    sources(),
                    &final_output
                ),
                Err("temporal_display_view_mismatch")
            );
            assert_eq!(
                identify_display(
                    &inputs,
                    inputs.view,
                    &scene,
                    &final_pass,
                    sources(),
                    &wrong_display
                ),
                Err("temporal_final_composite_unproved")
            );
        }
    }
}
