//! Opt-in observation of the game's temporal and post-processing passes.
//! A program match supplies a candidate. Only the versioned path to the
//! selected camera's display image identifies the main scene.

#![allow(dead_code)] // Phase A interfaces. The original renderer never calls them.

use super::ComputeId;
use crate::gpu::native_frame::{
    issue::seam::{BufRef, Generated, GraphicsKey, GraphicsProgram, Surface},
    resolve::TemporalResource,
    resource::{ImageId, Operation, Resource},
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

impl TaaProgram {
    pub(super) fn identify(
        id: ComputeId,
        store_key: u64,
        plan: &Plan,
    ) -> Result<Self, &'static str> {
        use ResKind::{Buffer, Image, Sampler};
        let interface = [
            Buffer, Image, Image, Image, Image, Image, Sampler, Sampler, Image, Image,
        ];
        if !plan.errors.is_empty()
            || plan.resources.len() != interface.len()
            || plan
                .resources
                .iter()
                .zip(interface)
                .enumerate()
                .any(|(i, (resource, kind))| {
                    let read = kind != Sampler && i != OUTPUT;
                    resource.kind != kind
                        || resource.written != (i == OUTPUT)
                        || resource.read != read
                        || resource.atomic
                        || resource.formatted
                })
            || !plan.resources[EXPOSURE].scalar
        {
            return Err("temporal_program_interface_unknown");
        }
        Ok(Self { id, store_key })
    }

    pub(super) fn recorded_output(
        self, writes: &[crate::gpu::native_frame::resource::RecordedWrite],
    ) -> Option<(Operation, Vec<usize>)> {
        let writer = writes.first()?.declaration().op;
        let positions = writes.iter().enumerate().filter_map(|(index, write)| {
            let declaration = write.declaration();
            (declaration.op == writer && declaration.output == OUTPUT as u32).then_some(index)
        }).collect();
        Some((writer, positions))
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
