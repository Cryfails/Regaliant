//! The multisample plane move of the depth lend: a multisampled depth image's depth or stencil plane to the multisampled colour image that
//! holds the plane (the export, `planes.rs::depth_plane_to_colour`) and back (the import, a depth bind over the written colour image).
//!
//! Why a route of its own. The single-sample swap goes through a buffer (`vkCmdCopyImageToBuffer` and `vkCmdCopyBufferToImage`); Vulkan
//! gives those a one-sample image only (VUID-vkCmdCopyImageToBuffer-srcImage-00188, VUID-vkCmdCopyBufferToImage-dstImage-00205), so a
//! multisampled plane cannot take it. A Vulkan engine moves the samples one of two ways, and this module has both, picked by what the
//! device offers (`route`; nothing is keyed to a card, a vendor or a driver, only to the device's report):
//!
//! 1. COPY. With `VK_KHR_maintenance8` enabled, "individual aspects of depth-stencil formats are size-compatible with certain single-component
//!    color formats when performing bit-wise copy operations" (Vulkan Formats, "Compatible Formats for Depth-Stencil to/from Color Copies":
//!    32-bit depth with R32_SFLOAT, R32_SINT, R32_UINT; 16-bit depth with R16_SFLOAT, R16_UNORM, R16_SNORM, R16_UINT, R16_SINT; 8-bit
//!    stencil with R8_UINT, R8_SINT, R8_UNORM, R8_SNORM). `vkCmdCopyImage` between images of the same sample count (VUID-vkCmdCopyImage-
//!    srcImage-00136) moves every sample, bit for bit, and sample `i` of the source is sample `i` of the destination. One command per plane,
//!    all layers (a multisampled image has one level, VUID-VkImageCreateInfo-samples-02257). Exact for every value: no float is read.
//!    A copy of a depth aspect needs the graphics queue (VUID-vkCmdCopyImage-commandBuffer-12449).
//! 2. PASS. A full-screen triangle at sample rate (`sampleShadingEnable`, `minSampleShading` 1, Vulkan Rasterization, Sample Shading) whose
//!    fragment reads sample `SampleId` of the source with `OpImageFetch` and its `Sample` operand and writes it as a colour (the export) or
//!    as the stencil reference (the import, `FragStencilRefEXT`, VK_EXT_shader_stencil_export). Without `sampleRateShading` the same
//!    shader runs once per sample: one draw with `pSampleMask = 1 << i` (Vulkan Fragment Operations, Sample Mask Test: bit `i` is sample
//!    `i`) reading sample `i` from a push word. Without stencil export the import is the bit route the depth restore uses: the stencil is
//!    cleared to 0, then eight draws with write mask `1 << b` and reference 0xFF discard where bit `b` of the byte is clear (Vulkan Stencil
//!    Test: REPLACE writes the reference under the write mask). Every sample keeps its index; no sample position is ever computed.
//!    The pass moves values through a shader, so it serves only the planes whose conversion Vulkan defines as exact: a 32-bit float depth
//!    plane to R32_SFLOAT, R32_UINT or R32_SINT on a device that preserves denormals and signed zero, infinity and NaN of 32-bit floats
//!    (`float32_exact`; SPIR-V environment, Precision: "any denormalized floating-point value input into a shader ... may be flushed to
//!    zero", `DenormPreserve` keeps it) and the 8-bit stencil byte through R8_UINT (every byte is exact: an unsigned integer in range).
//!    Not served by the pass, each a named refusal: a 16-bit or 24-bit depth plane (a sampled UNORM depth is a float `c / (2^n - 1)` and a
//!    float to UNORM write "returns one of the two ... closest" values, so exactness is unproven: `image_msaa_plane_unorm_inexact`; the copy
//!    route is exact), a 32-bit depth IMPORT (writing `FragDepth` sets `zf`, and without depth clamp a `zf` outside `[zmin, zmax]` "is poison",
//!    Vulkan Fragment Operations, Depth Clamping and Range Adjustment: a NaN or an infinity is never in range, and no CPU read of the colour
//!    plane may prove it holds none: `image_msaa_plane_depth_nonfinite`), a stencil byte to or from an R8 format other than UINT (a conversion
//!    this text of the specification does not define as exact: `image_msaa_plane_conversion_unproven`).
//!
//! The stencil copy. The stencil plane does not take the copy even where `VK_KHR_maintenance8` is enabled; it takes the pass (R8_UINT only,
//! every byte exact) or is refused by name. The route test `fixm6dimp4_route_spelled_out_cases` holds it; the reason is a run of this piece's probe: on the one
//! device the lane could run on, which enables maintenance8, a `vkCmdCopyImage` of a colour R8_UINT multisample image into the stencil aspect
//! of a multisample D32_SFLOAT_S8_UINT image (the form Vulkan's "Compatible Formats for Depth-Stencil to/from Color Copies" lists) completed
//! its submit and then lost the device at the next one, at 2 samples; the same copies of the depth aspect, the same images, and the pass for the
//! stencil, ran clean. A route the device report offers and a run does not bear out stays unproven, and an unproven route is a named refusal
//! (`image_msaa_plane_conversion_unproven` for a format only the copy could serve, `image_msaa_copy_unserved` where the pass is not offered),
//! never a copy that may take the device down. The depth aspect copy is device-tested here at 2, 4 and 8 samples.
//!
//! The export of a multisampled plane is reached through a store through a multisampled T# (a storage T# of type 14 or 15 over the depth plane).
//! That store no longer stops at the decode (`texture_msaa_store_unmodeled` has no producer since covmsaast: the translator writes a multisampled
//! storage image with the `Sample` operand, and the view is gated by `msaaimg::store_view_refusal`), so the export is reached; the import (a
//! written multisampled plane image bound as depth) was reachable before.
//!
//! Cost. Per swap of a multisampled plane: the COPY route is one `vkCmdCopyImage` (1920x1080 4x D32: 33 MB read and written; stencil 8 MB
//! each way), no buffer; the PASS route is, per layer, one draw (sample rate) or N draws, and for the stencil bit route one clear and 8
//! draws (times N without sample rate). CPU: one `route` match on a copyable struct, and per pipeline one map lookup. Pipelines and their
//! fragment modules are made at the first use of each key and kept for the process; a frame with no multisampled plane swap pays nothing.
use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::hostlife::vk_lost;
use crate::gpu::native_frame::issue::barrier::{Held, LocChain, Subresources};
use crate::gpu::native_frame::msaa;
use crate::gpu::native_pass::direct::{device::set_sample_locations, work::{DeviceWork, Site}};
use rdna::kernels::plane_samples::{self as shaders, Output, Source};
use std::sync::{Mutex, OnceLock};

/// What the device offers the multisample plane move: the device's own report, or the made-up one of a test. Pure data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) struct PlaneMsaaOffer {
    /// `VK_KHR_maintenance8` with its feature, enabled (`Report::depth_color_copy`): depth-stencil aspects copy bit-wise to and from colour.
    pub copy: bool,
    /// `sampleRateShading` enabled: one draw serves every sample.
    pub sample_rate: bool,
    /// `VK_EXT_shader_stencil_export`: the fragment writes the stencil reference.
    pub stencil_export: bool,
    /// `shaderDenormPreserveFloat32` and `shaderSignedZeroInfNanPreserveFloat32`: a float that only passes through keeps its bits.
    pub float32_exact: bool,
    /// `VK_KHR_push_descriptor` with `maxPushDescriptors` of at least 1: the pass binds its source image without a descriptor pool.
    pub push_descriptor: bool,
    /// The colour formats of the move (R32_SFLOAT, R32_SINT, R32_UINT, R8_UINT) carry `COLOR_ATTACHMENT` and `SAMPLED_IMAGE` with optimal tiling
    /// (Vulkan, Mandatory Format Support lists both; the guard is the device's own format report).
    pub attachment: bool,
}

impl PlaneMsaaOffer {
    /// A device that offers nothing: every multisample plane move is `image_msaa_copy_unserved`.
    pub const NONE: Self = Self { copy: false, sample_rate: false, stencil_export: false, float32_exact: false, push_descriptor: false, attachment: false };

    /// What a device report offers. `attachment` is the format report's (`device_offer` reads it from the device; a test says it).
    pub fn of_report(report: &crate::gpu::offer::Report, attachment: bool) -> Self {
        let [snz, denorm, ..] = report.limits.shader_float_controls;
        Self {
            copy: report.depth_color_copy(),
            sample_rate: report.features.sample_rate_shading,
            stencil_export: report.extensions.contains("VK_EXT_shader_stencil_export"),
            float32_exact: snz & 2 != 0 && denorm & 2 != 0,
            push_descriptor: report.limits.max_push_descriptors >= 1,
            attachment,
        }
    }

    /// The device's offer, read once. No device report: nothing offered.
    pub fn of_device() -> Self {
        static OFFER: OnceLock<PlaneMsaaOffer> = OnceLock::new();
        *OFFER.get_or_init(|| {
            let Some(offer) = crate::gpu::offer::shader_current() else { return Self::NONE };
            let c = ctx();
            let need = vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::SAMPLED_IMAGE;
            let attachment = [vk::Format::R32_SFLOAT, vk::Format::R32_SINT, vk::Format::R32_UINT, vk::Format::R8_UINT].into_iter()
                .all(|f| unsafe { c.instance.get_physical_device_format_properties(c.pdev, f) }.optimal_tiling_features.contains(need));
            Self::of_report(&offer.report, attachment)
        })
    }
}

/// Which way a plane moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum Dir {
    /// The depth image's plane goes to the colour image.
    Export,
    /// The colour image's bytes go into the depth image's plane.
    Import,
}

/// How a plane moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum Route {
    Copy,
    Pass {
        /// One draw with sample-rate shading (else one draw per sample with a sample mask).
        sample_rate: bool,
        /// The stencil import writes the reference from the fragment (else the eight-bit route).
        stencil_ref: bool,
    },
}

/// Vulkan Formats, "Compatible Formats for Depth-Stencil to/from Color Copies": whether the colour format is listed for the plane of the depth format.
pub(super) fn pair_listed(plane: DsPlane, depth_format: vk::Format, colour: vk::Format) -> bool {
    use vk::Format as F;
    match plane {
        DsPlane::Depth => match depth_format {
            F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT | F::X8_D24_UNORM_PACK32 | F::D24_UNORM_S8_UINT => matches!(colour, F::R32_SFLOAT | F::R32_SINT | F::R32_UINT),
            F::D16_UNORM | F::D16_UNORM_S8_UINT => matches!(colour, F::R16_SFLOAT | F::R16_UNORM | F::R16_SNORM | F::R16_UINT | F::R16_SINT),
            _ => false,
        },
        DsPlane::Stencil => matches!(depth_format, F::S8_UINT | F::D16_UNORM_S8_UINT | F::D24_UNORM_S8_UINT | F::D32_SFLOAT_S8_UINT)
            && matches!(colour, F::R8_UINT | F::R8_SINT | F::R8_UNORM | F::R8_SNORM),
    }
}

/// The route of one plane of `samples` samples between a depth image of `depth_format` and a colour image of `colour_format`, or the name of why
/// there is none. Pure: the offer is the device's report (or a test's), nothing else decides. Order of the refusals: the count, the format pair,
/// then the route (copy first, then the pass with its own refusals).
pub(in crate::gpu::native_frame::images) fn route(offer: PlaneMsaaOffer, dir: Dir, plane: DsPlane, depth_format: vk::Format, colour_format: vk::Format, samples: u32) -> Result<Route, &'static str> {
    if msaaimg::count_flag(samples).is_none() {
        return Err(name::IMAGE_MSAA_COPY);
    }
    if !pair_listed(plane, depth_format, colour_format) {
        return Err(name::IMAGE_MSAA_PLANE_FORMAT);
    }
    // The stencil plane never takes the copy: see the module text ("The stencil copy"). Its pass is exact for every byte.
    if offer.copy && plane == DsPlane::Depth {
        return Ok(Route::Copy);
    }
    if !offer.push_descriptor {
        return Err(name::IMAGE_MSAA_COPY);
    }
    match plane {
        DsPlane::Depth => {
            if !matches!(depth_format, vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT) {
                return Err(name::IMAGE_MSAA_PLANE_UNORM);
            }
            if dir == Dir::Import {
                return Err(name::IMAGE_MSAA_PLANE_DEPTH);
            }
            if !offer.float32_exact {
                return Err(name::IMAGE_MSAA_PLANE_FLOAT);
            }
            if !offer.attachment {
                return Err(name::IMAGE_MSAA_PLANE_ATTACHMENT);
            }
            Ok(Route::Pass { sample_rate: offer.sample_rate, stencil_ref: false })
        }
        DsPlane::Stencil => {
            if colour_format != vk::Format::R8_UINT {
                return Err(name::IMAGE_MSAA_PLANE_CONVERSION);
            }
            if !offer.attachment {
                return Err(name::IMAGE_MSAA_PLANE_ATTACHMENT);
            }
            Ok(Route::Pass { sample_rate: offer.sample_rate, stencil_ref: dir == Dir::Import && offer.stencil_export })
        }
    }
}

/// One side of a plane move: the image as the entry holds it.
#[derive(Clone, Copy, Debug)]
pub(in crate::gpu::native_frame::images) struct Side {
    pub image: vk::Image,
    /// Every aspect of the image (the recorder tracks the image's layout by them).
    pub aspect: vk::ImageAspectFlags,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
}

impl Side {
    pub fn of(e: &Entry) -> Side {
        Side { image: e.image, aspect: e.aspect, width: e.width, height: e.height, layers: e.layers }
    }
}

fn plane_aspect(plane: DsPlane) -> vk::ImageAspectFlags {
    match plane {
        DsPlane::Depth => vk::ImageAspectFlags::DEPTH,
        DsPlane::Stencil => vk::ImageAspectFlags::STENCIL,
    }
}

/// The COPY route: one `vkCmdCopyImage` of the plane, every layer, mip 0 (Vulkan, "Copying Data Between Images": with `VK_KHR_maintenance8` a
/// depth or stencil aspect and a colour image of a listed format copy bit-wise; each side's aspect mask names one aspect). The caller
/// declared nothing: the images are used here. The graphics queue is required (VUID-vkCmdCopyImage-commandBuffer-12449): a live compute queue on a
/// device that offers graphics side batches (`submit::side`) records it in one (`graphics_scoped`, one batch split per copy); where the device
/// offers none the refusal is `image_msaa_copy_unserved`, as before.
pub(in crate::gpu::native_frame::images) fn record_copy(rec: &mut dyn Recorder, dir: Dir, plane: DsPlane, depth: &Side, colour: &Side) -> Result<(), &'static str> {
    if !rec.graphics_work_offered() {
        return Err(name::IMAGE_MSAA_COPY);
    }
    crate::gpu::native_frame::issue::seam::graphics_scoped(rec, |rec| record_copy_in(rec, dir, plane, depth, colour))
}

fn record_copy_in(rec: &mut dyn Recorder, dir: Dir, plane: DsPlane, depth: &Side, colour: &Side) -> Result<(), &'static str> {
    if !rec.graphics_work() {
        return Err(rec.failed().unwrap_or(name::IMAGE_MSAA_COPY));
    }
    let (src, dst) = if dir == Dir::Export { (depth, colour) } else { (colour, depth) };
    rec.image_use(src.image, src.aspect, Use::TransferSrc);
    rec.image_use(dst.image, dst.aspect, Use::TransferDst);
    let cmd = rec.cmd();
    if let Some(why) = rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(name::IMAGE_MSAA_COPY)) {
        return Err(why);
    }
    // Every layer the two images share (the export's images have the same layers; an import's colour image has at most the depth image's).
    let shared = depth.layers.min(colour.layers);
    let layers = |_: &Side, aspect_mask| vk::ImageSubresourceLayers { aspect_mask, mip_level: 0, base_array_layer: 0, layer_count: shared };
    let (src_aspect, dst_aspect) = if dir == Dir::Export { (plane_aspect(plane), vk::ImageAspectFlags::COLOR) } else { (vk::ImageAspectFlags::COLOR, plane_aspect(plane)) };
    let region = vk::ImageCopy::default()
        .src_subresource(layers(src, src_aspect))
        .dst_subresource(layers(dst, dst_aspect))
        .extent(vk::Extent3D { width: depth.width, height: depth.height, depth: 1 });
    unsafe {
        ctx().device.cmd_copy_image(cmd, src.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dst.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]);
    }
    Ok(())
}

/// The pass's fixed objects: the push-descriptor set layout (binding 0, one sampled image, fragment stage), the pipeline layout with the two
/// push words, and the full-screen vertex module (`rdna::kernels::depth_restore::vertex`). Made once.
struct Shared {
    layout: vk::PipelineLayout,
    vertex: vk::ShaderModule,
}

fn shared() -> Result<&'static Shared, &'static str> {
    static SHARED: OnceLock<Result<Shared, ()>> = OnceLock::new();
    SHARED.get_or_init(|| {
        let c = ctx();
        unsafe {
            let binding = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1).stage_flags(vk::ShaderStageFlags::FRAGMENT)];
            let set = c.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR).bindings(&binding), None)
                .map_err(vk_lost("vkCreateDescriptorSetLayout")).map_err(drop)?;
            let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::FRAGMENT).size((4 * shaders::PUSH_WORDS) as u32)];
            let sets = [set];
            let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&push), None)
                .map_err(vk_lost("vkCreatePipelineLayout")).map_err(drop)?;
            let code = rdna::kernels::depth_restore::vertex();
            let vertex = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Images).map_err(drop)?;
            Ok(Shared { layout, vertex })
        }
    }).as_ref().map_err(|()| name::IMAGE_MSAA_COPY)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Key {
    source: Source,
    output: Output,
    /// The attachment's format: the colour image's, or the depth image's for a stencil import.
    format: vk::Format,
    samples: u32,
    /// The depth image is rendered under custom sample locations (`SAMPLE_LOCATIONS_COMPATIBLE_DEPTH`).
    custom: bool,
    sample_rate: bool,
    sample_mask: u32,
    /// The fragment module declares the 32-bit float controls (`PlaneMsaaOffer::float32_exact`).
    exact: bool,
}

fn pipelines() -> &'static Mutex<std::collections::HashMap<Key, vk::Pipeline>> {
    static PIPES: OnceLock<Mutex<std::collections::HashMap<Key, vk::Pipeline>>> = OnceLock::new();
    PIPES.get_or_init(Default::default)
}

/// The pipeline of `key`, made at its first use and kept for the process. The fragment module is made with it and destroyed after.
fn pipeline(key: Key) -> Result<vk::Pipeline, &'static str> {
    let mut made = pipelines().lock().unwrap();
    if let Some(&p) = made.get(&key) {
        return Ok(p);
    }
    let shared = shared()?;
    let device = &ctx().device;
    let code = shaders::fragment(key.source, key.output, key.sample_rate, key.exact);
    let fragment = unsafe { device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Images) }.map_err(|_| name::IMAGE_MSAA_COPY)?;
    let pipe = build(shared, fragment, key);
    unsafe { device.destroy_shader_module(fragment, None) };
    let pipe = pipe.ok_or(name::IMAGE_MSAA_COPY)?;
    made.insert(key, pipe);
    Ok(pipe)
}

fn stencil_state() -> vk::StencilOpState {
    vk::StencilOpState::default().compare_op(vk::CompareOp::ALWAYS)
        .fail_op(vk::StencilOp::KEEP).depth_fail_op(vk::StencilOp::KEEP).pass_op(vk::StencilOp::REPLACE)
        .compare_mask(0xff).write_mask(0xff).reference(0xff)
}

fn build(shared: &Shared, fragment: vk::ShaderModule, key: Key) -> Option<vk::Pipeline> {
    let device = &ctx().device;
    let stages = [
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(shared.vertex).name(c"main"),
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fragment).name(c"main"),
    ];
    let vertex = vk::PipelineVertexInputStateCreateInfo::default();
    let input = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
    let masks = [key.sample_mask];
    let samples = vk::SampleCountFlags::from_raw(key.samples);
    let standard = LocChain::new(msaa::depth_pattern(key.samples, &msaa::Locations::Standard)?);
    // VkPipelineSampleLocationsStateCreateInfoEXT describes valid sample locations even though the actual ones are the dynamic state's.
    let mut locations = vk::PipelineSampleLocationsStateCreateInfoEXT::default().sample_locations_enable(true).sample_locations_info(standard.info());
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(samples).sample_shading_enable(key.sample_rate).min_sample_shading(1.0).sample_mask(&masks);
    let multisample = if key.custom { multisample.push_next(&mut locations) } else { multisample };
    let colour = matches!(key.output, Output::ColourF32 | Output::ColourU32 | Output::ColourI32);
    let bits = key.output == Output::StencilBit;
    let ds = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(false).depth_write_enable(false)
        .stencil_test_enable(!colour).front(stencil_state()).back(stencil_state());
    let mut dynamic = vec![vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    if key.custom {
        dynamic.push(vk::DynamicState::SAMPLE_LOCATIONS_EXT);
    }
    if bits {
        dynamic.extend([vk::DynamicState::STENCIL_WRITE_MASK, vk::DynamicState::STENCIL_REFERENCE]);
    }
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
    let writes = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::R)];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(if colour { &writes } else { &[] });
    let formats = [key.format];
    let mut attachments = if colour {
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats)
    } else {
        vk::PipelineRenderingCreateInfo::default().stencil_attachment_format(key.format)
    };
    let info = vk::GraphicsPipelineCreateInfo::default().stages(&stages)
        .vertex_input_state(&vertex).input_assembly_state(&input).viewport_state(&viewport).rasterization_state(&raster)
        .multisample_state(&multisample).depth_stencil_state(&ds).color_blend_state(&blend).dynamic_state(&dynamic)
        .layout(shared.layout).push_next(&mut attachments);
    match unsafe { device.work_graphics_pipelines(vk::PipelineCache::null(), &[info], None, Site::Images) } {
        Ok(pipes) => Some(pipes[0]),
        Err((partial, _)) => {
            for pipe in partial.into_iter().filter(|p| *p != vk::Pipeline::null()) {
                unsafe { device.destroy_pipeline(pipe, None) };
            }
            None
        }
    }
}

/// The samples a pass draws: one with sample-rate shading, else every one (a sample mask each). Vulkan, Sample Mask Test: bit `i` is sample `i`.
fn samples_for(sample_rate: bool, samples: u32) -> std::ops::Range<u32> {
    0..if sample_rate { 1 } else { samples }
}

fn mask_for(sample_rate: bool, samples: u32, sample: u32) -> u32 {
    if sample_rate { (1u32 << samples) - 1 } else { 1 << sample }
}

/// The draws of a plane move by the pass: the (source, output) of the shader and how many draws a layer takes. Pure; what the tests count.
pub(in crate::gpu::native_frame::images) fn pass_shape(dir: Dir, plane: DsPlane, colour_format: vk::Format, stencil_ref: bool) -> Result<(Source, Output), &'static str> {
    match (dir, plane) {
        (Dir::Export, DsPlane::Depth) => Ok((Source::Depth, match colour_format {
            vk::Format::R32_SFLOAT => Output::ColourF32,
            vk::Format::R32_UINT => Output::ColourU32,
            vk::Format::R32_SINT => Output::ColourI32,
            _ => return Err(name::IMAGE_MSAA_PLANE_FORMAT),
        })),
        (Dir::Export, DsPlane::Stencil) if colour_format == vk::Format::R8_UINT => Ok((Source::Stencil, Output::ColourU32)),
        (Dir::Import, DsPlane::Stencil) if colour_format == vk::Format::R8_UINT => Ok((Source::Colour, if stencil_ref { Output::StencilRef } else { Output::StencilBit })),
        (Dir::Import, DsPlane::Depth) => Err(name::IMAGE_MSAA_PLANE_DEPTH),
        _ => Err(name::IMAGE_MSAA_PLANE_CONVERSION),
    }
}

/// What a pass needs besides the route: the two images' views (one 2D view of each layer, made through the entry's view cache), the colour
/// format, the sample count, and for a draw into a depth image the held sample pattern (None when the depth image is not rendered under
/// the engine's sample-location bookkeeping, as in a bare device test).
pub(in crate::gpu::native_frame::images) struct Pass<'a> {
    pub dir: Dir,
    pub plane: DsPlane,
    pub depth: Side,
    pub colour: Side,
    pub depth_format: vk::Format,
    pub colour_format: vk::Format,
    pub samples: u32,
    pub sample_rate: bool,
    pub stencil_ref: bool,
    pub float32_exact: bool,
    /// The source's sampled view of each layer.
    pub src_views: &'a [vk::ImageView],
    /// The destination's attachment view of each layer.
    pub dst_views: &'a [vk::ImageView],
    /// The depth image's held pattern and whether it is rendered under custom locations; a stencil import records the pattern as rendered.
    pub pattern: Option<(Held, bool)>,
}

/// The PASS route: see the module text. Every layer, every sample, every bit of the plane is written; the caller proved the route. A render pass
/// needs a graphics pool (VUID-vkCmdBeginRendering-commandBuffer-cmdpool): a live compute queue on a device that offers graphics side batches
/// (`submit::side`) records it in one (`graphics_scoped`, one batch split per pass); where the device offers none the refusal stays.
pub(in crate::gpu::native_frame::images) fn record_pass(rec: &mut dyn Recorder, p: &Pass<'_>) -> Result<(), &'static str> {
    if !rec.graphics_work_offered() {
        return Err(name::IMAGE_MSAA_COPY);
    }
    crate::gpu::native_frame::issue::seam::graphics_scoped(rec, |rec| record_pass_in(rec, p))
}

fn record_pass_in(rec: &mut dyn Recorder, p: &Pass<'_>) -> Result<(), &'static str> {
    let (source, output) = pass_shape(p.dir, p.plane, p.colour_format, p.stencil_ref)?;
    let layers = p.depth.layers.min(p.colour.layers);
    if p.src_views.len() != layers as usize || p.dst_views.len() != layers as usize {
        return Err(name::IMAGE_MSAA_COPY);
    }
    let into_depth = p.dir == Dir::Import;
    let custom = into_depth && p.pattern.is_some_and(|(_, custom)| custom);
    let format = if into_depth { p.depth_format } else { p.colour_format };
    // Every pipeline first: a failure here records nothing.
    let mut pipes = Vec::new();
    for sample in samples_for(p.sample_rate, p.samples) {
        let key = Key { source, output, format, samples: p.samples, custom, sample_rate: p.sample_rate, sample_mask: mask_for(p.sample_rate, p.samples, sample), exact: p.float32_exact };
        pipes.push((sample, pipeline(key)?));
    }
    let shared = shared()?;
    let (src, dst) = if into_depth { (&p.colour, &p.depth) } else { (&p.depth, &p.colour) };
    if !rec.graphics_work() {
        return Err(rec.failed().unwrap_or(name::IMAGE_MSAA_COPY));
    }
    rec.image_use(src.image, src.aspect, Use::Read);
    if into_depth {
        rec.image_use(dst.image, dst.aspect, Use::Depth { write: true });
    } else {
        rec.image_use(dst.image, dst.aspect, Use::Color);
    }
    let cmd = rec.graphics_utility_cmd();
    if let Some(why) = rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(name::IMAGE_MSAA_COPY)) {
        return Err(why);
    }
    let c = ctx();
    let device = &c.device;
    if into_depth {
        // A new instance's LOAD or STORE of the stencil attachment needs the earlier attachment writes visible.
        super::depth_restore::order_depth_attachments(cmd);
    }
    let src_layout = if src.aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) { vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL } else { vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL };
    let rect = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: depth_width(p), height: depth_height(p) } };
    let viewport = [vk::Viewport::default().width(rect.extent.width as f32).height(rect.extent.height as f32).min_depth(0.0).max_depth(1.0)];
    let scissor = [rect];
    let locations = p.pattern.map(|(held, _)| LocChain::new(held));
    let bit_passes: &[u8] = if output == Output::StencilBit { &[1, 2, 4, 8, 16, 32, 64, 128] } else { &[0] };
    for layer in 0..layers as usize {
        let attachment = [vk::RenderingAttachmentInfo::default().image_view(p.dst_views[layer])
            .image_layout(if into_depth { vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL } else { vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL })
            // Every sample of the layer is written within this instance (one draw at sample rate, or one draw each sample).
            .load_op(vk::AttachmentLoadOp::DONT_CARE).store_op(vk::AttachmentStoreOp::STORE)];
        let info = vk::RenderingInfo::default().render_area(rect).layer_count(1);
        let info = if into_depth { info.stencil_attachment(&attachment[0]) } else { info.color_attachments(&attachment) };
        let image = [vk::DescriptorImageInfo::default().image_view(p.src_views[layer]).image_layout(src_layout)];
        let write = [vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&image)];
        unsafe {
            device.cmd_begin_rendering(cmd, &info);
            if output == Output::StencilBit {
                // Vulkan vkCmdClearAttachments clears every sample of the rectangle; the eight draws then set the bits.
                let clear = vk::ClearAttachment::default().aspect_mask(vk::ImageAspectFlags::STENCIL)
                    .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 } });
                device.cmd_clear_attachments(cmd, &[clear], &[vk::ClearRect::default().rect(rect).layer_count(1)]);
            }
            c.push_descriptors(cmd, vk::PipelineBindPoint::GRAPHICS, shared.layout, 0, &write);
            for &(sample, pipe) in &pipes {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                device.cmd_set_viewport(cmd, 0, &viewport);
                device.cmd_set_scissor(cmd, 0, &scissor);
                if custom && let (Some(chain), Some(set)) = (&locations, set_sample_locations()) {
                    set(cmd, &chain.info());
                }
                if output == Output::StencilBit {
                    device.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0xff);
                }
                for &bit in bit_passes {
                    if output == Output::StencilBit {
                        // Vulkan Stencil Test: REPLACE writes the reference under the write mask: one bit a draw.
                        device.cmd_set_stencil_write_mask(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, u32::from(bit));
                    }
                    let words = [sample, if bit == 0 { 0 } else { bit.trailing_zeros() }];
                    let bytes = std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(&words));
                    device.cmd_push_constants(cmd, shared.layout, vk::ShaderStageFlags::FRAGMENT, 0, bytes);
                    device.cmd_draw(cmd, 3, 1, 0, 0);
                }
            }
            device.cmd_end_rendering(cmd);
        }
        if into_depth && let Some((held, _)) = p.pattern {
            rec.depth_image_rendered(dst.image, Subresources { mip: 0, levels: 1, layer: layer as u32, layers: 1 }, held, vk::ImageAspectFlags::STENCIL);
        }
    }
    Ok(())
}

fn depth_width(p: &Pass<'_>) -> u32 {
    p.depth.width
}

fn depth_height(p: &Pass<'_>) -> u32 {
    p.depth.height
}
