//! Restore distinct saved DB samples through ordinary Vulkan attachment operations.

use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::issue::allwhy::{ImageRegion, ImageResult, ImageStage};
use crate::gpu::native_frame::issue::allwhy::what_if::{Outcome, wifimg as w};
use w::wifimg_create as wi;
use crate::gpu::native_frame::hostlife::vk_lost;
use crate::gpu::native_pass::direct::{device::set_sample_locations, work::{DeviceWork, Site}};
use crate::gpu::native_frame::issue::barrier::{ClearEvidence, Held, LocChain, Subresources};
use crate::gpu::native_frame::msaa;
use rdna::kernels::depth_restore::{self as shaders, Output};
use std::sync::OnceLock;
use sparse::depth_remap::{MetadataCache, Rectangle, TileSource, stage_rectangle};

const GRAPHICS_QUEUE: &str = "image_depth_restore_graphics_queue";
const PIPELINE: &str = "image_depth_restore_pipeline_unavailable";
const ADDRESSING: &str = "image_depth_restore_buffer_address_unavailable";
const PRECISION: &str = "image_depth_restore_unorm_precision_unproven";
const UINT_FORMAT: vk::Format = vk::Format::R16_UINT;
const UINT_USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw() | vk::ImageUsageFlags::TRANSFER_SRC.as_raw()
        | vk::ImageUsageFlags::TRANSFER_DST.as_raw(),
);

#[derive(Clone, Copy, Debug)]
struct Offer {
    sample_rate: bool,
    stencil_export: bool,
    address: bool,
    signed_zero: bool,
    denorm: bool,
    depth_color_copy: bool,
}

impl Offer {
    fn enabled(report: &crate::gpu::offer::Report, address: bool) -> Self {
        let [snz, denorm, ..] = report.limits.shader_float_controls;
        Self {
            sample_rate: report.features.sample_rate_shading,
            stencil_export: report.extensions.contains("VK_EXT_shader_stencil_export"),
            address: address && report.features.shader_int64,
            signed_zero: snz & 2 != 0,
            denorm: denorm & 2 != 0,
            depth_color_copy: report.depth_color_copy(),
        }
    }

    fn output(self, format: vk::Format, plane: DsPlane) -> Result<Output, &'static str> {
        match (plane, format_table::aspect_bytes(format, aspect(plane))) {
            (DsPlane::Depth, Some(2)) => Ok(Output::Depth16),
            (DsPlane::Depth, Some(4)) => Ok(Output::Depth32),
            (DsPlane::Stencil, Some(1)) if self.stencil_export => Ok(Output::StencilReference),
            (DsPlane::Stencil, Some(1)) => Ok(Output::StencilBit),
            _ => Err(plane.layout_error()),
        }
    }

    fn exact_d16(self, counts: vk::SampleCountFlags, samples: u32) -> Result<(), &'static str> {
        if self.depth_color_copy && counts.contains(vk::SampleCountFlags::from_raw(samples)) {
            Ok(())
        } else {
            Err(PRECISION)
        }
    }
}

fn aspect(plane: DsPlane) -> vk::ImageAspectFlags {
    match plane {
        DsPlane::Depth => vk::ImageAspectFlags::DEPTH,
        DsPlane::Stencil => vk::ImageAspectFlags::STENCIL,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Key {
    format: vk::Format,
    samples: u32,
    output: Output,
    custom: bool,
    sample_rate: bool,
    sample_mask: u32,
}

struct Pipelines {
    offer: Offer,
    layout: vk::PipelineLayout,
    pipes: HashMap<Key, vk::Pipeline>,
    uint_limits: vk::ImageFormatProperties,
}

static PIPELINES: OnceLock<Result<Pipelines, &'static str>> = OnceLock::new();

/// Build the finite set of utility pipelines at native startup. Sample locations
/// themselves are dynamic and the utility never reads or writes the game shader store.
pub(in crate::gpu) fn prepare() {
    let _ = PIPELINES.get_or_init(prepare_pipelines);
}

fn prepare_pipelines() -> Result<Pipelines, &'static str> {
    let c = ctx();
    let device = &c.device;
    let report = &crate::gpu::offer::shader_current().ok_or(PIPELINE)?.report;
    let offer = Offer::enabled(report, c.device_addresses);
    if !offer.address {
        return Err(ADDRESSING);
    }
    let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::FRAGMENT)
        .size((4 * shaders::PUSH_WORDS) as u32)];
    let layout = unsafe {
        device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push), None)
            .map_err(vk_lost("vkCreatePipelineLayout"))
    }.map_err(|_| PIPELINE)?;
    let module = |code: &[u32]| unsafe {
        device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None, Site::Images)
    };
    let vertex = match module(&shaders::vertex()) {
        Ok(v) => v,
        Err(_) => {
            unsafe { device.destroy_pipeline_layout(layout, None) };
            return Err(PIPELINE);
        }
    };
    let custom_enabled = c.direct.as_ref().is_some_and(|d| d.capabilities.sample_locations)
        && set_sample_locations().is_some();
    let mut pipes = HashMap::new();
    let mut fragments = HashMap::new();
    let uint_limits = if offer.depth_color_copy {
        unsafe {
            c.instance.get_physical_device_image_format_properties(c.pdev, UINT_FORMAT, vk::ImageType::TYPE_2D,
                vk::ImageTiling::OPTIMAL, UINT_USAGE, vk::ImageCreateFlags::empty())
                .map_err(vk_lost("vkGetPhysicalDeviceImageFormatProperties"))
        }.unwrap_or_default()
    } else {
        vk::ImageFormatProperties::default()
    };
    for format in [vk::Format::D16_UNORM, vk::Format::D32_SFLOAT, vk::Format::D32_SFLOAT_S8_UINT, UINT_FORMAT] {
        for plane in [DsPlane::Depth, DsPlane::Stencil] {
            let output = if format == UINT_FORMAT && plane == DsPlane::Depth && !uint_limits.sample_counts.is_empty() {
                Output::Uint16
            } else {
                let Ok(output) = offer.output(format, plane) else { continue };
                output
            };
            for sample_rate in [false, true] {
                if sample_rate && !offer.sample_rate { continue }
                let fragment = fragments.entry((output, sample_rate)).or_insert_with(|| module(&shaders::fragment(
                    output, sample_rate, output == Output::Depth32 && offer.signed_zero,
                    output == Output::Depth32 && offer.denorm,
                )));
                let Ok(fragment) = *fragment else { continue };
                let stages = [
                    vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vertex).name(c"main"),
                    vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fragment).name(c"main"),
                ];
                for custom in [false, true] {
                    if custom && !custom_enabled { continue }
                    let counts = if output == Output::Uint16 { uint_limits.sample_counts } else {
                        msaaimg::sample_counts(format, msaaimg::usage_ms(true, false, false), msaaimg::create_flags(true, false, custom))
                    };
                    for samples in [2, 4, 8] {
                        let sample_flag = vk::SampleCountFlags::from_raw(samples);
                        if !counts.contains(sample_flag) || (custom && !c.direct.as_ref().unwrap().capabilities.sample_location_counts.contains(sample_flag)) {
                            continue;
                        }
                        for sample in samples_for(sample_rate, samples) {
                            let sample_mask = mask_for(sample_rate, samples, sample);
                            let key = Key { format, samples, output, custom, sample_rate, sample_mask };
                            if let Some(pipe) = make_pipeline(device, layout, key, sample_rate, &stages) {
                                pipes.insert(key, pipe);
                            }
                        }
                    }
                }
            }
        }
    }
    unsafe {
        device.destroy_shader_module(vertex, None);
        for fragment in fragments.into_values().flatten() {
            device.destroy_shader_module(fragment, None);
        }
    }
    Ok(Pipelines { offer, layout, pipes, uint_limits })
}

fn samples_for(sample_rate: bool, samples: u32) -> std::ops::Range<u32> {
    0..if sample_rate { 1 } else { samples }
}

fn mask_for(sample_rate: bool, samples: u32, sample: u32) -> u32 {
    // Vulkan Fragment Operations, Sample Mask Test: bit i controls sample i.
    if sample_rate { (1 << samples) - 1 } else { 1 << sample }
}

fn stencil_state() -> vk::StencilOpState {
    vk::StencilOpState::default().compare_op(vk::CompareOp::ALWAYS)
        .fail_op(vk::StencilOp::KEEP).depth_fail_op(vk::StencilOp::KEEP).pass_op(vk::StencilOp::REPLACE)
        .compare_mask(0xff).write_mask(0xff).reference(0xff)
}

fn make_pipeline(
    device: &ash::Device, layout: vk::PipelineLayout, key: Key, sample_rate: bool,
    stages: &[vk::PipelineShaderStageCreateInfo<'_>],
) -> Option<vk::Pipeline> {
    let vertex = vk::PipelineVertexInputStateCreateInfo::default();
    let input = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
    let masks = [key.sample_mask];
    let samples = vk::SampleCountFlags::from_raw(key.samples);
    let standard = LocChain::new(msaa::depth_pattern(key.samples, &msaa::Locations::Standard)?);
    // VkPipelineSampleLocationsStateCreateInfoEXT describes valid sample
    // locations even though this pipeline takes the actual locations from
    // VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_EXT.
    let mut locations = vk::PipelineSampleLocationsStateCreateInfoEXT::default()
        .sample_locations_enable(true).sample_locations_info(standard.info());
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(samples).sample_shading_enable(sample_rate).min_sample_shading(1.0).sample_mask(&masks);
    let multisample = if key.custom { multisample.push_next(&mut locations) } else { multisample };
    let depth = matches!(key.output, Output::Depth16 | Output::Depth32);
    let color = key.output == Output::Uint16;
    let ds = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(depth).depth_write_enable(depth).depth_compare_op(vk::CompareOp::ALWAYS)
        .stencil_test_enable(!depth && !color).front(stencil_state()).back(stencil_state());
    let mut dynamic = vec![vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    if key.custom { dynamic.push(vk::DynamicState::SAMPLE_LOCATIONS_EXT) }
    if key.output == Output::StencilBit {
        dynamic.extend([vk::DynamicState::STENCIL_WRITE_MASK, vk::DynamicState::STENCIL_REFERENCE]);
    }
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
    let writes = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::R)];
    let color_formats = [key.format];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(if color { &writes } else { &[] });
    let mut attachments = if depth {
        vk::PipelineRenderingCreateInfo::default().depth_attachment_format(key.format)
    } else if color {
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats)
    } else {
        vk::PipelineRenderingCreateInfo::default().stencil_attachment_format(key.format)
    };
    let info = vk::GraphicsPipelineCreateInfo::default().stages(stages)
        .vertex_input_state(&vertex).input_assembly_state(&input).viewport_state(&viewport).rasterization_state(&raster)
        .multisample_state(&multisample).depth_stencil_state(&ds).color_blend_state(&blend).dynamic_state(&dynamic)
        .layout(layout).push_next(&mut attachments);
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

/// Raw per-sample values must survive Vulkan attachment conversion. The spec's
/// "Conversion From Floating-Point to Normalized Fixed-Point" only requires
/// round-to-nearest as a recommendation. The endpoints are mandatory.
/// The maintenance8 route uses an unsigned attachment and never converts to float.
fn validate_values(output: Output, offer: Offer, bytes: &[u8]) -> Result<(), &'static str> {
    match output {
        Output::Depth16 if !bytes.chunks_exact(2).all(|b| b == [0, 0] || b == [0xff, 0xff]) => Err(PRECISION),
        Output::Depth32 if !bytes.chunks_exact(4).all(|b| {
            let v = f32::from_le_bytes(b.try_into().unwrap());
            (0.0..=1.0).contains(&v)
                && (v.to_bits() != (-0.0f32).to_bits() || offer.signed_zero)
                && (!v.is_subnormal() || offer.denorm)
        }) => Err(IMAGE_REFILL_DEPTH_RANGE),
        _ => Ok(()),
    }
}

#[test]
fn wifimg_missing_depth_values_match_native_sample_checks() {
    let offer = Offer {
        sample_rate: false, stencil_export: false, address: false,
        signed_zero: false, denorm: false, depth_color_copy: false,
    };
    for word in 0..=u16::MAX {
        assert_eq!(validate_values(Output::Depth16, offer, &word.to_le_bytes()).is_ok(), word == 0 || word == u16::MAX);
    }
    let mut d16 = [0u8; 32];
    d16[28..30].copy_from_slice(&0x8e39u16.to_le_bytes());
    assert_eq!(validate_values(Output::Depth16, offer, &d16), Err(PRECISION));
    assert_eq!(validate_values(Output::Uint16, offer, &d16), Ok(()));
    for signed_zero in [false, true] {
        for denorm in [false, true] {
            let offer = Offer { signed_zero, denorm, ..offer };
            let words: [u32; 19] = [
                0, 1, 0x0041_0b33, 0x007f_ffff, 0x0080_0000, 0x0080_0001, 0x3eff_ffff,
                0x3f7f_ffff, 0x3f80_0000, 0x3f80_0001, 0x5555_5555, 0xaaaa_aaaa,
                0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0xffff_ffff, 0x8000_0000, 0x8000_0001, 0xbf80_0000,
            ];
            for word in words {
                let lo = if denorm { 1 } else { 0x0080_0000 };
                let expected = word == 0 || (lo..=0x3f80_0000).contains(&word) || (signed_zero && word == 0x8000_0000);
                assert_eq!(validate_values(Output::Depth32, offer, &word.to_le_bytes()).is_ok(), expected, "{word:#x}");
            }
            let mut d32 = [0u8; 32];
            d32[28..32].copy_from_slice(&0x3f80_0001u32.to_le_bytes());
            assert_eq!(validate_values(Output::Depth32, offer, &d32), Err(IMAGE_REFILL_DEPTH_RANGE));
        }
    }
    for byte in 0..=u8::MAX {
        for output in [Output::StencilBit, Output::StencilReference] {
            assert!(validate_values(output, offer, &[byte]).is_ok());
        }
    }
}

pub(in crate::gpu::native_frame::images) fn check_sample_region(e: &Entry, plane: DsPlane, bytes: &[u8]) -> Result<(), &'static str> {
    let cache = PIPELINES.get().ok_or(PIPELINE)?.as_ref().map_err(|&why| why)?;
    cache.output(e, plane, Some(bytes)).map(|_| ())
}

impl Pipelines {
    fn missing_values(&self, e: &Entry, plane: DsPlane) -> (Outcome, Option<&'static str>) {
        let (domain, reason) = match self.offer.output(e.format, plane) {
            Ok(Output::Depth16) if self.offer.exact_d16(self.uint_limits.sample_counts, e.samples).is_ok() => (w::Domain::Unorm16IntegerCopy, None),
            Ok(Output::Depth16) => (w::Domain::Unorm16Endpoints, Some(PRECISION)),
            Ok(Output::Depth32) => (w::Domain::FloatDepth { signed_zero: self.offer.signed_zero, denorm: self.offer.denorm }, Some(IMAGE_REFILL_DEPTH_RANGE)),
            Ok(Output::StencilReference | Output::StencilBit) => (w::Domain::Stencil8, None),
            _ => return (Outcome::Unresolved("depth_restore_format_or_plane"), Some(plane.layout_error())),
        };
        (Outcome::ImageDomain(domain), reason)
    }

    fn output(&self, e: &Entry, plane: DsPlane, bytes: Option<&[u8]>) -> Result<Output, &'static str> {
        let output = self.offer.output(e.format, plane)?;
        let proof = bytes.map_or_else(|| match output {
            Output::Depth16 => Err(PRECISION),
            Output::Depth32 => Err(IMAGE_REFILL_DEPTH_RANGE),
            _ => Ok(()),
        }, |data| validate_values(output, self.offer, data));
        match proof {
            Ok(()) => Ok(output),
            Err(PRECISION) => {
                self.offer.exact_d16(self.uint_limits.sample_counts, e.samples)?;
                Ok(Output::Uint16)
            }
            Err(why) => Err(why),
        }
    }
}

/// Logical upload data for a full layer, or a clipped sparse unit rectangle.
#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame::images) struct Samples {
    pub plane: DsPlane,
    pub layer: u32,
    pub rect: vk::Rect2D,
    pub offset: u64,
    pub stride: u32,
    /// None writes every sample. A subset uses the prewarmed one-bit masks.
    pub mask: Option<u32>,
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame::images) struct ClearRegion {
    pub region: Rectangle,
    pub value: u32,
}

struct Draws {
    job: Samples,
    view: vk::ImageView,
    output: Output,
    pipes: Vec<(u32, vk::Pipeline)>,
}

pub(in crate::gpu::native_frame::images) struct UintScratch {
    pub(in crate::gpu::native_frame::images) image: vk::Image,
    pub(in crate::gpu::native_frame::images) bytes: u64,
    view: vk::ImageView,
    extent: vk::Extent3D,
}

impl UintScratch {
    pub(in crate::gpu::native_frame::images) fn free(self, placer: &memplace::SharedPlacer) {
        let c = ctx();
        unsafe {
            c.device.destroy_image_view(self.view, None);
            c.device.destroy_image(self.image, None);
        }
        placer.release_on(c, self.image);
    }
}

struct DeviceSource {
    src: BufRef,
    words: Vec<[u32; 28]>,
    draw: Draws,
}

fn rect(width: u32, height: u32) -> vk::Rect2D {
    vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width, height } }
}

fn draws_with(e: &mut Entry, base: u64, job: Samples, cache: &Pipelines, values: Option<&[u8]>,
    visit: impl FnOnce(&Entry, &Result<Output, &'static str>),
) -> Result<Draws, &'static str> {
    let output = cache.output(e, job.plane, values);
    visit(e, &output);
    let output = output?;
    let all = (1 << e.samples) - 1;
    let mask = job.mask.unwrap_or(all);
    if mask == 0 || mask & !all != 0 { return Err(name::IMAGE_MSAA_SAMPLES) }
    let sample_rate = cache.offer.sample_rate && mask == all;
    let pipes = samples_for(sample_rate, e.samples).filter(|&i| mask & (1 << i) != 0).map(|sample| {
        let format = if output == Output::Uint16 { UINT_FORMAT } else { e.format };
        let key = Key { format, samples: e.samples, output, custom: e.locations, sample_rate, sample_mask: mask_for(sample_rate, e.samples, sample) };
        cache.pipes.get(&key).copied().map(|p| (sample, p)).ok_or(PIPELINE)
    }).collect::<Result<_, _>>()?;
    let view = if output == Output::Uint16 { vk::ImageView::null() } else { NativeImages::<NoDiag>::view_in(e, base, ViewKey {
        ty: vk::ImageViewType::TYPE_2D.as_raw(), format: e.format.as_raw(), aspect: aspect(job.plane).as_raw(),
        comps: [0; 4], levels: (0, 1), layers: (job.layer, 1), purpose: Purpose::Depth, min_lod: 0,
    })? };
    Ok(Draws { job, view, output, pipes })
}

fn selected_pattern(e: &Entry, rec: &dyn Recorder, requested: Option<Held>) -> Result<Held, &'static str> {
    let standard = msaa::depth_pattern(e.samples, &msaa::Locations::Standard).ok_or(name::IMAGE_MSAA_SAMPLES)?;
    let pattern = requested.or_else(|| rec.depth_image_initial(e.image)).ok_or(name::IMAGE_DEPTH_LOCATIONS)?;
    let c = ctx();
    let allowed = if e.locations {
        c.direct.as_ref().is_some_and(|d| msaa::locations_offered(d.capabilities, pattern.0, pattern.1, &pattern.2))
            && set_sample_locations().is_some()
    } else {
        pattern == standard && c.limits.standard_sample_locations != vk::FALSE
    };
    if !allowed || pattern.0 != e.samples {
        return Err(name::IMAGE_DEPTH_LOCATIONS);
    }
    Ok(pattern)
}

fn subresource(layer: u32) -> Subresources {
    Subresources { mip: 0, levels: 1, layer, layers: 1 }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// One color attachment for the batch. Preserve the phase of the 2x2
    /// sample location grid when translating each job into the scratch image.
    fn uint_scratch(&mut self, cache: &Pipelines, pattern: Held, jobs: &[Draws]) -> Result<Option<UintScratch>, &'static str> {
        let mut extent = vk::Extent3D { width: 0, height: 0, depth: 1 };
        for draw in jobs.iter().filter(|d| d.output == Output::Uint16) {
            let r = uint_rect(draw.job.rect, pattern.1);
            extent.width = extent.width.max(r.extent.width + r.offset.x as u32);
            extent.height = extent.height.max(r.extent.height + r.offset.y as u32);
        }
        if extent.width == 0 { return Ok(None) }
        let limits = cache.uint_limits.max_extent;
        let fb = ctx().limits;
        if extent.width > limits.width.min(fb.max_framebuffer_width).min(fb.max_viewport_dimensions[0])
            || extent.height > limits.height.min(fb.max_framebuffer_height).min(fb.max_viewport_dimensions[1]) {
            return Err(PRECISION);
        }
        let estimate = u64::from(extent.width) * u64::from(extent.height) * u64::from(pattern.0) * 2;
        self.depth_bindings.depth_moves.check_scratch_budget(estimate)?;
        let spec = createinfo::CreateSpec {
            flags: vk::ImageCreateFlags::empty(), image_type: vk::ImageType::TYPE_2D, format: UINT_FORMAT,
            extent, mip_levels: 1, array_layers: 1, samples: vk::SampleCountFlags::from_raw(pattern.0),
            tiling: vk::ImageTiling::OPTIMAL, usage: UINT_USAGE, initial_layout: vk::ImageLayout::UNDEFINED, cube_ok: false,
        };
        let (image, _) = self.make_image(&spec, None, &None)?;
        let c = ctx();
        let bytes = self.active.placer.placed_of(&[image])[0].expect("make_image placed scratch").size;
        let view = self.depth_bindings.depth_moves.check_scratch_budget(bytes).and_then(|()| {
            let sr = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
            let vi = vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D)
                .format(UINT_FORMAT).subresource_range(sr);
            unsafe { c.device.create_image_view(&vi, None).map_err(vk_lost("vkCreateImageView")) }.map_err(|_| PIPELINE)
        });
        match view {
            Ok(view) => Ok(Some(UintScratch { image, bytes, view, extent })),
            Err(why) => {
                unsafe { c.device.destroy_image(image, None) };
                self.active.placer.release_on(c, image);
                Err(why)
            }
        }
    }

    fn record_depth_draws(&mut self, rec: &mut dyn Recorder, e: &Entry, cache: &Pipelines, pattern: Held, addr: u64, jobs: &[Draws]) -> Result<(), &'static str> {
        let scratch = self.uint_scratch(cache, pattern, jobs)?;
        let result = record(rec, e, cache, pattern, addr, jobs, scratch.as_ref());
        if let Some(scratch) = scratch { self.depth_bindings.depth_moves.retire_uint(scratch); }
        result
    }

    fn finish_msaa_restore(&mut self, cpu: Result<(), &'static str>, clear: Result<(), &'static str>, region: impl FnOnce() -> ImageRegion) -> Result<(), &'static str> {
        self.contents.ledger.diagnostics.what_if(|v| {
            v.result(w::DEPTH_RESTORE_BATCH, 0, &cpu, None);
            v.result(w::DEPTH_RESTORE_BATCH, 2, &clear, None);
        });
        self.contents.ledger.diagnostics.record(|out| {
            if cpu.is_err() || clear.is_err() {
                let region = region();
                for (stage, result) in [(ImageStage::DepthRestoreCpu, cpu), (ImageStage::DepthRestoreClear, clear)] {
                    if let Err(why) = result {
                        out.image_finding(stage, Some(region), ImageResult::Failed(why));
                    }
                }
            }
        });
        cpu.and(clear)
    }

    /// Make each aspect independently. Missing bytes in one aspect never
    /// overwrite the independently restored aspect or the grown image's prefix.
    pub(in crate::gpu::native_frame::images) fn restore_saved_depth(&mut self, io: &mut Io<'_>, p: &Plan, e: &mut Entry) {
        self.contents.ledger.diagnostics.what_if(|v| v.check(w::DEPTH_RESTORE_ROUTE, 0,
            Outcome::Selector { taken: e.samples == 1, route: "single_sample_htile" }, Some(u64::from(e.samples)), None));
        if e.samples == 1 {
            self.restore_single_sample_htile(io, p, e);
            return;
        }
        let mut names = BTreeSet::new();
        let mut buffers = Vec::new();
        let mut jobs = Vec::new();
        let mut device_sources = Vec::new();
        let mut device_bytes = 0u64;
        let mut written = Vec::new();
        let mut clears = Vec::new();
        let mut mixed_jobs = Vec::new();
        let mut mixed_complete = Vec::new();
        let mut htile_cache = MetadataCache::default();
        let guard = || {
            if !io.rec.graphics_queue() { return Err(GRAPHICS_QUEUE) }
            let cache = PIPELINES.get().ok_or(PIPELINE)?.as_ref().map_err(|&why| why)?;
            let pattern = selected_pattern(e, io.rec, self.depth_bindings.depth_pattern.map(|(pattern, _)| pattern));
            self.contents.ledger.diagnostics.what_if(|v| v.result(wi::DEPTH_PATTERN, 0, &pattern, Some(p.base)));
            Ok((cache, pattern?))
        };
        let setup = guard();
        self.contents.ledger.diagnostics.what_if(|v| {
            v.result(w::DEPTH_RESTORE_SETUP, 0, &setup, Some(p.base));
            // These field predicates don't consume a Vulkan pattern, a queue, or
            // saved sample data. Still visit them if native stopped before layout.
            for which in [DsPlane::Depth, DsPlane::Stencil] {
                if e.aspect.contains(aspect(which)) {
                    match p.depth_layout.ok_or(which.layout_error()).and_then(|d| d.plane(which)) {
                        Ok(plane) => {
                            plane.observe_raw_msaa(which, v);
                            if setup.is_err() {
                                for layer in p.skip_layers..p.layers {
                                    wi::exact(v, wi::PLANE_RANGE, plane.layer_range(layer).is_some(), Some(u64::from(layer)));
                                }
                                wi::route(v, wi::METADATA_ROUTE, !plane.is_plain(), "htile", Some(p.base));
                            }
                        }
                        Err(why) => v.check(w::DEPTH_RESTORE_SOURCE, which as u8,
                            Outcome::Unresolved("raw_depth_plane_layout"), Some(p.base), Some(why)),
                    }
                }
            }
            if setup.is_err() {
                wi::blocked(v, &[wi::METADATA_RECT_SOURCE, wi::RAW_SOURCE_CHECK, wi::STAGED_WORD_GEOMETRY,
                    wi::RAW_SIZE_OR_ALLOC], "depth_restore_setup");
                for part in 0..3 {
                    v.check(w::DEPTH_RESTORE_BATCH, part, Outcome::Unresolved("depth_restore_setup"), Some(p.base), None);
                }
            }
        });
        match setup {
            Ok((cache, pattern)) => {
                for which in [DsPlane::Depth, DsPlane::Stencil] {
                    if !e.aspect.contains(aspect(which)) {
                        self.contents.ledger.diagnostics.what_if(|v| v.check(w::DEPTH_RESTORE_SOURCE, which as u8,
                            Outcome::NotApplicable("depth_restore_aspect_absent"), None, None));
                        continue
                    }
                    let plane = p.depth_layout.ok_or(which.layout_error()).and_then(|d| d.plane(which));
                    let layout = plane.and_then(|plane| plane.raw_msaa_layout(which));
                    for layer in p.skip_layers..p.layers {
                        let record_values = |diagnostics: &D, entry: &Entry, result: &Result<Output, &'static str>, known| diagnostics.what_if(|v| {
                            if known {
                                v.result(w::DEPTH_RESTORE_VALUE, which as u8, result, Some(u64::from(layer)));
                            } else {
                                let (outcome, reason) = cache.missing_values(entry, which);
                                v.check(w::DEPTH_RESTORE_VALUE, which as u8, outcome, Some(u64::from(layer)), reason);
                            }
                        });
                        let result = (|| {
                            let plane = plane?;
                            let layout = layout.as_ref().map_err(|&why| {
                                self.contents.ledger.diagnostics.what_if(|v| {
                                    wi::exact(v, wi::PLANE_RANGE, plane.layer_range(layer).is_some(), Some(u64::from(layer)));
                                    wi::route(v, wi::METADATA_ROUTE, !plane.is_plain(), "htile", Some(u64::from(layer)));
                                    wi::blocked(v, &[wi::METADATA_RECT_SOURCE, wi::STAGED_WORD_GEOMETRY], "raw_multisample_layout");
                                });
                                why
                            })?;
                            let ms = layout.msaa.as_deref().ok_or(which.layout_error())?;
                            let range = plane.layer_range(layer).ok_or(which.layout_error());
                            self.contents.ledger.diagnostics.what_if(|v| v.result(wi::PLANE_RANGE, 0, &range, Some(u64::from(layer))));
                            let range = range?;
                            let checked = io.rec.depth_pattern_check(e.image, subresource(layer), pattern, ClearEvidence::PendingUnproven);
                            self.contents.ledger.diagnostics.what_if(|v| v.result(wi::DEPTH_PATTERN, 0, &checked, Some(u64::from(layer))));
                            let uses_htile = !plane.is_plain();
                            self.contents.ledger.diagnostics.what_if(|v| wi::route(v, wi::METADATA_ROUTE, uses_htile, "htile", Some(u64::from(layer))));
                            checked?;
                            if uses_htile {
                                let full = rect(p.width, p.height);
                                let regions = self.htile_regions(io.arena, &mut htile_cache, plane, e.format, which,
                                    (p.width, p.height), p.samples, layer, full);
                                self.contents.ledger.diagnostics.what_if(|v| match &regions {
                                    Ok(regions) => {
                                        for (_, source) in regions {
                                            let (code, reason) = match source {
                                                TileSource::Expanded => (0, None),
                                                TileSource::Clear(_) => (1, None),
                                                TileSource::Unproven(why) => (2, Some(*why)),
                                            };
                                            v.check(wi::METADATA_RECT_SOURCE, 0, Outcome::Exact(reason.is_none()), Some(code), reason);
                                        }
                                    }
                                    Err(why) => v.check(wi::METADATA_RECT_SOURCE, 0, Outcome::Exact(false), None, Some(*why)),
                                });
                                let regions = regions?;
                                if regions.as_slice() != [(full, TileSource::Expanded)] {
                                    let mut complete = true;
                                    let mut raw = None;
                                    for (clip, source) in regions {
                                        let region = Rectangle { plane: which, layer, level: 0, rect: clip };
                                        let next = match source {
                                            TileSource::Expanded => {
                                                let raw = raw.get_or_insert_with(|| {
                                                    self.raw_source_check(io.arena, range)?;
                                                    let mut bytes = raw_bytes(&self.contents.ledger.diagnostics, range.len, which)?;
                                                    let read = io.arena.read(range, &mut bytes);
                                                    if let Err(why) = read {
                                                        record_values(&self.contents.ledger.diagnostics, e, &Err(why), false);
                                                    }
                                                    read?;
                                                    Ok(bytes)
                                                });
                                                raw.as_ref().map_err(|&e| e).and_then(|data| {
                                                    let start = buffers.len();
                                                    let staged = stage_rectangle(layout, plane.range().base, range.base, data,
                                                        region, p.samples, &mut buffers);
                                                    self.contents.ledger.diagnostics.what_if(|v| v.result(wi::STAGED_WORD_GEOMETRY, 2, &staged, Some(u64::from(layer))));
                                                    let drawn = staged.and_then(|job| {
                                                            draws_with(e, p.base, job, cache, Some(&buffers[job.offset as usize..]),
                                                                |entry, result| record_values(&self.contents.ledger.diagnostics, entry, result, true))
                                                        });
                                                    if drawn.is_err() { buffers.truncate(start) }
                                                    mixed_jobs.push(drawn?);
                                                    Ok(())
                                                })
                                            }
                                            TileSource::Clear(value) => {
                                                clears.push(ClearRegion { region, value });
                                                Ok(())
                                            }
                                            TileSource::Unproven(why) => Err(why),
                                        };
                                        if let Err(why) = next {
                                            self.observe_image_result(ImageStage::DepthRestoreSource, &next, || Some(depth_region(p, e, region)));
                                            names.insert(why);
                                            complete = false;
                                        }
                                    }
                                    if complete {
                                        mixed_complete.push((layer, aspect(which)));
                                    }
                                    return Ok(None);
                                }
                            }
                            let geometry = u32::try_from(msaaimg::plane_stride(ms.width, ms.height, ms.elem_log2))
                                .map_err(|_| which.layout_error()).and_then(|stride| {
                                    let size = stride.checked_mul(p.samples).ok_or(which.layout_error())?;
                                    Ok((stride, size))
                                });
                            self.contents.ledger.diagnostics.what_if(|v| v.result(wi::STAGED_WORD_GEOMETRY, 0, &geometry, Some(u64::from(layer))));
                            let (stride, size) = geometry?;
                            if io.arena.gpu_written(range) {
                                // Unknown depth codes need an exact source and route.
                                // All possible raw stencil bytes are exact in the stencil pipeline.
                                let job = Samples {
                                    plane: which, layer, rect: rect(p.width, p.height), offset: device_bytes, stride, mask: None,
                                };
                                let draw = draws_with(e, p.base, job, cache, None,
                                    |entry, result| record_values(&self.contents.ledger.diagnostics, entry, result, false))?;
                                let src = self.device_source(io.arena, p.base, range)?;
                                let words = (0..p.samples).map(|sample| ms.plane_words(sample, layer, 0, layout.slice_size))
                                    .collect::<Option<Vec<_>>>().ok_or(which.layout_error());
                                self.contents.ledger.diagnostics.what_if(|v| v.result(wi::STAGED_WORD_GEOMETRY, 1, &words, Some(u64::from(layer))));
                                let words = words?;
                                let end = observed(&self.contents.ledger.diagnostics, wi::STAGED_WORD_GEOMETRY, 3,
                                    device_bytes.checked_add(u64::from(size)).ok_or(name::IMAGE_UPLOAD), Some(device_bytes))?;
                                device_sources.push(DeviceSource { src, words, draw });
                                device_bytes = end;
                                return Ok(None);
                            }
                            let source = self.raw_source_check(io.arena, range);
                            if let Err(why) = source {
                                record_values(&self.contents.ledger.diagnostics, e, &Err(why), false);
                                self.contents.ledger.diagnostics.what_if(|v| {
                                    // A quoted witness is the resident host version of one actual
                                    // guest sample. The source refusal and the full unknown domain
                                    // remain even if this older version passes.
                                    let offset = ms.offset(layer, ms.width / 2, ms.height / 2, ms.frags - 1);
                                    let width = 1u8 << ms.elem_log2;
                                    if let Some(at) = plane.range().base.checked_add(offset) {
                                        if let Some(bits) = cached_sample(io.arena, range, at, width) {
                                            let bytes = bits.to_le_bytes();
                                            let result = cache.output(e, which, Some(&bytes[..usize::from(width)]));
                                            v.check(w::DEPTH_RESTORE_VALUE, which as u8, Outcome::Tainted { pass: result.is_ok() },
                                                Some(u64::from(bits)), result.err());
                                        }
                                    }
                                });
                            }
                            source?;
                            let mut bytes = raw_bytes(&self.contents.ledger.diagnostics, range.len, which)?;
                            let read = io.arena.read(range, &mut bytes);
                            if let Err(why) = read {
                                record_values(&self.contents.ledger.diagnostics, e, &Err(why), false);
                            }
                            read?;
                            let start = buffers.len();
                            let mut regions = Vec::new();
                            upload::detile_slice_msaa(ms, &bytes, layer, &mut buffers, &mut regions);
                            let data = &buffers[regions[0].buffer_offset as usize..];
                            let job = Samples { plane: which, layer, rect: rect(p.width, p.height), offset: regions[0].buffer_offset, stride, mask: None };
                            let result = draws_with(e, p.base, job, cache, Some(data),
                                |entry, result| record_values(&self.contents.ledger.diagnostics, entry, result, true));
                            if result.is_err() { buffers.truncate(start) }
                            result.map(Some)
                        })();
                        self.contents.ledger.diagnostics.what_if(|v| v.result(w::DEPTH_RESTORE_SOURCE, which as u8, &result, Some(u64::from(layer))));
                        match result {
                            Ok(Some(job)) => jobs.push(job),
                            Ok(None) => {}
                            Err(why) => {
                                self.observe_image_result(ImageStage::DepthRestoreSource, &result, || {
                                    Some(depth_region(p, e, Rectangle { plane: which, layer, level: 0, rect: rect(p.width, p.height) }))
                                });
                                names.insert(why);
                            }
                        }
                    }
                }
                let full = jobs.len();
                jobs.extend(mixed_jobs);
                let cpu_result = if !jobs.is_empty() {
                    match self.msaa_stage(&buffers).and_then(|addr| {
                        self.record_depth_draws(io.rec, e, cache, pattern, addr, &jobs)
                    }) {
                        Ok(()) => {
                            written.extend(jobs[..full].iter().map(|d| (d.job.layer, aspect(d.job.plane))));
                            Ok(())
                        }
                        Err(why) => Err(why),
                    }
                } else { Ok(()) };
                if !device_sources.is_empty() {
                    let result = self.restore_device_sources(io.rec, e, cache, pattern, device_sources, device_bytes);
                    self.contents.ledger.diagnostics.what_if(|v| v.result(w::DEPTH_RESTORE_BATCH, 1, &result, Some(device_bytes)));
                    self.observe_image_result(ImageStage::DepthRestoreDevice, &result, || Some(depth_batch_region(p, e)));
                    match result {
                        Ok(layers) => written.extend(layers),
                        Err(why) => { names.insert(why); }
                    }
                } else {
                    self.contents.ledger.diagnostics.what_if(|v| v.check(w::DEPTH_RESTORE_BATCH, 1,
                        Outcome::NotApplicable("no_device_depth_source"), None, None));
                }
                let clear_result = record_clear_regions(io.rec, e, p.base, &clears, Some(pattern));
                if D::ENABLED && clear_result.is_err() {
                    self.observe_clear_inputs(p, e, &clears);
                }
                match self.finish_msaa_restore(cpu_result, clear_result, || depth_batch_region(p, e)) {
                    Ok(()) => written.extend(mixed_complete),
                    Err(why) => { names.insert(why); }
                }
            }
            Err(why) => {
                self.contents.ledger.diagnostics.record(|out| {
                    let region = Some(depth_batch_region(p, e));
                    out.image_finding(ImageStage::DepthRestoreSetup, region, ImageResult::Failed(why));
                    for stage in [ImageStage::DepthRestoreCpu, ImageStage::DepthRestoreDevice, ImageStage::DepthRestoreClear] {
                        out.image_finding(stage, region, ImageResult::Blocked(ImageStage::DepthRestoreSetup));
                    }
                });
                names.insert(why);
            }
        }
        self.contents.ledger.diagnostics.what_if(|v| {
            let outcome = if e.depth_contents.is_some() {
                Outcome::Selector { taken: !written.is_empty(), route: "publish_completed_depth_regions" }
            } else {
                Outcome::Unresolved("depth_contents_ledger")
            };
            v.check(wi::DEPTH_CONTENTS_MUTATION, 0, outcome, Some(written.len() as u64), None);
        });
        let Some(contents) = &mut e.depth_contents else { return };
        for (layer, aspect) in written {
            contents.clear((layer, 1), aspect);
        }
        let layers = (p.skip_layers, p.layers.saturating_sub(p.skip_layers));
        let missing_depth = contents.missing(DsPlane::Depth, layers);
        e.stencil_hole = contents.missing(DsPlane::Stencil, layers);
        if missing_depth { names.insert(name::IMAGE_MSAA_DEPTH); }
        if e.stencil_hole { names.insert(name::TARGET_STENCIL); }
        e.created_holes = missing_depth || e.stencil_hole;
        e.pending = names.into_iter().map(str::to_string).collect();
    }

    pub(in crate::gpu::native_frame::images) fn observe_clear_inputs(&mut self, p: &Plan, e: &Entry, clears: &[ClearRegion]) {
        self.contents.ledger.diagnostics.record(|out| {
            for &ClearRegion { region, value } in clears {
                if let Err(why) = clear_value(e.format, region.plane, value) {
                    out.image_finding(ImageStage::DepthRestoreClear, Some(depth_region(p, e, region)), ImageResult::Failed(why));
                }
            }
        });
    }

    pub(in crate::gpu::native_frame::images) fn raw_source_check(&self, arena: &dyn Arena, range: GuestRange) -> Result<(), &'static str> {
        let result = (|| {
            let end = range.base + range.len;
            if self.contents.ledger.homes.has_skipped_writer(range.base, end) || self.refills.voided.overlaps(range.base, end) {
                return Err(hole::READ_BEFORE_WRITE);
            }
            if arena.gpu_written(range) || arena.gpu_image_dirty(range)
                || self.contents.session_written_ranges.overlaps(range.base, end)
            {
                return Err(name::IMAGE_MSAA_DEPTH);
            }
            if arena.non_resident(range) || arena.save_hole(range).is_some() {
                return Err(name::IMAGE_MSAA_DEPTH);
            }
            Ok(())
        })();
        observed(&self.contents.ledger.diagnostics, wi::RAW_SOURCE_CHECK, 0, result, Some(range.base))
    }

    fn device_source(&self, arena: &dyn Arena, base: u64, r: GuestRange) -> Result<BufRef, &'static str> {
        let end = r.base + r.len;
        if self.refills.voided.overlaps(r.base, end) || self.contents.ledger.homes.has_skipped_writer(r.base, end)
            || arena.gpu_image_dirty(r) || arena.non_resident(r) || self.two_homes(arena, base, r.base, end)
        {
            return Err(name::IMAGE_TWO_HOMES);
        }
        let mut written = RangeSet::default();
        for (lo, hi) in arena.gpu_written_pieces(r) { written.add(lo, hi) }
        if !written.covers(r.base, end) {
            return Err(name::IMAGE_GPU_WRITTEN_RANGE);
        }
        let src = arena.locate(r)?;
        if src.offset % 4 != 0 || !gpudetile::available() {
            return Err(name::IMAGE_GPU_WRITTEN_RANGE);
        }
        Ok(src)
    }

    fn restore_device_sources(
        &mut self, rec: &mut dyn Recorder, e: &Entry, cache: &Pipelines, pattern: Held, sources: Vec<DeviceSource>, bytes: u64,
    ) -> Result<Vec<(u32, vk::ImageAspectFlags)>, &'static str> {
        let c = ctx();
        // The graphics route's queue must also be able to run the existing
        // buffer detiler. No CPU reads are used to obtain device-written values.
        let diag = &self.contents.ledger.diagnostics;
        // VkQueueFamilyProperties: "queueFlags is a bitmask of VkQueueFlagBits indicating capabilities of the queues".
        let compute = c.queue_family_properties[c.queue_family as usize].queue_flags.contains(vk::QueueFlags::COMPUTE);
        diag.what_if(|v| wi::exact(v, wi::COMPUTE_QUEUE, compute, Some(u64::from(c.queue_family))));
        if !compute {
            diag.what_if(|v| wi::blocked(v, &[wi::DEVICE_BUFFER_ALLOCATION, wi::DETILE_RECORD, wi::RECORD_DEVICE_DRAWS], "depth_detile_compute_queue"));
            return Err(name::IMAGE_GPU_WRITTEN_RANGE);
        }
        let allocated = c.device_buffer_addressed(bytes, vk::BufferUsageFlags::STORAGE_BUFFER).map_err(|_| name::IMAGE_UPLOAD);
        let (buffer, memory, addr) = observed(diag, wi::DEVICE_BUFFER_ALLOCATION, 0, allocated, Some(bytes)).inspect_err(|_| {
            diag.what_if(|v| wi::blocked(v, &[wi::SOURCE_ADDRESS, wi::CMD_STATE, wi::DETILE_RECORD, wi::RECORD_DEVICE_DRAWS],
                "device_depth_staging_buffer"));
        })?;
        self.hold(memstat::Kind::Upload, buffer, memory, bytes);
        let dst = BufRef { buffer, offset: 0, len: bytes };
        let mut detile = Vec::new();
        let mut draws = Vec::new();
        for source in sources {
            rec.buffer_use(source.src, Use::Read);
            let address = c.buffer_address(source.src.buffer).checked_add(source.src.offset).ok_or(name::IMAGE_GPU_WRITTEN_RANGE);
            let src = observed(&self.contents.ledger.diagnostics, wi::SOURCE_ADDRESS, 0, address, Some(source.src.offset))?;
            let job = source.draw.job;
            for (s, words) in source.words.into_iter().enumerate() {
                detile.push(gpudetile::Job { src, dst: addr + job.offset + s as u64 * u64::from(job.stride), words });
            }
            draws.push(source.draw);
        }
        rec.buffer_use(dst, Use::Write);
        let cmd = rec.cmd();
        let state = rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(name::IMAGE_GPU_WRITTEN_RANGE));
        let diag = &self.contents.ledger.diagnostics;
        observed(diag, wi::CMD_STATE, 0, state.map_or(Ok(()), Err), None).inspect_err(|_| {
            diag.what_if(|v| wi::blocked(v, &[wi::DETILE_RECORD, wi::RECORD_DEVICE_DRAWS], "depth_detile_command_state"));
        })?;
        observed(diag, wi::DETILE_RECORD, 0, gpudetile::record(cmd, &detile), None).inspect_err(|_| {
            diag.what_if(|v| wi::blocked(v, &[wi::RECORD_DEVICE_DRAWS], "recorded_depth_detile"));
        })?;
        rec.buffer_use(dst, Use::Read);
        let record = self.record_depth_draws(rec, e, cache, pattern, addr, &draws);
        observed(&self.contents.ledger.diagnostics, wi::RECORD_DEVICE_DRAWS, 0, record, None)?;
        Ok(draws.iter().map(|d| (d.job.layer, aspect(d.job.plane))).collect())
    }

    pub(in crate::gpu::native_frame::images) fn restore_samples_to_held(&mut self, io: &mut Io<'_>, base: u64, bytes: &[u8], jobs: &[Samples]) -> Result<(), &'static str> {
        let diag = &self.contents.ledger.diagnostics;
        diag.what_if(|v| wi::route(v, wi::NO_JOBS, jobs.is_empty(), "no_sample_jobs", Some(jobs.len() as u64)));
        if jobs.is_empty() { return Ok(()) }
        let graphics = io.rec.graphics_queue().then_some(()).ok_or(GRAPHICS_QUEUE);
        observed(diag, wi::GRAPHICS_QUEUE, 0, graphics, Some(base)).inspect_err(|_| {
            diag.what_if(|v| wi::blocked(v, wi::HELD_AFTER_QUEUE, "held_sample_graphics_queue"));
        })?;
        let pipeline = PIPELINES.get().ok_or(PIPELINE).and_then(|p| p.as_ref().map_err(|&n| n));
        let cache = observed(diag, wi::HELD_SAMPLE_PIPELINE, 0, pipeline, Some(base)).inspect_err(|_| {
            diag.what_if(|v| wi::blocked(v, &wi::HELD_AFTER_QUEUE[1..], "held_sample_pipeline_cache"));
        })?;
        let held = self.active.surfaces.get_mut(&base).ok_or(name::IMAGE_MSAA_DEPTH);
        let e = observed(diag, wi::HELD_IMAGE, 0, held, Some(base)).inspect_err(|_| {
            diag.what_if(|v| wi::blocked(v, &wi::HELD_AFTER_QUEUE[2..], "held_depth_image_incarnation"));
        })?;
        let pattern = selected_pattern(e, io.rec, None);
        let pattern = observed(diag, wi::HELD_SAMPLE_PIPELINE, 1, pattern, Some(base)).inspect_err(|_| {
            diag.what_if(|v| {
                for &job in jobs {
                    observe_sample_offset(v, bytes, job, e.samples);
                }
                wi::blocked(v, wi::HELD_RECORD, "held_depth_sample_pattern");
            });
        })?;
        let mut planned = Vec::with_capacity(jobs.len());
        for &job in jobs {
            let pattern_check = io.rec.depth_pattern_check(e.image, subresource(job.layer), pattern, ClearEvidence::PendingUnproven);
            diag.what_if(|v| {
                if pattern_check.is_err() {
                    observe_sample_offset(v, bytes, job, e.samples);
                    wi::blocked(v, wi::HELD_RECORD, "held_depth_sample_pattern");
                }
            });
            pattern_check?;
            let values = observed(diag, wi::SAMPLE_OFFSETS, 0, sample_values(bytes, job, e.samples), Some(job.offset))?;
            planned.push(draws_with(e, base, job, cache, Some(values), |_, result| {
                diag.what_if(|v| v.result(wi::DEPTH_READABLE_BYTES, 0, result, Some(job.offset)));
            })?);
        }
        let addr = self.msaa_stage(bytes);
        let addr = observed(&self.contents.ledger.diagnostics, wi::MSAA_STAGE, 0, addr, Some(bytes.len() as u64))?;
        let scratch = self.uint_scratch(cache, pattern, &planned);
        let scratch = observed(&self.contents.ledger.diagnostics, wi::UINT_SCRATCH, 0, scratch, Some(base))?;
        let e = self.active.surfaces.get(&base).ok_or(name::IMAGE_MSAA_DEPTH)?;
        let result = record(io.rec, e, cache, pattern, addr, &planned, scratch.as_ref());
        if let Some(scratch) = scratch { self.depth_bindings.depth_moves.retire_uint(scratch); }
        observed(&self.contents.ledger.diagnostics, wi::RECORD_HELD_SAMPLES, 0, result, Some(base))
    }

    pub(in crate::gpu::native_frame::images) fn clear_regions_to_held(&mut self, io: &mut Io<'_>, base: u64, jobs: &[ClearRegion]) -> Result<(), &'static str> {
        if jobs.is_empty() { return Ok(()) }
        let e = self.active.surfaces.get_mut(&base).ok_or(name::IMAGE_MSAA_DEPTH)?;
        let pattern = (e.samples > 1).then(|| selected_pattern(e, io.rec, None)).transpose()?;
        record_clear_regions(io.rec, e, base, jobs, pattern)
    }
}

#[inline(always)]
fn observed<D: ImageDiagnostics, T>(diag: &D, rule: w::Rule, part: u8, result: Result<T, &'static str>, operand: Option<u64>) -> Result<T, &'static str> {
    diag.what_if(|v| v.result(rule, part, &result, operand));
    result
}

fn raw_bytes<D: ImageDiagnostics>(diag: &D, len: u64, which: DsPlane) -> Result<Vec<u8>, &'static str> {
    let size = usize::try_from(len).map_err(|_| which.layout_error());
    let size = observed(diag, wi::RAW_SIZE_OR_ALLOC, 0, size, Some(len))?;
    let mut bytes = Vec::new();
    let allocation = bytes.try_reserve_exact(size).map_err(|_| name::IMAGE_UPLOAD);
    observed(diag, wi::RAW_SIZE_OR_ALLOC, 1, allocation, Some(len))?;
    bytes.resize(size, 0);
    Ok(bytes)
}

fn observe_sample_offset(v: &mut w::Visits, bytes: &[u8], job: Samples, samples: u32) {
    // Only the sample pattern proof is removed. Neither the range nor its
    // contents are substituted, and a failed check can still reject this span.
    let result = sample_values(bytes, job, samples);
    v.check(wi::SAMPLE_OFFSETS, 0, Outcome::Assumed { pass: result.is_ok(), proof: "held_depth_sample_pattern" },
        Some(job.offset), result.err());
}

fn cached_sample(arena: &dyn Arena, plane: GuestRange, base: u64, width: u8) -> Option<u32> {
    if !matches!(width, 1 | 2 | 4) || base < plane.base
        || base.checked_add(u64::from(width))? > plane.base.checked_add(plane.len)?
    {
        return None;
    }
    let word = GuestRange { base, len: u64::from(width) };
    if arena.non_resident(word) || arena.save_hole(word).is_some() { return None }
    let mut bits = 0u32;
    for offset in 0..width {
        let byte = arena.what_if_byte(base + u64::from(offset))?;
        bits |= u32::from(byte) << (8 * offset);
    }
    Some(bits)
}

fn sample_values(bytes: &[u8], job: Samples, samples: u32) -> Result<&[u8], &'static str> {
    let lo = usize::try_from(job.offset).map_err(|_| name::IMAGE_UPLOAD)?;
    let len = job.stride.checked_mul(samples).ok_or(name::IMAGE_UPLOAD)? as usize;
    bytes.get(lo..lo.checked_add(len).ok_or(name::IMAGE_UPLOAD)?).ok_or(name::IMAGE_UPLOAD)
}

pub(in crate::gpu::native_frame::images) fn depth_batch_region(p: &Plan, e: &Entry) -> ImageRegion {
    ImageRegion { base: p.base, image: e.image, aspect: e.aspect.as_raw(), levels: (0, p.levels),
        layers: (p.skip_layers, p.layers.saturating_sub(p.skip_layers)), rect: None, samples: None }
}

pub(in crate::gpu::native_frame::images) fn depth_region(p: &Plan, e: &Entry, region: Rectangle) -> ImageRegion {
    ImageRegion { aspect: aspect(region.plane).as_raw(), levels: (region.level, 1), layers: (region.layer, 1),
        rect: Some((region.rect.offset.x, region.rect.offset.y, region.rect.extent.width, region.rect.extent.height)),
        ..depth_batch_region(p, e) }
}

fn clear_value(format: vk::Format, plane: DsPlane, value: u32) -> Result<vk::ClearDepthStencilValue, &'static str> {
    // Vulkan Clear Commands take a depth value in [0,1], absent an unrestricted
    // route. This restore additionally requires an exact saved sample value.
    match plane {
        DsPlane::Depth => {
            let depth = f32::from_bits(value);
            if !((0.0..=1.0).contains(&depth)) || depth.is_subnormal() || value == (-0.0f32).to_bits() {
                return Err(IMAGE_REFILL_DEPTH_RANGE);
            }
            if format == vk::Format::D16_UNORM && !matches!(depth, 0.0 | 1.0) { return Err(PRECISION) }
            Ok(vk::ClearDepthStencilValue { depth, stencil: 0 })
        }
        DsPlane::Stencil if value <= 255 => Ok(vk::ClearDepthStencilValue { depth: 0.0, stencil: value }),
        DsPlane::Stencil => Err(name::TARGET_STENCIL),
    }
}

pub(in crate::gpu::native_frame::images) fn record_clear_regions(
    rec: &mut dyn Recorder, e: &mut Entry, base: u64, jobs: &[ClearRegion], pattern: Option<Held>,
) -> Result<(), &'static str> {
    if jobs.is_empty() { return Ok(()) }
    if !rec.graphics_queue() { return Err(GRAPHICS_QUEUE) }
    let mut planned = Vec::with_capacity(jobs.len());
    for &ClearRegion { region, value } in jobs {
        let plane = region.plane;
        let clear = clear_value(e.format, plane, value)?;
        if let Some(pattern) = pattern {
            rec.depth_pattern_check(e.image, subresource(region.layer), pattern, ClearEvidence::PendingUnproven)?;
        }
        let view = NativeImages::<NoDiag>::view_in(e, base, ViewKey {
            ty: vk::ImageViewType::TYPE_2D.as_raw(), format: e.format.as_raw(), aspect: aspect(plane).as_raw(),
            comps: [0; 4], levels: (region.level, 1), layers: (region.layer, 1), purpose: Purpose::Depth, min_lod: 0,
        })?;
        planned.push((region, clear, view));
    }
    let d = &ctx().device;
    for (region, value, view) in planned {
        rec.image_use(e.image, e.aspect, Use::Depth { write: true });
        let cmd = rec.graphics_utility_cmd();
        if let Some(why) = rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(GRAPHICS_QUEUE)) {
            return Err(why);
        }
        order_depth_attachments(cmd);
        let attachment = vk::RenderingAttachmentInfo::default().image_view(view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE);
        let info = vk::RenderingInfo::default().render_area(region.rect).layer_count(1);
        let info = if region.plane == DsPlane::Depth { info.depth_attachment(&attachment) } else { info.stencil_attachment(&attachment) };
        let written = aspect(region.plane);
        let clear = vk::ClearAttachment::default().aspect_mask(written)
            .clear_value(vk::ClearValue { depth_stencil: value });
        let rect = vk::ClearRect::default().rect(region.rect).layer_count(1);
        // Vulkan vkCmdClearAttachments clears all samples in the named
        // rectangle and aspect. LOAD/STORE protects the rest of the image.
        unsafe {
            d.cmd_begin_rendering(cmd, &info);
            d.cmd_clear_attachments(cmd, &[clear], &[rect]);
            d.cmd_end_rendering(cmd);
        }
        if let Some(pattern) = pattern {
            rec.depth_image_rendered(e.image, subresource(region.layer), pattern, written);
        }
    }
    Ok(())
}
fn uint_rect(mut rect: vk::Rect2D, quad: bool) -> vk::Rect2D {
    rect.offset.x = if quad { rect.offset.x & 1 } else { 0 };
    rect.offset.y = if quad { rect.offset.y & 1 } else { 0 };
    rect
}

fn copy_uint_depth(rec: &mut dyn Recorder, e: &Entry, scratch: &UintScratch, job: Samples, color: vk::Rect2D, to_depth: bool) -> Result<(), &'static str> {
    let color_aspect = vk::ImageAspectFlags::COLOR;
    let color_layer = vk::ImageSubresourceLayers::default().aspect_mask(color_aspect).layer_count(1);
    let depth_layer = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::DEPTH)
        .base_array_layer(job.layer).layer_count(1);
    let offset = |r: vk::Rect2D| vk::Offset3D { x: r.offset.x, y: r.offset.y, z: 0 };
    let color = (scratch.image, color_aspect, color_layer, offset(color));
    let depth = (e.image, e.aspect, depth_layer, offset(job.rect));
    let (src, dst) = if to_depth { (color, depth) } else { (depth, color) };
    rec.image_use(src.0, src.1, Use::TransferSrc);
    rec.image_use(dst.0, dst.1, Use::TransferDst);
    let cmd = rec.cmd();
    if let Some(why) = rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(GRAPHICS_QUEUE)) {
        return Err(why);
    }
    let region = vk::ImageCopy::default().src_subresource(src.2).src_offset(src.3)
        .dst_subresource(dst.2).dst_offset(dst.3)
        .extent(vk::Extent3D { width: job.rect.extent.width, height: job.rect.extent.height, depth: 1 });
    // Vulkan Formats lists R16_UINT for D16 in "Compatible Formats for Depth-Stencil to/from Color Copies".
    // With maintenance8 these are "bit-wise copy operations". Copies VUID 00136 requires matching sample counts.
    unsafe { ctx().device.cmd_copy_image(cmd, src.0, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        dst.0, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]) };
    Ok(())
}

fn record(rec: &mut dyn Recorder, e: &Entry, cache: &Pipelines, pattern: Held, addr: u64, jobs: &[Draws], scratch: Option<&UintScratch>) -> Result<(), &'static str> {
    let device = &ctx().device;
    let locations = LocChain::new(pattern);
    for draw in jobs {
        let mut job = draw.job;
        let color = (draw.output == Output::Uint16).then(|| scratch.expect("integer restore scratch was prepared"));
        let partial = job.mask.is_some_and(|mask| mask != (1 << e.samples) - 1);
        let (view, layout, load, width, height) = if let Some(scratch) = color {
            let rect = uint_rect(job.rect, pattern.1);
            // A Vulkan image copy affects all samples. Keep samples the map did
            // not replace by copying their bits into the integer attachment first.
            if partial { copy_uint_depth(rec, e, scratch, job, rect, false)?; }
            rec.image_use(scratch.image, vk::ImageAspectFlags::COLOR, Use::Color);
            job.rect = rect;
            (scratch.view, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                if partial { vk::AttachmentLoadOp::LOAD } else { vk::AttachmentLoadOp::DONT_CARE }, scratch.extent.width, scratch.extent.height)
        } else {
            rec.image_use(e.image, e.aspect, Use::Depth { write: true });
            (draw.view, vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, vk::AttachmentLoadOp::LOAD, e.width, e.height)
        };
        let cmd = rec.graphics_utility_cmd();
        if let Some(why) = rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(GRAPHICS_QUEUE)) {
            return Err(why);
        }
        // Ordered attachment use can elide a same-layout transition. A
        // new instance's LOAD still needs visibility of the prior STORE.
        if color.is_none() { order_depth_attachments(cmd); }
        let scissor = [job.rect];
        let viewport = [vk::Viewport::default().width(width as f32).height(height as f32).min_depth(0.0).max_depth(1.0)];
        let attachment = [vk::RenderingAttachmentInfo::default().image_view(view)
            .image_layout(layout).load_op(load).store_op(vk::AttachmentStoreOp::STORE)];
        let info = vk::RenderingInfo::default().render_area(job.rect).layer_count(1);
        let info = if color.is_some() { info.color_attachments(&attachment) }
            else if job.plane == DsPlane::Depth { info.depth_attachment(&attachment[0]) }
            else { info.stencil_attachment(&attachment[0]) };
        let bit_passes = draw.output == Output::StencilBit;
        unsafe {
            device.cmd_begin_rendering(cmd, &info);
            if bit_passes && job.mask.is_none() {
                let clear = vk::ClearAttachment::default().aspect_mask(vk::ImageAspectFlags::STENCIL)
                    .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 } });
                device.cmd_clear_attachments(cmd, &[clear], &[vk::ClearRect::default().rect(job.rect).layer_count(1)]);
            }
            for &(sample, pipeline) in &draw.pipes {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                device.cmd_set_viewport(cmd, 0, &viewport);
                device.cmd_set_scissor(cmd, 0, &scissor);
                if e.locations {
                    (set_sample_locations().unwrap())(cmd, &locations.info());
                }
                if bit_passes && job.mask.is_some() {
                    // Reset only the selected samples before setting bits.
                    device.cmd_set_stencil_write_mask(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0xff);
                    device.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0);
                    push_draw(device, cmd, cache.layout, job, addr, sample, 0);
                }
                if bit_passes {
                    device.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0xff);
                }
                for &bit in stencil_passes(bit_passes) {
                    // Vulkan Stencil Test: REPLACE sets reference, writeMask selects
                    // the bits modified. A fragment discarded before late tests writes none.
                    if bit_passes {
                        device.cmd_set_stencil_write_mask(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, u32::from(bit));
                    }
                    push_draw(device, cmd, cache.layout, job, addr, sample, bit);
                }
            }
            device.cmd_end_rendering(cmd);
        }
        if let Some(scratch) = color { copy_uint_depth(rec, e, scratch, draw.job, job.rect, true)?; }
        rec.depth_image_rendered(e.image, subresource(job.layer), pattern, aspect(job.plane));
    }
    Ok(())
}

unsafe fn push_draw(device: &ash::Device, cmd: vk::CommandBuffer, layout: vk::PipelineLayout, job: Samples, addr: u64, sample: u32, bit: u8) {
    let at = addr + job.offset;
    let pc = [at as u32, (at >> 32) as u32, job.stride, job.rect.extent.width, job.rect.extent.height,
        job.rect.offset.x as u32, job.rect.offset.y as u32, sample | (u32::from(bit) << 8)];
    let bytes = std::slice::from_raw_parts(pc.as_ptr().cast::<u8>(), std::mem::size_of_val(&pc));
    device.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::FRAGMENT, 0, bytes);
    device.cmd_draw(cmd, 3, 1, 0, 0);
}

fn order_depth_attachments(cmd: vk::CommandBuffer) {
    let tests = vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
    let access = vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE;
    let order = [vk::MemoryBarrier2::default().src_stage_mask(tests)
        .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
        .dst_stage_mask(tests).dst_access_mask(access)];
    unsafe { ctx().device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&order)) };
}

fn stencil_passes(fallback: bool) -> &'static [u8] {
    if fallback { &[1, 2, 4, 8, 16, 32, 64, 128] } else { &[0] }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wifimg_held_offset_shadow_and_strict_agree_with_supplied_pattern() {
        let bytes = [0u8; 116];
        let make_job = |offset, stride| Samples {
            plane: DsPlane::Depth, layer: 0, rect: rect(2, 2), offset, stride, mask: None,
        };
        for (job, samples, pass) in [
            (make_job(0, 16), 4, true),
            (make_job(52, 16), 4, true),
            (make_job(53, 16), 4, false),
            (make_job(u64::MAX - 1, 16), 4, false),
            (make_job(0, 0x4000_0000), 4, false),
        ] {
            let diagnostic = WithImageWhatIf::<NoDiag>::default();
            diagnostic.what_if(|visits| observe_sample_offset(visits, &bytes, job, samples));
            let real = sample_values(&bytes, job, samples);
            assert_eq!(real.is_ok(), pass);
            assert_eq!(wi::outcomes(&diagnostic, wi::SAMPLE_OFFSETS),
                [Outcome::Assumed { pass, proof: "held_depth_sample_pattern" }]);
            if let Ok(span) = real {
                assert_eq!(span.len(), (job.stride * samples) as usize);
            }
            assert_eq!(bytes, [0u8; 116]);
        }
    }

    #[test]
    fn wifimg_cached_depth_witness_keeps_version_and_requires_all_bytes() {
        struct Host { bytes: [u8; 4], captured: u8 }
        impl Arena for Host {
            fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { Err("test_has_no_device_address") }
            fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { Err("test_current_device_writer") }
            fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
            fn what_if_byte(&self, addr: u64) -> Option<u8> {
                let i = usize::try_from(addr.checked_sub(0x4000)?).ok()?;
                ((1u8.checked_shl(i.try_into().ok()?)? & self.captured) != 0).then(|| self.bytes[i])
            }
        }
        let plane = GuestRange { base: 0x4000, len: 4 };
        let offer = Offer::enabled(&crate::gpu::offer::Report::default(), true);
        let host = Host { bytes: 0.25f32.to_le_bytes(), captured: 15 };
        let repaired = Host { bytes: 0x3f80_0001u32.to_le_bytes(), captured: 15 };
        for (source, strict) in [(&host, Ok(())), (&repaired, Err(IMAGE_REFILL_DEPTH_RANGE))] {
            let captured = cached_sample(source, plane, plane.base, 4).unwrap();
            assert_eq!(validate_values(Output::Depth32, offer, &captured.to_le_bytes()), strict);
            assert_eq!(source.read(plane, &mut [0; 4]), Err("test_current_device_writer"));
        }
        let incomplete = Host { captured: 0b1011, ..host };
        assert!(cached_sample(&incomplete, plane, plane.base, 4).is_none());
        assert!(cached_sample(&repaired, plane, plane.base + 1, 4).is_none());
    }

    #[test]
    fn wifimg_depth_domain_includes_late_non_endpoint_code() {
        let offer = Offer::enabled(&crate::gpu::offer::Report::default(), true);
        let mut bytes = vec![0xff; 514];
        assert_eq!(validate_values(Output::Depth16, offer, &bytes), Ok(()));
        bytes[438..440].copy_from_slice(&0x786du16.to_le_bytes());
        assert_eq!(validate_values(Output::Depth16, offer, &bytes), Err(PRECISION));
        for (code, expected) in [
            (0u32, Ok(())), (0x3f80_0000, Ok(())),
            (0x3f80_0001, Err(IMAGE_REFILL_DEPTH_RANGE)),
            (0x7fc0_005a, Err(IMAGE_REFILL_DEPTH_RANGE)),
        ] {
            assert_eq!(validate_values(Output::Depth32, offer, &code.to_le_bytes()), expected);
        }
    }

    #[test]
    fn allwhy_restore_keeps_both_attempted_errors_at_their_origin_and_preserves_the_first() {
        use crate::gpu::native_frame::compute::Verdict;
        use crate::gpu::native_frame::issue::allwhy::{Collect, ReplayDiagnostics};
        use crate::hle::libs::agc_cmd::op::DRAW_INDEX_AUTO;

        let mut images = NativeImages::<<Collect as ReplayDiagnostics>::Images>::with_diagnostics();
        let at = At { queue: 1, submit: 9, packet: 0x2100, seq: 7 };
        images.observe_image_frame(3);
        images.observe_image_command(at);
        let region = ImageRegion { base: 0x8000, image: vk::Image::null(), aspect: vk::ImageAspectFlags::DEPTH.as_raw(),
            levels: (0, 1), layers: (1, 2), rect: None, samples: None };
        for (cpu, clear) in [
            (Ok(()), Ok(())), (Err(name::IMAGE_UPLOAD), Ok(())),
            (Ok(()), Err(PRECISION)), (Err(name::IMAGE_UPLOAD), Err(PRECISION)),
        ] {
            let expected = cpu.and(clear);
            assert_eq!(images.finish_msaa_restore(cpu, clear, || region), expected);
            let mut totals = <Collect as ReplayDiagnostics>::Totals::default();
            let mut frame = Collect::start(&totals, 3);
            let evidence = frame.start(at, DRAW_INDEX_AUTO);
            images.observe_image_writes(at.cmd(), true, evidence, None);
            assert_eq!(evidence.contains(name::IMAGE_UPLOAD), cpu.is_err());
            assert_eq!(evidence.contains(PRECISION), clear.is_err());
            frame.finish(at, DRAW_INDEX_AUTO, Verdict::Done, None, false, false);
            let report = Collect::finish(frame, &mut totals).unwrap();
            assert_eq!(report.contains("DepthRestoreCpu"), cpu.is_err());
            assert_eq!(report.contains("DepthRestoreClear"), clear.is_err());
            images.observe_image_command(at);
        }

        let mut off = NativeImages::new();
        assert_eq!(off.finish_msaa_restore(Err(name::IMAGE_UPLOAD), Err(PRECISION), || panic!("built disabled observation")), Err(name::IMAGE_UPLOAD));
    }

    #[test]
    fn depthslice8_d16_float_export_admits_only_exact_endpoints() {
        let offer = Offer::enabled(&crate::gpu::offer::Report::default(), true);
        for code in 0..=u16::MAX {
            let bytes = code.to_le_bytes();
            assert_eq!(validate_values(Output::Depth16, offer, &bytes),
                if matches!(code, 0 | u16::MAX) { Ok(()) } else { Err(PRECISION) });
        }
    }

    #[test]
    fn depthslice9_exact_d16_requires_extension_feature_and_format_count() {
        for api in [vk::API_VERSION_1_0, vk::API_VERSION_1_1] {
            for extension in [false, true] {
                for feature in [false, true] {
                    let mut report = crate::gpu::offer::Report::nothing();
                    report.api_version = api;
                    report.features.maintenance8 = feature;
                    if extension { report.extensions.insert("VK_KHR_maintenance8".into()); }
                    let offer = Offer::enabled(&report, true);
                    for count in [2, 4, 8] {
                        let exact = api == vk::API_VERSION_1_1 && extension && feature && count == 4;
                        assert_eq!(offer.exact_d16(vk::SampleCountFlags::TYPE_4, count), if exact { Ok(()) } else { Err(PRECISION) });
                    }
                    assert_eq!(validate_values(Output::Depth16, offer, &[0, 0, 255, 255]), Ok(()));
                    assert_eq!(validate_values(Output::Depth16, offer, &[1, 0]), Err(PRECISION));
                }
            }
        }
    }

    #[test]
    fn depthslice7_device_routes() {
        for sample_rate in [false, true] {
            for stencil_export in [false, true] {
                let mut r = crate::gpu::offer::Report::default();
                r.features.sample_rate_shading = sample_rate;
                r.features.shader_int64 = true;
                if stencil_export { r.extensions.insert("VK_EXT_shader_stencil_export".into()); }
                let offer = Offer::enabled(&r, true);
                assert!(offer.address);
                assert!(!Offer::enabled(&r, false).address);
                let st = offer.output(vk::Format::D32_SFLOAT_S8_UINT, DsPlane::Stencil).unwrap();
                assert_eq!(st, if stencil_export { Output::StencilReference } else { Output::StencilBit });
                for count in [2, 4, 8] {
                    let masks: Vec<_> = samples_for(offer.sample_rate, count).map(|s| mask_for(offer.sample_rate, count, s)).collect();
                    assert_eq!(masks.len(), if sample_rate { 1 } else { count as usize });
                    assert_eq!(masks.iter().fold(0, |acc, m| acc | m), (1 << count) - 1);
                    if !sample_rate { assert!(masks.iter().all(|m| m.count_ones() == 1)); }
                }
                for value in 0u8..=255 {
                    let applied = stencil_passes(true).iter().fold(0, |stencil, &mask| {
                        // REPLACE with reference 0xff and bit write mask.
                        if value & mask == 0 { stencil } else { stencil | (stencil_state().reference as u8 & mask) }
                    });
                    assert_eq!(applied, value);
                }
                assert_eq!(validate_values(Output::Depth16, offer, &[0, 0, 255, 255]), Ok(()));
                assert_eq!(validate_values(Output::Depth16, offer, &[1, 0]), Err(PRECISION));
                for v in [f32::NAN, -0.0, f32::from_bits(1), -1.0, 2.0] {
                    assert_eq!(validate_values(Output::Depth32, offer, &v.to_le_bytes()), Err(IMAGE_REFILL_DEPTH_RANGE));
                }
                for v in [0.0f32, 0.125, 1.0] {
                    assert_eq!(validate_values(Output::Depth32, offer, &v.to_le_bytes()), Ok(()));
                }
                r.limits.shader_float_controls = [2, 2, 0, 0, 0];
                let precise = Offer::enabled(&r, true);
                assert_eq!(validate_values(Output::Depth32, precise, &(-0.0f32).to_le_bytes()), Ok(()));
                assert_eq!(validate_values(Output::Depth32, precise, &1u32.to_le_bytes()), Ok(()));
            }
        }
    }
}
