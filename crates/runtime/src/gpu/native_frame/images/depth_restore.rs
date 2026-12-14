//! Restore distinct saved DB samples through ordinary Vulkan attachment operations.

use crate::gpu::native_frame::issue::allwhy::writer_log::{ReadVersion, Resource};
use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::issue::allwhy::{ImageRegion, ImageResult, ImageStage};
use crate::gpu::native_frame::resource::{ClearValue, Content};
use crate::gpu::native_frame::issue::allwhy::what_if::{Outcome, wifimg as w};
use w::wifimg_create as wi;

// The constructor is local to the producer. Ordinary diagnostic visits carry no proof.
pub(crate) struct RestoreProof(());
#[cfg(test)]
impl RestoreProof {
    pub(crate) const SOURCE: &'static str = file!();
}
use crate::gpu::native_frame::hostlife::vk_lost;
use crate::gpu::native_pass::direct::{device::set_sample_locations, work::{DeviceWork, Site}};
use crate::gpu::native_frame::issue::barrier::{ClearEvidence, Held, LocChain, Subresources};
use crate::gpu::native_frame::msaa;
use rdna::kernels::depth_restore::{self as shaders, Output};
use rdna::seal::{Evaluation, EvaluationPolicy, Off as SealOff};
use std::sync::OnceLock;
use sparse::depth_remap::{MetadataCache, Rectangle, TileSource, take_stage_rectangle};

const SEAL_ROUTE: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg",
    owner: "images/depth_restore.rs::restore_saved_depth",
    check: "image.depth.restore.route",
    part: "0",
    prerequisite: "sample count",
};
const SEAL_PLANE_RANGE: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg",
    owner: "images/depth_restore.rs::restore_saved_depth",
    check: "image.depth.restore.plane_range",
    part: "0",
    prerequisite: "plane and layer known",
};
const SEAL_METADATA_ROUTE: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg",
    owner: "images/depth_restore.rs::restore_saved_depth",
    check: "image.depth.restore.metadata_route",
    part: "0",
    prerequisite: "non-plain HTILE plane",
};
const SEAL_GEOMETRY: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg",
    owner: "images/depth_restore.rs::restore_saved_depth",
    check: "image.depth.restore.staged_word_geometry",
    part: "0|1|2|3",
    prerequisite: "known fragment planes and layout",
};
const SEAL_ADDRESS: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg",
    owner: "images/depth_restore.rs::restore_device_sources",
    check: "image.depth.restore.source_address",
    part: "0",
    prerequisite: "device buffer address and offset",
};
const SEAL_OFFSET: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg",
    owner: "images/depth_restore.rs::restore_samples_to_held",
    check: "image.depth.restore.sample_offsets",
    part: "0",
    prerequisite: "each job, sample count and staged span",
};
const SEAL_RAW_SIZE: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg",
    owner: "images/depth_restore.rs::restore_saved_depth",
    check: "image.depth.restore.raw_size_or_alloc",
    part: "0|1",
    prerequisite: "known range byte length",
};
const SEAL_MUTATION: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg",
    owner: "images/depth_restore.rs::restore_saved_depth",
    check: "image.depth.restore.depth_contents_mutation",
    part: "0",
    prerequisite: "actual completed source batches and entry shape",
};
const SEAL_GRAPHICS: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg",
    owner: "images/depth_restore.rs::restore_samples_to_held",
    check: "image.depth.restore.graphics_queue",
    part: "0",
    prerequisite: "nonempty sample jobs",
};
const SEAL_PIPELINES: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg",
    owner: "images/depth_restore.rs::restore_samples_to_held",
    check: "image.depth.restore.held_sample_pipeline",
    part: "0|1",
    prerequisite: "registered pipeline for selected pattern",
};
const SEAL_HELD: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg",
    owner: "images/depth_restore.rs::restore_samples_to_held",
    check: "image.depth.restore.held_image",
    part: "0",
    prerequisite: "image incarnation and base",
};
const SEAL_COMMAND: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg",
    owner: "images/depth_restore.rs::restore_device_sources",
    check: "image.depth.restore.cmd_state",
    part: "0",
    prerequisite: "native recorder healthy",
};
const SEAL_SETUP: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/depth_restore.rs::restore_saved_depth",
    check: "image.depth.restore.setup",
    prerequisite: "multisample route",
    ..SEAL_PATTERN
};
const SEAL_FORWARD: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/depth_restore.rs::finish_msaa_restore",
    check: "forward:restore_batch",
    part: "0|2",
    prerequisite: "CPU and clear results evaluated independently before native and",
    ..SEAL_BATCH
};

const SEAL_SCRATCH: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    owner: "images/depth_restore.rs::restore_samples_to_held",
    check: "image.depth.restore.uint_scratch",
    prerequisite: "integer copy route",
    ..SEAL_PATTERN
};

pub(in crate::gpu::native_frame::images) const SEAL_RAW_SOURCE: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    check: "image.depth.restore.raw_source_check",
    prerequisite: "plane byte range",
    ..SEAL_PATTERN
};

pub(in crate::gpu::native_frame::images) const METADATA_RECT_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    check: "image.depth.restore.metadata_rect_source",
    prerequisite: "each clear, expanded or unproven HTILE rect", ..SEAL_RAW_SOURCE
};

pub(in crate::gpu::native_frame::images) const RESTORE_SOURCE_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    check: "image.depth.restore.source", part: "0|1",
    prerequisite: "aspect, layout and saved/current source", ..SEAL_RAW_SOURCE
};

const SEAL_PATTERN: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg",
    owner: "images/depth_restore.rs::restore_saved_depth",
    check: "image.depth.restore.depth_pattern",
    part: "0",
    prerequisite: "held image and selected pattern",
};
const SEAL_VALUES: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg",
    owner: "images/depth_restore.rs::restore_samples_to_held",
    check: "image.depth.restore.depth_readable_bytes",
    part: "0",
    prerequisite: "known sample interpretation and staged range",
};
const SEAL_SAMPLE: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg",
    owner: "images/depth_restore.rs::restore_saved_depth",
    check: "image.depth.restore.sample",
    part: "0|1",
    prerequisite: "aspect, native output, capabilities and active layers",
};
const SEAL_BATCH: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg",
    owner: "images/depth_restore.rs::restore_saved_depth",
    check: "image.depth.restore.batch",
    part: "0|1|2",
    prerequisite: "actual CPU/device/clear source batches",
};
const SEAL_STAGE: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg",
    owner: "images/depth_restore.rs::restore_samples_to_held",
    check: "image.depth.restore.msaa_stage",
    part: "0",
    prerequisite: "known byte stream",
};
const SEAL_DEVICE_RECORD: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg",
    owner: "images/depth_restore.rs::restore_device_sources",
    check: "image.depth.restore.record_device_draws",
    part: "0",
    prerequisite: "detiled source and held image",
};
const SEAL_HELD_RECORD: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifimg",
    owner: "images/depth_restore.rs::restore_samples_to_held",
    check: "image.depth.restore.record_held_samples",
    part: "0",
    prerequisite: "completed draw plan",
};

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

/// Mutable operands move into just the selected specialization.
#[inline(always)]
pub(in crate::gpu::native_frame::images) fn with_depth_evaluation<D: ImageDiagnostics, A, T>(
    diag: &D, row: rdna::seal::RowKey<'static>, args: A,
    on: impl FnOnce(&mut Evaluation<'_, rdna::seal::On>, A) -> T,
    off: impl FnOnce(&mut Evaluation<'_, SealOff>, A) -> T,
) -> T {
    if D::WHAT_IF {
        let mut args = Some(args);
        let mut result = None;
        diag.what_if(|visits| {
            if let Some(mut evaluation) = visits.image_evaluation(row, row.prerequisite) {
                result = Some(on(&mut evaluation, args.take().expect("one image evaluation")));
            }
        });
        if let Some(result) = result {
            return result;
        }
        return off(&mut Evaluation::off(), args.expect("no image evaluation"));
    }
    off(&mut Evaluation::off(), args)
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
        self.value_domain(e.format, e.samples, plane)
    }

    fn value_domain(&self, format: vk::Format, samples: u32, plane: DsPlane) -> (Outcome, Option<&'static str>) {
        let (domain, reason) = match self.offer.output(format, plane) {
            Ok(Output::Depth16) if self.offer.exact_d16(self.uint_limits.sample_counts, samples).is_ok() => (w::Domain::Unorm16IntegerCopy, None),
            Ok(Output::Depth16) => (w::Domain::Unorm16Endpoints, Some(PRECISION)),
            Ok(Output::Depth32) => (w::Domain::FloatDepth { signed_zero: self.offer.signed_zero, denorm: self.offer.denorm }, Some(IMAGE_REFILL_DEPTH_RANGE)),
            Ok(Output::StencilReference | Output::StencilBit) => (w::Domain::Stencil8, None),
            _ => return (Outcome::Unresolved("depth_restore_format_or_plane"), Some(plane.layout_error())),
        };
        (Outcome::ImageDomain(domain), reason)
    }

    fn output(&self, e: &Entry, plane: DsPlane, bytes: Option<&[u8]>) -> Result<Output, &'static str> {
        self.output_for(e.format, e.samples, plane, bytes)
    }

    fn output_for(&self, format: vk::Format, samples: u32, plane: DsPlane, bytes: Option<&[u8]>) -> Result<Output, &'static str> {
        self.take_output(&mut Evaluation::<SealOff>::off(), format, samples, plane, bytes)
    }

    #[inline(always)]
    fn take_output<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>,
        format: vk::Format, samples: u32, plane: DsPlane, bytes: Option<&[u8]>,
    ) -> Result<Output, &'static str> {
        let output = self.decide_output(evaluation, format, samples, plane, bytes);
        rdna::consume_decision!(P, evaluation, "image.depth.restore.values.consume", output)
    }

    #[inline(always)]
    fn decide_output<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>,
        format: vk::Format, samples: u32, plane: DsPlane, bytes: Option<&[u8]>,
    ) -> Result<Output, &'static str> {
        let output = match self.offer.output(format, plane) {
            Ok(output) => output,
            Err(why) => return rdna::decide!(P, evaluation, "image.depth.restore.values.format", Err(why)),
        };
        let proof = bytes.map_or_else(|| match output {
            Output::Depth16 => Err(PRECISION),
            Output::Depth32 => Err(IMAGE_REFILL_DEPTH_RANGE),
            _ => Ok(()),
        }, |data| validate_values(output, self.offer, data));
        match proof {
            Ok(()) => rdna::decide!(P, evaluation, "image.depth.restore.values.representable", Ok(output)),
            Err(PRECISION) => match self.offer.exact_d16(self.uint_limits.sample_counts, samples) {
                Ok(()) => rdna::decide!(P, evaluation, "image.depth.restore.values.integer", Ok(Output::Uint16)),
                Err(why) => rdna::decide!(P, evaluation, "image.depth.restore.values.precision", Err(why)),
            },
            Err(why) => rdna::decide!(P, evaluation, "image.depth.restore.values.float", Err(why)),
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
    /// A scratch image made elsewhere (`msaaattach`, the multisample depth route): its one view, which `free` destroys with the image.
    pub(in crate::gpu::native_frame::images) fn of(image: vk::Image, bytes: u64, view: vk::ImageView, extent: vk::Extent3D) -> Self {
        UintScratch { image, bytes, view, extent }
    }

    pub(in crate::gpu::native_frame::images) fn view(&self) -> vk::ImageView {
        self.view
    }

    pub(in crate::gpu::native_frame::images) fn free(self, placer: &memplace::SharedPlacer) {
        let c = ctx();
        unsafe {
            c.device.destroy_image_view(self.view, None);
            crate::gpu::native_frame::bindless::destroy_owned_image(&c.device, self.image);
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

#[cfg(test)]
fn draws_with(e: &mut Entry, base: u64, job: Samples, cache: &Pipelines, values: Option<&[u8]>,
    visit: impl FnOnce(&Entry, &Result<Output, &'static str>),
) -> Result<Draws, &'static str> {
    draws_with_depth_seal(&NoDiag::default(), SEAL_SAMPLE, e, base, job, cache, values, visit)
}

fn draws_with_depth_seal<D: ImageDiagnostics>(diag: &D, row: rdna::seal::RowKey<'static>,
    e: &mut Entry, base: u64, job: Samples, cache: &Pipelines, values: Option<&[u8]>,
    visit: impl FnOnce(&Entry, &Result<Output, &'static str>),
) -> Result<Draws, &'static str> {
    let output = w::with_image_evaluation(diag, row, row.prerequisite,
        |eval| cache.take_output(eval, e.format, e.samples, job.plane, values),
        || cache.output(e, job.plane, values));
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
        comps: [0; 4], levels: (0, 1), layers: (job.layer, 1), purpose: Purpose::Depth, min_lod: 0, slices: (0, 0),
    })? };
    Ok(Draws { job, view, output, pipes })
}

pub(super) fn selected_pattern(e: &Entry, rec: &dyn Recorder, requested: Option<Held>) -> Result<Held, &'static str> {
    take_selected_pattern(&mut Evaluation::<SealOff>::off(), e, rec, requested)
}

#[inline(always)]
fn take_selected_pattern<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    e: &Entry, rec: &dyn Recorder, requested: Option<Held>,
) -> Result<Held, &'static str> {
    let pattern = decide_selected_pattern(evaluation, e, rec, requested);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.pattern.consume", pattern)
}

#[inline(always)]
fn decide_selected_pattern<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    e: &Entry, rec: &dyn Recorder, requested: Option<Held>,
) -> Result<Held, &'static str> {
    let Some(standard) = msaa::depth_pattern(e.samples, &msaa::Locations::Standard) else {
        return rdna::decide!(P, evaluation, "image.depth.restore.pattern.samples", Err(name::IMAGE_MSAA_SAMPLES));
    };
    let Some(pattern) = requested.or_else(|| rec.depth_image_initial(e.image)) else {
        return rdna::decide!(P, evaluation, "image.depth.restore.pattern.missing", Err(name::IMAGE_DEPTH_LOCATIONS));
    };
    let c = ctx();
    let allowed = if e.locations {
        c.direct.as_ref().is_some_and(|d| msaa::locations_offered(d.capabilities, pattern.0, pattern.1, &pattern.2))
            && set_sample_locations().is_some()
    } else {
        pattern == standard && c.limits.standard_sample_locations != vk::FALSE
    };
    if !allowed || pattern.0 != e.samples {
        return rdna::decide!(P, evaluation, "image.depth.restore.pattern.refused", Err(name::IMAGE_DEPTH_LOCATIONS));
    }
    rdna::decide!(P, evaluation, "image.depth.restore.pattern.accepted", Ok(pattern))
}

pub(super) fn subresource(layer: u32) -> Subresources {
    Subresources { mip: 0, levels: 1, layer, layers: 1 }
}

#[inline(always)]
fn decide_restore_setup<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, cache: &'a Pipelines, pattern: Result<Held, &'static str>,
) -> Result<(&'a Pipelines, Held), &'static str> {
    match pattern {
        Ok(pattern) => rdna::decide!(P, evaluation, "image.depth.restore.setup.ready", Ok((cache, pattern))),
        Err(why) => rdna::decide!(P, evaluation, "image.depth.restore.setup.pattern_refused", Err(why)),
    }
}

#[inline(always)]
fn take_restore_setup<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, cache: &'a Pipelines, pattern: Result<Held, &'static str>,
) -> Result<(&'a Pipelines, Held), &'static str> {
    let setup = decide_restore_setup(evaluation, cache, pattern);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.setup.consume", setup)
}

#[inline(always)]
fn decide_restore_route<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, samples: u32) -> bool {
    if samples == 1 {
        return rdna::decide!(P, evaluation, "image.depth.restore.route.single", true);
    }
    rdna::decide!(P, evaluation, "image.depth.restore.route.multiple", false)
}

#[inline(always)]
fn take_restore_route<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, samples: u32) -> bool {
    let decision = decide_restore_route(evaluation, samples);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.route.consume", decision)
}

#[inline(always)]
fn decide_metadata_route<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, plane: depth_layout::PlaneLayout) -> bool {
    if !plane.is_plain() {
        return rdna::decide!(P, evaluation, "image.depth.restore.metadata_route.htile", true);
    }
    false
}

#[inline(always)]
fn take_metadata_route<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, plane: depth_layout::PlaneLayout) -> bool {
    let decision = decide_metadata_route(evaluation, plane);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.metadata_route.consume", decision)
}

fn plane_range(v: &mut w::Visits, plane: depth_layout::PlaneLayout, layer: u32) {
    // PlaneLayout::layer_range also checks the normalized base and stride and the exclusive end.
    // With a fixed layout, the end predicate is monotone in the layer index.
    let limit = plane.layer_range(0).map(|first| plane.range().len / first.len - 1);
    wi::values(v, RestoreProof(()), wi::PLANE_RANGE, 0, wi::Set::AtMost { field: "layer", max: u64::from(u32::MAX), limit },
        Some(plane.layer_range(layer).is_some()), Some(u64::from(layer)));
}

fn metadata_route(v: &mut w::Visits, plane: depth_layout::PlaneLayout, layer: u32) -> bool {
    // AddrLib HTile and PlaneLayout: the normalized metadata allocation selects the HTile decoder.
    let has_htile = !plane.is_plain();
    wi::values(v, RestoreProof(()), wi::METADATA_ROUTE, 0,
        wi::Set::Encodings { domain: "plain,has_htile", count: 2, passing: 0b10 },
        Some(has_htile), Some(u64::from(layer)));
    has_htile
}

#[cfg(test)]
fn metadata_source(v: &mut w::Visits, source: TileSource) {
    let (value, reason) = match source {
        TileSource::Expanded => (0, None),
        TileSource::Clear(value) => ((1u64 << 32) | u64::from(value), None),
        TileSource::Unproven(why) => (2u64 << 32, Some(why)),
    };
    v.image_shadow(wi::METADATA_RECT_SOURCE, 0, Outcome::Exact(reason.is_none()), Some(value), reason);
}

#[inline(always)]
fn decide_metadata_rect<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, source: TileSource,
) -> Result<Option<u32>, &'static str> {
    match source {
        TileSource::Expanded => rdna::decide!(P, evaluation, "image.depth.metadata_rect.expanded", Ok(None)),
        TileSource::Clear(value) => rdna::decide!(P, evaluation, "image.depth.metadata_rect.clear", Ok(Some(value))),
        TileSource::Unproven(why) => rdna::decide!(P, evaluation, "image.depth.metadata_rect.unproven", Err(why)),
    }
}

#[inline(always)]
fn take_metadata_rect<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, source: TileSource,
) -> Result<Option<u32>, &'static str> {
    let source = decide_metadata_rect(evaluation, source);
    rdna::consume_decision!(P, evaluation, "image.depth.metadata_rect.consume", source)
}

#[inline(always)]
fn decide_restore_buffer<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, arena: &dyn Arena, range: GuestRange,
) -> bool {
    if arena.gpu_written(range) {
        rdna::decide!(P, evaluation, "image.depth.restore.buffer_source.device", true)
    } else {
        rdna::decide!(P, evaluation, "image.depth.restore.buffer_source.raw", false)
    }
}

#[inline(always)]
fn take_restore_buffer<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, arena: &dyn Arena, range: GuestRange,
) -> bool {
    let source = decide_restore_buffer(evaluation, arena, range);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.buffer_source.consume", source)
}

/// The metadata rect's source, taken where the executed-write index names the writer of the HTILE bytes it was read from.
#[inline(always)]
pub(in crate::gpu::native_frame::images) fn select_metadata_rect<D: ImageDiagnostics>(
    diag: &D, rec: &dyn Recorder, htile_bytes: Option<GuestRange>, source: TileSource,
) -> Result<Option<u32>, &'static str> {
    match htile_bytes {
        Some(range) if D::WHAT_IF => w::with_image_writer(diag, Some(rec), METADATA_RECT_ROW, range,
            ReadVersion::Ordered(Resource::Buffer), |evaluation| match evaluation {
                Some(evaluation) => take_metadata_rect(evaluation, source),
                None => take_metadata_rect(&mut Evaluation::<SealOff>::off(), source),
            }),
        _ => take_metadata_rect(&mut Evaluation::<SealOff>::off(), source),
    }
}

/// Whether the plane bytes are a device-written buffer, taken where the executed-write index names their writer.
#[inline(always)]
pub(in crate::gpu::native_frame::images) fn select_restore_buffer<D: ImageDiagnostics>(
    diag: &D, rec: &dyn Recorder, arena: &dyn Arena, range: GuestRange,
) -> bool {
    w::with_image_writer(diag, Some(rec), RESTORE_SOURCE_ROW, range, ReadVersion::Ordered(Resource::Buffer),
        |evaluation| match evaluation {
            Some(evaluation) => take_restore_buffer(evaluation, arena, range),
            None => take_restore_buffer(&mut Evaluation::<SealOff>::off(), arena, range),
        })
}

fn stage_geometry<D: ImageDiagnostics>(diag: &D, ms: &detile::MsaaLayout, samples: u32, plane: DsPlane, layer: u32)
    -> Result<(u32, u32), &'static str> {
    let staged = with_depth_evaluation(diag, SEAL_GEOMETRY, (ms, samples, plane),
        |eval, (ms, samples, plane)| take_stage_geometry(eval, ms, samples, plane),
        |eval, (ms, samples, plane)| take_stage_geometry(eval, ms, samples, plane));
    diag.what_if(|v| geometry_domain(v, 0, staged.is_ok(), u64::from(layer)));
    staged
}

#[inline(always)]
fn decide_stage_geometry<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, ms: &detile::MsaaLayout, samples: u32, plane: DsPlane) -> Result<(u32, u32), &'static str> {
    // DB_DEPTH_SIZE bounds both axes to 16,384. The largest supported
    // depth element is four bytes, so the aligned single-plane stride
    // fits in u32. Keep the defensive refusal for an invalid layout.
    let stride = u32::try_from(msaaimg::plane_stride(ms.width, ms.height, ms.elem_log2))
        .map_err(|_| plane.layout_error())?;
    match stride.checked_mul(samples) {
        Some(size) => rdna::decide!(P, evaluation, "image.depth.restore.stride.pass", Ok((stride, size))),
        None => rdna::decide!(P, evaluation, "image.depth.restore.stride.overflow", Err(plane.layout_error())),
    }
}

#[inline(always)]
fn take_stage_geometry<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, ms: &detile::MsaaLayout, samples: u32, plane: DsPlane) -> Result<(u32, u32), &'static str> {
    let decision = decide_stage_geometry(evaluation, ms, samples, plane);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.stride.consume", decision)
}

fn stage_words<D: ImageDiagnostics>(diag: &D, ms: &detile::MsaaLayout, samples: u32, layer: u32, len: u64, which: DsPlane)
    -> Result<Vec<[u32; 28]>, &'static str> {
    let words = with_depth_evaluation(diag, SEAL_GEOMETRY, (ms, samples, layer, len, which),
        |eval, (ms, samples, layer, len, which)| take_stage_words(eval, ms, samples, layer, len, which),
        |eval, (ms, samples, layer, len, which)| take_stage_words(eval, ms, samples, layer, len, which));
    diag.what_if(|v| geometry_domain(v, 1, words.is_ok(), u64::from(layer)));
    words
}

#[inline(always)]
fn decide_stage_words<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, ms: &detile::MsaaLayout, samples: u32, layer: u32, len: u64, which: DsPlane) -> Result<Vec<[u32; 28]>, &'static str> {
    match (0..samples).map(|sample| ms.plane_words(sample, layer, 0, len)).collect::<Option<Vec<_>>>() {
        Some(words) => rdna::decide!(P, evaluation, "image.depth.restore.words.pass", Ok(words)),
        None => rdna::decide!(P, evaluation, "image.depth.restore.words.fail", Err(which.layout_error())),
    }
}

#[inline(always)]
fn take_stage_words<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, ms: &detile::MsaaLayout, samples: u32, layer: u32, len: u64, which: DsPlane) -> Result<Vec<[u32; 28]>, &'static str> {
    let decision = decide_stage_words(evaluation, ms, samples, layer, len, which);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.words.consume", decision)
}

fn stage_rect<D: ImageDiagnostics>(diag: &D, layout: &NativeLayout, plane: GuestRange, raw_base: u64, raw: &[u8],
    region: Rectangle, samples: u32, buffers: &mut Vec<u8>,
) -> Result<Samples, &'static str> {
    let staged = with_depth_evaluation(diag, SEAL_GEOMETRY, (layout, plane.base, raw_base, raw, region, samples, buffers),
        |eval, (layout, base, raw_base, raw, region, samples, buffers)|
            take_stage_rectangle(eval, layout, base, raw_base, raw, region, samples, buffers),
        |eval, (layout, base, raw_base, raw, region, samples, buffers)|
            take_stage_rectangle(eval, layout, base, raw_base, raw, region, samples, buffers));
    diag.what_if(|v| geometry_domain(v, 2, staged.is_ok(), u64::from(region.layer)));
    staged
}

fn staging_end<D: ImageDiagnostics>(diag: &D, offset: u64, size: u32) -> Result<u64, &'static str> {
    let end = with_depth_evaluation(diag, SEAL_GEOMETRY, (offset, size),
        |eval, (offset, size)| take_staging_end(eval, offset, size),
        |eval, (offset, size)| take_staging_end(eval, offset, size));
    diag.what_if(|v| wi::values(v, RestoreProof(()), wi::STAGED_WORD_GEOMETRY, 3,
        wi::Set::AtMost { field: "device_staging_offset", max: u64::MAX, limit: Some(u64::MAX - u64::from(size)) },
        Some(end.is_ok()), Some(offset)));
    end
}

#[inline(always)]
fn decide_staging_end<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, offset: u64, size: u32) -> Result<u64, &'static str> {
    match offset.checked_add(u64::from(size)) {
        Some(end) => rdna::decide!(P, evaluation, "image.depth.restore.staging_end.pass", Ok(end)),
        None => rdna::decide!(P, evaluation, "image.depth.restore.staging_end.overflow", Err(name::IMAGE_UPLOAD)),
    }
}

#[inline(always)]
fn take_staging_end<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, offset: u64, size: u32) -> Result<u64, &'static str> {
    let decision = decide_staging_end(evaluation, offset, size);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.staging_end.consume", decision)
}

fn geometry_domain(v: &mut w::Visits, part: u8, actual: bool, value: u64) {
    // The report ranges over the inputs of each stage separately. Allocation and payload validity are separate checks.
    let (domain, pass, fail) = match part {
        0 => ("aligned_plane_stride,sample_count", "stride<=u32_max&&stride*samples<=u32_max",
            "stride>u32_max||stride*samples>u32_max"),
        1 => ("slice_size,lo,hi,sample,axis_tables", "slice_size<2^32&&lo<=hi&&hi<=slice_size&&sample<frags&&axes_encodable",
            "slice_size>=2^32||lo>hi||hi>slice_size||sample>=frags||axes_unencodable"),
        2 => ("clipped_rect,layout,known_raw_span", "clip_inside_layout&&all_selected_fragment_bytes_in_raw_span&&staging_geometry_fits",
            "clip_outside_layout||some_selected_fragment_bytes_outside_span||staging_geometry_overflows"),
        _ => unreachable!("staged word geometry part"),
    };
    wi::partition(v, RestoreProof(()), wi::STAGED_WORD_GEOMETRY, part, domain, pass, fail, actual, Some(value));
}

fn output_with_evidence(v: &mut w::Visits, cache: &Pipelines, format: vk::Format, samples: u32, which: DsPlane,
    offset: u64, bytes: &[u8],
) -> Result<Output, &'static str> {
    let result = cache.output_for(format, samples, which, Some(bytes));
    record_readable_bytes(v, cache.value_domain(format, samples, which), offset, &result);
    result
}

fn observe_output(v: &mut w::Visits, cache: &Pipelines, e: &Entry, job: Samples, output: &Result<Output, &'static str>) {
    record_readable_bytes(v, cache.value_domain(e.format, e.samples, job.plane), job.offset, output);
}

fn record_readable_bytes(v: &mut w::Visits, (domain, reason): (Outcome, Option<&'static str>), offset: u64,
    output: &Result<Output, &'static str>,
) {
    let value = Some(offset);
    // The native output check is universal over the sample words. A single interior failure is sufficient.
    let set = match domain {
        Outcome::ImageDomain(w::Domain::Unorm16Endpoints) => ("D16_sample_span", "all_words_in_{0,65535}", "some_word_in_1..=65534"),
        Outcome::ImageDomain(w::Domain::FloatDepth { signed_zero, denorm }) => {
            let (pass, fail) = match (signed_zero, denorm) {
                (false, false) => ("all_words_in_{0,0x00800000..=0x3f800000}", "some_word_outside_{0,0x00800000..=0x3f800000}"),
                (false, true) => ("all_words_in_0..=0x3f800000", "some_word>0x3f800000"),
                (true, false) => ("all_words_in_{0,0x80000000,0x00800000..=0x3f800000}", "some_word_outside_{0,0x80000000,0x00800000..=0x3f800000}"),
                (true, true) => ("all_words_in_{0x80000000,0..=0x3f800000}", "some_word_outside_{0x80000000,0..=0x3f800000}"),
            };
            ("D32_sample_span", pass, fail)
        }
        Outcome::ImageDomain(w::Domain::Unorm16IntegerCopy) => ("D16_sample_span", "all", "empty"),
        Outcome::ImageDomain(w::Domain::Stencil8) => ("S8_sample_span", "all", "empty"),
        _ => { v.check(wi::DEPTH_READABLE_BYTES, 0, domain, value, reason); return }
    };
    wi::partition(v, RestoreProof(()), wi::DEPTH_READABLE_BYTES, 0, set.0, set.1, set.2, output.is_ok(), value);
}

fn observe_raw_source(v: &mut w::Visits, range: GuestRange, result: &Result<(), &'static str>) {
    wi::tainted(v, RestoreProof(()), wi::RAW_SOURCE_CHECK, 0, "command_time_arena_range_ownership",
        result.is_ok(), range.base, result.as_ref().err().copied());
}

fn source_address<D: ImageDiagnostics>(diag: &D, base: u64, offset: u64) -> Result<u64, &'static str> {
    let address = with_depth_evaluation(diag, SEAL_ADDRESS, (base, offset),
        |eval, (base, offset)| take_source_address(eval, base, offset),
        |eval, (base, offset)| take_source_address(eval, base, offset));
    // VkDeviceAddress is a 64-bit address. Never materialize a generated address as a real buffer reference.
    diag.what_if(|v| wi::values(v, RestoreProof(()), wi::SOURCE_ADDRESS, 0,
        wi::Set::AtMost { field: "buffer_device_address_offset", max: u64::MAX, limit: Some(u64::MAX - base) },
        Some(address.is_ok()), Some(offset)));
    address
}

#[inline(always)]
fn decide_source_address<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, base: u64, offset: u64) -> Result<u64, &'static str> {
    match base.checked_add(offset) {
        Some(address) => rdna::decide!(P, evaluation, "image.depth.restore.source_address.pass", Ok(address)),
        None => rdna::decide!(P, evaluation, "image.depth.restore.source_address.overflow", Err(name::IMAGE_GPU_WRITTEN_RANGE)),
    }
}

#[inline(always)]
fn take_source_address<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, base: u64, offset: u64) -> Result<u64, &'static str> {
    let decision = decide_source_address(evaluation, base, offset);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.source_address.consume", decision)
}

fn compute_queue<D: ImageDiagnostics>(diag: &D, flags: vk::QueueFlags, family: u32) -> bool {
    let compute = w::with_image_evaluation(diag, w::DEPTH_COMPUTE_ROW, "device_depth_source_list",
        |evaluation| take_depth_compute_queue(evaluation, flags),
        || take_depth_compute_queue(&mut Evaluation::<SealOff>::off(), flags));
    diag.what_if(|v| v.check(wi::COMPUTE_QUEUE, 0, Outcome::Assumed { proof: "device_depth_source_list", pass: compute },
        Some(u64::from(family)), (!compute).then_some(name::IMAGE_GPU_WRITTEN_RANGE)));
    compute
}

#[inline(always)]
fn depth_compute_queue<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, flags: vk::QueueFlags) -> bool {
    // VkQueueFamilyProperties: "queueFlags is a bitmask of VkQueueFlagBits indicating capabilities of the queues".
    if flags.contains(vk::QueueFlags::COMPUTE) {
        return rdna::decide!(P, evaluation, "image.depth.compute.offered", true);
    }
    rdna::decide!(P, evaluation, "image.depth.compute.unavailable", false)
}

#[inline(always)]
fn take_depth_compute_queue<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, flags: vk::QueueFlags) -> bool {
    let compute = depth_compute_queue(evaluation, flags);
    rdna::consume_decision!(P, evaluation, "image.depth.compute.consume", compute)
}

fn command_state<D: ImageDiagnostics>(diag: &D, rec: &mut dyn Recorder) -> Result<vk::CommandBuffer, &'static str> {
    let state = with_depth_evaluation(diag, SEAL_COMMAND, rec, take_command_state, take_command_state);
    diag.what_if(|v| wi::assumed(v, RestoreProof(()), wi::CMD_STATE, 0, "device_depth_staging_planned",
        state.is_ok(), None, state.err()));
    state
}

#[inline(always)]
fn decide_command_state<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, rec: &mut dyn Recorder) -> Result<vk::CommandBuffer, &'static str> {
    let cmd = rec.cmd();
    // Strict/live keep the recorder's named refusal. VkRecorder has a
    // non-null command buffer and inherits Recorder::failed's replay default.
    if let Some(why) = rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(name::IMAGE_GPU_WRITTEN_RANGE)) {
        return Err(why);
    }
    rdna::decide!(P, evaluation, "image.depth.restore.command.ready", Ok(cmd))
}

#[inline(always)]
fn take_command_state<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, rec: &mut dyn Recorder) -> Result<vk::CommandBuffer, &'static str> {
    let decision = decide_command_state(evaluation, rec);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.command.consume", decision)
}


fn held_pipelines<'a, D: ImageDiagnostics>(diag: &D, pipelines: &'a OnceLock<Result<Pipelines, &'static str>>, base: u64)
    -> Result<&'a Pipelines, &'static str> {
    let pipeline = with_depth_evaluation(diag, SEAL_PIPELINES, pipelines, take_held_pipelines, take_held_pipelines);
    diag.what_if(|v| proof_check(v, wi::HELD_SAMPLE_PIPELINE, 0, "graphics_queue", &pipeline, Some(base)));
    pipeline
}

#[inline(always)]
fn decide_held_pipelines<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, pipelines: &'a OnceLock<Result<Pipelines, &'static str>>,
) -> Result<&'a Pipelines, &'static str> {
    match pipelines.get() {
        Some(Ok(pipeline)) => rdna::decide!(P, evaluation, "image.depth.restore.pipeline.ready", Ok(pipeline)),
        Some(Err(why)) => rdna::decide!(P, evaluation, "image.depth.restore.pipeline.failed", Err(*why)),
        None => rdna::decide!(P, evaluation, "image.depth.restore.pipeline.unprepared", Err(PIPELINE)),
    }
}

#[inline(always)]
fn take_held_pipelines<'a, P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, pipelines: &'a OnceLock<Result<Pipelines, &'static str>>,
) -> Result<&'a Pipelines, &'static str> {
    let candidate = decide_held_pipelines(evaluation, pipelines);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.pipeline.consume", candidate)
}

fn depth_pattern<D: ImageDiagnostics>(diag: &D, rule: w::Rule, part: u8, e: &Entry, rec: &dyn Recorder,
    requested: Option<Held>, base: u64,
) -> Result<Held, &'static str> {
    let row = if rule == wi::HELD_SAMPLE_PIPELINE { SEAL_PIPELINES } else { SEAL_PATTERN };
    let picked = w::with_image_evaluation(diag, row, row.prerequisite,
        |eval| take_selected_pattern(eval, e, rec, requested),
        || selected_pattern(e, rec, requested));
    diag.what_if(|v| proof_check(v, rule, part, "held_image_and_mutable_sample_location_state", &picked, Some(base)));
    picked
}

fn device_source_residuals(v: &mut w::Visits, sources: &[DeviceSource], failed: Option<&'static str>) {
    for source in sources {
        wi::values(v, RestoreProof(()), wi::SOURCE_ADDRESS, 0, wi::Set::AtMost {
            field: "device_address", max: u64::MAX, limit: Some(u64::MAX - source.src.offset),
        }, None, Some(source.src.offset));
        v.check(wi::SOURCE_ADDRESS, 0, Outcome::Unresolved("unqueried_depth_source_device_address"), Some(source.src.offset), None);
    }
    if let Some(why) = failed {
        wi::assumed(v, RestoreProof(()), wi::CMD_STATE, 0, "device_depth_staging_planned", false, None, Some(why));
    } else {
        wi::blocked(v, &[wi::CMD_STATE], "unobtained_depth_detile_command_buffer");
    }
    device_attempt(v, wi::DETILE_RECORD, None, None, None);
    device_attempt(v, wi::RECORD_DEVICE_DRAWS, None, None, None);
}

fn raw_size(v: &mut w::Visits, len: u64) {
    wi::threshold(v, RestoreProof(()), wi::RAW_SIZE_OR_ALLOC, 0, "plane_byte_length", u64::MAX, Some(usize::MAX as u64), len);
}

fn raw_alloc(v: &mut w::Visits, len: u64, result: Option<bool>) {
    // Vec<u8>::try_reserve_exact cannot represent a larger allocation even with memory available.
    wi::threshold(v, RestoreProof(()), wi::RAW_SIZE_OR_ALLOC, 1, "plane_byte_length", u64::MAX, Some(isize::MAX as u64), len);
    if len <= isize::MAX as u64 {
        // Resource availability is environmental. Even a representable length does not prove a successful reserve.
        v.check(wi::RAW_SIZE_OR_ALLOC, 1, result.map_or(Outcome::Unresolved("unattempted_plane_cpu_allocation"), Outcome::Exact),
            Some(len), (result == Some(false)).then_some(name::IMAGE_UPLOAD));
    }
}

#[inline(always)]
fn decide_contents_update<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    contents: &mut depth_layout::DepthContents, regions: &[(u32, vk::ImageAspectFlags)],
) -> bool {
    let mut completed = regions.iter().copied();
    let Some((layer, aspect)) = completed.next() else {
        return rdna::decide!(P, evaluation, "image.depth.restore.contents.empty", false);
    };
    contents.clear((layer, 1), aspect);
    for (layer, aspect) in completed {
        contents.clear((layer, 1), aspect);
    }
    rdna::decide!(P, evaluation, "image.depth.restore.contents.completed", true)
}

#[inline(always)]
fn take_contents_update<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    contents: &mut depth_layout::DepthContents, regions: &[(u32, vk::ImageAspectFlags)],
) -> bool {
    let decision = decide_contents_update(evaluation, contents, regions);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.contents.consume", decision)
}

fn publish_restored<D: ImageDiagnostics>(diag: &D, contents: &mut depth_layout::DepthContents,
    regions: &[(u32, vk::ImageAspectFlags)],
) {
    diag.what_if(|v| wi::assumed(v, RestoreProof(()), wi::DEPTH_CONTENTS_MUTATION, 0, "matching_depth_contents_ledger",
        !regions.is_empty(), Some(regions.len() as u64), None));
    with_depth_evaluation(diag, SEAL_MUTATION, (contents, regions),
        |eval, (contents, regions)| take_contents_update(eval, contents, regions),
        |eval, (contents, regions)| take_contents_update(eval, contents, regions));
}

fn no_jobs<D: ImageDiagnostics>(diag: &D, jobs: &[Samples]) -> bool {
    let empty = w::with_image_evaluation(diag, w::DEPTH_EMPTY_ROW, "held_restore_job_list_complete",
        |evaluation| take_empty_sample_batch(evaluation, jobs),
        || take_empty_sample_batch(&mut Evaluation::<SealOff>::off(), jobs));
    diag.what_if(|v| v.check(wi::NO_JOBS, 0, Outcome::Assumed { proof: "held_restore_job_list_complete", pass: empty }, Some(jobs.len() as u64), None));
    empty
}

#[inline(always)]
fn empty_sample_batch<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, jobs: &[Samples]) -> bool {
    if jobs.is_empty() {
        return rdna::decide!(P, evaluation, "image.depth.jobs.empty", true);
    }
    rdna::decide!(P, evaluation, "image.depth.jobs.present", false)
}

#[inline(always)]
fn take_empty_sample_batch<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, jobs: &[Samples]) -> bool {
    let empty = empty_sample_batch(evaluation, jobs);
    rdna::consume_decision!(P, evaluation, "image.depth.jobs.consume", empty)
}

fn proof_check<T>(v: &mut w::Visits, rule: w::Rule, part: u8, proof: &'static str,
    result: &Result<T, &'static str>, value: Option<u64>,
) {
    wi::assumed(v, RestoreProof(()), rule, part, proof, result.is_ok(), value, result.as_ref().err().copied());
}

fn device_attempt(v: &mut w::Visits, rule: w::Rule, result: Option<bool>, operand: Option<u64>, reason: Option<&'static str>) {
    let proof = if rule == wi::DEVICE_BUFFER_ALLOCATION { "known_depth_staging_bytes_and_compute_queue" }
        else if rule == wi::DETILE_RECORD { "detile_batch_placed_and_recorder_healthy" }
        else if rule == wi::RECORD_DEVICE_DRAWS { "detiled_source_and_held_depth_image" }
        else if rule == wi::MSAA_STAGE { "validated_sample_spans" }
        else if rule == wi::UINT_SCRATCH { "verified_uint_copy_route_and_geometry" }
        else { "held_depth_draw_plan_and_staging" };
    if let Some(pass) = result {
        if matches!(rule, wi::DEVICE_BUFFER_ALLOCATION | wi::DETILE_RECORD) {
            v.check(rule, 0, Outcome::Assumed { proof, pass }, operand, reason);
        } else {
            wi::assumed(v, RestoreProof(()), rule, 0, proof, pass, operand, reason);
        }
    } else {
        let missing = if rule == wi::DEVICE_BUFFER_ALLOCATION || rule == wi::MSAA_STAGE { "unattempted_depth_buffer_allocation" }
            else if rule == wi::UINT_SCRATCH { "unattempted_integer_depth_scratch" }
            else { "unattempted_native_depth_record" };
        v.check(rule, 0, Outcome::Unresolved(missing), operand, reason);
    }
}

#[inline(always)]
fn decide_joined_restore<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    cpu: Result<(), &'static str>, clear: Result<(), &'static str>,
) -> Result<(), &'static str> {
    if let Err(why) = cpu {
        return rdna::decide!(P, evaluation, "image.depth.restore.joined.cpu_refused", Err(why));
    }
    if let Err(why) = clear {
        return rdna::decide!(P, evaluation, "image.depth.restore.joined.clear_refused", Err(why));
    }
    rdna::decide!(P, evaluation, "image.depth.restore.joined.complete", Ok(()))
}

#[inline(always)]
fn take_joined_restore<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    cpu: Result<(), &'static str>, clear: Result<(), &'static str>,
) -> Result<(), &'static str> {
    let result = decide_joined_restore(evaluation, cpu, clear);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.joined.consume", result)
}

type DeviceStage = (vk::Buffer, vk::DeviceMemory, u64);

#[inline(always)]
fn allocate_depth_stage<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    device: &crate::gpu::vk::Ctx, bytes: u64,
) -> Result<DeviceStage, &'static str> {
    match device.device_buffer_addressed(bytes, vk::BufferUsageFlags::STORAGE_BUFFER) {
        Ok(stage) => rdna::decide!(P, evaluation, "image.depth.stage.allocated", Ok(stage)),
        Err(_) => rdna::decide!(P, evaluation, "image.depth.stage.failed", Err(name::IMAGE_UPLOAD)),
    }
}

#[inline(always)]
fn consume_depth_stage<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    device: &crate::gpu::vk::Ctx, bytes: u64,
) -> Result<DeviceStage, &'static str> {
    let stage = allocate_depth_stage(evaluation, device, bytes);
    rdna::consume_decision!(P, evaluation, "image.depth.stage.consume", stage)
}

#[inline(always)]
fn depth_stage<D: ImageDiagnostics>(diag: &D, device: &crate::gpu::vk::Ctx, bytes: u64) -> Result<DeviceStage, &'static str> {
    w::with_image_evaluation(diag, w::DEVICE_STAGE_ROW, w::DEVICE_STAGE_ROW.prerequisite,
        |evaluation| consume_depth_stage(evaluation, device, bytes),
        || consume_depth_stage(&mut Evaluation::<SealOff>::off(), device, bytes))
}

#[inline(always)]
fn record_depth_detile<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    cmd: vk::CommandBuffer, jobs: &[gpudetile::Job],
) -> Result<(), &'static str> {
    match gpudetile::record(cmd, jobs) {
        Ok(()) => rdna::decide!(P, evaluation, "image.depth.detile.recorded", Ok(())),
        Err(why) => rdna::decide!(P, evaluation, "image.depth.detile.failed", Err(why)),
    }
}

#[inline(always)]
fn consume_depth_detile<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    cmd: vk::CommandBuffer, jobs: &[gpudetile::Job],
) -> Result<(), &'static str> {
    let result = record_depth_detile(evaluation, cmd, jobs);
    rdna::consume_decision!(P, evaluation, "image.depth.detile.consume", result)
}

#[inline(always)]
fn depth_detile<D: ImageDiagnostics>(diag: &D, cmd: vk::CommandBuffer, jobs: &[gpudetile::Job]) -> Result<(), &'static str> {
    w::with_image_evaluation(diag, w::DEPTH_DETILE_ROW, w::DEPTH_DETILE_ROW.prerequisite,
        |evaluation| consume_depth_detile(evaluation, cmd, jobs),
        || consume_depth_detile(&mut Evaluation::<SealOff>::off(), cmd, jobs))
}

fn uint_scratch_extent<D: ImageDiagnostics>(diag: &D, moves: &sparse::depth_remap::DepthMoves,
    limits: vk::Extent3D, framebuffer: impl FnOnce() -> vk::PhysicalDeviceLimits, pattern: Held, jobs: &[Draws],
) -> Result<Option<vk::Extent3D>, &'static str> {
    let mut extent = vk::Extent3D { width: 0, height: 0, depth: 1 };
    for draw in jobs.iter().filter(|d| d.output == Output::Uint16) {
        let r = uint_rect(draw.job.rect, pattern.1);
        extent.width = extent.width.max(r.extent.width + r.offset.x as u32);
        extent.height = extent.height.max(r.extent.height + r.offset.y as u32);
    }
    if extent.width == 0 { return Ok(None) }
    let fb = framebuffer();
    let result = with_depth_evaluation(diag, SEAL_SCRATCH, (moves, extent, limits, &fb, pattern.0),
        |eval, (moves, extent, limits, fb, samples)| take_uint_extent(eval, moves, extent, limits, fb, samples),
        |eval, (moves, extent, limits, fb, samples)| take_uint_extent(eval, moves, extent, limits, fb, samples));
    diag.what_if(|v| proof_check(v, wi::UINT_SCRATCH, 0, "uint_attachment_geometry_and_budget", &result, None));
    result.map(Some)
}

#[inline(always)]
fn take_uint_extent<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    moves: &sparse::depth_remap::DepthMoves, extent: vk::Extent3D, limits: vk::Extent3D,
    fb: &vk::PhysicalDeviceLimits, samples: u32,
) -> Result<vk::Extent3D, &'static str> {
    let extent = decide_uint_extent(evaluation, moves, extent, limits, fb, samples);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.uint_extent.consume", extent)
}

#[inline(always)]
fn decide_uint_extent<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    moves: &sparse::depth_remap::DepthMoves, extent: vk::Extent3D, limits: vk::Extent3D,
    fb: &vk::PhysicalDeviceLimits, samples: u32,
) -> Result<vk::Extent3D, &'static str> {
    if extent.width > limits.width.min(fb.max_framebuffer_width).min(fb.max_viewport_dimensions[0])
        || extent.height > limits.height.min(fb.max_framebuffer_height).min(fb.max_viewport_dimensions[1])
    {
        return rdna::decide!(P, evaluation, "image.depth.restore.uint_extent.limits", Err(PRECISION));
    }
    let estimate = u64::from(extent.width) * u64::from(extent.height) * u64::from(samples) * 2;
    match moves.check_scratch_budget(estimate) {
        Ok(()) => rdna::decide!(P, evaluation, "image.depth.restore.uint_extent.fits", Ok(extent)),
        Err(why) => rdna::decide!(P, evaluation, "image.depth.restore.uint_extent.budget", Err(why)),
    }
}

#[inline(always)]
fn decide_uint_image<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    image: Result<(vk::Image, vk::DeviceMemory), &'static str>,
) -> Result<vk::Image, &'static str> {
    match image {
        Ok((image, _)) => rdna::decide!(P, evaluation, "image.depth.restore.uint_image.created", Ok(image)),
        Err(why) => rdna::decide!(P, evaluation, "image.depth.restore.uint_image.refused", Err(why)),
    }
}

#[inline(always)]
fn take_uint_image<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    image: Result<(vk::Image, vk::DeviceMemory), &'static str>,
) -> Result<vk::Image, &'static str> {
    let image = decide_uint_image(evaluation, image);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.uint_image.consume", image)
}

// VkImageViewCreateInfo selects the scratch image's single color subresource.
// The second budget check uses the actual placed allocation size.
#[inline(always)]
fn decide_uint_view<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    moves: &sparse::depth_remap::DepthMoves, image: vk::Image, bytes: u64, extent: vk::Extent3D,
    create_view: impl FnOnce(vk::ImageViewCreateInfo<'_>) -> Result<vk::ImageView, &'static str>,
) -> Result<UintScratch, &'static str> {
    if let Err(why) = moves.check_scratch_budget(bytes) {
        return rdna::decide!(P, evaluation, "image.depth.restore.uint_view.budget", Err(why));
    }
    let sr = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
    let vi = vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D)
        .format(UINT_FORMAT).subresource_range(sr);
    match create_view(vi) {
        Ok(view) => rdna::decide!(P, evaluation, "image.depth.restore.uint_view.created", Ok(UintScratch { image, bytes, view, extent })),
        Err(why) => rdna::decide!(P, evaluation, "image.depth.restore.uint_view.refused", Err(why)),
    }
}

#[inline(always)]
fn take_uint_view<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    moves: &sparse::depth_remap::DepthMoves, image: vk::Image, bytes: u64, extent: vk::Extent3D,
    create_view: impl FnOnce(vk::ImageViewCreateInfo<'_>) -> Result<vk::ImageView, &'static str>,
) -> Result<UintScratch, &'static str> {
    let scratch = decide_uint_view(evaluation, moves, image, bytes, extent, create_view);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.uint_view.consume", scratch)
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// One color attachment for the batch. Preserve the phase of the 2x2
    /// sample location grid when translating each job into the scratch image.
    fn uint_scratch(&mut self, cache: &Pipelines, pattern: Held, jobs: &[Draws]) -> Result<Option<UintScratch>, &'static str> {
        let Some(extent) = uint_scratch_extent(&self.contents.ledger.diagnostics, &self.depth_bindings.depth_moves,
            cache.uint_limits.max_extent, || ctx().limits, pattern, jobs)? else { return Ok(None) };
        let spec = createinfo::CreateSpec {
            flags: vk::ImageCreateFlags::empty(), image_type: vk::ImageType::TYPE_2D, format: UINT_FORMAT,
            extent, mip_levels: 1, array_layers: 1, samples: vk::SampleCountFlags::from_raw(pattern.0),
            tiling: vk::ImageTiling::OPTIMAL, usage: UINT_USAGE, initial_layout: vk::ImageLayout::UNDEFINED, cube_ok: false,
        };
        let image = self.make_image(&spec, None, &None);
        let diagnostics = &self.contents.ledger.diagnostics;
        let image = w::with_image_evaluation(diagnostics, SEAL_SCRATCH, SEAL_SCRATCH.prerequisite,
            |evaluation| take_uint_image(evaluation, image),
            || take_uint_image(&mut Evaluation::<SealOff>::off(), image))?;
        let c = self.device();
        let bytes = self.active.placer.placed_of(&[image])[0].expect("make_image placed scratch").size;
        let moves = &self.depth_bindings.depth_moves;
        let create_view = |vi: vk::ImageViewCreateInfo<'_>| {
            #[cfg(test)]
            if let Some(error) = crate::gpu::vk::test_failure::take(crate::gpu::vk::test_failure::Call::DepthScratchView) {
                vk_lost("vkCreateImageView")(error);
                return Err(PIPELINE);
            }
            unsafe { c.device.create_image_view(&vi, None).map_err(vk_lost("vkCreateImageView")) }.map_err(|_| PIPELINE)
        };
        let scratch = w::with_image_evaluation(diagnostics, SEAL_SCRATCH, SEAL_SCRATCH.prerequisite,
            |evaluation| take_uint_view(evaluation, moves, image, bytes, extent, create_view),
            || take_uint_view(&mut Evaluation::<SealOff>::off(), moves, image, bytes, extent, create_view));
        match scratch {
            Ok(scratch) => Ok(Some(scratch)),
            Err(why) => {
                unsafe { crate::gpu::native_frame::bindless::destroy_owned_image(&c.device, image) };
                self.active.placer.release_on(c, image);
                Err(why)
            }
        }
    }

    fn record_depth_draws(&mut self, rec: &mut dyn Recorder, e: &Entry, cache: &Pipelines, pattern: Held, addr: u64, jobs: &[Draws],
        row: rdna::seal::RowKey<'static>,
    ) -> Result<(), &'static str> {
        let scratch = self.uint_scratch(cache, pattern, jobs)?;
        let result = record_with_depth_seal(&self.contents.ledger.diagnostics, row, rec, e, cache, pattern, addr, jobs, scratch.as_ref());
        if let Some(scratch) = scratch { self.depth_bindings.depth_moves.retire_uint(scratch); }
        result
    }

    fn record_device_draws(&mut self, rec: &mut dyn Recorder, e: &Entry, cache: &Pipelines, pattern: Held,
        addr: u64, jobs: &[Draws],
    ) -> Result<(), &'static str> {
        let result = self.record_depth_draws(rec, e, cache, pattern, addr, jobs, SEAL_DEVICE_RECORD);
        self.contents.ledger.diagnostics.what_if(|v| device_attempt(v, wi::RECORD_DEVICE_DRAWS, Some(result.is_ok()), None, result.err()));
        result
    }

    fn finish_msaa_restore(&mut self, cpu: Result<(), &'static str>, clear: Result<(), &'static str>, region: impl FnOnce() -> ImageRegion) -> Result<(), &'static str> {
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
        with_depth_evaluation(&self.contents.ledger.diagnostics, SEAL_FORWARD, (cpu, clear),
            |eval, (cpu, clear)| take_joined_restore(eval, cpu, clear),
            |eval, (cpu, clear)| take_joined_restore(eval, cpu, clear))
    }

    /// Make each aspect independently. Missing bytes in one aspect never
    /// overwrite the independently restored aspect or the grown image's prefix. The whole restore is one scope of graphics-only work: on a live
    /// compute queue its clears and draws share one graphics side batch (`submit::side`), opened by the first, closed here. (A close that fails
    /// is in the recorder's `failed`, which every later command of the queue reports.)
    pub(in crate::gpu::native_frame::images) fn restore_saved_depth(&mut self, io: &mut Io<'_>, p: &Plan, e: &mut Entry) {
        // Single-sample and multisample restore both update the layer mask
        // while building the batch. A side submission can still fail after
        // that point. Keep the incoming state until this scope has closed.
        let prior = (!io.rec.graphics_queue()).then(|| {
            (e.depth_contents.clone(), e.pending.clone(), e.metadata, e.stencil_hole)
        });
        io.rec.side_scope_begin();
        self.restore_saved_depth_in(io, p, e);
        if let Err(why) = io.rec.side_scope_end() {
            if let Some((contents, pending, metadata, stencil_hole)) = prior {
                e.depth_contents = contents;
                e.pending = pending;
                e.metadata = metadata;
                e.stencil_hole = stencil_hole;
            }
            e.created_holes = true;
            e.pending.push(why.into());
        }
    }

    fn restore_saved_depth_in(&mut self, io: &mut Io<'_>, p: &Plan, e: &mut Entry) {
        let single = with_depth_evaluation(&self.contents.ledger.diagnostics, SEAL_ROUTE, e.samples,
            take_restore_route, take_restore_route);
        if single {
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
        // Unit N2c, G487 carry: bytes another image holds newer than the arena's are written back first, once per layer of each plane, so the device
        // sources and the host reads below both take the newest bytes (see `carry_depth_input_homes`).
        if self.carrying() {
            self.carry_depth_input_homes(io, p, e);
        }
        let guard = || {
            let diag = &self.contents.ledger.diagnostics;
            with_depth_evaluation(diag, SEAL_SETUP, &*io.rec, take_graphics_queue, take_graphics_queue)?;
            let cache = with_depth_evaluation(diag, SEAL_SETUP, &PIPELINES, take_held_pipelines, take_held_pipelines)?;
            let pattern = depth_pattern(&self.contents.ledger.diagnostics, wi::DEPTH_PATTERN, 0, e, io.rec,
                self.depth_bindings.depth_pattern.map(|(pattern, _)| pattern), p.base);
            with_depth_evaluation(diag, SEAL_SETUP, (cache, pattern),
                |eval, (cache, pattern)| take_restore_setup(eval, cache, pattern),
                |eval, (cache, pattern)| take_restore_setup(eval, cache, pattern))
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
                            if setup.is_err() {
                                let layout = plane.raw_msaa_layout(which).ok();
                                for layer in p.skip_layers..p.layers {
                                    plane_range(v, plane, layer);
                                    metadata_route(v, plane, layer);
                                    if let Some(range) = plane.layer_range(layer) {
                                        observe_raw_source(v, range, &self.raw_source(io.arena, range));
                                        raw_size(v, range.len);
                                        raw_alloc(v, range.len, None);
                                    }
                                    if let Some((layout, ms)) = layout.as_ref().and_then(|layout| layout.msaa.as_deref().map(|ms| (layout, ms))) {
                                        let geometry = u32::try_from(msaaimg::plane_stride(ms.width, ms.height, ms.elem_log2))
                                            .ok().and_then(|stride| stride.checked_mul(p.samples));
                                        geometry_domain(v, 0, geometry.is_some(), u64::from(layer));
                                        let result = (0..p.samples).all(|sample| ms.plane_words(sample, layer, 0, layout.slice_size).is_some());
                                        geometry_domain(v, 1, result, u64::from(layer));
                                    } else {
                                        wi::blocked(v, &[wi::STAGED_WORD_GEOMETRY], "raw_multisample_layout");
                                    }
                                    if plane.is_plain() {
                                        wi::na(v, &[wi::METADATA_RECT_SOURCE], "plain_depth_plane");
                                    }
                                }
                            }
                        }
                        Err(why) => v.check(w::DEPTH_RESTORE_SOURCE, which as u8,
                            Outcome::Unresolved("raw_depth_plane_layout"), Some(p.base), Some(why)),
                    }
                }
            }
            if setup.is_err() {
                let pattern = selected_pattern(e, io.rec, self.depth_bindings.depth_pattern.map(|(pattern, _)| pattern));
                proof_check(v, wi::DEPTH_PATTERN, 0, "graphics_queue_and_pipeline", &pattern, Some(p.base));
                for part in [2, 3] {
                    v.check(wi::STAGED_WORD_GEOMETRY, part, Outcome::Unresolved("unplanned_depth_staging_stream"), Some(p.base), None);
                }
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
                    let layout = plane.and_then(|plane| plane.raw_db_layout_with(&self.contents.ledger.diagnostics, which, true));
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
                                    plane_range(v, plane, layer);
                                    metadata_route(v, plane, layer);
                                    wi::blocked(v, &[wi::METADATA_RECT_SOURCE, wi::STAGED_WORD_GEOMETRY], "raw_multisample_layout");
                                });
                                why
                            })?;
                            let ms = layout.msaa.as_deref().ok_or(which.layout_error())?;
                            let range = with_depth_evaluation(&self.contents.ledger.diagnostics, SEAL_PLANE_RANGE, (plane, layer),
                                |eval, (plane, layer)| plane.take_layer_range(eval, layer),
                                |eval, (plane, layer)| plane.take_layer_range(eval, layer))
                                .ok_or(which.layout_error());
                            self.contents.ledger.diagnostics.what_if(|v| plane_range(v, plane, layer));
                            let range = range?;
                            let checked = io.rec.depth_pattern_check(e.image, subresource(layer), pattern, ClearEvidence::PendingUnproven);
                            self.contents.ledger.diagnostics.what_if(|v| proof_check(v, wi::DEPTH_PATTERN, 0, "held_pattern_selected", &checked, Some(u64::from(layer))));
                            self.contents.ledger.diagnostics.what_if(|v| { metadata_route(v, plane, layer); });
                            checked?;
                            if with_depth_evaluation(&self.contents.ledger.diagnostics, SEAL_METADATA_ROUTE, plane,
                                take_metadata_route, take_metadata_route) {
                                let full = rect(p.width, p.height);
                                let regions = self.htile_regions(io.arena, &mut htile_cache, plane, e.format, which,
                                    (p.width, p.height), p.samples, layer, full);
                                let regions = regions?;
                                if regions.as_slice() != [(full, TileSource::Expanded)] {
                                    let mut complete = true;
                                    let mut raw = None;
                                    let htile_bytes = if D::WHAT_IF { plane.raw_metadata(layer).ok().flatten().map(|(range, _)| range) } else { None };
                                    for (clip, source) in regions {
                                        let region = Rectangle { plane: which, layer, level: 0, rect: clip };
                                        let source = select_metadata_rect(&self.contents.ledger.diagnostics, &*io.rec, htile_bytes, source);
                                        let next = match source {
                                            Ok(None) => {
                                                let raw = raw.get_or_insert_with(|| {
                                                    self.owed_raw_source(self.raw_restore_source_check(io, range), io.arena, range)?;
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
                                                    let staged = stage_rect(&self.contents.ledger.diagnostics, layout, plane.range(),
                                                        range.base, data, region, p.samples, &mut buffers);
                                                    let drawn = staged.and_then(|job| {
                                                            draws_with_depth_seal(&self.contents.ledger.diagnostics, SEAL_SAMPLE,
                                                                e, p.base, job, cache, Some(&buffers[job.offset as usize..]),
                                                                |entry, result| record_values(&self.contents.ledger.diagnostics, entry, result, true))
                                                        });
                                                    if drawn.is_err() { buffers.truncate(start) }
                                                    mixed_jobs.push(drawn?);
                                                    Ok(())
                                                })
                                            }
                                            Ok(Some(value)) => {
                                                clears.push(ClearRegion { region, value });
                                                Ok(())
                                            }
                                            Err(why) => Err(why),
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
                            let (stride, size) = stage_geometry(&self.contents.ledger.diagnostics, ms, p.samples, which, layer)?;
                            let device = select_restore_buffer(&self.contents.ledger.diagnostics, &*io.rec, io.arena, range);
                            if device {
                                // Unknown depth codes need an exact source and route.
                                // All possible raw stencil bytes are exact in the stencil pipeline.
                                let job = Samples {
                                    plane: which, layer, rect: rect(p.width, p.height), offset: device_bytes, stride, mask: None,
                                };
                                let draw = draws_with_depth_seal(&self.contents.ledger.diagnostics, SEAL_SAMPLE, e, p.base, job, cache, None,
                                    |entry, result| record_values(&self.contents.ledger.diagnostics, entry, result, false))?;
                                let src = self.device_source(io.arena, p.base, range)?;
                                let diag = &self.contents.ledger.diagnostics;
                                let words = stage_words(diag, ms, p.samples, layer, layout.slice_size, which)?;
                                let end = staging_end(diag, device_bytes, size)?;
                                device_sources.push(DeviceSource { src, words, draw });
                                device_bytes = end;
                                return Ok(None);
                            }
                            let source = self.raw_restore_source_check(io, range);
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
                                            v.check(w::DEPTH_RESTORE_VALUE, which as u8, Outcome::Tainted { pass: result.is_ok(), source: "cached_depth_sample" },
                                                Some(u64::from(bits)), result.err());
                                        }
                                    }
                                });
                            }
                            self.owed_raw_source(source, io.arena, range)?;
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
                            let result = draws_with_depth_seal(&self.contents.ledger.diagnostics, SEAL_SAMPLE, e, p.base, job, cache, Some(data),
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
                    match self.msaa_stage_with(&buffers, Some(SEAL_BATCH)).and_then(|addr| {
                        self.record_depth_draws(io.rec, e, cache, pattern, addr, &jobs, SEAL_BATCH)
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
                    self.observe_image_result(ImageStage::DepthRestoreDevice, &result, || Some(depth_batch_region(p, e)));
                    match result {
                        Ok(layers) => written.extend(layers),
                        Err(why) => { names.insert(why); }
                    }
                } else {
                    self.contents.ledger.diagnostics.what_if(|v| v.check(w::DEPTH_RESTORE_BATCH, 1,
                        Outcome::NotApplicable("no_device_depth_source"), None, None));
                }
                let clear_result = record_clear_regions_with(&self.contents.ledger.diagnostics, SEAL_BATCH,
                    io.rec, e, p.base, &clears, Some(pattern));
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
        let Some(contents) = &mut e.depth_contents else { return };
        publish_restored(&self.contents.ledger.diagnostics, contents, &written);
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
        let result = self.raw_source(arena, range);
        self.contents.ledger.diagnostics.what_if(|v| observe_raw_source(v, range, &result));
        result
    }

    pub(in crate::gpu::native_frame::images) fn raw_restore_source_check(&self, io: &Io<'_>, range: GuestRange) -> Result<(), &'static str> {
        w::with_image_writer(&self.contents.ledger.diagnostics, Some(&*io.rec), SEAL_RAW_SOURCE,
            range, ReadVersion::Ordered(Resource::Buffer), |evaluation| match evaluation {
                Some(evaluation) => self.take_raw_source(evaluation, io.arena, range),
                None => self.raw_source(io.arena, range),
            })
    }

    /// `--run-all`, owner G271: a raw source a skipped or refused writer owes (`image.depth.restore.raw_source.skipped_writer`) is
    /// restored from the arena's bytes and the read is a taint (`owe_read`); the rule's own answer, and every other refusal of the
    /// source (a newer buffer write, a hole, bytes not resident), stand. The sealed decision itself is not changed: research
    /// lines still show native's refusal. Strict (`stand.on` and `stand.carry` unset) gets `source` back unchanged; under live carry (G487) the
    /// same owed read is counted, never refused. Cost: three range lookups,
    /// once per refused source.
    pub(in crate::gpu::native_frame::images) fn owed_raw_source(&self, source: Result<(), &'static str>, arena: &dyn Arena, range: GuestRange) -> Result<(), &'static str> {
        if source != Err(hole::READ_BEFORE_WRITE) || !(self.stand.on || self.stand.carry) {
            return source;
        }
        let end = range.base + range.len;
        if arena.gpu_written(range) || arena.gpu_image_dirty(range) || self.contents.session_written_ranges.overlaps(range.base, end)
            || arena.non_resident(range) || arena.save_hole(range).is_some()
        {
            return source;
        }
        self.owe_read("depth_restore_source_owed", range.base);
        Ok(())
    }

    fn raw_source(&self, arena: &dyn Arena, range: GuestRange) -> Result<(), &'static str> {
        self.take_raw_source(&mut Evaluation::<SealOff>::off(), arena, range)
    }

    #[inline(always)]
    fn take_raw_source<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>,
        arena: &dyn Arena, range: GuestRange,
    ) -> Result<(), &'static str> {
        let source = self.decide_raw_source(evaluation, arena, range);
        rdna::consume_decision!(P, evaluation, "image.depth.restore.raw_source.consume", source)
    }

    #[inline(always)]
    fn decide_raw_source<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>,
        arena: &dyn Arena, range: GuestRange,
    ) -> Result<(), &'static str> {
        let end = range.base + range.len;
        if self.contents.ledger.homes.has_skipped_writer(range.base, end) || self.refills.voided.overlaps(range.base, end) {
            return rdna::decide!(P, evaluation, "image.depth.restore.raw_source.skipped_writer", Err(hole::READ_BEFORE_WRITE));
        }
        if arena.gpu_written(range) || arena.gpu_image_dirty(range)
            || self.contents.session_written_ranges.overlaps(range.base, end)
        {
            return rdna::decide!(P, evaluation, "image.depth.restore.raw_source.newer_contents", Err(name::IMAGE_MSAA_DEPTH));
        }
        if arena.non_resident(range) || arena.save_hole(range).is_some() {
            return rdna::decide!(P, evaluation, "image.depth.restore.raw_source.unavailable", Err(name::IMAGE_MSAA_DEPTH));
        }
        rdna::decide!(P, evaluation, "image.depth.restore.raw_source.current", Ok(()))
    }

    /// G487 carry (unit N2c): the other home of every layer window of the depth and stencil planes `restore_saved_depth_in` reads is written back to the
    /// arena (`carry_two_homes`, once per window per command), so the restore's device sources and host reads take the memory's newest bytes in queue order and
    /// not `image_two_homes`. Nothing for a plain image (two history lookups a layer). Cost: one write-back per window that has a second home.
    fn carry_depth_input_homes(&mut self, io: &mut Io<'_>, p: &Plan, e: &Entry) {
        let mut windows: Vec<GuestRange> = Vec::new();
        for which in [DsPlane::Depth, DsPlane::Stencil] {
            if !e.aspect.contains(aspect(which)) {
                continue;
            }
            let Ok(plane) = p.depth_layout.ok_or(which.layout_error()).and_then(|d| d.plane(which)) else { continue };
            for layer in p.skip_layers..p.layers {
                let Some(r) = plane.layer_range(layer) else { continue };
                let (a, b) = (r.base, r.base.saturating_add(r.len));
                if a < b && !windows.contains(&r) && self.two_homes_at("depth_input", p.base, a, b) && !self.carry_home_resolved(p.base, a, b) {
                    windows.push(r);
                }
            }
        }
        for r in windows {
            self.carry_two_homes(io, p.base, r);
        }
    }

    fn device_source(&self, arena: &dyn Arena, base: u64, r: GuestRange) -> Result<BufRef, &'static str> {
        let end = r.base + r.len;
        // Unit N2c, G487 carry: a voided range or a skipped writer is not a refusal. The bytes are the game's own, the memory as it stands in queue order,
        // counted `carry_contents_owed`; a range the memory cannot give (a dirty image range, a non-resident byte) is refused as before. The other home of
        // the range was written back by `carry_depth_input_homes` before the restore, so `two_homes_at` below is not asked.
        let carry = self.carrying();
        let unordered = self.refills.voided.overlaps(r.base, end) || self.contents.ledger.homes.has_skipped_writer(r.base, end);
        if (unordered && !carry) || arena.gpu_image_dirty(r) || arena.non_resident(r) {
            self.trace_home_conflict("depth_input_unavailable", Some(base), (r.base, end), base, (r.base, end), None, None);
            return Err(name::IMAGE_TWO_HOMES);
        }
        if unordered {
            self.owe_read(standin::CARRY_CONTENTS_OWED, base);
        }
        if !carry && self.two_homes_at("depth_input", base, r.base, end) {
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
        let c = self.device();
        // The graphics route's queue must also be able to run the existing
        // buffer detiler. No CPU reads are used to obtain device-written values.
        let diag = &self.contents.ledger.diagnostics;
        let compute = compute_queue(diag, c.queue_family_properties[c.queue_family as usize].queue_flags, c.queue_family);
        if !compute {
            diag.what_if(|v| {
                device_attempt(v, wi::DEVICE_BUFFER_ALLOCATION, None, Some(bytes), None);
                device_source_residuals(v, &sources, rec.failed());
            });
            return Err(name::IMAGE_GPU_WRITTEN_RANGE);
        }
        let allocated = depth_stage(diag, c, bytes);
        diag.what_if(|v| {
            device_attempt(v, wi::DEVICE_BUFFER_ALLOCATION, Some(allocated.is_ok()), Some(bytes), allocated.as_ref().err().copied());
            if allocated.is_err() { device_source_residuals(v, &sources, rec.failed()); }
        });
        let (buffer, memory, addr) = allocated?;
        self.hold(memstat::Kind::Upload, buffer, memory, bytes);
        let dst = BufRef { buffer, offset: 0, len: bytes };
        let mut detile = Vec::new();
        let mut draws = Vec::new();
        for source in sources {
            rec.buffer_use(source.src, Use::Read);
            let address = c.buffer_address(source.src.buffer);
            let src = source_address(&self.contents.ledger.diagnostics, address, source.src.offset)?;
            let job = source.draw.job;
            for (s, words) in source.words.into_iter().enumerate() {
                detile.push(gpudetile::Job { src, dst: addr + job.offset + s as u64 * u64::from(job.stride), words });
            }
            draws.push(source.draw);
        }
        rec.buffer_use(dst, Use::Write);
        let diag = &self.contents.ledger.diagnostics;
        let cmd = command_state(diag, rec).inspect_err(|&why| {
            diag.what_if(|v| {
                device_attempt(v, wi::DETILE_RECORD, None, None, Some(why));
                device_attempt(v, wi::RECORD_DEVICE_DRAWS, None, None, Some(why));
            });
        })?;
        let detiled = depth_detile(diag, cmd, &detile);
        diag.what_if(|v| {
            device_attempt(v, wi::DETILE_RECORD, Some(detiled.is_ok()), Some(detile.len() as u64), detiled.err());
            if detiled.is_err() { device_attempt(v, wi::RECORD_DEVICE_DRAWS, None, None, detiled.err()); }
        });
        detiled?;
        rec.buffer_use(dst, Use::Read);
        self.record_device_draws(rec, e, cache, pattern, addr, &draws)?;
        Ok(draws.iter().map(|d| (d.job.layer, aspect(d.job.plane))).collect())
    }

    pub(in crate::gpu::native_frame::images) fn restore_samples_to_held(&mut self, io: &mut Io<'_>, base: u64, bytes: &[u8], jobs: &[Samples]) -> Result<(), &'static str> {
        let diag = &self.contents.ledger.diagnostics;
        if no_jobs(diag, jobs) { return Ok(()) }
        let graphics = with_depth_evaluation(diag, SEAL_GRAPHICS, &*io.rec, take_graphics_queue, take_graphics_queue);
        let pipeline = || PIPELINES.get().ok_or(PIPELINE).and_then(|p| p.as_ref().map_err(|&n| n));
        diag.what_if(|v| {
            proof_check(v, wi::GRAPHICS_QUEUE, 0, "nonempty_held_sample_jobs", &graphics, Some(base));
            if graphics.is_err() {
                let cached = pipeline();
                proof_check(v, wi::HELD_SAMPLE_PIPELINE, 0, "graphics_queue", &cached, Some(base));
                let held = self.active.surfaces.get(&base);
                observe_held_image(v, base, held.is_some());
                shadow_held_inputs(v, io.rec, held, cached.ok(), bytes, jobs);
            }
        });
        graphics?;
        let cache = held_pipelines(diag, &PIPELINES, base).inspect_err(|_| diag.what_if(|v| {
            let held = self.active.surfaces.get(&base);
            observe_held_image(v, base, held.is_some());
            shadow_held_inputs(v, io.rec, held, None, bytes, jobs);
        }))?;
        let held = with_depth_evaluation(diag, SEAL_HELD, (&mut self.active.surfaces, base),
            |eval, (surfaces, base)| take_held_sample_image(eval, surfaces, base),
            |eval, (surfaces, base)| take_held_sample_image(eval, surfaces, base));
        diag.what_if(|v| {
            observe_held_image(v, base, held.is_some());
            if held.is_none() { shadow_held_inputs(v, io.rec, None, Some(cache), bytes, jobs); }
        });
        let e = held.ok_or(name::IMAGE_MSAA_DEPTH)?;
        let pattern = depth_pattern(diag, wi::HELD_SAMPLE_PIPELINE, 1, e, io.rec, None, base);
        diag.what_if(|v| {
            if pattern.is_err() {
                shadow_held_values(v, Some(cache), e, bytes, jobs);
            }
        });
        let pattern = pattern?;
        let mut planned = Vec::with_capacity(jobs.len());
        for (index, &job) in jobs.iter().enumerate() {
            let pattern_check = io.rec.depth_pattern_check(e.image, subresource(job.layer), pattern, ClearEvidence::PendingUnproven);
            let values = pattern_check.and_then(|_| with_depth_evaluation(diag, SEAL_OFFSET, (bytes, job, e.samples),
                |eval, (bytes, job, samples)| take_sample_values(eval, bytes, job, samples),
                |eval, (bytes, job, samples)| take_sample_values(eval, bytes, job, samples)));
            if values.is_err() {
                diag.what_if(|v| shadow_held_values(v, Some(cache), e, bytes, &jobs[index..]));
            } else {
                diag.what_if(|v| { let _ = sample_offset(v, bytes, job, e.samples); });
            }
            let drawn = draws_with_depth_seal(diag, SEAL_VALUES, e, base, job, cache, Some(values?), |entry, result| {
                diag.what_if(|v| observe_output(v, cache, entry, job, result));
            });
            if drawn.is_err() {
                diag.what_if(|v| shadow_held_values(v, Some(cache), e, bytes, &jobs[index + 1..]));
            }
            planned.push(drawn?);
        }
        let addr = self.msaa_stage_with(bytes, Some(SEAL_STAGE));
        self.contents.ledger.diagnostics.what_if(|v| {
            device_attempt(v, wi::MSAA_STAGE, Some(addr.is_ok()), Some(bytes.len() as u64), addr.err());
            if addr.is_err() {
                device_attempt(v, wi::UINT_SCRATCH, None, Some(base), addr.err());
                device_attempt(v, wi::RECORD_HELD_SAMPLES, None, Some(base), addr.err());
            }
        });
        let addr = addr?;
        let scratch = self.uint_scratch(cache, pattern, &planned);
        self.contents.ledger.diagnostics.what_if(|v| {
            if let Err(why) = &scratch {
                device_attempt(v, wi::RECORD_HELD_SAMPLES, None, Some(base), Some(*why));
            }
        });
        let scratch = scratch?;
        let e = self.active.surfaces.get(&base).ok_or(name::IMAGE_MSAA_DEPTH)?;
        let result = record_with_depth_seal(&self.contents.ledger.diagnostics, SEAL_HELD_RECORD,
            io.rec, e, cache, pattern, addr, &planned, scratch.as_ref());
        if let Some(scratch) = scratch { self.depth_bindings.depth_moves.retire_uint(scratch); }
        self.contents.ledger.diagnostics.what_if(|v| device_attempt(v, wi::RECORD_HELD_SAMPLES, Some(result.is_ok()), Some(base), result.err()));
        result
    }

    pub(in crate::gpu::native_frame::images) fn clear_regions_to_held(&mut self, io: &mut Io<'_>, base: u64, jobs: &[ClearRegion]) -> Result<(), &'static str> {
        if jobs.is_empty() { return Ok(()) }
        let e = self.active.surfaces.get_mut(&base).ok_or(name::IMAGE_MSAA_DEPTH)?;
        let pattern = (e.samples > 1).then(|| selected_pattern(e, io.rec, None)).transpose()?;
        record_clear_regions_with(&self.contents.ledger.diagnostics, sparse::depth_remap::MAP_CLEAR,
            io.rec, e, base, jobs, pattern)
    }
}

/// What the carry copy of a depth image's stencil plane needs (`NativeImages::carry_stencil_plan`): the plane's guest base, its detile layout, and whether a
/// skipped or refused writer, or a writer of unknown extent, may have reached the plane's memory (the copy is then counted).
#[derive(Debug)]
pub(in crate::gpu::native_frame::images) struct CarryStencil {
    pub base: u64,
    pub layout: NativeLayout,
    pub owed: bool,
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// G487 carry (unit N3, owner G487): the stencil plane of the depth image at `base` is given the game's memory, detiled into the STENCIL aspect
    /// (`vkCmdCopyBufferToImage`, aspect STENCIL; Vulkan, "Buffer and Image Addressing": the stencil aspect is an 8-bit unsigned integer, tightly packed),
    /// once. Asked after the depth plane's cells (`carry_upload`), so a depth image is made from memory in both its planes.
    ///
    /// Only a plane nothing wrote: the image has a stencil plane, no clear of the aspect put a byte there (`stencil_fill`), no draw, copy or refused write has a
    /// stencil row (`stencil_level_mask`), and no copy of the plane was made yet (`stencil_served`, set by the copy; zero is a copy a write invalidated). The route
    /// the strict store already has (`serve_never_held_stencil`: a plane no skipped writer may have changed) is taken first, whatever the plane's kind (plain,
    /// tiled, multisampled). Under carry a skipped or refused writer over the plane's memory, or a writer of unknown extent (`incomplete`), is no reason to keep the plane
    /// from the game's memory: its bytes are the game's own as memory holds them, and the copy is counted (`carry_contents_owed`, `carry_contents_incomplete`). A plane
    /// with HTILE (`stencil_tiled`) takes the memory's bytes as they are, counted `carry_contents_compressed` (the engine decodes no HTILE).
    ///
    /// Err (the plane is still unwritten and named): no memory to give (`carry_contents_no_memory`), another image's newer bytes (`image_two_homes`, unit N2's
    /// hook `carry_home_resolved`), a layout the plane has no detile for (`carry_contents_layout`), a multisampled plane whose fused store the carry cannot reach
    /// (`carry_contents_depth_plane`: the store is `heldstencil.rs`'s, `msaa_store_stencil_layers`; its eligibility `stencil_unwritten` refuses a skipped writer, and a
    /// lane that owns that file lifts it under carry), or the copy's own names. Cost: nothing for an image with no unwritten stencil plane (a few field reads); else
    /// one plan and one detile and copy of the plane, once per image.
    pub(in crate::gpu::native_frame::images) fn carry_stencil_plane(&mut self, io: &mut Io<'_>, base: u64) -> Result<(), &'static str> {
        let Some(e) = self.active.surfaces.get(&base) else { return Ok(()) };
        if e.stencil.is_none() || !e.aspect.contains(vk::ImageAspectFlags::STENCIL) || e.stencil_fill.is_some()
            || e.stencil_served.is_some_and(|stamp| stamp != 0) || !self.carry_stencil_unwritten(base)
        {
            return Ok(());
        }
        if self.serves_never_held_stencil(io.arena, base) {
            return self.serve_never_held_stencil(io, base).map(|_| ());
        }
        let plan = self.carry_stencil_plan(io.arena, base)?;
        let ownership_stamp = crate::gpu::native_frame::issue::arena::write_stamp();
        let stamp = io.arena.stencil_copy_stamp();
        let bytes = self.carry_stencil_copy(io, base, plan.base, &plan.layout)?;
        self.note_stencil_copy(base, stamp, ownership_stamp);
        self.refills.refill.stencil.remove(&plan.base);
        self.refills.refill.counts[2] += bytes;
        self.stand.epoch += 1;
        let (owed, incomplete, compressed) = self.active.surfaces.get(&base)
            .map_or((false, false, false), |e| (plan.owed, e.incomplete, e.stencil_tiled));
        if owed {
            self.stand_note(standin::CARRY_CONTENTS_OWED, base, hole::READ_BEFORE_WRITE);
        }
        if incomplete {
            self.stand_note(standin::CARRY_INCOMPLETE_OWED, base, hole::READ_BEFORE_WRITE);
        }
        if compressed {
            self.stand_note(standin::CARRY_COMPRESSED_OWED, base, hole::READ_BEFORE_WRITE);
        }
        Ok(())
    }

    /// Whether no command that ran wrote the stencil aspect of the depth image at `base`: the earlier frames' stencil book is empty, and every stencil row of
    /// this frame (attempted, recorded, refused or dropped) is a level no command recorded, so the rows are skipped or refused writers (whose bytes are the
    /// game's own, memory as it stands). A recorded stencil write keeps the plane its own. Pure; cost: one range scan of this base's stencil rows.
    pub(in crate::gpu::native_frame::images) fn carry_stencil_unwritten(&self, base: u64) -> bool {
        if self.contents.stencil_levels.get(&base).copied().unwrap_or(0) != 0 {
            return false;
        }
        let ledger = &self.contents.ledger;
        ledger.stencil.range((base, 0)..=(base, u32::MAX))
            .all(|&(_, level)| ledger.recorded.range((base, level, 0)..=(base, level, u32::MAX)).next().is_none())
    }

    /// The plan of `carry_stencil_plane` for a plane the strict route does not serve: the plane's detile layout and memory when the game's memory can give it
    /// (resident, no hole of a save, no other image's newer bytes), and whether the copy is owed. Engine-side and arena facts only. Err: the names above.
    /// Pure; cost: the plane's checks and three range lookups.
    pub(in crate::gpu::native_frame::images) fn carry_stencil_plan(&self, arena: &dyn Arena, base: u64) -> Result<CarryStencil, &'static str> {
        let e = self.active.surfaces.get(&base).ok_or(standin::CARRY_NO_ROUTE_LAYOUT)?;
        let (lo, len) = e.stencil.ok_or(standin::CARRY_NO_ROUTE_LAYOUT)?;
        let hi = lo.saturating_add(len);
        let plane = e.checked_plane(DsPlane::Stencil, e.image, (0, 1), (0, e.layers))?;
        if e.samples > 1 {
            return Err(standin::CARRY_NO_ROUTE_PLANE);
        }
        let layout = plane.native_layout().map_err(|_| standin::CARRY_NO_ROUTE_LAYOUT)?;
        if layout.msaa.is_some() || layout.thick.is_some() || layout.slice_size.checked_mul(u64::from(e.layers)) != Some(len) || layout.mips.len() as u32 != e.levels {
            return Err(standin::CARRY_NO_ROUTE_LAYOUT);
        }
        let range = GuestRange { base: lo, len };
        if arena.non_resident(range) || arena.save_hole(range).is_some() {
            return Err(standin::CARRY_NO_MEMORY);
        }
        if self.two_homes(arena, base, lo, hi) && !self.carry_home_resolved(base, lo, hi) {
            return Err(name::IMAGE_TWO_HOMES);
        }
        let owed = self.contents.ledger.homes.has_skipped_writer(lo, hi) || self.refills.voided.overlaps(lo, hi);
        Ok(CarryStencil { base: lo, layout, owed })
    }

    /// The copy of `carry_stencil_plane`: every layer of the plane detiled (the device kernel for memory the GPU wrote, the CPU for the rest) and copied into
    /// the STENCIL aspect, one use of the image and one buffer-to-image copy per source buffer (`refill_record`). Nothing is recorded before every layer's source
    /// is known. Returns the staged bytes.
    fn carry_stencil_copy(&mut self, io: &mut Io<'_>, base: u64, plane_base: u64, layout: &NativeLayout) -> Result<u64, &'static str> {
        let (image, aspect, layers) = {
            let e = &self.active.surfaces[&base];
            (e.image, e.aspect, e.layers)
        };
        let slice = layout.slice_size;
        let mut device: Vec<DeviceLayer> = Vec::new();
        let (mut staging, mut cpu_regions): (Vec<u8>, Vec<Region>) = (Vec::new(), Vec::new());
        for layer in 0..layers {
            let abs = GuestRange { base: plane_base + u64::from(layer) * slice, len: slice };
            if io.arena.gpu_written(abs) {
                if !crate::gpu::native_frame::gpudetile::available() {
                    return Err(name::IMAGE_GPU_DETILE_UNAVAILABLE);
                }
                device.push(device_layer(io.arena, plane_base, layout, None, layer)?);
            } else {
                let mut names = BTreeSet::new();
                let done = upload_layers_from(layer, plane_base, layer + 1, layout, None, io.arena, &mut names, &mut staging, &mut cpu_regions);
                if !done.contains(&layer) {
                    // The reasons the bytes could not be read are the holes of this use.
                    for n in names {
                        io.holes.hole(Hole { name: n, addr: plane_base, at: None, area: None, detail: None, span: None });
                    }
                    return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED);
                }
            }
        }
        self.refill_record(io, base, image, aspect, vk::ImageAspectFlags::STENCIL, DepthConv::Exact, device, staging, cpu_regions)
    }
}

fn raw_bytes<D: ImageDiagnostics>(diag: &D, len: u64, which: DsPlane) -> Result<Vec<u8>, &'static str> {
    let size = with_depth_evaluation(diag, SEAL_RAW_SIZE, (len, which),
        |eval, (len, which)| take_raw_size(eval, len, which),
        |eval, (len, which)| take_raw_size(eval, len, which));
    diag.what_if(|v| wi::values(v, RestoreProof(()), wi::RAW_SIZE_OR_ALLOC, 0,
        wi::Set::AtMost { field: "plane_byte_length", max: u64::MAX, limit: Some(usize::MAX as u64) },
        Some(size.is_ok()), Some(len)));
    let size = size?;
    let mut bytes = Vec::new();
    let allocation = with_depth_evaluation(diag, SEAL_RAW_SIZE, (&mut bytes, size),
        |eval, (bytes, size)| take_raw_alloc(eval, bytes, size),
        |eval, (bytes, size)| take_raw_alloc(eval, bytes, size));
    diag.what_if(|v| raw_alloc(v, len, Some(allocation.is_ok())));
    allocation?;
    bytes.resize(size, 0);
    Ok(bytes)
}

#[inline(always)]
fn decide_raw_size<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, len: u64, which: DsPlane) -> Result<usize, &'static str> {
    let size = usize::try_from(len).map_err(|_| which.layout_error())?;
    rdna::decide!(P, evaluation, "image.depth.restore.raw_size.fits", Ok(size))
}

#[inline(always)]
fn take_raw_size<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, len: u64, which: DsPlane) -> Result<usize, &'static str> {
    let size = decide_raw_size(evaluation, len, which);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.raw_size.consume", size)
}

#[inline(always)]
fn decide_raw_alloc<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, bytes: &mut Vec<u8>, size: usize) -> Result<(), &'static str> {
    match bytes.try_reserve_exact(size) {
        Ok(()) => rdna::decide!(P, evaluation, "image.depth.restore.raw_alloc.reserved", Ok(())),
        Err(_) => rdna::decide!(P, evaluation, "image.depth.restore.raw_alloc.failed", Err(name::IMAGE_UPLOAD)),
    }
}

#[inline(always)]
fn take_raw_alloc<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, bytes: &mut Vec<u8>, size: usize) -> Result<(), &'static str> {
    let decision = decide_raw_alloc(evaluation, bytes, size);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.raw_alloc.consume", decision)
}

fn sample_offset(v: &mut w::Visits, bytes: &[u8], job: Samples, samples: u32) -> Result<(), &'static str> {
    let result = sample_values(bytes, job, samples);
    let limit = job.stride.checked_mul(samples).and_then(|len| bytes.len().checked_sub(len as usize)).map(|n| n as u64);
    wi::values(v, RestoreProof(()), wi::SAMPLE_OFFSETS, 0, wi::Set::AtMost { field: "byte_offset", max: u64::MAX, limit },
        Some(result.is_ok()), Some(job.offset));
    result.map(|_| ())
}

#[inline(always)]
fn decide_graphics_queue<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, rec: &dyn Recorder) -> Result<(), &'static str> {
    // Offered on a graphics queue, and on a live compute queue whose device offers graphics side batches (`submit::side`): the restore is then
    // recorded inside a `graphics_scoped` scope, in a side batch (VUID-vkCmdBeginRendering-commandBuffer-cmdpool and
    // VUID-vkCmdClearAttachments-commandBuffer-cmdpool: the pool "must support VK_QUEUE_GRAPHICS_BIT operations").
    if rec.graphics_work_offered() {
        return rdna::decide!(P, evaluation, "image.depth.restore.graphics.offered", Ok(()));
    }
    rdna::decide!(P, evaluation, "image.depth.restore.graphics.unavailable", Err(GRAPHICS_QUEUE))
}

#[inline(always)]
fn take_graphics_queue<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, rec: &dyn Recorder) -> Result<(), &'static str> {
    let decision = decide_graphics_queue(evaluation, rec);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.graphics.consume", decision)
}

#[inline(always)]
fn decide_held_sample_image<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    surfaces: &'a mut HashMap<u64, Entry>, base: u64,
) -> Option<&'a mut Entry> {
    match surfaces.get_mut(&base) {
        Some(entry) => rdna::decide!(P, evaluation, "image.depth.restore.held.present", Some(entry)),
        None => rdna::decide!(P, evaluation, "image.depth.restore.held.missing", None),
    }
}

#[inline(always)]
fn take_held_sample_image<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    surfaces: &'a mut HashMap<u64, Entry>, base: u64,
) -> Option<&'a mut Entry> {
    let entry = decide_held_sample_image(evaluation, surfaces, base);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.held.consume", entry)
}

fn observe_held_image(v: &mut w::Visits, base: u64, exists: bool) {
    wi::assumed(v, RestoreProof(()), wi::HELD_IMAGE, 0, "held_sample_pipeline_available", exists,
        Some(base), (!exists).then_some(name::IMAGE_MSAA_DEPTH));
}

fn shadow_held_inputs(v: &mut w::Visits, rec: &dyn Recorder, e: Option<&Entry>, cache: Option<&Pipelines>,
    bytes: &[u8], jobs: &[Samples],
) {
    if let Some(e) = e {
        let pattern = selected_pattern(e, rec, None);
        proof_check(v, wi::HELD_SAMPLE_PIPELINE, 1, "held_restore_queue_and_pipeline_available", &pattern, None);
        shadow_held_values(v, cache, e, bytes, jobs);
    } else {
        wi::blocked(v, &[wi::HELD_SAMPLE_PIPELINE, wi::SAMPLE_OFFSETS, wi::DEPTH_READABLE_BYTES], "held_depth_image_incarnation");
        shadow_held_operations(v, bytes.len());
    }
}

fn shadow_held_values(v: &mut w::Visits, cache: Option<&Pipelines>, e: &Entry, bytes: &[u8], jobs: &[Samples]) {
    for &job in jobs {
        let _ = sample_offset(v, bytes, job, e.samples);
        match (cache, sample_values(bytes, job, e.samples)) {
            (Some(cache), Ok(values)) => { let _ = output_with_evidence(v, cache, e.format, e.samples, job.plane, job.offset, values); },
            (_, Err(why)) => v.check(wi::DEPTH_READABLE_BYTES, 0,
                Outcome::Unresolved("no_sample_bytes_in_staged_span"), Some(job.offset), Some(why)),
            (None, _) => v.check(wi::DEPTH_READABLE_BYTES, 0,
                Outcome::Unresolved("depth_output_device_report_unavailable"), Some(job.offset), None),
        }
    }
    shadow_held_operations(v, bytes.len());
}

fn shadow_held_operations(v: &mut w::Visits, byte_len: usize) {
    device_attempt(v, wi::MSAA_STAGE, None, Some(byte_len as u64), None);
    device_attempt(v, wi::UINT_SCRATCH, None, None, None);
    device_attempt(v, wi::RECORD_HELD_SAMPLES, None, None, None);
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
    take_sample_values(&mut Evaluation::<SealOff>::off(), bytes, job, samples)
}

#[inline(always)]
fn decide_sample_values<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    bytes: &'a [u8], job: Samples, samples: u32,
) -> Result<&'a [u8], &'static str> {
    let lo = usize::try_from(job.offset).map_err(|_| name::IMAGE_UPLOAD)?;
    let Some(len) = job.stride.checked_mul(samples) else {
        return rdna::decide!(P, evaluation, "image.depth.restore.sample_offsets.length", Err(name::IMAGE_UPLOAD));
    };
    let Some(hi) = lo.checked_add(len as usize) else {
        return rdna::decide!(P, evaluation, "image.depth.restore.sample_offsets.end", Err(name::IMAGE_UPLOAD));
    };
    match bytes.get(lo..hi) {
        Some(values) => rdna::decide!(P, evaluation, "image.depth.restore.sample_offsets.in_span", Ok(values)),
        None => rdna::decide!(P, evaluation, "image.depth.restore.sample_offsets.outside", Err(name::IMAGE_UPLOAD)),
    }
}

#[inline(always)]
fn take_sample_values<'a, P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    bytes: &'a [u8], job: Samples, samples: u32,
) -> Result<&'a [u8], &'static str> {
    let slice = decide_sample_values(evaluation, bytes, job, samples);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.sample_offsets.consume", slice)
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

/// Reproduce a uniform, proven export with a native depth or stencil clear.
/// Raw fills and arbitrary color channels have no typed depth value.
pub(in crate::gpu::native_frame::images) fn import_clear(format: vk::Format, plane: DsPlane, source: vk::Format, content: Content) -> Option<u32> {
    let value = match (plane, content) {
        (DsPlane::Depth, Content::Clear(ClearValue::Depth(bits))) => bits,
        (DsPlane::Depth, Content::Clear(ClearValue::Color { format: f, words }))
            if f == source && f == vk::Format::R32_SFLOAT => words[0],
        (DsPlane::Stencil, Content::Clear(ClearValue::Stencil(value))) => u32::from(value),
        (DsPlane::Stencil, Content::Clear(ClearValue::Color { format: f, words }))
            if f == source && f == vk::Format::R8_UINT => words[0],
        _ => return None,
    };
    clear_value(format, plane, value).ok().map(|_| value)
}

pub(in crate::gpu::native_frame::images) fn plane_clear_content(plane: DsPlane, bits: u32) -> Result<Content, &'static str> {
    let value = match plane {
        DsPlane::Depth => ClearValue::Depth(bits),
        DsPlane::Stencil => ClearValue::Stencil(u8::try_from(bits).map_err(|_| name::TARGET_STENCIL)?),
    };
    Ok(Content::Clear(value))
}

pub(in crate::gpu::native_frame::images) fn record_import_clear(
    rec: &mut dyn Recorder, cmd: vk::CommandBuffer, target: Surface,
    range: vk::ImageSubresourceRange, plane: DsPlane, value: u32,
) -> Result<(), &'static str> {
    let value = clear_value(target.format, plane, value)?;
    rec.clear_depth_stencil_image(cmd, target.image, range, value);
    rec.failed().map_or(Ok(()), Err)
}

pub(in crate::gpu::native_frame::images) fn record_clear_regions(
    rec: &mut dyn Recorder, e: &mut Entry, base: u64, jobs: &[ClearRegion], pattern: Option<Held>,
) -> Result<(), &'static str> {
    crate::gpu::native_frame::issue::seam::graphics_scoped(rec, |rec| take_clear_regions(&mut Evaluation::<SealOff>::off(), rec, e, base, jobs, pattern))
}

pub(in crate::gpu::native_frame::images) fn record_clear_regions_with<D: ImageDiagnostics>(diag: &D,
    row: rdna::seal::RowKey<'static>, rec: &mut dyn Recorder, e: &mut Entry, base: u64,
    jobs: &[ClearRegion], pattern: Option<Held>,
) -> Result<(), &'static str> {
    crate::gpu::native_frame::issue::seam::graphics_scoped(rec, |rec| with_depth_evaluation(diag, row, (rec, e, base, jobs, pattern),
        |eval, (rec, e, base, jobs, pattern)| take_clear_regions(eval, rec, e, base, jobs, pattern),
        |eval, (rec, e, base, jobs, pattern)| take_clear_regions(eval, rec, e, base, jobs, pattern)))
}

#[inline(always)]
fn take_clear_regions<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    rec: &mut dyn Recorder, e: &mut Entry, base: u64, jobs: &[ClearRegion], pattern: Option<Held>,
) -> Result<(), &'static str> {
    let result = decide_clear_regions(evaluation, rec, e, base, jobs, pattern);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.clear.consume", result)
}

fn decide_clear_regions<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    rec: &mut dyn Recorder, e: &mut Entry, base: u64, jobs: &[ClearRegion], pattern: Option<Held>,
) -> Result<(), &'static str> {
    if jobs.is_empty() { return Ok(()) }
    if !rec.graphics_work_offered() {
        return rdna::decide!(P, evaluation, "image.depth.restore.clear.queue", Err(GRAPHICS_QUEUE));
    }
    let mut planned = Vec::with_capacity(jobs.len());
    for &ClearRegion { region, value } in jobs {
        let plane = region.plane;
        let clear = match clear_value(e.format, plane, value) {
            Ok(clear) => clear,
            Err(why) => return rdna::decide!(P, evaluation, "image.depth.restore.clear.value", Err(why)),
        };
        if let Some(pattern) = pattern
            && let Err(why) = rec.depth_pattern_check(e.image, subresource(region.layer), pattern, ClearEvidence::PendingUnproven)
        {
            return rdna::decide!(P, evaluation, "image.depth.restore.clear.pattern", Err(why));
        }
        let view = NativeImages::<NoDiag>::view_in(e, base, ViewKey {
            ty: vk::ImageViewType::TYPE_2D.as_raw(), format: e.format.as_raw(), aspect: aspect(plane).as_raw(),
            comps: [0; 4], levels: (region.level, 1), layers: (region.layer, 1), purpose: Purpose::Depth, min_lod: 0, slices: (0, 0),
        });
        match view {
            Ok(view) => planned.push((region, clear, view)),
            Err(why) => return rdna::decide!(P, evaluation, "image.depth.restore.clear.view", Err(why)),
        }
    }
    let d = &ctx().device;
    for (region, value, view) in planned {
        // The side batch (if the queue needs one) opens before the image is used: nothing of this region was recorded before it.
        let graphics = rec.graphics_work();
        rec.image_use(e.image, e.aspect, Use::Depth { write: true });
        let cmd = rec.graphics_utility_cmd();
        if let Some(why) = rec.failed().or_else(|| (cmd == vk::CommandBuffer::null() || !graphics).then_some(GRAPHICS_QUEUE)) {
            return rdna::decide!(P, evaluation, "image.depth.restore.clear.command", Err(why));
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
    rdna::decide!(P, evaluation, "image.depth.restore.clear.recorded", Ok(()))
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

#[cfg(test)]
fn record(rec: &mut dyn Recorder, e: &Entry, cache: &Pipelines, pattern: Held, addr: u64, jobs: &[Draws],
    scratch: Option<&UintScratch>,
) -> Result<(), &'static str> {
    take_record(&mut Evaluation::<SealOff>::off(), rec, e, cache, pattern, addr, jobs, scratch)
}

fn record_with_depth_seal<D: ImageDiagnostics>(diag: &D, row: rdna::seal::RowKey<'static>,
    rec: &mut dyn Recorder, e: &Entry, cache: &Pipelines, pattern: Held, addr: u64, jobs: &[Draws],
    scratch: Option<&UintScratch>,
) -> Result<(), &'static str> {
    crate::gpu::native_frame::issue::seam::graphics_scoped(rec, |rec| with_depth_evaluation(diag, row, (rec, e, cache, pattern, addr, jobs, scratch),
        |eval, (rec, e, cache, pattern, addr, jobs, scratch)| take_record(eval, rec, e, cache, pattern, addr, jobs, scratch),
        |eval, (rec, e, cache, pattern, addr, jobs, scratch)| take_record(eval, rec, e, cache, pattern, addr, jobs, scratch)))
}

#[inline(always)]
fn take_record<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    rec: &mut dyn Recorder, e: &Entry, cache: &Pipelines, pattern: Held, addr: u64, jobs: &[Draws],
    scratch: Option<&UintScratch>,
) -> Result<(), &'static str> {
    let result = decide_record(evaluation, rec, e, cache, pattern, addr, jobs, scratch);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.record.consume", result)
}

fn decide_record<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    rec: &mut dyn Recorder, e: &Entry, cache: &Pipelines, pattern: Held, addr: u64, jobs: &[Draws],
    scratch: Option<&UintScratch>,
) -> Result<(), &'static str> {
    let device = &ctx().device;
    let locations = LocChain::new(pattern);
    for draw in jobs {
        // The side batch (if the queue needs one) opens before anything of this draw is recorded.
        let graphics = rec.graphics_work();
        let mut job = draw.job;
        let color = (draw.output == Output::Uint16).then(|| scratch.expect("integer restore scratch was prepared"));
        let partial = job.mask.is_some_and(|mask| mask != (1 << e.samples) - 1);
        let (view, layout, load, width, height) = if let Some(scratch) = color {
            let rect = uint_rect(job.rect, pattern.1);
            // A Vulkan image copy affects all samples. Keep samples the map did
            // not replace by copying their bits into the integer attachment first.
            if partial && let Err(why) = copy_uint_depth(rec, e, scratch, job, rect, false) {
                return rdna::decide!(P, evaluation, "image.depth.restore.record.copy_in", Err(why));
            }
            rec.image_use(scratch.image, vk::ImageAspectFlags::COLOR, Use::Color);
            job.rect = rect;
            (scratch.view, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                if partial { vk::AttachmentLoadOp::LOAD } else { vk::AttachmentLoadOp::DONT_CARE }, scratch.extent.width, scratch.extent.height)
        } else {
            rec.image_use(e.image, e.aspect, Use::Depth { write: true });
            (draw.view, vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, vk::AttachmentLoadOp::LOAD, e.width, e.height)
        };
        let cmd = rec.graphics_utility_cmd();
        if let Some(why) = rec.failed().or_else(|| (cmd == vk::CommandBuffer::null() || !graphics).then_some(GRAPHICS_QUEUE)) {
            return rdna::decide!(P, evaluation, "image.depth.restore.record.command", Err(why));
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
        if let Some(scratch) = color && let Err(why) = copy_uint_depth(rec, e, scratch, draw.job, job.rect, true) {
            return rdna::decide!(P, evaluation, "image.depth.restore.record.copy_out", Err(why));
        }
        rec.depth_image_rendered(e.image, subresource(job.layer), pattern, aspect(job.plane));
    }
    rdna::decide!(P, evaluation, "image.depth.restore.record.completed", Ok(()))
}

unsafe fn push_draw(device: &ash::Device, cmd: vk::CommandBuffer, layout: vk::PipelineLayout, job: Samples, addr: u64, sample: u32, bit: u8) {
    let at = addr + job.offset;
    let pc = [at as u32, (at >> 32) as u32, job.stride, job.rect.extent.width, job.rect.extent.height,
        job.rect.offset.x as u32, job.rect.offset.y as u32, sample | (u32::from(bit) << 8)];
    let bytes = std::slice::from_raw_parts(pc.as_ptr().cast::<u8>(), std::mem::size_of_val(&pc));
    device.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::FRAGMENT, 0, bytes);
    device.cmd_draw(cmd, 3, 1, 0, 0);
}

pub(super) fn order_depth_attachments(cmd: vk::CommandBuffer) {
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
            diagnostic.what_if(|visits| { let _ = sample_offset(visits, &bytes, job, samples); });
            let real = sample_values(&bytes, job, samples);
            assert_eq!(real.is_ok(), pass);
            let limit = job.stride.checked_mul(samples).map(|n| (bytes.len() - n as usize) as u64);
            assert_eq!(wi::outcomes(&diagnostic, wi::SAMPLE_OFFSETS),
                [Outcome::ImageValues { set: wi::Set::AtMost { field: "byte_offset", max: u64::MAX, limit }, actual: Some(pass) }]);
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

    // ---- G487 carry, unit N3 (not run in the lane, G484): the merge runs the filter `carry_stencil`. ----

    /// A store with one depth image at 0x10000 that has a stencil plane at 0x50000 (made-up handles, no device).
    fn carry_stencil_fixture() -> (NativeImages, u64) {
        let spec = texture_spec(&[0x10000, 0xc0700000, 0x0005c00b, 0x90900204, 0, 0x00700000, 0, 0]).unwrap();
        let base = spec.t.base;
        let layout = spec.layout.as_ref().unwrap();
        let mut e = alias::tests::entry(base, layout.clone(), 1, 1, Made::Depth);
        e.aspect = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        e.stencil = Some((base + 0x40000, 0x10000));
        let mut store = NativeImages::new();
        store.active.surfaces.insert(base, e);
        store.stand.carry = true;
        (store, base)
    }

    /// The stencil plane is the game's memory only where no command that ran wrote its aspect: no stencil book, and every stencil row of the frame a level no
    /// command recorded (a refused or skipped writer's row is the game's own bytes). A recorded stencil write, or an earlier frame's row, keeps the plane the image's.
    #[test]
    fn carry_stencil_unwritten_follows_what_ran() {
        let (mut store, base) = carry_stencil_fixture();
        assert!(store.carry_stencil_unwritten(base), "no row at all");
        store.contents.ledger.stencil.insert((base, 0));
        assert!(store.carry_stencil_unwritten(base), "a stencil row nothing recorded is a refused or skipped writer");
        store.contents.ledger.recorded.insert((base, 0, 0));
        assert!(!store.carry_stencil_unwritten(base), "a recorded stencil write owns the plane");
        store.contents.ledger.recorded.clear();
        store.contents.stencil_levels.insert(base, 1);
        assert!(!store.carry_stencil_unwritten(base), "an earlier frame's stencil row");
        store.contents.stencil_levels.clear();
        store.contents.ledger.stencil.clear();
        assert!(store.carry_stencil_unwritten(base));
        // A base nothing is known of is unwritten too (the route then has no image to serve).
        assert!(store.carry_stencil_unwritten(base + 0x100000));
    }

    /// The plan names what it cannot give: no image, no stencil plane, a plane with no checked layout (the image holds none). Pure; nothing is recorded.
    #[test]
    fn carry_stencil_plan_names_what_it_cannot_give() {
        use crate::gpu::native_frame::issue::seam::fakes::OneRun;
        let (mut store, base) = carry_stencil_fixture();
        let arena = OneRun { base, bytes: vec![0; 0x60000], save_holes: vec![] };
        assert_eq!(store.carry_stencil_plan(&arena, base + 0x100000).err(), Some(standin::CARRY_NO_ROUTE_LAYOUT), "no image");
        assert!(store.carry_stencil_plan(&arena, base).is_err(), "the image holds no checked stencil layout");
        store.active.surfaces.get_mut(&base).unwrap().stencil = None;
        assert_eq!(store.carry_stencil_plan(&arena, base).err(), Some(standin::CARRY_NO_ROUTE_LAYOUT), "no stencil plane");
    }

    /// The route does nothing, and records nothing, for a plane that is not owed: written by a command that ran, filled by a clear of the aspect, already
    /// copied, an image with no stencil, or no image. Strict (carry off) never reaches it (`carry_upload` does nothing).
    #[test]
    fn carry_stencil_plane_leaves_written_planes_alone() {
        use crate::gpu::native_frame::issue::seam::fakes::{HoleList, NoteRecorder, OneRun};
        let (mut store, base) = carry_stencil_fixture();
        let arena = OneRun { base, bytes: vec![0; 0x60000], save_holes: vec![] };
        let mut rec = NoteRecorder::default();
        let mut holes = HoleList::default();
        {
            let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
            store.contents.ledger.stencil.insert((base, 0));
            store.contents.ledger.recorded.insert((base, 0, 0));
            assert_eq!(store.carry_stencil_plane(&mut io, base), Ok(()), "a recorded stencil write");
            store.contents.ledger.stencil.clear();
            store.contents.ledger.recorded.clear();
            store.active.surfaces.get_mut(&base).unwrap().stencil_fill = Some(0);
            assert_eq!(store.carry_stencil_plane(&mut io, base), Ok(()), "a clear of the aspect");
            let e = store.active.surfaces.get_mut(&base).unwrap();
            (e.stencil_fill, e.stencil_served) = (None, Some(5));
            assert_eq!(store.carry_stencil_plane(&mut io, base), Ok(()), "already copied");
            store.active.surfaces.get_mut(&base).unwrap().aspect = vk::ImageAspectFlags::DEPTH;
            store.active.surfaces.get_mut(&base).unwrap().stencil_served = None;
            assert_eq!(store.carry_stencil_plane(&mut io, base), Ok(()), "a depth-only image");
            assert_eq!(store.carry_stencil_plane(&mut io, base + 0x100000), Ok(()), "no image");
        }
        assert!(store.stand.notes.is_empty() && store.refills.refill.stencil.is_empty(), "nothing was served or counted");
    }
}

#[cfg(test)]
#[path = "wifimg_fiximgb.rs"]
pub(crate) mod fiximgb;

#[cfg(test)]
#[path = "wifimg_depth_witnesses.rs"]
mod witnesses;
#[cfg(test)]
pub(in crate::gpu::native_frame) use witnesses::wifimg_depth_witnesses;
