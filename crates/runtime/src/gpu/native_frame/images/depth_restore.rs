//! Restore distinct saved DB samples through ordinary Vulkan attachment operations.

use super::*;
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

#[derive(Clone, Copy, Debug)]
struct Offer {
    sample_rate: bool,
    stencil_export: bool,
    address: bool,
    signed_zero: bool,
    denorm: bool,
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
    let layout = unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push), None) }
        .map_err(|_| PIPELINE)?;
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
    for format in [vk::Format::D16_UNORM, vk::Format::D32_SFLOAT, vk::Format::D32_SFLOAT_S8_UINT] {
        for plane in [DsPlane::Depth, DsPlane::Stencil] {
            let Ok(output) = offer.output(format, plane) else { continue };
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
                    let counts = msaaimg::sample_counts(format, msaaimg::usage_ms(true, false, false),
                        msaaimg::create_flags(true, false, custom));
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
    Ok(Pipelines { offer, layout, pipes })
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
    let ds = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(depth).depth_write_enable(depth).depth_compare_op(vk::CompareOp::ALWAYS)
        .stencil_test_enable(!depth).front(stencil_state()).back(stencil_state());
    let mut dynamic = vec![vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    if key.custom { dynamic.push(vk::DynamicState::SAMPLE_LOCATIONS_EXT) }
    if key.output == Output::StencilBit {
        dynamic.extend([vk::DynamicState::STENCIL_WRITE_MASK, vk::DynamicState::STENCIL_REFERENCE]);
    }
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
    let blend = vk::PipelineColorBlendStateCreateInfo::default();
    let mut attachments = if depth {
        vk::PipelineRenderingCreateInfo::default().depth_attachment_format(key.format)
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
/// A matching native image or a single-sample buffer can preserve raw bits
/// by copying. Vulkan maintenance8 also specifies a cross-aspect bit copy
/// with R16_UINT, but the multisample round trip did not preserve code 1
/// during verification. Keep interior codes on the named refusal here.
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

pub(super) fn check_sample_region(e: &Entry, plane: DsPlane, bytes: &[u8]) -> Result<(), &'static str> {
    let offer = PIPELINES.get().ok_or(PIPELINE)?.as_ref().map_err(|&why| why)?.offer;
    validate_values(offer.output(e.format, plane)?, offer, bytes)
}

/// Logical upload data for a full layer, or a clipped sparse unit rectangle.
#[derive(Clone, Copy)]
pub(super) struct Samples {
    pub plane: DsPlane,
    pub layer: u32,
    pub rect: vk::Rect2D,
    pub offset: u64,
    pub stride: u32,
    /// None writes every sample. A subset uses the prewarmed one-bit masks.
    pub mask: Option<u32>,
}

#[derive(Clone, Copy)]
pub(super) struct ClearRegion {
    pub region: Rectangle,
    pub value: u32,
}

struct Draws {
    job: Samples,
    view: vk::ImageView,
    output: Output,
    pipes: Vec<(u32, vk::Pipeline)>,
}

struct DeviceSource {
    src: BufRef,
    words: Vec<[u32; 28]>,
    draw: Draws,
}

fn rect(width: u32, height: u32) -> vk::Rect2D {
    vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width, height } }
}

fn draws(e: &mut Entry, base: u64, job: Samples, cache: &Pipelines, values: Option<&[u8]>) -> Result<Draws, &'static str> {
    let output = cache.offer.output(e.format, job.plane)?;
    match values {
        Some(bytes) => validate_values(output, cache.offer, bytes)?,
        None if output == Output::Depth16 => return Err(PRECISION),
        None if output == Output::Depth32 => return Err(IMAGE_REFILL_DEPTH_RANGE),
        None => {}
    }
    let all = (1 << e.samples) - 1;
    let mask = job.mask.unwrap_or(all);
    if mask == 0 || mask & !all != 0 { return Err(name::IMAGE_MSAA_SAMPLES) }
    let sample_rate = cache.offer.sample_rate && mask == all;
    let pipes = samples_for(sample_rate, e.samples).filter(|&i| mask & (1 << i) != 0).map(|sample| {
        let key = Key { format: e.format, samples: e.samples, output, custom: e.locations, sample_rate, sample_mask: mask_for(sample_rate, e.samples, sample) };
        cache.pipes.get(&key).copied().map(|p| (sample, p)).ok_or(PIPELINE)
    }).collect::<Result<_, _>>()?;
    let view = NativeImages::view_in(e, base, ViewKey {
        ty: vk::ImageViewType::TYPE_2D.as_raw(), format: e.format.as_raw(), aspect: aspect(job.plane).as_raw(),
        comps: [0; 4], levels: (0, 1), layers: (job.layer, 1), purpose: Purpose::Depth, min_lod: 0,
    })?;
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

impl NativeImages {
    /// Make each aspect independently. Missing bytes in one aspect never
    /// overwrite the independently restored aspect or the grown image's prefix.
    pub(super) fn restore_saved_depth(&mut self, io: &mut Io<'_>, p: &Plan, e: &mut Entry) {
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
        let mut metadata = MetadataCache::default();
        let guard = || {
            if !io.rec.graphics_queue() { return Err(GRAPHICS_QUEUE) }
            let cache = PIPELINES.get().ok_or(PIPELINE)?.as_ref().map_err(|&why| why)?;
            let pattern = selected_pattern(e, io.rec, self.depth_pattern.map(|(pattern, _)| pattern))?;
            Ok((cache, pattern))
        };
        match guard() {
            Ok((cache, pattern)) => {
                for which in [DsPlane::Depth, DsPlane::Stencil] {
                    if !e.aspect.contains(aspect(which)) { continue }
                    let plane = p.depth_layout.ok_or(which.layout_error()).and_then(|d| d.plane(which));
                    let layout = plane.and_then(|plane| plane.raw_msaa_layout(which));
                    for layer in p.skip_layers..p.layers {
                        let result = (|| {
                            let plane = plane?;
                            let layout = layout.as_ref().map_err(|&why| why)?;
                            let ms = layout.msaa.as_deref().ok_or(which.layout_error())?;
                            let range = plane.layer_range(layer).ok_or(which.layout_error())?;
                            io.rec.depth_pattern_check(e.image, subresource(layer), pattern, ClearEvidence::PendingUnproven)?;
                            if !plane.is_plain() {
                                let full = rect(p.width, p.height);
                                let regions = self.htile_regions(io.arena, &mut metadata, plane, e.format, which,
                                    (p.width, p.height), p.samples, layer, full)?;
                                if regions.as_slice() != [(full, TileSource::Expanded)] {
                                    let mut complete = true;
                                    let mut raw = None;
                                    for (clip, source) in regions {
                                        let region = Rectangle { plane: which, layer, level: 0, rect: clip };
                                        let next = match source {
                                            TileSource::Expanded => {
                                                let raw = raw.get_or_insert_with(|| {
                                                    self.raw_source_check(io.arena, range)?;
                                                    let len = usize::try_from(range.len).map_err(|_| which.layout_error())?;
                                                    let mut bytes = Vec::new();
                                                    bytes.try_reserve_exact(len).map_err(|_| name::IMAGE_UPLOAD)?;
                                                    bytes.resize(len, 0);
                                                    io.arena.read(range, &mut bytes)?;
                                                    Ok(bytes)
                                                });
                                                raw.as_ref().map_err(|&e| e).and_then(|data| {
                                                    let start = buffers.len();
                                                    let drawn = stage_rectangle(layout, plane.range().base, range.base, data,
                                                        region, p.samples, &mut buffers).and_then(|job| {
                                                            draws(e, p.base, job, cache, Some(&buffers[job.offset as usize..]))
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
                            let stride = u32::try_from(msaaimg::plane_stride(ms.width, ms.height, ms.elem_log2)).map_err(|_| which.layout_error())?;
                            let size = stride.checked_mul(p.samples).ok_or(which.layout_error())?;
                            if io.arena.gpu_written(range) {
                                // Unknown depth codes need an exact source and route.
                                // All possible raw stencil bytes are exact in the stencil pipeline.
                                let job = Samples {
                                    plane: which, layer, rect: rect(p.width, p.height), offset: device_bytes, stride, mask: None,
                                };
                                let draw = draws(e, p.base, job, cache, None)?;
                                let src = self.device_source(io.arena, p.base, range)?;
                                let words = (0..p.samples).map(|sample| ms.plane_words(sample, layer, 0, layout.slice_size))
                                    .collect::<Option<Vec<_>>>().ok_or(which.layout_error())?;
                                let end = device_bytes.checked_add(u64::from(size)).ok_or(name::IMAGE_UPLOAD)?;
                                device_sources.push(DeviceSource { src, words, draw });
                                device_bytes = end;
                                return Ok(None);
                            }
                            self.raw_source_check(io.arena, range)?;
                            let byte_len = usize::try_from(range.len).map_err(|_| which.layout_error())?;
                            let mut bytes = Vec::new();
                            bytes.try_reserve_exact(byte_len).map_err(|_| name::IMAGE_UPLOAD)?;
                            bytes.resize(byte_len, 0);
                            io.arena.read(range, &mut bytes)?;
                            let start = buffers.len();
                            let mut regions = Vec::new();
                            upload::detile_slice_msaa(ms, &bytes, layer, &mut buffers, &mut regions);
                            let data = &buffers[regions[0].buffer_offset as usize..];
                            let job = Samples { plane: which, layer, rect: rect(p.width, p.height), offset: regions[0].buffer_offset, stride, mask: None };
                            let result = draws(e, p.base, job, cache, Some(data));
                            if result.is_err() { buffers.truncate(start) }
                            result.map(Some)
                        })();
                        match result {
                            Ok(Some(job)) => jobs.push(job),
                            Ok(None) => {}
                            Err(why) => { names.insert(why); }
                        }
                    }
                }
                let full = jobs.len();
                jobs.extend(mixed_jobs);
                let cpu_result = if !jobs.is_empty() {
                    match self.msaa_stage(&buffers).and_then(|addr| {
                        record(io.rec, e, cache, pattern, addr, &jobs)
                    }) {
                        Ok(()) => {
                            written.extend(jobs[..full].iter().map(|d| (d.job.layer, aspect(d.job.plane))));
                            Ok(())
                        }
                        Err(why) => Err(why),
                    }
                } else { Ok(()) };
                if !device_sources.is_empty() {
                    match self.restore_device_sources(io.rec, e, cache, pattern, device_sources, device_bytes) {
                        Ok(layers) => written.extend(layers),
                        Err(why) => { names.insert(why); }
                    }
                }
                let clear_result = record_clear_regions(io.rec, e, p.base, &clears, Some(pattern));
                match cpu_result.and(clear_result) {
                    Ok(()) => written.extend(mixed_complete),
                    Err(why) => { names.insert(why); }
                }
            }
            Err(why) => { names.insert(why); }
        }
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

    pub(super) fn raw_source_check(&self, arena: &dyn Arena, range: GuestRange) -> Result<(), &'static str> {
        let end = range.base + range.len;
        if self.ledger.homes.has_skipped_writer(range.base, end) || self.voided.overlaps(range.base, end) {
            return Err(hole::READ_BEFORE_WRITE);
        }
        if arena.gpu_written(range) || arena.gpu_image_dirty(range)
            || self.session_written_ranges.overlaps(range.base, end)
        {
            return Err(name::IMAGE_MSAA_DEPTH);
        }
        if arena.non_resident(range) || arena.save_hole(range).is_some() {
            return Err(name::IMAGE_MSAA_DEPTH);
        }
        Ok(())
    }

    fn device_source(&self, arena: &dyn Arena, base: u64, r: GuestRange) -> Result<BufRef, &'static str> {
        let end = r.base + r.len;
        if self.voided.overlaps(r.base, end) || self.ledger.homes.has_skipped_writer(r.base, end)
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
        if !c.queue_family_properties[c.queue_family as usize].queue_flags.contains(vk::QueueFlags::COMPUTE) {
            return Err(name::IMAGE_GPU_WRITTEN_RANGE);
        }
        let (buffer, memory, addr) = c.device_buffer_addressed(bytes, vk::BufferUsageFlags::STORAGE_BUFFER)
            .map_err(|_| name::IMAGE_UPLOAD)?;
        self.hold(memstat::Kind::Upload, buffer, memory, bytes);
        let dst = BufRef { buffer, offset: 0, len: bytes };
        let mut detile = Vec::new();
        let mut draws = Vec::new();
        for source in sources {
            rec.buffer_use(source.src, Use::Read);
            let src = c.buffer_address(source.src.buffer).checked_add(source.src.offset).ok_or(name::IMAGE_GPU_WRITTEN_RANGE)?;
            let job = source.draw.job;
            for (s, words) in source.words.into_iter().enumerate() {
                detile.push(gpudetile::Job { src, dst: addr + job.offset + s as u64 * u64::from(job.stride), words });
            }
            draws.push(source.draw);
        }
        rec.buffer_use(dst, Use::Write);
        let cmd = rec.cmd();
        if let Some(why) = rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(name::IMAGE_GPU_WRITTEN_RANGE)) {
            return Err(why);
        }
        gpudetile::record(cmd, &detile)?;
        rec.buffer_use(dst, Use::Read);
        record(rec, e, cache, pattern, addr, &draws)?;
        Ok(draws.iter().map(|d| (d.job.layer, aspect(d.job.plane))).collect())
    }

    pub(super) fn restore_samples_to_held(&mut self, io: &mut Io<'_>, base: u64, bytes: &[u8], jobs: &[Samples]) -> Result<(), &'static str> {
        if jobs.is_empty() { return Ok(()) }
        if !io.rec.graphics_queue() { return Err(GRAPHICS_QUEUE) }
        let cache = PIPELINES.get().ok_or(PIPELINE)?.as_ref().map_err(|&n| n)?;
        let e = self.surfaces.get_mut(&base).ok_or(name::IMAGE_MSAA_DEPTH)?;
        let pattern = selected_pattern(e, io.rec, None)?;
        let mut planned = Vec::with_capacity(jobs.len());
        for &job in jobs {
            io.rec.depth_pattern_check(e.image, subresource(job.layer), pattern, ClearEvidence::PendingUnproven)?;
            let lo = usize::try_from(job.offset).map_err(|_| name::IMAGE_UPLOAD)?;
            let len = job.stride.checked_mul(e.samples).ok_or(name::IMAGE_UPLOAD)? as usize;
            let values = bytes.get(lo..lo.checked_add(len).ok_or(name::IMAGE_UPLOAD)?).ok_or(name::IMAGE_UPLOAD)?;
            planned.push(draws(e, base, job, cache, Some(values))?);
        }
        let addr = self.msaa_stage(bytes)?;
        let e = self.surfaces.get(&base).ok_or(name::IMAGE_MSAA_DEPTH)?;
        record(io.rec, e, cache, pattern, addr, &planned)
    }

    pub(super) fn clear_regions_to_held(&mut self, io: &mut Io<'_>, base: u64, jobs: &[ClearRegion]) -> Result<(), &'static str> {
        if jobs.is_empty() { return Ok(()) }
        let e = self.surfaces.get_mut(&base).ok_or(name::IMAGE_MSAA_DEPTH)?;
        let pattern = (e.samples > 1).then(|| selected_pattern(e, io.rec, None)).transpose()?;
        record_clear_regions(io.rec, e, base, jobs, pattern)
    }
}

pub(super) fn record_clear_regions(
    rec: &mut dyn Recorder, e: &mut Entry, base: u64, jobs: &[ClearRegion], pattern: Option<Held>,
) -> Result<(), &'static str> {
    if jobs.is_empty() { return Ok(()) }
    if !rec.graphics_queue() { return Err(GRAPHICS_QUEUE) }
    let mut planned = Vec::with_capacity(jobs.len());
    for &ClearRegion { region, value } in jobs {
        let plane = region.plane;
        let clear = match plane {
            DsPlane::Depth => {
                let depth = f32::from_bits(value);
                if !((0.0..=1.0).contains(&depth)) || depth.is_subnormal() || value == (-0.0f32).to_bits() {
                    return Err(IMAGE_REFILL_DEPTH_RANGE);
                }
                if e.format == vk::Format::D16_UNORM && !matches!(depth, 0.0 | 1.0) { return Err(PRECISION) }
                vk::ClearDepthStencilValue { depth, stencil: 0 }
            }
            DsPlane::Stencil if value <= 255 => vk::ClearDepthStencilValue { depth: 0.0, stencil: value },
            DsPlane::Stencil => return Err(name::TARGET_STENCIL),
        };
        if let Some(pattern) = pattern {
            rec.depth_pattern_check(e.image, subresource(region.layer), pattern, ClearEvidence::PendingUnproven)?;
        }
        let view = NativeImages::view_in(e, base, ViewKey {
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
fn record(rec: &mut dyn Recorder, e: &Entry, cache: &Pipelines, pattern: Held, addr: u64, jobs: &[Draws]) -> Result<(), &'static str> {
    let device = &ctx().device;
    let locations = LocChain::new(pattern);
    let viewport = [vk::Viewport::default().width(e.width as f32).height(e.height as f32).min_depth(0.0).max_depth(1.0)];
    for draw in jobs {
        let job = draw.job;
        rec.image_use(e.image, e.aspect, Use::Depth { write: true });
        let cmd = rec.graphics_utility_cmd();
        if let Some(why) = rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(GRAPHICS_QUEUE)) {
            return Err(why);
        }
        // Ordered attachment use can elide a same-layout transition. A
        // new instance's LOAD still needs visibility of the prior STORE.
        order_depth_attachments(cmd);
        let scissor = [job.rect];
        let attachment = vk::RenderingAttachmentInfo::default().image_view(draw.view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE);
        let info = vk::RenderingInfo::default().render_area(job.rect).layer_count(1);
        let info = if job.plane == DsPlane::Depth { info.depth_attachment(&attachment) } else { info.stencil_attachment(&attachment) };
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
    fn depthslice8_d16_float_export_admits_only_exact_endpoints() {
        let offer = Offer::enabled(&crate::gpu::offer::Report::default(), true);
        for code in 0..=u16::MAX {
            let bytes = code.to_le_bytes();
            assert_eq!(validate_values(Output::Depth16, offer, &bytes),
                if matches!(code, 0 | u16::MAX) { Ok(()) } else { Err(PRECISION) });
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
