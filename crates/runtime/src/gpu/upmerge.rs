//! The upscalers' output beside the title's TAA (`gpu::upscale`, `Exec::taa_upscale`). The
//! title's TAA runs as before: its output's alpha packs per-pixel data (from the depth and
//! stencil) that later passes read, which no upscaler writes. The upscaler writes an image of its
//! own at the output's size (or the screen's, when that is smaller: `dispmode::upscale_output`),
//! and a kernel then copies its colour into the TAA's output (sampled when smaller), keeping
//! that alpha and applying the exposure the TAA applies to its input (its output is pre-exposed:
//! the first float of the TAA's own constant buffer; `rdna::kernels::rgb_merge`).

use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
use super::plainset;
use super::vk::ctx;
use ash::vk;
use parking_lot::Mutex;

const FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

struct Img {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    w: u32,
    h: u32,
}

/// An output image of another size than the current one: taken back when that size returns,
/// freed once the GPU work that may use it completed (`seq`: the batch sequence that work came
/// before, taken two flips after it was put aside, when every batch recorded with it was handed
/// over).
struct Retired {
    img: Img,
    frame: u64,
    seq: Option<u64>,
}

struct Merge {
    /// The merge's set layout, the push layout where the device offers it (`push`), else an ordinary set layout (`plainset`).
    set_layout: vk::DescriptorSetLayout,
    /// The merge-up's.
    up_set_layout: vk::DescriptorSetLayout,
    /// Whether the layouts above are push layouts (`native_frame::setpool::push_switch` when they were made).
    push: bool,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    /// The linear sampler the merge reads an output smaller than the TAA's with.
    sampler: vk::Sampler,
    /// The merge-up (`record_up`: the upscaler's output at the screen's size made ready for the
    /// title's composite drawn at that size, `gpu::upcomp`).
    up_layout: vk::PipelineLayout,
    up_pipeline: vk::Pipeline,
    target: Option<Img>,
    /// Images of other sizes. Until 2026-11-24 they were kept for good: the title's small views'
    /// TAA (the equipment menu's character preview at 640x360) changed the size every frame or
    /// two, and each change made a new image (30 MiB at 2560x1440) that was never freed: a
    /// player's 16 GB card filled in minutes (issue #4: 537 images in one session).
    retired: Vec<Retired>,
}

/// Flips after an image is put aside before the batch sequence its work came before is taken:
/// far more than a batch takes to be handed over (`FRAMES` is also stored by the display's
/// thread, and a flip need not hand the open batch over: the review of 2026-11-24 night).
const RETIRE_FLIPS: u64 = plainset::RETIRE_FLIPS;

/// Images made and freed (the status line).
pub static IMAGES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

unsafe impl Send for Merge {}

static MERGE: Mutex<Option<Merge>> = Mutex::new(None);

/// The merge's set layout bindings: the upscaler's output and the TAA's output (storage images), the exposure (storage buffer) and the
/// output sampled at each pixel's place (combined image sampler). The same on the push layout and on the ordinary one.
fn merge_bindings() -> [vk::DescriptorSetLayoutBinding<'static>; 4] {
    [0, 1, 2, 3].map(|b| {
        vk::DescriptorSetLayoutBinding::default()
            .binding(b)
            .descriptor_type(match b {
                2 => vk::DescriptorType::STORAGE_BUFFER,
                3 => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                _ => vk::DescriptorType::STORAGE_IMAGE,
            })
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
    })
}

/// The merge-up's: the upscaler's output and the TAA's output (storage images), the exposure (storage buffer).
fn merge_up_bindings() -> [vk::DescriptorSetLayoutBinding<'static>; 3] {
    [0, 1, 2].map(|b| {
        vk::DescriptorSetLayoutBinding::default()
            .binding(b)
            .descriptor_type(if b == 2 { vk::DescriptorType::STORAGE_BUFFER } else { vk::DescriptorType::STORAGE_IMAGE })
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
    })
}

/// The exposure copy's: the TAA's constant buffer (storage buffer) and the 1x1 exposure image (storage image).
fn expo_bindings() -> [vk::DescriptorSetLayoutBinding<'static>; 2] {
    [0, 1].map(|b| {
        vk::DescriptorSetLayoutBinding::default()
            .binding(b)
            .descriptor_type(if b == 0 { vk::DescriptorType::STORAGE_BUFFER } else { vk::DescriptorType::STORAGE_IMAGE })
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
    })
}

/// The mask kernel's: the title's mask (sampled image) and the mask image (storage image).
fn mask_bindings() -> [vk::DescriptorSetLayoutBinding<'static>; 2] {
    [0, 1].map(|b| {
        vk::DescriptorSetLayoutBinding::default()
            .binding(b)
            .descriptor_type(if b == 0 { vk::DescriptorType::SAMPLED_IMAGE } else { vk::DescriptorType::STORAGE_IMAGE })
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
    })
}

/// The merge's descriptor writes, one per binding of `merge_bindings` (the same on the push path and the set path).
fn merge_writes<'a>(infos: &'a [[vk::DescriptorImageInfo; 1]; 3], ebuf: &'a [vk::DescriptorBufferInfo; 1]) -> [vk::WriteDescriptorSet<'a>; 4] {
    [
        vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&infos[0]),
        vk::WriteDescriptorSet::default().dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&infos[1]),
        vk::WriteDescriptorSet::default().dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(ebuf),
        vk::WriteDescriptorSet::default().dst_binding(3).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&infos[2]),
    ]
}

/// The merge-up's, one per binding of `merge_up_bindings`.
fn merge_up_writes<'a>(infos: &'a [[vk::DescriptorImageInfo; 1]; 2], ebuf: &'a [vk::DescriptorBufferInfo; 1]) -> [vk::WriteDescriptorSet<'a>; 3] {
    [
        vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&infos[0]),
        vk::WriteDescriptorSet::default().dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&infos[1]),
        vk::WriteDescriptorSet::default().dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(ebuf),
    ]
}

/// The exposure copy's, one per binding of `expo_bindings`.
fn expo_writes<'a>(ebuf: &'a [vk::DescriptorBufferInfo; 1], info: &'a [vk::DescriptorImageInfo; 1]) -> [vk::WriteDescriptorSet<'a>; 2] {
    [
        vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(ebuf),
        vk::WriteDescriptorSet::default().dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(info),
    ]
}

/// The mask kernel's, one per binding of `mask_bindings`.
fn mask_writes(infos: &[[vk::DescriptorImageInfo; 1]; 2]) -> [vk::WriteDescriptorSet<'_>; 2] {
    [
        vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&infos[0]),
        vk::WriteDescriptorSet::default().dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&infos[1]),
    ]
}

unsafe fn new_merge() -> Result<Merge, String> {
    let c = ctx();
    let d = &c.device;
    unsafe {
        let push = super::native_frame::setpool::push_switch();
        let bindings = merge_bindings();
        let dsl = d
            .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(plainset::layout_flags(push)).bindings(&bindings), None)
            .map_err(|e| format!("merge set layout: {e}"))?;
        let pcr = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: rdna::kernels::RGB_MERGE_PC_BYTES }];
        let dsls = [dsl];
        let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls).push_constant_ranges(&pcr), None).map_err(|e| format!("merge layout: {e}"))?;
        let code = rdna::kernels::rgb_merge();
        let module = d.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Upmerge).map_err(|e| format!("merge module: {e}"))?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let pipeline = d.work_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None, Site::Upmerge).map_err(|(_, e)| format!("merge pipeline: {e}"))?[0];
        d.destroy_shader_module(module, None);
        let sci = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .max_lod(0.0);
        let sampler = d.create_sampler(&sci, None).map_err(|e| format!("merge sampler: {e}"))?;
        let up_bindings = merge_up_bindings();
        let up_dsl = d
            .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(plainset::layout_flags(push)).bindings(&up_bindings), None)
            .map_err(|e| format!("merge-up set layout: {e}"))?;
        let up_dsls = [up_dsl];
        let up_pcr = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 16 }];
        let up_layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&up_dsls).push_constant_ranges(&up_pcr), None).map_err(|e| format!("merge-up layout: {e}"))?;
        let up_code = rdna::kernels::rgb_merge_up();
        let up_module = d.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&up_code), None, Site::Upmerge).map_err(|e| format!("merge-up module: {e}"))?;
        let up_stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(up_module).name(c"main");
        let up_pipeline = d
            .work_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(up_stage).layout(up_layout)], None, Site::Upmerge)
            .map_err(|(_, e)| format!("merge-up pipeline: {e}"))?[0];
        d.destroy_shader_module(up_module, None);
        Ok(Merge { set_layout: dsl, up_set_layout: up_dsl, push, layout, pipeline, sampler, up_layout, up_pipeline, target: None, retired: Vec::new() })
    }
}

unsafe fn image(w: u32, h: u32) -> Result<Img, String> {
    let c = ctx();
    unsafe {
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(FORMAT)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED);
        let image = c.device.create_image(&ici, None).map_err(|e| e.to_string())?;
        let memory = match c.alloc(c.device.get_image_memory_requirements(image), vk::MemoryPropertyFlags::DEVICE_LOCAL) {
            Ok(m) => m,
            Err(e) => {
                c.device.destroy_image(image, None);
                return Err(e);
            }
        };
        c.device.bind_image_memory(image, memory, 0).map_err(|e| e.to_string())?;
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let view = c.device.create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(FORMAT).subresource_range(range), None).map_err(|e| e.to_string())?;
        Ok(Img { image, memory, view, w, h })
    }
}

/// Sets a helper's descriptors in `cb` (set 0 of `layout`, made from `set_layout`): pushed where the device offers the push layout
/// (`push`; vkCmdPushDescriptorSetKHR, as the records did), else written into an ordinary set (`plainset::bind`). false: no set could
/// be given, nothing was recorded (the helper leaves its output as it was: the TAA's own).
unsafe fn bind(cb: vk::CommandBuffer, layout: vk::PipelineLayout, set_layout: vk::DescriptorSetLayout, push: bool, writes: &[vk::WriteDescriptorSet<'_>]) -> bool {
    let c = ctx();
    let pushed = |w: &[vk::WriteDescriptorSet<'_>]| unsafe { c.push_desc.cmd_push_descriptor_set(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, w) };
    match unsafe { plainset::bind(cb, layout, set_layout, push, writes, pushed) } {
        Ok(()) => true,
        Err(e) => {
            static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                crate::warn!("upscaler: no descriptor set for a kernel: {e} (its output stays as it was)");
            }
            false
        }
    }
}

/// The status line of the upscaler's output images (none when no upscaler ran).
pub fn status_line() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let made = IMAGES[0].load(Relaxed);
    if made == 0 {
        return String::new();
    }
    format!(
        "    upscaler output images: {made} made, {} freed; the title's TAA runs of smaller views than the scene's left to it: {}\n",
        IMAGES[1].load(Relaxed),
        super::upscale::SMALL_VIEWS.load(Relaxed)
    )
}

/// Frees `img` (its GPU work completed).
unsafe fn destroy(img: Img) {
    let c = ctx();
    unsafe {
        c.device.destroy_image_view(img.view, None);
        c.device.destroy_image(img.image, None);
        c.device.free_memory(img.memory, None);
    }
    IMAGES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The upscaler's output image at `w`x`h` (made, or taken back from the images of other sizes;
/// GENERAL layout once `record` ran).
pub fn target(w: u32, h: u32) -> Result<super::upscale::Tex, String> {
    let mut g = MERGE.lock();
    if g.is_none() {
        *g = Some(unsafe { new_merge() }?);
    }
    let m = g.as_mut().unwrap();
    // Images put aside: the batch sequence their work comes before, two flips on; freed once
    // that completed.
    let frame = super::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
    let done = super::exec::completed_seq();
    let mut keep = Vec::with_capacity(m.retired.len());
    for mut r in m.retired.drain(..) {
        if r.seq.is_none() && frame >= r.frame + RETIRE_FLIPS {
            r.seq = Some(super::exec::next_seq());
        }
        if r.seq.is_some_and(|s| done >= s) && (r.img.w, r.img.h) != (w, h) {
            unsafe { destroy(r.img) };
        } else {
            keep.push(r);
        }
    }
    m.retired = keep;
    if m.target.as_ref().is_none_or(|t| (t.w, t.h) != (w, h)) {
        let img = match m.retired.iter().position(|r| (r.img.w, r.img.h) == (w, h)) {
            Some(i) => m.retired.swap_remove(i).img,
            None => {
                let img = unsafe { image(w, h) }?;
                IMAGES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                crate::info!("upscaler: output image {w}x{h} made");
                img
            }
        };
        if let Some(old) = m.target.replace(img) {
            m.retired.push(Retired { img: old, frame, seq: None });
        }
    }
    let t = m.target.as_ref().unwrap();
    Ok(super::upscale::Tex {
        image: t.image,
        view: t.view,
        range: vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 },
        format: FORMAT,
        size: (w, h),
        usage: vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
        layout: vk::ImageLayout::GENERAL,
    })
}

/// The upscaler's output image when it is the current one at `w`x`h` (made by `target`).
pub fn current_view(w: u32, h: u32) -> Option<vk::ImageView> {
    MERGE.lock().as_ref().and_then(|m| m.target.as_ref().filter(|t| (t.w, t.h) == (w, h)).map(|t| t.view))
}

/// The output image's first use in a frame: GENERAL layout from UNDEFINED (its contents are the
/// upscaler's each frame).
pub fn begin(cb: vk::CommandBuffer, image: vk::Image) {
    let c = ctx();
    let b = vk::ImageMemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::empty())
        .dst_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::SHADER_READ)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::GENERAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 });
    // (Also orders the title's TAA dispatch, recorded just before, ahead of what follows.)
    let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
    unsafe { c.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[mb], &[], &[b]) };
}

/// Records into `cb` the merge of the upscaler's output (`src_view`, `sw`x`sh`, the image `target`
/// gave for this TAA: by the time a deferred recording replays this, another size may be the
/// current one) into the TAA's (`out_view`, a storage view of it, `w`x`h`; `exposure` the TAA's
/// constant buffer as it binds it), with barriers before and after. An output smaller than the
/// TAA's (the screen's size) is sampled at each pixel's place.
#[allow(clippy::too_many_arguments)]
pub fn record(cb: vk::CommandBuffer, src_view: vk::ImageView, sw: u32, sh: u32, out_view: vk::ImageView, w: u32, h: u32, exposure: vk::DescriptorBufferInfo) {
    let c = ctx();
    // (The upscaler's evaluation, recorded just before, failed: the TAA's output stays.)
    if !super::upscale::last_eval_ok() {
        return;
    }
    let g = MERGE.lock();
    let Some(m) = g.as_ref() else { return };
    let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
    unsafe {
        c.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[mb], &[], &[]);
        c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, m.pipeline);
        let infos = [
            [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: src_view, image_layout: vk::ImageLayout::GENERAL }],
            [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: out_view, image_layout: vk::ImageLayout::GENERAL }],
            [vk::DescriptorImageInfo { sampler: m.sampler, image_view: src_view, image_layout: vk::ImageLayout::GENERAL }],
        ];
        let ebuf = [exposure];
        let writes = merge_writes(&infos, &ebuf);
        if !bind(cb, m.layout, m.set_layout, m.push, &writes) {
            return;
        }
        let pc = [w, h, sw, sh];
        c.device.cmd_push_constants(cb, m.layout, vk::ShaderStageFlags::COMPUTE, 0, std::slice::from_raw_parts(pc.as_ptr().cast::<u8>(), 16));
        let local = rdna::kernels::RGB_MERGE_LOCAL;
        c.device.cmd_dispatch(cb, w.div_ceil(local), h.div_ceil(local), 1);
        c.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[mb], &[], &[]);
    }
}

/// Records into `cb` the merge-up (`rdna::kernels::rgb_merge_up`): in the upscaler's output
/// (`io_view`, `ow`x`oh`, the screen's size) the colour times the TAA's exposure and the alpha of
/// the TAA output's pixel under each one (`taa_view`, `rw`x`rh`), for the title's composite drawn
/// at the screen's size (`gpu::upcomp`); the TAA's output is left as the title's TAA made it.
#[allow(clippy::too_many_arguments)]
pub fn record_up(cb: vk::CommandBuffer, io_view: vk::ImageView, ow: u32, oh: u32, taa_view: vk::ImageView, rw: u32, rh: u32, exposure: vk::DescriptorBufferInfo) {
    let c = ctx();
    if !super::upscale::last_eval_ok() {
        return;
    }
    let g = MERGE.lock();
    let Some(m) = g.as_ref() else { return };
    let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
    unsafe {
        c.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[mb], &[], &[]);
        c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, m.up_pipeline);
        let infos = [
            [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: io_view, image_layout: vk::ImageLayout::GENERAL }],
            [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: taa_view, image_layout: vk::ImageLayout::GENERAL }],
        ];
        let ebuf = [exposure];
        let writes = merge_up_writes(&infos, &ebuf);
        if !bind(cb, m.up_layout, m.up_set_layout, m.push, &writes) {
            return;
        }
        let pc = [ow, oh, rw, rh];
        c.device.cmd_push_constants(cb, m.up_layout, vk::ShaderStageFlags::COMPUTE, 0, std::slice::from_raw_parts(pc.as_ptr().cast::<u8>(), 16));
        let local = rdna::kernels::RGB_MERGE_LOCAL;
        c.device.cmd_dispatch(cb, ow.div_ceil(local), oh.div_ceil(local), 1);
        c.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[mb], &[], &[]);
    }
}

// ---------------------------------------------------------------------------
// The game's exposure for the upscalers: the first float of the TAA's constant buffer (the exposure
// the TAA applies to its input) copied each frame into a 1x1 R32F image, which the upscalers read
// as their exposure input (DLSS: Streamline's exposure buffer, auto exposure off; FSR: its exposure
// resource; XeSS: its exposure scale texture), so that all three see exposed values as the title's
// TAA does. Four bytes of memory, one single-thread dispatch a frame.

const EXPO_FORMAT: vk::Format = vk::Format::R32_SFLOAT;
const EXPO_USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(vk::ImageUsageFlags::STORAGE.as_raw() | vk::ImageUsageFlags::SAMPLED.as_raw() | vk::ImageUsageFlags::TRANSFER_SRC.as_raw());

struct Expo {
    set_layout: vk::DescriptorSetLayout,
    push: bool,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    image: vk::Image,
    view: vk::ImageView,
}

unsafe impl Send for Expo {}

/// (A failed creation is kept: not tried again each frame, which would leak what it made and
/// compile the pipeline once a frame.)
static EXPO: Mutex<Option<Result<Expo, String>>> = Mutex::new(None);

unsafe fn new_expo() -> Result<Expo, String> {
    let c = ctx();
    let d = &c.device;
    unsafe {
        let push = super::native_frame::setpool::push_switch();
        let bindings = expo_bindings();
        let dsl = d
            .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(plainset::layout_flags(push)).bindings(&bindings), None)
            .map_err(|e| format!("exposure set layout: {e}"))?;
        let dsls = [dsl];
        let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls), None).map_err(|e| format!("exposure layout: {e}"))?;
        let code = rdna::kernels::exposure_copy();
        let module = d.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Upmerge).map_err(|e| format!("exposure module: {e}"))?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let pipeline = d.work_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None, Site::Upmerge).map_err(|(_, e)| format!("exposure pipeline: {e}"))?[0];
        d.destroy_shader_module(module, None);
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(EXPO_FORMAT)
            .extent(vk::Extent3D { width: 1, height: 1, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(EXPO_USAGE);
        let image = d.create_image(&ici, None).map_err(|e| e.to_string())?;
        let memory = c.alloc(d.get_image_memory_requirements(image), vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        d.bind_image_memory(image, memory, 0).map_err(|e| e.to_string())?;
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let view = d.create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(EXPO_FORMAT).subresource_range(range), None).map_err(|e| e.to_string())?;
        Ok(Expo { set_layout: dsl, push, layout, pipeline, image, view })
    }
}

/// The 1x1 exposure image (made at the first call; GENERAL layout once `record_exposure` ran).
pub fn exposure_tex() -> Result<super::upscale::Tex, String> {
    let mut g = EXPO.lock();
    let e = g.get_or_insert_with(|| unsafe { new_expo() }).as_ref().map_err(|e| e.clone())?;
    Ok(super::upscale::Tex {
        image: e.image,
        view: e.view,
        range: vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 },
        format: EXPO_FORMAT,
        size: (1, 1),
        usage: EXPO_USAGE,
        layout: vk::ImageLayout::GENERAL,
    })
}

/// Records into `cb` the copy of the first float of `exposure` (the TAA's constant buffer as it
/// binds it) into the exposure image (`exposure_tex`), ordered after the TAA's dispatch and before
/// what follows.
pub fn record_exposure(cb: vk::CommandBuffer, exposure: vk::DescriptorBufferInfo) {
    let c = ctx();
    let g = EXPO.lock();
    let Some(Ok(e)) = g.as_ref() else { return };
    let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
    let b = vk::ImageMemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::empty())
        .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::GENERAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(e.image)
        .subresource_range(range);
    let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
    unsafe {
        c.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[mb], &[], &[b]);
        c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, e.pipeline);
        let ebuf = [exposure];
        let info = [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: e.view, image_layout: vk::ImageLayout::GENERAL }];
        let writes = expo_writes(&ebuf, &info);
        if !bind(cb, e.layout, e.set_layout, e.push, &writes) {
            return;
        }
        c.device.cmd_dispatch(cb, 1, 1, 1);
        c.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[mb], &[], &[]);
    }
}

// ---------------------------------------------------------------------------
// The particle / transparency mask for the upscalers: the title's TAA mask (its resource 8:
// RGBA8, B = particle coverage, R = sparks; written only by the particle draws, which leave depth
// and motion vectors to what is behind) turned each frame by `rdna::kernels::upscale_mask` into an
// R8 image at the render size, which the upscalers take as their hint (DLSS: bias current colour;
// FSR: reactive; XeSS: responsive mask). One 8x8-group dispatch a frame; one R8 image (8.3 MB at
// 4K), remade when the render size changes (the old one put aside as the output image's).

const MASK_FORMAT: vk::Format = vk::Format::R8_UNORM;
const MASK_USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(vk::ImageUsageFlags::STORAGE.as_raw() | vk::ImageUsageFlags::SAMPLED.as_raw() | vk::ImageUsageFlags::TRANSFER_SRC.as_raw());

struct MaskRetired {
    img: Img,
    frame: u64,
    seq: Option<u64>,
}

struct Mask {
    set_layout: vk::DescriptorSetLayout,
    push: bool,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    img: Option<Img>,
    retired: Vec<MaskRetired>,
}

unsafe impl Send for Mask {}

/// (A failed creation is kept: not tried again each frame.)
static MASK: Mutex<Option<Result<Mask, String>>> = Mutex::new(None);

unsafe fn new_mask() -> Result<Mask, String> {
    let c = ctx();
    let d = &c.device;
    unsafe {
        let push = super::native_frame::setpool::push_switch();
        let bindings = mask_bindings();
        let dsl = d
            .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(plainset::layout_flags(push)).bindings(&bindings), None)
            .map_err(|e| format!("mask set layout: {e}"))?;
        let pcr = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: rdna::kernels::UPSCALE_MASK_PC_BYTES }];
        let dsls = [dsl];
        let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls).push_constant_ranges(&pcr), None).map_err(|e| format!("mask layout: {e}"))?;
        let code = rdna::kernels::upscale_mask();
        let module = d.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Upmerge).map_err(|e| format!("mask module: {e}"))?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let pipeline = d.work_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None, Site::Upmerge).map_err(|(_, e)| format!("mask pipeline: {e}"))?[0];
        d.destroy_shader_module(module, None);
        Ok(Mask { set_layout: dsl, push, layout, pipeline, img: None, retired: Vec::new() })
    }
}

unsafe fn mask_image(w: u32, h: u32) -> Result<Img, String> {
    let c = ctx();
    unsafe {
        let ici = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(MASK_FORMAT)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(MASK_USAGE);
        let image = c.device.create_image(&ici, None).map_err(|e| e.to_string())?;
        let memory = match c.alloc(c.device.get_image_memory_requirements(image), vk::MemoryPropertyFlags::DEVICE_LOCAL) {
            Ok(m) => m,
            Err(e) => {
                c.device.destroy_image(image, None);
                return Err(e);
            }
        };
        c.device.bind_image_memory(image, memory, 0).map_err(|e| e.to_string())?;
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let view = c.device.create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(MASK_FORMAT).subresource_range(range), None).map_err(|e| e.to_string())?;
        Ok(Img { image, memory, view, w, h })
    }
}

/// The mask image at `w`x`h` (made, or taken back from the ones put aside; GENERAL layout once
/// `record_mask` ran). An image of another size is put aside, freed once the GPU work that may
/// use it completed (as the output image's: see `Retired`).
pub fn mask_tex(w: u32, h: u32) -> Result<super::upscale::Tex, String> {
    let mut g = MASK.lock();
    let m = g.get_or_insert_with(|| unsafe { new_mask() }).as_mut().map_err(|e| e.clone())?;
    let frame = super::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
    let done = super::exec::completed_seq();
    let mut keep = Vec::with_capacity(m.retired.len());
    for mut r in m.retired.drain(..) {
        if r.seq.is_none() && frame >= r.frame + RETIRE_FLIPS {
            r.seq = Some(super::exec::next_seq());
        }
        if r.seq.is_some_and(|s| done >= s) && (r.img.w, r.img.h) != (w, h) {
            unsafe { destroy_mask(r.img) };
        } else {
            keep.push(r);
        }
    }
    m.retired = keep;
    if m.img.as_ref().is_none_or(|t| (t.w, t.h) != (w, h)) {
        let img = match m.retired.iter().position(|r| (r.img.w, r.img.h) == (w, h)) {
            Some(i) => m.retired.swap_remove(i).img,
            None => {
                let img = unsafe { mask_image(w, h) }?;
                crate::info!("upscaler: mask image {w}x{h} made");
                img
            }
        };
        if let Some(old) = m.img.replace(img) {
            m.retired.push(MaskRetired { img: old, frame, seq: None });
        }
    }
    let t = m.img.as_ref().unwrap();
    Ok(super::upscale::Tex {
        image: t.image,
        view: t.view,
        range: vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 },
        format: MASK_FORMAT,
        size: (w, h),
        usage: MASK_USAGE,
        layout: vk::ImageLayout::GENERAL,
    })
}

/// Frees a mask image (its GPU work completed).
unsafe fn destroy_mask(img: Img) {
    let c = ctx();
    unsafe {
        c.device.destroy_image_view(img.view, None);
        c.device.destroy_image(img.image, None);
        c.device.free_memory(img.memory, None);
    }
}

/// Records into `cb` the mask kernel: the title's mask (`src_view`, sampled, `w`x`h`) into `dst`
/// (the image `mask_tex` gave: by the time a deferred recording replays this, another size may be
/// the current one) as `min(cap, max(B, R) * gain)`, with barriers before and after (as
/// `record_exposure`; the old layout is UNDEFINED: every texel is written each frame).
pub fn record_mask(cb: vk::CommandBuffer, src_view: vk::ImageView, dst: &super::upscale::Tex, w: u32, h: u32, gain: f32, cap: f32) {
    let c = ctx();
    let g = MASK.lock();
    let Some(Ok(m)) = g.as_ref() else { return };
    let b = vk::ImageMemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::empty())
        .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::GENERAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(dst.image)
        .subresource_range(dst.range);
    let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
    unsafe {
        c.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[mb], &[], &[b]);
        c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, m.pipeline);
        let infos = [
            [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: src_view, image_layout: vk::ImageLayout::GENERAL }],
            [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: dst.view, image_layout: vk::ImageLayout::GENERAL }],
        ];
        let writes = mask_writes(&infos);
        if !bind(cb, m.layout, m.set_layout, m.push, &writes) {
            return;
        }
        let pc = [w, h, gain.to_bits(), cap.to_bits()];
        c.device.cmd_push_constants(cb, m.layout, vk::ShaderStageFlags::COMPUTE, 0, std::slice::from_raw_parts(pc.as_ptr().cast::<u8>(), 16));
        let local = rdna::kernels::RGB_MERGE_LOCAL;
        c.device.cmd_dispatch(cb, w.div_ceil(local), h.div_ceil(local), 1);
        c.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[mb], &[], &[]);
    }
}

#[cfg(test)]
#[path = "upmerge_tests.rs"]
mod upmerge_tests;
