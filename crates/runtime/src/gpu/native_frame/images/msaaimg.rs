//! Multisampled images: a multisampled T# (types 14 and 15) or colour or depth target is a Vulkan image of the same sample count, given the
//! guest bytes through `MsaaLayout` (one plane per sample) and giving them back, where the device offers it.
//!
//! What the rules rest on (each quoted where it is used):
//! - RDNA2 ISA, the image resource: "base level: ... For MSAA, this should be set to 0"; "last level: ... For MSAA, holds log2(number of
//!   samples)"; "max mip: ... For MSAA, holds the number of samples"; type 14 is 2d-msaa, 15 2d-msaa-array. The ISA's MAX_MIP line does not say
//!   whether "the number of samples" is the count or its log2; the AMD drivers that write the descriptor do (`samples_of_tsharp`).
//! - Vulkan, `VkImageCreateInfo`: `samples` is a count the format supports with the usage and flags (`vkGetPhysicalDeviceImageFormatProperties`
//!   `sampleCounts`), and an image of more than one sample is `TYPE_2D`, one mip level, `OPTIMAL` tiling. A sample count the device does not
//!   report makes no image: `image_msaa_samples_unsupported` (the device's report, never a card name).
//! - Vulkan, `vkCmdCopyBufferToImage` and `vkCmdCopyImageToBuffer`: the image must have a sample count of `VK_SAMPLE_COUNT_1_BIT`. So the fragments
//!   of a multisampled image are moved by the engine's own kernels (`rdna::kernels::msaa_image_store` and `msaa_image_load`): `OpImageWrite` and
//!   `OpImageRead` with the `Sample` operand on a storage image (`shaderStorageImageMultisample`, Vulkan VUID-VkImageCreateInfo-usage-00968 asks
//!   that feature for a storage image of more than one sample). Without the feature a colour surface's contents cannot be moved:
//!   `image_msaa_storage_unsupported`. A depth format is no storage-image format: `image_msaa_depth_contents_unserved`.
//! - The bytes are moved, never converted: the kernels bind the image through a view of the unsigned integer format of the element's size
//!   (R8, R16, R32, R32G32 or R32G32B32A32 UINT), a view format of the same size class (`VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT`; the storage use is
//!   asked with `VK_IMAGE_CREATE_EXTENDED_USAGE_BIT`, so it need not be a use of the image's own format).
//!
//! Cost, per surface: one `vkGetPhysicalDeviceImageFormatProperties` the first time a (format, usage, flags) is asked (cached); a surface's first
//! contents are one CPU detile per layer (`MsaaLayout::detile_slice_into`, as a single-sample upload's) and one dispatch per layer over every fragment;
//! a sync back is one dispatch per layer and, per sample plane, one `tile_native` dispatch. Nothing runs per draw or per frame for a surface the frame
//! does not read or write.

#[cfg(test)]
use crate::gpu::native_frame::issue::allwhy::what_if::wifrange::descriptor_branch;
use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::hostlife::vk_lost;
use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
use rdna::seal::{Evaluation, EvaluationPolicy, Off as SealOff};
use std::sync::{Mutex, OnceLock};

/// What the device reports for one image shape: the sample counts of `vkGetPhysicalDeviceImageFormatProperties` (empty when the call fails: the shape
/// is not offered at all) and whether `shaderStorageImageMultisample` is enabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct MsaaReport {
    pub counts: vk::SampleCountFlags,
    pub storage: bool,
}

/// The `VkSampleCountFlagBits` of a fragment count the layout models (2, 4 or 8).
pub(in crate::gpu::native_frame::images) fn count_flag(samples: u32) -> Option<vk::SampleCountFlags> {
    match samples {
        2 => Some(vk::SampleCountFlags::TYPE_2),
        4 => Some(vk::SampleCountFlags::TYPE_4),
        8 => Some(vk::SampleCountFlags::TYPE_8),
        _ => None,
    }
}

/// The sample count of a multisampled T# from its view fields: BASE_LEVEL 0, LAST_LEVEL the log2 of 2, 4 or 8, and MAX_MIP the same log2.
///
/// LAST_LEVEL is the RDNA2 ISA's ("For MSAA, holds log2(number of samples)"). MAX_MIP is "the number of samples" in the ISA, which does not say
/// count or log2; the open AMD drivers write the descriptor and say: Mesa radeonsi `si_make_texture_descriptor` and radv
/// `gfx10_make_texture_descriptor` (Mesa 22.3.6, `src/gallium/drivers/radeonsi/si_state.c` and `src/amd/vulkan/radv_image.c`) set
/// `BASE_LEVEL(samples > 1 ? 0 : first_level)`, `LAST_LEVEL(samples > 1 ? util_logbase2(samples) : last_level)` and, for gfx10, `MAX_MIP(samples > 1
/// ? util_logbase2(samples) : levels - 1)` (`S_00A014_MAX_MIP` before gfx11, `S_00A004_MAX_MIP` from it). So MAX_MIP is the log2 and equals
/// LAST_LEVEL (best evidence, G391); 0, the count and any other value stay `texture_msaa_range_unmodeled`. Any other field is the same refusal.
pub fn samples_of_tsharp(base_level: u32, last_level: u32, max_mip: u32) -> Result<u32, &'static str> {
    let fields = check_tsharp_sample_fields(base_level, last_level, max_mip, |_| Err(name::TEXTURE_MSAA_RANGE));
    #[cfg(test)]
    descriptor_branch!(ImageSamples, fields.is_ok());
    fields?;
    Ok(1u32 << last_level)
}

fn check_tsharp_sample_fields(base_level: u32, last_level: u32, max_mip: u32, mut refuse: impl FnMut(&'static str) -> Result<(), &'static str>) -> Result<(), &'static str> {
    if base_level != 0 { refuse("BASE_LEVEL")?; }
    if !(1..=3).contains(&last_level) { refuse("LAST_LEVEL")?; }
    if max_mip != last_level { refuse("MAX_MIP differs from LAST_LEVEL")?; }
    Ok(())
}

/// The multisample fields of a T# in the native order (`samples_of_tsharp` stops at the first field it refuses): the first refused field
/// is the stop of the texture decode's `stop` unless an earlier rule made it; every later one is a research line.
pub(in crate::gpu::native_frame::images) fn observe_tsharp_sample_fields(base_level: u32, last_level: u32, max_mip: u32,
    stop: &mut crate::gpu::native_frame::issue::allwhy::NativeStop, evidence: &mut crate::gpu::native_frame::issue::allwhy::Evidence) {
    let _ = check_tsharp_sample_fields(base_level, last_level, max_mip, |field| {
        stop.refuse(evidence, name::TEXTURE_MSAA_RANGE, Some(field.to_owned()));
        Ok(())
    });
}

/// The decision for one multisampled image: the sample count flag to make it with, and whether its contents can be moved at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct Offer {
    pub flag: vk::SampleCountFlags,
    /// Ok when the guest bytes can be put in the image and read back; else the name of why not.
    pub contents: Result<(), &'static str>,
}

/// What the device offers for a surface of `samples` fragments: its report lists the count, or the surface is `image_msaa_samples_unsupported`
/// (an unmodeled count, 1 or 16, is the same refusal: no `MsaaLayout` and no image of it). The contents are served only for a colour image on a device
/// that enables `shaderStorageImageMultisample`.
pub(in crate::gpu::native_frame::images) fn offer(samples: u32, depth: bool, r: &MsaaReport) -> Result<Offer, &'static str> {
    take_sample_offer(&mut Evaluation::<SealOff>::off(), samples, depth, r)
}

#[inline(always)]
pub(in crate::gpu::native_frame::images) fn take_sample_offer<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    samples: u32, depth: bool, report: &MsaaReport,
) -> Result<Offer, &'static str> {
    let result = decide_sample_offer(evaluation, samples, depth, report);
    rdna::consume_decision!(P, evaluation, "image.seal.create.sample.offer.consume", result)
}

#[inline(always)]
fn decide_sample_offer<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>,
    samples: u32, depth: bool, r: &MsaaReport,
) -> Result<Offer, &'static str> {
    let Some(flag) = count_flag(samples).filter(|f| r.counts.contains(*f)) else {
        return rdna::decide!(P, evaluation, "image.seal.create.sample.offer.refused", Err(name::IMAGE_MSAA_SAMPLES));
    };
    let contents = if depth {
        Err(name::IMAGE_MSAA_DEPTH)
    } else if !r.storage {
        Err(name::IMAGE_MSAA_STORAGE)
    } else {
        Ok(())
    };
    rdna::decide!(P, evaluation, "image.seal.create.sample.offer.offered", Ok(Offer { flag, contents }))
}

/// The unsigned integer format of the same texel size, through which a fragment's bytes are moved as they are.
pub(in crate::gpu::native_frame::images) fn uint_format(texel_bytes: u32) -> Option<vk::Format> {
    match texel_bytes {
        1 => Some(vk::Format::R8_UINT),
        2 => Some(vk::Format::R16_UINT),
        4 => Some(vk::Format::R32_UINT),
        8 => Some(vk::Format::R32G32_UINT),
        16 => Some(vk::Format::R32G32B32A32_UINT),
        _ => None,
    }
}

/// The usage of a multisampled image: sampled, copied (`vkCmdCopyImage` between two images of one sample count), a target, and a storage image
/// where the contents are served. `color_attachment` is the format's `COLOR_ATTACHMENT` feature.
pub(in crate::gpu::native_frame::images) fn usage_ms(depth: bool, color_attachment: bool, storage: bool) -> vk::ImageUsageFlags {
    let mut u = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
    if depth {
        return u | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    }
    if color_attachment {
        u |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
    }
    if storage {
        u |= vk::ImageUsageFlags::STORAGE;
    }
    u
}

/// The creation flags of a multisampled image: a colour image whose contents are served is viewed as the unsigned integer format of its size
/// (`MUTABLE_FORMAT`) with a storage use the view's format supports (`EXTENDED_USAGE`).
///
/// A depth image that is rendered under sample locations of the game's own (or the standard table set as custom ones, `msaa::locations_to_set`) is made
/// with `SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_BIT_EXT` (VK_EXT_sample_locations: "VK_IMAGE_CREATE_SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_BIT_EXT specifies that
/// an image with a depth or depth/stencil format can be used with custom sample locations when used as a depth/stencil attachment"), asked only then.
pub(in crate::gpu::native_frame::images) fn create_flags(depth: bool, storage: bool, locations: bool) -> vk::ImageCreateFlags {
    if depth {
        if locations { vk::ImageCreateFlags::SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_EXT } else { vk::ImageCreateFlags::empty() }
    } else if !storage {
        vk::ImageCreateFlags::empty()
    } else {
        vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE
    }
}

/// Bytes between two sample planes in the staging a kernel reads or writes: a plane's tight bytes, a multiple of 16.
pub(in crate::gpu::native_frame::images) fn plane_stride(width: u32, height: u32, elem_log2: u32) -> u64 {
    (u64::from(width) * u64::from(height) << elem_log2).next_multiple_of(16)
}

/// The sample counts the device reports for the image shape `(format, usage, flags)`, asked once and kept: those of
/// `vkGetPhysicalDeviceImageFormatProperties` for a 2D optimal-tiling image; a failed call is no counts.
type SampleCounts = Mutex<std::collections::HashMap<(i32, u32, u32), vk::SampleCountFlags>>;
static SAMPLE_COUNTS: OnceLock<SampleCounts> = OnceLock::new();

pub(in crate::gpu::native_frame::images) fn sample_counts(format: vk::Format, usage: vk::ImageUsageFlags, flags: vk::ImageCreateFlags) -> vk::SampleCountFlags {
    let c = ctx();
    let mut seen = SAMPLE_COUNTS.get_or_init(Default::default).lock().unwrap();
    *seen.entry((format.as_raw(), usage.as_raw(), flags.as_raw())).or_insert_with(|| {
        unsafe { c.instance.get_physical_device_image_format_properties(c.pdev, format, vk::ImageType::TYPE_2D, vk::ImageTiling::OPTIMAL, usage, flags).map_err(vk_lost("vkGetPhysicalDeviceImageFormatProperties")) }.map_or(vk::SampleCountFlags::empty(), |f| f.sample_counts)
    })
}

pub(in crate::gpu::native_frame::images) fn observed_sample_counts(format: vk::Format, usage: vk::ImageUsageFlags, flags: vk::ImageCreateFlags) -> Option<vk::SampleCountFlags> {
    SAMPLE_COUNTS.get()?.lock().unwrap().get(&(format.as_raw(), usage.as_raw(), flags.as_raw())).copied()
}

/// How a multisampled image is made: its usage and creation flags, and what the device offers for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct Shape {
    pub usage: vk::ImageUsageFlags,
    pub flags: vk::ImageCreateFlags,
    pub offer: Offer,
    /// The image is made for the attachment route (`msaaroute`): a colour attachment use and `MUTABLE_FORMAT`, no storage use.
    pub attach: bool,
}

/// The shape of a multisampled image of `samples` fragments, from what the device reports. The storage use (the contents) is tried first where the
/// device enables `shaderStorageImageMultisample` and the format has an integer view of its size; a device that lists the count only without it makes
/// the image without it, and its contents are `image_msaa_storage_unsupported`. `counts(usage, flags)` is the device's list for a shape.
pub(in crate::gpu::native_frame::images) fn shape(samples: u32, depth: bool, locations: bool, color_attachment: bool, storage_feature: bool, uint_view: bool, counts: impl Fn(vk::ImageUsageFlags, vk::ImageCreateFlags) -> vk::SampleCountFlags) -> Result<Shape, &'static str> {
    shape_with_offer(samples, depth, locations, color_attachment, storage_feature, uint_view, false, counts, offer)
}

/// [`shape`] for a device that may offer the attachment route (`attachment_route`: `msaaroute::attachment_offered`): a colour image whose storage shape the
/// device does not list is tried as an attachment image next (`MUTABLE_FORMAT`, a colour attachment use, no storage use), and only then plain. A device that
/// lists the storage shape keeps today's shape exactly.
pub(in crate::gpu::native_frame::images) fn shape_routed(samples: u32, depth: bool, locations: bool, color_attachment: bool, storage_feature: bool, uint_view: bool, attachment_route: bool, counts: impl Fn(vk::ImageUsageFlags, vk::ImageCreateFlags) -> vk::SampleCountFlags) -> Result<Shape, &'static str> {
    shape_with_offer(samples, depth, locations, color_attachment, storage_feature, uint_view, attachment_route, counts, offer)
}

#[inline(always)]
pub(in crate::gpu::native_frame::images) fn shape_with_offer(samples: u32, depth: bool, locations: bool,
    color_attachment: bool, storage_feature: bool, uint_view: bool, attachment_route: bool,
    counts: impl Fn(vk::ImageUsageFlags, vk::ImageCreateFlags) -> vk::SampleCountFlags,
    offered: impl Fn(u32, bool, &MsaaReport) -> Result<Offer, &'static str>,
) -> Result<Shape, &'static str> {
    // The shapes tried in order: storage use, attachment route (a colour attachment use and the mutable format, `msaaroute`), plain.
    #[derive(Clone, Copy, PartialEq)]
    enum Try { Storage, Attach, Plain }
    let mut tries: Vec<Try> = Vec::with_capacity(3);
    if !depth && storage_feature && uint_view {
        tries.push(Try::Storage);
    }
    if !depth && attachment_route && uint_view && color_attachment {
        tries.push(Try::Attach);
    }
    tries.push(Try::Plain);
    let mut why = name::IMAGE_MSAA_SAMPLES;
    for t in tries {
        let storage = t == Try::Storage;
        let attach = t == Try::Attach;
        let (usage, flags) = if attach {
            (usage_ms(false, true, false), vk::ImageCreateFlags::MUTABLE_FORMAT)
        } else {
            (usage_ms(depth, color_attachment, storage), create_flags(depth, storage, locations))
        };
        // `storage` of the report: the shape has a way to move the contents (a storage use, or the attachment route).
        match offered(samples, depth, &MsaaReport { counts: counts(usage, flags), storage: (storage && storage_feature) || attach }) {
            Ok(offer) => return Ok(Shape { usage, flags, offer, attach }),
            // The device lists the count for the shape without the locations flag only: the named fallback, a refusal of the draw.
            Err(_) if depth && locations => why = name::IMAGE_DEPTH_LOCATIONS,
            Err(e) => why = e,
        }
    }
    Err(why)
}

/// What a guest-bytes sync of a multisampled image needs from the device (`NativeImages::layer_verdict`): the refusal, if any.
pub(in crate::gpu::native_frame::images) fn sync_refusal(samples: u32, depth: bool, storage: bool) -> Option<&'static str> {
    if samples <= 1 {
        None
    } else if depth {
        Some(name::IMAGE_MSAA_DEPTH)
    } else if !storage {
        Some(name::IMAGE_MSAA_STORAGE)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------------------------
// The kernels' pipelines and their recording
// ---------------------------------------------------------------------------------------------

struct Pipe {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
}

/// One dispatch: the fragments of array layer `layer` of the image view (`view`, the unsigned integer view of the whole array) and the planes at `addr`.
#[derive(Clone, Copy, Debug)]
pub(in crate::gpu::native_frame::images) struct Job {
    pub view: vk::ImageView,
    pub addr: u64,
    pub width: u32,
    pub height: u32,
    pub frags: u32,
    pub elem_log2: u32,
    pub layer: u32,
    pub stride: u64,
}

impl Job {
    /// The kernel's push constants (`rdna::kernels::msaa_image_store`).
    pub fn push_constants(&self) -> [u32; 16] {
        let mut pc = [0u32; 16];
        pc[0] = self.addr as u32;
        pc[1] = (self.addr >> 32) as u32;
        pc[2] = self.width;
        pc[3] = self.height;
        pc[4] = self.frags;
        pc[5] = self.elem_log2;
        pc[6] = self.layer;
        pc[7] = self.stride as u32;
        pc[8] = self.count();
        pc
    }

    /// Fragments in the dispatch.
    pub fn count(&self) -> u32 {
        self.frags * self.width * self.height
    }
}

fn pipe_of(load: bool) -> Result<&'static Pipe, &'static str> {
    static STORE: OnceLock<Result<Pipe, String>> = OnceLock::new();
    static LOAD: OnceLock<Result<Pipe, String>> = OnceLock::new();
    (if load { &LOAD } else { &STORE })
        .get_or_init(|| {
            let c = ctx();
            if !c.device_addresses || !c.storage_image_multisample {
                return Err("no buffer device addresses or no multisampled storage images".to_string());
            }
            unsafe {
                let binding = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)];
                let set = c.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR).bindings(&binding), None).map_err(vk_lost("vkCreateDescriptorSetLayout")).map_err(|e| format!("msaa image set layout: {e}"))?;
                let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 4 * rdna::kernels::MSAA_IMAGE_PC_WORDS as u32 }];
                let sets = [set];
                let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&ranges), None).map_err(vk_lost("vkCreatePipelineLayout")).map_err(|e| format!("msaa image layout: {e}"))?;
                let code = if load { rdna::kernels::msaa_image_load() } else { rdna::kernels::msaa_image_store() };
                let module = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Exec).map_err(|e| format!("msaa image module: {e}"))?;
                let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
                let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
                // The engine's own fixed pipeline, made once, as the device detiler's.
                let pipeline = c.device.work_compute_pipelines(vk::PipelineCache::null(), &[ci], None, Site::Exec).map_err(|(_, e)| format!("msaa image pipeline: {e}"));
                c.device.destroy_shader_module(module, None);
                Ok(Pipe { pipeline: pipeline?[0], layout })
            }
        })
        .as_ref()
        .map_err(|e| {
            crate::warn!("native_frame: the multisampled image {} kernel is unavailable: {e}", if load { "load" } else { "store" });
            name::IMAGE_MSAA_STORAGE
        })
}

/// The sample gather's pipeline ([`rdna::kernels::msaa_sample_gather`]): made once. It needs multisampled storage images and nothing else of the store and load kernels
/// (no buffer address); a device without the feature is `image_msaa_storage_unsupported`.
fn gather_pipe() -> Result<&'static Pipe, &'static str> {
    static GATHER: OnceLock<Result<Pipe, String>> = OnceLock::new();
    GATHER.get_or_init(|| make_gather_pipe(false)).as_ref().map_err(|e| {
        crate::warn!("native_frame: the multisampled sample gather kernel is unavailable: {e}");
        name::IMAGE_MSAA_STORAGE
    })
}

/// The masked sample gather's pipeline ([`rdna::kernels::msaa_sample_gather_masked`]): the gather's, plus a read only storage buffer (binding 1) for the region mask. The same device gate
/// (`shaderStorageImageMultisample`); a storage buffer needs no feature.
fn masked_gather_pipe() -> Result<&'static Pipe, &'static str> {
    static GATHER: OnceLock<Result<Pipe, String>> = OnceLock::new();
    GATHER.get_or_init(|| make_gather_pipe(true)).as_ref().map_err(|e| {
        crate::warn!("native_frame: the masked multisampled sample gather kernel is unavailable: {e}");
        name::IMAGE_MSAA_STORAGE
    })
}

fn make_gather_pipe(masked: bool) -> Result<Pipe, String> {
    let c = ctx();
    if !c.storage_image_multisample {
        return Err("no multisampled storage images".to_string());
    }
    unsafe {
        let mut binding = vec![vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)];
        if masked {
            binding.push(vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE));
        }
        let set = c.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR).bindings(&binding), None).map_err(vk_lost("vkCreateDescriptorSetLayout")).map_err(|e| format!("msaa gather set layout: {e}"))?;
        let words = if masked { rdna::kernels::MSAA_GATHER_MASKED_PC_WORDS } else { rdna::kernels::MSAA_GATHER_PC_WORDS };
        let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 4 * words as u32 }];
        let sets = [set];
        let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&ranges), None).map_err(vk_lost("vkCreatePipelineLayout")).map_err(|e| format!("msaa gather layout: {e}"))?;
        let code = if masked { rdna::kernels::msaa_sample_gather_masked() } else { rdna::kernels::msaa_sample_gather() };
        let module = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Exec).map_err(|e| format!("msaa gather module: {e}"))?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
        let pipeline = c.device.work_compute_pipelines(vk::PipelineCache::null(), &[ci], None, Site::Exec).map_err(|(_, e)| format!("msaa gather pipeline: {e}"));
        c.device.destroy_shader_module(module, None);
        Ok(Pipe { pipeline: pipeline?[0], layout })
    }
}

/// A gather over this many rectangles or fewer is one dispatch for each rectangle ([`record_gather`]); a gather over more is the region form (one masked dispatch for each layer it reaches,
/// [`MaskedJob`]). Thousands of dispatches with a barrier between each is the cost the region form removes.
pub(in crate::gpu::native_frame::images) const GATHER_RECT_DISPATCHES: usize = 4096;

/// One gather dispatch: the pixels `(x + i * step, y + j * step)`, `i < width`, `j < height`, of array layer `layer` of the image view (`view`, the unsigned
/// integer view of the whole array), `frags` samples a pixel, each logical sample given the physical sample its nibble of `map` names
/// (`metaclear::SampleMap::nibbles`). `step` 1 is a plain rectangle; 2 is one lane of the 2 by 2 pixel quads an FMASK dword stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct GatherJob {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub layer: u32,
    pub frags: u32,
    pub map: u32,
    pub step: u32,
}

impl GatherJob {
    /// The kernel's push constants (`rdna::kernels::msaa_sample_gather`).
    pub fn push_constants(&self) -> [u32; 9] {
        [self.x, self.y, self.width, self.height, self.layer, self.frags, self.map, self.count(), self.step]
    }

    /// Pixels (invocations) in the dispatch.
    pub fn count(&self) -> u32 {
        self.width * self.height
    }
}

/// Whether the sample gather can run on this device (multisampled storage images, the pipeline).
pub(in crate::gpu::native_frame::images) fn gather_available() -> bool {
    gather_pipe().is_ok()
}

/// The region form of a gather: the dispatch of `job` (its bounding rectangle) over the cells of `mask`, the engine's own list of the cells the CPU decided from addrlib's tables
/// (`samplemap::region_jobs_of`). `cell_w_log2`, `cell_h_log2` are the log2 of the cell's size in pixels, `cols` the cells in a row of the picture, bit `cell_y * cols + cell_x` the cell
/// `(pixel_x >> cell_w_log2, pixel_y >> cell_h_log2)`; `buffer` is the device buffer made for `mask` ([`NativeImages::gather_mask_buffer`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct MaskedJob {
    pub job: GatherJob,
    pub cell_w_log2: u32,
    pub cell_h_log2: u32,
    pub cols: u32,
    pub mask: Vec<u32>,
    pub buffer: vk::Buffer,
}

impl MaskedJob {
    /// The masked kernel's push constants: the gather's nine, then the cell grid (`rdna::kernels::msaa_sample_gather_masked`).
    pub fn push_constants(&self) -> [u32; 12] {
        let p = self.job.push_constants();
        [p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], self.cell_w_log2, self.cell_h_log2, self.cols]
    }
}

/// One step of a gather's recording, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum GatherStep {
    Rect(GatherJob),
    Masked(MaskedJob),
}

/// Records the gathers of `steps` into `cb` over the multisampled image's storage view `view` (in `GENERAL`, the caller's `image_use` of `Use::Write`): a
/// global barrier before and one after, one dispatch a step, as [`record`]'s. Cost: no work for no steps; per rectangle step one push constant block and one dispatch of one invocation a
/// pixel of the rectangle (the descriptor is pushed once for the run of them), each reading and writing every sample of its pixel; per masked step the mask's upload (`vkCmdUpdateBuffer`, at most
/// 65536 bytes a call, Vulkan spec), one barrier from that transfer to the shader read, one descriptor push and one dispatch of one invocation a pixel of the bounding rectangle, the invocations
/// outside the mask returning at once.
pub(in crate::gpu::native_frame::images) fn record_gather(cb: vk::CommandBuffer, view: vk::ImageView, steps: &[GatherStep]) -> Result<(), &'static str> {
    if steps.is_empty() {
        return Ok(());
    }
    let plain = steps.iter().any(|s| matches!(s, GatherStep::Rect(_))).then(gather_pipe).transpose()?;
    let masked = steps.iter().any(|s| matches!(s, GatherStep::Masked(_))).then(masked_gather_pipe).transpose()?;
    let c = ctx();
    let before = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)];
    let between = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)];
    // Vulkan Synchronization: a transfer write (`vkCmdUpdateBuffer`) is made visible to a storage buffer read by a barrier from the transfer stage to the compute stage.
    let uploaded = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)];
    let after = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    unsafe {
        c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&before));
        // Which pipeline (and so which descriptor set layout) is bound: a plain step binds and pushes once for the run of plain steps.
        let mut bound_plain = false;
        let info = [vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL)];
        for (i, step) in steps.iter().enumerate() {
            // A step may read pixels an earlier step of the list wrote (the same pixel gathered twice is a gather of a gather): the order is the list's.
            match step {
                GatherStep::Rect(j) => {
                    let pipe = plain.expect("a plain pipeline for a rectangle step");
                    if i > 0 {
                        c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&between));
                    }
                    if !bound_plain {
                        c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                        let write = [vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&info)];
                        c.push_descriptors(cb, vk::PipelineBindPoint::COMPUTE, pipe.layout, 0, &write);
                        bound_plain = true;
                    }
                    let bytes: Vec<u8> = j.push_constants().iter().flat_map(|w| w.to_le_bytes()).collect();
                    c.device.cmd_push_constants(cb, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
                    dispatch_pixels(cb, u64::from(j.count()));
                }
                GatherStep::Masked(m) => {
                    let pipe = masked.expect("a masked pipeline for a masked step");
                    // Upload the mask (the bytes of `m.mask`, at most 65536 a call), then make it visible to the shader, then wait for what the step before wrote.
                    let bytes: Vec<u8> = m.mask.iter().flat_map(|w| w.to_le_bytes()).collect();
                    for (n, part) in bytes.chunks(65536).enumerate() {
                        c.device.cmd_update_buffer(cb, m.buffer, (n * 65536) as u64, part);
                    }
                    let both = [uploaded[0], between[0]];
                    c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(if i > 0 { &both[..] } else { &both[..1] }));
                    c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                    let buffer_info = [vk::DescriptorBufferInfo::default().buffer(m.buffer).offset(0).range(vk::WHOLE_SIZE)];
                    let write = [
                        vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&info),
                        vk::WriteDescriptorSet::default().dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buffer_info),
                    ];
                    c.push_descriptors(cb, vk::PipelineBindPoint::COMPUTE, pipe.layout, 0, &write);
                    bound_plain = false;
                    let bytes: Vec<u8> = m.push_constants().iter().flat_map(|w| w.to_le_bytes()).collect();
                    c.device.cmd_push_constants(cb, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
                    dispatch_pixels(cb, u64::from(m.job.count()));
                }
            }
        }
        c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&after));
    }
    Ok(())
}

/// One dispatch of `n` invocations in groups of the kernels' local size, `MSAA_IMAGE_ROW` invocations a row of groups.
unsafe fn dispatch_pixels(cb: vk::CommandBuffer, n: u64) {
    let gx = n.div_ceil(u64::from(rdna::kernels::MSAA_IMAGE_LOCAL_SIZE)).clamp(1, 65535) as u32;
    let gy = n.div_ceil(u64::from(rdna::kernels::MSAA_IMAGE_ROW)).max(1) as u32;
    unsafe { ctx().device.cmd_dispatch(cb, gx, gy, 1) };
}

/// Whether the engine's multisampled image kernels can run on this device (buffer addresses, multisampled storage images, the two pipelines).
pub(in crate::gpu::native_frame::images) fn available() -> bool {
    pipe_of(false).is_ok() && pipe_of(true).is_ok() && guest_available(Dir::Store) && guest_available(Dir::Load)
}

/// Records the dispatches of `jobs` into `cb`: the image (its views in `GENERAL`, the caller's `image_use` of `Use::Write`) written from the planes
/// (`load` false) or the planes written from the image (`load` true). One global barrier before, one after, as `gpudetile::record`'s.
pub(in crate::gpu::native_frame::images) fn record(cb: vk::CommandBuffer, jobs: &[Job], load: bool) -> Result<(), &'static str> {
    if jobs.is_empty() {
        return Ok(());
    }
    let pipe = pipe_of(load)?;
    let c = ctx();
    let before = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)];
    let after = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    unsafe {
        c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&before));
        c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
        for j in jobs {
            let info = [vk::DescriptorImageInfo::default().image_view(j.view).image_layout(vk::ImageLayout::GENERAL)];
            let write = [vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&info)];
            c.push_descriptors(cb, vk::PipelineBindPoint::COMPUTE, pipe.layout, 0, &write);
            let bytes: Vec<u8> = j.push_constants().iter().flat_map(|w| w.to_le_bytes()).collect();
            c.device.cmd_push_constants(cb, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
            let n = u64::from(j.count());
            let gx = n.div_ceil(u64::from(rdna::kernels::MSAA_IMAGE_LOCAL_SIZE)).clamp(1, 65535) as u32;
            let gy = n.div_ceil(u64::from(rdna::kernels::MSAA_IMAGE_ROW)).max(1) as u32;
            c.device.cmd_dispatch(cb, gx, gy, 1);
        }
        c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&after));
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// The fused guest kernels (ALIAS-12K): the guest's swizzled bytes and a sample of the image in one pass
// ---------------------------------------------------------------------------------------------

/// Which way a fused guest dispatch moves the bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::gpu::native_frame::images) enum Dir {
    /// Guest bytes into the image (`msaa_guest_store`, a storage image).
    Store,
    /// The image into the guest bytes (`msaa_guest_load`, a storage image).
    Load,
    /// The image into the guest bytes through a sampled image (`msaa_guest_fetch`): an image made without a storage use.
    Fetch,
}

/// One fused dispatch: sample `sample` of array layer `layer` of the image view (`view`), against the guest layer whose byte 0 is at `addr` on the
/// device, over the layer's bytes `[lo, hi)` of `words` (`MsaaLayout::plane_words` of that sample, layer and interval).
#[derive(Clone, Copy, Debug)]
pub(in crate::gpu::native_frame::images) struct GuestJob {
    pub view: vk::ImageView,
    pub addr: u64,
    pub words: [u32; 28],
    pub layer: u32,
    pub sample: u32,
}

impl GuestJob {
    /// The kernel's push constants (`rdna::kernels::msaa_guest_store`): the address, the layout's 28 words, the layer, the sample.
    pub fn push_constants(&self) -> [u32; 32] {
        let mut pc = [0u32; 32];
        pc[0] = self.addr as u32;
        pc[1] = (self.addr >> 32) as u32;
        pc[2..30].copy_from_slice(&self.words);
        pc[30] = self.layer;
        pc[31] = self.sample;
        pc
    }

    /// The groups of the dispatch: the plane in 8 by 8 elements.
    pub fn groups(&self) -> (u32, u32) {
        (self.words[1].div_ceil(rdna::kernels::MSAA_GUEST_LOCAL[0]), self.words[2].div_ceil(rdna::kernels::MSAA_GUEST_LOCAL[1]))
    }
}

fn guest_pipe_of(dir: Dir) -> Result<&'static Pipe, &'static str> {
    static STORE: OnceLock<Result<Pipe, String>> = OnceLock::new();
    static LOAD: OnceLock<Result<Pipe, String>> = OnceLock::new();
    static FETCH: OnceLock<Result<Pipe, String>> = OnceLock::new();
    (match dir { Dir::Store => &STORE, Dir::Load => &LOAD, Dir::Fetch => &FETCH })
        .get_or_init(|| {
            let c = ctx();
            // Vulkan VUID-VkImageCreateInfo-usage-00968: a storage image of more than one sample needs `shaderStorageImageMultisample`; the fetch
            // kernel binds a sampled image and needs no such feature.
            if !c.device_addresses || (dir != Dir::Fetch && !c.storage_image_multisample) {
                return Err("no buffer device addresses or no multisampled storage images".to_string());
            }
            unsafe {
                let ty = if dir == Dir::Fetch { vk::DescriptorType::SAMPLED_IMAGE } else { vk::DescriptorType::STORAGE_IMAGE };
                let binding = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(ty).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)];
                let set = c.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR).bindings(&binding), None).map_err(vk_lost("vkCreateDescriptorSetLayout")).map_err(|e| format!("msaa guest set layout: {e}"))?;
                let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 4 * rdna::kernels::MSAA_GUEST_PC_WORDS as u32 }];
                let sets = [set];
                let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&ranges), None).map_err(vk_lost("vkCreatePipelineLayout")).map_err(|e| format!("msaa guest layout: {e}"))?;
                let code = match dir { Dir::Store => rdna::kernels::msaa_guest_store(), Dir::Load => rdna::kernels::msaa_guest_load(), Dir::Fetch => rdna::kernels::msaa_guest_fetch() };
                let module = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Exec).map_err(|e| format!("msaa guest module: {e}"))?;
                let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
                let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
                // The engine's own fixed pipeline, made once, as the device detiler's.
                let pipeline = c.device.work_compute_pipelines(vk::PipelineCache::null(), &[ci], None, Site::Exec).map_err(|(_, e)| format!("msaa guest pipeline: {e}"));
                c.device.destroy_shader_module(module, None);
                Ok(Pipe { pipeline: pipeline?[0], layout })
            }
        })
        .as_ref()
        .map_err(|e| {
            crate::warn!("native_frame: the multisampled guest {dir:?} kernel is unavailable: {e}");
            name::IMAGE_MSAA_STORAGE
        })
}

/// Whether the fused kernel of `dir` can run on this device.
pub(in crate::gpu::native_frame::images) fn guest_available(dir: Dir) -> bool {
    guest_pipe_of(dir).is_ok()
}

/// Records the fused dispatches of `jobs` into `cb`, one dispatch per (layer, sample): the image's views in `GENERAL` (the caller's `image_use` of
/// `Use::Write`; a fetch's sampled view in `GENERAL` too), one global barrier before and one after the list, as `record`. Cost: per job one push
/// descriptor, one push-constant block and one dispatch of `ceil(w / 8) * ceil(h / 8)` groups.
pub(in crate::gpu::native_frame::images) fn record_guest(cb: vk::CommandBuffer, jobs: &[GuestJob], dir: Dir) -> Result<(), &'static str> {
    if jobs.is_empty() {
        return Ok(());
    }
    let pipe = guest_pipe_of(dir)?;
    let c = ctx();
    let before = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::SHADER_SAMPLED_READ)];
    let after = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    let ty = if dir == Dir::Fetch { vk::DescriptorType::SAMPLED_IMAGE } else { vk::DescriptorType::STORAGE_IMAGE };
    unsafe {
        c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&before));
        c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
        let mut bound = vk::ImageView::null();
        for j in jobs {
            if j.view != bound {
                let info = [vk::DescriptorImageInfo::default().image_view(j.view).image_layout(vk::ImageLayout::GENERAL)];
                let write = [vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(ty).image_info(&info)];
                c.push_descriptors(cb, vk::PipelineBindPoint::COMPUTE, pipe.layout, 0, &write);
                bound = j.view;
            }
            let bytes: Vec<u8> = j.push_constants().iter().flat_map(|w| w.to_le_bytes()).collect();
            c.device.cmd_push_constants(cb, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
            let (gx, gy) = j.groups();
            c.device.cmd_dispatch(cb, gx.max(1), gy.max(1), 1);
        }
        c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&after));
    }
    Ok(())
}

/// The key of the unsigned integer storage view of the whole array of a multisampled colour image: what the kernels bind.
pub(in crate::gpu::native_frame::images) fn storage_key(format: vk::Format, layers: u32) -> Result<ViewKey, &'static str> {
    let view_format = format_table::color(format).filter(|f| !f.compressed())
        .and_then(|f| uint_format(f.block.bytes)).ok_or(name::IMAGE_MSAA_STORAGE)?;
    Ok(ViewKey {
        ty: vk::ImageViewType::TYPE_2D_ARRAY.as_raw(),
        format: view_format.as_raw(),
        aspect: vk::ImageAspectFlags::COLOR.as_raw(),
        comps: [vk::ComponentSwizzle::IDENTITY.as_raw(); 4],
        levels: (0, 1),
        layers: (0, layers),
        min_lod: 0, slices: (0, 0),
        purpose: Purpose::Storage,
    })
}

/// The planes of one layer to put in a new multisampled image: where the first plane lies on the device (the planes follow `plane_stride` apart).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct Fill {
    pub layer: u32,
    pub addr: u64,
    /// `None`: `addr` is the first of the layer's fragment planes (the two-pass route). `Some((lo, hi))`: `addr` is the guest layer's byte 0 on the
    /// device and the fused kernel reads the guest bytes `[lo, hi)` of it (`msaa_guest_store`): one pass, no planes.
    pub window: Option<(u64, u64)>,
}

impl Fill {
    /// The fragment planes of `layer` at `addr`.
    pub fn planes(layer: u32, addr: u64) -> Fill {
        Fill { layer, addr, window: None }
    }

    /// The guest bytes `[lo, hi)` of `layer` whose byte 0 is at `addr`.
    pub fn guest(layer: u32, addr: u64, lo: u64, hi: u64) -> Fill {
        Fill { layer, addr, window: Some((lo, hi)) }
    }
}

/// The planes of `regions` (each one `detile_slice_msaa` region: one layer's fragment planes at `buffer_offset` of the staging buffer at `addr`) as the
/// kernel's fills. Pure.
pub(in crate::gpu::native_frame::images) fn fills_of(regions: &[Region], addr: u64) -> Vec<Fill> {
    regions.iter().map(|r| Fill::planes(r.layer, addr + r.buffer_offset)).collect()
}

/// The fills that write zero bytes in every plane of `layers`, all reading the one zero buffer at `addr` (the planes read the same zeros). Pure.
pub(in crate::gpu::native_frame::images) fn zero_fills_of(layers: &[u32], addr: u64) -> Vec<Fill> {
    layers.iter().map(|&layer| Fill::planes(layer, addr)).collect()
}

/// The bytes the kernel reads for one layer's planes: `frags` planes `plane_stride` apart. The size of a zero buffer that serves every layer of the image.
pub(in crate::gpu::native_frame::images) fn layer_bytes(ms: &detile::MsaaLayout) -> u64 {
    plane_stride(ms.width, ms.height, ms.elem_log2) * u64::from(ms.frags)
}

/// What a write of guest bytes into the image held in an entry needs: the refusal that names why the kernels cannot (a depth image: `image_msaa_depth_contents_unserved`;
/// no storage use or no kernel: `image_msaa_storage_unsupported`), or None when they can. The one gate of every copy into or out of a multisampled image after its
/// creation (`dense_apply`, `sparse_remap`, the sync back); a single-sample image is never refused.
pub(in crate::gpu::native_frame::images) fn store_refusal(e: &Entry) -> Option<&'static str> {
    store_refusal_of(e.samples, e.format, e.msaa_storage && available())
}

/// The gate of a storage view (a shader store, `image_store` or an atomic, through a multisampled T#) of a multisampled image, made once per new view:
/// the refusal, if any. `image_storage` is whether the image was made with storage use (`Entry::msaa_storage`: the device enables
/// `shaderStorageImageMultisample`, lists the sample count for the shape and the format has an integer view of its size, `shape`), and
/// `view_features` the device's `optimalTilingFeatures` of the view's format. Pure; the device's report is the only input (nothing keyed to a card).
///
/// Vulkan, VkImageViewCreateInfo valid usage: VUID-VkImageViewCreateInfo-pNext-02662, the usage of a view (`VkImageViewUsageCreateInfo`) "must not
/// include any bits that were not set" in the image's usage; VUID-VkImageViewCreateInfo-usage-02275, "If usage contains VK_IMAGE_USAGE_STORAGE_BIT,
/// then the image view's format features must contain VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT". Without the storage use the view cannot be made
/// (`image_msaa_storage_unsupported`, the device's report: the named fallback); without the feature neither
/// (`image_view_storage_format_feature_missing`). A single-sample view never asks.
pub(in crate::gpu::native_frame::images) fn store_view_refusal(image_storage: bool, view_features: vk::FormatFeatureFlags) -> Option<&'static str> {
    if !image_storage {
        Some(name::IMAGE_MSAA_STORAGE)
    } else if !view_features.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) {
        Some(name::IMAGE_VIEW_STORAGE_FEATURE)
    } else {
        None
    }
}

/// [`store_refusal`] of an image of `samples` samples and `format` whose storage use (made with it, and the kernels run) is `storage`. Pure.
pub(in crate::gpu::native_frame::images) fn store_refusal_of(samples: u32, format: vk::Format, storage: bool) -> Option<&'static str> {
    sync_refusal(samples, vkformat::is_depth_stencil(format), storage)
}

type HostStage = (vk::Buffer, vk::DeviceMemory, *mut u8);

#[inline(always)]
fn decide_msaa_host_stage<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>,
    device: &crate::gpu::vk::Ctx, size: u64,
) -> Result<HostStage, &'static str> {
    match device.host_buffer(size, vk::BufferUsageFlags::STORAGE_BUFFER) {
        Ok(buffer) => rdna::decide!(P, evaluation, "image.depth.restore.host_stage.allocated", Ok(buffer)),
        Err(error) => {
            crate::warn!("native images: multisampled staging {} bytes: {error}", size);
            rdna::decide!(P, evaluation, "image.depth.restore.host_stage.failed", Err(name::IMAGE_UPLOAD))
        }
    }
}

#[inline(always)]
fn take_msaa_host_stage<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>,
    device: &crate::gpu::vk::Ctx, size: u64,
) -> Result<HostStage, &'static str> {
    let allocation = decide_msaa_host_stage(evaluation, device, size);
    rdna::consume_decision!(P, evaluation, "image.depth.restore.host_stage.consume", allocation)
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// A host buffer the kernel reads (`STORAGE_BUFFER`, device address) holding `bytes`, held to the frame's fence: its address.
    pub(in crate::gpu::native_frame::images) fn msaa_stage(&mut self, bytes: &[u8]) -> Result<u64, &'static str> {
        self.msaa_stage_with(bytes, None)
    }

    pub(in crate::gpu::native_frame::images) fn msaa_stage_with(&mut self, bytes: &[u8],
        row: Option<rdna::seal::RowKey<'static>>,
    ) -> Result<u64, &'static str> {
        let c = self.device();
        let size = bytes.len() as u64;
        let (buffer, memory, ptr) = if D::WHAT_IF && let Some(row) = row {
            crate::gpu::native_frame::issue::allwhy::what_if::wifimg::with_image_evaluation(&self.contents.ledger.diagnostics, row, row.prerequisite,
                |eval| take_msaa_host_stage(eval, c, size),
                || take_msaa_host_stage(&mut rdna::seal::Evaluation::<rdna::seal::Off>::off(), c, size))
        } else {
            take_msaa_host_stage(&mut rdna::seal::Evaluation::<rdna::seal::Off>::off(), c, size)
        }?;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len()) };
        self.hold(crate::gpu::native_frame::images::memstat::Kind::Upload, buffer, memory, bytes.len() as u64);
        Ok(c.buffer_address(buffer))
    }

    /// A device buffer for the region mask of a masked gather (`words` of it, filled by the recording, [`record_gather`]): a storage buffer the transfer writes, held until a submit has completed.
    pub(in crate::gpu::native_frame::images) fn gather_mask_buffer(&mut self, words: usize) -> Result<vk::Buffer, &'static str> {
        let c = self.device();
        let bytes = (words.max(1) * 4) as u64;
        let (buffer, memory) = c.device_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST).map_err(|e| {
            crate::warn!("native_frame: the mask of a masked sample gather could not be made: {e}");
            name::IMAGE_MSAA_STORAGE
        })?;
        self.hold(crate::gpu::native_frame::images::memstat::Kind::Upload, buffer, memory, bytes);
        Ok(buffer)
    }

    /// The storage view of the multisampled image held at `base` (made once): what the sync's load kernel binds.
    pub(in crate::gpu::native_frame::images) fn msaa_storage_view(&mut self, base: u64) -> Result<vk::ImageView, &'static str> {
        let e = self.active.surfaces.get_mut(&base).ok_or(name::IMAGE_CREATE)?;
        let key = storage_key(e.format, e.layers)?;
        Self::view_recorded(e, base, key, &mut self.contents.ledger.diagnostics)
    }
}

/// The dispatches of `fills` over the image view `view`: the plane fills' one-pass-per-layer jobs and the guest fills' one job per (layer, sample)
/// (`MsaaLayout::plane_words` of the fill's interval; None, a layer past 4 GiB or an interval outside it, is `image_gpu_written_range`). Pure.
pub(in crate::gpu::native_frame::images) fn store_jobs(view: vk::ImageView, ms: &detile::MsaaLayout, fills: &[Fill]) -> Result<(Vec<Job>, Vec<GuestJob>), &'static str> {
    let stride = plane_stride(ms.width, ms.height, ms.elem_log2);
    let (mut planes, mut guest) = (Vec::new(), Vec::new());
    for f in fills {
        match f.window {
            None => planes.push(Job { view, addr: f.addr, width: ms.width, height: ms.height, frags: ms.frags, elem_log2: ms.elem_log2, layer: f.layer, stride }),
            Some((lo, hi)) => {
                // One job a layer: the fused kernel moves every sample of an element in one invocation (`MsaaLayout::plane_words_all`).
                let words = ms.plane_words_all(f.layer, lo, hi).ok_or(name::IMAGE_GPU_WRITTEN_RANGE)?;
                guest.push(GuestJob { view, addr: f.addr, words, layer: f.layer, sample: 0 });
            }
        }
    }
    Ok((planes, guest))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report(counts: vk::SampleCountFlags, storage: bool) -> MsaaReport {
        MsaaReport { counts, storage }
    }

    /// An MSAA T#: the sample count is LAST_LEVEL's log2, BASE_LEVEL is 0, MAX_MIP is that same log2 (what the open AMD drivers write); 0, the count
    /// and any other MAX_MIP are named, as is every other BASE_LEVEL or LAST_LEVEL.
    #[test]
    fn the_sample_count_of_a_multisampled_tsharp_is_last_levels_log2() {
        for (last, samples) in [(1u32, 2u32), (2, 4), (3, 8)] {
            assert_eq!(samples_of_tsharp(0, last, last), Ok(samples), "last {last}");
            for mm in (0..16u32).filter(|m| *m != last) {
                assert_eq!(samples_of_tsharp(0, last, mm), Err(name::TEXTURE_MSAA_RANGE), "last {last} max_mip {mm} (0 and the count included)");
            }
        }
        for (base, last) in [(1u32, 2u32), (0, 0), (0, 4), (0, 15), (2, 3)] {
            for mm in 0..16u32 {
                assert_eq!(samples_of_tsharp(base, last, mm), Err(name::TEXTURE_MSAA_RANGE), "base {base} last {last} max_mip {mm}");
            }
        }
    }

    /// A made-up device report (no card, no vendor): the count is made where the report lists it and refused by name where it does not, and the
    /// contents follow the storage feature and the aspect.
    #[test]
    fn a_made_up_device_report_without_the_sample_count_makes_no_image() {
        let two_four = vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_2 | vk::SampleCountFlags::TYPE_4;
        let r = report(two_four, true);
        assert_eq!(offer(2, false, &r), Ok(Offer { flag: vk::SampleCountFlags::TYPE_2, contents: Ok(()) }));
        assert_eq!(offer(4, false, &r), Ok(Offer { flag: vk::SampleCountFlags::TYPE_4, contents: Ok(()) }));
        // The report has no 8: refused by name, not made with a smaller count.
        assert_eq!(offer(8, false, &r), Err(name::IMAGE_MSAA_SAMPLES));
        // A count the layout does not model is the same refusal.
        for n in [0u32, 1, 3, 16] {
            assert_eq!(offer(n, false, &report(vk::SampleCountFlags::from_raw(0x7f), true)), Err(name::IMAGE_MSAA_SAMPLES), "{n}");
        }
        // A failed query lists nothing.
        assert_eq!(offer(2, false, &report(vk::SampleCountFlags::empty(), true)), Err(name::IMAGE_MSAA_SAMPLES));
        // The image is made without the storage feature, its contents are the named refusal; a depth image's are named whatever the feature.
        assert_eq!(offer(4, false, &report(two_four, false)).unwrap().contents, Err(name::IMAGE_MSAA_STORAGE));
        assert_eq!(offer(4, true, &r).unwrap().contents, Err(name::IMAGE_MSAA_DEPTH));
    }

    /// `shape` over a made-up device: the storage shape first, the plain one when the device lists the count only without the storage use, and a
    /// named refusal when it lists the count under neither (each answer from the report alone).
    #[test]
    fn the_shape_takes_the_storage_use_only_where_the_device_lists_the_count_with_it() {
        use vk::SampleCountFlags as S;
        let with_storage = |u: vk::ImageUsageFlags, _f: vk::ImageCreateFlags| if u.contains(vk::ImageUsageFlags::STORAGE) { S::TYPE_1 | S::TYPE_4 } else { S::TYPE_1 | S::TYPE_4 | S::TYPE_8 };
        let a = shape(4, false, false, true, true, true, with_storage).unwrap();
        assert!(a.usage.contains(vk::ImageUsageFlags::STORAGE) && a.flags.contains(vk::ImageCreateFlags::MUTABLE_FORMAT) && a.offer == Offer { flag: S::TYPE_4, contents: Ok(()) });
        // 8 samples are listed only without the storage use: the image is made, its contents named.
        let b = shape(8, false, false, true, true, true, with_storage).unwrap();
        assert!(!b.usage.contains(vk::ImageUsageFlags::STORAGE) && b.flags.is_empty() && b.offer == Offer { flag: S::TYPE_8, contents: Err(name::IMAGE_MSAA_STORAGE) });
        // 2 samples: listed under neither.
        assert_eq!(shape(2, false, false, true, true, true, with_storage), Err(name::IMAGE_MSAA_SAMPLES));
        // A device without the feature never asks for the storage use.
        let c = shape(4, false, false, true, false, true, |u, _| if u.contains(vk::ImageUsageFlags::STORAGE) { S::empty() } else { S::TYPE_1 | S::TYPE_4 }).unwrap();
        assert_eq!(c.offer.contents, Err(name::IMAGE_MSAA_STORAGE));
        // A depth image: its contents are named whatever the device enables.
        let d = shape(4, true, false, false, true, false, |_, _| S::TYPE_1 | S::TYPE_4).unwrap();
        assert_eq!((d.offer.contents, d.flags.is_empty()), (Err(name::IMAGE_MSAA_DEPTH), true));
    }

    /// The usage and the flags follow the same two facts; a depth image has neither the storage use nor the mutable format.
    #[test]
    fn usage_and_flags_follow_the_storage_offer() {
        let u = usage_ms(false, true, true);
        assert!(u.contains(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED));
        assert!(!usage_ms(false, true, false).contains(vk::ImageUsageFlags::STORAGE));
        assert!(!usage_ms(false, false, true).contains(vk::ImageUsageFlags::COLOR_ATTACHMENT));
        let d = usage_ms(true, false, true);
        assert!(d.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT) && !d.contains(vk::ImageUsageFlags::STORAGE));
        assert_eq!(create_flags(false, true, false), vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE);
        assert_eq!(create_flags(false, false, false), vk::ImageCreateFlags::empty());
        assert_eq!(create_flags(true, true, false), vk::ImageCreateFlags::empty());
        // The locations flag is a depth image's only, and only when asked for; a colour image never has it.
        assert_eq!(create_flags(true, false, true), vk::ImageCreateFlags::SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_EXT);
        assert_eq!(create_flags(false, true, true), create_flags(false, true, false));
    }

    /// The depth shape under custom locations asks the device's list with the flag: a device that lists the count only without it is the named
    /// refusal, one that lists it with the flag makes the image with it, and a depth image not asked for the flag is the shape it always was.
    #[test]
    fn a_depth_image_for_sample_locations_takes_the_flag_only_where_the_device_lists_the_count_with_it() {
        use vk::SampleCountFlags as S;
        let flag = vk::ImageCreateFlags::SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_EXT;
        let with = |_: vk::ImageUsageFlags, f: vk::ImageCreateFlags| if f.contains(flag) { S::TYPE_1 | S::TYPE_4 | S::TYPE_16 } else { S::TYPE_1 | S::TYPE_4 };
        let a = shape(4, true, true, false, false, false, with).unwrap();
        assert!(a.flags.contains(flag) && a.offer.flag == S::TYPE_4);
        let plain = shape(4, true, false, false, false, false, with).unwrap();
        assert!(plain.flags.is_empty());
        let without = |_: vk::ImageUsageFlags, f: vk::ImageCreateFlags| if f.contains(flag) { S::TYPE_1 } else { S::TYPE_1 | S::TYPE_4 };
        assert_eq!(shape(4, true, true, false, false, false, without), Err(name::IMAGE_DEPTH_LOCATIONS));
        assert!(shape(4, true, false, false, false, false, without).is_ok());
        // A colour image's shape does not change with the request.
        assert_eq!(shape(4, false, true, true, false, false, with), shape(4, false, false, true, false, false, with));
    }

    /// Every element size a layout has (1 to 16 bytes) has an integer format of exactly that size; no other size has.
    #[test]
    fn every_element_size_has_a_uint_view_of_its_own_size() {
        for (bytes, fmt) in [(1u32, vk::Format::R8_UINT), (2, vk::Format::R16_UINT), (4, vk::Format::R32_UINT), (8, vk::Format::R32G32_UINT), (16, vk::Format::R32G32B32A32_UINT)] {
            assert_eq!(uint_format(bytes), Some(fmt));
            assert_eq!(format_table::aspect_bytes(fmt, vk::ImageAspectFlags::COLOR), Some(bytes));
        }
        for bytes in [0u32, 3, 6, 12, 32] {
            assert_eq!(uint_format(bytes), None);
        }
    }

    /// The plane stride is the plane's tight bytes rounded to 16, and the sync's gate names depth and a missing feature, never a one-sample image.
    #[test]
    fn plane_stride_and_the_sync_gate() {
        assert_eq!(plane_stride(133, 71, 0), (133u64 * 71).next_multiple_of(16));
        assert_eq!(plane_stride(64, 64, 2), 64 * 64 * 4);
        assert_eq!(sync_refusal(1, true, false), None);
        assert_eq!(sync_refusal(4, false, true), None);
        assert_eq!(sync_refusal(4, false, false), Some(name::IMAGE_MSAA_STORAGE));
        assert_eq!(sync_refusal(4, true, true), Some(name::IMAGE_MSAA_DEPTH));
    }

    /// The gather pushes the kernel's words: the rectangle, the layer, the fragments, the map, and the pixel count.
    #[test]
    fn the_gather_job_pushes_what_the_kernel_reads() {
        let j = GatherJob { x: 256, y: 512, width: 100, height: 7, layer: 2, frags: 4, map: 0xE4, step: 2 };
        assert_eq!(j.push_constants(), [256, 512, 100, 7, 2, 4, 0xE4, 700, 2]);
        assert_eq!(rdna::kernels::MSAA_GATHER_PC_WORDS, j.push_constants().len());
        assert!(rdna::kernels::MSAA_GATHER_PC_WORDS <= rdna::kernels::MSAA_IMAGE_PC_WORDS);
    }

    /// The push constants and the dispatch size are the kernel's (`rdna::kernels::msaa_image_store`): fragments = planes x pixels.
    #[test]
    fn the_job_pushes_what_the_kernel_reads() {
        let j = Job { view: vk::ImageView::null(), addr: 0x1_2345_6780, width: 133, height: 71, frags: 4, elem_log2: 2, layer: 3, stride: plane_stride(133, 71, 2) };
        let pc = j.push_constants();
        assert_eq!((pc[0], pc[1], pc[2], pc[3], pc[4], pc[5], pc[6], pc[7], pc[8]), (0x2345_6780, 1, 133, 71, 4, 2, 3, plane_stride(133, 71, 2) as u32, 4 * 133 * 71));
        assert_eq!(rdna::kernels::MSAA_IMAGE_PC_WORDS, pc.len());
    }
    /// covmsaast, CMS-07: the gate of a storage view of a multisampled image is the device's report and nothing else: the image has storage use (what
    /// `shape` makes of `shaderStorageImageMultisample`, the count list for the shape and the format's integer view) and the view's format has
    /// `STORAGE_IMAGE`. Made-up reports (G372): each way to lack either is named, and the one way to have both passes.
    #[test]
    fn covmsaast_store_view_gate_follows_the_device_report() {
        use vk::FormatFeatureFlags as F;
        let (with, without) = (vk::SampleCountFlags::TYPE_2 | vk::SampleCountFlags::TYPE_4 | vk::SampleCountFlags::TYPE_8, vk::SampleCountFlags::TYPE_4);
        let features = [F::empty(), F::SAMPLED_IMAGE | F::COLOR_ATTACHMENT, F::STORAGE_IMAGE, F::STORAGE_IMAGE | F::SAMPLED_IMAGE | F::COLOR_ATTACHMENT];
        // (what the device reports for the shape) -> does the image get the storage use.
        for (feature_enabled, uint_view, storage_counts, depth, image_storage) in [
            (true, true, with, false, true),
            // `shaderStorageImageMultisample` off: the image is made without the use (the count list for it is not even asked).
            (false, true, vk::SampleCountFlags::empty(), false, false),
            // The device lists the count for the shape without the storage use only: the image is made without it.
            (true, true, vk::SampleCountFlags::empty(), false, false),
            // A format with no integer view of its size (a 12-byte texel).
            (true, false, with, false, false),
            // A depth image has no storage use.
            (true, true, with, true, false),
        ] {
            let made = shape(4, depth, false, true, feature_enabled, uint_view, |usage, _| if usage.contains(vk::ImageUsageFlags::STORAGE) { storage_counts } else { without }).unwrap();
            assert_eq!(made.usage.contains(vk::ImageUsageFlags::STORAGE), image_storage, "feature {feature_enabled} uint view {uint_view} counts {storage_counts:?} depth {depth}");
            for f in features {
                let want = if !image_storage {
                    Some(name::IMAGE_MSAA_STORAGE)
                } else if !f.contains(F::STORAGE_IMAGE) {
                    Some(name::IMAGE_VIEW_STORAGE_FEATURE)
                } else {
                    None
                };
                assert_eq!(store_view_refusal(made.usage.contains(vk::ImageUsageFlags::STORAGE), f), want, "image storage {image_storage} features {f:?}");
            }
        }
        // The two names are the ones the what-if preflight reports, and differ.
        assert_ne!(name::IMAGE_MSAA_STORAGE, name::IMAGE_VIEW_STORAGE_FEATURE);
        assert_eq!(name::IMAGE_VIEW_STORAGE_FEATURE, "image_view_storage_format_feature_missing");
    }
}
