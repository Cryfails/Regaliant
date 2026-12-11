//! Command-time inputs for the private graphics batch. A recorded copy owns
//! its destination until the canonical fence, then the probe owns the bytes.

use super::{Buffer, MAX_ALLOCATION, device, vk_lost};
use crate::gpu::{
    desc::{Resolved, Tsharp, Vsharp},
    native_frame::{
        compute::GuestRange,
        draw::StageMem,
        fmtbuf, hostlife, images,
        issue::seam::{BookRef, BufRef, Recorder, Use},
    },
    native_pass::rres_sampler as sampler,
};
use ash::vk;
use std::{collections::HashMap, sync::Arc};
use rdna::{Enc, Inst, analysis::Plan, translate::{self, BindingKind, ImageDim, NumClass, ResSpec, Spec}};

const MAX_RESOURCES: usize = 4;
const MAX_BYTES_PER_JOB: u64 = 16 << 10;
const MAX_COPY_REGIONS: u32 = 32;
const COLOR: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;

#[cfg(test)]
mod fixtrreadc;

#[derive(Debug)]
pub(in crate::gpu::native_frame) struct Missing {
    pub reason: &'static str,
    pub bytes: Option<GuestRange>,
}

impl From<&'static str> for Missing {
    fn from(reason: &'static str) -> Self { Self { reason, bytes: None } }
}

impl Missing {
    fn at(reason: &'static str, bytes: GuestRange) -> Self { Self { reason, bytes: Some(bytes) } }
}

pub(in crate::gpu::native_frame) struct GraphicsInputs {
    entries: Vec<Input>,
    capture_error: Option<&'static str>,
}

enum Input {
    Buffer {
        desc: Vsharp,
        range: GuestRange,
        source: Source,
        texel: Option<Texel>,
        written: bool,
    },
    Image {
        spec: ImageSpec,
        source: Source,
        range: GuestRange,
    },
    Sampler(Sampler),
}

struct Texel {
    format: vk::Format,
    class: NumClass,
    range: u64,
    info: fmtbuf::TexelInfo,
    storage: bool,
}

enum Source {
    Saved(Vec<u8>),
    DeviceBuffer(BufRef),
    DeviceImage(vk::Image),
    Captured(Buffer),
}

struct ImageSpec {
    kind: vk::ImageType,
    view: vk::ImageViewType,
    flags: vk::ImageCreateFlags,
    format: vk::Format,
    extent: vk::Extent3D,
    levels: u32,
    layers: u32,
    range: vk::ImageSubresourceRange,
    swizzle: vk::ComponentMapping,
    copies: Vec<vk::BufferImageCopy>,
    bytes: u64,
}

impl ImageSpec {
    fn create_info(&self) -> Result<vk::ImageCreateInfo<'static>, &'static str> {
        let info = vk::ImageCreateInfo::default().image_type(self.kind).format(self.format).extent(self.extent)
            .mip_levels(self.levels).array_layers(self.layers).samples(vk::SampleCountFlags::TYPE_1).flags(self.flags)
            .tiling(vk::ImageTiling::OPTIMAL).usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST);
        match images::image_create_shape_violation(&info) {
            None => Ok(info),
            Some(images::CUBE_EXTENT_NOT_SQUARE) => Err("probe_sampled_image_cube_extent_not_square"),
            Some(_) => Err("probe_sampled_image_create_shape_invalid"),
        }
    }
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
struct Sampler {
    spec: sampler::SamplerSpec,
    border: Option<(u16, bool)>,
}

fn format_features(c: &device::Ctx, format: vk::Format) -> vk::FormatProperties {
    unsafe { c.instance.get_physical_device_format_properties(c.pdev, format) }
}

fn storage_texel_formats(c: &device::Ctx, format: vk::Format) -> vk::FormatFeatureFlags2 {
    let mut flags = vk::FormatProperties3::default();
    let mut props = vk::FormatProperties2::default().push_next(&mut flags);
    unsafe { c.instance.get_physical_device_format_properties2(c.pdev, format, &mut props) };
    flags.buffer_features
}

fn descriptor_range(desc: Vsharp) -> GuestRange {
    GuestRange { base: desc.base, len: desc.extent() }
}

fn versioned_bytes(mem: &StageMem<'_>, range: GuestRange) -> Result<Vec<u8>, &'static str> {
    let mut bytes = vec![0; range.len as usize];
    if mem.arena.save_hole(range).is_none() {
        mem.arena.read(range, &mut bytes)?;
        return Ok(bytes);
    }
    // The replay's existing page-version predicate proves these are the
    // only holes, and that no device write would be overwritten by them.
    let pages = crate::gpu::native_frame::guest::rewrote_pages(mem.arena, &[], mem.sub, range)
        .ok_or("probe_resource_submission_bytes_absent")?;
    let mut start = range.base;
    let end = range.base + range.len;
    for (page, _) in pages {
        let lo = page.max(range.base);
        let hi = (page + 4096).min(end);
        if lo >= hi { continue; }
        if lo > start {
            let part = GuestRange { base: start, len: lo - start };
            mem.arena.read(part, &mut bytes[(start - range.base) as usize..(lo - range.base) as usize])?;
        }
        let (_, data) = mem.arena.cpu_page(mem.sub.ok_or("probe_resource_submission_absent")?, page)
            .ok_or("probe_resource_submission_bytes_absent")?;
        bytes[(lo - range.base) as usize..(hi - range.base) as usize]
            .copy_from_slice(data.get((lo - page) as usize..(hi - page) as usize).ok_or("probe_resource_submission_bytes_absent")?);
        start = hi;
    }
    if start < end {
        mem.arena.read(GuestRange { base: start, len: end - start }, &mut bytes[(start - range.base) as usize..])?;
    }
    Ok(bytes)
}

fn image(t: &Tsharp, dim: ImageDim, class: NumClass, uses: crate::gpu::native_frame::issue::seam::ImageUses,
    mem: &StageMem<'_>, unrun: Option<BookRef<'_>>, used: &mut u64,
) -> Result<Input, Missing> {
    let range = images::texture_bytes(&t.raw).map_err(|why| Missing::at(why, GuestRange { base: t.base, len: 0 }))?;
    let missing = |why| Missing::at(why, range);
    let texture = images::texture_spec_for(&t.raw, uses).map_err(missing)?;
    private_image_samples(texture.samples).map_err(missing)?;
    if class == NumClass::Any || uses.sample && class != NumClass::Float || t.min_lod != 0 || uses.compared {
        return Err(missing("probe_sampled_image_class_sample_or_min_lod_unproved"));
    }
    let (kind, view, flags) = match (texture.dim, dim) {
        (images::Dim::D2, ImageDim::D2) => (vk::ImageType::TYPE_2D, vk::ImageViewType::TYPE_2D, vk::ImageCreateFlags::empty()),
        (images::Dim::D2Array, ImageDim::D2Array) => (vk::ImageType::TYPE_2D, vk::ImageViewType::TYPE_2D_ARRAY, vk::ImageCreateFlags::empty()),
        (images::Dim::Cube, ImageDim::Cube) => (vk::ImageType::TYPE_2D, vk::ImageViewType::CUBE, vk::ImageCreateFlags::CUBE_COMPATIBLE),
        (images::Dim::CubeArray, ImageDim::CubeArray) => (vk::ImageType::TYPE_2D, vk::ImageViewType::CUBE_ARRAY, vk::ImageCreateFlags::CUBE_COMPATIBLE),
        _ => return Err(missing("probe_sampled_image_view_shape_unproved")),
    };
    let block = images::format_table::color(texture.format).ok_or_else(|| missing("probe_sampled_image_plane_unproved"))?.block;
    let levels = texture.base_level..texture.base_level + texture.view_levels;
    let layers = texture.base_layer..texture.base_layer + texture.view_layers;
    if layers.end > texture.layers || unrun.is_some_and(|b| b.covers(range)) {
        return Err(missing("probe_sampled_image_view_bytes_absent"));
    }
    if texture.view_layers.saturating_mul(texture.view_levels) > MAX_COPY_REGIONS {
        return Err(missing("probe_sampled_image_copy_region_budget"));
    }
    let mut copies = Vec::new();
    let mut bytes = 0;
    for layer in layers.clone() {
        for mip in levels.clone() {
            let (width, height) = crate::gpu::native_frame::savefmt::level_extent(t.width, t.height, mip);
            let size = block.area_bytes(width, height).ok_or_else(|| missing("probe_sampled_image_extent_overflow"))?;
            // Vulkan vkCmdCopyImageToBuffer-srcImage-07975: the offset
            // "must be a multiple of the texel block size". Align to four
            // bytes as well for the transfer-only queue rule.
            let offset = u64::next_multiple_of(bytes, 4 * u64::from(block.bytes));
            bytes = offset.checked_add(size).ok_or_else(|| missing("probe_sampled_image_extent_overflow"))?;
            if bytes > MAX_BYTES_PER_JOB - *used {
                return Err(missing("probe_graphics_resource_byte_budget"));
            }
            copies.push(vk::BufferImageCopy::default().buffer_offset(offset)
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: COLOR, mip_level: mip, base_array_layer: layer, layer_count: 1 })
                .image_extent(vk::Extent3D { width, height, depth: 1 }));
        }
    }
    *used += bytes;
    let source = if let Some(result) = mem.images.what_if_color_source(&texture) {
        Source::DeviceImage(result.map_err(missing)?)
    } else {
        if mem.arena.gpu_image_dirty(range) || mem.arena.gpu_written(range) {
            return Err(missing("probe_sampled_image_command_version_absent"));
        }
        let mut tight = vec![0; bytes as usize];
        if texture.dcc { return Err(missing("probe_sampled_image_dcc_version_absent")); }
        // The native upload takes packed saved texels only when they do not
        // need the guest-layout 10_10_10_2 repack (images/upload.rs).
        let saved = texture.layout.as_ref().ok().filter(|layout| !layout.repack).and_then(|_| {
            mem.arena.gpu_image_where(t.base, &|s| images::saved_texels_fit(s, texture.format, t.width, t.height, texture.layers, 1, levels.end - 1))
        });
        if let Some(saved) = saved {
            for copy in &copies {
                let (offset, w, h) = saved.region(copy.image_subresource.mip_level, copy.image_subresource.base_array_layer)
                    .ok_or_else(|| missing("probe_saved_image_subresource_absent"))?;
                let len = block.area_bytes(w, h).unwrap() as usize;
                let offset = offset as usize;
                let start = copy.buffer_offset as usize;
                tight[start..start + len].copy_from_slice(saved.data.get(offset..offset + len).ok_or_else(|| missing("probe_saved_image_texel_bytes_absent"))?);
            }
        } else {
            if range.len > MAX_BYTES_PER_JOB {
                return Err(missing("probe_sampled_image_saved_texels_absent"));
            }
            if mem.arena.non_resident(range) || !mem.images.what_if_buffer_readable(mem.arena, range) {
                return Err(missing("probe_sampled_image_command_version_absent"));
            }
            let layout = texture.layout.as_ref().map_err(|why| missing(why.name()))?;
            let saved = versioned_bytes(mem, range).map_err(missing)?;
            for copy in &copies {
                let mip = copy.image_subresource.mip_level as usize;
                let layer = copy.image_subresource.base_array_layer;
                let size = block.area_bytes(copy.image_extent.width, copy.image_extent.height).unwrap() as usize;
                let level = layout.mips.get(mip).ok_or_else(|| missing("probe_sampled_image_guest_level_absent"))?;
                if u64::from(level.width) * u64::from(level.height) * (1 << layout.elem_log2) != size as u64 {
                    return Err(missing("probe_sampled_image_guest_level_shape_unproved"));
                }
                let base = (u64::from(layer) * layout.slice_size) as usize;
                let slice = saved.get(base..base + layout.slice_size as usize).ok_or_else(|| missing("probe_sampled_image_guest_slice_absent"))?;
                let start = copy.buffer_offset as usize;
                layout.detile_mip_of_slice_into(slice, mip, layer, &mut tight[start..start + size]);
            }
        }
        Source::Saved(tight)
    };
    let spec = ImageSpec {
        kind, view, flags, format: texture.format,
        extent: vk::Extent3D { width: t.width, height: t.height, depth: 1 }, levels: texture.levels, layers: texture.layers,
        range: vk::ImageSubresourceRange { aspect_mask: COLOR, base_mip_level: levels.start, level_count: texture.view_levels,
            base_array_layer: layers.start, layer_count: texture.view_layers }, swizzle: texture.swizzle, copies, bytes,
    };
    Ok(Input::Image { spec, source, range })
}

fn private_image_samples(samples: u32) -> Result<(), &'static str> {
    // VUID-vkCmdCopyImageToBuffer-srcImage-07973:
    // "srcImage must have a sample count equal to VK_SAMPLE_COUNT_1_BIT".
    // Resolving would discard sample identities consumed by MIMG MS loads.
    if samples != 1 {
        return Err("probe_multisample_image_has_no_sample_preserving_copy");
    }
    Ok(())
}

fn private_image_access(depth: bool, written: bool, atomic: bool) -> Result<(), &'static str> {
    if depth {
        // VkImageSubresourceRange: for a sampled depth/stencil descriptor
        // the aspect selects depth or stencil. The private copy, transition
        // and view in this pass own only the addressed color aspect.
        return Err("probe_depth_comparison_view_unproved");
    }
    if atomic {
        return Err("probe_image_atomic_private_access_unproved");
    }
    if written {
        return Err("probe_writable_image_view_unproved");
    }
    Ok(())
}

fn private_buffer_access(atomic: bool, swizzled: bool) -> Result<(), &'static str> {
    if atomic {
        return Err("probe_buffer_atomic_private_access_unproved");
    }
    if swizzled {
        return Err("probe_buffer_swizzle_unproved");
    }
    Ok(())
}

fn private_write_alias(range: GuestRange, mut others: impl Iterator<Item = GuestRange>) -> Result<(), &'static str> {
    // Private allocations are per binding. An overlapping writable
    // interval would require the two bindings to use the same storage.
    if others.any(|other| crate::gpu::native_frame::guest::overlaps(range, other)) {
        return Err("probe_writable_buffer_alias_unproved");
    }
    Ok(())
}

fn sampler_for(c: &device::Ctx, index: usize, words: [u32; 4], code: &[Inst], plan: &Plan, resolved: &[Resolved]) -> Result<Sampler, Missing> {
    let mut paired = Vec::new();
    let mut border = None;
    let mut non_volume = true;
    let mut plain_2d_only = true;
    for ins in code {
        let Some(&(image, Some(smp))) = plan.inst_res.get(&ins.pc) else { continue; };
        if smp != index { continue; }
        let Some(Resolved::Image(t)) = resolved.get(image) else { return Err("probe_sampler_paired_tsharp_bytes_absent".into()); };
        let mapping = images::border_check(&words, &t.raw)?;
        if !paired.is_empty() && border != mapping { return Err("probe_sampler_pair_border_mapping_differs".into()); }
        paired.push(Some(&t.raw));
        border = mapping;
        non_volume &= t.ty != 10 && ins.mimg_dim() != 2;
        plain_2d_only &= t.ty == 9 && ins.mimg_dim() == 1;
    }
    if paired.is_empty() { return Err("probe_sampler_paired_tsharp_bytes_absent".into()); }
    let caps = sampler::SamplerCaps { mirror_once: device::mirror_clamp(), max_lod_bias: c.limits.max_sampler_lod_bias,
        max_anisotropy: c.limits.max_sampler_anisotropy, anisotropy: device::sampler_anisotropy(), non_seamless: device::non_seamless_cube() };
    let uses = sampler::SampleUses { plain_2d_only, border_dst_sel: border, non_volume,
        perf_mod: sampler::common_perf_mod(paired), degamma_view: false };
    let spec = sampler::decode_for(words, false, caps, uses).map_err(sampler::refusal_name)?;
    Ok(Sampler { spec, border })
}

impl GraphicsInputs {
    pub(in crate::gpu::native_frame) fn inputs(
        code: &[Inst], plan: &Plan, spec: &Spec, resolved: &[Resolved], mem: &StageMem<'_>, unrun: Option<BookRef<'_>>,
    ) -> Result<Self, Missing> {
        if resolved.len() != plan.resources.len() || resolved.len() != spec.resources.len() {
            return Err("probe_graphics_resource_count_unproved".into());
        }
        if resolved.len() > MAX_RESOURCES {
            return Err("probe_graphics_resource_count_budget".into());
        }
        let c = device::try_ctx().ok_or("probe_device_unavailable")?;
        let fmt = translate::fmtplan::format_plan(code, plan, spec.stage == translate::Stage::Vertex)?;
        let mut used = 0;
        let mut entries = Vec::with_capacity(resolved.len());
        let formats = |f| format_features(c, f);
        for (i, desc) in resolved.iter().enumerate() {
            let resource = &plan.resources[i];
            let input = match (desc, spec.resources[i]) {
                (Resolved::Buffer(v), ResSpec::Buffer { format, .. }) => {
                    let range = descriptor_range(*v);
                    let invalid = |reason| Missing::at(reason, range);
                    if range.len == 0 || range.base.checked_add(range.len).is_none() {
                        return Err(invalid("probe_buffer_extent_unproved"));
                    }
                    private_buffer_access(resource.atomic, fmtbuf::swizzled(v)).map_err(invalid)?;
                    used += range.len.min(MAX_BYTES_PER_JOB + 1);
                    if used > MAX_BYTES_PER_JOB {
                        return Err(invalid("probe_graphics_resource_byte_budget"));
                    }
                    let texel = if format == translate::FORMAT_NATIVE {
                        if fmt.attrs.iter().any(|a| a.res == i) || fmt.unpacked.iter().any(|a| a.res == i) {
                            return Err(invalid("probe_formatted_vertex_input_or_unpack_unproved"));
                        }
                        let mine: Vec<_> = fmt.texels.iter().filter(|a| a.res == i).collect();
                        let (class, storage) = fmt.texel_of(i).ok_or_else(|| invalid("probe_formatted_access_plan_absent"))?;
                        let (bound, class, info) = fmtbuf::texel_view(&fmtbuf::device_limits(), &|f, flags| formats(f).buffer_features.contains(flags), v,
                            &mine, class, storage, v.stride, range.len, 0).map_err(invalid)?;
                        let fmtbuf::TexelBind::View { format, range } = bound else {
                            return Err(invalid("probe_formatted_buffer_requires_addressed_view_fallback"));
                        };
                        // A plain texel binding has no bind word for the lead or
                        // swizzle. The translator's own class/offset guards still apply.
                        if range == 0 || info.swizzle != 0 || info.lead != 0 {
                            return Err(invalid("probe_formatted_buffer_bind_word_unavailable"));
                        }
                        if storage {
                            // Vulkan "Formats", STORAGE_{READ,WRITE}_WITHOUT_FORMAT:
                            // the view supports OpImageRead/OpImageWrite when
                            // the image format in the shader is Unknown.
                            let features = storage_texel_formats(c, format);
                            let write = vk::FormatFeatureFlags2::STORAGE_WRITE_WITHOUT_FORMAT;
                            let read = vk::FormatFeatureFlags2::STORAGE_READ_WITHOUT_FORMAT;
                            if !features.contains(write) || mine.iter().any(|a| !a.store) && !features.contains(read) {
                                return Err(invalid("probe_storage_texel_formatless_access_unoffered"));
                            }
                        }
                        Some(Texel { format, class, range, info, storage })
                    } else {
                        if range.len % 4 != 0 { return Err(invalid("probe_raw_buffer_range_not_word_aligned")); }
                        None
                    };
                    if mem.arena.non_resident(range) || mem.arena.gpu_image_dirty(range)
                        || !mem.images.what_if_buffer_readable(mem.arena, range) || unrun.is_some_and(|b| b.covers(range))
                    {
                        return Err(invalid("probe_buffer_command_version_absent"));
                    }
                    let source = if mem.arena.gpu_written(range) {
                        if mem.arena.save_hole(range).is_some() {
                            return Err(invalid("probe_buffer_gpu_complement_absent"));
                        }
                        Source::DeviceBuffer(mem.arena.locate(range).map_err(invalid)?)
                    } else {
                        Source::Saved(versioned_bytes(mem, range).map_err(invalid)?)
                    };
                    Input::Buffer { desc: *v, range, source, texel, written: resource.written }
                }
                (Resolved::Image(t), ResSpec::Image { dim, class, depth }) => {
                    private_image_access(depth, resource.written, resource.atomic)
                        .map_err(|reason| Missing { reason, bytes: images::texture_bytes(&t.raw).ok() })?;
                    let uses = images::image_uses(code, plan)[i];
                    let uses = crate::gpu::native_frame::issue::seam::ImageUses { array_form: t.ty == 9 && dim == ImageDim::D2Array, ..uses };
                    image(t, dim, class, uses, mem, unrun, &mut used)?
                }
                (Resolved::Sampler(words), ResSpec::Sampler) => Input::Sampler(sampler_for(c, i, *words, code, plan, resolved)?),
                (Resolved::ImageTable(_), _) => return Err("probe_image_table_entry_views_unproved".into()),
                (Resolved::Global(base, len), _) => return Err(Missing::at("probe_global_private_address_unproved", GuestRange { base: *base, len: len.unwrap_or(0) })),
                _ => return Err("probe_graphics_resource_binding_form_unproved".into()),
            };
            entries.push(input);
        }
        // Each private resource has its own allocation. A write through one
        // cannot stand for a write another binding might observe.
        for (i, input) in entries.iter().enumerate() {
            let Input::Buffer { range, written: true, .. } = input else { continue; };
            let others = entries.iter().enumerate().filter(|(j, _)| i != *j).filter_map(|(_, e)| e.range());
            private_write_alias(*range, others).map_err(|why| Missing::at(why, *range))?;
        }
        // An incompatible image/sampler pair produces poison (Vulkan Image
        // Operations, Instruction/Format/Sampler/Image View Validation).
        for (&pc, &(img, smp)) in &plan.inst_res {
            let Some(smp) = smp else { continue; };
            let (Some(Input::Image { spec, .. }), Some(Input::Sampler(sampler))) = (entries.get(img), entries.get(smp)) else {
                return Err("probe_image_sampler_pair_unproved".into());
            };
            let ci = sampler::create_info(&sampler.spec);
            let linear = ci.mag_filter == vk::Filter::LINEAR || ci.min_filter == vk::Filter::LINEAR || ci.mipmap_mode == vk::SamplerMipmapMode::LINEAR || ci.anisotropy_enable != 0;
            if linear && !formats(spec.format).optimal_tiling_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR) {
                return Err("probe_sampled_image_linear_filter_unoffered".into());
            }
            if ci.unnormalized_coordinates != 0 || !code.iter().any(|ins| ins.pc == pc && ins.mimg_dim() != 6 && ins.mimg_dim() != 7) {
                return Err("probe_sampled_image_coordinates_or_samples_unproved".into());
            }
        }
        Ok(Self { entries, capture_error: None })
    }

    pub(super) fn instruction(&self, ins: &Inst, prefix: &[Inst], plan: &Plan) -> Result<u32, &'static str> {
        let (resource, sampler) = plan.inst_res.get(&ins.pc).copied().ok_or("probe_instruction_resource_unresolved")?;
        match self.entries.get(resource) {
            Some(Input::Buffer { desc, range, texel, written, .. }) => {
                let name = ins.name().ok_or("probe_buffer_opcode_unproved")?;
                if !matches!(ins.enc, Enc::Mubuf | Enc::Mtbuf) || ins.buf_idxen() || ins.buf_offen()
                    || ins.buf_soffset() != 128 || translate::preflight::buffer_lds_tfe(ins)
                    || name.contains("store") && !written {
                    return Err("probe_buffer_access_has_no_static_byte_range");
                }
                let offset = u64::from(ins.buf_offset());
                let (width, align) = if let Some(view) = texel {
                    if !name.contains("_format_") { return Err("probe_formatted_buffer_mixed_raw_access_unproved"); }
                    (u64::from(view.info.stride), u64::from(view.info.stride))
                } else {
                    let width = match name {
                        "buffer_load_dword" | "buffer_store_dword" => 4,
                        "buffer_load_dwordx2" | "buffer_store_dwordx2" => 8,
                        "buffer_load_dwordx3" | "buffer_store_dwordx3" => 12,
                        "buffer_load_dwordx4" | "buffer_store_dwordx4" => 16,
                        _ => return Err("probe_raw_buffer_opcode_unproved"),
                    };
                    (width, 4)
                };
                // RDNA2 ISA 8.1.5 Tables 34–35: index is zero, and the
                // only address term is the immediate. Prove the complete
                // access inside both the held bytes and any offset check.
                if offset % align != 0 || offset + width > range.len || desc.oob_select == 0 && offset >= u64::from(desc.stride) {
                    return Err("probe_buffer_access_outside_proved_bytes");
                }
            }
            Some(Input::Image { spec, .. }) => {
                let paired = sampler.is_some_and(|i| matches!(self.entries.get(i), Some(Input::Sampler(_))));
                image_access(spec, ins, prefix, paired)?;
            }
            _ => return Err("probe_instruction_resource_binding_unproved"),
        }
        Ok(u32::from(ins.vdst()))
    }

    pub(super) fn uses_samplers(&self) -> bool {
        self.entries.iter().any(|entry| matches!(entry, Input::Sampler(_)))
    }

    pub(super) fn needs_capture(&self) -> bool {
        self.entries.iter().any(|entry| matches!(entry,
            Input::Buffer { source: Source::DeviceBuffer(_), .. } | Input::Image { source: Source::DeviceImage(_), .. }))
    }

    pub(super) fn texel_classes(&self) -> Vec<Option<NumClass>> {
        self.entries.iter().map(|entry| match entry {
            Input::Buffer { texel: Some(t), .. } => Some(t.class),
            _ => None,
        }).collect()
    }

    pub(super) fn record(&mut self, rec: &mut dyn Recorder) {
        if super::UNCONFIRMED_BATCH.load(std::sync::atomic::Ordering::Acquire) {
            self.capture_error = Some(super::IN_FLIGHT_UNKNOWN);
            return;
        }
        for entry in &mut self.entries {
            if let Err(why) = entry.record(rec) {
                // A partial batch keeps the already recorded allocations
                // alive until the recorder has finished with them.
                self.capture_error = Some(why);
                return;
            }
        }
    }

    pub(super) fn abandon_unfenced_copies(self) {
        for entry in self.entries {
            if let Input::Image { source: Source::Captured(buffer), .. }
                | Input::Buffer { source: Source::Captured(buffer), .. } = entry
            {
                // Vulkan vkDestroyBuffer-buffer-00922: submitted uses must
                // have completed. The frame has no completion proof here.
                super::UNCONFIRMED_BATCH.store(true, std::sync::atomic::Ordering::Release);
                std::mem::forget(buffer);
            }
        }
    }

    pub(super) fn prepare(self, c: &'static device::Ctx, uniform_data: &mut [u32], plan: &Plan, samplers: &mut SamplerCache) -> Result<Vec<Bound>, &'static str> {
        if let Some(why) = self.capture_error { return Err(why); }
        let base = translate::res_info_offset(plan) as usize;
        self.entries.into_iter().enumerate().map(|(i, entry)| {
            let at = base + i * translate::RES_INFO_DWORDS as usize;
            let words = &mut uniform_data[at..at + translate::RES_INFO_DWORDS as usize];
            match entry {
                Input::Buffer { desc, range, source, texel, written } => {
                    let buffer = source.prepare(range.len, buffer_usage(texel.as_ref()))?;
                    let mut owned = BufferBinding { buffer, range, texel: None, written, view: vk::BufferView::null(), device: &c.device };
                    words.copy_from_slice(&[0, desc.stride, range.len as u32, desc.index_limit()]);
                    if let Some(texel) = texel {
                        words.copy_from_slice(&[texel.info.bound, texel.info.stride, texel.info.count, texel.info.index_scale]);
                        owned.view = unsafe { c.device.create_buffer_view(&vk::BufferViewCreateInfo::default()
                            .buffer(owned.buffer.handle()).format(texel.format).range(texel.range), None) }
                            .map_err(vk_lost("vkCreateBufferView")).map_err(|_| "probe_private_texel_view_failed")?;
                        owned.texel = Some(texel);
                    }
                    Ok(Bound::Buffer(owned))
                }
                Input::Image { spec, source, .. } => Ok(Bound::Image(ImageBinding::create(c, spec, source)?)),
                Input::Sampler(sampler) => Ok(Bound::Sampler(samplers.get(sampler, c.limits.max_sampler_allocation_count, |s| SamplerBinding::create(c, s).map(Arc::new))?)),
            }
        }).collect()
    }
}

fn image_access(spec: &ImageSpec, ins: &Inst, prefix: &[Inst], paired: bool) -> Result<(), &'static str> {
    const UNPROVED: &str = "probe_image_address_vgpr_bytes_unproved";
    if ins.enc != Enc::Mimg || ins.mimg_a16() || ins.mimg_d16() || (ins.w0 >> 16) & 3 != 0 || ins.mimg_dmask() == 0
        || (ins.w0 >> 1) & 3 != 0 || prefix.iter().any(|i| i.branch_target().is_some()) {
        return Err(UNPROVED);
    }
    let n = match ins.mimg_dim() { 1 => 2, 3 | 5 => 3, _ => return Err(UNPROVED) };
    let value = |axis| {
        let reg = ins.mimg_addr_vgpr(axis);
        for prior in prefix.iter().rev() {
            if matches!(prior.enc, Enc::Mubuf | Enc::Mtbuf | Enc::Mimg) { return Err(UNPROVED); }
            if prior.enc == Enc::Vop1 && u32::from(prior.vdst()) == reg {
                return super::uint_constant(prior, prior.src(0)).ok_or(UNPROVED);
            }
        }
        Err(UNPROVED)
    };
    match ins.name() {
        // RDNA2 ISA 8.2.1: UNRM forces unnormalized addressing. Sample
        // only the normalized form with the native normalized sampler.
        Some(name @ ("image_sample_l" | "image_sample_lz")) if paired && !ins.mimg_unorm() => {
            for axis in 0..n + u32::from(name == "image_sample_l") {
                if !f32::from_bits(value(axis)?).is_finite() { return Err(UNPROVED); }
            }
            if ins.mimg_dim() == 3 {
                let face = f32::from_bits(value(2)?);
                let layer = (face / 8.0).floor();
                if layer < 0.0 || layer >= (spec.range.layer_count / 6) as f32 || !(0.0..6.0).contains(&(face - layer * 8.0)) {
                    return Err(UNPROVED);
                }
            }
        }
        // SPIR-V OpImageFetch does not wrap. Check all fetched coordinates
        // against the descriptor view (Vulkan Integer Texel Coordinates).
        Some(name @ ("image_load" | "image_load_mip")) if !paired && ins.mimg_unorm() && ins.mimg_dim() != 3 => {
            let lod = if name == "image_load_mip" { value(n)? } else { 0 };
            if lod >= spec.range.level_count { return Err(UNPROVED); }
            let mip = lod + spec.range.base_mip_level;
            let (w, h) = crate::gpu::native_frame::savefmt::level_extent(spec.extent.width, spec.extent.height, mip);
            if value(0)? >= w || value(1)? >= h || n == 3 && value(2)? >= spec.range.layer_count { return Err(UNPROVED); }
        }
        _ => return Err("probe_image_access_form_unproved"),
    }
    Ok(())
}

fn buffer_usage(texel: Option<&Texel>) -> vk::BufferUsageFlags {
    vk::BufferUsageFlags::STORAGE_BUFFER | match texel {
        Some(t) if t.storage => vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER,
        Some(_) => vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER,
        None => vk::BufferUsageFlags::empty(),
    }
}

impl Input {
    fn range(&self) -> Option<GuestRange> {
        match self {
            Self::Buffer { range, .. } | Self::Image { range, .. } => Some(*range),
            Self::Sampler(_) => None,
        }
    }

    fn record(&mut self, rec: &mut dyn Recorder) -> Result<(), &'static str> {
        // The caller has closed rendering and joined pending replay writes.
        // The recorder owns source dependencies and layouts, including other
        // uses of these resources later in the canonical command stream.
        let output = match self {
            Self::Buffer { range, source: source @ Source::DeviceBuffer(_), texel, .. } => {
                let Source::DeviceBuffer(src) = *source else { unreachable!() };
                if src.buffer == vk::Buffer::null() || src.len != range.len {
                    return Err("probe_buffer_copy_source_unproved");
                }
                let cmd = rec.what_if_transfer_cmd().ok_or("probe_command_time_recorder_unavailable")?;
                let d = &device::ctx().device;
                let output = Buffer::private(range.len, buffer_usage(texel.as_ref()) | vk::BufferUsageFlags::TRANSFER_DST, MAX_ALLOCATION)?;
                rec.buffer_use(src, Use::TransferSrc);
                // VkCmdCopyBuffer VUID-pRegions-00117: the captured range and
                // destination do not alias. Only the recorder can see src.
                unsafe { d.cmd_copy_buffer(cmd, src.buffer, output.handle(), &[vk::BufferCopy { src_offset: src.offset, dst_offset: 0, size: src.len }]) };
                (cmd, source, output)
            }
            Self::Image { spec, source: source @ Source::DeviceImage(_), .. } => {
                let Source::DeviceImage(image) = *source else { unreachable!() };
                let cmd = rec.what_if_transfer_cmd().ok_or("probe_command_time_recorder_unavailable")?;
                let d = &device::ctx().device;
                let usage = vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
                let output = Buffer::private(spec.bytes, usage, MAX_ALLOCATION)?;
                rec.image_use(image, COLOR, Use::TransferSrc);
                unsafe { d.cmd_copy_image_to_buffer(cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, output.handle(), &spec.copies) };
                (cmd, source, output)
            }
            _ => return Ok(()),
        };
        let (cmd, source, buffer) = output;
        // Canonical and private submissions use this same queue. This
        // dependency makes the copy visible to the upload or shader, and
        // to the host when reading untouched bytes of a writable buffer.
        let after = [vk::BufferMemoryBarrier2::default().buffer(buffer.handle()).offset(0).size(vk::WHOLE_SIZE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .src_stage_mask(vk::PipelineStageFlags2::COPY).src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::HOST_READ)];
        unsafe { device::ctx().device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&after)) };
        *source = Source::Captured(buffer);
        Ok(())
    }
}

impl Source {
    fn prepare(self, size: u64, usage: vk::BufferUsageFlags) -> Result<Buffer, &'static str> {
        match self {
            Self::Captured(buffer) => Ok(buffer),
            Self::Saved(bytes) => {
                let buffer = Buffer::private(size, usage, MAX_ALLOCATION).map_err(|_| "probe_input_allocation_unavailable")?;
                unsafe { buffer.mapped().copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()); }
                Ok(buffer)
            }
            Self::DeviceBuffer(_) | Self::DeviceImage(_) => Err("probe_command_time_resource_copy_unrecorded"),
        }
    }
}

pub(super) enum Bound {
    Buffer(BufferBinding),
    Image(ImageBinding),
    Sampler(Arc<SamplerBinding>),
}

pub(super) enum Descriptor {
    Buffer(vk::DescriptorType, vk::DescriptorBufferInfo),
    Image(vk::DescriptorType, vk::DescriptorImageInfo),
    Texel(vk::DescriptorType, vk::BufferView),
}

impl Descriptor {
    pub(super) fn ty(&self) -> vk::DescriptorType {
        match self { Self::Buffer(ty, _) | Self::Image(ty, _) | Self::Texel(ty, _) => *ty }
    }

    pub(super) fn write(&self, set: vk::DescriptorSet, binding: u32) -> vk::WriteDescriptorSet<'_> {
        let write = vk::WriteDescriptorSet::default().dst_set(set).dst_binding(binding).descriptor_type(self.ty());
        match self {
            Self::Buffer(_, info) => write.buffer_info(std::slice::from_ref(info)),
            Self::Image(_, info) => write.image_info(std::slice::from_ref(info)),
            Self::Texel(_, view) => write.texel_buffer_view(std::slice::from_ref(view)),
        }
    }
}

impl Bound {
    pub(super) fn descriptor(&self, kind: BindingKind) -> Result<Descriptor, &'static str> {
        Ok(match (self, kind) {
            (Self::Buffer(b), BindingKind::Buffer(_)) => Descriptor::Buffer(vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorBufferInfo::default().buffer(b.buffer.handle()).range(b.range.len)),
            (Self::Buffer(b), BindingKind::TexelBuffer(_)) => {
                let t = b.texel.as_ref().ok_or("probe_private_texel_binding_absent")?;
                let ty = if t.storage { vk::DescriptorType::STORAGE_TEXEL_BUFFER } else { vk::DescriptorType::UNIFORM_TEXEL_BUFFER };
                Descriptor::Texel(ty, b.view)
            }
            (Self::Image(image), BindingKind::Image(_)) => Descriptor::Image(vk::DescriptorType::SAMPLED_IMAGE,
                vk::DescriptorImageInfo::default().image_view(image.view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)),
            (Self::Sampler(s), BindingKind::Sampler(_)) => Descriptor::Image(vk::DescriptorType::SAMPLER,
                vk::DescriptorImageInfo::default().sampler(s.handle)),
            _ => return Err("probe_private_resource_binding_unproved"),
        })
    }

    pub(super) fn bytes(&self) -> u64 {
        match self { Self::Buffer(b) => b.buffer.allocation, Self::Image(i) => i.staging.allocation + i.allocation, Self::Sampler(_) => 0 }
    }

    pub(super) fn record_upload(&self, cmd: vk::CommandBuffer, stages: vk::PipelineStageFlags2) {
        if let Self::Image(image) = self { image.upload(cmd, stages); }
    }

    pub(super) fn written_bytes(&self) -> Option<(GuestRange, &[u8])> {
        if let Self::Buffer(b) = self && b.written {
            // The caller observes only after the batch's shader-to-host
            // dependency and successful fence on a coherent allocation.
            return Some((b.range, unsafe { std::slice::from_raw_parts(b.buffer.mapped(), b.range.len as usize) }));
        }
        None
    }
}

pub(super) struct BufferBinding {
    buffer: Buffer,
    range: GuestRange,
    texel: Option<Texel>,
    written: bool,
    view: vk::BufferView,
    device: &'static ash::Device,
}

impl Drop for BufferBinding {
    fn drop(&mut self) {
        if hostlife::free_allowed() { unsafe { self.device.destroy_buffer_view(self.view, None); } }
    }
}

pub(super) struct ImageBinding {
    staging: Buffer,
    spec: ImageSpec,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    allocation: u64,
    device: &'static ash::Device,
}

impl ImageBinding {
    fn create(c: &'static device::Ctx, spec: ImageSpec, source: Source) -> Result<Self, &'static str> {
        let info = spec.create_info()?;
        let offer = unsafe { c.instance.get_physical_device_image_format_properties(c.pdev, info.format, info.image_type, info.tiling, info.usage, info.flags) }
            .map_err(|_| "probe_sampled_image_format_usage_unoffered")?;
        if !image_fits(&spec, offer) { return Err("probe_sampled_image_offer_limits"); }
        let staging = source.prepare(spec.bytes, vk::BufferUsageFlags::TRANSFER_SRC)?;
        let mut made = Self { staging, spec, image: vk::Image::null(), memory: vk::DeviceMemory::null(), view: vk::ImageView::null(), allocation: 0, device: &c.device };
        let s = &made.spec;
        unsafe {
            made.image = c.device.create_image(&info, None).map_err(vk_lost("vkCreateImage")).map_err(|_| "probe_sampled_image_create_failed")?;
            let req = c.device.get_image_memory_requirements(made.image);
            if req.size > MAX_ALLOCATION.min(offer.max_resource_size) { return Err("probe_sampled_image_allocation_budget"); }
            let ty = c.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("probe_sampled_image_memory_type_absent")?;
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(made.image);
            let alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty).push_next(&mut dedicated);
            made.memory = c.device.allocate_memory(&alloc, None).map_err(vk_lost("vkAllocateMemory")).map_err(|_| "probe_sampled_image_allocation_failed")?;
            made.allocation = req.size;
            c.device.bind_image_memory(made.image, made.memory, 0).map_err(vk_lost("vkBindImageMemory")).map_err(|_| "probe_sampled_image_bind_failed")?;
            let view = vk::ImageViewCreateInfo::default().image(made.image).view_type(s.view).format(s.format)
                .subresource_range(s.range).components(s.swizzle);
            made.view = c.device.create_image_view(&view, None).map_err(vk_lost("vkCreateImageView")).map_err(|_| "probe_sampled_image_view_create_failed")?;
        }
        Ok(made)
    }

    fn upload(&self, cmd: vk::CommandBuffer, stages: vk::PipelineStageFlags2) {
        let barrier = vk::ImageMemoryBarrier2::default().image(self.image).subresource_range(self.spec.range)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
        let to_copy = [barrier.old_layout(vk::ImageLayout::UNDEFINED).new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY).dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
        let to_sample = [barrier.old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL).new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .src_stage_mask(vk::PipelineStageFlags2::COPY).src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(stages).dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)];
        unsafe {
            let d = self.device;
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_copy));
            d.cmd_copy_buffer_to_image(cmd, self.staging.handle(), self.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &self.spec.copies);
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_sample));
        }
    }
}

fn image_fits(spec: &ImageSpec, offer: vk::ImageFormatProperties) -> bool {
    let (need, max) = (spec.extent, offer.max_extent);
    need.width <= max.width && need.height <= max.height && need.depth <= max.depth
        && spec.levels <= offer.max_mip_levels && spec.layers <= offer.max_array_layers
        && spec.bytes <= offer.max_resource_size && offer.sample_counts.contains(vk::SampleCountFlags::TYPE_1)
}

impl Drop for ImageBinding {
    fn drop(&mut self) {
        if hostlife::free_allowed() {
            unsafe {
                self.device.destroy_image_view(self.view, None);
                self.device.destroy_image(self.image, None);
                self.device.free_memory(self.memory, None);
            }
        }
    }
}

/// One cache for the private batch. Each submitted job retains its sampler
/// even if its batch cannot prove completion and must keep its resources.
pub(super) struct SamplerCache<T = Arc<SamplerBinding>> {
    canonical: Option<usize>,
    states: HashMap<Sampler, T>,
}

impl<T: Clone> SamplerCache<T> {
    pub(super) fn new(canonical: Option<usize>) -> Self {
        Self { canonical, states: HashMap::new() }
    }

    fn get(&mut self, mut state: Sampler, limit: u32, create: impl FnOnce(Sampler) -> Result<T, &'static str>) -> Result<T, &'static str> {
        // Vulkan ignores compareOp with compareEnable false. Component
        // mapping is attached only to opaque black with a nonidentity map.
        if !state.spec.compare {
            state.spec.compare_func = 0;
        }
        if let Some((dst, srgb)) = state.border {
            let mapped = state.spec.border == sampler::Border::OpaqueBlack && dst & 0xfff != 0xfac;
            state.border = if mapped { Some((dst, srgb)) } else if dst & images::BORDER_INT != 0 {
                Some((0xfac | images::BORDER_INT, false))
            } else { None };
        }
        if let Some(existing) = self.states.get(&state) {
            return Ok(existing.clone());
        }
        let canonical = self.canonical.ok_or("probe_sampler_device_occupancy_unproved")?;
        // Vulkan VUID-vkCreateSampler-maxSamplerAllocationCount-04110:
        // "There must be less than ... maxSamplerAllocationCount VkSampler
        // objects currently created on the device" before vkCreateSampler.
        if canonical.saturating_add(self.states.len()) as u64 >= u64::from(limit) {
            return Err("probe_sampler_allocation_limit");
        }
        let value = create(state)?;
        self.states.insert(state, value.clone());
        Ok(value)
    }
}

pub(super) struct SamplerBinding {
    device: &'static ash::Device,
    handle: vk::Sampler,
}

impl SamplerBinding {
    fn create(c: &'static device::Ctx, s: Sampler) -> Result<Self, &'static str> {
        let mut info = sampler::create_info(&s.spec);
        let (dst, srgb) = s.border.unwrap_or((0xfac, false));
        if dst & images::BORDER_INT != 0 {
            info.border_color = match s.spec.border {
                sampler::Border::TransparentBlack => vk::BorderColor::INT_TRANSPARENT_BLACK,
                sampler::Border::OpaqueBlack => vk::BorderColor::INT_OPAQUE_BLACK,
                sampler::Border::OpaqueWhite => vk::BorderColor::INT_OPAQUE_WHITE,
            };
        }
        let mut mapping;
        let dst = dst & 0xfff;
        if s.spec.border == sampler::Border::OpaqueBlack && dst != 0xfac {
            if !device::border_color_swizzle() { return Err("probe_sampler_border_swizzle_unoffered"); }
            mapping = vk::SamplerBorderColorComponentMappingCreateInfoEXT::default().srgb(srgb)
                .components(images::swizzle_of(dst).ok_or("probe_sampler_border_components_unproved")?);
            info = info.push_next(&mut mapping);
        }
        let handle = unsafe { c.device.create_sampler(&info, None) }.map_err(vk_lost("vkCreateSampler"))
            .map_err(|_| "probe_private_sampler_create_failed")?;
        Ok(Self { device: &c.device, handle })
    }
}

impl Drop for SamplerBinding {
    fn drop(&mut self) {
        if hostlife::free_allowed() { unsafe { self.device.destroy_sampler(self.handle, None); } }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_sampler_cache_reuses_compatible_objects_at_the_device_limit() {
        let state = Sampler {
            spec: sampler::SamplerSpec {
                addr: [sampler::Addr::Repeat; 3], mag_linear: false, min_linear: false,
                mip: sampler::Mip::Point, aniso: 0, lod_bias: 0, min_lod: 0, max_lod: 256,
                border: sampler::Border::TransparentBlack, compare: false, compare_func: 0,
                non_seamless_cube: false,
            },
            border: None,
        };
        let same = Sampler {
            spec: sampler::SamplerSpec { compare_func: 7, ..state.spec },
            border: Some((0xfac, false)),
        };
        let other = Sampler { spec: sampler::SamplerSpec { mag_linear: true, ..state.spec }, ..state };
        let mut cache = SamplerCache::new(Some(2));
        let must_not_create = |_| panic!("an unavailable or reused sampler cannot allocate");
        assert_eq!(cache.get(state, 2, must_not_create), Err("probe_sampler_allocation_limit"));
        assert_eq!(cache.get(state, 3, |_| Err("failed Vulkan allocation")), Err("failed Vulkan allocation"));
        assert_eq!(cache.get(state, 3, |_| Ok(4)), Ok(4));
        assert_eq!(cache.get(same, 3, must_not_create), Ok(4));
        assert_eq!(cache.get(other, 3, must_not_create), Err("probe_sampler_allocation_limit"));
        assert_eq!(cache.get(other, 4, |_| Ok(5)), Ok(5));
        assert_eq!(SamplerCache::new(None).get(state, 4, must_not_create), Err("probe_sampler_device_occupancy_unproved"));
    }

    #[test]
    fn private_image_forms_check_address_kind_for_every_dim() {
        let spec = ImageSpec {
            kind: vk::ImageType::TYPE_2D, view: vk::ImageViewType::TYPE_2D, flags: vk::ImageCreateFlags::empty(),
            format: vk::Format::R32_SFLOAT, extent: vk::Extent3D { width: 2, height: 2, depth: 1 }, levels: 2, layers: 6,
            range: vk::ImageSubresourceRange::default().aspect_mask(COLOR).level_count(2).layer_count(6),
            swizzle: vk::ComponentMapping::default(), copies: Vec::new(), bytes: 120,
        };
        let prefix = rdna::decode_native_program(&[0x7e00_0280, 0x7e02_0280, 0x7e04_0280, 0x7e06_0280, 0xbf81_0000]).unwrap();
        let prefix = &prefix[..4];
        // RDNA2 ISA Table 101: LOAD, LOAD_MIP, SAMPLE_L and SAMPLE_LZ.
        for (op, sample) in [(0, false), (1, false), (36, true), (39, true)] {
            for dim in 0..8 {
                for unnorm in [false, true] {
                    for paired in [false, true] {
                        let words = [(0x3c << 26) | (op << 18) | (1 << 8) | (dim << 3) | (u32::from(unnorm) << 12), 0, 0xbf81_0000];
                        let ins = &rdna::decode_native_program(&words).unwrap()[0];
                        let expect = if sample {
                            matches!(dim, 1 | 3 | 5) && !unnorm && paired
                        } else {
                            matches!(dim, 1 | 5) && unnorm && !paired
                        };
                        assert_eq!(image_access(&spec, ins, prefix, paired).is_ok(), expect, "op={op} dim={dim} unnorm={unnorm} paired={paired}");
                        assert!(image_access(&spec, ins, &[], paired).is_err());
                    }
                }
            }
        }
    }

    #[test]
    fn private_raw_access_checks_each_width_mode_and_offset_source() {
        use rdna::analysis::analyze_native;
        // RDNA2 ISA Table 99: raw load/store dword, x2, x4 and x3.
        for (op, width) in [(12, 4), (13, 8), (14, 16), (15, 12), (28, 4), (29, 8), (30, 16), (31, 12)] {
            let code = rdna::decode_native_program(&[(0x38 << 26) | (op << 18), 0x8000_0000, 0xbf81_0000]).unwrap();
            let plan = analyze_native(&code, 4, 0, &Default::default());
            let direction = op >= 28;
            for oob in 0..4 {
                let desc = Vsharp::decode(&[0x1000, 8 << 16, if oob <= 1 { 2 } else { 16 }, oob << 28]);
                let inputs = GraphicsInputs { entries: vec![Input::Buffer { desc, range: descriptor_range(desc),
                    source: Source::Saved(vec![0; 16]), texel: None, written: direction }], capture_error: None };
                for offset in [0, 1, 4, 8, 12, 16] {
                    for flags in [0, 1 << 12, 1 << 13, 3 << 12] {
                        for soffset in [128, 129] {
                            let ins = Inst { w0: code[0].w0 | offset | flags, w1: soffset << 24, ..code[0] };
                            let expect = offset % 4 == 0 && offset + width <= 16 && (oob != 0 || offset < 8)
                                && flags == 0 && soffset == 128;
                            assert_eq!(inputs.instruction(&ins, &[], &plan).is_ok(), expect,
                                "op={op} oob={oob} offset={offset} flags={flags:#x} soffset={soffset}");
                        }
                    }
                }
            }
        }
    }
}
