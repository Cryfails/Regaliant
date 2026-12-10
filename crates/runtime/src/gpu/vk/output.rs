//! The live present's output pass: the frame's sRGB encode and red-blue swizzle, in one compute dispatch, only for a display word that
//! needs them (`offscreen::Decision::needs_output_pass`).
//!
//! The frame (after the present's halvings) is blitted at the size it is shown into an `R16G16B16A16_SFLOAT` storage image (a blit
//! converts from any display layout: unorm values to float, linear filtering of the linear values), the kernel
//! (`rdna::kernels::display_output`) encodes or swaps each pixel in place, and the present blits that image on to the swapchain. The
//! encode runs before the swapchain's quantisation so a linear 10-bit or float buffer keeps its dark steps. A word that needs neither
//! has no image, no dispatch and no extra blit: [`Pass::flags`] is zero and the present does not call this file.
//!
//! Cost (per frame, only when a word asks): one blit of the shown size into the image, one compute dispatch over it (one image read and
//! one write per pixel), two barriers; the image and the pipeline are made on the first such frame and kept (a size change makes the
//! image again, after the other frames in flight).

use super::ctx;
use crate::gpu::native_frame::hostlife::vk_lost;
use super::present::imgmem::ImgMem;
use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
use ash::vk;

const FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

/// What the kernel does to a frame: the flags of `display_output`'s push constant (zero: nothing, no pass).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pass {
    pub encode_srgb: bool,
    pub swap_rb: bool,
}

impl Pass {
    /// The kernel's flag word (`rdna::kernels::DISPLAY_OUTPUT_ENCODE_SRGB`, `DISPLAY_OUTPUT_SWAP_RB`).
    pub fn flags(self) -> u32 {
        (if self.encode_srgb { rdna::kernels::DISPLAY_OUTPUT_ENCODE_SRGB } else { 0 }) | (if self.swap_rb { rdna::kernels::DISPLAY_OUTPUT_SWAP_RB } else { 0 })
    }

    /// Whether the present runs the pass.
    pub fn needed(self) -> bool {
        self.flags() != 0
    }
}

struct Img {
    image: vk::Image,
    mem: ImgMem,
    view: vk::ImageView,
}

pub struct OutputPass {
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    img: Option<(Img, u32, u32)>,
}

unsafe impl Send for OutputPass {}

impl OutputPass {
    pub unsafe fn new() -> Result<OutputPass, String> {
        let c = ctx();
        let d = &c.device;
        unsafe {
            let bindings = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)];
            let dsl = d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).map_err(vk_lost("vkCreateDescriptorSetLayout")).map_err(|e| format!("output set layout: {e}"))?;
            let pcr = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 12 }];
            let dsls = [dsl];
            let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls).push_constant_ranges(&pcr), None).map_err(vk_lost("vkCreatePipelineLayout")).map_err(|e| format!("output layout: {e}"))?;
            let code = rdna::kernels::display_output();
            let module = d.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Sharpen).map_err(|e| format!("output module: {e}"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let pipeline = d.work_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None, Site::Sharpen).map_err(|(_, e)| format!("output pipeline: {e}"))?[0];
            d.destroy_shader_module(module, None);
            let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 1 }];
            let pool = d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).map_err(vk_lost("vkCreateDescriptorPool")).map_err(|e| format!("output pool: {e}"))?;
            let set = d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&dsls)).map_err(vk_lost("vkAllocateDescriptorSets")).map_err(|e| format!("output set: {e}"))?[0];
            Ok(OutputPass { dsl, layout, pipeline, pool, set, img: None })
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
                .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::STORAGE);
            let image = c.device.create_image(&ici, None).map_err(vk_lost("vkCreateImage")).map_err(|e| e.to_string())?;
            let mem = match ImgMem::bind(c, image) {
                Ok(m) => m,
                Err(e) => {
                    c.device.destroy_image(image, None);
                    return Err(e);
                }
            };
            let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
            match c.device.create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(FORMAT).subresource_range(range), None).map_err(vk_lost("vkCreateImageView")) {
                Ok(view) => Ok(Img { image, mem, view }),
                Err(e) => {
                    c.device.destroy_image(image, None);
                    mem.release(c, image);
                    Err(e.to_string())
                }
            }
        }
    }

    unsafe fn drop_img(&mut self) {
        let c = ctx();
        if let Some((i, _, _)) = self.img.take() {
            unsafe {
                c.device.destroy_image_view(i.view, None);
                c.device.destroy_image(i.image, None);
                i.mem.release(c, i.image);
            }
        }
    }

    /// The image at `w`x`h` (`idle`: waits for frames still using the old one); returns (image, made now).
    pub unsafe fn ensure(&mut self, w: u32, h: u32, idle: impl FnOnce()) -> Result<(vk::Image, bool), String> {
        if let Some((i, iw, ih)) = &self.img {
            if (*iw, *ih) == (w, h) {
                return Ok((i.image, false));
            }
        }
        idle();
        unsafe {
            self.drop_img();
            let i = Self::image(w, h)?;
            let info = [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: i.view, image_layout: vk::ImageLayout::GENERAL }];
            let write = vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&info);
            ctx().device.update_descriptor_sets(&[write], &[]);
            let out = (i.image, true);
            self.img = Some((i, w, h));
            crate::info!("present: output pass at {w}x{h}");
            Ok(out)
        }
    }

    fn barrier(img: vk::Image, old: vk::ImageLayout, src: (vk::PipelineStageFlags, vk::AccessFlags), dst: (vk::PipelineStageFlags, vk::AccessFlags), cmd: vk::CommandBuffer) {
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let b = vk::ImageMemoryBarrier::default()
            .image(img)
            .old_layout(old)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(src.1)
            .dst_access_mask(dst.1)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .subresource_range(range);
        unsafe { ctx().device.cmd_pipeline_barrier(cmd, src.0, dst.0, vk::DependencyFlags::empty(), &[], &[], &[b]) };
    }

    /// Before the frame is blitted into the image: it goes to GENERAL, after any earlier frame's reads and writes of it.
    pub fn begin(&self, cmd: vk::CommandBuffer, fresh: bool) {
        let Some((i, _, _)) = &self.img else { return };
        let old = if fresh { vk::ImageLayout::UNDEFINED } else { vk::ImageLayout::GENERAL };
        let prior = (vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::SHADER_READ);
        Self::barrier(i.image, old, prior, (vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_WRITE), cmd);
    }

    /// The image (blitted) encoded or swapped in place, ready to be blitted from.
    pub fn record(&self, cmd: vk::CommandBuffer, pass: Pass) {
        let Some((i, w, h)) = &self.img else { return };
        let d = &ctx().device;
        Self::barrier(i.image, vk::ImageLayout::GENERAL, (vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_WRITE), (vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE), cmd);
        let mut pc = [0u8; 12];
        pc[0..4].copy_from_slice(&w.to_le_bytes());
        pc[4..8].copy_from_slice(&h.to_le_bytes());
        pc[8..12].copy_from_slice(&pass.flags().to_le_bytes());
        unsafe {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[self.set], &[]);
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            let n = rdna::kernels::DISPLAY_OUTPUT_LOCAL;
            d.cmd_dispatch(cmd, w.div_ceil(n), h.div_ceil(n), 1);
        }
        Self::barrier(i.image, vk::ImageLayout::GENERAL, (vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_WRITE), (vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_READ), cmd);
    }
}

impl Drop for OutputPass {
    fn drop(&mut self) {
        unsafe {
            self.drop_img();
            let d = &ctx().device;
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_set_layout(self.dsl, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pass_with_neither_flag_is_not_run_and_each_flag_has_its_own_bit() {
        assert!(!Pass { encode_srgb: false, swap_rb: false }.needed());
        assert_eq!(Pass { encode_srgb: true, swap_rb: false }.flags(), 1);
        assert_eq!(Pass { encode_srgb: false, swap_rb: true }.flags(), 2);
        assert_eq!(Pass { encode_srgb: true, swap_rb: true }.flags(), 3);
        assert!(Pass { encode_srgb: true, swap_rb: false }.needed() && Pass { encode_srgb: false, swap_rb: true }.needed());
    }
}
