//! The sample-masked attachment pass of the multisample handoff (fixm6alias4m, ALIAS-12F): where a device has no `shaderStorageImageMultisample`, the
//! guest's bytes reach one sample of an unsigned integer colour image by a draw whose sample mask is that sample (`rdna::kernels::msaa_guest_fragment`).
//!
//! Vulkan, Fragment Operations, "Sample Mask Test": "the coverage mask of a fragment is ANDed with `pSampleMask`" (`VkPipelineMultisampleStateCreateInfo`),
//! so one full-screen triangle with mask `1 << s` writes the sample s of every pixel of the render area and no other, and with a load op of LOAD the
//! other samples keep their contents. An integer colour output is written to an integer attachment as it is (no conversion), and the fragment shader
//! gives the element's dwords: the same address rule as the compute kernels (`msaa_guest_store`), `gl_FragCoord` for (x, y). No sample shading, no `SampleId`:
//! the one-sample-per-draw route needs no optional feature, only that the device lists the sample count for integer attachments
//! (`framebufferIntegerColorSampleCounts`) and the attachment itself (`msaaroute::device_caps`).
//!
//! Cost: one rendering instance per (layer) and one draw of 3 vertices per sample, `samples x width x height` fragment invocations, the same bytes as the
//! compute route; a pipeline per (integer format, sample count, sample) made when first used, only on a device that takes this route.

use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::hostlife::vk_lost;
use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

struct Shared {
    layout: vk::PipelineLayout,
    vertex: vk::ShaderModule,
    fragment: vk::ShaderModule,
}

fn shared() -> Result<&'static Shared, &'static str> {
    static SHARED: OnceLock<Result<Shared, String>> = OnceLock::new();
    SHARED
        .get_or_init(|| {
            let c = crate::gpu::vk::try_ctx().ok_or_else(|| "no device".to_string())?;
            if !c.device_addresses {
                return Err("no buffer device addresses".to_string());
            }
            unsafe {
                let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::FRAGMENT, offset: 0, size: 4 * rdna::kernels::MSAA_GUEST_PC_WORDS as u32 }];
                let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None)
                    .map_err(vk_lost("vkCreatePipelineLayout")).map_err(|e| format!("msaa attach layout: {e}"))?;
                let vcode = rdna::kernels::depth_restore::vertex();
                let vertex = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vcode), None, Site::Exec).map_err(|e| format!("msaa attach vertex: {e}"))?;
                let fcode = rdna::kernels::msaa_guest_fragment();
                let fragment = match c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&fcode), None, Site::Exec) {
                    Ok(f) => f,
                    Err(e) => {
                        c.device.destroy_shader_module(vertex, None);
                        return Err(format!("msaa attach fragment: {e}"));
                    }
                };
                Ok(Shared { layout, vertex, fragment })
            }
        })
        .as_ref()
        .map_err(|e| {
            crate::warn!("native_frame: the multisample attachment pass is unavailable: {e}");
            name::IMAGE_MSAA_STORAGE
        })
}

/// Whether the attachment pass can run on this device: buffer addresses and the two shader modules (made once).
pub(in crate::gpu::native_frame::images) fn available() -> bool {
    shared().is_ok()
}

type Pipes = Mutex<HashMap<(i32, u32, u32), vk::Pipeline>>;

/// The pipeline writing sample `sample` of an image of `samples` fragments through an attachment of the unsigned integer `format`, made once.
fn pipeline_of(format: vk::Format, samples: u32, sample: u32) -> Result<(vk::Pipeline, vk::PipelineLayout), &'static str> {
    static PIPES: OnceLock<Pipes> = OnceLock::new();
    let sh = shared()?;
    let flag = msaaimg::count_flag(samples).ok_or(name::IMAGE_MSAA_SAMPLES)?;
    let mut pipes = PIPES.get_or_init(Default::default).lock().unwrap();
    if let Some(&p) = pipes.get(&(format.as_raw(), samples, sample)) {
        return Ok((p, sh.layout));
    }
    let c = ctx();
    let stages = [
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(sh.vertex).name(c"main"),
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(sh.fragment).name(c"main"),
    ];
    let vertex = vk::PipelineVertexInputStateCreateInfo::default();
    let input = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
    // Vulkan, Sample Mask Test: bit i of the mask is sample i.
    let masks = [1u32 << sample];
    let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(flag).sample_mask(&masks);
    let ds = vk::PipelineDepthStencilStateCreateInfo::default();
    let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
    let writes = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&writes);
    let formats = [format];
    let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
    let info = vk::GraphicsPipelineCreateInfo::default().stages(&stages)
        .vertex_input_state(&vertex).input_assembly_state(&input).viewport_state(&viewport).rasterization_state(&raster)
        .multisample_state(&multisample).depth_stencil_state(&ds).color_blend_state(&blend).dynamic_state(&dynamic)
        .layout(sh.layout).push_next(&mut rendering);
    match unsafe { c.device.work_graphics_pipelines(vk::PipelineCache::null(), &[info], None, Site::Exec) } {
        Ok(p) => {
            pipes.insert((format.as_raw(), samples, sample), p[0]);
            Ok((p[0], sh.layout))
        }
        Err((partial, e)) => {
            crate::warn!("native_frame: multisample attachment pipeline {format:?} x{samples} sample {sample}: {e:?}");
            for p in partial.into_iter().filter(|p| *p != vk::Pipeline::null()) {
                unsafe { c.device.destroy_pipeline(p, None) };
            }
            Err(name::IMAGE_MSAA_STORAGE)
        }
    }
}

/// One layer to write: the colour attachment view (an array view of that one layer, in the unsigned integer format), the guest layer and one set of the
/// layout's words per sample (`MsaaLayout::plane_words`, or the linear words of a plane buffer).
#[derive(Clone, Debug)]
pub(in crate::gpu::native_frame::images) struct AttachJob {
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub samples: u32,
    pub width: u32,
    pub height: u32,
    pub addr: u64,
    /// The bytes between the guest address of one sample's words and the next's (see `msaamove`).
    pub step: u64,
    pub words: Vec<[u32; 28]>,
}

impl AttachJob {
    /// The push constants of the draw of sample `sample` (`rdna::kernels::msaa_guest_fragment`): the layer is the view's, 0 here.
    pub fn push_constants(&self, sample: u32) -> [u32; 32] {
        msaaimg::GuestJob { view: self.view, addr: self.addr + u64::from(sample) * self.step, words: self.words[sample as usize], layer: 0, sample }.push_constants()
    }
}

/// Records the passes of `jobs` into `cb` (outside a rendering instance; the image is in `COLOR_ATTACHMENT_OPTIMAL`, the caller's `image_use` of
/// `Use::Color`): per job one rendering instance with LOAD and STORE (the samples a draw does not write keep their contents) and one draw of three
/// vertices per sample under that sample's mask. Cost: see the module text. Graphics-only work (VUID-vkCmdBeginRendering-commandBuffer-cmdpool): `cb` must be a
/// graphics pool's, so the only caller, `msaamove::attach_pass`, records it inside a `graphics_scoped` scope (a graphics side batch on a live compute queue).
pub(in crate::gpu::native_frame::images) fn record_store(cb: vk::CommandBuffer, jobs: &[AttachJob]) -> Result<(), &'static str> {
    let c = ctx();
    // Every pipeline is made before the first command is recorded: a refusal leaves nothing half recorded.
    let mut all = Vec::with_capacity(jobs.len());
    for j in jobs {
        let mut pipes = Vec::with_capacity(j.samples as usize);
        for s in 0..j.samples {
            pipes.push(pipeline_of(j.format, j.samples, s)?);
        }
        all.push(pipes);
    }
    for (j, pipes) in jobs.iter().zip(all) {
        let attachment = [vk::RenderingAttachmentInfo::default().image_view(j.view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE)];
        let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: j.width, height: j.height } };
        let info = vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&attachment);
        let viewport = [vk::Viewport::default().width(j.width as f32).height(j.height as f32).min_depth(0.0).max_depth(1.0)];
        let scissor = [area];
        unsafe {
            c.device.cmd_begin_rendering(cb, &info);
            for (s, &(pipeline, layout)) in pipes.iter().enumerate() {
                c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipeline);
                c.device.cmd_set_viewport(cb, 0, &viewport);
                c.device.cmd_set_scissor(cb, 0, &scissor);
                let bytes: Vec<u8> = j.push_constants(s as u32).iter().flat_map(|w| w.to_le_bytes()).collect();
                c.device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::FRAGMENT, 0, &bytes);
                c.device.cmd_draw(cb, 3, 1, 0, 0);
            }
            c.device.cmd_end_rendering(cb);
        }
    }
    Ok(())
}
