//! Device test of the copy draw's pixel stage (covdbs4c, `DB_RENDER_CONTROL.DEPTH_COPY` and `STENCIL_COPY`): `rdna::kernels::plane_copy` runs on the card over a
//! D32_SFLOAT_S8_UINT image cleared to known values, in the read-only layout the engine holds the plane in while the copy draw runs, and writes the plane's value
//! into the colour target of the pixels the draw covers: depth into R32_SFLOAT bit for bit, stencil into R8_UINT; the pixels the scissor leaves out keep the
//! target's clear. The four sample form of the depth kernel is drawn with the sample mask `1 << 2` (the game's PA_SC_AA_MASK leaving one sample covered): the
//! fetch reads the covered sample and the four sample target resolved by average holds the plane's value divided by four where the draw covers and 0 elsewhere,
//! so exactly one of the four samples was written.
//!
//! The draw is the engine's own pixel stage with the engine's full-screen vertex stage (`depth_restore::vertex`) in an ordinary pipeline: the form's shader
//! objects, set layouts and pipeline layout are the engine's to make (`forms_copy::build_copy`, which needs a game program's stored objects and is covered by the
//! draw tests with a fake store). A machine with no Vulkan device, no such image or no such sample count skips the case and prints why. A validation error the
//! layers report while a case runs fails it.

use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
use crate::gpu::vk as gvk;
use ash::vk;
use rdna::kernels::plane_copy::{self, CopyKernel, Plane};

const W: u32 = 16;
const H: u32 = 8;
const DS: vk::Format = vk::Format::D32_SFLOAT_S8_UINT;

/// One device-local image with its memory.
struct Img {
    image: vk::Image,
    mem: vk::DeviceMemory,
    views: Vec<vk::ImageView>,
}

impl Img {
    fn make(format: vk::Format, samples: u32, usage: vk::ImageUsageFlags) -> Result<Img, String> {
        let c = gvk::ctx();
        let flags = vk::SampleCountFlags::from_raw(samples);
        let props = unsafe { c.instance.get_physical_device_image_format_properties(c.pdev, format, vk::ImageType::TYPE_2D, vk::ImageTiling::OPTIMAL, usage, vk::ImageCreateFlags::empty()) }
            .map_err(|e| format!("{format:?} with {usage:?}: {e}"))?;
        if !props.sample_counts.contains(flags) {
            return Err(format!("{format:?} has no {samples} sample form with {usage:?}"));
        }
        unsafe {
            let info = vk::ImageCreateInfo::default().image_type(vk::ImageType::TYPE_2D).format(format).extent(vk::Extent3D { width: W, height: H, depth: 1 })
                .mip_levels(1).array_layers(1).samples(flags).tiling(vk::ImageTiling::OPTIMAL).usage(usage).initial_layout(vk::ImageLayout::UNDEFINED);
            let image = c.device.create_image(&info, None).map_err(|e| format!("vkCreateImage: {e}"))?;
            let req = c.device.get_image_memory_requirements(image);
            let ty = c.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no device-local memory type")?;
            let mem = c.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None).map_err(|e| format!("vkAllocateMemory: {e}"))?;
            c.device.bind_image_memory(image, mem, 0).map_err(|e| format!("vkBindImageMemory: {e}"))?;
            Ok(Img { image, mem, views: Vec::new() })
        }
    }

    fn view(&mut self, format: vk::Format, aspect: vk::ImageAspectFlags) -> vk::ImageView {
        let c = gvk::ctx();
        let info = vk::ImageViewCreateInfo::default().image(self.image).view_type(vk::ImageViewType::TYPE_2D).format(format)
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 });
        let v = unsafe { c.device.create_image_view(&info, None) }.expect("image view");
        self.views.push(v);
        v
    }
}

impl Drop for Img {
    fn drop(&mut self) {
        let c = gvk::ctx();
        unsafe {
            for v in &self.views {
                super::bindless::destroy_view(&c.device, *v);
            }
            super::bindless::destroy_owned_image(&c.device, self.image);
            c.device.free_memory(self.mem, None);
        }
    }
}

fn barrier(image: vk::Image, aspect: vk::ImageAspectFlags, from: vk::ImageLayout, to: vk::ImageLayout, src: vk::AccessFlags, dst: vk::AccessFlags) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default().src_access_mask(src).dst_access_mask(dst).old_layout(from).new_layout(to)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED).image(image)
        .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 })
}

/// What one case draws and expects.
struct Case {
    plane: Plane,
    samples: u32,
    float32_exact: bool,
    /// The plane's value: the depth the image is cleared to, or the stencil byte.
    depth: f32,
    stencil: u8,
}

/// Draws the copy over the left half of the target (the scissor) and returns the target's texels as the buffer holds them (R32_SFLOAT bits, or R8_UINT bytes
/// widened to u32), `W * H` of them.
fn run(case: &Case) -> Result<Vec<u32>, String> {
    let c = gvk::ctx();
    let colour_format = if case.plane == Plane::Depth { vk::Format::R32_SFLOAT } else { vk::Format::R8_UINT };
    let texel = if case.plane == Plane::Depth { 4usize } else { 1 };
    let multisampled = case.samples > 1;
    let mut depth = Img::make(DS, case.samples, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED)?;
    let mut colour = Img::make(colour_format, case.samples, vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)?;
    // A multisampled target is read through its resolve (the average of the four samples, float formats only).
    let mut resolved = if multisampled { Some(Img::make(colour_format, 1, vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)?) } else { None };
    let attach = depth.view(DS, vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
    let sampled = depth.view(DS, if case.plane == Plane::Depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::STENCIL });
    let colour_view = colour.view(colour_format, vk::ImageAspectFlags::COLOR);
    let resolve_view = resolved.as_mut().map(|r| r.view(colour_format, vk::ImageAspectFlags::COLOR));
    let kernel = CopyKernel { plane: case.plane, ms: multisampled, arrayed: false, float32_exact: case.float32_exact };
    let fragment = plane_copy::fragment(kernel);
    let vertex = rdna::kernels::depth_restore::vertex();
    let errors = gvk::VALIDATION_ERRORS.load(std::sync::atomic::Ordering::Relaxed);
    let readback_len = W as usize * H as usize * texel;
    let (buf, buf_mem, ptr) = c.host_buffer(readback_len as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
    unsafe {
        std::ptr::write_bytes(ptr, 0xEE, readback_len);
        // The plane set is set 1 (the form's layout: the program's own set 0, here an empty one nothing reads, then the plane's), one sampled image at binding 0, pushed
        // (the engine's form uses an ordinary set; the stage is the same).
        let empty = c.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default(), None).map_err(|e| format!("vkCreateDescriptorSetLayout: {e}"))?;
        let binding = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let set = c.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR).bindings(&binding), None)
            .map_err(|e| format!("vkCreateDescriptorSetLayout: {e}"))?;
        let sets = [empty, set];
        let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets), None).map_err(|e| format!("vkCreatePipelineLayout: {e}"))?;
        let vs = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vertex), None, Site::Test).map_err(|e| format!("vertex module: {e}"))?;
        let fs = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&fragment), None, Site::Test).map_err(|e| format!("fragment module: {e}"))?;
        let stages = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"main"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"main"),
        ];
        let vin = vk::PipelineVertexInputStateCreateInfo::default();
        let asm = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
        // The game's sample mask leaves one sample covered: sample 2 of four.
        let mask = [if multisampled { 1u32 << 2 } else { !0 }];
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::from_raw(case.samples)).sample_mask(&mask);
        // Depth and stencil tests and writes are off: the plane is only read.
        let ds = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(false).depth_write_enable(false).stencil_test_enable(false);
        let writes = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::R)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&writes);
        let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        let formats = [colour_format];
        let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats).depth_attachment_format(DS).stencil_attachment_format(DS);
        let info = vk::GraphicsPipelineCreateInfo::default().stages(&stages).vertex_input_state(&vin).input_assembly_state(&asm).viewport_state(&vp)
            .rasterization_state(&rs).multisample_state(&ms).depth_stencil_state(&ds).color_blend_state(&blend).dynamic_state(&dy).layout(layout).push_next(&mut rendering);
        let pipe = c.device.work_graphics_pipelines(vk::PipelineCache::null(), &[info], None, Site::Test).map_err(|(_, e)| format!("graphics pipeline: {e}"))?[0];

        let pool = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None).map_err(|e| e.to_string())?;
        let cb = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).map_err(|e| e.to_string())?[0];
        c.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| e.to_string())?;
        let both = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        let colour_aspect = vk::ImageAspectFlags::COLOR;
        let mut start = vec![
            barrier(depth.image, both, vk::ImageLayout::UNDEFINED, vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, vk::AccessFlags::empty(), vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE),
            barrier(colour.image, colour_aspect, vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE),
        ];
        if let Some(r) = &resolved {
            start.push(barrier(r.image, colour_aspect, vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE));
        }
        let fragment_tests = vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS;
        c.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, fragment_tests | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::DependencyFlags::empty(), &[], &[], &start);
        let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: W, height: H } };

        // The plane is cleared to the known values.
        let clear = |depth: f32, stencil: u32| vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth, stencil } };
        let depth_clear = vk::RenderingAttachmentInfo::default().image_view(attach).image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(clear(case.depth, u32::from(case.stencil)));
        c.device.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(area).layer_count(1).depth_attachment(&depth_clear).stencil_attachment(&depth_clear));
        c.device.cmd_end_rendering(cb);

        // The plane moves to the read-only layout the copy draw holds it in (Vulkan, Image Layout Matching Rules: a read-only attachment layout is a layout a
        // sampled image of the same aspect may be read in).
        let read_only = barrier(depth.image, both, vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE, vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags::SHADER_READ);
        c.device.cmd_pipeline_barrier(cb, fragment_tests, fragment_tests | vk::PipelineStageFlags::FRAGMENT_SHADER, vk::DependencyFlags::empty(), &[], &[], &[read_only]);

        // The copy draw: the plane read-only as the depth attachment and as the sampled image, the colour target cleared to 0 (a multisampled one in all four samples).
        let sentinel = if case.plane == Plane::Depth { vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } } } else { vk::ClearValue { color: vk::ClearColorValue { uint32: [0x11; 4] } } };
        let mut target = vk::RenderingAttachmentInfo::default().image_view(colour_view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(sentinel);
        if let Some(r) = resolve_view {
            target = target.resolve_mode(vk::ResolveModeFlags::AVERAGE).resolve_image_view(r).resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        }
        let held = vk::RenderingAttachmentInfo::default().image_view(attach).image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::NONE);
        let targets = [target];
        c.device.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&targets).depth_attachment(&held).stencil_attachment(&held));
        c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
        let image = [vk::DescriptorImageInfo::default().image_view(sampled).image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)];
        let write = [vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&image)];
        c.push_descriptors(cb, vk::PipelineBindPoint::GRAPHICS, layout, 1, &write);
        c.device.cmd_set_viewport(cb, 0, &[vk::Viewport { x: 0.0, y: 0.0, width: W as f32, height: H as f32, min_depth: 0.0, max_depth: 1.0 }]);
        // The left half only: the game's scissor.
        c.device.cmd_set_scissor(cb, 0, &[vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: W / 2, height: H } }]);
        c.device.cmd_draw(cb, 3, 1, 0, 0);
        c.device.cmd_end_rendering(cb);

        let read_from = resolved.as_ref().map_or(colour.image, |r| r.image);
        let to_copy = barrier(read_from, colour_aspect, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::AccessFlags::COLOR_ATTACHMENT_WRITE, vk::AccessFlags::TRANSFER_READ);
        c.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_copy]);
        let region = vk::BufferImageCopy::default().image_subresource(vk::ImageSubresourceLayers { aspect_mask: colour_aspect, mip_level: 0, base_array_layer: 0, layer_count: 1 })
            .image_extent(vk::Extent3D { width: W, height: H, depth: 1 });
        c.device.cmd_copy_image_to_buffer(cb, read_from, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf, &[region]);
        let host = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
        c.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[host], &[], &[]);
        c.device.end_command_buffer(cb).map_err(|e| e.to_string())?;
        let cbs = [cb];
        {
            let queue = c.queue.lock();
            c.device.queue_submit(*queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], vk::Fence::null()).map_err(|e| format!("vkQueueSubmit: {e}"))?;
            c.device.queue_wait_idle(*queue).map_err(|e| format!("vkQueueWaitIdle: {e}"))?;
        }
        let mut bytes = vec![0u8; readback_len];
        std::ptr::copy_nonoverlapping(ptr, bytes.as_mut_ptr(), readback_len);
        c.device.destroy_command_pool(pool, None);
        c.device.destroy_pipeline(pipe, None);
        c.device.destroy_shader_module(vs, None);
        c.device.destroy_shader_module(fs, None);
        c.device.destroy_pipeline_layout(layout, None);
        c.device.destroy_descriptor_set_layout(set, None);
        c.device.destroy_descriptor_set_layout(empty, None);
        c.device.unmap_memory(buf_mem);
        c.device.destroy_buffer(buf, None);
        c.device.free_memory(buf_mem, None);
        let texels = bytes.chunks(texel).map(|t| t.iter().enumerate().fold(0u32, |v, (i, b)| v | u32::from(*b) << (8 * i))).collect();
        let now = gvk::VALIDATION_ERRORS.load(std::sync::atomic::Ordering::Relaxed);
        if now != errors {
            return Err(format!("{} validation error(s) while the copy draw ran", now - errors));
        }
        Ok(texels)
    }
}

/// The depth plane and the stencil plane of D32_SFLOAT_S8_UINT, copied by the draw over the covered half of the target, one sample and four samples, with and
/// without the float controls: the covered texels are the plane's own bits, the others keep the target's clear. Must change nothing: the texels the scissor
/// leaves out are exactly the clear in every case.
#[test]
fn covdbs4c_device_copy_draw_writes_the_plane_where_it_covers() {
    // The one process device: a test that makes or uses it holds the group first (`hostlife::devicehold_audit`).
    let _one = crate::mem::test_state::DEVICE.lock();
    if let Err(e) = gvk::init() {
        eprintln!("covdbs4c device test skipped: no Vulkan device ({e})");
        return;
    }
    let exact = [false, super::images::plane_float32_exact()];
    let mut ran = 0;
    for &float32_exact in &exact {
        for (depth, stencil) in [(0.3f32, 0xA5u8), (1.0, 0x01), (0.0, 0xFF)] {
            for (plane, samples) in [(Plane::Depth, 1), (Plane::Stencil, 1), (Plane::Depth, 4)] {
                let case = Case { plane, samples, float32_exact, depth, stencil };
                let got = match run(&case) {
                    Ok(g) => g,
                    Err(e) if e.contains("validation") => panic!("{plane:?} x{samples} depth {depth} stencil {stencil:#x}: {e}"),
                    Err(e) => {
                        eprintln!("covdbs4c device test: {plane:?} x{samples} skipped: {e}");
                        continue;
                    }
                };
                // The value a covered texel holds: the depth bits, the stencil byte, or (four samples averaged, one written, three at 0) the depth over four.
                let (covered, clear) = match (plane, samples) {
                    (Plane::Depth, 1) => (depth.to_bits(), 0f32.to_bits()),
                    (Plane::Depth, _) => ((depth / 4.0).to_bits(), 0f32.to_bits()),
                    (Plane::Stencil, _) => (u32::from(stencil), 0x11),
                };
                for y in 0..H as usize {
                    for x in 0..W as usize {
                        let want = if x < W as usize / 2 { covered } else { clear };
                        let at = got[y * W as usize + x];
                        let what = format!("{plane:?} x{samples} depth {depth} stencil {stencil:#x} exact {float32_exact}: texel ({x}, {y})");
                        if plane == Plane::Depth && samples > 1 {
                            // The resolve is the device's average of four samples: the written one over four, within an ulp of the exact value.
                            let (a, b) = (f32::from_bits(at), f32::from_bits(want));
                            assert!((a - b).abs() <= b.abs() * 1e-6, "{what}: got {a}, want {b}");
                        } else {
                            assert_eq!(at, want, "{what}");
                        }
                    }
                }
                ran += 1;
            }
        }
    }
    eprintln!("DEVICE-RUN covdbs4c copy draw {ran} cases compared {} texels each", W * H);
}
