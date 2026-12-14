//! A tessellated draw on the device through the draw lane's own recording (rows COVVGT-0007, COVVGT-0008, COVVGT-0012): `draw::tess::pre_chunk` over the lane's
//! sink and `VkDraw`'s shader objects run the hull pass as a compute dispatch (`hull.rs`), order its writes before the generated vertex and control stages
//! and the game's domain program, and draw the patches through the card's tessellator into a small target. `run_shipping_route` is the shared body of the ignored real-program test
//! (`direct::store::wholeset_tess_real`); `reference` draws the same triangle with a plain vertex stage for the pixel comparison. A machine with no Vulkan
//! device skips by name. Run in a process of its own.

use super::bindless;
use super::draw::tess::{self, Chunk};
use super::draw::tess_form::TessForm;
use super::hull::{self, Hull, Ids};
use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
use crate::gpu::vk as gvk;
use ash::vk;
use rdna::translate::tess as rt;
use rspirv::binary::Assemble;
use rspirv::dr::Builder;
use rspirv::spirv;
use std::io::{self, Write};

pub(crate) const WIDTH: u32 = 64;
pub(crate) const HEIGHT: u32 = 64;

fn progress(draw: &str, step: &str) {
    let mut stderr = io::stderr().lock();
    let _ = writeln!(stderr, "tess draw {draw}: {step}");
    let _ = stderr.flush();
}

/// A host-visible buffer with a device address (the target's readback, the blocks, the rings of a test).
pub(crate) struct HostBuf {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u8,
    pub addr: u64,
    pub size: usize,
}

impl HostBuf {
    pub fn new(size: usize) -> HostBuf {
        let c = gvk::ctx();
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        let (buf, mem, ptr) = c.host_buffer(size as u64, usage).expect("host buffer");
        let b = HostBuf { buf, mem, ptr, addr: c.buffer_address(buf), size };
        b.write(&vec![0u8; size]);
        b
    }

    pub fn write(&self, bytes: &[u8]) {
        assert!(bytes.len() <= self.size);
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr, bytes.len()) };
    }

    pub fn words(&self) -> Vec<u32> {
        let mut v = vec![0u32; self.size / 4];
        unsafe { std::ptr::copy_nonoverlapping(self.ptr, v.as_mut_ptr() as *mut u8, self.size / 4 * 4) };
        v
    }
}

impl Drop for HostBuf {
    fn drop(&mut self) {
        let c = gvk::ctx();
        unsafe {
            c.device.unmap_memory(self.mem);
            c.device.destroy_buffer(self.buf, None);
            c.device.free_memory(self.mem, None);
        }
    }
}

fn bytes_of(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

pub(crate) fn device() -> Option<&'static gvk::Ctx> {
    // (The shader-object device is the draw path's; it is asked for before the context exists.)
    crate::gpu::native_pass::direct::device::enable_tool();
    if let Err(e) = gvk::init() {
        eprintln!("tess draw device test skipped: no Vulkan device ({e})");
        return None;
    }
    if let Err(e) = bindless::table().map(|_| ()) {
        eprintln!("tess draw device test skipped: no bindless table ({e})");
        return None;
    }
    let c = gvk::ctx();
    if unsafe { c.instance.get_physical_device_features(c.pdev) }.tessellation_shader == 0 {
        eprintln!("tess draw device test skipped: the device does not offer tessellationShader");
        return None;
    }
    if !c.direct.as_ref().is_some_and(|d| d.capabilities.tessellation) {
        eprintln!("tess draw device test skipped: the shader-object device does not enable tessellation");
        return None;
    }
    Some(gvk::ctx())
}

// ---- the test's own shader stages (a flat colour, and the plain vertex stage of the reference) --------------------------------------

/// A fragment stage that writes one opaque colour to Location 0.
pub(crate) fn flat_fragment() -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let f32t = b.type_float(32, None);
    let v4 = b.type_vector(f32t, 4);
    let p_out = b.type_pointer(None, spirv::StorageClass::Output, v4);
    let out = b.variable(p_out, None, spirv::StorageClass::Output, None);
    b.decorate(out, spirv::Decoration::Location, [rspirv::dr::Operand::LiteralBit32(0)]);
    let fn_ty = b.type_function(void, []);
    let func = b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty).unwrap();
    b.begin_block(None).unwrap();
    let (one, zero) = (b.constant_bit32(f32t, 1f32.to_bits()), b.constant_bit32(f32t, 0));
    let colour = b.composite_construct(v4, None, [one, zero, zero, one]).unwrap();
    b.store(out, colour, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(spirv::ExecutionModel::Fragment, func, "main", [out]);
    b.execution_mode(func, spirv::ExecutionMode::OriginUpperLeft, []);
    b.module().assemble()
}

/// A vertex stage that draws a triangle at three fixed clip positions by `VertexIndex` (the reference of the tessellated draw's one triangle).
pub(crate) fn reference_vertex(positions: [[f32; 4]; 3]) -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let (f32t, u32t, i32t) = (b.type_float(32, None), b.type_int(32, 0), b.type_int(32, 1));
    let v4 = b.type_vector(f32t, 4);
    let three = b.constant_bit32(u32t, 3);
    let arr = b.type_array(v4, three);
    let consts: Vec<_> = positions
        .iter()
        .map(|p| {
            let c: Vec<_> = p.iter().map(|v| b.constant_bit32(f32t, v.to_bits())).collect();
            b.constant_composite(v4, c)
        })
        .collect();
    let table = b.constant_composite(arr, consts);
    let p_priv_arr = b.type_pointer(None, spirv::StorageClass::Private, arr);
    let tbl = b.variable(p_priv_arr, None, spirv::StorageClass::Private, Some(table));
    let p_priv_v4 = b.type_pointer(None, spirv::StorageClass::Private, v4);
    let p_in_i32 = b.type_pointer(None, spirv::StorageClass::Input, i32t);
    let vid = b.variable(p_in_i32, None, spirv::StorageClass::Input, None);
    b.decorate(vid, spirv::Decoration::BuiltIn, [rspirv::dr::Operand::BuiltIn(spirv::BuiltIn::VertexIndex)]);
    let p_out = b.type_pointer(None, spirv::StorageClass::Output, v4);
    let pos = b.variable(p_out, None, spirv::StorageClass::Output, None);
    b.decorate(pos, spirv::Decoration::BuiltIn, [rspirv::dr::Operand::BuiltIn(spirv::BuiltIn::Position)]);
    let fn_ty = b.type_function(void, []);
    let func = b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty).unwrap();
    b.begin_block(None).unwrap();
    let id = b.load(i32t, None, vid, None, []).unwrap();
    let at = b.access_chain(p_priv_v4, None, tbl, [id]).unwrap();
    let v = b.load(v4, None, at, None, []).unwrap();
    b.store(pos, v, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(spirv::ExecutionModel::Vertex, func, "main", [vid, pos]);
    b.module().assemble()
}

// ---- the target ------------------------------------------------------------------------------------------------------------------

struct Target {
    image: vk::Image,
    view: vk::ImageView,
    mem: vk::DeviceMemory,
    read: HostBuf,
}

impl Target {
    fn new(c: &gvk::Ctx) -> Target {
        unsafe {
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .extent(vk::Extent3D { width: WIDTH, height: HEIGHT, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            let image = c.device.create_image(&info, None).expect("image");
            let req = c.device.get_image_memory_requirements(image);
            let mem = c.alloc_buffer_mem(req, vk::MemoryPropertyFlags::DEVICE_LOCAL).expect("image memory");
            c.device.bind_image_memory(image, mem, 0).expect("bind image");
            let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
            let view = c
                .device
                .create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(vk::Format::R8G8B8A8_UNORM).subresource_range(range), None)
                .expect("view");
            Target { image, view, mem, read: HostBuf::new((WIDTH * HEIGHT * 4) as usize) }
        }
    }

    /// UNDEFINED to GENERAL, then a clear to transparent black (the layout every later use takes).
    unsafe fn clear(&self, c: &gvk::Ctx, cb: vk::CommandBuffer) {
        let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let to_general = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(self.image)
            .subresource_range(range);
        unsafe {
            c.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &[to_general]);
            c.device.cmd_clear_color_image(cb, self.image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: [0.0; 4] }, &[range]);
            let memory = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE);
            c.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::DependencyFlags::empty(), &[memory], &[], &[]);
        }
    }

    /// The pixels into the readback buffer.
    unsafe fn copy_out(&self, c: &gvk::Ctx, cb: vk::CommandBuffer) {
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
            .image_extent(vk::Extent3D { width: WIDTH, height: HEIGHT, depth: 1 });
        unsafe {
            let memory = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            c.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[memory], &[], &[]);
            c.device.cmd_copy_image_to_buffer(cb, self.image, vk::ImageLayout::GENERAL, self.read.buf, &[region]);
            let host = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
            c.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[host], &[], &[]);
        }
    }

    unsafe fn begin(&self, c: &gvk::Ctx, cb: vk::CommandBuffer) {
        let attachment = [vk::RenderingAttachmentInfo::default()
            .image_view(self.view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: WIDTH, height: HEIGHT } };
        unsafe {
            c.device.cmd_set_viewport(cb, 0, &[vk::Viewport { x: 0.0, y: 0.0, width: WIDTH as f32, height: HEIGHT as f32, min_depth: 0.0, max_depth: 1.0 }]);
            c.device.cmd_set_scissor(cb, 0, &[area]);
            c.device.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&attachment));
        }
    }

    /// Only the rendering instance (the state commands are the caller's: a shader-object draw sets its own viewport and scissor with their counts).
    unsafe fn begin_rendering(&self, c: &gvk::Ctx, cb: vk::CommandBuffer) {
        let attachment = [vk::RenderingAttachmentInfo::default()
            .image_view(self.view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: WIDTH, height: HEIGHT } };
        unsafe { c.device.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&attachment)) };
    }

    fn readback(&self, draw: &str) -> Vec<u8> {
        progress(draw, "readback");
        let rgba = self.read.words().into_iter().flat_map(u32::to_le_bytes).collect();
        progress(draw, "readback complete");
        rgba
    }
}

impl Drop for Target {
    fn drop(&mut self) {
        let c = gvk::ctx();
        unsafe {
            c.device.destroy_image_view(self.view, None);
            c.device.destroy_image(self.image, None);
            c.device.free_memory(self.mem, None);
        }
    }
}

fn stage<'a>(c: &gvk::Ctx, module: vk::ShaderModule, kind: vk::ShaderStageFlags) -> vk::PipelineShaderStageCreateInfo<'a> {
    let _ = c;
    vk::PipelineShaderStageCreateInfo::default().stage(kind).module(module).name(c"main")
}

unsafe fn graphics_pipeline(
    c: &gvk::Ctx, layout: vk::PipelineLayout, stages: &[vk::PipelineShaderStageCreateInfo<'_>], topology: vk::PrimitiveTopology, patch_points: Option<u32>,
) -> vk::Pipeline {
    let vin = vk::PipelineVertexInputStateCreateInfo::default();
    let asm = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology);
    let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let rs = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blend_attachment = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachment);
    let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
    let formats = [vk::Format::R8G8B8A8_UNORM];
    let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
    let tess_state = vk::PipelineTessellationStateCreateInfo::default().patch_control_points(patch_points.unwrap_or(1));
    let mut info = vk::GraphicsPipelineCreateInfo::default()
        .stages(stages)
        .vertex_input_state(&vin)
        .input_assembly_state(&asm)
        .viewport_state(&vp)
        .rasterization_state(&rs)
        .multisample_state(&ms)
        .color_blend_state(&blend)
        .dynamic_state(&dy)
        .layout(layout)
        .push_next(&mut rendering);
    if patch_points.is_some() {
        info = info.tessellation_state(&tess_state);
    }
    unsafe { c.device.work_graphics_pipelines(vk::PipelineCache::null(), &[info], None, Site::Test).map_err(|(_, e)| e).expect("graphics pipeline")[0] }
}

unsafe fn submit(c: &gvk::Ctx, draw: &str, build: impl FnOnce(vk::CommandBuffer)) {
    unsafe {
        progress(draw, "create command buffer");
        let pool = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None).expect("pool");
        let cb = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).expect("cb")[0];
        c.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("begin");
        progress(draw, "record commands");
        build(cb);
        progress(draw, "end command buffer");
        c.device.end_command_buffer(cb).expect("end");
        let cbs = [cb];
        progress(draw, "submit");
        let queue = c.queue.lock();
        c.device.queue_submit(*queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], vk::Fence::null()).expect("submit");
        progress(draw, "wait for queue");
        c.device.queue_wait_idle(*queue).expect("wait");
        progress(draw, "queue idle");
        drop(queue);
        c.device.destroy_command_pool(pool, None);
    }
}

/// The reference: the same triangle drawn by a plain vertex stage into a fresh target. The RGBA bytes of the target.
pub(crate) fn reference(c: &gvk::Ctx, positions: [[f32; 4]; 3]) -> Vec<u8> {
    progress("reference", "create target");
    let target = Target::new(c);
    unsafe {
        progress("reference", "create shaders");
        let vs = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&reference_vertex(positions)), None, Site::Test).expect("vertex module");
        let fs = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&flat_fragment()), None, Site::Test).expect("fragment module");
        let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None).expect("pipeline layout");
        let stages = [stage(c, vs, vk::ShaderStageFlags::VERTEX), stage(c, fs, vk::ShaderStageFlags::FRAGMENT)];
        progress("reference", "create graphics pipeline");
        let pipe = graphics_pipeline(c, layout, &stages, vk::PrimitiveTopology::TRIANGLE_LIST, None);
        submit(c, "reference", |cb| {
            target.clear(c, cb);
            target.begin(c, cb);
            c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
            c.device.cmd_draw(cb, 3, 1, 0, 0);
            c.device.cmd_end_rendering(cb);
            target.copy_out(c, cb);
        });
        c.device.destroy_pipeline(pipe, None);
        c.device.destroy_pipeline_layout(layout, None);
        c.device.destroy_shader_module(vs, None);
        c.device.destroy_shader_module(fs, None);
    }
    target.readback("reference")
}

// ---- the route -------------------------------------------------------------------------------------------------------------------

/// What the route runs: the hull pass (`hull::hull_of`) with its translated module and plan, the SGPR data of its user words, the domain program's
/// module and SGPR data, and the draw's form.
pub(crate) struct RouteIn<'a> {
    pub hull: &'a Hull,
    pub hull_spirv: &'a [u32],
    pub hull_plan: &'a rdna::analysis::Plan,
    /// The HS program's user words (as `hull::sgpr_data` takes them).
    pub hull_user: &'a [u32],
    pub tes_spirv: &'a [u32],
    /// The domain stage's SGPR data (its device address goes into the draw's block; the words are what its translation reads).
    pub tes_sgpr: &'a [u32],
    pub form: TessForm,
    pub rings: rt::RingPlan,
    pub count: u32,
    pub instances: u32,
}

/// Runs the route through the code the draw lane ships: the engine's rings and shader objects from `VkDraw` (`tess_rings`, `tess_object`), the steps before
/// each chunk from `tess::pre_chunk` over the lane's own sink (`tess::LaneSink`: the chunk's upload, the hull dispatch, the barriers), the chunk's block from
/// `TessStep::upload_block`, and the lane's draw calls (`bind_tess_shaders`, `tess_state`, `draw`) under the whole state the lane sets (`set_state`). The
/// domain program and the pixel stage are shader objects made as the store makes them (`create_words_stage`). The RGBA bytes of the target and the log of
/// the order the steps recorded in. `Err` is the refusal's name from the plan or a step.
pub(crate) fn run_shipping_route(c: &'static gvk::Ctx, input: &RouteIn<'_>) -> Result<(Vec<u8>, Vec<String>), &'static str> {
    use super::draw::tess::{LaneSink, ObjectKind, TessStep};
    use super::draw::{DrawDevice, VkDraw};
    use super::stagedecode::HullPass;
    use crate::gpu::native_pass::direct::shaders::Interface;
    use std::sync::Arc;
    progress("shipping", "plan patches");
    let plan = tess::plan(&input.form, input.rings, tess::Shape { count: input.count, instances: input.instances, first_instance: 0 })?.expect("a draw with patches");
    let chunks: Vec<(u32, u32)> = plan.chunks().collect();
    progress("shipping", "create target and buffers");
    let target = Target::new(c);
    let holes = HostBuf::new(1 << 16);
    let tes_sgpr = HostBuf::new(input.tes_sgpr.len().max(16) * 4);
    tes_sgpr.write(&bytes_of(input.tes_sgpr));
    progress("shipping", "create draw device and rings");
    let mut dev = VkDraw::new().map_err(|_| "tess_device_unsupported")?;
    let direct = c.direct.as_ref().ok_or("tess_device_unsupported")?;
    let ring = dev.tess_rings()?;
    progress("shipping", "create hull shader");
    let hull_object = dev.tess_object(ObjectKind::Hull, input.hull_spirv, input.hull.spec.wave64)?;
    progress("shipping", "create generated shaders");
    let vs = dev.tess_object(ObjectKind::Vertex, &rt::tess_vs(rdna::translate::push_sgpr_addr_offset(rdna::translate::Stage::Vertex)), false)?;
    let tcs = dev.tess_object(ObjectKind::Control, &rt::tess_tcs(input.form.modes, input.form.config.patches), false)?;
    // Copy the layout once. Holding the table guard across set_layout() or binding would lock it twice.
    let layouts = [bindless::set_layout().expect("set layout")];
    let interface = Interface { set_layouts: &layouts, push_ranges: bindless::push_range(), layout_generation: 0 };
    progress("shipping", "create domain and pixel shaders");
    let (tes, fs) = unsafe {
        (
            direct.create_words_stage(&interface, vk::ShaderStageFlags::TESSELLATION_EVALUATION, vk::ShaderStageFlags::FRAGMENT, input.tes_spirv, None).expect("the domain stage object"),
            direct.create_words_stage(&interface, vk::ShaderStageFlags::FRAGMENT, vk::ShaderStageFlags::empty(), &flat_fragment(), None).expect("the pixel stage object"),
        )
    };
    progress("shipping", "create pipeline layout");
    let layout = unsafe {
        c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(bindless::push_range()), None).expect("pipeline layout")
    };
    let hull = Hull { code: input.hull.code.clone(), spec: input.hull.spec.clone(), user: input.hull.user, threads: input.hull.threads, local: input.hull.local };
    let pass = Arc::new(HullPass { hull, plan: Arc::new(input.hull_plan.clone()), spirv: input.hull_spirv.to_vec(), rings: input.rings, key: 0 });
    let mut step = TessStep {
        form: input.form, pass, user_words: input.hull_user.to_vec(), plan, ids: Ids::Direct { first_vertex: 0 }, instances: input.instances, ring,
        chunk: Chunk { index: 0, first: 0, patches: 0 }, hull_sgpr: 0, block: 0, vs, tcs, hull_object,
    };
    let mut state = crate::gpu::native_pass::direct::part::EmitState::default();
    // Match the reference pipeline's rasterization and single color attachment.
    state.line_width = 1f32.to_bits();
    state.depth_clip = true;
    state.samples = vk::SampleCountFlags::TYPE_1;
    state.sample_mask = [!0; 2];
    state.color_count = 1;
    state.colors[0].write_mask = vk::ColorComponentFlags::RGBA;
    state.viewport = vk::Viewport { x: 0.0, y: 0.0, width: WIDTH as f32, height: HEIGHT as f32, min_depth: 0.0, max_depth: 1.0 }.into();
    state.scissor = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: WIDTH, height: HEIGHT } };
    let mut result: Result<(), &'static str> = Ok(());
    let mut log = Vec::new();
    unsafe { submit(c, "shipping", |cb| {
        target.clear(c, cb);
        let (mut rendering, mut ring_read) = (false, false);
        for (index, (first, patches)) in chunks.iter().copied().enumerate() {
            let chunk = Chunk { index: index as u32, first, patches };
            step.chunk = chunk;
            let mut ended = 0;
            let mut end = |_: &mut dyn DrawDevice| {
                if rendering {
                    unsafe { c.device.cmd_end_rendering(cb) };
                    rendering = false;
                    ended += 1;
                }
            };
            let mut sink = LaneSink { dev: &mut dev, end: &mut end, cb, step: &mut step, layout, hull: hull_object, seq: 0, queue: 0, ring: holes.addr };
            let before = tess::pre_chunk(&mut sink, &mut ring_read, chunk);
            log.push(format!("pre {index} ended {ended} barrier-read {ring_read}"));
            if let Err(why) = before {
                result = Err(why);
                return;
            }
            // The chunk's draw, in the lane's order: the bindless table, the whole state, the patch state, the instance, the push block with the chunk's block, the stages.
            dev.bind_bindless_set(cb, layout);
            dev.set_state(cb, None, &state);
            dev.tess_state(cb);
            unsafe { target.begin_rendering(c, cb) };
            rendering = true;
            let block = match step.upload_block(&mut dev, tes_sgpr.addr) {
                Ok(block) => block,
                Err(why) => {
                    result = Err(why);
                    return;
                }
            };
            dev.push_bindless_constants(cb, layout, [0, 0], 0, 0, holes.addr, 0, [block, 0]);
            dev.bind_tess_shaders(cb, vs, Some(fs), tcs, tes);
            dev.draw(cb, patches, 1);
            log.push(format!("draw {index} {patches}"));
        }
        if rendering {
            unsafe { c.device.cmd_end_rendering(cb) };
        }
        target.copy_out(c, cb);
    }) };
    unsafe {
        c.device.destroy_pipeline_layout(layout, None);
        direct.destroy_form(tes);
        direct.destroy_form(fs);
    }
    result.map(|()| (target.readback("shipping"), log))
}

/// How many pixels of an RGBA target are the flat colour (red channel 255).
pub(crate) fn covered(rgba: &[u8]) -> usize {
    rgba.chunks_exact(4).filter(|p| p[0] == 255).count()
}
