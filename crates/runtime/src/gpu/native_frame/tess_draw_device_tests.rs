//! A tessellated draw on the device through the route's own order (rows COVVGT-0007, COVVGT-0008, COVVGT-0012): `draw::tess::record` over a sink that runs
//! the hull pass as a compute dispatch (`hull.rs`), orders its writes before the generated vertex and control stages and the game's domain program, and
//! draws the patches through the card's tessellator into a small target. `run_route` is the shared body of the ignored real-program test
//! (`direct::store::wholeset_tess_real`); `reference` draws the same triangle with a plain vertex stage for the pixel comparison. A machine with no Vulkan
//! device skips by name. Run in a process of its own.

use super::bindless;
use super::draw::tess::{self, Barrier, Chunk, DrawPlan, Sink};
use super::draw::tess_form::TessForm;
use super::hull::{self, Hull, Ids};
use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
use crate::gpu::vk as gvk;
use ash::vk;
use rdna::translate::tess as rt;
use rspirv::binary::Assemble;
use rspirv::dr::Builder;
use rspirv::spirv;

pub(crate) const WIDTH: u32 = 64;
pub(crate) const HEIGHT: u32 = 64;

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

unsafe fn submit(c: &gvk::Ctx, build: impl FnOnce(vk::CommandBuffer)) {
    unsafe {
        let pool = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None).expect("pool");
        let cb = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).expect("cb")[0];
        c.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("begin");
        build(cb);
        c.device.end_command_buffer(cb).expect("end");
        let cbs = [cb];
        let queue = c.queue.lock();
        c.device.queue_submit(*queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], vk::Fence::null()).expect("submit");
        c.device.queue_wait_idle(*queue).expect("wait");
        drop(queue);
        c.device.destroy_command_pool(pool, None);
    }
}

/// The reference: the same triangle drawn by a plain vertex stage into a fresh target. The RGBA bytes of the target.
pub(crate) fn reference(c: &gvk::Ctx, positions: [[f32; 4]; 3]) -> Vec<u8> {
    let target = Target::new(c);
    unsafe {
        let vs = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&reference_vertex(positions)), None, Site::Test).expect("vertex module");
        let fs = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&flat_fragment()), None, Site::Test).expect("fragment module");
        let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None).expect("pipeline layout");
        let stages = [stage(c, vs, vk::ShaderStageFlags::VERTEX), stage(c, fs, vk::ShaderStageFlags::FRAGMENT)];
        let pipe = graphics_pipeline(c, layout, &stages, vk::PrimitiveTopology::TRIANGLE_LIST, None);
        submit(c, |cb| {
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
    target.read.words().iter().flat_map(|w| w.to_le_bytes()).collect()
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

/// The sink of the route on a real device: every step of `tess::record` recorded into one command buffer.
struct GpuSink<'a> {
    c: &'static gvk::Ctx,
    cb: vk::CommandBuffer,
    input: &'a RouteIn<'a>,
    target: &'a Target,
    rings: &'a HostBuf,
    holes: &'a HostBuf,
    tes_sgpr: &'a HostBuf,
    layout: vk::PipelineLayout,
    hull_pipe: vk::Pipeline,
    draw_pipe: vk::Pipeline,
    plan: &'a DrawPlan,
    /// What each chunk's upload made (kept alive until the submit): the hull's SGPR data and its extension block, the draw's block.
    kept: Vec<HostBuf>,
    hull_sgpr: u64,
    block: u64,
    rendering: bool,
    log: Vec<String>,
}

impl Sink for GpuSink<'_> {
    fn end_rendering(&mut self) {
        if self.rendering {
            unsafe { self.c.device.cmd_end_rendering(self.cb) };
            self.rendering = false;
            self.log.push("end".into());
        }
    }

    fn upload(&mut self, chunk: Chunk) -> Result<(), &'static str> {
        let input = self.input;
        let per_instance = self.plan.per_instance_word(self.input_instances());
        let hull_chunk = hull::Chunk { first: chunk.first, patches: chunk.patches, per_instance };
        let ext = HostBuf::new(64);
        ext.write(&bytes_of(&hull::ext_block(self.rings.addr, Ids::Direct { first_vertex: 0 })));
        let block = hull::hull_block(input.rings, input.form.config, hull_chunk, ext.addr);
        let data = hull::sgpr_data(input.hull_plan, input.hull.user, input.hull_user, &block)?;
        let sgpr = HostBuf::new(data.len() * 4);
        sgpr.write(&bytes_of(&data));
        let draw = tess::draw_block(&input.form, input.rings, self.rings.addr, (0, self.tes_sgpr.addr), chunk.first, per_instance);
        let dblock = HostBuf::new(64);
        dblock.write(&bytes_of(&draw));
        self.hull_sgpr = sgpr.addr;
        self.block = dblock.addr;
        self.kept.extend([ext, sgpr, dblock]);
        self.log.push(format!("upload {}", chunk.index));
        Ok(())
    }

    fn hull(&mut self, chunk: Chunk) -> Result<(), &'static str> {
        let table = bindless::table().expect("table");
        let groups = hull::groups(self.input.form.config, hull::Chunk { first: chunk.first, patches: chunk.patches, per_instance: 0 });
        let push = hull::push_bytes(self.holes.addr, self.hull_sgpr);
        unsafe {
            self.c.device.cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, self.hull_pipe);
            self.c.device.cmd_bind_descriptor_sets(self.cb, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[table.set], &[]);
            self.c.device.cmd_push_constants(self.cb, self.layout, bindless::PUSH_RANGE[0].stage_flags, 0, &push);
            self.c.device.cmd_dispatch(self.cb, groups, 1, 1);
        }
        self.log.push(format!("hull {} {}", chunk.index, groups));
        Ok(())
    }

    fn barrier(&mut self, barrier: Barrier) {
        unsafe { tess::record_barrier(self.cb, barrier) };
        self.log.push(format!("barrier {barrier:?}"));
    }

    fn draw(&mut self, chunk: Chunk) -> Result<(), &'static str> {
        let table = bindless::table().expect("table");
        // The generated vertex stage reads the draw's block by the address in the push constant at the vertex stage's SGPR slot (`bindless::PUSH_RANGE`, byte 24).
        let mut push = [0u8; bindless::PUSH_BYTES as usize];
        push[24..32].copy_from_slice(&self.block.to_le_bytes());
        unsafe {
            self.target.begin(self.c, self.cb);
            self.rendering = true;
            self.c.device.cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::GRAPHICS, self.draw_pipe);
            self.c.device.cmd_bind_descriptor_sets(self.cb, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &[table.set], &[]);
            self.c.device.cmd_push_constants(self.cb, self.layout, bindless::PUSH_RANGE[0].stage_flags, 0, &push);
            self.c.device.cmd_draw(self.cb, chunk.patches, 1, 0, 0);
        }
        self.log.push(format!("draw {} {}", chunk.index, chunk.patches));
        Ok(())
    }
}

impl GpuSink<'_> {
    fn input_instances(&self) -> u32 {
        self.input.instances
    }
}

/// Runs the route: the plan of the draw, `tess::record` over a device sink, the readback. The RGBA bytes of the target and the sink's log (the order
/// the steps recorded in). `Err` is the refusal's name from the plan or a step.
pub(crate) fn run_route(c: &'static gvk::Ctx, input: &RouteIn<'_>) -> Result<(Vec<u8>, Vec<String>), &'static str> {
    let plan = tess::plan(&input.form, input.rings, tess::Shape { count: input.count, instances: input.instances, first_instance: 0 })?.expect("a draw with patches");
    let target = Target::new(c);
    // The engine's rings, made as the engine makes them (a host-visible buffer here, so that the test can read them).
    let rings = HostBuf::new(rt::RING_BYTES as usize);
    let holes = HostBuf::new(1 << 16);
    let tes_sgpr = HostBuf::new(input.tes_sgpr.len().max(16) * 4);
    tes_sgpr.write(&bytes_of(input.tes_sgpr));
    let table = bindless::table().expect("table");
    let mut result = Err("not recorded");
    unsafe {
        let hull_module = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(input.hull_spirv), None, Site::Test).expect("hull module");
        let tes_module = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(input.tes_spirv), None, Site::Test).expect("tes module");
        let vs_module = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&rt::tess_vs(24)), None, Site::Test).expect("generated vertex module");
        let tcs_module = c
            .device
            .work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&rt::tess_tcs(input.form.modes, input.form.config.patches)), None, Site::Test)
            .expect("generated control module");
        let fs_module = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&flat_fragment()), None, Site::Test).expect("fragment module");
        let layouts = [table.layout];
        let layout = c
            .device
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&bindless::PUSH_RANGE), None)
            .expect("pipeline layout");
        let mut sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(if input.hull.spec.wave64 { 64 } else { 32 });
        let mut cs = stage(c, hull_module, vk::ShaderStageFlags::COMPUTE);
        if c.wants_subgroup32(vk::ShaderStageFlags::COMPUTE) && !input.hull.spec.wave64 {
            cs = cs.push_next(&mut sg);
        }
        let hull_pipe = c.device.work_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(cs).layout(layout)], None, Site::Test).map_err(|(_, e)| e).expect("hull pipeline")[0];
        let stages = [
            stage(c, vs_module, vk::ShaderStageFlags::VERTEX),
            stage(c, tcs_module, vk::ShaderStageFlags::TESSELLATION_CONTROL),
            stage(c, tes_module, vk::ShaderStageFlags::TESSELLATION_EVALUATION),
            stage(c, fs_module, vk::ShaderStageFlags::FRAGMENT),
        ];
        let draw_pipe = graphics_pipeline(c, layout, &stages, vk::PrimitiveTopology::PATCH_LIST, Some(1));
        let mut log = Vec::new();
        submit(c, |cb| {
            target.clear(c, cb);
            let mut sink = GpuSink {
                c, cb, input, target: &target, rings: &rings, holes: &holes, tes_sgpr: &tes_sgpr, layout, hull_pipe, draw_pipe, plan: &plan, kept: Vec::new(),
                hull_sgpr: 0, block: 0, rendering: false, log: Vec::new(),
            };
            result = tess::record(&mut sink, &plan).map(|_| ());
            sink.end_rendering();
            log = std::mem::take(&mut sink.log);
            target.copy_out(c, cb);
            // (The kept buffers drop at the end of this closure: the queue is idle only after the submit, so leak them to the process end.)
            std::mem::forget(std::mem::take(&mut sink.kept));
        });
        c.device.destroy_pipeline(draw_pipe, None);
        c.device.destroy_pipeline(hull_pipe, None);
        c.device.destroy_pipeline_layout(layout, None);
        for m in [hull_module, tes_module, vs_module, tcs_module, fs_module] {
            c.device.destroy_shader_module(m, None);
        }
        let _ = holes;
        match result {
            Ok(()) => Ok((target.read.words().iter().flat_map(|w| w.to_le_bytes()).collect(), log)),
            Err(why) => Err(why),
        }
    }
}

/// How many pixels of an RGBA target are the flat colour (red channel 255).
pub(crate) fn covered(rgba: &[u8]) -> usize {
    rgba.chunks_exact(4).filter(|p| p[0] == 255).count()
}
