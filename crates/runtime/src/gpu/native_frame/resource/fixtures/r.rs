use crate::gpu::native_frame::draw::primitive_conversion::{self, IndexPath, RectangleRows};
use crate::gpu::native_frame::rectgs::{RectPass, rect_list_gs_with};
use crate::gpu::vk as gvk;
use ash::vk;
use rspirv::{
    binary::Assemble,
    dr::{Builder, Operand},
    spirv,
};

const SIZE: u32 = 8;
const LAYERS: u32 = 2;
const LAYER_PIXELS: usize = (SIZE * SIZE) as usize;
const PIXELS: usize = LAYER_PIXELS * LAYERS as usize;
const RGBA: vk::Format = vk::Format::R8G8B8A8_UNORM;
const DS: vk::Format = vk::Format::D32_SFLOAT_S8_UINT;
const RECT: vk::Rect2D = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: SIZE, height: SIZE } };
const EXTENT: vk::Extent3D = vk::Extent3D { width: SIZE, height: SIZE, depth: 1 };

#[derive(Clone, Copy)]
enum Route {
    Original,
    Converted,
    ConvertedIndexed,
    Direct,
}

impl Route {
    fn converted(self) -> bool {
        matches!(self, Self::Converted | Self::ConvertedIndexed)
    }
}

const ROWS: RectangleRows = RectangleRows { smooth: 1, flat: 0, last: false, clip_planes: true, layer: true };

/// The existing geometry form is the reference. Compare the native strip made
/// from the converted vertices with both it and an explicit four-vertex
/// control. Two rectangles overlap, so destination blending and stencil
/// increments expose a lost or repeated fragment. Their layer comes from the
/// provoking vertex. Keep the clears outside both rectangles and on layer 0.
#[test]
fn wave3_direct_control() {
    let _device = crate::mem::test_state::DEVICE.lock();
    gvk::init().expect("a Vulkan device is required for the Package R fixture");
    let first = rect_vertices([-1.0, -1.0], [0.5, 0.5], 0.625, [1.0, 0.0, 0.0, 0.5]);
    let second = rect_vertices([-0.5, -0.5], [1.0, 1.0], 0.375, [0.0, 1.0, 0.0, 0.5]);
    let errors = gvk::VALIDATION_ERRORS.load(std::sync::atomic::Ordering::Relaxed);

    let original = render(&[&first, &second], Route::Original);
    let converted = render(&[&first, &second], Route::Converted);
    let indexed = render(&[&first, &second], Route::ConvertedIndexed);
    let mut control_a = [first[0], first[1], first[2], first[0]];
    control_a[3][..2].copy_from_slice(&[0.5, 0.5]);
    control_a[3][8] = 1.25;
    let mut control_b = [second[0], second[1], second[2], second[0]];
    control_b[3][..2].copy_from_slice(&[1.0, 1.0]);
    control_b[3][8] = 1.75;
    for vertex in control_a.iter_mut().chain(control_b.iter_mut()) {
        vertex[12] = 1.0;
    }
    let control = render(&[&control_a, &control_b], Route::Direct);

    assert_eq!(original, converted);
    assert_eq!(original, indexed);
    assert_eq!(original, control);
    let [overlap, first_only, second_only, outside, clipped] = [3 * 8 + 3, 1, 63, 7, 0].map(|pixel| pixel + LAYER_PIXELS);
    let stencil = &original[PIXELS * 8..];
    assert_eq!([stencil[overlap], stencil[first_only], stencil[second_only], stencil[outside]], [0x32, 0x31, 0x31, 0x30]);
    let depth = |pixel: usize| {
        let start = PIXELS * 4 + pixel * 4;
        f32::from_le_bytes(original[start..start + 4].try_into().unwrap())
    };
    assert_eq!([depth(overlap), depth(first_only), depth(second_only), depth(outside)], [0.375, 0.625, 0.375, 1.0]);
    assert!(
        (0..LAYER_PIXELS).all(|pixel| stencil[pixel] == 0x30 && depth(pixel) == 1.0 && original[pixel * 4..pixel * 4 + 4] == [0, 0, 255, 255])
    );
    assert_eq!(&original[outside * 4..outside * 4 + 4], &[0, 0, 255, 255]);
    assert_eq!(stencil[clipped], 0x30);
    assert_eq!(depth(clipped), 1.0);
    assert_eq!(&original[clipped * 4..clipped * 4 + 4], &[0, 0, 255, 255]);
    let color = &original[overlap * 4..overlap * 4 + 4];
    assert!((63..=65).contains(&color[0]) && (127..=129).contains(&color[1]) && (63..=65).contains(&color[2]));
    assert_eq!(gvk::VALIDATION_ERRORS.load(std::sync::atomic::Ordering::Relaxed), errors);
}

fn rect_vertices(min: [f32; 2], max: [f32; 2], z: f32, color: [f32; 4]) -> [[f32; 16]; 3] {
    [[min[0], min[1], 1.0], [max[0], min[1], 0.0], [min[0], max[1], 0.0]]
        .map(|[x, y, layer]| [x, y, z, 1.0, color[0], color[1], color[2], color[3], x + 0.75, 1.0, 0.0, 0.0, layer, 0.0, 0.0, 0.0])
}

fn shader(stage: spirv::ExecutionModel, route: Route) -> Vec<u32> {
    use spirv::{BuiltIn, Decoration, StorageClass as S};
    let mut b = Builder::new();
    let is_vertex = stage == spirv::ExecutionModel::Vertex;
    let builtin_layer = is_vertex && matches!(route, Route::Direct);
    b.set_version(1, if builtin_layer { 5 } else { 3 });
    b.capability(spirv::Capability::Shader);
    if builtin_layer {
        b.capability(spirv::Capability::ShaderLayer);
    }
    if is_vertex {
        b.capability(spirv::Capability::ClipDistance);
    }
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let float = b.type_float(32, None);
    let vec4 = b.type_vector(float, 4);
    let input = b.type_pointer(None, S::Input, vec4);
    let output = b.type_pointer(None, S::Output, vec4);
    let c_in = b.variable(input, None, S::Input, None);
    let c_out = b.variable(output, None, S::Output, None);
    b.decorate(c_in, Decoration::Location, [Operand::LiteralBit32(u32::from(is_vertex))]);
    b.decorate(c_out, Decoration::Location, [Operand::LiteralBit32(0)]);
    let mut interface = vec![c_in, c_out];
    let position = is_vertex.then(|| {
        let p_in = b.variable(input, None, S::Input, None);
        let p_out = b.variable(output, None, S::Output, None);
        b.decorate(p_in, Decoration::Location, [Operand::LiteralBit32(0)]);
        b.decorate(p_out, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Position)]);
        interface.extend([p_in, p_out]);
        (p_in, p_out)
    });
    let layer = is_vertex.then(|| {
        let ty = b.type_int(32, 0);
        let ptr = b.type_pointer(None, S::Output, ty);
        let l_in = b.variable(input, None, S::Input, None);
        let l_out = b.variable(ptr, None, S::Output, None);
        b.decorate(l_in, Decoration::Location, [Operand::LiteralBit32(3)]);
        if builtin_layer {
            b.decorate(l_out, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Layer)]);
        } else {
            b.decorate(l_out, Decoration::Location, [Operand::LiteralBit32(1)]);
            b.decorate(l_out, Decoration::Flat, []);
        }
        interface.extend([l_in, l_out]);
        (l_in, l_out, ty)
    });
    let clip = is_vertex.then(|| {
        let uint = b.type_int(32, 0);
        let two = b.constant_bit32(uint, 2);
        let array = b.type_array(float, two);
        let ptr = b.type_pointer(None, S::Output, array);
        let clip_in = b.variable(input, None, S::Input, None);
        let clip_out = b.variable(ptr, None, S::Output, None);
        b.decorate(clip_in, Decoration::Location, [Operand::LiteralBit32(2)]);
        b.decorate(clip_out, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::ClipDistance)]);
        interface.extend([clip_in, clip_out]);
        (clip_in, clip_out, array)
    });
    let void = b.type_void();
    let ty = b.type_function(void, []);
    let main = b.begin_function(void, None, spirv::FunctionControl::NONE, ty).unwrap();
    b.begin_block(None).unwrap();
    let value = b.load(vec4, None, c_in, None, []).unwrap();
    b.store(c_out, value, None, []).unwrap();
    if let Some((p_in, p_out)) = position {
        let value = b.load(vec4, None, p_in, None, []).unwrap();
        b.store(p_out, value, None, []).unwrap();
    }
    if let Some((l_in, l_out, ty)) = layer {
        let value = b.load(vec4, None, l_in, None, []).unwrap();
        let value = b.composite_extract(float, None, value, [0]).unwrap();
        let value = b.convert_f_to_u(ty, None, value).unwrap();
        b.store(l_out, value, None, []).unwrap();
    }
    if let Some((clip_in, clip_out, array)) = clip {
        let value = b.load(vec4, None, clip_in, None, []).unwrap();
        let near = b.composite_extract(float, None, value, [0]).unwrap();
        let far = b.composite_extract(float, None, value, [1]).unwrap();
        let value = b.composite_construct(array, None, [near, far]).unwrap();
        b.store(clip_out, value, None, []).unwrap();
    }
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(stage, main, "main", interface);
    if !is_vertex {
        b.execution_mode(main, spirv::ExecutionMode::OriginUpperLeft, []);
    }
    b.module().assemble()
}

struct Image(vk::Image, vk::DeviceMemory, vk::ImageView);

impl Image {
    fn new(c: &gvk::Ctx, format: vk::Format, usage: vk::ImageUsageFlags, aspects: vk::ImageAspectFlags) -> Self {
        unsafe {
            let d = &c.device;
            let image = d
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(format)
                        .extent(EXTENT)
                        .mip_levels(1)
                        .array_layers(LAYERS)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .usage(usage | vk::ImageUsageFlags::TRANSFER_SRC),
                    None,
                )
                .unwrap();
            let req = d.get_image_memory_requirements(image);
            let ty = c.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).unwrap();
            let mem = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None).unwrap();
            d.bind_image_memory(image, mem, 0).unwrap();
            let view = d
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
                        .format(format)
                        .subresource_range(range(aspects)),
                    None,
                )
                .unwrap();
            Self(image, mem, view)
        }
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        let d = &gvk::ctx().device;
        unsafe {
            d.destroy_image_view(self.2, None);
            d.destroy_image(self.0, None);
            d.free_memory(self.1, None);
        }
    }
}

fn range(aspects: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default().aspect_mask(aspects).level_count(1).layer_count(LAYERS)
}

fn render(rectangles: &[&[[f32; 16]]; 2], route: Route) -> Vec<u8> {
    use vk::{AccessFlags as A, ImageAspectFlags as Aspect, ImageLayout as L, PipelineStageFlags as P};
    let c = gvk::ctx();
    let d = &c.device;
    let both = Aspect::DEPTH | Aspect::STENCIL;
    unsafe {
        let color = Image::new(c, RGBA, vk::ImageUsageFlags::COLOR_ATTACHMENT, Aspect::COLOR);
        let depth = Image::new(c, DS, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT, both);
        let vertices: Vec<_> = rectangles.iter().flat_map(|r| r.iter()).flatten().flat_map(|v| v.to_le_bytes()).collect();
        let converted = route.converted();
        let usage = if converted {
            assert_eq!(vertices.len() as u64, ROWS.byte_count(2).unwrap());
            vk::BufferUsageFlags::STORAGE_BUFFER
        } else {
            vk::BufferUsageFlags::VERTEX_BUFFER
        };
        let (vb, vm, vp) = c.host_buffer(vertices.len() as u64, usage).unwrap();
        std::ptr::copy_nonoverlapping(vertices.as_ptr(), vp, vertices.len());
        let index = matches!(route, Route::ConvertedIndexed).then(|| {
            let source = [0, 1, 2, 3, 0xf7, 4, 5, 6, 7];
            let Ok(IndexPath::Converted(stream)) = primitive_conversion::indices(&source, 1, 1, 0xf7, false, true, 1, false) else {
                panic!("expected the widened rectangle index stream");
            };
            assert!(stream.restart);
            let size = stream.data.len();
            let (buffer, memory, ptr) = c.host_buffer(size as u64, vk::BufferUsageFlags::INDEX_BUFFER).unwrap();
            std::ptr::copy_nonoverlapping(stream.data.as_ptr(), ptr, size);
            (buffer, memory, stream)
        });
        let (out, om, op) = c.host_buffer((PIXELS * 9) as u64, vk::BufferUsageFlags::TRANSFER_DST).unwrap();
        let (layout, sets, modules, pipe) = pipeline(d, route);
        let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None).unwrap();
        let cb = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).unwrap()[0];
        d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).unwrap();

        let tests = P::EARLY_FRAGMENT_TESTS | P::LATE_FRAGMENT_TESTS;
        let attachments = P::COLOR_ATTACHMENT_OUTPUT | tests;
        let transition = |image: &Image, aspect, from, to, src, dst| {
            vk::ImageMemoryBarrier::default()
                .image(image.0)
                .subresource_range(range(aspect))
                .old_layout(from)
                .new_layout(to)
                .src_access_mask(src)
                .dst_access_mask(dst)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        };
        let color_access = A::COLOR_ATTACHMENT_WRITE | A::COLOR_ATTACHMENT_READ;
        let depth_access = A::DEPTH_STENCIL_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_READ;
        let begin = [
            transition(&color, Aspect::COLOR, L::UNDEFINED, L::COLOR_ATTACHMENT_OPTIMAL, A::empty(), color_access),
            transition(&depth, both, L::UNDEFINED, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, A::empty(), depth_access),
        ];
        d.cmd_pipeline_barrier(cb, P::TOP_OF_PIPE, attachments, vk::DependencyFlags::empty(), &[], &[], &begin);
        let ca = [vk::RenderingAttachmentInfo::default()
            .image_view(color.2)
            .image_layout(L::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 1.0, 1.0] } })];
        let da = vk::RenderingAttachmentInfo::default()
            .image_view(depth.2)
            .image_layout(L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0x30 } });
        d.cmd_begin_rendering(
            cb,
            &vk::RenderingInfo::default()
                .render_area(RECT)
                .layer_count(LAYERS)
                .color_attachments(&ca)
                .depth_attachment(&da)
                .stencil_attachment(&da),
        );
        d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
        if converted {
            let buffer = [vk::DescriptorBufferInfo::default().buffer(vb).range(vertices.len() as u64)];
            let writes = [vk::WriteDescriptorSet::default().descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&buffer)];
            c.push_descriptors(cb, vk::PipelineBindPoint::GRAPHICS, layout, 0, &writes);
        } else {
            d.cmd_bind_vertex_buffers(cb, 0, &[vb], &[0]);
        }
        if let Some((buffer, _, stream)) = &index {
            d.cmd_bind_index_buffer(cb, *buffer, 0, stream.index_type);
            for draw in &stream.draws {
                d.cmd_draw_indexed(cb, draw.end - draw.start, 1, draw.start, 0, 0);
            }
        } else {
            let mut first = 0;
            for vertices in rectangles {
                let count = if converted { 4 } else { vertices.len() as u32 };
                d.cmd_draw(cb, count, 1, first, 0);
                first += count;
            }
        }
        d.cmd_end_rendering(cb);
        let to_copy = [
            transition(&color, Aspect::COLOR, L::COLOR_ATTACHMENT_OPTIMAL, L::TRANSFER_SRC_OPTIMAL, A::COLOR_ATTACHMENT_WRITE, A::TRANSFER_READ),
            transition(
                &depth,
                both,
                L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                L::TRANSFER_SRC_OPTIMAL,
                A::DEPTH_STENCIL_ATTACHMENT_WRITE,
                A::TRANSFER_READ,
            ),
        ];
        d.cmd_pipeline_barrier(cb, attachments, P::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &to_copy);
        for (image, aspect, offset) in [(&color, Aspect::COLOR, 0), (&depth, Aspect::DEPTH, PIXELS * 4), (&depth, Aspect::STENCIL, PIXELS * 8)] {
            let region = vk::BufferImageCopy::default()
                .buffer_offset(offset as u64)
                .image_extent(EXTENT)
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(LAYERS));
            d.cmd_copy_image_to_buffer(cb, image.0, L::TRANSFER_SRC_OPTIMAL, out, &[region]);
        }
        let host = vk::MemoryBarrier::default().src_access_mask(A::TRANSFER_WRITE).dst_access_mask(A::HOST_READ);
        d.cmd_pipeline_barrier(cb, P::TRANSFER, P::HOST, vk::DependencyFlags::empty(), &[host], &[], &[]);
        d.end_command_buffer(cb).unwrap();
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        {
            let queue = c.queue.lock();
            d.queue_submit(*queue, &[vk::SubmitInfo::default().command_buffers(&[cb])], fence).unwrap();
        }
        d.wait_for_fences(&[fence], true, u64::MAX).unwrap();
        let result = std::slice::from_raw_parts(op, PIXELS * 9).to_vec();

        d.destroy_fence(fence, None);
        d.destroy_command_pool(pool, None);
        d.destroy_pipeline(pipe, None);
        for module in modules {
            d.destroy_shader_module(module, None);
        }
        d.destroy_pipeline_layout(layout, None);
        for set in sets {
            d.destroy_descriptor_set_layout(set, None);
        }
        for (buf, mem) in [(vb, vm), (out, om)].into_iter().chain(index.map(|(buf, mem, _)| (buf, mem))) {
            d.unmap_memory(mem);
            d.destroy_buffer(buf, None);
            d.free_memory(mem, None);
        }
        result
    }
}

fn pipeline(d: &ash::Device, route: Route) -> (vk::PipelineLayout, Vec<vk::DescriptorSetLayout>, Vec<vk::ShaderModule>, vk::Pipeline) {
    unsafe {
        let geometry = matches!(route, Route::Original);
        let converted = route.converted();
        let mut sets = Vec::new();
        if converted {
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX)];
            sets.push(
                d.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default()
                        .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                        .bindings(&bindings),
                    None,
                )
                .unwrap(),
            );
        }
        let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets), None).unwrap();
        let mut source = vec![
            (
                vk::ShaderStageFlags::VERTEX,
                if converted { ROWS.vertex_stage(0, 0, &gvk::ctx().vs_out).unwrap() } else { shader(spirv::ExecutionModel::Vertex, route) },
            ),
            (vk::ShaderStageFlags::FRAGMENT, shader(spirv::ExecutionModel::Fragment, route)),
        ];
        if geometry {
            let pass = RectPass { layer: Some(1), ..RectPass::default() };
            source.push((vk::ShaderStageFlags::GEOMETRY, rect_list_gs_with(1, 1, true, &pass)));
        }
        let modules: Vec<_> =
            source.iter().map(|(_, code)| d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None).unwrap()).collect();
        let stages: Vec<_> = source
            .iter()
            .zip(&modules)
            .map(|((stage, _), &module)| vk::PipelineShaderStageCreateInfo::default().stage(*stage).module(module).name(c"main"))
            .collect();
        let binding = [vk::VertexInputBindingDescription::default().stride(64).input_rate(vk::VertexInputRate::VERTEX)];
        let attributes = [0, 1, 2, 3]
            .map(|i| vk::VertexInputAttributeDescription::default().location(i).offset(i * 16).format(vk::Format::R32G32B32A32_SFLOAT));
        let vin = if converted {
            vk::PipelineVertexInputStateCreateInfo::default()
        } else {
            vk::PipelineVertexInputStateCreateInfo::default().vertex_binding_descriptions(&binding).vertex_attribute_descriptions(&attributes)
        };
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(if geometry { vk::PrimitiveTopology::TRIANGLE_LIST } else { vk::PrimitiveTopology::TRIANGLE_STRIP })
            .primitive_restart_enable(matches!(route, Route::ConvertedIndexed));
        let viewport = [vk::Viewport { x: 0.0, y: 0.0, width: SIZE as f32, height: SIZE as f32, min_depth: 0.0, max_depth: 1.0 }];
        let scissors = [RECT];
        let vp = vk::PipelineViewportStateCreateInfo::default().viewports(&viewport).scissors(&scissors);
        let raster = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL).line_width(1.0);
        let samples = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let stencil =
            vk::StencilOpState::default().compare_op(vk::CompareOp::ALWAYS).pass_op(vk::StencilOp::INCREMENT_AND_CLAMP).write_mask(0xff);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::LESS)
            .stencil_test_enable(true)
            .front(stencil)
            .back(stencil);
        let blend = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ZERO)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend);
        let formats = [RGBA];
        let mut formats = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&formats)
            .depth_attachment_format(DS)
            .stencil_attachment_format(DS);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .layout(layout)
            .vertex_input_state(&vin)
            .input_assembly_state(&assembly)
            .viewport_state(&vp)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .depth_stencil_state(&ds)
            .color_blend_state(&blend)
            .push_next(&mut formats);
        let pipe = d.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None).expect("rectangle comparison pipeline")[0];
        (layout, sets, modules, pipe)
    }
}
