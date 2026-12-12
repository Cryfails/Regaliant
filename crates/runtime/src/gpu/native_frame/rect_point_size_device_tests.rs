//! The rect geometry stage's `PointSize` carrier on a real device, under the Khronos validation layer (`covvgt4a`): with every varying location taken by a
//! parameter, the vertex stage's layer and viewport index travel in its `PointSize` (`rectgs::builtins_to_point_size`) and the rect geometry stage
//! (`rectgs::rect_list_gs_with`, `RectPass::packed`) reads them back from it. The graphics pipeline made of the two stages (the vertex module rewritten
//! as the engine rewrites it, the geometry module as the engine makes it, the device feature `shaderTessellationAndGeometryPointSize` enabled where the
//! device reports it) is created with the layer loaded and reports no error: the layer checks the SPIR-V environment (the `GeometryPointSize` capability
//! needs that feature), and the interface between the stages (every parameter location, the point size).
//!
//! `#[ignore]`d: needs a Vulkan device with geometry shaders and the layer. Run alone: `DS_VK_VALIDATION=1 VK_ADD_LAYER_PATH=<layer dir> cargo test -p dsport
//! rect_point_size_device -- --ignored --test-threads=1`. A device that does not offer the point size feature fails the test (the engine names the stop
//! `rect_list_vs_output_unpassed` there: `RectPass::choose` is tested for that in `rectgs`).

use super::rectgs::{builtins_to_point_size, rect_list_gs_with, RectPass};
use crate::gpu::vk as gvk;
use ash::vk;
use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Operand};
use rspirv::spirv::{self, BuiltIn, Decoration, ExecutionModel, StorageClass};
use std::sync::atomic::Ordering;

/// A vertex module that writes `locations` vec4 parameters, a position, a layer and a viewport index.
fn vertex_module(locations: u32) -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.capability(spirv::Capability::ShaderViewportIndexLayerEXT);
    b.extension("SPV_EXT_shader_viewport_index_layer");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let f32t = b.type_float(32, None);
    let u32t = b.type_int(32, 0);
    let v4 = b.type_vector(f32t, 4);
    let p_out_v4 = b.type_pointer(None, StorageClass::Output, v4);
    let p_out_u = b.type_pointer(None, StorageClass::Output, u32t);
    let position = b.variable(p_out_v4, None, StorageClass::Output, None);
    b.decorate(position, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Position)]);
    let layer = b.variable(p_out_u, None, StorageClass::Output, None);
    b.decorate(layer, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Layer)]);
    let viewport = b.variable(p_out_u, None, StorageClass::Output, None);
    b.decorate(viewport, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::ViewportIndex)]);
    let mut interface = vec![position, layer, viewport];
    let params: Vec<_> = (0..locations)
        .map(|i| {
            let v = b.variable(p_out_v4, None, StorageClass::Output, None);
            b.decorate(v, Decoration::Location, [Operand::LiteralBit32(i)]);
            interface.push(v);
            v
        })
        .collect();
    let fn_ty = b.type_function(void, []);
    let f = b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty).unwrap();
    b.begin_block(None).unwrap();
    let (zero, one) = (b.constant_bit32(f32t, 0f32.to_bits()), b.constant_bit32(f32t, 1f32.to_bits()));
    let pos = b.constant_composite(v4, [zero, zero, zero, one]);
    b.store(position, pos, None, []).unwrap();
    for p in params {
        b.store(p, pos, None, []).unwrap();
    }
    let (two, three) = (b.constant_bit32(u32t, 2), b.constant_bit32(u32t, 3));
    b.store(layer, two, None, []).unwrap();
    b.store(viewport, three, None, []).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(ExecutionModel::Vertex, f, "main", interface);
    b.module().assemble()
}

fn pipeline(c: &gvk::Ctx, vertex: &[u32], geometry: &[u32]) -> vk::Pipeline {
    unsafe {
        let vm = c.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(vertex), None).expect("vertex module");
        let gm = c.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(geometry), None).expect("geometry module");
        let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None).expect("pipeline layout");
        let stages = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vm).name(c"main"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::GEOMETRY).module(gm).name(c"main"),
        ];
        let vin = vk::PipelineVertexInputStateCreateInfo::default();
        let asm = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().rasterizer_discard_enable(true).polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        let mut rendering = vk::PipelineRenderingCreateInfo::default();
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vin)
            .input_assembly_state(&asm)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .dynamic_state(&dy)
            .layout(layout)
            .push_next(&mut rendering);
        let pipe = c.device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None).map_err(|(_, e)| e).expect("graphics pipeline")[0];
        c.device.destroy_shader_module(vm, None);
        c.device.destroy_shader_module(gm, None);
        c.device.destroy_pipeline_layout(layout, None);
        pipe
    }
}

#[test]
#[ignore = "device test: needs the validation layer (VK_ADD_LAYER_PATH, DS_VK_VALIDATION=1) and a device with geometry shaders; run alone with --ignored"]
fn rect_point_size_device_creates_the_vertex_and_geometry_pipeline_with_no_validation_error() {
    let _device = crate::mem::test_state::DEVICE.lock();
    if std::env::var_os("DS_VK_VALIDATION").is_none() {
        // SAFETY: set before the first Vulkan call of the test process (this test is run alone) and before any thread reads it.
        unsafe { std::env::set_var("DS_VK_VALIDATION", "1") };
    }
    gvk::init().expect("a Vulkan device");
    assert!(gvk::VALIDATION_ON.load(Ordering::Relaxed), "the Khronos validation layer is not loaded: set VK_ADD_LAYER_PATH to the folder of VkLayer_khronos_validation.json");
    let c = gvk::ctx();
    let features = unsafe { c.instance.get_physical_device_features(c.pdev) };
    assert!(features.geometry_shader != 0 && features.shader_tessellation_and_geometry_point_size != 0, "the device does not offer a geometry stage with a point size: nothing to validate");
    // As many parameter locations as the stages' limits hold (a vec4 each, the position and the point size beside them), at most the 32 of the game.
    let limit = c.limits.max_vertex_output_components.min(c.limits.max_geometry_input_components).min(c.limits.max_geometry_output_components);
    let locations = (limit.saturating_sub(8) / 4).min(32);
    assert!(locations >= 8, "the device's stage limits are below the Vulkan minimum");
    let mask = if locations == 32 { u32::MAX } else { (1u32 << locations) - 1 };
    let before = gvk::VALIDATION_ERRORS.load(Ordering::Relaxed);
    let pass = RectPass { layer: None, viewport: None, last: true, packed: [true, true] };
    let (vertex, found) = builtins_to_point_size(&vertex_module(locations), &pass).expect("the vertex module is rewritten");
    assert_eq!(found.packed, [true, true]);
    for clip in [false, true] {
        let geometry = rect_list_gs_with(mask, mask, clip, &found);
        let pipe = pipeline(c, &vertex, &geometry);
        unsafe { c.device.destroy_pipeline(pipe, None) };
        assert_eq!(gvk::VALIDATION_ERRORS.load(Ordering::Relaxed), before, "clip {clip}: the validation layer reported an error");
    }
    // The layer only (a viewport index the module never writes is not carried).
    let (vertex, found) = builtins_to_point_size(&vertex_module(locations), &RectPass { packed: [true, false], ..pass }).expect("rewritten");
    let geometry = rect_list_gs_with(mask, mask, false, &found);
    let pipe = pipeline(c, &vertex, &geometry);
    unsafe { c.device.destroy_pipeline(pipe, None) };
    assert_eq!(gvk::VALIDATION_ERRORS.load(Ordering::Relaxed), before, "the layer alone: the validation layer reported an error");
}
