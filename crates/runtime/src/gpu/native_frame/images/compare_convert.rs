//! The converting depth draw of a depth comparison over a colour plane (fixlist L13b, unit N21-NS2).
//!
//! The game can compare against a colour texture whose format is not one of the two depth twins (R16_UNORM, R32_SFLOAT): any UNORM, SNORM, SFLOAT or sRGB
//! colour format whose first channel is a number. AMD's `image_sample_c` compares the first channel after the texel's format conversion to float
//! (RDNA2 ISA, MIMG sample with the `c` modifier). Vulkan allows a depth comparison on a depth aspect only (the format's `SAMPLED_IMAGE_DEPTH_COMPARISON`
//! feature). The PC way is the one a PC engine uses: make a depth image of the plane and sample that with the card's compare sampler. For these formats no byte
//! copy gives that image (the texel sizes and the number formats differ), so the plane is converted by a draw:
//!
//! * one full-screen triangle per (level, layer) of the plane, into a `D32_SFLOAT` depth attachment view of that level and layer;
//! * the fragment stage fetches the colour plane's texel at the fragment's own pixel (`OpImageFetch` of a sampled 2D view, Lod 0: Vulkan's own format
//!   conversion to float applies: Conversion From Normalized Fixed-Point to Floating-Point, sRGB to linear, the block decode of a compressed format), takes
//!   the first channel (red) and writes it as `FragDepth` (`DepthReplacing`);
//! * the depth test is `ALWAYS` with depth writes on (Vulkan: depth writes happen only when the depth test is enabled), so every pixel of the render area is
//!   written. The load op is DONT_CARE for that reason, the store op STORE.
//!
//! The value is clamped to [0, 1] in the shader (GLSL.std.450 `FClamp`) before it is written. This is the clamp Vulkan's depth write defines for a fixed-point
//! or restricted-range depth attachment (Vulkan, "Fragment Depth Replacement" and "Depth Test": the range of a depth attachment is [0, 1] unless
//! VK_EXT_depth_range_unrestricted is enabled). It is exact for every texel in [0, 1], which is every texel of a UNORM or sRGB format, and the stored value of a
//! float or SNORM plane that a compare against a reference in [0, 1] can order. Only a texel below 0 or above 1 (a SNORM or float texel) is clamped, and so
//! only a compare of such a texel against a reference in [0, 1] could differ from the unclamped compare: a negative texel compares as 0, a texel above 1 as 1.
//! This holds also for R32_SFLOAT on a device without VK_EXT_depth_range_unrestricted (a device with it takes the exact byte copy, `native_sampler`). A NaN texel
//! has an undefined depth in Vulkan and in this shader alike. Texels are not flushed or rounded by this shader; the depth attachment's own conversion to
//! 32-bit float is exact.
//!
//! Cost: one pipeline, made once per process (a vertex stage that exists for the depth restore, a 20-instruction fragment stage). Per compared colour plane and
//! call: one rendering instance and one draw of three vertices per level and layer, `width x height` fragments each (the plane's texels, so the cost of
//! reading the plane once and writing a 4-byte depth for each). The compare sample afterwards costs what a depth compare costs.

use crate::gpu::native_frame::hostlife::vk_lost;
use crate::gpu::native_frame::images::*;
use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Instruction, Operand};
use rspirv::spirv::{self, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, FunctionControl, Op, StorageClass, Word};
use std::sync::OnceLock;

/// GLSL.std.450 `FClamp`.
const F_CLAMP: u32 = 43;

/// The depth format the converting draw writes, and so the only copy format of the `Convert` route (`native_sampler::compare_copy_route`).
pub(in crate::gpu::native_frame) const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;

fn global(b: &mut Builder, ptr_ty: Word, storage: StorageClass) -> Word {
    let id = b.id();
    b.module_mut().types_global_values.push(Instruction::new(Op::Variable, Some(ptr_ty), Some(id), vec![Operand::StorageClass(storage)]));
    id
}

/// The pixel stage: descriptor set 0 binding 0 is a sampled 2D colour view; the fragment's own pixel is fetched at Lod 0 and the red channel, clamped to [0, 1],
/// is the fragment depth. No push constants (the viewport and scissor are dynamic state, the views carry the level and layer).
pub(in crate::gpu::native_frame) fn fragment() -> Vec<u32> {
    fragment_module().expect("compare convert fragment SPIR-V")
}

fn fragment_module() -> Result<Vec<u32>, rspirv::dr::Error> {
    use rspirv::spirv::{Dim, ImageFormat, ImageOperands};
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let i32t = b.type_int(32, 1);
    let f32t = b.type_float(32, None);
    let v2i = b.type_vector(i32t, 2);
    let v4f = b.type_vector(f32t, 4);
    // OpTypeImage: 2D, not a depth image, not arrayed, not multisampled, used without a sampler (Sampled 1): a SAMPLED_IMAGE descriptor.
    let image_t = b.type_image(f32t, Dim::Dim2D, 0, 0, 0, 1, ImageFormat::Unknown, None);
    let p_image = b.type_pointer(None, StorageClass::UniformConstant, image_t);
    let image = global(&mut b, p_image, StorageClass::UniformConstant);
    b.decorate(image, Decoration::DescriptorSet, [lit(0)]);
    b.decorate(image, Decoration::Binding, [lit(0)]);
    let p_in = b.type_pointer(None, StorageClass::Input, v4f);
    let coord = global(&mut b, p_in, StorageClass::Input);
    b.decorate(coord, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::FragCoord)]);
    let p_out = b.type_pointer(None, StorageClass::Output, f32t);
    let depth = global(&mut b, p_out, StorageClass::Output);
    b.decorate(depth, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::FragDepth)]);
    let zero = b.constant_bit32(f32t, 0.0f32.to_bits());
    let one = b.constant_bit32(f32t, 1.0f32.to_bits());
    let lod0 = b.constant_bit32(i32t, 0);
    let ty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, ty)?;
    b.begin_block(None)?;
    let c = b.load(v4f, None, coord, None, [])?;
    let x = b.composite_extract(f32t, None, c, [0])?;
    let y = b.composite_extract(f32t, None, c, [1])?;
    let x = b.convert_f_to_s(i32t, None, x)?;
    let y = b.convert_f_to_s(i32t, None, y)?;
    let at = b.composite_construct(v2i, None, [x, y])?;
    let img = b.load(image_t, None, image, None, [])?;
    let texel = b.image_fetch(v4f, None, img, at, Some(ImageOperands::LOD), [Operand::IdRef(lod0)])?;
    let red = b.composite_extract(f32t, None, texel, [0])?;
    let clamped = b.ext_inst(f32t, None, glsl, F_CLAMP, [Operand::IdRef(red), Operand::IdRef(zero), Operand::IdRef(one)])?;
    b.store(depth, clamped, None, [])?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::Fragment, f, "main", [coord, depth]);
    b.execution_mode(f, ExecutionMode::OriginUpperLeft, []);
    // Vulkan, Fragment Operations: writing FragDepth replaces the fragment's depth.
    b.execution_mode(f, ExecutionMode::DepthReplacing, []);
    Ok(b.module().assemble())
}

struct Shared {
    set: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

fn shared() -> Result<&'static Shared, String> {
    static SHARED: OnceLock<Result<Shared, String>> = OnceLock::new();
    SHARED
        .get_or_init(|| {
            let c = crate::gpu::vk::try_ctx().ok_or_else(|| "no device".to_string())?;
            unsafe {
                let binding = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::FRAGMENT)];
                let set = c.device.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR).bindings(&binding), None,
                ).map_err(vk_lost("vkCreateDescriptorSetLayout")).map_err(|e| format!("compare convert set layout: {e}"))?;
                let sets = [set];
                let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets), None)
                    .map_err(vk_lost("vkCreatePipelineLayout")).map_err(|e| format!("compare convert layout: {e}"))?;
                let vcode = rdna::kernels::depth_restore::vertex();
                let vertex = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vcode), None, Site::Exec).map_err(|e| format!("compare convert vertex: {e}"))?;
                let fcode = fragment();
                let fragment = match c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&fcode), None, Site::Exec) {
                    Ok(f) => f,
                    Err(e) => {
                        c.device.destroy_shader_module(vertex, None);
                        return Err(format!("compare convert fragment: {e}"));
                    }
                };
                let stages = [
                    vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vertex).name(c"main"),
                    vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fragment).name(c"main"),
                ];
                let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
                let input = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
                let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
                let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
                let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
                // Vulkan: depth writes happen only with the depth test enabled; ALWAYS passes every fragment, so every pixel of the area is written.
                let ds = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(true).depth_write_enable(true).depth_compare_op(vk::CompareOp::ALWAYS);
                let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
                let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
                let blend = vk::PipelineColorBlendStateCreateInfo::default();
                let mut rendering = vk::PipelineRenderingCreateInfo::default().depth_attachment_format(DEPTH_FORMAT);
                let info = vk::GraphicsPipelineCreateInfo::default().stages(&stages)
                    .vertex_input_state(&vertex_input).input_assembly_state(&input).viewport_state(&viewport).rasterization_state(&raster)
                    .multisample_state(&multisample).depth_stencil_state(&ds).color_blend_state(&blend).dynamic_state(&dynamic)
                    .layout(layout).push_next(&mut rendering);
                let made = c.device.work_graphics_pipelines(vk::PipelineCache::null(), &[info], None, Site::Exec);
                c.device.destroy_shader_module(vertex, None);
                c.device.destroy_shader_module(fragment, None);
                match made {
                    Ok(p) => Ok(Shared { set, layout, pipeline: p[0] }),
                    Err((partial, e)) => {
                        for p in partial.into_iter().filter(|p| *p != vk::Pipeline::null()) {
                            c.device.destroy_pipeline(p, None);
                        }
                        Err(format!("compare convert pipeline: {e:?}"))
                    }
                }
            }
        })
        .as_ref()
        .map_err(|e| e.clone())
}

/// Whether the converting draw can run on this device: the pipeline was made (once). False with no device (a unit test that builds none) and where the
/// device cannot make it; `native_sampler::compare_copy_route` then keeps the named refusal `compare_on_color_format` for the formats only this draw serves.
pub(in crate::gpu::native_frame) fn available() -> bool {
    if crate::gpu::vk::try_ctx().is_none() {
        return false;
    }
    match shared() {
        Ok(_) => true,
        Err(why) => {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::warn!("native_frame: the compare conversion draw is unavailable: {why}"));
            false
        }
    }
}

/// One draw: the colour plane's level and layer (a sampled 2D view of it) into the depth image's same level and layer (a depth attachment view of one level and
/// one layer), over the level's size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct Job {
    pub src: vk::ImageView,
    pub dst: vk::ImageView,
    pub width: u32,
    pub height: u32,
}

/// One pass of the plane: its level and layer and that level's size (the base size halved per level, never below one texel: Vulkan, Image Views / mip
/// level sizes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct Pass {
    pub level: u32,
    pub layer: u32,
    pub width: u32,
    pub height: u32,
}

/// The passes of the window `levels` (base, count) and `layers` (base, count) of a plane whose level 0 is `width` by `height`: level-major, each (level, layer)
/// once. No level or no layer: no pass. Levels past the 31st do not exist (a 32-bit size has no more), so the list stops there.
pub(in crate::gpu::native_frame::images) fn passes(width: u32, height: u32, levels: (u32, u32), layers: (u32, u32)) -> Vec<Pass> {
    let mut out = Vec::new();
    let last = levels.0.saturating_add(levels.1).min(32);
    let end = layers.0.saturating_add(layers.1);
    for level in levels.0..last {
        let (w, h) = ((width >> level).max(1), (height >> level).max(1));
        for layer in layers.0..end {
            out.push(Pass { level, layer, width: w, height: h });
        }
    }
    out
}

/// Records the draws of `jobs` into `cb`, outside a rendering instance, and only on a graphics pool (Vulkan, VUID-vkCmdBeginRendering-commandBuffer-cmdpool): the
/// caller opened the graphics side batch (`depthcopy`). The sources are in `SHADER_READ_ONLY_OPTIMAL` (the caller's `image_use` of `Use::Read`) and the
/// destinations in `DEPTH_STENCIL_ATTACHMENT_OPTIMAL` (`Use::Depth { write: true }`). Every pipeline object exists before the first command is recorded, so a
/// refusal leaves nothing half recorded. Cost: see the module text.
pub(in crate::gpu::native_frame::images) fn record(cb: vk::CommandBuffer, jobs: &[Job]) -> Result<(), &'static str> {
    if jobs.is_empty() {
        return Ok(());
    }
    let sh = shared().map_err(|_| name::IMAGE_MEMORY_WRITE_NOT_APPLIED)?;
    let c = ctx();
    for j in jobs {
        let info = [vk::DescriptorImageInfo::default().image_view(j.src).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let write = [vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&info)];
        let attachment = vk::RenderingAttachmentInfo::default().image_view(j.dst).image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::DONT_CARE).store_op(vk::AttachmentStoreOp::STORE);
        let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: j.width, height: j.height } };
        let rendering = vk::RenderingInfo::default().render_area(area).layer_count(1).depth_attachment(&attachment);
        let viewport = [vk::Viewport::default().width(j.width as f32).height(j.height as f32).min_depth(0.0).max_depth(1.0)];
        let scissor = [area];
        unsafe {
            c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, sh.pipeline);
            c.push_descriptors(cb, vk::PipelineBindPoint::GRAPHICS, sh.layout, 0, &write);
            c.device.cmd_set_viewport(cb, 0, &viewport);
            c.device.cmd_set_scissor(cb, 0, &scissor);
            c.device.cmd_begin_rendering(cb, &rendering);
            c.device.cmd_draw(cb, 3, 1, 0, 0);
            c.device.cmd_end_rendering(cb);
        }
    }
    let _ = sh.set;
    Ok(())
}

#[cfg(test)]
mod n21ns2_tests {
    use super::*;
    use spirv::Op;

    /// The pixel stage is one valid module: a sampled 2D, single-sample, non-arrayed image at set 0 binding 0 fetched once at Lod 0, the red channel clamped by
    /// GLSL.std.450 FClamp to [0, 1] and stored to the FragDepth output, DepthReplacing and OriginUpperLeft, no kill, no push constant, no capability beyond Shader.
    #[test]
    fn n21ns2_fragment_fetches_red_and_exports_clamped_depth() {
        let m = rspirv::dr::load_words(fragment()).unwrap();
        let caps: Vec<_> = m.capabilities.iter().map(|i| i.operands.clone()).collect();
        assert_eq!(caps, vec![vec![Operand::Capability(Capability::Shader)]]);
        let has_mode = |mode| m.execution_modes.iter().any(|i| i.operands.get(1) == Some(&Operand::ExecutionMode(mode)));
        assert!(has_mode(ExecutionMode::DepthReplacing) && has_mode(ExecutionMode::OriginUpperLeft));
        assert!(!has_mode(ExecutionMode::EarlyFragmentTests), "a depth-replacing stage never takes early tests");
        let image = m.types_global_values.iter().find(|i| i.class.opcode == Op::TypeImage).expect("an image type");
        assert_eq!(image.operands[1], Operand::Dim(spirv::Dim::Dim2D));
        // Depth 0 (not a depth image), arrayed 0, multisampled 0, sampled 1.
        assert_eq!(&image.operands[2..6], &[Operand::LiteralBit32(0), Operand::LiteralBit32(0), Operand::LiteralBit32(0), Operand::LiteralBit32(1)]);
        let fetches: Vec<_> = m.all_inst_iter().filter(|i| i.class.opcode == Op::ImageFetch).collect();
        assert_eq!(fetches.len(), 1);
        assert_eq!(fetches[0].operands[2], Operand::ImageOperands(spirv::ImageOperands::LOD));
        assert!(m.all_inst_iter().all(|i| i.class.opcode != Op::Kill && i.class.opcode != Op::ImageSampleImplicitLod));
        let ext: Vec<_> = m.all_inst_iter().filter(|i| i.class.opcode == Op::ExtInst).collect();
        assert_eq!(ext.len(), 1);
        assert_eq!(ext[0].operands[1], Operand::LiteralExtInstInteger(F_CLAMP));
        // The clamp is the value stored to the FragDepth output.
        let depth_var = m.annotations.iter().find(|i| i.operands.get(1) == Some(&Operand::Decoration(Decoration::BuiltIn)) && i.operands.get(2) == Some(&Operand::BuiltIn(BuiltIn::FragDepth))).expect("a FragDepth output");
        let store = m.all_inst_iter().find(|i| i.class.opcode == Op::Store && i.operands.first() == depth_var.operands.first()).expect("a store to FragDepth");
        assert_eq!(store.operands[1], Operand::IdRef(ext[0].result_id.unwrap()));
        // The image sits at set 0 binding 0.
        let decorated = |d: Decoration, v: u32| m.annotations.iter().any(|i| i.operands.get(1) == Some(&Operand::Decoration(d)) && i.operands.get(2) == Some(&Operand::LiteralBit32(v)));
        assert!(decorated(Decoration::DescriptorSet, 0) && decorated(Decoration::Binding, 0));
        assert!(m.types_global_values.iter().all(|i| !(i.class.opcode == Op::TypeStruct)), "no push constant block");
    }

    /// The draws of a window of a plane: each (level, layer) once, the base size halved per level and never below one texel, level-major. Must change nothing: no
    /// level or no layer is no pass, and one level of one layer is one pass of the whole size.
    #[test]
    fn n21ns2_passes_cover_each_level_and_layer_once() {
        let all = passes(100, 50, (0, 4), (0, 3));
        assert_eq!(all.len(), 12);
        let sizes: Vec<(u32, u32, u32, u32)> = all.iter().map(|p| (p.level, p.layer, p.width, p.height)).collect();
        let mut expected = Vec::new();
        for (level, (w, h)) in [(100, 50), (50, 25), (25, 12), (12, 6)].into_iter().enumerate() {
            for layer in 0..3 {
                expected.push((level as u32, layer, w, h));
            }
        }
        assert_eq!(sizes, expected);
        // A window that starts past level 0 and layer 0 draws only its own levels and layers, at their own sizes.
        let window = passes(100, 50, (1, 2), (2, 2));
        assert_eq!(
            window.iter().map(|p| (p.level, p.layer, p.width, p.height)).collect::<Vec<_>>(),
            vec![(1, 2, 50, 25), (1, 3, 50, 25), (2, 2, 25, 12), (2, 3, 25, 12)]
        );
        // A one-texel tail stays one texel.
        let tail = passes(2, 1, (0, 3), (0, 1));
        assert_eq!(tail.iter().map(|p| (p.width, p.height)).collect::<Vec<_>>(), vec![(2, 1), (1, 1), (1, 1)]);
        // Must change nothing.
        assert_eq!(passes(64, 64, (0, 1), (0, 1)), vec![Pass { level: 0, layer: 0, width: 64, height: 64 }]);
        assert!(passes(64, 64, (0, 0), (0, 1)).is_empty());
        assert!(passes(64, 64, (0, 3), (0, 0)).is_empty());
        // Past the 32nd level a 32-bit size has no more: the list stops, no shift overflows, and a window near the end of the range does not overflow either.
        assert_eq!(passes(1, 1, (0, 100), (0, 1)).len(), 32);
        assert!(passes(1, 1, (u32::MAX, 5), (u32::MAX, 5)).is_empty());
    }

    /// With no device the draw is not available (a unit test that builds none): the route keeps the named refusal.
    #[test]
    fn n21ns2_no_device_offers_no_draw() {
        if crate::gpu::vk::try_ctx().is_none() {
            assert!(!available());
        }
    }
}
