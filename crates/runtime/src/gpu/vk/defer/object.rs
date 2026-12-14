//! Shader-object commands that the ordinary device shims do not intercept.

use super::{Op, record};
use ash::{ext::shader_object, vk};

#[derive(Clone, Copy)]
pub(in crate::gpu) enum ShaderState {
    PolygonMode(vk::PolygonMode),
    DepthClamp(vk::Bool32),
    DepthClip(vk::Bool32),
    /// The clip volume -w <= z <= w (VK_EXT_depth_clip_control `negativeOneToOne`).
    DepthClipNegativeOneToOne(vk::Bool32),
    ProvokingVertex(vk::ProvokingVertexModeEXT),
    /// The line rasterization mode (VK_EXT_line_rasterization with the extended dynamic state 3 command).
    LineRasterizationMode(vk::LineRasterizationModeEXT),
    /// The depth clamp range of the draw's own (VK_EXT_depth_clamp_control, mode USER_DEFINED_RANGE): minDepthClamp, maxDepthClamp
    /// as f32 bits; `None` is the viewport's range (mode VIEWPORT_RANGE).
    DepthClampRange(Option<[u32; 2]>),
    /// The attachment aspects that may be read as non-attachments by the draws that write them (VK_EXT_attachment_feedback_loop_dynamic_state,
    /// `vkCmdSetAttachmentFeedbackLoopEnableEXT`).
    AttachmentFeedbackLoop(vk::ImageAspectFlags),
    /// The depth bias in the FLOAT representation (VK_EXT_depth_bias_control, `vkCmdSetDepthBias2EXT` with a `VkDepthBiasRepresentationInfoEXT` of
    /// `VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT` and `depthBiasExact`): constant factor, clamp and slope factor as f32 bits. The constant factor is a
    /// factor of the constant r = 1.
    DepthBiasFloat([u32; 3]),
    RasterSamples(vk::SampleCountFlags),
    SampleMask(vk::SampleCountFlags, [vk::SampleMask; 2]),
    AlphaToCoverage(vk::Bool32),
    /// VK_EXT_sample_locations' enable and the locations of a draw: `packed[8 * pixel + sample]` hold the hardware's signed 4-bit x (low nibble) and y
    /// (high nibble) in sixteenths from the pixel centre, `grid2` a 2x2 grid of pixels (`msaa::Locations::Custom`). 36 bytes the deferred list
    /// holds only for a draw that sets them.
    SampleLocationsEnable(vk::Bool32),
    SampleLocations { samples: vk::SampleCountFlags, grid2: bool, packed: [u8; 32] },
    AlphaToOne(vk::Bool32),
    /// The line stipple enable (VK_EXT_line_rasterization with the extended dynamic state 3 command) and the stipple (`vkCmdSetLineStippleEXT`).
    LineStippleEnable(vk::Bool32),
    LineStipple { factor: u32, pattern: u16 },
    /// VK_EXT_discard_rectangles (version 2): the enable, the mode, and the first `count` of `total` rectangles (the others of the device's list are
    /// set empty).
    DiscardEnable(vk::Bool32),
    DiscardMode(vk::DiscardRectangleModeEXT),
    DiscardRectangles { count: u8, total: u8, rects: [vk::Rect2D; 4] },
    /// VK_EXT_conservative_rasterization with the extended dynamic state 3 commands: the mode, and the extra primitive overestimation size (f32 bits).
    ConservativeMode(vk::ConservativeRasterizationModeEXT),
    ExtraOverestimation(u32),
    LogicOpEnable(vk::Bool32),
    LogicOp(vk::LogicOp),
    BlendEnable(u32, vk::Bool32),
    BlendEquation(u32, vk::ColorBlendEquationEXT),
    ColorWriteMask(u32, vk::ColorComponentFlags),
    /// `vkCmdDrawMeshTasksEXT(x, y, z)` (VK_EXT_mesh_shader, the geometry set's mesh form): a draw, not a state, but a command the ordinary device shims do
    /// not hold, recorded through the same list.
    DrawMesh([u32; 3]),
    /// `vkCmdSetFragmentShadingRateKHR`: the fragment size and the two combiner ops (VK_KHR_fragment_shading_rate).
    FragmentShadingRate([u32; 2], [vk::FragmentShadingRateCombinerOpKHR; 2]),
    /// A tessellation draw's patch size (`vkCmdSetPatchControlPointsEXT`, VK_EXT_extended_dynamic_state2): the generated first stage makes one control point a patch.
    PatchControlPoints(u32),
    /// A tessellation draw's domain origin (`vkCmdSetTessellationDomainOriginEXT`, VK_EXT_extended_dynamic_state3).
    TessellationDomainOrigin(vk::TessellationDomainOrigin),
}

impl ShaderState {
    pub(super) unsafe fn play(self, cb: vk::CommandBuffer, f: &shader_object::DeviceFn) {
        unsafe {
            match self {
                Self::PolygonMode(mode) => (f.cmd_set_polygon_mode_ext)(cb, mode),
                Self::DepthClamp(enable) => (f.cmd_set_depth_clamp_enable_ext)(cb, enable),
                Self::DepthClip(enable) => (f.cmd_set_depth_clip_enable_ext)(cb, enable),
                Self::DepthClipNegativeOneToOne(enable) => (f.cmd_set_depth_clip_negative_one_to_one_ext)(cb, enable),
                Self::ProvokingVertex(mode) => (f.cmd_set_provoking_vertex_mode_ext)(cb, mode),
                Self::LineRasterizationMode(mode) => (f.cmd_set_line_rasterization_mode_ext)(cb, mode),
                Self::DepthClampRange(range) => {
                    if let Some(set) = crate::gpu::native_pass::direct::device::set_depth_clamp_range() {
                        let r = range.map(|r| r.map(f32::from_bits));
                        set(cb, i32::from(r.is_some()), r.as_ref().map_or(std::ptr::null(), |r| r as *const [f32; 2]));
                    }
                }
                Self::AttachmentFeedbackLoop(aspects) => {
                    if let Some(set) = crate::gpu::native_pass::direct::device::set_feedback_loop_enable() {
                        set(cb, aspects);
                    }
                }
                Self::DepthBiasFloat(bias) => {
                    if let Some(set) = crate::gpu::native_pass::direct::device::set_depth_bias2() {
                        let [constant, clamp, slope] = bias.map(f32::from_bits);
                        let mut rep = vk::DepthBiasRepresentationInfoEXT::default()
                            .depth_bias_representation(vk::DepthBiasRepresentationEXT::FLOAT)
                            .depth_bias_exact(true);
                        let info = vk::DepthBiasInfoEXT::default()
                            .depth_bias_constant_factor(constant)
                            .depth_bias_clamp(clamp)
                            .depth_bias_slope_factor(slope)
                            .push_next(&mut rep);
                        set(cb, &info);
                    }
                }
                Self::RasterSamples(samples) => (f.cmd_set_rasterization_samples_ext)(cb, samples),
                Self::SampleMask(samples, mask) => (f.cmd_set_sample_mask_ext)(cb, samples, mask.as_ptr()),
                Self::AlphaToCoverage(enable) => (f.cmd_set_alpha_to_coverage_enable_ext)(cb, enable),
                Self::SampleLocationsEnable(enable) => (f.cmd_set_sample_locations_enable_ext)(cb, enable),
                Self::SampleLocations { samples, grid2, packed } => {
                    if let Some(set) = crate::gpu::native_pass::direct::device::set_sample_locations() {
                        // The location of sample `k` of the pixel at (x, y) of the grid is entry `(x + y * width) * samples + k` (Vulkan,
                        // VkSampleLocationsInfoEXT; RADV `radv_convert_user_sample_locs`), the pixels in hardware order X0Y0, X1Y0, X0Y1, X1Y1.
                        let per = samples.as_raw() as usize;
                        let pixels = if grid2 { 4 } else { 1 };
                        let mut locs = [vk::SampleLocationEXT { x: 0.0, y: 0.0 }; 32];
                        for p in 0..pixels {
                            for k in 0..per {
                                let (x, y) = crate::gpu::native_frame::msaa::vulkan_location(packed[8 * p + k]);
                                locs[p * per + k] = vk::SampleLocationEXT { x, y };
                            }
                        }
                        let g = if grid2 { 2 } else { 1 };
                        let info = vk::SampleLocationsInfoEXT::default()
                            .sample_locations_per_pixel(samples)
                            .sample_location_grid_size(vk::Extent2D { width: g, height: g })
                            .sample_locations(&locs[..pixels * per]);
                        set(cb, &info);
                    }
                }
                Self::AlphaToOne(enable) => (f.cmd_set_alpha_to_one_enable_ext)(cb, enable),
                Self::LineStippleEnable(enable) => (f.cmd_set_line_stipple_enable_ext)(cb, enable),
                Self::LineStipple { factor, pattern } => {
                    if let Some(set) = crate::gpu::native_pass::direct::device::set_line_stipple() {
                        set(cb, factor, pattern);
                    }
                }
                Self::DiscardEnable(enable) => {
                    if let Some((_, set, _)) = crate::gpu::native_pass::direct::device::set_discard_rectangles() {
                        set(cb, enable);
                    }
                }
                Self::DiscardMode(mode) => {
                    if let Some((_, _, set)) = crate::gpu::native_pass::direct::device::set_discard_rectangles() {
                        set(cb, mode);
                    }
                }
                Self::DiscardRectangles { count, total, rects } => {
                    if let Some((set, _, _)) = crate::gpu::native_pass::direct::device::set_discard_rectangles() {
                        // (Rectangles past `count` are empty: they contain no fragment, so they change neither mode's result.)
                        let mut all = [vk::Rect2D::default(); 16];
                        all[..usize::from(count).min(4)].copy_from_slice(&rects[..usize::from(count).min(4)]);
                        set(cb, 0, u32::from(total.min(16)), all.as_ptr());
                    }
                }
                Self::ConservativeMode(mode) => (f.cmd_set_conservative_rasterization_mode_ext)(cb, mode),
                Self::ExtraOverestimation(size) => (f.cmd_set_extra_primitive_overestimation_size_ext)(cb, f32::from_bits(size)),
                Self::LogicOpEnable(enable) => (f.cmd_set_logic_op_enable_ext)(cb, enable),
                Self::LogicOp(op) => (f.cmd_set_logic_op_ext)(cb, op),
                Self::BlendEnable(slot, enable) => (f.cmd_set_color_blend_enable_ext)(cb, slot, 1, &enable),
                Self::BlendEquation(slot, equation) => (f.cmd_set_color_blend_equation_ext)(cb, slot, 1, &equation),
                Self::ColorWriteMask(slot, mask) => (f.cmd_set_color_write_mask_ext)(cb, slot, 1, &mask),
                Self::DrawMesh(groups) => {
                    if let Some(draw) = crate::gpu::native_pass::direct::device::draw_mesh_tasks() {
                        draw(cb, groups[0], groups[1], groups[2]);
                    }
                }
                Self::FragmentShadingRate(size, ops) => crate::gpu::vk::fsr_record(cb, size, ops),
                Self::PatchControlPoints(points) => (f.cmd_set_patch_control_points_ext)(cb, points),
                Self::TessellationDomainOrigin(origin) => (f.cmd_set_tessellation_domain_origin_ext)(cb, origin),
            }
        }
    }
}

/// Like the ordinary shims, the command buffer must be recorded from its
/// owning thread. An unclaimed buffer is recorded through the loaded device.
pub(in crate::gpu) unsafe fn bind_shaders(
    cb: vk::CommandBuffer,
    loader: &shader_object::DeviceFn,
    stages: &[vk::ShaderStageFlags],
    shaders: &[vk::ShaderEXT],
) {
    assert_eq!(stages.len(), shaders.len());
    if !record(cb, |list| {
        let stages = list.put(stages.as_ptr(), stages.len() as u32);
        let shaders = list.put(shaders.as_ptr(), shaders.len() as u32);
        list.ops.push(Op::BindShaders(stages, shaders));
    }) {
        super::direct(cb);
        unsafe { (loader.cmd_bind_shaders_ext)(cb, stages.len() as u32, stages.as_ptr(), shaders.as_ptr()) };
    }
}

pub(in crate::gpu) unsafe fn vertex_input(
    cb: vk::CommandBuffer,
    loader: &shader_object::DeviceFn,
    bindings: &[vk::VertexInputBindingDescription2EXT<'_>],
    attributes: &[vk::VertexInputAttributeDescription2EXT<'_>],
) {
    // The deferred arena owns the descriptions, including all their data.
    assert!(bindings.iter().all(|b| b.p_next.is_null()) && attributes.iter().all(|a| a.p_next.is_null()));
    if !record(cb, |list| {
        let bindings = list.put(bindings.as_ptr(), bindings.len() as u32);
        let attributes = list.put(attributes.as_ptr(), attributes.len() as u32);
        list.ops.push(Op::VertexInput(bindings, attributes));
    }) {
        super::direct(cb);
        unsafe { (loader.cmd_set_vertex_input_ext)(cb, bindings.len() as u32, bindings.as_ptr(), attributes.len() as u32, attributes.as_ptr()) };
    }
}

pub(in crate::gpu) unsafe fn shader_state(cb: vk::CommandBuffer, loader: &shader_object::DeviceFn, state: ShaderState) {
    if !record(cb, |list| list.ops.push(Op::ShaderState(state))) {
        super::direct(cb);
        unsafe { state.play(cb, loader) };
    }
}

pub(in crate::gpu) unsafe fn viewports_with_count(cb: vk::CommandBuffer, device: &ash::Device, viewports: &[vk::Viewport]) {
    if !record(cb, |list| {
        let viewports = list.put(viewports.as_ptr(), viewports.len() as u32);
        list.ops.push(Op::ViewportsWithCount(viewports));
    }) {
        super::direct(cb);
        unsafe { device.cmd_set_viewport_with_count(cb, viewports) };
    }
}

pub(in crate::gpu) unsafe fn scissors_with_count(cb: vk::CommandBuffer, device: &ash::Device, scissors: &[vk::Rect2D]) {
    if !record(cb, |list| {
        let scissors = list.put(scissors.as_ptr(), scissors.len() as u32);
        list.ops.push(Op::ScissorsWithCount(scissors));
    }) {
        super::direct(cb);
        unsafe { device.cmd_set_scissor_with_count(cb, scissors) };
    }
}
