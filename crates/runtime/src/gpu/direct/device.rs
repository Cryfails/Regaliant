//! Device features for the native shader-object device.

use ash::{ext, vk};
use crate::gpu::offer_mesh::MeshOffer;
use std::ffi::{CStr, c_char};
use std::sync::atomic::{AtomicBool, Ordering};

static TOOL: AtomicBool = AtomicBool::new(false);

pub(in crate::gpu) fn enable_tool() {
    TOOL.store(true, Ordering::Relaxed);
}

pub(in crate::gpu) fn tool_enabled() -> bool {
    TOOL.load(Ordering::Relaxed)
}

/// The most stages one graphics bind names (`Capabilities::bind_slots`).
pub(crate) const MAX_BIND_SLOTS: usize = 6;

/// The Vulkan rules use enabled features, which can differ from support.
#[derive(Clone, Copy, Default)]
pub(crate) struct Capabilities {
    pub geometry_shader: bool,
    /// The core feature `tessellationShader`, enabled where the device reports it (`vk/mod.rs`), with the two limits a tessellation draw is checked against
    /// (`maxTessellationGenerationLevel`, `maxTessellationPatchSize`; 0 where the feature is off). With it enabled every draw binds the control and
    /// evaluation stages (null for a draw that is not a tessellation draw; VUID-vkCmdDraw-None-08688 and -08689).
    pub tessellation: bool,
    pub tess_max_level: u32,
    pub tess_max_patch: u32,
    /// `maxComputeWorkGroupInvocations`: the most invocations of a thread group (the hull pass of a tessellation draw runs a group of whole patches).
    pub compute_group_max: u32,
    pub depth_bounds: bool,
    pub depth_clamp: bool,
    pub depth_clip: bool,
    pub alpha_to_one: bool,
    pub logic_op: bool,
    pub max_indirect_count: u32,
    pub draw_indirect_first_instance: bool,
    pub depth_bias_clamp: bool,
    pub fill_mode_non_solid: bool,
    pub wide_lines: bool,
    /// `VK_EXT_legacy_vertex_attributes` (`legacyVertexAttributes`, enabled): an attribute's address need not be a multiple of the
    /// component size (or of a packed format's size) and its numeric type need not match the input variable's.
    pub legacy_vertex_attributes: bool,
    /// VK_EXT_depth_range_unrestricted is enabled: a viewport depth range and a depth bounds range outside [0, 1] are valid.
    pub depth_range_unrestricted: bool,
    /// VK_EXT_depth_clip_control with its dynamic state: the clip volume -w <= z <= w (`negativeOneToOne`).
    pub depth_clip_control: bool,
    /// VK_EXT_provoking_vertex with `provokingVertexLast` and its dynamic state.
    pub provoking_last: bool,
    /// VK_EXT_depth_clamp_control with `vkCmdSetDepthClampRangeEXT`: the depth clamp range of the draw's own.
    pub depth_clamp_control: bool,
    /// VK_EXT_line_rasterization with `bresenhamLines` and the extended dynamic state 3 `vkCmdSetLineRasterizationModeEXT`: the
    /// diamond-exit line mode (`VK_LINE_RASTERIZATION_MODE_BRESENHAM`) is offered.
    pub line_bresenham: bool,
    /// The same with `rectangularLines`: `VK_LINE_RASTERIZATION_MODE_RECTANGULAR` is offered.
    pub line_rectangular: bool,
    /// The sample counts of a framebuffer with colour attachments, with depth attachments (the limits' depth and stencil counts both), and
    /// with no attachment (`VkPhysicalDeviceLimits::framebufferColorSampleCounts` and the others): what a multisampled draw may ask for.
    pub color_sample_counts: vk::SampleCountFlags,
    pub depth_sample_counts: vk::SampleCountFlags,
    pub no_attachment_sample_counts: vk::SampleCountFlags,
    /// `VkPhysicalDeviceLimits::standardSampleLocations`: the device's sample locations are the Vulkan standard table's.
    pub standard_sample_locations: bool,
    /// VK_EXT_sample_locations is enabled with its dynamic state and its command loaded.
    pub sample_locations: bool,
    /// `VkPhysicalDeviceSampleLocationsPropertiesEXT::sampleLocationSampleCounts` and `maxSampleLocationGridSize` (zero without the extension).
    pub sample_location_counts: vk::SampleCountFlags,
    pub sample_location_grid: [u32; 2],
    pub sample_location_grids: [[u32; 2]; 5],
    pub sample_location_range: [f32; 2],
    pub sample_location_bits: u32,
    pub variable_sample_locations: bool,
    /// VK_EXT_primitive_topology_list_restart with `primitiveTopologyListRestart` (Vulkan, VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT:
    /// "list type primitives ... can use the primitive restart index value in index buffers"): a list topology may have the restart enabled.
    pub list_restart: bool,
    /// VK_KHR_index_type_uint8 (or VK_EXT_index_type_uint8) with `indexTypeUint8` (Vulkan, VkPhysicalDeviceIndexTypeUint8FeaturesKHR: "indexTypeUint8 indicates
    /// that VK_INDEX_TYPE_UINT8 can be used with vkCmdBindIndexBuffer"): the 8-bit index type (the console's VGT_INDEX_8) may be bound.
    pub index_uint8: bool,
    /// VK_EXT_depth_bias_control with `floatRepresentation` and `depthBiasExact` (and `vkCmdSetDepthBias2EXT`): a depth bias whose constant factor
    /// is a factor of the constant r = 1 (VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT: "a factor of constant r equal to 1"), applied without scaling.
    pub depth_bias_float: bool,
    /// The core feature `largePoints` (VkPhysicalDeviceFeatures: "If this feature is not enabled, only a point size of 1.0 written by a shader
    /// is supported"): a point of another size than 1.0.
    pub large_points: bool,
    /// The device's `pointSizeRange` limit (VkPhysicalDeviceLimits): the range Vulkan clamps a written `PointSize` to.
    pub point_size_range: [f32; 2],
    /// The core feature `sampleRateShading` (VkPhysicalDeviceFeatures: "specifies whether Sample Shading and multisample interpolation are
    /// supported. If this feature is not enabled, the sampleShadingEnable member of the VkPipelineMultisampleStateCreateInfo structure must be
    /// set to VK_FALSE"; a module that declares SampleRateShading, as one reading SampleId does, needs it): a pixel stage that runs for every sample.
    pub sample_rate_shading: bool,
    /// VK_EXT_line_rasterization's `stippledRectangularLines` and `stippledBresenhamLines` with the extended dynamic state 3 `vkCmdSetLineStippleEnableEXT`
    /// (and `vkCmdSetLineStippleEXT` loaded): a stippled line of the rectangular, or the diamond-exit (Bresenham) mode, is offered. A draw whose line
    /// mode is `DEFAULT` needs both (`strictLines` decides which of the two it is, and the made-up device report need not say).
    pub line_stipple_rectangular: bool,
    pub line_stipple_bresenham: bool,
    /// VK_EXT_discard_rectangles (version 2, with `vkCmdSetDiscardRectangleEnableEXT` and `...ModeEXT` loaded):
    /// `VkPhysicalDeviceDiscardRectanglePropertiesEXT::maxDiscardRectangles`, or 0 where the extension is not offered.
    pub max_discard_rectangles: u32,
    /// VK_EXT_conservative_rasterization with the extended dynamic state 3 conservative mode and extra primitive overestimation size: the
    /// overestimate mode is offered; with `VkPhysicalDeviceConservativeRasterizationPropertiesEXT::primitiveUnderestimation` the underestimate mode too.
    pub conservative_over: bool,
    pub conservative_under: bool,
    /// VK_EXT_conservative_rasterization's `degenerateTrianglesRasterized` and `degenerateLinesRasterized` (the primitives that collapse to zero area or
    /// length are kept, not discarded, under the overestimate mode) and `conservativePointAndLineRasterization` (the mode applies to lines and points,
    /// not triangles only); each false where the extension, or its dynamic state, is not offered. A draw whose zero viewport scale makes a primitive
    /// degenerate under the overestimate mode asks for them (`State::validate`).
    pub conservative_degenerate_triangles: bool,
    pub conservative_degenerate_lines: bool,
    pub conservative_point_and_line: bool,
    /// A draw may read and write one (level, layer) cell of an attachment, colour or depth/stencil (an attachment feedback loop): both of
    /// VK_EXT_attachment_feedback_loop_layout's `attachmentFeedbackLoopLayout` (the image usage bit, the `ATTACHMENT_FEEDBACK_LOOP_OPTIMAL` layout and a
    /// non-NONE aspect mask for `vkCmdSetAttachmentFeedbackLoopEnableEXT`, VUID-vkCmdSetAttachmentFeedbackLoopEnableEXT-attachmentFeedbackLoopLayout-08864) and
    /// VK_EXT_attachment_feedback_loop_dynamic_state's `attachmentFeedbackLoopDynamicState` (the command itself, which a draw with shader objects
    /// needs: VUID-vkCmdSetAttachmentFeedbackLoopEnableEXT-attachmentFeedbackLoopDynamicState-08862), enabled, with the command loaded. Either one
    /// missing: false, and a draw that reads what it renders keeps its named refusal. How the loop is enabled for an attachment is
    /// [`Capabilities::feedback_loop_optimal`].
    pub attachment_feedback_loop: bool,
    /// The loop is enabled by the layout, not by `VkAttachmentFeedbackLoopInfoEXT` (only meaningful with `attachment_feedback_loop`): the device does not
    /// report VK_KHR_unified_image_layouts' `unifiedImageLayouts`, and "VkAttachmentFeedbackLoopInfoEXT::feedbackLoopEnable ... must be VK_FALSE" without
    /// it (VUID-VkAttachmentFeedbackLoopInfoEXT-unifiedImageLayouts-10782). Vulkan, Render Pass, "Non-Overlapping Access Between Resources": "Feedback loop
    /// is enabled for an attachment if ... The corresponding attachment is in the VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT layout". The
    /// attachment, and the sampled views of its image the draws of the instance read, are then in that layout (Resource Creation, image layouts:
    /// "must only be used as either a color attachment or depth/stencil attachment and/or read-only access in a shader as a sampled image ... or input
    /// attachment"), which no storage view names (a storage view of a loop image is refused there). With `unifiedImageLayouts` (false here) the image
    /// stays in GENERAL and the info structure turns the loop on.
    pub feedback_loop_optimal: bool,
    /// What the device offers of the mesh stage (`VK_EXT_mesh_shader`, `offer_mesh`), as the device was created with it: `offered()` is true when the extension
    /// and the `meshShader` feature are enabled, and then every graphics bind names the mesh stage (null for a draw that is not a mesh draw). The geometry
    /// set of a draw runs as a mesh shader (`native_frame::draw::vgt_gs`).
    pub mesh: MeshOffer,
    /// VK_KHR_fragment_shading_rate as enabled (covdbz4): the pipeline rate command, the attachment, the limits and the sizes shaded at. Off
    /// (`FsrCaps::OFF`) where the extension or the features are not offered: every draw then shades at full rate, a named fallback.
    pub fsr: crate::gpu::offer::FsrCaps,
}

impl Capabilities {
    /// The shader stages one graphics bind names: vertex and fragment, the geometry slot where the device enables geometryShader, and the control and
    /// evaluation slots where it enables tessellationShader, and the mesh slot where it enables meshShader. Enabled stages may be bound null.
    pub const fn bind_slots(&self) -> usize {
        2 + self.geometry_shader as usize + 2 * self.tessellation as usize + self.mesh.offered() as usize
    }

    /// Builds one graphics bind. Optional stages follow vertex and fragment in this order: geometry, tessellation control and evaluation, then mesh.
    pub fn bind_list(
        &self, vertex: vk::ShaderEXT, fragment: vk::ShaderEXT, geometry: vk::ShaderEXT, tess: (vk::ShaderEXT, vk::ShaderEXT), mesh: vk::ShaderEXT,
    ) -> ([vk::ShaderStageFlags; MAX_BIND_SLOTS], [vk::ShaderEXT; MAX_BIND_SLOTS], usize) {
        let mut stages = [vk::ShaderStageFlags::empty(); MAX_BIND_SLOTS];
        let mut handles = [vk::ShaderEXT::null(); MAX_BIND_SLOTS];
        stages[..2].copy_from_slice(&[vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT]);
        handles[..2].copy_from_slice(&[vertex, fragment]);
        let mut len = 2;
        if self.geometry_shader {
            (stages[len], handles[len]) = (vk::ShaderStageFlags::GEOMETRY, geometry);
            len += 1;
        }
        if self.tessellation {
            (stages[len], handles[len]) = (vk::ShaderStageFlags::TESSELLATION_CONTROL, tess.0);
            (stages[len + 1], handles[len + 1]) = (vk::ShaderStageFlags::TESSELLATION_EVALUATION, tess.1);
            len += 2;
        }
        if self.mesh.offered() {
            (stages[len], handles[len]) = (vk::ShaderStageFlags::MESH_EXT, mesh);
            len += 1;
        }
        (stages, handles, len)
    }

    /// Whether the device sets the line rasterization mode as dynamic state (one of the two modes beyond `DEFAULT` is offered).
    pub const fn line_modes(&self) -> bool {
        self.line_bresenham || self.line_rectangular
    }

    /// Whether the device enables VK_EXT_line_rasterization at all (a line mode, or a stippled line, is offered).
    pub const fn line_extension(&self) -> bool {
        self.line_modes() || self.line_stipple_rectangular || self.line_stipple_bresenham
    }

    /// Whether the device offers a stippled line of Vulkan line rasterization mode `mode`: `DEFAULT` needs both (see the fields).
    pub fn stipple_offered(&self, mode: vk::LineRasterizationModeEXT) -> bool {
        match mode {
            vk::LineRasterizationModeEXT::BRESENHAM => self.line_stipple_bresenham,
            vk::LineRasterizationModeEXT::RECTANGULAR => self.line_stipple_rectangular,
            vk::LineRasterizationModeEXT::DEFAULT => self.line_stipple_bresenham && self.line_stipple_rectangular,
            _ => false,
        }
    }

    /// A device report that offers nothing optional and has no multisample counts: the base of the made-up reports of the tests (`..Capabilities::OFF`).
    pub const OFF: Capabilities = Capabilities {
        geometry_shader: false, tessellation: false, tess_max_level: 0, tess_max_patch: 0, compute_group_max: 0, depth_bounds: false, depth_clamp: false, depth_bias_clamp: false, depth_clip: false, alpha_to_one: false, logic_op: false,
        max_indirect_count: 1, draw_indirect_first_instance: false, fill_mode_non_solid: false, wide_lines: false, legacy_vertex_attributes: false,
        depth_range_unrestricted: false, depth_clip_control: false, provoking_last: false, depth_clamp_control: false, line_bresenham: false, line_rectangular: false, list_restart: false, index_uint8: false, depth_bias_float: false, large_points: false, point_size_range: [1.0, 1.0], sample_rate_shading: false, attachment_feedback_loop: false, feedback_loop_optimal: false,
        line_stipple_rectangular: false, line_stipple_bresenham: false, max_discard_rectangles: 0, conservative_over: false, conservative_under: false,
        conservative_degenerate_triangles: false, conservative_degenerate_lines: false, conservative_point_and_line: false, mesh: MeshOffer::NONE,
        fsr: crate::gpu::offer::FsrCaps::OFF,
        color_sample_counts: vk::SampleCountFlags::empty(), depth_sample_counts: vk::SampleCountFlags::empty(), no_attachment_sample_counts: vk::SampleCountFlags::empty(),
        standard_sample_locations: false, sample_locations: false, sample_location_counts: vk::SampleCountFlags::empty(), sample_location_grid: [0, 0],
        sample_location_grids: [[0; 2]; 5], sample_location_range: [0.0; 2], sample_location_bits: 0, variable_sample_locations: false,
    };
}

/// VkPhysicalDeviceDepthClampControlFeaturesEXT (VK_EXT_depth_clamp_control; the ash this port builds with has no binding for it).
#[repr(C)]
pub(in crate::gpu) struct DepthClampControlFeatures {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    depth_clamp_control: vk::Bool32,
}
// SAFETY: a plain feature structure of the specification's layout, chained only through `push_next`.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for DepthClampControlFeatures {}
unsafe impl vk::ExtendsDeviceCreateInfo for DepthClampControlFeatures {}
unsafe impl Send for DepthClampControlFeatures {}
unsafe impl Sync for DepthClampControlFeatures {}

impl DepthClampControlFeatures {
    /// VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_CONTROL_FEATURES_EXT (Vulkan registry: 1000582000).
    fn new(on: bool) -> Self {
        Self { s_type: vk::StructureType::from_raw(1_000_582_000), p_next: std::ptr::null_mut(), depth_clamp_control: on.into() }
    }
}

/// `vkCmdSetDepthClampRangeEXT(commandBuffer, depthClampMode, pDepthClampRange)`, loaded when the device enables the extension.
pub(in crate::gpu) type SetDepthClampRange = unsafe extern "system" fn(vk::CommandBuffer, i32, *const [f32; 2]);
static CLAMP_RANGE: std::sync::OnceLock<SetDepthClampRange> = std::sync::OnceLock::new();
static SAMPLE_LOCATIONS: std::sync::OnceLock<vk::PFN_vkCmdSetSampleLocationsEXT> = std::sync::OnceLock::new();

/// `vkCmdSetSampleLocationsEXT`, loaded when the device enables VK_EXT_sample_locations.
pub(in crate::gpu) fn set_sample_locations() -> Option<vk::PFN_vkCmdSetSampleLocationsEXT> {
    SAMPLE_LOCATIONS.get().copied()
}

static DISCARD_RECTANGLE: std::sync::OnceLock<vk::PFN_vkCmdSetDiscardRectangleEXT> = std::sync::OnceLock::new();
static DISCARD_RECTANGLE_ENABLE: std::sync::OnceLock<vk::PFN_vkCmdSetDiscardRectangleEnableEXT> = std::sync::OnceLock::new();
static DISCARD_RECTANGLE_MODE: std::sync::OnceLock<vk::PFN_vkCmdSetDiscardRectangleModeEXT> = std::sync::OnceLock::new();
static LINE_STIPPLE: std::sync::OnceLock<vk::PFN_vkCmdSetLineStippleKHR> = std::sync::OnceLock::new();

/// `vkCmdSetDiscardRectangleEXT`, `vkCmdSetDiscardRectangleEnableEXT` and `vkCmdSetDiscardRectangleModeEXT`, loaded when the device enables
/// VK_EXT_discard_rectangles (version 2).
pub(in crate::gpu) fn set_discard_rectangles() -> Option<(vk::PFN_vkCmdSetDiscardRectangleEXT, vk::PFN_vkCmdSetDiscardRectangleEnableEXT, vk::PFN_vkCmdSetDiscardRectangleModeEXT)> {
    Some((DISCARD_RECTANGLE.get().copied()?, DISCARD_RECTANGLE_ENABLE.get().copied()?, DISCARD_RECTANGLE_MODE.get().copied()?))
}

/// `vkCmdSetLineStippleEXT` (`vkCmdSetLineStippleKHR` under the KHR name), loaded when the device enables a stippled line.
pub(in crate::gpu) fn set_line_stipple() -> Option<vk::PFN_vkCmdSetLineStippleKHR> {
    LINE_STIPPLE.get().copied()
}

pub(in crate::gpu) fn set_depth_clamp_range() -> Option<SetDepthClampRange> {
    CLAMP_RANGE.get().copied()
}

static DRAW_MESH_TASKS: std::sync::OnceLock<vk::PFN_vkCmdDrawMeshTasksEXT> = std::sync::OnceLock::new();

/// `vkCmdDrawMeshTasksEXT`, loaded when the device enables VK_EXT_mesh_shader.
pub(in crate::gpu) fn draw_mesh_tasks() -> Option<vk::PFN_vkCmdDrawMeshTasksEXT> {
    DRAW_MESH_TASKS.get().copied()
}

/// `vkCmdSetDepthBias2EXT(commandBuffer, pDepthBiasInfo)`, loaded when the device enables VK_EXT_depth_bias_control.
pub(in crate::gpu) type SetDepthBias2 = unsafe extern "system" fn(vk::CommandBuffer, *const vk::DepthBiasInfoEXT<'_>);
static DEPTH_BIAS2: std::sync::OnceLock<SetDepthBias2> = std::sync::OnceLock::new();

pub(in crate::gpu) fn set_depth_bias2() -> Option<SetDepthBias2> {
    DEPTH_BIAS2.get().copied()
}

/// `VkPhysicalDeviceLegacyVertexAttributesFeaturesEXT` (VK_EXT_legacy_vertex_attributes). The `ash` this port builds with predates the
/// extension, so the structure is declared here with the layout and `sType` the Vulkan registry gives it
/// (`VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_FEATURES_EXT = 1000495000`).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct LegacyVertexAttributesFeatures {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    legacy_vertex_attributes: vk::Bool32,
}

impl Default for LegacyVertexAttributesFeatures {
    fn default() -> Self {
        Self { s_type: <Self as vk::TaggedStructure>::STRUCTURE_TYPE, p_next: std::ptr::null_mut(), legacy_vertex_attributes: vk::FALSE }
    }
}

// SAFETY: `#[repr(C)]` with `s_type` and `p_next` first, `s_type` the registry value; it extends the device create info and the
// features query as the extension's specification says.
unsafe impl vk::TaggedStructure for LegacyVertexAttributesFeatures {
    const STRUCTURE_TYPE: vk::StructureType = vk::StructureType::from_raw(1000495000);
}
unsafe impl vk::ExtendsDeviceCreateInfo for LegacyVertexAttributesFeatures {}
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for LegacyVertexAttributesFeatures {}

/// `VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR` (VK_KHR_unified_image_layouts). The `ash` this port builds with predates the extension, so the
/// structure is declared here with the layout and `sType` the Vulkan registry gives it
/// (`VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFIED_IMAGE_LAYOUTS_FEATURES_KHR = 1000527000`: the registry numbers VK_KHR_unified_image_layouts
/// as extension 528, and an enum of extension n is 1000000000 + (n - 1) * 1000 + its offset, 0 for the first; the members are the reference page's). Members: `unifiedImageLayouts`, then
/// `unifiedImageLayoutsVideo` (a video feature, never asked for: left FALSE).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct UnifiedImageLayoutsFeatures {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    unified_image_layouts: vk::Bool32,
    pub(in crate::gpu) unified_image_layouts_video: vk::Bool32,
}

impl Default for UnifiedImageLayoutsFeatures {
    fn default() -> Self {
        Self { s_type: <Self as vk::TaggedStructure>::STRUCTURE_TYPE, p_next: std::ptr::null_mut(), unified_image_layouts: vk::FALSE, unified_image_layouts_video: vk::FALSE }
    }
}

// SAFETY: `#[repr(C)]` with `s_type` and `p_next` first, `s_type` the registry value; it extends the device create info and the features
// query as the extension's specification says.
unsafe impl vk::TaggedStructure for UnifiedImageLayoutsFeatures {
    const STRUCTURE_TYPE: vk::StructureType = vk::StructureType::from_raw(1_000_527_000);
}
unsafe impl vk::ExtendsDeviceCreateInfo for UnifiedImageLayoutsFeatures {}
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for UnifiedImageLayoutsFeatures {}
unsafe impl Send for UnifiedImageLayoutsFeatures {}
unsafe impl Sync for UnifiedImageLayoutsFeatures {}

const UNIFIED_IMAGE_LAYOUTS: &CStr = c"VK_KHR_unified_image_layouts";
const FEEDBACK_LOOP_LAYOUT: &CStr = c"VK_EXT_attachment_feedback_loop_layout";
const FEEDBACK_LOOP_DYNAMIC_STATE: &CStr = c"VK_EXT_attachment_feedback_loop_dynamic_state";

/// `vkCmdSetAttachmentFeedbackLoopEnableEXT(commandBuffer, aspectMask)`, loaded when the device enables the extension.
pub(in crate::gpu) type SetFeedbackLoopEnable = unsafe extern "system" fn(vk::CommandBuffer, vk::ImageAspectFlags);
static FEEDBACK_LOOP_ENABLE: std::sync::OnceLock<SetFeedbackLoopEnable> = std::sync::OnceLock::new();

pub(in crate::gpu) fn set_feedback_loop_enable() -> Option<SetFeedbackLoopEnable> {
    FEEDBACK_LOOP_ENABLE.get().copied()
}

const LEGACY_VERTEX_ATTRIBUTES: &CStr = c"VK_EXT_legacy_vertex_attributes";
const INDEX_UINT8_KHR: &CStr = c"VK_KHR_index_type_uint8";
const INDEX_UINT8_EXT: &CStr = c"VK_EXT_index_type_uint8";
const LINE_RASTERIZATION_EXT: &CStr = c"VK_EXT_line_rasterization";
const LINE_RASTERIZATION_KHR: &CStr = c"VK_KHR_line_rasterization";

pub(crate) struct Device {
    pub shaders: ext::shader_object::Device,
    pub capabilities: Capabilities,
    pub(super) cache: parking_lot::Mutex<super::shaders::ShaderCache>,
    pub(in crate::gpu) store: Option<super::store::startup::NativeStore>,
}

/// The feature structures the physical device reported for the extensions the engine asks for (`Enable::query`; a unit test builds one
/// from a made-up report).
pub(in crate::gpu) struct Report {
    pub object: vk::PhysicalDeviceShaderObjectFeaturesEXT<'static>,
    pub eds1: vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT<'static>,
    pub eds2: vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT<'static>,
    pub eds3: vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT<'static>,
    pub vertex: vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT<'static>,
    pub legacy_vertex: LegacyVertexAttributesFeatures,
    pub clip: vk::PhysicalDeviceDepthClipEnableFeaturesEXT<'static>,
    pub clip_control: vk::PhysicalDeviceDepthClipControlFeaturesEXT<'static>,
    pub provoking: vk::PhysicalDeviceProvokingVertexFeaturesEXT<'static>,
    pub clamp_control: DepthClampControlFeatures,
    pub list_restart: vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT<'static>,
    pub index_uint8: vk::PhysicalDeviceIndexTypeUint8FeaturesKHR<'static>,
    pub bias_control: vk::PhysicalDeviceDepthBiasControlFeaturesEXT<'static>,
    pub line: vk::PhysicalDeviceLineRasterizationFeaturesEXT<'static>,
    pub feedback_layout: vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT<'static>,
    pub feedback_dynamic: vk::PhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT<'static>,
    pub unified: UnifiedImageLayoutsFeatures,
    /// VK_EXT_sample_locations' properties (counts, grid, precision, range): asked only where the extension and its dynamic state are, else zero.
    pub locs: vk::PhysicalDeviceSampleLocationsPropertiesEXT<'static>,
    pub loc_grids: [[u32; 2]; 5],
    /// VK_EXT_discard_rectangles' `maxDiscardRectangles` (0 where the extension is not offered).
    pub max_discard_rectangles: u32,
    /// VK_EXT_conservative_rasterization's `primitiveUnderestimation` (false where the extension, or its dynamic state, is not offered).
    pub conservative_underestimation: bool,
    /// The same extension's `degenerateTrianglesRasterized`, `degenerateLinesRasterized` and `conservativePointAndLineRasterization` (false where it is not offered).
    pub conservative_degenerate_triangles: bool,
    pub conservative_degenerate_lines: bool,
    pub conservative_point_and_line: bool,
    /// What the device reports of the mesh stage (`offer_mesh`, read with the device report): None offered is `MeshOffer::NONE`.
    pub mesh: MeshOffer,
    /// What the device report says of fragment shading rates (`FsrCaps::of`; `FsrCaps::OFF` where the extension is not offered).
    pub fsr: crate::gpu::offer::FsrCaps,
}

/// Feature structures are kept alive through vkCreateDevice.
pub(in crate::gpu) struct Enable {
    object: vk::PhysicalDeviceShaderObjectFeaturesEXT<'static>,
    eds1: vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT<'static>,
    eds2: vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT<'static>,
    eds3: vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT<'static>,
    vertex: vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT<'static>,
    legacy_vertex: LegacyVertexAttributesFeatures,
    clip: vk::PhysicalDeviceDepthClipEnableFeaturesEXT<'static>,
    clip_control: vk::PhysicalDeviceDepthClipControlFeaturesEXT<'static>,
    provoking: vk::PhysicalDeviceProvokingVertexFeaturesEXT<'static>,
    line: vk::PhysicalDeviceLineRasterizationFeaturesEXT<'static>,
    /// The extension name the device offers the line rasterization features under (EXT, else KHR).
    line_name: &'static CStr,
    clamp_control: DepthClampControlFeatures,
    list_restart: vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT<'static>,
    index_uint8: vk::PhysicalDeviceIndexTypeUint8FeaturesKHR<'static>,
    /// The extension name the device offers the 8-bit index type under (KHR, else EXT; both share the structure and the index type value).
    index_uint8_name: &'static CStr,
    bias_control: vk::PhysicalDeviceDepthBiasControlFeaturesEXT<'static>,
    feedback_layout: vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT<'static>,
    feedback_dynamic: vk::PhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT<'static>,
    unified: UnifiedImageLayoutsFeatures,
    /// VkPhysicalDeviceFragmentShadingRateFeaturesKHR as enabled: the pipeline and attachment rates where the report offers them, never the
    /// primitive rate.
    fsr_features: vk::PhysicalDeviceFragmentShadingRateFeaturesKHR<'static>,
    has_eds3: bool,
    /// `meshShader` (and nothing of the task stage): the geometry set's mesh form.
    mesh: vk::PhysicalDeviceMeshShaderFeaturesEXT<'static>,
    /// VK_EXT_shader_stencil_export (no feature structure): a pixel shader's export to the Z target writes the stencil reference
    /// (`FragStencilRefEXT`, `rdna::translate::mem::mrtz`).
    stencil_export: bool,
    /// VK_EXT_post_depth_coverage (no feature structure): the `PostDepthCoverage` execution mode of a pixel stage's second form.
    post_depth_coverage: bool,
    capabilities: Capabilities,
}

impl Enable {
    pub(in crate::gpu) fn query(
        entry: &ash::Entry,
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        has: impl Fn(&CStr) -> bool,
        core: &vk::PhysicalDeviceFeatures,
        limits: &vk::PhysicalDeviceLimits,
    ) -> Option<Self> {
        // The commands the native device records on every draw need the extended dynamic state bits and the vertex input state (no
        // per-draw test of them): a device that does not offer all of them gets no native device, by these names, and the old path
        // stays (`Offer::direct_missing`).
        if let Some(missing) = crate::gpu::offer::current().map(|o| o.direct_missing()).filter(|m| !m.is_empty()) {
            crate::info!("DIRECT DEVICE off: the device does not offer {}", missing.join(", "));
            return None;
        }
        if !has(ext::shader_object::NAME) {
            return None;
        }
        let mut object = vk::PhysicalDeviceShaderObjectFeaturesEXT::default();
        let mut eds1 = vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default();
        let mut eds2 = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default();
        let mut eds3 = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
        let mut vertex = vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT::default();
        let mut clip = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default();
        let mut legacy_vertex = LegacyVertexAttributesFeatures::default();
        let mut clip_control = vk::PhysicalDeviceDepthClipControlFeaturesEXT::default();
        let mut provoking = vk::PhysicalDeviceProvokingVertexFeaturesEXT::default();
        let mut line = vk::PhysicalDeviceLineRasterizationFeaturesEXT::default();
        let line_name: &'static CStr = if has(LINE_RASTERIZATION_EXT) { LINE_RASTERIZATION_EXT } else { LINE_RASTERIZATION_KHR };
        let mut clamp_control = DepthClampControlFeatures::new(false);
        let mut list_restart = vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT::default();
        let mut index_uint8 = vk::PhysicalDeviceIndexTypeUint8FeaturesKHR::default();
        let mut bias_control = vk::PhysicalDeviceDepthBiasControlFeaturesEXT::default();
        let mut feedback_layout = vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT::default();
        let mut feedback_dynamic = vk::PhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT::default();
        let mut unified = UnifiedImageLayoutsFeatures::default();
        let has_eds3 = has(ext::extended_dynamic_state3::NAME);
        {
            let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut object);
            if has(ext::extended_dynamic_state::NAME) {
                features = features.push_next(&mut eds1);
            }
            if has(ext::extended_dynamic_state2::NAME) {
                features = features.push_next(&mut eds2);
            }
            if has_eds3 {
                features = features.push_next(&mut eds3);
            }
            if has(ext::vertex_input_dynamic_state::NAME) {
                features = features.push_next(&mut vertex);
            }
            if has(ext::depth_clip_enable::NAME) {
                features = features.push_next(&mut clip);
            }
            // (Only with the vertex input state dynamic: the extension's rules are about it.)
            if has(LEGACY_VERTEX_ATTRIBUTES) && has(ext::vertex_input_dynamic_state::NAME) {
                features = features.push_next(&mut legacy_vertex);
            }
            if has(c"VK_EXT_depth_clip_control") {
                features = features.push_next(&mut clip_control);
            }
            if has(c"VK_EXT_provoking_vertex") {
                features = features.push_next(&mut provoking);
            }
            if has(line_name) {
                features = features.push_next(&mut line);
            }
            if has(c"VK_EXT_depth_clamp_control") {
                features = features.push_next(&mut clamp_control);
            }
            if has(c"VK_EXT_primitive_topology_list_restart") {
                features = features.push_next(&mut list_restart);
            }
            if has(INDEX_UINT8_KHR) || has(INDEX_UINT8_EXT) {
                features = features.push_next(&mut index_uint8);
            }
            if has(c"VK_EXT_depth_bias_control") {
                features = features.push_next(&mut bias_control);
            }
            // (Each feature only where its extension is offered; the attachment feedback loop is usable only with all three.)
            if has(FEEDBACK_LOOP_LAYOUT) {
                features = features.push_next(&mut feedback_layout);
            }
            if has(FEEDBACK_LOOP_DYNAMIC_STATE) {
                features = features.push_next(&mut feedback_dynamic);
            }
            if has(UNIFIED_IMAGE_LAYOUTS) {
                features = features.push_next(&mut unified);
            }
            unsafe { instance.get_physical_device_features2(physical, &mut features) };
        }
        // VK_EXT_sample_locations: its properties (counts, grid, precision, range), asked only where the extension and its dynamic state are.
        let mut locs = vk::PhysicalDeviceSampleLocationsPropertiesEXT::default();
        let mut loc_grids = [[0; 2]; 5];
        if has(ext::sample_locations::NAME) && has_eds3 && eds3.extended_dynamic_state3_sample_locations_enable != vk::FALSE {
            let mut query = vk::PhysicalDeviceProperties2::default().push_next(&mut locs);
            unsafe { instance.get_physical_device_properties2(physical, &mut query) };
            let ext = ext::sample_locations::Instance::new(entry, instance);
            for (log2, grid) in loc_grids.iter_mut().enumerate() {
                let count = vk::SampleCountFlags::from_raw(1 << log2);
                if locs.sample_location_sample_counts.contains(count) {
                    let mut report = vk::MultisamplePropertiesEXT::default();
                    unsafe { ext.get_physical_device_multisample_properties(physical, count, &mut report) };
                    *grid = [report.max_sample_location_grid_size.width, report.max_sample_location_grid_size.height];
                }
            }
        }
        // VK_EXT_discard_rectangles' limit and VK_EXT_conservative_rasterization's underestimation property, each asked only where its extension is.
        let mut max_discard_rectangles = 0;
        if has(c"VK_EXT_discard_rectangles") {
            let mut props = vk::PhysicalDeviceDiscardRectanglePropertiesEXT::default();
            let mut query = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
            unsafe { instance.get_physical_device_properties2(physical, &mut query) };
            max_discard_rectangles = props.max_discard_rectangles;
        }
        let mut conservative_underestimation = false;
        let (mut conservative_degenerate_triangles, mut conservative_degenerate_lines, mut conservative_point_and_line) = (false, false, false);
        if has(c"VK_EXT_conservative_rasterization") && has_eds3 {
            let mut props = vk::PhysicalDeviceConservativeRasterizationPropertiesEXT::default();
            let mut query = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
            unsafe { instance.get_physical_device_properties2(physical, &mut query) };
            conservative_underestimation = props.primitive_underestimation != vk::FALSE;
            conservative_degenerate_triangles = props.degenerate_triangles_rasterized != vk::FALSE;
            conservative_degenerate_lines = props.degenerate_lines_rasterized != vk::FALSE;
            conservative_point_and_line = props.conservative_point_and_line_rasterization != vk::FALSE;
        }
        // (The mesh facts are the report's own, read once with it: `offer_mesh::MeshOffer::query`.)
        let mesh = crate::gpu::offer::current().map_or(MeshOffer::NONE, |o| o.report.mesh);
        // The shading rates the device reports (read once with the rest of the report, `offer::Report::query`).
        let fsr = crate::gpu::offer::current().map_or(crate::gpu::offer::FsrCaps::OFF, |o| crate::gpu::offer::FsrCaps::of(&o.report));
        Self::from_report(has, core, limits, Report { object, eds1, eds2, eds3, vertex, legacy_vertex, clip, clip_control, provoking, clamp_control, list_restart, index_uint8, bias_control, line, feedback_layout, feedback_dynamic, unified, locs, loc_grids, max_discard_rectangles, conservative_underestimation, conservative_degenerate_triangles, conservative_degenerate_lines, conservative_point_and_line, mesh, fsr })
    }

    /// What the device enables, from what it reports: the queried feature structures (`Report`), the names of the extensions it offers
    /// (`has`), its core features and limits. No device is touched, so a unit test with a made-up report builds the same chain device
    /// creation does (`chain`).
    pub(in crate::gpu) fn from_report(
        has: impl Fn(&CStr) -> bool,
        core: &vk::PhysicalDeviceFeatures,
        limits: &vk::PhysicalDeviceLimits,
        report: Report,
    ) -> Option<Self> {
        let Report { object, eds1, eds2, eds3, vertex, legacy_vertex, clip, clip_control, provoking, clamp_control, list_restart, index_uint8, bias_control, line, feedback_layout, feedback_dynamic, unified, locs, loc_grids, max_discard_rectangles, conservative_underestimation, conservative_degenerate_triangles, conservative_degenerate_lines, conservative_point_and_line, mesh, fsr } = report;
        // Fragment shading rates: the extension named by the device and the features the report holds, as enabled.
        let fsr = if has(c"VK_KHR_fragment_shading_rate") { fsr } else { crate::gpu::offer::FsrCaps::OFF };
        let has_eds3 = has(ext::extended_dynamic_state3::NAME);
        let line_name: &'static CStr = if has(LINE_RASTERIZATION_EXT) { LINE_RASTERIZATION_EXT } else { LINE_RASTERIZATION_KHR };
        if object.shader_object == vk::FALSE {
            return None;
        }
        let conservative_over = has(c"VK_EXT_conservative_rasterization")
            && has_eds3
            && eds3.extended_dynamic_state3_conservative_rasterization_mode != vk::FALSE
            && eds3.extended_dynamic_state3_extra_primitive_overestimation_size != vk::FALSE;
        // The attachment feedback loop (see `Capabilities::attachment_feedback_loop`): the layout and dynamic state extensions with their features;
        // `unified_on` (VK_KHR_unified_image_layouts offered and `unifiedImageLayouts` reported) picks the GENERAL route, else the layout route.
        let loop_offered = has(FEEDBACK_LOOP_LAYOUT) && has(FEEDBACK_LOOP_DYNAMIC_STATE)
            && feedback_layout.attachment_feedback_loop_layout != vk::FALSE
            && feedback_dynamic.attachment_feedback_loop_dynamic_state != vk::FALSE;
        let unified_on = loop_offered && has(UNIFIED_IMAGE_LAYOUTS) && unified.unified_image_layouts != vk::FALSE;
        let has_locs = has(ext::sample_locations::NAME) && has_eds3 && eds3.extended_dynamic_state3_sample_locations_enable != vk::FALSE;
        let capabilities = Capabilities {
            color_sample_counts: limits.framebuffer_color_sample_counts,
            depth_sample_counts: limits.framebuffer_depth_sample_counts & limits.framebuffer_stencil_sample_counts,
            no_attachment_sample_counts: limits.framebuffer_no_attachments_sample_counts,
            standard_sample_locations: limits.standard_sample_locations != vk::FALSE,
            sample_locations: has_locs,
            sample_location_counts: locs.sample_location_sample_counts,
            sample_location_grid: [locs.max_sample_location_grid_size.width, locs.max_sample_location_grid_size.height],
            sample_location_grids: loc_grids,
            sample_location_range: locs.sample_location_coordinate_range,
            sample_location_bits: locs.sample_location_sub_pixel_bits,
            variable_sample_locations: locs.variable_sample_locations != vk::FALSE,
            geometry_shader: core.geometry_shader != vk::FALSE,
            tessellation: core.tessellation_shader != vk::FALSE,
            tess_max_level: if core.tessellation_shader != vk::FALSE { limits.max_tessellation_generation_level } else { 0 },
            tess_max_patch: if core.tessellation_shader != vk::FALSE { limits.max_tessellation_patch_size } else { 0 },
            compute_group_max: limits.max_compute_work_group_invocations,
            depth_bounds: core.depth_bounds != vk::FALSE,
            depth_clamp: core.depth_clamp != vk::FALSE,
            depth_clip: clip.depth_clip_enable != vk::FALSE,
            alpha_to_one: core.alpha_to_one != vk::FALSE,
            logic_op: core.logic_op != vk::FALSE,
            draw_indirect_first_instance: core.draw_indirect_first_instance != vk::FALSE,
            depth_bias_clamp: core.depth_bias_clamp != vk::FALSE,
            fill_mode_non_solid: core.fill_mode_non_solid != vk::FALSE,
            wide_lines: core.wide_lines != vk::FALSE,
            legacy_vertex_attributes: vertex.vertex_input_dynamic_state != vk::FALSE && legacy_vertex.legacy_vertex_attributes != vk::FALSE,
            depth_range_unrestricted: has(c"VK_EXT_depth_range_unrestricted"),
            depth_clip_control: has_eds3 && clip_control.depth_clip_control != vk::FALSE && eds3.extended_dynamic_state3_depth_clip_negative_one_to_one != vk::FALSE,
            depth_clamp_control: has(c"VK_EXT_depth_clamp_control") && clamp_control.depth_clamp_control != vk::FALSE,
            provoking_last: has_eds3 && provoking.provoking_vertex_last != vk::FALSE && eds3.extended_dynamic_state3_provoking_vertex_mode != vk::FALSE,
            // The line modes (VK_EXT_line_rasterization): the feature of the mode and the dynamic state that sets it.
            line_bresenham: has_eds3 && has(line_name) && line.bresenham_lines != vk::FALSE && eds3.extended_dynamic_state3_line_rasterization_mode != vk::FALSE,
            line_rectangular: has_eds3 && has(line_name) && line.rectangular_lines != vk::FALSE && eds3.extended_dynamic_state3_line_rasterization_mode != vk::FALSE,
            list_restart: has(c"VK_EXT_primitive_topology_list_restart") && list_restart.primitive_topology_list_restart != vk::FALSE,
            index_uint8: (has(INDEX_UINT8_KHR) || has(INDEX_UINT8_EXT)) && index_uint8.index_type_uint8 != vk::FALSE,
            depth_bias_float: has(c"VK_EXT_depth_bias_control")
                && bias_control.depth_bias_control != vk::FALSE
                && bias_control.float_representation != vk::FALSE
                && bias_control.depth_bias_exact != vk::FALSE,
            large_points: core.large_points != vk::FALSE,
            point_size_range: limits.point_size_range,
            sample_rate_shading: core.sample_rate_shading != vk::FALSE,
            // Stippled lines (VK_EXT_line_rasterization): the feature of the mode and the dynamic state that sets the enable.
            line_stipple_rectangular: has_eds3 && has(line_name) && line.stippled_rectangular_lines != vk::FALSE && eds3.extended_dynamic_state3_line_stipple_enable != vk::FALSE,
            line_stipple_bresenham: has_eds3 && has(line_name) && line.stippled_bresenham_lines != vk::FALSE && eds3.extended_dynamic_state3_line_stipple_enable != vk::FALSE,
            max_discard_rectangles: if has(c"VK_EXT_discard_rectangles") { max_discard_rectangles } else { 0 },
            conservative_over,
            conservative_under: conservative_over && conservative_underestimation,
            conservative_degenerate_triangles: conservative_over && conservative_degenerate_triangles,
            conservative_degenerate_lines: conservative_over && conservative_degenerate_lines,
            conservative_point_and_line: conservative_over && conservative_point_and_line,
            attachment_feedback_loop: loop_offered,
            feedback_loop_optimal: loop_offered && !unified_on,
            // The mesh stage is enabled where the device offers its extension and feature (and the extension's name is among the names asked for).
            mesh: if mesh.offered() && has(c"VK_EXT_mesh_shader") { mesh } else { MeshOffer::NONE },
            fsr,
            max_indirect_count: if core.multi_draw_indirect != vk::FALSE { limits.max_draw_indirect_count } else { 1 },
        };
        // Rebuild the feature structs to drop query links and any bits the emitter does not use.
        Some(Self {
            object: vk::PhysicalDeviceShaderObjectFeaturesEXT::default().shader_object(true),
            eds1: vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default().extended_dynamic_state(eds1.extended_dynamic_state != vk::FALSE),
            eds2: vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default()
                .extended_dynamic_state2(eds2.extended_dynamic_state2 != vk::FALSE)
                .extended_dynamic_state2_logic_op(capabilities.logic_op && eds2.extended_dynamic_state2_logic_op != vk::FALSE),
            eds3: vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default()
                .extended_dynamic_state3_polygon_mode(eds3.extended_dynamic_state3_polygon_mode != vk::FALSE)
                .extended_dynamic_state3_depth_clamp_enable(capabilities.depth_clamp && eds3.extended_dynamic_state3_depth_clamp_enable != vk::FALSE)
                .extended_dynamic_state3_depth_clip_enable(capabilities.depth_clip && eds3.extended_dynamic_state3_depth_clip_enable != vk::FALSE)
                .extended_dynamic_state3_rasterization_samples(eds3.extended_dynamic_state3_rasterization_samples != vk::FALSE)
                .extended_dynamic_state3_sample_mask(eds3.extended_dynamic_state3_sample_mask != vk::FALSE)
                .extended_dynamic_state3_alpha_to_coverage_enable(eds3.extended_dynamic_state3_alpha_to_coverage_enable != vk::FALSE)
                .extended_dynamic_state3_alpha_to_one_enable(capabilities.alpha_to_one && eds3.extended_dynamic_state3_alpha_to_one_enable != vk::FALSE)
                .extended_dynamic_state3_logic_op_enable(capabilities.logic_op && eds3.extended_dynamic_state3_logic_op_enable != vk::FALSE)
                .extended_dynamic_state3_color_blend_enable(eds3.extended_dynamic_state3_color_blend_enable != vk::FALSE)
                .extended_dynamic_state3_color_blend_equation(eds3.extended_dynamic_state3_color_blend_equation != vk::FALSE)
                .extended_dynamic_state3_color_write_mask(eds3.extended_dynamic_state3_color_write_mask != vk::FALSE)
                .extended_dynamic_state3_depth_clip_negative_one_to_one(capabilities.depth_clip_control)
                .extended_dynamic_state3_provoking_vertex_mode(capabilities.provoking_last)
                .extended_dynamic_state3_line_rasterization_mode(capabilities.line_modes())
                .extended_dynamic_state3_line_stipple_enable(capabilities.line_stipple_rectangular || capabilities.line_stipple_bresenham)
                .extended_dynamic_state3_conservative_rasterization_mode(capabilities.conservative_over)
                .extended_dynamic_state3_extra_primitive_overestimation_size(capabilities.conservative_over)
                .extended_dynamic_state3_sample_locations_enable(capabilities.sample_locations),
            vertex: vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT::default().vertex_input_dynamic_state(vertex.vertex_input_dynamic_state != vk::FALSE),
            legacy_vertex: LegacyVertexAttributesFeatures { legacy_vertex_attributes: vk::Bool32::from(capabilities.legacy_vertex_attributes), ..Default::default() },
            clip: vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default().depth_clip_enable(capabilities.depth_clip),
            clip_control: vk::PhysicalDeviceDepthClipControlFeaturesEXT::default().depth_clip_control(capabilities.depth_clip_control),
            provoking: vk::PhysicalDeviceProvokingVertexFeaturesEXT::default().provoking_vertex_last(capabilities.provoking_last),
            line: vk::PhysicalDeviceLineRasterizationFeaturesEXT::default()
                .bresenham_lines(capabilities.line_bresenham)
                .rectangular_lines(capabilities.line_rectangular)
                .stippled_bresenham_lines(capabilities.line_stipple_bresenham)
                .stippled_rectangular_lines(capabilities.line_stipple_rectangular),
            line_name,
            clamp_control: DepthClampControlFeatures::new(capabilities.depth_clamp_control),
            list_restart: vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT::default().primitive_topology_list_restart(capabilities.list_restart),
            index_uint8: vk::PhysicalDeviceIndexTypeUint8FeaturesKHR::default().index_type_uint8(capabilities.index_uint8),
            index_uint8_name: if has(INDEX_UINT8_KHR) { INDEX_UINT8_KHR } else { INDEX_UINT8_EXT },
            bias_control: vk::PhysicalDeviceDepthBiasControlFeaturesEXT::default()
                .depth_bias_control(capabilities.depth_bias_float)
                .float_representation(capabilities.depth_bias_float)
                .depth_bias_exact(capabilities.depth_bias_float),
            feedback_layout: vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT::default().attachment_feedback_loop_layout(capabilities.attachment_feedback_loop),
            feedback_dynamic: vk::PhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT::default().attachment_feedback_loop_dynamic_state(capabilities.attachment_feedback_loop),
            unified: UnifiedImageLayoutsFeatures { unified_image_layouts: vk::Bool32::from(unified_on), ..Default::default() },
            mesh: vk::PhysicalDeviceMeshShaderFeaturesEXT::default().mesh_shader(capabilities.mesh.offered()),
            fsr_features: vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default()
                .pipeline_fragment_shading_rate(capabilities.fsr.pipeline)
                .attachment_fragment_shading_rate(capabilities.fsr.attachment),
            capabilities,
            has_eds3,
            stencil_export: has(c"VK_EXT_shader_stencil_export"),
            post_depth_coverage: has(c"VK_EXT_post_depth_coverage"),
        })
    }

    /// The shading rate features as enabled by the device creation chain.
    pub(in crate::gpu) fn fsr(&self) -> crate::gpu::offer::FsrCaps {
        self.capabilities.fsr
    }

    fn names(&self) -> impl Iterator<Item = &'static CStr> {
        [
            (true, ext::shader_object::NAME),
            (self.eds1.extended_dynamic_state != vk::FALSE, ext::extended_dynamic_state::NAME),
            (self.eds2.extended_dynamic_state2 != vk::FALSE, ext::extended_dynamic_state2::NAME),
            (self.has_eds3, ext::extended_dynamic_state3::NAME),
            (self.vertex.vertex_input_dynamic_state != vk::FALSE, ext::vertex_input_dynamic_state::NAME),
            (self.capabilities.depth_clip, ext::depth_clip_enable::NAME),
            (self.capabilities.legacy_vertex_attributes, LEGACY_VERTEX_ATTRIBUTES),
            (self.stencil_export, c"VK_EXT_shader_stencil_export"),
            (self.post_depth_coverage, c"VK_EXT_post_depth_coverage"),
            (self.capabilities.depth_range_unrestricted, c"VK_EXT_depth_range_unrestricted"),
            (self.capabilities.depth_clip_control, c"VK_EXT_depth_clip_control"),
            (self.capabilities.provoking_last, c"VK_EXT_provoking_vertex"),
            (self.capabilities.line_extension(), self.line_name),
            (self.capabilities.max_discard_rectangles > 0, c"VK_EXT_discard_rectangles"),
            (self.capabilities.conservative_over, c"VK_EXT_conservative_rasterization"),
            (self.capabilities.depth_clamp_control, c"VK_EXT_depth_clamp_control"),
            (self.capabilities.sample_locations, ext::sample_locations::NAME),
            (self.capabilities.list_restart, c"VK_EXT_primitive_topology_list_restart"),
            (self.capabilities.index_uint8, self.index_uint8_name),
            (self.capabilities.depth_bias_float, c"VK_EXT_depth_bias_control"),
            (self.capabilities.attachment_feedback_loop, FEEDBACK_LOOP_LAYOUT),
            (self.capabilities.attachment_feedback_loop, FEEDBACK_LOOP_DYNAMIC_STATE),
            (self.capabilities.attachment_feedback_loop && !self.capabilities.feedback_loop_optimal, UNIFIED_IMAGE_LAYOUTS),
            (self.capabilities.mesh.offered(), c"VK_EXT_mesh_shader"),
            (self.capabilities.fsr.pipeline || self.capabilities.fsr.attachment, ash::khr::fragment_shading_rate::NAME),
        ]
        .into_iter()
        .filter_map(|(on, name)| on.then_some(name))
    }

    pub(in crate::gpu) fn add_extensions(&self, extensions: &mut Vec<*const c_char>) {
        for name in self.names() {
            if !extensions.iter().any(|&ptr| unsafe { CStr::from_ptr(ptr) } == name) {
                extensions.push(name.as_ptr());
            }
        }
    }

    pub(in crate::gpu) fn chain<'a>(&'a mut self, mut info: vk::DeviceCreateInfo<'a>) -> vk::DeviceCreateInfo<'a> {
        info = info.push_next(&mut self.object);
        if self.eds1.extended_dynamic_state != vk::FALSE {
            info = info.push_next(&mut self.eds1);
        }
        if self.eds2.extended_dynamic_state2 != vk::FALSE {
            info = info.push_next(&mut self.eds2);
        }
        if self.has_eds3 {
            info = info.push_next(&mut self.eds3);
        }
        if self.vertex.vertex_input_dynamic_state != vk::FALSE {
            info = info.push_next(&mut self.vertex);
        }
        if self.capabilities.depth_clip {
            info = info.push_next(&mut self.clip);
        }
        if self.capabilities.legacy_vertex_attributes {
            info = info.push_next(&mut self.legacy_vertex);
        }
        if self.capabilities.depth_clip_control {
            info = info.push_next(&mut self.clip_control);
        }
        if self.capabilities.provoking_last {
            info = info.push_next(&mut self.provoking);
        }
        if self.capabilities.line_extension() {
            info = info.push_next(&mut self.line);
        }
        if self.capabilities.depth_clamp_control {
            info = info.push_next(&mut self.clamp_control);
        }
        if self.capabilities.list_restart {
            info = info.push_next(&mut self.list_restart);
        }
        if self.capabilities.index_uint8 {
            info = info.push_next(&mut self.index_uint8);
        }
        if self.capabilities.depth_bias_float {
            info = info.push_next(&mut self.bias_control);
        }
        if self.capabilities.attachment_feedback_loop {
            info = info.push_next(&mut self.feedback_layout);
            info = info.push_next(&mut self.feedback_dynamic);
            // (The unified image layouts feature only where the loop uses it: the GENERAL route.)
            if !self.capabilities.feedback_loop_optimal {
                info = info.push_next(&mut self.unified);
            }
        }
        if self.capabilities.mesh.offered() {
            info = info.push_next(&mut self.mesh);
        }
        if self.capabilities.fsr.pipeline || self.capabilities.fsr.attachment {
            info = info.push_next(&mut self.fsr_features);
        }
        info
    }

    pub(in crate::gpu) fn finish(
        enabled: Option<Self>,
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        device: &ash::Device,
    ) -> Option<Device> {
        let mut props = vk::PhysicalDeviceShaderObjectPropertiesEXT::default();
        let names = enabled.as_ref().map_or_else(String::new, |features| {
            let mut query = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
            unsafe { instance.get_physical_device_properties2(physical, &mut query) };
            features.names().map(|name| name.to_string_lossy()).collect::<Vec<_>>().join(",")
        });
        let uuid: String = props.shader_binary_uuid.iter().map(|b| format!("{b:02x}")).collect();
        crate::info!("DIRECT DEVICE enabled={names} shader_binary_version={} shader_binary_uuid={uuid}", props.shader_binary_version);
        enabled.map(|mut features| {
            if features.capabilities.sample_locations {
                // SAFETY: the name is the extension's command and the device enabled it; the signature is the specification's. A device that
                // does not give the command offers no custom locations.
                let f = unsafe { instance.get_device_proc_addr(device.handle(), c"vkCmdSetSampleLocationsEXT".as_ptr()) };
                match f {
                    Some(f) => {
                        let _ = SAMPLE_LOCATIONS.set(unsafe { std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkCmdSetSampleLocationsEXT>(f) });
                    }
                    None => features.capabilities.sample_locations = false,
                }
            }
            if features.capabilities.depth_clamp_control {
                // SAFETY: the name is the extension's command and the device enabled it; the signature is the specification's.
                let f = unsafe { instance.get_device_proc_addr(device.handle(), c"vkCmdSetDepthClampRangeEXT".as_ptr()) };
                if let Some(f) = f {
                    let _ = CLAMP_RANGE.set(unsafe { std::mem::transmute::<unsafe extern "system" fn(), SetDepthClampRange>(f) });
                }
            }
            if features.capabilities.depth_bias_float {
                // SAFETY: the name is the extension's command and the device enabled it; the signature is the specification's.
                let f = unsafe { instance.get_device_proc_addr(device.handle(), c"vkCmdSetDepthBias2EXT".as_ptr()) };
                if let Some(f) = f {
                    let _ = DEPTH_BIAS2.set(unsafe { std::mem::transmute::<unsafe extern "system" fn(), SetDepthBias2>(f) });
                }
            }
            if features.capabilities.max_discard_rectangles > 0 {
                // SAFETY: the names are the extension's commands and the device enabled it; the signatures are the specification's. Version 1 of the
                // extension has no enable and mode commands: such a device offers no discard rectangle here.
                let load = |name: &CStr| unsafe { instance.get_device_proc_addr(device.handle(), name.as_ptr()) };
                match (load(c"vkCmdSetDiscardRectangleEXT"), load(c"vkCmdSetDiscardRectangleEnableEXT"), load(c"vkCmdSetDiscardRectangleModeEXT")) {
                    (Some(rect), Some(enable), Some(mode)) => unsafe {
                        let _ = DISCARD_RECTANGLE.set(std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkCmdSetDiscardRectangleEXT>(rect));
                        let _ = DISCARD_RECTANGLE_ENABLE.set(std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkCmdSetDiscardRectangleEnableEXT>(enable));
                        let _ = DISCARD_RECTANGLE_MODE.set(std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkCmdSetDiscardRectangleModeEXT>(mode));
                    },
                    _ => features.capabilities.max_discard_rectangles = 0,
                }
            }
            if features.capabilities.line_stipple_rectangular || features.capabilities.line_stipple_bresenham {
                // SAFETY: the name is the extension's command (the EXT name, else the KHR one) and the device enabled it; the signature is the specification's.
                let f = unsafe { instance.get_device_proc_addr(device.handle(), c"vkCmdSetLineStippleEXT".as_ptr()) }
                    .or_else(|| unsafe { instance.get_device_proc_addr(device.handle(), c"vkCmdSetLineStippleKHR".as_ptr()) });
                match f {
                    Some(f) => {
                        let _ = LINE_STIPPLE.set(unsafe { std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkCmdSetLineStippleKHR>(f) });
                    }
                    None => {
                        features.capabilities.line_stipple_rectangular = false;
                        features.capabilities.line_stipple_bresenham = false;
                    }
                }
            }
            if features.capabilities.attachment_feedback_loop {
                // SAFETY: the name is the extension's command and the device enabled it; the signature is the specification's. A device that
                // does not give the command offers no feedback loop.
                let f = unsafe { instance.get_device_proc_addr(device.handle(), c"vkCmdSetAttachmentFeedbackLoopEnableEXT".as_ptr()) };
                match f {
                    Some(f) => {
                        let _ = FEEDBACK_LOOP_ENABLE.set(unsafe { std::mem::transmute::<unsafe extern "system" fn(), SetFeedbackLoopEnable>(f) });
                    }
                    None => {
                        features.capabilities.attachment_feedback_loop = false;
                        features.capabilities.feedback_loop_optimal = false;
                    }
                }
            }
            if features.capabilities.mesh.offered() {
                // SAFETY: the name is the extension's command and the device enabled it; the signature is the specification's. A device that does not
                // give the command offers no mesh draws.
                let f = unsafe { instance.get_device_proc_addr(device.handle(), c"vkCmdDrawMeshTasksEXT".as_ptr()) };
                match f {
                    Some(f) => {
                        let _ = DRAW_MESH_TASKS.set(unsafe { std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkCmdDrawMeshTasksEXT>(f) });
                        crate::gpu::offer_mesh::set_enabled(true);
                    }
                    None => features.capabilities.mesh = MeshOffer::NONE,
                }
            }
            let shaders = ext::shader_object::Device::new(instance, device);
            crate::gpu::vk::defer::register_shader_objects(&shaders);
            Device { shaders, capabilities: features.capabilities, cache: Default::default(), store: None }
        })
    }
}

#[cfg(test)]
impl Report {
    /// A made-up device report that offers every feature the engine asks for (every Bool32 after the header set).
    pub(in crate::gpu) fn all_on() -> Self {
        fn on<T>(t: &mut T) {
            let words = (std::mem::size_of::<T>() - 16) / 4;
            // SAFETY: a plain `#[repr(C)]` feature structure of Bool32 fields after its 16-byte header.
            unsafe {
                let p = (t as *mut T).cast::<u8>().add(16).cast::<u32>();
                for i in 0..words {
                    p.add(i).write(1);
                }
            }
        }
        let mut report = Self {
            object: Default::default(),
            eds1: Default::default(),
            eds2: Default::default(),
            eds3: Default::default(),
            vertex: Default::default(),
            legacy_vertex: Default::default(),
            clip: Default::default(),
            clip_control: Default::default(),
            provoking: Default::default(),
            clamp_control: DepthClampControlFeatures::new(true),
            list_restart: Default::default(),
            index_uint8: Default::default(),
            bias_control: Default::default(),
            line: Default::default(),
            feedback_layout: Default::default(),
            feedback_dynamic: Default::default(),
            unified: Default::default(),
            locs: Default::default(),
            loc_grids: [[0; 2]; 5],
            max_discard_rectangles: 8,
            conservative_underestimation: true,
            conservative_degenerate_triangles: true,
            conservative_degenerate_lines: true,
            conservative_point_and_line: true,
            mesh: MeshOffer::NONE,
            fsr: crate::gpu::offer::FsrCaps::of(&crate::gpu::offer::Report::everything()),
        };
        on(&mut report.object);
        on(&mut report.eds1);
        on(&mut report.eds2);
        on(&mut report.eds3);
        on(&mut report.vertex);
        on(&mut report.legacy_vertex);
        on(&mut report.clip);
        on(&mut report.clip_control);
        on(&mut report.provoking);
        on(&mut report.list_restart);
        on(&mut report.index_uint8);
        on(&mut report.bias_control);
        on(&mut report.line);
        on(&mut report.feedback_layout);
        on(&mut report.feedback_dynamic);
        on(&mut report.unified);
        // The properties of a device that offers sixteenths-precise locations over the whole unit square, any count, a grid of two.
        report.locs.sample_location_sub_pixel_bits = 4;
        report.locs.sample_location_coordinate_range = [0.0, 0.9375];
        report.locs.sample_location_sample_counts = vk::SampleCountFlags::from_raw(0x7F);
        report.locs.max_sample_location_grid_size = vk::Extent2D { width: 2, height: 2 };
        report.locs.variable_sample_locations = vk::TRUE;
        report.loc_grids = [[2, 2]; 5];
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn core() -> vk::PhysicalDeviceFeatures {
        let mut f = vk::PhysicalDeviceFeatures::default();
        // SAFETY: a plain structure of Bool32 fields.
        unsafe {
            let p = (&mut f as *mut vk::PhysicalDeviceFeatures).cast::<u32>();
            for i in 0..std::mem::size_of::<vk::PhysicalDeviceFeatures>() / 4 {
                p.add(i).write(1);
            }
        }
        f
    }

    fn types(info: &vk::DeviceCreateInfo<'_>) -> Vec<i32> {
        let mut out = vec![];
        let mut node = info.p_next.cast::<vk::BaseInStructure>();
        while !node.is_null() {
            // SAFETY: the nodes are the structures of the `Enable` the caller holds, linked by `chain`.
            unsafe {
                out.push((*node).s_type.as_raw());
                node = (*node).p_next;
            }
        }
        out
    }

    /// Rows COVVGT-0007, 0008, 0012: the device facts of the tessellation route come from the reported feature and limits only (made-up reports, no card):
    /// `tessellationShader` on gives the feature and both limits; off gives no feature and limits of 0 (a limit of a feature the device lacks is not read).
    #[test]
    fn tess_device_facts_from_made_up_reports() {
        for (feature, level, patch) in [(true, 64, 32), (true, 16, 3), (true, 0, 1), (false, 64, 32), (false, 0, 0)] {
            let mut f = core();
            f.tessellation_shader = vk::Bool32::from(feature);
            let limits = vk::PhysicalDeviceLimits { max_tessellation_generation_level: level, max_tessellation_patch_size: patch, ..Default::default() };
            let caps = Enable::from_report(|_| true, &f, &limits, Report::all_on()).unwrap().capabilities;
            let want = if feature { (true, level, patch) } else { (false, 0, 0) };
            assert_eq!((caps.tessellation, caps.tess_max_level, caps.tess_max_patch), want, "feature {feature}, limits {level} and {patch}");
        }
        // A device that offers nothing optional reports none (`Capabilities::OFF`), and one that is made up from `Default` too.
        assert_eq!((Capabilities::OFF.tessellation, Capabilities::OFF.tess_max_level, Capabilities::OFF.tess_max_patch), (false, 0, 0));
        assert!(!Capabilities::default().tessellation);
    }

    /// VUID-vkCmdDraw-None-08687, -08688 and -08689: the stages one bind names are the enabled features' stages, in one order, and the control and
    /// evaluation handles are the caller's (null for every draw that is not a tessellation draw). With tessellation off the list is the old one.
    #[test]
    fn every_graphics_bind_adds_null_tess_stages_only_where_enabled() {
        use vk::ShaderStageFlags as S;
        let h = |n| <vk::ShaderEXT as ash::vk::Handle>::from_raw(n);
        let (vs, fs, gs, tcs, tes) = (h(1), h(2), h(3), h(4), h(5));
        let null = vk::ShaderEXT::null();
        for geometry in [false, true] {
            for tessellation in [false, true] {
                let caps = Capabilities { geometry_shader: geometry, tessellation, ..Capabilities::OFF };
                let (stages, handles, len) = caps.bind_list(vs, fs, gs, (null, null), null);
                assert_eq!(len, caps.bind_slots());
                assert_eq!(len, 2 + usize::from(geometry) + 2 * usize::from(tessellation));
                let mut want_stages = vec![S::VERTEX, S::FRAGMENT];
                let mut want_handles = vec![vs, fs];
                if geometry {
                    want_stages.push(S::GEOMETRY);
                    want_handles.push(gs);
                }
                if tessellation {
                    want_stages.extend([S::TESSELLATION_CONTROL, S::TESSELLATION_EVALUATION]);
                    want_handles.extend([null, null]);
                }
                assert_eq!((&stages[..len], &handles[..len]), (&want_stages[..], &want_handles[..]), "geometry {geometry}, tessellation {tessellation}");
                // A tessellation draw's own stages take the two slots.
                let (_, handles, len) = caps.bind_list(vs, fs, gs, (tcs, tes), null);
                if tessellation {
                    assert_eq!(&handles[len - 2..len], &[tcs, tes]);
                } else {
                    assert!(!handles[..len].contains(&tcs) && !handles[..len].contains(&tes), "a device without tessellationShader binds neither");
                }
            }
        }
        let caps = Capabilities { geometry_shader: true, tessellation: true, mesh: MeshOffer::everything(), ..Capabilities::OFF };
        let mesh = h(6);
        let (stages, handles, len) = caps.bind_list(vs, fs, null, (tcs, tes), null);
        assert_eq!(len, MAX_BIND_SLOTS);
        assert_eq!(len, caps.bind_slots());
        assert_eq!(&stages[..len], &[S::VERTEX, S::FRAGMENT, S::GEOMETRY, S::TESSELLATION_CONTROL, S::TESSELLATION_EVALUATION, S::MESH_EXT]);
        assert_eq!(&handles[..len], &[vs, fs, null, tcs, tes, null]);
        let (_, handles, len) = caps.bind_list(null, fs, null, (null, null), mesh);
        assert_eq!(&handles[..len], &[null, fs, null, null, null, mesh]);
    }

    #[test]
    fn msaa_sample_location_properties_survive_device_admission() {
        let limits = vk::PhysicalDeviceLimits { standard_sample_locations: vk::TRUE, ..Default::default() };
        let mut report = Report::all_on();
        report.locs.sample_location_sample_counts = vk::SampleCountFlags::TYPE_8;
        report.locs.max_sample_location_grid_size = vk::Extent2D { width: 3, height: 5 };
        report.loc_grids[3] = [4, 6];
        report.locs.sample_location_coordinate_range = [0.125, 0.875];
        report.locs.sample_location_sub_pixel_bits = 3;
        report.locs.variable_sample_locations = vk::FALSE;
        let caps = Enable::from_report(|_| true, &core(), &limits, report).unwrap().capabilities;
        assert!(caps.sample_locations && caps.standard_sample_locations);
        assert!(!caps.variable_sample_locations);
        assert_eq!(caps.sample_location_counts, vk::SampleCountFlags::TYPE_8);
        assert_eq!(caps.sample_location_grid, [3, 5]);
        assert_eq!(caps.sample_location_grids[3], [4, 6]);
        assert_eq!(caps.sample_location_range, [0.125, 0.875]);
        assert_eq!(caps.sample_location_bits, 3);
    }

    /// The conservative rasterization properties the degenerate primitives of a zero viewport scale ask for (covpa2v3) are the device's own report, each alone, and only
    /// where the overestimate mode itself is offered (a made-up report).
    #[test]
    fn covpa2v3_degenerate_conservative_properties_are_the_devices_report() {
        let limits = vk::PhysicalDeviceLimits { max_draw_indirect_count: 8, ..Default::default() };
        let caps = |tri: bool, lines: bool, both: bool, over: bool| {
            let mut report = Report::all_on();
            report.conservative_degenerate_triangles = tri;
            report.conservative_degenerate_lines = lines;
            report.conservative_point_and_line = both;
            let has = |n: &CStr| over || n != c"VK_EXT_conservative_rasterization";
            Enable::from_report(has, &core(), &limits, report).unwrap().capabilities
        };
        let c = caps(true, false, false, true);
        assert!(c.conservative_over && c.conservative_degenerate_triangles && !c.conservative_degenerate_lines && !c.conservative_point_and_line);
        let c = caps(false, true, true, true);
        assert!(!c.conservative_degenerate_triangles && c.conservative_degenerate_lines && c.conservative_point_and_line);
        let c = caps(true, true, true, false);
        assert!(!c.conservative_over && !c.conservative_degenerate_triangles && !c.conservative_degenerate_lines && !c.conservative_point_and_line, "no extension, no property");
    }

    /// A device that offers everything enables the list restart and depth bias control structures and their extensions, and chains them.
    #[test]
    fn device_chain_of_a_device_offering_everything_holds_the_list_restart_and_bias_control_structures() {
        let limits = vk::PhysicalDeviceLimits { max_draw_indirect_count: 8, ..Default::default() };
        let mut enable = Enable::from_report(|_| true, &core(), &limits, Report::all_on()).expect("shader objects offered");
        assert!(enable.capabilities.list_restart && enable.capabilities.depth_bias_float);
        let names: Vec<_> = enable.names().collect();
        assert!(names.contains(&c"VK_EXT_primitive_topology_list_restart") && names.contains(&c"VK_EXT_depth_bias_control"));
        let core = core();
        let info = enable.chain(vk::DeviceCreateInfo::default().enabled_features(&core));
        let t = types(&info);
        // The shader-object chain includes line rasterization, 8-bit indices, attachment feedback, and fragment shading rate.
        assert_eq!(t.len(), 18);
        assert!(t.contains(&vk::StructureType::PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR.as_raw()));
        assert!(t.contains(&vk::StructureType::PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT.as_raw()));
        assert!(t.contains(&vk::StructureType::PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT.as_raw()));
    }

    /// Must change nothing for a device without them: not offered (or reported off) means no structure, no extension, no capability.
    #[test]
    fn device_chain_without_the_list_restart_and_bias_control_extensions_holds_neither() {
        let limits = vk::PhysicalDeviceLimits::default();
        let not_offered = |n: &CStr| n != c"VK_EXT_primitive_topology_list_restart" && n != c"VK_EXT_depth_bias_control";
        let mut enable = Enable::from_report(not_offered, &core(), &limits, Report::all_on()).expect("shader objects offered");
        assert!(!enable.capabilities.list_restart && !enable.capabilities.depth_bias_float);
        let core = core();
        let info = enable.chain(vk::DeviceCreateInfo::default().enabled_features(&core));
        let t = types(&info);
        // Disabling list restart and depth bias leaves the fragment shading rate node enabled.
        assert_eq!(t.len(), 16);
        assert!(t.contains(&vk::StructureType::PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR.as_raw()));
        assert!(!t.contains(&vk::StructureType::PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT.as_raw()));
        assert!(!t.contains(&vk::StructureType::PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT.as_raw()));
        // Reported off while offered: the same.
        let mut off = Report::all_on();
        off.list_restart = Default::default();
        off.bias_control = Default::default();
        let enable = Enable::from_report(|_| true, &core, &limits, off).expect("shader objects offered");
        assert!(!enable.capabilities.list_restart && !enable.capabilities.depth_bias_float);
        // No shader object feature: no device of the engine's.
        let mut none = Report::all_on();
        none.object = Default::default();
        assert!(Enable::from_report(|_| true, &core, &limits, none).is_none());
    }

    /// The mesh stage (the geometry set's route) is enabled from the device's own report, never from a card name (made-up reports): offered, it is
    /// named and chained as one more feature structure; not offered, reported off, or offered without its extension name, nothing changes (the chain is
    /// the one it was, the extension is not named, the capability is the empty offer).
    #[test]
    fn mesh_route_follows_the_device_report_and_a_device_without_it_chains_nothing_new() {
        let limits = vk::PhysicalDeviceLimits::default();
        let core = core();
        let plain = |report: Report| {
            let mut enable = Enable::from_report(|_| true, &core, &limits, report).expect("shader objects offered");
            let named = enable.names().any(|n| n == c"VK_EXT_mesh_shader");
            let chained = types(&enable.chain(vk::DeviceCreateInfo::default().enabled_features(&core))).len();
            (enable.capabilities.mesh.offered(), named, chained)
        };
        let base = plain(Report::all_on());
        assert_eq!(base, (false, false, base.2));
        let mut on = Report::all_on();
        on.mesh = MeshOffer::everything();
        assert_eq!(plain(on), (true, true, base.2 + 1));
        // The feature reported off while the extension is there: the empty offer, no structure.
        let mut off = Report::all_on();
        off.mesh = MeshOffer { mesh_shader: false, ..MeshOffer::everything() };
        assert_eq!(plain(off), (false, false, base.2));
        // Offered by the report but the extension's name is not among the device's: not enabled.
        let mut unnamed = Report::all_on();
        unnamed.mesh = MeshOffer::everything();
        let mut enable = Enable::from_report(|n| n != c"VK_EXT_mesh_shader", &core, &limits, unnamed).expect("shader objects offered");
        assert!(!enable.capabilities.mesh.offered() && !enable.names().any(|n| n == c"VK_EXT_mesh_shader"));
    }

    /// `Capabilities::index_uint8` is the device's own `indexTypeUint8` report under either extension name (made-up reports): offered under the KHR
    /// name, under the EXT name only, under neither, and reported off while offered. A device that offers it chains the one feature structure and
    /// names the extension it offers; the others chain nothing and name nothing.
    #[test]
    fn index_uint8_is_the_devices_own_report_under_either_extension_name() {
        let limits = vk::PhysicalDeviceLimits::default();
        let core = core();
        let uint8_type = vk::StructureType::PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_KHR.as_raw();
        let khr = c"VK_KHR_index_type_uint8";
        let ext = c"VK_EXT_index_type_uint8";
        let mut both = Enable::from_report(|_| true, &core, &limits, Report::all_on()).expect("shader objects offered");
        assert!(both.capabilities.index_uint8);
        let names: Vec<_> = both.names().collect();
        assert!(names.contains(&khr) && !names.contains(&ext));
        assert!(types(&both.chain(vk::DeviceCreateInfo::default().enabled_features(&core))).contains(&uint8_type));
        let mut only_ext = Enable::from_report(|n| n != khr, &core, &limits, Report::all_on()).expect("shader objects offered");
        assert!(only_ext.capabilities.index_uint8);
        let names: Vec<_> = only_ext.names().collect();
        assert!(names.contains(&ext) && !names.contains(&khr));
        assert!(types(&only_ext.chain(vk::DeviceCreateInfo::default().enabled_features(&core))).contains(&uint8_type));
        let mut neither = Enable::from_report(|n| n != khr && n != ext, &core, &limits, Report::all_on()).expect("shader objects offered");
        assert!(!neither.capabilities.index_uint8);
        let names: Vec<_> = neither.names().collect();
        assert!(!names.contains(&khr) && !names.contains(&ext));
        assert!(!types(&neither.chain(vk::DeviceCreateInfo::default().enabled_features(&core))).contains(&uint8_type));
        let mut off = Report::all_on();
        off.index_uint8 = Default::default();
        let mut reported_off = Enable::from_report(|_| true, &core, &limits, off).expect("shader objects offered");
        assert!(!reported_off.capabilities.index_uint8);
        assert!(!types(&reported_off.chain(vk::DeviceCreateInfo::default().enabled_features(&core))).contains(&uint8_type));
        // Nothing else moves with it: the list restart report is its own.
        assert!(both.capabilities.list_restart && neither.capabilities.list_restart && reported_off.capabilities.list_restart);
    }

    /// `Capabilities::sample_rate_shading` is the device's own `sampleRateShading` report, nothing else (a made-up report, feature on and off):
    /// reported on is on, reported off is off, and no other feature or extension moves it.
    #[test]
    fn sample_rate_shading_is_the_core_feature_the_device_reports() {
        let limits = vk::PhysicalDeviceLimits::default();
        let mut on = core();
        on.sample_rate_shading = vk::TRUE;
        let enable = Enable::from_report(|_| true, &on, &limits, Report::all_on()).expect("shader objects offered");
        assert!(enable.capabilities.sample_rate_shading);
        let mut off = core();
        off.sample_rate_shading = vk::FALSE;
        let enable = Enable::from_report(|_| true, &off, &limits, Report::all_on()).expect("shader objects offered");
        assert!(!enable.capabilities.sample_rate_shading);
        // Reported on, with every extension withheld: still on (a core feature, no extension decides it).
        let enable = Enable::from_report(|n| n == ext::shader_object::NAME, &on, &limits, Report::all_on()).expect("shader objects offered");
        assert!(enable.capabilities.sample_rate_shading);
        assert!(!Capabilities::OFF.sample_rate_shading);
    }

    /// covcb2t2m4 (G372): `Capabilities::attachment_feedback_loop` is the layout feature and the dynamic state feature together, each reported and its extension
    /// offered; `feedback_loop_optimal` is the loop without `unifiedImageLayouts` (the layout route). Made-up reports: every combination of the three features,
    /// and each of the three extensions not offered while all three are reported. The loop is on only with both of its features offered and reported; the unified
    /// image layouts feature then picks the GENERAL route (the third structure and extension name in the device chain), its absence the layout route (neither).
    #[test]
    fn covcb2t2m3_feedback_caps_from_made_up_reports() {
        let limits = vk::PhysicalDeviceLimits::default();
        let core = core();
        let names = [c"VK_EXT_attachment_feedback_loop_layout", c"VK_EXT_attachment_feedback_loop_dynamic_state", c"VK_KHR_unified_image_layouts"];
        for reported in 0..8u32 {
            let mut report = Report::all_on();
            report.feedback_layout = vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT::default().attachment_feedback_loop_layout(reported & 1 != 0);
            report.feedback_dynamic = vk::PhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT::default().attachment_feedback_loop_dynamic_state(reported & 2 != 0);
            report.unified = UnifiedImageLayoutsFeatures { unified_image_layouts: vk::Bool32::from(reported & 4 != 0), ..Default::default() };
            let mut enable = Enable::from_report(|_| true, &core, &limits, report).expect("shader objects offered");
            let on = reported & 3 == 3;
            let unified = on && reported & 4 != 0;
            assert_eq!(enable.capabilities.attachment_feedback_loop, on, "reported {reported:03b}");
            assert_eq!(enable.capabilities.feedback_loop_optimal, on && !unified, "reported {reported:03b}");
            let listed: Vec<_> = enable.names().filter(|n| names.contains(n)).collect();
            assert_eq!(listed.len(), if unified { 3 } else if on { 2 } else { 0 }, "reported {reported:03b}");
            assert_eq!(listed.contains(&names[2]), unified, "reported {reported:03b}");
            let info = enable.chain(vk::DeviceCreateInfo::default().enabled_features(&core));
            let t = types(&info);
            assert_eq!(t.contains(&vk::StructureType::PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT.as_raw()), on);
            assert_eq!(t.contains(&vk::StructureType::PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_DYNAMIC_STATE_FEATURES_EXT.as_raw()), on);
            assert_eq!(t.contains(&1_000_527_000), unified, "the unified image layouts structure");
        }
        // An extension that is not offered keeps its feature off whatever the report says: the loop's two, the loop; the unified one, the GENERAL route.
        for (missing, loop_on) in [(names[0], false), (names[1], false), (names[2], true)] {
            let enable = Enable::from_report(|n| n != missing, &core, &limits, Report::all_on()).expect("shader objects offered");
            assert_eq!(enable.capabilities.attachment_feedback_loop, loop_on, "{missing:?}");
            assert_eq!(enable.capabilities.feedback_loop_optimal, loop_on, "{missing:?}: the layout route");
        }
        let all = Enable::from_report(|_| true, &core, &limits, Report::all_on()).expect("shader objects offered");
        assert!(all.capabilities.attachment_feedback_loop);
        assert!(!all.capabilities.feedback_loop_optimal, "unifiedImageLayouts reported: the GENERAL route");
        assert!(!Capabilities::OFF.attachment_feedback_loop && !Capabilities::OFF.feedback_loop_optimal);
        assert!(!Capabilities::default().attachment_feedback_loop && !Capabilities::default().feedback_loop_optimal);
    }
}
