//! Device features for the native shader-object device.

use ash::{ext, vk};
use std::ffi::{CStr, c_char};
use std::sync::atomic::{AtomicBool, Ordering};

static TOOL: AtomicBool = AtomicBool::new(false);

pub(in crate::gpu) fn enable_tool() {
    TOOL.store(true, Ordering::Relaxed);
}

pub(in crate::gpu) fn tool_enabled() -> bool {
    TOOL.load(Ordering::Relaxed)
}

/// The Vulkan rules use enabled features, which can differ from support.
#[derive(Clone, Copy, Default)]
pub(crate) struct Capabilities {
    pub geometry_shader: bool,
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
}

impl Capabilities {
    /// Whether the device sets the line rasterization mode as dynamic state (one of the two modes beyond `DEFAULT` is offered).
    pub const fn line_modes(&self) -> bool {
        self.line_bresenham || self.line_rectangular
    }

    /// A device report that offers nothing optional and has no multisample counts: the base of the made-up reports of the tests (`..Capabilities::OFF`).
    pub const OFF: Capabilities = Capabilities {
        geometry_shader: false, depth_bounds: false, depth_clamp: false, depth_bias_clamp: false, depth_clip: false, alpha_to_one: false, logic_op: false,
        max_indirect_count: 1, draw_indirect_first_instance: false, fill_mode_non_solid: false, wide_lines: false, legacy_vertex_attributes: false,
        depth_range_unrestricted: false, depth_clip_control: false, provoking_last: false, depth_clamp_control: false, line_bresenham: false, line_rectangular: false, list_restart: false, depth_bias_float: false, large_points: false, point_size_range: [1.0, 1.0], sample_rate_shading: false, attachment_feedback_loop: false, feedback_loop_optimal: false,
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

pub(in crate::gpu) fn set_depth_clamp_range() -> Option<SetDepthClampRange> {
    CLAMP_RANGE.get().copied()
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
    unified_image_layouts_video: vk::Bool32,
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
    pub bias_control: vk::PhysicalDeviceDepthBiasControlFeaturesEXT<'static>,
    pub line: vk::PhysicalDeviceLineRasterizationFeaturesEXT<'static>,
    pub feedback_layout: vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT<'static>,
    pub feedback_dynamic: vk::PhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT<'static>,
    pub unified: UnifiedImageLayoutsFeatures,
    /// VK_EXT_sample_locations' properties (counts, grid, precision, range): asked only where the extension and its dynamic state are, else zero.
    pub locs: vk::PhysicalDeviceSampleLocationsPropertiesEXT<'static>,
    pub loc_grids: [[u32; 2]; 5],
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
    bias_control: vk::PhysicalDeviceDepthBiasControlFeaturesEXT<'static>,
    feedback_layout: vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT<'static>,
    feedback_dynamic: vk::PhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT<'static>,
    unified: UnifiedImageLayoutsFeatures,
    has_eds3: bool,
    /// VK_EXT_shader_stencil_export (no feature structure): a pixel shader's export to the Z target writes the stencil reference
    /// (`FragStencilRefEXT`, `rdna::translate::mem::mrtz`).
    stencil_export: bool,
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
        Self::from_report(has, core, limits, Report { object, eds1, eds2, eds3, vertex, legacy_vertex, clip, clip_control, provoking, clamp_control, list_restart, bias_control, line, feedback_layout, feedback_dynamic, unified, locs, loc_grids })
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
        let Report { object, eds1, eds2, eds3, vertex, legacy_vertex, clip, clip_control, provoking, clamp_control, list_restart, bias_control, line, feedback_layout, feedback_dynamic, unified, locs, loc_grids } = report;
        let has_eds3 = has(ext::extended_dynamic_state3::NAME);
        let line_name: &'static CStr = if has(LINE_RASTERIZATION_EXT) { LINE_RASTERIZATION_EXT } else { LINE_RASTERIZATION_KHR };
        if object.shader_object == vk::FALSE {
            return None;
        }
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
            depth_bias_float: has(c"VK_EXT_depth_bias_control")
                && bias_control.depth_bias_control != vk::FALSE
                && bias_control.float_representation != vk::FALSE
                && bias_control.depth_bias_exact != vk::FALSE,
            large_points: core.large_points != vk::FALSE,
            point_size_range: limits.point_size_range,
            sample_rate_shading: core.sample_rate_shading != vk::FALSE,
            attachment_feedback_loop: loop_offered,
            feedback_loop_optimal: loop_offered && !unified_on,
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
                .extended_dynamic_state3_sample_locations_enable(capabilities.sample_locations),
            vertex: vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT::default().vertex_input_dynamic_state(vertex.vertex_input_dynamic_state != vk::FALSE),
            legacy_vertex: LegacyVertexAttributesFeatures { legacy_vertex_attributes: vk::Bool32::from(capabilities.legacy_vertex_attributes), ..Default::default() },
            clip: vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default().depth_clip_enable(capabilities.depth_clip),
            clip_control: vk::PhysicalDeviceDepthClipControlFeaturesEXT::default().depth_clip_control(capabilities.depth_clip_control),
            provoking: vk::PhysicalDeviceProvokingVertexFeaturesEXT::default().provoking_vertex_last(capabilities.provoking_last),
            line: vk::PhysicalDeviceLineRasterizationFeaturesEXT::default()
                .bresenham_lines(capabilities.line_bresenham)
                .rectangular_lines(capabilities.line_rectangular),
            line_name,
            clamp_control: DepthClampControlFeatures::new(capabilities.depth_clamp_control),
            list_restart: vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT::default().primitive_topology_list_restart(capabilities.list_restart),
            bias_control: vk::PhysicalDeviceDepthBiasControlFeaturesEXT::default()
                .depth_bias_control(capabilities.depth_bias_float)
                .float_representation(capabilities.depth_bias_float)
                .depth_bias_exact(capabilities.depth_bias_float),
            feedback_layout: vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT::default().attachment_feedback_loop_layout(capabilities.attachment_feedback_loop),
            feedback_dynamic: vk::PhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT::default().attachment_feedback_loop_dynamic_state(capabilities.attachment_feedback_loop),
            unified: UnifiedImageLayoutsFeatures { unified_image_layouts: vk::Bool32::from(unified_on), ..Default::default() },
            capabilities,
            has_eds3,
            stencil_export: has(c"VK_EXT_shader_stencil_export"),
        })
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
            (self.capabilities.depth_range_unrestricted, c"VK_EXT_depth_range_unrestricted"),
            (self.capabilities.depth_clip_control, c"VK_EXT_depth_clip_control"),
            (self.capabilities.provoking_last, c"VK_EXT_provoking_vertex"),
            (self.capabilities.line_modes(), self.line_name),
            (self.capabilities.depth_clamp_control, c"VK_EXT_depth_clamp_control"),
            (self.capabilities.sample_locations, ext::sample_locations::NAME),
            (self.capabilities.list_restart, c"VK_EXT_primitive_topology_list_restart"),
            (self.capabilities.depth_bias_float, c"VK_EXT_depth_bias_control"),
            (self.capabilities.attachment_feedback_loop, FEEDBACK_LOOP_LAYOUT),
            (self.capabilities.attachment_feedback_loop, FEEDBACK_LOOP_DYNAMIC_STATE),
            (self.capabilities.attachment_feedback_loop && !self.capabilities.feedback_loop_optimal, UNIFIED_IMAGE_LAYOUTS),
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
        if self.capabilities.line_modes() {
            info = info.push_next(&mut self.line);
        }
        if self.capabilities.depth_clamp_control {
            info = info.push_next(&mut self.clamp_control);
        }
        if self.capabilities.list_restart {
            info = info.push_next(&mut self.list_restart);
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
            bias_control: Default::default(),
            line: Default::default(),
            feedback_layout: Default::default(),
            feedback_dynamic: Default::default(),
            unified: Default::default(),
            locs: Default::default(),
            loc_grids: [[0; 2]; 5],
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
        // (The shader object device's twelve, with the line rasterization features of a device that offers a line mode, and the three
        // structures of the attachment feedback loop.)
        assert_eq!(t.len(), 16);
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
        assert_eq!(t.len(), 14);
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
