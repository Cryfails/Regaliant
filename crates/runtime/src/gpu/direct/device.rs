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
    /// VK_EXT_sample_locations is enabled with its dynamic state (`extendedDynamicState3SampleLocationsEnable`), its command loaded, and the
    /// device's `sampleLocationSubPixelBits` is 4 or more and its `sampleLocationCoordinateRange` covers 0.0 to 0.9375 (the hardware's sixteenths).
    pub sample_locations: bool,
    /// `VkPhysicalDeviceSampleLocationsPropertiesEXT::sampleLocationSampleCounts` and `maxSampleLocationGridSize` (zero without the extension).
    pub sample_location_counts: vk::SampleCountFlags,
    pub sample_location_grid: [u32; 2],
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
        depth_range_unrestricted: false, depth_clip_control: false, provoking_last: false, depth_clamp_control: false, line_bresenham: false, line_rectangular: false,
        color_sample_counts: vk::SampleCountFlags::empty(), depth_sample_counts: vk::SampleCountFlags::empty(), no_attachment_sample_counts: vk::SampleCountFlags::empty(),
        standard_sample_locations: false, sample_locations: false, sample_location_counts: vk::SampleCountFlags::empty(), sample_location_grid: [0, 0],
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

const LEGACY_VERTEX_ATTRIBUTES: &CStr = c"VK_EXT_legacy_vertex_attributes";
const LINE_RASTERIZATION_EXT: &CStr = c"VK_EXT_line_rasterization";
const LINE_RASTERIZATION_KHR: &CStr = c"VK_KHR_line_rasterization";

pub(crate) struct Device {
    pub shaders: ext::shader_object::Device,
    pub capabilities: Capabilities,
    pub(super) cache: parking_lot::Mutex<super::shaders::ShaderCache>,
    pub(in crate::gpu) store: Option<super::store::startup::NativeStore>,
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
    has_eds3: bool,
    /// VK_EXT_shader_stencil_export (no feature structure): a pixel shader's export to the Z target writes the stencil reference
    /// (`FragStencilRefEXT`, `rdna::translate::mem::mrtz`).
    stencil_export: bool,
    capabilities: Capabilities,
}

impl Enable {
    pub(in crate::gpu) fn query(
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        has: impl Fn(&CStr) -> bool,
        core: &vk::PhysicalDeviceFeatures,
        limits: &vk::PhysicalDeviceLimits,
    ) -> Option<Self> {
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
            unsafe { instance.get_physical_device_features2(physical, &mut features) };
        }
        if object.shader_object == vk::FALSE {
            return None;
        }
        // VK_EXT_sample_locations: its properties (counts, grid, precision, range), asked only where the extension and its dynamic state are.
        let mut locs = vk::PhysicalDeviceSampleLocationsPropertiesEXT::default();
        let has_locs = has(ext::sample_locations::NAME) && has_eds3 && eds3.extended_dynamic_state3_sample_locations_enable != vk::FALSE;
        if has_locs {
            let mut query = vk::PhysicalDeviceProperties2::default().push_next(&mut locs);
            unsafe { instance.get_physical_device_properties2(physical, &mut query) };
        }
        let locs_ok = has_locs && locs.sample_location_sub_pixel_bits >= 4 && locs.sample_location_coordinate_range[0] <= 0.0 && locs.sample_location_coordinate_range[1] >= 0.9375;
        let capabilities = Capabilities {
            color_sample_counts: limits.framebuffer_color_sample_counts,
            depth_sample_counts: limits.framebuffer_depth_sample_counts & limits.framebuffer_stencil_sample_counts,
            no_attachment_sample_counts: limits.framebuffer_no_attachments_sample_counts,
            standard_sample_locations: limits.standard_sample_locations != vk::FALSE,
            sample_locations: locs_ok,
            sample_location_counts: if locs_ok { locs.sample_location_sample_counts } else { vk::SampleCountFlags::empty() },
            sample_location_grid: if locs_ok { [locs.max_sample_location_grid_size.width, locs.max_sample_location_grid_size.height] } else { [0, 0] },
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
            let shaders = ext::shader_object::Device::new(instance, device);
            crate::gpu::vk::defer::register_shader_objects(&shaders);
            Device { shaders, capabilities: features.capabilities, cache: Default::default(), store: None }
        })
    }
}
