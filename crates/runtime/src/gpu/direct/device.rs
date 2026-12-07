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
            unsafe { instance.get_physical_device_features2(physical, &mut features) };
        }
        if object.shader_object == vk::FALSE {
            return None;
        }
        let capabilities = Capabilities {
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
                .extended_dynamic_state3_color_write_mask(eds3.extended_dynamic_state3_color_write_mask != vk::FALSE),
            vertex: vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT::default().vertex_input_dynamic_state(vertex.vertex_input_dynamic_state != vk::FALSE),
            legacy_vertex: LegacyVertexAttributesFeatures { legacy_vertex_attributes: vk::Bool32::from(capabilities.legacy_vertex_attributes), ..Default::default() },
            clip: vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default().depth_clip_enable(capabilities.depth_clip),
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
        enabled.map(|features| {
            let shaders = ext::shader_object::Device::new(instance, device);
            crate::gpu::vk::defer::register_shader_objects(&shaders);
            Device { shaders, capabilities: features.capabilities, cache: Default::default(), store: None }
        })
    }
}
