//! `DeviceOffer`: what the device reports, read once at device creation, and every decision the engine takes from it (owner G372,
//! G375 b).
//!
//! The engine runs one translation and one set of rules on every device. A device fact enters only as what the device offers: its
//! reported Vulkan features, extensions, properties and limits ([`Report`]). Nothing here reads, and no decision may read, a vendor
//! id, a device id, a device name, a driver id or a driver version, or one program's hash (the name in [`Report::name`] is for the
//! log line only). Every use of a fact has a named fallback or a named stop, and a test on a made-up report (`offer_tests.rs`).
//!
//! The translation modes (maximal reconvergence, float modes) are not here: the card-check round adds `modes()` on top of this
//! report once the float-mode lane has merged.
//!
//! Cost: [`Report::query`] runs once at device creation (a few Vulkan queries). [`current`] is one `OnceLock` read. The module check
//! ([`Offer::module_missing`]) reads the header of a SPIR-V module (a few dozen words) once per translation or shader object
//! creation, never per draw or dispatch. The state checks ([`Offer::viewport_refusal`], [`Offer::sample_count_offered`]) are a few
//! integer compares per draw.

use crate::gpu::native_frame::hostlife::vk_lost;
use ash::vk;
use rspirv::spirv::Capability as C;
use std::collections::BTreeSet;
use std::sync::OnceLock;

macro_rules! features {
    ($($(#[$doc:meta])* $f:ident),* $(,)?) => {
        /// Device features by their Vulkan names (snake case): the core 1.0 features, the 1.1, 1.2 and 1.3 feature structures and
        /// the extension features the engine reads. A feature of an extension the device does not offer is false.
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub struct Features { $($(#[$doc])* pub $f: bool,)* }
        impl Features {
            /// Every feature offered (`true`) or none (`false`): the made-up reports of the tests.
            #[cfg(test)]
            pub const fn all(v: bool) -> Self { Self { $($f: v,)* } }
        }
    };
}

features! {
    // VkPhysicalDeviceFeatures
    geometry_shader, tessellation_shader, independent_blend, dual_src_blend, logic_op, fill_mode_non_solid, depth_clamp, depth_bias_clamp, depth_bounds,
    alpha_to_one, wide_lines, sampler_anisotropy, texture_compression_bc, image_cube_array, shader_int64, shader_clip_distance,
    shader_image_gather_extended, shader_storage_image_read_without_format, shader_storage_image_write_without_format,
    vertex_pipeline_stores_and_atomics, fragment_stores_and_atomics, multi_draw_indirect, sample_rate_shading, robust_buffer_access,
    shader_storage_image_array_dynamic_indexing, shader_cull_distance, shader_float64, shader_int16, multi_viewport,
    shader_tessellation_and_geometry_point_size,
    shader_storage_image_multisample, shader_resource_residency, shader_resource_min_lod,
    // VkPhysicalDeviceVulkan11Features
    shader_draw_parameters,
    // VkPhysicalDeviceVulkan12Features
    timeline_semaphore, scalar_block_layout, shader_float16, shader_int8, storage_buffer8_bit_access,
    uniform_and_storage_buffer8_bit_access, buffer_device_address, shader_sampled_image_array_non_uniform_indexing,
    shader_storage_image_array_non_uniform_indexing, shader_uniform_texel_buffer_array_non_uniform_indexing,
    shader_storage_texel_buffer_array_non_uniform_indexing, runtime_descriptor_array,
    vulkan_memory_model, vulkan_memory_model_device_scope, shader_output_layer, shader_output_viewport_index,
    // VkPhysicalDeviceVulkan13Features
    dynamic_rendering, synchronization2, maintenance4, maintenance8, pipeline_creation_cache_control, subgroup_size_control, compute_full_subgroups,
    // extension features (false where the extension is not offered)
    maximal_reconvergence, subgroup_uniform_control_flow, shader_object, extended_dynamic_state, extended_dynamic_state2,
    eds3_polygon_mode, eds3_rasterization_samples, eds3_sample_mask, eds3_alpha_to_coverage_enable, eds3_color_blend_enable,
    eds3_color_blend_equation, eds3_color_write_mask, vertex_input_dynamic_state, fragment_shader_barycentric,
    // VkPhysicalDeviceShaderEarlyAndLateFragmentTestsFeaturesAMD::shaderEarlyAndLateFragmentTests (VK_AMD_shader_early_and_late_fragment_tests)
    shader_early_and_late_fragment_tests,
    // VkPhysicalDeviceFragmentShadingRateFeaturesKHR (VK_KHR_fragment_shading_rate): the pipeline rate (`vkCmdSetFragmentShadingRateKHR`) and the
    // attachment rate (a `VkRenderingFragmentShadingRateAttachmentInfoKHR`). The primitive rate is never used (covdbz4).
    pipeline_fragment_shading_rate, attachment_fragment_shading_rate,
    // VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT::fragmentShaderPixelInterlock (VK_EXT_fragment_shader_interlock)
    fragment_shader_pixel_interlock,
}

/// The limits and properties the engine reads (VkPhysicalDeviceLimits, Vulkan11 and Vulkan13 properties).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Limits {
    pub max_image_dimension_2d: u32,
    pub max_image_dimension_3d: u32,
    pub max_image_dimension_cube: u32,
    pub max_image_array_layers: u32,
    pub max_push_constants_size: u32,
    /// `maxPushDescriptors` (VkPhysicalDevicePushDescriptorPropertiesKHR); 0 where VK_KHR_push_descriptor is not offered. The
    /// limits table of the extension gives 32 as its minimum, which is all the store's push layout relies on
    /// ([`Offer::push_descriptors_below_guarantee`]).
    pub max_push_descriptors: u32,
    /// `maxUniformBufferRange` (VkPhysicalDeviceLimits): "the maximum value that can be specified in the range member of any
    /// VkDescriptorBufferInfo structures passed to a call to vkUpdateDescriptorSets for descriptors of type
    /// VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER or VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC"; the limits table's minimum is 16384.
    pub max_uniform_buffer_range: u32,
    pub max_compute_shared_memory_size: u32,
    pub max_compute_work_group_invocations: u32,
    pub max_compute_work_group_size: [u32; 3],
    pub max_viewport_dimensions: [u32; 2],
    pub viewport_bounds_range: [f32; 2],
    pub max_clip_distances: u32,
    pub max_sample_mask_words: u32,
    pub framebuffer_color_sample_counts: vk::SampleCountFlags,
    pub framebuffer_depth_sample_counts: vk::SampleCountFlags,
    pub sampled_image_color_sample_counts: vk::SampleCountFlags,
    /// VkPhysicalDeviceSubgroupProperties (Vulkan 1.1): the size, the stages and the operations subgroup operations are offered in.
    pub subgroup_size: u32,
    pub subgroup_supported_stages: vk::ShaderStageFlags,
    pub subgroup_supported_operations: vk::SubgroupFeatureFlags,
    /// `subgroupQuadOperationsInAllStages` (`VkPhysicalDeviceSubgroupProperties::quadOperationsInAllStages`): whether quad group
    /// operations are available in all stages, or restricted to fragment and compute.
    pub subgroup_quad_operations_in_all_stages: bool,
    /// Signed zero/inf/NaN, denormal preserve/flush, RTE, RTZ, in the width masks used by `FloatFacts`.
    pub shader_float_controls: [u32; 5],
    /// VkPhysicalDeviceVulkan13Properties: the sizes a pipeline can require and the stages it can require one for.
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub required_subgroup_size_stages: vk::ShaderStageFlags,
    /// VkPhysicalDeviceFragmentShadingRatePropertiesKHR (VK_KHR_fragment_shading_rate; all false or 0 where it is not offered).
    pub fsr: FragmentShadingRateLimits,
    /// `maxDiscardRectangles` (VkPhysicalDeviceDiscardRectanglePropertiesEXT); 0 where VK_EXT_discard_rectangles is not offered.
    pub max_discard_rectangles: u32,
}

/// What a device reports of fragment shading rates (VkPhysicalDeviceFragmentShadingRatePropertiesKHR): the attachment texel sizes, the
/// combiner support and the interactions with shader outputs. Plain data; the made-up reports of the tests set it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FragmentShadingRateLimits {
    pub min_attachment_texel_size: [u32; 2],
    pub max_attachment_texel_size: [u32; 2],
    pub max_attachment_texel_aspect_ratio: u32,
    /// `fragmentShadingRateNonTrivialCombinerOps`: combiner ops other than KEEP and REPLACE.
    pub non_trivial_combiner_ops: bool,
    pub max_fragment_size: [u32; 2],
    pub max_fragment_size_aspect_ratio: u32,
    pub with_shader_depth_stencil_writes: bool,
    pub with_sample_mask: bool,
    pub with_shader_sample_mask: bool,
    /// `fragmentShadingRateStrictMultiplyCombiner`: MUL is exact (else it "may" add the log2 rates).
    pub strict_multiply_combiner: bool,
}

/// What the shading-rate code of a draw and of a pass reads of a device: the two feature flags, the limits and which fragment sizes the device
/// shades at (a bit per (log2 width, log2 height) of 1, 2 and 4: bit `3 * log2 width + log2 height`, for one sample per pixel). Plain `Copy`
/// data of the made-up reports of the tests; nothing here is keyed to a card (owner G372).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FsrCaps {
    /// `pipelineFragmentShadingRate` enabled with `vkCmdSetFragmentShadingRateKHR` loaded.
    pub pipeline: bool,
    /// `attachmentFragmentShadingRate` enabled: a shading rate attachment may be bound.
    pub attachment: bool,
    pub limits: FragmentShadingRateLimits,
    pub rates: u16,
}

impl Default for FsrCaps {
    fn default() -> Self {
        Self::OFF
    }
}

impl FsrCaps {
    /// A device without the extension.
    pub const OFF: FsrCaps = FsrCaps {
        pipeline: false,
        attachment: false,
        limits: FragmentShadingRateLimits {
            min_attachment_texel_size: [0; 2],
            max_attachment_texel_size: [0; 2],
            max_attachment_texel_aspect_ratio: 0,
            non_trivial_combiner_ops: false,
            max_fragment_size: [0; 2],
            max_fragment_size_aspect_ratio: 0,
            with_shader_depth_stencil_writes: false,
            with_sample_mask: false,
            with_shader_sample_mask: false,
            strict_multiply_combiner: false,
        },
        rates: 0,
    };

    /// The bit of a fragment size in `rates`: None for a size that is not 1, 2 or 4 on both sides.
    pub fn bit(size: [u32; 2]) -> Option<u16> {
        let log2 = |n: u32| match n {
            1 => Some(0u32),
            2 => Some(1),
            4 => Some(2),
            _ => None,
        };
        Some(1 << (3 * log2(size[0])? + log2(size[1])?))
    }

    /// What a report offers: the features as enabled (the extension named and the feature true) and the sizes with one sample per pixel.
    pub fn of(report: &Report) -> FsrCaps {
        let on = report.extensions.contains("VK_KHR_fragment_shading_rate");
        if !on {
            return FsrCaps::OFF;
        }
        let rates = report
            .fragment_shading_rates
            .iter()
            .filter(|r| r.sample_counts & 1 != 0)
            .filter_map(|r| FsrCaps::bit(r.size))
            .fold(0u16, |m, b| m | b);
        FsrCaps {
            pipeline: report.features.pipeline_fragment_shading_rate,
            attachment: report.features.attachment_fragment_shading_rate,
            limits: report.limits.fsr,
            // (1x1 is always a supported size: Vulkan, `vkGetPhysicalDeviceFragmentShadingRatesKHR` lists it first.)
            rates: rates | 1,
        }
    }

    /// Whether the device shades at exactly this size.
    pub fn shades_at(&self, size: [u32; 2]) -> bool {
        FsrCaps::bit(size).is_some_and(|b| self.rates & b != 0)
    }

    /// The size a device shades a requested one at: the requested one when offered, else the offered size, no larger than the request in
    /// either dimension, that has the most pixels: never coarser than asked, so no pixel is shaded less than the console shades it (the
    /// choice is the engine's, named `vrs_rate_clamped_finer`; Vulkan's own clamp of an unsupported size is not relied on).
    pub fn nearest_not_coarser(&self, size: [u32; 2]) -> [u32; 2] {
        let mut best = [1u32, 1];
        for w in [1u32, 2, 4] {
            for h in [1u32, 2, 4] {
                if w <= size[0] && h <= size[1] && self.shades_at([w, h]) && w * h > best[0] * best[1] {
                    best = [w, h];
                }
            }
        }
        best
    }
}

/// One entry of `vkGetPhysicalDeviceFragmentShadingRatesKHR`: the sample counts the size is supported for, and the fragment size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FragmentRate {
    pub sample_counts: u32,
    pub size: [u32; 2],
}

/// What a device reports: plain data, read from Vulkan once ([`Report::query`]) or made up (the tests). Nothing in it decides by
/// identity; `name` is the log line's.
#[derive(Clone, Debug, Default)]
pub struct Report {
    /// The device's name, for the log line only: no decision reads it.
    pub name: String,
    pub api_version: u32,
    pub device_type: vk::PhysicalDeviceType,
    /// A queue family with graphics and compute.
    pub graphics_compute_queue: bool,
    pub extensions: BTreeSet<String>,
    pub features: Features,
    pub limits: Limits,
    /// VkPhysicalDevicePipelineCacheUUID and, where VK_EXT_shader_object is offered, its shaderBinaryUUID: what a stored cache or
    /// binary is valid for (Vulkan's own cache header rule).
    pub pipeline_cache_uuid: [u8; 16],
    pub shader_binary_uuid: Option<[u8; 16]>,
    /// VK_MSFT_layered_driver's `underlyingAPI` (raw; 0 is none): None where the extension is not offered.
    pub layered_underlying_api: Option<i32>,
    /// The mesh stage's features and limits (`offer_mesh`): all zero where `VK_EXT_mesh_shader` is not offered.
    pub mesh: super::offer_mesh::MeshOffer,
    /// `vkGetPhysicalDeviceFragmentShadingRatesKHR` (the rates a device can shade at; empty where VK_KHR_fragment_shading_rate is not offered).
    pub fragment_shading_rates: Vec<FragmentRate>,
    /// The spec version of VK_EXT_discard_rectangles the device lists (0: not offered). Version 2 added the dynamic enable and mode
    /// (`vkCmdSetDiscardRectangleEnableEXT`, `vkCmdSetDiscardRectangleModeEXT`).
    pub discard_rectangles_spec_version: u32,
}

/// VK_SUBGROUP_FEATURE_PARTITIONED_BIT_NV (0x100, the Vulkan registry); the `ash` this port builds with has no constant for it.
const SUBGROUP_PARTITIONED_NV: u32 = 0x100;

fn has_ext(r: &Report, name: &str) -> bool {
    r.extensions.contains(name)
}

impl Report {
    /// VK_KHR_maintenance8 depends on Vulkan 1.1. The extension name and
    /// maintenance8 feature must both be present in this physical or enabled report.
    pub(crate) fn depth_color_copy(&self) -> bool {
        self.api_version >= vk::API_VERSION_1_1
            && self.features.maintenance8
            && self.extensions.contains("VK_KHR_maintenance8")
    }
    /// A made-up report of a device that offers everything the engine reads, with generous limits (tests).
    #[cfg(test)]
    pub fn everything() -> Self {
        let all_samples = vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_2 | vk::SampleCountFlags::TYPE_4 | vk::SampleCountFlags::TYPE_8;
        let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::GEOMETRY | vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE;
        Self {
            name: "everything".into(),
            api_version: vk::API_VERSION_1_3,
            device_type: vk::PhysicalDeviceType::DISCRETE_GPU,
            graphics_compute_queue: true,
            extensions: [
                "VK_KHR_swapchain", "VK_KHR_push_descriptor", "VK_EXT_shader_object", "VK_EXT_shader_stencil_export", "VK_NV_shader_subgroup_partitioned",
                "VK_KHR_shader_maximal_reconvergence", "VK_KHR_shader_subgroup_uniform_control_flow", "VK_KHR_fragment_shader_barycentric",
                "VK_AMD_shader_early_and_late_fragment_tests", "VK_EXT_fragment_shader_interlock", "VK_EXT_shader_viewport_index_layer",
                "VK_KHR_fragment_shading_rate", "VK_EXT_discard_rectangles",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
            features: Features::all(true),
            limits: Limits {
                max_image_dimension_2d: 32768,
                max_image_dimension_3d: 16384,
                max_image_dimension_cube: 32768,
                max_image_array_layers: 2048,
                max_push_constants_size: 256,
                max_push_descriptors: 256,
                max_uniform_buffer_range: 65536,
                max_compute_shared_memory_size: 49152,
                max_compute_work_group_invocations: 1024,
                max_compute_work_group_size: [1024, 1024, 64],
                max_viewport_dimensions: [32768, 32768],
                viewport_bounds_range: [-65536.0, 65536.0],
                max_clip_distances: 8,
                max_sample_mask_words: 1,
                framebuffer_color_sample_counts: all_samples,
                framebuffer_depth_sample_counts: all_samples,
                sampled_image_color_sample_counts: all_samples,
                subgroup_size: 32,
                subgroup_supported_stages: stages,
                subgroup_supported_operations: vk::SubgroupFeatureFlags::BASIC
                    | vk::SubgroupFeatureFlags::VOTE
                    | vk::SubgroupFeatureFlags::ARITHMETIC
                    | vk::SubgroupFeatureFlags::BALLOT
                    | vk::SubgroupFeatureFlags::SHUFFLE
                    | vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE
                    | vk::SubgroupFeatureFlags::CLUSTERED
                    | vk::SubgroupFeatureFlags::QUAD
                    | vk::SubgroupFeatureFlags::from_raw(SUBGROUP_PARTITIONED_NV),
                subgroup_quad_operations_in_all_stages: true,
                shader_float_controls: [7; 5],
                min_subgroup_size: 32,
                max_subgroup_size: 32,
                required_subgroup_size_stages: stages,
                fsr: FragmentShadingRateLimits {
                    min_attachment_texel_size: [8, 8],
                    max_attachment_texel_size: [32, 32],
                    max_attachment_texel_aspect_ratio: 1,
                    non_trivial_combiner_ops: true,
                    max_fragment_size: [4, 4],
                    max_fragment_size_aspect_ratio: 2,
                    with_shader_depth_stencil_writes: true,
                    with_sample_mask: true,
                    with_shader_sample_mask: true,
                    strict_multiply_combiner: true,
                },
                max_discard_rectangles: 8,
            },
            pipeline_cache_uuid: [0xaa; 16],
            shader_binary_uuid: Some([0xaa; 16]),
            layered_underlying_api: None,
            mesh: Default::default(),
            fragment_shading_rates: [[1u32, 1], [1, 2], [2, 1], [2, 2], [2, 4], [4, 2], [4, 4]]
                .into_iter()
                .map(|size| FragmentRate { sample_counts: 0xF, size })
                .collect(),
            discard_rectangles_spec_version: 2,
        }
    }

    /// A made-up report of a device that offers nothing beyond what the Vulkan 1.0 API guarantees: no extension, no optional
    /// feature, the smallest limits Vulkan allows (tests).
    #[cfg(test)]
    pub fn nothing() -> Self {
        Self {
            name: "nothing".into(),
            api_version: vk::API_VERSION_1_0,
            device_type: vk::PhysicalDeviceType::OTHER,
            graphics_compute_queue: true,
            extensions: BTreeSet::new(),
            features: Features::all(false),
            limits: Limits {
                max_image_dimension_2d: 4096,
                max_image_dimension_3d: 256,
                max_image_dimension_cube: 4096,
                max_image_array_layers: 256,
                max_push_constants_size: 128,
                max_push_descriptors: 0,
                max_uniform_buffer_range: 16384,
                max_compute_shared_memory_size: 16384,
                max_compute_work_group_invocations: 128,
                max_compute_work_group_size: [128, 128, 64],
                max_viewport_dimensions: [4096, 4096],
                viewport_bounds_range: [-8192.0, 8191.0],
                max_clip_distances: 0,
                max_sample_mask_words: 1,
                framebuffer_color_sample_counts: vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4,
                framebuffer_depth_sample_counts: vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4,
                sampled_image_color_sample_counts: vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4,
                subgroup_size: 0,
                subgroup_supported_stages: vk::ShaderStageFlags::empty(),
                subgroup_supported_operations: vk::SubgroupFeatureFlags::empty(),
                subgroup_quad_operations_in_all_stages: false,
                shader_float_controls: [0; 5],
                min_subgroup_size: 0,
                max_subgroup_size: 0,
                required_subgroup_size_stages: vk::ShaderStageFlags::empty(),
                fsr: FragmentShadingRateLimits::default(),
                max_discard_rectangles: 0,
            },
            pipeline_cache_uuid: [0; 16],
            shader_binary_uuid: None,
            layered_underlying_api: None,
            mesh: Default::default(),
            fragment_shading_rates: Vec::new(),
            discard_rectangles_spec_version: 0,
        }
    }

    /// Reads the report of `pdev` from Vulkan: properties, features, extensions and queue families. Once per device at device
    /// creation (the pick reads every device's).
    pub fn query(instance: &ash::Instance, pdev: vk::PhysicalDevice) -> Self {
        // SAFETY: `instance` and `pdev` are live handles of one instance; every query below writes only the structures it chains.
        unsafe {
            let props = instance.get_physical_device_properties(pdev);
            let name = std::ffi::CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned();
            let extension_list = instance.enumerate_device_extension_properties(pdev).map_err(vk_lost("vkEnumerateDeviceExtensionProperties")).unwrap_or_default();
            let extensions: BTreeSet<String> = extension_list
                .iter()
                .map(|e| std::ffi::CStr::from_ptr(e.extension_name.as_ptr()).to_string_lossy().into_owned())
                .collect();
            let has = |n: &str| extensions.contains(n);
            let graphics_compute_queue = instance
                .get_physical_device_queue_family_properties(pdev)
                .iter()
                .any(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE));

            // Properties.
            let mut p11 = vk::PhysicalDeviceVulkan11Properties::default();
            let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
            let mut object = vk::PhysicalDeviceShaderObjectPropertiesEXT::default();
            let mut layered = vk::PhysicalDeviceLayeredDriverPropertiesMSFT::default();
            let mut push = vk::PhysicalDevicePushDescriptorPropertiesKHR::default();
            let mut fsr_p = vk::PhysicalDeviceFragmentShadingRatePropertiesKHR::default();
            let mut discard_p = vk::PhysicalDeviceDiscardRectanglePropertiesEXT::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p11).push_next(&mut p13);
            if has("VK_KHR_fragment_shading_rate") {
                p2 = p2.push_next(&mut fsr_p);
            }
            if has("VK_EXT_discard_rectangles") {
                p2 = p2.push_next(&mut discard_p);
            }
            if has("VK_KHR_push_descriptor") {
                p2 = p2.push_next(&mut push);
            }
            if has("VK_EXT_shader_object") {
                p2 = p2.push_next(&mut object);
            }
            if has("VK_MSFT_layered_driver") {
                p2 = p2.push_next(&mut layered);
            }
            instance.get_physical_device_properties2(pdev, &mut p2);
            let l = props.limits;

            // Features.
            let core = instance.get_physical_device_features(pdev);
            let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut mr = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
            let mut ucf = vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR::default();
            let mut so = vk::PhysicalDeviceShaderObjectFeaturesEXT::default();
            let mut eds1 = vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default();
            let mut eds2 = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default();
            let mut eds3 = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
            let mut vid = vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT::default();
            let mut bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
            let mut early_late = vk::PhysicalDeviceShaderEarlyAndLateFragmentTestsFeaturesAMD::default();
            let mut interlock = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default();
            let mut fsr_f = vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default();
            let mut m8 = super::vk::maintenance8::Features::new(false);
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
            if has("VK_KHR_maintenance8") && props.api_version >= vk::API_VERSION_1_1 {
                f2 = f2.push_next(&mut m8);
            }
            if has("VK_KHR_shader_maximal_reconvergence") {
                f2 = f2.push_next(&mut mr);
            }
            if has("VK_KHR_shader_subgroup_uniform_control_flow") {
                f2 = f2.push_next(&mut ucf);
            }
            if has("VK_EXT_shader_object") {
                f2 = f2.push_next(&mut so);
            }
            if has("VK_EXT_extended_dynamic_state") {
                f2 = f2.push_next(&mut eds1);
            }
            if has("VK_EXT_extended_dynamic_state2") {
                f2 = f2.push_next(&mut eds2);
            }
            if has("VK_EXT_extended_dynamic_state3") {
                f2 = f2.push_next(&mut eds3);
            }
            if has("VK_EXT_vertex_input_dynamic_state") {
                f2 = f2.push_next(&mut vid);
            }
            if has("VK_KHR_fragment_shader_barycentric") {
                f2 = f2.push_next(&mut bary);
            }
            if has("VK_AMD_shader_early_and_late_fragment_tests") {
                f2 = f2.push_next(&mut early_late);
            }
            if has("VK_EXT_fragment_shader_interlock") {
                f2 = f2.push_next(&mut interlock);
            }
            if has("VK_KHR_fragment_shading_rate") {
                f2 = f2.push_next(&mut fsr_f);
            }
            instance.get_physical_device_features2(pdev, &mut f2);
            let b = |x: vk::Bool32| x != 0;
            let features = Features {
                geometry_shader: b(core.geometry_shader),
                tessellation_shader: b(core.tessellation_shader),
                independent_blend: b(core.independent_blend),
                dual_src_blend: b(core.dual_src_blend),
                logic_op: b(core.logic_op),
                fill_mode_non_solid: b(core.fill_mode_non_solid),
                depth_clamp: b(core.depth_clamp),
                depth_bias_clamp: b(core.depth_bias_clamp),
                depth_bounds: b(core.depth_bounds),
                alpha_to_one: b(core.alpha_to_one),
                wide_lines: b(core.wide_lines),
                sampler_anisotropy: b(core.sampler_anisotropy),
                texture_compression_bc: b(core.texture_compression_bc),
                image_cube_array: b(core.image_cube_array),
                shader_int64: b(core.shader_int64),
                shader_clip_distance: b(core.shader_clip_distance),
                shader_image_gather_extended: b(core.shader_image_gather_extended),
                shader_storage_image_read_without_format: b(core.shader_storage_image_read_without_format),
                shader_storage_image_write_without_format: b(core.shader_storage_image_write_without_format),
                vertex_pipeline_stores_and_atomics: b(core.vertex_pipeline_stores_and_atomics),
                fragment_stores_and_atomics: b(core.fragment_stores_and_atomics),
                multi_draw_indirect: b(core.multi_draw_indirect),
                sample_rate_shading: b(core.sample_rate_shading),
                robust_buffer_access: b(core.robust_buffer_access),
                shader_storage_image_array_dynamic_indexing: b(core.shader_storage_image_array_dynamic_indexing),
                shader_cull_distance: b(core.shader_cull_distance),
                shader_tessellation_and_geometry_point_size: b(core.shader_tessellation_and_geometry_point_size),
                shader_float64: b(core.shader_float64),
                shader_int16: b(core.shader_int16),
                multi_viewport: b(core.multi_viewport),
                shader_storage_image_multisample: b(core.shader_storage_image_multisample),
                shader_resource_residency: b(core.shader_resource_residency),
                shader_resource_min_lod: b(core.shader_resource_min_lod),
                shader_draw_parameters: b(f11.shader_draw_parameters),
                timeline_semaphore: b(f12.timeline_semaphore),
                scalar_block_layout: b(f12.scalar_block_layout),
                shader_float16: b(f12.shader_float16),
                shader_int8: b(f12.shader_int8),
                storage_buffer8_bit_access: b(f12.storage_buffer8_bit_access),
                uniform_and_storage_buffer8_bit_access: b(f12.uniform_and_storage_buffer8_bit_access),
                buffer_device_address: b(f12.buffer_device_address),
                shader_sampled_image_array_non_uniform_indexing: b(f12.shader_sampled_image_array_non_uniform_indexing),
                shader_storage_image_array_non_uniform_indexing: b(f12.shader_storage_image_array_non_uniform_indexing),
                shader_uniform_texel_buffer_array_non_uniform_indexing: b(f12.shader_uniform_texel_buffer_array_non_uniform_indexing),
                shader_storage_texel_buffer_array_non_uniform_indexing: b(f12.shader_storage_texel_buffer_array_non_uniform_indexing),
                runtime_descriptor_array: b(f12.runtime_descriptor_array),
                vulkan_memory_model: b(f12.vulkan_memory_model),
                vulkan_memory_model_device_scope: b(f12.vulkan_memory_model_device_scope),
                shader_output_layer: b(f12.shader_output_layer),
                shader_output_viewport_index: b(f12.shader_output_viewport_index),
                dynamic_rendering: b(f13.dynamic_rendering),
                synchronization2: b(f13.synchronization2),
                maintenance4: b(f13.maintenance4),
                maintenance8: b(m8.maintenance8),
                pipeline_creation_cache_control: b(f13.pipeline_creation_cache_control),
                subgroup_size_control: b(f13.subgroup_size_control),
                compute_full_subgroups: b(f13.compute_full_subgroups),
                maximal_reconvergence: has("VK_KHR_shader_maximal_reconvergence") && b(mr.shader_maximal_reconvergence),
                subgroup_uniform_control_flow: has("VK_KHR_shader_subgroup_uniform_control_flow") && b(ucf.shader_subgroup_uniform_control_flow),
                shader_object: has("VK_EXT_shader_object") && b(so.shader_object),
                extended_dynamic_state: has("VK_EXT_extended_dynamic_state") && b(eds1.extended_dynamic_state),
                extended_dynamic_state2: has("VK_EXT_extended_dynamic_state2") && b(eds2.extended_dynamic_state2),
                eds3_polygon_mode: has("VK_EXT_extended_dynamic_state3") && b(eds3.extended_dynamic_state3_polygon_mode),
                eds3_rasterization_samples: has("VK_EXT_extended_dynamic_state3") && b(eds3.extended_dynamic_state3_rasterization_samples),
                eds3_sample_mask: has("VK_EXT_extended_dynamic_state3") && b(eds3.extended_dynamic_state3_sample_mask),
                eds3_alpha_to_coverage_enable: has("VK_EXT_extended_dynamic_state3") && b(eds3.extended_dynamic_state3_alpha_to_coverage_enable),
                eds3_color_blend_enable: has("VK_EXT_extended_dynamic_state3") && b(eds3.extended_dynamic_state3_color_blend_enable),
                eds3_color_blend_equation: has("VK_EXT_extended_dynamic_state3") && b(eds3.extended_dynamic_state3_color_blend_equation),
                eds3_color_write_mask: has("VK_EXT_extended_dynamic_state3") && b(eds3.extended_dynamic_state3_color_write_mask),
                vertex_input_dynamic_state: has("VK_EXT_vertex_input_dynamic_state") && b(vid.vertex_input_dynamic_state),
                fragment_shader_barycentric: has("VK_KHR_fragment_shader_barycentric") && b(bary.fragment_shader_barycentric),
                shader_early_and_late_fragment_tests: has("VK_AMD_shader_early_and_late_fragment_tests") && b(early_late.shader_early_and_late_fragment_tests),
                fragment_shader_pixel_interlock: has("VK_EXT_fragment_shader_interlock") && b(interlock.fragment_shader_pixel_interlock),
                pipeline_fragment_shading_rate: has("VK_KHR_fragment_shading_rate") && b(fsr_f.pipeline_fragment_shading_rate),
                attachment_fragment_shading_rate: has("VK_KHR_fragment_shading_rate") && b(fsr_f.attachment_fragment_shading_rate),
            };
            let fsr_on = has("VK_KHR_fragment_shading_rate");
            let sz = |e: vk::Extent2D| [e.width, e.height];
            let fsr = if fsr_on {
                FragmentShadingRateLimits {
                    min_attachment_texel_size: sz(fsr_p.min_fragment_shading_rate_attachment_texel_size),
                    max_attachment_texel_size: sz(fsr_p.max_fragment_shading_rate_attachment_texel_size),
                    max_attachment_texel_aspect_ratio: fsr_p.max_fragment_shading_rate_attachment_texel_size_aspect_ratio,
                    non_trivial_combiner_ops: b(fsr_p.fragment_shading_rate_non_trivial_combiner_ops),
                    max_fragment_size: sz(fsr_p.max_fragment_size),
                    max_fragment_size_aspect_ratio: fsr_p.max_fragment_size_aspect_ratio,
                    with_shader_depth_stencil_writes: b(fsr_p.fragment_shading_rate_with_shader_depth_stencil_writes),
                    with_sample_mask: b(fsr_p.fragment_shading_rate_with_sample_mask),
                    with_shader_sample_mask: b(fsr_p.fragment_shading_rate_with_shader_sample_mask),
                    strict_multiply_combiner: b(fsr_p.fragment_shading_rate_strict_multiply_combiner),
                }
            } else {
                FragmentShadingRateLimits::default()
            };
            // The rates the device can shade at (`vkGetPhysicalDeviceFragmentShadingRatesKHR`), only where the extension is offered.
            let fragment_shading_rates = if fsr_on {
                // (The instance function: loaded through the loader's own entry points, as `vk::init` does.)
                let mut out = Vec::new();
                if let Ok(entry) = ash::Entry::load() {
                    let fp = ash::khr::fragment_shading_rate::Instance::new(&entry, instance);
                    let mut n = 0u32;
                    if (fp.fp().get_physical_device_fragment_shading_rates_khr)(pdev, &mut n, std::ptr::null_mut()) == vk::Result::SUCCESS && n > 0 {
                        let mut rates = vec![vk::PhysicalDeviceFragmentShadingRateKHR::default(); n as usize];
                        let r = (fp.fp().get_physical_device_fragment_shading_rates_khr)(pdev, &mut n, rates.as_mut_ptr());
                        if r == vk::Result::SUCCESS || r == vk::Result::INCOMPLETE {
                            out = rates.iter().take(n as usize).map(|r| FragmentRate { sample_counts: r.sample_counts.as_raw(), size: sz(r.fragment_size) }).collect();
                        }
                    }
                }
                out
            } else {
                Vec::new()
            };
            let discard_rectangles_spec_version = extension_list
                .iter()
                .find(|e| std::ffi::CStr::from_ptr(e.extension_name.as_ptr()).to_bytes() == b"VK_EXT_discard_rectangles")
                .map_or(0, |e| e.spec_version);
            let limits = Limits {
                max_image_dimension_2d: l.max_image_dimension2_d,
                max_image_dimension_3d: l.max_image_dimension3_d,
                max_image_dimension_cube: l.max_image_dimension_cube,
                max_image_array_layers: l.max_image_array_layers,
                max_push_constants_size: l.max_push_constants_size,
                max_push_descriptors: if has("VK_KHR_push_descriptor") { push.max_push_descriptors } else { 0 },
                max_uniform_buffer_range: l.max_uniform_buffer_range,
                max_compute_shared_memory_size: l.max_compute_shared_memory_size,
                max_compute_work_group_invocations: l.max_compute_work_group_invocations,
                max_compute_work_group_size: l.max_compute_work_group_size,
                max_viewport_dimensions: l.max_viewport_dimensions,
                viewport_bounds_range: l.viewport_bounds_range,
                max_clip_distances: l.max_clip_distances,
                max_sample_mask_words: l.max_sample_mask_words,
                framebuffer_color_sample_counts: l.framebuffer_color_sample_counts,
                framebuffer_depth_sample_counts: l.framebuffer_depth_sample_counts,
                sampled_image_color_sample_counts: l.sampled_image_color_sample_counts,
                subgroup_size: p11.subgroup_size,
                subgroup_supported_stages: p11.subgroup_supported_stages,
                subgroup_supported_operations: p11.subgroup_supported_operations,
                subgroup_quad_operations_in_all_stages: b(p11.subgroup_quad_operations_in_all_stages),
                shader_float_controls: [0; 5], // read with the selected device's FloatFacts
                min_subgroup_size: p13.min_subgroup_size,
                max_subgroup_size: p13.max_subgroup_size,
                required_subgroup_size_stages: p13.required_subgroup_size_stages,
                fsr,
                max_discard_rectangles: if has("VK_EXT_discard_rectangles") { discard_p.max_discard_rectangles } else { 0 },
            };
            let shader_binary_uuid = has("VK_EXT_shader_object").then_some(object.shader_binary_uuid);
            let mesh = super::offer_mesh::MeshOffer::query(instance, pdev, &extensions, &p13, p11.subgroup_size, b(f13.subgroup_size_control));
            let layered_underlying_api = has("VK_MSFT_layered_driver").then_some(layered.underlying_api.as_raw());
            Report {
                name,
                api_version: props.api_version,
                device_type: props.device_type,
                graphics_compute_queue,
                extensions,
                features,
                limits,
                pipeline_cache_uuid: props.pipeline_cache_uuid,
                shader_binary_uuid,
                layered_underlying_api,
                mesh,
                fragment_shading_rates,
                discard_rectangles_spec_version,
            }
        }
    }
}

/// A SPIR-V module the device does not offer something for: a stable refusal `name` and what is missing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Missing {
    pub name: &'static str,
    pub what: &'static str,
}

impl Missing {
    pub const CAPABILITY: &'static str = "capability_not_offered";
    pub const SUBGROUP_OPERATION: &'static str = "subgroup_operation_not_offered";
    pub const SUBGROUP_STAGE: &'static str = "subgroup_stage_not_offered";
    const UNMODELLED: Self = Self { name: "spirv_capability_unmodelled", what: "OpCapability" };

    /// The same stable refusal name at translation, build and load. Only refusal paths acquire the lock.
    pub fn detail(self) -> &'static str {
        static NAMES: std::sync::Mutex<Vec<(Missing, &'static str)>> = std::sync::Mutex::new(Vec::new());
        let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&(_, text)) = names.iter().find(|(missing, _)| *missing == self) {
            return text;
        }
        let text: &'static str = Box::leak(format!("{}({})", self.name, self.what).into_boxed_str());
        names.push((self, text));
        text
    }
}

impl std::fmt::Display for Missing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({})", self.name, self.what)
    }
}

type Rule = (u32, &'static str, fn(&Report) -> bool);

/// The device fact each SPIR-V capability the engine's modules declare needs. Primary source: the Vulkan specification's
/// "Vulkan Environment for SPIR-V" appendix, Capabilities, whose table is generated from the `spirvcapabilities` entries of the
/// Vulkan registry (`vk.xml`; the table's rows read here are quoted below by their `enable` entries, checked against the registry
/// text, not a summary). The appendix says: "The application must not use any of these capabilities in SPIR-V passed to
/// vkCreateShaderModule unless one of the following conditions is met for the VkDevice specified in the device parameter of
/// vkCreateShaderModule: The corresponding field in the table is blank. Any corresponding Vulkan feature is enabled. Any
/// corresponding Vulkan extension is enabled. Any corresponding Vulkan property is supported. The corresponding core version is
/// supported (as returned by VkPhysicalDeviceProperties::apiVersion)." Each row below reads the feature the table names; the
/// rows (registry `enable` entries):
///
/// - ClipDistance: VkPhysicalDeviceFeatures::shaderClipDistance. Geometry: geometryShader. Int64: shaderInt64.
///   ImageGatherExtended: shaderImageGatherExtended. SampledCubeArray and ImageCubeArray: imageCubeArray.
///   StorageImageArrayDynamicIndexing: shaderStorageImageArrayDynamicIndexing (all VkPhysicalDeviceFeatures).
/// - Int8: VkPhysicalDeviceVulkan12Features::shaderInt8. StorageBuffer8BitAccess: storageBuffer8BitAccess.
///   RuntimeDescriptorArray: runtimeDescriptorArray. SampledImageArrayNonUniformIndexing,
///   StorageImageArrayNonUniformIndexing, UniformTexelBufferArrayNonUniformIndexing and
///   StorageTexelBufferArrayNonUniformIndexing: their shader...ArrayNonUniformIndexing features (all Vulkan12Features).
///   PhysicalStorageBufferAddresses: Vulkan12Features::bufferDeviceAddress.
/// - DrawParameters: VkPhysicalDeviceVulkan11Features::shaderDrawParameters.
/// - StorageImageReadWithoutFormat / StorageImageWriteWithoutFormat: VkPhysicalDeviceFeatures::
///   shaderStorageImageReadWithoutFormat / shaderStorageImageWriteWithoutFormat, or the core version VK_VERSION_1_3 (the table's
///   second entry; the use of the capability on a format is then bounded by that format's own features, checked where the image
///   is bound, never here).
/// - FragmentBarycentricKHR: VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR::fragmentShaderBarycentric (the extension
///   being listed is not enough: the feature must be on).
/// - StencilExportEXT: the extension VK_EXT_shader_stencil_export (no feature).
/// - SampleMaskPostDepthCoverage: the extension VK_EXT_post_depth_coverage (no feature).
/// - Sampled1D, Image1D, SampledBuffer, ImageBuffer, ImageQuery: the core version VK_VERSION_1_0.
///
/// Routes the table also lists and the report does not read stay refusals, never accepted: for DrawParameters the extension
/// VK_KHR_shader_draw_parameters; for StorageImage*WithoutFormat the extension VK_KHR_format_feature_flags2; for
/// PhysicalStorageBufferAddresses VkPhysicalDeviceBufferDeviceAddressFeaturesEXT::bufferDeviceAddress (VK_EXT_buffer_device_address);
/// for FragmentBarycentricKHR the NV feature struct (VK_NV_fragment_shader_barycentric). The device is created without them.
/// Likewise, VUID-VkShaderCreateInfoEXT-pCode-08740 requires that "one of the corresponding requirements must be satisfied".
/// https://docs.vulkan.org/spec/latest/appendices/spirvenv.html#spirvenv-capabilities-table
/// `StorageImageExtendedFormats` is core 1.0 at declaration. The format of the bound image still needs its own features.
/// The float modes here check the declaration's property alternatives. The execution-mode checks remain per width.
const RULES: &[Rule] = &[
    (C::SampleRateShading as u32, "SampleRateShading", |r| r.features.sample_rate_shading),
    (C::InterpolationFunction as u32, "InterpolationFunction", |r| r.features.sample_rate_shading),
    (C::ClipDistance as u32, "ClipDistance", |r| r.features.shader_clip_distance),
    (C::CullDistance as u32, "CullDistance", |r| r.features.shader_cull_distance),
    (C::Float16 as u32, "Float16", |r| r.features.shader_float16),
    (C::Float64 as u32, "Float64", |r| r.features.shader_float64),
    (C::Int16 as u32, "Int16", |r| r.features.shader_int16),
    (C::MultiViewport as u32, "MultiViewport", |r| r.features.multi_viewport),
    (C::ShaderViewportIndex as u32, "ShaderViewportIndex", |r| r.features.shader_output_viewport_index),
    (C::ShaderLayer as u32, "ShaderLayer", |r| r.features.shader_output_layer),
    (C::ShaderViewportIndexLayerEXT as u32, "ShaderViewportIndexLayerEXT", |r| has_ext(r, "VK_EXT_shader_viewport_index_layer")),
    // The mesh form of a geometry stage (`offer_mesh`, round covvgt3g): the capability needs the extension and its `meshShader` feature.
    (C::MeshShadingEXT as u32, "MeshShadingEXT", |r| r.mesh.extension && r.mesh.mesh_shader),
    (C::FragmentShaderPixelInterlockEXT as u32, "FragmentShaderPixelInterlockEXT", |r| r.features.fragment_shader_pixel_interlock && has_ext(r, "VK_EXT_fragment_shader_interlock")),
    (C::SparseResidency as u32, "SparseResidency", |r| r.features.shader_resource_residency),
    (C::MinLod as u32, "MinLod", |r| r.features.shader_resource_min_lod),
    (C::StorageImageMultisample as u32, "StorageImageMultisample", |r| r.features.shader_storage_image_multisample),
    (C::ImageMSArray as u32, "ImageMSArray", |r| r.features.shader_storage_image_multisample),
    (C::ShaderNonUniform as u32, "ShaderNonUniform", |r| api_at_least(r, 1, 2)),
    (C::DenormPreserve as u32, "DenormPreserve", |r| r.limits.shader_float_controls[1] != 0),
    (C::DenormFlushToZero as u32, "DenormFlushToZero", |r| r.limits.shader_float_controls[2] != 0),
    (C::SignedZeroInfNanPreserve as u32, "SignedZeroInfNanPreserve", |r| r.limits.shader_float_controls[0] != 0),
    (C::RoundingModeRTE as u32, "RoundingModeRTE", |r| r.limits.shader_float_controls[3] != 0),
    (C::RoundingModeRTZ as u32, "RoundingModeRTZ", |r| r.limits.shader_float_controls[4] != 0),
    (C::Geometry as u32, "Geometry", |r| r.features.geometry_shader),
    (C::Tessellation as u32, "Tessellation", |r| r.features.tessellation_shader),
    (C::DrawParameters as u32, "DrawParameters", |r| r.features.shader_draw_parameters),
    (C::Int64 as u32, "Int64", |r| r.features.shader_int64),
    (C::Int8 as u32, "Int8", |r| r.features.shader_int8),
    (C::StorageBuffer8BitAccess as u32, "StorageBuffer8BitAccess", |r| r.features.storage_buffer8_bit_access),
    (C::UniformAndStorageBuffer8BitAccess as u32, "UniformAndStorageBuffer8BitAccess", |r| r.features.uniform_and_storage_buffer8_bit_access),
    (C::ImageGatherExtended as u32, "ImageGatherExtended", |r| r.features.shader_image_gather_extended),
    (C::StorageImageReadWithoutFormat as u32, "StorageImageReadWithoutFormat", |r| r.features.shader_storage_image_read_without_format || api_at_least(r, 1, 3)),
    (C::StorageImageWriteWithoutFormat as u32, "StorageImageWriteWithoutFormat", |r| r.features.shader_storage_image_write_without_format || api_at_least(r, 1, 3)),
    (C::SampledCubeArray as u32, "SampledCubeArray", |r| r.features.image_cube_array),
    (C::ImageCubeArray as u32, "ImageCubeArray", |r| r.features.image_cube_array),
    (C::PhysicalStorageBufferAddresses as u32, "PhysicalStorageBufferAddresses", |r| r.features.buffer_device_address),
    (C::RuntimeDescriptorArray as u32, "RuntimeDescriptorArray", |r| r.features.runtime_descriptor_array),
    (C::SampledImageArrayNonUniformIndexing as u32, "SampledImageArrayNonUniformIndexing", |r| r.features.shader_sampled_image_array_non_uniform_indexing),
    (C::StorageImageArrayNonUniformIndexing as u32, "StorageImageArrayNonUniformIndexing", |r| r.features.shader_storage_image_array_non_uniform_indexing),
    (C::UniformTexelBufferArrayNonUniformIndexing as u32, "UniformTexelBufferArrayNonUniformIndexing", |r| r.features.shader_uniform_texel_buffer_array_non_uniform_indexing),
    (C::StorageTexelBufferArrayNonUniformIndexing as u32, "StorageTexelBufferArrayNonUniformIndexing", |r| r.features.shader_storage_texel_buffer_array_non_uniform_indexing),
    (C::StorageImageArrayDynamicIndexing as u32, "StorageImageArrayDynamicIndexing", |r| r.features.shader_storage_image_array_dynamic_indexing),
    (C::VulkanMemoryModel as u32, "VulkanMemoryModel", |r| r.features.vulkan_memory_model),
    (C::VulkanMemoryModelDeviceScope as u32, "VulkanMemoryModelDeviceScope", |r| r.features.vulkan_memory_model_device_scope),
    (C::StencilExportEXT as u32, "StencilExportEXT", |r| has_ext(r, "VK_EXT_shader_stencil_export")),
    (C::SampleMaskPostDepthCoverage as u32, "SampleMaskPostDepthCoverage", |r| has_ext(r, "VK_EXT_post_depth_coverage")),
    (C::FragmentBarycentricKHR as u32, "FragmentBarycentricKHR", |r| r.features.fragment_shader_barycentric && has_ext(r, "VK_KHR_fragment_shader_barycentric")),
];

/// Whether the device's `apiVersion` is `major.minor` or later ("The corresponding core version is supported (as returned by
/// VkPhysicalDeviceProperties::apiVersion)"; the variant and patch parts do not enter).
fn api_at_least(r: &Report, major: u32, minor: u32) -> bool {
    (vk::api_version_major(r.api_version), vk::api_version_minor(r.api_version)) >= (major, minor)
}

/// The subgroup operation each GroupNonUniform capability needs. Primary source: the same appendix table (registry `enable`
/// entries): GroupNonUniform, GroupNonUniformVote, GroupNonUniformBallot, GroupNonUniformArithmetic, GroupNonUniformShuffle,
/// GroupNonUniformShuffleRelative, GroupNonUniformClustered and GroupNonUniformQuad each need "VkPhysicalDeviceVulkan11Properties
/// subgroupSupportedOperations" to hold VK_SUBGROUP_FEATURE_BASIC_BIT, VOTE, BALLOT, ARITHMETIC, SHUFFLE, SHUFFLE_RELATIVE,
/// CLUSTERED and QUAD (the core version VK_VERSION_1_1). GroupNonUniformPartitionedEXT lists two routes: the feature
/// VkPhysicalDeviceShaderSubgroupPartitionedFeaturesEXT::shaderSubgroupPartitioned (VK_EXT_shader_subgroup_partitioned, not read:
/// a refusal) and subgroupSupportedOperations holding VK_SUBGROUP_FEATURE_PARTITIONED_BIT_NV (VK_NV_shader_subgroup_partitioned),
/// the one read here.
///
/// Where the operations may be used, from the specification's runtime SPIR-V valid usage: "Group operations with subgroup scope
/// must not be used if the shader stage is not in subgroupSupportedStages" (VUID-RuntimeSpirv-None-06343; the property: "a
/// bitfield of VkShaderStageFlagBits describing the shader stages that group operations with subgroup scope are supported in"),
/// and "If subgroupQuadOperationsInAllStages is VK_FALSE, then quad subgroup operations must not be used except for in fragment
/// and compute stages" (VUID-RuntimeSpirv-None-06342). The capability declared stands for the use of its operations: a module
/// that declares one is held to the stage rules of its entry point.
const SUBGROUP_RULES: &[(u32, &str, u32)] = &[
    (C::GroupNonUniform as u32, "GroupNonUniform", vk::SubgroupFeatureFlags::BASIC.as_raw()),
    (C::GroupNonUniformVote as u32, "GroupNonUniformVote", vk::SubgroupFeatureFlags::VOTE.as_raw()),
    (C::GroupNonUniformBallot as u32, "GroupNonUniformBallot", vk::SubgroupFeatureFlags::BALLOT.as_raw()),
    (C::GroupNonUniformArithmetic as u32, "GroupNonUniformArithmetic", vk::SubgroupFeatureFlags::ARITHMETIC.as_raw()),
    (C::GroupNonUniformShuffle as u32, "GroupNonUniformShuffle", vk::SubgroupFeatureFlags::SHUFFLE.as_raw()),
    (C::GroupNonUniformShuffleRelative as u32, "GroupNonUniformShuffleRelative", vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE.as_raw()),
    (C::GroupNonUniformClustered as u32, "GroupNonUniformClustered", vk::SubgroupFeatureFlags::CLUSTERED.as_raw()),
    (C::GroupNonUniformQuad as u32, "GroupNonUniformQuad", vk::SubgroupFeatureFlags::QUAD.as_raw()),
    (C::GroupNonUniformPartitionedEXT as u32, "GroupNonUniformPartitioned", SUBGROUP_PARTITIONED_NV),
];

/// The shader stage of a SPIR-V `OpEntryPoint` execution model (SPIR-V specification, Execution Model).
fn stage_of(model: u32) -> Option<vk::ShaderStageFlags> {
    use rspirv::spirv::ExecutionModel as M;
    Some(match model {
        m if m == M::Vertex as u32 => vk::ShaderStageFlags::VERTEX,
        m if m == M::TessellationControl as u32 => vk::ShaderStageFlags::TESSELLATION_CONTROL,
        m if m == M::TessellationEvaluation as u32 => vk::ShaderStageFlags::TESSELLATION_EVALUATION,
        m if m == M::Geometry as u32 => vk::ShaderStageFlags::GEOMETRY,
        m if m == M::Fragment as u32 => vk::ShaderStageFlags::FRAGMENT,
        m if m == M::GLCompute as u32 => vk::ShaderStageFlags::COMPUTE,
        m if m == M::MeshEXT as u32 => vk::ShaderStageFlags::MESH_EXT,
        _ => return None,
    })
}

/// What the device offers: a [`Report`] and the decisions read from it.
#[derive(Clone, Debug)]
pub struct Offer {
    pub report: Report,
}

/// The optional core features the device is created with where it offers them ([`Offer::optional_features`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptionalFeatures {
    pub shader_clip_distance: bool,
    pub depth_bounds: bool,
    pub alpha_to_one: bool,
    pub wide_lines: bool,
    pub shader_float16: bool,
}

/// The compute limits a program is held to: the engine's own (`ceiling`) or the device's, whichever is smaller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeLimits {
    pub invocations: u64,
    pub size: [u64; 3],
    pub shared_bytes: u64,
}

/// The bytes of an SGPR block window: `rdna::translate::SGPR_WINDOW_DWORDS` dwords (16384 = 64 KiB), the uniform buffer a batched
/// compute translation declares. A uniform descriptor range is limited by `maxUniformBufferRange` (minimum 16384 bytes).
pub const SGPR_WINDOW_BYTES: u64 = 4 * rdna::translate::SGPR_WINDOW_DWORDS as u64;

/// The refusal of a device whose `maxUniformBufferRange` is below [`SGPR_WINDOW_BYTES`] ([`Offer::sgpr_window_refusal`]).
pub const UNIFORM_RANGE_BELOW_SGPR_WINDOW: &str = "uniform_range_below_sgpr_window";

static OFFER: OnceLock<Offer> = OnceLock::new();
static SHADER_OFFER: OnceLock<Offer> = OnceLock::new();

/// The SPIR-V capability facts of the logical device.
pub fn shader_current() -> Option<&'static Offer> {
    SHADER_OFFER.get()
}

/// Apply the device-create choices that are narrower than the physical offer. The physical offer still serves
/// device selection and the existing state decisions.
pub(in crate::gpu) fn set_shader_offer(
    offer: &Offer, core: &vk::PhysicalDeviceFeatures, f12: &vk::PhysicalDeviceVulkan12Features<'_>,
    enabled_ext: impl Fn(&str) -> bool, float: &crate::gpu::spirv_code::FloatFacts,
) {
    let mut report = offer.report.clone();
    report.extensions.retain(|ext| enabled_ext(ext));
    let f = &mut report.features;
    f.maintenance8 &= report.extensions.contains("VK_KHR_maintenance8");
    f.shader_resource_residency = core.shader_resource_residency != 0;
    f.shader_resource_min_lod = core.shader_resource_min_lod != 0;
    f.shader_tessellation_and_geometry_point_size = core.shader_tessellation_and_geometry_point_size != 0;
    f.shader_output_layer = f12.shader_output_layer != 0;
    f.shader_output_viewport_index = f12.shader_output_viewport_index != 0;
    f.runtime_descriptor_array = f12.runtime_descriptor_array != 0;
    f.vulkan_memory_model = f12.vulkan_memory_model != 0;
    f.vulkan_memory_model_device_scope = f12.vulkan_memory_model_device_scope != 0;
    report.limits.shader_float_controls = [float.snz, float.preserve, float.flush, float.rte, float.rtz];
    let _ = SHADER_OFFER.set(Offer::from_report(report));
}

/// Records the device's offer (device creation; the first call wins).
pub fn set(offer: Offer) -> &'static Offer {
    let _ = OFFER.set(offer);
    OFFER.get().expect("set above")
}

/// The device's offer, once the device exists. None before it (unit tests that build no device: their callers keep the engine's own
/// ceilings and check nothing about a device).
pub fn current() -> Option<&'static Offer> {
    OFFER.get()
}

impl Offer {
    pub fn from_report(report: Report) -> Self {
        Self { report }
    }

    /// Whether the device reports fewer `maxPushDescriptors` than the 32 the limits table of VK_KHR_push_descriptor makes its minimum
    /// (`native_frame::setpool::PUSH_DESCRIPTORS_GUARANTEED`): a report the specification does not allow. Such a report offers no push
    /// layout (`native_frame::setpool::push_offered`): the device is created without the extension and takes the set layout. The
    /// store's push layout holds at most that many descriptors on every device, so no device value enters the layout decision itself.
    pub fn push_descriptors_below_guarantee(&self) -> bool {
        self.report.limits.max_push_descriptors < crate::gpu::native_frame::setpool::PUSH_DESCRIPTORS_GUARANTEED
    }

    /// The named stop of the compute path's SGPR ring on a device whose `maxUniformBufferRange` is below the ring's block window
    /// (`SGPR_WINDOW_BYTES`, the 64 KiB the translator's batched blocks are declared with): the window is never clipped to what the
    /// device can bind. None where the device's range holds the window. Decided once when the ring is made, not per dispatch.
    pub fn sgpr_window_refusal(&self) -> Option<&'static str> {
        self.sgpr_window_with(&mut rdna::seal::Evaluation::off())
    }

    #[inline(always)]
    pub(crate) fn sgpr_window_with<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) -> Option<&'static str> {
        let refusal = self.decide_sgpr_window(evaluation);
        rdna::consume_decision!(P, evaluation, "wifcomp.dispatch.sgpr_window.use", refusal)
    }

    #[inline(always)]
    fn decide_sgpr_window<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) -> Option<&'static str> {
        // VUID-VkWriteDescriptorSet-descriptorType-00332: "range must be less than
        // or equal to VkPhysicalDeviceLimits::maxUniformBufferRange".
        if u64::from(self.report.limits.max_uniform_buffer_range) < SGPR_WINDOW_BYTES {
            return rdna::decide!(P, evaluation, "wifcomp.dispatch.sgpr_window.too_small", Some(UNIFORM_RANGE_BELOW_SGPR_WINDOW));
        }
        rdna::decide!(P, evaluation, "wifcomp.dispatch.sgpr_window.fits", None)
    }

    /// What the engine cannot run without, by name; empty when the device offers all of it. Each name is a stop: the pick takes a
    /// device with none missing first, and a device chosen with something missing ends the start with these names (never the
    /// driver's own text). The items are the ones the engine enables or declares unconditionally: every translated module declares
    /// Int64, the storage image formats without a format, ImageGatherExtended and the cube array capabilities; the engine's kernels
    /// declare Int8 and 8-bit storage; the device is created with timeline semaphores, scalar block layout, the 1.3 features
    /// (dynamic rendering, synchronization2, maintenance4, pipeline creation cache control) and robust buffer access.
    pub fn lacks(&self) -> Vec<&'static str> {
        let r = &self.report;
        let f = &r.features;
        let mut out = Vec::new();
        if vk::api_version_major(r.api_version) == 1 && vk::api_version_minor(r.api_version) < 3 {
            out.push("Vulkan 1.3");
        }
        if !r.graphics_compute_queue {
            out.push("a graphics and compute queue");
        }
        for (name, ok) in [
            ("VK_KHR_swapchain", has_ext(r, "VK_KHR_swapchain")),
            // VK_KHR_push_descriptor is no stop: it is an offered-if-present extension (`native_frame::setpool::push_offered`, a mode
            // of the device's offer). A device without it, or reporting fewer `maxPushDescriptors` than the extension's own limits
            // table allows, is created without it and every program takes an ordinary set layout.
            ("timelineSemaphore", f.timeline_semaphore),
            ("scalarBlockLayout", f.scalar_block_layout),
            ("shaderInt8", f.shader_int8),
            ("storageBuffer8BitAccess", f.storage_buffer8_bit_access),
            ("uniformAndStorageBuffer8BitAccess", f.uniform_and_storage_buffer8_bit_access),
            ("dynamicRendering", f.dynamic_rendering),
            ("synchronization2", f.synchronization2),
            ("maintenance4", f.maintenance4),
            ("pipelineCreationCacheControl", f.pipeline_creation_cache_control),
            ("robustBufferAccess", f.robust_buffer_access),
            ("shaderInt64", f.shader_int64),
            ("shaderImageGatherExtended", f.shader_image_gather_extended),
            ("shaderStorageImageReadWithoutFormat", f.shader_storage_image_read_without_format),
            ("shaderStorageImageWriteWithoutFormat", f.shader_storage_image_write_without_format),
            ("imageCubeArray", f.image_cube_array),
            // The bindless form's fixed push range (`native_frame::bindless::PUSH_BYTES`); Vulkan guarantees 128.
            ("maxPushConstantsSize of 48 bytes", r.limits.max_push_constants_size >= 48),
        ] {
            if !ok {
                out.push(name);
            }
        }
        out
    }

    /// What the instance must offer (the surface extensions the window needs), by name, from the instance's extension names.
    pub fn instance_lacks<'a>(names: impl IntoIterator<Item = &'a str>) -> Vec<&'static str> {
        let have: BTreeSet<&str> = names.into_iter().collect();
        ["VK_KHR_surface", "VK_KHR_win32_surface"].into_iter().filter(|n| !have.contains(n)).collect()
    }

    /// What a swapchain for the frame blit needs and the surface or its format does not offer, by name: the swapchain images are
    /// blitted into (`TRANSFER_DST`) and drawn on (`COLOR_ATTACHMENT`), so the surface's `supportedUsageFlags` must hold both;
    /// the composite alpha is OPAQUE, so `supportedCompositeAlpha` must hold it; the blit's destination format must have
    /// `BLIT_DST` in its optimal tiling features. FIFO is not asked about. Primary source, Vulkan specification, Window System
    /// Integration, VkPresentModeKHR: "VK_PRESENT_MODE_FIFO_KHR specifies that the presentation engine waits for the next
    /// vertical blanking period to update the current image ... This is the only value of presentMode that is required to be
    /// supported." The usage and alpha tests read the surface's own capabilities, which hold for the mode the swapchain is made
    /// with (VkSurfaceCapabilitiesKHR::supportedUsageFlags: "a bitmask of VkImageUsageFlagBits representing the ways the
    /// application can use the presentable images of a swapchain created with VkPresentModeKHR set to
    /// VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_FIFO_KHR or VK_PRESENT_MODE_FIFO_RELAXED_KHR
    /// for the surface on the specified device. VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT must be included in the set"), so the mode
    /// the swapchain takes (immediate or mailbox where listed, else FIFO) needs no second test.
    pub fn surface_lacks(usage: vk::ImageUsageFlags, composite: vk::CompositeAlphaFlagsKHR, format_features: vk::FormatFeatureFlags) -> Vec<&'static str> {
        [
            ("swapchain image usage TRANSFER_DST", usage.contains(vk::ImageUsageFlags::TRANSFER_DST)),
            ("swapchain image usage COLOR_ATTACHMENT", usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)),
            ("composite alpha OPAQUE", composite.contains(vk::CompositeAlphaFlagsKHR::OPAQUE)),
            ("BLIT_DST on the swapchain format", format_features.contains(vk::FormatFeatureFlags::BLIT_DST)),
        ]
        .into_iter()
        .filter(|(_, ok)| !ok)
        .map(|(n, _)| n)
        .collect()
    }

    /// Whether a format's optimal tiling features let a colour attachment of it blend (`COLOR_ATTACHMENT_BLEND`): blending is only
    /// defined for the formats whose features say so (Vulkan, Fragment Operations, Blending).
    pub fn blend_offered(features: vk::FormatFeatureFlags) -> bool {
        features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND)
    }

    /// The refusal of an image of a format whose optimal tiling `features` do not hold a usage it is asked for: `SAMPLED` needs
    /// `SAMPLED_IMAGE`, `STORAGE` needs `STORAGE_IMAGE`, `COLOR_ATTACHMENT` needs `COLOR_ATTACHMENT`, `DEPTH_STENCIL_ATTACHMENT`
    /// needs `DEPTH_STENCIL_ATTACHMENT` (Vulkan, valid usage of `VkImageCreateInfo::usage`).
    pub fn image_usage_refusal(usage: vk::ImageUsageFlags, features: vk::FormatFeatureFlags) -> Option<&'static str> {
        use vk::FormatFeatureFlags as F;
        use vk::ImageUsageFlags as U;
        [(U::SAMPLED, F::SAMPLED_IMAGE), (U::STORAGE, F::STORAGE_IMAGE), (U::COLOR_ATTACHMENT, F::COLOR_ATTACHMENT), (U::DEPTH_STENCIL_ATTACHMENT, F::DEPTH_STENCIL_ATTACHMENT)]
            .into_iter()
            .any(|(u, f)| usage.contains(u) && !features.contains(f))
            .then_some("image_format_usage_not_offered")
    }

    /// What the native shader-object device (`direct`) needs and the device does not offer: the commands it records on every draw
    /// need the extended dynamic state bits and the vertex input state. None missing: the native device may be made. Some missing:
    /// the native device is off by these names (the old path stays).
    pub fn direct_missing(&self) -> Vec<&'static str> {
        let f = &self.report.features;
        [
            ("shaderObject", f.shader_object),
            ("extendedDynamicState", f.extended_dynamic_state),
            ("extendedDynamicState2", f.extended_dynamic_state2),
            ("extendedDynamicState3PolygonMode", f.eds3_polygon_mode),
            ("extendedDynamicState3RasterizationSamples", f.eds3_rasterization_samples),
            ("extendedDynamicState3SampleMask", f.eds3_sample_mask),
            ("extendedDynamicState3AlphaToCoverageEnable", f.eds3_alpha_to_coverage_enable),
            ("extendedDynamicState3ColorBlendEnable", f.eds3_color_blend_enable),
            ("extendedDynamicState3ColorBlendEquation", f.eds3_color_blend_equation),
            ("extendedDynamicState3ColorWriteMask", f.eds3_color_write_mask),
            ("vertexInputDynamicState", f.vertex_input_dynamic_state),
        ]
        .into_iter()
        .filter(|(_, ok)| !ok)
        .map(|(n, _)| n)
        .collect()
    }

    /// Whether the device reports itself as a layer over another API (VK_MSFT_layered_driver, `underlyingAPI` not NONE).
    pub fn layered(&self) -> bool {
        self.report.layered_underlying_api.is_some_and(|api| api != 0)
    }

    /// The pick's rank by kind: discrete, integrated, virtual, anything else (Vulkan's `VkPhysicalDeviceType`).
    pub fn kind_rank(&self) -> i32 {
        match self.report.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 3,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 1,
            _ => 0,
        }
    }

    /// What a stored cache or binary is valid for: the device's pipeline cache UUID and shader binary UUID (Vulkan's own validity
    /// rule for them), never its name or driver version.
    pub fn cache_identity(&self) -> String {
        let hex = |u: &[u8; 16]| u.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let sb = self.report.shader_binary_uuid.as_ref().map_or_else(|| "none".to_string(), hex);
        format!("pipelineCacheUUID {} shaderBinaryUUID {sb}", hex(&self.report.pipeline_cache_uuid))
    }

    /// The compute limits a program is held to: `ceiling_invocations` and `ceiling_shared_bytes` are the engine's own, the device
    /// can only lower them (`maxComputeWorkGroupInvocations`, `maxComputeWorkGroupSize`, `maxComputeSharedMemorySize`).
    pub fn compute_limits(&self, ceiling_invocations: u64, ceiling_shared_bytes: u64) -> ComputeLimits {
        let l = &self.report.limits;
        ComputeLimits {
            invocations: ceiling_invocations.min(u64::from(l.max_compute_work_group_invocations)),
            size: l.max_compute_work_group_size.map(u64::from),
            shared_bytes: ceiling_shared_bytes.min(u64::from(l.max_compute_shared_memory_size)),
        }
    }

    /// Whether a compute workgroup of `local` invocations and `shared_bytes` of workgroup memory is within the device's limits
    /// (`ceiling_*` as in [`Offer::compute_limits`]): the invocation total, each dimension, and the memory.
    pub fn workgroup_fits(&self, local: [u32; 3], ceiling_invocations: u64, shared_bytes: u64, ceiling_shared_bytes: u64) -> Result<(), &'static str> {
        let lim = self.compute_limits(ceiling_invocations, ceiling_shared_bytes);
        let total = u64::from(local[0]) * u64::from(local[1]) * u64::from(local[2]);
        if total == 0 || total > lim.invocations || local.iter().zip(lim.size).any(|(&n, max)| u64::from(n) > max) {
            return Err("workgroup_over_limit");
        }
        if shared_bytes > lim.shared_bytes {
            return Err("lds_over_limit");
        }
        Ok(())
    }

    /// Native store compatibility uses every capability rule and its subgroup permissions.
    pub(in crate::gpu) fn shader_capability_key(&self) -> (u64, u32, u32, bool) {
        let r = &self.report;
        let caps = RULES.iter().enumerate().fold(0u64, |bits, (i, (_, _, offered))| {
            bits | (u64::from(offered(r)) << i)
        });
        let l = &r.limits;
        (caps, self.subgroup_operations(), l.subgroup_supported_stages.as_raw(), l.subgroup_quad_operations_in_all_stages)
    }

    fn subgroup_operations(&self) -> u32 {
        let r = &self.report;
        let ops = r.limits.subgroup_supported_operations.as_raw();
        if has_ext(r, "VK_NV_shader_subgroup_partitioned") { ops } else { ops & !SUBGROUP_PARTITIONED_NV }
    }

    /// The first missing capability in the module's declaration order. The store checks byte streams using
    /// the same parser.
    pub fn module_missing(&self, words: &[u32]) -> Option<Missing> {
        self.module_missing_words(words.len(), |i| words[i])
    }

    pub fn module_missing_bytes(&self, bytes: &[u8]) -> Option<Missing> {
        self.module_missing_words(bytes.len() / 4, |i| {
            let start = i * 4;
            u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap())
        })
    }

    fn module_missing_words(&self, len: usize, at: impl Fn(usize) -> u32) -> Option<Missing> {
        use rspirv::spirv::Op;
        if len < 5 || at(0) != 0x0723_0203 {
            return None;
        }
        // OpCapability instructions lead the module, followed by extensions, memory model and all entry points.
        let mut end = 5;
        while end + 1 < len && at(end) == ((2 << 16) | Op::Capability as u32) {
            end += 2;
        }
        let mut stages = vk::ShaderStageFlags::empty();
        let mut unknown_stage = false;
        let mut entry_points = false;
        let mut i = end;
        while i < len {
            let (wc, op) = ((at(i) >> 16) as usize, at(i) & 0xffff);
            if wc == 0 || wc > len - i { break; }
            if op == Op::EntryPoint as u32 && wc >= 2 {
                entry_points = true;
                match stage_of(at(i + 1)) {
                    Some(stage) => stages |= stage,
                    None => unknown_stage = true,
                }
            } else if entry_points {
                break;
            }
            i += wc;
        }
        let r = &self.report;
        for i in (6..end).step_by(2) {
            let cap = at(i);
            if let Some((_, what, ok)) = RULES.iter().find(|(c, _, _)| *c == cap) {
                if !ok(r) {
                    return Some(Missing { name: Missing::CAPABILITY, what });
                }
            } else if let Some((_, what, bit)) = SUBGROUP_RULES.iter().find(|(c, _, _)| *c == cap) {
                if self.subgroup_operations() & bit == 0 {
                    return Some(Missing { name: Missing::SUBGROUP_OPERATION, what });
                }
                if unknown_stage || !r.limits.subgroup_supported_stages.contains(stages) {
                    return Some(Missing { name: Missing::SUBGROUP_STAGE, what });
                }
                // Quad operations: fragment and compute only, unless the device says all stages (VUID-RuntimeSpirv-None-06342).
                if cap == C::GroupNonUniformQuad as u32
                    && !r.limits.subgroup_quad_operations_in_all_stages
                    && !(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE).contains(stages)
                {
                    return Some(Missing { name: Missing::SUBGROUP_STAGE, what });
                }
            } else if !matches!(C::from_u32(cap), Some(
                C::Matrix | C::Shader | C::InputAttachment | C::Sampled1D | C::Image1D | C::SampledBuffer
                | C::ImageBuffer | C::ImageQuery | C::DerivativeControl | C::StorageImageExtendedFormats
            )) {
                return Some(Missing::UNMODELLED);
            }
        }
        None
    }

    /// The core features the device is created with beyond the required ones, each only where the device offers it
    /// (`VkPhysicalDeviceFeatures`: `shaderClipDistance` for the vertex stage's two Z clip planes, `depthBounds`, `alphaToOne`,
    /// `wideLines` for the states the native device records, `shaderFloat16` for what the upscalers ask for).
    /// Whether the device offers `shaderTessellationAndGeometryPointSize` (Vulkan: "specifies whether the PointSize built-in decoration is
    /// available in tessellation control, tessellation evaluation, and geometry shaders"): the rect geometry stage reads the vertex stage's
    /// `PointSize` as its carrier of the layer and viewport index when no varying location is free (`rectgs::RectPass::choose`). `None` offer
    /// (no report yet, the tests): not offered.
    pub fn geometry_point_size(&self) -> bool {
        self.report.features.shader_tessellation_and_geometry_point_size
    }

    pub fn optional_features(&self) -> OptionalFeatures {
        let f = &self.report.features;
        OptionalFeatures { shader_clip_distance: f.shader_clip_distance, depth_bounds: f.depth_bounds, alpha_to_one: f.alpha_to_one, wide_lines: f.wide_lines, shader_float16: f.shader_float16 }
    }

    /// Without `independentBlend` every colour attachment's blend state is the same (Vulkan, valid usage of the colour blend state):
    /// the refusal when the attachments' states differ (`differ`) and the device does not offer it.
    pub fn blend_state_refusal(&self, differ: bool) -> Option<&'static str> {
        (differ && !self.report.features.independent_blend).then_some("independent_blend_not_offered")
    }

    /// A vertex or pixel stage that writes a buffer or an image needs `vertexPipelineStoresAndAtomics` or `fragmentStoresAndAtomics`
    /// (Vulkan valid usage of stores in those stages); the refusal's name, or None. Once per translation.
    pub fn stage_stores_refusal(&self, vertex: bool, fragment: bool, writes: bool) -> Option<&'static str> {
        let f = &self.report.features;
        ((vertex && writes && !f.vertex_pipeline_stores_and_atomics) || (fragment && writes && !f.fragment_stores_and_atomics)).then_some("stage_stores_not_offered")
    }

    /// A viewport (`x`, `y`, `width`, `height`) the device cannot take, by Vulkan's valid usage of `vkCmdSetViewport`: the size
    /// within `maxViewportDimensions`, the corners within `viewportBoundsRange`. Called for every draw: a few compares.
    pub fn viewport_refusal(&self, vp: [f32; 4]) -> Option<&'static str> {
        let l = &self.report.limits;
        let [x, y, w, h] = vp;
        let (lo, hi) = (l.viewport_bounds_range[0], l.viewport_bounds_range[1]);
        // (A negative height flips the viewport, VK_KHR_maintenance1: its extent is the absolute value.)
        if w > l.max_viewport_dimensions[0] as f32 || h.abs() > l.max_viewport_dimensions[1] as f32 || x < lo || x + w > hi || y.min(y + h) < lo || y.max(y + h) > hi {
            return Some("viewport_over_limit");
        }
        None
    }

    /// Whether the device offers `samples` (one power of two) for a colour or a depth attachment
    /// (`framebufferColorSampleCounts`, `framebufferDepthSampleCounts`). Called for every draw: two bit tests.
    pub fn sample_count_offered(&self, samples: vk::SampleCountFlags) -> bool {
        let l = &self.report.limits;
        (l.framebuffer_color_sample_counts | l.framebuffer_depth_sample_counts).contains(samples)
    }

    /// Whether the device creates an image of `extent`/`layers` for `dim`: the dimension limits (`maxImageDimension2D`, `3D`, `Cube`,
    /// `maxImageArrayLayers`). `cube` is a cube-compatible 2D image.
    pub fn image_extent_fits(&self, dim: vk::ImageType, cube: bool, extent: [u32; 3], layers: u32) -> bool {
        self.check_image_extent(dim, cube, extent, layers).passed()
    }

    pub(crate) fn check_image_extent(&self, dim: vk::ImageType, cube: bool, extent: [u32; 3], layers: u32) -> ImageExtentCheck {
        let l = &self.report.limits;
        if layers > l.max_image_array_layers {
            return ImageExtentCheck(false);
        }
        ImageExtentCheck(match dim {
            vk::ImageType::TYPE_3D => extent.iter().all(|&e| e <= l.max_image_dimension_3d),
            vk::ImageType::TYPE_2D => {
                let max = if cube { l.max_image_dimension_cube } else { l.max_image_dimension_2d };
                extent[0] <= max && extent[1] <= max
            }
            _ => extent[0] <= l.max_image_dimension_2d,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ImageExtentCheck(bool);

impl ImageExtentCheck {
    pub(crate) fn passed(self) -> bool { self.0 }
}

/// The device pick's decision: the index into the list the "Vulkan devices:" line prints, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picked {
    pub index: usize,
    pub why: String,
}

/// Picks a device from the offers of every device Vulkan lists (in its order). `explicit` is an index into that same list
/// (`DS_VK_DEVICE=<index>`): taken when it names a device with a graphics and compute queue, whatever else it lacks (the start then
/// stops by name, [`Offer::lacks`]); an index outside the list or without the queue falls to the rule, and says so.
/// The rule: among the devices that lack nothing, a device that is not layered ([`Offer::layered`]) before a layered one, then
/// discrete, integrated, virtual, other (`VkPhysicalDeviceType`); among equals the last discrete one, else the first. None
/// complete: the last discrete one with a graphics and compute queue, else the first with one (the start then stops by name).
/// Err: no device has the queue.
pub fn pick(offers: &[Offer], explicit: Option<usize>) -> Result<Picked, String> {
    let mut note = String::new();
    if let Some(i) = explicit {
        match offers.get(i) {
            Some(o) if o.report.graphics_compute_queue => return Ok(Picked { index: i, why: format!("DS_VK_DEVICE={i}") }),
            Some(_) => note = format!("DS_VK_DEVICE={i} has no graphics and compute queue; "),
            None => note = format!("DS_VK_DEVICE={i} is not one of the {} listed devices; ", offers.len()),
        }
    }
    let mut best: Option<(usize, i32)> = None;
    let mut fallback: Option<usize> = None;
    for (i, o) in offers.iter().enumerate() {
        if !o.report.graphics_compute_queue {
            continue;
        }
        let discrete = o.report.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
        if fallback.is_none() || discrete {
            fallback = Some(i);
        }
        if o.lacks().is_empty() {
            let rank = if o.layered() { 0 } else { 10 } + o.kind_rank();
            if best.is_none_or(|(_, b)| rank > b || (rank == b && discrete)) {
                best = Some((i, rank));
            }
        }
    }
    match (best, fallback) {
        (Some((index, rank)), _) => Ok(Picked { index, why: format!("{note}the rule: rank {rank} (not layered {}, kind {})", !offers[index].layered(), offers[index].kind_rank()) }),
        (None, Some(index)) => Ok(Picked { index, why: format!("{note}no device lacks nothing: the last discrete one, else the first") }),
        (None, None) => Err("no Vulkan device with graphics+compute".into()),
    }
}

#[cfg(test)]
#[path = "offer_tests.rs"]
mod offer_tests;
