//! Tests of `offer.rs` on made-up device reports: one that offers everything, one that offers nothing, and the two devices of the
//! reference machine's Vulkan report (values copied as numbers: the first device (an NVIDIA discrete GPU) and the second (an AMD
//! integrated GPU); nothing here reads a name, vendor or driver).

use super::*;
use rspirv::spirv::{Capability as C, ExecutionModel as M};

fn uuid(s: &str) -> [u8; 16] {
    let h: Vec<u8> = s.replace('-', "").as_bytes().chunks(2).map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap()).collect();
    h.try_into().unwrap()
}

/// A module of `caps` with one entry point of `model` (the header the check reads).
fn module(caps: &[C], model: M) -> Vec<u32> {
    let mut w = vec![0x0723_0203, 0x0001_0300, 0, 16, 0];
    for &c in caps {
        w.extend([(2 << 16) | 17, c as u32]);
    }
    w.extend([(3 << 16) | 14, 0, 1]);
    w.extend([(5 << 16) | 15, model as u32, 1, 0x6e69_616d, 0]);
    // A later capability-looking word after the entry point is data, not a declaration.
    w.extend([(2 << 16) | 17, C::Float64 as u32]);
    w
}

const SUBGROUP_ALL: &[(vk::SubgroupFeatureFlags, C)] = &[
    (vk::SubgroupFeatureFlags::BASIC, C::GroupNonUniform),
    (vk::SubgroupFeatureFlags::VOTE, C::GroupNonUniformVote),
    (vk::SubgroupFeatureFlags::BALLOT, C::GroupNonUniformBallot),
    (vk::SubgroupFeatureFlags::ARITHMETIC, C::GroupNonUniformArithmetic),
    (vk::SubgroupFeatureFlags::SHUFFLE, C::GroupNonUniformShuffle),
    (vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE, C::GroupNonUniformShuffleRelative),
    (vk::SubgroupFeatureFlags::CLUSTERED, C::GroupNonUniformClustered),
    (vk::SubgroupFeatureFlags::QUAD, C::GroupNonUniformQuad),
];

const STAGES6: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::VERTEX.as_raw()
        | vk::ShaderStageFlags::TESSELLATION_CONTROL.as_raw()
        | vk::ShaderStageFlags::TESSELLATION_EVALUATION.as_raw()
        | vk::ShaderStageFlags::GEOMETRY.as_raw()
        | vk::ShaderStageFlags::FRAGMENT.as_raw()
        | vk::ShaderStageFlags::COMPUTE.as_raw(),
);

fn ops8() -> vk::SubgroupFeatureFlags {
    SUBGROUP_ALL.iter().fold(vk::SubgroupFeatureFlags::empty(), |a, (f, _)| a | *f)
}

/// The first device of the reference machine's report (discrete): every feature the engine reads is offered; no
/// VK_EXT_shader_stencil_export; subgroups of 32 with the partitioned operations.
fn device_a() -> Report {
    let mut r = Report::everything();
    r.name = "first".into();
    r.api_version = vk::make_api_version(0, 1, 4, 357);
    r.device_type = vk::PhysicalDeviceType::DISCRETE_GPU;
    r.extensions.remove("VK_EXT_shader_stencil_export");
    r.pipeline_cache_uuid = uuid("234d00ca-f7fd-8b6c-ea9f-3748a65de4d2");
    r.shader_binary_uuid = Some(uuid("234d00ca-f7fd-8b6c-ea9f-3748a65de4d2"));
    let l = &mut r.limits;
    l.max_image_dimension_2d = 32768;
    l.max_image_dimension_3d = 16384;
    l.max_image_dimension_cube = 32768;
    l.max_image_array_layers = 2048;
    l.max_push_constants_size = 256;
    l.max_compute_shared_memory_size = 49152;
    l.max_compute_work_group_invocations = 1024;
    l.max_compute_work_group_size = [1024, 1024, 64];
    l.max_viewport_dimensions = [32768, 32768];
    l.viewport_bounds_range = [-65536.0, 65536.0];
    l.max_clip_distances = 8;
    l.subgroup_size = 32;
    l.subgroup_supported_stages = STAGES6;
    l.subgroup_supported_operations = ops8() | vk::SubgroupFeatureFlags::from_raw(0x100);
    l.min_subgroup_size = 32;
    l.max_subgroup_size = 32;
    l.required_subgroup_size_stages = STAGES6;
    r
}

/// The second device (integrated): alphaToOne not offered, VK_EXT_shader_stencil_export offered, no partitioned operations,
/// 64-lane subgroups of 32 to 64 where only compute can require a size, smaller limits.
fn device_b() -> Report {
    let mut r = Report::everything();
    r.name = "second".into();
    r.api_version = vk::make_api_version(0, 1, 4, 315);
    r.device_type = vk::PhysicalDeviceType::INTEGRATED_GPU;
    r.extensions.insert("VK_EXT_shader_stencil_export".into());
    r.extensions.remove("VK_NV_shader_subgroup_partitioned");
    r.features.alpha_to_one = false;
    r.pipeline_cache_uuid = uuid("ccc2cf55-95d7-53d6-8e09-7f2ef91e59b6");
    r.shader_binary_uuid = Some(uuid("ccc2cf55-95d7-53d6-8e09-7f2ef91e59b6"));
    let l = &mut r.limits;
    l.max_image_dimension_2d = 16384;
    l.max_image_dimension_3d = 8192;
    l.max_image_dimension_cube = 16384;
    l.max_image_array_layers = 8192;
    l.max_push_constants_size = 256;
    l.max_compute_shared_memory_size = 32768;
    l.max_compute_work_group_invocations = 1024;
    l.max_compute_work_group_size = [1024, 1024, 1024];
    l.max_viewport_dimensions = [16384, 16384];
    l.viewport_bounds_range = [-32768.0, 32767.0];
    l.max_clip_distances = 8;
    l.subgroup_size = 64;
    l.subgroup_supported_stages = STAGES6;
    l.subgroup_supported_operations = ops8();
    l.min_subgroup_size = 32;
    l.max_subgroup_size = 64;
    l.required_subgroup_size_stages = vk::ShaderStageFlags::COMPUTE;
    r
}

fn offer(r: Report) -> Offer {
    Offer::from_report(r)
}

#[test]
fn offers_everything_lacks_nothing() {
    let o = offer(Report::everything());
    assert!(o.lacks().is_empty());
    assert!(o.direct_missing().is_empty());
    assert_eq!(o.module_missing(&module(&[C::Shader, C::ClipDistance, C::Geometry, C::DrawParameters, C::Int64, C::StencilExportEXT], M::Vertex)), None);
    for (_, cap) in SUBGROUP_ALL {
        assert_eq!(o.module_missing(&module(&[C::Shader, *cap], M::GLCompute)), None, "{cap:?}");
    }
}

#[test]
fn offers_nothing_names_every_stop() {
    let o = offer(Report::nothing());
    let lacks = o.lacks();
    for name in ["Vulkan 1.3", "VK_KHR_swapchain", "timelineSemaphore", "scalarBlockLayout", "shaderInt8", "dynamicRendering", "robustBufferAccess", "shaderInt64", "imageCubeArray"] {
        assert!(lacks.contains(&name), "{name} in {lacks:?}");
    }
    // The smallest limit Vulkan guarantees for push constants (128) holds the bindless range: not a stop.
    assert!(!lacks.contains(&"maxPushConstantsSize of 48 bytes"));
    assert_eq!(o.direct_missing().len(), 11);
    assert!(o.direct_missing().contains(&"extendedDynamicState3ColorBlendEquation"));
    assert_eq!(Offer::instance_lacks(["VK_KHR_surface"]), vec!["VK_KHR_win32_surface"]);
    assert_eq!(Offer::instance_lacks(["VK_KHR_surface", "VK_KHR_win32_surface"]), Vec::<&str>::new());
    assert_eq!(Offer::instance_lacks([]), vec!["VK_KHR_surface", "VK_KHR_win32_surface"]);
    // A device that cannot hold the fixed push range is a stop with its own name.
    let mut small = Report::everything();
    small.limits.max_push_constants_size = 32;
    assert_eq!(offer(small).lacks(), vec!["maxPushConstantsSize of 48 bytes"]);
}

/// dev-0057: ClipDistance is declared by the vertex stage's one form; the device must offer shaderClipDistance.
#[test]
fn clip_distance_is_refused_by_name_where_not_offered() {
    let vertex = module(&[C::Shader, C::ClipDistance], M::Vertex);
    assert_eq!(offer(device_a()).module_missing(&vertex), None);
    assert_eq!(offer(device_b()).module_missing(&vertex), None);
    let mut r = device_a();
    r.features.shader_clip_distance = false;
    assert_eq!(offer(r).module_missing(&vertex), Some(Missing { name: "capability_not_offered", what: "ClipDistance" }));
    assert_eq!(offer(Report::nothing()).module_missing(&vertex), Some(Missing { name: "capability_not_offered", what: "ClipDistance" }));
}

/// dev-0049: subgroup operations are read from supportedOperations and supportedStages.
#[test]
fn subgroup_operations_and_stages_are_read_from_the_report() {
    let ballot_fragment = module(&[C::Shader, C::GroupNonUniform, C::GroupNonUniformBallot], M::Fragment);
    assert_eq!(offer(device_a()).module_missing(&ballot_fragment), None);
    // No ballot offered: refused by the operation.
    let mut r = device_a();
    r.limits.subgroup_supported_operations = vk::SubgroupFeatureFlags::BASIC;
    assert_eq!(offer(r).module_missing(&ballot_fragment), Some(Missing { name: "subgroup_operation_not_offered", what: "GroupNonUniformBallot" }));
    // Offered in compute only: a fragment module is refused by the stage, a compute module runs.
    let mut r = device_a();
    r.limits.subgroup_supported_stages = vk::ShaderStageFlags::COMPUTE;
    let o = offer(r);
    assert_eq!(o.module_missing(&ballot_fragment), Some(Missing { name: "subgroup_stage_not_offered", what: "GroupNonUniform" }));
    assert_eq!(o.module_missing(&module(&[C::Shader, C::GroupNonUniform, C::GroupNonUniformBallot], M::GLCompute)), None);
    // A module without a subgroup operation is not asked about stages.
    assert_eq!(o.module_missing(&module(&[C::Shader], M::Fragment)), None);
    // The partitioned operations: the first device offers them, the second does not.
    let partitioned = module(&[C::Shader, C::GroupNonUniform, C::GroupNonUniformPartitionedEXT], M::GLCompute);
    assert_eq!(offer(device_a()).module_missing(&partitioned), None);
    assert_eq!(offer(device_b()).module_missing(&partitioned), Some(Missing { name: "subgroup_operation_not_offered", what: "GroupNonUniformPartitioned" }));
    // Nothing offered: the first operation the module declares.
    assert_eq!(
        offer(Report::nothing()).module_missing(&module(&[C::Shader, C::GroupNonUniform], M::GLCompute)),
        Some(Missing { name: "subgroup_operation_not_offered", what: "GroupNonUniform" })
    );
}

/// The made-up report of each real device, one assertion each of what differs between them.
#[test]
fn the_two_reference_devices_differ_where_their_reports_do() {
    let (a, b) = (offer(device_a()), offer(device_b()));
    assert!(a.lacks().is_empty() && b.lacks().is_empty());
    assert!(a.direct_missing().is_empty() && b.direct_missing().is_empty());
    let stencil = module(&[C::Shader, C::StencilExportEXT], M::Fragment);
    assert_eq!(a.module_missing(&stencil), Some(Missing { name: "capability_not_offered", what: "StencilExportEXT" }));
    assert_eq!(b.module_missing(&stencil), None);
    assert!(a.report.features.alpha_to_one && !b.report.features.alpha_to_one);
    assert_ne!(a.cache_identity(), b.cache_identity());
    // The report's subgroup numbers as the Vulkan report gives them.
    assert_eq!((a.report.limits.subgroup_size, b.report.limits.subgroup_size), (32, 64));
    assert_eq!(b.report.limits.required_subgroup_size_stages, vk::ShaderStageFlags::COMPUTE);
}

/// dev-0107: the compute limits are the device's, below the engine's own ceilings.
#[test]
fn compute_limits_are_the_devices() {
    const CEIL_INV: u64 = 1024;
    const CEIL_SHARED: u64 = 12_288 * 4;
    let (a, b, none) = (offer(device_a()), offer(device_b()), offer(Report::nothing()));
    // Fits on both devices.
    assert_eq!(a.workgroup_fits([1024, 1, 1], CEIL_INV, 48 * 1024, CEIL_SHARED), Ok(()));
    assert_eq!(a.workgroup_fits([8, 8, 8], CEIL_INV, 0, CEIL_SHARED), Ok(()));
    // More invocations than 1024.
    assert_eq!(a.workgroup_fits([64, 16, 2], CEIL_INV, 0, CEIL_SHARED), Err("workgroup_over_limit"));
    // One dimension over the device's own (the first device's z is 64).
    assert_eq!(a.workgroup_fits([1, 1, 65], CEIL_INV, 0, CEIL_SHARED), Err("workgroup_over_limit"));
    assert_eq!(b.workgroup_fits([1, 1, 65], CEIL_INV, 0, CEIL_SHARED), Ok(()));
    // Zero threads.
    assert_eq!(a.workgroup_fits([0, 1, 1], CEIL_INV, 0, CEIL_SHARED), Err("workgroup_over_limit"));
    // Workgroup memory: the second device's 32768 bytes is below the engine's 49152.
    assert_eq!(a.workgroup_fits([64, 1, 1], CEIL_INV, 49152, CEIL_SHARED), Ok(()));
    assert_eq!(b.workgroup_fits([64, 1, 1], CEIL_INV, 49152, CEIL_SHARED), Err("lds_over_limit"));
    assert_eq!(b.workgroup_fits([64, 1, 1], CEIL_INV, 32768, CEIL_SHARED), Ok(()));
    // A device with smaller limits than the engine's ceilings.
    assert_eq!(none.workgroup_fits([256, 1, 1], CEIL_INV, 0, CEIL_SHARED), Err("workgroup_over_limit"));
    assert_eq!(none.workgroup_fits([128, 1, 1], CEIL_INV, 16384, CEIL_SHARED), Ok(()));
    assert_eq!(none.workgroup_fits([128, 1, 1], CEIL_INV, 16385, CEIL_SHARED), Err("lds_over_limit"));
    // A device with larger limits than the engine's ceilings does not raise them.
    let mut big = device_a();
    big.limits.max_compute_work_group_invocations = 4096;
    big.limits.max_compute_shared_memory_size = 1 << 20;
    big.limits.max_compute_work_group_size = [4096; 3];
    let big = offer(big);
    assert_eq!(big.workgroup_fits([2048, 1, 1], CEIL_INV, 0, CEIL_SHARED), Err("workgroup_over_limit"));
    assert_eq!(big.workgroup_fits([64, 1, 1], CEIL_INV, 49153, CEIL_SHARED), Err("lds_over_limit"));
    assert_eq!(big.compute_limits(CEIL_INV, CEIL_SHARED), ComputeLimits { invocations: 1024, size: [4096; 3], shared_bytes: 49152 });
}

/// The capabilities the engine's modules declare unconditionally and the features they need.
#[test]
fn every_declared_capability_is_checked_against_its_feature() {
    let cases: &[(C, &str, fn(&mut Features))] = &[
        (C::Int64, "Int64", |f| f.shader_int64 = false),
        (C::ImageGatherExtended, "ImageGatherExtended", |f| f.shader_image_gather_extended = false),
        (C::SampledCubeArray, "SampledCubeArray", |f| f.image_cube_array = false),
        (C::ImageCubeArray, "ImageCubeArray", |f| f.image_cube_array = false),
        (C::DrawParameters, "DrawParameters", |f| f.shader_draw_parameters = false),
        (C::Geometry, "Geometry", |f| f.geometry_shader = false),
        (C::PhysicalStorageBufferAddresses, "PhysicalStorageBufferAddresses", |f| f.buffer_device_address = false),
        (C::StorageImageArrayNonUniformIndexing, "StorageImageArrayNonUniformIndexing", |f| f.shader_storage_image_array_non_uniform_indexing = false),
        (C::UniformTexelBufferArrayNonUniformIndexing, "UniformTexelBufferArrayNonUniformIndexing", |f| f.shader_uniform_texel_buffer_array_non_uniform_indexing = false),
        (C::StorageTexelBufferArrayNonUniformIndexing, "StorageTexelBufferArrayNonUniformIndexing", |f| f.shader_storage_texel_buffer_array_non_uniform_indexing = false),
        (C::StorageImageArrayDynamicIndexing, "StorageImageArrayDynamicIndexing", |f| f.shader_storage_image_array_dynamic_indexing = false),
        (C::Int8, "Int8", |f| f.shader_int8 = false),
        (C::StorageBuffer8BitAccess, "StorageBuffer8BitAccess", |f| f.storage_buffer8_bit_access = false),
        (C::RuntimeDescriptorArray, "RuntimeDescriptorArray", |f| f.runtime_descriptor_array = false),
        (C::SampledImageArrayNonUniformIndexing, "SampledImageArrayNonUniformIndexing", |f| f.shader_sampled_image_array_non_uniform_indexing = false),
        (C::FragmentBarycentricKHR, "FragmentBarycentricKHR", |f| f.fragment_shader_barycentric = false),
    ];
    for (cap, what, clear) in cases {
        let m = module(&[C::Shader, *cap], M::GLCompute);
        assert_eq!(offer(device_a()).module_missing(&m), None, "{what} offered");
        let mut r = device_a();
        clear(&mut r.features);
        assert_eq!(offer(r).module_missing(&m), Some(Missing { name: "capability_not_offered", what }), "{what} not offered");
    }
    // Capabilities with no device fact (Vulkan 1.0 core): never refused, even on a device that offers nothing.
    let core = module(&[C::Shader, C::ImageQuery, C::Sampled1D, C::Image1D, C::SampledBuffer, C::ImageBuffer], M::GLCompute);
    assert_eq!(offer(Report::nothing()).module_missing(&core), None);
    // Not a module: left to the driver.
    assert_eq!(offer(Report::nothing()).module_missing(&[1, 2, 3]), None);
}

#[test]
fn every_capability_rule_checks_the_report_and_keys_the_offer() {
    let enabled = offer(Report::everything());
    let disabled = offer(Report::nothing());
    let (on, _, _, _) = enabled.shader_capability_key();
    let (off, _, _, _) = disabled.shader_capability_key();
    for (i, &(cap, what, _)) in RULES.iter().enumerate() {
        let words = module(&[C::Shader, C::from_u32(cap).unwrap()], M::GLCompute);
        let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        assert_eq!(enabled.module_missing(&words), None, "{what}");
        assert_eq!(disabled.module_missing_bytes(&bytes), Some(Missing { name: Missing::CAPABILITY, what }));
        assert_eq!((on ^ off) & (1 << i), 1 << i, "{what}");
    }
    for &(cap, what, bit) in SUBGROUP_RULES {
        let words = module(&[C::Shader, C::from_u32(cap).unwrap()], M::GLCompute);
        assert_eq!(enabled.module_missing(&words), None, "{what}");
        let mut report = Report::everything();
        report.limits.subgroup_supported_operations &= !vk::SubgroupFeatureFlags::from_raw(bit);
        let reduced = offer(report);
        assert_eq!(reduced.module_missing(&words), Some(Missing { name: Missing::SUBGROUP_OPERATION, what }));
        assert_ne!(reduced.shader_capability_key(), enabled.shader_capability_key());
    }
    let baseline = module(&[C::Shader, C::StorageImageExtendedFormats], M::GLCompute);
    assert_eq!(disabled.module_missing(&baseline), None, "extended format declaration is core in Vulkan");
}

#[test]
fn capability_header_checks_every_declaration_and_subgroup_entry_point() {
    let mut caps = vec![C::Shader; 65];
    caps.push(C::SampleRateShading);
    assert_eq!(offer(Report::nothing()).module_missing(&module(&caps, M::Fragment)),
        Some(Missing { name: Missing::CAPABILITY, what: "SampleRateShading" }));

    let mut words = module(&[C::Shader, C::GroupNonUniform], M::GLCompute);
    words.truncate(words.len() - 2);
    words.extend([(5 << 16) | 15, M::Vertex as u32, 2, 0x6e69_616d, 0]);
    let mut report = Report::everything();
    assert_eq!(offer(report.clone()).module_missing(&words), None);
    report.limits.subgroup_supported_stages = vk::ShaderStageFlags::COMPUTE;
    assert_eq!(offer(report).module_missing(&words),
        Some(Missing { name: Missing::SUBGROUP_STAGE, what: "GroupNonUniform" }));
    let unmodelled = module(&[C::Shader, C::Kernel], M::GLCompute);
    assert_eq!(offer(Report::everything()).module_missing(&unmodelled), Some(Missing::UNMODELLED));
}

/// The appendix's FragmentBarycentricKHR row names the feature, not only the extension: the extension listed with the feature off
/// is refused; no extension is refused too.
#[test]
fn barycentric_needs_the_feature_not_only_the_extension() {
    let m = module(&[C::Shader, C::FragmentBarycentricKHR], M::Fragment);
    let mut r = device_a();
    assert!(r.extensions.contains("VK_KHR_fragment_shader_barycentric"));
    assert_eq!(offer(r.clone()).module_missing(&m), None);
    r.features.fragment_shader_barycentric = false;
    assert_eq!(offer(r).module_missing(&m), Some(Missing { name: "capability_not_offered", what: "FragmentBarycentricKHR" }));
    assert_eq!(offer(Report::nothing()).module_missing(&m), Some(Missing { name: "capability_not_offered", what: "FragmentBarycentricKHR" }));
}

/// The appendix's StorageImage{Read,Write}WithoutFormat rows: the feature, or the core version VK_VERSION_1_3 (made-up reports).
#[test]
fn without_format_is_the_feature_or_vulkan_1_3() {
    for (cap, what) in [(C::StorageImageReadWithoutFormat, "StorageImageReadWithoutFormat"), (C::StorageImageWriteWithoutFormat, "StorageImageWriteWithoutFormat")] {
        let m = module(&[C::Shader, cap], M::GLCompute);
        let refused = Some(Missing { name: "capability_not_offered", what });
        let mut r = Report::everything();
        // Feature on, any version: offered.
        r.api_version = vk::API_VERSION_1_2;
        assert_eq!(offer(r.clone()).module_missing(&m), None, "{what} feature on, 1.2");
        // Feature off: 1.2 refuses, 1.3 and later offer it by the core version (variant and patch do not enter).
        r.features.shader_storage_image_read_without_format = false;
        r.features.shader_storage_image_write_without_format = false;
        assert_eq!(offer(r.clone()).module_missing(&m), refused, "{what} feature off, 1.2");
        r.api_version = vk::make_api_version(0, 1, 2, 999);
        assert_eq!(offer(r.clone()).module_missing(&m), refused, "{what} feature off, 1.2.999");
        r.api_version = vk::make_api_version(0, 1, 3, 0);
        assert_eq!(offer(r.clone()).module_missing(&m), None, "{what} feature off, 1.3");
        r.api_version = vk::make_api_version(0, 1, 4, 357);
        assert_eq!(offer(r.clone()).module_missing(&m), None, "{what} feature off, 1.4");
        r.api_version = vk::API_VERSION_1_0;
        assert_eq!(offer(r).module_missing(&m), refused, "{what} feature off, 1.0");
    }
}

/// VUID-RuntimeSpirv-None-06342: quad operations in fragment and compute only, unless subgroupQuadOperationsInAllStages.
#[test]
fn quad_operations_follow_the_all_stages_flag() {
    let quad = |model| module(&[C::Shader, C::GroupNonUniform, C::GroupNonUniformQuad], model);
    let refused = Some(Missing { name: "subgroup_stage_not_offered", what: "GroupNonUniformQuad" });
    let mut r = device_a();
    r.limits.subgroup_supported_stages = STAGES6;
    // All stages: every stage the device lists supports quads.
    r.limits.subgroup_quad_operations_in_all_stages = true;
    let o = offer(r.clone());
    for model in [M::Vertex, M::Geometry, M::Fragment, M::GLCompute] {
        assert_eq!(o.module_missing(&quad(model)), None, "{model:?}, all stages");
    }
    // Not all stages: fragment and compute run, vertex and geometry are refused by the stage.
    r.limits.subgroup_quad_operations_in_all_stages = false;
    let o = offer(r.clone());
    assert_eq!(o.module_missing(&quad(M::Fragment)), None);
    assert_eq!(o.module_missing(&quad(M::GLCompute)), None);
    assert_eq!(o.module_missing(&quad(M::Vertex)), refused);
    assert_eq!(o.module_missing(&quad(M::Geometry)), refused);
    // Other operations in a vertex stage are not held to the quad rule.
    assert_eq!(o.module_missing(&module(&[C::Shader, C::GroupNonUniform, C::GroupNonUniformBallot], M::Vertex)), None);
    // supportedStages still decides first: quads in a fragment module of a compute-only device.
    r.limits.subgroup_supported_stages = vk::ShaderStageFlags::COMPUTE;
    assert_eq!(offer(r).module_missing(&quad(M::Fragment)), Some(Missing { name: "subgroup_stage_not_offered", what: "GroupNonUniform" }));
}

/// Layered drivers: the report, not a driver id.
#[test]
fn a_layered_device_is_the_one_whose_report_says_so() {
    let mut r = Report::everything();
    assert!(!offer(r.clone()).layered());
    r.layered_underlying_api = Some(0);
    assert!(!offer(r.clone()).layered());
    r.layered_underlying_api = Some(1);
    assert!(offer(r).layered());
}

/// The pick on made-up lists: the rule, the layered rank, the lacks, the explicit index.
#[test]
fn pick_follows_the_rule_and_the_explicit_index() {
    let (a, b) = (offer(device_a()), offer(device_b()));
    // The reference machine: the discrete device before the integrated one, in either listing order.
    assert_eq!(pick(&[a.clone(), b.clone()], None).unwrap().index, 0);
    assert_eq!(pick(&[b.clone(), a.clone()], None).unwrap().index, 1);
    // An explicit index takes the second device, and says why.
    let p = pick(&[a.clone(), b.clone()], Some(1)).unwrap();
    assert_eq!((p.index, p.why.as_str()), (1, "DS_VK_DEVICE=1"));
    // An index outside the list falls to the rule and says so.
    let p = pick(&[a.clone(), b.clone()], Some(7)).unwrap();
    assert_eq!(p.index, 0);
    assert!(p.why.starts_with("DS_VK_DEVICE=7 is not one of the 2 listed devices"), "{}", p.why);
    // A layered device ranks below a native one of a lower kind.
    let mut layered_discrete = device_a();
    layered_discrete.layered_underlying_api = Some(1);
    let layered = offer(layered_discrete);
    assert_eq!(pick(&[layered.clone(), b.clone()], None).unwrap().index, 1);
    // A device that lacks something is passed over for one that lacks nothing.
    let mut weak = device_a();
    weak.features.timeline_semaphore = false;
    let weak = offer(weak);
    assert_eq!(pick(&[weak.clone(), b.clone()], None).unwrap().index, 1);
    // None complete: the last discrete one; the start then stops by name (`lacks`).
    assert_eq!(pick(&[weak.clone(), weak.clone()], None).unwrap().index, 1);
    assert_eq!(weak.lacks(), vec!["timelineSemaphore"]);
    // Among equals the last discrete one; with no discrete one the first.
    assert_eq!(pick(&[a.clone(), a.clone()], None).unwrap().index, 1);
    assert_eq!(pick(&[b.clone(), b.clone()], None).unwrap().index, 0);
    // A device without the queue is never taken, even by index.
    let mut noq = device_a();
    noq.graphics_compute_queue = false;
    let noq = offer(noq);
    let p = pick(&[noq.clone(), b.clone()], Some(0)).unwrap();
    assert_eq!(p.index, 1);
    assert!(p.why.starts_with("DS_VK_DEVICE=0 has no graphics and compute queue"));
    assert!(pick(&[noq], None).is_err());
    assert!(pick(&[], None).is_err());
}

/// No decision reads the name: swapping the two names changes nothing.
#[test]
fn no_decision_reads_the_name() {
    let (mut a, mut b) = (device_a(), device_b());
    std::mem::swap(&mut a.name, &mut b.name);
    let (a, b) = (offer(a), offer(b));
    assert_eq!(pick(&[a.clone(), b.clone()], None).unwrap().index, 0);
    assert!(a.lacks().is_empty() && b.lacks().is_empty());
    assert_eq!(offer(device_a()).cache_identity(), a.cache_identity());
}

/// The old caches are keyed by the device's cache UUIDs.
#[test]
fn cache_identity_is_the_two_uuids() {
    let a = offer(device_a());
    assert_eq!(a.cache_identity(), "pipelineCacheUUID 234d00ca-f7fd-8b6c-ea9f-3748a65de4d2 shaderBinaryUUID 234d00ca-f7fd-8b6c-ea9f-3748a65de4d2".replace('-', ""));
    let mut r = device_a();
    r.shader_binary_uuid = None;
    assert!(offer(r).cache_identity().ends_with("shaderBinaryUUID none"));
    // A driver update changes the UUID, not the name: a different identity.
    let mut r = device_a();
    r.pipeline_cache_uuid[0] ^= 1;
    assert_ne!(offer(r).cache_identity(), a.cache_identity());
}

/// dev-0110, dev-0111, dev-0112: the image, viewport and sample-count limits.
#[test]
fn state_limits_are_the_devices() {
    let (a, b) = (offer(device_a()), offer(device_b()));
    assert!(a.image_extent_fits(vk::ImageType::TYPE_2D, false, [32768, 32768, 1], 1));
    assert!(!b.image_extent_fits(vk::ImageType::TYPE_2D, false, [32768, 1, 1], 1));
    assert!(!a.image_extent_fits(vk::ImageType::TYPE_3D, false, [16385, 1, 1], 1));
    assert!(b.image_extent_fits(vk::ImageType::TYPE_3D, false, [8192, 8192, 8192], 1));
    assert!(!a.image_extent_fits(vk::ImageType::TYPE_2D, true, [32768, 32768, 1], 2049));
    assert!(b.image_extent_fits(vk::ImageType::TYPE_2D, true, [16384, 16384, 1], 6));
    // Viewports: the second device's bounds are narrower.
    assert_eq!(a.viewport_refusal([0.0, 0.0, 1920.0, 1080.0]), None);
    assert_eq!(a.viewport_refusal([0.0, 1080.0, 1920.0, -1080.0]), None);
    assert_eq!(b.viewport_refusal([0.0, 0.0, 16384.0, 16384.0]), None);
    assert_eq!(b.viewport_refusal([0.0, 0.0, 16385.0, 100.0]), Some("viewport_over_limit"));
    assert_eq!(b.viewport_refusal([20000.0, 0.0, 16000.0, 100.0]), Some("viewport_over_limit"));
    assert_eq!(b.viewport_refusal([-40000.0, 0.0, 100.0, 100.0]), Some("viewport_over_limit"));
    assert_eq!(a.viewport_refusal([0.0, 0.0, 40000.0, 100.0]), Some("viewport_over_limit"));
    // Sample counts.
    assert!(a.sample_count_offered(vk::SampleCountFlags::TYPE_8));
    assert!(!a.sample_count_offered(vk::SampleCountFlags::TYPE_16));
    let n = offer(Report::nothing());
    assert!(n.sample_count_offered(vk::SampleCountFlags::TYPE_4));
    assert!(!n.sample_count_offered(vk::SampleCountFlags::TYPE_2));
}

/// dev-0128, dev-0129: the surface and its format against what the frame blit needs.
#[test]
fn the_surface_must_offer_what_the_blit_needs() {
    let usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC;
    let alpha = vk::CompositeAlphaFlagsKHR::OPAQUE | vk::CompositeAlphaFlagsKHR::INHERIT;
    let blit = vk::FormatFeatureFlags::BLIT_DST | vk::FormatFeatureFlags::BLIT_SRC;
    assert_eq!(Offer::surface_lacks(usage, alpha, blit), Vec::<&str>::new());
    assert_eq!(Offer::surface_lacks(vk::ImageUsageFlags::COLOR_ATTACHMENT, alpha, blit), vec!["swapchain image usage TRANSFER_DST"]);
    assert_eq!(Offer::surface_lacks(usage, vk::CompositeAlphaFlagsKHR::INHERIT, blit), vec!["composite alpha OPAQUE"]);
    assert_eq!(Offer::surface_lacks(usage, alpha, vk::FormatFeatureFlags::BLIT_SRC), vec!["BLIT_DST on the swapchain format"]);
    assert_eq!(Offer::surface_lacks(vk::ImageUsageFlags::empty(), vk::CompositeAlphaFlagsKHR::empty(), vk::FormatFeatureFlags::empty()).len(), 4);
}

/// dev-0120, dev-0125: the format features against the usage an image is made for and against blending.
#[test]
fn format_features_decide_usage_and_blending() {
    use vk::FormatFeatureFlags as F;
    use vk::ImageUsageFlags as U;
    let colour = F::SAMPLED_IMAGE | F::COLOR_ATTACHMENT | F::COLOR_ATTACHMENT_BLEND | F::STORAGE_IMAGE;
    assert_eq!(Offer::image_usage_refusal(U::SAMPLED | U::STORAGE | U::COLOR_ATTACHMENT | U::TRANSFER_SRC, colour), None);
    assert_eq!(Offer::image_usage_refusal(U::SAMPLED, F::COLOR_ATTACHMENT), Some("image_format_usage_not_offered"));
    assert_eq!(Offer::image_usage_refusal(U::SAMPLED | U::STORAGE, F::SAMPLED_IMAGE), Some("image_format_usage_not_offered"));
    assert_eq!(Offer::image_usage_refusal(U::DEPTH_STENCIL_ATTACHMENT | U::SAMPLED, F::SAMPLED_IMAGE | F::DEPTH_STENCIL_ATTACHMENT), None);
    assert_eq!(Offer::image_usage_refusal(U::TRANSFER_DST, F::empty()), None);
    assert!(Offer::blend_offered(colour));
    assert!(!Offer::blend_offered(F::COLOR_ATTACHMENT | F::SAMPLED_IMAGE));
}

/// dev-0063: the state features are enabled where offered; dev-0058 and dev-0066: independent blend and stage stores.
#[test]
fn optional_features_blend_and_stage_stores_follow_the_report() {
    let all = OptionalFeatures { shader_clip_distance: true, depth_bounds: true, alpha_to_one: true, wide_lines: true, shader_float16: true };
    assert_eq!(offer(device_a()).optional_features(), all);
    // The second device does not offer alphaToOne: not enabled there, the rest are.
    assert_eq!(offer(device_b()).optional_features(), OptionalFeatures { alpha_to_one: false, ..all });
    assert_eq!(
        offer(Report::nothing()).optional_features(),
        OptionalFeatures { shader_clip_distance: false, depth_bounds: false, alpha_to_one: false, wide_lines: false, shader_float16: false }
    );
    // Blend state: attachments that differ need independentBlend.
    assert_eq!(offer(device_a()).blend_state_refusal(true), None);
    assert_eq!(offer(Report::nothing()).blend_state_refusal(true), Some("independent_blend_not_offered"));
    assert_eq!(offer(Report::nothing()).blend_state_refusal(false), None);
    // Stores in the vertex and pixel stages.
    let mut r = device_a();
    r.features.vertex_pipeline_stores_and_atomics = false;
    let o = offer(r);
    assert_eq!(o.stage_stores_refusal(true, false, true), Some("stage_stores_not_offered"));
    assert_eq!(o.stage_stores_refusal(true, false, false), None);
    assert_eq!(o.stage_stores_refusal(false, true, true), None);
    assert_eq!(offer(Report::nothing()).stage_stores_refusal(false, true, true), Some("stage_stores_not_offered"));
    assert_eq!(offer(Report::nothing()).stage_stores_refusal(false, false, true), None);
}

/// maxUniformBufferRange against the SGPR block window (64 KiB): a device below it stops compute by name (`Offer::sgpr_window_refusal`,
/// made when the ring is made), at every value around the edge; the start itself (`lacks`) is not stopped by it.
#[test]
fn a_made_up_report_of_16384_uniform_range_stops_compute_by_name() {
    assert_eq!(SGPR_WINDOW_BYTES, 65536);
    for (range, stops) in [(0, true), (16384, true), (32768, true), (65535, true), (65536, false), (65537, false), (1 << 27, false), (u32::MAX, false)] {
        let mut r = Report::everything();
        r.limits.max_uniform_buffer_range = range;
        let o = offer(r);
        assert_eq!(o.sgpr_window_refusal(), stops.then_some("uniform_range_below_sgpr_window"), "{range}");
        assert!(o.lacks().is_empty(), "{range}: the start is not stopped by the window");
    }
    // The smallest report Vulkan allows (the limits table's minimum, 16384) stops compute; both reference devices bind the window.
    assert_eq!(offer(Report::nothing()).report.limits.max_uniform_buffer_range, 16384);
    assert_eq!(offer(Report::nothing()).sgpr_window_refusal(), Some(UNIFORM_RANGE_BELOW_SGPR_WINDOW));
    assert_eq!(UNIFORM_RANGE_BELOW_SGPR_WINDOW, "uniform_range_below_sgpr_window");
    // Must change nothing: a device that offers the window has no refusal.
    for r in [Report::everything(), device_a(), device_b()] {
        assert_eq!(offer(r).sgpr_window_refusal(), None);
    }
}

/// maxPushDescriptors: the store's push layout relies on the extension's minimum of 32 only. Push descriptors are an offer, not a
/// need: a device that reports fewer than 32 (or none, or has not the extension) is not stopped, it takes the set layout
/// (`setpool::push_offered`); `push_descriptors_below_guarantee` still names the report the specification does not allow. Every other
/// stop is unchanged by it (must change nothing: a made-up device lacking only the timeline semaphore stays stopped by that name).
#[test]
fn a_device_without_push_descriptors_is_not_stopped_and_every_other_stop_is_unchanged() {
    for (max, below) in [(0, true), (1, true), (31, true), (32, false), (33, false), (256, false)] {
        let mut r = Report::everything();
        r.limits.max_push_descriptors = max;
        let o = offer(r);
        assert_eq!(o.push_descriptors_below_guarantee(), below, "{max}");
        assert_eq!(o.lacks(), Vec::<&str>::new(), "{max}");
    }
    // The extension absent (with its limit 0): not a stop either.
    let mut r = Report::everything();
    r.extensions.remove("VK_KHR_push_descriptor");
    r.limits.max_push_descriptors = 0;
    assert!(offer(r.clone()).lacks().is_empty());
    // Another stop on the same report is still named, and only it.
    r.features.timeline_semaphore = false;
    assert_eq!(offer(r).lacks(), vec!["timelineSemaphore"]);
    let lacks = offer(Report::nothing()).lacks();
    assert!(!lacks.contains(&"VK_KHR_push_descriptor") && !lacks.contains(&"maxPushDescriptors of 32"), "{lacks:?}");
    for r in [device_a(), device_b()] {
        assert!(offer(r).lacks().is_empty());
    }
}
