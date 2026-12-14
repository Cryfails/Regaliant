//! Shader compatibility and the Vulkan device creation chain. These checks create no Vulkan device.

use super::*;
use ash::vk::TaggedStructure;
use std::ffi::c_void;

/// Every field after the header (`sType`, `pNext`: 16 bytes on a 64-bit target) of a feature structure set to 1 (all are Bool32 fields).
fn all_on<T>(t: &mut T) {
    let words = (std::mem::size_of::<T>() - 16) / 4;
    // SAFETY: a plain `#[repr(C)]` feature structure of `size_of::<T>()` bytes, its fields after the header 4-byte Bool32 values.
    unsafe {
        let p = (t as *mut T).cast::<u8>().add(16).cast::<u32>();
        for i in 0..words {
            p.add(i).write(1);
        }
    }
}

fn core_all_on() -> vk::PhysicalDeviceFeatures {
    let mut f = vk::PhysicalDeviceFeatures::default();
    // SAFETY: `PhysicalDeviceFeatures` is a plain structure of Bool32 fields and no header.
    unsafe {
        let p = (&mut f as *mut vk::PhysicalDeviceFeatures).cast::<u32>();
        for i in 0..std::mem::size_of::<vk::PhysicalDeviceFeatures>() / 4 {
            p.add(i).write(1);
        }
    }
    f
}

fn limits() -> vk::PhysicalDeviceLimits {
    vk::PhysicalDeviceLimits { max_draw_indirect_count: 1000, ..Default::default() }
}

fn digest_of(dci: &vk::DeviceCreateInfo<'_>) -> Option<Vec<u8>> {
    // SAFETY: the create info's chain and arrays are alive for the call; the chain is made by this test.
    unsafe { device_digest(dci) }
}

#[test]
fn stage1b_upscaler_features_reach_the_exact_store_identity() {
    use crate::gpu::native_frame::resource::{BindingBackend, DeviceNeeds, DeviceProfile, ShaderBackend};
    use crate::gpu::{offer::{Offer, Report}, offer_modes::Modes};
    let profile = |needs: DeviceNeeds| {
        let mut core = vk::PhysicalDeviceFeatures::default();
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        if !needs.features.is_empty() {
            assert_eq!(needs.verify(&mut core, &mut f11, &mut f12, &mut f13, false, |_| false),
                Err("native_device_feature_missing"));
        }
        crate::gpu::upscale::apply_features(&mut core, &mut f11, &mut f12, &mut f13, &needs);
        needs.verify(&mut core, &mut f11, &mut f12, &mut f13, needs.mutable_descriptor,
            |name| needs.extensions.iter().any(|ext| ext.as_c_str() == name)).unwrap();
        let mut mutable = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default().mutable_descriptor_type(true);
        let extensions: Vec<_> = needs.extensions.iter().map(|name| name.as_ptr()).collect();
        let mut dci = vk::DeviceCreateInfo::default().enabled_features(&core).enabled_extension_names(&extensions)
            .push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
        if needs.mutable_descriptor {
            dci = dci.push_next(&mut mutable);
        }
        let report = Report::everything();
        DeviceProfile {
            shaders: ShaderBackend::Objects { uuid: report.shader_binary_uuid.unwrap(), version: 3 },
            offer: Offer::from_report(report), modes: Modes::NONE, bindings: BindingBackend::Indexed,
            enabled: digest_of(&dci).unwrap().into(), upscaler: needs,
        }
    };
    let base = profile(DeviceNeeds::default()).identity().unwrap();
    profile(DeviceNeeds::default()).require_store(&base).unwrap();
    for name in [
        "shaderInt16", "storageBuffer16BitAccess", "uniformAndStorageBuffer16BitAccess",
        "timelineSemaphore", "descriptorIndexing", "bufferDeviceAddress", "shaderFloat16",
        "shaderStorageBufferArrayNonUniformIndexing", "subgroupSizeControl", "computeFullSubgroups",
    ] {
        let changed = profile(DeviceNeeds { features: vec![name.into()], ..Default::default() });
        assert_eq!(changed.require_store(&base), Err("store_device_identity_mismatch"), "{name}");
    }
    for changed in [
        DeviceNeeds { mutable_descriptor: true, ..Default::default() },
        DeviceNeeds { extensions: vec![c"VK_EXT_mutable_descriptor_type".into()], ..Default::default() },
    ] {
        assert!(profile(changed).require_store(&base).is_err());
    }
}

#[test]
fn native_device_digest_tracks_enabled_sampler_anisotropy() {
    let profile = |anisotropy| {
        let core = vk::PhysicalDeviceFeatures::default().sampler_anisotropy(anisotropy);
        let enabled = digest_of(&vk::DeviceCreateInfo::default().enabled_features(&core)).unwrap();
        let mut report = crate::gpu::offer::Report::everything();
        report.features.sampler_anisotropy = anisotropy;
        crate::gpu::native_frame::native_device::profile(
            crate::gpu::offer::Offer::from_report(report), crate::gpu::offer_modes::Modes::NONE,
            enabled.into(), Default::default(), None, false,
        )
    };
    let supported = profile(true);
    assert!(supported.offer.report.features.sampler_anisotropy);
    let identity = supported.identity().unwrap();
    assert_eq!(profile(false).require_store(&identity), Err("store_device_identity_mismatch"));
    assert_eq!(profile(true).require_store(&identity), Ok(()));
}

/// The sTypes of a chain, in chain order.
fn types(dci: &vk::DeviceCreateInfo<'_>) -> Vec<i32> {
    let mut out = vec![];
    let mut node = dci.p_next.cast::<vk::BaseInStructure>();
    while !node.is_null() {
        // SAFETY: every node is a structure of this test, linked by `push_next` (or by `link_create_chain`).
        unsafe {
            out.push((*node).s_type.as_raw());
            node = (*node).p_next;
        }
    }
    out
}

/// A device that offers everything: the chain of every structure `link_create_chain` links, with its direct device structures, and the
/// digest of it (None when a type has no size).
fn every_structure(with: impl FnOnce(&mut vk::DeviceCreateInfo<'_>, Vec<i32>)) {
    let (mut f11, mut f12, mut f13) = (vk::PhysicalDeviceVulkan11Features::default(), vk::PhysicalDeviceVulkan12Features::default(), vk::PhysicalDeviceVulkan13Features::default());
    let mut mutable = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default();
    let mut r2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
    let (mut pid, mut pw) = (vk::PhysicalDevicePresentIdFeaturesKHR::default(), vk::PhysicalDevicePresentWaitFeaturesKHR::default());
    let mut bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
    let (mut mr, mut ucf) = (vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default(), vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR::default());
    let mut interlock = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default().fragment_shader_pixel_interlock(true);
    let mut early_late = vk::PhysicalDeviceShaderEarlyAndLateFragmentTestsFeaturesAMD::default().shader_early_and_late_fragment_tests(true);
    let mut fault = vk::PhysicalDeviceFaultFeaturesEXT::default();
    let mut min_lod = vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default();
    let mut sliced_view = vk::PhysicalDeviceImageSlicedViewOf3DFeaturesEXT::default();
    let mut view_2d_of_3d = vk::PhysicalDeviceImage2DViewOf3DFeaturesEXT::default();
    let mut local_read = vk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR::default();
    let mut nonseamless = vk::PhysicalDeviceNonSeamlessCubeMapFeaturesEXT::default();
    let mut bc = vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT::default();
    let mut custom_border = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
    let mut stats = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
    let mut m5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
    all_on(&mut f11);
    all_on(&mut f12);
    all_on(&mut f13);
    all_on(&mut mutable);
    all_on(&mut r2);
    all_on(&mut pid);
    all_on(&mut pw);
    all_on(&mut bary);
    all_on(&mut mr);
    all_on(&mut ucf);
    all_on(&mut fault);
    all_on(&mut min_lod);
    all_on(&mut sliced_view);
    all_on(&mut view_2d_of_3d);
    all_on(&mut local_read);
    all_on(&mut nonseamless);
    all_on(&mut bc);
    all_on(&mut custom_border);
    all_on(&mut stats);
    all_on(&mut m5);
    let mut m8 = maintenance8::Features::new(true);
    let mut pb_feat = pbin::Features { s_type: pbin::ST_FEATURES, p_next: std::ptr::null_mut(), pipeline_binaries: 1 };
    let mut pb_cache = pbin::CacheControl { s_type: pbin::ST_CACHE_CONTROL, p_next: std::ptr::null(), disable_internal_cache: 1 };
    let mut report = direct::Report::all_on();
    report.mesh = crate::gpu::offer_mesh::MeshOffer::everything();
    let mut enabled = direct::Enable::from_report(|_| true, &core_all_on(), &limits(), report).expect("a device that offers shader objects");
    let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&[1.0])];
    let core = core_all_on();
    let dci = vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_features(&core);
    let mut dci = link_create_chain(
        dci,
        CreateChain {
            f11: &mut f11,
            f12: &mut f12,
            f13: &mut f13,
            mutable: Some(&mut mutable),
            r2: Some(&mut r2),
            present: Some((&mut pid, &mut pw)),
            bary: Some(&mut bary),
            reconvergence: Some((&mut mr, &mut ucf)),
            early_late: Some(&mut early_late),
            interlock: Some(&mut interlock),
            fault: Some(&mut fault),
            min_lod: Some(&mut min_lod),
            sliced_view: Some(&mut sliced_view),
            view_2d_of_3d: Some(&mut view_2d_of_3d),
            local_read: Some(&mut local_read),
            nonseamless: Some(&mut nonseamless),
            bc_swizzle: Some(&mut bc),
            custom_border: Some(&mut custom_border),
            stats: Some(&mut stats),
            m5: Some(&mut m5),
            m8: Some(&mut m8),
            pbin: Some((&mut pb_feat, Some(&mut pb_cache))),
            direct: Some(&mut enabled),
        },
    );
    let t = types(&dci);
    with(&mut dci, t);
}

/// The rule: a made-up device that offers every extension the engine asks for builds the creation chain as device creation does, and the
/// digest states it, with every structure type sized. A structure a later piece adds to the chain (in `link_create_chain` or in
/// `direct::Enable::chain`) without a size in `device_digest` fails here, not in a store replay ("reuse_key_unavailable").
#[test]
fn device_digest_states_every_structure_device_creation_chains() {
    every_structure(|dci, t| {
        // 3 core versions, mutable descriptor, robustness2, present id and wait, barycentric, maximal reconvergence and uniform control flow,
        // early/late fragment tests, pixel interlock, fault, min lod, sliced view of 3D, 2D view of 3D, local read, non-seamless cube map, border colour swizzle, custom border colour, executable properties, maintenance5 (21 with the two
        // pipeline binaries structures) and the 19 of the shader-object device. The latter include the line rasterization, 8-bit index and mesh features,
        // fragment shading rate, and the three structures of the attachment feedback loop (`Report::all_on` offers the GENERAL route).
        assert_eq!(t.len(), 3 + 1 + 1 + 2 + 1 + 2 + 2 + 10 + 1 + 2 + 19, "chain: {t:?}");
        assert!(t.contains(&vk::PhysicalDevicePresentIdFeaturesKHR::STRUCTURE_TYPE.as_raw()));
        assert!(t.contains(&vk::PhysicalDevicePresentWaitFeaturesKHR::STRUCTURE_TYPE.as_raw()));
        assert!(t.contains(&vk::PhysicalDeviceMeshShaderFeaturesEXT::STRUCTURE_TYPE.as_raw()));
        assert!(t.contains(&vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT::STRUCTURE_TYPE.as_raw()));
        assert!(t.contains(&vk::PhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT::STRUCTURE_TYPE.as_raw()));
        assert!(t.contains(&<direct::UnifiedImageLayoutsFeatures as TaggedStructure>::STRUCTURE_TYPE.as_raw()));
        assert!(t.contains(&vk::PhysicalDeviceIndexTypeUint8FeaturesKHR::STRUCTURE_TYPE.as_raw()));
        // The 2D view of 3D features (`images::view_offer`): stated in the digest with a size.
        assert!(t.contains(&vk::PhysicalDeviceImage2DViewOf3DFeaturesEXT::STRUCTURE_TYPE.as_raw()));
        // The fragment shading rate features (covdbz4: pipeline and attachment rates) are stated in the digest with a size.
        assert!(t.contains(&vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::STRUCTURE_TYPE.as_raw()));
        // The two structures this piece found unsized: the list restart and depth bias control features.
        assert!(t.contains(&vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT::STRUCTURE_TYPE.as_raw()));
        assert!(t.contains(&vk::PhysicalDeviceDepthBiasControlFeaturesEXT::STRUCTURE_TYPE.as_raw()));
        let mut seen = t.clone();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), t.len(), "a structure type twice in the chain: {t:?}");
        // Each node alone (the chain cut after it), so a failure names the structure type with no size.
        let mut nodes = vec![];
        let mut node = dci.p_next.cast::<vk::BaseInStructure>();
        while !node.is_null() {
            nodes.push(node.cast_mut());
            // SAFETY: the nodes are this test's structures.
            node = unsafe { (*node).p_next };
        }
        for &n in &nodes {
            // SAFETY: the node is alive; its link is restored below.
            let (next, ty) = unsafe { ((*n).p_next, (*n).s_type.as_raw()) };
            unsafe { (*n).p_next = std::ptr::null() };
            let mut one = *dci;
            one.p_next = n.cast::<c_void>();
            let one_digest = digest_of(&one);
            unsafe { (*n).p_next = next };
            assert!(one_digest.is_some(), "device_digest has no size for structure type {ty}");
        }
        assert!(digest_of(dci).is_some(), "device_digest refuses the whole chain");
    });
}

/// A structure type the digest has no size for is a refusal (None): the creation cannot be stated and a store build reuses nothing.
#[test]
fn device_digest_refuses_a_structure_it_has_no_size_for() {
    let mut unknown = vk::PhysicalDeviceHostQueryResetFeatures::default().host_query_reset(true);
    let mut present_id = vk::PhysicalDevicePresentIdFeaturesKHR::default().present_id(true);
    let core = core_all_on();
    let dci = vk::DeviceCreateInfo::default().enabled_features(&core).push_next(&mut unknown);
    assert!(digest_of(&dci).is_none());
    let dci = dci.push_next(&mut present_id);
    assert!(digest_of(&dci).is_none());
}

#[test]
fn present_statistics_excludes_each_extension_and_feature_from_only_the_shader_digest() {
    let ordinary = ash::ext::shader_object::NAME.as_ptr();
    let expected_exts = [ordinary];
    let dci = vk::DeviceCreateInfo::default().enabled_extension_names(&expected_exts);
    let expected = digest_of(&dci).unwrap();
    for present in [ash::khr::present_id::NAME, ash::khr::present_wait::NAME] {
        let names = [present.as_ptr(), ordinary];
        let changed = dci.enabled_extension_names(&names);
        assert_eq!(digest_of(&changed).unwrap(), expected);
        // SAFETY: the create info borrows this test's live name array and static strings.
        assert_ne!(unsafe { enabled_device_digest(&changed, true).unwrap() }, expected);
    }

    let mut id = vk::PhysicalDevicePresentIdFeaturesKHR::default().present_id(true);
    let mut wait = vk::PhysicalDevicePresentWaitFeaturesKHR::default().present_wait(true);
    for changed in [dci.push_next(&mut id), dci.push_next(&mut wait)] {
        assert_eq!(digest_of(&changed).unwrap(), expected);
        // SAFETY: the create info borrows a live feature node and name array.
        assert_ne!(unsafe { enabled_device_digest(&changed, true).unwrap() }, expected);
    }
}

/// Read the known joined-replay donor without using a Vulkan device or rebuilding the store.
#[test]
#[ignore = "requires DS_TEST_RECORDED_SHADER_DRI and DS_TEST_RECORDED_SHADER_STORE"]
fn present_statistics_selects_the_recorded_whole_shader_store() {
    use crate::gpu::native_frame::resource::DeviceProfile;
    use crate::gpu::{offer::{Offer, Report}, offer_modes::Modes};
    use std::{ffi::CString, fs, path::PathBuf};

    fn word(bytes: &mut &[u8]) -> u32 {
        let (next, rest) = bytes.split_at(4);
        *bytes = rest;
        u32::from_le_bytes(next.try_into().unwrap())
    }

    fn sized_bytes<'a>(bytes: &mut &'a [u8]) -> &'a [u8] {
        let count = word(bytes) as usize;
        let (value, rest) = bytes.split_at(count);
        *bytes = rest;
        value
    }

    // The capture stores feature words without sType/pNext padding. Restore aligned headers for
    // the digest reader. The Vulkan 1.2 structure has the largest body in this recorded chain.
    const MAX_WORDS: usize = (std::mem::size_of::<vk::PhysicalDeviceVulkan12Features>()
        - std::mem::size_of::<vk::BaseInStructure>()) / std::mem::size_of::<vk::Bool32>();
    #[repr(C)]
    struct Feature<'a> {
        header: vk::BaseInStructure<'a>,
        fields: [vk::Bool32; MAX_WORDS],
    }

    let dri = fs::read(std::env::var_os("DS_TEST_RECORDED_SHADER_DRI").unwrap()).unwrap();
    let mut dri = dri.strip_prefix(b"DSA7D002").unwrap();
    let recorded_key = sized_bytes(&mut dri);
    let recorded = sized_bytes(&mut dri);
    let mut bytes = recorded.strip_prefix(b"DSA7V002").unwrap();
    let count = word(&mut bytes);
    let extensions: Vec<_> = (0..count).map(|_| CString::new(sized_bytes(&mut bytes)).unwrap()).collect();
    let extensions: Vec<_> = extensions.iter().map(CString::as_c_str).collect();
    let (core_bytes, structs) = bytes.split_at(std::mem::size_of::<vk::PhysicalDeviceFeatures>());
    // SAFETY: the complete C structure contains only VkBool32s, which are u32s. The record is unaligned.
    let core = unsafe { core_bytes.as_ptr().cast::<vk::PhysicalDeviceFeatures>().read_unaligned() };
    let mut words = structs.chunks(4).map(|raw| u32::from_le_bytes(raw.try_into().unwrap())).peekable();
    let mut features = Vec::new();
    while let Some(ty) = words.next() {
        assert!(ty > 1);
        let mut fields = [0; MAX_WORDS];
        let mut len = 0;
        // All recorded feature fields are VkBool32s. The next structure tag ends the body.
        while let Some(value) = words.next_if(|&value| value <= 1) {
            fields[len] = value;
            len += 1;
        }
        assert!(fields[..len].contains(&vk::TRUE));
        features.push(Feature {
            header: vk::BaseInStructure { s_type: vk::StructureType::from_raw(ty as i32), ..Default::default() },
            fields,
        });
    }
    let mut head = std::ptr::null();
    for feature in features.iter_mut().rev() {
        feature.header.p_next = head;
        head = std::ptr::addr_of!(feature.header);
    }

    // Enabled shader offer from the donor's device report and joined replay 2's mode log.
    let mut report = Report::everything();
    report.extensions = extensions.iter().map(|ext| ext.to_str().unwrap().into()).collect();
    report.mesh.extension = true;
    report.mesh.mesh_shader = true;
    report.features.shader_resource_residency = core.shader_resource_residency != 0;
    report.features.shader_resource_min_lod = core.shader_resource_min_lod != 0;
    report.limits.shader_float_controls = [7, 1, 0, 7, 6];
    report.limits.subgroup_supported_stages = vk::ShaderStageFlags::from_raw(0x3fff);
    report.limits.subgroup_supported_operations = vk::SubgroupFeatureFlags::from_raw(0x7ff);
    let uuid = 0x234d00caf7fd8b6cea9f3748a65de4d2u128.to_be_bytes();
    report.shader_binary_uuid = Some(uuid);
    report.pipeline_cache_uuid = uuid;
    let offer = Offer::from_report(report);
    let modes = Modes {
        max_reconv: true, nan_preserve: 7, compute_full32: true, gfx_lanes: 32, compute_lanes: 32,
        float_controls: 0xfaee0f, pixel_interlock: true, pops_memory_model: true, lod: [true; 3],
        stencil_export: false, ..Modes::NONE
    };
    assert_eq!(modes.digest_bits(), 0xd13f8cf4bede8e7c);
    let profile = |enabled: Vec<u8>, statistics| -> DeviceProfile {
        let mut offer = offer.clone();
        if statistics {
            for ext in [ash::khr::present_id::NAME, ash::khr::present_wait::NAME] {
                offer.report.extensions.insert(ext.to_str().unwrap().into());
            }
        }
        crate::gpu::native_frame::native_device::profile(
            offer, modes, enabled.into(), Default::default(), Some((uuid, 1)), true,
        )
    };
    let baseline = profile(recorded.to_vec(), false).identity().unwrap();
    assert_eq!(baseline.modes, 0x71d15b7f7c349cc3);
    assert_eq!(baseline.key_text().unwrap().as_bytes(), recorded_key);
    let store = PathBuf::from(std::env::var_os("DS_TEST_RECORDED_SHADER_STORE").unwrap());

    for statistics in [false, true] {
        let mut names: Vec<_> = extensions.iter().map(|ext| ext.as_ptr()).collect();
        let mut id = vk::PhysicalDevicePresentIdFeaturesKHR::default().present_id(true);
        let mut wait = vk::PhysicalDevicePresentWaitFeaturesKHR::default().present_wait(true);
        if statistics {
            names.extend([ash::khr::present_id::NAME.as_ptr(), ash::khr::present_wait::NAME.as_ptr()]);
        }
        let mut dci = vk::DeviceCreateInfo::default().enabled_extension_names(&names).enabled_features(&core);
        dci.p_next = head.cast();
        if statistics {
            dci = dci.push_next(&mut id).push_next(&mut wait);
        }
        let digest = digest_of(&dci).unwrap();
        assert_eq!(digest, recorded, "prepared shader inputs must match byte for byte");
        // SAFETY: the test owns all of the device create info's arrays and aligned C feature nodes.
        let full = unsafe { enabled_device_digest(&dci, true) }.unwrap();
        assert_eq!(profile(full, statistics).identity().unwrap().modes,
            if statistics { 0x2896add255f085ab } else { baseline.modes });

        let profile_for_run = profile(digest, statistics);
        profile_for_run.require_store(&baseline).unwrap();
        let selected = profile_for_run.identity().unwrap();
        let record = fs::read_to_string(store.join(selected.folder_name()).join("complete-set.txt")).unwrap();
        assert!(record.lines().any(|line| line.starts_with("graphics_loaded=14228 graphics_refused=0 ")));
        assert!(record.lines().any(|line| line == "compute_loaded=10691 compute_refused=0 excluded=1 state=verified"));
        let keys = crate::gpu::native_pass::direct::store::shared::KeyList::read(&store, "whole").unwrap();
        assert_eq!((keys.graphics.len(), keys.compute.len()), (14_228, 10_691));
        assert!(keys.refused.is_empty());

        assert_eq!(core.shader_clip_distance, vk::TRUE);
        let changed = core.shader_clip_distance(false);
        let changed = profile(digest_of(&dci.enabled_features(&changed)).unwrap(), statistics);
        assert_ne!(changed.identity().unwrap().modes, baseline.modes);
        assert_eq!(changed.require_store(&baseline), Err("store_device_identity_mismatch"));
    }
}

#[test]
fn device_digest_uses_enabled_extensions_and_features_independent_of_queue_layout_and_chain_order() {
    let mut a11 = vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(true);
    let mut b11 = a11;
    let mut a13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true);
    let mut b13 = a13;
    let core = vk::PhysicalDeviceFeatures::default().sample_rate_shading(true);
    let queue_a = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&[1.0])];
    let queue_b = [vk::DeviceQueueCreateInfo::default().queue_family_index(3).queue_priorities(&[1.0, 0.5])];
    let exts_a = [ash::ext::shader_object::NAME.as_ptr(), ash::khr::maintenance5::NAME.as_ptr()];
    let exts_b = [exts_a[1], exts_a[0]];
    let device_a = vk::DeviceCreateInfo::default().queue_create_infos(&queue_a)
        .enabled_extension_names(&exts_a).enabled_features(&core).push_next(&mut a11).push_next(&mut a13);
    let device_b = vk::DeviceCreateInfo::default().queue_create_infos(&queue_b)
        .enabled_extension_names(&exts_b).enabled_features(&core).push_next(&mut b13).push_next(&mut b11);
    let expected = digest_of(&device_a).expect("enabled fields");
    assert_eq!(Some(&expected), digest_of(&device_b).as_ref());

    // An extension or a feature change is a distinct enabled set.
    assert_ne!(Some(&expected), digest_of(&device_b.enabled_extension_names(&exts_b[..1])).as_ref());
    let disabled = vk::PhysicalDeviceFeatures::default();
    assert_ne!(Some(&expected), digest_of(&device_a.enabled_features(&disabled)).as_ref());

    // An all-disabled known structure adds no enabled feature.
    let mut clip = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default();
    assert_eq!(Some(&expected), digest_of(&device_a.push_next(&mut clip)).as_ref());
}

#[test]
fn device_digest_differs_by_each_new_feature_value() {
    fn digest(lr: Option<bool>, bias: Option<bool>) -> Vec<u8> {
        let mut l = vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT::default().primitive_topology_list_restart(lr.unwrap_or(false));
        let mut b = vk::PhysicalDeviceDepthBiasControlFeaturesEXT::default().depth_bias_control(bias.unwrap_or(false)).float_representation(bias.unwrap_or(false)).depth_bias_exact(bias.unwrap_or(false));
        let core = core_all_on();
        let mut dci = vk::DeviceCreateInfo::default().enabled_features(&core);
        if lr.is_some() {
            dci = dci.push_next(&mut l);
        }
        if bias.is_some() {
            dci = dci.push_next(&mut b);
        }
        digest_of(&dci).expect("sized")
    }
    let none = digest(None, None);
    assert_eq!(none, digest(Some(false), Some(false)));
    let all = [none, digest(Some(true), None), digest(None, Some(true)), digest(Some(true), Some(true))];
    for i in 0..all.len() {
        for j in i + 1..all.len() {
            assert_ne!(all[i], all[j], "{i} and {j}");
        }
    }
}

/// The digest of a made-up device created with the shader-object extension and, where `m8`, VK_KHR_maintenance8 with its feature.
fn digest_with_maintenance8(m8: bool) -> Vec<u8> {
    let exts: Vec<*const std::ffi::c_char> = if m8 {
        vec![ash::ext::shader_object::NAME.as_ptr(), maintenance8::NAME.as_ptr()]
    } else {
        vec![ash::ext::shader_object::NAME.as_ptr()]
    };
    let mut feature = maintenance8::Features::new(m8);
    let core = vk::PhysicalDeviceFeatures::default();
    let dci = vk::DeviceCreateInfo::default().enabled_extension_names(&exts).enabled_features(&core).push_next(&mut feature);
    digest_of(&dci).expect("sized")
}

/// A made-up report that offers VK_KHR_maintenance8 (or, `offered` false, one that has neither the feature nor the extension).
fn report_offering_maintenance8(offered: bool) -> crate::gpu::offer::Report {
    let mut report = crate::gpu::offer::Report::everything();
    report.features.maintenance8 = offered;
    if offered {
        report.extensions.insert("VK_KHR_maintenance8".into());
    } else {
        report.extensions.remove("VK_KHR_maintenance8");
    }
    report
}

/// The digest the device creation makes from `report`: the one function every process kind (the store tool, the saved-frame replay, the
/// live frame, a test build) calls. At the base the replay and live processes enabled maintenance8 and the tool did not
/// (`vk::init` branched on the process), so the tool wrote its store under another identity folder than the replay opened (the pm3dra replay:
/// strict loaded 0 of 557 graphics and 0 of 494 compute).
fn digest_of_creation(report: &crate::gpu::offer::Report) -> Vec<u8> {
    digest_with_maintenance8(maintenance8_enabled(report))
}

#[test]
fn the_store_tool_and_the_replay_share_one_device_digest() {
    let offering = report_offering_maintenance8(true);
    assert!(offering.depth_color_copy());
    let (tool, replay, live) = (digest_of_creation(&offering), digest_of_creation(&offering), digest_of_creation(&offering));
    assert_eq!(tool, replay, "one report, one digest, whatever process makes the device");
    assert_eq!(replay, live);
    // The offered extension is in the digest (so a store of a device that offers it is not read by one that does not).
    let not_offering = report_offering_maintenance8(false);
    assert!(!not_offering.depth_color_copy());
    assert_eq!(digest_of_creation(&not_offering), digest_with_maintenance8(false), "a device that does not offer it makes none");
    assert_ne!(tool, digest_of_creation(&not_offering));
    assert_eq!(tool, digest_with_maintenance8(true));
}

/// Each way a report fails to offer VK_KHR_maintenance8 (the feature alone, the extension alone, Vulkan 1.0) leaves it off.
#[test]
fn maintenance8_needs_the_feature_the_extension_and_vulkan_1_1() {
    let on = report_offering_maintenance8(true);
    assert!(maintenance8_enabled(&on));
    let mut no_feature = on.clone();
    no_feature.features.maintenance8 = false;
    let mut no_extension = on.clone();
    no_extension.extensions.remove("VK_KHR_maintenance8");
    let mut v10 = on.clone();
    v10.api_version = vk::API_VERSION_1_0;
    for report in [no_feature, no_extension, v10] {
        assert!(!maintenance8_enabled(&report));
    }
}
