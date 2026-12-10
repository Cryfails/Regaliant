//! `device_digest` and the device creation chain (`CreateChain`, `direct::Enable::chain`): the rule that every structure device creation
//! enables has a size in the digest, so a store build can state the device as created (`store::reuse::prefix`). A made-up device
//! report that offers every extension the engine asks for; no device is created. Cost: none per frame (device creation only).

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

/// A plain structure's bytes after the header.
fn body<T>(t: &T) -> Vec<u8> {
    // SAFETY: the bytes of a plain structure.
    let all = unsafe { std::slice::from_raw_parts((t as *const T).cast::<u8>(), std::mem::size_of::<T>()) };
    all[16..].to_vec()
}

fn digest_of(dci: &vk::DeviceCreateInfo<'_>) -> Option<Vec<u8>> {
    let app = vk::ApplicationInfo::default().application_name(c"dsport").engine_name(c"dsport").api_version(vk::API_VERSION_1_3);
    let exts = [ash::khr::surface::NAME.as_ptr()];
    // SAFETY: the create info's chain and arrays are alive for the call; the chain is made by this test.
    unsafe { device_digest(&app, &[], &exts, dci) }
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
    let mut local_read = vk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR::default();
    let mut nonseamless = vk::PhysicalDeviceNonSeamlessCubeMapFeaturesEXT::default();
    let mut bc = vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT::default();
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
    all_on(&mut local_read);
    all_on(&mut nonseamless);
    all_on(&mut bc);
    all_on(&mut stats);
    all_on(&mut m5);
    let mut pb_feat = pbin::Features { s_type: pbin::ST_FEATURES, p_next: std::ptr::null_mut(), pipeline_binaries: 1 };
    let mut pb_cache = pbin::CacheControl { s_type: pbin::ST_CACHE_CONTROL, p_next: std::ptr::null(), disable_internal_cache: 1 };
    let mut enabled = direct::Enable::from_report(|_| true, &core_all_on(), &limits(), direct::Report::all_on()).expect("a device that offers shader objects");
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
            local_read: Some(&mut local_read),
            nonseamless: Some(&mut nonseamless),
            bc_swizzle: Some(&mut bc),
            stats: Some(&mut stats),
            m5: Some(&mut m5),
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
        // early/late fragment tests, pixel interlock, fault, min lod, local read, non-seamless cube map, border colour swizzle, executable properties, maintenance5 (21 with the two
        // pipeline binaries structures) and the 13 of the shader-object device (with the line rasterization features). A structure added to device creation changes this number.
        assert_eq!(t.len(), 3 + 1 + 1 + 2 + 1 + 2 + 2 + 7 + 2 + 13, "chain: {t:?}");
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
    let core = core_all_on();
    let dci = vk::DeviceCreateInfo::default().enabled_features(&core).push_next(&mut unknown);
    assert!(digest_of(&dci).is_none());
}

/// Must change nothing: a chain without the list restart and depth bias structures has the digest bytes it had before they were sized
/// (the format written out here: the head, the lists, the queues, the core features, each structure's type and fields after the header).
#[test]
fn device_digest_of_a_chain_without_the_new_structures_is_unchanged() {
    let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut m5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
    let mut object = vk::PhysicalDeviceShaderObjectFeaturesEXT::default();
    let mut clip = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default();
    all_on(&mut f11);
    all_on(&mut f13);
    all_on(&mut m5);
    all_on(&mut object);
    f11.shader_draw_parameters = vk::FALSE;
    let (b11, b13, b5, bobj, bclip) = (body(&f11), body(&f13), body(&m5), body(&object), body(&clip));
    let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(2).queue_priorities(&[1.0, 0.5])];
    let core = core_all_on();
    let dci = vk::DeviceCreateInfo::default().queue_create_infos(&qci).enabled_features(&core);
    let mut dci = dci.push_next(&mut f11).push_next(&mut f13).push_next(&mut m5).push_next(&mut object).push_next(&mut clip);
    let got = digest_of(&dci).expect("sized");

    fn put(out: &mut Vec<u8>, b: &[u8]) {
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        out.extend_from_slice(b);
    }
    let mut want = b"DSA7V001".to_vec();
    put(&mut want, b"dsport");
    put(&mut want, b"dsport");
    want.extend_from_slice(&0u32.to_le_bytes());
    want.extend_from_slice(&0u32.to_le_bytes());
    want.extend_from_slice(&vk::API_VERSION_1_3.to_le_bytes());
    want.extend_from_slice(&0u32.to_le_bytes());
    want.extend_from_slice(&1u32.to_le_bytes());
    put(&mut want, ash::khr::surface::NAME.to_bytes());
    want.extend_from_slice(&0u32.to_le_bytes());
    want.extend_from_slice(&1u32.to_le_bytes());
    want.extend_from_slice(&2u32.to_le_bytes());
    want.extend_from_slice(&2u32.to_le_bytes());
    want.push(1);
    // SAFETY: the bytes of the core features.
    want.extend_from_slice(unsafe { std::slice::from_raw_parts((&core as *const vk::PhysicalDeviceFeatures).cast::<u8>(), std::mem::size_of::<vk::PhysicalDeviceFeatures>()) });
    // The chain is in the order of `push_next`'s prepending: last pushed first.
    let mut tail = |ty: vk::StructureType, b: &[u8]| {
        want.extend_from_slice(&ty.as_raw().to_le_bytes());
        want.extend_from_slice(b);
    };
    tail(vk::PhysicalDeviceDepthClipEnableFeaturesEXT::STRUCTURE_TYPE, &bclip);
    tail(vk::PhysicalDeviceShaderObjectFeaturesEXT::STRUCTURE_TYPE, &bobj);
    tail(vk::PhysicalDeviceMaintenance5FeaturesKHR::STRUCTURE_TYPE, &b5);
    tail(vk::PhysicalDeviceVulkan13Features::STRUCTURE_TYPE, &b13);
    tail(vk::PhysicalDeviceVulkan11Features::STRUCTURE_TYPE, &b11);
    assert_eq!(got, want);
    // The same chain with the two new structures in front has the same bytes after their two records, the new records sized by their types.
    let mut lr = vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT::default().primitive_topology_list_restart(true);
    let mut bias = vk::PhysicalDeviceDepthBiasControlFeaturesEXT::default().depth_bias_control(true).float_representation(true);
    dci = dci.push_next(&mut lr).push_next(&mut bias);
    let with = digest_of(&dci).expect("both sized");
    let extra = 8 + (std::mem::size_of::<vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT>() - 16) + (std::mem::size_of::<vk::PhysicalDeviceDepthBiasControlFeaturesEXT>() - 16);
    assert_eq!(with.len(), got.len() + extra);
    let head = got.len() - (4 + bclip.len() + 4 + bobj.len() + 4 + b5.len() + 4 + b13.len() + 4 + b11.len());
    assert_eq!(with[..head], got[..head]);
    assert_eq!(with[with.len() - (got.len() - head)..], got[head..]);
}

/// Every value of the new structures is in the digest: a device created without the extension, with it and with one feature off all differ.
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
    let all = [digest(None, None), digest(Some(false), None), digest(Some(true), None), digest(None, Some(false)), digest(None, Some(true)), digest(Some(true), Some(true))];
    for i in 0..all.len() {
        for j in i + 1..all.len() {
            assert_ne!(all[i], all[j], "{i} and {j}");
        }
    }
}
