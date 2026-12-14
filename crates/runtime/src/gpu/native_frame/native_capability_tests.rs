//! Startup verification of enabled Vulkan requirements and store compatibility.

use super::resource::{BindingBackend, DeviceNeeds, DeviceProfile, ShaderBackend};
use crate::gpu::{
    offer::{Offer, Report},
    offer_modes::Modes,
    upscale,
};
use ash::vk;

#[cfg(test)]
#[path = "native_pc15_fixtures/mod.rs"]
mod native_pc15_fixtures;

#[test]
fn native_v_capability_vk_creation_and_digest_share_the_feature_chain() {
    let source = include_str!("../vk/mod.rs");
    let (_, init) = source.split_once("fn init_inner<").unwrap();
    let (init, _) = init.split_once("\n}").unwrap();
    let features = init.find("UpscalerFeatures::apply(&up_dev,").unwrap();
    let digest = init.find("device_digest(&dci)").unwrap();
    let creation = init.find("instance.create_device(pdev, &dci,").unwrap();
    assert!(features < digest && digest < creation);
}

#[test]
fn native_v_capability_requirements_reach_the_device_feature_slots() {
    let mut core = vk::PhysicalDeviceFeatures::default();
    let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let needs = DeviceNeeds {
        extensions: vec![c"VK_EXT_mutable_descriptor_type".into()],
        mutable_descriptor: true,
        features: vec!["shaderInt16".into(), "shaderFloat16".into()],
    };
    assert_eq!(
        needs.verify(&mut core, &mut f11, &mut f12, &mut f13, true, |_| true),
        Err("native_device_feature_missing")
    );
    upscale::apply_features(&mut core, &mut f11, &mut f12, &mut f13, &needs);
    assert_eq!(core.shader_int16, vk::TRUE);
    assert_eq!(f12.shader_float16, vk::TRUE);
    assert_eq!(f12.buffer_device_address, vk::FALSE);
    let mut verify = |mutable, extension| {
        needs.verify(&mut core, &mut f11, &mut f12, &mut f13, mutable, |name| {
            extension && name == c"VK_EXT_mutable_descriptor_type"
        })
    };
    assert_eq!(verify(true, true), Ok(()));
    assert_eq!(verify(false, true), Err("native_device_extension_missing"));
    assert_eq!(verify(true, false), Err("native_device_extension_missing"));
}

#[test]
fn native_v_capability_pipeline_profile_cannot_open_a_shader_object_store() {
    let mut report = Report::everything();
    let uuid = report.shader_binary_uuid.unwrap();
    let shaders = ShaderBackend::Objects { uuid, version: 3 };
    let profile = |report: Report, shaders, bindings| DeviceProfile {
        offer: Offer::from_report(report),
        modes: Modes::NONE,
        // An offline identity fixture. The Vulkan owner's digest tests
        // cover extraction from an actual create-info chain.
        enabled: [1, 2, 3].as_slice().into(),
        upscaler: DeviceNeeds::default(),
        shaders,
        bindings,
    };
    let objects = profile(report.clone(), shaders, BindingBackend::Indexed);
    let stored = objects.identity().unwrap();
    assert_eq!(objects.require_store(&stored), Ok(()));

    report.features.shader_object = false;
    report.extensions.remove("VK_EXT_shader_object");
    let unsupported = profile(report.clone(), shaders, BindingBackend::Indexed);
    assert_eq!(
        unsupported.identity(),
        Err("store_shader_binary_uuid_unavailable")
    );

    let pipelines = profile(report, ShaderBackend::Pipelines, BindingBackend::Sets);
    let pipeline_store = pipelines.identity().unwrap();
    assert_eq!(pipeline_store.uuid, [0; vk::UUID_SIZE]);
    assert_eq!(pipelines.require_store(&pipeline_store), Ok(()));
    assert_eq!(
        pipelines.require_store(&stored),
        Err("store_device_identity_mismatch")
    );
}
