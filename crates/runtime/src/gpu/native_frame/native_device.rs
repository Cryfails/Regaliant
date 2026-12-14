//! The native renderer and preparation tools share one enabled Vulkan profile.

use super::hostlife::vk_lost;
use super::resource::{BindingBackend, DeviceNeeds, DeviceProfile, NativeDevice, ShaderBackend, feature_slot};
use crate::gpu::{offer::Offer, offer_modes::Modes, vk as runtime_vk};
use ash::vk;
use std::ffi::CString;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

static LEASE: AtomicBool = AtomicBool::new(false);

pub(crate) fn profile(
    mut offer: Offer,
    modes: Modes,
    enabled: Arc<[u8]>,
    upscaler: DeviceNeeds,
    objects: Option<([u8; vk::UUID_SIZE], u32)>,
    indexed: bool,
) -> DeviceProfile {
    let shaders = match objects {
        Some((uuid, version))
            if uuid != [0; vk::UUID_SIZE]
                && offer.report.features.shader_object
                && offer.report.extensions.contains("VK_EXT_shader_object")
                && offer.report.shader_binary_uuid == Some(uuid) =>
        {
            ShaderBackend::Objects { uuid, version }
        }
        _ => ShaderBackend::Pipelines,
    };
    offer.report.features.shader_object = objects.is_some();
    let bindings = if indexed {
        BindingBackend::Indexed
    } else {
        BindingBackend::Sets
    };
    DeviceProfile {
        offer,
        modes,
        enabled,
        upscaler,
        shaders,
        bindings,
    }
}

pub(crate) fn verify_existing(
    profile: &DeviceProfile,
    incoming: &DeviceNeeds,
) -> Result<(), &'static str> {
    let enabled = &profile.upscaler;
    if incoming.mutable_descriptor != enabled.mutable_descriptor
        || incoming
            .extensions
            .iter()
            .any(|ext| !enabled.extensions.contains(ext))
        || enabled
            .extensions
            .iter()
            .any(|ext| !incoming.extensions.contains(ext))
        || incoming
            .features
            .iter()
            .any(|feature| !enabled.features.contains(feature))
        || enabled
            .features
            .iter()
            .any(|feature| !incoming.features.contains(feature))
    {
        return Err("native_device_request_mismatch");
    }
    Ok(())
}

/// Public Streamline 2.14.16 feature names (sl_helpers_vk.h), plus the core
/// fields used by FidelityFX and XeSS.
/// SDK probes and device creation use the same slots.
pub(crate) fn upscaler_feature_slot<'a>(
    core: &'a mut vk::PhysicalDeviceFeatures,
    f11: &'a mut vk::PhysicalDeviceVulkan11Features<'_>,
    f12: &'a mut vk::PhysicalDeviceVulkan12Features<'_>,
    f13: &'a mut vk::PhysicalDeviceVulkan13Features<'_>,
    name: &str,
) -> Option<&'a mut vk::Bool32> {
    Some(match name {
        "shaderStorageImageWriteWithoutFormat" => &mut core.shader_storage_image_write_without_format,
        "shaderStorageImageReadWithoutFormat" => &mut core.shader_storage_image_read_without_format,
        "storagePushConstant16" => &mut f11.storage_push_constant16,
        "storageInputOutput16" => &mut f11.storage_input_output16,
        "multiview" => &mut f11.multiview,
        "multiviewGeometryShader" => &mut f11.multiview_geometry_shader,
        "multiviewTessellationShader" => &mut f11.multiview_tessellation_shader,
        "variablePointersStorageBuffer" => &mut f11.variable_pointers_storage_buffer,
        "variablePointers" => &mut f11.variable_pointers,
        "protectedMemory" => &mut f11.protected_memory,
        "samplerYcbcrConversion" => &mut f11.sampler_ycbcr_conversion,
        "shaderDrawParameters" => &mut f11.shader_draw_parameters,
        "samplerMirrorClampToEdge" => &mut f12.sampler_mirror_clamp_to_edge,
        "drawIndirectCount" => &mut f12.draw_indirect_count,
        "storageBuffer8BitAccess" => &mut f12.storage_buffer8_bit_access,
        "uniformAndStorageBuffer8BitAccess" => &mut f12.uniform_and_storage_buffer8_bit_access,
        "storagePushConstant8" => &mut f12.storage_push_constant8,
        "shaderBufferInt64Atomics" => &mut f12.shader_buffer_int64_atomics,
        "shaderSharedInt64Atomics" => &mut f12.shader_shared_int64_atomics,
        "shaderInt8" => &mut f12.shader_int8,
        "shaderInputAttachmentArrayDynamicIndexing" => &mut f12.shader_input_attachment_array_dynamic_indexing,
        "shaderUniformTexelBufferArrayDynamicIndexing" => &mut f12.shader_uniform_texel_buffer_array_dynamic_indexing,
        "shaderStorageTexelBufferArrayDynamicIndexing" => &mut f12.shader_storage_texel_buffer_array_dynamic_indexing,
        "shaderUniformBufferArrayNonUniformIndexing" => &mut f12.shader_uniform_buffer_array_non_uniform_indexing,
        "shaderSampledImageArrayNonUniformIndexing" => &mut f12.shader_sampled_image_array_non_uniform_indexing,
        "shaderStorageImageArrayNonUniformIndexing" => &mut f12.shader_storage_image_array_non_uniform_indexing,
        "shaderInputAttachmentArrayNonUniformIndexing" => &mut f12.shader_input_attachment_array_non_uniform_indexing,
        "shaderUniformTexelBufferArrayNonUniformIndexing" => &mut f12.shader_uniform_texel_buffer_array_non_uniform_indexing,
        "shaderStorageTexelBufferArrayNonUniformIndexing" => &mut f12.shader_storage_texel_buffer_array_non_uniform_indexing,
        "descriptorBindingUniformBufferUpdateAfterBind" => &mut f12.descriptor_binding_uniform_buffer_update_after_bind,
        "descriptorBindingSampledImageUpdateAfterBind" => &mut f12.descriptor_binding_sampled_image_update_after_bind,
        "descriptorBindingStorageImageUpdateAfterBind" => &mut f12.descriptor_binding_storage_image_update_after_bind,
        "descriptorBindingStorageBufferUpdateAfterBind" => &mut f12.descriptor_binding_storage_buffer_update_after_bind,
        "descriptorBindingUniformTexelBufferUpdateAfterBind" => &mut f12.descriptor_binding_uniform_texel_buffer_update_after_bind,
        "descriptorBindingStorageTexelBufferUpdateAfterBind" => &mut f12.descriptor_binding_storage_texel_buffer_update_after_bind,
        "descriptorBindingUpdateUnusedWhilePending" => &mut f12.descriptor_binding_update_unused_while_pending,
        "descriptorBindingPartiallyBound" => &mut f12.descriptor_binding_partially_bound,
        "descriptorBindingVariableDescriptorCount" => &mut f12.descriptor_binding_variable_descriptor_count,
        "runtimeDescriptorArray" => &mut f12.runtime_descriptor_array,
        "samplerFilterMinmax" => &mut f12.sampler_filter_minmax,
        "scalarBlockLayout" => &mut f12.scalar_block_layout,
        "imagelessFramebuffer" => &mut f12.imageless_framebuffer,
        "uniformBufferStandardLayout" => &mut f12.uniform_buffer_standard_layout,
        "shaderSubgroupExtendedTypes" => &mut f12.shader_subgroup_extended_types,
        "separateDepthStencilLayouts" => &mut f12.separate_depth_stencil_layouts,
        "hostQueryReset" => &mut f12.host_query_reset,
        "bufferDeviceAddressCaptureReplay" => &mut f12.buffer_device_address_capture_replay,
        "bufferDeviceAddressMultiDevice" => &mut f12.buffer_device_address_multi_device,
        "vulkanMemoryModel" => &mut f12.vulkan_memory_model,
        "vulkanMemoryModelDeviceScope" => &mut f12.vulkan_memory_model_device_scope,
        "vulkanMemoryModelAvailabilityVisibilityChains" => &mut f12.vulkan_memory_model_availability_visibility_chains,
        "shaderOutputViewportIndex" => &mut f12.shader_output_viewport_index,
        "shaderOutputLayer" => &mut f12.shader_output_layer,
        "subgroupBroadcastDynamicId" => &mut f12.subgroup_broadcast_dynamic_id,
        "robustImageAccess" => &mut f13.robust_image_access,
        "inlineUniformBlock" => &mut f13.inline_uniform_block,
        "descriptorBindingInlineUniformBlockUpdateAfterBind" => &mut f13.descriptor_binding_inline_uniform_block_update_after_bind,
        "pipelineCreationCacheControl" => &mut f13.pipeline_creation_cache_control,
        "privateData" => &mut f13.private_data,
        "shaderDemoteToHelperInvocation" => &mut f13.shader_demote_to_helper_invocation,
        "shaderTerminateInvocation" => &mut f13.shader_terminate_invocation,
        "synchronization2" => &mut f13.synchronization2,
        "textureCompressionASTC_HDR" => &mut f13.texture_compression_astc_hdr,
        "shaderZeroInitializeWorkgroupMemory" => &mut f13.shader_zero_initialize_workgroup_memory,
        "dynamicRendering" => &mut f13.dynamic_rendering,
        "shaderIntegerDotProduct" => &mut f13.shader_integer_dot_product,
        "maintenance4" => &mut f13.maintenance4,
        _ => return feature_slot(core, f11, f12, f13, name),
    })
}

/// The host owns renderer activity. The process Vulkan context also serves
/// platform services, so the host's shutdown releases its lease after drain.
#[derive(Default)]
pub(crate) struct RuntimeDevice {
    startup: Startup,
    active: bool,
    drained: bool,
}

#[derive(Default)]
enum Startup {
    #[default]
    Automatic,
    Selected(runtime_vk::SelectedAdapter),
    Consumed,
}

impl RuntimeDevice {
    /// Give U the selected instance and adapter before `start` creates its device.
    pub(crate) fn select(
        instance_extensions: impl FnOnce(&[vk::ExtensionProperties]) -> Vec<CString>,
    ) -> Result<Self, &'static str> {
        let selected = runtime_vk::select_native_adapter(instance_extensions).map_err(startup_error)?;
        Ok(Self { startup: Startup::Selected(selected), ..Self::default() })
    }

    pub(crate) fn selected_adapter(&self) -> Option<(&ash::Instance, vk::PhysicalDevice)> {
        match &self.startup {
            Startup::Selected(adapter) => Some(adapter.handles()),
            _ => None,
        }
    }
}

fn startup_error(error: String) -> &'static str {
    crate::warn!("native Vulkan device: {error}");
    match error.split(':').next().unwrap_or_default() {
        "native_instance_extension_missing" => "native_instance_extension_missing",
        "native_device_extension_missing" => "native_device_extension_missing",
        "native_device_extension_incompatible" => "native_device_extension_incompatible",
        "native_device_feature_missing" => "native_device_feature_missing",
        "native_device_feature_unknown" => "native_device_feature_unknown",
        "native_device_request_mismatch" => "native_device_request_mismatch",
        "native_device_already_created" => "native_device_already_created",
        "native_device_already_started_in_reference_mode" => "native_device_already_started_in_reference_mode",
        "store_device_features_unreadable" => "store_device_features_unreadable",
        _ => "native_device_unavailable",
    }
}

impl NativeDevice for RuntimeDevice {
    fn start(&mut self, needs: &DeviceNeeds) -> Result<Arc<DeviceProfile>, &'static str> {
        if matches!(self.startup, Startup::Consumed) {
            return Err("native_device_selection_consumed");
        }
        if LEASE.swap(true, Ordering::AcqRel) {
            return Err("native_device_already_active");
        }
        let started = match std::mem::take(&mut self.startup) {
            Startup::Selected(adapter) => {
                self.startup = Startup::Consumed;
                runtime_vk::init_native_selected(adapter, needs)
            }
            Startup::Automatic => runtime_vk::init_native(needs),
            Startup::Consumed => unreachable!("the consumed selection was rejected"),
        };
        let profile = started
            .map_err(startup_error)
            .and_then(|()| runtime_vk::device_profile().map(Arc::clone));
        let profile = match profile {
            Ok(profile) => profile,
            Err(error) => {
                LEASE.store(false, Ordering::Release);
                return Err(error);
            }
        };
        self.active = true;
        self.drained = false;
        Ok(profile)
    }

    fn drain(&mut self) -> Result<(), &'static str> {
        if !self.active || self.drained {
            return Ok(());
        }
        // NativeHost has stopped and joined the workers which access queues.
        unsafe {
            runtime_vk::ctx()
                .device
                .device_wait_idle()
                .map_err(vk_lost("vkDeviceWaitIdle"))
        }
        .map_err(|_| "native_device_drain_failed")?;
        self.drained = true;
        Ok(())
    }

    fn shutdown(&mut self) -> Result<(), &'static str> {
        if self.active {
            self.drain()?;
            self.active = false;
            LEASE.store(false, Ordering::Release);
        }
        Ok(())
    }
}

#[test]
fn pc8_selected_adapter_is_the_adapter_used_to_make_the_device() {
    if !crate::mem::test_state::isolated(concat!(module_path!(), "::pc8_selected_adapter_is_the_adapter_used_to_make_the_device")) {
        return;
    }
    let missing = RuntimeDevice::select(|_| vec![c"VK_REGALIANT_missing_test_extension".to_owned()]);
    assert_eq!(missing.err(), Some("native_instance_extension_missing"));

    let mut runtime = RuntimeDevice::select(|_| vec![ash::khr::surface::NAME.to_owned()]).unwrap();
    let (instance, adapter) = runtime.selected_adapter().unwrap();
    let selected_instance = instance.handle();
    let needs = DeviceNeeds {
        extensions: vec![ash::khr::swapchain::NAME.to_owned()],
        features: vec!["dynamicRendering".into()],
        ..DeviceNeeds::default()
    };
    assert!(runtime_vk::device_profile().is_err());
    let profile = runtime.start(&needs).unwrap();
    assert_eq!(profile.upscaler, needs);
    assert_eq!(runtime_vk::ctx().instance.handle(), selected_instance);
    assert_eq!(runtime_vk::ctx().pdev, adapter);
    assert!(runtime.selected_adapter().is_none());
    runtime.shutdown().unwrap();
    assert_eq!(runtime.start(&needs).err(), Some("native_device_selection_consumed"));
}
