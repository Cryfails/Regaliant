//! T freezes the *enabled* offer and the bytes from the final Vulkan
//! create chain together. U supplies DeviceNeeds before selection. Pass
//! that declaration to preparation, replay and live startup alike. Helpers
//! must not load an SDK just to reconstruct a feature list.
//! Use the same extension set, mutable descriptor flag and feature slots
//! for creation and digest. Do not hash requests, device names or switches.

use crate::gpu::{offer::Offer, offer_modes::Modes};
use ash::vk;
use std::ffi::CString;
use std::sync::Arc;

/// What the device must enable for the prepared upscalers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeviceNeeds {
    pub extensions: Vec<CString>,
    /// VK_EXT_mutable_descriptor_type's feature.
    pub mutable_descriptor: bool,
    /// Vulkan 1.0-1.3 features by name (`apply_features`).
    pub features: Vec<String>,
}

impl DeviceNeeds {
    /// T checks the final declaration before linking the device chain.
    /// Do not silently drop a new SDK field or hash an unfulfilled request.
    /// Read through the same slot map used to enable the features.
    pub(crate) fn verify(
        &self,
        core: &mut vk::PhysicalDeviceFeatures,
        f11: &mut vk::PhysicalDeviceVulkan11Features<'_>,
        f12: &mut vk::PhysicalDeviceVulkan12Features<'_>,
        f13: &mut vk::PhysicalDeviceVulkan13Features<'_>,
        mutable_descriptor: bool,
        extension_enabled: impl Fn(&std::ffi::CStr) -> bool,
    ) -> Result<(), &'static str> {
        if self.mutable_descriptor && !mutable_descriptor || self.extensions.iter().any(|name| !extension_enabled(name))
        {
            return Err("native_device_extension_missing");
        }
        for name in &self.features {
            let slot = feature_slot(core, f11, f12, f13, name).ok_or("native_device_feature_unknown")?;
            if *slot == vk::FALSE {
                return Err("native_device_feature_missing");
            }
        }
        Ok(())
    }
}

/// A feature the port knows, by its Vulkan name: its field in the 1.0 to
/// 1.3 feature structures.
pub(crate) fn feature_slot<'a>(
    f10: &'a mut vk::PhysicalDeviceFeatures,
    f11: &'a mut vk::PhysicalDeviceVulkan11Features<'_>,
    f12: &'a mut vk::PhysicalDeviceVulkan12Features<'_>,
    f13: &'a mut vk::PhysicalDeviceVulkan13Features<'_>,
    name: &str,
) -> Option<&'a mut vk::Bool32> {
    Some(match name {
        "shaderInt16" => &mut f10.shader_int16,
        "storageBuffer16BitAccess" => &mut f11.storage_buffer16_bit_access,
        "uniformAndStorageBuffer16BitAccess" => &mut f11.uniform_and_storage_buffer16_bit_access,
        "timelineSemaphore" => &mut f12.timeline_semaphore,
        "descriptorIndexing" => &mut f12.descriptor_indexing,
        "bufferDeviceAddress" => &mut f12.buffer_device_address,
        "shaderFloat16" => &mut f12.shader_float16,
        "shaderStorageBufferArrayNonUniformIndexing" => &mut f12.shader_storage_buffer_array_non_uniform_indexing,
        "subgroupSizeControl" => &mut f13.subgroup_size_control,
        "computeFullSubgroups" => &mut f13.compute_full_subgroups,
        _ => return None,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ShaderBackend {
    Objects { uuid: [u8; vk::UUID_SIZE], version: u32 },
    Pipelines,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BindingBackend {
    Indexed,
    Sets,
}

/// The existing store's exact compatibility fields. Zero shader UUID is
/// reserved for pipelines. It never authorizes a shader-object key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StoreIdentity {
    pub uuid: [u8; vk::UUID_SIZE],
    pub binary_version: u32,
    pub pipeline_cache_uuid: [u8; vk::UUID_SIZE],
    pub modes: u64,
}

/// N, K, S and U borrow this one immutable T snapshot. The enabled
/// offer contains limits and shader permissions, not a hardware wish list.
/// The canonical bytes include the full core and extension feature chain.
pub(crate) struct DeviceProfile {
    pub offer: Offer,
    pub modes: Modes,
    pub enabled: Arc<[u8]>,
    pub upscaler: DeviceNeeds,
    pub shaders: ShaderBackend,
    pub bindings: BindingBackend,
}

impl DeviceProfile {
    /// Once at startup. No second store-specific feature enumeration.
    pub(crate) fn identity(&self) -> Result<StoreIdentity, &'static str> {
        if self.enabled.is_empty() {
            return Err("store_device_features_unreadable");
        }
        let report = &self.offer.report;
        let (uuid, version) = match self.shaders {
            ShaderBackend::Objects { uuid, version } => {
                if uuid == [0; vk::UUID_SIZE]
                    || report.shader_binary_uuid != Some(uuid)
                    || !report.features.shader_object
                    || !report.extensions.contains("VK_EXT_shader_object")
                {
                    return Err("store_shader_binary_uuid_unavailable");
                }
                (uuid, version)
            }
            ShaderBackend::Pipelines => ([0; vk::UUID_SIZE], 0),
        };
        Ok(StoreIdentity::derive(
            uuid,
            version,
            report.pipeline_cache_uuid,
            self.modes.digest_bits(),
            &self.offer,
            &self.enabled,
        ))
    }

    pub(crate) fn require_store(&self, stored: &StoreIdentity) -> Result<(), &'static str> {
        if self.identity()? == *stored {
            Ok(())
        } else {
            Err("store_device_identity_mismatch")
        }
    }
}
