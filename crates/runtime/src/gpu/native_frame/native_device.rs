//! The native renderer and preparation tools share one enabled Vulkan profile.

use super::hostlife::vk_lost;
use super::resource::{BindingBackend, DeviceNeeds, DeviceProfile, NativeDevice, ShaderBackend};
use crate::gpu::{offer::Offer, offer_modes::Modes, vk as runtime_vk};
use ash::vk;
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

/// The host owns renderer activity. The process Vulkan context also serves
/// platform services, so the host's shutdown releases its lease after drain.
#[derive(Default)]
pub(crate) struct RuntimeDevice {
    adapter: Option<runtime_vk::SelectedAdapter>,
    active: bool,
    drained: bool,
}

impl RuntimeDevice {
    pub(crate) fn for_adapter(adapter: runtime_vk::SelectedAdapter) -> Self {
        Self { adapter: Some(adapter), ..Self::default() }
    }
}

impl NativeDevice for RuntimeDevice {
    fn start(&mut self, needs: &DeviceNeeds) -> Result<Arc<DeviceProfile>, &'static str> {
        if LEASE.swap(true, Ordering::AcqRel) {
            return Err("native_device_already_active");
        }
        let profile = runtime_vk::init_native_on(needs, self.adapter.take())
            .map_err(|error| {
                crate::warn!("native Vulkan device: {error}");
                match error.split(':').next().unwrap_or_default() {
                    "native_device_extension_missing" => "native_device_extension_missing",
                    "native_device_feature_missing" => "native_device_feature_missing",
                    "native_device_feature_unknown" => "native_device_feature_unknown",
                    "native_device_request_mismatch" => "native_device_request_mismatch",
                    "native_device_already_started_in_reference_mode" => {
                        "native_device_already_started_in_reference_mode"
                    }
                    "store_device_features_unreadable" => "store_device_features_unreadable",
                    _ => "native_device_unavailable",
                }
            })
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
