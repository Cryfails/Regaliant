//! The depth and stencil formats a target is made as, on the device that is there (covdbz2, rows COVDBZ-0002).
//!
//! The game's DB_Z_INFO.FORMAT and DB_STENCIL_INFO.FORMAT name a guest element (`format_table::depth_target_pc`: Z_16, Z_24, Z_32_FLOAT, each
//! with or without the 8-bit stencil plane). The Vulkan format that holds it is the one whose depth aspect copies as that element (Vulkan,
//! Copies, Table 1, "Depth/Stencil Aspect Copy": the depth aspect of D16_UNORM and D16_UNORM_S8_UINT is D16_UNORM, of X8_D24_UNORM_PACK32 and
//! D24_UNORM_S8_UINT it is X8_D24_UNORM_PACK32, of D32_SFLOAT and D32_SFLOAT_S8_UINT it is D32_SFLOAT; the stencil aspect of every one is
//! S8_UINT), so the guest planes copy byte for byte and the held format is the guest format itself.
//!
//! A device fact enters as what the device offers (owner G372): Vulkan, Formats, "Mandatory Format Support" lists D16_UNORM, and one of
//! X8_D24_UNORM_PACK32 or D32_SFLOAT, and one of D24_UNORM_S8_UINT or D32_SFLOAT_S8_UINT, as depth-stencil attachments; D16_UNORM_S8_UINT,
//! X8_D24_UNORM_PACK32 and D24_UNORM_S8_UINT are optional. The formats the engine has always made (D16_UNORM, D32_SFLOAT,
//! D32_SFLOAT_S8_UINT) keep the image creation's own feature check (`image_format_usage`). The optional ones are asked here, once per
//! process, with the features a target needs (attachment, sampled, both transfers). A format the device does not offer is the named stop
//! `depth_format_unoffered`, before any image is made: an image is never made of a format the device does not offer.
//!
//! Not built (named, for the lead): the fallbacks that hold a guest depth in another Vulkan format (a 24-bit unorm in D32_SFLOAT, a 16-bit
//! one in D32 or D24, the stencil of a combined format in another) need a per-aspect conversion at upload, guest sync, refill and alias; that
//! is one mechanism of its own ("depth held in another format"), and the 24-bit one is lossy (a 24-bit unorm is not a float).
//!
//! Cost: one match per depth target bind; five format-property queries once per process.

use super::*;

/// The named stop of a depth format the device does not offer for an attachment.
pub const DEPTH_FORMAT_UNOFFERED: &str = "depth_format_unoffered";

/// What the device offers of the optional depth formats, each with the features of a target (attachment, sampled, transfers).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct DepthOffer {
    pub d16_s8: bool,
    pub x8_d24: bool,
    pub d24_s8: bool,
}

impl DepthOffer {
    /// No optional format (before any device exists, and a made-up report of a device with none).
    pub const NONE: DepthOffer = DepthOffer { d16_s8: false, x8_d24: false, d24_s8: false };
    /// Every optional format.
    pub const ALL: DepthOffer = DepthOffer { d16_s8: true, x8_d24: true, d24_s8: true };
}

/// The features a depth target needs of its format (Vulkan, `VkFormatFeatureFlagBits`).
pub fn required() -> vk::FormatFeatureFlags {
    vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT | vk::FormatFeatureFlags::SAMPLED_IMAGE
        | vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST
}

/// The offer of a device report: `features` is `optimalTilingFeatures` of a format. Made-up reports build tests from this.
pub fn offer_of(features: impl Fn(vk::Format) -> vk::FormatFeatureFlags) -> DepthOffer {
    let has = |f| features(f).contains(required());
    DepthOffer {
        d16_s8: has(vk::Format::D16_UNORM_S8_UINT),
        x8_d24: has(vk::Format::X8_D24_UNORM_PACK32),
        d24_s8: has(vk::Format::D24_UNORM_S8_UINT),
    }
}

/// The offer of this process's device (asked once); `NONE` where no device exists (a unit test that builds none).
pub fn current() -> DepthOffer {
    static OFFER: std::sync::OnceLock<DepthOffer> = std::sync::OnceLock::new();
    if !crate::gpu::offer_modes::known() {
        return DepthOffer::NONE;
    }
    *OFFER.get_or_init(|| {
        let c = ctx();
        offer_of(|f| unsafe { c.instance.get_physical_device_format_properties(c.pdev, f) }.optimal_tiling_features)
    })
}

/// The Vulkan format a target of guest format `guest` is held as under `offer`: the guest format itself where the device offers it, else the named
/// stop `depth_format_unoffered`.
pub fn held_with(guest: vk::Format, offer: &DepthOffer) -> Result<vk::Format, &'static str> {
    use vk::Format as F;
    let offered = match guest {
        F::D16_UNORM_S8_UINT => offer.d16_s8,
        F::X8_D24_UNORM_PACK32 => offer.x8_d24,
        F::D24_UNORM_S8_UINT => offer.d24_s8,
        // The formats the engine always made: the creation's own feature check decides (`image_format_usage`).
        _ => true,
    };
    if offered { Ok(guest) } else { Err(DEPTH_FORMAT_UNOFFERED) }
}

/// `held_with` the process's device.
pub fn held(guest: vk::Format) -> Result<vk::Format, &'static str> {
    match guest {
        vk::Format::D16_UNORM_S8_UINT | vk::Format::X8_D24_UNORM_PACK32 | vk::Format::D24_UNORM_S8_UINT => held_with(guest, &current()),
        _ => Ok(guest),
    }
}
