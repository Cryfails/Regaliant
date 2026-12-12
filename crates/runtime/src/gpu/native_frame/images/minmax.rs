//! The caller-side proofs of two S# bits the sampler decode reads under a proof (`rres_sampler::SampleUses`): a min or max FILTER_MODE
//! (`minmax_proof`) and SKIP_DEGAMMA (`no_srgb_proof`). Pure functions of the S# words, the T#s the sampler is used with and a device report.
//!
//! Sources. RDNA2 ISA Table 46 (S#): "filter_mode ... 0 = Blend (lerp); 1 = min, 2 = max", "skip degamma ... disabled degamma (sRGBLinear)
//! conversion". Vulkan: `VkSamplerReductionModeCreateInfo` (core 1.2); VUID-VkSamplerCreateInfo-pNext-06726 (without `samplerFilterMinmax` the
//! reduction mode must be WEIGHTED_AVERAGE); formats chapter "VkImage can be used as a sampled image with a min or max VkSamplerReductionMode"
//! (`VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT`); `VkPhysicalDeviceVulkan12Properties::filterMinmaxImageComponentMapping` ("true if
//! the implementation supports non-identity component mapping of the image when doing min/max filtering").
//!
//! Cost: nothing per draw or dispatch. A pass over the S#'s resolved T#s once per stage build, only for an S# whose FILTER_MODE is 1 or 2 over a
//! footprint of more than one texel (one cached-by-driver `vkGetPhysicalDeviceFormatProperties` per T# format) or whose skip_degamma bit is set.

use super::vkformat;
use super::Tsharp;
use crate::gpu::native_pass::rres_sampler::{self as rs, Minmax, SamplerCaps};
use ash::vk;

/// The identity DST_SEL (X, Y, Z, W = 4, 5, 6, 7; RDNA2 ISA Table 45).
const IDENTITY_DST_SEL: u16 = 0xfac;

/// What the device offers for a min or max reduction: the two facts the proof reads (a made-up report in a test).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MinmaxDevice {
    /// `samplerFilterMinmax` is enabled (`vk::sampler_filter_minmax`).
    pub sampler_filter_minmax: bool,
    /// `filterMinmaxImageComponentMapping` (`vk::filter_minmax_mapping`).
    pub component_mapping: bool,
}

impl MinmaxDevice {
    /// The device of this process.
    pub fn of_process() -> Self {
        Self { sampler_filter_minmax: crate::gpu::vk::sampler_filter_minmax(), component_mapping: crate::gpu::vk::filter_minmax_mapping() }
    }
}

/// What `SampleUses::minmax` is for the S# `s` used with the T#s `ts` (None: a T# the CPU does not hold). `all_plain`: every use is a plain
/// `image_sample` (no gather, no get_lod; the spec text on gathers through a reduction sampler was not read, so a gather is not proved).
/// `Unproven` for an S# that needs no proof, so the memo key of every other sampler is unchanged.
pub fn minmax_proof<'a>(
    s: [u32; 4], caps: SamplerCaps, device: MinmaxDevice, all_plain: bool, ts: impl IntoIterator<Item = Option<&'a [u32; 8]>>,
) -> Minmax {
    if rs::reduction_of(s, caps) == rs::Reduction::Average {
        return Minmax::Unproven;
    }
    if !device.sampler_filter_minmax {
        return Minmax::NoDevice;
    }
    // An sRGB twin view (force_degamma) is a view in another format than the T#'s own: not proved here.
    if !all_plain || rs::force_degamma(s) {
        return Minmax::Unproven;
    }
    let mut any = false;
    for t in ts {
        let Some(t) = t else { return Minmax::Unproven };
        any = true;
        let tsharp = Tsharp::decode(t);
        let Ok(nf) = vkformat::resolve(tsharp.format) else { return Minmax::Unproven };
        // A depth T# is viewed through its depth plane (a format of its own family): not proved here.
        if !vkformat::depth_family(nf.format).is_empty() {
            return Minmax::Unproven;
        }
        if !vkformat::format_features(nf.format).contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_MINMAX) {
            return Minmax::Unproven;
        }
        if vkformat::view_dst_sel(&tsharp) & 0xfff != IDENTITY_DST_SEL && !device.component_mapping {
            return Minmax::Unproven;
        }
    }
    if any { Minmax::Views } else { Minmax::Unproven }
}

/// Whether the S# `skip_degamma` bit has nothing to disable: set, and every image the S# samples is a T# the CPU holds whose view format is not
/// sRGB encoded (`SampleUses::no_srgb_views`). False for an S# without the bit, so the memo key of every other sampler is unchanged.
pub fn no_srgb_proof<'a>(s: [u32; 4], ts: impl IntoIterator<Item = Option<&'a [u32; 8]>>) -> bool {
    if !rs::skip_degamma(s) {
        return false;
    }
    let mut any = false;
    for t in ts {
        let Some(t) = t else { return false };
        any = true;
        if super::view_format_is_srgb(t) {
            return false;
        }
    }
    any
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    const CAPS: SamplerCaps = SamplerCaps { mirror_once: true, max_lod_bias: 15.0, max_anisotropy: 16.0, anisotropy: true, non_seamless: false };
    /// Bilinear mag and min, linear mips: a footprint of more than one texel. FILTER_MODE 1 (min).
    const MIN_S: [u32; 4] = [1 << 29, 0, (2 << 26) | (1 << 22) | (1 << 20), 0];
    const MAX_S: [u32; 4] = [2 << 29, 0, (2 << 26) | (1 << 22) | (1 << 20), 0];
    const ON: MinmaxDevice = MinmaxDevice { sampler_filter_minmax: true, component_mapping: false };

    /// A T# of FORMAT 56 (8_8_8_8_UNORM, R8G8B8A8_UNORM) with the given DST_SEL.
    fn t(format: u32, dst_sel: u32) -> [u32; 8] {
        let mut t = [0u32; 8];
        t[1] = format << 20;
        t[3] = dst_sel;
        t
    }

    fn report(features: vk::FormatFeatureFlags) {
        let mut map = HashMap::new();
        map.insert(vk::Format::R8G8B8A8_UNORM, features);
        vkformat::made_up_device(Some((true, map)));
    }

    /// The proof is `Views` only when the device has `samplerFilterMinmax`, every use is plain, and every T# format offers
    /// `SAMPLED_IMAGE_FILTER_MINMAX` (made-up device reports); a missing fact is the named `NoDevice` or `Unproven`.
    #[test]
    fn minmax_proof_follows_the_device_report() {
        let ok = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_MINMAX;
        let tex = t(56, 0xfac);
        for s in [MIN_S, MAX_S] {
            report(ok);
            assert_eq!(minmax_proof(s, CAPS, ON, true, [Some(&tex)]), Minmax::Views);
            // Two images: both must offer it; an unheld T#, an empty list, a gather, force_degamma are unproved.
            assert_eq!(minmax_proof(s, CAPS, ON, true, [Some(&tex), Some(&tex)]), Minmax::Views);
            assert_eq!(minmax_proof(s, CAPS, ON, true, [Some(&tex), None]), Minmax::Unproven);
            assert_eq!(minmax_proof(s, CAPS, ON, true, std::iter::empty()), Minmax::Unproven);
            assert_eq!(minmax_proof(s, CAPS, ON, false, [Some(&tex)]), Minmax::Unproven);
            assert_eq!(minmax_proof(with_bit(s, 20), CAPS, ON, true, [Some(&tex)]), Minmax::Unproven);
            // The device without the feature.
            let off = MinmaxDevice { sampler_filter_minmax: false, ..ON };
            assert_eq!(minmax_proof(s, CAPS, off, true, [Some(&tex)]), Minmax::NoDevice);
            // The format without the format feature.
            report(vk::FormatFeatureFlags::SAMPLED_IMAGE);
            assert_eq!(minmax_proof(s, CAPS, ON, true, [Some(&tex)]), Minmax::Unproven);
            vkformat::made_up_device(None);
        }
    }

    fn with_bit(mut s: [u32; 4], bit: u32) -> [u32; 4] {
        s[0] |= 1 << bit;
        s
    }

    /// A non-identity DST_SEL needs the device's `filterMinmaxImageComponentMapping`; the identity does not.
    #[test]
    fn minmax_proof_reads_the_component_mapping_report() {
        report(vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_MINMAX);
        let swapped = t(56, 0xfac & !0x7 | 5);
        let mapping = MinmaxDevice { component_mapping: true, ..ON };
        assert_eq!(minmax_proof(MIN_S, CAPS, ON, true, [Some(&swapped)]), Minmax::Unproven);
        assert_eq!(minmax_proof(MIN_S, CAPS, mapping, true, [Some(&swapped)]), Minmax::Views);
        assert_eq!(minmax_proof(MIN_S, CAPS, ON, true, [Some(&t(56, 0xfac))]), Minmax::Views);
        vkformat::made_up_device(None);
    }

    /// An S# that needs no reduction (mode 0, 3, or a one-texel footprint) gets no proof: the memo key of every other sampler is unchanged.
    #[test]
    fn minmax_proof_asks_nothing_of_an_s_sharp_without_a_reduction() {
        report(vk::FormatFeatureFlags::SAMPLED_IMAGE);
        let tex = t(56, 0xfac);
        for s in [[0u32, 0, 0, 0], [3 << 29, 0, 0, 0], [1 << 29, 0, 0, 0], [2 << 29, 0, 1 << 26, 0], [0, 0, (2 << 26) | (1 << 22) | (1 << 20), 0]] {
            assert_eq!(minmax_proof(s, CAPS, ON, true, [Some(&tex)]), Minmax::Unproven, "{s:08x?}");
            assert_eq!(minmax_proof(s, CAPS, MinmaxDevice { sampler_filter_minmax: false, ..ON }, true, [Some(&tex)]), Minmax::Unproven);
        }
        vkformat::made_up_device(None);
    }

    /// SKIP_DEGAMMA has nothing to disable on a non-sRGB T#; an sRGB T# (FORMAT 130, 8_8_8_8_SRGB), an unheld T# or no image is not proved.
    #[test]
    fn no_srgb_proof_needs_every_image_to_be_plain() {
        let skip = [1 << 31, 0, 0, 0];
        let (plain, srgb) = (t(56, 0xfac), t(130, 0xfac));
        assert!(no_srgb_proof(skip, [Some(&plain)]));
        assert!(no_srgb_proof(skip, [Some(&plain), Some(&plain)]));
        assert!(!no_srgb_proof(skip, [Some(&srgb)]));
        assert!(!no_srgb_proof(skip, [Some(&plain), Some(&srgb)]));
        assert!(!no_srgb_proof(skip, [Some(&plain), None]));
        assert!(!no_srgb_proof(skip, std::iter::empty()));
        assert!(!no_srgb_proof([0; 4], [Some(&plain)]));
    }
}
