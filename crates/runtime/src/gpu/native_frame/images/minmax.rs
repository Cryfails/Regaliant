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
use crate::gpu::native_pass::rres_sampler::{self as rs, Minmax, SamplerCaps, Unnorm};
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

/// How the instructions of one program use one sampler: the classes the proofs of the S# bits read (`minmax_proof`, `unnorm_proof`). Filled from the
/// translator's instruction scan (`add`), the same scan that decides draws and dispatches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SampleForms {
    /// A filtered sample without a depth comparison (`image_sample*`).
    pub sample: bool,
    /// A gather without a depth comparison (`image_gather4*`).
    pub gather: bool,
    /// Any other use of the sampler: a depth comparison, `image_get_lod`, an instruction with no name, or none the scan could place.
    pub other: bool,
    /// Some use carries the `o` modifier (offsets: RDNA2 ISA MIMG opcodes "with user offsets").
    pub offset: bool,
    /// The MIMG dims the uses name, bit d for dim d (0 to 7); bit 15 is a use whose dim is unknown.
    pub dims: u16,
}

impl SampleForms {
    /// A program whose uses of the sampler are plain samples only (a made-up program in a test; the proof of the draw before gathers).
    pub fn plain() -> Self {
        Self { sample: true, dims: 1 << 1, ..Self::default() }
    }

    /// Adds one use: the instruction's name (None when the scan did not place it) and its MIMG dim (`u32::MAX` when unknown). The modifier `c`
    /// (a depth comparison) is the part of the name after `image_sample` or `image_gather4` that is exactly `c`, so `cl` (the LOD clamp) is not one.
    pub fn add(&mut self, name: Option<&str>, dim: u32) {
        self.dims |= if dim < 8 { 1 << dim } else { 1 << 15 };
        let Some(name) = name else {
            self.other = true;
            return;
        };
        let modifiers = name.trim_start_matches("image_sample").trim_start_matches("image_gather4");
        let compare = modifiers.split('_').any(|m| m == "c");
        self.offset |= modifiers.split('_').any(|m| m == "o");
        if compare {
            self.other = true;
        } else if name.starts_with("image_sample") {
            self.sample = true;
        } else if name.starts_with("image_gather4") {
            self.gather = true;
        } else {
            self.other = true;
        }
    }

    /// Every use is a sample or a gather, and there is one (the uses a sampler state decides alike).
    fn sampled(self) -> bool {
        !self.other && (self.sample || self.gather)
    }
}

/// What `SampleUses::minmax` is for the S# `s` used with the T#s `ts` (None: a T# the CPU does not hold). `forms`: how the program's
/// instructions use the sampler. `Unproven` for an S# that needs no proof, so the memo key of every other sampler is unchanged.
///
/// * Every use a gather: `GatherOnly`, the average sampler (a gather combines no weights; Vulkan Texel Gathering, ISA gather4), whatever the device.
/// * A use that is not a sample or a gather (a comparison, a LOD query): `Unproven`, so the reduction stays a named refusal.
/// * Else the device must offer `samplerFilterMinmax` and every view's format `SAMPLED_IMAGE_FILTER_MINMAX` (`view_formats`: the format of the
///   view the image store makes, a depth T# through every format of its depth family, a force_degamma S# through the sRGB twin of the format),
///   and the device's component mapping where the T# DST_SEL is not the identity. A gather beside the samples is unaffected by the reduction.
pub fn minmax_proof<'a>(
    s: [u32; 4], caps: SamplerCaps, device: MinmaxDevice, forms: SampleForms, ts: impl IntoIterator<Item = Option<&'a [u32; 8]>>,
) -> Minmax {
    if rs::reduction_of(s, caps) == rs::Reduction::Average {
        return Minmax::Unproven;
    }
    if forms.gather && !forms.sample && !forms.other {
        return Minmax::GatherOnly;
    }
    if !device.sampler_filter_minmax {
        return Minmax::NoDevice;
    }
    if !forms.sampled() {
        return Minmax::Unproven;
    }
    let degamma = rs::force_degamma(s);
    let skip = rs::skip_degamma(s);
    let mut any = false;
    for t in ts {
        let Some(t) = t else { return Minmax::Unproven };
        any = true;
        let tsharp = Tsharp::decode(t);
        let Ok(nf) = vkformat::resolve(tsharp.format) else { return Minmax::Unproven };
        let Some(formats) = view_formats(nf.format, degamma, skip) else { return Minmax::Unproven };
        if !formats.iter().all(|&f| vkformat::format_features(f).contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_MINMAX)) {
            return Minmax::Unproven;
        }
        if vkformat::view_dst_sel(&tsharp) & 0xfff != IDENTITY_DST_SEL && !device.component_mapping {
            return Minmax::Unproven;
        }
    }
    if any { Minmax::Views } else { Minmax::Unproven }
}

/// The Vulkan formats a sampled view of a T# of format `format` can have, each of which must offer a reduction (Vulkan, formats chapter: "VkImage
/// can be used as a sampled image with a min or max VkSamplerReductionMode", `SAMPLED_IMAGE_FILTER_MINMAX`; one `vkGetPhysicalDeviceFormatProperties`
/// per format, kept by the driver): a force-degamma S# reads the sRGB twin of the format (`srgb_twin`, or the format itself when it is sRGB; None
/// for a format with neither, and for a depth plane, which the image store refuses by name); a depth T# is read through the plane of the
/// depth image, whichever format of its family the held image has (`depth_family`), and the T#'s own colour format when the held image is a colour
/// one; every other T# through its own format.
fn view_formats(format: vk::Format, degamma: bool, skip: bool) -> Option<Vec<vk::Format>> {
    let family = vkformat::depth_family(format);
    // A skip-degamma S# reads an sRGB format through its UNORM couple (`srgbpair::unorm_couple_of`); a format that is not sRGB is its own view. With force_degamma
    // beside it the bytes are read raw too (`RULE_SKIP_DEGAMMA_OVER_FORCE`).
    if skip {
        if !family.is_empty() {
            return None;
        }
        return if super::is_srgb_format(format) { super::srgbpair::unorm_couple_of(format).map(|f| vec![f]) } else { Some(vec![format]) };
    }
    if degamma {
        if !family.is_empty() {
            return None;
        }
        let view = if super::is_srgb_format(format) { format } else { super::format_table::srgb_twin(format)? };
        return Some(vec![view]);
    }
    let mut out = vec![format];
    out.extend_from_slice(family);
    Some(out)
}

/// What `SampleUses::unnorm` is for S# FORCE_UNNORMALIZED with the T#s `ts` and the uses `forms` (Vulkan, VkSamplerCreateInfo
/// `unnormalizedCoordinates`, "images the sampler is used with in the shader have the following requirements: The viewType must be either
/// VK_IMAGE_VIEW_TYPE_1D or VK_IMAGE_VIEW_TYPE_2D. The image view must have a single layer and a single mip level." and "image built-in functions
/// in the shader that use the sampler have the following requirements: The functions must not use projection. The functions must not use
/// offsets."): every use a sample or a gather without offsets of a MIMG dim of 1D or 2D (no array form), every T# a held 1D (type 8) or 2D (type 9)
/// one with one level (BASE_LEVEL = LAST_LEVEL). `ViewsOneD` when all are 1D. `Unproven` for an S# without the bit.
pub fn unnorm_proof<'a>(s: [u32; 4], forms: SampleForms, ts: impl IntoIterator<Item = Option<&'a [u32; 8]>>) -> Unnorm {
    if !rs::force_unnormalized(s) || !forms.sampled() || forms.offset || forms.dims & !0b11 != 0 {
        return Unnorm::Unproven;
    }
    let (mut any, mut one_d) = (false, true);
    for t in ts {
        let Some(t) = t else { return Unnorm::Unproven };
        any = true;
        let t = Tsharp::decode(t);
        if !matches!(t.ty, 8 | 9) || t.base_level != t.last_level {
            return Unnorm::Unproven;
        }
        one_d &= t.ty == 8;
    }
    match (any, one_d) {
        (false, _) => Unnorm::Unproven,
        (true, true) => Unnorm::ViewsOneD,
        (true, false) => Unnorm::Views,
    }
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
            assert_eq!(minmax_proof(s, CAPS, ON, SampleForms::plain(), [Some(&tex)]), Minmax::Views);
            // Two images: both must offer it; an unheld T#, an empty list, a gather, force_degamma are unproved.
            assert_eq!(minmax_proof(s, CAPS, ON, SampleForms::plain(), [Some(&tex), Some(&tex)]), Minmax::Views);
            assert_eq!(minmax_proof(s, CAPS, ON, SampleForms::plain(), [Some(&tex), None]), Minmax::Unproven);
            assert_eq!(minmax_proof(s, CAPS, ON, SampleForms::plain(), std::iter::empty()), Minmax::Unproven);
            assert_eq!(minmax_proof(s, CAPS, ON, SampleForms { other: true, ..SampleForms::plain() }, [Some(&tex)]), Minmax::Unproven);
            assert_eq!(minmax_proof(with_bit(s, 20), CAPS, ON, SampleForms::plain(), [Some(&tex)]), Minmax::Unproven);
            // The device without the feature.
            let off = MinmaxDevice { sampler_filter_minmax: false, ..ON };
            assert_eq!(minmax_proof(s, CAPS, off, SampleForms::plain(), [Some(&tex)]), Minmax::NoDevice);
            // The format without the format feature.
            report(vk::FormatFeatureFlags::SAMPLED_IMAGE);
            assert_eq!(minmax_proof(s, CAPS, ON, SampleForms::plain(), [Some(&tex)]), Minmax::Unproven);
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
        assert_eq!(minmax_proof(MIN_S, CAPS, ON, SampleForms::plain(), [Some(&swapped)]), Minmax::Unproven);
        assert_eq!(minmax_proof(MIN_S, CAPS, mapping, SampleForms::plain(), [Some(&swapped)]), Minmax::Views);
        assert_eq!(minmax_proof(MIN_S, CAPS, ON, SampleForms::plain(), [Some(&t(56, 0xfac))]), Minmax::Views);
        vkformat::made_up_device(None);
    }

    /// An S# that needs no reduction (mode 0, 3, or a one-texel footprint) gets no proof: the memo key of every other sampler is unchanged.
    #[test]
    fn minmax_proof_asks_nothing_of_an_s_sharp_without_a_reduction() {
        report(vk::FormatFeatureFlags::SAMPLED_IMAGE);
        let tex = t(56, 0xfac);
        for s in [[0u32, 0, 0, 0], [3 << 29, 0, 0, 0], [1 << 29, 0, 0, 0], [2 << 29, 0, 1 << 26, 0], [0, 0, (2 << 26) | (1 << 22) | (1 << 20), 0]] {
            assert_eq!(minmax_proof(s, CAPS, ON, SampleForms::plain(), [Some(&tex)]), Minmax::Unproven, "{s:08x?}");
            assert_eq!(minmax_proof(s, CAPS, MinmaxDevice { sampler_filter_minmax: false, ..ON }, SampleForms::plain(), [Some(&tex)]), Minmax::Unproven);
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

    fn forms_of(names: &[(&str, u32)]) -> SampleForms {
        let mut f = SampleForms::default();
        for &(n, d) in names {
            f.add(Some(n), d);
        }
        f
    }

    /// The classes of the instruction scan: the modifier `c` is a depth comparison (`other`), `cl` is the LOD clamp and is not; `o` is offsets;
    /// a gather is its own class; a LOD query or an unnamed instruction is `other`; the dims are kept (RDNA2 ISA MIMG opcodes).
    #[test]
    fn the_instruction_scan_classifies_samples_gathers_and_the_rest() {
        let f = forms_of(&[("image_sample", 1), ("image_sample_cl", 1), ("image_sample_d_cl", 1), ("image_sample_lz", 0)]);
        assert_eq!((f.sample, f.gather, f.other, f.offset, f.dims), (true, false, false, false, 0b11));
        let g = forms_of(&[("image_gather4", 1), ("image_gather4_lz", 1)]);
        assert_eq!((g.sample, g.gather, g.other), (false, true, false));
        for n in ["image_sample_c", "image_sample_c_lz", "image_sample_c_cl", "image_gather4_c", "image_get_lod", "image_load"] {
            assert!(forms_of(&[(n, 1)]).other, "{n}");
        }
        assert!(forms_of(&[("image_sample_o", 1)]).offset && forms_of(&[("image_gather4_lz_o", 1)]).offset && forms_of(&[("image_sample_cl_o", 1)]).offset);
        assert!(!forms_of(&[("image_sample_cl", 1)]).offset);
        let mut u = SampleForms::default();
        u.add(None, 1);
        assert!(u.other);
        u.add(Some("image_sample"), u32::MAX);
        assert_eq!(u.dims, (1 << 1) | (1 << 15));
    }

    /// Gathers (covdesc2s2): a gather combines no weights, so a sampler every use of which is a gather is `GatherOnly` whatever the device and the
    /// formats offer; a gather beside plain samples does not stop the proof; a comparison or a LOD query beside them does. The must-change-nothing
    /// case: a mode 0 S# asks for no proof.
    #[test]
    fn a_gather_through_a_min_max_sampler_is_unaffected_by_the_reduction() {
        let tex = t(56, 0xfac);
        let gather = forms_of(&[("image_gather4", 1)]);
        let both = forms_of(&[("image_gather4", 1), ("image_sample", 1)]);
        let with_query = forms_of(&[("image_gather4", 1), ("image_get_lod", 1)]);
        let off = MinmaxDevice { sampler_filter_minmax: false, ..ON };
        // The format offers no reduction, the device does not either: still the average sampler.
        report(vk::FormatFeatureFlags::SAMPLED_IMAGE);
        for s in [MIN_S, MAX_S] {
            assert_eq!(minmax_proof(s, CAPS, ON, gather, [Some(&tex)]), Minmax::GatherOnly);
            assert_eq!(minmax_proof(s, CAPS, off, gather, [Some(&tex)]), Minmax::GatherOnly);
            assert_eq!(minmax_proof(s, CAPS, ON, gather, std::iter::empty()), Minmax::GatherOnly);
            // Samples beside the gather need the reduction, so they need the device and the format.
            assert_eq!(minmax_proof(s, CAPS, off, both, [Some(&tex)]), Minmax::NoDevice);
            assert_eq!(minmax_proof(s, CAPS, ON, both, [Some(&tex)]), Minmax::Unproven);
            assert_eq!(minmax_proof(s, CAPS, ON, with_query, [Some(&tex)]), Minmax::Unproven);
        }
        report(vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_MINMAX);
        assert_eq!(minmax_proof(MIN_S, CAPS, ON, both, [Some(&tex)]), Minmax::Views);
        assert_eq!(minmax_proof([0; 4], CAPS, ON, gather, [Some(&tex)]), Minmax::Unproven);
        vkformat::made_up_device(None);
    }

    /// Depth T#s and force_degamma views (covdesc2s2): the format feature is asked of the formats the view can have. A depth T# (R16_UNORM, 7;
    /// R32_SFLOAT, 22) needs it of its own format and of every format of its depth family; a force_degamma S# of the sRGB twin of the format (or the
    /// format itself when it is sRGB), never of the linear format; a depth T# with force_degamma has no view (the image store refuses it by name).
    #[test]
    fn min_max_over_depth_and_degamma_views_asks_the_views_own_formats() {
        let ok = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_MINMAX;
        let all = |formats: &[vk::Format], features: vk::FormatFeatureFlags| {
            let mut map = HashMap::new();
            for &f in formats {
                map.insert(f, features);
            }
            vkformat::made_up_device(Some((true, map)));
        };
        let plain = SampleForms::plain();
        // Depth: R32_SFLOAT (22) with D32_SFLOAT and D32_SFLOAT_S8_UINT.
        let depth = t(22, 0xfac);
        let family = [vk::Format::R32_SFLOAT, vk::Format::D32_SFLOAT, vk::Format::D32_SFLOAT_S8_UINT];
        all(&family, ok);
        assert_eq!(minmax_proof(MIN_S, CAPS, ON, plain, [Some(&depth)]), Minmax::Views);
        all(&[vk::Format::R32_SFLOAT, vk::Format::D32_SFLOAT], ok);
        assert_eq!(minmax_proof(MIN_S, CAPS, ON, plain, [Some(&depth)]), Minmax::Unproven, "a depth-stencil member without the feature");
        all(&family, vk::FormatFeatureFlags::SAMPLED_IMAGE);
        assert_eq!(minmax_proof(MAX_S, CAPS, ON, plain, [Some(&depth)]), Minmax::Unproven);
        // Degamma: a UNORM T# is read through its sRGB twin.
        let tex = t(56, 0xfac);
        let degamma = with_bit(MIN_S, 20);
        all(&[vk::Format::R8G8B8A8_SRGB], ok);
        assert_eq!(minmax_proof(degamma, CAPS, ON, plain, [Some(&tex)]), Minmax::Views);
        all(&[vk::Format::R8G8B8A8_UNORM], ok);
        assert_eq!(minmax_proof(degamma, CAPS, ON, plain, [Some(&tex)]), Minmax::Unproven, "the linear format's feature is not the twin's");
        // An sRGB T# (130) is its own view.
        all(&[vk::Format::R8G8B8A8_SRGB], ok);
        assert_eq!(minmax_proof(degamma, CAPS, ON, plain, [Some(&t(130, 0xfac))]), Minmax::Views);
        // A format with no twin has no degamma view; a depth T# has none either.
        all(&[vk::Format::R16G16_UNORM, vk::Format::R32_SFLOAT], ok);
        assert_eq!(minmax_proof(degamma, CAPS, ON, plain, [Some(&depth)]), Minmax::Unproven);
        vkformat::made_up_device(None);
    }

    /// FORCE_UNNORMALIZED (covdesc2s2): the views are 1D (8) or 2D (9) T#s of one level, the uses samples or gathers without offsets of 1D or 2D
    /// dims. The must-change-nothing case: an S# without the bit proves nothing.
    #[test]
    fn unnorm_proof_follows_the_vulkan_limits_of_unnormalized_coordinates() {
        let s = [1 << 15, 0, 0, 0];
        let tex = |ty: u32, base: u32, last: u32| {
            let mut t = [0u32; 8];
            t[3] = ty << 28 | base << 12 | last << 16;
            t
        };
        let (d2, d1, mips, array, cube) = (tex(9, 0, 0), tex(8, 0, 0), tex(9, 0, 3), tex(13, 0, 0), tex(11, 0, 0));
        let plain = SampleForms::plain();
        assert_eq!(unnorm_proof(s, plain, [Some(&d2)]), Unnorm::Views);
        assert_eq!(unnorm_proof(s, plain, [Some(&d1), Some(&d1)]), Unnorm::ViewsOneD);
        assert_eq!(unnorm_proof(s, plain, [Some(&d1), Some(&d2)]), Unnorm::Views);
        // The base level need not be 0: one level is one level.
        assert_eq!(unnorm_proof(s, plain, [Some(&tex(9, 2, 2))]), Unnorm::Views);
        for bad in [mips, array, cube, tex(10, 0, 0), tex(14, 0, 0)] {
            assert_eq!(unnorm_proof(s, plain, [Some(&bad)]), Unnorm::Unproven, "{bad:08x?}");
        }
        assert_eq!(unnorm_proof(s, plain, [Some(&d2), None]), Unnorm::Unproven);
        assert_eq!(unnorm_proof(s, plain, std::iter::empty()), Unnorm::Unproven);
        // Uses: gathers pass, offsets, a comparison, a LOD query, the 3D or the array dim do not.
        assert_eq!(unnorm_proof(s, forms_of(&[("image_gather4", 1), ("image_sample_lz", 0)]), [Some(&d2)]), Unnorm::Views);
        for bad in [&[("image_sample_o", 1)][..], &[("image_sample_c", 1)], &[("image_get_lod", 1)], &[("image_sample", 2)], &[("image_sample", 5)], &[("image_gather4_o", 1)], &[]] {
            assert_eq!(unnorm_proof(s, forms_of(bad), [Some(&d2)]), Unnorm::Unproven, "{bad:?}");
        }
        assert_eq!(unnorm_proof([0; 4], plain, [Some(&d2)]), Unnorm::Unproven);
    }
}
