//! T# image formats, device admission for optional packs, and the
//! component mapping Vulkan views need for those packs.
//!
//! The old table keeps its meaning (a T# format it maps is mapped the same here, with the identity channel order and no device
//! question: it changes nothing). A T# the table leaves out is looked up here:
//!
//! * 2_10_10_10 SNORM (51) and SINT (55): `A2B10G10R10_SNORM_PACK32`, `A2B10G10R10_SINT_PACK32`, the same packing as the UNORM and UINT
//!   forms the table has (Vulkan spec, "Packed formats": 2-bit A in bits 30..31, then B, G, R, each 10 bits, R in bits 0..9).
//! * 4_4_4_4 (136): `A4B4G4R4_UNORM_PACK16` (A in bits 12..15, B 8..11, G 4..7, R 0..3: the T# names its channels from the least
//!   significant bits up, `rdna::format`, so stored channel 0 is R); where the device does not offer it, `R4G4B4A4_UNORM_PACK16` (R in
//!   bits 12..15, G 8..11, B 4..7, A 0..3), whose components are the stored channels in the reverse order.
//! * 1_5_5_5 (134): `A1B5G5R5_UNORM_PACK16` (A bit 15, B 10..14, G 5..9, R 0..4; Vulkan 1.4 or `VK_KHR_maintenance5`); where the device
//!   does not offer it, `A1R5G5B5_UNORM_PACK16` (A bit 15, R 10..14, G 5..9, B 0..4).
//! * 5_5_5_1 (135): `R5G5B5A1_UNORM_PACK16` (R 11..15, G 6..10, B 1..5, A bit 0): stored channel 0 (the one bit) is its A.
//! * 4_4 (137): `R4G4_UNORM_PACK8` (R in bits 4..7, G in bits 0..3; Vulkan Formats): the T# names its channels from the least significant bits up (`rdna::format`, `bits` [4, 4]), so stored channel 0 (x) is the low nibble, which is G, and stored channel 1 (y) is R: `chan` is `[1, 0, 2, 3]`. The device's reported features decide it like every format here; no Vulkan version or extension gate is involved.
//!
//! A format whose stored channels run the other way round than the Vulkan format's components carries `chan`: stored channel `i` is
//! Vulkan component `chan[i]` (0 R, 1 G, 2 B, 3 A). The view's component mapping and the DCC clear value are put through it, so the
//! shader's channel `x` (T# DST_SEL 4) still reads the stored channel 0.
//!
//! * 10_10_10_2 UNORM (44), SNORM (45), UINT (48) and SINT (49): no Vulkan format has the 2-bit channel in the least significant bits
//!   (the Vulkan spec's format list: every 32-bit packed 10-bit format puts its 2-bit channel in bits 30..31), so the texels are
//!   REPACKED where they are uploaded: the guest word `[c3:10 | c2:10 | c1:10 | c0:2]` (c0 in bits 0..1, `rdna::format`, names list
//!   the channels from the most significant bits down) is rotated right by two bits into `[c0:2 | c3:10 | c2:10 | c1:10]`, which is
//!   `A2B10G10R10_*_PACK32` with R = c1, G = c2, B = c3, A = c0, of the same number kind (a field keeps its bits and its meaning:
//!   10-bit and 2-bit fields of one kind read the same wherever they sit). `chan` is `[3, 0, 1, 2]`. The repack is `NativeLayout::repack`
//!   (`detile.rs`): the CPU detile that already runs for every upload and refill; the device detiler and the direct linear copy move
//!   bytes without converting, so a repacked layout is a named refusal there (`image_repack_device_unmapped`), and a repacked image is
//!   never written back or copied to an image that is not repacked (`image_repack_transfer`). The USCALED (46) and SSCALED (47) kinds
//!   stay `texture_format_unmapped`, as 2_10_10_10 USCALED and SSCALED do: the Vulkan spec requires no sampled-image support for a
//!   SCALED format ("Required Format Support" lists them for vertex buffers only), and a scaled read is not a value any sampled
//!   format of Vulkan gives.
//!
//! 10_11_11 and 11_11_10 in a number kind other than the one the table maps stay `texture_format_unmapped` (no Vulkan format has them).
//!
//! A format here is taken only where the device reports its features (`VkFormatProperties::optimalTilingFeatures`): sampled, both
//! transfer directions, and linear filtering for a normalized or float one (an integer format has none). A device that offers no
//! candidate gets the named refusal `texture_format_not_offered`; the T# is a hole, never a near format.
//! Cost: none per frame; a table lookup per T# use for the ten formats here and none for any other (one device query per format,
//! kept). The 10_10_10_2 repack is one rotate per texel in the CPU detile of an upload, for those textures only.

#[cfg(test)]
use crate::gpu::native_frame::issue::allwhy::what_if::wifrange::descriptor_branch;
use super::*;

/// The channel order of a Vulkan format that holds the stored channels as they are (stored channel i is component i).
pub const IDENTITY_CHAN: [u8; 4] = [0, 1, 2, 3];

use super::format_table::{self, base_format};
pub(in crate::gpu::native_frame::images) use format_table::depth_family;

pub(crate) fn image_aspects(format: vk::Format) -> vk::ImageAspectFlags {
    format_table::aspects(format).unwrap_or_default()
}

pub(crate) fn is_depth_stencil(format: vk::Format) -> bool {
    image_aspects(format).intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
}

pub(in crate::gpu::native_frame::images) fn has_stencil(format: vk::Format) -> bool {
    image_aspects(format).contains(vk::ImageAspectFlags::STENCIL)
}

/// The Vulkan format of a T# format, and where its stored channels sit in the format's components.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeFormat {
    pub format: vk::Format,
    /// `chan[i]`: the Vulkan component (0 R, 1 G, 2 B, 3 A) that holds stored channel `i` (0 is the least significant).
    pub chan: [u8; 4],
}

/// One Vulkan format a T# format may be made as.
struct Cand {
    format: vk::Format,
    chan: [u8; 4],
}

const REVERSED: [u8; 4] = [3, 2, 1, 0];

/// The formats a T# FORMAT may be made as when the old table has none, best first.
fn candidates(id: u16) -> Option<(usize, &'static [Cand])> {
    use vk::Format as F;
    const SNORM: &[Cand] = &[Cand { format: F::A2B10G10R10_SNORM_PACK32, chan: IDENTITY_CHAN }];
    const SINT: &[Cand] = &[Cand { format: F::A2B10G10R10_SINT_PACK32, chan: IDENTITY_CHAN }];
    const A1555: &[Cand] = &[
        Cand { format: F::A1B5G5R5_UNORM_PACK16_KHR, chan: IDENTITY_CHAN },
        Cand { format: F::A1R5G5B5_UNORM_PACK16, chan: [2, 1, 0, 3] },
    ];
    const A5551: &[Cand] = &[Cand { format: F::R5G5B5A1_UNORM_PACK16, chan: REVERSED }];
    // 10_10_10_2 repacked (see the module doc): stored channel 0 (2 bits) is the A component, stored 1, 2, 3 are R, G, B.
    const REPACKED: [u8; 4] = [3, 0, 1, 2];
    const P_UNORM: &[Cand] = &[Cand { format: F::A2B10G10R10_UNORM_PACK32, chan: REPACKED }];
    const P_SNORM: &[Cand] = &[Cand { format: F::A2B10G10R10_SNORM_PACK32, chan: REPACKED }];
    const P_UINT: &[Cand] = &[Cand { format: F::A2B10G10R10_UINT_PACK32, chan: REPACKED }];
    const P_SINT: &[Cand] = &[Cand { format: F::A2B10G10R10_SINT_PACK32, chan: REPACKED }];
    const A4444: &[Cand] = &[Cand { format: F::A4B4G4R4_UNORM_PACK16, chan: IDENTITY_CHAN }, Cand { format: F::R4G4B4A4_UNORM_PACK16, chan: REVERSED }];
    // 4_4: R4G4 holds R in bits 4..7 and G in bits 0..3; stored x is the low nibble (G) and stored y the high one (R) (the module doc).
    const R4G4: &[Cand] = &[Cand { format: F::R4G4_UNORM_PACK8, chan: [1, 0, 2, 3] }];
    Some(match id {
        44 => (0, P_UNORM),
        45 => (1, P_SNORM),
        48 => (2, P_UINT),
        49 => (3, P_SINT),
        51 => (4, SNORM),
        55 => (5, SINT),
        134 => (6, A1555),
        135 => (7, A5551),
        136 => (8, A4444),
        137 => (9, R4G4),
        _ => return None,
    })
}

/// Whether the guest layout keeps its 2-bit channel in the least significant bits (10_10_10_2, every number kind: `rdna::format` bits
/// `[2, 10, 10, 10]` from the least significant bits up), the layout no Vulkan format has. The native image holds its texels rotated right
/// by two bits (the module doc): `detile.rs` makes the layout carry it, from this one rule.
pub fn is_repacked(id: u16) -> bool {
    matches!(id, 44..=49)
}

/// The texel `guest` (as the guest memory holds a 10_10_10_2 element) in the repacked form the Vulkan image holds: rotated right by two
/// bits, so the 2-bit channel c0 (bits 0..1) is the A of `A2B10G10R10` (bits 30..31) and c1, c2, c3 are R, G, B.
pub const fn repack_texel(guest: u32) -> u32 {
    guest.rotate_right(2)
}

/// The inverse of [`repack_texel`]: the guest word of a texel the Vulkan image holds.
pub const fn unpack_texel(image: u32) -> u32 {
    image.rotate_left(2)
}

/// What the device reports: `VK_KHR_maintenance5` (or Vulkan 1.4), and the features of a format for optimal tiling.
pub struct DeviceOffer<'a> {
    pub maintenance5: bool,
    pub core_4444: bool,
    pub features: &'a dyn Fn(vk::Format) -> vk::FormatFeatureFlags,
}

/// The features a sampled texture of `format` needs (Vulkan spec, `VkFormatFeatureFlagBits`): sampled, a source and destination of
/// transfers (the upload and the clear), and linear filtering for a format that is not an integer one.
fn required(format: vk::Format) -> vk::FormatFeatureFlags {
    let base = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST;
    if format_table::is_integer_color(format) {
        base
    } else {
        base | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
    }
}

/// The Vulkan format of the T# format `id` for a device that reports `offer`: the old table's format with the identity order (no
/// question asked of the device: unchanged), else the first candidate the device offers.
pub fn resolve_with(id: u16, offer: &DeviceOffer<'_>) -> Result<NativeFormat, &'static str> {
    if let Some(format) = base_format(id) {
        return Ok(NativeFormat { format, chan: IDENTITY_CHAN });
    }
    let (_, cands) = candidates(id).ok_or(name::TEXTURE_FORMAT)?;
    choose(cands, offer)
}

fn choose(candidates: &[Cand], offer: &DeviceOffer<'_>) -> Result<NativeFormat, &'static str> {
    candidates
        .iter()
        .find(|c| {
            // Vulkan 1.3 promoted the 4444 format enumerants with optional
            // runtime support. Vulkan 1.4 or maintenance5 supplies A1B5G5R5.
            let legal = match c.format {
                vk::Format::A1B5G5R5_UNORM_PACK16_KHR => offer.maintenance5,
                vk::Format::A4B4G4R4_UNORM_PACK16 => offer.core_4444,
                _ => true,
            };
            legal && (offer.features)(c.format).contains(required(c.format))
        })
        .map(|c| NativeFormat { format: c.format, chan: c.chan })
        .ok_or(name::TEXTURE_FORMAT_NOT_OFFERED)
}

type SampledResult = Result<NativeFormat, &'static str>;

/// Bounded cache owned by the logical device. Base formats bypass it.
pub(crate) struct SampledFormatCache([std::sync::OnceLock<SampledResult>; 10]);

impl SampledFormatCache {
    pub(crate) const fn new() -> Self {
        Self([const { std::sync::OnceLock::new() }; 10])
    }

    fn resolve(&self, index: usize, candidates: &[Cand], offer: &DeviceOffer<'_>) -> SampledResult {
        *self.0[index].get_or_init(|| choose(candidates, offer))
    }
}

#[cfg(test)]
thread_local! {
    /// A made-up device report for the test of this thread: (maintenance5, features of each format that has any). None: every format is offered.
    static MADE_UP: std::cell::RefCell<Option<(bool, HashMap<vk::Format, vk::FormatFeatureFlags>)>> = const { std::cell::RefCell::new(None) };
}

/// A made-up device report for the rest of this thread's test (None: the unlimited device again).
#[cfg(test)]
pub fn made_up_device(report: Option<(bool, HashMap<vk::Format, vk::FormatFeatureFlags>)>) {
    MADE_UP.with(|m| *m.borrow_mut() = report);
}

/// The optimal-tiling features the device offers for `format` (one `vkGetPhysicalDeviceFormatProperties` call; a test thread's made-up report
/// answers in a test build, the unlimited device when it made none).
pub fn format_features(format: vk::Format) -> vk::FormatFeatureFlags {
    #[cfg(test)]
    {
        return MADE_UP.with(|m| match &*m.borrow() {
            Some((_, feats)) => feats.get(&format).copied().unwrap_or_default(),
            None => vk::FormatFeatureFlags::from_raw(!0),
        });
    }
    #[cfg(not(test))]
    {
        let c = ctx();
        unsafe { c.instance.get_physical_device_format_properties(c.pdev, format) }.optimal_tiling_features
    }
}

/// [`resolve_with`] for the device of this process (kept per format after the first question).
pub fn resolve(id: u16) -> Result<NativeFormat, &'static str> {
    if let Some(format) = base_format(id) {
        return Ok(NativeFormat { format, chan: IDENTITY_CHAN });
    }
    #[cfg(test)]
    {
        return MADE_UP.with(|m| match &*m.borrow() {
            Some((m5, feats)) => resolve_with(id, &DeviceOffer { maintenance5: *m5, core_4444: true, features: &|f| feats.get(&f).copied().unwrap_or_default() }),
            None => resolve_with(id, &DeviceOffer { maintenance5: true, core_4444: true, features: &|_| vk::FormatFeatureFlags::from_raw(!0) }),
        });
    }
    #[cfg(not(test))]
    {
        let (index, candidates) = candidates(id).ok_or(name::TEXTURE_FORMAT)?;
        let c = ctx();
        let offer = DeviceOffer {
            maintenance5: c.maintenance5,
            core_4444: c.core_4444,
            features: &|format| unsafe { c.instance.get_physical_device_format_properties(c.pdev, format) }.optimal_tiling_features,
        };
        c.sampled_formats.resolve(index, candidates, &offer)
    }
}

/// The run-all census reads device facts the replay already fetched. A candidate format
/// without a cached offer remains unevaluated until the actual replay lookup.
pub(in crate::gpu::native_frame) fn observe_resolve(id: u16) -> Result<Option<NativeFormat>, &'static str> {
    if let Some(format) = base_format(id) {
        return Ok(Some(NativeFormat { format, chan: IDENTITY_CHAN }));
    }
    #[cfg(test)]
    {
        resolve(id).map(Some)
    }
    #[cfg(not(test))]
    {
        let (index, _) = candidates(id).ok_or(name::TEXTURE_FORMAT)?;
        ctx().sampled_formats.0[index].get().copied().transpose()
    }
}

/// WhatIf may need an offer the canonical walk never asked for. Use the same
/// immutable Vulkan properties but keep the cache private. The legacy census
/// treats a miss in its own cache as an unobserved result.
pub(in crate::gpu::native_frame) fn what_if_resolve(id: u16) -> Result<Option<NativeFormat>, &'static str> {
    #[cfg(test)]
    return resolve(id).map(Some);

    #[cfg(not(test))]
    {
        if let Some(format) = base_format(id) {
            return Ok(Some(NativeFormat { format, chan: IDENTITY_CHAN }));
        }
        let (index, candidates) = candidates(id).ok_or(name::TEXTURE_FORMAT)?;
        let Some(c) = crate::gpu::vk::try_ctx() else { return Ok(None) };
        // A process has one logical device. As with the canonical cache,
        // each extra format is resolved at most once for that device.
        static CACHE: SampledFormatCache = SampledFormatCache::new();
        let offer = DeviceOffer {
            maintenance5: c.maintenance5,
            core_4444: c.core_4444,
            features: &|format| unsafe { c.instance.get_physical_device_format_properties(c.pdev, format) }.optimal_tiling_features,
        };
        CACHE.resolve(index, candidates, &offer).map(Some)
    }
}

pub(in crate::gpu::native_frame) fn what_if_format_blocks() -> Option<[u64; 8]> {
    fn evaluate() -> [u64; 8] {
        std::array::from_fn(|block| {
            (0..64u16).filter(|&i| matches!(what_if_resolve(64 * block as u16 + i), Ok(Some(_))))
                .fold(0, |mask, i| mask | (1 << i))
        })
    }
    #[cfg(test)]
    return Some(evaluate());

    #[cfg(not(test))]
    {
        crate::gpu::vk::try_ctx()?;
        static ENCODINGS: std::sync::OnceLock<[u64; 8]> = std::sync::OnceLock::new();
        Some(*ENCODINGS.get_or_init(evaluate))
    }
}

/// The Vulkan format a T# format is made as when only its kind matters (an integer or sRGB view, a byte size): the old table's, else the
/// best candidate. Every candidate of a format has the same number kind.
pub fn kind_format(id: u16) -> Option<vk::Format> {
    preferred(id).ok().map(|format| format.format)
}

pub(in crate::gpu::native_frame) fn preferred(id: u16) -> Result<NativeFormat, &'static str> {
    preferred_evaluated(id, &mut rdna::seal::Evaluation::off())
}

#[inline(always)]
pub(in crate::gpu::native_frame) fn preferred_evaluated<P: rdna::seal::EvaluationPolicy>(
    id: u16, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<NativeFormat, &'static str> {
    let result = preferred_candidate(id, evaluation);
    rdna::consume_decision!(P, evaluation, "range.tsharp.encoding.use", result)
}

fn preferred_candidate<P: rdna::seal::EvaluationPolicy>(
    id: u16, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<NativeFormat, &'static str> {
    let base = base_format(id);
    let formats = if base.is_none() { candidates(id) } else { None };
    #[cfg(test)]
    descriptor_branch!(ImageFormatEncoding, base.is_some() || formats.is_some());
    if let Some(format) = base {
        return rdna::decide!(P, evaluation, "range.tsharp.encoding.base", Ok(NativeFormat { format, chan: IDENTITY_CHAN }));
    }
    let Some((_, formats)) = formats else {
        return rdna::decide!(P, evaluation, "range.tsharp.encoding.unmapped", Err(name::TEXTURE_FORMAT));
    };
    let first = &formats[0];
    rdna::decide!(P, evaluation, "range.tsharp.encoding.optional", Ok(NativeFormat { format: first.format, chan: first.chan }))
}

pub(crate) fn kind(id: u16) -> Result<rdna::format::Num, &'static str> {
    let format = preferred(id)?.format;
    format_table::color(format).map(|c| c.kind).ok_or(name::TEXTURE_FORMAT)
}

/// A view's component mapping put through the format's channel order: a selector of stored channel `i` (R, G, B, A of the mapping stand for
/// stored x, y, z, w) names the Vulkan component `chan[i]`; a constant (ZERO, ONE) stays.
pub fn in_components(m: vk::ComponentMapping, chan: [u8; 4]) -> vk::ComponentMapping {
    let one = |c: vk::ComponentSwizzle| match c {
        vk::ComponentSwizzle::R => component_of(chan[0]),
        vk::ComponentSwizzle::G => component_of(chan[1]),
        vk::ComponentSwizzle::B => component_of(chan[2]),
        vk::ComponentSwizzle::A => component_of(chan[3]),
        other => other,
    };
    vk::ComponentMapping { r: one(m.r), g: one(m.g), b: one(m.b), a: one(m.a) }
}

fn component_of(i: u8) -> vk::ComponentSwizzle {
    [vk::ComponentSwizzle::R, vk::ComponentSwizzle::G, vk::ComponentSwizzle::B, vk::ComponentSwizzle::A][i as usize & 3]
}

/// The T#'s DST_SEL (12 bits) as the view's mapping sees it, for a key that names the view's components (the border colour mapping):
/// the selectors 4..7 (x, y, z, w) are renamed by the format's channel order. A format with the identity order, or none the device
/// offers (the texture is refused elsewhere), keeps the word as it is.
pub fn view_dst_sel(t: &Tsharp) -> u16 {
    let Ok(nf) = resolve(t.format) else { return t.dst_sel };
    if nf.chan == IDENTITY_CHAN {
        return t.dst_sel;
    }
    (0..4).fold(0u16, |acc, k| {
        let sel = (t.dst_sel >> (3 * k)) & 7;
        let sel = if (4..=7).contains(&sel) { 4 + u16::from(nf.chan[(sel - 4) as usize]) } else { sel };
        acc | (sel << (3 * k))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::FormatFeatureFlags as Ff;
    use crate::gpu::images as oracle;

    fn full() -> Ff {
        Ff::SAMPLED_IMAGE | Ff::SAMPLED_IMAGE_FILTER_LINEAR | Ff::TRANSFER_SRC | Ff::TRANSFER_DST
    }

    fn offer(m5: bool, have: &[vk::Format]) -> (bool, HashMap<vk::Format, Ff>) {
        (m5, have.iter().map(|f| (*f, full())).collect())
    }

    fn resolve_in(id: u16, dev: &(bool, HashMap<vk::Format, Ff>)) -> Result<NativeFormat, &'static str> {
        resolve_with(id, &DeviceOffer { maintenance5: dev.0, core_4444: true, features: &|f| dev.1.get(&f).copied().unwrap_or_default() })
    }

    #[test]
    fn depthslice_db_plane_view_formats_match_the_prior_guest_encodings() {
        use vk::Format as F;
        let rows = [(5, F::R8_UINT), (7, F::R16_UNORM), (22, F::R32_SFLOAT)];
        let device = offer(false, &[]);
        for (id, format) in rows.into_iter().chain([(56, F::R8G8B8A8_UNORM)]) {
            assert_eq!(resolve_in(id, &device), Ok(NativeFormat { format, chan: IDENTITY_CHAN }));
            assert_eq!(kind_format(id), Some(format));
        }
        for (format, bytes) in [(F::R8_UINT, 1), (F::R16_UNORM, 2), (F::R32_SFLOAT, 4), (F::R8G8B8A8_UNORM, 4)] {
            assert_eq!(format_table::aspect_bytes(format, vk::ImageAspectFlags::COLOR), Some(bytes));
        }
        for id in 140..=143 {
            assert_eq!(resolve_in(id, &device), Err(name::TEXTURE_FORMAT));
        }
    }

    /// Every colour layout a target writes that the old table has no entry for: each T# format of it has a native mapping or a named
    /// refusal, and the mapping is taken only where a made-up device reports its features. A device that lacks them gets the named
    /// fallback (the second candidate, else `texture_format_not_offered`); the old table's formats are unchanged and ask nothing.
    #[test]
    fn the_new_texture_formats_are_taken_only_where_the_device_offers_them() {
        use vk::Format as F;
        let none = offer(true, &[]);
        let all = offer(true, &[F::A2B10G10R10_UNORM_PACK32, F::A2B10G10R10_UINT_PACK32, F::A2B10G10R10_SNORM_PACK32, F::A2B10G10R10_SINT_PACK32, F::A4B4G4R4_UNORM_PACK16, F::R4G4B4A4_UNORM_PACK16, F::A1B5G5R5_UNORM_PACK16_KHR, F::A1R5G5B5_UNORM_PACK16, F::R5G5B5A1_UNORM_PACK16, F::R4G4_UNORM_PACK8]);
        // A device that reports nothing: every new format is the named refusal; the old table's formats still map (no question asked).
        for id in [44u16, 45, 48, 49, 51, 55, 134, 135, 136, 137] {
            assert_eq!(resolve_in(id, &none), Err(name::TEXTURE_FORMAT_NOT_OFFERED), "id {id}");
        }
        for id in [1u16, 20, 56, 50, 54, 71, 133, 36, 130] {
            let r = resolve_in(id, &none).unwrap();
            assert_eq!((Some(r.format), r.chan), (oracle::vk_format(id), IDENTITY_CHAN), "id {id}");
        }
        // A device that offers everything.
        let r = |id| resolve_in(id, &all).unwrap();
        assert_eq!(r(51), NativeFormat { format: F::A2B10G10R10_SNORM_PACK32, chan: IDENTITY_CHAN });
        assert_eq!(r(55), NativeFormat { format: F::A2B10G10R10_SINT_PACK32, chan: IDENTITY_CHAN });
        assert_eq!(r(136), NativeFormat { format: F::A4B4G4R4_UNORM_PACK16, chan: IDENTITY_CHAN });
        assert_eq!(r(134), NativeFormat { format: F::A1B5G5R5_UNORM_PACK16_KHR, chan: IDENTITY_CHAN });
        assert_eq!(r(135), NativeFormat { format: F::R5G5B5A1_UNORM_PACK16, chan: REVERSED });
        assert_eq!(r(137), NativeFormat { format: F::R4G4_UNORM_PACK8, chan: [1, 0, 2, 3] });
        // Bit level (Vulkan Formats: R4G4 has R in bits 4..7, G in bits 0..3): the byte 0xA5 holds stored x = 5 (low nibble) and y = 0xA, which are the components G and R.
        let nibbles = [0xA5u8 >> 4, 0xA5 & 0xF];
        let order = r(137).chan;
        assert_eq!([5, 0xA], [0, 1].map(|i| nibbles[order[i] as usize]));
        // The fallbacks: no A4B4G4R4 (R4G4B4A4, the reverse order); no maintenance5 (A1R5G5B5); 5551 has no other candidate.
        let no4 = offer(true, &[F::R4G4B4A4_UNORM_PACK16, F::R5G5B5A1_UNORM_PACK16]);
        assert_eq!(resolve_in(136, &no4), Ok(NativeFormat { format: F::R4G4B4A4_UNORM_PACK16, chan: REVERSED }));
        let no_m5 = offer(false, &[F::A1B5G5R5_UNORM_PACK16_KHR, F::A1R5G5B5_UNORM_PACK16]);
        assert_eq!(resolve_in(134, &no_m5), Ok(NativeFormat { format: F::A1R5G5B5_UNORM_PACK16, chan: [2, 1, 0, 3] }));
        // A device that reports the maintenance5 format but has not enabled maintenance5 still takes the fallback; neither: the refusal.
        assert_eq!(resolve_in(134, &offer(false, &[F::A1B5G5R5_UNORM_PACK16_KHR])), Err(name::TEXTURE_FORMAT_NOT_OFFERED));
        assert_eq!(resolve_in(135, &offer(true, &[F::B5G5R5A1_UNORM_PACK16])), Err(name::TEXTURE_FORMAT_NOT_OFFERED));
        // A format that is only half offered (no linear filtering, or no transfers) is not offered; an integer one needs no filtering.
        let mut weak = offer(true, &[]);
        weak.1.insert(F::A2B10G10R10_SNORM_PACK32, Ff::SAMPLED_IMAGE | Ff::TRANSFER_SRC | Ff::TRANSFER_DST);
        weak.1.insert(F::A2B10G10R10_SINT_PACK32, Ff::SAMPLED_IMAGE | Ff::TRANSFER_SRC | Ff::TRANSFER_DST);
        weak.1.insert(F::A4B4G4R4_UNORM_PACK16, Ff::SAMPLED_IMAGE | Ff::SAMPLED_IMAGE_FILTER_LINEAR | Ff::TRANSFER_DST);
        assert_eq!(resolve_in(51, &weak), Err(name::TEXTURE_FORMAT_NOT_OFFERED));
        assert_eq!(resolve_in(55, &weak).unwrap().format, F::A2B10G10R10_SINT_PACK32);
        assert_eq!(resolve_in(136, &weak), Err(name::TEXTURE_FORMAT_NOT_OFFERED));
        // 4_4 (R4G4, Vulkan 1.0: no maintenance5 or 4444 report involved): a device that lacks any one required feature has no 4_4, and one that offers only its neighbours gets no near format.
        for missing in [Ff::SAMPLED_IMAGE, Ff::SAMPLED_IMAGE_FILTER_LINEAR, Ff::TRANSFER_SRC, Ff::TRANSFER_DST] {
            let mut part = offer(true, &[]);
            part.1.insert(F::R4G4_UNORM_PACK8, full() & !missing);
            assert_eq!(resolve_in(137, &part), Err(name::TEXTURE_FORMAT_NOT_OFFERED), "without {missing:?}");
        }
        assert_eq!(resolve_in(137, &offer(false, &[F::R4G4_UNORM_PACK8])), Ok(NativeFormat { format: F::R4G4_UNORM_PACK8, chan: [1, 0, 2, 3] }));
        assert_eq!(resolve_in(137, &offer(true, &[F::R8G8_UNORM, F::R8_UNORM, F::R4G4B4A4_UNORM_PACK16])), Err(name::TEXTURE_FORMAT_NOT_OFFERED));
        // The layouts no Vulkan format has stay unmapped (10_10_10_2 USCALED and SSCALED, 11_11_10 and the rest): not a device question.
        for id in [46u16, 47, 52, 53, 30, 31, 32, 33, 34, 35, 37, 38, 39, 40, 41, 42, 43] {
            assert_eq!(resolve_in(id, &all), Err(name::TEXTURE_FORMAT), "id {id}");
        }
        // The kind of a candidate is the kind of its T# format.
        for id in [51u16, 55, 134, 135, 136, 137, 44, 45, 48, 49] {
            let f = kind_format(id).unwrap();
            assert_eq!(format!("{f:?}").contains("SINT"), id == 55 || id == 49);
        }
        assert_eq!(kind_format(56), Some(F::R8G8B8A8_UNORM));
        assert_eq!(kind_format(137), Some(F::R4G4_UNORM_PACK8));
        assert_eq!(kind_format(46), None);
        assert_eq!(kind_format(47), None);
    }

    /// 10_10_10_2 (T# 44 to 49, `rdna::format`: the 2-bit channel c0 in bits 0..1, then c1, c2, c3 of 10 bits) is repacked into the
    /// `A2B10G10R10` form of its number kind: UNORM, SNORM, UINT and SINT map where the device offers the format (the integer kinds need no
    /// linear filtering), the scaled kinds stay unmapped on every device. The texel's repack is one rotate by two bits, and it is its own
    /// inverse pair; the channel order puts stored channel 0 on A and 1, 2, 3 on R, G, B. The 2_10_10_10 formats are not repacked.
    #[test]
    fn a_10_10_10_2_texture_is_repacked_into_the_a2b10g10r10_form_of_its_number_kind() {
        use vk::Format as F;
        // The layout test: only the [2, 10, 10, 10] formats (and no block format) are repacked.
        for id in 0u16..512 {
            let want = matches!(id, 44..=49);
            assert_eq!(is_repacked(id), want, "id {id}");
        }
        // Every number kind: the format, the order, the device gate.
        let kinds: [(u16, Option<F>, &str); 6] = [
            (44, Some(F::A2B10G10R10_UNORM_PACK32), "UNORM"),
            (45, Some(F::A2B10G10R10_SNORM_PACK32), "SNORM"),
            (46, None, "USCALED"),
            (47, None, "SSCALED"),
            (48, Some(F::A2B10G10R10_UINT_PACK32), "UINT"),
            (49, Some(F::A2B10G10R10_SINT_PACK32), "SINT"),
        ];
        let all = offer(true, &[F::A2B10G10R10_UNORM_PACK32, F::A2B10G10R10_SNORM_PACK32, F::A2B10G10R10_UINT_PACK32, F::A2B10G10R10_SINT_PACK32, F::A2B10G10R10_USCALED_PACK32, F::A2B10G10R10_SSCALED_PACK32]);
        for (id, f, kind) in kinds {
            assert!(rdna::format::gfx10(id).unwrap().name.ends_with(kind), "id {id}");
            match f {
                Some(f) => assert_eq!(resolve_in(id, &all), Ok(NativeFormat { format: f, chan: [3, 0, 1, 2] }), "id {id}"),
                // A device that even offers the scaled formats for sampling does not make them a sampled kind: no candidate, no near format.
                None => assert_eq!(resolve_in(id, &all), Err(name::TEXTURE_FORMAT), "id {id}"),
            }
            // A device that offers none of the formats: the named fallback for the four mapped kinds.
            assert_eq!(resolve_in(id, &offer(true, &[])), if f.is_some() { Err(name::TEXTURE_FORMAT_NOT_OFFERED) } else { Err(name::TEXTURE_FORMAT) }, "id {id}");
        }
        // Half offered: UNORM and SNORM need linear filtering; UINT and SINT do not.
        let ff = |f: Ff| f | Ff::SAMPLED_IMAGE | Ff::TRANSFER_SRC | Ff::TRANSFER_DST;
        let mut half = offer(true, &[]);
        for f in [F::A2B10G10R10_UNORM_PACK32, F::A2B10G10R10_SNORM_PACK32, F::A2B10G10R10_UINT_PACK32, F::A2B10G10R10_SINT_PACK32] {
            half.1.insert(f, ff(Ff::empty()));
        }
        assert_eq!(resolve_in(44, &half), Err(name::TEXTURE_FORMAT_NOT_OFFERED));
        assert_eq!(resolve_in(45, &half), Err(name::TEXTURE_FORMAT_NOT_OFFERED));
        assert_eq!(resolve_in(48, &half).unwrap().format, F::A2B10G10R10_UINT_PACK32);
        assert_eq!(resolve_in(49, &half).unwrap().format, F::A2B10G10R10_SINT_PACK32);
        // Must change nothing: the old table's 2_10_10_10 UNORM and UINT (50, 54) ask nothing of the device and keep the identity order.
        for id in [50u16, 54] {
            let r = resolve_in(id, &offer(true, &[])).unwrap();
            assert_eq!((Some(r.format), r.chan), (oracle::vk_format(id), IDENTITY_CHAN), "id {id}");
            assert!(!is_repacked(id));
        }
        // The repack: c0 = 1 (bits 0..1), c1 = 2, c2 = 3, c3 = 4 (10 bits each) becomes A = 1, R = 2, G = 3, B = 4 of A2B10G10R10
        // (Vulkan spec, "Packed formats": R bits 0..9, G 10..19, B 20..29, A 30..31).
        let guest = 1u32 | (2 << 2) | (3 << 12) | (4 << 22);
        let image = repack_texel(guest);
        assert_eq!((image & 0x3ff, (image >> 10) & 0x3ff, (image >> 20) & 0x3ff, image >> 30), (2, 3, 4, 1));
        // Through the channel order: stored channel i is component chan[i] (0 R, 1 G, 2 B, 3 A).
        let comps = [image & 0x3ff, (image >> 10) & 0x3ff, (image >> 20) & 0x3ff, image >> 30];
        let chan = resolve_in(44, &all).unwrap().chan;
        assert_eq!([1, 2, 3, 4], [0, 1, 2, 3].map(|i| comps[chan[i] as usize]));
        // The inverse pair, over the edge values of each field and a spread of other words.
        for w in [0u32, !0, 1, 3, 0x3ff << 2, 0x3ff << 12, 0x3ff << 22, 0x8000_0000, 0x1234_5678, 0xdead_beef] {
            assert_eq!(unpack_texel(repack_texel(w)), w);
            assert_eq!(repack_texel(unpack_texel(w)), w);
        }
        // The channel order also moves the border key: the view's selectors x y z w name the format's A R G B components.
        let dst = |sels: [u16; 4]| sels[0] | sels[1] << 3 | sels[2] << 6 | sels[3] << 9;
        let t = |fmt: u32, d: u16| {
            let mut w = [0x0010_0000, (fmt << 20), 0, d as u32 | (9 << 28), 0, 0, 0, 0];
            w[2] = 15;
            Tsharp::decode(&w)
        };
        made_up_device(None);
        // x y z w (4 5 6 7) read stored channels 0 1 2 3, which are the components A R G B (7 4 5 6).
        assert_eq!(view_dst_sel(&t(44, dst([4, 5, 6, 7]))), dst([7, 4, 5, 6]));
        assert_eq!(view_dst_sel(&t(48, dst([5, 1, 0, 4]))), dst([4, 1, 0, 7]));
        assert_eq!(view_dst_sel(&t(50, dst([4, 5, 6, 7]))), dst([4, 5, 6, 7]), "2_10_10_10 is the identity order");
        // The component mapping of the view goes through the same order.
        use vk::ComponentSwizzle as S;
        let m = in_components(vk::ComponentMapping { r: S::R, g: S::G, b: S::B, a: S::A }, [3, 0, 1, 2]);
        assert_eq!([m.r, m.g, m.b, m.a], [S::A, S::R, S::G, S::B]);
    }

    /// The component mapping and the border key follow the channel order; the identity order and the constants change nothing.
    #[test]
    fn a_view_of_a_reversed_format_reads_the_stored_channels() {
        use vk::ComponentSwizzle as S;
        let q = |m: vk::ComponentMapping| [m.r, m.g, m.b, m.a];
        let cm = |r, g, b, a| vk::ComponentMapping { r, g, b, a };
        let xyzw = cm(S::R, S::G, S::B, S::A);
        assert_eq!(q(in_components(xyzw, IDENTITY_CHAN)), q(xyzw));
        // 5_5_5_1 as R5G5B5A1: stored x (the 1 bit) is the A component, w is R.
        assert_eq!(q(in_components(xyzw, REVERSED)), [S::A, S::B, S::G, S::R]);
        // A selector of a constant stays; the selectors of a swapped mapping move with their channel.
        let m = cm(S::A, S::ONE, S::ZERO, S::R);
        assert_eq!(q(in_components(m, REVERSED)), [S::R, S::ONE, S::ZERO, S::A]);
        assert_eq!(q(in_components(m, [2, 1, 0, 3])), [S::A, S::ONE, S::ZERO, S::B]);
        // The border key: the T# word's DST_SEL with its x y z w selectors renamed.
        let dst = |sels: [u16; 4]| sels[0] | sels[1] << 3 | sels[2] << 6 | sels[3] << 9;
        let t = |fmt: u32, d: u16| {
            let mut w = [0x0010_0000, (fmt << 20), 0, d as u32 | (9 << 28), 0, 0, 0, 0];
            w[2] = 15;
            Tsharp::decode(&w)
        };
        made_up_device(None);
        assert_eq!(view_dst_sel(&t(56, dst([4, 5, 6, 7]))), dst([4, 5, 6, 7]), "an old-table format is unchanged");
        assert_eq!(view_dst_sel(&t(135, dst([4, 5, 6, 7]))), dst([7, 6, 5, 4]));
        assert_eq!(view_dst_sel(&t(135, dst([7, 1, 0, 4]))), dst([4, 1, 0, 7]));
        assert_eq!(view_dst_sel(&t(136, dst([4, 5, 6, 7]))), dst([4, 5, 6, 7]), "A4B4G4R4 is the identity order");
        // 4_4 as R4G4: x and y name the components G and R (4 to 5, 5 to 4); z and w keep their own.
        assert_eq!(view_dst_sel(&t(137, dst([4, 5, 6, 7]))), dst([5, 4, 6, 7]));
        // A device that offers only R4G4B4A4: the reversed order, so the key follows it.
        made_up_device(Some((true, [(vk::Format::R4G4B4A4_UNORM_PACK16, full())].into_iter().collect())));
        assert_eq!(view_dst_sel(&t(136, dst([4, 5, 6, 7]))), dst([7, 6, 5, 4]));
        // A device that offers none: the word is left as it is (the texture is refused).
        made_up_device(Some((true, HashMap::new())));
        assert_eq!(view_dst_sel(&t(136, dst([7, 6, 5, 4]))), dst([7, 6, 5, 4]));
        assert_eq!(view_dst_sel(&t(137, dst([4, 5, 6, 7]))), dst([4, 5, 6, 7]));
        made_up_device(None);
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn device_cache_checks_each_offer_once_and_skips_illegal_enumerants() {
        use vk::Format as F;
        let (index, choices) = candidates(136).unwrap();
        let calls = Cell::new(0);
        let features = |f| {
            calls.set(calls.get() + 1);
            assert_eq!(f, F::R4G4B4A4_UNORM_PACK16);
            required(f)
        };
        let portable = DeviceOffer { maintenance5: false, core_4444: false, features: &features };
        let first = SampledFormatCache::new();
        assert_eq!(first.resolve(index, choices, &portable).unwrap().chan, REVERSED);
        assert_eq!(first.resolve(index, choices, &portable).unwrap().chan, REVERSED);
        assert_eq!(calls.get(), 1);

        let second = SampledFormatCache::new();
        let core = DeviceOffer { core_4444: true, features: &required, ..portable };
        assert_eq!(second.resolve(index, choices, &core).unwrap().format, F::A4B4G4R4_UNORM_PACK16);
        assert_eq!(first.resolve(index, choices, &core).unwrap().format, F::R4G4B4A4_UNORM_PACK16);

        let never_query = |_| panic!("maintenance5-only enumerant");
        let no_m5 = DeviceOffer { maintenance5: false, core_4444: true, features: &never_query };
        // The core A1R5G5B5 fallback is queryable even without maintenance5.
        let record = Cell::new(false);
        let one_fallback = |f| {
            assert_eq!(f, F::A1R5G5B5_UNORM_PACK16);
            record.set(true);
            required(f)
        };
        let no_m5 = DeviceOffer { features: &one_fallback, ..no_m5 };
        assert_eq!(resolve_with(134, &no_m5).unwrap().chan, [2, 1, 0, 3]);
        assert!(record.get());
    }

    #[test]
    fn the_four_four_format_is_queried_once_per_device_and_needs_no_version_or_extension() {
        use vk::Format as F;
        let (index, choices) = candidates(137).unwrap();
        assert_eq!((index, choices.len()), (9, 1));
        assert_eq!((choices[0].format, choices[0].chan), (F::R4G4_UNORM_PACK8, [1, 0, 2, 3]));
        // Offered: one device query, kept; neither maintenance5 nor the 4444 report matters.
        let calls = Cell::new(0);
        let offered = |f: vk::Format| {
            calls.set(calls.get() + 1);
            assert_eq!(f, F::R4G4_UNORM_PACK8);
            required(f)
        };
        let device = DeviceOffer { maintenance5: false, core_4444: false, features: &offered };
        let cache = SampledFormatCache::new();
        for _ in 0..3 {
            assert_eq!(cache.resolve(index, choices, &device), Ok(NativeFormat { format: F::R4G4_UNORM_PACK8, chan: [1, 0, 2, 3] }));
        }
        assert_eq!(calls.get(), 1);
        // Not offered: the named refusal, kept too (one query, no near format).
        let asked = Cell::new(0);
        let none = |f: vk::Format| {
            asked.set(asked.get() + 1);
            assert_eq!(f, F::R4G4_UNORM_PACK8);
            vk::FormatFeatureFlags::empty()
        };
        let device = DeviceOffer { maintenance5: true, core_4444: true, features: &none };
        let cache = SampledFormatCache::new();
        for _ in 0..3 {
            assert_eq!(cache.resolve(index, choices, &device), Err(name::TEXTURE_FORMAT_NOT_OFFERED));
        }
        assert_eq!(asked.get(), 1);
    }

    #[test]
    fn each_required_sampled_feature_is_checked() {
        use vk::Format as F;
        use vk::FormatFeatureFlags as B;
        for (id, fmt) in [(44, F::A2B10G10R10_UNORM_PACK32), (48, F::A2B10G10R10_UINT_PACK32), (137, F::R4G4_UNORM_PACK8)] {
            for bit in [B::SAMPLED_IMAGE, B::TRANSFER_SRC, B::TRANSFER_DST, B::SAMPLED_IMAGE_FILTER_LINEAR] {
                let full = required(fmt);
                let without = |f| { assert_eq!(f, fmt); full & !bit };
                let offer = DeviceOffer { maintenance5: false, core_4444: false, features: &without };
                assert_eq!(resolve_with(id, &offer).is_ok(), !full.contains(bit), "ID {id}: {bit:?}");
            }
        }
    }
}
