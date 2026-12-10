//! The native path's own map from a T# FORMAT to the Vulkan format of its image, for the colour layouts a target writes that the old
//! core's table (`crate::gpu::images::vk_format`) has no entry for, taken only where the device offers the format.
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
//!
//! A format whose stored channels run the other way round than the Vulkan format's components carries `chan`: stored channel `i` is
//! Vulkan component `chan[i]` (0 R, 1 G, 2 B, 3 A). The view's component mapping and the DCC clear value are put through it, so the
//! shader's channel `x` (T# DST_SEL 4) still reads the stored channel 0.
//!
//! No Vulkan format has the layout of 10_10_10_2 (the 2-bit channel in the least significant bits) or of 10_11_11 and 11_11_10 in a
//! number kind other than the one the table maps, so those T# formats stay `texture_format_unmapped` (the Vulkan spec's format list
//! is the source: every 32-bit packed 10-bit format puts its 2-bit channel in bits 30..31).
//!
//! A format here is taken only where the device reports its features (`VkFormatProperties::optimalTilingFeatures`): sampled, both
//! transfer directions, and linear filtering for a normalized or float one (an integer format has none). A device that offers no
//! candidate gets the named refusal `texture_format_not_offered`; the T# is a hole, never a near format.
//! Cost: none per frame; a table lookup per T# use for the five formats here and none for any other (one device query per format,
//! kept).

use super::*;

/// The channel order of a Vulkan format that holds the stored channels as they are (stored channel i is component i).
pub const IDENTITY_CHAN: [u8; 4] = [0, 1, 2, 3];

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
    /// The format needs `VK_KHR_maintenance5` (or Vulkan 1.4) to be named at all.
    maintenance5: bool,
}

const REVERSED: [u8; 4] = [3, 2, 1, 0];

/// The formats a T# FORMAT may be made as when the old table has none, best first.
fn candidates(id: u16) -> &'static [Cand] {
    use vk::Format as F;
    const SNORM: &[Cand] = &[Cand { format: F::A2B10G10R10_SNORM_PACK32, chan: IDENTITY_CHAN, maintenance5: false }];
    const SINT: &[Cand] = &[Cand { format: F::A2B10G10R10_SINT_PACK32, chan: IDENTITY_CHAN, maintenance5: false }];
    const A1555: &[Cand] = &[
        Cand { format: F::A1B5G5R5_UNORM_PACK16_KHR, chan: IDENTITY_CHAN, maintenance5: true },
        Cand { format: F::A1R5G5B5_UNORM_PACK16, chan: [2, 1, 0, 3], maintenance5: false },
    ];
    const A5551: &[Cand] = &[Cand { format: F::R5G5B5A1_UNORM_PACK16, chan: REVERSED, maintenance5: false }];
    const A4444: &[Cand] = &[Cand { format: F::A4B4G4R4_UNORM_PACK16, chan: IDENTITY_CHAN, maintenance5: false }, Cand { format: F::R4G4B4A4_UNORM_PACK16, chan: REVERSED, maintenance5: false }];
    match id {
        51 => SNORM,
        55 => SINT,
        134 => A1555,
        135 => A5551,
        136 => A4444,
        _ => &[],
    }
}

/// What the device reports: `VK_KHR_maintenance5` (or Vulkan 1.4), and the features of a format for optimal tiling.
pub struct DeviceOffer<'a> {
    pub maintenance5: bool,
    pub features: &'a dyn Fn(vk::Format) -> vk::FormatFeatureFlags,
}

/// The features a sampled texture of `format` needs (Vulkan spec, `VkFormatFeatureFlagBits`): sampled, a source and destination of
/// transfers (the upload and the clear), and linear filtering for a format that is not an integer one.
fn required(format: vk::Format) -> vk::FormatFeatureFlags {
    let base = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST;
    if format == vk::Format::A2B10G10R10_SINT_PACK32 {
        base
    } else {
        base | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
    }
}

/// The Vulkan format of the T# format `id` for a device that reports `offer`: the old table's format with the identity order (no
/// question asked of the device: unchanged), else the first candidate the device offers.
pub fn resolve_with(id: u16, offer: &DeviceOffer<'_>) -> Result<NativeFormat, &'static str> {
    if let Some(format) = old::vk_format(id) {
        return Ok(NativeFormat { format, chan: IDENTITY_CHAN });
    }
    let cands = candidates(id);
    if cands.is_empty() {
        return Err(name::TEXTURE_FORMAT);
    }
    cands
        .iter()
        .find(|c| (!c.maintenance5 || offer.maintenance5) && (offer.features)(c.format).contains(required(c.format)))
        .map(|c| NativeFormat { format: c.format, chan: c.chan })
        .ok_or(name::TEXTURE_FORMAT_NOT_OFFERED)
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

/// [`resolve_with`] for the device of this process (kept per format after the first question).
pub fn resolve(id: u16) -> Result<NativeFormat, &'static str> {
    if let Some(format) = old::vk_format(id) {
        return Ok(NativeFormat { format, chan: IDENTITY_CHAN });
    }
    #[cfg(test)]
    {
        return MADE_UP.with(|m| match &*m.borrow() {
            Some((m5, feats)) => resolve_with(id, &DeviceOffer { maintenance5: *m5, features: &|f| feats.get(&f).copied().unwrap_or_default() }),
            None => resolve_with(id, &DeviceOffer { maintenance5: true, features: &|_| vk::FormatFeatureFlags::from_raw(!0) }),
        });
    }
    #[cfg(not(test))]
    {
        static KEPT: std::sync::Mutex<Vec<(u16, Result<NativeFormat, &'static str>)>> = std::sync::Mutex::new(Vec::new());
        let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, r)) = kept.iter().find(|(i, _)| *i == id) {
            return *r;
        }
        let c = ctx();
        let r = resolve_with(id, &DeviceOffer { maintenance5: c.maintenance5, features: &|f| unsafe { c.instance.get_physical_device_format_properties(c.pdev, f) }.optimal_tiling_features });
        kept.push((id, r));
        r
    }
}

/// The Vulkan format a T# format is made as when only its kind matters (an integer or sRGB view, a byte size): the old table's, else the
/// best candidate. Every candidate of a format has the same number kind.
pub fn kind_format(id: u16) -> Option<vk::Format> {
    old::vk_format(id).or_else(|| candidates(id).first().map(|c| c.format))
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

    fn full() -> Ff {
        Ff::SAMPLED_IMAGE | Ff::SAMPLED_IMAGE_FILTER_LINEAR | Ff::TRANSFER_SRC | Ff::TRANSFER_DST
    }

    fn offer(m5: bool, have: &[vk::Format]) -> (bool, HashMap<vk::Format, Ff>) {
        (m5, have.iter().map(|f| (*f, full())).collect())
    }

    fn resolve_in(id: u16, dev: &(bool, HashMap<vk::Format, Ff>)) -> Result<NativeFormat, &'static str> {
        resolve_with(id, &DeviceOffer { maintenance5: dev.0, features: &|f| dev.1.get(&f).copied().unwrap_or_default() })
    }

    /// Every colour layout a target writes that the old table has no entry for: each T# format of it has a native mapping or a named
    /// refusal, and the mapping is taken only where a made-up device reports its features. A device that lacks them gets the named
    /// fallback (the second candidate, else `texture_format_not_offered`); the old table's formats are unchanged and ask nothing.
    #[test]
    fn the_new_texture_formats_are_taken_only_where_the_device_offers_them() {
        use vk::Format as F;
        let none = offer(true, &[]);
        let all = offer(true, &[F::A2B10G10R10_SNORM_PACK32, F::A2B10G10R10_SINT_PACK32, F::A4B4G4R4_UNORM_PACK16, F::R4G4B4A4_UNORM_PACK16, F::A1B5G5R5_UNORM_PACK16_KHR, F::A1R5G5B5_UNORM_PACK16, F::R5G5B5A1_UNORM_PACK16]);
        // A device that reports nothing: every new format is the named refusal; the old table's formats still map (no question asked).
        for id in [51u16, 55, 134, 135, 136] {
            assert_eq!(resolve_in(id, &none), Err(name::TEXTURE_FORMAT_NOT_OFFERED), "id {id}");
        }
        for id in [1u16, 20, 56, 50, 54, 71, 133, 36, 130] {
            let r = resolve_in(id, &none).unwrap();
            assert_eq!((Some(r.format), r.chan), (old::vk_format(id), IDENTITY_CHAN), "id {id}");
        }
        // A device that offers everything.
        let r = |id| resolve_in(id, &all).unwrap();
        assert_eq!(r(51), NativeFormat { format: F::A2B10G10R10_SNORM_PACK32, chan: IDENTITY_CHAN });
        assert_eq!(r(55), NativeFormat { format: F::A2B10G10R10_SINT_PACK32, chan: IDENTITY_CHAN });
        assert_eq!(r(136), NativeFormat { format: F::A4B4G4R4_UNORM_PACK16, chan: IDENTITY_CHAN });
        assert_eq!(r(134), NativeFormat { format: F::A1B5G5R5_UNORM_PACK16_KHR, chan: IDENTITY_CHAN });
        assert_eq!(r(135), NativeFormat { format: F::R5G5B5A1_UNORM_PACK16, chan: REVERSED });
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
        // The layouts no Vulkan format has stay unmapped (10_10_10_2 in every number kind, 11_11_10 and the rest): not a device question.
        for id in (44u16..=49).chain([30, 31, 32, 33, 34, 35, 37, 38, 39, 40, 41, 42, 43]) {
            assert_eq!(resolve_in(id, &all), Err(name::TEXTURE_FORMAT), "id {id}");
        }
        // The kind of a candidate is the kind of its T# format.
        for id in [51u16, 55, 134, 135, 136] {
            let f = kind_format(id).unwrap();
            assert_eq!(format!("{f:?}").contains("SINT"), id == 55);
        }
        assert_eq!(kind_format(56), Some(F::R8G8B8A8_UNORM));
        assert_eq!(kind_format(44), None);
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
        // A device that offers only R4G4B4A4: the reversed order, so the key follows it.
        made_up_device(Some((true, [(vk::Format::R4G4B4A4_UNORM_PACK16, full())].into_iter().collect())));
        assert_eq!(view_dst_sel(&t(136, dst([4, 5, 6, 7]))), dst([7, 6, 5, 4]));
        // A device that offers none: the word is left as it is (the texture is refused).
        made_up_device(Some((true, HashMap::new())));
        assert_eq!(view_dst_sel(&t(136, dst([7, 6, 5, 4]))), dst([7, 6, 5, 4]));
        made_up_device(None);
    }
}
