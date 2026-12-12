//! `force_degamma` through an sRGB view (piece cgshdsampler2): the S# bit (word 0 bit 20, RDNA2 ISA Table 46: "force format to srgb if
//! data_format allows") is read as the sRGB twin of the T#'s format, the native PC way. Vulkan spec, "Format Compatibility Classes": a
//! `_UNORM` format and the `_SRGB` format of the same name are in one compatibility class, so an image made with
//! `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT` can be viewed as either; `VkImageFormatListCreateInfo` (Vulkan 1.2 core) names the formats the
//! image may be viewed as, which lets the driver keep it compressed. These tests are the pure parts: the twin table, the view decision, the
//! image-creation decision for a made-up device report (with and without image format lists), the flags of the uses and the key purposes.
//! The device part (a real image and its views) is in `views/join.rs`.
//!
//! Cost per frame of the rules under test: none from the tests; the rules are a table lookup when an image is made and a bit test when a
//! view is asked for.

use super::*;
use srgbpair::{HeldView, PairBranch, Want, held_view_format, held_view_format_for, unorm_couple_of};
use crate::gpu::native_frame::bindless::Purpose as KeyPurpose;
use vk::Format as F;

/// Every format the T# decode makes that has an sRGB twin, with the twin (Vulkan spec, Formats: the `_SRGB` format of one name).
const PAIRS: [(vk::Format, vk::Format); 10] = [
    (F::R8_UNORM, F::R8_SRGB),
    (F::R8G8_UNORM, F::R8G8_SRGB),
    (F::R8G8B8A8_UNORM, F::R8G8B8A8_SRGB),
    (F::B8G8R8A8_UNORM, F::B8G8R8A8_SRGB),
    (F::A8B8G8R8_UNORM_PACK32, F::A8B8G8R8_SRGB_PACK32),
    (F::BC1_RGB_UNORM_BLOCK, F::BC1_RGB_SRGB_BLOCK),
    (F::BC1_RGBA_UNORM_BLOCK, F::BC1_RGBA_SRGB_BLOCK),
    (F::BC2_UNORM_BLOCK, F::BC2_SRGB_BLOCK),
    (F::BC3_UNORM_BLOCK, F::BC3_SRGB_BLOCK),
    (F::BC7_UNORM_BLOCK, F::BC7_SRGB_BLOCK),
];

/// Formats of the T# table that have no sRGB twin (floats, integers, snorm, packed, the other block formats, depth).
const NO_PAIR: [vk::Format; 12] = [
    F::R16_SFLOAT, F::R16G16B16A16_SFLOAT, F::R32_SFLOAT, F::R8G8B8A8_SNORM, F::R8G8B8A8_UINT, F::R8_UINT, F::R16G16_UNORM,
    F::B10G11R11_UFLOAT_PACK32, F::BC4_UNORM_BLOCK, F::BC6H_UFLOAT_BLOCK, F::D32_SFLOAT, F::B5G6R5_UNORM_PACK16,
];

#[test]
fn the_srgb_twin_of_every_listed_format_and_no_other() {
    for (unorm, srgb) in PAIRS {
        assert_eq!(srgb_twin(unorm), Some(srgb), "{unorm:?}");
        assert!(!is_srgb_format(unorm) && is_srgb_format(srgb), "{unorm:?}");
        // The twin has the same texel size and is no UNORM format: a view of the one is a view of the other's bytes.
        assert_eq!(srgb_twin(srgb), None, "an sRGB format has no further twin: {srgb:?}");
        assert_eq!(texel_bytes_of(unorm), texel_bytes_of(srgb), "{unorm:?}");
        assert_eq!(is_compressed(unorm), is_compressed(srgb), "{unorm:?}");
    }
    for f in NO_PAIR {
        assert_eq!(srgb_twin(f), None, "{f:?}");
        assert!(!is_srgb_format(f), "{f:?}");
    }
    // The sRGB formats the T# decode itself makes (`view_format_is_srgb`) are the twins of the table.
    for code in [128u16, 129, 130, 170, 172, 174, 182] {
        let f = format_table::base_format(code).unwrap_or_else(|| panic!("format {code}"));
        assert!(is_srgb_format(f), "{f:?}");
    }
    for code in [1u16, 14, 56, 169, 171, 173, 181] {
        let f = format_table::base_format(code).unwrap_or_else(|| panic!("format {code}"));
        assert!(srgb_twin(f).is_some(), "format {code}: {f:?}");
    }
}

fn texel_bytes_of(f: vk::Format) -> u32 {
    format_table::aspect_bytes(f, vk::ImageAspectFlags::COLOR).unwrap()
}

/// The view a force-degamma sampler reads an image through: an sRGB format is its own view; a UNORM format with a twin reads through the
/// twin when the image was declared with it (its own format is the twin, or `Entry::srgb_pair` says so); every other format, and an image not
/// declared with the twin, is a named refusal.
#[test]
fn the_degamma_view_is_the_twin_the_image_was_made_with_or_a_named_refusal() {
    let view = |requested, image, pair| {
        held_view_format(requested, Some((image, pair)),
            |_| Err((PairBranch::NoFormatList, name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT)), ())
    };
    for (unorm, srgb) in PAIRS {
        assert_eq!(view(unorm, unorm, Some(srgb)), Ok(HeldView::Existing(srgb)));
        assert_eq!(view(unorm, unorm, None), Err(name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT));
        assert_eq!(view(unorm, srgb, None), Ok(HeldView::Existing(srgb)));
        assert_eq!(view(srgb, srgb, None), Ok(HeldView::Existing(srgb)));
        assert_eq!(view(srgb, unorm, Some(srgb)), Ok(HeldView::Existing(srgb)));
    }
    assert_eq!(view(F::R8_UNORM, F::R8_UNORM, Some(F::R8G8_SRGB)), Err(name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT));
    for f in NO_PAIR {
        assert_eq!(view(f, f, None), Err(name::TEXTURE_DEGAMMA_NO_PAIR));
        assert_eq!(view(f, f, Some(F::R8G8B8A8_SRGB)), Err(name::TEXTURE_DEGAMMA_NO_PAIR));
    }
}

/// The image is made viewable as its twin only where the device offers image format lists (Vulkan 1.2 core: `vk::image_format_list`) and the
/// device creates such an image; a device without lists makes every image as it always did (the must-change-nothing case: no flag, no list),
/// and a force-degamma use of an image of it is `texture_force_degamma_no_view_format`. A made-up device report decides it in a test.
#[test]
fn a_device_without_image_format_lists_makes_no_srgb_pair() {
    for (unorm, srgb) in PAIRS {
        assert_eq!(srgb_pair_of(unorm, true, true), Some(srgb), "{unorm:?}");
        assert_eq!(srgb_pair_of(unorm, false, true), None, "no lists: {unorm:?}");
        assert_eq!(srgb_pair_of(unorm, true, false), None, "the device refuses such an image: {unorm:?}");
        assert_eq!(srgb_pair_of(srgb, true, true), None, "an sRGB format needs no twin: {srgb:?}");
    }
    for f in NO_PAIR {
        assert_eq!(srgb_pair_of(f, true, true), None, "{f:?}");
    }
    // The report the made-up device gives.
    let _lists = crate::mem::test_state::device_report::set_image_format_list(true);
    assert!(crate::gpu::vk::image_format_list());
    {
        let _none = crate::mem::test_state::device_report::set_image_format_list(false);
        assert!(!crate::gpu::vk::image_format_list());
        // The store asks the device first: with no lists it asks the driver nothing and gives no pair, whatever the shape.
        let mut store = NativeImages::new();
        for (unorm, _) in PAIRS {
            assert_eq!(store.srgb_pair_for(unorm, vk::ImageUsageFlags::SAMPLED, false, false, (16, 16, 1, 1), false), None, "{unorm:?}");
        }
        assert!(store.srgb_views.srgb_limits.is_empty(), "no driver call without lists");
    }
    assert!(crate::gpu::vk::image_format_list(), "the guard restores the earlier report");
}

/// The two flags of `ImageUses` for `force_degamma` from an image's fetches and the S# words the stage resolved: a sample through a
/// force-degamma sampler is a degamma use; every other fetch (a sampler without the bit, a sampler not known, a gather, a load or any
/// other use) is not, and `no_degamma` is set only when both kinds are present, so an image no force-degamma sampler reads keeps its uses.
#[test]
fn the_flags_of_the_uses_of_an_image_by_what_samples_it() {
    use crate::gpu::native_frame::images::Fetch::{Gather, Sample, SampleLz, Whole};
    let set = [1 << 20, 0, 0, 0];
    let clear = [0u32; 4];
    let sampler = |s: usize| match s {
        0 | 2 => Some(set),
        1 => Some(clear),
        _ => None, // 9: a sampler the stage cannot read
    };
    let flags = |f: &[Fetch]| degamma_of_fetches(f, sampler);
    // Nothing known about an image no instruction uses: no flag (an image no force-degamma sampler reads keeps its uses).
    assert_eq!(flags(&[]), (false, false));
    // Force-degamma samplers alone, plain or explicit-LOD: the sRGB view.
    assert_eq!(flags(&[Sample(0)]), (true, false));
    assert_eq!(flags(&[SampleLz(0), Sample(2)]), (true, false));
    // No force-degamma sampler at all: the flags stay clear whatever else reads the image.
    let none: [&[Fetch]; 5] = [&[Sample(1)], &[Sample(9)], &[Gather], &[Whole], &[Sample(1), Gather, Whole]];
    for f in none {
        assert_eq!(flags(f), (false, false), "{f:?}");
    }
    // Both kinds of use: one view cannot be both, the image store refuses it by name.
    for other in [Sample(1), Sample(9), SampleLz(1), Gather, Whole] {
        assert_eq!(flags(&[Sample(0), other]), (true, true), "{other:?}");
    }
    // ImageUses: the flags OR when two bindings of one T# merge, and the view is sRGB only while every use is a force-degamma one.
    let a = ImageUses { sample: true, degamma: true, ..Default::default() };
    let b = ImageUses { sample: true, ..Default::default() };
    assert!(a.srgb_view() && !b.srgb_view() && !ImageUses::default().srgb_view());
    assert!(a.merge(a).srgb_view());
    assert!(!a.merge(ImageUses { no_degamma: true, ..a }).srgb_view());
    assert_eq!(b.merge(ImageUses::default()), b, "must change nothing: no flag set");
    assert!(a.merge(b).degamma && !a.merge(b).no_degamma, "the draw adds the conflict of two bindings itself (`with_degamma_scope`)");
}

/// The key purposes of the sRGB views: each sampled purpose has one of its own (one image, two views, two keys), nothing else has, and the
/// GPU resolver never asks for them.
#[test]
fn the_srgb_view_has_a_key_purpose_of_its_own() {
    for (plain, srgb) in [
        (KeyPurpose::Sampled, KeyPurpose::SampledSrgb),
        (KeyPurpose::SampledReadOnly, KeyPurpose::SampledReadOnlySrgb),
        (KeyPurpose::SampledArray, KeyPurpose::SampledArraySrgb),
        (KeyPurpose::SampledReadOnlyArray, KeyPurpose::SampledReadOnlyArraySrgb),
    ] {
        assert_eq!(plain.srgb_of(), srgb);
        assert_ne!(plain as u8, srgb as u8);
        assert!(!crate::gpu::native_frame::resolve::IMAGE_PURPOSES.contains(&(srgb as u8)));
    }
    // The array form of a purpose then its sRGB form is the sRGB array purpose.
    assert_eq!(KeyPurpose::SampledReadOnly.array_of().srgb_of(), KeyPurpose::SampledReadOnlyArraySrgb);
    for other in [KeyPurpose::Storage, KeyPurpose::DepthRead, KeyPurpose::Sampler, KeyPurpose::CompareSampler, KeyPurpose::SampledSrgb] {
        assert_eq!(other.srgb_of(), other);
    }
}

/// The survey of a texture (the checks that come before anything is made) says what the use will say: one view for every use, and a format
/// with an sRGB twin. A use with no force-degamma flag is surveyed as before.
#[test]
fn the_survey_names_a_force_degamma_use_the_store_will_refuse() {
    let store = NativeImages::new();
    let rgba = good();
    let float = tsharp(9, 71, (64, 32), (0, 0, 0), false, 1);
    let sample = ImageUses { sample: true, ..Default::default() };
    let degamma = ImageUses { degamma: true, ..sample };
    assert!(store.survey_texture(&rgba, false, sample).is_empty());
    assert!(store.survey_texture(&rgba, false, degamma).is_empty());
    assert_eq!(store.survey_texture(&rgba, false, ImageUses { no_degamma: true, ..degamma }), vec![name::TEXTURE_DEGAMMA_MIXED]);
    assert_eq!(store.survey_texture(&rgba, true, degamma), vec![name::TEXTURE_DEGAMMA_MIXED], "a store through a force-degamma view");
    assert_eq!(store.survey_texture(&float, false, degamma), vec![name::TEXTURE_DEGAMMA_NO_PAIR]);
    // Must change nothing: the same float T# without the flag is not refused for its format.
    assert!(store.survey_texture(&float, false, sample).is_empty());
}

/// A missing twin requires a remake of a linear image of the T#'s format.
#[test]
fn an_image_is_made_again_only_where_the_twin_is_missing() {
    let usage = vk::ImageUsageFlags::SAMPLED;
    for (unorm, srgb) in PAIRS {
        let view = |requested, image, pair| held_view_format(requested, Some((image, pair)), |twin| {
            assert_eq!(twin, srgb);
            Ok(usage)
        }, ());
        assert_eq!(view(unorm, unorm, None), Ok(HeldView::Remake { format: srgb, usage }));
        assert_eq!(view(unorm, unorm, Some(srgb)), Ok(HeldView::Existing(srgb)));
        assert_eq!(view(unorm, srgb, None), Ok(HeldView::Existing(srgb)));
        assert_eq!(view(srgb, srgb, None), Ok(HeldView::Existing(srgb)));
        assert_eq!(view(srgb, unorm, None), Err(name::IMAGE_FORMAT_USAGE));
    }
}

/// The family flag is what makes an image of a base viewable as its twin: a store that no force-degamma sampler has read makes no pair, a
/// base in `srgb_family` makes one where the device allows it, and a made-up device without image format lists makes none whatever the family.
#[test]
fn only_a_guest_image_a_force_degamma_sampler_read_is_made_viewable_as_its_twin() {
    let mut store = NativeImages::new();
    assert!(store.srgb_views.srgb_family.is_empty() && store.srgb_views.srgb_remade == 0, "a new store holds no flag");
    // No device call is needed for the decision when the device reports no image format lists.
    let _none = crate::mem::test_state::device_report::set_image_format_list(false);
    store.srgb_views.srgb_family.insert(0x1000);
    for (unorm, _) in PAIRS {
        assert_eq!(store.srgb_pair_for(unorm, vk::ImageUsageFlags::SAMPLED, false, false, (16, 16, 1, 1), false), None, "{unorm:?}");
    }
    assert!(store.srgb_views.srgb_limits.is_empty(), "no driver call without lists");
    assert_eq!(store.srgb_views.srgb_remade, 0);
}

/// `skip_degamma` (S# word 0 bit 31, RDNA2 ISA Table 46: "disabled degamma (sRGBLinear) conversion") reads an sRGB image through the UNORM couple of its
/// format: the reverse of the twin table, and only for a format that is sRGB (covdesc2s3).
#[test]
fn the_unorm_couple_of_every_srgb_format_is_the_reverse_of_the_twin() {
    for (unorm, srgb) in PAIRS {
        assert_eq!(unorm_couple_of(srgb), Some(unorm), "{srgb:?}");
        assert_eq!(unorm_couple_of(unorm), None, "a UNORM format needs no couple: {unorm:?}");
        assert_eq!(srgbpair::couple_of(srgb, Want::Unorm), Some(unorm));
        assert_eq!(srgbpair::couple_of(unorm, Want::Srgb), Some(srgb));
        // The creation condition of an image read through skip views: an sRGB format with the couple declared in its list.
        assert_eq!(srgbpair::couple_of(srgb, Want::Srgb), None);
    }
    for f in NO_PAIR {
        assert_eq!(unorm_couple_of(f), None, "{f:?}");
    }
}

/// The view a skip-degamma use asks: the UNORM couple the image was made with, the image's own format when the T# is not sRGB (the bit has nothing to
/// disable), or a remake that declares it; each failure is named.
#[test]
fn the_skip_degamma_view_is_the_couple_the_image_was_made_with_or_a_named_refusal() {
    let view = |requested, image, pair| {
        held_view_format_for(Want::Unorm, requested, Some((image, pair)),
            |_| Err((PairBranch::NoFormatList, name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT)), ())
    };
    for (unorm, srgb) in PAIRS {
        assert_eq!(view(srgb, srgb, Some(unorm)), Ok(HeldView::Existing(unorm)));
        assert_eq!(view(srgb, srgb, None), Err(name::TEXTURE_DEGAMMA_NO_VIEW_FORMAT));
        assert_eq!(view(srgb, unorm, None), Ok(HeldView::Existing(unorm)));
        assert_eq!(view(unorm, unorm, None), Ok(HeldView::Existing(unorm)), "not sRGB: the plain view");
    }
    for f in NO_PAIR {
        assert_eq!(view(f, f, None), Ok(HeldView::Existing(f)), "a format that is not sRGB is its own view: {f:?}");
    }
    // A remake that declares the couple, for an sRGB image that has none.
    let remake = held_view_format_for(Want::Unorm, F::R8G8B8A8_SRGB, Some((F::R8G8B8A8_SRGB, None)),
        |view| { assert_eq!(view, F::R8G8B8A8_UNORM); Ok(vk::ImageUsageFlags::SAMPLED) }, ());
    assert_eq!(remake, Ok(HeldView::Remake { format: F::R8G8B8A8_UNORM, usage: vk::ImageUsageFlags::SAMPLED }));
    // Must change nothing: the force-degamma decision is the same function it was.
    for (unorm, srgb) in PAIRS {
        assert_eq!(held_view_format_for(Want::Srgb, unorm, Some((unorm, Some(srgb))), |_| unreachable!(), ()), Ok(HeldView::Existing(srgb)));
    }
}

/// The flags of `ImageUses` for `skip_degamma`: a sample through a skip sampler is a skip use, any other fetch beside it makes the view mixed
/// (`no_skip`); a force-degamma sampler without the skip bit is not a skip use, and a sampler with both bits is a skip use alone.
#[test]
fn the_skip_flags_of_the_uses_of_an_image_by_what_samples_it() {
    use crate::gpu::native_frame::images::Fetch::{Gather, Sample, SampleLz, Whole};
    let skip = [1 << 31, 0, 0, 0];
    let both = [(1 << 31) | (1 << 20), 0, 0, 0];
    let force = [1 << 20, 0, 0, 0];
    let sampler = |s: usize| match s {
        0 => Some(skip),
        1 => Some(both),
        2 => Some(force),
        3 => Some([0; 4]),
        _ => None,
    };
    assert_eq!(skip_of_fetches(&[], sampler), (false, false));
    assert_eq!(skip_of_fetches(&[Sample(0), SampleLz(1)], sampler), (true, false));
    assert_eq!(skip_of_fetches(&[Sample(2)], sampler), (false, false));
    assert_eq!(skip_of_fetches(&[Sample(3), Gather], sampler), (false, false), "must change nothing: no skip sampler");
    for other in [Sample(2), Sample(3), Sample(9), Gather, Whole] {
        assert_eq!(skip_of_fetches(&[Sample(0), other], sampler), (true, true), "{other:?}");
    }
    // A sampler with both bits is not a degamma use (the skip wins), and a force-only sampler still is.
    assert_eq!(degamma_of_fetches(&[Sample(1)], sampler), (false, false));
    assert_eq!(degamma_of_fetches(&[Sample(2)], sampler), (true, false));
    let a = ImageUses { sample: true, skip: true, ..Default::default() };
    assert!(a.unorm_view() && !a.srgb_view() && !ImageUses::default().unorm_view());
    assert!(!a.merge(ImageUses { no_skip: true, ..a }).unorm_view());
    assert_eq!(a.view_purpose(KeyPurpose::Sampled), KeyPurpose::SampledUnorm);
    assert_eq!(ImageUses::default().view_purpose(KeyPurpose::Sampled), KeyPurpose::Sampled, "must change nothing");
}

/// The key purposes of the UNORM views: one of their own for each sampled purpose, so one image read through two views holds two keys.
#[test]
fn the_unorm_view_has_a_key_purpose_of_its_own() {
    let all = [
        (KeyPurpose::Sampled, KeyPurpose::SampledUnorm),
        (KeyPurpose::SampledReadOnly, KeyPurpose::SampledReadOnlyUnorm),
        (KeyPurpose::SampledArray, KeyPurpose::SampledArrayUnorm),
        (KeyPurpose::SampledReadOnlyArray, KeyPurpose::SampledReadOnlyArrayUnorm),
    ];
    for (plain, unorm) in all {
        assert_eq!(plain.unorm_of(), unorm);
        assert_ne!(plain as u8, unorm as u8);
        assert_ne!(plain.srgb_of() as u8, unorm as u8);
        assert!(!crate::gpu::native_frame::resolve::IMAGE_PURPOSES.contains(&(unorm as u8)));
    }
    assert_eq!(KeyPurpose::SampledReadOnly.array_of().unorm_of(), KeyPurpose::SampledReadOnlyArrayUnorm);
    for other in [KeyPurpose::Storage, KeyPurpose::DepthRead, KeyPurpose::Sampler, KeyPurpose::SampledUnorm] {
        assert_eq!(other.unorm_of(), other);
    }
}
