//! The create info, the start pattern and the failure name of a new image, on made-up device offers (`createinfo.rs`). Rows 0095 (volume),
//! 0096 (2D and array), 0097 (OPTIMAL, one sample, UNDEFINED), 0100 (failure name; the window is `vk/gate_tests.rs`), 0104 (start fill).

use super::*;
use std::cell::Cell;

use vk::Format as F;
use vk::FormatFeatureFlags as Feat;
use vk::ImageUsageFlags as U;

/// A made-up offer: the format's `optimalTilingFeatures`.
const NONE: Feat = Feat::empty();
const SAMPLE_ONLY: Feat = Feat::SAMPLED_IMAGE;
const ALL: Feat = Feat::from_raw(Feat::SAMPLED_IMAGE.as_raw() | Feat::STORAGE_IMAGE.as_raw() | Feat::COLOR_ATTACHMENT.as_raw() | Feat::DEPTH_STENCIL_ATTACHMENT.as_raw());
const STORAGE_ONLY: Feat = Feat::STORAGE_IMAGE;
const COLOR_ONLY: Feat = Feat::COLOR_ATTACHMENT;
const OFFERS: [Feat; 5] = [NONE, SAMPLE_ONLY, STORAGE_ONLY, COLOR_ONLY, ALL];

const COLOR: [F; 5] = [F::R8G8B8A8_UNORM, F::R8G8B8A8_SRGB, F::R16G16B16A16_SFLOAT, F::R32_UINT, F::R32G32_SINT];
const BLOCK: [F; 4] = [F::BC1_RGB_UNORM_BLOCK, F::BC3_UNORM_BLOCK, F::BC5_UNORM_BLOCK, F::BC7_SRGB_BLOCK];
const DEPTH: [F; 5] = [F::D32_SFLOAT, F::D16_UNORM, F::D24_UNORM_S8_UINT, F::D32_SFLOAT_S8_UINT, F::S8_UINT];

fn all_formats() -> Vec<F> {
    COLOR.iter().chain(BLOCK.iter()).chain(DEPTH.iter()).copied().collect()
}

fn req(format: F, width: u32, height: u32, levels: u32, layers: u32) -> Request {
    Request { format, volume: false, cube: false, width, height, depth: 1, levels, layers, target: false }
}

fn volume(format: F, width: u32, height: u32, depth: u32) -> Request {
    Request { format, volume: true, cube: false, width, height, depth, levels: 1, layers: 1, target: false }
}

/// No device answer is wanted: a closure that fails the test when asked.
fn never_asked(_: U) -> Option<CubeLimits> {
    panic!("the cube limits were asked for a shape that cannot be cube compatible");
}

const BASE: U = U::from_raw(U::SAMPLED.as_raw() | U::TRANSFER_SRC.as_raw() | U::TRANSFER_DST.as_raw());

/// fixm4tgt: the create rules in the native order (`create_with`: the cube flags, the device's extent limits, the format's features
/// against the usage), stopping at the first refusal: only that stop is a failing rule, every later refusal is a research line.
#[test]
fn allwhy_reports_available_extent_usage_and_cube_rules_independently() {
    use crate::gpu::native_frame::issue::allwhy::Evidence;
    let cube = Request { cube: true, ..req(F::R8G8B8A8_UNORM, 64, 64, 1, 6) };
    let limits = CubeLimits { extent: 64, layers: 6, mips: 1 };
    for (features, offered, fits) in [NONE, SAMPLE_ONLY].into_iter().flat_map(|f| {
        [None, Some(limits)].into_iter().flat_map(move |l| [false, true].map(|fits| (f, l, fits)))
    }) {
        let mut evidence = Evidence::default();
        observe_request(&cube, features, |_| offered, |flag| {
            assert!(flag);
            Some(fits)
        }, None, &mut evidence);
        let cube_stop = offered.is_none();
        let extent_stop = !cube_stop && !fits;
        let usage_refused = !features.contains(Feat::SAMPLED_IMAGE);
        assert_eq!(evidence.contains(name::IMAGE_CUBE_UNSUPPORTED), cube_stop);
        assert_eq!(evidence.contains(name::IMAGE_OVER_LIMIT), extent_stop);
        assert_eq!(evidence.contains(name::IMAGE_FORMAT_USAGE), !cube_stop && !extent_stop && usage_refused);
        let stop = if cube_stop { Some(name::IMAGE_CUBE_UNSUPPORTED) } else if extent_stop { Some(name::IMAGE_OVER_LIMIT) } else { None };
        let mut research = Vec::new();
        if let Some(stop) = stop {
            if cube_stop && !fits {
                research.push(format!("research {}: image create extent: after native stop at {stop}", name::IMAGE_OVER_LIMIT));
            }
            if usage_refused {
                research.push(format!("research {}: image create usage: after native stop at {stop}", name::IMAGE_FORMAT_USAGE));
            }
        }
        research.sort();
        let lines: Vec<_> = evidence.reason_lines().into_iter().filter(|line| line.starts_with("research ")).collect();
        assert_eq!(lines, research, "features {features:?} offered {offered:?} fits {fits}");
    }
    let plain = req(F::R8G8B8A8_UNORM, 64, 32, 1, 1);
    let mut evidence = Evidence::default();
    observe_request(&plain, SAMPLE_ONLY, never_asked, |cube| {
        assert!(!cube);
        Some(true)
    }, None, &mut evidence);
    assert!(!evidence.has_failure());
}

#[test]
fn wifimg_known_cube_request_sees_both_device_limits_when_native_refuses() {
    use crate::gpu::native_frame::issue::allwhy::{Evidence, what_if::{Outcome, wifimg as w}};
    let cube = Request { cube: true, ..req(F::R8G8B8A8_UNORM, 64, 64, 1, 6) };
    for extent in [63, 64, 65] {
        for feature in [NONE, SAMPLE_ONLY] {
            let cube_limit = CubeLimits { extent, layers: 6, mips: 1 };
            let native = decide(&cube, feature, |_| Some(cube_limit));
            let mut evidence = Evidence::default();
            let mut visits = Vec::new();
            observe_request_with(&cube, feature, |_| Some(cube_limit), |_| Some(extent >= 64), None,
                &mut evidence, |rule, outcome, _| visits.push((rule, outcome)));
            let cube_result = if native.is_ok() { Outcome::Selector { taken: true, route: "cube_compatible" } } else { Outcome::Exact(false) };
            assert!(visits.contains(&(w::CREATE_CUBE, cube_result)));
            // fixm4tgt: a rule after the native stop is never an exact row of its own.
            let after = Outcome::Unresolved("earlier_create_predicate_refused");
            let extent_row = if native.is_err() { after } else { Outcome::Exact(extent >= 64) };
            let usage_row = if native.is_err() || extent < 64 { after } else { Outcome::Exact(feature != NONE) };
            assert!(visits.contains(&(w::CREATE_USAGE, usage_row)));
            assert!(visits.contains(&(w::CREATE_EXTENT, extent_row)));
        }
    }
}

#[test]
fn a_volume_is_type_3d_with_depth_slices_and_no_color_attachment() {
    for f in COLOR {
        for offer in OFFERS {
            let s = decide(&volume(f, 64, 32, 16), offer, never_asked).unwrap();
            assert_eq!(s.image_type, vk::ImageType::TYPE_3D, "{f:?}");
            assert_eq!(s.extent, vk::Extent3D { width: 64, height: 32, depth: 16 });
            assert_eq!((s.mip_levels, s.array_layers), (1, 1));
            assert!(!s.usage.contains(U::COLOR_ATTACHMENT), "{f:?} {offer:?}");
            assert!(s.flags.is_empty() && !s.cube_ok);
            assert_eq!(valid_usage_violation(&s), None);
            // STORAGE still follows the device's offer.
            assert_eq!(s.usage.contains(U::STORAGE), offer.contains(Feat::STORAGE_IMAGE), "{f:?} {offer:?}");
        }
    }
    // A volume of a block format has none either, and a volume of a depth format keeps its depth attachment usage as written.
    for f in BLOCK {
        let s = decide(&volume(f, 16, 16, 4), ALL, never_asked).unwrap();
        assert_eq!(s.image_type, vk::ImageType::TYPE_3D);
        assert!(!s.usage.contains(U::COLOR_ATTACHMENT));
    }
    // Must change nothing: the same plan as a 2D image keeps COLOR_ATTACHMENT where the device offers it.
    let s = decide(&req(F::R8G8B8A8_UNORM, 64, 32, 1, 1), ALL, never_asked).unwrap();
    assert!(s.usage.contains(U::COLOR_ATTACHMENT));
}

#[test]
fn a_2d_image_and_an_array_carry_their_extent_levels_and_layers() {
    // Every value of the three: a single level and layer, a chain, an array, a chain of an array.
    for (w, h, levels, layers) in [(64, 64, 1, 1), (1024, 512, 11, 1), (256, 256, 1, 7), (1024, 512, 5, 7), (1, 1, 1, 1), (4096, 4096, 13, 3)] {
        for f in all_formats() {
            let s = decide(&req(f, w, h, levels, layers), ALL, |_| None).unwrap();
            assert_eq!(s.image_type, vk::ImageType::TYPE_2D);
            assert_eq!(s.extent, vk::Extent3D { width: w, height: h, depth: 1 });
            assert_eq!((s.mip_levels, s.array_layers), (levels, layers));
            assert_eq!(s.format, f);
            assert_eq!(valid_usage_violation(&s), None, "{f:?} {w}x{h} lv{levels} x{layers}");
        }
    }
}

#[test]
fn the_create_info_is_what_the_spec_says() {
    let s = decide(&req(F::BC7_SRGB_BLOCK, 512, 256, 4, 2), ALL, |_| None).unwrap();
    let ci = s.info();
    assert_eq!((ci.image_type, ci.format, ci.mip_levels, ci.array_layers), (vk::ImageType::TYPE_2D, F::BC7_SRGB_BLOCK, 4, 2));
    assert_eq!(ci.extent, vk::Extent3D { width: 512, height: 256, depth: 1 });
    assert_eq!((ci.samples, ci.tiling, ci.initial_layout, ci.flags, ci.usage), (vk::SampleCountFlags::TYPE_1, vk::ImageTiling::OPTIMAL, vk::ImageLayout::UNDEFINED, vk::ImageCreateFlags::empty(), s.usage));
    // Sharing mode and queue families are the defaults (exclusive; no list).
    assert_eq!(ci.sharing_mode, vk::SharingMode::EXCLUSIVE);
    assert!(ci.p_queue_family_indices.is_null());
}

#[test]
fn optimal_one_sample_undefined_for_every_format_class_shape_and_offer() {
    let shapes = [req(F::R8G8B8A8_UNORM, 64, 64, 1, 1), req(F::R8G8B8A8_UNORM, 256, 256, 9, 6), volume(F::R8G8B8A8_UNORM, 32, 32, 32), req(F::R8G8B8A8_UNORM, 128, 64, 3, 12)];
    for f in all_formats() {
        for shape in shapes {
            for offer in OFFERS {
                let s = decide(&Request { format: f, ..shape }, offer, |_| Some(CubeLimits { extent: 16384, layers: 2048, mips: 15 })).unwrap();
                assert_eq!(s.tiling, vk::ImageTiling::OPTIMAL);
                assert_eq!(s.samples, vk::SampleCountFlags::TYPE_1);
                assert_eq!(s.initial_layout, vk::ImageLayout::UNDEFINED);
                assert!(s.usage.contains(BASE), "{f:?} {offer:?}: the engine reads, uploads, clears and copies every image");
                assert_eq!(valid_usage_violation(&s), None, "{f:?} {shape:?} {offer:?}");
            }
        }
    }
}

#[test]
fn usage_follows_the_formats_features() {
    for f in COLOR {
        for offer in OFFERS {
            let u = usage_by_features(offer, f, false);
            assert_eq!(u.contains(U::STORAGE), offer.contains(Feat::STORAGE_IMAGE), "{f:?} {offer:?}");
            assert_eq!(u.contains(U::COLOR_ATTACHMENT), offer.contains(Feat::COLOR_ATTACHMENT), "{f:?} {offer:?}");
            assert!(!u.contains(U::DEPTH_STENCIL_ATTACHMENT));
            assert!(u.contains(BASE));
            // The only bits are the base, STORAGE and COLOR_ATTACHMENT.
            assert!((u & !(BASE | U::STORAGE | U::COLOR_ATTACHMENT)).is_empty());
        }
    }
    // A block format: STORAGE as offered, never COLOR_ATTACHMENT, even where the (made-up) device offers it.
    for f in BLOCK {
        for offer in OFFERS {
            let u = usage_by_features(offer, f, false);
            assert!(!u.contains(U::COLOR_ATTACHMENT), "{f:?} {offer:?}");
            assert_eq!(u.contains(U::STORAGE), offer.contains(Feat::STORAGE_IMAGE));
        }
    }
    // A depth or stencil format: the depth attachment usage and the base, whatever the device offers for colour.
    for f in DEPTH {
        for offer in OFFERS {
            assert_eq!(usage_by_features(offer, f, false), BASE | U::DEPTH_STENCIL_ATTACHMENT, "{f:?} {offer:?}");
        }
    }
    // A volume never has COLOR_ATTACHMENT; the rest is the 2D usage (the must-change-nothing case).
    for f in all_formats() {
        for offer in OFFERS {
            assert_eq!(usage_by_features(offer, f, true), usage_by_features(offer, f, false) & !U::COLOR_ATTACHMENT, "{f:?} {offer:?}");
        }
    }
}

#[test]
fn the_cube_flag_is_made_only_where_the_device_offers_it() {
    let roomy = CubeLimits { extent: 16384, layers: 2048, mips: 15 };
    // A square array of six layers or more: the flag with an offer, none without; either way the image is made.
    let a = req(F::R8G8B8A8_UNORM, 512, 512, 10, 6);
    let s = decide(&a, ALL, |_| Some(roomy)).unwrap();
    assert!(s.flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE) && s.cube_ok);
    assert_eq!(valid_usage_violation(&s), None);
    let s = decide(&a, ALL, |_| None).unwrap();
    assert!(s.flags.is_empty() && !s.cube_ok);
    // The offer is asked with the usage the image gets, and once.
    let asked = Cell::new(Vec::new());
    let s = decide(&a, COLOR_ONLY, |u| {
        let mut v = asked.take();
        v.push(u);
        asked.set(v);
        Some(roomy)
    })
    .unwrap();
    assert_eq!(asked.take(), vec![s.usage]);
    // A cube T#: the same, and refused by name when the device does not offer it (never made without the flag).
    let c = Request { cube: true, layers: 6, ..a };
    assert!(decide(&c, ALL, |_| Some(roomy)).unwrap().cube_ok);
    assert_eq!(decide(&c, ALL, |_| None).unwrap_err(), name::IMAGE_CUBE_UNSUPPORTED);
    // A cube array of two cubes.
    let ca = Request { layers: 12, ..c };
    assert!(decide(&ca, ALL, |_| Some(roomy)).unwrap().cube_ok);
}

#[test]
fn the_cube_offer_bounds_extent_layers_and_levels_each() {
    let lim = CubeLimits { extent: 1024, layers: 12, mips: 8 };
    let at = |w: u32, h: u32, levels: u32, layers: u32| decide(&Request { cube: true, ..req(F::R8G8B8A8_UNORM, w, h, levels, layers) }, ALL, |_| Some(lim)).is_ok();
    assert!(at(1024, 1024, 8, 12));
    assert!(!at(1025, 1025, 8, 12), "extent past maxExtent");
    assert!(!at(1024, 1024, 9, 12), "levels past maxMipLevels");
    assert!(!at(1024, 1024, 8, 13), "layers past maxArrayLayers");
    assert!(at(64, 64, 1, 6));
    // The same bounds on a square array that only could be a cube: made without the flag, never refused.
    let sq = |w: u32, levels: u32, layers: u32| decide(&req(F::R8G8B8A8_UNORM, w, w, levels, layers), ALL, |_| Some(lim)).map(|s| s.cube_ok);
    assert_eq!(sq(1024, 8, 12), Ok(true));
    assert_eq!(sq(2048, 8, 12), Ok(false));
    assert_eq!(sq(1024, 9, 12), Ok(false));
    assert_eq!(sq(1024, 8, 13), Ok(false));
    // `CubeLimits::fits` on its own.
    assert!(lim.fits(1024, 1, 12, 8) && !lim.fits(1, 1025, 1, 1) && !lim.fits(1025, 1, 1, 1));
}

#[test]
fn a_shape_that_cannot_be_a_cube_never_asks_the_device_and_has_no_flag() {
    // Not square, fewer than six layers, a volume, and a 2D image with depth other than 1: no flag, no driver question (`never_asked`).
    let cases = [
        req(F::R8G8B8A8_UNORM, 512, 256, 1, 6),
        req(F::R8G8B8A8_UNORM, 512, 512, 1, 5),
        req(F::R8G8B8A8_UNORM, 512, 512, 1, 1),
        volume(F::R8G8B8A8_UNORM, 64, 64, 64),
        Request { depth: 2, ..req(F::R8G8B8A8_UNORM, 64, 64, 1, 6) },
    ];
    for r in cases {
        for offer in OFFERS {
            let s = decide(&r, offer, never_asked).unwrap();
            assert!(s.flags.is_empty() && !s.cube_ok, "{r:?}");
        }
    }
    // The shape rule on its own, as `cube_compatible` (tsharp.rs) uses it.
    assert!(cube_shape(false, false, 1, 6, 64, 64));
    assert!(cube_shape(true, false, 1, 6, 64, 64));
    assert!(!cube_shape(false, false, 1, 5, 64, 64));
    assert!(!cube_shape(false, false, 1, 6, 64, 32));
    assert!(!cube_shape(false, true, 64, 1, 64, 64));
    assert!(!cube_shape(false, false, 2, 6, 64, 64));
}

#[test]
fn every_failed_create_is_named_image_create_failed() {
    for stage in [CreateStage::Image, CreateStage::Memory, CreateStage::Bind] {
        assert_eq!(failure_name(stage), "image_create_failed");
    }
    // The cube refusal keeps its own name, and is not one of the failure stages.
    assert_ne!(name::IMAGE_CUBE_UNSUPPORTED, failure_name(CreateStage::Memory));
}

#[test]
fn the_violation_checker_catches_what_the_spec_forbids() {
    let ok = decide(&req(F::R8G8B8A8_UNORM, 64, 64, 7, 1), ALL, |_| None).unwrap();
    assert_eq!(valid_usage_violation(&ok), None);
    let bad = |f: &dyn Fn(&mut CreateSpec)| {
        let mut s = ok;
        f(&mut s);
        valid_usage_violation(&s).is_some()
    };
    assert!(bad(&|s| s.mip_levels = 8), "7 levels is the most a 64 image holds");
    assert!(bad(&|s| s.extent.depth = 2), "a 2D image has depth 1");
    assert!(bad(&|s| s.initial_layout = vk::ImageLayout::GENERAL));
    assert!(bad(&|s| s.flags = vk::ImageCreateFlags::CUBE_COMPATIBLE), "one layer is not a cube");
    assert!(bad(&|s| s.samples = vk::SampleCountFlags::TYPE_4));
    assert!(bad(&|s| s.array_layers = 0));
    let mut v = decide(&volume(F::R8G8B8A8_UNORM, 8, 8, 8), ALL, |_| None).unwrap();
    v.array_layers = 2;
    assert!(valid_usage_violation(&v).is_some(), "a 3D image has one layer");
}

// ---- the start pattern (row 0104) ----

fn float4(v: vk::ClearColorValue) -> [f32; 4] {
    unsafe { v.float32 }
}

fn uint4(v: vk::ClearColorValue) -> [u32; 4] {
    unsafe { v.uint32 }
}

#[test]
fn a_colour_image_is_cleared_to_the_hole_pattern_under_what_is_not_uploaded() {
    for f in COLOR {
        let want = if is_int(f) { HolePattern::ColorInt } else { HolePattern::ColorFloat };
        // Not every layer uploaded (a named hole, a start hole, a refused layout): the pattern.
        for (partial, stencil_open) in [(false, false), (true, false), (false, true), (true, true)] {
            assert_eq!(start_pattern(f, false, partial, stencil_open), Some(want), "{f:?}");
        }
        // Every layer uploaded but levels outside the view left: the pattern under them.
        assert_eq!(start_pattern(f, true, true, false), Some(want), "{f:?}");
        // Every layer uploaded and nothing left: nothing under it (the must-change-nothing case); a colour image has no stencil to open.
        assert_eq!(start_pattern(f, true, false, false), None, "{f:?}");
        assert_eq!(start_pattern(f, true, false, true), None, "{f:?}");
    }
    assert_eq!(float4(HolePattern::ColorFloat.color_value().unwrap()), [1.0, 0.0, 1.0, 1.0]);
    assert_eq!(uint4(HolePattern::ColorInt.color_value().unwrap()), [1, 0, 1, 1]);
    assert!(HolePattern::ColorFloat.is_clear() && HolePattern::ColorInt.is_clear());
}

#[test]
fn a_depth_image_is_cleared_to_half_and_zero_and_an_open_stencil_plane_counts() {
    for f in DEPTH {
        let want = Some(HolePattern::Depth { depth: 0.5, stencil: 0 });
        assert_eq!(start_pattern(f, false, false, false), want, "{f:?}");
        assert_eq!(start_pattern(f, true, true, false), want, "{f:?}");
        assert_eq!(start_pattern(f, true, false, true), want, "{f:?}: the stencil plane is a named hole");
        assert_eq!(start_pattern(f, true, false, false), None, "{f:?}: the whole upload, no hole");
    }
    assert!(HolePattern::Depth { depth: 0.5, stencil: 0 }.is_clear());
    assert!(HolePattern::Depth { depth: 0.5, stencil: 0 }.color_value().is_none());
}

#[test]
fn a_block_format_has_no_clear_its_pattern_is_bytes() {
    for f in BLOCK {
        assert_eq!(start_pattern(f, false, false, false), Some(HolePattern::CompressedBytes), "{f:?}");
        assert_eq!(start_pattern(f, true, true, false), Some(HolePattern::CompressedBytes), "{f:?}");
        assert_eq!(start_pattern(f, true, false, false), None, "{f:?}");
    }
    assert!(!HolePattern::CompressedBytes.is_clear());
    assert!(HolePattern::CompressedBytes.color_value().is_none());
}

#[test]
fn the_start_is_the_upload_or_the_pattern_never_a_zero_stand_in() {
    // Every format, every input: when something is not uploaded the start is a pattern of the three kinds (each with its own value
    // checked above); when all is uploaded the start is the upload alone. No branch gives an all-zero fill.
    for f in all_formats() {
        for whole in [false, true] {
            for partial in [false, true] {
                for stencil_open in [false, true] {
                    let p = start_pattern(f, whole, partial, stencil_open);
                    let depth = vkformat::is_depth_stencil(f);
                    let hole = !whole || partial || (depth && stencil_open);
                    assert_eq!(p.is_some(), hole, "{f:?} whole={whole} partial={partial} stencil_open={stencil_open}");
                    if let Some(p) = p {
                        if let Some(v) = p.color_value() {
                            assert_ne!(float4(v), [0.0; 4]);
                            assert_ne!(uint4(v), [0; 4]);
                        }
                        if let HolePattern::Depth { depth, .. } = p {
                            assert_eq!(depth, 0.5);
                        }
                    }
                }
            }
        }
    }
}

/// covcb2t2m4 R4: the usage an image is made with for the attachment feedback loop. Only a wanted remake, on a device that offers the loop, of an image with an
/// attachment usage (COLOR_ATTACHMENT or DEPTH_STENCIL_ATTACHMENT) and SAMPLED, whose usage the device lists with the image's sample count, gets
/// ATTACHMENT_FEEDBACK_LOOP (VUID-VkRenderingAttachmentInfo-imageView-10780); the format query is not asked in any other case; every other request is made with its
/// usage as before. A multisampled colour image is listed by its sample count (the query's `sampleCounts`).
#[test]
fn covcb2t2m3_feedback_usage_is_added_only_for_a_wanted_offered_listed_image() {
    let both = U::COLOR_ATTACHMENT | U::SAMPLED | U::TRANSFER_SRC;
    let plus = both | U::ATTACHMENT_FEEDBACK_LOOP_EXT;
    let one = vk::SampleCountFlags::TYPE_1;
    let asked = Cell::new(0);
    let list = |counts: Option<vk::SampleCountFlags>| { let asked = &asked; move |_: U| { asked.set(asked.get() + 1); counts } };
    assert_eq!(feedback_usage(both, true, true, one, list(Some(one))), plus);
    assert_eq!(asked.get(), 1);
    assert_eq!(feedback_usage(both, true, true, one, list(None)), both, "the device does not list it: the image stays as it was");
    // A depth/stencil image takes the usage the same way.
    let depth = U::DEPTH_STENCIL_ATTACHMENT | U::SAMPLED;
    assert_eq!(feedback_usage(depth, true, true, one, list(Some(one))), depth | U::ATTACHMENT_FEEDBACK_LOOP_EXT);
    // A multisampled colour image: the count must be in the device's list for the shape.
    let four = vk::SampleCountFlags::TYPE_4;
    assert_eq!(feedback_usage(both, true, true, four, list(Some(vk::SampleCountFlags::TYPE_2 | four))), plus);
    assert_eq!(feedback_usage(both, true, true, four, list(Some(vk::SampleCountFlags::TYPE_2))), both, "the shape is listed without this count");
    for (usage, wanted, offered) in [(both, false, true), (both, true, false), (U::SAMPLED, true, true), (U::COLOR_ATTACHMENT, true, true), (U::DEPTH_STENCIL_ATTACHMENT, true, true), (both, false, false)] {
        asked.set(0);
        assert_eq!(feedback_usage(usage, wanted, offered, one, list(Some(one))), usage);
        assert_eq!(asked.get(), 0, "no query when nothing changes");
    }
}

/// covcb2t2m4c row FBL-VOLUME-COLOUR: Vulkan names no limit of the feedback loop for a 3D image (the overlap is per pixel, Render Pass, "Non-Overlapping Access
/// Between Resources"; the usage is valid with COLOR_ATTACHMENT and SAMPLED, VUID-VkRenderingAttachmentInfo-imageView-10780), so a volume made as a colour target's
/// image (`usage_by_features` with `volume` false: it has COLOR_ATTACHMENT) takes the loop's usage where the device lists it for the shape; a volume a texture
/// made (no COLOR_ATTACHMENT) and a device that does not list it keep the usage they had (must change nothing).
#[test]
fn covcb2t2m4c_a_volume_target_takes_the_feedback_usage_where_listed() {
    let features = vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::STORAGE_IMAGE;
    let one = vk::SampleCountFlags::TYPE_1;
    let target = usage_by_features(features, F::R8G8B8A8_UNORM, false);
    let texture = usage_by_features(features, F::R8G8B8A8_UNORM, true);
    assert!(target.contains(U::COLOR_ATTACHMENT) && !texture.contains(U::COLOR_ATTACHMENT));
    assert_eq!(feedback_usage(target, true, true, one, |_| Some(one)), target | U::ATTACHMENT_FEEDBACK_LOOP_EXT);
    assert_eq!(feedback_usage(target, true, true, one, |_| None), target, "the device does not list the usage for the 3D shape");
    assert_eq!(feedback_usage(texture, true, true, one, |_| panic!("no attachment usage: nothing to ask")), texture);
    assert_eq!(feedback_usage(target, true, false, one, |_| panic!("no loop on the device: nothing to ask")), target);
}
