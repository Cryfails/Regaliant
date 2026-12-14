//! Replay what-if preflight for a newly created dense texture and its view.
//! The RT/depth alias, sparse residency and sRGB remakes have separate owners.

use super::*;
use crate::gpu::native_frame::issue::seam::ViewForm;
use crate::gpu::native_frame::issue::allwhy::what_if::{
    Outcome,
    wifrange::{RangeRule as R, Watch},
};
use std::{
    cell::Cell,
    sync::{Mutex, OnceLock},
};

const FRESH: &str = "source_is_dense_texture_with_own_format";
pub(super) const ALLOCATION: &str = "image_view_allocation_requires_vkCreateImageView_result";
const IMAGE_OFFER: &str = "texture_view_device_report_unavailable";
const ARRAY_OFFER: &str = "image_view_cube_array_feature_missing";
const MIP_LIMIT: &str = "image_view_mip_range_outside_source";
const LAYER_LIMIT: &str = "image_view_layer_range_outside_source";
const CUBE_LAYERS: &str = "image_view_cube_array_layers_not_multiple_of_six";
const STORAGE_FEATURE: &str = name::IMAGE_VIEW_STORAGE_FEATURE;

#[derive(Clone, Copy)]
struct Facts {
    features: vk::FormatFeatureFlags,
    cube_array: bool,
    /// `sampler2DViewOf3D` and `image2DViewOf3D` of `VK_EXT_image_2d_view_of_3d` (`vk::image_2d_view_of_3d`): what a 2D view of a volume needs.
    sampled_2d_of_3d: bool,
    storage_2d_of_3d: bool,
    min_lod: bool,
    msaa_storage: bool,
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
struct ImageQuery {
    format: vk::Format,
    image_type: vk::ImageType,
    usage: vk::ImageUsageFlags,
    flags: vk::ImageCreateFlags,
}

type ImageOffer = Result<Option<vk::ImageFormatProperties>, vk::Result>;

fn image_offer(device: &crate::gpu::vk::Ctx, query: ImageQuery) -> ImageOffer {
    static OFFERS: OnceLock<Mutex<HashMap<ImageQuery, Option<vk::ImageFormatProperties>>>> =
        OnceLock::new();
    let mut offers = OFFERS.get_or_init(Default::default).lock().unwrap();
    if let Some(properties) = offers.get(&query) {
        return Ok(*properties);
    }
    let properties = match unsafe {
        device
            .instance
            .get_physical_device_image_format_properties(
                device.pdev,
                query.format,
                query.image_type,
                vk::ImageTiling::OPTIMAL,
                query.usage,
                query.flags,
            )
            .map_err(vk_lost("vkGetPhysicalDeviceImageFormatProperties"))
    } {
        Ok(properties) => Some(properties),
        Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED) => None,
        Err(other) => return Err(other),
    };
    offers.insert(query, properties);
    Ok(properties)
}

pub(super) fn format_features(device: &crate::gpu::vk::Ctx, format: vk::Format) -> vk::FormatFeatureFlags {
    static FEATURES: OnceLock<Mutex<HashMap<vk::Format, vk::FormatFeatureFlags>>> = OnceLock::new();
    let mut features = FEATURES.get_or_init(Default::default).lock().unwrap();
    *features.entry(format).or_insert_with(|| unsafe {
        device.instance.get_physical_device_format_properties(device.pdev, format)
    }.optimal_tiling_features)
}

fn fits(spec: &createinfo::CreateSpec, p: vk::ImageFormatProperties) -> bool {
    // VkImageCreateInfo extent-02252, mipLevels-02255, arrayLayers-02256,
    // samples-02258. The matching query supplies these four bounds.
    spec.extent.width <= p.max_extent.width
        && spec.extent.height <= p.max_extent.height
        && spec.extent.depth <= p.max_extent.depth
        && spec.mip_levels <= p.max_mip_levels
        && spec.array_layers <= p.max_array_layers
        && p.sample_counts.contains(spec.samples)
}

fn in_range((base, count): (u32, u32), bound: u32) -> bool {
    count != 0 && base.checked_add(count).is_some_and(|end| end <= bound)
}

fn view_usage(
    s: &TextureSpec,
    storage: bool,
    uses: ImageUses,
    facts: Facts,
    mut check: impl FnMut(u8, bool, &'static str),
) {
    // The view of the form the use reads the T# in (`viewform::form_view`: the replay of the live view maker), not the T#'s own view type: a stage that
    // declares another dimension than its T# reads a view of another type and layers, and a refusal of the form is the live one. The T#'s own form
    // (`ViewForm::Unset`, or a form equal to the T#'s dimension) is the spec's own view, as it was.
    let form = uses.key_form();
    let offer = crate::gpu::native_frame::images::view_offer_of(facts.cube_array, facts.sampled_2d_of_3d, facts.storage_2d_of_3d);
    let own = viewform::ViewShape { ty: texture_view_type(s.dim, storage), layers: (s.base_layer, s.view_layers), slices: s.slices, own: true };
    let (shape, refusal) = match viewform::form_view(s, form, storage, &offer) {
        Ok(shape) => (shape, None),
        Err(why) => (own, Some(why)),
    };
    let cube_array = shape.ty == vk::ImageViewType::CUBE_ARRAY;
    // VkImageViewCreateInfo-viewType-01004: "If the imageCubeArray feature is
    // not enabled, viewType must not be VK_IMAGE_VIEW_TYPE_CUBE_ARRAY."
    check(2, refusal != Some(viewform::CUBE_ARRAY_UNOFFERED) && (!cube_array || facts.cube_array), ARRAY_OFFER);
    // VkImageViewCreateInfo-subresourceRange-01718: baseMipLevel + levelCount
    // must not exceed the mipLevels used to create the image.
    check(
        3,
        in_range((s.base_level, s.view_levels), s.levels),
        MIP_LIMIT,
    );
    // VkImageViewCreateInfo-subresourceRange-06725: baseArrayLayer +
    // layerCount must not exceed the source's arrayLayers for this view.
    check(
        4,
        in_range(shape.layers, s.layers),
        LAYER_LIMIT,
    );
    // VkImageViewCreateInfo-viewType-02961: cube array layerCount must be a
    // multiple of six when it names a count.
    check(5, refusal != Some(viewform::CUBE_LAYERS) && (!cube_array || shape.layers.1 % 6 == 0), CUBE_LAYERS);
    // VkImageViewCreateInfo-usage-02274/02275: the resultant view's features
    // must contain SAMPLED_IMAGE_BIT or STORAGE_IMAGE_BIT for the respective usage.
    check(
        6,
        facts.features.contains(if storage {
            vk::FormatFeatureFlags::STORAGE_IMAGE
        } else {
            vk::FormatFeatureFlags::SAMPLED_IMAGE
        }),
        if storage {
            STORAGE_FEATURE
        } else {
            name::IMAGE_FORMAT_USAGE
        },
    );
    if let Err(reason) = view_min_lod(&s.t, s.view_levels, storage, facts.min_lod, uses) {
        check(7, false, reason);
    } else {
        check(7, true, "-");
    }
    // The rest of the form's own refusals (Vulkan has no view of the pair, a volume as a 2D array, a 2D view of a volume the device or the image does not
    // allow, two forms of one T#): the live view maker's names, checked for a use that reads the T# in a form (the T#'s own view has none).
    if form != ViewForm::Unset {
        let other = refusal.filter(|&why| why != viewform::CUBE_ARRAY_UNOFFERED && why != viewform::CUBE_LAYERS);
        check(9, other.is_none(), other.unwrap_or("-"));
    }
}

/// VkImageViewCreateInfo-pNext-02662: the view usage "must not include any bits that were not set" in the image's usage. A multisampled image made
/// with no storage use (the device does not enable `shaderStorageImageMultisample`, or the format has no integer view of its size) names
/// `image_msaa_storage_unsupported`, the name the live store gate gives (`msaaimg::store_view_refusal`); any other missing use is `image_format_usage`.
fn view_usage_refusal(image_usage: vk::ImageUsageFlags, storage: bool, samples: u32) -> Result<(), &'static str> {
    let usage = if storage { vk::ImageUsageFlags::STORAGE } else { vk::ImageUsageFlags::SAMPLED };
    if image_usage.contains(usage) {
        Ok(())
    } else {
        Err(if storage && samples > 1 { name::IMAGE_MSAA_STORAGE } else { name::IMAGE_FORMAT_USAGE })
    }
}

fn preflight(
    s: &TextureSpec,
    storage: bool,
    uses: ImageUses,
    facts: Facts,
    query: impl Fn(ImageQuery) -> ImageOffer,
    watch: impl Watch,
) {
    let watch = watch.predicate("tsharp::viewcheck::preflight");
    let request = createinfo::Request {
        format: s.format,
        volume: s.dim == Dim::D3,
        cube: matches!(s.dim, Dim::Cube | Dim::CubeArray),
        width: s.t.width,
        height: s.t.height,
        depth: s.depth,
        levels: s.levels,
        layers: s.layers,
        target: false,
    };
    let unavailable = Cell::new(false);
    let ask = |usage, flags| match query(ImageQuery {
        format: request.format,
        image_type: request.kind(),
        usage,
        flags,
    }) {
        Ok(properties) => properties,
        Err(_) => {
            unavailable.set(true);
            None
        }
    };
    let create = if s.samples > 1 {
        let depth = vkformat::is_depth_stencil(s.format);
        let attachment = facts
            .features
            .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
            && !is_compressed(s.format);
        let uint = format_table::color(s.format)
            .filter(|f| !f.compressed())
            .and_then(|f| super::super::msaaimg::uint_format(f.block.bytes))
            .is_some();
        super::super::msaaimg::shape(
            s.samples,
            depth,
            false,
            attachment,
            facts.msaa_storage,
            uint,
            |usage, flags| {
                ask(usage, flags).map_or(vk::SampleCountFlags::empty(), |properties| {
                    properties.sample_counts
                })
            },
        )
        .map(|shape| createinfo::decide_msaa(&request, shape.usage, shape.flags, shape.offer.flag))
    } else {
        createinfo::decide(&request, facts.features, |usage| {
            ask(usage, vk::ImageCreateFlags::CUBE_COMPATIBLE).map(|p| createinfo::CubeLimits {
                extent: p.max_extent.width.min(p.max_extent.height),
                layers: p.max_array_layers,
                mips: p.max_mip_levels,
            })
        })
    };
    let mut viable = true;
    view_usage(s, storage, uses, facts, |part, pass, reason| {
        viable &= pass;
        watch.assumed(R::ImageSpec, part, pass, FRESH, None, Some(reason));
    });
    let limits = create.and_then(|spec| {
        if createinfo::valid_usage_violation(&spec).is_some() {
            return Err(name::IMAGE_FORMAT_USAGE);
        }
        if !ask(spec.usage, spec.flags).is_some_and(|properties| fits(&spec, properties)) {
            return Err(name::IMAGE_OVER_LIMIT);
        }
        view_usage_refusal(spec.usage, storage, s.samples)?;
        Ok(())
    });
    if unavailable.get() {
        watch.unknown(R::ImageSpec, IMAGE_OFFER);
    } else {
        watch.assumed(R::ImageSpec, 1, limits.is_ok(), FRESH, None, limits.err());
        if limits.is_ok() && viable {
            // Even a legal VkImageViewCreateInfo can fail with host/device OOM.
            // This private preflight does not allocate or publish a view.
            watch.record(R::ImageSpec, 8, Outcome::Residual(ALLOCATION), None, None);
        }
    }
}

pub(super) fn observe(
    words: [Option<u32>; 8],
    uses: Option<ImageUses>,
    storage: bool,
    native: Option<Result<Option<vkformat::NativeFormat>, &'static str>>,
    store: Option<&dyn ImageStore>,
    watch: impl Watch,
) {
    if words.iter().any(Option::is_none) {
        // The independently decidable descriptor fields are emitted by the
        // caller using their encoded domains. Preserve the aggregate gap.
        watch.unknown(
            R::ImageSpec,
            "texture_spec_requires_joint_descriptor_and_device_offer",
        );
        return;
    }
    let words = words.map(Option::unwrap);
    let Some(uses) = uses else {
        watch.unknown(R::ImageSpec, "texture_view_use_form_unproved");
        return;
    };
    let native = match native {
        Some(Ok(Some(native))) => Ok(native),
        Some(Err(why)) => Err(why),
        _ => {
            watch.unknown(R::ImageSpec, IMAGE_OFFER);
            return;
        }
    };
    let result = texture_spec_mapped(&words, false, false, storage, uses, |_| native);
    watch.predicate("tsharp::texture_spec_mapped").result(R::ImageSpec, &result);
    let Ok(spec) = result else { return };
    if uses.degamma {
        if !degamma_uses_allowed(uses, storage) {
            watch.predicate("tsharp::degamma_uses_allowed")
                .result(R::ImageSrgbPair, &Err::<vk::Format, _>(name::TEXTURE_DEGAMMA_MIXED));
        } else {
            srgbpair::observe_pair(&spec, store, watch);
        }
        return;
    }
    let (Some(device), Some(offer)) = (crate::gpu::vk::try_ctx(), crate::gpu::offer::current())
    else {
        watch.unknown(R::ImageSpec, IMAGE_OFFER);
        return;
    };
    let image_2d_of_3d = crate::gpu::vk::image_2d_view_of_3d();
    let facts = Facts {
        features: format_features(device, spec.format),
        cube_array: offer.report.features.image_cube_array,
        sampled_2d_of_3d: image_2d_of_3d.0,
        storage_2d_of_3d: image_2d_of_3d.1,
        min_lod: crate::gpu::vk::image_view_min_lod(),
        msaa_storage: device.storage_image_multisample,
    };
    preflight(
        &spec,
        storage,
        uses,
        facts,
        |query| image_offer(device, query),
        watch,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::compute::At;
    use crate::gpu::native_frame::issue::allwhy::what_if::wifrange::Capture;
    use crate::gpu::native_frame::issue::allwhy::{CollectWithWhatIf, ReplayDiagnostics};

    fn limits(extent: u32, layers: u32) -> vk::ImageFormatProperties {
        vk::ImageFormatProperties {
            max_extent: vk::Extent3D {
                width: extent,
                height: extent,
                depth: 1,
            },
            max_mip_levels: 8,
            max_array_layers: layers,
            sample_counts: vk::SampleCountFlags::TYPE_1,
            ..Default::default()
        }
    }

    #[test]
    fn wifrange_view_offer_and_shape_are_checked_before_allocation() {
        let spec = |ty: u32, depth: u32, base: u32| {
            let words = [
                0x100,
                (56 << 20) | (3 << 30),
                3 | (15 << 14),
                ty << 28,
                depth | base << 16,
                0,
                0,
                0,
            ];
            texture_spec_mapped(
                &words,
                false,
                false,
                false,
                ImageUses::default(),
                vkformat::preferred,
            )
            .unwrap()
        };
        let cube = spec(11, 5, 0);
        let invalid_layers = spec(13, 3, 4);
        let facts = Facts {
            features: vk::FormatFeatureFlags::SAMPLED_IMAGE,
            cube_array: true,
            sampled_2d_of_3d: false,
            storage_2d_of_3d: false,
            min_lod: true,
            msaa_storage: false,
        };
        let at = At {
            queue: 2,
            submit: 1,
            packet: 0x100,
            seq: 1,
        };
        let run = |spec: &TextureSpec, facts, report, storage| {
            let mut totals = <CollectWithWhatIf as ReplayDiagnostics>::Totals::default();
            let mut frame = CollectWithWhatIf::start(&totals, 0);
            {
                let capture = Capture::new(at, CollectWithWhatIf::what_if(&mut frame), 0);
                preflight(
                    spec,
                    storage,
                    ImageUses::default(),
                    facts,
                    |q| {
                        assert_eq!(q.image_type, vk::ImageType::TYPE_2D);
                        assert!(q.usage.contains(vk::ImageUsageFlags::SAMPLED));
                        Ok(Some(report))
                    },
                    &capture,
                );
            }
            CollectWithWhatIf::finish(frame, &mut totals).unwrap()
        };
        let report = run(&cube, facts, limits(16, 6), false);
        assert!(report.contains(ALLOCATION), "{report}");
        for (report, reason) in [
            (
                run(
                    &cube,
                    Facts {
                        cube_array: false,
                        ..facts
                    },
                    limits(16, 6),
                    false,
                ),
                ARRAY_OFFER,
            ),
            (
                run(&cube, facts, limits(15, 6), false),
                name::IMAGE_CUBE_UNSUPPORTED,
            ),
            (
                run(&cube, facts, limits(16, 5), false),
                name::IMAGE_CUBE_UNSUPPORTED,
            ),
            (
                run(&invalid_layers, facts, limits(16, 6), false),
                LAYER_LIMIT,
            ),
            (run(&cube, facts, limits(16, 6), true), STORAGE_FEATURE),
        ] {
            assert!(report.contains(reason), "{report}");
            assert!(!report.contains(ALLOCATION), "{report}");
        }
    }

    /// The preflight checks the view of the form the use reads the T# in (`viewform::form_view`), not the T#'s own view type: a stage that declares another
    /// dimension than its T# reads a view of another type and layers. Collected part by part (part number, pass, the name).
    #[test]
    fn the_preflight_checks_the_view_of_the_form_the_use_reads_and_the_own_form_as_it_was() {
        use rdna::translate::ImageDim;
        let spec = |ty: u32, depth: u32| {
            let words = [0x100, (56 << 20) | (3 << 30), 3 | (15 << 14), ty << 28, depth, 0, 0, 0];
            texture_spec_mapped(&words, false, false, false, ImageUses::default(), vkformat::preferred).unwrap()
        };
        let facts = |cube_array, sampled, storage| Facts {
            features: vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::STORAGE_IMAGE,
            cube_array, sampled_2d_of_3d: sampled, storage_2d_of_3d: storage, min_lod: true, msaa_storage: false,
        };
        let parts = |s: &TextureSpec, storage: bool, form: ViewForm, f: Facts| {
            let mut got = Vec::new();
            view_usage(s, storage, ImageUses::default().with_form(form), f, |part, pass, reason| got.push((part, pass, reason)));
            got
        };
        let failed = |got: &[(u8, bool, &'static str)]| got.iter().filter(|c| !c.1).map(|c| (c.0, c.2)).collect::<Vec<_>>();
        let (array6, array7, plain) = (spec(13, 5), spec(13, 6), spec(9, 0));
        use ViewForm::{As, Unset};
        // A 2D-array T# read as a cube array: the cube array view of its layers, which needs `imageCubeArray` and a multiple of 6 layers.
        assert_eq!(failed(&parts(&array6, false, As(ImageDim::CubeArray), facts(true, false, false))), vec![]);
        assert_eq!(failed(&parts(&array6, false, As(ImageDim::CubeArray), facts(false, false, false))), vec![(2, ARRAY_OFFER)]);
        assert_eq!(failed(&parts(&array7, false, As(ImageDim::CubeArray), facts(true, false, false))), vec![(5, CUBE_LAYERS)]);
        // The same T# read as its own dimension, or with no form: no cube array view, so neither check applies (the T#'s own view as before).
        for form in [Unset, As(ImageDim::D2Array)] {
            assert_eq!(failed(&parts(&array7, false, form, facts(false, false, false))), vec![], "{form:?}");
        }
        // A pair Vulkan has no view for, and a volume read as a 2D array: the live names, as part 9. A 2D T# read as a 2D array is a view (no refusal).
        assert_eq!(failed(&parts(&plain, false, As(ImageDim::D3), facts(true, true, true))), vec![(9, viewform::NO_VIEW)]);
        assert_eq!(failed(&parts(&plain, false, As(ImageDim::D2Array), facts(false, false, false))), vec![]);
        assert_eq!(failed(&parts(&plain, false, ViewForm::Mixed, facts(true, true, true))), vec![(9, name::IMAGE_VIEW_FORMS_DIFFER)]);
        // The layers checked are the form's: a 2D-array T# read as 2D is its first layer only (one layer), and a 2D T# as a 2D array is one layer.
        let layers = |got: &[(u8, bool, &'static str)]| got.iter().find(|c| c.0 == 4).map(|c| c.1);
        assert_eq!(layers(&parts(&array6, false, As(ImageDim::D2), facts(false, false, false))), Some(true));
        assert_eq!(layers(&parts(&plain, false, As(ImageDim::D2Array), facts(false, false, false))), Some(true));
        // Must change nothing: a use with no form emits the checks it always did (parts 2 to 7) and no part 9.
        let own = parts(&plain, false, Unset, facts(false, false, false));
        assert_eq!(own.iter().map(|c| c.0).collect::<Vec<_>>(), vec![2, 3, 4, 5, 6, 7]);
        assert!(own.iter().all(|c| c.1));
    }

    /// covmsaast, CMS-07 (the what-if side of the live gate): a storage view of an image made without the storage use names `image_msaa_storage_unsupported`
    /// where the image is multisampled (the name the live store gate gives) and `image_format_usage` where it is not; a sampled view never names it.
    #[test]
    fn covmsaast_view_usage_names_the_multisample_storage_use() {
        let (with, without) = (vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE, vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT);
        for samples in [1u32, 2, 4, 8] {
            assert_eq!(view_usage_refusal(with, true, samples), Ok(()));
            assert_eq!(view_usage_refusal(without, true, samples), Err(if samples > 1 { name::IMAGE_MSAA_STORAGE } else { name::IMAGE_FORMAT_USAGE }), "{samples} samples");
            assert_eq!(view_usage_refusal(without, false, samples), Ok(()));
            assert_eq!(view_usage_refusal(vk::ImageUsageFlags::STORAGE, false, samples), Err(name::IMAGE_FORMAT_USAGE));
        }
        assert_ne!(name::IMAGE_MSAA_STORAGE, STORAGE_FEATURE);
    }
}
