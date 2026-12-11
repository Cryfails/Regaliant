use super::*;

#[test]
fn private_image_shape_refuses_non_square_cubes_before_creation() {
    let mut spec = ImageSpec {
        kind: vk::ImageType::TYPE_2D,
        view: vk::ImageViewType::CUBE,
        flags: vk::ImageCreateFlags::CUBE_COMPATIBLE,
        format: vk::Format::R8G8B8A8_UNORM,
        extent: vk::Extent3D { width: 32, height: 16, depth: 1 },
        levels: 1,
        layers: 6,
        samples: vk::SampleCountFlags::TYPE_1,
        aspects: COLOR,
        storage: false,
        atomic: false,
        storage_read: false,
        range: vk::ImageSubresourceRange::default(),
        swizzle: vk::ComponentMapping::default(),
        copies: Vec::new(),
        bytes: 32 * 16 * 4 * 6,
    };
    let offer = vk::ImageFormatProperties {
        max_extent: vk::Extent3D { width: 64, height: 64, depth: 1 },
        max_mip_levels: 7,
        max_array_layers: 48,
        sample_counts: vk::SampleCountFlags::TYPE_1,
        max_resource_size: 1 << 20,
    };
    for (view, layers) in [(vk::ImageViewType::CUBE, 6), (vk::ImageViewType::CUBE_ARRAY, 12)] {
        spec.view = view;
        spec.layers = layers;
        for (width, height) in [(32, 16), (16, 32)] {
            spec.extent.width = width;
            spec.extent.height = height;
            assert!(image_fits(&spec, offer));
            assert_eq!(spec.create_info().err(), Some("probe_sampled_image_cube_extent_not_square"));
        }
        spec.extent.height = spec.extent.width;
        let info = spec.create_info().unwrap();
        assert_eq!(info.flags, vk::ImageCreateFlags::CUBE_COMPATIBLE);
        assert_eq!(info.extent, spec.extent);
    }
    spec.flags = vk::ImageCreateFlags::empty();
    spec.view = vk::ImageViewType::TYPE_2D_ARRAY;
    spec.extent.height = 32;
    assert_eq!(spec.create_info().unwrap().extent, spec.extent);
}

#[test]
fn private_image_offer_checks_exact_samples_and_atomic_format() {
    use vk::{FormatFeatureFlags2 as F, SampleCountFlags as S};

    let mut spec = ImageSpec {
        kind: vk::ImageType::TYPE_2D, view: vk::ImageViewType::TYPE_2D,
        flags: vk::ImageCreateFlags::empty(), format: vk::Format::D24_UNORM_S8_UINT,
        extent: vk::Extent3D { width: 8, height: 8, depth: 1 }, levels: 1, layers: 1,
        samples: S::TYPE_1, aspects: vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        storage: false, atomic: false, storage_read: false,
        range: vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::DEPTH, level_count: 1, layer_count: 1, ..Default::default() },
        swizzle: vk::ComponentMapping::default(), copies: Vec::new(), bytes: 256,
    };
    let mut offer = vk::ImageFormatProperties {
        max_extent: spec.extent, max_mip_levels: 1, max_array_layers: 1,
        sample_counts: S::TYPE_1 | S::TYPE_4, max_resource_size: 2048,
    };
    for aspect in [vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::STENCIL] {
        spec.range.aspect_mask = aspect;
        for samples in [1, 2, 4, 8, 16, 32, 64] {
            spec.samples = S::from_raw(samples);
            assert_eq!(image_fits(&spec, offer), matches!(samples, 1 | 4));
            assert_eq!(spec.create_info().unwrap().samples, spec.samples);
        }
    }
    offer.sample_counts = S::TYPE_4;
    spec.samples = S::TYPE_1;
    assert!(!image_fits(&spec, offer));

    spec.format = vk::Format::R32_UINT;
    spec.aspects = COLOR;
    spec.storage = true;
    spec.atomic = true;
    assert_eq!(storage_image_access(&spec, F::empty()), Err("probe_storage_image_usage_unoffered"));
    assert_eq!(storage_image_access(&spec, F::STORAGE_IMAGE), Err("probe_storage_image_atomic_unoffered"));
    assert!(storage_image_access(&spec, F::STORAGE_IMAGE | F::STORAGE_IMAGE_ATOMIC).is_ok());
    assert!(private_buffer_access(false).is_ok());
    assert_eq!(private_buffer_access(true), Err("probe_buffer_swizzle_unproved"));
}

#[test]
fn private_buffer_alias_groups_share_only_offered_descriptor_offsets() {
    let raw = Vsharp::decode(&[0; 4]);
    let input = |base, len, written| Input::Buffer {
        desc: raw, range: GuestRange { base, len }, source: Source::Saved(vec![]), texel: None, written,
    };
    let limits = vk::PhysicalDeviceLimits { min_storage_buffer_offset_alignment: 8, ..Default::default() };
    let mut entries = vec![input(16, 16, true), input(32, 8, false), input(24, 8, false), input(16, 4, false)];
    assert_eq!(alias::groups(&entries, &limits), Ok(vec![vec![0, 3, 2]]));
    entries[2] = input(20, 8, false);
    assert_eq!(alias::groups(&entries, &limits), Err("probe_buffer_alias_descriptor_alignment_unoffered"));
    entries[0] = input(16, 16, false);
    assert_eq!(alias::groups(&entries, &limits), Ok(vec![]));
}

#[test]
fn private_storage_image_alias_requires_the_same_native_view() {
    let input = |tsharp, storage| Input::Image {
        tsharp, source: Source::Saved(Vec::new()), range: GuestRange { base: 0x1000, len: 64 },
        spec: ImageSpec {
            kind: vk::ImageType::TYPE_2D, view: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(), format: vk::Format::R32_UINT,
            extent: vk::Extent3D { width: 4, height: 4, depth: 1 }, levels: 1, layers: 1,
            samples: vk::SampleCountFlags::TYPE_1, aspects: COLOR, storage, atomic: true,
            storage_read: false, range: vk::ImageSubresourceRange::default(),
            swizzle: vk::ComponentMapping::default(), copies: Vec::new(), bytes: 64,
        },
    };
    let mut entries = [input([0; 8], true), input([0; 8], true), input([0; 8], true)];
    assert!(alias::share_images(&mut entries).is_ok());
    assert!(matches!(entries[1], Input::Image { source: Source::SharedImage(0), .. }));
    assert!(matches!(entries[2], Input::Image { source: Source::SharedImage(0), .. }));

    let mut entries = [input([0; 8], true), input([1; 8], true)];
    assert_eq!(alias::share_images(&mut entries), Err("probe_private_image_alias_layout_unproved"));
    let mut entries = [input([0; 8], false), input([1; 8], false)];
    assert!(alias::share_images(&mut entries).is_ok());
}

#[test]
fn private_multisample_fetch_matches_the_native_sample_operand() {
    let mut spec = ImageSpec {
        kind: vk::ImageType::TYPE_2D, view: vk::ImageViewType::TYPE_2D_ARRAY,
        flags: vk::ImageCreateFlags::empty(), format: vk::Format::R32_UINT,
        extent: vk::Extent3D { width: 4, height: 4, depth: 1 }, levels: 1, layers: 2,
        samples: vk::SampleCountFlags::TYPE_4, aspects: COLOR, storage: false, atomic: false,
        storage_read: false, range: vk::ImageSubresourceRange::default().aspect_mask(COLOR).level_count(1).layer_count(2),
        swizzle: vk::ComponentMapping::default(), copies: Vec::new(), bytes: 512,
    };
    // RDNA2 ISA MIMG DIM 6/7. VGPRs hold x, y, optional layer, then sample.
    for dim in [6, 7] {
        spec.view = if dim == 6 { vk::ImageViewType::TYPE_2D } else { vk::ImageViewType::TYPE_2D_ARRAY };
        for sample in 0..8 {
            let a = if dim == 6 { sample } else { 0 };
            let words = [0x7e00_0280, 0x7e02_0280, 0x7e04_0280 + a, 0x7e06_0280 + sample,
                (0x3c << 26) | (1 << 12) | (1 << 8) | (dim << 3), 0, 0xbf81_0000];
            let code = rdna::decode_native_program(&words).unwrap();
            assert_eq!(image_access(&spec, &code[4], &code[..4], false).is_ok(), sample == 0);
        }
    }
}
