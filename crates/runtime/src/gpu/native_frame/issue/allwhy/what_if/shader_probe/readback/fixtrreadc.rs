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
fn private_copy_admission_partitions_view_access_samples_and_write_aliases() {
    for depth in [false, true] {
        for written in [false, true] {
            for atomic in [false, true] {
                let refusal = match (depth, written, atomic) {
                    (true, _, _) => Some("probe_depth_comparison_view_unproved"),
                    (_, _, true) => Some("probe_image_atomic_private_access_unproved"),
                    (_, true, _) => Some("probe_writable_image_view_unproved"),
                    _ => None,
                };
                assert_eq!(private_image_access(depth, written, atomic).err(), refusal);
            }
        }
    }
    for samples in [1, 2, 4, 8, 16, 32, 64] {
        assert_eq!(private_image_samples(samples).is_ok(), samples == 1);
    }
    for atomic in [false, true] {
        for swizzled in [false, true] {
            assert_eq!(private_buffer_access(atomic, swizzled).is_ok(), !atomic && !swizzled);
        }
    }
    let range = GuestRange { base: 16, len: 8 };
    for (base, len, overlaps) in [
        (0, 16, false), (0, 17, true), (15, 2, true),
        (16, 8, true), (18, 2, true), (23, 2, true), (24, 8, false),
    ] {
        assert_eq!(private_write_alias(range, [GuestRange { base, len }].into_iter()).is_err(), overlaps);
    }
}
