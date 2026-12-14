use super::super::*;
use crate::gpu::native_frame::{
    compute::{At, GuestRange},
    detile::{NativeLayout, SurfaceDesc},
    images::depth_layout::{plane_msaa::PlaneMsaaOffer, select_depth_route},
    issue::seam::{Span, Surface, Use},
};
use ash::vk::{self, Handle};
use std::sync::Arc;

fn layout(format: vk::Format, aspect: vk::ImageAspectFlags, metadata: &[GuestRange]) -> ImageLayout {
    let desc = SurfaceDesc {
        sw_mode: 24,
        format: if aspect == vk::ImageAspectFlags::STENCIL { 1 } else { 22 },
        width: 64,
        height: 64,
        levels: 1,
        slices: 4,
        linear_pitch: None,
    };
    let layout = Arc::new(NativeLayout::for_game(&desc).unwrap());
    ImageLayout {
        format,
        aspect,
        extent: vk::Extent3D { width: desc.width, height: desc.height, depth: 1 },
        layers: desc.slices,
        samples: 1,
        stride: layout.slice_size,
        plane: GuestRange { base: 0x10000, len: layout.slice_size * u64::from(desc.slices) },
        layout,
        metadata: Arc::from(metadata),
    }
}

fn region(layout: &ImageLayout, logical: u64, incarnation: u64, layer: u32) -> Region {
    let base = layout.plane.base;
    Region {
        resource: Resource::Image {
            id: ImageId { logical, incarnation },
            surface: Surface {
                base,
                image: vk::Image::from_raw(incarnation),
                view: vk::ImageView::from_raw(incarnation),
                format: layout.format,
                extent: layout.extent,
                aspect: layout.aspect,
                image_aspect: layout.aspect,
            },
            span: Span { base, lo: 0, hi: 0, first: layer, count: 1 },
        },
        bytes: GuestRange { base: base + layout.stride * u64::from(layer), len: layout.stride },
        rect: None,
        z: None,
        samples: None,
    }
}

fn read() -> Access {
    Access::Gpu {
        op: Operation {
            at: At { queue: 0, submit: 1, packet: 1, seq: 1 },
            batch: Batch { timeline: Timeline::Queue(0), value: 1 },
            recording: 1,
            ordinal: 1,
        },
        usage: Use::Read,
    }
}

#[test]
fn depth_round_trip() {
    let depth = layout(vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH, &[]);
    let color = layout(vk::Format::R32_SFLOAT, vk::ImageAspectFlags::COLOR, &[]);
    for layer in 0..4 {
        let exported = region(&color, 1, 2, layer);
        let target = region(&depth, 1, 1, layer);
        let bits = (layer as f32 / 4.0).to_bits();
        let value = Content::Clear(ClearValue::Depth(bits));
        let import = |source, value, origin, unrestricted, target| {
            select_depth_route(source, value, origin, &color, &depth, target, read(),
                unrestricted, true, PlaneMsaaOffer::NONE)
        };
        assert_eq!(import(exported, value, true, false, target), Ok(DepthRoute::Render));
        assert_eq!(import(exported, Content::Native, true, true, target), Ok(DepthRoute::Copy));
        assert_eq!(import(exported, Content::Native, true, false, target), Err("image_refill_depth_range"));
        let outside = Content::Clear(ClearValue::Depth(2.0f32.to_bits()));
        assert_eq!(import(exported, outside, true, false, target), Err("image_refill_depth_range"));
        assert_eq!(import(exported, value, false, true, target), Err("target_depth_storage_changed"));
        assert_eq!(import(region(&color, 4, 3, layer), value, true, true, target),
            Err("target_depth_storage_changed"));
        let sibling = region(&depth, 1, 1, (layer + 1) % 4);
        assert_eq!(import(exported, value, true, true, sibling), Err("target_depth_layout_changed"));
    }
}

#[test]
fn wave3_depth_reuse() {
    let old = layout(vk::Format::D32_SFLOAT_S8_UINT, vk::ImageAspectFlags::DEPTH,
        &[GuestRange { base: 0x80000, len: 4096 }]);
    let new = ImageLayout { metadata: Arc::from([GuestRange { base: 0x90000, len: 4096 }]), ..old.clone() };
    let stencil = layout(vk::Format::D32_SFLOAT_S8_UINT, vk::ImageAspectFlags::STENCIL, &[]);

    for layer in 0..4 {
        let depth_region = region(&old, 1, 1, layer);
        let stencil_region = region(&stencil, 1, 1, layer);
        // Simulate the history result after H reports a remap of only depth
        // layer two. The planner must propagate that missing version.
        let depth_value = if layer == 2 { Content::Unknown("read_before_write") }
            else { Content::Clear(ClearValue::Depth(0.25f32.to_bits())) };
        assert_eq!(select_depth_route(depth_region, depth_value, false, &old, &new, depth_region,
            read(), false, false, PlaneMsaaOffer::NONE),
            if layer == 2 { Err("read_before_write") } else { Ok(DepthRoute::Sample) });
        assert_eq!(select_depth_route(stencil_region, Content::Clear(ClearValue::Stencil(93)), false,
            &stencil, &stencil, stencil_region, read(), false, false, PlaneMsaaOffer::NONE),
            Ok(DepthRoute::Sample));
    }
}

#[test]
fn conversion_target_checks_the_selected_plane() {
    use crate::gpu::{offer::{Offer, Report}, offer_modes::Modes};
    let profile = DeviceProfile {
        offer: Offer { report: Report::default() },
        modes: Modes::NONE,
        enabled: Arc::from([]),
        upscaler: DeviceNeeds::default(),
        shaders: ShaderBackend::Pipelines,
        bindings: BindingBackend::Sets,
    };
    let depth = layout(vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH, &[]);
    let request = region(&depth, 1, 1, 3);
    let view = depth.target(&profile, request).unwrap();
    assert_eq!((view.format, view.aspect), (depth.format, depth.aspect));
    assert!(matches!(view.form, ByteForm::Tiled(block) if block.bytes == 4));
    assert_eq!(depth.target(&profile, Region { rect: Some((0, 0, 65, 64)), ..request }),
        Err("image_plane_region_unproven"));
    assert_eq!(depth.target(&profile, region(&depth, 1, 1, 4)), Err("image_plane_region_unproven"));
}
