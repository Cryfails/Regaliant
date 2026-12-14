use super::super::*;
use crate::gpu::native_frame::{
    compute::{At, GuestRange},
    detile::{NativeLayout, SurfaceDesc},
    images::depth_layout::{DepthArrayRestore, plane_msaa::PlaneMsaaOffer, select_depth_route},
    issue::seam::{RangeMark, Span, Surface, Use},
};
use ash::vk::{self, Handle};
use std::sync::Arc;

fn layout(format: vk::Format, aspect: vk::ImageAspectFlags, metadata: &[GuestRange]) -> ImageLayout {
    array_layout(format, aspect, metadata, (64, 64, 4))
}

fn array_layout(format: vk::Format, aspect: vk::ImageAspectFlags, metadata: &[GuestRange], (width, height, layers): (u32, u32, u32)) -> ImageLayout {
    let desc = SurfaceDesc {
        sw_mode: 24,
        format: if aspect == vk::ImageAspectFlags::STENCIL { 1 } else { 22 },
        width,
        height,
        levels: 1,
        slices: layers,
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
    let (offset, len) = layout.layout.level_bytes(0).unwrap();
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
        bytes: GuestRange { base: base + layout.stride * u64::from(layer) + offset, len },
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

fn image_window(layout: &ImageLayout, logical: u64, incarnation: u64, layer: u32, count: u32) -> Region {
    let mut result = region(layout, logical, incarnation, layer);
    let Resource::Image { id, surface, mut span } = result.resource else { unreachable!() };
    span.count = count;
    result.resource = Resource::Image { id, surface, span };
    result.bytes.len += layout.stride * u64::from(count - 1);
    result
}

struct DepthHistory {
    from: ImageLayout,
    to: ImageLayout,
    active: Resource,
    layers: Vec<Option<ResourceVersion>>,
}

impl ResourceHistory for DepthHistory {
    fn identity(&self, ask: Surface) -> Result<ImageId, &'static str> {
        match self.active {
            Resource::Image { id, surface, .. } if surface == ask => Ok(id),
            _ => Err("resource_image_unknown"),
        }
    }

    fn layout(&self, id: ImageId, aspect: vk::ImageAspectFlags) -> Result<&ImageLayout, &'static str> {
        let Resource::Image { id: target, .. } = self.active else { unreachable!() };
        let layout = if id == target { &self.to } else { &self.from };
        (layout.aspect == aspect).then_some(layout).ok_or("resource_image_layout_unknown")
    }

    fn inspect(&self, request: Region, runs: &[Backing], _: Access,
        visit: &mut dyn FnMut(Region, Evidence<'_>) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let Resource::Image { span, .. } = request.resource else { unreachable!() };
        assert_eq!(span.count, 1);
        let Some(source) = &self.layers[span.first as usize] else {
            return visit(request, Evidence::Missing("read_before_write"));
        };
        let current = runs.iter().find_map(|run| run.clip(request.bytes).ok()).ok_or("resource_missing_backing")?;
        if source.backing != current {
            return visit(request, Evidence::Missing("cpu_write_mapping_changed"));
        }
        visit(request, Evidence::Version(source))
    }

    fn register(&mut self, _: vk::Image, _: Option<ImageId>, _: Arc<ImageLayout>) -> Result<ImageId, &'static str> { unreachable!() }
    fn revalidate(&self, _: VersionId, _: Region, _: Backing, _: Access) -> Result<&ResourceVersion, &'static str> { unreachable!() }
    fn publish(&mut self, _: VerifiedWrites<'_>, _: &[Invalidation], _: &mut Vec<VersionId>) -> Result<(), &'static str> { unreachable!() }
    fn host_write(&mut self, _: Region, _: Backing, _: u64, _: &[Invalidation]) -> Result<VersionId, &'static str> { unreachable!() }
    fn block(&mut self, _: Blocker) -> Result<(), &'static str> { unreachable!() }
    fn narrow(&mut self, _: &UnresolvedDestination, _: Destination) -> Result<(), &'static str> { unreachable!() }
    fn invalidate(&mut self, _: &[Invalidation]) -> Result<(), &'static str> { unreachable!() }
    fn retain(&mut self, _: VersionId, _: Batch) -> Result<(), &'static str> { unreachable!() }
    fn progress(&mut self, _: Batch, _: Phase) -> Result<(), &'static str> { unreachable!() }
}

fn array_history(from: ImageLayout, to: ImageLayout, source: Region, target: Region) -> (DepthHistory, Backing) {
    let Resource::Image { id, surface, span } = source.resource else { unreachable!() };
    let backing = Backing {
        allocation: 1,
        storage: Storage::Owned { bytes: from.plane, offset: 0, lifetime: 1 },
        mark: RangeMark { touched: 1, image: 1, cp: 1, map: 1, copies: 1 },
        watch: 1,
    };
    let layers = (0..from.layers).map(|layer| {
        let cell = region(&from, id.logical, id.incarnation, layer);
        let resource = Resource::Image { id, surface, span: Span { first: layer, count: 1, ..span } };
        Some(ResourceVersion {
            id: VersionId(u64::from(layer) + 1), region: Region { resource, ..cell },
            backing: backing.clip(cell.bytes).unwrap(), producer: Producer::Host { event: u64::from(layer) + 1 },
            content: Content::Native, origin: None,
        })
    }).collect();
    (DepthHistory { from, to, active: target.resource, layers }, backing)
}

#[test]
fn pass2_depth_shadow_view_requires_all_four_layers() {
    let shadow = array_layout(vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH, &[], (1024, 1024, 4));
    let window = image_window(&shadow, 1, 1, 0, 4);
    let (mut history, backing) = array_history(shadow.clone(), shadow, window, window);
    let inspect = |history: &DepthHistory| DepthArrayRestore::plan(history, window, &[backing], window, read(), false, true);
    let plan = inspect(&history).unwrap();
    assert!(!plan.needs_recording());
    assert_eq!(plan.inputs().iter().map(|(_, id)| id.0).collect::<Vec<_>>(), [1, 2, 3, 4]);
    history.layers[2] = None;
    assert_eq!(inspect(&history).unwrap_err(), "read_before_write");
    let tail = image_window(&history.to, 1, 1, 3, 1);
    assert!(DepthArrayRestore::plan(&history, tail, &[backing], tail, read(), false, true).is_ok());
}

#[test]
fn fix2_depth_growth_copies_only_current_layers() {
    let depth = vk::ImageAspectFlags::DEPTH;
    let from = array_layout(vk::Format::D32_SFLOAT, depth, &[], (1024, 1024, 4));
    let to = array_layout(vk::Format::D32_SFLOAT, depth, &[], (1024, 1024, 5));
    let source = image_window(&from, 1, 1, 0, 4);
    let target = image_window(&to, 1, 2, 0, 4);
    let (mut history, backing) = array_history(from, to, source, target);
    let plan = |history: &DepthHistory| {
        DepthArrayRestore::plan(history, source, &[backing], target, read(), false, true)
    };
    let restore = plan(&history).unwrap();
    assert_eq!(restore.recorded_ranges().collect::<Vec<_>>(), [(0, 4, None)]);
    assert_eq!(restore.inputs().iter().map(|(_, id)| id.0).collect::<Vec<_>>(), [1, 2, 3, 4]);
    history.layers[3] = None;
    assert_eq!(plan(&history).unwrap_err(), "read_before_write");
}

#[test]
fn pass2_depth_gameplay_atlas_requires_current_producers() {
    let shadow = array_layout(vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH,
        &[GuestRange { base: 0x3000_0000, len: 0x400000 }], (1024, 1024, 80));
    let src = image_window(&shadow, 1, 1, 0, 80);
    let dst = image_window(&shadow, 1, 2, 0, 80);
    let (mut history, backing) = array_history(shadow.clone(), shadow, src, dst);
    let inspect = |history: &DepthHistory, backing| DepthArrayRestore::plan(history, src, &[backing], dst, read(), false, true);
    let plan = inspect(&history, backing).unwrap();
    assert_eq!(plan.recorded_ranges().collect::<Vec<_>>(), [(0, 80, None)]);
    assert_eq!(plan.inputs().len(), 80);
    assert_eq!(inspect(&history, Backing { watch: 2, ..backing }).unwrap_err(), "cpu_write_mapping_changed");
    // The incomplete capture cannot prove the last layer, even with the atlas shape.
    history.layers[79] = None;
    assert_eq!(inspect(&history, backing).unwrap_err(), "read_before_write");
}

#[test]
fn pass2_depth_late_bind_uses_typed_linked_clear() {
    let color = array_layout(vk::Format::R32_SFLOAT, vk::ImageAspectFlags::COLOR, &[], (576, 324, 2));
    let db = array_layout(vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH,
        &[GuestRange { base: 0x1000000, len: 0x10000 }], (576, 324, 2));
    let src = image_window(&color, 1, 1, 0, 2);
    let dst = image_window(&db, 1, 2, 0, 2);
    let (mut history, backing) = array_history(color, db, src, dst);
    let inspect = |history: &DepthHistory| DepthArrayRestore::plan(history, src, &[backing], dst, read(), false, true);
    assert_eq!(inspect(&history).unwrap_err(), "target_depth_storage_changed");
    for (layer, v) in history.layers.iter_mut().flatten().enumerate() {
        v.origin = Some(VersionId(100 + layer as u64));
        v.content = Content::Clear(ClearValue::Color {
            format: vk::Format::R32_SFLOAT,
            words: [((layer + 1) as f32 * 0.25).to_bits(), 0, 0, 0],
        });
    }
    assert_eq!(inspect(&history).unwrap().recorded_ranges().collect::<Vec<_>>(),
        [(0, 1, Some(0.25f32.to_bits())), (1, 1, Some(0.5f32.to_bits()))]);
    history.layers[1].as_mut().unwrap().content = Content::Native;
    assert_eq!(inspect(&history).unwrap_err(), "image_refill_depth_range");
}

#[test]
fn pass2_depth_records_native_arrays_and_reads_every_layer_back() {
    use crate::gpu::native_frame::{
        images::NativeImages,
        issue::{arena::Written, barrier::VkRecorder, seam::{ImageStore, Io, fakes::{HoleList, OneRun}}},
        regs::Regs,
    };

    let _device = crate::mem::test_state::DEVICE.lock();
    crate::gpu::vk::init().expect("Vulkan depth array fixture");
    const BASE: u64 = 0x1000_0000;
    const TARGET: u64 = BASE + 0x60_0000;
    const WIDTH: u32 = 64;
    const BYTES: u64 = (WIDTH * WIDTH * 4) as u64;
    let arena = OneRun { base: BASE, bytes: vec![0; 0xc0_0000], save_holes: Vec::new() };
    for layers in [4, 80] {
        let mut store = NativeImages::new();
        let mut recorder = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
        let mut holes = HoleList::default();
        let mut io = Io { arena: &arena, rec: &mut recorder, holes: &mut holes };
        let mut target = |base| {
            let mut regs = Regs::new();
            for (addr, value) in [
                (0x28008, (layers - 1) << 13), (0x2801c, 63 | (63 << 16)),
                (0x28040, 3 | (24 << 4)), (0x28abc, 1 << 18),
                (0x28048, (base >> 8) as u32), (0x28050, (base >> 8) as u32),
            ] {
                regs.ctx[((addr - 0x28000) / 4) as usize] = value;
            }
            store.depth_target(&mut io, &regs).unwrap()
        };
        let (src, dst) = (target(BASE), target(TARGET));
        let depth = src.aspect;
        let value = |layer: u32| (layer + 1) as f32 / 128.0;
        io.rec.image_use(src.image, src.image_aspect, Use::TransferDst);
        let cmd = io.rec.cmd();
        for layer in 0..layers {
            let range = vk::ImageSubresourceRange::default().aspect_mask(depth).base_mip_level(0)
                .level_count(1).base_array_layer(layer).layer_count(1);
            io.rec.clear_depth_stencil_image(cmd, src.image, range, vk::ClearDepthStencilValue { depth: value(layer), stencil: 0 });
        }
        io.rec.settle().unwrap();

        let at = |surface: Surface, incarnation| {
            let mut layout = array_layout(surface.format, depth, &[], (WIDTH, WIDTH, layers));
            layout.plane.base = surface.base;
            let mut request = image_window(&layout, 1, incarnation, 0, layers);
            let Resource::Image { id, span, .. } = request.resource else { unreachable!() };
            request.resource = Resource::Image { id, span, surface };
            (layout, request)
        };
        let (from, source) = at(src, 1);
        let (to, dest) = at(dst, 2);
        let (history, backing) = array_history(from, to, source, dest);
        let plan = DepthArrayRestore::plan(&history, source, &[backing], dest, read(), false, true).unwrap();
        store.record_depth_array_restore(&mut io, &plan).unwrap();
        let regions = (0..layers).map(|layer| (0, layer, WIDTH, WIDTH, BYTES * u64::from(layer))).collect::<Vec<_>>();
        let actual = recorder.read_image_regions(dst.image, dst.image_aspect, depth, &regions, BYTES * u64::from(layers)).unwrap();
        assert_eq!(actual.len() as u64, BYTES * u64::from(layers));
        for (layer, texels) in actual.chunks_exact(BYTES as usize).enumerate() {
            assert!(texels.chunks_exact(4).all(|texel| texel == value(layer as u32).to_le_bytes()), "layer {layer}");
        }
    }
}
