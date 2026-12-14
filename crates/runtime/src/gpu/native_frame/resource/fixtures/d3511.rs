use std::{cell::RefCell, sync::Arc};

use ash::vk::{self, Handle};
use crate::gpu::native_frame::{
    compute::{At, GuestRange},
    detile::{NativeLayout, SurfaceDesc},
    images::NativeImages,
    issue::seam::{Arena, BufRef, Recorder, Span, Surface, Use},
    metaclear::{MetadataOrder, MetadataRead, NativeContent},
    submit::{Spine, resource_fixture_order},
};

use super::super::*;

struct ReadArena(Arc<Spine>);

impl Arena for ReadArena {
    fn queue_order(&self) -> Result<&dyn QueueOrder, &'static str> { Ok(&*self.0) }
    fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { Err("unexpected_buffer_transfer") }
    fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { panic!("unexpected CPU read") }
    fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
}

#[derive(Default)]
struct ClearRecorder(Vec<(vk::Image, [u32; 4])>);

impl Recorder for ClearRecorder {
    fn cmd(&mut self) -> vk::CommandBuffer { vk::CommandBuffer::from_raw(1) }
    fn image_use(&mut self, _: vk::Image, _: vk::ImageAspectFlags, usage: Use) {
        assert_eq!(usage, Use::TransferDst);
    }
    fn clear_color_image(&mut self, _: vk::CommandBuffer, image: vk::Image,
        range: vk::ImageSubresourceRange, value: vk::ClearColorValue,
    ) {
        assert_eq!((range.base_mip_level, range.level_count, range.base_array_layer, range.layer_count), (0, 1, 0, 1));
        self.0.push((image, unsafe { value.uint32 }));
    }
    fn buffer_use(&mut self, _: BufRef, _: Use) { panic!("unexpected buffer use") }
    fn cp_write(&mut self, _: BufRef, _: &[u32]) -> Result<(), &'static str> { panic!("unexpected buffer upload") }
    fn cp_copy(&mut self, _: BufRef, _: BufRef) -> Result<(), &'static str> { panic!("unexpected buffer copy") }
    fn cp_fill(&mut self, _: BufRef, _: u32) -> Result<(), &'static str> { panic!("unexpected buffer fill") }
    fn read_back(&mut self, _: BufRef, _: &mut [u8]) -> Result<(), &'static str> { panic!("unexpected device readback") }
}

fn layout(base: u64, size: (u32, u32), wide: bool, metadata: &[GuestRange]) -> Arc<ImageLayout> {
    let format = if wide { vk::Format::R16G16B16A16_SFLOAT } else { vk::Format::R8G8B8A8_UNORM };
    let native = NativeLayout::for_game(&SurfaceDesc {
        sw_mode: 27, format: if wide { 71 } else { 56 }, width: size.0, height: size.1,
        levels: 1, slices: 1, linear_pitch: None,
    }).unwrap();
    Arc::new(ImageLayout {
        format, aspect: vk::ImageAspectFlags::COLOR,
        extent: vk::Extent3D { width: size.0, height: size.1, depth: 1 },
        layers: 1, samples: 1, stride: native.slice_size,
        plane: GuestRange { base, len: native.size(1) }, layout: Arc::new(native),
        metadata: metadata.into(),
    })
}

fn register(store: &mut NativeImages, layout: Arc<ImageLayout>, handle: u64) -> Region {
    let bytes = layout.plane;
    let surface = Surface {
        base: bytes.base, image: vk::Image::from_raw(handle), view: vk::ImageView::from_raw(handle),
        format: layout.format, extent: layout.extent, aspect: layout.aspect, image_aspect: layout.aspect,
    };
    let id = store.resource_history().register(surface.image, None, layout).unwrap();
    store.bind_resource_view(id, surface).unwrap();
    Region {
        resource: Resource::Image {
            id, surface, span: Span { base: bytes.base, lo: 0, hi: 0, first: 0, count: 1 },
        },
        bytes, rect: None, z: None, samples: None,
    }
}

fn backing(bytes: GuestRange) -> Backing {
    Backing {
        allocation: 1, storage: Storage::Owned { bytes, offset: bytes.base, lifetime: 1 },
        mark: crate::gpu::native_frame::issue::seam::RangeMark {
            touched: 0, image: 0, cp: 0, map: 1, copies: 0,
        },
        watch: 0,
    }
}

fn publish(store: &mut NativeImages, op: Operation, usage: Use, value: Store) -> VersionId {
    use crate::gpu::native_frame::issue::seam::ImageStore;
    let run = backing(value.region.bytes);
    let mut cuts = Vec::new();
    store.with_aliases(&mut |aliases| aliases.cuts(value.region, &[run], &mut cuts)).unwrap();
    let mut writes = vec![RecordedWrite::fixture(WriteDeclaration {
        op, output: 0, usage, reach: value.region, load: Coverage::None, overwrite: value.overwrite,
    }, run, value)];
    let mut ids = Vec::new();
    let verified = VerifiedWrites::check(&mut writes, |_| panic!("unexpected lookup")).unwrap();
    store.resource_history().publish(verified, &cuts, &mut ids).unwrap();
    assert!(writes.is_empty());
    assert_eq!(ids.len(), 1);
    ids[0]
}

fn native(region: Region) -> Store {
    Store { region, overwrite: Coverage::Whole, content: Content::Native, origin: None }
}

fn scenario(base: u64, size: (u32, u32)) {
    let (spine, slot, batch) = resource_fixture_order();
    let arena = ReadArena(spine);
    let op = |seq| Operation {
        at: At { queue: crate::gpu::GFX, submit: 1, packet: seq, seq },
        batch: Batch { timeline: Timeline::Queue(slot), value: batch },
        recording: 1, ordinal: 0,
    };
    let read = |seq| Access::Gpu { op: op(seq), usage: Use::Read };
    let store = RefCell::new(NativeImages::new());
    let first_layout = layout(base, size, false, &[]);
    let right = base + first_layout.plane.len;
    let metadata = GuestRange { base: base + 0x1000000, len: 0x9000 };
    let new_layout = layout(base, size, true, &[metadata]);
    assert_eq!(new_layout.plane.len, 2 * first_layout.plane.len);
    let (left, right, next) = {
        let mut s = store.borrow_mut();
        (register(&mut s, first_layout, 1), register(&mut s, layout(right, size, false, &[]), 2),
            register(&mut s, new_layout.clone(), 3))
    };
    let Resource::Image { id: next_id, surface, .. } = next.resource else { unreachable!() };
    let left_prior = publish(&mut store.borrow_mut(), op(1), Use::Color, native(left));
    let right_prior = publish(&mut store.borrow_mut(), op(2), Use::Color, native(right));
    let part = |region: Region| Region { rect: Some((0, 0, size.0 / 2, size.1)), ..region };
    let shadow = publish(&mut store.borrow_mut(), op(3), Use::Write, native(part(left)));

    let history = |visit: &mut dyn FnMut(&mut dyn ResourceHistory) -> Result<(), &'static str>| {
        visit(store.borrow_mut().resource_history())
    };
    let runs = |_: &dyn Arena, region: Region| Ok(vec![backing(region.bytes)]);
    let versions = |_, _: &mut dyn FnMut(&ResourceVersion) -> Result<(), &'static str>| Ok(());
    let aliases = NativeImages::<crate::gpu::native_frame::images::NoDiag>::alias_plan(&runs, &versions);
    let with_aliases = |visit: &mut dyn FnMut(&dyn AliasInvalidation) -> Result<(), &'static str>| visit(&aliases);
    let no_metadata = NativeContent { write: None, metadata_read: None };
    let transfer = NativeImages::<crate::gpu::native_frame::images::NoDiag>::transfer_planner(&history, &with_aliases, &no_metadata, None);
    let mut plan = Vec::new();
    transfer.plan(&arena, left, read(4), &mut plan).unwrap();
    assert!(plan.iter().any(|p| p.source == left_prior));
    assert!(plan.iter().any(|p| p.source == shadow));
    plan.clear();
    transfer.plan(&arena, right, read(5), &mut plan).unwrap();
    assert_eq!(plan.iter().map(|p| p.source).collect::<Vec<_>>(), [right_prior]);
    plan.clear();
    assert!(transfer.plan(&arena, next, read(8), &mut plan).is_err());
    assert!(plan.is_empty());

    let buffer = BufRef { buffer: vk::Buffer::from_raw(4), offset: 0, len: metadata.len };
    let meta = Region { resource: Resource::Metadata(buffer), bytes: metadata, rect: None, z: None, samples: None };
    let select_clear = |runs: &[Backing], ordered: &[MetadataOrder]| {
        let mut s = store.borrow_mut();
        let history = s.resource_history();
        let held = history.revalidate(shadow, part(left), backing(left.bytes), read(4)).unwrap();
        let decision = NativeImages::<crate::gpu::native_frame::images::NoDiag>::plan_resource_view(
            history, None, held, backing(left.bytes), next_id, 1, &new_layout, None, None, None, read(8),
        ).unwrap();
        assert_eq!(decision, ViewDecision::NewLifetime);
        let metadata = NativeContent {
            write: None, metadata_read: Some(MetadataRead { history, buffer, runs, ordered }),
        };
        LifetimeClear::prove(decision, next_id, &new_layout, Some(LifetimeClearEvidence {
            value: ClearValue::Color { format: new_layout.format, words: [0; 4] }, metadata: &metadata,
        }), read(8))
    };

    let mapped = backing(metadata);
    let order = MetadataOrder::prove(&*arena.0, op(6), read(8)).unwrap();
    assert!(select_clear(&[mapped], &[order]).is_err());
    let short = Region { bytes: GuestRange { len: metadata.len - 0x1000, ..metadata }, ..meta };
    let fill = |region| Store {
        region, overwrite: Coverage::Whole, content: Content::Clear(ClearValue::Fill(0)), origin: None,
    };
    publish(&mut store.borrow_mut(), op(6), Use::Write, fill(short));
    assert!(select_clear(&[mapped], &[order]).is_err());
    let order = MetadataOrder::prove(&*arena.0, op(7), read(8)).unwrap();
    let cleared = publish(&mut store.borrow_mut(), op(7), Use::Write, fill(meta));
    assert!(select_clear(&[mapped], &[]).is_err());
    let mut remapped = mapped;
    remapped.mark.map += 1;
    assert!(select_clear(&[remapped], &[order]).is_err());

    let clear = select_clear(&[mapped], &[order]).unwrap();
    assert_eq!(clear.metadata, [cleared]);
    let mut recorder = ClearRecorder::default();
    let recorded = clear.record(&mut recorder, next).unwrap();
    assert_eq!(recorder.0, [(surface.image, [0; 4])]);
    let clear_id = publish(&mut store.borrow_mut(), op(8), Use::TransferDst, recorded);
    let draw = publish(&mut store.borrow_mut(), op(9), Use::Color, native(part(next)));
    transfer.plan(&arena, next, read(10), &mut plan).unwrap();
    assert!(plan.iter().all(|p| p.decision == ViewDecision::Compatible));
    assert!(plan.iter().any(|p| p.source == clear_id));
    assert!(plan.iter().any(|p| p.source == draw));
    assert!(!plan.iter().any(|p| [left_prior, right_prior, shadow].contains(&p.source)));
}

#[test]
fn draw_3511_new_lifetime_clear() {
    scenario(0x100000, (1280, 720));
    scenario(0x4000000, (640, 360));
}
