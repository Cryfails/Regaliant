use super::super::*;
use crate::gpu::native_frame::{
    compute::{At, GuestRange},
    detile::{NativeLayout, SurfaceDesc},
    images::{NativeImages, NoDiag},
    issue::seam::{Arena, BufRef, Io, RangeMark, Span, Surface, Use, fakes},
};
use ash::vk::{self, Handle};
use std::cell::RefCell;
use std::sync::Arc;

fn layout(format: vk::Format, tiled: bool, layers: u32) -> ImageLayout {
    let guest_format = if format == vk::Format::R16G16B16A16_SFLOAT {
        71
    } else {
        56
    };
    image_layout(format, guest_format, if tiled { 27 } else { 0 }, (128, 64, layers), 0x40000)
}

fn image_layout(format: vk::Format, guest_format: u16, sw_mode: u32, (width, height, layers): (u32, u32, u32), base: u64) -> ImageLayout {
    let native = NativeLayout::for_game(&SurfaceDesc {
        sw_mode,
        format: guest_format,
        width,
        height,
        levels: 1,
        slices: layers,
        linear_pitch: (sw_mode == 0).then_some(256),
    })
    .unwrap();
    ImageLayout {
        format,
        aspect: if format == vk::Format::D32_SFLOAT { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR },
        extent: vk::Extent3D {
            width,
            height,
            depth: 1,
        },
        layers,
        samples: 1,
        stride: native.slice_size,
        plane: GuestRange {
            base,
            len: native.size(layers),
        },
        layout: Arc::new(native),
        metadata: Arc::from([]),
    }
}

fn operation() -> Operation {
    Operation {
        at: At {
            queue: 0,
            submit: 1,
            packet: 1,
            seq: 1,
        },
        batch: Batch {
            timeline: Timeline::Queue(0),
            value: 1,
        },
        recording: 1,
        ordinal: 0,
    }
}

fn buffer(bytes: GuestRange, handle: u64) -> Region {
    Region {
        resource: Resource::Buffer(BufRef {
            buffer: vk::Buffer::from_raw(handle),
            offset: 0,
            len: bytes.len,
        }),
        bytes,
        rect: None,
        z: None,
        samples: None,
    }
}

struct TwoSources {
    sources: Vec<TransferPiece>,
    fail_second: bool,
    issued: usize,
}

impl TransferPlanner for TwoSources {
    fn plan(
        &self,
        _: &dyn Arena,
        _: Region,
        _: Access,
        out: &mut Vec<TransferPiece>,
    ) -> Result<(), &'static str> {
        out.extend_from_slice(&self.sources);
        Ok(())
    }

    fn record(
        &mut self,
        io: &mut Io<'_>,
        _: Operation,
        pieces: &[TransferPiece],
        _: &mut Vec<RecordedWrite>,
    ) -> Result<(), &'static str> {
        for piece in pieces {
            if self.issued == 1 && self.fail_second {
                return Err("fixture_second_source_lost");
            }
            let Resource::Buffer(binding) = piece.from.resource else {
                unreachable!()
            };
            io.rec.buffer_use(binding, Use::TransferSrc);
            self.issued += 1;
        }
        // This recorder has no Vulkan device and cannot issue real receipts.
        Ok(())
    }
}

#[test]
fn two_image_reshape() {
    let requested = layout(vk::Format::R8G8B8A8_UNORM, false, 2);
    let whole = buffer(requested.plane, 1);
    let split = requested.stride;
    let head = GuestRange {
        len: split,
        ..whole.bytes
    };
    let tail = GuestRange {
        base: whole.bytes.base + split,
        len: whole.bytes.len - split,
    };
    let piece = |source, bytes| TransferPiece {
        source: VersionId(source),
        from: buffer(bytes, source),
        to: Region { bytes, ..whole },
        decision: ViewDecision::Reinterpret {
            from: ByteForm::PlainLinear,
            to: ByteForm::PlainLinear,
        },
    };
    let mut transfers = TwoSources {
        sources: vec![piece(3, tail), piece(2, head)],
        fail_second: true,
        issued: 0,
    };
    let arena = fakes::OneRun {
        base: 0,
        bytes: Vec::new(),
        save_holes: Vec::new(),
    };
    let mut recorder = fakes::NoteRecorder::default();
    let mut holes = fakes::HoleList::default();
    let mut io = Io {
        arena: &arena,
        rec: &mut recorder,
        holes: &mut holes,
    };
    let plan =
        NativeImages::<NoDiag>::plan_reshape(&transfers, &arena, operation(), &requested, whole)
            .unwrap();
    assert_eq!(
        plan.iter()
            .map(|p| (p.source, p.to.bytes))
            .collect::<Vec<_>>(),
        vec![(VersionId(2), head), (VersionId(3), tail)]
    );

    let mut out = Vec::new();
    transfers.sources[0].from.bytes.len -= 1;
    transfers.sources[0].to.bytes.len -= 1;
    assert_eq!(
        NativeImages::<NoDiag>::record_reshape(
            &mut transfers,
            &mut io,
            operation(),
            &requested,
            whole,
            &mut out
        ),
        Err("image_two_homes")
    );
    assert_eq!(transfers.issued, 0);
    transfers.sources[0].from.bytes.len += 1;
    transfers.sources[0].to.bytes.len += 1;
    assert_eq!(
        NativeImages::<NoDiag>::record_reshape(
            &mut transfers,
            &mut io,
            operation(),
            &requested,
            whole,
            &mut out
        ),
        Err("fixture_second_source_lost")
    );
    assert_eq!(transfers.issued, 1);
    assert!(out.is_empty());

    transfers.issued = 0;
    transfers.fail_second = false;
    let tiled = layout(vk::Format::R16G16B16A16_SFLOAT, true, 2);
    assert_eq!(
        NativeImages::<NoDiag>::record_reshape(
            &mut transfers,
            &mut io,
            operation(),
            &tiled,
            buffer(tiled.plane, 1),
            &mut out
        ),
        Err("surface_alias_mismatch")
    );
    assert_eq!(transfers.issued, 0);
    assert_eq!(
        NativeImages::<NoDiag>::record_reshape(
            &mut transfers,
            &mut io,
            operation(),
            &requested,
            whole,
            &mut out
        ),
        Err("resource_reshape_not_recorded")
    );
    assert_eq!(transfers.issued, 2);
    assert!(out.is_empty());
}

struct Parked {
    image: ImageId,
    layout: ImageLayout,
    cells: Vec<ResourceVersion>,
    alternate: Option<(ImageId, ImageLayout)>,
}

impl ResourceHistory for Parked {
    fn layout(
        &self,
        id: ImageId,
        aspect: vk::ImageAspectFlags,
    ) -> Result<&ImageLayout, &'static str> {
        if id == self.image && aspect == self.layout.aspect {
            return Ok(&self.layout);
        }
        self.alternate
            .as_ref()
            .filter(|(key, layout)| *key == id && layout.aspect == aspect)
            .map(|(_, layout)| layout)
            .ok_or("fixture_layout_missing")
    }

    fn inspect(
        &self,
        request: Region,
        _: &[Backing],
        _: Access,
        visit: &mut dyn FnMut(Region, Evidence<'_>) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let value = match self.cells.iter().find(|v| v.region == request) {
            Some(v) => Evidence::Version(v),
            None => Evidence::Missing("read_before_write"),
        };
        visit(request, value)
    }

    fn revalidate(
        &self,
        id: VersionId,
        region: Region,
        current: Backing,
        _: Access,
    ) -> Result<&ResourceVersion, &'static str> {
        self.cells
            .iter()
            .find(|v| v.id == id && v.region == region && v.backing == current)
            .ok_or("resource_backing_changed")
    }

    fn identity(&self, _: Surface) -> Result<ImageId, &'static str> {
        unreachable!()
    }
    fn register(
        &mut self,
        _: vk::Image,
        _: Option<ImageId>,
        _: Arc<ImageLayout>,
    ) -> Result<ImageId, &'static str> {
        unreachable!()
    }
    fn publish(
        &mut self,
        _: VerifiedWrites<'_>,
        _: &[Invalidation],
        _: &mut Vec<VersionId>,
    ) -> Result<(), &'static str> {
        unreachable!()
    }
    fn host_write(
        &mut self,
        _: Region,
        _: Backing,
        _: u64,
        _: &[Invalidation],
    ) -> Result<VersionId, &'static str> {
        unreachable!()
    }
    fn block(&mut self, _: Blocker) -> Result<(), &'static str> {
        unreachable!()
    }
    fn narrow(&mut self, _: &UnresolvedDestination, _: Destination) -> Result<(), &'static str> {
        unreachable!()
    }
    fn invalidate(&mut self, _: &[Invalidation]) -> Result<(), &'static str> {
        unreachable!()
    }
    fn retain(&mut self, _: VersionId, _: Batch) -> Result<(), &'static str> {
        unreachable!()
    }
    fn progress(&mut self, _: Batch, _: Phase) -> Result<(), &'static str> {
        unreachable!()
    }
}

#[test]
fn parked_image() {
    let layout = layout(vk::Format::R8G8B8A8_UNORM, true, 2);
    let image = ImageId {
        logical: 1,
        incarnation: 1,
    };
    let surface = Surface {
        base: layout.plane.base,
        image: vk::Image::from_raw(1),
        view: vk::ImageView::from_raw(1),
        format: layout.format,
        extent: layout.extent,
        aspect: layout.aspect,
        image_aspect: layout.aspect,
    };
    let backing = Backing {
        allocation: 1,
        storage: Storage::Owned {
            bytes: layout.plane,
            offset: 0,
            lifetime: 1,
        },
        mark: RangeMark {
            touched: 1,
            image: 1,
            cp: 1,
            map: 1,
            copies: 1,
        },
        watch: 1,
    };
    let cells = (0..layout.layers)
        .map(|layer| {
            let bytes = GuestRange {
                base: surface.base + layout.stride * u64::from(layer),
                len: layout.stride,
            };
            let span = Span {
                base: surface.base,
                lo: 0,
                hi: 0,
                first: layer,
                count: 1,
            };
            ResourceVersion {
                id: VersionId(u64::from(layer) + 1),
                region: Region {
                    resource: Resource::Image {
                        id: image,
                        surface,
                        span,
                    },
                    bytes,
                    rect: None,
                    z: None,
                    samples: None,
                },
                backing: backing.clip(bytes).unwrap(),
                producer: Producer::Host { event: 1 },
                content: Content::Native,
                origin: None,
            }
        })
        .collect();
    let mut history = Parked {
        image,
        layout,
        cells,
        alternate: None,
    };
    let access = Access::Gpu {
        op: operation(),
        usage: Use::TransferSrc,
    };
    let choose = |history: &Parked,
                  requested: &ImageLayout,
                  current: Backing,
                  allocation,
                  parked: Option<&[Backing]>,
                  pair| {
        NativeImages::<NoDiag>::plan_resource_view(
            history,
            None,
            &history.cells[0],
            current,
            image,
            allocation,
            requested,
            pair,
            parked.map(|runs| (runs, None)),
            None,
            access,
        )
    };
    let first = history.cells[0].backing;
    assert_eq!(
        choose(&history, &history.layout, first, 1, Some(&[backing]), None),
        Ok(ViewDecision::Restore(image))
    );
    let srgb = ImageLayout {
        format: vk::Format::R8G8B8A8_SRGB,
        ..history.layout.clone()
    };
    assert_eq!(
        choose(&history, &srgb, first, 1, None, Some(srgb.format)),
        Ok(ViewDecision::Compatible)
    );
    assert_eq!(
        choose(&history, &srgb, first, 1, None, None),
        Err("surface_alias_mismatch")
    );

    let replaced = Backing {
        allocation: 2,
        ..first
    };
    assert_eq!(
        choose(
            &history,
            &history.layout,
            replaced,
            2,
            Some(&[backing]),
            None
        ),
        Ok(ViewDecision::NewLifetime)
    );
    assert_eq!(
        choose(
            &history,
            &history.layout,
            replaced,
            1,
            Some(&[backing]),
            None
        ),
        Err("resource_backing_changed")
    );
    history.cells.pop();
    assert_eq!(
        choose(&history, &history.layout, first, 1, Some(&[backing]), None),
        Err("read_before_write")
    );

    // Address reuse from a depth allocation to a larger color format never
    // lets the color descriptor acquire the old depth writer's contents.
    history.layout.aspect = vk::ImageAspectFlags::DEPTH;
    history.layout.format = vk::Format::D32_SFLOAT;
    let Resource::Image {
        surface: previous,
        span,
        ..
    } = history.cells[0].region.resource
    else {
        unreachable!()
    };
    let depth = Surface {
        format: history.layout.format,
        aspect: history.layout.aspect,
        image_aspect: history.layout.aspect,
        ..previous
    };
    history.cells[0].region.resource = Resource::Image {
        id: image,
        surface: depth,
        span,
    };
    let next = ImageId {
        logical: 2,
        incarnation: 2,
    };
    let color = self::layout(vk::Format::R16G16B16A16_SFLOAT, true, 1);
    assert_eq!(color.plane.base, history.layout.plane.base);
    history.alternate = Some((next, color.clone()));
    assert_eq!(
        NativeImages::<NoDiag>::plan_resource_view(
            &history,
            None,
            &history.cells[0],
            first,
            next,
            2,
            &color,
            None,
            None,
            None,
            access
        ),
        Ok(ViewDecision::NewLifetime)
    );
}

fn fixture_surface(layout: &ImageLayout, handle: u64) -> Surface {
    Surface {
        base: layout.plane.base,
        image: vk::Image::from_raw(handle),
        view: vk::ImageView::from_raw(handle),
        format: layout.format,
        extent: layout.extent,
        aspect: layout.aspect,
        image_aspect: layout.aspect,
    }
}

fn fixture_cell(layout: &ImageLayout, id: ImageId, surface: Surface, layer: u32) -> Region {
    let (offset, len) = layout.layout.level_bytes(0).unwrap();
    Region {
        resource: Resource::Image {
            id, surface,
            span: Span { base: surface.base, lo: 0, hi: 0, first: layer, count: 1 },
        },
        bytes: GuestRange { base: layout.plane.base + layout.stride * u64::from(layer) + offset, len },
        rect: None,
        z: None,
        samples: None,
    }
}

fn fixture_version(region: Region, backing: Backing, id: u64, content: Content) -> ResourceVersion {
    ResourceVersion {
        id: VersionId(id), region, backing: backing.clip(region.bytes).unwrap(),
        producer: Producer::Host { event: 1 }, content, origin: None,
    }
}

fn fixture_backing(layout: &ImageLayout) -> Backing {
    Backing {
        allocation: 1,
        storage: Storage::Owned { bytes: layout.plane, offset: 0, lifetime: 1 },
        mark: RangeMark { touched: 1, image: 1, cp: 1, map: 1, copies: 1 },
        watch: 1,
    }
}

struct ImportProbe {
    route: Result<DepthRoute, &'static str>,
    calls: RefCell<Vec<(Region, Region)>>,
}

impl ImportProbe {
    fn new(route: Result<DepthRoute, &'static str>) -> Self {
        Self { route, calls: RefCell::new(Vec::new()) }
    }
}

impl DepthImport for ImportProbe {
    fn import(&self, source: &ResourceVersion, target: &ImageLayout, region: Region, _: Access)
        -> Result<DepthRoute, &'static str> {
        let Resource::Image { surface, .. } = region.resource else { unreachable!() };
        assert_eq!(surface.aspect, vk::ImageAspectFlags::DEPTH);
        assert_eq!(surface.format, target.format);
        assert_eq!(surface.base, target.plane.base);
        self.calls.borrow_mut().push((source.region, region));
        self.route
    }
}

#[test]
fn pass2_d_shadow_comparison() {
    // q48 #92/#104 name this four-layer D32 view. D checks its contents
    // whenever an access reaches image binding. The prepared shader decides
    // reachability from the actual split constants and scene-depth input.
    let layout = image_layout(vk::Format::D32_SFLOAT, 22, 24, (1024, 1024, 4), 0x10c97b0000);
    assert_eq!(layout.plane.len, 0x1000000);
    let image = ImageId { logical: 1, incarnation: 2 };
    let surface = fixture_surface(&layout, 2);
    let backing = fixture_backing(&layout);
    let colors = image_layout(vk::Format::R16G16B16A16_SFLOAT, 71, 27, (1280, 720, 1), layout.plane.base);
    assert_eq!(colors.plane.len, 0x780000);
    let mut history = Parked {
        image, cells: (0..4).map(|layer| fixture_version(
            fixture_cell(&layout, image, surface, layer), backing, u64::from(layer) + 1, Content::Native,
        )).collect(),
        layout, alternate: Some((ImageId { logical: 2, incarnation: 1 }, colors)),
    };
    let import = ImportProbe::new(Ok(DepthRoute::Sample));
    let span = Span { base: surface.base, lo: 0, hi: 0, first: 0, count: 4 };
    let choose = |history: &Parked, depth: &ImportProbe, run| NativeImages::<NoDiag>::plan_parked_depth_compare(
        history, depth, image, surface, span, &[run], None, Access::Gpu { op: operation(), usage: Use::Read },
    );
    assert_eq!(choose(&history, &import, backing), Ok(ViewDecision::Restore(image)));
    assert_eq!(import.calls.borrow().len(), 4);
    assert!(import.calls.borrow().iter().all(|(from, to)| from == to));
    assert_eq!(choose(&history, &ImportProbe::new(Ok(DepthRoute::Copy)), backing), Err("target_depth_storage_changed"));
    assert_eq!(choose(&history, &import, Backing { watch: 2, ..backing }), Err("resource_backing_changed"));
    history.cells[2].content = Content::Unknown("resource_alias_unproven");
    assert_eq!(choose(&history, &import, backing), Err("resource_alias_unproven"));
    history.cells.remove(2);
    assert_eq!(choose(&history, &import, backing), Err("read_before_write"));
}

#[test]
fn pass2_d_partial_color_coverage() {
    use vk::Format as F;
    let overlap_cases = [
        (image_layout(F::R16G16B16A16_SFLOAT, 71, 27, (214, 120, 72), 0x10ca8f0000), 0x10cb4f0000),
        (image_layout(F::R32_UINT, 20, 27, (2560, 1440, 4), 0x10cbb00000), 0x10cc3f0000),
    ];
    assert_eq!(overlap_cases[0].0.plane.base + 48 * overlap_cases[0].0.stride, overlap_cases[0].1);
    assert_eq!(overlap_cases[1].0.stride, 0xf00000);
    let prior = ImageId { logical: 1, incarnation: 1 };
    let next = ImageId { logical: 2, incarnation: 1 };
    for (old, base) in overlap_cases {
        let target = image_layout(F::R16G16B16A16_SFLOAT, 71, 27, (1280, 720, 1), base);
        assert!(old.plane.base < base && base < checked_end(old.plane).unwrap());
        assert_eq!(target.plane.len, 0x780000);
        let surface = fixture_surface(&target, 2);
        let reach = fixture_cell(&target, next, surface, 0);
        let history = Parked { image: prior, layout: old, cells: Vec::new(), alternate: Some((next, target)) };
        let whole = WriteDeclaration { op: operation(), output: 0, usage: Use::Color, reach, load: Coverage::None, overwrite: Coverage::Whole };
        let choose = |previous, write| NativeImages::<NoDiag>::plan_color_replacement(&history, previous, &write);
        assert_eq!(choose(prior, whole), Ok(ViewDecision::NewLifetime));
        let scissored = WriteDeclaration { reach: Region { rect: Some((0, 0, 1279, 720)), ..reach }, ..whole };
        let blended = WriteDeclaration { load: Coverage::Whole, ..whole };
        let masked = WriteDeclaration { overwrite: Coverage::None, ..whole };
        for partial in [scissored, blended, masked] {
            assert_eq!(choose(prior, partial), Err("color_attachment_load_unproven"));
            assert_eq!(choose(next, partial), Ok(ViewDecision::Compatible));
        }
        let shortened = WriteDeclaration { reach: Region { bytes: GuestRange { len: reach.bytes.len - 256, ..reach.bytes }, ..reach }, ..whole };
        assert_eq!(choose(prior, shortened), Err("surface_alias_mismatch"));
        assert!(history.cells.is_empty(), "The replacement decision publishes no texels");
    }
}

#[test]
fn pass2_d_saved_gameplay_depth_incarnation() {
    use vk::Format as F;
    let atlas = image_layout(F::D32_SFLOAT, 22, 24, (1024, 1024, 80), 0x2000000);
    let old = image_layout(F::R32_SFLOAT, 22, 24, (1024, 1024, 80), atlas.plane.base);
    let old_id = ImageId { logical: 1, incarnation: 1 };
    let atlas_id = ImageId { logical: 1, incarnation: 2 };
    let unrelated = ImageId { logical: 2, incarnation: 1 };
    let src = fixture_surface(&old, 1);
    let dst = fixture_surface(&atlas, 2);
    let backing = fixture_backing(&atlas);
    let mut history = Parked { image: atlas_id, layout: atlas, cells: Vec::new(), alternate: Some((old_id, old)) };
    let last_depth = fixture_cell(&history.layout, atlas_id, dst, 79);
    let last_color = fixture_cell(&history.alternate.as_ref().unwrap().1, old_id, src, 79);
    history.cells.push(fixture_version(last_color, backing, 81, Content::Plain));
    let read = Access::Gpu { op: operation(), usage: Use::Read };
    let choose = |history: &Parked, depth: &ImportProbe, target| NativeImages::<NoDiag>::plan_resource_view(
        history, Some(depth), &history.cells[0], history.cells[0].backing, target, 1, &history.layout, None, None, Some(last_depth), read,
    );
    let refuse = ImportProbe::new(Err("target_depth_storage_changed"));
    assert_eq!(choose(&history, &refuse, atlas_id), Err("target_depth_storage_changed"));
    assert_eq!(*refuse.calls.borrow(), [(last_color, last_depth)]);
    history.cells[0].content = Content::Native;
    history.cells[0].origin = Some(VersionId(80));
    let imported = ImportProbe::new(Ok(DepthRoute::Copy));
    assert_eq!(choose(&history, &imported, atlas_id), Ok(ViewDecision::NativeCopy));
    assert_eq!(*imported.calls.borrow(), [(last_color, last_depth)]);
    let span = Span { base: dst.base, lo: 0, hi: 0, first: 0, count: 80 };
    let sample = ImportProbe::new(Ok(DepthRoute::Sample));
    let compare = |history: &Parked| NativeImages::<NoDiag>::plan_parked_depth_compare(
        history, &sample, atlas_id, dst, span, &[backing], None, read,
    );
    assert_eq!(compare(&history), Err("read_before_write"));
    history.cells.extend((0..80).map(|layer| fixture_version(
        fixture_cell(&history.layout, atlas_id, dst, layer), backing, 82 + u64::from(layer), Content::Native,
    )));
    assert_eq!(compare(&history), Ok(ViewDecision::Restore(atlas_id)));
    assert_eq!(sample.calls.borrow().len(), 80);
    history.cells[80].region = fixture_cell(&history.layout, unrelated, dst, 79);
    assert_eq!(compare(&history), Err("read_before_write"));
}
