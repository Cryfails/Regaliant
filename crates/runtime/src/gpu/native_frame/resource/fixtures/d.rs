use super::super::*;
use crate::gpu::native_frame::{
    compute::{At, GuestRange},
    detile::{NativeLayout, SurfaceDesc},
    images::{NativeImages, NoDiag},
    issue::seam::{Arena, BufRef, Io, RangeMark, Span, Surface, Use, fakes},
};
use ash::vk::{self, Handle};
use std::sync::Arc;

fn layout(format: vk::Format, tiled: bool, layers: u32) -> ImageLayout {
    let guest_format = if format == vk::Format::R16G16B16A16_SFLOAT {
        71
    } else {
        56
    };
    let native = NativeLayout::for_game(&SurfaceDesc {
        sw_mode: if tiled { 27 } else { 0 },
        format: guest_format,
        width: 128,
        height: 64,
        levels: 1,
        slices: layers,
        linear_pitch: (!tiled).then_some(256),
    })
    .unwrap();
    ImageLayout {
        format,
        aspect: vk::ImageAspectFlags::COLOR,
        extent: vk::Extent3D {
            width: 128,
            height: 64,
            depth: 1,
        },
        layers,
        samples: 1,
        stride: native.slice_size,
        plane: GuestRange {
            base: 0x40000,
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
            access
        ),
        Ok(ViewDecision::NewLifetime)
    );
}
