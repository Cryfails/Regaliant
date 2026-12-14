use crate::gpu::native_frame::{
    compute::{At, GuestRange},
    detile::{NativeLayout, SurfaceDesc},
    images::{ImageCensusOnly, NativeImages},
    issue::seam::{
        Arena, BufRef, Io, RangeMark, Span, Surface, Use,
        fakes::{HoleList, NoteRecorder, OneRun},
    },
    resource::*,
};
use ash::vk::{self, Handle};
use std::sync::Arc;

/// A 64 KiB interval needs all of its backing and its current receipt.
#[test]
fn handoff_64_kib_missing_backing() {
    let (history, aliases, bytes) = buffer_fixture();
    let history = std::cell::RefCell::new(history);
    let with_history = |visit: &mut dyn FnMut(&mut dyn ResourceHistory) -> Result<(), &'static str>| {
        visit(&mut *history.borrow_mut())
    };
    let with_aliases =
        |visit: &mut dyn FnMut(&dyn AliasInvalidation) -> Result<(), &'static str>| visit(&aliases);
    let arena = OneRun {
        base: bytes.bytes.base,
        bytes: Vec::new(),
        save_holes: Vec::new(),
    };
    let op = operation();
    let access = Access::Gpu { op, usage: Use::Read };
    let mut planner =
        NativeImages::<ImageCensusOnly>::transfer_planner(&with_history, &with_aliases, &NoMetadata, None);
    let mut pieces = Vec::new();
    planner.plan(&arena, bytes, access, &mut pieces).unwrap();
    assert_eq!(pieces.len(), 1);
    assert_eq!(pieces[0].to.bytes.len, 64 << 10);
    assert_eq!(pieces[0].decision, ViewDecision::Compatible);

    let mut recorder = NoteRecorder::default();
    let mut io = Io {
        arena: &arena,
        rec: &mut recorder,
        holes: &mut HoleList::default(),
    };
    planner.record(&mut io, op, &pieces, &mut Vec::new()).unwrap();
    // The map lost only the tail after planning. A previous positive lookup
    // cannot authorize recording or alter the caller's result on failure.
    aliases.missing.set(true);
    assert_eq!(
        planner.plan(&arena, bytes, access, &mut pieces),
        Err("resource_missing_backing")
    );
    assert_eq!(
        planner.record(&mut io, op, &pieces, &mut Vec::new()),
        Err("resource_missing_backing")
    );
    assert_eq!(pieces.len(), 1);
    assert!(recorder.0.is_empty());
    drop(planner);
    assert_eq!(history.borrow().retained, Some((VersionId(1), op.batch)));
}

/// Restore four ordered layers including two dropped cells. Reject one unproved layer, older fill and partial overclaim.
#[test]
fn four_layer_fill() {
    NativeImages::<ImageCensusOnly>::package_c_four_layer_fill();
}

#[test]
fn fog_volume_refill() {
    // C consumes the slice coverage emitted by I. The saved title, 1-1 and
    // 4-2 launches all use groups 5x3x9 and local size 8x8x1. The guard clips
    // the rounded-up Y to 23. Both store branches cover the same output,
    // including the title's empty media list.
    let full: Vec<_> = (0..9).map(|z| (z, (0, 0, 40, 23))).collect();
    let shortened = full[..8].to_vec();
    let mut uncovered = full.clone();
    uncovered[7].1.3 -= 1;
    NativeImages::<ImageCensusOnly>::package_c_volume_refill(full, shortened, uncovered);
}

#[test]
fn partial_color_coverage_refill() {
    // G proves the actual draw coverage and D selects the lifetime. These
    // exercise the refill gate over each old allocation geometry.
    for fog in [true, false] {
        NativeImages::<ImageCensusOnly>::package_c_attachment_refill(fog);
    }
}

#[test]
fn gap_saved_gameplay_chain_depth_refill() {
    // The capture must supply a current version per plane and layer. Here
    // we check the C consumer. M's end-to-end fixture must use actual
    // recorded depth producers and I/J's ordered downstream dispatches.
    let base = 0x10c7880000;
    let stride = 1024 * 1024 * 4;
    let surface = Surface {
        base, image: vk::Image::from_raw(10), view: vk::ImageView::from_raw(11),
        format: vk::Format::D32_SFLOAT,
        extent: vk::Extent3D { width: 1024, height: 1024, depth: 1 },
        aspect: vk::ImageAspectFlags::DEPTH, image_aspect: vk::ImageAspectFlags::DEPTH,
    };
    let id = ImageId { logical: 1, incarnation: 2 };
    for layer in 0..80 {
        let bytes = GuestRange { base: base + stride * u64::from(layer), len: stride };
        let span = Span { base, lo: 0, hi: 0, first: layer, count: 1 };
        let request = Region {
            resource: Resource::Image { id, surface, span },
            bytes, rect: None, z: None, samples: None,
        };
        let (mut history, mut aliases, _) = buffer_fixture();
        aliases.backing.storage = Storage::Owned { bytes, offset: 0, lifetime: 1 };
        history.version.backing = aliases.backing;
        history.version.region = Region {
            resource: Resource::Image { id, surface: Surface { view: vk::ImageView::from_raw(15), ..surface },
                span: Span { first: 0, count: 80, ..span } },
            ..request
        };
        history.version.content = Content::Native;
        history.identity = Some((surface, id));
        // A depth route asks the history for the layout of the source and of the target (6c936194a): the logical image's depth plane, and
        // the colour plane of the other logical image the layer-48 case below puts as the source. Both span the 80 layers at the test's stride.
        history.layouts = vec![
            (id, atlas_layout(base, stride, vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH)),
            (ImageId { logical: 2, incarnation: 1 }, atlas_layout(base, stride, vk::Format::R32_UINT, vk::ImageAspectFlags::COLOR)),
        ];
        let history = std::cell::RefCell::new(history);
        let with_history = |visit: &mut dyn FnMut(&mut dyn ResourceHistory) -> Result<(), &'static str>| {
            visit(&mut *history.borrow_mut())
        };
        let with_aliases =
            |visit: &mut dyn FnMut(&dyn AliasInvalidation) -> Result<(), &'static str>| visit(&aliases);
        let arena = OneRun { base, bytes: Vec::new(), save_holes: Vec::new() };
        let planner = NativeImages::<ImageCensusOnly>::transfer_planner(&with_history, &with_aliases, &NoMetadata, None);
        let access = Access::Gpu { op: operation(), usage: Use::Read };
        let mut pieces = Vec::new();
        planner.plan(&arena, request, access, &mut pieces).unwrap();
        assert_eq!(pieces.len(), 1);
        assert_eq!(pieces[0].decision, ViewDecision::Compatible);
        if layer == 48 {
            history.borrow_mut().missing = Some("read_before_write");
            assert_eq!(planner.plan(&arena, request, access, &mut pieces), Err("read_before_write"));
            let mut old = history.borrow_mut();
            old.missing = None;
            old.version.region.resource = Resource::Image {
                id: ImageId { logical: 2, incarnation: 1 },
                surface: Surface { format: vk::Format::R32_UINT, aspect: vk::ImageAspectFlags::COLOR,
                    image_aspect: vk::ImageAspectFlags::COLOR, image: vk::Image::from_raw(12), ..surface },
                span,
            };
            drop(old);
            assert_eq!(planner.plan(&arena, request, access, &mut pieces), Err("target_depth_storage_changed"));
            assert_eq!(pieces.len(), 1);
        }
    }
}

/// Read the actual last game writes across metadata boundaries. Refuse absent, stale and partially replaced bytes.
#[test]
fn metadata_buffer() {
    NativeImages::<ImageCensusOnly>::package_c_metadata_reads();
}

/// Retain the typed-view guard for the differently sized tiled formats in the first handoff.
#[test]
fn wave3_handoff_control_incompatible_views() {
    NativeImages::<ImageCensusOnly>::package_c_check_capture_shapes();
}

/// The layout of the 80-layer 1024 x 1024 plane at `base` the saved gameplay chain reads (swizzle mode 24, 32-bit elements, `stride` bytes a layer),
/// as the history registers it.
fn atlas_layout(base: u64, stride: u64, format: vk::Format, aspect: vk::ImageAspectFlags) -> ImageLayout {
    let desc = SurfaceDesc { sw_mode: 24, format: 22, width: 1024, height: 1024, levels: 1, slices: 80, linear_pitch: None };
    let native = NativeLayout::for_game(&desc).unwrap();
    assert_eq!(native.slice_size, stride, "the test's layer stride is the layout's own slice");
    ImageLayout {
        format,
        aspect,
        extent: vk::Extent3D { width: 1024, height: 1024, depth: 1 },
        layers: 80,
        samples: 1,
        stride,
        plane: GuestRange { base, len: stride * 80 },
        layout: Arc::new(native),
        metadata: Arc::from(Vec::<GuestRange>::new()),
    }
}

fn operation() -> Operation {
    Operation {
        at: At {
            queue: 1,
            submit: 4,
            packet: 8,
            seq: 2,
        },
        batch: Batch {
            timeline: Timeline::Queue(1),
            value: 1,
        },
        recording: 0,
        ordinal: 0,
    }
}

fn buffer_fixture() -> (History, Resident, Region) {
    let bytes = GuestRange {
        base: 0x10_0000,
        len: 64 << 10,
    };
    let backing = Backing {
        allocation: 1,
        storage: Storage::Owned {
            bytes,
            offset: 0,
            lifetime: 1,
        },
        mark: RangeMark {
            touched: 1,
            image: 0,
            cp: 0,
            map: 1,
            copies: 0,
        },
        watch: 1,
    };
    let region = Region {
        resource: Resource::Buffer(BufRef {
            buffer: vk::Buffer::from_raw(2),
            offset: 0,
            len: bytes.len,
        }),
        bytes,
        rect: None,
        z: None,
        samples: None,
    };
    let history = History {
        version: ResourceVersion {
            id: VersionId(1),
            region,
            backing,
            producer: Producer::Host { event: 1 },
            content: Content::Plain,
            origin: None,
        },
        retained: None,
        identity: None,
        missing: None,
        layouts: Vec::new(),
    };
    (
        history,
        Resident {
            backing,
            missing: std::cell::Cell::new(false),
        },
        region,
    )
}

struct Resident {
    backing: Backing,
    missing: std::cell::Cell<bool>,
}

impl AliasInvalidation for Resident {
    fn resident(
        &self,
        _: &dyn Arena,
        reach: Region,
        visit: &mut dyn FnMut(Region, Backing) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        if self.missing.get() {
            // Report the resident prefix before discovering the missing tail.
            let prefix = Region {
                bytes: GuestRange {
                    len: reach.bytes.len / 2,
                    ..reach.bytes
                },
                ..reach
            };
            visit(prefix, self.backing.clip(prefix.bytes)?)?;
            return Err("resource_missing_backing");
        }
        visit(reach, self.backing.clip(reach.bytes)?)
    }
    fn cuts(&self, _: Region, _: &[Backing], _: &mut Vec<Invalidation>) -> Result<(), &'static str> {
        unreachable!()
    }
    fn remap(
        &self,
        _: GuestRange,
        _: &[Backing],
        _: &[Backing],
        _: &mut Vec<Invalidation>,
    ) -> Result<(), &'static str> {
        unreachable!()
    }
}

struct History {
    version: ResourceVersion,
    retained: Option<(VersionId, Batch)>,
    identity: Option<(Surface, ImageId)>,
    missing: Option<&'static str>,
    /// The layouts the history registered, by logical image and incarnation (empty for the buffer fixtures, which never ask).
    layouts: Vec<(ImageId, ImageLayout)>,
}

impl ResourceHistory for History {
    fn inspect(
        &self,
        request: Region,
        runs: &[Backing],
        _: Access,
        visit: &mut dyn FnMut(Region, Evidence<'_>) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        assert_eq!(runs, &[self.version.backing.clip(request.bytes)?]);
        visit(request, self.missing.map_or(Evidence::Version(&self.version), Evidence::Missing))
    }
    fn revalidate(
        &self,
        id: VersionId,
        region: Region,
        backing: Backing,
        _: Access,
    ) -> Result<&ResourceVersion, &'static str> {
        assert_eq!(id, self.version.id);
        assert_eq!(backing, self.version.backing.clip(region.bytes)?);
        Ok(&self.version)
    }
    fn retain(&mut self, id: VersionId, batch: Batch) -> Result<(), &'static str> {
        self.retained = Some((id, batch));
        Ok(())
    }
    fn register(
        &mut self,
        _: vk::Image,
        _: Option<ImageId>,
        _: Arc<ImageLayout>,
    ) -> Result<ImageId, &'static str> {
        unreachable!()
    }
    fn identity(&self, surface: Surface) -> Result<ImageId, &'static str> {
        self.identity.filter(|&(current, _)| surface == current).map(|(_, id)| id).ok_or("resource_transfer_stale")
    }
    fn layout(&self, id: ImageId, aspect: vk::ImageAspectFlags) -> Result<&ImageLayout, &'static str> {
        self.layouts.iter().find(|(i, l)| *i == id && l.aspect == aspect).map(|(_, l)| l).ok_or("resource_image_layout_unknown")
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
    fn progress(&mut self, _: Batch, _: Phase) -> Result<(), &'static str> {
        unreachable!()
    }
}

struct NoMetadata;

impl ContentState for NoMetadata {
    fn content(&self, _: Region, _: Operation, _: &[VersionId]) -> Result<Content, &'static str> {
        unreachable!()
    }
    fn metadata(&self, _: GuestRange, _: Access) -> Result<VersionId, &'static str> {
        unreachable!()
    }
}
