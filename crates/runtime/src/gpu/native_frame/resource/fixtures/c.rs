use crate::gpu::native_frame::{
    compute::{At, GuestRange},
    images::{ImageCensusOnly, NativeImages},
    issue::seam::{
        Arena, BufRef, Io, RangeMark, Surface, Use,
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
        visit(request, Evidence::Version(&self.version))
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
    fn identity(&self, _: Surface) -> Result<ImageId, &'static str> {
        unreachable!()
    }
    fn layout(&self, _: ImageId, _: vk::ImageAspectFlags) -> Result<&ImageLayout, &'static str> {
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
