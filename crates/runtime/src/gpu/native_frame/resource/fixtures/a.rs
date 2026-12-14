use crate::gpu::native_frame::{
    compute::{At, GuestRange},
    detile::{NativeLayout, SurfaceDesc},
    images::NativeImages,
    issue::seam::{RangeMark, Span, Surface},
    resource::*,
};
use crate::mem::{BackingRun, DirectBacking};
use ash::vk::{self, Handle};
use std::sync::Arc;

const ACCESS: Access = Access::CpuRead { slot: None };

fn bytes(base: u64, len: u64) -> GuestRange {
    GuestRange { base, len }
}

fn host(base: u64, len: u64) -> Region {
    Region {
        resource: Resource::Host,
        bytes: bytes(base, len),
        rect: None,
        z: None,
        samples: None,
    }
}

fn mapping(base: u64, physical: u64, len: u64) -> Backing {
    Backing {
        allocation: 1,
        storage: Storage::Direct(BackingRun {
            guest: base,
            backing: DirectBacking {
                physical,
                len,
                lifetime: 1,
                exposure: 0,
            },
            writer_protected: true,
        }),
        mark: RangeMark {
            touched: 0,
            image: 0,
            cp: 0,
            map: 1,
            copies: 1,
        },
        watch: 1,
    }
}

fn inspect(
    store: &mut NativeImages,
    region: Region,
    runs: &[Backing],
) -> Vec<(Region, Result<VersionId, &'static str>)> {
    let mut found = Vec::new();
    store
        .resource_history()
        .inspect(region, runs, ACCESS, &mut |region, evidence| {
            found.push((
                region,
                match evidence {
                    Evidence::Version(version) => Ok(version.id),
                    Evidence::Blocked(Blocker::Skipped { why, .. }) => Err(*why),
                    Evidence::Blocked(Blocker::Possible(store)) => Err(store.why),
                    Evidence::Missing(why) => Err(why),
                },
            ));
            Ok(())
        })
        .unwrap();
    found
}

/// The first part loses its owner at pm12ci L4185. L4186 still names an
/// owner for the rest. Exercise that cut in consumer coordinates and keep
/// the second part across the real frame rollover.
#[test]
fn history_partial_overwrite() {
    let mut store = NativeImages::new();
    let full = host(0x10000, 0x20000);
    let first = host(0x10000, 0x10000);
    let tail = host(0x20000, 0x10000);
    let backing = mapping(0x10000, 0x50000, 0x20000);
    let first_backing = backing.clip(first.bytes).unwrap();
    let tail_backing = backing.clip(tail.bytes).unwrap();
    let original = store
        .resource_history()
        .host_write(full, backing, 1, &[])
        .unwrap();
    let cut = Invalidation {
        previous: original,
        affected: first,
        old: first_backing,
        new: None,
    };
    let stale = Invalidation {
        previous: VersionId(u64::MAX),
        ..cut
    };
    assert_eq!(
        store.resource_history().invalidate(&[cut, stale]),
        Err("resource_version_changed")
    );
    assert_eq!(
        inspect(&mut store, full, &[backing]),
        vec![(full, Ok(original))]
    );
    store.resource_history().invalidate(&[cut]).unwrap();
    store
        .resource_history()
        .block(Blocker::Skipped {
            at: At {
                queue: 1,
                submit: 1,
                packet: 1,
                seq: 2,
            },
            region: first,
            backing: Some(first_backing),
            why: "read_before_write",
        })
        .unwrap();
    store.history_fixture_flip();
    let alias = host(0x90000, 0x20000);
    let alias_backing = mapping(0x90000, 0x50000, 0x20000);
    assert_eq!(
        inspect(&mut store, alias, &[alias_backing]),
        vec![
            (host(0x90000, 0x10000), Err("read_before_write")),
            (host(0xa0000, 0x10000), Ok(original)),
        ]
    );
    let unrelated = host(0x100000, 0x10000);
    store
        .resource_history()
        .host_write(unrelated, mapping(0x100000, 0x80000, 0x10000), 3, &[])
        .unwrap();
    assert_eq!(
        inspect(&mut store, tail, &[tail_backing]),
        vec![(tail, Ok(original))]
    );
    assert_eq!(
        inspect(&mut store, tail, &[]),
        vec![(tail, Err("resource_missing_backing"))]
    );

    let reused = Backing {
        allocation: 2,
        ..tail_backing
    };
    assert_eq!(
        store
            .resource_history()
            .revalidate(original, tail, reused, ACCESS)
            .err(),
        Some("cpu_write_mapping_changed")
    );
    let next = Backing {
        watch: 2,
        ..tail_backing
    };
    assert_eq!(
        store
            .resource_history()
            .revalidate(original, tail, next, ACCESS)
            .err(),
        Some("resource_cpu_history_unproven")
    );
    store
        .refresh_resource_backing(original, tail, tail_backing, next)
        .unwrap();
    assert_eq!(
        store
            .resource_history()
            .revalidate(original, tail, next, ACCESS)
            .unwrap()
            .id,
        original
    );
    let replacement = store
        .resource_history()
        .host_write(tail, next, 4, &[])
        .unwrap();
    assert_eq!(
        store.resource_history().host_write(tail, next, 4, &[]),
        Ok(replacement)
    );
    assert_eq!(
        inspect(&mut store, tail, &[next]),
        vec![(tail, Ok(replacement))]
    );
    assert_eq!(
        store
            .resource_history()
            .revalidate(original, tail, next, ACCESS)
            .err(),
        Some("resource_version_changed")
    );
}

#[test]
fn history_narrowing_keeps_original_protection_on_mapping_change() {
    let mut store = NativeImages::new();
    let first = host(0x1000, 0x1000);
    let next = host(0x2000, 0x1000);
    let first_run = mapping(0x1000, 0x8000, 0x1000);
    let next_run = mapping(0x2000, 0x9000, 0x1000);
    let version = store
        .resource_history()
        .host_write(next, next_run, 1, &[])
        .unwrap();
    let pending = UnresolvedDestination {
        at: At {
            queue: 2,
            submit: 1,
            packet: 0x10,
            seq: 1,
        },
        output: 0,
        descriptor: None,
        reach: Destination::Unbounded,
        inputs: Arc::from([]),
        why: "carried_cover_previous_writer_extent_unknown",
    };
    store
        .resource_history()
        .block(Blocker::Possible(pending.clone()))
        .unwrap();
    store.history_fixture_flip();
    assert_eq!(
        inspect(&mut store, next, &[next_run]),
        vec![(next, Err(pending.why))]
    );
    let exact = Destination::Exact {
        region: first,
        runs: Arc::from([first_run]),
        aliases: Arc::from([]),
    };
    let misidentified = UnresolvedDestination {
        output: 1,
        ..pending.clone()
    };
    assert_eq!(
        store
            .resource_history()
            .narrow(&misidentified, exact.clone()),
        Err("resource_blocker_changed")
    );
    assert_eq!(
        inspect(&mut store, next, &[next_run]),
        vec![(next, Err(pending.why))]
    );
    store
        .resource_history()
        .narrow(&pending, exact.clone())
        .unwrap();
    assert_eq!(
        inspect(&mut store, next, &[next_run]),
        vec![(next, Ok(version))]
    );
    let narrowed = UnresolvedDestination {
        reach: exact,
        ..pending
    };
    let changed_run = Backing {
        allocation: 2,
        ..first_run
    };
    let changed = Destination::Exact {
        region: first,
        runs: Arc::from([changed_run]),
        aliases: Arc::from([]),
    };
    assert_eq!(
        store.resource_history().narrow(&narrowed, changed),
        Err("resource_blocker_mapping_changed")
    );
    assert_eq!(
        inspect(&mut store, first, &[first_run]),
        vec![(first, Err(narrowed.why))]
    );
}

#[test]
fn history_retirement_waits_for_each_timeline() {
    let mut store = NativeImages::new();
    let region = host(0x1000, 0x2000);
    let run = mapping(0x1000, 0x9000, 0x2000);
    let id = store
        .resource_history()
        .host_write(region, run, 1, &[])
        .unwrap();
    let gfx = Batch {
        timeline: Timeline::Queue(0),
        value: 8,
    };
    let sparse = Batch {
        timeline: Timeline::SparseBind,
        value: 2,
    };
    let retirement = Retirement {
        run,
        last_uses: Box::new([gfx, sparse]),
    };
    store.resource_history().retain(id, gfx).unwrap();
    store.resource_history().retain(id, sparse).unwrap();
    store
        .resource_history()
        .progress(gfx, Phase::Completed)
        .unwrap();
    store
        .resource_history()
        .progress(sparse, Phase::Submitted)
        .unwrap();
    assert_eq!(
        store.retire_resource_backing(&retirement),
        Err("allocation_gpu_use_pending")
    );
    assert_eq!(inspect(&mut store, region, &[run]), vec![(region, Ok(id))]);
    store
        .resource_history()
        .progress(sparse, Phase::Completed)
        .unwrap();
    store.retire_resource_backing(&retirement).unwrap();
    assert_eq!(
        inspect(&mut store, region, &[run]),
        vec![(region, Err("read_before_write"))]
    );
    assert_eq!(
        store
            .resource_history()
            .retain(id, Batch { value: 9, ..gfx }),
        Err("resource_version_changed")
    );
}

#[test]
fn history_image_blocker_preserves_other_texels_and_layers() {
    let mut store = NativeImages::new();
    let extent = vk::Extent3D {
        width: 512,
        height: 512,
        depth: 1,
    };
    let native = Arc::new(
        NativeLayout::for_game(&SurfaceDesc {
            sw_mode: 27,
            format: 56,
            width: extent.width,
            height: extent.height,
            levels: 1,
            slices: 2,
            linear_pitch: None,
        })
        .unwrap(),
    );
    let base = 0x10000;
    let plane = bytes(base, native.slice_size * 2);
    let surface = Surface {
        base,
        image: vk::Image::from_raw(4),
        view: vk::ImageView::from_raw(5),
        format: vk::Format::R8G8B8A8_UNORM,
        extent,
        aspect: vk::ImageAspectFlags::COLOR,
        image_aspect: vk::ImageAspectFlags::COLOR,
    };
    let layout = Arc::new(ImageLayout {
        format: surface.format,
        aspect: surface.aspect,
        extent,
        layers: 2,
        samples: 1,
        stride: native.slice_size,
        layout: native,
        plane,
        metadata: Arc::from([]),
    });
    let id = store
        .resource_history()
        .register(surface.image, None, layout.clone())
        .unwrap();
    assert_eq!(
        store.resource_history().identity(surface),
        Err("resource_view_changed")
    );
    store.bind_resource_view(id, surface).unwrap();
    assert_eq!(store.resource_history().identity(surface), Ok(id));
    let span = Span {
        base,
        lo: 0,
        hi: 0,
        first: 0,
        count: 2,
    };
    let request = Region {
        bytes: plane,
        resource: Resource::Image { id, surface, span },
        ..host(base, plane.len)
    };
    let blocked = Region {
        resource: Resource::Image {
            id,
            surface,
            span: Span { count: 1, ..span },
        },
        rect: Some((0, 0, 256, 512)),
        ..request
    };
    let run = mapping(base, 0x50000, plane.len);
    let original = store
        .resource_history()
        .host_write(host(base, plane.len), run, 1, &[])
        .unwrap();
    store
        .resource_history()
        .block(Blocker::Skipped {
            at: At {
                queue: 0,
                submit: 1,
                packet: 1,
                seq: 1,
            },
            region: blocked,
            backing: Some(run),
            why: "image_contents_unproven",
        })
        .unwrap();
    store.history_fixture_flip();
    let pieces = inspect(&mut store, request, &[run]);
    assert_eq!(pieces.len(), 3);
    assert!(pieces.contains(&(blocked, Err("image_contents_unproven"))));
    assert!(pieces.contains(&(
        Region {
            rect: Some((256, 0, 512, 512)),
            ..blocked
        },
        Ok(original)
    )));
    assert!(pieces.contains(&(
        Region {
            resource: Resource::Image {
                id,
                surface,
                span: Span {
                    first: 1,
                    count: 1,
                    ..span
                }
            },
            ..request
        },
        Ok(original)
    )));
}
