//! Contract checks only. Sequence tests live in fixtures.
use super::super::{
    compute::{At, GuestRange},
    images::format_table::Block,
    issue::seam::{Arena, BufRef, ImageStore, RangeMark, Recorder, Use, fakes},
};
use super::*;
use crate::mem::{BackingRun, DirectBacking};
use ash::vk::{self, Handle};

#[test]
fn unsupported_providers_refuse_without_publishing() {
    let arena = fakes::OneRun {
        base: 16,
        bytes: vec![0; 4],
        save_holes: vec![],
    };
    assert_eq!(arena.queue_order().err(), Some("resource_queue_order_unavailable"));
    assert_eq!(arena.visibility().err(), Some("resource_visibility_unavailable"));
    assert_eq!(
        fakes::NoteRecorder::default().write_claims().err(),
        Some("resource_write_claims_unavailable")
    );
    assert_eq!(
        fakes::NoImages.with_aliases(&mut |_| panic!("no aliases")),
        Err("resource_aliases_unavailable")
    );
    assert_eq!(
        fakes::NoImages.with_history(&mut |_| panic!("no history")),
        Err("resource_history_unavailable")
    );
}

#[test]
fn backing_clip_preserves_evidence_and_finds_physical_alias() {
    let b = Backing {
        allocation: 8,
        watch: 9,
        mark: RangeMark {
            touched: 2,
            image: 3,
            cp: 4,
            map: 5,
            copies: 6,
        },
        storage: Storage::Direct(BackingRun {
            guest: 64,
            writer_protected: true,
            backing: DirectBacking {
                physical: 128,
                len: 64,
                lifetime: 11,
                exposure: 10,
            },
        }),
    };
    let first = b.clip(GuestRange { base: 64, len: 32 }).unwrap();
    let second = b.clip(GuestRange { base: 96, len: 32 }).unwrap();
    let Storage::Direct(original) = b.storage else {
        panic!("lost direct identity")
    };
    let Storage::Direct(run) = second.storage else {
        panic!("lost direct identity")
    };
    assert_eq!(
        run.backing,
        DirectBacking {
            physical: 160,
            len: 32,
            ..original.backing
        }
    );
    assert_eq!((second.mark, second.watch), (b.mark, b.watch));
    assert!(!first.overlaps(second).unwrap());
    let alias = Backing {
        storage: Storage::Direct(BackingRun { guest: 512, ..run }),
        ..second
    };
    assert!(second.overlaps(alias).unwrap());
    let owned = Backing {
        storage: Storage::Owned {
            bytes: GuestRange { base: 64, len: 64 },
            offset: 0,
            lifetime: 4,
        },
        ..b
    };
    let half = owned.clip(GuestRange { base: 96, len: 32 }).unwrap();
    assert!(half.overlaps(owned).unwrap());
    assert_eq!(half.overlaps(second), Err("resource_alias_unproven"));
    for r in [
        GuestRange { base: 96, len: 33 },
        GuestRange { base: 64, len: 0 },
        GuestRange { base: u64::MAX, len: 2 },
    ] {
        assert!(b.clip(r).is_err());
    }
}

#[test]
fn declarations_reject_read_only_or_overclaimed_output() {
    let bytes = GuestRange { base: 48, len: 12 };
    let buf = BufRef {
        buffer: vk::Buffer::from_raw(1),
        offset: 0,
        len: 12,
    };
    let mut decl = WriteDeclaration {
        op: Operation {
            at: At {
                queue: 2,
                submit: 1,
                packet: 32,
                seq: 1,
            },
            batch: Batch {
                timeline: Timeline::Queue(1),
                value: 2,
            },
            recording: 1,
            ordinal: 0,
        },
        output: 0,
        usage: Use::Write,
        reach: Region {
            resource: Resource::Buffer(buf),
            bytes,
            rect: None,
            z: None,
            samples: None,
        },
        load: Coverage::None,
        overwrite: Coverage::None,
    };
    assert_eq!(decl.validate(), Ok(()));
    assert_eq!(decl.overwrite, Coverage::None);
    decl.overwrite = Coverage::Bytes(GuestRange { base: 56, len: 8 });
    assert_eq!(decl.validate(), Err("write_coverage_outside_reach"));
    decl.overwrite = Coverage::Whole;
    decl.usage = Use::Indirect;
    assert_eq!(decl.validate(), Err("write_invalid_access"));
}

#[test]
fn no_draw_requires_consistent_counts_and_clipping() {
    let at = At {
        queue: 1,
        submit: 2,
        packet: 3,
        seq: 4,
    };
    let count = |instances| NoDraw::ZeroCount { elements: 3, instances }.validate(at);
    assert_eq!(count(0), Ok(()));
    assert_eq!(count(1), Err("draw_nonzero_count"));
    let clipped = |r| NoDraw::EmptyScissor { clipped: (4, 1, r, 9) }.validate(at);
    assert_eq!(clipped(4), Ok(()));
    assert_eq!(clipped(5), Err("draw_nonempty_scissor"));
}

#[test]
fn reinterpretation_excludes_compressed_bytes_and_different_tiled_texels() {
    let tile = |bytes| {
        ByteForm::Tiled(Block {
            width: 1,
            height: 1,
            bytes,
        })
    };
    assert_eq!(tile(4).check_pair(tile(4)), Ok(()));
    assert_eq!(ByteForm::PlainLinear.check_pair(ByteForm::PlainLinear), Ok(()));
    assert_eq!(tile(4).check_pair(tile(8)), Err("resource_new_lifetime_required"));
    assert!(tile(4).check_pair(ByteForm::CompressedGuest).is_err());
    assert!(ByteForm::CompressedGuest.check_pair(ByteForm::PlainLinear).is_err());
}
