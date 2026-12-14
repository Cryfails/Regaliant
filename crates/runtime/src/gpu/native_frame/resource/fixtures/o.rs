use super::{Allocations, history::clip_change};
use crate::gpu::native_frame::{
    issue::seam::RangeMark,
    resource::{AllocationLifetime, Backing, Batch, CpuChange, Phase, Storage, Timeline},
};
use crate::mem::{BackingRun, DirectBacking, MAP_GEN};
use std::sync::atomic::Ordering::Acquire;

fn direct(guest: u64, physical: u64, len: u64, lifetime: u64) -> Backing {
    Backing {
        allocation: lifetime,
        storage: Storage::Direct(BackingRun {
            guest,
            backing: DirectBacking {
                physical,
                len,
                lifetime,
                exposure: 1,
            },
            writer_protected: false,
        }),
        mark: RangeMark {
            touched: 0,
            image: 0,
            cp: 0,
            map: MAP_GEN.load(Acquire),
            copies: 0,
        },
        watch: 0,
    }
}

#[test]
fn exact_port_bytes_follow_a_physical_alias_and_stop_at_lifetime_reuse() {
    let writer = direct(0x20008, 0x8008, 12, 4);
    let reader = direct(0x10000, 0x8000, 16, 4);
    let written = CpuChange::Written {
        event: 10,
        run: writer,
    };
    assert_eq!(
        clip_change(reader, written),
        Ok(Some(CpuChange::Written {
            event: 10,
            run: direct(0x20008, 0x8008, 8, 4),
        }))
    );
    assert_eq!(
        clip_change(direct(0x10000, 0x8000, 16, 5), written),
        Ok(None)
    );
    assert_eq!(
        clip_change(direct(0x10000, 0x9000, 16, 4), written),
        Ok(None)
    );
}

#[test]
fn physical_retirement_waits_for_the_latest_use_on_each_timeline() {
    let mut alloc = Allocations::default();
    let run = direct(0x10000, 0x8000, 4096, 11);
    let normal = Batch {
        timeline: Timeline::Queue(0),
        value: 5,
    };
    let side = Batch {
        timeline: Timeline::GraphicsSide(0),
        value: 5,
    };
    let sparse = Batch {
        timeline: Timeline::SparseBind,
        value: 2,
    };
    alloc.retain_run(run, Batch { value: 3, ..normal }).unwrap();
    alloc.retain_run(run, normal).unwrap();
    alloc.retain_run(run, side).unwrap();
    alloc.retain_run(run, sparse).unwrap();
    let sealed = alloc.seal(run).unwrap();
    assert_eq!(&*sealed.last_uses, &[normal, side, sparse]);
    assert_eq!(
        alloc.retain_run(run, normal),
        Err("allocation_lifetime_sealed")
    );
    assert_eq!(alloc.retire(&sealed), Err("allocation_gpu_use_pending"));
    assert_eq!(
        alloc.observe_completion(&sealed, |batch| Ok(if batch == side {
            Phase::Submitted
        } else {
            Phase::Completed
        })),
        Err("allocation_gpu_use_pending"),
    );
    alloc
        .observe_completion(&sealed, |_| Ok(Phase::Completed))
        .unwrap();
    assert_eq!(alloc.retire(&sealed), Ok(run.mapping()));
    assert_eq!(
        alloc.retain_run(run, normal),
        Err("allocation_lifetime_sealed")
    );
    alloc
        .retain_run(direct(0x10000, 0x8000, 4096, 12), normal)
        .unwrap();
    alloc.forget_retired(run, true).unwrap();
}

#[test]
fn sealing_one_physical_clip_leaves_disjoint_uses_open() {
    let mut alloc = Allocations::default();
    let clip = direct(0x10000, 0x8000, 4096, 11);
    let neighbor = direct(0x11000, 0x9000, 4096, 11);
    let batch = Batch {
        timeline: Timeline::Queue(1),
        value: 5,
    };
    alloc.retain_run(clip, batch).unwrap();
    let sealed = alloc.seal(clip).unwrap();
    alloc
        .retain_run(neighbor, Batch { value: 6, ..batch })
        .unwrap();
    alloc
        .observe_completion(&sealed, |_| Ok(Phase::Completed))
        .unwrap();
    assert_eq!(alloc.retire(&sealed), Ok(clip.mapping()));
    alloc.forget_retired(clip, false).unwrap();
    assert_eq!(
        &*alloc.seal(neighbor).unwrap().last_uses,
        &[Batch { value: 6, ..batch }]
    );
}
