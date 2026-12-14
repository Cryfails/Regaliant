use super::{
    Allocations, CompletedRetirement, ReadbackTarget, capture_cpu_clip, history::clip_change,
    revalidate_cpu_clip,
};
use crate::gpu::native_frame::{
    compute::{At, GuestRange},
    issue::seam::RangeMark,
    resource::{
        AllocationLifetime, Backing, Batch, CpuChange, CpuWriteHistory, MappingGeneration,
        Operation, Phase, Storage, Timeline, WriteCursor,
    },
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
    assert!(matches!(
        CompletedRetirement::observe(&sealed, |batch| Ok(if batch == side {
            Phase::Submitted
        } else {
            Phase::Completed
        })),
        Err("allocation_gpu_use_pending"),
    ));
    let done = CompletedRetirement::observe(&sealed, |_| Ok(Phase::Completed)).unwrap();
    alloc.observe_completion(done).unwrap();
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
    let whole = direct(0x10000, 0x8000, 8192, 11);
    let disjoint = Batch {
        timeline: Timeline::SparseBind,
        value: 99,
    };
    alloc.retain_run(whole, batch).unwrap();
    alloc.retain_run(neighbor, disjoint).unwrap();
    let sealed = alloc.seal(clip).unwrap();
    assert_eq!(&*sealed.last_uses, &[batch]);
    assert_eq!(
        alloc.retain_runs(&[neighbor, clip], Batch { value: 7, ..batch }),
        Err("allocation_lifetime_sealed")
    );
    alloc
        .retain_run(neighbor, Batch { value: 6, ..batch })
        .unwrap();
    let alias = direct(0x20000, 0x8000, 4096, 11);
    assert_eq!(
        alloc.retain_run(alias, batch),
        Err("allocation_lifetime_sealed")
    );
    let done = CompletedRetirement::observe(&sealed, |_| Ok(Phase::Completed)).unwrap();
    alloc.observe_completion(done).unwrap();
    assert_eq!(alloc.retire(&sealed), Ok(clip.mapping()));
    assert_eq!(
        alloc.forget_retired(clip, true),
        Err("allocation_retirement_unproven")
    );
    alloc.forget_retired(clip, false).unwrap();
    assert!(alloc.seal(clip).unwrap().last_uses.is_empty());
    assert_eq!(
        &*alloc.seal(neighbor).unwrap().last_uses,
        &[disjoint, Batch { value: 6, ..batch }]
    );
}

#[test]
fn reused_shadow_footprint_keeps_both_lighting_readers_alive_until_completion() {
    let mut alloc = Allocations::default();
    let base = 0x10cf700000;
    let plane = 0x3c0000;
    let whole = direct(base, 0x0400_0000, 2 * plane, 7);
    let old_first = whole.clip(GuestRange { base, len: plane }).unwrap();
    let old_second = whole
        .clip(GuestRange {
            base: base + plane,
            len: plane,
        })
        .unwrap();
    let update = Batch {
        timeline: Timeline::Queue(56),
        value: 1,
    };
    let light_first = Batch {
        timeline: Timeline::Queue(0),
        value: 10,
    };
    let light_second = Batch {
        timeline: Timeline::Queue(0),
        value: 11,
    };
    alloc.retain_runs(&[old_first, old_second], update).unwrap();
    alloc.retain_run(old_first, light_first).unwrap();
    alloc.retain_run(old_second, light_second).unwrap();

    let seal = alloc.seal(whole).unwrap();
    assert_eq!(&*seal.last_uses, &[update, light_second]);
    assert!(matches!(
        CompletedRetirement::observe(&seal, |batch| {
            Ok(if batch == light_second {
                Phase::Recorded
            } else {
                Phase::Completed
            })
        }),
        Err("allocation_gpu_use_pending")
    ));
    let observed = CompletedRetirement::observe(&seal, |_| Ok(Phase::Completed)).unwrap();
    let refreshed = alloc.seal(Backing { watch: 1, ..whole }).unwrap();
    assert_eq!(
        alloc.observe_completion(observed),
        Err("allocation_retirement_unproven")
    );
    let observed = CompletedRetirement::observe(&refreshed, |_| Ok(Phase::Completed)).unwrap();
    alloc.observe_completion(observed).unwrap();
    assert_eq!(alloc.retire(&refreshed), Ok(whole.mapping()));
    alloc.forget_retired(refreshed.run, true).unwrap();

    // New backing has no inherited readers or contents. Its real clear and
    // resource publication are covered by the combined fixture in E and A.
    let replacement = direct(base, 0x0400_0000, 2 * plane, 8);
    assert!(alloc.seal(replacement).unwrap().last_uses.is_empty());
}

/// Keep the capture/suffix controls independent of the process-wide guest
/// map and other fixture threads. Exact event clipping is the live code.
struct History {
    run: Backing,
    floor: u64,
    changes: Vec<CpuChange>,
}

impl CpuWriteHistory for History {
    fn generation(&self) -> MappingGeneration {
        self.run.mapping()
    }

    fn capture(&self, bytes: GuestRange) -> Result<WriteCursor, &'static str> {
        let mut run = self.run.clip(bytes)?;
        run.watch = self.floor + self.changes.len() as u64;
        Ok(WriteCursor { run })
    }

    fn record(&mut self, change: CpuChange) -> Result<(), &'static str> {
        self.changes.push(change);
        Ok(())
    }

    fn since(
        &self,
        mut cursor: WriteCursor,
        visit: &mut dyn FnMut(CpuChange) -> Result<(), &'static str>,
    ) -> Result<WriteCursor, &'static str> {
        let previous = cursor.run;
        let next = self.capture(super::history::coordinates(previous).0)?;
        cursor.advance(next.run, self.floor, MappingGeneration(0))?;
        for &change in &self.changes[(previous.watch - self.floor) as usize..] {
            if let Some(change) = clip_change(previous, change)? {
                visit(change)?;
            }
        }
        Ok(cursor)
    }
}

#[test]
fn shadow_depth_freshness_preserves_each_producers_own_cpu_window() {
    // The recorded comparison requests four 1024 x 1024 D32 layers. The
    // old tail starts at +0x780000, inside layer 1, and reaches layer 3.
    let base = 0x10c97b0000;
    let layer_size = 1024 * 1024 * 4;
    let physical = 0x0200_0000;
    let run = direct(base, physical, 4 * layer_size, 9);
    let mut history = History {
        run,
        floor: 0,
        changes: Vec::new(),
    };
    let bytes = |layer| GuestRange {
        base: base + layer * layer_size,
        len: layer_size,
    };
    let capture = |history: &History| {
        std::array::from_fn::<_, 4, _>(|i| {
            capture_cpu_clip(history, run.clip(bytes(i as u64)).unwrap()).unwrap()
        })
    };

    let tail = direct(base + 0x780000, physical + 0x780000, 0x880000, 9);
    history.record(CpuChange::PossiblyWritten(tail)).unwrap();
    let produced = capture(&history);
    for (i, cursor) in produced.iter().copied().enumerate() {
        assert!(revalidate_cpu_clip(&history, cursor, bytes(i as u64)).is_ok());
    }
    history.record(CpuChange::PossiblyWritten(tail)).unwrap();
    assert!(revalidate_cpu_clip(&history, produced[0], bytes(0)).is_ok());
    for i in 1..4 {
        assert_eq!(
            revalidate_cpu_clip(&history, produced[i], bytes(i as u64)),
            Err("cpu_write_clip_changed")
        );
    }
    assert_eq!(
        revalidate_cpu_clip(&history, produced[0], bytes(1)),
        Err("resource_missing_backing")
    );
}

#[test]
fn flip_429_readback_cpu_history_requires_the_original_exact_writer_window() {
    let bytes = GuestRange {
        base: 0x10209ae000,
        len: 4,
    };
    let run = direct(bytes.base, 0x0800_0000, 64, 17);
    let mut history = History {
        run,
        floor: 0,
        changes: Vec::new(),
    };
    // Synthetic producer identity. The trace does not prove that the
    // particle-clear invocation wrote the requested dword.
    let writer = Operation {
        at: At {
            queue: 7,
            submit: 1,
            packet: 0x80,
            seq: 10,
        },
        batch: Batch {
            timeline: Timeline::Queue(7),
            value: 1,
        },
        recording: 1,
        ordinal: 0,
    };
    let readback = ReadbackTarget::capture(&history, writer, run).unwrap();
    let later = Operation {
        ordinal: 1,
        ..writer
    };
    let other = GuestRange {
        base: bytes.base + 4,
        len: 4,
    };
    history
        .record(CpuChange::Written {
            event: 1,
            run: run.clip(other).unwrap(),
        })
        .unwrap();
    assert_eq!(
        readback.before_publish(&history, writer, Phase::Submitted, bytes),
        Err("cpu_read_of_unrun_output")
    );
    assert_eq!(
        readback.before_publish(&history, later, Phase::Completed, bytes),
        Err("cpu_read_of_unrun_output")
    );
    assert!(
        readback
            .before_publish(&history, writer, Phase::Completed, bytes)
            .is_ok()
    );
    let unrelated = ReadbackTarget::capture(&history, later, run.clip(other).unwrap()).unwrap();
    assert_eq!(
        unrelated.before_publish(&history, later, Phase::Completed, bytes),
        Err("resource_missing_backing")
    );

    let alias = direct(0x20000, 0x0800_0000, 4, 17);
    history
        .record(CpuChange::Written {
            event: 2,
            run: alias,
        })
        .unwrap();
    assert_eq!(
        readback.before_publish(&history, writer, Phase::Completed, bytes),
        Err("cpu_write_clip_changed")
    );
    history.run.allocation += 1;
    assert_eq!(
        readback.before_publish(&history, writer, Phase::Completed, bytes),
        Err("cpu_write_mapping_changed")
    );
    history.run = run;
    history.floor = 1;
    history.changes.remove(0);
    assert_eq!(
        readback.before_publish(&history, writer, Phase::Completed, bytes),
        Err("cpu_write_history_expired")
    );
}
