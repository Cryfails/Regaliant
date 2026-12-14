use super::super::super::{
    compute::{GuestRange, refusal},
    issue::seam::{LastWriters, LiveLatest, LiveRead, Use, hole},
    livepresent,
    present::validation,
};
use super::super::{
    Access, Backing, Batch, Dependency, Evidence, Operation, Phase, Producer, QueueOrder, Region,
    Resource, ResourceHistory, Timeline, checked_end,
};

/// Exercise the recorder and mailbox without a Vulkan device. GPU completion
/// and actual window output are checked by the external P14 checker.
#[test]
fn display() {
    livepresent::tests::display_fixture();
}

#[test]
fn three_picture_display_copy_recordings() {
    // M's recorder portion. A, B and I supply the actual history allocations
    // and versions. J and U supply the real submissions and window results.
    let copies = livepresent::tests::record_three_display_copies();
    assert!(copies[0] != copies[1] && copies[0] != copies[2] && copies[1] != copies[2]);
    for (i, copy) in copies.into_iter().enumerate() {
        let recording = i as u64 + 1;
        let batch = Batch {
            timeline: Timeline::Queue(0),
            value: recording + 10,
        };
        assert_eq!(
            copy.progress_stage(batch, recording, Phase::Submitted),
            Ok(Some("submitted"))
        );
        assert_eq!(
            copy.progress_stage(batch, recording, Phase::Completed),
            Ok(Some("completed"))
        );
        assert_eq!(
            copy.progress_stage(batch, recording, Phase::Recorded),
            Ok(None)
        );
        assert_eq!(
            copy.progress_stage(batch, recording + 1, Phase::Completed),
            Err("display_copy_recording_mismatch")
        );
        assert_eq!(
            copy.progress_stage(Batch { value: 0, ..batch }, recording, Phase::Completed),
            Err("display_copy_invalid_batch")
        );
        assert_eq!(
            copy.progress_stage(
                Batch {
                    timeline: Timeline::SparseBind,
                    ..batch
                },
                recording,
                Phase::Completed
            ),
            Err("display_copy_invalid_batch")
        );
    }
}

/// Select only an issue-time writer covering the entire request. Keep earlier, retired and incomplete candidates distinct.
#[test]
fn writer_attribution() {
    // pm12ci q64 #73157 was blocked on these exact 16 bytes. A current-flip
    // stamp was absent and the oldest stamp had been overwritten in full.
    let range = GuestRange {
        base: 0x100ec7fd00,
        len: 16,
    };
    let first = 280998;
    let newest = 288258;
    let mut index = LastWriters::default();
    index.note(range.base, range.base + range.len, first);
    let seen = LiveRead {
        range,
        known: true,
        first: Some(first),
        detail_stamp: None,
        unknown: None,
    };
    let old = index.over(range);
    assert_eq!(
        validation::attribute(&seen, Some(&old)).followed,
        Some(first)
    );

    index.note(range.base + 8, range.base + 16, newest);
    let partial = index.over(range);
    assert_eq!(partial.stamp, Some(newest));
    assert!(!partial.whole);
    index.note(range.base, range.base + 8, newest);
    let whole = index.over(range);
    let selected = validation::attribute(&seen, Some(&whole));
    assert_eq!(
        (selected.followed, selected.earlier, selected.candidate),
        (Some(newest), Some(first), false)
    );

    for receipt in [
        partial,
        LiveLatest {
            complete: false,
            ..whole
        },
        LiveLatest {
            range: GuestRange {
                base: range.base + 4,
                ..range
            },
            ..whole
        },
        LiveLatest {
            stamp: None,
            ..whole
        },
    ] {
        let selected = validation::attribute(&seen, Some(&receipt));
        assert_eq!(
            (selected.followed, selected.earlier, selected.candidate),
            (Some(first), None, false)
        );
    }
    let guess = LiveRead {
        known: false,
        unknown: Some(first),
        ..seen
    };
    assert!(validation::attribute(&guess, Some(&partial)).candidate);
    assert!(!validation::attribute(&guess, Some(&whole)).candidate);

    index.note(range.base, range.base + range.len, newest + 1);
    index.note(
        range.base + range.len,
        range.base + range.len + 4,
        newest + 2,
    );
    assert_eq!(index.over(range).stamp, Some(newest + 1));
    assert_eq!(validation::attribute(&seen, Some(&whole)), selected);
}

// Original pm10e frame 3. The scene-depth read and the 80-layer atlas are
// different inputs. The last address is the input that blocked the display draw.
struct SavedGameplay {
    commands: [u64; 6],
    display_input: u64,
}

const GAMEPLAY: [SavedGameplay; 2] = [
    SavedGameplay {
        commands: [49446, 49816, 49825, 49859, 50212, 51317],
        display_input: 0x148f40b3a0,
    },
    SavedGameplay {
        commands: [10346, 10715, 10724, 10758, 11476, 12588],
        display_input: 0x1006b0d178,
    },
];
const ATLAS: u64 = 0x10ab900000;
const SCENE_DEPTH: u64 = 0x10c7880000;
const FIRST_WRITER_INPUT: u64 = 0x100817fee0;
const INDIRECT: u64 = 0x100817fec0;
const HDR: u64 = 0x10bf900000;
const DISPLAY: u64 = 0x1017f00000;

impl SavedGameplay {
    fn original_holes(&self) -> [(&'static str, u64, u64); 6] {
        let [atlas, depth, writer, indirect, hdr, display] = self.commands;
        [
            (hole::IMAGE_CONTENTS_UNPROVEN, ATLAS, atlas),
            (hole::READ_BEFORE_WRITE, SCENE_DEPTH, depth),
            (refusal::UNRUN_WRITER_READ, FIRST_WRITER_INPUT, writer),
            (refusal::INDIRECT_ARGS_UNRUN_WRITER, INDIRECT, indirect),
            (hole::READ_BEFORE_WRITE, HDR, hdr),
            (hole::READ_BEFORE_WRITE, self.display_input, display),
        ]
    }
}

/// Check the original negative observations from both saved areas. The
/// archived reports have no current depth version even though the save has
/// image records at these addresses.
#[test]
fn gap_saved_gameplay_chain_original_missing_depth_refuses() {
    for capture in GAMEPLAY {
        for (why, address, seq) in capture.original_holes() {
            assert_eq!(
                recorded_producer(Evidence::Missing(why)),
                Err(why),
                "gfx #{seq} input {address:#x}"
            );
        }
        assert_eq!(
            gap_saved_gameplay_chain(&capture, &[], &|_| unreachable!()),
            Err("saved_gameplay_proof_unavailable")
        );
    }
}

fn recorded_producer(evidence: Evidence<'_>) -> Result<Operation, &'static str> {
    validation::source_piece(evidence)?;
    if let Evidence::Version(version) = evidence
        && let Producer::Gpu { write, .. } = &version.producer
    {
        let producer = write.declaration().op;
        if producer.batch.value != 0 {
            return Ok(producer);
        }
    }
    Err("saved_gameplay_recorded_producer_required")
}

/// Collect this at the read, while the original lookup and mappings still
/// apply. Only ResourceHistory can supply the recorded producer receipts.
pub(super) struct GameplayRead {
    consumer: Operation,
    request: Region,
    producers: Vec<Operation>,
}

impl GameplayRead {
    #[allow(dead_code)] // Integration calls this at the actual reads.
    pub(super) fn observe(
        history: &dyn ResourceHistory,
        order: &dyn QueueOrder,
        consumer: Operation,
        usage: Use,
        request: Region,
        runs: &[Backing],
    ) -> Result<Self, &'static str> {
        checked_end(request.bytes)?;
        let access = Access::Gpu {
            op: consumer,
            usage,
        };
        let mut producers = Vec::new();
        history.inspect(request, runs, access, &mut |_, evidence| {
            let producer = recorded_producer(evidence)?;
            if !matches!(order.dependency(producer, access), Ok(Dependency::Ready)) {
                return Err("saved_gameplay_producer_unordered");
            }
            if !producers.contains(&producer) {
                producers.push(producer);
            }
            Ok(())
        })?;
        if producers.is_empty() {
            return Err("saved_gameplay_recorded_producer_required");
        }
        Ok(Self {
            consumer,
            request,
            producers,
        })
    }
}

/// Integration's positive fixture entry. Supply the issue-time observations in
/// atlas, scene depth, first writer, indirect, HDR and display-copy order.
/// Run after the ordinary drain with J's observed batch phases.
fn gap_saved_gameplay_chain(
    capture: &SavedGameplay,
    reads: &[GameplayRead],
    phase: &dyn Fn(Batch) -> Option<Phase>,
) -> Result<(), &'static str> {
    let [atlas, depth, writer, indirect, hdr, display] = reads else {
        return Err("saved_gameplay_proof_unavailable");
    };
    for (read, (_, address, seq)) in reads[..5].iter().zip(capture.original_holes()) {
        if read.consumer.at.queue != u32::MAX
            || read.consumer.at.seq != seq
            || read.request.bytes.base != address
        {
            return Err("saved_gameplay_wrong_consumer");
        }
    }
    if !matches!(atlas.request.resource, Resource::Image { surface, span, .. }
        if surface.aspect == ash::vk::ImageAspectFlags::DEPTH && span.first == 0 && span.count == 80)
        || ![depth, hdr, display]
            .iter()
            .all(|read| matches!(read.request.resource, Resource::Image { .. }))
        || ![writer, indirect]
            .iter()
            .all(|read| matches!(read.request.resource, Resource::Buffer(_)))
        || indirect.request.bytes.len < 12
        || display.request.bytes.base != DISPLAY
    {
        return Err("saved_gameplay_wrong_resource");
    }
    for (read, seq) in [
        (writer, depth.consumer.at.seq),
        (indirect, writer.consumer.at.seq),
        (display, capture.commands[5]),
    ] {
        if !read
            .producers
            .iter()
            .all(|op| op.at.queue == u32::MAX && op.at.seq == seq)
        {
            return Err("saved_gameplay_wrong_producer");
        }
    }
    for read in reads {
        require_completed(read.consumer.batch, phase)?;
        for producer in &read.producers {
            require_completed(producer.batch, phase)?;
        }
    }
    Ok(())
}

#[allow(dead_code)] // Integration supplies the observed reads and completion.
pub(super) fn verify_saved_gameplay_chain(
    area: usize,
    reads: &[GameplayRead],
    order: &dyn QueueOrder,
) -> Result<(), &'static str> {
    let capture = GAMEPLAY.get(area).ok_or("saved_gameplay_unknown_area")?;
    gap_saved_gameplay_chain(capture, reads, &|batch| order.phase(batch).ok())
}

/// The two q80 reads of the original five-word record need their corresponding
/// producer for both the three launch words and the fourth eligibility word.
#[allow(dead_code)] // I and J supply the original command-time reads.
pub(super) fn verify_reused_arguments(
    first: [&GameplayRead; 2],
    second: [&GameplayRead; 2],
) -> Result<(), &'static str> {
    let base = 0x100817cf60;
    for ([launch, eligibility], consumer, writer) in [(first, 3831, 2324), (second, 6839, 5335)] {
        if launch.consumer != eligibility.consumer
            || launch.consumer.at.queue != 80
            || launch.consumer.at.seq != consumer
            || launch.request.bytes != (GuestRange { base, len: 12 })
            || eligibility.request.bytes
                != (GuestRange {
                    base: base + 12,
                    len: 4,
                })
            || launch.producers.len() != 1
            || launch.producers != eligibility.producers
            || launch.producers[0].at.queue != 80
            || launch.producers[0].at.seq != writer
        {
            return Err("saved_gameplay_wrong_argument_version");
        }
    }
    Ok(())
}

fn require_completed(
    batch: Batch,
    phase: &dyn Fn(Batch) -> Option<Phase>,
) -> Result<(), &'static str> {
    if batch.value == 0 || phase(batch) != Some(Phase::Completed) {
        return Err("saved_gameplay_batch_incomplete");
    }
    Ok(())
}

#[test]
fn cpu_visibility_keeps_incomplete_submission_refused() {
    let pending = Batch {
        timeline: Timeline::Queue(1),
        value: 7,
    };
    let unrelated = Batch {
        timeline: Timeline::Queue(2),
        ..pending
    };
    let phase = |batch| match batch {
        b if b == pending => Some(Phase::Submitted),
        b if b == unrelated => Some(Phase::Completed),
        _ => None,
    };
    assert_eq!(
        require_completed(pending, &phase),
        Err("saved_gameplay_batch_incomplete")
    );
    assert_eq!(require_completed(unrelated, &phase), Ok(()));
}
