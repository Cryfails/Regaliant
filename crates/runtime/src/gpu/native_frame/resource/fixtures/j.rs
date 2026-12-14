use crate::gpu::{
    desc::Vsharp,
    native_frame::{
        compute::{At, GuestRange},
        issue::seam::{BufRef, RangeMark, Use},
        resource::{
            Access, Backing, Batch, Content, Coverage, Dependency, Operation, Phase, Producer,
            QueueOrder, Region, Resource, ResourceVersion, Storage, Store, Timeline, VersionId,
            WriteDeclaration,
        },
        submit::{QueueFixture, Stop, pending::CpuReadbackSource, readback_fixture_source},
    },
};
use ash::vk::{self, Handle};

fn operation(queue: u32, batch: Batch, seq: u64, packet: u64) -> Operation {
    Operation { at: At { queue, submit: 1, seq, packet }, batch, recording: batch.value, ordinal: 0 }
}

fn gpu_read(op: Operation, usage: Use) -> Access {
    Access::Gpu { op, usage }
}

/// Retire effects in dependency order, and refuse cycles and missing edges.
/// Order the 720-byte descriptor copy before its queue 56 reader.
#[test]
fn queue_ordering() {
    super::super::super::submit::run_queue_ordering_fixture();
    super::super::super::submit::check_distinct_timelines();
}

/// Queue proof for the two saved gameplay command sequences. The side
/// recording models a native depth producer supplied by the image packages.
#[test]
fn gap_saved_gameplay_indirect_depth_order() {
    for (lighting, writer, indirect) in [(49_816, 49_825, 49_859), (10_715, 10_724, 10_758)] {
        let rig = QueueFixture::new();
        let slot = rig.cs();
        let spine = &rig.spine;
        let after = spine.side_split(slot).unwrap();
        let (cmd, pool) = spine.side_cmd(slot).unwrap();
        let side = spine.side_recording_batch(slot, pool, after).unwrap();
        let depth = operation(0x77, side, 3, 0);
        let game = Batch { timeline: Timeline::Queue(slot), value: spine.open_value(slot) };
        let lighting = operation(0x77, game, lighting, 0);
        let writer = operation(0x77, game, writer, 0);
        let indirect = operation(0x77, game, indirect, 0);

        // The old game batch and a depth version with no side receipt
        // cannot authorize the same lighting input.
        assert!(spine.dependency(depth, gpu_read(lighting, Use::Read)).is_err());
        let missing = Operation { batch: Batch { value: side.value + 1, ..side }, ..depth };
        assert!(spine.dependency(missing, gpu_read(lighting, Use::Read)).is_err());
        assert_eq!(spine.queue_side(slot, cmd, pool, after), Ok(side.value));
        spine.open_cmd(slot).unwrap();
        assert_eq!(spine.dependency(depth, gpu_read(lighting, Use::Read)), Ok(Dependency::Ready));
        assert_eq!(spine.dependency(lighting, gpu_read(writer, Use::Read)), Ok(Dependency::Ready));
        assert_eq!(spine.dependency(writer, gpu_read(indirect, Use::Indirect)), Ok(Dependency::Ready));
        assert!(spine.dependency(writer, gpu_read(lighting, Use::Indirect)).is_err());
    }
}

/// The arguments and the typed eligibility read must belong to the same
/// ordered writer. Expected words are conditional on the writer's input.
/// The hold contains one aggregate snapshot, so it supplies no output receipt.
#[test]
fn gap_saved_gameplay_reused_indirect_writer_order() {
    let rig = QueueFixture::new();
    let slot = rig.cs();
    let spine = &rig.spine;
    spine.open_cmd(slot).unwrap();
    let batch = Batch { timeline: Timeline::Queue(slot), value: spine.open_value(slot) };

    let first = operation(80, batch, 2324, 0x102f217ef0);
    let first_read = operation(80, batch, 3831, 0x102f21cbbc);
    let second = operation(80, batch, 5335, 0x102f221660);
    let second_read = operation(80, batch, 6839, 0x102f2262d8);
    for (writer, reader, primary_count, expected) in [
        (first, first_read, 30_u32, [1, 1, 1, 30, 1]),
        (second, second_read, 0, [1, 1, 1, 0, 1]),
    ] {
        let descriptor = Vsharp::decode(&[0x0817cf60, 0x00040010, 5, 0x00014004]);
        assert_eq!((descriptor.base, descriptor.stride, descriptor.num_records), (0x100817cf60, 4, 5));
        assert_eq!(rdna::format::gfx10(descriptor.format.into()).unwrap().name, "32_UINT");
        let count = primary_count.min(36);
        let words = [count.div_ceil(64).max(1), 1, 1, count, 1];
        assert_eq!(words[..3], expected[..3]); // packet launch
        assert_eq!(words[3], expected[3]); // typed shader load
        assert_eq!(words[4], expected[4]); // remaining producer word
        assert_eq!(spine.dependency(writer, gpu_read(reader, Use::Indirect)), Ok(Dependency::Ready));
        assert_eq!(spine.dependency(writer, gpu_read(reader, Use::Read)), Ok(Dependency::Ready));
    }
    for usage in [Use::Indirect, Use::Read] {
        assert!(spine.dependency(second, gpu_read(first_read, usage)).is_err());
    }
}

/// A later unrelated writer supplies no completion for the selected word.
/// A replacement and a remap both invalidate the cached source.
#[test]
fn wave3_cpu_visibility_j_command_destination_and_completion() {
    let rig = QueueFixture::new();
    let slot = rig.cs();
    let unrelated_slot = rig.spine.attach(80, "unrelated").unwrap();
    let spine = &rig.spine;
    spine.open_cmd(slot).unwrap();
    let batch = Batch { timeline: Timeline::Queue(slot), value: spine.open_value(slot) };
    let writer = operation(0x77, batch, 59_408, 0);
    let bytes = GuestRange { base: 0x10209ae000, len: 4 };
    let region = Region {
        resource: Resource::Buffer(BufRef { buffer: vk::Buffer::from_raw(1), offset: 16, len: 4 }),
        bytes, rect: None, z: None, samples: None,
    };
    let backing = Backing {
        allocation: 1,
        storage: Storage::Owned { bytes, offset: 16, lifetime: 1 },
        mark: RangeMark { map: 1, touched: 0, image: 0, cp: 0, copies: 0 },
        watch: 0,
    };
    let version = ResourceVersion {
        id: VersionId(1), region, backing, producer: Producer::Host { event: 1 },
        content: Content::Plain, origin: None,
    };
    let declaration = WriteDeclaration {
        op: writer, output: 0, usage: Use::Write, reach: region,
        load: Coverage::None, overwrite: Coverage::Whole,
    };
    let store = Store { region, overwrite: Coverage::Whole, content: Content::Plain, origin: None };
    // These are fabricated receipt fields for the fixture. The live
    // constructor requires A's version with B's actual RecordedWrite.
    let source = readback_fixture_source(&version, &declaration, &store, backing, bytes).unwrap();
    assert_eq!(source.dependency(source, &**spine, None), Ok(Dependency::Submit(batch)));
    assert_eq!(CpuReadbackSource::capture(&version, bytes), Err(Stop("cpu_readback_destination_unproven")));
    let short = Store { overwrite: Coverage::Bytes(GuestRange { len: 3, ..bytes }), ..store };
    assert_eq!(readback_fixture_source(&version, &declaration, &short, backing, bytes),
        Err(Stop("cpu_readback_destination_unproven")));

    spine.flush(slot).unwrap();
    spine.open_cmd(unrelated_slot).unwrap();
    let unrelated = spine.flush(unrelated_slot).unwrap();
    rig.signal_game(unrelated_slot, unrelated);
    spine.step(std::time::Instant::now());
    assert_eq!(spine.phase(Batch { timeline: Timeline::Queue(unrelated_slot), value: unrelated }),
        Ok(Phase::Completed));
    assert_eq!(source.dependency(source, &**spine, None), Ok(Dependency::Wait(batch)));
    rig.signal_game(slot, batch.value);
    assert_eq!(source.dependency(source, &**spine, None), Ok(Dependency::Wait(batch)));
    spine.step(std::time::Instant::now());
    assert_eq!(source.dependency(source, &**spine, None), Ok(Dependency::Ready));

    let replacement = ResourceVersion { id: VersionId(2), ..version.clone() };
    let next_writer = WriteDeclaration {
        op: operation(0x77, Batch { value: batch.value + 1, ..batch }, 59_409, 0),
        ..declaration
    };
    let newer = readback_fixture_source(&replacement, &next_writer, &store, backing, bytes).unwrap();
    assert_eq!(source.dependency(newer, &**spine, None), Err(Stop("cpu_readback_source_changed")));
    let moved = Backing { allocation: 2, ..backing };
    let remapped = ResourceVersion { backing: moved, ..version };
    let remapped = readback_fixture_source(&remapped, &declaration, &store, moved, bytes).unwrap();
    assert_eq!(source.dependency(remapped, &**spine, None), Err(Stop("cpu_readback_source_changed")));
}
