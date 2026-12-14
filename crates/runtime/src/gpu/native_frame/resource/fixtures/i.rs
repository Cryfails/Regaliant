use super::super::*;
use crate::gpu::native_frame::{
    bindless::{Key, Purpose, Value},
    compute::{At, GuestRange},
    issue::seam::{Arena, BufRef, RangeMark, Surface, fakes::NoImages},
    lodfeed::{ResForm, selected_feedback},
    resolve::{ComputeDestinations, ComputeGeneratedInputs, GeneratedPiece, Job, Src, comparison_binding},
    submit::{Stop, pending::ReadRefusal},
};
use ash::vk::{self, Handle};
use std::sync::Arc;

fn bytes(base: u64, len: u64) -> GuestRange {
    GuestRange { base, len }
}

fn op(slot: usize, seq: u64) -> Operation {
    Operation {
        at: At { queue: slot as u32, submit: 1, packet: 0, seq },
        batch: Batch { timeline: Timeline::Queue(slot), value: seq },
        recording: seq,
        ordinal: 0,
    }
}

struct Order(Option<(Operation, Operation)>);

impl QueueOrder for Order {
    fn phase(&self, _: Batch) -> Result<Phase, Stop> {
        Ok(Phase::Completed)
    }

    fn dependency(&self, producer: Operation, reader: Access) -> Result<Dependency, Stop> {
        let Access::Gpu { op, .. } = reader else { return Err(Stop("fixture_requires_gpu_reader")) };
        if (producer.batch.timeline == op.batch.timeline && producer.batch.value < op.batch.value)
            || self.0 == Some((producer, op))
        {
            Ok(Dependency::Ready)
        } else {
            Ok(Dependency::Wait(producer.batch))
        }
    }

    fn advance(&self, _: Batch, _: Access) -> Result<Dependency, Stop> {
        Ok(Dependency::Retry)
    }

    fn pending_word(&self, _: Access, _: GuestRange, _: ReadRefusal) -> Result<Dependency, Stop> {
        Err(Stop("fixture_no_pending_word"))
    }
}

fn produced(bytes: GuestRange, version: u64, producer: Operation) -> GeneratedPiece {
    GeneratedPiece { bytes, version: VersionId(version), producer: Some(producer), copied_from: None }
}

fn record(consumer: Operation, launch: GuestRange, length: u64, shader_reads: &[GuestRange], pieces: &[GeneratedPiece]) -> IndirectRecord {
    IndirectRecord {
        consumer, launch, record: bytes(launch.base, length), shader_reads: Arc::from(shader_reads),
        pieces: pieces.iter().map(|piece| (piece.bytes, piece.version)).collect(),
    }
}

/// The launch depends on every piece, including for real zero work.
#[test]
fn indirect_chain() {
    let launch = bytes(0x1000, 12);
    let order = Order(None);
    let missing = ComputeGeneratedInputs { order: &order, pieces: &[] };
    let reader = op(0, 4);
    assert_eq!(missing.arguments(&record(reader, launch, 12, &[], &[])), Err("indirect_args_incomplete_record"));

    let complete = [produced(launch, 3, op(0, 3))];
    let expected = record(reader, launch, 12, &[], &complete);
    let checked = ComputeGeneratedInputs { order: &order, pieces: &complete };
    assert_eq!(checked.arguments(&expected), Ok(Dependency::Ready));
    for written in [bytes(launch.base, 8), bytes(launch.base + 12, 12)] {
        let partial = [produced(written, 4, op(0, 3))];
        let inputs = ComputeGeneratedInputs { order: &order, pieces: &partial };
        assert_eq!(inputs.arguments(&record(reader, launch, 12, &[], &partial)), Err("indirect_args_incomplete_record"));
    }
    let changed = [produced(launch, 5, op(0, 3))];
    assert_eq!(ComputeGeneratedInputs { order: &order, pieces: &changed }.arguments(&expected),
        Err("indirect_args_version_changed"));
}

/// A graphics copy's complete destination receipt needs an actual edge to
/// compute. Also check stale descriptor capture and selected feedback words.
#[test]
fn descriptor_resolution() {
    let copied = bytes(0x4000, 720);
    let writer = op(0, 14);
    let reader = op(1, 512);
    let mut piece = produced(copied, 11, writer);
    piece.copied_from = Some(VersionId(10));
    let pieces = [piece];
    let inputs = ComputeGeneratedInputs { order: &Order(None), pieces: &pieces };
    assert_eq!(inputs.descriptor_copy(piece.version, copied, reader), Ok(Dependency::Wait(writer.batch)));
    let inputs = ComputeGeneratedInputs { order: &Order(Some((writer, reader))), pieces: &pieces };
    assert_eq!(inputs.descriptor_copy(piece.version, copied, reader), Ok(Dependency::Ready));
    assert_eq!(inputs.descriptor_copy(piece.version, bytes(copied.base, 724), reader), Err("descriptor_copy_receipt_missing"));
    assert_eq!(inputs.descriptor_copy(VersionId(10), copied, reader), Err("descriptor_copy_receipt_missing"));

    let mut words = [0u32; 8];
    words[3] = 2 << 12 | 6 << 16 | 9 << 28;
    words[5] = 1 << 25;
    words[6] = 65;
    let image_desc = crate::gpu::desc::Tsharp::decode(&words);
    let sampler = crate::gpu::native_pass::rres_sampler::decode_for(
        [0, 256 | (512 << 12), 1 << 26, 0], false,
        crate::gpu::native_pass::rres_sampler::SamplerCaps {
            mirror_once: true, max_lod_bias: 16.0, max_anisotropy: 1.0, anisotropy: false, non_seamless: false,
        }, Default::default(),
    ).unwrap();
    let image = TableVersion { table: 1, generation: 1, owner: writer };
    let sample = TableVersion { table: 2, generation: 2, owner: writer };
    let ticket = LookupTicket { consumer: reader, resolver: Operation { ordinal: 1, ..writer },
        generation: 1, required: 2, tables: Arc::from([image, sample]) };
    let mut result = LookupResult { ticket: ticket.clone(), validity: LookupValidity::Valid { resolved: 2 } };
    let form = ResForm { handled: true, chain: true, image_used: true };
    let feedback = |result: &LookupResult, desc: &crate::gpu::desc::Tsharp, state, version| {
        selected_feedback(&ticket, result, (image, desc), (version, state), &form, 16.0)
    };
    let counted = feedback(&result, &image_desc, &sampler, sample).unwrap();
    assert_eq!(counted.image_info, rdna::translate::lodfeed::info_word(65, 2, 5, image_desc.min_lod));
    assert_eq!(f32::from_bits(counted.sampler_info[1]), 1.0);
    assert_eq!(f32::from_bits(counted.sampler_info[2]), 2.0);
    assert_eq!(feedback(&result, &image_desc, &sampler, TableVersion { generation: 3, ..sample }),
        Err("lod_stats_ssharp_gpu_resolved"));
    let mut next_words = words;
    next_words[3] = 4 << 12 | 9 << 16 | 9 << 28;
    next_words[6] = 12;
    let next_image = crate::gpu::desc::Tsharp::decode(&next_words);
    let next_sampler = SamplerState { min_lod: 512, max_lod: 768, ..sampler };
    let next_iv = TableVersion { generation: 2, ..image };
    let next_sv = TableVersion { generation: 3, ..sample };
    let next = LookupTicket { generation: 2, tables: Arc::from([next_iv, next_sv]), ..ticket.clone() };
    let valid = LookupResult { ticket: next.clone(), validity: LookupValidity::Valid { resolved: 2 } };
    let changed = selected_feedback(&next, &valid, (next_iv, &next_image), (next_sv, &next_sampler), &form, 16.0).unwrap();
    assert_eq!(changed.image_info, rdna::translate::lodfeed::info_word(12, 4, 6, next_image.min_lod));
    assert_eq!(f32::from_bits(changed.sampler_info[1]), 2.0);
    assert_eq!(f32::from_bits(changed.sampler_info[2]), 3.0);
    let image_id = ImageId { logical: 1, incarnation: 1 };
    let mapping = [vk::ComponentSwizzle::IDENTITY; 4];
    let view = Surface { base: 0x1000, image: vk::Image::from_raw(1), view: vk::ImageView::from_raw(2),
        format: vk::Format::D32_SFLOAT, extent: vk::Extent3D { width: 1, height: 1, depth: 1 },
        aspect: vk::ImageAspectFlags::DEPTH, image_aspect: vk::ImageAspectFlags::DEPTH };
    let ordinary = Value { index: 1, dim: 0, class: 0, binding: 2, layout_ok: 1 };
    let first = SamplerPair {
        key: Key::ssharp(&[1 << 12, 0, 0, 0], false, None),
        state: SamplerState { compare_func: 1, ..sampler },
        ordinary, comparison: Comparison::Native(Value { index: 2, ..ordinary }),
        image: image_id, view, mapping,
    };
    let later = SamplerPair {
        key: Key::ssharp(&[4 << 12, 0, 0, 0], false, None),
        state: SamplerState { compare_func: 4, ..sampler },
        comparison: Comparison::Native(Value { index: 3, ..ordinary }), ..first
    };
    let selected = BindingProof::Dynamic(next.clone());
    let compare = |pair, key| comparison_binding(&selected, &valid, pair, key, image_id, view, mapping, 0);
    assert_eq!(compare(&first, first.key).unwrap().index, 2);
    assert_eq!(compare(&later, later.key).unwrap().index, 3);
    assert_eq!(compare(&first, later.key), Err("compare_sampler_view_unresolved"));
    assert_eq!(Job::sampler(vec![Src::Known(0); 4], 0, ordinary.binding).purposes, [Purpose::Sampler as u8, 0, 0]);
    result.validity = LookupValidity::Pending;
    assert_eq!(feedback(&result, &image_desc, &sampler, sample), Err("lookup_pending"));

    struct Mapping(RangeMark);

    impl Arena for Mapping {
        fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { Err("fixture_no_device") }
        fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { panic!("descriptor capture must not reread") }
        fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
        fn range_mark(&self) -> Option<RangeMark> { Some(self.0) }
        fn range_unchanged(&self, _: GuestRange, mark: RangeMark) -> Option<bool> { Some(mark == self.0) }
    }

    let mark = RangeMark { touched: 1, image: 1, cp: 1, map: 2, copies: 1 };
    let arena = Mapping(mark);
    let planner = ComputeDestinations { arena: &arena, images: &NoImages, verify_input: None, completed: None };
    let origin = Descriptor {
        program: 1,
        binding: 0,
        source: Arc::new(rdna::analysis::Resource {
            kind: rdna::analysis::ResKind::Buffer,
            dwords: Vec::new(),
            written: true, read: false, formatted: false, atomic: false, scalar: false,
            table: None, extent: None, proven_extent: None,
            proven_index: 0, proven_voffset: 0, proven_soffset: 0,
        }),
        words: Some(bytes(copied.base, 16)),
        captured: Arc::from([]),
        generation: 11,
        mark,
    };
    assert!(matches!(planner.classify(reader.at, &origin), Ok(Destination::Unbounded)));
    let stale = Descriptor { mark: RangeMark { map: 1, ..mark }, ..origin.clone() };
    assert!(matches!(planner.classify(reader.at, &stale), Err("destination_descriptor_stale")));
    let replaced = Descriptor { mark: RangeMark { copies: 0, ..mark }, ..origin };
    assert!(matches!(planner.classify(reader.at, &replaced), Err("destination_descriptor_stale")));
    let mapped = |guest, physical| Backing {
        allocation: 1, mark, watch: 1,
        storage: Storage::Direct(crate::mem::BackingRun {
            guest, writer_protected: true,
            backing: crate::mem::DirectBacking { physical, len: 16, lifetime: 1, exposure: 0 },
        }),
    };
    let destination = mapped(0x2000, 0x8000);
    assert_eq!(destination.overlaps(mapped(0x7000, 0x8000)), Ok(true));
    assert_eq!(destination.overlaps(mapped(0x8000, 0x8010)), Ok(false));
}

/// Two writes to the same record. Each launch and the shader's fourth-word
/// read must resolve to the same producer version at that occurrence.
#[test]
fn gap_gameplay_argument_reuse() {
    let buffer = bytes(0x2000, 20);
    let launch = bytes(buffer.base, 12);
    let lane_count = [bytes(buffer.base + 12, 4)];
    let first = [produced(buffer, 1, op(0, 1))];
    let second = [produced(buffer, 2, op(0, 3))];
    let use_first = record(op(0, 2), launch, 20, &lane_count, &first);
    let use_second = record(op(0, 4), launch, 20, &lane_count, &second);
    let order = Order(None);
    let before = ComputeGeneratedInputs { order: &order, pieces: &first };
    let after = ComputeGeneratedInputs { order: &order, pieces: &second };
    assert_eq!(before.arguments(&use_first), Ok(Dependency::Ready));
    assert_eq!(after.arguments(&use_second), Ok(Dependency::Ready));
    assert_eq!(after.arguments(&use_first), Err("indirect_args_version_changed"));

    let third = produced(bytes(buffer.base + 12, 4), 3, op(0, 5));
    let mixed = [GeneratedPiece { bytes: launch, ..second[0] }, third,
        GeneratedPiece { bytes: bytes(buffer.base + 16, 4), ..second[0] }];
    let inputs = ComputeGeneratedInputs { order: &order, pieces: &mixed };
    let attempt = record(op(0, 4), launch, 20, &lane_count, &mixed);
    assert_eq!(inputs.arguments(&attempt), Ok(Dependency::Wait(third.producer.unwrap().batch)));
}
