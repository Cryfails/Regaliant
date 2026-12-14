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
    let mut block = [0xdead_beef; 12];
    super::super::super::lodfeed::write_selected_feedback(&mut block, 1, 5, counted).unwrap();
    assert_eq!(block[1], counted.image_info);
    assert_eq!(&block[5..9], &counted.sampler_info);
    super::super::super::lodfeed::write_selected_feedback(&mut block, 1, 5, changed).unwrap();
    assert_eq!(block[1], changed.image_info);
    assert_eq!(&block[5..9], &changed.sampler_info);
    assert_eq!(block[9], 0xdead_beef);
    let before = block;
    assert!(super::super::super::lodfeed::write_selected_feedback(&mut block, 6, 5, changed).is_err());
    assert_eq!(block, before);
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

fn analyse_words(words: &[u32], rsrc2: u32, local: [u32; 3]) -> (Vec<rdna::Inst>, rdna::analysis::Plan) {
    let code = rdna::decode_native_program(words).unwrap();
    let plan = rdna::analysis::analyze_native(&code, ((rsrc2 >> 1) & 31) as u16, 0,
        &rdna::analysis::Seeds::of_launch(local, rsrc2));
    assert!(plan.errors.is_empty(), "{:?}", plan.errors);
    (code, plan)
}

/// Exercise the saved dimensions and all three media counts. When the
/// executable capture is supplied, run the same checks on its entire
/// control flow, including the loop before the complementary stores.
#[test]
fn fog_volume_and_counter_reset() {
    use crate::gpu::native_frame::{compute::dispatch_seal, storeproof};
    // Minimal program with a two-dimensional grid plus a workgroup Z,
    // an XYZ bounds mask, and two stores partitioned by a vector compare.
    let minimal = [
        0xbfa00003, 0xd7460001, 0x04050603, 0xd7460000, 0x04010602,
        0xf4040180, 0xfa000008, 0xbf8cc07f, 0xf4040003, 0xfa0000b4,
        0xf4001a83, 0xfa0000bc, 0xbf8cc07f, 0xbf096a04, 0x7d860201,
        0x7d8600f9, 0x06868000, 0x8582807e, 0x88ea026a, 0x8dea6a00, 0xbefe046a, 0xbf88000e,
        0xf4100203, 0xfa000100, 0x7e040204, 0xbeea047e, 0x7e1c030f,
        0x7da21e12, 0xbf880003, 0x7e0602c1, 0xf0200110, 0x00020300,
        0x8afe7e6a, 0xbf880002, 0xf0200110, 0x00020e00, 0xbf810000,
    ];
    let captured: Vec<_> = std::env::var_os("RPERF_I_FOG_EXECUTABLE").map(|path| {
        let data = std::fs::read(path).unwrap();
        assert_eq!(data.len(), 2488);
        data.chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect()
    }).into_iter().collect();
    let local = [8, 8, 1];
    let rsrc2 = 0xb84;
    for words in std::iter::once(&minimal[..]).chain(captured.iter().map(Vec::as_slice)) {
        let (code, mut plan) = analyse_words(words, rsrc2, local);
        let proof = storeproof::prove_bounded_volume(&code, &plan, rsrc2).expect("both 3D stores cover the grid");
        for count in [0, 175, 20] {
            let mut block = vec![0; rdna::translate::sgpr_data_dwords(&plan) as usize];
            for (load, slot) in plan.loads.iter().zip(rdna::translate::load_offsets(&plan)) {
                let slot = slot as usize;
                match load.offset {
                    0xb0 => block[slot] = count,
                    0xb4 => { block[slot] = 40; block[slot + 1] = 23; }
                    0xbc => block[slot] = 9,
                    _ => {}
                }
            }
            for _ in 0..4 {
                assert!(proof.covers(&block, [5, 3, 9], local, [40, 23, 9]));
            }
            assert!(!proof.covers(&block, [5, 3, 8], local, [40, 23, 9]));
            assert!(!proof.covers(&block, [5, 3, 9], local, [40, 24, 9]));
        }
        let mut missing = code.clone();
        let second = missing.iter_mut().filter(|i| i.name() == Some("image_store")).nth(1).unwrap();
        let nop = rdna::decode(&[0xbf800000], 0).unwrap();
        *second = rdna::Inst { pc: second.pc, ..nop };
        assert!(storeproof::prove_bounded_volume(&missing, &plan, rsrc2).is_none());
        plan.resources[proof.resource].read = true;
        assert!(storeproof::prove_bounded_volume(&code, &plan, rsrc2).is_none());
    }

    let (clear, plan) = analyse_words(&[0x7e000280, 0xe0700000, 0x80000000, 0xbf810000], 8, [1; 3]);
    assert_eq!(dispatch_seal::immediate_dword(&clear, &plan), Some((0, 0)));
    let (clear, plan) = analyse_words(&[0x7e000280, 0xe0700004, 0x80000000, 0xbf810000], 8, [1; 3]);
    assert_eq!(dispatch_seal::immediate_dword(&clear, &plan), None);
}

/// Read only captured commands and memory. Frame fixtures do not run a replay.
#[test]
#[ignore = "requires the three local four-frame captures"]
fn joined_fog_volume_saved_launches() {
    use crate::gpu::native_frame::{
        compute::{REG_NUM_THREAD_X, REG_PGM_LO, REG_RSRC2, REG_START_X, REG_USER_DATA, dispatch_seal, overwrite},
        file_host::Save, images::{ImageCensusOnly, NativeImages}, savefmt::BLOCK, storeproof, trace,
    };
    use crate::hle::libs::agc_cmd::op::{DISPATCH_DIRECT, LOAD_SH_REG_INDEX, SET_SH_REG};
    use std::{collections::BTreeMap, path::PathBuf};

    let saves = PathBuf::from(std::env::var_os("RPERF_JOINED_SAVES").expect("path to the capture directory"));
    let fog_word = 0x10089281;
    let reset_word = 0x100ef7f5;
    let ambient_word = 0x10089261;
    let histogram_word = 0x100889bd;
    for (name, media) in [("title-0e11cdec", 0), ("1-1-v1-0e11cdec", 175), ("4-2-v6-0e11cdec", 20)] {
        let dir = saves.join(name);
        let save = Save::open(&dir).unwrap();
        let mut histogram_inputs_available = 0;
        for frame in 0..4 {
            let blocks = save.frame_blocks(frame).unwrap();
            let captured = |address: u64, len: usize| {
                let base = address & !(BLOCK - 1);
                let offset = (address - base) as usize;
                let block = save.raw_block(*blocks.get(&base)?).unwrap();
                block.get(offset..offset + len).map(<[u8]>::to_vec)
            };
            let read = |address, len| captured(address, len)
                .unwrap_or_else(|| panic!("{name} frame {frame}: missing capture at {address:#x}+{len:#x}"));
            let words = |bytes: &[u8]| bytes.chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect::<Vec<_>>();
            let records = trace::parse(&std::fs::read(dir.join(format!("cmd-{frame}.nftrace"))).unwrap()).unwrap();
            let seeds = save.regs(frame).unwrap().unwrap();
            let mut starts: BTreeMap<_, _> = seeds.iter().filter_map(|(queue, seed)| {
                let first = REG_START_X as usize;
                Some((*queue, <[u32; 3]>::try_from(seed.sh.get(first..first + 3)?).ok()?))
            }).collect();
            let mut launches = Vec::new();
            let mut ambient = None;
            let mut histogram = None;
            for record in records.iter().filter(|record| record.kind != trace::KIND_SUBMISSION_START) {
                let mut sh = BTreeMap::new();
                let mut packets = record.words.as_slice();
                while let Some((&header, tail)) = packets.split_first() {
                    if header >> 30 == 2 {
                        packets = tail;
                        continue;
                    }
                    if header >> 30 != 3 { break; }
                    let count = ((header >> 16) & 0x3fff) as usize + 1;
                    let Some((body, next)) = tail.split_at_checked(count) else { break };
                    let opcode = (header >> 8) & 0xff;
                    if opcode == SET_SH_REG && let Some((&first, values)) = body.split_first() {
                        for (delta, &value) in values.iter().enumerate() {
                            let register = first + delta as u32;
                            sh.insert(register, value);
                            if (REG_START_X..REG_START_X + 3).contains(&register)
                                && let Some(start) = starts.get_mut(&record.queue)
                            {
                                start[(register - REG_START_X) as usize] = value;
                            }
                        }
                    } else if opcode == LOAD_SH_REG_INDEX && record.queue == u32::MAX
                        && let [low, high, count] = body
                    {
                        let addr = u64::from(*low) | (u64::from(*high) << 32);
                        let len = u64::from(*count) * 8;
                        let base = addr & !(BLOCK - 1);
                        if addr % 8 == 0 && addr - base + len <= BLOCK
                            && let Some(&hash) = blocks.get(&base)
                        {
                            let table = save.raw_block(hash).unwrap();
                            let start = (addr - base) as usize;
                            if let Some(data) = table.get(start..start + len as usize) {
                                for pair in data.chunks_exact(8) {
                                    let register = u32::from_le_bytes(pair[..4].try_into().unwrap());
                                    let value = u32::from_le_bytes(pair[4..].try_into().unwrap());
                                    sh.insert(register, value);
                                    if (REG_START_X..REG_START_X + 3).contains(&register)
                                        && let Some(start) = starts.get_mut(&record.queue)
                                    {
                                        start[(register - REG_START_X) as usize] = value;
                                    }
                                }
                            }
                        }
                    } else if opcode == DISPATCH_DIRECT && let Ok(args) = <[u32; 4]>::try_from(body) {
                        let start = starts.get(&record.queue).copied();
                        match sh.get(&REG_PGM_LO) {
                            Some(&word) if word == reset_word || word == fog_word => {
                                launches.push((record.queue, record.base, sh.clone(), args, start));
                            }
                            Some(&word) if word == ambient_word => {
                                assert!(ambient.replace((sh.clone(), args, start)).is_none());
                            }
                            Some(&word) if word == histogram_word => {
                                assert!(histogram.replace((sh.clone(), args, start)).is_none());
                            }
                            _ => {}
                        }
                    }
                    packets = next;
                }
            }
            let [(reset_queue, reset_ib, reset, reset_args, reset_start), (fog_queue, fog_ib, fog, fog_args, fog_start)] = launches.as_slice() else {
                panic!("{name} frame {frame} must contain the reset and the fog launch");
            };
            assert_eq!((reset_queue, reset_ib), (fog_queue, fog_ib));
            assert_eq!(reset[&REG_PGM_LO], reset_word);
            assert_eq!(fog[&REG_PGM_LO], fog_word);
            assert_eq!(reset_args, &[1, 1, 1, 0x41]);
            assert_eq!(fog_args, &[5, 3, 9, 0x41]);
            assert_eq!(reset_start, &Some([0; 3]));
            assert_eq!(fog_start, &Some([0; 3]));
            let threads = |regs: &BTreeMap<u32, u32>| std::array::from_fn(|axis| regs[&(REG_NUM_THREAD_X + axis as u32)]);
            let (ambient, [x, y, z, initiator], start) = ambient.expect("captured ambient shadow initializer");
            assert_eq!(initiator, 0x41);
            let local = threads(&ambient);
            let ambient_code = words(&read(u64::from(ambient_word) << 8, 0x6d8));
            let (code, plan) = analyse_words(&ambient_code, ambient[&REG_RSRC2], local);
            let &(out, None) = plan.inst_res.get(&0x6cc).expect("captured ambient store binding") else {
                panic!("the initializer must bind its output directly");
            };
            assert!(!plan.resources[out].read);
            let shape = storeproof::prove(&code, &plan, out, ambient[&REG_RSRC2]).unwrap();
            let whole = overwrite::whole_groups(start.unwrap(), false, true);
            let rects = |groups| storeproof::dispatch_rects(&shape, &[], groups, local, whole, (0, 1))
                .into_iter().map(|(_, _, rect)| rect);
            assert!(storeproof::rects_cover(rects([x, y, z]), 1920, 1080));
            assert!(!storeproof::rects_cover(rects([x, y - 1, z]), 1920, 1080));

            let (histogram, [x, y, z, initiator], start) = histogram.expect("captured histogram initializer");
            assert_eq!(initiator, 0x41);
            let local = threads(&histogram);
            let histogram_code = words(&read(u64::from(histogram_word) << 8, 0x1ac));
            let (code, plan) = analyse_words(&histogram_code, histogram[&REG_RSRC2], local);
            let &(out, None) = plan.inst_res.get(&0x1a0).expect("captured histogram store binding") else {
                panic!("the histogram initializer must bind its output directly");
            };
            let user_table = u64::from(histogram[&REG_USER_DATA]) | (u64::from(histogram[&(REG_USER_DATA + 1)]) << 32);
            let histogram_input = (|| {
                let constants = u64::from_le_bytes(captured(user_table, 8)?.try_into().ok()?);
                let descriptor = words(&captured(constants.checked_add(0xa0)?, 16)?);
                let address_words = words(&captured(constants.checked_add(0x10)?, 8)?);
                Some((crate::gpu::desc::Vsharp::decode_bound(&descriptor), address_words))
            })();
            if let Some((descriptor, address_words)) = histogram_input {
                histogram_inputs_available += 1;
                let mut block = vec![u32::MAX; rdna::translate::sgpr_data_dwords(&plan) as usize];
                let slot = rdna::translate::load_offsets(&plan)[plan.inst_load[&0x164]] as usize;
                block[slot..slot + 2].copy_from_slice(&address_words);
                let writes = storeproof::buffer_accesses(&code, &plan, histogram[&REG_RSRC2]);
                let whole = overwrite::whole_groups(start.unwrap(), false, true);
                let initializes = |block: &[u32], groups, wave64| writes[out].group_grids.iter().any(|grid| {
                    grid.initializes(descriptor, descriptor.extent(), block, groups, local, wave64, whole)
                });
                assert!(initializes(&block, [x, y, z], true),
                    "{name} frame {frame}: {} group stores, launch {:?}, local {local:?}, {descriptor:?}",
                    writes[out].group_grids.len(), [x, y, z]);
                assert!(!initializes(&[], [x, y, z], true));
                assert!(!initializes(&block, [x, y - 1, z], true));
                assert!(!initializes(&block, [x, y, z], false));
                block[slot + 1] += 1;
                assert!(!initializes(&block, [x, y, z], true));
            }

            let reset_code = words(&read(u64::from(reset_word) << 8, 16));
            let (code, reset_plan) = analyse_words(&reset_code, reset[&REG_RSRC2], threads(reset));
            assert_eq!(dispatch_seal::immediate_dword(&code, &reset_plan), Some((0, 0)));

            let program = words(&read(u64::from(fog_word) << 8, 2488));
            let (code, plan) = analyse_words(&program, fog[&REG_RSRC2], threads(fog));
            let proof = storeproof::prove_bounded_volume(&code, &plan, fog[&REG_RSRC2]).unwrap();
            let userdata = [fog[&REG_USER_DATA], fog[&(REG_USER_DATA + 1)]];
            let root = u64::from(userdata[0]) | (u64::from(userdata[1]) << 32);
            let constants = u64::from_le_bytes(read(root + 8, 8).try_into().unwrap());
            let size = words(&read(constants + 0xb0, 16));
            assert_eq!(size, [media, 40, 23, 9]);
            let mut block = vec![0; rdna::translate::sgpr_data_dwords(&plan) as usize];
            for (load, slot) in plan.loads.iter().zip(rdna::translate::load_offsets(&plan)) {
                let slot = slot as usize;
                match load.offset {
                    0xb0 => block[slot] = size[0],
                    0xb4 => block[slot..slot + 2].copy_from_slice(&size[1..3]),
                    0xbc => block[slot] = size[3],
                    _ => {}
                }
            }
            let descriptor: [u32; 8] = words(&read(root - 0x50, 32)).try_into().unwrap();
            let launch = overwrite::Launch { user: &userdata, groups: [fog_args[0], fog_args[1], fog_args[2]],
                local: threads(fog), whole_groups: overwrite::whole_groups(fog_start.unwrap(), false, true) };
            let cell = overwrite::VolumeCell::prove(&proof, &plan.resources[proof.resource], proof.resource,
                &descriptor, &launch, &block).expect("captured launch must arm every slice");
            let mut short = launch;
            short.groups[2] -= 1;
            assert!(overwrite::VolumeCell::prove(&proof, &plan.resources[proof.resource], proof.resource,
                &descriptor, &short, &block).is_none());
            let full = cell.rectangles();
            let mut uncovered = full.clone();
            uncovered[7].1.3 -= 1;
            NativeImages::<ImageCensusOnly>::package_c_volume_refill(full.clone(), full[..8].to_vec(), uncovered);
        }
        // The other snapshots do not retain the histogram's command-time
        // constant tables. They still exercise both image coverage proofs.
        let expected = match name {
            "title-0e11cdec" => 4,
            "1-1-v1-0e11cdec" => 0,
            "4-2-v6-0e11cdec" => 3,
            _ => unreachable!(),
        };
        assert_eq!(histogram_inputs_available, expected);
    }
}

#[test]
fn conditional_comparison_reach() {
    use crate::gpu::native_frame::compute::dispatch_seal;
    // The window reads a 2D image, skips the gather for a zero scene
    // value, then restores EXEC. The comparison and sampler are resource
    // operands inside the skipped branch.
    let simple = [
        0xd7460010, 0x04010602, 0xd7460011, 0x04050603,
        0xf0000108, 0x00010210, 0xbf8c3f70, 0x7c3a0480, 0xbf880003,
        0xf17c012a, 0x00400c1d, 0x18050406, 0xbefe04c1, 0xbf810000,
    ];
    // Pin the control-flow shape with the decoded instructions when the
    // full saved executable is supplied by the capture check.
    if let Some(path) = std::env::var_os("RPERF_I_SHADOW_EXECUTABLE") {
        let code: Vec<_> = std::fs::read(path).unwrap().chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect();
        let (insts, mut plan) = analyse_words(&code, 0x984, [8, 8, 1]);
        let compare = insts.iter().find(|i| i.name().is_some_and(|n| n.starts_with("image_gather4_c"))).unwrap();
        let &(image, Some(sampler)) = plan.inst_res.get(&compare.pc).unwrap() else { panic!("comparison pair"); };
        let guard = dispatch_seal::nonzero_comparison(&insts, &plan, 0x984, (image, sampler)).unwrap();
        assert_eq!(guard.local, [8, 8, 1]);
        assert!(guard.source < image);
        let last = insts.last().unwrap().pc;
        plan.inst_res.insert(last, (image, Some(sampler)));
        assert!(dispatch_seal::nonzero_comparison(&insts, &plan, 0x984, (image, sampler)).is_none());
    } else {
        // Without the capture there is no positive preparation evidence.
        // A comparison pair with no instruction mapping must refuse.
        let plan = rdna::analysis::Plan::default();
        let insts = rdna::decode_native_program(&simple).unwrap();
        assert!(dispatch_seal::nonzero_comparison(&insts, &plan, 0x984, (1, 2)).is_none());
    }
}

/// Lighting writes HDR, half-size lighting and the mask independently.
/// A later pass can sample all mips only when each producing view exists.
#[test]
fn lighting_output_views() {
    use crate::gpu::native_frame::compute::{Bound, dispatch_seal};
    let surface = |id| Surface {
        base: id * 0x10000, image: vk::Image::from_raw(id), view: vk::ImageView::from_raw(id + 32),
        format: vk::Format::R8_UINT, extent: vk::Extent3D { width: 64, height: 32, depth: 1 },
        aspect: vk::ImageAspectFlags::COLOR, image_aspect: vk::ImageAspectFlags::COLOR,
    };
    let words = |levels: u32| [0, 0, 0, (9u32 << 28) | (levels << 16), 0, 0, 0, 0];
    let outputs = [1, 2, 3].map(|id| Bound::Image {
        res: id as usize, binding: id as u32, surface: surface(id), written: true, words: words(0), runtime_word: None,
    });
    let mut seen = Vec::new();
    dispatch_seal::image_outputs(&outputs, |res, image, mip, _, _| {
        seen.push((res, image.image.as_raw(), mip));
        Ok(())
    }).unwrap();
    assert_eq!(seen, [(1, 1, 0), (2, 2, 0), (3, 3, 0)]);
    for count in [4, 6] {
        let mut levels: Vec<_> = (0..count).collect();
        levels.push(count);
        let pyramid = Bound::Mips { res: 2, binding: 2, words: words(count - 1), levels,
            surfaces: (0..count).map(|_| surface(2)).collect() };
        let mut mips = Vec::new();
        dispatch_seal::image_outputs(&[pyramid], |_, _, mip, _, _| { mips.push(mip); Ok(()) }).unwrap();
        assert_eq!(mips, (0..count).collect::<Vec<_>>());
    }
}

/// A completed producer refers to the device placement captured at issue
/// even if a later command uses the same guest address with new backing.
#[test]
fn dispatch_cpu_destination_clip() {
    let range = bytes(0x7000, 20);
    let dst = BufRef { buffer: vk::Buffer::from_raw(1), offset: 0x18, len: 20 };
    let changed = BufRef { buffer: vk::Buffer::from_raw(2), offset: 0, len: 20 };
    let cpu_word = bytes(0x700c, 4);
    let clip = crate::gpu::native_frame::ranges::command_buffer_clip;
    assert_eq!(clip(range, dst, cpu_word), Some(BufRef { offset: 0x24, len: 4, ..dst }));
    assert_ne!(clip(range, dst, cpu_word), clip(range, changed, cpu_word));
    assert_eq!(clip(range, dst, bytes(0x7012, 4)), None);
}
