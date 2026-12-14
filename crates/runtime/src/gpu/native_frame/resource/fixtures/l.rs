use crate::{
    gpu::native_frame::{
        Reader, SparseHost,
        compute::GuestRange,
        reader::{CommandCtx, CommandHook, DrawInput, GraphicsSelection, GraphicsStage, IndirectDraw,
            IndirectDrawInput, IndirectStartInstance, PacketOccurrence, ShaderRegistration},
        regs::{SH_BASE, Space},
    },
    hle::libs::{agc::shader, agc_cmd::{INDIRECT_GS_USER_DATA_0, INDIRECT_START_INSTANCE_NO_REGISTER, op}},
};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

type Requests = Arc<Mutex<Vec<Result<IndirectDraw, &'static str>>>>;

struct Recorder(Requests);

impl CommandHook for Recorder {
    fn command(&mut self, input: &CommandCtx<'_>) {
        assert!(!matches!(input.opcode,
            op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI
        ), "indirect work also reached the packet callback");
    }

    fn indirect_draw(&mut self, input: IndirectDrawInput<'_>) {
        self.0.lock().unwrap().push(input.decode());
    }
}

fn packet<const N: usize>(op: u32, args: [u32; N]) -> impl Iterator<Item = u32> {
    let header = 3 << 30 | (N as u32 - 1) << 16 | op << 8;
    [header].into_iter().chain(args)
}

#[test]
fn typed_operation() {
    const ROOT: u64 = 0x1000;
    const DRAW: u64 = 0x2000;
    const PRODUCER: u64 = 0x3000;
    let host = Arc::new(SparseHost::new());
    let requests = Requests::default();
    let mut reader = Reader::new("typed-operation", 0, false, host.clone(), Default::default());
    reader.hook = Some(Box::new(Recorder(requests.clone())));
    let draw: Vec<_> = packet(op::DRAW_INDEX_INDIRECT, [40, 0x1234, 0x5678, 0]).collect();
    let call_draw = || packet(op::INDIRECT_BUFFER, [DRAW as u32, 0, draw.len() as u32]);
    let producer = |address| packet(op::SET_BASE, [1, address, 0]).collect::<Vec<_>>();
    let call_producer = || packet(op::INDIRECT_BUFFER, [PRODUCER as u32, 0, 4]);
    let root: Vec<_> = call_draw()
        .chain(call_producer())
        .chain(call_draw())
        .chain(call_producer())
        .chain(call_draw())
        .collect();
    host.put(DRAW, &draw);
    host.put(ROOT, &root);
    host.put(PRODUCER, &producer(0x8000));
    reader.run_submission(&[(ROOT, root.len() as u32)]);

    let mut recorded = requests.lock().unwrap();
    assert_eq!(recorded.len(), 3);
    assert_eq!(recorded[0].as_ref().unwrap_err(), &"argument_base_producer_unseen");
    let first = recorded[1].as_ref().unwrap();
    let second = recorded[2].as_ref().unwrap();
    assert_eq!(first.occurrence.bytes, GuestRange { base: DRAW, len: 20 });
    assert_eq!(first.occurrence.buffer, first.occurrence.bytes);
    assert_eq!(first.base.source.bytes, GuestRange { base: PRODUCER, len: 16 });
    assert_eq!(first.base.source.buffer, first.base.source.bytes);
    assert_eq!(first.occurrence.at.queue, 0);
    assert_eq!(first.offset, 40);
    assert_eq!(first.arguments, Some(GuestRange { base: 0x8028, len: 20 }));
    assert_eq!((first.base_vertex_location, first.start_instance_location), (0x1234, 0x5678));
    assert_eq!(first.occurrence.bytes, second.occurrence.bytes);
    assert!(first.base.source.at.seq < first.occurrence.at.seq);
    assert!(first.occurrence.at.seq < second.base.source.at.seq);
    assert!(second.base.source.at.seq < second.occurrence.at.seq);
    assert_eq!(first.base.source.bytes, second.base.source.bytes);
    assert_eq!(first.arguments, second.arguments);

    recorded.clear();
    drop(recorded);
    let root: Vec<_> = packet(op::SET_BASE, [1, 0x9000, 0])
        .chain(packet(op::INDEX_BASE, [0xA000, 0]))
        .chain(packet(op::INDEX_BUFFER_SIZE, [64]))
        .chain(call_draw())
        .chain(packet(op::DRAW_INDEX_INDIRECT_MULTI, [80, 0, 0, 1 << 30, 3, 0xB000, 0, 32, 0]))
        .chain(packet(op::DRAW_INDIRECT, [128, 0, 0, 2]))
        .chain(packet(op::SET_BASE, [3, 0x9000, 0]))
        .chain(call_draw())
        .collect();
    host.put(ROOT, &root);
    reader.run_submission(&[(ROOT, root.len() as u32)]);
    assert!(reader.stops.is_empty(), "{:?}", reader.stops);
    let recorded = requests.lock().unwrap();
    assert_eq!(recorded.len(), 4);
    let single = recorded[0].as_ref().unwrap();
    assert_eq!(single.arguments.unwrap().base, 0x9028);
    assert_eq!(single.base.source.at.submit, 2);
    let index = single.index.as_ref().unwrap();
    assert_eq!((index.base, index.count), (0xA000, 64));
    let multi = recorded[1].as_ref().unwrap();
    assert_eq!((multi.draw_count, multi.stride), (3, 32));
    assert_eq!(multi.count_word, Some(GuestRange { base: 0xB000, len: 4 }));
    assert_eq!(multi.arguments, Some(GuestRange { base: 0x9050, len: 84 }));
    let nonindexed = recorded[2].as_ref().unwrap();
    assert!(nonindexed.index.is_none());
    assert_eq!(nonindexed.arguments, Some(GuestRange { base: 0x9080, len: 16 }));
    assert_eq!(recorded[3].as_ref().unwrap_err(), &"set_base_unknown");
}

const PS_IN_CONTROL: u32 = 0x1b6;
const PS_INPUT_CNTL_0: u32 = 0x191;

#[derive(Debug)]
struct ReachedDraw {
    issue: PacketOccurrence,
    vertex: Option<GraphicsSelection>,
    pixel: Option<GraphicsSelection>,
    interpolation: [u32; 3],
}

#[derive(Default)]
struct GraphicsLog {
    registrations: BTreeMap<u64, u64>,
    draws: Vec<ReachedDraw>,
    indirect: Vec<IndirectDraw>,
}

struct GraphicsRecorder(Arc<Mutex<GraphicsLog>>);

impl CommandHook for GraphicsRecorder {
    fn command(&mut self, _: &CommandCtx<'_>) {
        panic!("draw also reached the packet callback");
    }

    fn tracks_graphics_registrations(&self) -> bool { true }

    fn graphics_registration(&self, program: u64) -> Option<u64> {
        self.0.lock().unwrap().registrations.get(&program).copied()
    }

    fn draw_issue(&mut self, input: DrawInput<'_>) {
        let regs = input.context.regs;
        self.0.lock().unwrap().draws.push(ReachedDraw {
            issue: input.occurrence,
            vertex: input.stage(GraphicsStage::Vertex),
            pixel: input.stage(GraphicsStage::Pixel),
            interpolation: [PS_IN_CONTROL, PS_INPUT_CNTL_0, PS_INPUT_CNTL_0 + 1].map(|i| regs.get(Space::Ctx, i)),
        });
    }

    fn indirect_draw(&mut self, input: IndirectDrawInput<'_>) {
        self.0.lock().unwrap().indirect.push(input.decode().unwrap());
    }
}

fn program_words(program: u64) -> [u32; 2] {
    [(program >> 8) as u32, (program >> 40) as u32]
}

fn set_program(kind: u8, program: u64) -> impl Iterator<Item = u32> {
    let [lo, hi] = program_words(program);
    packet(op::SET_SH_REG, [shader::program_register(kind).unwrap(), lo, hi])
}

#[test]
fn skybox_ordered_registrations() {
    // Addresses are fixture inputs. Hashes label the real pairs from Astra's trace.
    const WRONG_VS: u64 = 0x10_0000_2000;
    const PACKAGED_VS: u64 = 0x10_0000_3000;
    const SKYBOX_PS: u64 = 0x10_0000_4000;
    const OTHER_PS: u64 = 0x10_0000_5000;
    const DRAW: u64 = 0x8000;
    const PAIRS: u64 = 0x9000;
    const ROOT: u64 = 0xa000;
    const UNREADABLE_PAIRS: u32 = 0xb000;
    let hashes = BTreeMap::from([
        (WRONG_VS, 0xba6551e32f0d7b49_u64), (PACKAGED_VS, 0xfeadde516e0d3696),
        (SKYBOX_PS, 0x5cdd2f7014408db9), (OTHER_PS, 0x45295a6ac80f2c33),
    ]);
    let log = Arc::new(Mutex::new(GraphicsLog::default()));
    log.lock().unwrap().registrations = BTreeMap::from([(WRONG_VS, 1), (PACKAGED_VS, 2), (SKYBOX_PS, 3), (OTHER_PS, 4)]);
    let host = Arc::new(SparseHost::new());
    host.set_limits(u64::MAX, u64::from(UNREADABLE_PAIRS));
    let mut reader = Reader::new("skybox", 0, false, host.clone(), Default::default());
    reader.hook = Some(Box::new(GraphicsRecorder(log.clone())));
    let call = || packet(op::INDIRECT_BUFFER, [DRAW as u32, 0, 3]);
    let vs = shader::program_register(2).unwrap();
    let [old_lo, _] = program_words(WRONG_VS);
    let [new_lo, new_hi] = program_words(PACKAGED_VS);
    host.put(PAIRS, &[vs, old_lo, vs + 1, new_hi, vs, new_lo]);
    host.put(DRAW, &packet(op::DRAW_INDEX_AUTO, [3, 2]).collect::<Vec<_>>());
    let root: Vec<_> = set_program(2, WRONG_VS)
        .chain(set_program(1, SKYBOX_PS))
        .chain(packet(op::SET_CONTEXT_REG, [PS_IN_CONTROL, 2]))
        .chain(packet(op::SET_CONTEXT_REG, [PS_INPUT_CNTL_0, 0, 1]))
        .chain(call())
        .chain(packet(op::LOAD_SH_REG_INDEX, [PAIRS as u32, 0, 3]))
        .chain(call())
        .chain(set_program(2, WRONG_VS))
        .chain(set_program(1, OTHER_PS))
        .chain(packet(op::SET_CONTEXT_REG, [PS_IN_CONTROL, 0]))
        .chain(call())
        .chain(packet(op::LOAD_SH_REG_INDEX, [UNREADABLE_PAIRS, 0, 1]))
        .chain(call())
        .collect();
    host.put(ROOT, &root);
    reader.run_submission(&[(ROOT, root.len() as u32)]);
    {
        let log = log.lock().unwrap();
        assert_eq!(log.draws.len(), 4);
        for (draw, expected) in log.draws.iter().zip([
            (0xba6551e32f0d7b49, 0x5cdd2f7014408db9),
            (0xfeadde516e0d3696, 0x5cdd2f7014408db9),
            (0xba6551e32f0d7b49, 0x45295a6ac80f2c33),
        ]) {
            let (vertex, pixel) = (draw.vertex.unwrap(), draw.pixel.unwrap());
            assert_eq!((hashes[&vertex.program], hashes[&pixel.program]), expected);
            for selection in [vertex, pixel] {
                assert_eq!(selection.setter.buffer.base, ROOT);
                assert!(selection.setter.at.seq < draw.issue.at.seq);
            }
            assert_eq!(draw.issue.bytes, GuestRange { base: DRAW, len: 12 });
        }
        assert_eq!(log.draws[0].interpolation, [2, 0, 1]);
        assert_eq!(log.draws[1].interpolation, [2, 0, 1]);
        assert_eq!(log.draws[2].interpolation[0], 0);
        assert!(log.draws[0].issue.at.seq < log.draws[1].vertex.unwrap().setter.at.seq);
        assert!(log.draws[3].vertex.is_none() && log.draws[3].pixel.is_none());
    }

    // The program address is reused. Until a new setter is reached it cannot
    // supply the captured registration, even though the register words match.
    let words: Vec<_> = set_program(2, WRONG_VS).chain(call()).collect();
    host.put(ROOT, &words);
    reader.run_submission(&[(ROOT, words.len() as u32)]);
    let replacement = ShaderRegistration { address: WRONG_VS, number: 5 };
    log.lock().unwrap().registrations.insert(replacement.address, replacement.number);
    let words: Vec<_> = call()
        .chain(packet(op::WRITE_DATA, [0, SH_BASE / 4 + vs, 0, old_lo]))
        .chain(call())
        .collect();
    host.put(ROOT, &words);
    reader.run_submission(&[(ROOT, words.len() as u32)]);
    let log = log.lock().unwrap();
    let held = log.draws[4].vertex.unwrap();
    assert_eq!(log.draws[5].vertex, Some(held));
    assert_eq!(held.require_registration(replacement), Err("stage_code_changed"));
    let rewritten = log.draws[6].vertex.unwrap();
    assert_eq!(rewritten.require_registration(replacement), Ok(()));
    assert_eq!(rewritten.setter.at.submit, 3);
    assert!(log.draws[5].issue.at.seq < rewritten.setter.at.seq);
    assert!(reader.stops.is_empty(), "{:?}", reader.stops);
}

#[test]
fn indirect_start_instance_proof() {
    let vertex = ShaderRegistration { address: 0x10_0000_0000, number: 7 };
    let log = Arc::new(Mutex::new(GraphicsLog::default()));
    log.lock().unwrap().registrations.insert(vertex.address, vertex.number);
    let host = Arc::new(SparseHost::new());
    let mut reader = Reader::new("start-instance", 0, false, host.clone(), Default::default());
    reader.hook = Some(Box::new(GraphicsRecorder(log.clone())));
    let no_register = INDIRECT_START_INSTANCE_NO_REGISTER;
    let slot = 8;
    let explicit = INDIRECT_GS_USER_DATA_0 + u32::from(slot);
    let root: Vec<_> = packet(op::SET_BASE, [1, 0x8000, 0])
        .chain(packet(op::DRAW_INDIRECT, [0, 0, no_register, 2]))
        .chain(set_program(2, vertex.address))
        .chain(packet(op::DRAW_INDIRECT, [0, 0, no_register, 2]))
        .chain(packet(op::DRAW_INDEX_INDIRECT, [16, 0, explicit, 0]))
        .chain(packet(op::DRAW_INDIRECT, [36, 0, u32::MAX, 2]))
        .chain(packet(op::DRAW_INDEX_INDIRECT_MULTI, [52, 0, no_register, 0, 2, 0, 0, 24, 0]))
        .collect();
    host.put(0x1000, &root);
    reader.run_submission(&[(0x1000, root.len() as u32)]);
    let log = log.lock().unwrap();
    let [unbound, implicit, indexed, invalid, multi] = log.indirect.as_slice() else { panic!("{:?}", log.indirect) };
    use IndirectStartInstance::{RequireZero, UseRecord};
    assert_eq!(unbound.prove_start_instance(vertex, Ok(None)), Err("instance_slot_unread"));
    assert_eq!(implicit.prove_start_instance(vertex, Ok(None)), Ok(RequireZero { word_offset: 12 }));
    assert_eq!(implicit.prove_start_instance(vertex, Ok(Some(slot))), Ok(UseRecord { slot, word_offset: 12 }));
    assert_eq!(implicit.prove_start_instance(vertex, Err("instance_slot_unread")), Err("instance_slot_unread"));
    assert_eq!(implicit.prove_start_instance(vertex, Ok(Some(32))), Err("instance_slot_unread"));
    assert_eq!(indexed.prove_start_instance(vertex, Ok(Some(slot))), Ok(UseRecord { slot, word_offset: 16 }));
    for other in [None, Some(slot + 1)] {
        assert_eq!(indexed.prove_start_instance(vertex, Ok(other)), Err("indirect_start_instance_loc_mismatch"));
    }
    assert_eq!(indexed.prove_start_instance(ShaderRegistration { number: 8, ..vertex }, Ok(Some(slot))), Err("stage_code_changed"));
    assert_eq!(invalid.prove_start_instance(vertex, Ok(Some(slot))), Err("indirect_sgpr_locs"));
    assert_eq!(multi.prove_start_instance(vertex, Ok(None)), Ok(RequireZero { word_offset: 16 }));
    assert_eq!(multi.arguments, Some(GuestRange { base: 0x8034, len: 44 }));
    assert!(reader.stops.is_empty(), "{:?}", reader.stops);
}
