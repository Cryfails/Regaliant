use crate::{
    gpu::native_frame::{
        Reader, SparseHost,
        compute::GuestRange,
        reader::{CommandCtx, CommandHook, IndirectDraw, IndirectDrawInput},
    },
    hle::libs::agc_cmd::op,
};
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
