//! Rule tests of the private DRAW_INDEX_MULTI_INSTANCED packet (`sceAgcDcbDrawIndexMultiInstanced`, piece cgcmdmultiinst): count, index address low
//! and high, ids address low and high, instances, draw initiator. The reader hands it to the draw consumer as one DRAW_INDEX_2 (the library's own
//! DrawIndex packet for the same index count, address and initiator) whose instance count is the packet's, with the ids table beside it.
//!
//! Primary text: Vulkan `vkCmdDrawIndexed` (`indexCount`, `instanceCount`: "instanceCount is the number of instances to draw"; an instance count of
//! zero draws nothing); PAL `PM4_PFP_DRAW_INDEX_2` (`max_size`, `index_base_lo`, `index_base_hi`, `index_count`, `draw_initiator`).
//!
//! Must change nothing: a DRAW_INDEX_2 packet keeps the walk's NUM_INSTANCES and no ids table; every other private packet is untouched.

use super::*;
use crate::gpu::native_frame::reader::{CommandCtx, CommandHook};

/// What a draw hook was handed: (opcode, payload, instance count, ids table, predicated).
type Seen = Vec<(u32, Vec<u32>, u32, Option<u64>, bool)>;

struct Recorder(Arc<Mutex<Seen>>);

impl CommandHook for Recorder {
    fn command(&mut self, c: &CommandCtx) {
        self.0.lock().push((c.opcode, c.payload.to_vec(), c.num_instances, c.instance_ids, c.predicated));
    }
}

fn rig_with_hook() -> (Rig, Arc<Mutex<Seen>>) {
    let mut rig = Rig::new();
    let seen = Arc::new(Mutex::new(Vec::new()));
    rig.reader.hook = Some(Box::new(Recorder(seen.clone())));
    (rig, seen)
}

/// The packet the library writes: count, index address, ids address, instances, initiator.
fn multi(count: u32, index: u64, ids: u64, instances: u32, initiator: u32) -> Vec<u32> {
    private(pop::DRAW_INDEX_MULTI_INSTANCED, &[count, lo(index), hi(index), lo(ids), hi(ids), instances, initiator])
}

/// A made-up packet draws `count` indices from the index address `instances` times through the DRAW_INDEX_2 consumer: its payload is
/// [max size = count, address low, address high, count, initiator], its instance count the packet's, its ids table the packet's, whatever the
/// walk's NUM_INSTANCES holds. Every value of each field: counts 1 and large, an address with a high dword, 1 and many instances, the
/// plain initiator and one with the library's modifier bit (0x20).
#[test]
fn multi_instanced_draws_count_indices_instances_times_through_the_draw_index_2_consumer() {
    let (mut rig, seen) = rig_with_hook();
    let index = 0x1_2345_6780u64;
    let ids = 0x2_0000_1000u64;
    // The walk's own NUM_INSTANCES (7) is not the packet's.
    rig.run(&cat(&[pkt(op::NUM_INSTANCES, &[7]), multi(6, index, ids, 3, 0), multi(1, 0x1000, 0x2000, 1, 0x20), multi(300_000, index, 0, 4096, 0)]));
    let c = rig.counts();
    assert_eq!((c.draws, c.draw_multi_instanced, c.draw_index_2), (3, 3, 0));
    let s = seen.lock().clone();
    assert_eq!(s.len(), 3);
    assert_eq!(s[0], (op::DRAW_INDEX_2, vec![6, lo(index), hi(index), 6, 0], 3, Some(ids), false));
    assert_eq!(s[1], (op::DRAW_INDEX_2, vec![1, 0x1000, 0, 1, 0x20], 1, Some(0x2000), false));
    // No ids table: the packet names address 0.
    assert_eq!(s[2], (op::DRAW_INDEX_2, vec![300_000, lo(index), hi(index), 300_000, 0], 4096, Some(0), false));
    assert!(rig.reader.skips.is_empty(), "{:?}", rig.reader.skips);
    // The walk's NUM_INSTANCES still holds what NUM_INSTANCES set.
    assert_eq!(rig.reader.state().num_instances, 7);
}

/// Instances 0 is a draw of no instance (Vulkan `vkCmdDrawIndexed`, `instanceCount` 0): counted, handed on to nothing, nothing named. The
/// control: instances 1 is handed on.
#[test]
fn multi_instanced_with_no_instance_is_counted_and_draws_nothing() {
    let (mut rig, seen) = rig_with_hook();
    rig.run(&multi(6, 0x1000, 0x2000, 0, 0));
    assert_eq!((rig.counts().draws, rig.counts().draw_multi_instanced), (1, 1));
    assert!(seen.lock().is_empty());
    assert!(rig.reader.skips.is_empty(), "{:?}", rig.reader.skips);
    rig.run(&multi(6, 0x1000, 0x2000, 1, 0));
    assert_eq!(seen.lock().len(), 1);
}

/// The payload handed on is the one `sceAgcDcbDrawIndex` writes for the same arguments (`agc_cmd::multi_instanced::draw_index_2`): a
/// count of 0 keeps that packet's max size of 1 and its index count of 0. The control: a count of 6 is handed on with max size 6.
#[test]
fn multi_instanced_of_no_index_hands_on_the_draw_index_packet() {
    let (mut rig, seen) = rig_with_hook();
    rig.run(&cat(&[multi(0, 0x1000, 0x2000, 2, 0x20), multi(6, 0x1000, 0x2000, 2, 0x20)]));
    let s = seen.lock().clone();
    assert_eq!(s.len(), 2);
    assert_eq!(s[0], (op::DRAW_INDEX_2, vec![1, 0x1000, 0, 0, 0x20], 2, Some(0x2000), false));
    assert_eq!(s[1], (op::DRAW_INDEX_2, vec![6, 0x1000, 0, 6, 0x20], 2, Some(0x2000), false));
    assert_eq!(s[0].1, crate::hle::libs::agc_cmd::multi_instanced::draw_index_2(0, 0x1000, 0x20).to_vec());
}

/// A packet of another argument count (the six an older library wrote, or one with an extra dword) has no defined field: counted, named with
/// its argument count, handed to nothing. The control: the seven are handed on. A packet with fewer than the six arguments the library always
/// writes is `packet_payload_short` (the walk's rule of cp1refuse, `pm4_min::private_args_min`): not run, so not counted as a draw.
#[test]
fn multi_instanced_of_another_argument_count_is_named_and_handed_to_nothing() {
    let (mut rig, seen) = rig_with_hook();
    rig.run(&private(pop::DRAW_INDEX_MULTI_INSTANCED, &[]));
    assert_eq!(rig.counts().draw_multi_instanced, 0);
    assert!(seen.lock().is_empty());
    assert_eq!(named_skips(&rig), vec![(format!("packet_payload_short:{:#x}", crate::gpu::native_frame::pm4_min::PRIVATE_DETAIL | pop::DRAW_INDEX_MULTI_INSTANCED), 1)]);
    for args in [vec![6, 0x1000, 0, 0, 0, 2], vec![6, 0x1000, 0, 0, 0, 2, 0, 9]] {
        let (mut rig, seen) = rig_with_hook();
        let n = args.len();
        rig.run(&private(pop::DRAW_INDEX_MULTI_INSTANCED, &args));
        assert_eq!((rig.counts().draws, rig.counts().draw_multi_instanced), (1, 1), "{n} arguments");
        assert!(seen.lock().is_empty(), "{n} arguments");
        assert_eq!(named_skips(&rig), vec![(format!("draw_multi_instanced_layout:{n}"), 1)], "{n} arguments");
    }
    let (mut rig, seen) = rig_with_hook();
    rig.run(&multi(6, 0x1000, 0, 2, 0));
    assert_eq!(seen.lock().len(), 1);
    assert!(rig.reader.skips.is_empty());
}

/// The predicate bit of the private draw is the draw's: with a SET_PREDICATION in force it is handed on predicated (the consumer refuses it as
/// it refuses a predicated DRAW_INDEX_2) and `predication_not_applied` is named once, not `predicated_packet_unmodelled`; without
/// SET_PREDICATION, or without the bit, it is not predicated and nothing is named.
#[test]
fn multi_instanced_carries_its_predicate_bit_like_every_draw() {
    let set = pkt(op::SET_PREDICATION, &[1 << 16, lo(BASE), hi(BASE), 4]);
    let (mut on, seen) = rig_with_hook();
    on.run(&cat(&[set.clone(), predicated(multi(6, 0x1000, 0, 2, 0))]));
    assert_eq!(seen.lock()[0].4, true);
    assert_eq!(named_skips(&on), vec![("predication_not_applied".to_string(), 1)]);
    let (mut plain, seen) = rig_with_hook();
    plain.run(&cat(&[set, multi(6, 0x1000, 0, 2, 0)]));
    assert_eq!(seen.lock()[0].4, false);
    assert!(plain.reader.skips.is_empty(), "{:?}", plain.reader.skips);
    let (mut none, seen) = rig_with_hook();
    none.run(&predicated(multi(6, 0x1000, 0, 2, 0)));
    assert_eq!(seen.lock()[0].4, false);
    assert!(none.reader.skips.is_empty(), "{:?}", none.reader.skips);
}

/// Must change nothing: a DRAW_INDEX_2 packet is handed on as it was (the walk's NUM_INSTANCES, no ids table), counted as a DRAW_INDEX_2 and
/// not as a multi-instanced draw; DRAW_INDEX_AUTO likewise.
#[test]
fn a_draw_index_2_is_handed_on_as_before() {
    let (mut rig, seen) = rig_with_hook();
    rig.run(&cat(&[pkt(op::NUM_INSTANCES, &[5]), pkt(op::DRAW_INDEX_2, &[64, 0x1000, 0, 6, 0]), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]));
    let c = rig.counts();
    assert_eq!((c.draws, c.draw_index_2, c.draw_index_auto, c.draw_multi_instanced), (2, 1, 1, 0));
    let s = seen.lock().clone();
    assert_eq!(s[0], (op::DRAW_INDEX_2, vec![64, 0x1000, 0, 6, 0], 5, None, false));
    assert_eq!(s[1], (op::DRAW_INDEX_AUTO, vec![3, 0], 5, None, false));
}

/// With no hook installed the private draw is counted and nothing else happens (as every draw).
#[test]
fn multi_instanced_with_no_consumer_is_only_counted() {
    let mut rig = Rig::new();
    rig.run(&multi(6, 0x1000, 0x2000, 3, 0));
    assert_eq!((rig.counts().draws, rig.counts().draw_multi_instanced), (1, 1));
    assert!(rig.reader.skips.is_empty(), "{:?}", rig.reader.skips);
}
