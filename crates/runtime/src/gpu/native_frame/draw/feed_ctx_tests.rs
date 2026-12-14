//! The command a draw-layer answer prepares a draw from (owner G488, unit FW): every field as the stream's, the register file the answer's.

use super::*;

/// `with_regs` keeps every field of the command and swaps only the register file.
#[test]
fn feed_ctx_with_regs_changes_only_the_register_file() {
    let own = Regs::new();
    let mut answered = Regs::new();
    answered.write_by_addr(0x2843c, 0x4470_0000);
    let payload = [6u32, 2];
    let c = CommandCtx {
        queue: 2, submit: 7, seq: 11, opcode: op::DRAW_INDEX_AUTO, at: 0x2000, payload: &payload, regs: &own,
        index_base: 0x9000, index_count: 12, draw_indirect_base: 0xa000, dispatch_indirect_base: 0xb000, bases_unknown: 1,
        num_instances: 3, num_instances_set: true, predicated: true, instance_ids: Some(0xc000),
    };
    let swapped = with_regs(&c, &answered);
    assert!(std::ptr::eq(swapped.regs, &answered), "the answer's register file");
    assert_eq!(swapped.regs.get(Space::Ctx, (0x2843c - 0x28000) / 4), 0x4470_0000);
    assert_eq!(
        (swapped.queue, swapped.submit, swapped.seq, swapped.opcode, swapped.at, swapped.payload),
        (2, 7, 11, op::DRAW_INDEX_AUTO, 0x2000, &payload[..])
    );
    assert_eq!(
        (swapped.index_base, swapped.index_count, swapped.draw_indirect_base, swapped.dispatch_indirect_base, swapped.bases_unknown),
        (0x9000, 12, 0xa000, 0xb000, 1)
    );
    assert_eq!(
        (swapped.num_instances, swapped.num_instances_set, swapped.predicated, swapped.instance_ids),
        (3, true, true, Some(0xc000))
    );
}
