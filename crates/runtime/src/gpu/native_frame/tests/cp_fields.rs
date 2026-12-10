//! Rule tests of the CP packet fields whose console meaning is unpublished (piece cgcmdcpfields, owner G391): WAIT_REG_MEM operation 1 and 2, the private
//! BRANCH mode bits (mode 1 chain here; mode 2 and 3 in `agc_packets.rs`), and the DMA_DATA indirect bits (`sas` with `src_sel` 1 is refused by
//! `effects_dma::refuse_form` and `sas` with `src_sel` 3 is not read; both tested in `agc_packets.rs` and `effects_dma_tests.rs`).
//! Piece cpsasbranch: PAL `ME_DMA_DATA_src_sel_enum` / `ME_DMA_DATA_sas_enum` (no prose on either field; `sas` is the address space of `src_addr_using_sas`) and Linux
//! `nvd.h` `PACKET3_DMA_DATA_SRC_SEL` (0 SRC_ADDR using SAS, 3 SRC_ADDR using L2) and `PACKET3_DMA_DATA_CMD_SAS` (0 memory, 1 register); PAL
//! `ME_WAIT_REG_MEM_operation_enum` (0 `wait_reg_mem`, 2 `wait_reg_mem_cond`, 3 `wait_mem_preemptable`; no value 1).
//!
//! Primary text: PAL `gfx9_plus_merged_f32_{me,pfp,mec}_pm4_packets.h` (`*_WAIT_REG_MEM_operation_enum`: ME 0, 2, 3; PFP and MEC 0, 1, 3; ordinals 3 and
//! 4 of operation 1 are `reg_write_addr1` and `reg_write_addr2`; `PFP_SET_BASE_base_index_enum` 5 `indirect_data_base`; `PM4_ME_DMA_DATA` `src_indirect`
//! bit 1 and `dst_indirect` bit 2); Linux `gfx_v10_0.c` `gfx_v10_0_ring_emit_reg_write_reg_wait` (writes the reference to reg0, then waits on reg1).
//! Each rule has a case where it must change nothing (operation 0 and 3, mode 0, sas 0, a plain DMA copy).

use super::*;

const SH: u32 = 0xB000;
/// A wait control word: register space (0) or memory space (1), function, operation bits 7:6, engine bits 9:8.
fn ctl(space: u32, func: u32, op: u32, engine: u32) -> u32 {
    (space << 4) | func | (op << 6) | (engine << 8)
}

fn waiting_rig(name: &str, queue: u32) -> Rig {
    let rig = Rig::named(name, queue);
    rig.host.set_wait_budget(std::time::Duration::from_millis(20));
    rig
}

/// Operation 2 (`wait_reg_mem_cond`, micro engine): the operation 0 wait with the same fields. Every function, in memory space (met and not met, the not
/// met one ends by the budget with the name operation 0 gives it) and in register space; on a compute queue and on engine 1 it is refused by name.
#[test]
fn wait_op_2_runs_as_the_operation_0_wait_and_times_out_the_same_way() {
    let at = BASE + 0x8_0000;
    let run = |op: u32, func: u32, reference: u32| {
        let mut rig = waiting_rig("gpu-gfx", crate::gpu::GFX);
        rig.host.put(at, &[5]);
        rig.run(&pkt(op::WAIT_REG_MEM, &[ctl(1, func, op, 0), lo(at), hi(at), reference, 0xFFFF_FFFF, 10]));
        let mut named = named_skips(&rig);
        named.retain(|(n, _)| n != "wait_op_cond_as_wait");
        (named, rig.skip(name::WAIT_OP_COND_AS_WAIT))
    };
    for func in 0u32..7 {
        for reference in [4u32, 5, 6] {
            let (plain, none) = run(0, func, reference);
            let (cond, counted) = run(2, func, reference);
            assert_eq!(cond, plain, "func {func} ref {reference}");
            assert_eq!((none, counted), (0, 1), "func {func} ref {reference}");
        }
    }
    // A wait that does not meet times out by name (the same name for both operations); operation 3 (must change nothing) is the plain wait with no note.
    let (timed_out, _) = run(2, 3, 6);
    assert_eq!(timed_out.len(), 1);
    assert_eq!(timed_out, run(0, 3, 6).0);
    assert_eq!(run(3, 3, 5), (vec![], 0));
    // The 64-bit packet: the same rule.
    let mut rig = waiting_rig("gpu-gfx", crate::gpu::GFX);
    rig.host.put(at, &[5, 0]);
    rig.run(&pkt(op::WAIT_REG_MEM64, &[ctl(1, 3, 2, 0), lo(at), hi(at), 5, 0, 0xFFFF_FFFF, 0, 10]));
    assert_eq!(named_skips(&rig), vec![("wait_op_cond_as_wait".to_string(), 1)]);
    // Register space: the register file's value is compared as operation 0 does; the unmatched name is the same.
    let mut rig = waiting_rig("gpu-gfx", crate::gpu::GFX);
    rig.run(&cat(&[pkt(op::SET_SH_REG, &[1, 7]), pkt(op::WAIT_REG_MEM, &[ctl(0, 3, 2, 0), SH + 4, 0, 7, 0xFFFF_FFFF, 10])]));
    assert_eq!(named_skips(&rig), vec![("wait_op_cond_as_wait".to_string(), 1)]);
    rig.run(&pkt(op::WAIT_REG_MEM, &[ctl(0, 3, 2, 0), SH + 4, 0, 8, 0xFFFF_FFFF, 10]));
    assert_eq!(rig.skip(name::WAIT_REG_UNMATCHED), 1);
    // Not the micro engine: a compute queue, and engine select 1 on the graphics ring (PAL's MEC and PFP enums have no operation 2).
    let mut compute = waiting_rig("gpu-acb0x99", 0x99);
    compute.host.put(at, &[5]);
    compute.run(&pkt(op::WAIT_REG_MEM, &[ctl(1, 3, 2, 0), lo(at), hi(at), 5, 0xFFFF_FFFF, 10]));
    assert_eq!(named_skips(&compute), vec![("wait_op_cond_not_me".to_string(), 1)]);
    let mut pfp = waiting_rig("gpu-gfx", crate::gpu::GFX);
    pfp.host.put(at, &[5]);
    pfp.run(&pkt(op::WAIT_REG_MEM, &[ctl(1, 3, 2, 1), lo(at), hi(at), 5, 0xFFFF_FFFF, 10]));
    assert_eq!(named_skips(&pfp), vec![("wait_op_cond_not_me".to_string(), 1)]);
}

/// Operation 1 (`wr_wait_wr_reg`), register space: the reference is written to the register at `reg_write_addr1` through the register file's write, then
/// the register at `reg_write_addr2` is waited on with the function, the reference and the mask. Both engines that define it (prefetch parser on the
/// graphics ring, the compute engine), a byte address and a dword (MMIO) index, the reserved bits above the 18-bit fields, the wait that passes and the one that
/// does not, and the 64-bit packet.
#[test]
fn wait_op_1_register_form_writes_the_reference_then_waits_on_the_second_register() {
    let (r1, r2) = (SH + 8, SH + 4);
    let packet = |c: u32, a1: u32, a2: u32, reference: u32, mask: u32| pkt(op::WAIT_REG_MEM, &[c, a1, a2, reference, mask, 10]);
    // Graphics ring, prefetch parser (engine 1), and compute queue, engine 0.
    for (rig_name, queue, engine) in [("gpu-gfx", crate::gpu::GFX, 1u32), ("gpu-acb0x99", 0x99, 0)] {
        let mut rig = waiting_rig(rig_name, queue);
        // The second register holds 7: the wait for 7 passes after the write of 7 to the first one.
        rig.run(&cat(&[pkt(op::SET_SH_REG, &[1, 7]), packet(ctl(0, 3, 1, engine), r1, r2, 7, 0xFFFF_FFFF)]));
        assert_eq!(rig.reader.reg(Space::Sh, 2), 7, "{rig_name}: the reference is written to reg_write_addr1");
        assert_eq!(named_skips(&rig), vec![("wait_op_write_reg_as_write_wait".to_string(), 1)], "{rig_name}");
        // A reference the second register does not hold: written, then unmatched by the register wait's own name.
        rig.run(&packet(ctl(0, 3, 1, engine), r1, r2, 9, 0xFFFF_FFFF));
        assert_eq!(rig.reader.reg(Space::Sh, 2), 9);
        assert_eq!(rig.skip(name::WAIT_REG_UNMATCHED), 1, "{rig_name}");
        // The mask applies to the compare (not to the written value); function 0 always passes.
        rig.run(&packet(ctl(0, 3, 1, engine), r1, r2, 0xAB07, 0xFF));
        assert_eq!((rig.reader.reg(Space::Sh, 2), rig.skip(name::WAIT_REG_UNMATCHED)), (0xAB07, 1), "{rig_name}: 0xAB07 & 0xFF == 7");
        rig.run(&packet(ctl(0, 0, 1, engine), r1, r2, 3, 0xFFFF_FFFF));
        assert_eq!((rig.reader.reg(Space::Sh, 2), rig.skip(name::WAIT_REG_UNMATCHED)), (3, 1));
        // The dword (MMIO) index form of both addresses, and reserved bits above the 18-bit fields.
        let mut rig = waiting_rig(rig_name, queue);
        rig.run(&cat(&[pkt(op::SET_SH_REG, &[1, 5]), packet(ctl(0, 3, 1, engine), r1 / 4 | 1 << 20, r2 / 4 | 3 << 24, 5, 0xFFFF_FFFF)]));
        assert_eq!(rig.reader.reg(Space::Sh, 2), 5, "{rig_name}: dword index form");
        assert_eq!(named_skips(&rig), vec![("wait_op_write_reg_as_write_wait".to_string(), 1)], "{rig_name}");
    }
    // The 64-bit packet with a reference that fits a register runs the same; one with bits above 31 is refused by name and writes nothing.
    let mut rig = waiting_rig("gpu-gfx", crate::gpu::GFX);
    rig.run(&cat(&[pkt(op::SET_SH_REG, &[1, 7]), pkt(op::WAIT_REG_MEM64, &[ctl(0, 3, 1, 1), r1, r2, 7, 0, 0xFFFF_FFFF, 0, 10])]));
    assert_eq!(rig.reader.reg(Space::Sh, 2), 7);
    assert_eq!(named_skips(&rig), vec![("wait_op_write_reg_as_write_wait".to_string(), 1)]);
    let mut rig = waiting_rig("gpu-gfx", crate::gpu::GFX);
    rig.run(&pkt(op::WAIT_REG_MEM64, &[ctl(0, 3, 1, 1), r1, r2, 7, 1, 0xFFFF_FFFF, 0, 10]));
    assert_eq!(rig.reader.reg(Space::Sh, 2), 0);
    assert_eq!(named_skips(&rig), vec![("wait_op_write_reg_wide_reference".to_string(), 1)]);
    // A first register the file does not hold: named like any register write past the file, no wait.
    let mut rig = waiting_rig("gpu-gfx", crate::gpu::GFX);
    rig.run(&packet(ctl(0, 3, 1, 1), 0, r2, 7, 0xFFFF_FFFF));
    assert_eq!(named_skips(&rig), vec![("reg_beyond_file:2".to_string(), 1)]);
    // A second register the file does not hold (the first is written): the register wait names it.
    let mut rig = waiting_rig("gpu-gfx", crate::gpu::GFX);
    rig.run(&packet(ctl(0, 3, 1, 1), r1, 0x2_0000, 7, 0xFFFF_FFFF));
    assert_eq!(rig.reader.reg(Space::Sh, 2), 7);
    assert_eq!(rig.skip(name::REG_BEYOND_FILE), 1);
    // The micro engine on the graphics ring (engine 0) does not define operation 1: refused, nothing written.
    let mut rig = waiting_rig("gpu-gfx", crate::gpu::GFX);
    rig.run(&packet(ctl(0, 3, 1, 0), r1, r2, 7, 0xFFFF_FFFF));
    assert_eq!(rig.reader.reg(Space::Sh, 2), 0);
    assert_eq!(named_skips(&rig), vec![("wait_op_write_reg_not_pfp_mec".to_string(), 1)]);
    // Engine 2 and 3 are defined by no engine; the compute queue's engine 1 too.
    for (queue_name, queue, engine) in [("gpu-gfx", crate::gpu::GFX, 2u32), ("gpu-gfx", crate::gpu::GFX, 3), ("gpu-acb0x99", 0x99, 1)] {
        let mut rig = waiting_rig(queue_name, queue);
        rig.run(&packet(ctl(0, 3, 1, engine), r1, r2, 7, 0xFFFF_FFFF));
        assert_eq!(rig.reader.reg(Space::Sh, 2), 0);
        assert_eq!(named_skips(&rig), vec![("wait_engine_unknown".to_string(), 1)]);
    }
    // Must change nothing: an operation 0 register wait writes nothing and counts nothing, whatever its address words hold.
    let mut rig = waiting_rig("gpu-gfx", crate::gpu::GFX);
    rig.run(&cat(&[pkt(op::SET_SH_REG, &[1, 7]), packet(ctl(0, 3, 0, 0), r2, 0, 7, 0xFFFF_FFFF)]));
    assert_eq!((rig.reader.reg(Space::Sh, 1), rig.reader.reg(Space::Sh, 2)), (7, 0));
    assert!(rig.reader.skips.is_empty(), "{:?}", named_skips(&rig));
}

/// Operation 1 in memory space has no layout (its dwords 2 and 3 are register addresses): refused by name on every engine, both widths, and nothing is
/// written or polled.
#[test]
fn wait_op_1_memory_space_is_refused_by_name_and_writes_nothing() {
    let at = BASE + 0x8_0000;
    for (queue_name, queue, engine) in [("gpu-gfx", crate::gpu::GFX, 0u32), ("gpu-gfx", crate::gpu::GFX, 1), ("gpu-acb0x99", 0x99, 0)] {
        let mut rig = waiting_rig(queue_name, queue);
        rig.host.put(at, &[5]);
        rig.run(&pkt(op::WAIT_REG_MEM, &[ctl(1, 3, 1, engine), lo(at), hi(at), 6, 0xFFFF_FFFF, 10]));
        rig.run(&pkt(op::WAIT_REG_MEM64, &[ctl(1, 3, 1, engine), lo(at), hi(at), 6, 0, 0xFFFF_FFFF, 0, 10]));
        assert_eq!(named_skips(&rig), vec![("wait_op_write_reg_memory_space".to_string(), 2)], "{queue_name} engine {engine}");
        assert_eq!(rig.host.get(at), 5);
    }
}

/// DMA_DATA indirect: SET_BASE base_index 5 (PAL `indirect_data_base`) holds the base, the address is that base plus the packet's field; src_indirect,
/// dst_indirect and both; one base per shader type; no base 5 set is a named guard; a source that is not an address is named; a plain copy is unchanged.
#[test]
fn dma_data_indirect_adds_the_set_base_5_base_to_the_address_field() {
    let (base, other, src_off, dst_off) = (BASE + 0x9_0000, BASE + 0xA_0000, 0x100u64, 0x200u64);
    let dma = |c1: u32, src: u64, dst: u64, c6: u32| pkt(op::DMA_DATA, &[c1, lo(src), hi(src), lo(dst), hi(dst), c6]);
    let set5 = |at: u64| pkt(op::SET_BASE, &[5, lo(at), hi(at)]);
    let rig_with = |packets: Vec<Vec<u32>>| {
        let mut rig = Rig::new();
        rig.host.put(base + src_off, &[0x11, 0x22, 0x33, 0x44]);
        rig.host.put(other + src_off, &[0x55, 0x66, 0x77, 0x88]);
        rig.host.put(base + dst_off, &[0; 4]);
        rig.run(&cat(&packets));
        rig
    };
    let words = |rig: &Rig, at: u64| [rig.host.get(at), rig.host.get(at + 4), rig.host.get(at + 8), rig.host.get(at + 12)];
    let from5 = ("dma_data_indirect_from_base5".to_string(), 1u64);
    // src_indirect only: the source is base + field, the destination is the packet's address as it is.
    let dst_plain = BASE + 0xB_0000;
    let rig = rig_with(vec![set5(base), dma(2, src_off, dst_plain, 16)]);
    assert_eq!(words(&rig, dst_plain), [0x11, 0x22, 0x33, 0x44]);
    assert_eq!(named_skips(&rig), vec![from5.clone()]);
    assert_eq!(rig.reader.bases_unknown, 0, "base 5 changes neither indirect-draw base");
    // dst_indirect only: the destination is base + field.
    let rig = rig_with(vec![set5(base), dma(4, base + src_off, dst_off, 16)]);
    assert_eq!(words(&rig, base + dst_off), [0x11, 0x22, 0x33, 0x44]);
    assert_eq!(named_skips(&rig), vec![from5.clone()]);
    // Both bits, the source an L2 address (src_sel 3), a second SET_BASE replaces the base.
    let rig = rig_with(vec![set5(base), set5(other), dma(6 | 3 << 29, src_off, dst_off, 16)]);
    assert_eq!(words(&rig, other + dst_off), [0x55, 0x66, 0x77, 0x88]);
    assert_eq!(named_skips(&rig), vec![from5.clone()]);
    // One base per shader type: a compute-type DMA_DATA does not see the graphics base and the reverse.
    let compute = |p: Vec<u32>| with_header_bits(p, 2);
    let rig = rig_with(vec![set5(base), compute(dma(2, src_off, dst_plain, 16))]);
    assert_eq!(words(&rig, dst_plain), [0; 4]);
    assert_eq!(named_skips(&rig), vec![("dma_data_indirect_no_base".to_string(), 1)]);
    let rig = rig_with(vec![compute(set5(other)), set5(base), compute(dma(2, src_off, dst_plain, 16))]);
    assert_eq!(words(&rig, dst_plain), [0x55, 0x66, 0x77, 0x88]);
    // No base 5 set: the guard, nothing is written; a base with a reserved address bit is not decoded (named like any undecoded SET_BASE) and sets none.
    for packets in [vec![dma(2, src_off, dst_plain, 16)], vec![dma(6, src_off, dst_off, 16)], vec![pkt(op::SET_BASE, &[5, lo(base) | 1, hi(base)]), dma(2, src_off, dst_plain, 16)]] {
        let rig = rig_with(packets);
        assert_eq!(words(&rig, dst_plain), [0; 4]);
        assert_eq!(rig.skip(name::DMA_DATA_INDIRECT_NO_BASE), 1);
    }
    // A source that is not an address: immediate data (src_sel 2), gds (1) and a register source (src_sel 0 with sas) with src_indirect.
    for (c1, c6) in [(2 | 2 << 29, 16u32), (2 | 1 << 29, 16), (2, 16 | 1 << 26)] {
        let rig = rig_with(vec![set5(base), dma(c1, src_off, dst_plain, c6)]);
        assert_eq!(words(&rig, dst_plain), [0; 4], "{c1:#x} {c6:#x}");
        assert_eq!(named_skips(&rig), vec![("dma_data_indirect_not_address".to_string(), 1)], "{c1:#x} {c6:#x}");
    }
    // dst_indirect with a destination that is not memory keeps the answer it had (nowhere: nothing, register or gds: named) and needs no base.
    let rig = rig_with(vec![dma(4 | 2 << 20, base + src_off, dst_off, 16)]);
    assert!(rig.reader.skips.is_empty(), "{:?}", named_skips(&rig));
    let rig = rig_with(vec![dma(4 | 1 << 20, base + src_off, dst_off, 16)]);
    assert_eq!(named_skips(&rig), vec![("dma_data_dst_register_or_gds".to_string(), 1)]);
    // Must change nothing: a plain copy with a base 5 set copies the address it is given and names nothing; the SET_BASE of index 1 still sets the draw base.
    let rig = rig_with(vec![set5(base), dma(0, base + src_off, dst_plain, 16)]);
    assert_eq!(words(&rig, dst_plain), [0x11, 0x22, 0x33, 0x44]);
    assert!(rig.reader.skips.is_empty(), "{:?}", named_skips(&rig));
    let rig = rig_with(vec![set5(base), pkt(op::SET_BASE, &[1, lo(other), hi(other)])]);
    assert_eq!((rig.reader.state().draw_indirect_base, rig.reader.bases_unknown), (other, 0));
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Piece cpbaseseed (owner G272): the SET_BASE state a queue keeps (base_index 5 per shader type, the undecoded-base mark) is carried across submissions
// and is part of the saved-frame register seed (`RegSeed::indirect`, `regs-<i>.bin` version 2). PAL `PFP_SET_BASE_base_index_enum` 5 `indirect_data_base`
// is the only base DMA_DATA's indirect bits use; the engine reads no other SET_BASE base_index (0, 3, 4, 6 and the rest are `set_base_unknown`, the GDS and
// CE bases of the console have no reader here), so the carried state is: base 5 of the graphics and the compute type, the two indirect-draw bases
// (already in `RegSeed`) and the mark of an undecoded SET_BASE.
// ---------------------------------------------------------------------------------------------------------------------------------------------------

use crate::gpu::native_frame::savefmt::{self, DataBase, IndirectSeed, RegSeed};

/// One title submission of a queue: the words placed in memory and run as a submission (the reader's state stays between submissions).
fn submission(rig: &mut Rig, words: &[u32]) {
    let at = rig.place(words);
    rig.reader.run_submission(&[(at, words.len() as u32)]);
}

fn dma_indirect(src_off: u64, dst: u64, c1: u32) -> Vec<u32> {
    pkt(op::DMA_DATA, &[c1, lo(src_off), hi(src_off), lo(dst), hi(dst), 16])
}

fn set_base5(at: u64) -> Vec<u32> {
    pkt(op::SET_BASE, &[5, lo(at), hi(at)])
}

/// A rig whose memory holds a source row at `base + 0x100` (and another at `other + 0x100`) and a zeroed destination.
fn dma_rig() -> (Rig, u64, u64, u64) {
    let (base, other, dst) = (BASE + 0x9_0000, BASE + 0xA_0000, BASE + 0xB_0000);
    let rig = Rig::new();
    rig.host.put(base + 0x100, &[0x11, 0x22, 0x33, 0x44]);
    rig.host.put(other + 0x100, &[0x55, 0x66, 0x77, 0x88]);
    rig.host.put(dst, &[0; 4]);
    (rig, base, other, dst)
}

fn dst_words(rig: &Rig, dst: u64) -> [u32; 4] {
    [rig.host.get(dst), rig.host.get(dst + 4), rig.host.get(dst + 8), rig.host.get(dst + 12)]
}

/// A base 5 set in one title submission is the base of a DMA_DATA indirect in the next one, per shader type; a second SET_BASE replaces it.
#[test]
fn set_base_5_of_one_submission_is_used_by_dma_data_indirect_of_the_next() {
    let (mut rig, base, other, dst) = dma_rig();
    submission(&mut rig, &set_base5(base));
    submission(&mut rig, &dma_indirect(0x100, dst, 2));
    assert_eq!(dst_words(&rig, dst), [0x11, 0x22, 0x33, 0x44]);
    assert_eq!(rig.skip(name::DMA_DATA_INDIRECT_NO_BASE) + rig.skip(name::DMA_DATA_INDIRECT_BASE_NOT_IN_SEED), 0);
    // The compute type has its own base: not set yet, so the same packet with the compute bit is the absent-base guard, then a compute SET_BASE in an
    // earlier submission serves a later compute DMA_DATA while the graphics base stays.
    submission(&mut rig, &with_header_bits(dma_indirect(0x100, dst + 0x100, 2), 2));
    assert_eq!(rig.skip(name::DMA_DATA_INDIRECT_NO_BASE), 1);
    submission(&mut rig, &with_header_bits(set_base5(other), 2));
    submission(&mut rig, &with_header_bits(dma_indirect(0x100, dst + 0x100, 2), 2));
    assert_eq!(dst_words(&rig, dst + 0x100), [0x55, 0x66, 0x77, 0x88]);
    submission(&mut rig, &dma_indirect(0x100, dst + 0x200, 2));
    assert_eq!(dst_words(&rig, dst + 0x200), [0x11, 0x22, 0x33, 0x44]);
}

/// A seed holding base 5 replays the DMA_DATA indirect without `dma_data_indirect_no_base`, for each type; the type it holds none of keeps the guard.
#[test]
fn a_seed_with_base_5_replays_without_the_no_base_guard() {
    for (graphics, compute) in [(true, false), (false, true), (true, true)] {
        let (mut rig, base, other, dst) = dma_rig();
        rig.reader.seed(&RegSeed {
            indirect: Some(IndirectSeed {
                data_base: [if graphics { DataBase::Set(base) } else { DataBase::Absent }, if compute { DataBase::Set(other) } else { DataBase::Absent }],
                unknown: 0,
            }),
            ..rig.reader.state()
        });
        submission(&mut rig, &dma_indirect(0x100, dst, 2));
        submission(&mut rig, &with_header_bits(dma_indirect(0x100, dst + 0x100, 2), 2));
        let (no_base, from5) = (rig.skip(name::DMA_DATA_INDIRECT_NO_BASE), rig.skip(name::DMA_DATA_INDIRECT_FROM_BASE5));
        assert_eq!((no_base, from5), ((!graphics) as u64 + (!compute) as u64, graphics as u64 + compute as u64), "{graphics} {compute}");
        assert_eq!(rig.skip(name::DMA_DATA_INDIRECT_BASE_NOT_IN_SEED), 0);
        assert_eq!(dst_words(&rig, dst), if graphics { [0x11, 0x22, 0x33, 0x44] } else { [0; 4] });
        assert_eq!(dst_words(&rig, dst + 0x100), if compute { [0x55, 0x66, 0x77, 0x88] } else { [0; 4] });
    }
}

/// The state a walk ends with is the state a later walk starts with, through `state`, the file and `seed` (the player's start and a chain of frames).
#[test]
fn the_bases_a_walk_ends_with_start_the_next_walk_through_the_file() {
    let (mut first, base, other, dst) = dma_rig();
    submission(&mut first, &cat(&[set_base5(base), with_header_bits(set_base5(other), 2)]));
    let end = first.reader.state();
    assert_eq!(end.indirect, Some(IndirectSeed { data_base: [DataBase::Set(base), DataBase::Set(other)], unknown: 0 }));
    let seeds = savefmt::decode_regs(&savefmt::encode_regs(&[(crate::gpu::GFX, end)])).unwrap();
    assert_eq!(&savefmt::encode_regs(&seeds)[..8], savefmt::REGS_MAGIC_V2);
    let (mut next, ..) = dma_rig();
    next.reader.seed(&seeds[0].1);
    submission(&mut next, &dma_indirect(0x100, dst, 2));
    submission(&mut next, &with_header_bits(dma_indirect(0x100, dst + 0x100, 2), 2));
    assert_eq!(dst_words(&next, dst), [0x11, 0x22, 0x33, 0x44]);
    assert_eq!(dst_words(&next, dst + 0x100), [0x55, 0x66, 0x77, 0x88]);
    assert_eq!(named_skips(&next), vec![("dma_data_indirect_from_base5".to_string(), 2)]);
}

/// A seed whose source did not record the bases (a version 1 file, the old core) leaves base 5 unrecorded: a DMA_DATA indirect that needs one is refused
/// under `dma_data_indirect_base_not_in_seed` (not `no_base`), a SET_BASE 5 of the walk makes that type's base known, and a copy that needs no base is unchanged.
#[test]
fn a_seed_that_did_not_record_the_bases_names_the_missing_field() {
    let (mut rig, base, _, dst) = dma_rig();
    rig.reader.seed(&RegSeed::default());
    assert_eq!(rig.reader.state().indirect, None, "the same seed comes back");
    submission(&mut rig, &dma_indirect(0x100, dst, 2));
    submission(&mut rig, &with_header_bits(dma_indirect(0x100, dst, 6), 2));
    assert_eq!(dst_words(&rig, dst), [0; 4]);
    assert_eq!((rig.skip(name::DMA_DATA_INDIRECT_BASE_NOT_IN_SEED), rig.skip(name::DMA_DATA_INDIRECT_NO_BASE)), (2, 0));
    // The graphics type is set by the walk; the compute type stays unrecorded; the state says so.
    submission(&mut rig, &set_base5(base));
    submission(&mut rig, &dma_indirect(0x100, dst, 2));
    assert_eq!(dst_words(&rig, dst), [0x11, 0x22, 0x33, 0x44]);
    submission(&mut rig, &with_header_bits(dma_indirect(0x100, dst + 0x100, 2), 2));
    assert_eq!(rig.skip(name::DMA_DATA_INDIRECT_BASE_NOT_IN_SEED), 3);
    assert_eq!(rig.reader.state().indirect.unwrap().data_base, [DataBase::Set(base), DataBase::Unrecorded]);
    // Must change nothing: a plain copy and the draw and dispatch bases of the seed behave as before.
    let (mut rig, base, other, dst) = dma_rig();
    rig.reader.seed(&RegSeed { draw_indirect_base: base, dispatch_indirect_base: other, ..Default::default() });
    submission(&mut rig, &pkt(op::DMA_DATA, &[0, lo(base + 0x100), hi(base + 0x100), lo(dst), hi(dst), 16]));
    assert_eq!(dst_words(&rig, dst), [0x11, 0x22, 0x33, 0x44]);
    assert!(rig.reader.skips.is_empty(), "{:?}", named_skips(&rig));
    let st = rig.reader.state();
    assert_eq!((st.draw_indirect_base, st.dispatch_indirect_base, rig.reader.bases_unknown), (base, other, 0));
}

/// A fresh queue holds no base (`Absent`): the guard keeps its name; every state a reader can hold (3 per type, 4 marks) comes back from `state` as it
/// went into `seed`, and the undecoded-SET_BASE mark carried in the seed is cleared by the SET_BASE that sets that indirect-draw base.
#[test]
fn every_set_base_state_goes_through_seed_and_state_and_the_mark_is_cleared_by_its_base() {
    let (fresh, ..) = dma_rig();
    assert_eq!(fresh.reader.state().indirect, Some(IndirectSeed { data_base: [DataBase::Absent; 2], unknown: 0 }));
    let (a, b) = (BASE + 0x9_0000, BASE + 0xA_0000);
    for g in [DataBase::Absent, DataBase::Set(a), DataBase::Unrecorded] {
        for c in [DataBase::Absent, DataBase::Set(b), DataBase::Unrecorded] {
            for unknown in 0u8..4 {
                let seed = IndirectSeed { data_base: [g, c], unknown };
                let (mut rig, ..) = dma_rig();
                rig.reader.seed(&RegSeed { indirect: Some(seed), ..Default::default() });
                assert_eq!(rig.reader.bases_unknown, unknown);
                let keep = seed != IndirectSeed { data_base: [DataBase::Unrecorded; 2], unknown: 0 };
                assert_eq!(rig.reader.state().indirect, keep.then_some(seed), "{seed:?}");
            }
        }
    }
    // Mark bit 0 (draw base) is cleared by a graphics SET_BASE of index 1, bit 1 (dispatch base) by a compute one; base 5 clears neither.
    let (mut rig, base, ..) = dma_rig();
    rig.reader.seed(&RegSeed { indirect: Some(IndirectSeed { data_base: [DataBase::Absent; 2], unknown: 3 }), ..Default::default() });
    submission(&mut rig, &set_base5(base));
    assert_eq!(rig.reader.bases_unknown, 3);
    submission(&mut rig, &pkt(op::SET_BASE, &[1, lo(base), hi(base)]));
    assert_eq!(rig.reader.bases_unknown, 2);
    submission(&mut rig, &with_header_bits(pkt(op::SET_BASE, &[1, lo(base), hi(base)]), 2));
    assert_eq!(rig.reader.bases_unknown, 0);
}

/// The private BRANCH mode 1 is the chain (`sceAgcDcbJump` mode 1, PAL `PM4_PFP_INDIRECT_BUFFER` `chain`): the buffer the compare picks is continued in and the
/// packets after the branch never run, counted `branch_mode_chain:1`; a chosen buffer that is empty ends this buffer; a chain inside an indirect buffer ends that
/// buffer only (the caller goes on); function 7 refuses first (nothing taken, the walk goes on). Must change nothing: mode 0 is the call that returns.
#[test]
fn branch_mode_1_chains_and_nothing_after_it_runs_while_mode_0_returns() {
    let (cond, l1, l2, after, inner_after, outer_after) = (BASE + 0x8_0000, BASE + 0x8_1000, BASE + 0x8_2000, BASE + 0x8_3000, BASE + 0x8_4000, BASE + 0x8_5000);
    let buf1 = cat(&[write_label(l1, 0x11)]);
    let buf2 = cat(&[write_label(l2, 0x22), pkt(op::DRAW_INDEX_AUTO, &[3, 0])]);
    let run = |ctl: u32, word: u64, reference: u64, sizes: (u32, u32)| {
        let mut rig = Rig::new();
        rig.host.put(cond, &[lo(word), hi(word)]);
        let (b1, b2) = (rig.place(&buf1), rig.place(&buf2));
        let (b1, b2) = (if sizes.0 == 0 { 0 } else { b1 }, if sizes.1 == 0 { 0 } else { b2 });
        rig.run(&cat(&[
            private(pop::BRANCH, &[ctl, lo(cond), hi(cond), !0, !0, lo(reference), hi(reference), lo(b1), hi(b1), sizes.0, lo(b2), hi(b2), sizes.1]),
            write_label(after, 0x33),
        ]));
        rig
    };
    let (n1, n2) = (buf1.len() as u32, buf2.len() as u32);
    for func in 0u32..=6 {
        for (word, reference) in [(4u64, 5u64), (5, 5), (6, 5)] {
            let pass = match func {
                0 => true,
                1 => word < reference,
                2 => word <= reference,
                3 => word == reference,
                4 => word != reference,
                5 => word >= reference,
                _ => word > reference,
            };
            let ctx = format!("func {func} word {word}");
            // Chain: the picked buffer runs, the words after the branch do not.
            let rig = run(func << 8 | 1, word, reference, (n1, n2));
            assert_eq!((rig.host.get(l1) == 0x11, rig.host.get(l2) == 0x22), (pass, !pass), "{ctx}");
            assert_eq!(rig.host.get(after), 0, "{ctx}: nothing after a chain runs");
            assert_eq!(rig.counts().draws, !pass as u64, "{ctx}");
            assert_eq!(named_skips(&rig), vec![("branch_mode_chain:1".to_string(), 1)], "{ctx}");
            assert!(rig.reader.stops.is_empty(), "{ctx}");
            // Must change nothing: mode 0 is the call, the packet after the branch runs and nothing is named.
            let rig = run(func << 8, word, reference, (n1, n2));
            assert_eq!((rig.host.get(l1) == 0x11, rig.host.get(l2) == 0x22, rig.host.get(after)), (pass, !pass, 0x33), "{ctx}: call");
            assert!(rig.reader.skips.is_empty() && rig.reader.stops.is_empty(), "{ctx}: call");
        }
    }
    // A chosen buffer with no address or no size: the chain has nothing to continue in and ends this buffer, named; the words after it do not run.
    for (sizes, ctl_word) in [((0u32, n2), 5u64), ((n1, 0), 6)] {
        let rig = run(3 << 8 | 1, ctl_word, 5, sizes);
        assert_eq!(rig.host.get(after), 0, "{sizes:?}");
        assert_eq!(named_skips(&rig), vec![("branch_chain_no_target".to_string(), 1), ("branch_mode_chain:1".to_string(), 1)], "{sizes:?}");
        assert!(rig.reader.stops.is_empty(), "{sizes:?}");
    }
    // The same empty target with mode 0 (must change nothing): the walk goes on after the packet.
    let rig = run(3 << 8, 5, 5, (0, n2));
    assert_eq!(rig.host.get(after), 0x33);
    assert!(rig.reader.skips.is_empty());
    // Function 7 refuses first: no chain, no mode name, the walk goes on after the packet.
    let rig = run(7 << 8 | 1, 5, 5, (n1, n2));
    assert_eq!((rig.host.get(l1), rig.host.get(l2), rig.host.get(after)), (0, 0, 0x33));
    assert_eq!(named_skips(&rig), vec![("branch_function_unmodelled:7".to_string(), 1)]);
    // A chain in an indirect buffer ends that buffer only: the caller's packets after the INDIRECT_BUFFER run, the callee's after the branch do not.
    let mut rig = Rig::new();
    rig.host.put(cond, &[5, 0]);
    let b1 = rig.place(&buf1);
    let inner_words = cat(&[
        private(pop::BRANCH, &[3 << 8 | 1, lo(cond), hi(cond), !0, !0, 5, 0, lo(b1), hi(b1), n1, 0, 0, 0]),
        write_label(inner_after, 0x44),
    ]);
    let inner_len = inner_words.len() as u32;
    let inner = rig.place(&inner_words);
    rig.run(&cat(&[pkt(op::INDIRECT_BUFFER, &[lo(inner), hi(inner), inner_len]), write_label(outer_after, 0x55)]));
    assert_eq!((rig.host.get(l1), rig.host.get(inner_after), rig.host.get(outer_after)), (0x11, 0, 0x55));
    assert!(rig.reader.stops.is_empty(), "{:?}", rig.reader.stops);
}
