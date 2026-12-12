//! Piece covunk, through the reader: the registers no AMD register database names (rows COVUNK-0001 .. 0055; the sources are in
//! `regs/regdisp/covunk_tests.rs`). Rule U1: every write form keeps a value of any bit pattern, proves it and counts it under its census name. Rule U2
//! (`CP_SCRATCH_INDEX`, gfx103.json `CP_CPC_SCRATCH_INDEX`: SCRATCH_INDEX [8:0], SCRATCH_INDEX_64BIT_MODE [31]): every value is kept and read back as
//! written. A register-form read (COPY_DATA source 0, DMA_DATA register source,
//! WAIT_REG_MEM register space) of such a register gives back the word the game wrote. Each rule has a case where it must change nothing.

use super::*;
use crate::gpu::native_frame::regs::regdisp::{self, Class, covunk_tests::{census_class, row_addresses}};
use std::collections::BTreeMap;

const VALUES: [u32; 5] = [0, 0xFFFF_FFFF, 0x5555_5555, 0xAAAA_AAAA, 0x2000];
const TABLE: u64 = BASE + 0xA_0000;
const DST: u64 = BASE + 0x8_0000;

/// A reader that has written nothing and has no console default: every register unproven (a new `Rig` has every register proven in test builds).
fn fresh() -> Rig {
    let mut rig = Rig::new();
    rig.reader.regs = crate::gpu::native_frame::regs::Regs::unwritten();
    rig
}

fn window(a: u32) -> (Space, u32, u32) {
    let (space, index) = regdisp::space_of_addr(a).expect("inside a window");
    let set = match space {
        Space::Ctx => op::SET_CONTEXT_REG,
        Space::Sh => op::SET_SH_REG,
        Space::Uc => op::SET_UCONFIG_REG,
    };
    (space, index, set)
}

fn load_op(space: Space) -> u32 {
    match space {
        Space::Ctx => op::LOAD_CONTEXT_REG_INDEX,
        Space::Sh => op::LOAD_SH_REG_INDEX,
        Space::Uc => op::LOAD_UCONFIG_REG,
    }
}

fn set_reg(a: u32, v: u32) -> Vec<u32> {
    let (_, index, set) = window(a);
    pkt(set, &[index, v])
}

/// The census lines of the rig's register file, without the layout labels (`register_layout_one_table`, tested in `layout_tests.rs`).
fn census(rig: &Rig) -> BTreeMap<String, u64> {
    let mut m = BTreeMap::new();
    rig.registers.add_into(&mut m);
    m.into_iter().filter(|(k, _)| !k.starts_with(regdisp::layout::NAME_PREFIX)).collect()
}

fn one(a: u32) -> BTreeMap<String, u64> {
    [(regdisp::name_of(census_class(a), a).to_string(), 1u64)].into_iter().collect()
}

/// Rule U1, every write form: SET_*_REG, the LOAD_*_REG pair tables, the register form of WRITE_DATA and a saved frame's seed keep every value of every
/// row address as written, prove it, count it once under its census name, and leave the neighbours alone.
#[test]
fn covunk_every_write_form_through_the_reader_keeps_and_names() {
    for a in row_addresses() {
        let (space, index, _) = window(a);
        for &v in &VALUES {
            let check = |rig: &Rig, form: &str| {
                assert_eq!((rig.reader.reg(space, index), rig.reader.regs.proven_addr(a)), (v, true), "{a:#x} {v:#x} {form}");
                assert_eq!(census(rig), one(a), "{a:#x} {v:#x} {form}");
                assert!(rig.reader.skips.is_empty(), "{a:#x} {v:#x} {form}: {:?}", named_skips(rig));
                let next = a + 4;
                if regdisp::space_of_addr(next).is_some_and(|(s, _)| s == space) && !row_addresses().contains(&next) {
                    assert!(!rig.reader.regs.proven_addr(next), "{a:#x} {form}: the neighbour is not written");
                }
            };
            let mut rig = fresh();
            rig.run(&set_reg(a, v));
            check(&rig, "set");
            let mut rig = fresh();
            rig.host.put(TABLE, &[index, v]);
            rig.run(&pkt(load_op(space), &[lo(TABLE), hi(TABLE), 1]));
            check(&rig, "pair table");
            let mut rig = fresh();
            rig.run(&pkt(op::WRITE_DATA, &[0, a / 4, 0, v]));
            check(&rig, "write_data register form");
            let mut rig = fresh();
            let mut seed = rig.reader.state();
            match space {
                Space::Ctx => seed.ctx[index as usize] = v,
                Space::Sh => seed.sh[index as usize] = v,
                Space::Uc => seed.uc[index as usize] = v,
            }
            rig.reader.seed(&seed);
            rig.run(&pkt(op::NOP, &[0]));
            // The seed names the non-zero registers it holds (a zero one is the file's own value and is not counted).
            assert_eq!(rig.reader.reg(space, index), v, "{a:#x} {v:#x} seed");
            assert_eq!(census(&rig), if v == 0 { BTreeMap::new() } else { one(a) }, "{a:#x} {v:#x} seed");
        }
    }
    // A pair table with an entry past the file writes nothing and counts nothing, whatever the row address in it holds.
    let mut rig = fresh();
    rig.host.put(TABLE, &[0xDB, 7, 0x10_000, 9]);
    rig.run(&pkt(op::LOAD_CONTEXT_REG_INDEX, &[lo(TABLE), hi(TABLE), 2]));
    assert_eq!((rig.reader.reg(Space::Ctx, 0xDB), rig.reader.regs.proven_addr(0x2836C)), (0, false));
    assert!(census(&rig).is_empty());
    assert_eq!(rig.skip(name::REG_BEYOND_FILE), 1);
}

/// Rule U2: CP_SCRATCH_INDEX (UCONFIG 0x3023C) keeps every value (SCRATCH_INDEX 0 to 0x1FF, the 64 bit mode bit, the reserved bits in between),
/// is counted as `reg_not_command_state_0x3023C` and reads back as written by a COPY_DATA and a register DMA_DATA.
#[test]
fn covunk_cp_scratch_index_every_field() {
    let a = 0x3023Cu32;
    let census_name = regdisp::name_of(Class::NotCommandState, a);
    for v in [0u32, 15, 0xFF, 0x100, 0x1FF, 0x200, 0x7FFF_FE00, 0x8000_0000, 0x8000_01FF, 0xFFFF_FFFF, 0x5555_5555, 0xAAAA_AAAA] {
        let mut rig = fresh();
        rig.run(&cat(&[set_reg(a, v), pkt(op::COPY_DATA, &[5 << 8, a, 0, lo(DST), hi(DST)])]));
        assert_eq!(rig.reader.reg(Space::Uc, 0x8F), v, "{v:#x}");
        assert_eq!(rig.host.get(DST), v, "{v:#x} read back by COPY_DATA");
        assert_eq!(census(&rig), [(census_name.to_string(), 1u64)].into_iter().collect(), "{v:#x}");
        assert!(rig.reader.skips.is_empty(), "{v:#x}: {:?}", named_skips(&rig));
        let mut rig = fresh();
        rig.run(&cat(&[set_reg(a, v), pkt(op::DMA_DATA, &[0, a, 0, lo(DST), hi(DST), 4 | 1 << 26 | 1 << 28])]));
        assert_eq!(rig.host.get(DST), v, "{v:#x} read back by DMA_DATA");
        let mut rig = fresh();
        rig.run(&cat(&[set_reg(a, v), pkt(op::WAIT_REG_MEM, &[3, a, 0, v, 0xFFFF_FFFF, 10])]));
        assert!(rig.reader.skips.is_empty(), "{v:#x} the wait is met: {:?}", named_skips(&rig));
        // The layout label (gfx103 SCRATCH_INDEX [8:0] against gfx10 [7:0]): counted exactly when the layout table says so; never a change of the value.
        let mut rig = fresh();
        rig.run(&set_reg(a, v));
        let mut all = BTreeMap::new();
        rig.registers.add_into(&mut all);
        let labels = all.iter().filter(|(k, _)| k.starts_with(regdisp::layout::NAME_PREFIX)).map(|(_, c)| *c).sum::<u64>();
        assert_eq!(labels, u64::from(regdisp::layout::flags(Space::Uc, 0x8F, v) != 0), "{v:#x}");
        assert_eq!(rig.reader.reg(Space::Uc, 0x8F), v);
    }
}

/// A register-form read of a register no source defines gives back the word the game wrote, never zero and never a default (the register file's value
/// is the game's own data): COPY_DATA to memory and to a register, DMA_DATA with a register source and a WAIT_REG_MEM on it, for every row address and
/// several values; no read names a refusal of its own. A register nothing wrote still has no value to give (`register_unwritten`, in every form).
#[test]
fn covunk_register_form_reads_give_the_word_the_game_wrote() {
    let dst_reg = 0xB900u32;
    for a in row_addresses() {
        for &v in &[0u32, 0xFFFF_FFFF, 0x5555_5555, 0xAAAA_AAAA] {
            let mut rig = fresh();
            rig.run(&cat(&[set_reg(a, v), pkt(op::COPY_DATA, &[5 << 8, a, 0, lo(DST), hi(DST)])]));
            assert_eq!((rig.host.get(DST), named_skips(&rig).is_empty()), (v, true), "{a:#x} {v:#x} copy to memory");
            let mut rig = fresh();
            rig.run(&cat(&[set_reg(a, v), pkt(op::COPY_DATA, &[0, a, 0, dst_reg, 0])]));
            assert_eq!((rig.reader.reg(Space::Sh, (dst_reg - 0xB000) / 4), rig.reader.regs.proven_addr(dst_reg)), (v, true), "{a:#x} {v:#x} copy to a register");
            let mut rig = fresh();
            rig.run(&cat(&[set_reg(a, v), pkt(op::DMA_DATA, &[0, a, 0, lo(DST), hi(DST), 4 | 1 << 26 | 1 << 28])]));
            assert_eq!(rig.host.get(DST), v, "{a:#x} {v:#x} dma");
            assert_eq!(named_skips(&rig), vec![(name::DMA_DATA_SRC_REGISTER_OR_GDS.to_string(), 1)], "{a:#x} {v:#x} dma");
            // A wait on the value held is met; a wait on another value is the ordinary unmatched wait.
            let mut rig = fresh();
            rig.run(&cat(&[set_reg(a, v), pkt(op::WAIT_REG_MEM, &[3, a, 0, v, 0xFFFF_FFFF, 10])]));
            assert!(named_skips(&rig).is_empty(), "{a:#x} {v:#x} wait met");
            let mut rig = fresh();
            rig.run(&cat(&[set_reg(a, v), pkt(op::WAIT_REG_MEM, &[3, a, 0, !v, 0xFFFF_FFFF, 10])]));
            assert_eq!(named_skips(&rig), vec![(name::WAIT_REG_UNMATCHED.to_string(), 1)], "{a:#x} {v:#x} wait unmatched");
        }
    }
    for a in [0x2836Cu32, 0x283AC, 0xB000, 0x306CC] {
        let mut rig = fresh();
        rig.run(&cat(&[
            pkt(op::COPY_DATA, &[5 << 8, a, 0, lo(DST), hi(DST)]),
            pkt(op::DMA_DATA, &[0, a, 0, lo(DST), hi(DST), 4 | 1 << 26 | 1 << 28]),
            pkt(op::WAIT_REG_MEM, &[3, a, 0, 0, 0xFFFF_FFFF, 10]),
        ]));
        assert_eq!(rig.host.get(DST), 0, "{a:#x}");
        assert_eq!(rig.skip(crate::gpu::native_frame::regs::regvalid::REGISTER_UNWRITTEN), 3, "{a:#x}");
    }
}

/// Must change nothing: the reads of registers the sources define read as before: an applied register (DB_RENDER_CONTROL, CB_COLOR0_BASE), an SH
/// register (the compute user data) and a kernel-only one (CP_SCRATCH_DATA) copy and compare with the value written, and name nothing (CP_SCRATCH_INDEX is
/// above).
#[test]
fn covunk_reads_of_defined_registers_change_nothing() {
    for a in [0x28000u32, 0x28C60, 0xB900, 0x30240] {
        for &v in &[0u32, 0xFFFF_FFFF, 0x5555_5555, 0x1234] {
            let mut rig = fresh();
            rig.run(&cat(&[set_reg(a, v), pkt(op::COPY_DATA, &[5 << 8, a, 0, lo(DST), hi(DST)])]));
            assert_eq!(rig.host.get(DST), v, "{a:#x} {v:#x}");
            let mut rig = fresh();
            rig.run(&cat(&[set_reg(a, v), pkt(op::WAIT_REG_MEM, &[3, a, 0, v, 0xFFFF_FFFF, 10])]));
            assert_eq!(rig.skip(name::WAIT_REG_UNMATCHED), 0, "{a:#x} {v:#x}");
            let mut rig = fresh();
            rig.run(&cat(&[set_reg(a, v), pkt(op::WAIT_REG_MEM, &[3, a, 0, !v, 0xFFFF_FFFF, 10])]));
            assert_eq!(rig.skip(name::WAIT_REG_UNMATCHED), 1, "{a:#x} {v:#x}");
        }
    }
}
