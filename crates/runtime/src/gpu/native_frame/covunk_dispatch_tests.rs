//! Piece covunk, rule U1 for dispatches: no decode reads a register no AMD register database names (rows COVUNK-0001 .. 0055 and CP_SCRATCH_INDEX), so
//! a dispatch that runs clean with the game's values in force runs the same with any other value. The base is today's result: the same dispatch with none
//! of them written. A child of `seam_consumer`, which owns the fakes; the addresses and their sources are in `regs/regdisp/covunk_tests.rs`.

use super::*;
use crate::gpu::native_frame::regs::regdisp::{self, covunk_tests::row_addresses};

const VALUES: [u32; 7] = [0, 0xFFFF_FFFF, 0x5555_5555, 0xAAAA_AAAA, 0x2000, 0xFF00_FF00, 0x42B7_7069];

/// What a dispatch decides: the verdict, the holes, the recorded log, the uploaded blocks and the runs.
fn decided(setup: &dyn Fn(&mut Regs)) -> (Verdict, String, Vec<String>, String) {
    let mut t = rig(vec![]);
    let mut regs = regs_for(READER_AT, TABLE);
    setup(&mut regs);
    let v = t.dispatch(&direct_packet([4, 1, 1], 0), hash_of(&READER), &regs);
    let g = t.gpu.lock();
    (v, format!("{:?}", t.holes.0), t.rec.log.clone(), format!("{:?} {:?}", g.blocks, g.runs))
}

fn put(regs: &mut Regs, a: u32, v: u32) {
    let (space, index) = regdisp::space_of_addr(a).expect("inside a window");
    assert!(regs.set(space, index, v));
}

#[test]
fn covunk_undefined_registers_change_no_dispatch() {
    let base = decided(&|_| {});
    assert_eq!(base.0, Verdict::Done, "the base dispatch: {}", base.1);
    for a in row_addresses().into_iter().chain([0x3023C]) {
        for &v in &VALUES {
            assert!(decided(&|r| put(r, a, v)) == base, "{a:#x} = {v:#x} changes the dispatch");
        }
    }
    for &v in &VALUES {
        let all = row_addresses();
        assert!(decided(&|r| all.iter().for_each(|&a| put(r, a, v))) == base, "every row address = {v:#x}");
    }
}

/// Must change something: a register the dispatch does read (the first user data dword, the table's address) changes what it records, so the comparison
/// above can fail.
#[test]
fn covunk_a_read_register_does_change_the_dispatch() {
    let base = decided(&|_| {});
    assert!(decided(&|r| { r.set(Space::Sh, REG_USER_DATA, 0); }) != base);
}
