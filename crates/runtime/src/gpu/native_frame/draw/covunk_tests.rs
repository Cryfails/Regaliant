//! Piece covunk, rule U1 for draws: no decode reads a register no AMD register database names (rows COVUNK-0001 .. 0055: `CONTEXT_RESERVED_REG0/1`,
//! `UNNAMED_CTX`, `UNNAMED_SH`, `UNNAMED_UCONFIG`; and CP_SCRATCH_INDEX, rows 0002 and 0003), so the draw that runs clean with the game's values in
//! force runs the same with any other value. The base is today's result: the same draw with none of them written. The addresses and their sources are
//! in `regs/regdisp/covunk_tests.rs`.

use super::*;
use crate::gpu::native_frame::regs::regdisp::{self, covunk_tests::row_addresses};

/// The values: all clear, all set, the two alternating patterns, the values the saves hold in force and a float.
const VALUES: [u32; 7] = [0, 0xFFFF_FFFF, 0x5555_5555, 0xAAAA_AAAA, 0x2000, 0xFF00_FF00, 0x42B7_7069];

fn put(regs: &mut Regs, a: u32, v: u32) {
    let (space, index) = regdisp::space_of_addr(a).expect("inside a window");
    assert!(regs.set(space, index, v));
}

/// Everything a draw decides: the verdict, the holes, the recorded log, the uploaded words and the decoded state.
fn decided(setup: &dyn Fn(&mut Regs)) -> (Verdict, Vec<String>, Vec<Vec<u32>>, Vec<String>, String) {
    const AT: usize = 48;
    let mut r = rig();
    let (mut vs, ps, named) = textured(0x1000, 0x10_0110);
    vs.clip_info = Some(AT);
    *r.script.borrow_mut() = Some(Ok((vs, ps)));
    r.store = Store(Ok(program(named, true)));
    let mut regs = regs_with(0x10d0980000);
    setup(&mut regs);
    let v = r.auto(&regs);
    r.close();
    let log = r.take();
    let holes = r.holes.0.iter().map(|h| h.to_string()).collect();
    let uploads = r.uploads.borrow().clone();
    (v, log, uploads, holes, format!("{:?}", state(&regs, 1)))
}

#[test]
fn covunk_undefined_registers_change_no_draw() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = decided(&|_| {});
    assert_eq!(base.0, Verdict::Done, "the base draw: {:?}", base.3);
    for a in row_addresses().into_iter().chain([0x3023C]) {
        for &v in &VALUES {
            assert!(decided(&|r| put(r, a, v)) == base, "{a:#x} = {v:#x} changes the draw");
        }
    }
    // All of them at once, each value: still the base draw.
    for &v in &VALUES {
        let all = row_addresses();
        assert!(decided(&|r| all.iter().for_each(|&a| put(r, a, v))) == base, "every row address = {v:#x}");
    }
}

/// Must change something: a register the draw does read (the viewport's x scale) does change the decided state, so the comparison above can fail.
#[test]
fn covunk_a_read_register_does_change_the_draw() {
    let _modes = crate::gpu::offer_modes::test_scope::without_device();
    let base = decided(&|_| {});
    assert!(decided(&|r| put(r, 0x2843C, 960.0f32.to_bits())) != base);
}
