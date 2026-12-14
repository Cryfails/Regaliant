//! L13g: the two census-only registers `reg_unlisted_0x283AC` and `reg_unlisted_0x283B0` (context dwords 0xEB and 0xEC).
//!
//! No saved AMD source defines either register or says it has no effect (the sources read are listed on `Class::Unlisted`), so the table keeps
//! them `Refused(Unlisted)`: a write of any 32-bit value is kept as written, proven and counted by name, and no decode reads them. These tests pin
//! the facts that entry rests on, so a change to any of them (a source-backed decode, another table row, another console value) is seen:
//! - the table's class, row and name for both registers, and that their neighbours (the three GRID registers) are not touched;
//! - every value (all clear, all set, every single bit, every single bit clear, the console value) through every write form;
//! - the console's clear-state value, from the default tables, a fresh queue and the clear image.
//! - (N21-RG2) the row these two sit in (`ctx-1096`, dwords 0xEB to 0xFF) and its neighbours, and a write of the clear value itself, which is still a write.
//!
//! N21-RG2 read every public AMD source again at pinned commits (Mesa gfx6 to gfx13 json, Linux gc_10_1_0 to gc_12_0_0, PAL gfx9_plus and gfx12 headers) and the
//! title's own code; none defines the registers and the title never writes them (the evidence is on `Class::Unlisted`), so the table did not change.
//!
//! The draw-state side (a nonzero word at either address changes no raster decode result) is the existing test in `drawstate.rs`
//! (`gfx10_only_register`'s must-change-nothing loop over 0x2839C, 0x283AC and 0x283B0).

use super::*;
use crate::gpu::native_frame::Skips;
use crate::gpu::native_frame::regs::regvalid::console;
use crate::hle::libs::agc_defaults::{INTERNAL, PUBLIC};
use std::collections::BTreeMap;

/// (byte address, context dword index, the console's clear-state value).
const REGS: [(u32, u32, u32); 2] = [(0x283AC, 0xEB, 0xFF00_FF00), (0x283B0, 0xEC, 0x0001_0000)];

/// Every value the tests write: all clear, all set, the console values, a float, every single bit and every single bit clear.
fn values() -> Vec<u32> {
    let mut v = vec![0, 0xFFFF_FFFF, 0xFF00_FF00, 0x0001_0000, 0x42B7_7069, 0x5555_5555, 0xAAAA_AAAA];
    for b in 0..32 {
        v.push(1u32 << b);
        v.push(!(1u32 << b));
    }
    v
}

/// The census lines of a register file (the register layout labels are not class lines).
fn class_lines_of(r: &mut Regs) -> BTreeMap<String, u64> {
    let mut skips = Skips::default();
    fold(&mut r.pending, &mut skips);
    let mut out = BTreeMap::new();
    skips.add_into(&mut out);
    out.into_iter().filter(|(k, _)| !k.starts_with(layout::NAME_PREFIX)).collect()
}

fn name_of_reg(a: u32) -> String {
    format!("reg_unlisted_{a:#07X}")
}

/// The table: both registers are context dwords 0xEB and 0xEC, `Refused(Unlisted)` (row ctx-1096), named `reg_unlisted_0x283AC` and
/// `reg_unlisted_0x283B0`, on the attention bitmap, and in neither of Mesa's layout tables (no layout label for any value). Must change nothing: the
/// three GRID registers before them stay `Applied("R7")` and name nothing, and a write to one of them leaves the two unlisted ones untouched.
#[test]
fn l13g_the_two_registers_are_unlisted_context_dwords_and_their_neighbours_are_not_touched() {
    for (a, index, _) in REGS {
        assert_eq!(space_of_addr(a), Some((Space::Ctx, index)), "{a:#x}");
        assert_eq!(disp_of_addr(a), Disp::Refused(Class::Unlisted), "{a:#x}");
        assert_eq!(class_of_addr(a), Some(Class::Unlisted), "{a:#x}");
        assert!(attn(Space::Ctx, index), "{a:#x}: the attention bit is set");
        let range = range_of(Space::Ctx, index).expect("a range");
        assert_eq!((range.lo, range.rows), (0xEB, "ctx-1096"), "{a:#x}");
        assert_eq!(name_of(Class::Unlisted, a), name_of_reg(a), "{a:#x}");
        // No layout entry: no value counts a `register_layout_one_table` label.
        for v in values() {
            assert_eq!(layout::flags(Space::Ctx, index, v), 0, "{a:#x} {v:#x}");
        }
    }
    assert_eq!(name_of(Class::Unlisted, 0x283AC), "reg_unlisted_0x283AC");
    assert_eq!(name_of(Class::Unlisted, 0x283B0), "reg_unlisted_0x283B0");
    assert!(is_census_name("reg_unlisted_0x283AC") && is_census_name("reg_unlisted_0x283B0"));
    // Must change nothing: the GRID registers before them are applied and name nothing; a write to one leaves both unlisted registers as they were.
    for a in [0x283A0u32, 0x283A4, 0x283A8] {
        assert_eq!(disp_of_addr(a), Disp::Applied("R7"), "{a:#x}");
        assert_eq!(class_of_addr(a), None, "{a:#x}");
        let (space, index) = space_of_addr(a).expect("inside a window");
        let mut r = Regs::unwritten();
        assert!(r.set(space, index, 0));
        for (_, other, _) in REGS {
            assert_eq!((r.get(Space::Ctx, other), r.proven(Space::Ctx, other)), (0, false), "{a:#x} leaves {other:#x}");
        }
        assert!(class_lines_of(&mut r).is_empty(), "{a:#x} names nothing");
    }
}

/// Every value, every write form: the word is kept as written and proven, and each write is counted once under the register's own census name;
/// the other register is not touched. The forms are one `set`, `write_by_addr` (WRITE_DATA and COPY_DATA destinations), a LOAD_*_REG pair table,
/// and one SET packet run over both registers (each counted once). A pair table with an entry past the file writes and counts nothing.
#[test]
fn l13g_every_value_is_kept_and_counted_once_by_every_write_form() {
    for (a, index, _) in REGS {
        let name = name_of_reg(a);
        let want: BTreeMap<String, u64> = [(name.clone(), 1u64)].into_iter().collect();
        let other = if index == 0xEB { 0xEC } else { 0xEB };
        for v in values() {
            let mut r = Regs::unwritten();
            assert!(r.set(Space::Ctx, index, v));
            assert_eq!((r.get(Space::Ctx, index), r.by_addr(a), r.proven(Space::Ctx, index)), (v, v, true), "{a:#x} {v:#x} set");
            assert_eq!((r.get(Space::Ctx, other), r.proven(Space::Ctx, other)), (0, false), "{a:#x} {v:#x} set other");
            assert_eq!(class_lines_of(&mut r), want, "{a:#x} {v:#x} set");

            let mut r = Regs::unwritten();
            assert!(r.write_by_addr(a, v));
            assert_eq!((r.by_addr(a), r.proven_addr(a)), (v, true), "{a:#x} {v:#x} write_by_addr");
            assert_eq!(class_lines_of(&mut r), want, "{a:#x} {v:#x} write_by_addr");

            let mut r = Regs::unwritten();
            assert!(r.apply_pairs(Space::Ctx, &[(index, v)]));
            assert_eq!((r.get(Space::Ctx, index), r.proven(Space::Ctx, index)), (v, true), "{a:#x} {v:#x} pair");
            assert_eq!(class_lines_of(&mut r), want, "{a:#x} {v:#x} pair");

            let mut r = Regs::unwritten();
            let past = CTX_DWORDS as u32;
            assert!(!r.apply_pairs(Space::Ctx, &[(index, v), (past, 1)]));
            assert_eq!((r.get(Space::Ctx, index), r.proven(Space::Ctx, index)), (0, false), "{a:#x} {v:#x} refused table");
            assert!(class_lines_of(&mut r).is_empty(), "{a:#x} {v:#x} refused table");
        }
    }
    // One SET run over both registers: both kept, each counted once.
    for v in values() {
        let w = !v;
        let mut r = Regs::unwritten();
        assert!(r.set_run(Space::Ctx, 0xEB, 3, &|i| if i == 1 { v } else { w }));
        assert_eq!((r.get(Space::Ctx, 0xEB), r.get(Space::Ctx, 0xEC)), (v, w), "{v:#x} run");
        assert!(r.proven(Space::Ctx, 0xEB) && r.proven(Space::Ctx, 0xEC), "{v:#x} run proven");
        let want: BTreeMap<String, u64> = [(name_of_reg(0x283AC), 1u64), (name_of_reg(0x283B0), 1)].into_iter().collect();
        assert_eq!(class_lines_of(&mut r), want, "{v:#x} run");
    }
}

/// The console's clear-state value: the default tables name context dwords 0xEB and 0xEC only in register type id 0x88F5E915 (so one value each,
/// no conflict), a fresh queue holds them proven with no census count (queue-start values are not game writes), and the clear image holds them.
/// Must change nothing: no other register of that default run is moved (the run is exactly these two registers).
#[test]
fn l13g_the_console_clear_value_is_in_the_default_tables_a_fresh_queue_and_the_clear_image() {
    let def = PUBLIC.iter().find(|d| d.id == 0x88F5_E915).expect("register type id 0x88F5E915 is in the public default table");
    assert_eq!(def.table(), 0, "a context table");
    assert_eq!(def.regs, &[(0xEB, 0xFF00_FF00), (0xEC, 0x0001_0000)]);
    for (_, index, value) in REGS {
        let naming: Vec<_> = PUBLIC
            .iter()
            .chain(INTERNAL)
            .filter(|d| matches!(d.table(), 0 | 3))
            .flat_map(|d| d.regs.iter().map(move |&(i, v)| (d.id, i, v)))
            .filter(|&(_, i, _)| i == index)
            .collect();
        assert_eq!(naming, vec![(0x88F5_E915, index, value)], "{index:#x} is named once, with one value");
    }
    let mut fresh = Regs::fresh();
    for (a, index, value) in REGS {
        assert_eq!((fresh.get(Space::Ctx, index), fresh.proven(Space::Ctx, index)), (value, true), "{a:#x} fresh queue");
    }
    assert!(class_lines_of(&mut fresh).is_empty(), "queue-start values are not writes and name nothing");
    let words = &console::clear_state().words;
    for (a, index, value) in REGS {
        assert!(words.contains(&(index as u16, value)), "{a:#x} is in the clear image");
    }
}

/// N21-RG2: the row the two registers sit in, and its neighbours. The row `ctx-1096` is dwords 0xEB to 0xFF (`Refused(Unlisted)`, nothing in it has a
/// source), the GRID row before it (0xE8 to 0xEA) stays `Applied("R7")` and the row after it (0x100 to 0x103) stays `Applied("R9")`. Every dword of
/// the row has the unlisted class and its own census name, and no dword of the row is on the layout label table. Must change nothing: the
/// register after the row (0x100, the first applied one) and the one before it (0xEA) still name nothing when written.
#[test]
fn l13g_the_row_runs_from_0xeb_to_0xff_between_the_grid_row_and_the_first_applied_register() {
    let below = range_of(Space::Ctx, 0xEA).expect("a range below the row");
    assert_eq!((below.lo, below.hi, below.disp), (0xE8, 0xEA, Disp::Applied("R7")));
    let row = range_of(Space::Ctx, 0xEB).expect("the row");
    assert_eq!((row.lo, row.hi, row.disp, row.rows), (0xEB, 0xFF, Disp::Refused(Class::Unlisted), "ctx-1096"));
    assert_eq!(range_of(Space::Ctx, 0xFF).map(|r| (r.lo, r.hi)), Some((0xEB, 0xFF)));
    let above = range_of(Space::Ctx, 0x100).expect("a range above the row");
    assert_eq!((above.lo, above.hi, above.disp), (0x100, 0x103, Disp::Applied("R9")));
    for index in 0xEBu32..=0xFF {
        let a = CTX_BASE + 4 * index;
        assert_eq!(disp_of_addr(a), Disp::Refused(Class::Unlisted), "{a:#x}");
        assert!(attn(Space::Ctx, index), "{a:#x}");
        assert_eq!(name_of(Class::Unlisted, a), name_of_reg(a), "{a:#x}");
        assert_eq!(layout::flags(Space::Ctx, index, 0xFF00_FF00), 0, "{a:#x}");
    }
    for index in [0xEAu32, 0x100] {
        assert!(!attn(Space::Ctx, index), "{index:#x} names nothing");
        let mut r = Regs::unwritten();
        assert!(r.set(Space::Ctx, index, 0xFF00_FF00));
        assert!(class_lines_of(&mut r).is_empty(), "{index:#x} names nothing when written");
    }
}

/// N21-RG2: the same two values written back at the console's own clear value are still writes. A game that wrote exactly what the library
/// holds is counted once per write (a write is never skipped because the value equals the queue-start value), and the other register is not moved.
/// Must change nothing: a fresh queue with no write counts nothing (checked by `l13g_the_console_clear_value_is_in_the_default_tables_a_fresh_queue_and_the_clear_image`).
#[test]
fn l13g_a_write_of_the_clear_value_is_counted_and_a_second_write_of_it_is_counted_again() {
    for (a, index, value) in REGS {
        let mut r = Regs::fresh();
        assert!(r.set(Space::Ctx, index, value));
        assert!(r.set(Space::Ctx, index, value));
        let want: BTreeMap<String, u64> = [(name_of_reg(a), 2u64)].into_iter().collect();
        assert_eq!(class_lines_of(&mut r), want, "{a:#x}");
        assert_eq!((r.get(Space::Ctx, index), r.proven(Space::Ctx, index)), (value, true), "{a:#x}");
        for (_, other, other_value) in REGS {
            if other != index {
                assert_eq!((r.get(Space::Ctx, other), r.proven(Space::Ctx, other)), (other_value, true), "{a:#x} leaves {other:#x}");
            }
        }
    }
}
