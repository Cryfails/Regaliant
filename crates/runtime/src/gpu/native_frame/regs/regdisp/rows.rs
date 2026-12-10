//! Tests of the owner's list rows the register refusals close (agc rows 0397 to 0533 of `fuagcrefuse`): every register of each row has its class from
//! the disposition table, a write names it by class and address by every route a game can write a register (SET_*_REG, LOAD_*_REG pair table,
//! register-form WRITE_DATA, the clear-state defaults, the seed), and one submission drains the names into the census once.
//!
//! Rule these tests hold (primary text, cited in `regdisp.rs`): an address with no row and no name in Mesa `gfx10.json`/`gfx103.json` or Linux
//! `gc_10_3_0_offset.h` is `reg_unlisted` by the table, not by a list of addresses; reserved registers are the ones those files name `*_RESERVED_REG*`;
//! not-command-state registers are Mesa-named registers outside the `ac_shadowed_regs.c` shadow ranges.

use super::*;
use crate::gpu::native_frame::effects::{LabelBook, SparseHost};
use crate::gpu::native_frame::reader::Reader;
use crate::hle::libs::agc_cmd::op;
use std::collections::BTreeMap;
use std::sync::Arc;

/// (list row, window, first register index, registers in the run, class).
const ROWS: &[(&str, Space, u32, u32, Class)] = &[
    ("agc-0397", Space::Uc, 0x384, 1, Class::Unlisted),
    ("agc-0418", Space::Uc, 0x0A2, 1, Class::Reserved),
    ("agc-0421", Space::Uc, 0x0A2, 1, Class::Reserved),
    ("agc-0428", Space::Uc, 0x383, 1, Class::Unlisted),
    ("agc-0435", Space::Uc, 0x2E4, 8, Class::Unlisted),
    ("agc-0437", Space::Ctx, 0x0F0, 1, Class::Unlisted),
    ("agc-0443", Space::Ctx, 0x0F1, 2, Class::Unlisted),
    ("agc-0445", Space::Ctx, 0x006, 1, Class::Unlisted),
    ("agc-0458", Space::Uc, 0x2BC, 4, Class::Unlisted),
    ("agc-0462", Space::Uc, 0x035, 8, Class::Unlisted),
    ("agc-0464", Space::Sh, 0x280, 1, Class::Reserved),
    ("agc-0488", Space::Uc, 0x248, 1, Class::Unlisted),
    ("agc-0497", Space::Uc, 0x2BB, 1, Class::Unlisted),
    ("agc-0528", Space::Ctx, 0x26C, 1, Class::Unlisted),
    // COMPUTE_DESTINATION_EN_SE3 and _SE1: Mesa names them (no fields), the shadow ranges leave them out.
    ("agc-0532", Space::Sh, 0x21A, 1, Class::NotCommandState),
    ("agc-0533", Space::Sh, 0x217, 1, Class::NotCommandState),
];

/// The registers of the grid and object-id rows: command state the raster decode (`drawstate.rs`) reads, so they are applied here and refuse by field name there.
const RASTER_ROWS: &[(&str, u32)] = &[
    ("agc-0420 PA_SC_LEFT_VERT_GRID", 0x0E9),
    ("agc-0449 PA_CL_OBJPRIM_ID_CNTL", 0x20D),
    ("agc-0502 PA_SC_HORIZ_GRID", 0x0EA),
    ("agc-0508 PA_SC_RIGHT_VERT_GRID", 0x0E8),
];

fn pkt(opcode: u32, payload: &[u32]) -> Vec<u32> {
    let mut v = vec![(3 << 30) | (((payload.len() as u32) - 1) << 16) | (opcode << 8)];
    v.extend_from_slice(payload);
    v
}

fn census(skips: &Skips) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    skips.add_into(&mut out);
    out
}

fn reader() -> (Arc<SparseHost>, Reader) {
    let host = Arc::new(SparseHost::new());
    let r = Reader::new("gpu-gfx", crate::gpu::GFX, false, host.clone(), Arc::new(LabelBook::default()));
    (host, r)
}

/// Every register of every row has the class the row names, and the census line is `<class>_0x<address>`.
#[test]
fn every_register_of_every_row_has_its_class_and_its_name() {
    for &(row, space, first, n, class) in ROWS {
        for i in first..first + n {
            let a = base(space) + 4 * i;
            assert_eq!(class_of_addr(a), Some(class), "{row} {a:#x}");
            assert!(attn(space, i), "{row} {a:#x}");
            let (_, got) = (|| {
                let mut r = Regs::new();
                assert!(r.set(space, i, 0x1234_5678));
                assert_eq!(r.get(space, i), 0x1234_5678, "{row}: the value is kept");
                let mut skips = Skips::default();
                fold(&mut r.pending, &mut skips);
                (r, census(&skips))
            })();
            let mut want: BTreeMap<String, u64> = [(format!("{}_{:#07X}", class.name(), a), 1)].into_iter().collect();
            if layout::flags(space, i, 0x1234_5678) != 0 {
                want.insert(layout::layout_name(a).to_string(), 1);
            }
            assert_eq!(got, want, "{row} {a:#x}");
        }
    }
}

/// The class names are the ones the plan gives.
#[test]
fn the_class_names_are_the_plans() {
    assert_eq!(Class::Reserved.name(), "reg_reserved");
    assert_eq!(Class::Unlisted.name(), "reg_unlisted");
    assert_eq!(Class::NotCommandState.name(), "reg_not_command_state");
}

/// The rule, not a list: the 11 addresses (and runs) the retired list held are `reg_unlisted` because no source names them, and so is any other address
/// no source names; the table has no entry per address. Reserved is exactly the six `*_RESERVED_REG*` registers of Mesa and Linux.
#[test]
fn an_address_in_no_row_and_no_name_is_reg_unlisted_by_rule() {
    // The retired list's addresses (runs): all `reg_unlisted` in the table.
    for (lo, hi) in [
        (0x28018, 0x28018),
        (0x283C0, 0x283C8),
        (0x289B0, 0x289B0),
        (0x300D4, 0x300F0),
        (0x30920, 0x30920),
        (0x30AEC, 0x30AFC),
        (0x30B90, 0x30BAC),
        (0x30E0C, 0x30E10),
    ] {
        for a in (lo..=hi).step_by(4) {
            assert_eq!(class_of_addr(a), Some(Class::Unlisted), "{a:#x}");
        }
    }
    // An address the retired list never held.
    assert_eq!(class_of_addr(0xB000), Some(Class::Unlisted), "SH dword 0 has no name in any source");
    // Reserved registers: exactly these six, all from the one table.
    let mut reserved = Vec::new();
    for (space, ranges) in [(Space::Ctx, CTX_RANGES), (Space::Sh, SH_RANGES), (Space::Uc, UC_RANGES)] {
        for r in ranges.iter().filter(|r| r.disp == Disp::Refused(Class::Reserved)) {
            reserved.extend((r.lo..=r.hi).map(|i| base(space) + 4 * u32::from(i)));
        }
    }
    reserved.sort_unstable();
    assert_eq!(reserved, vec![0xBA00, 0xBA04, 0x2836C, 0x28370, 0x30288, 0x3028C]);
}

/// COMPUTE_DESTINATION_EN_SE0..SE3 sit side by side (0xB858, 0xB85C, 0xB864, 0xB868): Mesa names all four without fields and `Gfx10CsShShadowRange`
/// holds none of them, so SE1 and SE3 are not command state (the COVERAGE rows sh-0250 and sh-0254 call only the CU_EN field list Linux-only). SE0 and
/// SE2 are read by the compute decode and stay applied.
#[test]
fn the_se1_and_se3_enables_are_not_command_state_and_se0_and_se2_are_applied() {
    assert_eq!(class_of_addr(0xB85C), Some(Class::NotCommandState));
    assert_eq!(class_of_addr(0xB868), Some(Class::NotCommandState));
    assert!(matches!(disp_of_addr(0xB858), Disp::Applied(_)), "{:?}", disp_of_addr(0xB858));
    assert!(matches!(disp_of_addr(0xB864), Disp::Applied(_)), "{:?}", disp_of_addr(0xB864));
}

/// Must change nothing: the grid and object-id registers are listed (applied) and a write names no class in the census, whatever the value (the raster decode
/// refuses a nonzero field by field name). Mesa's gfx10.json names these four registers and gfx103.json does not, so a write counts one layout label
/// (`register_layout_one_table`) and keeps its value.
#[test]
fn the_raster_rows_are_applied_and_a_write_names_no_class() {
    for &(row, i) in RASTER_ROWS {
        let a = CTX_BASE + 4 * i;
        assert!(matches!(disp_of_addr(a), Disp::Applied(_)), "{row}: {:?}", disp_of_addr(a));
        for v in [0, 1, 0x55, u32::MAX] {
            let mut r = Regs::new();
            assert!(r.set(Space::Ctx, i, v));
            assert_eq!(r.get(Space::Ctx, i), v);
            let mut skips = Skips::default();
            fold(&mut r.pending, &mut skips);
            let want: BTreeMap<String, u64> = [(layout::layout_name(a).to_string(), 1)].into_iter().collect();
            assert_eq!(census(&skips), want, "{row} value {v:#x}");
        }
    }
}

/// A LOAD_*_REG pair table of the rows' registers names the same lines as the SET path, in every window, and drops nothing.
#[test]
fn a_pair_table_of_the_rows_registers_is_named_like_a_set() {
    for space in [Space::Ctx, Space::Sh, Space::Uc] {
        let mut regs: Vec<(u32, Class)> = Vec::new();
        for &(_, s, first, n, class) in ROWS.iter().filter(|r| r.1 == space) {
            regs.extend((first..first + n).map(|i| (i, class)));
        }
        regs.sort_unstable_by_key(|r| r.0);
        regs.dedup();
        let table: Vec<(u32, u32)> = regs.iter().map(|&(i, _)| (i, 0xA000_0000 | i)).collect();
        let mut by_pairs = Regs::new();
        assert_eq!(apply_pairs(&mut by_pairs, space, table.len(), |i| table[i]), 0);
        let mut by_set = Regs::new();
        for &(i, v) in &table {
            assert!(by_set.set(space, i, v));
        }
        assert_eq!(by_pairs.array_mut(space), by_set.array_mut(space));
        let (mut a, mut b) = (Skips::default(), Skips::default());
        fold(&mut by_pairs.pending, &mut a);
        fold(&mut by_set.pending, &mut b);
        assert_eq!(census(&a), census(&b), "{space:?}");
        let mut want: BTreeMap<String, u64> = regs.iter().map(|&(i, c)| (format!("{}_{:#07X}", c.name(), base(space) + 4 * i), 1)).collect();
        for &(i, v) in &table {
            if layout::flags(space, i, v) != 0 {
                want.insert(layout::layout_name(base(space) + 4 * i).to_string(), 1);
            }
        }
        assert_eq!(census(&a), want, "{space:?}");
    }
}

/// Through the reader: the rows' registers written by SET_*_REG, a LOAD_*_REG pair table (the one-pass view path) and a register-form WRITE_DATA are
/// named with class and address, and a submission of two buffers drains them into the census once, counts adding up across the buffers.
#[test]
fn a_submission_names_the_rows_registers_once_whatever_the_route() {
    let (host, mut r) = reader();
    let table = 0x4_000A_0000u64;
    // Row 0532's register by SET_SH_REG, row 0464's by a LOAD pair table, row 0437's by WRITE_DATA (register form), row 0397's by SET_UCONFIG_REG.
    host.put(table, &[0x280, 7]);
    let first = [
        pkt(op::SET_SH_REG, &[0x21A, 1]),
        pkt(op::LOAD_SH_REG_INDEX, &[table as u32, (table >> 32) as u32, 1]),
        pkt(op::WRITE_DATA, &[0, 0x283C0, 0, 3]),
        pkt(op::SET_UCONFIG_REG, &[0x384, 0]),
    ]
    .concat();
    // The second buffer writes row 0532's register again and an applied register (nothing).
    let second = [pkt(op::SET_SH_REG, &[0x21A, 2]), pkt(op::SET_CONTEXT_REG, &[0x10, 1])].concat();
    host.put(0x4_0000_0000, &first);
    host.put(0x4_0001_0000, &second);
    r.run_submission(&[(0x4_0000_0000, first.len() as u32), (0x4_0001_0000, second.len() as u32)]);
    let want: BTreeMap<String, u64> =
        [("reg_not_command_state_0x0B868", 2), ("reg_reserved_0x0BA00", 1), ("reg_unlisted_0x283C0", 1), ("reg_unlisted_0x30E10", 1)]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
    assert_eq!(census(&r.skips), want);
    assert!(r.regs.pending.is_empty(), "the submission's fold emptied the pending list");
    assert_eq!(r.reg(Space::Sh, 0x21A), 2, "values are kept as written");
    assert_eq!(r.reg(Space::Sh, 0x280), 7);
    assert_eq!(r.reg(Space::Ctx, 0xF0), 3);
    // Draining once means a second submission that writes nothing adds nothing.
    let none = pkt(op::NOP, &[0]);
    host.put(0x4_0002_0000, &none);
    r.run_submission(&[(0x4_0002_0000, none.len() as u32)]);
    assert_eq!(census(&r.skips), want);
}

/// Must change nothing: a submission of registers the table applies leaves the census empty and the file as written.
#[test]
fn a_submission_of_listed_registers_names_nothing() {
    let (host, mut r) = reader();
    let stream = [pkt(op::SET_CONTEXT_REG, &[0x10, 1, 2, 3]), pkt(op::SET_SH_REG, &[0x216, 0xFFFF_FFFF]), pkt(op::SET_SH_REG, &[0x219, 5])].concat();
    host.put(0x4_0000_0000, &stream);
    r.run_submission(&[(0x4_0000_0000, stream.len() as u32)]);
    assert!(census(&r.skips).keys().all(|k| !is_census_name(k)), "{:?}", census(&r.skips));
    assert_eq!((r.reg(Space::Ctx, 0x10), r.reg(Space::Ctx, 0x11), r.reg(Space::Ctx, 0x12)), (1, 2, 3));
    assert_eq!(r.reg(Space::Sh, 0x216), 0xFFFF_FFFF);
}
