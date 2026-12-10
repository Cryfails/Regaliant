//! Tests of the register layout label (`layout.rs`, owners G369 and G391): a write that sets a bit or enum value only one of Mesa's gfx10.json and
//! gfx103.json defines, or that goes to a register only one table has, counts one `register_layout_one_table:<address>` and keeps its value; a write
//! that sets only bits both tables define alike counts nothing.

use super::layout::*;
use super::*;
use crate::gpu::native_frame::effects::{LabelBook, SparseHost};
use crate::gpu::native_frame::reader::Reader;
use crate::hle::libs::agc_cmd::op;
use crate::gpu::native_frame::Skips;
use std::collections::BTreeMap;
use std::sync::Arc;

fn lines(skips: &Skips) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    skips.add_into(&mut out);
    out
}

fn addr_of(name: &str) -> u32 {
    entries().iter().find(|e| e.name10 == name || e.name103 == name).unwrap_or_else(|| panic!("no entry named {name}")).addr
}

/// The layout lines only of one write to byte address `a`.
fn counted(a: u32, value: u32) -> BTreeMap<String, u64> {
    counted_all(a, value).into_iter().filter(|(k, _)| k.starts_with(NAME_PREFIX)).collect()
}

/// Every census line of one write to byte address `a`.
fn counted_all(a: u32, value: u32) -> BTreeMap<String, u64> {
    let (space, index) = space_of_addr(a).expect("inside a window");
    let mut r = Regs::new();
    assert!(r.set(space, index, value));
    assert_eq!(r.get(space, index), value, "a counted write keeps its value");
    let mut skips = Skips::default();
    fold(&mut r.pending, &mut skips);
    assert!(r.pending.is_empty());
    lines(&skips)
}

fn one(name: String) -> BTreeMap<String, u64> {
    [(name, 1)].into_iter().collect()
}

/// The three cases of the owner's test list, each through the write path: SPI_PS_INPUT_CNTL_0 bit 11 (gfx103 only), SPI_PS_IN_CONTROL bit 6 (gfx10 only)
/// and CB_COLOR0_INFO bit 31 (a collision) count one `register_layout_one_table` and keep the value; the registers' other bits count nothing.
#[test]
fn a_gfx103_only_bit_a_gfx10_only_bit_and_a_collision_each_count_one_layout_label() {
    let ps_input = addr_of("SPI_PS_INPUT_CNTL_0");
    assert_eq!(ps_input, 0x28644);
    let e = entry_at(ps_input).unwrap();
    assert_eq!((e.kind, e.only10, e.only103, e.collide), (Kind::Both, 0, 1 << 11, 0), "ROTATE_PC_PTR is gfx103 only");
    assert_eq!(counted(ps_input, 1 << 11), one("register_layout_one_table:0x28644".into()));
    assert_eq!(e.flags(1 << 11), BIT_ONLY103);

    let in_control = addr_of("SPI_PS_IN_CONTROL");
    assert_eq!(in_control, 0x286D8);
    let e = entry_at(in_control).unwrap();
    assert_ne!(e.only10 & (1 << 6), 0, "PARAM_GEN is gfx10 only");
    assert_eq!(counted(in_control, 1 << 6), one("register_layout_one_table:0x286D8".into()));
    assert_eq!(e.flags(1 << 6), BIT_ONLY10);

    let info = addr_of("CB_COLOR0_INFO");
    assert_eq!(info, 0x28C70);
    let e = entry_at(info).unwrap();
    assert_eq!((e.only10, e.only103, e.collide), (0, 0, 1 << 31), "ALT_TILE_MODE (gfx10) and NBC_TILING (gfx103) are one bit");
    assert_eq!(counted(info, 1 << 31), one("register_layout_one_table:0x28C70".into()));
    assert_eq!(e.flags(1 << 31), BIT_COLLISION);
    // A write that sets several such bits is still one write: one count.
    assert_eq!(counted(ps_input, (1 << 11) | 0x3F | (1 << 10)), one("register_layout_one_table:0x28644".into()));
}

/// Must change nothing: a write of zero, or of only bits both tables define alike, counts nothing for every register with a layout entry that has bits.
#[test]
fn a_write_of_zero_or_of_shared_bits_counts_nothing() {
    for e in entries().iter().filter(|e| e.kind == Kind::Both) {
        assert_eq!(e.flags(0), 0, "{} {:#x}: zero means the same under both tables", e.name103, e.addr);
        assert!(counted(e.addr, 0).is_empty(), "{:#x}", e.addr);
    }
    // The values the saves write to CB_COLOR0_INFO FORMAT (0, 1, 4, 5, 9, 10, 12, same name in both tables) and a bit both tables define alike.
    let info = entry_at(0x28C70).unwrap();
    for format in [0u32, 1, 4, 5, 9, 10, 12] {
        assert_eq!(info.flags(format << 2), 0, "FORMAT {format}");
    }
    // SPI_PS_INPUT_CNTL_0: OFFSET [5:0], FLAT_SHADE [10] are in both tables.
    let ps = entry_at(0x28644).unwrap();
    assert_eq!(ps.flags(0x3F | (1 << 10) | (1 << 24) | (1 << 25)), 0);
    // Registers both tables define alike have no entry, and a write of any value counts nothing: DB_DEPTH_CONTROL, CB_BLEND0_CONTROL.
    for a in [0x28800u32, 0x28780] {
        assert!(entry_at(a).is_none(), "{a:#x}");
        assert!(counted(a, 0xFFFF_FFFF).is_empty(), "{a:#x}");
    }
}

/// Every bit of every register with a layout entry: a one-table or collision bit counts, any other bit does not, and the flag names the table that
/// defines it (a collision takes gfx103).
#[test]
fn every_bit_of_every_entry_is_counted_by_the_table_that_defines_it() {
    for e in entries().iter().filter(|e| e.kind == Kind::Both) {
        assert_eq!(e.only10 & e.only103, 0, "{:#x}", e.addr);
        assert_eq!((e.only10 | e.only103) & e.collide, 0, "{:#x}", e.addr);
        for b in 0..32 {
            let v = 1u32 << b;
            let in_enum = e.enums.iter().any(|f| f.lo as u32 <= b && b <= f.hi as u32);
            let got = e.flags(v);
            if e.only10 & v != 0 {
                assert_eq!(got & (BIT_ONLY10 | BIT_ONLY103 | BIT_COLLISION), BIT_ONLY10, "{} {:#x} bit {b}", e.name10, e.addr);
            } else if e.only103 & v != 0 {
                assert_eq!(got & (BIT_ONLY10 | BIT_ONLY103 | BIT_COLLISION), BIT_ONLY103, "{} {:#x} bit {b}", e.name103, e.addr);
            } else if e.collide & v != 0 {
                assert_eq!(got & (BIT_ONLY10 | BIT_ONLY103 | BIT_COLLISION), BIT_COLLISION, "{} {:#x} bit {b}", e.name103, e.addr);
            } else if !in_enum {
                assert_eq!(got, 0, "{} {:#x} bit {b} is defined alike", e.name103, e.addr);
            }
        }
    }
}

/// Every value of every enum field the tables define differently (CB_COLORn_INFO FORMAT, SX_PS_DOWNCONVERT): the value counts exactly when one table
/// has it, with the table named, and the values both tables define alike count nothing.
#[test]
fn every_value_of_a_differing_enum_field_is_counted_by_the_table_that_defines_it() {
    let mut fields = 0;
    for e in entries().iter().filter(|e| e.kind == Kind::Both && !e.enums.is_empty()) {
        for f in e.enums {
            fields += 1;
            let width = u32::from(f.hi) - u32::from(f.lo) + 1;
            // The field's bits only: a bit another rule counts is masked out of the expectation.
            let outside = e.only10 | e.only103 | e.collide;
            assert_eq!(outside & (((1u64 << width) - 1) as u32) << f.lo, 0, "{:#x}: an enum field has no one-table bit", e.addr);
            for v in 0..(1u32 << width) {
                let want = f.values.iter().find(|x| x.0 == v).map_or(0, |x| match x.1 {
                    Side::Only10 => ENUM_ONLY10,
                    Side::Only103 => ENUM_ONLY103,
                    Side::Differ => ENUM_DIFFER,
                });
                // Another enum field of the same register is zero here; its value 0 is defined alike unless the list says otherwise.
                let other0: u8 = e
                    .enums
                    .iter()
                    .filter(|g| g.lo != f.lo)
                    .map(|g| {
                        g.values.iter().find(|x| x.0 == 0).map_or(0, |x| match x.1 {
                            Side::Only10 => ENUM_ONLY10,
                            Side::Only103 => ENUM_ONLY103,
                            Side::Differ => ENUM_DIFFER,
                        })
                    })
                    .fold(0, |a, b| a | b);
                assert_eq!(e.flags(v << f.lo) & !other0, want, "{} {:#x} field [{}:{}] value {v}", e.name103, e.addr, f.hi, f.lo);
            }
        }
    }
    assert!(fields >= 9, "CB_COLOR0..7_INFO FORMAT and SX_PS_DOWNCONVERT: {fields}");
    // ColorFormat: 24 is named differently, 31 only by gfx10, and 11 of SX_DOWNCONVERT_FORMAT only by gfx103.
    let info = entry_at(0x28C70).unwrap();
    assert_eq!(info.flags(24 << 2), ENUM_DIFFER);
    assert_eq!(info.flags(31 << 2), ENUM_ONLY10);
    let down = entry_at(addr_of("SX_PS_DOWNCONVERT")).unwrap();
    assert_eq!(down.flags(11), ENUM_ONLY103);
    assert_eq!(down.flags(10), 0);
}

/// The registers one table names and the other does not: any write counts, whatever the value, and the value is kept. Both example offsets are
/// ones the engine already names by class (CONTEXT_RESERVED_REG0 is `reg_reserved`, SPI_SHADER_USER_DATA_LS_4 is gated): the class line stays.
#[test]
fn a_write_to_a_register_only_one_table_has_counts_whatever_the_value() {
    for (a, kind) in [(0x2836Cu32, Kind::Only103), (0xB540, Kind::Only10), (0x283A0, Kind::Only10)] {
        let e = entry_at(a).unwrap();
        assert_eq!(e.kind, kind, "{a:#x}");
        for v in [0, 1, 0x2000, u32::MAX] {
            let got = counted(a, v);
            assert_eq!(got.get(&format!("register_layout_one_table:{a:#07X}")), Some(&1), "{a:#x} value {v:#x}: {got:?}");
        }
    }
    assert_eq!(entry_at(0x2836C).unwrap().flags(0), OFFSET_ONLY103);
    assert_eq!(entry_at(0xB540).unwrap().flags(0), OFFSET_ONLY10);
    // CONTEXT_RESERVED_REG0 keeps its class line beside the label.
    let got = counted_all(0x2836C, 5);
    assert_eq!(got.get("reg_reserved_0x2836C"), Some(&1));
    assert_eq!(got.len(), 2, "{got:?}");
}

/// The table is what Mesa says (checked against the two files when generated): sorted, inside the windows, no empty entry, and the counts the plan gives.
#[test]
fn the_generated_table_is_sorted_inside_the_windows_and_has_no_empty_entry() {
    let all = entries();
    assert!(all.windows(2).all(|w| w[0].addr < w[1].addr));
    let (mut only10, mut only103, mut both) = (0, 0, 0);
    for e in all {
        assert_eq!(e.addr % 4, 0);
        assert!(space_of_addr(e.addr).is_some(), "{:#x}", e.addr);
        assert!(!e.zero.is_empty(), "{:#x} says what 0 means", e.addr);
        match e.kind {
            Kind::Only10 => {
                only10 += 1;
                assert!(!e.name10.is_empty() && e.name103.is_empty());
                assert_eq!((e.only10, e.only103, e.collide, e.enums.len()), (0, 0, 0, 0));
            }
            Kind::Only103 => {
                only103 += 1;
                assert!(e.name10.is_empty() && !e.name103.is_empty());
                assert_eq!((e.only10, e.only103, e.collide, e.enums.len()), (0, 0, 0, 0));
            }
            Kind::Both => {
                both += 1;
                assert!(e.only10 | e.only103 | e.collide != 0 || !e.enums.is_empty(), "{:#x}", e.addr);
            }
        }
        assert_eq!(layout_name(e.addr), format!("register_layout_one_table:{:#07X}", e.addr));
    }
    assert_eq!((only10, only103, both), (110, 148, 125));
    // The 69 differing registers the saves touch (isa-gen LAYOUT.md): SPI_PS_INPUT_CNTL_0..31, CB_COLOR0..7_INFO, ATTRIB3, DCC_CONTROL, the rest.
    for n in 0..32u32 {
        let e = entry_at(0x28644 + 4 * n).unwrap();
        assert_eq!((e.name103, e.only103), (&*format!("SPI_PS_INPUT_CNTL_{n}"), 1 << 11));
    }
    for name in ["SPI_VS_OUT_CONFIG", "PA_CL_VS_OUT_CNTL", "VGT_SHADER_STAGES_EN", "CB_COLOR_CONTROL", "DB_HTILE_SURFACE", "DB_RENDER_CONTROL", "SPI_SHADER_PGM_RSRC1_PS", "VGT_INDEX_TYPE"] {
        assert_eq!(entry_at(addr_of(name)).unwrap().kind, Kind::Both, "{name}");
    }
    // Registers both tables define alike have no entry.
    for name in ["DB_DEPTH_CONTROL", "CB_BLEND0_CONTROL", "SPI_SHADER_PGM_LO_ES", "SPI_SHADER_PGM_LO_PS"] {
        let a = all.iter().find(|e| e.name10 == name).map(|e| e.addr);
        assert_eq!(a, None, "{name}");
    }
}

/// The hot path is the one bit test: every register with an entry has its attention bit, a register with neither an entry nor a class does not, and
/// the refused set is unchanged (`tests.rs` holds the refused-only bitmap test).
#[test]
fn the_attention_bit_covers_the_layout_registers_and_the_hot_path_has_no_other_test() {
    for e in entries() {
        let (space, index) = space_of_addr(e.addr).unwrap();
        assert!(attn(space, index), "{:#x}", e.addr);
        assert!(has_entry(space, index as usize));
        assert!(std::ptr::eq(entry_of(space, index).unwrap(), entry_at(e.addr).unwrap()));
    }
    // DB_DEPTH_CONTROL (applied, both tables alike): no bit.
    assert!(!attn(Space::Ctx, (0x28800 - CTX_BASE) / 4));
    // An applied register with an entry takes the cold path and finds nothing at 0.
    let mut r = Regs::new();
    assert!(r.set(Space::Ctx, (0x28644 - CTX_BASE) / 4, 0));
    assert!(r.pending.is_empty());
}

/// A LOAD_*_REG pair table counts the same lines as the SET path, in one pass.
#[test]
fn a_pair_table_counts_layout_labels_like_a_set() {
    let table: Vec<(u32, u32)> = (0..32u32).map(|n| ((0x28644 - CTX_BASE) / 4 + n, if n % 2 == 0 { 1 << 11 } else { 0x3F })).chain([((0x28C70 - CTX_BASE) / 4, 1 << 31)]).collect();
    let mut by_pairs = Regs::new();
    assert_eq!(apply_pairs(&mut by_pairs, Space::Ctx, table.len(), |i| table[i]), 0);
    let mut by_set = Regs::new();
    for &(o, v) in &table {
        by_set.set(Space::Ctx, o, v);
    }
    assert_eq!(by_pairs.ctx, by_set.ctx, "values are kept as written");
    let (mut a, mut b) = (Skips::default(), Skips::default());
    fold(&mut by_pairs.pending, &mut a);
    fold(&mut by_set.pending, &mut b);
    assert_eq!(lines(&a), lines(&b));
    assert_eq!(lines(&a).len(), 17, "16 even SPI_PS_INPUT_CNTL registers and CB_COLOR0_INFO: {:?}", lines(&a));
    assert!(lines(&a).values().all(|&n| n == 1));
    // Counts add up across writes and folds, and the pending list is empty after a fold.
    let mut r = Regs::new();
    for _ in 0..5 {
        r.set(Space::Ctx, (0x28C70 - CTX_BASE) / 4, 1 << 31);
    }
    let mut skips = Skips::default();
    fold(&mut r.pending, &mut skips);
    fold(&mut r.pending, &mut skips);
    assert_eq!(skips.count("register_layout_one_table:0x28C70"), 5);
    assert!(r.pending.is_empty());
}

/// The census name: a layout line is a census line of this table (the test rigs keep it aside with the class lines), and a class line is not a layout line.
#[test]
fn the_layout_line_is_a_census_name_of_this_table() {
    assert!(is_census_name("register_layout_one_table:0x28644"));
    assert!(is_census_name("register_layout_one_table:0x0B540"));
    assert!(!is_census_name("register_layout_one_table"));
    assert!(!is_census_name("register_layout_unproven"));
    assert!(is_census_name("reg_unlisted_0x0B000"));
    assert_eq!(NAME_PREFIX, "register_layout_one_table:");
}

/// Must change nothing: the clear state's own default values and a seeded file are not writes of the game's stream. A default that sets a gfx10-only bit
/// (PA_SU_SMALL_PRIM_FILTER_CNTL 0x21, the Agc table's value) is not counted, and neither is a seeded one; the same value written by a SET packet is.
#[test]
fn clear_state_defaults_and_the_seed_pass_count_no_layout_label() {
    let a = 0x28830u32;
    let (space, index) = space_of_addr(a).unwrap();
    let e = entry_at(a).unwrap();
    assert_ne!(e.flags(0x21), 0, "bit 5 SRBSL_ENABLE is gfx10 only");
    let mut r = Regs::new();
    r.clear_context();
    assert_eq!(r.get(space, index), 0x21, "the default is kept as the table gives it");
    assert!(r.pending.is_empty() || lines_of(&mut r).keys().all(|k| !k.starts_with(NAME_PREFIX)));
    let mut seeded = Regs::new();
    seeded.ctx[index as usize] = 0x21;
    seed_pass(&mut seeded);
    assert!(seeded.pending.is_empty(), "a seeded value is not a write");
    assert_eq!(counted(a, 0x21), one("register_layout_one_table:0x28830".into()));
}

fn lines_of(r: &mut Regs) -> BTreeMap<String, u64> {
    let mut skips = Skips::default();
    fold(&mut r.pending, &mut skips);
    lines(&skips)
}

/// Through the reader: SET_CONTEXT_REG, a LOAD_CONTEXT_REG pair table and a register-form WRITE_DATA count the label; one submission drains it once, and a
/// write of only shared bits counts nothing. The values are kept.
#[test]
fn the_walk_counts_layout_labels_by_every_route_and_keeps_the_values() {
    let host = Arc::new(SparseHost::new());
    let mut r = Reader::new("gpu-gfx", crate::gpu::GFX, false, host.clone(), Arc::new(LabelBook::default()));
    let pkt = |opcode: u32, payload: &[u32]| -> Vec<u32> {
        let mut v = vec![(3 << 30) | (((payload.len() as u32) - 1) << 16) | (opcode << 8)];
        v.extend_from_slice(payload);
        v
    };
    let table = 0x4_000A_0000u64;
    let ctx = |a: u32| (a - CTX_BASE) / 4;
    host.put(table, &[ctx(0x28648), 1 << 11, ctx(0x28C70), 1 << 31]);
    let stream = [
        pkt(op::SET_CONTEXT_REG, &[ctx(0x28644), 1 << 11]), // SPI_PS_INPUT_CNTL_0 bit 11: counted
        pkt(op::SET_CONTEXT_REG, &[ctx(0x28644), 0x3F]),    // shared bits only: not counted
        pkt(op::LOAD_CONTEXT_REG_INDEX, &[table as u32, (table >> 32) as u32, 2]),
        pkt(op::WRITE_DATA, &[0, 0x286D8, 0, 1 << 6]), // SPI_PS_IN_CONTROL bit 6 by address
    ]
    .concat();
    host.put(0x4_0000_0000, &stream);
    r.run_submission(&[(0x4_0000_0000, stream.len() as u32)]);
    let mut got = BTreeMap::new();
    r.skips.add_into(&mut got);
    let want: BTreeMap<String, u64> = [
        ("register_layout_one_table:0x28644", 1),
        ("register_layout_one_table:0x28648", 1),
        ("register_layout_one_table:0x28C70", 1),
        ("register_layout_one_table:0x286D8", 1),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    assert_eq!(got, want);
    assert!(r.regs.pending.is_empty());
    assert_eq!(r.reg(Space::Ctx, ctx(0x28644)), 0x3F, "the last write is kept as written");
    assert_eq!(r.reg(Space::Ctx, ctx(0x28648)), 1 << 11);
    assert_eq!(r.reg(Space::Ctx, ctx(0x28C70)), 1 << 31);
    assert_eq!(r.reg(Space::Ctx, ctx(0x286D8)), 1 << 6);
}

/// The cost of the layout test per write, in the real code, on a stream shaped like one 1-1 frame (383,839 writes, 36% to registers with a layout
/// entry, the rest to registers both tables define alike). Run in release: `cargo test -p dsport --release regdisp_bench -- --ignored --nocapture`.
/// Prints ns per write through `Regs::set` and through `apply_pairs`; the lead compares it with the base. Not a pass/fail test.
#[test]
#[ignore]
fn regdisp_bench() {
    use std::time::Instant;
    let layout_regs: Vec<u32> = entries().iter().filter(|e| e.kind == Kind::Both && e.addr >= CTX_BASE && e.addr < 0x30000).map(|e| (e.addr - CTX_BASE) / 4).collect();
    let plain: Vec<u32> = (0..CTX_DWORDS as u32).filter(|&i| !attn(Space::Ctx, i) && matches!(range_of(Space::Ctx, i).unwrap().disp, Disp::Applied(_))).collect();
    let n = 383_839usize;
    let mut table = Vec::with_capacity(n);
    let mut x = 0x2545_F491u64;
    for _ in 0..n {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let (list, value) = if x % 100 < 36 { (&layout_regs, 0) } else { (&plain, (x >> 20) as u32 | 1) };
        table.push((list[(x >> 33) as usize % list.len()], value));
    }
    for (name, run) in [("set", false), ("apply_pairs", true)] {
        let mut best = f64::MAX;
        for _ in 0..60 {
            let mut regs = Regs::new();
            let t = Instant::now();
            if run {
                apply_pairs(&mut regs, Space::Ctx, table.len(), |i| table[i]);
            } else {
                for &(i, v) in &table {
                    regs.set(Space::Ctx, i, v);
                }
            }
            best = best.min(t.elapsed().as_secs_f64());
            std::hint::black_box(&regs);
        }
        println!("regdisp_bench {name}: {:.3} ms per frame of {n} writes, {:.3} ns per write", best * 1e3, best * 1e9 / n as f64);
    }
}
