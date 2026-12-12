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

/// The write path is the one of the refused table: the attention bit is set for a refused register and for no register only because it has a layout
/// entry (owner limit: no per-write cost on the bitmap). The layout key rides in the flag word the batch loops load anyway: a register with an entry
/// has a key, and `probe` of it is 0 for a value that cannot count and not 0 for every value `Entry::flags` counts (it may be not 0 for a value
/// that does not count: the cold `rescan` decides).
#[test]
fn the_attention_bit_is_the_refused_set_and_the_probe_never_misses_a_counted_write() {
    let mut keyed = 0;
    for e in entries() {
        let (space, index) = space_of_addr(e.addr).unwrap();
        assert!(has_entry(space, index as usize));
        assert!(std::ptr::eq(entry_of(space, index).unwrap(), entry_at(e.addr).unwrap()));
        let refused = matches!(range_of(space, index).unwrap().disp, Disp::Refused(_));
        assert_eq!(attn(space, index), refused, "{:#x}: the layout entry does not set the attention bit", e.addr);
        let word = flag_word(space, index as usize);
        assert_eq!(word & REFUSED_BIT != 0, refused, "{:#x}", e.addr);
        assert_ne!(word & 0x1_FFFF_FFFF, 0, "{:#x} has a key", e.addr);
        keyed += 1;
        assert_eq!(word & EVERY_WRITE != 0, e.kind != Kind::Both || e.flags(0) != 0, "{:#x}: every write counts exactly when 0 does", e.addr);
        let mut values = vec![0u32, u32::MAX, 0x5555_5555, 0xAAAA_AAAA];
        values.extend((0..32).map(|b| 1u32 << b));
        for f in e.enums {
            let width = u32::from(f.hi) - u32::from(f.lo) + 1;
            values.extend((0..(1u32 << width.min(12))).map(|v| v << f.lo));
        }
        for v in values {
            if e.flags(v) != 0 {
                assert_ne!(probe(word, v), 0, "{:#x} value {v:#x} counts, so its probe is not 0", e.addr);
            }
        }
    }
    assert_eq!(keyed, 383);
    // A register with no entry has no key and no probe, whatever it is written; the refused ones keep only their bit.
    for a in [0x28800u32, 0x28780] {
        let (space, index) = space_of_addr(a).unwrap();
        assert!(!attn(space, index));
        assert_eq!(flag_word(space, index as usize), 0);
        assert_eq!(probe(flag_word(space, index as usize), u32::MAX), 0);
    }
    assert_eq!(probe(REFUSED_BIT, u32::MAX), 0, "the refused bit is not a layout probe");
    assert_eq!(flag_word(Space::Ctx, CTX_DWORDS), 0);
    // An applied register with an entry finds nothing at 0.
    let mut r = Regs::new();
    assert!(r.set(Space::Ctx, (0x28644 - CTX_BASE) / 4, 0));
    assert!(r.pending.is_empty());
}

/// Every route counts the same writes: one `set` each, a `set_run`, and a `apply_pairs` table give, for any run of writes, one count per write that
/// `Entry::flags` counts, on the register the write went to, and keep every value. Runs start at every register with an entry and cover its
/// neighbours (some with entries too), with a mix of values that count and that do not, so a run has none, some or all counting writes.
#[test]
fn every_route_counts_each_write_of_a_run_alike_and_keeps_the_values() {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let mut total = 0u64;
    for e in entries() {
        let (space, index) = space_of_addr(e.addr).unwrap();
        let file = match space {
            Space::Ctx => CTX_DWORDS,
            Space::Sh => SH_DWORDS,
            Space::Uc => UC_DWORDS,
        } as u32;
        // The values that count for this register, and ones that do not.
        let mut counting: Vec<u32> = (0..32).map(|b| 1u32 << b).filter(|&v| e.flags(v) != 0).collect();
        counting.extend(e.enums.iter().flat_map(|f| f.values.iter().map(move |&(v, _)| v << f.lo)));
        counting.retain(|&v| e.flags(v) != 0);
        for round in 0..6 {
            let len = [1usize, 2, 3, 5, 8, 13][round];
            let first = index.min(file - len as u32);
            let writes: Vec<(u32, u32)> = (0..len as u32)
                .map(|k| {
                    let r = next();
                    let v = match r % 4 {
                        0 => 0,
                        1 => 0x3F,
                        2 if !counting.is_empty() => counting[(r >> 8) as usize % counting.len()],
                        _ => (r >> 16) as u32,
                    };
                    (first + k, v)
                })
                .collect();
            let want: BTreeMap<String, u64> = {
                let mut m = BTreeMap::new();
                for &(i, v) in &writes {
                    if flags(space, i, v) != 0 {
                        *m.entry(layout_name(base(space) + 4 * i).to_string()).or_insert(0) += 1;
                    }
                }
                m
            };
            total += want.values().sum::<u64>();
            let layout_lines = |r: &mut Regs| -> BTreeMap<String, u64> { lines_of(r).into_iter().filter(|(k, _)| k.starts_with(NAME_PREFIX)).collect() };
            let mut one_by_one = Regs::new();
            for &(i, v) in &writes {
                assert!(one_by_one.set(space, i, v));
            }
            let mut run = Regs::new();
            run.set_run(space, first, len as u64 + 1, &|i| writes[i as usize - 1].1);
            let mut pairs = Regs::new();
            let table = writes.iter().map(|&(offset, value)| (0x1_0000 | offset, value)).collect::<Vec<_>>();
            assert!(pairs.apply_pairs(space, &table));
            assert_eq!((&run.ctx, &run.sh, &run.uc), (&one_by_one.ctx, &one_by_one.sh, &one_by_one.uc), "values are kept as written");
            assert_eq!((&pairs.ctx, &pairs.sh, &pairs.uc), (&one_by_one.ctx, &one_by_one.sh, &one_by_one.uc));
            assert_eq!(layout_lines(&mut one_by_one), want, "set {:#x} round {round}", e.addr);
            assert_eq!(layout_lines(&mut run), want, "set_run {:#x} round {round}", e.addr);
            assert_eq!(layout_lines(&mut pairs), want, "apply_pairs {:#x} round {round}", e.addr);
        }
    }
    assert!(total > 1_000, "the runs hold counting writes: {total}");
}

/// Must change nothing: runs and tables whose values set only bits both tables define alike (the values the saves write) count nothing by any route,
/// and an invalid range or pair table changes nothing.
#[test]
fn a_run_or_table_of_shared_bits_counts_nothing_and_a_run_past_the_file_is_refused() {
    let ps = (0x28644 - CTX_BASE) / 4;
    let mut r = Regs::new();
    r.set_run(Space::Ctx, ps, 33, &|i| 0x3F | (1 << 10) | (i as u32 & 7));
    assert!(r.pending.is_empty());
    let table: Vec<(u32, u32)> = (0..32u32).map(|n| (ps + n, 0x3F)).collect();
    let mut t = Regs::new();
    assert!(t.apply_pairs(Space::Ctx, &table));
    assert!(t.pending.is_empty());
    let last = SH_DWORDS as u32 - 1;
    let mut r = Regs::new();
    assert!(!r.set_run(Space::Sh, last, 4, &|_| 1 << 5));
    assert!(!r.set_run(Space::Sh, last + 5, 3, &|_| u32::MAX));
    assert!(!r.apply_pairs(Space::Sh, &[(last, 1), (last + 1, u32::MAX)]));
    assert!(r.pending.is_empty() && r.sh.iter().all(|&v| v == 0));
}

/// A LOAD_*_REG pair table counts the same lines as the SET path, in one pass.
#[test]
fn a_pair_table_counts_layout_labels_like_a_set() {
    let table: Vec<(u32, u32)> = (0..32u32).map(|n| ((0x28644 - CTX_BASE) / 4 + n, if n % 2 == 0 { 1 << 11 } else { 0x3F })).chain([((0x28C70 - CTX_BASE) / 4, 1 << 31)]).collect();
    let mut by_pairs = Regs::new();
    assert!(by_pairs.apply_pairs(Space::Ctx, &table));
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

/// Clear-state proof and a seeded file produce no layout label. A game write of a bit
/// defined only by GFX10 still counts.
#[test]
fn clear_state_defaults_and_the_seed_pass_count_no_layout_label() {
    let a = 0x28830u32;
    let (space, index) = space_of_addr(a).unwrap();
    let e = entry_at(a).unwrap();
    assert_ne!(e.flags(0x21), 0, "bit 5 SRBSL_ENABLE is gfx10 only");
    let mut r = Regs::new();
    r.ctx[index as usize] = 0;
    r.clear_context();
    assert_eq!(r.get(space, index), 0x21);
    assert!(r.proven(space, index));
    assert_eq!(r.by_addr(0x28034), 0x40004000);
    assert!(r.proven_addr(0x28034));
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
        pkt(op::WRITE_DATA, &[0, 0x286D8 / 4, 0, 1 << 6]), // SPI_PS_IN_CONTROL bit 6 by MMIO index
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

/// A stream of register writes for `regdisp_bench`: (space, first register, values) runs. With `REGVALS=<regvals.tsv> REGVALS_SAVE=<save name>` (the
/// cmdscan register value list: space, offset, value, written, ..., saves) the registers and values are the ones that save wrote, weighted by their
/// write counts, in runs of consecutive registers (about 6, a SET packet). Without them the stream is synthetic: 36% of the writes to registers with a
/// layout entry (value 0) and the rest to applied registers both tables define alike, as one 1-1 frame.
fn bench_stream(n: usize, mean: u64) -> Vec<(Space, u32, Vec<u32>)> {
    let mut x = 0x2545_F491u64;
    let mut rng = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    // (space, index) -> values with cumulative weights
    let mut regs: BTreeMap<(u8, u32), Vec<(u32, u64)>> = BTreeMap::new();
    if let (Ok(path), Ok(save)) = (std::env::var("REGVALS"), std::env::var("REGVALS_SAVE")) {
        let text = std::fs::read_to_string(path).expect("REGVALS readable");
        for l in text.lines().skip(1) {
            let p: Vec<&str> = l.split('\t').collect();
            if p.len() < 7 || !p[6].split(',').any(|s| s == save) {
                continue;
            }
            let w: u64 = p[3].parse().unwrap_or(0);
            let Ok(a) = u32::from_str_radix(p[1].trim_start_matches("0x"), 16) else { continue };
            // A row with the value "other" stands for many values: any value, taken from the address.
            let v = u32::from_str_radix(p[2].trim_start_matches("0x"), 16).unwrap_or_else(|_| 0x9E37_79B9u32.wrapping_mul(a ^ 0x5bd1_e995));
            if w > 0 && let Some((sp, i)) = space_of_addr(a) {
                regs.entry((sp as u8, i)).or_default().push((v, w));
            }
        }
    } else {
        let layout_regs: Vec<u32> = entries().iter().filter(|e| e.kind == Kind::Both && e.addr >= CTX_BASE && e.addr < 0x30000).map(|e| (e.addr - CTX_BASE) / 4).collect();
        let plain: Vec<u32> = (0..CTX_DWORDS as u32).filter(|&i| !attn(Space::Ctx, i) && !has_entry(Space::Ctx, i as usize) && matches!(range_of(Space::Ctx, i).unwrap().disp, Disp::Applied(_))).collect();
        let (l, p) = (layout_regs.len() as u64, plain.len().max(1) as u64);
        for &i in &layout_regs {
            regs.insert((0, i), vec![(0, 36 * p)]);
        }
        for &i in &plain {
            regs.insert((0, i), vec![((rng() >> 20) as u32 | 1, 64 * l)]);
        }
    }
    let list: Vec<((u8, u32), Vec<(u32, u64)>)> = regs
        .into_iter()
        .map(|(k, mut v)| {
            let mut c = 0;
            for e in v.iter_mut() {
                c += e.1;
                e.1 = c;
            }
            (k, v)
        })
        .collect();
    let mut cum = Vec::new();
    let mut c = 0;
    for (_, v) in &list {
        c += v.last().unwrap().1;
        cum.push(c);
    }
    let pick = |k: usize, r: u64| -> u32 {
        let v = &list[k].1;
        let t = r % v.last().unwrap().1;
        v.iter().find(|e| t < e.1).unwrap().0
    };
    let space_of = |s: u8| [Space::Ctx, Space::Sh, Space::Uc][s as usize];
    let mut out = Vec::new();
    let mut done = 0;
    while done < n {
        let t = rng() % c;
        let k = cum.partition_point(|&e| e <= t);
        let ((sp, i0), _) = &list[k];
        let len = 1 + (rng() % (2 * mean - 1).max(1)) as usize;
        let mut vals = vec![pick(k, rng())];
        let mut j = k;
        while vals.len() < len && j + 1 < list.len() && list[j + 1].0 == (*sp, i0 + vals.len() as u32) {
            j += 1;
            vals.push(pick(j, rng()));
        }
        done += vals.len();
        out.push((space_of(*sp), *i0, vals));
    }
    out
}

/// The write path of `rperf-m2-int`, for the comparison: one bit test per write, nothing for the layout.
fn base_pairs(regs: &mut Regs, space: Space, n: usize, pair: impl Fn(usize) -> (u32, u32)) -> usize {
    let bits = bits(space);
    let (arr, pending) = match space {
        Space::Ctx => (&mut regs.ctx, &mut regs.pending),
        Space::Sh => (&mut regs.sh, &mut regs.pending),
        Space::Uc => (&mut regs.uc, &mut regs.pending),
    };
    let mut beyond = 0;
    for i in 0..n {
        let (o, v) = pair(i);
        let index = (o & 0xFFFF) as usize;
        match arr.get_mut(index) {
            Some(slot) => {
                *slot = v;
                if bit(bits, index) {
                    pending.note(space, index as u32);
                }
            }
            None => beyond += 1,
        }
    }
    beyond
}

/// `rperf-m2-int`'s SET packet loop (`set` per register).
fn base_set(regs: &mut Regs, space: Space, first: u32, vals: &[u32]) {
    for (k, &v) in vals.iter().enumerate() {
        let index = first + k as u32;
        let arr = regs.array_mut(space);
        if let Some(slot) = arr.get_mut(index as usize) {
            *slot = v;
            if attn(space, index) {
                regs.pending.note(space, index);
            }
        }
    }
}

/// The per-write route of `rperf-m2-int` plus the layout (piece cgcmdlayout): the layout registers have their bit in the attention bitmap, and a
/// write that takes the bit does a key probe and a call when it counts. Built here from the flag words (an approximation of that piece's loop).
fn per_write_layout_pairs(regs: &mut Regs, space: Space, bitmap: &[u64], n: usize, pair: impl Fn(usize) -> (u32, u32)) -> usize {
    let (arr, pending) = match space {
        Space::Ctx => (&mut regs.ctx, &mut regs.pending),
        Space::Sh => (&mut regs.sh, &mut regs.pending),
        Space::Uc => (&mut regs.uc, &mut regs.pending),
    };
    let mut beyond = 0;
    for i in 0..n {
        let (o, v) = pair(i);
        let index = (o & 0xFFFF) as usize;
        match arr.get_mut(index) {
            Some(slot) => {
                *slot = v;
                if bit(bitmap, index) {
                    let f = flag_word(space, index);
                    if f & REFUSED_BIT != 0 {
                        pending.note(space, index as u32);
                    }
                    if probe(f, v) != 0 {
                        pending.note_layout(space, index as u32, v);
                    }
                }
            }
            None => beyond += 1,
        }
    }
    beyond
}

/// The cost of the layout label per frame, in the real code (`apply_pairs` and `Regs::set_run`) against the write path of `rperf-m2-int` and against
/// the per-write layout route of piece cgcmdlayout, on a stream shaped like one 1-1 frame (383,839 writes, 81% by pair tables and 19% by SET packets).
/// Run in release: `cargo test -p dsport --release regdisp_bench -- --ignored --nocapture` (set `REGVALS` and `REGVALS_SAVE` for the saved values).
/// Prints ms per frame of each route and the blend; the lead compares them. Not a pass/fail test.
#[test]
#[ignore]
fn regdisp_bench() {
    use std::time::Instant;
    let n = 383_839usize;
    let sets = bench_stream(n, 6);
    let mut tables: Vec<(Space, Vec<(u32, u32)>)> = Vec::new();
    for (sp, first, vals) in &sets {
        match tables.last_mut() {
            Some((s, t)) if s == sp && t.len() < 23 => t.extend(vals.iter().enumerate().map(|(i, &v)| (first + i as u32, v))),
            _ => tables.push((*sp, vals.iter().enumerate().map(|(i, &v)| (first + i as u32, v)).collect())),
        }
    }
    let with_layout = |space: Space| -> Vec<u64> {
        let mut b = bits(space).to_vec();
        for e in entries() {
            if let Some((sp, i)) = space_of_addr(e.addr) && sp == space {
                b[i as usize >> 6] |= 1 << (i & 63);
            }
        }
        b
    };
    let maps = [(Space::Ctx, with_layout(Space::Ctx)), (Space::Sh, with_layout(Space::Sh)), (Space::Uc, with_layout(Space::Uc))];
    let best = |mut f: Box<dyn FnMut() + '_>| {
        let mut best = f64::MAX;
        for _ in 0..80 {
            let t = Instant::now();
            f();
            best = best.min(t.elapsed().as_secs_f64());
        }
        best * 1e3
    };
    let mut r = Regs::new();
    let base_p = best(Box::new(|| {
        for (sp, t) in &tables {
            base_pairs(&mut r, *sp, t.len(), |i| t[i]);
        }
        std::hint::black_box(&r);
    }));
    let cg_p = best(Box::new(|| {
        for (sp, t) in &tables {
            let m = &maps.iter().find(|m| m.0 == *sp).unwrap().1;
            per_write_layout_pairs(&mut r, *sp, m, t.len(), |i| t[i]);
        }
        std::hint::black_box(&r);
    }));
    let mine_p = best(Box::new(|| {
        for (sp, t) in &tables {
            r.apply_pairs(*sp, t);
        }
        std::hint::black_box(&r);
    }));
    let base_s = best(Box::new(|| {
        for (sp, first, vals) in &sets {
            base_set(&mut r, *sp, *first, vals);
        }
        std::hint::black_box(&r);
    }));
    let mine_s = best(Box::new(|| {
        for (sp, first, vals) in &sets {
            r.set_run(*sp, *first, vals.len() as u64 + 1, &|i| vals[i as usize - 1]);
        }
        std::hint::black_box(&r);
    }));
    let cg_s = best(Box::new(|| {
        for (sp, first, vals) in &sets {
            for (k, &v) in vals.iter().enumerate() {
                let index = first + k as u32;
                if r.array_mut(*sp).get_mut(index as usize).map(|s| *s = v).is_some() {
                    let m = &maps.iter().find(|m| m.0 == *sp).unwrap().1;
                    if bit(m, index as usize) {
                        let f = flag_word(*sp, index as usize);
                        if f & REFUSED_BIT != 0 {
                            r.pending.note(*sp, index);
                        }
                        if probe(f, v) != 0 {
                            r.pending.note_layout(*sp, index, v);
                        }
                    }
                }
            }
        }
        std::hint::black_box(&r);
    }));
    let blend = |p: f64, s: f64| 0.81 * p + 0.19 * s;
    println!("regdisp_bench pair tables (ms per frame of {n} writes): base {base_p:.4}, cgcmdlayout-like {cg_p:.4}, this piece {mine_p:.4}");
    println!("regdisp_bench SET packets (ms per frame of {n} writes): base {base_s:.4}, cgcmdlayout-like {cg_s:.4}, this piece {mine_s:.4}");
    println!(
        "regdisp_bench blend (81% pair tables, 19% SET): base {:.4}, cgcmdlayout-like {:.4}, this piece {:.4}; this piece over base {:+.4} ms per frame",
        blend(base_p, base_s),
        blend(cg_p, cg_s),
        blend(mine_p, mine_s),
        blend(mine_p, mine_s) - blend(base_p, base_s)
    );
}

/// Rows 109..112 (covpa): the four bits only GFX10's table names, PA_CL_VS_OUT_CNTL.USE_VTX_SHD_OBJPRIM_ID (bit 26 of 0x2881C), PA_SC_MODE_CNTL_0.SCALE_LINE_WIDTH_PAD
/// (bit 4 of 0x28A48), PA_SU_SMALL_PRIM_FILTER_CNTL.SRBSL_ENABLE (bit 5) and SC_1XMSAA_COMPATIBLE_DISABLE (bit 6) of 0x28830. Each is never refused: a game
/// write of 0 counts nothing, a write of 1 counts one `register_layout_one_table:<address>` and keeps its value (the console's own table is the reference, the
/// Vulkan result does not change); a write that sets none of them, as every write of the saved frames, counts nothing.
#[test]
fn covpa_the_gfx10_only_bits_are_counted_when_set_and_never_refused() {
    for (a, bit, game) in [(0x2881Cu32, 26u32, 0x0124_0000u32), (0x28A48, 4, 2), (0x28830, 5, 0), (0x28830, 6, 0)] {
        let label = format!("register_layout_one_table:{a:#X}");
        let e = entry_at(a).unwrap();
        assert_ne!(e.flags(1 << bit), 0, "{a:#x} bit {bit} is named by one table only");
        assert_eq!(e.flags(0), 0);
        // Zero counts nothing; one counts the address once and keeps the value; the game's word counts nothing.
        assert!(counted(a, 0).is_empty(), "{a:#x} zero");
        assert_eq!(counted(a, 1 << bit), one(label), "{a:#x} bit {bit}");
        assert!(counted(a, game).is_empty(), "{a:#x} the game's word {game:#x}");
    }
}
