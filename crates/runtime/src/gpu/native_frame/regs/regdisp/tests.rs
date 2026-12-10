use super::*;
use crate::gpu::native_frame::Skips;
use std::collections::BTreeMap;

fn files() -> [(Space, &'static [Range], usize); 3] {
    [(Space::Ctx, CTX_RANGES, CTX_DWORDS), (Space::Sh, SH_RANGES, SH_DWORDS), (Space::Uc, UC_RANGES, UC_DWORDS)]
}

fn lines(skips: &Skips) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    skips.add_into(&mut out);
    out
}

/// The class lines only (the layout labels, `register_layout_one_table:...`, are tested in `layout_tests.rs`).
fn class_lines(m: &BTreeMap<String, u64>) -> BTreeMap<String, u64> {
    m.iter().filter(|(k, _)| !k.starts_with(layout::NAME_PREFIX)).map(|(k, v)| (k.clone(), *v)).collect()
}

/// Writes `value` to the register at byte address `a` through the write path and folds the census lines.
fn write(a: u32, value: u32) -> (Regs, BTreeMap<String, u64>) {
    let mut r = Regs::new();
    let (space, index) = space_of_addr(a).expect("inside a window");
    assert!(r.set(space, index, value));
    assert_eq!(r.get(space, index), value, "a named register keeps the value written");
    let mut skips = Skips::default();
    fold(&mut r.pending, &mut skips);
    (r, lines(&skips))
}

fn first_with(class: Class) -> u32 {
    for (space, ranges, _) in files() {
        if let Some(r) = ranges.iter().find(|r| r.disp == Disp::Refused(class)) {
            return base(space) + 4 * u32::from(r.lo);
        }
    }
    panic!("no register of class {class:?}");
}

/// The table is a partition: sorted, disjoint, no gap, every dword of the context, SH and UCONFIG files in exactly one range.
#[test]
fn ranges_are_sorted_disjoint_and_cover_every_dword_of_each_file() {
    for (space, ranges, dwords) in files() {
        assert!(!ranges.is_empty());
        assert_eq!(ranges[0].lo, 0, "{space:?} starts at dword 0");
        assert_eq!(usize::from(ranges.last().unwrap().hi), dwords - 1, "{space:?} ends at its last dword");
        for w in ranges.windows(2) {
            assert!(w[0].lo <= w[0].hi && w[1].lo <= w[1].hi);
            assert_eq!(u32::from(w[0].hi) + 1, u32::from(w[1].lo), "{space:?}: {:?} then {:?} leave a gap or overlap", w[0], w[1]);
            assert_ne!(w[0].disp, w[1].disp, "{space:?}: equal neighbours are one range ({:?})", w[0]);
        }
        for i in 0..dwords as u32 {
            let r = range_of(space, i).unwrap_or_else(|| panic!("{space:?} dword {i:#x} has no range"));
            assert!(u32::from(r.lo) <= i && i <= u32::from(r.hi));
        }
        assert!(range_of(space, dwords as u32).is_none(), "past the file there is no range");
    }
}

/// The attention bitmap is the refused set and nothing else (3,200 bytes in all): the registers with a layout entry have no bit of their own (the
/// layout label is probed in the batch loops, `layout_tests.rs`), and the flag word the batch loops read has the refused bit exactly there.
#[test]
fn the_bitmap_equals_the_refused_set() {
    let bytes: usize = [Space::Ctx, Space::Sh, Space::Uc].iter().map(|&s| bits(s).len() * 8).sum();
    assert_eq!(bytes, 3200);
    let mut refused = 0;
    for (space, _, dwords) in files() {
        for i in 0..dwords as u32 {
            let want = matches!(range_of(space, i).unwrap().disp, Disp::Refused(_));
            assert_eq!(attn(space, i), want, "{space:?} dword {i:#x}");
            assert_eq!(super::flag_word(space, i as usize) & super::REFUSED_BIT != 0, want, "{space:?} dword {i:#x}");
            refused += usize::from(want);
        }
        assert!(!attn(space, dwords as u32), "past the file there is no bit");
        assert!(!attn(space, u32::MAX));
        assert_eq!(super::flag_word(space, dwords), 0, "past the file there is no flag word");
    }
    assert!(refused > 20_000 && refused < 25_600, "{refused}");
}

/// One write per class names it with its address; the register keeps the value (named, never dropped, never defaulted).
#[test]
fn one_write_per_class_names_it_with_its_address() {
    let cases = [
        (Class::Reserved, 0x2836C),
        (Class::NotCommandState, 0x28360),
        (Class::KernelOnly, 0x30000 + 4 * u32::from(UC_RANGES.iter().find(|r| r.disp == Disp::Refused(Class::KernelOnly)).unwrap().lo)),
        (Class::PerfCounter, 0x34000),
        (Class::ValueUnsourced, 0x30928),
        (Class::Unlisted, 0xB000),
    ];
    for (class, a) in cases {
        assert_eq!(class_of_addr(a), Some(class), "{a:#x}");
        let (_, got) = write(a, 0x1234_5678);
        let got = class_lines(&got);
        assert_eq!(got.len(), 1, "{class:?}: {got:?}");
        assert_eq!(got.get(&format!("{}_{:#07X}", class.name(), a)), Some(&1), "{got:?}");
    }
    // The names read like the census lines the plan lists.
    assert_eq!(name_of(Class::ValueUnsourced, 0x30928), "reg_value_unsourced_0x30928");
    assert_eq!(name_of(Class::Unlisted, 0xB000), "reg_unlisted_0x0B000");
    // Every class a register can have has a register in the table.
    for c in Class::IN_FILE {
        assert_eq!(class_of_addr(first_with(c)), Some(c));
    }
}

/// Every value of the register is named alike: the table does not look at the value.
#[test]
fn every_value_of_a_refused_register_is_named_alike() {
    for a in [0x2836C, 0x283AC, 0x30B4C, 0xBA00, 0x30928] {
        for v in [0, 1, 0x2000, 0xFF00_FF00, 0x8000_0000, u32::MAX] {
            let (_, got) = write(a, v);
            let got = class_lines(&got);
            assert_eq!(got.values().sum::<u64>(), 1, "{a:#x} value {v:#x}: {got:?}");
        }
    }
}

/// Must change nothing: a write to an Applied, Gated or NoEffect register leaves the file as it was written and names nothing.
#[test]
fn a_write_to_an_applied_gated_or_no_effect_register_names_nothing() {
    let mut seen = [false; 3];
    for (space, ranges, _) in files() {
        for r in ranges {
            let kind = match r.disp {
                Disp::Applied(_) => 0,
                Disp::Gated(_) => 1,
                Disp::NoEffect(_) => 2,
                Disp::Refused(_) => continue,
            };
            seen[kind] = true;
            for i in [u32::from(r.lo), u32::from(r.hi)] {
                let mut regs = Regs::new();
                assert!(regs.set(space, i, 0xABCD_0123));
                // A register with a layout entry may count a layout label (`layout_tests.rs`); no class line either way.
                let layout_hit = layout::flags(space, i, 0xABCD_0123) != 0;
                assert_eq!(regs.pending.is_empty(), !layout_hit, "{space:?} dword {i:#x} {:?}", r.disp);
                let mut want = Regs::new();
                want.array_mut(space)[i as usize] = 0xABCD_0123;
                assert_eq!((&regs.ctx, &regs.sh, &regs.uc), (&want.ctx, &want.sh, &want.uc));
                let mut skips = Skips::default();
                fold(&mut regs.pending, &mut skips);
                assert!(lines(&skips).keys().all(|k| k.starts_with(layout::NAME_PREFIX)), "{:?}", lines(&skips));
            }
        }
    }
    assert_eq!(seen, [true; 3], "the table holds all three kinds");
    // The CHKSUM registers the saves write every frame (PAL supportSpp) and the compute one.
    for a in [0xB018, 0xB114, 0xB200, 0xB400, 0xB8A8] {
        assert_eq!(disp_of_addr(a), Disp::NoEffect(NoEffect::Chksum), "{a:#x}");
        assert!(class_lines(&write(a, 0x55).1).is_empty());
    }
}

/// PA_SC_TILE_STEERING_OVERRIDE (0x2835C) is the card's own layout: NoEffect, label `register_device_tuning`. Any value written, before or after a
/// CLEAR_STATE, names nothing and changes nothing the draw proof reads (no draw applies it); the registers beside it keep their class.
#[test]
fn the_tile_steering_override_is_no_effect_device_tuning_and_a_write_changes_nothing() {
    assert_eq!(disp_of_addr(0x2835C), Disp::NoEffect(NoEffect::DeviceTuning));
    assert_eq!(NoEffect::DeviceTuning.label(), Some("register_device_tuning"));
    assert_eq!(NoEffect::Chksum.label(), None);
    // Its neighbours are as they were: PA_SC_SCREEN_EXTENT_CONTROL applied, the unnamed registers after it refused.
    assert_eq!(disp_of_addr(0x28358), Disp::Applied("R7"));
    assert_eq!(disp_of_addr(0x28360), Disp::Refused(Class::NotCommandState));
    for v in [0, 1, 0x2A00_126A, 0xFFFF_FFFF] {
        // (The register layout label of a value that sets a bit only one table defines is its own count, not a class line: `class_lines`.)
        assert!(class_lines(&write(0x2835C, v).1).is_empty(), "{v:#x}");
        // After a CLEAR_STATE it holds AMD's reset value (0) and is proven by it; written, the game's value; either way the proof of every other
        // register is as it was, and no draw applies it (it is in no `DRAW_CTX` entry).
        let i = (0x2835C - CTX_BASE) / 4;
        let mut r = Regs::new();
        r.clear_context();
        let mut ctx = r.proof.ctx;
        assert_eq!((r.get(Space::Ctx, i), r.proven(Space::Ctx, i), r.proof.reset_test(i)), (0, true, true));
        r.set(Space::Ctx, i, v);
        assert_eq!((r.get(Space::Ctx, i), r.proven(Space::Ctx, i), r.proof.reset_test(i)), (v, true, false));
        ctx[(i / 64) as usize] |= 1 << (i % 64);
        assert_eq!((r.proof.ctx, r.proof.written(Space::Ctx, i)), (ctx, true));
        assert!(super::super::regvalid::DRAW_CTX.iter().all(|e| e.addr != 0x2835C));
    }
}

/// A LOAD_*_REG pair table goes through the same test: the same names as the SET path, an index past the file counted and dropped.
#[test]
fn a_pair_table_names_its_refused_registers_and_counts_an_index_past_the_file() {
    let table: [(u32, u32); 5] = [(0xDB, 7), (0x10, 9), (0x92, 3), (0xFFFF, 1), (CTX_DWORDS as u32, 1)];
    let mut by_pairs = Regs::new();
    let beyond = apply_pairs(&mut by_pairs, Space::Ctx, table.len(), |i| table[i]);
    assert_eq!(beyond, 2, "0xFFFF and the first dword past the file");
    let mut by_set = Regs::new();
    for &(o, v) in &table {
        by_set.set(Space::Ctx, o, v);
    }
    assert_eq!(by_pairs.ctx, by_set.ctx);
    let (mut a, mut b) = (Skips::default(), Skips::default());
    fold(&mut by_pairs.pending, &mut a);
    fold(&mut by_set.pending, &mut b);
    assert_eq!(lines(&a), lines(&b));
    assert_eq!(
        lines(&a).keys().cloned().collect::<Vec<_>>(),
        vec!["reg_reserved_0x2836C".to_string(), "reg_value_unsourced_0x28248".to_string(), "register_layout_one_table:0x2836C".to_string()]
    );
    // The offset word's high half is not part of the register index.
    let mut r = Regs::new();
    assert_eq!(apply_pairs(&mut r, Space::Sh, 1, |_| (0x1_0000 | 0x280, 5)), 0);
    assert_eq!(r.sh[0x280], 5);
    assert!(!r.pending.is_empty());
}

/// reg_beyond_file: a register index or address outside the file is not in any window and is not written.
#[test]
fn an_index_or_address_outside_the_windows_is_beyond_the_file() {
    let mut r = Regs::new();
    for (space, dwords) in [(Space::Ctx, CTX_DWORDS), (Space::Sh, SH_DWORDS), (Space::Uc, UC_DWORDS)] {
        assert!(!r.set(space, dwords as u32, 1), "{space:?}");
        assert!(!r.set(space, u32::MAX, 1));
    }
    assert!(r.pending.is_empty(), "a write that is not in the file names no register");
    for a in [0, 0xAFFC, 0xC000, 0x27FFC, 0x40000, 0x7000_0000, u32::MAX] {
        assert_eq!(space_of_addr(a), None, "{a:#x}");
        assert_eq!(disp_of_addr(a), Disp::Refused(Class::BeyondFile), "{a:#x}");
        assert_eq!(class_of_addr(a), Some(Class::BeyondFile));
        assert!(!r.write_by_addr(a, 1) || (1..=0xFFFF).contains(&a), "{a:#x}");
        assert_eq!(r.by_addr(a), 0);
    }
    // The window edges are inside.
    for a in [0xB000, 0xBFFC, 0x28000, 0x2FFFC, 0x30000, 0x3FFFC] {
        assert!(space_of_addr(a).is_some(), "{a:#x}");
        assert_ne!(class_of_addr(a), Some(Class::BeyondFile));
    }
    assert_eq!(Class::BeyondFile.name(), "reg_beyond_file");
    assert_eq!(BEYOND_FILE_PAIR_DETAIL, 4);
}

/// Seed pass: a seeded file names every refused register that holds a nonzero value, once, and nothing that is zero or not refused.
#[test]
fn the_seed_pass_names_nonzero_refused_registers_only() {
    let mut r = Regs::new();
    r.ctx[0xDB] = 0x2000; // CONTEXT_RESERVED_REG0 (row 0382, 0441, 0448, 0495, 0509, 0537)
    r.ctx[0xEB] = 0xFF00_FF00; // unnamed 0x283AC (row 0496)
    r.ctx[0xEC] = 0x1_0000; // unnamed 0x283B0
    r.ctx[0xDC] = 0; // CONTEXT_RESERVED_REG1: zero, not named
    r.uc[0x2D3] = 0x7; // unnamed 0x30B4C (row 0429)
    r.sh[0x10C] = 5; // gated HS user data: not named
    r.ctx[0x10] = 5; // applied: not named
    seed_pass(&mut r);
    let mut skips = Skips::default();
    fold(&mut r.pending, &mut skips);
    let got = lines(&skips);
    let want: BTreeMap<String, u64> = [("reg_reserved_0x2836C", 1), ("reg_unlisted_0x283AC", 1), ("reg_unlisted_0x283B0", 1), ("reg_unlisted_0x30B4C", 1)]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    assert_eq!(got, want);
    // An all-zero file names nothing.
    let mut z = Regs::new();
    seed_pass(&mut z);
    assert!(z.pending.is_empty());
}

/// The clear-state values the context file is reset to: the refused ones among them are named by the clear's own writes.
#[test]
fn clear_context_names_the_refused_registers_among_its_defaults() {
    let mut r = Regs::new();
    r.clear_context();
    let mut skips = Skips::default();
    fold(&mut r.pending, &mut skips);
    let got = lines(&skips);
    assert!(got.keys().all(|k| !k.starts_with(layout::NAME_PREFIX)), "a clear-state default is not a layout write: {got:?}");
    let mut want = BTreeMap::new();
    for &(i, _) in &super::super::regvalid::console::clear_state().words {
        let i = u32::from(i);
        if let Some(c) = class_of_addr(CTX_BASE + 4 * i) {
            *want.entry(name_of(c, CTX_BASE + 4 * i).to_string()).or_insert(0) += 1;
        }
    }
    assert_eq!(got, want);
    // The nonzero defaults the table names: the unnamed pair 0x283AC and 0x283B0.
    for n in ["reg_unlisted_0x283AC", "reg_unlisted_0x283B0"] {
        assert!(got.contains_key(n), "{n} in {got:?}");
    }
    // The reserved register 0x2836C is named by the console's default tables with two values (0 and 0x2000): it has no one console value
    // (`regvalid_console.rs`), the clear stores none and so counts none.
    assert!(!got.contains_key("reg_reserved_0x2836C"), "{got:?}");
    assert_eq!(CLEAR_STATE_VALUES_UNSOURCED, "clear_state_values_unsourced");
}

/// The default-table registers of the owner's list (agc rows 0382 to 0537): each is classed, and the classes are the ones the rows name.
#[test]
fn the_agc_default_table_registers_of_the_listed_rows_have_their_classes() {
    use crate::hle::libs::agc_defaults::{INTERNAL, PUBLIC};
    // (table, first register index, run length, class)
    let rows: [(u32, u32, u32, Class, &str); 14] = [
        (0, 0x0DB, 1, Class::Reserved, "0382/0441/0448/0495/0509/0537 CONTEXT_RESERVED_REG0"),
        (2, 0x384, 1, Class::Unlisted, "0397"),
        (2, 0x0A2, 1, Class::Reserved, "0418/0421 UCONFIG_RESERVED_REG0"),
        (2, 0x383, 1, Class::Unlisted, "0428"),
        (2, 0x2C4, 16, Class::Unlisted, "0429"),
        (2, 0x2E4, 8, Class::Unlisted, "0435"),
        (0, 0x0F0, 1, Class::Unlisted, "0437"),
        (0, 0x0F1, 2, Class::Unlisted, "0443"),
        (0, 0x006, 1, Class::Unlisted, "0445"),
        (2, 0x2BC, 4, Class::Unlisted, "0458"),
        (2, 0x035, 8, Class::Unlisted, "0462"),
        (1, 0x280, 1, Class::Reserved, "0464 SH_RESERVED_REG0"),
        (0, 0x0EB, 2, Class::Unlisted, "0496 UNNAMED_CTX"),
        (2, 0x248, 1, Class::Unlisted, "0488"),
    ];
    let base_of = |t: u32| match t {
        0 | 3 => CTX_BASE,
        1 => SH_BASE,
        _ => UC_BASE,
    };
    for (t, first, n, class, row) in rows {
        // The table the game queries holds the run (a def of that table starting at that register index).
        let held = PUBLIC.iter().chain(INTERNAL).any(|d| d.table() == t && d.regs.first().is_some_and(|r| r.0 == first) && d.regs.len() as u32 == n);
        assert!(held, "row {row}: the default table has no run of {n} at {first:#x} in table {t}");
        for i in first..first + n {
            let a = base_of(t) + 4 * i;
            assert_eq!(class_of_addr(a), Some(class), "row {row} register {i:#x} at {a:#x}: {:?}", disp_of_addr(a));
        }
    }
    // reg0x2bb (0497) and reg0x26c (0528): classed too.
    assert!(class_of_addr(UC_BASE + 4 * 0x2BB).is_some());
    assert!(class_of_addr(CTX_BASE + 4 * 0x26C).is_some());
    // CHKSUM_HS (0517) has no effect; COMPUTE_DESTINATION_EN_SE1/SE3 (0532, 0533) are not command state.
    assert_eq!(disp_of_addr(SH_BASE + 4 * 0x100), Disp::NoEffect(NoEffect::Chksum));
    assert_eq!(class_of_addr(SH_BASE + 4 * 0x217), Some(Class::NotCommandState));
    assert_eq!(class_of_addr(SH_BASE + 4 * 0x21A), Some(Class::NotCommandState));
}

/// The registers the saves write that the table names, by row: GE_INDX_OFFSET (value unsourced), the CHKSUM and VS user data (no effect, gated),
/// COHER_DEST_BASE, CP_SCRATCH_INDEX (not command state).
#[test]
fn the_registers_the_saves_write_have_the_dispositions_the_plan_gives() {
    assert_eq!(disp_of_addr(0x30928), Disp::Refused(Class::ValueUnsourced)); // GE_INDX_OFFSET
    for a in [0x281E8, 0x281F8, 0x281FC, 0x28248, 0x2824C] {
        assert_eq!(class_of_addr(a), Some(Class::ValueUnsourced), "COHER_DEST_BASE* {a:#x}");
    }
    assert_eq!(disp_of_addr(0xB130), Disp::Gated(Gate::Vs)); // SPI_SHADER_USER_DATA_VS_0
    assert_eq!(disp_of_addr(0xB1AC), Disp::Gated(Gate::Vs));
    assert_eq!(disp_of_addr(0xB540), Disp::Gated(Gate::Ls)); // SPI_SHADER_USER_DATA_LS_4
    assert_eq!(disp_of_addr(0x28080), Disp::Gated(Gate::BorderColor)); // TA_BC_BASE_ADDR
    assert_eq!(disp_of_addr(0x30940), Disp::Gated(Gate::Hs)); // VGT_TF_MEMORY_BASE
    assert_eq!(disp_of_addr(0x30904), Disp::Gated(Gate::GsLegacy)); // VGT_GSVS_RING_SIZE
    assert_eq!(class_of_addr(0x28368), Some(Class::NotCommandState)); // CP_VMID
    assert_eq!(class_of_addr(0x28A80), Some(Class::NotCommandState)); // WD_ENHANCE
    assert!(range_of(Space::Uc, 0x34000 / 4 - 0x30000 / 4).is_some_and(|r| r.disp == Disp::Refused(Class::PerfCounter)));
    // Whole perf range 0x34000..0x37FFF is perf counters, nothing else.
    for i in 0x1000..0x2000 {
        assert_eq!(range_of(Space::Uc, i).unwrap().disp, Disp::Refused(Class::PerfCounter), "{i:#x}");
    }
}

/// The census fold is once per command buffer: counts add up and the pending list is empty after.
#[test]
fn fold_adds_counts_and_empties_the_pending_list() {
    let mut r = Regs::new();
    for _ in 0..19 {
        r.set(Space::Uc, 0x24A, 0); // GE_INDX_OFFSET, as the saves write it
    }
    r.set(Space::Sh, 0, 1);
    let mut skips = Skips::default();
    fold(&mut r.pending, &mut skips);
    assert!(r.pending.is_empty());
    assert_eq!(lines(&skips).get("reg_value_unsourced_0x30928"), Some(&19));
    assert_eq!(count(&skips, Class::ValueUnsourced), 19);
    assert_eq!(count(&skips, Class::Unlisted), 1);
    fold(&mut r.pending, &mut skips);
    assert_eq!(count(&skips, Class::ValueUnsourced), 19, "a second fold adds nothing");
}
