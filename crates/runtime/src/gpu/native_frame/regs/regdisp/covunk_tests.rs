//! Piece covunk: the registers no AMD register database names (rows COVUNK-0001 .. 0055): `CONTEXT_RESERVED_REG0/1` (gfx103.json names them with no
//! `type_ref`), the `UNNAMED_CTX`, `UNNAMED_SH` and `UNNAMED_UCONFIG` offsets (no name in Mesa gfx10.json, gfx103.json or Linux
//! gc_10_3_0_offset.h) and `CP_SCRATCH_INDEX` (gfx103.json `CP_CPC_SCRATCH_INDEX`: SCRATCH_INDEX [8:0], SCRATCH_INDEX_64BIT_MODE [31]).
//!
//! Rule U1: a write of any 32-bit value is kept as written, proven and counted under its census name; no decode reads it, so no draw or dispatch
//! depends on it. A register-form read gives back the word the game wrote (tested through the reader in `tests/covunk.rs`). Each rule has a case where
//! it must change nothing (an applied register).

use super::*;
use crate::gpu::native_frame::Skips;
use std::collections::BTreeMap;

fn files() -> [(Space, usize); 3] {
    [(Space::Ctx, CTX_DWORDS), (Space::Sh, SH_DWORDS), (Space::Uc, UC_DWORDS)]
}

/// The values: all clear, all set, the two alternating patterns, and the values the saves hold in force (REG0 0x2000, the clear image words, a float).
const VALUES: [u32; 9] = [0, 0xFFFF_FFFF, 0x5555_5555, 0xAAAA_AAAA, 0x2000, 0xFF00_FF00, 0x0001_0000, 0x42B7_7069, 1];

/// Every address of the rows, window by window (rows 0001, 0004 .. 0055).
pub(in crate::gpu::native_frame) fn row_addresses() -> Vec<u32> {
    let mut v: Vec<u32> = vec![
        0x2836C, 0x28370, 0x283AC, 0x283B0, 0x29334, 0x29560, 0x29800, 0x2A100, 0x2B120, 0x2C000, 0x2D000, 0x2D020, 0x2D800, 0x2D8D8, 0x2D964,
        0x2DA24, 0x2E800, 0x2F000, 0x2FB38, 0x2FF60,
        0xB000, 0xB0E0, 0xB0F4, 0xB108, 0xB384, 0xB5C0, 0xB5E0, 0xB9B4, 0xBA9C, 0xBB64, 0xBB6C, 0xBB7C, 0xBBC0, 0xBBC4, 0xBBCC, 0xBC08, 0xBCC0,
        0xBCD0, 0xBCF4, 0xBD80, 0xBE80, 0xBF38, 0xBF54,
        0x306CC, 0x306D0, 0x306D8, 0x306E0, 0x30708, 0x3070C, 0x30714, 0x307FC, 0x3080C, 0x30814, 0x30A44, 0x30A6C, 0x30B4C, 0x30B54,
    ];
    v.extend((0x30644u32..=0x306C0).step_by(4));
    v
}

/// The census name a write to `a` counts under: reserved for the two `CONTEXT_RESERVED_REG` registers, unlisted for the rest.
pub(in crate::gpu::native_frame) fn census_class(a: u32) -> Class {
    if matches!(a, 0x2836C | 0x28370) { Class::Reserved } else { Class::Unlisted }
}

fn class_lines_of(r: &mut Regs) -> BTreeMap<String, u64> {
    let mut skips = Skips::default();
    fold(&mut r.pending, &mut skips);
    let mut out = BTreeMap::new();
    skips.add_into(&mut out);
    out.into_iter().filter(|(k, _)| !k.starts_with(layout::NAME_PREFIX)).collect()
}

/// The 87 unnamed offsets are in the table as `Unlisted` (the 2 CONTEXT_RESERVED registers as `Reserved`); CP_SCRATCH_INDEX is `NotCommandState`.
/// Neither class is `Applied`, `Gated` or `NoEffect`: no decode reads them (the table's bit is set for every one).
#[test]
fn covunk_every_row_address_is_in_the_class_the_rule_expects() {
    let all = row_addresses();
    assert_eq!(all.len(), 20 + 23 + 46, "the rows' registers (the two CONTEXT_RESERVED ones and 87 unnamed offsets): {}", all.len());
    for &a in &all {
        assert_eq!(class_of_addr(a), Some(census_class(a)), "{a:#x}");
        let (space, index) = space_of_addr(a).expect("inside a window");
        assert!(attn(space, index), "{a:#x}: the table's bit is set");
        assert!(matches!(disp_of_addr(a), Disp::Refused(Class::Unlisted | Class::Reserved)), "{a:#x}");
    }
    assert_eq!(class_of_addr(0x3023C), Some(Class::NotCommandState));
    // Must change nothing: an applied register is not in these classes.
    for a in [0x28000u32, 0x28C60, 0xB900] {
        assert_eq!(class_of_addr(a), None, "{a:#x}");
    }
}

/// Rule U1 at the register file: every value of every row address is kept as written by `set`, by `write_by_addr`, by a pair table and by a seed,
/// is proven, and is counted once under the census name of its class (`reg_unlisted_0x...` or `reg_reserved_0x...`); the other registers are
/// untouched. A pair table with an entry past the file writes nothing and counts nothing.
#[test]
fn covunk_every_write_form_keeps_and_names() {
    for a in row_addresses() {
        let (space, index) = space_of_addr(a).expect("inside a window");
        let name = name_of(census_class(a), a);
        for &v in &VALUES {
            let want: BTreeMap<String, u64> = [(name.to_string(), 1u64)].into_iter().collect();
            // set, one write.
            let mut r = Regs::unwritten();
            assert!(r.set(space, index, v));
            assert_eq!((r.get(space, index), r.by_addr(a), r.proven(space, index), r.proven_addr(a)), (v, v, true, true), "{a:#x} {v:#x} set");
            assert_eq!(class_lines_of(&mut r), want, "{a:#x} {v:#x} set");
            // write_by_addr (WRITE_DATA and COPY_DATA register destinations).
            let mut r = Regs::unwritten();
            assert!(r.write_by_addr(a, v));
            assert_eq!((r.by_addr(a), r.proven_addr(a)), (v, true), "{a:#x} {v:#x} write_by_addr");
            assert_eq!(class_lines_of(&mut r), want, "{a:#x} {v:#x} write_by_addr");
            // A pair table (the LOAD_*_REG packets): the value is kept, the neighbour is not touched and not proven.
            let mut r = Regs::unwritten();
            let other = if index == 0 { 1 } else { index - 1 };
            let before = r.get(space, other);
            assert!(r.apply_pairs(space, &[(index, v)]));
            assert_eq!((r.get(space, index), r.proven(space, index)), (v, true), "{a:#x} {v:#x} pair");
            assert_eq!((r.get(space, other), r.proven(space, other)), (before, false), "{a:#x} {v:#x} pair neighbour");
            assert_eq!(class_lines_of(&mut r), want, "{a:#x} {v:#x} pair");
            // A pair table with an entry past the file: nothing written, nothing counted.
            let mut r = Regs::unwritten();
            let past = match space { Space::Ctx => CTX_DWORDS, Space::Sh => SH_DWORDS, Space::Uc => UC_DWORDS } as u32;
            assert!(!r.apply_pairs(space, &[(index, v), (past, 1)]));
            assert_eq!((r.get(space, index), r.proven(space, index)), (0, false), "{a:#x} {v:#x} refused table");
            assert!(class_lines_of(&mut r).is_empty(), "{a:#x} {v:#x} refused table");
        }
    }
}
