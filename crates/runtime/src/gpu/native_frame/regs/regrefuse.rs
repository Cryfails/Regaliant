//! Named refusals of register writes no round reads: `reg_reserved`, `reg_unlisted`, `reg_not_command_state`.
//!
//! A write to one of these registers is stored (the register file keeps what was written, like every register), and the write is
//! named by class and byte address in the census (a refusal by name, never a default, never silent). It does not stop a draw: the
//! draw-level strictness stays with the decodes that read a register, and no decode reads these.
//!
//! The classes (the regdisp table's classes; the sources are the names and shadow ranges of AMD-authored open code, the Mesa
//! register database `gfx103.json` and `ac_shadowed_regs.c`):
//! * `reg_reserved`: CONTEXT_RESERVED_REG0/1, SH_RESERVED_REG0/1, UCONFIG_RESERVED_REG0/1. The register database names them
//!   reserved and gives them no field and no meaning; no source defines what a write to one does.
//! * `reg_not_command_state`: a register the database names that is outside the command-state shadow ranges
//!   (`Gfx10ShShadowRange`, `Gfx10CsShShadowRange` ...): here COMPUTE_DESTINATION_EN_SE1 and _SE3 (the compute dispatch's
//!   shader-engine enables are not part of the shadowed command state a Vulkan queue re-emits).
//! * `reg_unlisted`: an address with no row and no name in any saved source: the default-table registers the title looks up
//!   (the Agc register-default tables, `hle/libs/agc_defaults.rs`) whose offsets the coverage list has no row for and the saved
//!   command streams never write.
//!
//! Cost per register write: one bit test (`attn`, a compile-time table: 3,200 bytes in all, no allocation, no lock). The cold path
//! (a write to one of the refused addresses: never in a saved frame) records `(class, address)` once in a short list with a count.
//! The list is folded into the census once per submission by whoever drains it (`Regs::take_refused`), not per write. No GPU
//! work, no per-draw cost.

use super::{Space, CTX_BASE, CTX_DWORDS, SH_BASE, SH_DWORDS, UC_BASE, UC_DWORDS};

/// Why a register write is refused by name.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Class {
    Reserved,
    Unlisted,
    NotCommandState,
}

impl Class {
    /// The census name of the class.
    pub const fn name(self) -> &'static str {
        match self {
            Class::Reserved => "reg_reserved",
            Class::Unlisted => "reg_unlisted",
            Class::NotCommandState => "reg_not_command_state",
        }
    }
}

/// One refused run of registers: byte addresses `lo..=hi` (the address of the last dword), the rows it closes.
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    pub lo: u32,
    pub hi: u32,
    pub class: Class,
    pub rows: &'static str,
}

const fn e(lo: u32, hi: u32, class: Class, rows: &'static str) -> Entry {
    Entry { lo, hi, class, rows }
}

use Class::{NotCommandState as Ncs, Reserved as Res, Unlisted as Unl};

/// Context registers (0x28000..), sorted and disjoint.
pub const CTX: &[Entry] = &[
    // The register-default table of type 0x3548F523 serves one register at index 0x006; no row, no name.
    e(0x28018, 0x28018, Unl, "agc-0445"),
    // CONTEXT_RESERVED_REG0/1 (gfx103.json), COVERAGE ctx-0234.
    e(0x2836C, 0x28370, Res, "ctx-0234 agc-0382 agc-0441 agc-0448 agc-0495 agc-0509 agc-0537"),
    // Types 0x1B917652 (one register, index 0x0F0) and 0x033F1EFF (two, from index 0x0F1).
    e(0x283C0, 0x283C8, Unl, "agc-0437 agc-0443"),
    // Internal type 0x31F34B9F, one register at index 0x26C.
    e(0x289B0, 0x289B0, Unl, "agc-0528"),
];

/// SH registers (0xB000..), sorted and disjoint.
pub const SH: &[Entry] = &[
    // COMPUTE_DESTINATION_EN_SE1 (sh-0250) and _SE3 (sh-0254): named by the Linux register headers, not shadowed command state.
    e(0xB85C, 0xB85C, Ncs, "sh-0250 agc-0533"),
    e(0xB868, 0xB868, Ncs, "sh-0254 agc-0532"),
    // SH_RESERVED_REG0/1, COVERAGE sh-0292, sh-0293.
    e(0xBA00, 0xBA04, Res, "sh-0292 sh-0293 agc-0464"),
];

/// UCONFIG registers (0x30000..), sorted and disjoint.
pub const UC: &[Entry] = &[
    // Type 0x4CC673A0: a run of eight registers from index 0x035.
    e(0x300D4, 0x300F0, Unl, "agc-0462"),
    // UCONFIG_RESERVED_REG0/1, COVERAGE sh-0504, sh-0505.
    e(0x30288, 0x3028C, Res, "sh-0504 sh-0505 agc-0418 agc-0421"),
    // Type 0x7620F1E9: one register at index 0x248.
    e(0x30920, 0x30920, Unl, "agc-0488"),
    // Types 0x8C0923DA (one, index 0x2BB) and 0x4626B750 (four, from index 0x2BC).
    e(0x30AEC, 0x30AEC, Unl, "agc-0497"),
    e(0x30AF0, 0x30AFC, Unl, "agc-0458"),
    // Type 0x195D37D2: a run of eight registers from index 0x2E4.
    e(0x30B90, 0x30BAC, Unl, "agc-0435"),
    // Types 0xF6D8A76E (index 0x383, default 0x40000040) and 0xBB8DF494 (index 0x384).
    e(0x30E0C, 0x30E0C, Unl, "agc-0428"),
    e(0x30E10, 0x30E10, Unl, "agc-0397"),
];

/// The table of a space.
pub const fn table(space: Space) -> &'static [Entry] {
    match space {
        Space::Ctx => CTX,
        Space::Sh => SH,
        Space::Uc => UC,
    }
}

const fn base(space: Space) -> u32 {
    match space {
        Space::Ctx => CTX_BASE,
        Space::Sh => SH_BASE,
        Space::Uc => UC_BASE,
    }
}

/// One bit per dword of a file: set for a refused register. Built at compile time from the table.
const fn build<const WORDS: usize>(entries: &[Entry], base: u32) -> [u64; WORDS] {
    let mut bits = [0u64; WORDS];
    let mut i = 0;
    while i < entries.len() {
        let mut a = entries[i].lo;
        while a <= entries[i].hi {
            let d = ((a - base) / 4) as usize;
            bits[d / 64] |= 1 << (d % 64);
            a += 4;
        }
        i += 1;
    }
    bits
}

static ATTN_CTX: [u64; CTX_DWORDS / 64] = build(CTX, CTX_BASE);
static ATTN_SH: [u64; SH_DWORDS / 64] = build(SH, SH_BASE);
static ATTN_UC: [u64; UC_DWORDS / 64] = build(UC, UC_BASE);

/// Whether register `index` (dword index) of `space` is refused by name. The hot path: one load and one bit test.
#[inline(always)]
pub fn attn(space: Space, index: u32) -> bool {
    let bits: &[u64] = match space {
        Space::Ctx => &ATTN_CTX,
        Space::Sh => &ATTN_SH,
        Space::Uc => &ATTN_UC,
    };
    bits.get(index as usize / 64).is_some_and(|w| w >> (index % 64) & 1 != 0)
}

/// The class of register `index` of `space`, `None` when it is not refused here. Cold path (a binary search of the table).
pub fn class_of(space: Space, index: u32) -> Option<Class> {
    let addr = base(space) + index * 4;
    let t = table(space);
    let at = t.partition_point(|x| x.hi < addr);
    t.get(at).filter(|x| x.lo <= addr).map(|x| x.class)
}

/// The byte address of register `index` of `space`.
pub const fn address(space: Space, index: u32) -> u32 {
    base(space) + index * 4
}

/// Every refused register: `(space, dword index)`, for a pass over a register file that was filled without `Regs::set`.
pub fn registers() -> impl Iterator<Item = (Space, u32)> {
    [Space::Ctx, Space::Sh, Space::Uc].into_iter().flat_map(|s| {
        table(s).iter().flat_map(move |x| (x.lo..=x.hi).step_by(4).map(move |a| (s, (a - base(s)) / 4)))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::regs::Regs;

    /// The rows this piece closes: (list row, space, byte address, class).
    const ROWS: &[(&str, Space, u32, Class)] = &[
        ("agc-0397", Space::Uc, 0x30E10, Unl),
        ("agc-0418", Space::Uc, 0x30288, Res),
        ("agc-0421", Space::Uc, 0x30288, Res),
        ("agc-0428", Space::Uc, 0x30E0C, Unl),
        ("agc-0435", Space::Uc, 0x30B90, Unl),
        ("agc-0435", Space::Uc, 0x30BAC, Unl),
        ("agc-0437", Space::Ctx, 0x283C0, Unl),
        ("agc-0443", Space::Ctx, 0x283C4, Unl),
        ("agc-0443", Space::Ctx, 0x283C8, Unl),
        ("agc-0445", Space::Ctx, 0x28018, Unl),
        ("agc-0458", Space::Uc, 0x30AF0, Unl),
        ("agc-0458", Space::Uc, 0x30AFC, Unl),
        ("agc-0462", Space::Uc, 0x300D4, Unl),
        ("agc-0462", Space::Uc, 0x300F0, Unl),
        ("agc-0464", Space::Sh, 0xBA00, Res),
        ("agc-0488", Space::Uc, 0x30920, Unl),
        ("agc-0497", Space::Uc, 0x30AEC, Unl),
        ("agc-0528", Space::Ctx, 0x289B0, Unl),
        ("agc-0532", Space::Sh, 0xB868, Ncs),
        ("agc-0533", Space::Sh, 0xB85C, Ncs),
        // The registers of the same classes whose rows another piece lists.
        ("ctx-0234", Space::Ctx, 0x2836C, Res),
        ("ctx-0234", Space::Ctx, 0x28370, Res),
        ("sh-0293", Space::Sh, 0xBA04, Res),
        ("sh-0505", Space::Uc, 0x3028C, Res),
    ];

    #[test]
    fn the_tables_are_sorted_disjoint_aligned_and_inside_their_file() {
        for (s, dwords) in [(Space::Ctx, CTX_DWORDS), (Space::Sh, SH_DWORDS), (Space::Uc, UC_DWORDS)] {
            let t = table(s);
            let mut prev_end = 0u32;
            for x in t {
                assert!(x.lo <= x.hi && x.lo % 4 == 0 && x.hi % 4 == 0, "{:#x}..{:#x}", x.lo, x.hi);
                assert!(x.lo >= base(s) && (x.hi - base(s)) / 4 < dwords as u32, "{:#x} inside {s:?}", x.lo);
                assert!(x.lo > prev_end, "{:#x} sorted and disjoint", x.lo);
                prev_end = x.hi;
            }
        }
    }

    #[test]
    fn attn_is_exactly_the_table() {
        for (s, dwords) in [(Space::Ctx, CTX_DWORDS), (Space::Sh, SH_DWORDS), (Space::Uc, UC_DWORDS)] {
            let mut set = 0;
            for i in 0..dwords as u32 {
                assert_eq!(attn(s, i), class_of(s, i).is_some(), "{s:?} {i:#x}");
                set += attn(s, i) as usize;
            }
            let want: usize = table(s).iter().map(|x| ((x.hi - x.lo) / 4 + 1) as usize).sum::<usize>();
            assert_eq!(set, want);
        }
        // Past the file nothing is refused here.
        assert!(!attn(Space::Sh, SH_DWORDS as u32));
        assert!(!attn(Space::Ctx, u32::MAX));
        assert_eq!(registers().count(), table(Space::Ctx).iter().chain(SH).chain(UC).map(|x| ((x.hi - x.lo) / 4 + 1) as usize).sum::<usize>());
    }

    #[test]
    fn every_class_is_named_and_every_row_has_its_class() {
        assert_eq!(Res.name(), "reg_reserved");
        assert_eq!(Unl.name(), "reg_unlisted");
        assert_eq!(Ncs.name(), "reg_not_command_state");
        for &(row, s, addr, class) in ROWS {
            let index = (addr - base(s)) / 4;
            assert_eq!(class_of(s, index), Some(class), "{row} {addr:#x}");
            assert!(attn(s, index), "{row} {addr:#x}");
            assert_eq!(address(s, index), addr);
        }
    }

    /// One write per refused register: named once with its class and address, stored, counted.
    #[test]
    fn a_write_to_each_refused_register_is_named_by_class_and_address() {
        for &(row, s, addr, class) in ROWS {
            let mut r = Regs::new();
            assert!(r.write_by_addr(addr, 0x1234), "{row}");
            assert_eq!(r.get(s, (addr - base(s)) / 4), 0x1234, "{row}: the value is stored, never defaulted");
            assert_eq!(r.take_refused(), vec![super::super::Refused { class, addr, count: 1 }], "{row} {addr:#x}");
            // The list is drained once.
            assert!(r.take_refused().is_empty());
            // A second write to the same register is the same line with a higher count; a value of zero is a write too.
            r.write_by_addr(addr, 1);
            r.write_by_addr(addr, 0);
            assert_eq!(r.take_refused(), vec![super::super::Refused { class, addr, count: 2 }], "{row}");
        }
    }

    /// Every register next to a refused run, and every register the other rounds own, is written without a name.
    #[test]
    fn a_write_to_any_other_register_changes_nothing() {
        for (s, dwords) in [(Space::Ctx, CTX_DWORDS), (Space::Sh, SH_DWORDS), (Space::Uc, UC_DWORDS)] {
            let mut r = Regs::new();
            for i in 0..dwords as u32 {
                if !attn(s, i) {
                    assert!(r.set(s, i, 0xDEAD_BEEF));
                }
            }
            assert!(r.take_refused().is_empty(), "{s:?}");
            for i in 0..dwords as u32 {
                assert_eq!(r.get(s, i), if attn(s, i) { 0 } else { 0xDEAD_BEEF });
            }
        }
        // A write past the file is dropped as before and names nothing here.
        let mut r = Regs::new();
        assert!(!r.set(Space::Sh, SH_DWORDS as u32, 1));
        assert!(r.take_refused().is_empty());
    }

    /// The clear state loads the Agc default tables: the one non-zero default that lands in a refused register
    /// (CONTEXT_RESERVED_REG0 = 0x2000, type 0x381C673C) is named, once, and nothing else is; SH has no default and names nothing.
    #[test]
    fn the_clear_state_names_only_the_refused_defaults_it_loads() {
        let mut want: Vec<super::super::Refused> = Vec::new();
        for &(i, _) in super::super::context_defaults() {
            if (i as usize) < CTX_DWORDS && attn(Space::Ctx, i) {
                let addr = address(Space::Ctx, i);
                let class = class_of(Space::Ctx, i).unwrap();
                match want.iter_mut().find(|w| w.addr == addr) {
                    Some(w) => w.count += 1,
                    None => want.push(super::super::Refused { class, addr, count: 1 }),
                }
            }
        }
        assert_eq!(want.iter().map(|w| w.addr).collect::<Vec<_>>(), vec![0x2836C], "the table's one refused default");
        let mut r = Regs::new();
        r.clear_context();
        r.clear_sh();
        assert_eq!(r.take_refused(), want);
        assert_eq!(r.get(Space::Ctx, 0xDB), 0x2000, "the default is stored as before, never changed");
        // A saved register file with a value in a refused register is named by the seed pass, once per register.
        r.take_refused();
        let mut r = Regs::new();
        r.array_mut(Space::Ctx)[0xDB] = 7;
        r.array_mut(Space::Sh)[0x280] = 9;
        assert_eq!(
            r.seed_refused(),
            vec![
                super::super::Refused { class: Res, addr: 0x2836C, count: 1 },
                super::super::Refused { class: Res, addr: 0xBA00, count: 1 },
            ]
        );
        // A seed pass changes no value.
        assert_eq!(r.get(Space::Ctx, 0xDB), 7);
        assert_eq!(Regs::new().seed_refused(), vec![]);
    }
}
