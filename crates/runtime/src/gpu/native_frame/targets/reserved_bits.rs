//! Reserved bits of the target registers a draw reads (row L1-im1-0298, rule `reserved_register_bits`).
//!
//! A bit set in a context register the decode reads, outside every field the register database lists for that register, is a value no
//! source defines: today the decode masks it away (`DB_Z_READ_BASE_HI & 0xFF`, `CB_COLORn_BASE_EXT & 0xFF`, the 14-bit size fields)
//! and runs on the rest. This rule refuses the draw by the register's name instead, `reserved_bits:<REGISTER>`.
//!
//! Source of the listed bits: AMD's register database as Mesa carries it (`gfx103.json`, the register types named in each row; the
//! owner's COVERAGE list holds the same fields). `listed` is the union of the bits of every field of the register's type. Every seen
//! value of every register here (all seven saves, `coverage/cmdscan/regvals.tsv`) has no bit outside `listed`.
//!
//! Which registers: the ones whose words the target decode reads for the targets of this draw. A written colour slot's
//! BASE_EXT, PITCH, SLICE, VIEW, ATTRIB, CMASK and FMASK base words, and with DCC on (CB_COLORn_INFO bit 28) its DCC_CONTROL and
//! DCC_BASE_EXT; a bound depth target's DB_DEPTH_SIZE_XY, DB_Z_INFO, DB_STENCIL_INFO, DB_HTILE_SURFACE, the high base words of the
//! planes it has, and with HTILE on (DB_Z_INFO bit 29) DB_HTILE_DATA_BASE_HI and DB_STENCIL_CLEAR. Registers whose 32 bits are all
//! listed (BASE, INFO, ATTRIB2, ATTRIB3, DB_DEPTH_VIEW, the clear words) have no reserved bit and no row.
//!
//! Cost: per draw, one word read and one mask compare per row for the registers of the targets the draw has: 9 rows for a depth target
//! with every plane and HTILE, 8 for a written colour slot (9 with DCC). No allocation; the rows are a constant table.

use super::{ctx, ColorTarget, DepthTarget, Regs, MAX_COLOR};

/// One register of the table: the refusal's name, its address (`stride` bytes apart per colour slot), the bits its fields list.
struct Row {
    refusal: &'static str,
    addr: u32,
    stride: u32,
    listed: u32,
}

impl Row {
    #[inline]
    fn permits<P: rdna::seal::EvaluationPolicy>(&self, evaluation: &mut rdna::seal::Evaluation<'_, P>, word: u32) -> bool {
        if word & !self.listed == 0 {
            rdna::decide!(P, evaluation, "draw.target.reserved_bits.clear", true)
        } else {
            rdna::decide!(P, evaluation, "draw.target.reserved_bits.set", false)
        }
    }

    #[inline]
    fn admit<P: rdna::seal::EvaluationPolicy>(&self, evaluation: &mut rdna::seal::Evaluation<'_, P>, word: u32) -> bool {
        let permitted = self.permits(evaluation, word);
        rdna::consume_decision!(P, evaluation, "draw.target.reserved_bits.admission", permitted)
    }
}

const fn row(refusal: &'static str, addr: u32, stride: u32, listed: u32) -> Row {
    Row { refusal, addr, stride, listed }
}

/// The registers of a written colour slot `n`, read whatever its INFO says (Mesa `gfx103.json` types CB_COLOR0_PITCH, _SLICE, _VIEW,
/// _ATTRIB, _CMASK_BASE_EXT, _FMASK_BASE_EXT, _BASE_EXT).
const SLOT: &[Row] = &[
    row("reserved_bits:CB_COLORn_PITCH", 0x28C64, 0x3C, 0x7FF0_07FF),
    row("reserved_bits:CB_COLORn_SLICE", 0x28C68, 0x3C, 0x003F_FFFF),
    row("reserved_bits:CB_COLORn_VIEW", 0x28C6C, 0x3C, 0x3FFF_FFFF),
    row("reserved_bits:CB_COLORn_ATTRIB", 0x28C74, 0x3C, 0x000F_FFFF),
    row("reserved_bits:CB_COLORn_BASE_EXT", 0x28E40, 4, 0xFF),
    row("reserved_bits:CB_COLORn_CMASK_BASE_EXT", 0x28E60, 4, 0xFF),
    row("reserved_bits:CB_COLORn_FMASK_BASE_EXT", 0x28E80, 4, 0xFF),
];

/// The registers of a written colour slot with DCC on (CB_COLOR0_DCC_CONTROL, CB_COLOR0_DCC_BASE_EXT).
const SLOT_DCC: &[Row] = &[
    row("reserved_bits:CB_COLORn_DCC_CONTROL", 0x28C78, 0x3C, 0x007F_FFFF),
    row("reserved_bits:CB_COLORn_DCC_BASE_EXT", 0x28EA0, 4, 0xFF),
];

/// The registers of any bound depth target (DB_DEPTH_SIZE_XY, DB_Z_INFO, DB_STENCIL_INFO, DB_HTILE_SURFACE).
const DEPTH: &[Row] = &[
    row("reserved_bits:DB_DEPTH_SIZE_XY", 0x2801C, 0, 0x3FFF_3FFF),
    row("reserved_bits:DB_Z_INFO", 0x28040, 0, 0xBF9F_FFFF),
    row("reserved_bits:DB_STENCIL_INFO", 0x28044, 0, 0x2810_FFF1),
    row("reserved_bits:DB_HTILE_SURFACE", 0x28ABC, 0, 0x001F_FFFF),
];

/// The high base words of the depth plane (DB_Z_READ_BASE_HI, DB_Z_WRITE_BASE_HI: BASE_HI bits 7:0).
const Z_PLANE: &[Row] = &[
    row("reserved_bits:DB_Z_READ_BASE_HI", 0x28068, 0, 0xFF),
    row("reserved_bits:DB_Z_WRITE_BASE_HI", 0x28070, 0, 0xFF),
];

/// The high base words of the stencil plane (DB_STENCIL_READ_BASE_HI, DB_STENCIL_WRITE_BASE_HI: BASE_HI bits 7:0).
const S_PLANE: &[Row] = &[
    row("reserved_bits:DB_STENCIL_READ_BASE_HI", 0x2806C, 0, 0xFF),
    row("reserved_bits:DB_STENCIL_WRITE_BASE_HI", 0x28074, 0, 0xFF),
];

/// The registers of a depth target with HTILE on (DB_HTILE_DATA_BASE_HI BASE_HI 7:0, DB_STENCIL_CLEAR CLEAR 7:0).
const HTILE: &[Row] = &[
    row("reserved_bits:DB_HTILE_DATA_BASE_HI", 0x28078, 0, 0xFF),
    row("reserved_bits:DB_STENCIL_CLEAR", 0x28028, 0, 0xFF),
];

/// The first row of `rows` (slot `n`) whose register has a bit set outside its listed fields.
fn first(regs: &Regs, rows: &[Row], n: u32) -> Option<&'static str> {
    rows.iter().find(|r| !r.admit(&mut rdna::seal::Evaluation::off(), ctx(regs, r.addr + r.stride * n))).map(|r| r.refusal)
}

/// Refuses the draw by the name of the first register of its targets that has a reserved bit set: `Ok` when every register the
/// decode reads for these targets holds only listed bits.
pub(super) fn check(regs: &Regs, colors: &[Option<ColorTarget>; MAX_COLOR], depth: Option<&DepthTarget>) -> Result<(), &'static str> {
    for c in colors.iter().flatten() {
        let n = c.slot as u32;
        let dcc = ctx(regs, 0x28C70 + 0x3C * n) & (1 << 28) != 0;
        if let Some(name) = first(regs, SLOT, n).or_else(|| if dcc { first(regs, SLOT_DCC, n) } else { None }) {
            return Err(name);
        }
    }
    if let Some(d) = depth {
        let htile = ctx(regs, 0x28040) & (1 << 29) != 0;
        let found = first(regs, DEPTH, 0)
            .or_else(|| if d.has_depth { first(regs, Z_PLANE, 0) } else { None })
            .or_else(|| if d.has_stencil { first(regs, S_PLANE, 0) } else { None })
            .or_else(|| if htile { first(regs, HTILE, 0) } else { None });
        if let Some(name) = found {
            return Err(name);
        }
    }
    Ok(())
}

/// The rows in `check`'s order; the first refused row is the native stop unless an earlier rule made it, every later one a research
/// line (`NativeStop`).
fn observe_rows(regs: &Regs, rows: &[Row], slot: u32, stop: &mut super::NativeStop, evidence: &mut super::Evidence) {
    for row in rows {
        let addr = row.addr + row.stride * slot;
        if !regs.proven_addr(addr) {
            evidence.unevaluated(row.refusal);
        } else if !row.admit(&mut rdna::seal::Evaluation::off(), ctx(regs, addr)) {
            stop.refuse(evidence, row.refusal, Some(format!("{addr:#x}")));
        }
    }
}

use crate::gpu::native_frame::issue::allwhy::what_if::{Outcome, wifdraw::{DrawRule, REGISTERS, Visit}};

fn what_if_rows(regs: &Regs, rows: &[Row], slot: u32, selected: Option<bool>, guard: &'static str, visit: &mut Visit<'_>) {
    let evaluate = |visit: &mut Visit<'_>| {
        for row in rows {
            let id = DrawRule::new(row.refusal, row.refusal, REGISTERS);
            let addr = row.addr + row.stride * slot;
            let word = regs.proven_addr(addr).then(|| ctx(regs, addr));
            match (selected, word) {
                (Some(false), _) => visit.check(id, slot as u8, Outcome::NotApplicable(guard), word.map(u64::from)),
                (_, Some(word)) => {
                    let permitted = row.admit(&mut rdna::seal::Evaluation::off(), word);
                    visit.check(id, slot as u8, Outcome::Exact(permitted), Some(u64::from(word)));
                }
                (_, None) => {
                    // The listed bits never affect this decision. The unlisted
                    // projection is either zero or has at least one bit set.
                    debug_assert_ne!(!row.listed, 0);
                    let reserved = !row.listed;
                    let first_reserved = 1 << reserved.trailing_zeros();
                    let probe = |visit: &mut Visit<'_>, class, word| {
                        if let Some(mut evaluation) = visit.reserved_bits_evaluation(id, slot, guard, class) {
                            row.admit(&mut evaluation, word)
                        } else {
                            row.admit(&mut rdna::seal::Evaluation::off(), word)
                        }
                    };
                    let allowed = probe(visit, "no_reserved_bits", 0);
                    let refused = !probe(visit, "reserved_bits_set", first_reserved);
                    let outcome = if allowed && refused { Outcome::MaskEqual { mask: reserved, expected: 0 } }
                        else { Outcome::Unresolved("reserved_bit_partition_disagrees_with_native_predicate") };
                    visit.check(id, slot as u8, outcome, None);
                }
            }
        }
    };
    if selected.is_none() { visit.guarded(guard, evaluate); } else { evaluate(visit); }
}

pub(super) fn what_if_slot(regs: &Regs, slot: u32, selected: Option<bool>, visit: &mut Visit<'_>) {
    let addr = 0x28c70 + 0x3c * slot;
    let dcc = regs.proven_addr(addr).then(|| ctx(regs, addr) & (1 << 28) != 0);
    let slot_dcc = if selected == Some(false) || dcc == Some(false) { Some(false) } else {
        selected.zip(dcc).map(|(slot, dcc)| slot && dcc)
    };
    what_if_rows(regs, SLOT, slot, selected, "color_slot_bound", visit);
    what_if_rows(regs, SLOT_DCC, slot, slot_dcc, "color_slot_bound&&DCC_ENABLE=1", visit);
}

pub(super) fn what_if_depth(regs: &Regs, visit: &mut Visit<'_>) {
    let zinfo = regs.proven_addr(0x28040).then(|| ctx(regs, 0x28040));
    let sinfo = regs.proven_addr(0x28044).then(|| ctx(regs, 0x28044));
    let z = zinfo.map(|word| word & 3 != 0);
    let stencil = sinfo.map(|word| word & 1 != 0);
    let bound = if z == Some(true) || stencil == Some(true) { Some(true) } else { z.zip(stencil).map(|(z, s)| z || s) };
    let htile = if bound == Some(false) { Some(false) } else { bound.zip(zinfo).map(|(bound, word)| bound && word & (1 << 29) != 0) };
    what_if_rows(regs, DEPTH, 0, bound, "depth_target_bound", visit);
    what_if_rows(regs, Z_PLANE, 0, z, "DB_Z_INFO.FORMAT!=0", visit);
    what_if_rows(regs, S_PLANE, 0, stencil, "DB_STENCIL_INFO.FORMAT=1", visit);
    what_if_rows(regs, HTILE, 0, htile, "depth_target_bound&&TILE_SURFACE_ENABLE=1", visit);
}

pub(super) fn observe_slot(regs: &Regs, slot: u32, stop: &mut super::NativeStop, evidence: &mut super::Evidence) {
    observe_rows(regs, SLOT, slot, stop, evidence);
    if ctx(regs, 0x28c70 + 0x3c * slot) & (1 << 28) != 0 {
        observe_rows(regs, SLOT_DCC, slot, stop, evidence);
    }
}

pub(super) fn observe(regs: &Regs, _colors: &[Option<ColorTarget>; MAX_COLOR], depth: Option<&DepthTarget>, stop: &mut super::NativeStop, evidence: &mut super::Evidence) {
    if let Some(d) = depth {
        observe_rows(regs, DEPTH, 0, stop, evidence);
        if d.has_depth { observe_rows(regs, Z_PLANE, 0, stop, evidence); }
        if d.has_stencil { observe_rows(regs, S_PLANE, 0, stop, evidence); }
        if ctx(regs, 0x28040) & (1 << 29) != 0 { observe_rows(regs, HTILE, 0, stop, evidence); }
    }
}

#[cfg(test)]
pub(super) fn seal_fixtures() -> rdna::seal::WitnessBatch {
    use crate::gpu::native_frame::issue::allwhy::what_if::Scope;
    use crate::gpu::native_frame::compute::At;

    let mut scope = Scope::seal_fixture();
    let at = At { queue: 0, submit: 1, seq: 1, packet: 0x20 };
    let mut visit = Visit { at, scope: &mut scope };
    let regs = Regs::unwritten();
    what_if_slot(&regs, 0, Some(false), &mut visit);
    assert_eq!(scope.take_sealed().events().count(), 0);
    let mut visit = Visit { at, scope: &mut scope };
    for slot in 0..MAX_COLOR as u32 {
        what_if_slot(&regs, slot, Some(true), &mut visit);
    }
    what_if_depth(&regs, &mut visit);
    let batch = scope.take_sealed();
    assert_eq!(batch.events().count(), 2 * ((SLOT.len() + SLOT_DCC.len()) * MAX_COLOR
        + DEPTH.len() + Z_PLANE.len() + S_PLANE.len() + HTILE.len()));
    batch
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::regs::Space;
    use ash::vk;

    fn set(r: &mut Regs, a: u32, v: u32) {
        r.set(Space::Ctx, (a - 0x28000) / 4, v);
    }

    fn colour(slot: u8) -> ColorTarget {
        ColorTarget { slot, base: 0x10d0980000, width: 64, height: 64, format: vk::Format::R8G8B8A8_UNORM, swz: 0, sw_mode: 27, slices: (0, 0), mip: 0, volume: false }
    }

    fn depth(has_depth: bool, has_stencil: bool) -> DepthTarget {
        DepthTarget {
            base: 0x10c7880000, stencil_base: 0, width: 64, height: 64, format: vk::Format::D32_SFLOAT, guest: vk::Format::D32_SFLOAT,
            has_depth, has_stencil, slices: (0, 0), mip: 0, sw_modes: [24, if has_stencil { 24 } else { 0 }], htile: None,
        }
    }

    fn one(slot: u8) -> [Option<ColorTarget>; MAX_COLOR] {
        let mut c = [None; MAX_COLOR];
        c[slot as usize] = Some(colour(slot));
        c
    }

    /// The registers hold only listed bits, including every value the saves write (the game's words): nothing is refused, for a colour
    /// slot with and without DCC and for a depth target with every plane and HTILE.
    #[test]
    fn listed_bits_and_the_games_own_words_change_nothing() {
        let mut r = Regs::new();
        let none = [None; MAX_COLOR];
        // Nothing bound: the registers are not read.
        set(&mut r, 0x28068, 0xFFFF_FFFF);
        assert_eq!(check(&r, &none, None), Ok(()));
        // The game's depth words (title, 1-1, 4-2): 3840x2160, D32 with HTILE and stencil, one HTILE surface word.
        for (a, v) in [(0x2801C, 0x086F_0EFFu32), (0x28040, 0xA000_0183), (0x28044, 0x2000_0181), (0x28ABC, 0x0004_0000), (0x28068, 0), (0x2806C, 0)] {
            set(&mut r, a, v);
        }
        assert_eq!(check(&r, &none, Some(&depth(true, true))), Ok(()));
        // Every listed bit set at once is still no refusal.
        for row in DEPTH.iter().chain(Z_PLANE).chain(S_PLANE).chain(HTILE) {
            set(&mut r, row.addr, row.listed);
        }
        set(&mut r, 0x28040, 0xBF9F_FFFF); // HTILE on (bit 29)
        assert_eq!(check(&r, &none, Some(&depth(true, true))), Ok(()));
        // A colour slot with DCC, every listed bit of every slot register set.
        for n in [0u32, 3, 7] {
            for row in SLOT.iter().chain(SLOT_DCC) {
                set(&mut r, row.addr + row.stride * n, row.listed);
            }
            set(&mut r, 0x28C70 + 0x3C * n, 1 << 28);
            assert_eq!(check(&r, &one(n as u8), None), Ok(()), "slot {n}");
        }
    }

    /// One refusal name per register of the table, for every instance of a colour slot: the first bit outside the listed ones names its
    /// register, in a made-up register file.
    #[test]
    fn a_reserved_bit_refuses_by_the_name_of_its_register() {
        // Colour: every slot, every row (the DCC rows with DCC on).
        for n in 0..MAX_COLOR as u32 {
            for (rows, dcc) in [(SLOT, false), (SLOT_DCC, true)] {
                for row in rows {
                    for bit in 0..32 {
                        if row.listed & (1 << bit) != 0 {
                            continue;
                        }
                        let mut r = Regs::new();
                        set(&mut r, 0x28C70 + 0x3C * n, if dcc { 1 << 28 } else { 0 });
                        set(&mut r, row.addr + row.stride * n, 1 << bit);
                        assert_eq!(check(&r, &one(n as u8), None), Err(row.refusal), "slot {n} {} bit {bit}", row.refusal);
                    }
                }
            }
        }
        // Depth: each row, each reserved bit, with the planes and HTILE the row's scope needs.
        let scopes: [(&[Row], bool, bool, bool); 4] = [(DEPTH, true, false, false), (Z_PLANE, true, false, false), (S_PLANE, true, true, false), (HTILE, true, false, true)];
        for (rows, has_depth, has_stencil, htile) in scopes {
            for row in rows {
                for bit in 0..32 {
                    if row.listed & (1 << bit) != 0 {
                        continue;
                    }
                    let mut r = Regs::new();
                    if htile {
                        set(&mut r, 0x28040, 1 << 29);
                    }
                    let word = ctx(&r, row.addr) | (1 << bit);
                    set(&mut r, row.addr, word);
                    assert_eq!(check(&r, &[None; MAX_COLOR], Some(&depth(has_depth, has_stencil))), Err(row.refusal), "{} bit {bit}", row.refusal);
                }
            }
        }
        // The reserved bit of DB_Z_READ_BASE_HI that was masked away until now (bit 8 and the top bit).
        let mut r = Regs::new();
        set(&mut r, 0x28068, 0x1FF);
        assert_eq!(check(&r, &[None; MAX_COLOR], Some(&depth(true, false))), Err("reserved_bits:DB_Z_READ_BASE_HI"));
        set(&mut r, 0x28068, 0x8000_00FF);
        assert_eq!(check(&r, &[None; MAX_COLOR], Some(&depth(true, false))), Err("reserved_bits:DB_Z_READ_BASE_HI"));
    }

    /// A register the draw does not read is not looked at: a reserved bit in a plane the target does not have, in the HTILE words
    /// without HTILE, in the DCC words without DCC, or in a slot the draw does not write changes nothing.
    #[test]
    fn registers_the_draw_does_not_read_are_not_refused() {
        let mut r = Regs::new();
        set(&mut r, 0x28074, 0xFFFF_FF00); // stencil write base HI
        set(&mut r, 0x2806C, 0xFFFF_FF00); // stencil read base HI
        set(&mut r, 0x28078, 0xFFFF_FF00); // HTILE base HI
        set(&mut r, 0x28028, 0xFFFF_FF00); // stencil clear
        // Depth only (no stencil, no HTILE): the stencil planes' and HTILE's words are not read.
        assert_eq!(check(&r, &[None; MAX_COLOR], Some(&depth(true, false))), Ok(()));
        // The depth plane's own words are read; a stencil-only form skips them.
        set(&mut r, 0x28068, 0x100);
        assert_eq!(check(&r, &[None; MAX_COLOR], Some(&depth(false, false))), Ok(()));
        assert_eq!(check(&r, &[None; MAX_COLOR], Some(&depth(true, false))), Err("reserved_bits:DB_Z_READ_BASE_HI"));
        // Colour: DCC words without DCC; another slot's words.
        let mut r = Regs::new();
        set(&mut r, 0x28C78, 0xFF80_0000);
        set(&mut r, 0x28EA0, 0x100);
        assert_eq!(check(&r, &one(0), None), Ok(()));
        set(&mut r, 0x28C64 + 0x3C, 0x0000_F800);
        assert_eq!(check(&r, &one(0), None), Ok(()));
        assert_eq!(check(&r, &one(1), None), Err("reserved_bits:CB_COLORn_PITCH"));
    }
}
