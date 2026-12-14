//! The two proofs of `depthproof.rs` for a colour target's own registers: the colour plane's base is a base the address library can lay
//! a surface on (`target_base_unproven:<plane>`), and the planes one slot binds (the colour plane, CMASK, FMASK and DCC) are different
//! pieces of memory (`target_ranges_overlap:<planes>`).
//!
//! Sources:
//! - Base alignment of the colour plane: AMD's address library (addrlib, `Gfx10Lib::HwlComputeSurfaceInfo`): a surface's `baseAlign`
//!   is its swizzle mode's block size (`AddrSwizzleMode`, `addrtypes.h`; `depthproof::block_bytes`, the one table). A base that is zero
//!   (CB_COLORn_BASE and CB_COLORn_BASE_EXT reset to 0, a plane that was never programmed, Mesa `gfx103.json`) or not a multiple of the
//!   block is not an address the layout describes. The same rule, the same table and the same words as the depth plane's.
//! - DCC base: only the zero case. A DCC (CB_COLORn_INFO bit 28, Mesa `gfx103.json` DCC_ENABLE) with no base (CB_COLORn_DCC_BASE and
//!   CB_COLORn_DCC_BASE_EXT zero) has no metadata address. The address library's alignment of the DCC base is not in the sources of
//!   this tree and the game's own DCC bases are on 4 KiB only (`cmdscan/regvals.tsv`), so no alignment is asserted: no value is made up.
//! - CMASK and FMASK: a plane is present when the slot's CB_COLORn_INFO says so (`aux_planes`: FAST_CLEAR or COMPRESSION for CMASK,
//!   COMPRESSION for FMASK); a base word with its flag clear is not read. A present plane with a zero base has no address
//!   (`target_base_unproven:cmask`, `:fmask`). Their sizes are addrlib's (`metaclear::cmask_size`, `fmask_size`: `HwlComputeCmaskInfo`,
//!   `ComputeFmaskInfo`), so each plane's range is its base to its size, and a mode those functions do not cover leaves the plane with a
//!   base and no size (`metaclear::name::EXTENT_UNPROVEN` where a pending fill reaches it, `planes::meta_aux_pending`). Their base
//!   alignment is not asserted: addrlib's `baseAlign` is the metadata block (`pOut->baseAlign = metaBlkSize`), and no source here
//!   says the console's driver keeps to it.
//! - Disjoint planes: the byte ranges (colour: the proven layout, `target_bytes`; DCC: `metaclear::dcc_size`) are laid separately by the
//!   driver; two that overlap mean a base or a size is wrong (the same rule as `depthproof::ranges_overlap`, half open). A plane whose
//!   size is not proven (a plane in a mode its size rule does not cover) still has its base: a base that
//!   lies inside another plane's proven range overlaps it (every plane holds at least one byte), and two planes on one base overlap.
//!   Nothing else is said about a plane without a size.
//!
//! Cost: per colour slot a draw writes, six register reads and one equality test against the last question asked of the slot; when
//! the slot's registers are unchanged nothing else runs (the layout sizes are not made again). A changed target costs one layout
//! extent, one DCC size and at most six range compares. No GPU work, no allocation.

use super::*;
use rdna::seal::{Evaluation, EvaluationPolicy, Provenance, RowKey};
use std::cell::RefCell;

/// The colour plane's base is zero or off its swizzle block (see the module text).
pub const TARGET_BASE_UNPROVEN_COLOUR: &str = "target_base_unproven:colour";
/// DCC is on and its base is zero (see the module text).
pub const TARGET_BASE_UNPROVEN_DCC: &str = "target_base_unproven:dcc";
/// The CMASK plane is present (FAST_CLEAR or COMPRESSION) and its base is zero (see the module text).
pub const TARGET_BASE_UNPROVEN_CMASK: &str = "target_base_unproven:cmask";
/// The FMASK plane is present (COMPRESSION) and its base is zero (see the module text).
pub const TARGET_BASE_UNPROVEN_FMASK: &str = "target_base_unproven:fmask";

/// Which of the slot's CMASK and FMASK planes its CB_COLORn_INFO says are present, and their guest bases. Best evidence (G391), named:
/// Mesa `ac_descriptors.c` writes a CMASK base only for a surface with CMASK (FAST_CLEAR, bit 13, set with it) and an FMASK base only for one
/// with FMASK (COMPRESSION, bit 14, `COMPRESSION(!!surf->fmask_offset)`); with neither it writes the colour base into the word. PAL
/// `gfx9ColorTargetView.cpp` writes both words only when the view has CMASK and FMASK data and then sets COMPRESSION. So the CMASK word names a
/// plane when either flag is set, the FMASK word when COMPRESSION is; a word with its flag clear names no surface and is not read, whatever it holds.
pub(in crate::gpu::native_frame::images) fn aux_planes(regs: &Regs, slot: u32) -> [Option<u64>; 2] {
    let info = ctx_reg(regs, color_info_addr(slot));
    [
        (info & (3 << 13) != 0).then(|| aux_base(regs, 0x28C7C + 0x3C * slot, 0x28E60 + 4 * slot)),
        (info & (1 << 14) != 0).then(|| aux_base(regs, 0x28C84 + 0x3C * slot, 0x28E80 + 4 * slot)),
    ]
}

/// The planes a colour slot binds, in the order their pairs are asked.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Plane {
    Colour,
    Cmask,
    Fmask,
    Dcc,
}

const PLANES: [Plane; 4] = [Plane::Colour, Plane::Cmask, Plane::Fmask, Plane::Dcc];

/// The refusal for two planes that overlap (`a` before `b` in `PLANES`).
pub(super) fn overlap_name(a: Plane, b: Plane) -> &'static str {
    use Plane::*;
    match (a, b) {
        (Colour, Cmask) => "target_ranges_overlap:colour+cmask",
        (Colour, Fmask) => "target_ranges_overlap:colour+fmask",
        (Colour, Dcc) => "target_ranges_overlap:colour+dcc",
        (Cmask, Fmask) => "target_ranges_overlap:cmask+fmask",
        (Cmask, Dcc) => "target_ranges_overlap:cmask+dcc",
        _ => "target_ranges_overlap:fmask+dcc",
    }
}

/// A plane that is present: its base and, when its size is proven, the end of its half-open range.
pub(super) type Span = Option<(u64, Option<u64>)>;

/// Whether two present planes share a byte (see the module text for the planes without a size).
pub(super) fn meet(a: (u64, Option<u64>), b: (u64, Option<u64>)) -> bool {
    admit_color_pair(&mut Evaluation::off(), a, b)
}

#[inline(always)]
fn color_pair_predicate<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, a: (u64, Option<u64>), b: (u64, Option<u64>)) -> bool {
    let overlap = match (a.1, b.1) {
        (Some(ae), Some(be)) => a.0 < be && b.0 < ae,
        (Some(ae), None) => b.0 >= a.0 && b.0 < ae,
        (None, Some(be)) => a.0 >= b.0 && a.0 < be,
        (None, None) => a.0 == b.0,
    };
    if overlap {
        rdna::decide!(P, evaluation, "draw.color.planes.overlap", true)
    } else {
        rdna::decide!(P, evaluation, "draw.color.planes.disjoint", false)
    }
}

#[inline(always)]
pub(in crate::gpu::native_frame::images) fn admit_color_pair<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, a: (u64, Option<u64>), b: (u64, Option<u64>)) -> bool {
    let overlap = color_pair_predicate(evaluation, a, b);
    rdna::consume_decision!(P, evaluation, "draw.color.planes.admission", overlap)
}

pub(in crate::gpu::native_frame::images) fn color_pair_row(check: &'static str) -> RowKey<'static> {
    RowKey { family: "wifdraw", owner: "images/colorproof.rs::observe_overlaps", check,
        part: "slot", prerequisite: "both colour/CMASK/FMASK/DCC planes present" }
}

pub(in crate::gpu::native_frame::images) fn span_form(a: Option<u64>, b: Option<u64>) -> &'static str {
    match (a, b) {
        (None, None) => "two_bases",
        (None, Some(_)) => "base_then_range",
        (Some(_), None) => "range_then_base",
        (Some(_), Some(_)) => "two_ranges",
    }
}

pub(in crate::gpu::native_frame::images) const PAIR_SLOTS: [&str; 8] = ["cb0", "cb1", "cb2", "cb3", "cb4", "cb5", "cb6", "cb7"];

/// The first pair of the four planes (in `PLANES` order) that overlaps, by name.
pub(super) fn first_overlap(spans: &[Span; 4]) -> Option<&'static str> {
    overlaps(spans).next()
}

fn overlaps(spans: &[Span; 4]) -> impl Iterator<Item = &'static str> + '_ {
    (0..4).flat_map(move |i| (i + 1..4).filter_map(move |j| {
        let (a, b) = (spans[i]?, spans[j]?);
        meet(a, b).then(|| overlap_name(PLANES[i], PLANES[j]))
    }))
}

pub(super) fn observe_bases<const OBSERVE: bool>(regs: &Regs, slot: u32, checks: &mut TargetChecks<OBSERVE>, base: u64, sw_mode: u32, compressed: bool) -> Result<(), &'static str> {
    checks.require(depthproof::base_ok(base, sw_mode), TARGET_BASE_UNPROVEN_COLOUR, "color base and swizzle block")?;
    if compressed {
        checks.require(depthproof::base_ok(color_dcc_base(regs, slot), 0), TARGET_BASE_UNPROVEN_DCC, "DCC base")?;
    }
    let [cmask, fmask] = aux_planes(regs, slot);
    if let Some(cmask) = cmask {
        checks.require(cmask != 0, TARGET_BASE_UNPROVEN_CMASK, "CMASK base")?;
    }
    if let Some(fmask) = fmask {
        checks.require(fmask != 0, TARGET_BASE_UNPROVEN_FMASK, "FMASK base")?;
    }
    Ok(())
}

pub(super) fn observe_overlaps<const OBSERVE: bool>(regs: &Regs, slot: u32, checks: &mut TargetChecks<OBSERVE>, base: u64, compressed: bool, spec: Option<&TargetSpec>) -> Result<(), &'static str> {
    let [_, _, _, attrib3] = color_view_inputs(slot);
    let base_valid = depthproof::base_ok(base, (ctx_reg(regs, attrib3) >> 14) & 0x1F);
    let colour = base_valid.then(|| (base, spec.and_then(|t| target_bytes(t, false).ok()).map(|r| r.base.saturating_add(r.len))));
    let [cmask, fmask] = aux_planes(regs, slot).map(|plane| plane.unwrap_or(0));
    let dcc = compressed.then(|| color_dcc_base(regs, slot)).filter(|base| *base != 0).map(|base| {
        (base, spec.and_then(|t| dcc_bind(regs, slot, t).size.ok()).map(|size| base.saturating_add(size)))
    });
    let aux = |base: u64, size: Option<u64>| (base != 0).then_some((base, size.map(|size| base.saturating_add(size))));
    let spans = [colour, aux(cmask, spec.and_then(|t| cmask_bind(regs, slot, t).size.ok())), aux(fmask, spec.and_then(|t| fmask_extent(regs, slot, t).1.ok())), dcc];
    let mut first_overlap = None;
    let prior_pass = checks.first.is_none();
    if OBSERVE && let Some((_, at, scope)) = &mut checks.shadow {
        let mut visit = Visit { at: *at, scope };
        let [lo, hi, view, attrib3] = color_view_inputs(slot);
        let [dcc_lo, dcc_hi] = color_dcc_inputs(slot);
        let proved = |addr| regs.proven_addr(addr);
        // A size also depends on the same-base view scan of every colour slot.
        let views = (0..8).all(|slot| {
            let addr = color_info_addr(slot);
            proved(addr) && ((ctx_reg(regs, addr) >> 2) & 31 == 0 || color_view_inputs(slot).into_iter().all(proved))
        });
        let operands_of_spec = [lo, hi, view, attrib3, 0x28ec0 + 4 * slot, 0x28c74 + 0x3c * slot].into_iter().all(proved) && views;
        let operands = [
            [lo, hi, view, attrib3, 0x28ec0 + 4 * slot, 0x28c74 + 0x3c * slot].into_iter().all(proved) && views && spec.is_some(),
            // The planes' extents come from the spec and ATTRIB3 (the colour operands) and the INFO bits.
            [color_info_addr(slot), 0x28c7c + 0x3c * slot, 0x28e60 + 4 * slot].into_iter().all(proved) && spec.is_none_or(|_| operands_of_spec),
            [color_info_addr(slot), 0x28c84 + 0x3c * slot, 0x28e80 + 4 * slot].into_iter().all(proved) && spec.is_none_or(|_| operands_of_spec),
            !compressed || ([dcc_lo, dcc_hi, attrib3].into_iter().all(proved) && views && spec.is_some()),
        ];
        for i in 0..spans.len() {
            for j in i + 1..spans.len() {
                let name = overlap_name(PLANES[i], PLANES[j]);
                let rule = DrawRule::new(name, name, ADDRLIB);
                let pair = spans[i].zip(spans[j]);
                let proved = operands[i] && operands[j];
                if let Some((a, b)) = pair {
                    let overlap = if proved && prior_pass && first_overlap.is_none() {
                        let overlap = if let Some(mut evaluation) = visit.evaluation(color_pair_row(name),
                            PAIR_SLOTS[slot as usize], span_form(a.1, b.1), Provenance::Exact {
                                facts: "command-local color slot bases and proved plane extents",
                            }, 0, "color_plane_overlap") {
                            admit_color_pair(&mut evaluation, a, b)
                        } else {
                            meet(a, b)
                        };
                        visit.check(rule, slot as u8, Outcome::Exact(!overlap), None);
                        overlap
                    } else {
                        let why = if proved { "earlier_target_predicate_refused" } else { "color_plane_span_operand_absent" };
                        visit.check(rule, slot as u8, Outcome::Unresolved(why), None);
                        meet(a, b)
                    };
                    if overlap && first_overlap.is_none() { first_overlap = Some(name); }
                } else {
                    let outcome = if !proved {
                        Outcome::Unresolved("color_plane_span_operand_absent")
                    } else if (i == 0 && !base_valid) || (j == 3 && compressed) {
                        Outcome::Unresolved("color_plane_base_unproved")
                    } else {
                        Outcome::NotApplicable("color_plane_unbound")
                    };
                    visit.check(rule, slot as u8, outcome, None);
                }
            }
        }
    } else {
        first_overlap = self::first_overlap(&spans);
    }
    if let Some(name) = first_overlap {
        checks.require(false, name, "overlapping color target planes")?;
    }
    if !base_valid || (compressed && dcc.is_none()) {
        checks.blocked("color_plane_overlap", "valid base for each compared plane");
    }
    Ok(())
}

pub(in crate::gpu::native_frame::images) fn what_if_planes(regs: &Regs, slot: u32, visit: &mut Visit<'_>) {
    const BASE: DrawRule = DrawRule::new("draw.color.base", TARGET_BASE_UNPROVEN_COLOUR, ADDRLIB);
    const DCC: DrawRule = DrawRule::new("draw.color.dcc_base", TARGET_BASE_UNPROVEN_DCC, REGISTERS);
    let word = |addr| target_word(regs, addr);
    let [lo, hi, _, attrib3] = color_view_inputs(slot);
    depthproof::what_if_base(BASE, slot as u8, word(lo), word(hi), word(attrib3).map(|word| (word >> 14) & 31), visit);
    let dcc = |visit: &mut Visit<'_>| {
        let [lo, hi] = color_dcc_inputs(slot);
        depthproof::what_if_base(DCC, slot as u8, word(lo), word(hi), Some(0), visit);
    };
    match word(color_info_addr(slot)) {
        Some(info) if info & (1 << 28) != 0 => dcc(visit),
        Some(_) => visit.check(DCC, slot as u8, Outcome::NotApplicable("DCC_ENABLE=0"), None),
        None => visit.guarded("DCC_ENABLE=1", dcc),
    }
}

/// The base a CMASK or FMASK pair of registers names (the register << 8, the extension in bits 47:40).
pub(in crate::gpu::native_frame::images) fn aux_base(regs: &Regs, lo: u32, ext: u32) -> u64 {
    ((ctx_reg(regs, lo) as u64) << 8) | ((ctx_reg(regs, ext) as u64 & 0xFF) << 40)
}

/// Everything the answer depends on besides the spec: the CMASK, FMASK and DCC bases, CB_COLORn_ATTRIB3 (the sizes' PIPE_ALIGNED,
/// RESOURCE_TYPE, META_LINEAR and FMASK_SW_MODE) and CB_COLORn_INFO (CMASK_IS_LINEAR, CMASK_ADDR_TYPE).
type Key = (TargetSpec, Option<u64>, Option<u64>, Option<u64>, u32, u32);

thread_local! {
    /// The last question asked of each colour slot and its answer.
    static LAST: RefCell<[Option<(Key, Result<(), &'static str>)>; 8]> = const { RefCell::new([None; 8]) };
}

/// The answer for a spec and the three auxiliary bases.
fn decide(regs: &Regs, slot: u32, t: &TargetSpec, cmask: Option<u64>, fmask: Option<u64>) -> Result<(), &'static str> {
    // A linear row's base holds SLICE_START as a byte offset (< 256): the register's BASE_256B is what the base rule asks (`ColorForm::LinearRow`).
    let aligned = if t.form == ColorForm::LinearRow { t.base & !0xFF } else { t.base };
    if !depthproof::base_ok(aligned, t.sw_mode) {
        return Err(TARGET_BASE_UNPROVEN_COLOUR);
    }
    let dcc = if dcc_on(regs, slot) { Some(dcc_bind(regs, slot, t)) } else { None };
    if dcc.as_ref().is_some_and(|d| !depthproof::base_ok(d.base, 0)) {
        return Err(TARGET_BASE_UNPROVEN_DCC);
    }
    if cmask == Some(0) {
        return Err(TARGET_BASE_UNPROVEN_CMASK);
    }
    if fmask == Some(0) {
        return Err(TARGET_BASE_UNPROVEN_FMASK);
    }
    let end = |b: u64, len: u64| Some(b.saturating_add(len));
    let colour = (t.base, target_bytes(t, false).ok().and_then(|r| end(r.base, r.len)));
    let aux = |b: u64, size: Result<u64, &'static str>| if b == 0 { None } else { Some((b, size.ok().and_then(|s| end(b, s)))) };
    let dcc = dcc.map(|d| (d.base, d.size.ok().and_then(|s| end(d.base, s))));
    let cmask = cmask.and_then(|b| aux(b, cmask_bind(regs, slot, t).size));
    let fmask = fmask.and_then(|b| aux(b, fmask_extent(regs, slot, t).1));
    match first_overlap(&[Some(colour), cmask, fmask, dcc]) {
        Some(name) => Err(name),
        None => Ok(()),
    }
}

/// The colour slot `slot`'s planes are bases the layout can lay and are disjoint memory (rows of the colour plane rules, see the module
/// text). `t` is the slot's spec as `color_target_spec` made it from `regs`.
pub(in crate::gpu::native_frame::images) fn proven(regs: &Regs, slot: u32, t: &TargetSpec) -> Result<(), &'static str> {
    let [cmask, fmask] = aux_planes(regs, slot);
    let dcc = dcc_on(regs, slot).then(|| color_dcc_base(regs, slot));
    let key = (*t, cmask, fmask, dcc, ctx_reg(regs, 0x28EE0 + 4 * slot), ctx_reg(regs, color_info_addr(slot)));
    let at = (slot & 7) as usize;
    if let Some(answer) = LAST.with(|last| last.borrow()[at].filter(|(k, _)| *k == key).map(|(_, a)| a)) {
        return answer;
    }
    let answer = decide(regs, slot, t, cmask, fmask);
    LAST.with(|last| last.borrow_mut()[at] = Some((key, answer)));
    answer
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::regs::Space;

    fn set(r: &mut Regs, a: u32, v: u32) {
        r.set(Space::Ctx, (a - 0x28000) / 4, v);
    }

    /// Slot `slot`: RGBA16F 3840x2160 in swizzle mode `sw` at `base`, DCC on (with its pipe aligned bit) at `dcc` when non-zero.
    fn slot_regs(slot: u32, sw: u32, base: u64, dcc: u64) -> Regs {
        let mut r = Regs::new();
        set(&mut r, 0x28C60 + 0x3C * slot, (base >> 8) as u32);
        set(&mut r, 0x28E40 + 4 * slot, (base >> 40) as u32);
        set(&mut r, 0x28C70 + 0x3C * slot, (12 << 2) | (7 << 8) | if dcc != 0 { 1 << 28 } else { 0 });
        set(&mut r, 0x28EC0 + 4 * slot, (3839 << 14) | 2159);
        set(&mut r, 0x28EE0 + 4 * slot, (sw << 14) | if dcc != 0 { (1 << 24) | (1 << 30) } else { 0 });
        set(&mut r, 0x28C94 + 0x3C * slot, (dcc >> 8) as u32);
        set(&mut r, 0x28EA0 + 4 * slot, (dcc >> 40) as u32);
        r
    }

    /// The CMASK and FMASK words, with the INFO flags that name the planes (`aux_planes`: FAST_CLEAR names CMASK, COMPRESSION names both). A zero
    /// plane is left absent where the flags allow; a FMASK with no CMASK gets a CMASK far from every other plane.
    fn set_aux(r: &mut Regs, slot: u32, cmask: u64, fmask: u64) {
        let flags = if fmask != 0 { 1 << 14 } else if cmask != 0 { 1 << 13 } else { 0 };
        or_info(r, slot, flags);
        let cmask = if cmask == 0 && fmask != 0 { 0x30_0000_0000 } else { cmask };
        set_aux_words(r, slot, cmask, fmask);
    }

    fn or_info(r: &mut Regs, slot: u32, bits: u32) {
        let info = 0x28C70 + 0x3C * slot;
        let word = ctx_reg(r, info);
        set(r, info, word | bits);
    }

    fn set_aux_words(r: &mut Regs, slot: u32, cmask: u64, fmask: u64) {
        set(r, 0x28C7C + 0x3C * slot, (cmask >> 8) as u32);
        set(r, 0x28E60 + 4 * slot, (cmask >> 40) as u32);
        set(r, 0x28C84 + 0x3C * slot, (fmask >> 8) as u32);
        set(r, 0x28E80 + 4 * slot, (fmask >> 40) as u32);
    }

    /// The game's colour target (slot 1: 4K RGBA16F, mode 27, DCC) and its DCC are laid end to end: the colour plane is
    /// 0x7E80000 bytes, the DCC 0x48000.
    const COLOUR: u64 = 0x10_bf90_0000;
    const DCC: u64 = 0x10_ea7f_8000;

    fn colour_len() -> u64 {
        target_bytes(&color_target_spec(&slot_regs(1, 27, COLOUR, 0), 1).unwrap(), false).unwrap().len
    }

    /// CB_COLOR1_INFO of a DCC colour target whose ENDIAN no CB plan admits: 8_8_8_8 UNORM (a 4 byte element) under 8IN64 (an 8 byte unit
    /// spans more than one element). `color_endian_ok` refuses it, as `saved_planes` does for the same FORMAT/ENDIAN. RGBA16F (8 byte
    /// element) is not such a target: its ENDIAN 1 is admitted through the packed plan (`format_table::color_plan_endian`, cbpack).
    const ENDIAN_REFUSED_INFO: u32 = (10 << 2) | (1 << 28) | 3;

    /// Slot 1 of the game's layout with `ENDIAN_REFUSED_INFO`, its DCC at `dcc`.
    fn endian_refused_regs(dcc: u64) -> Regs {
        let mut r = slot_regs(1, 27, COLOUR, dcc);
        set(&mut r, 0x28C70 + 0x3C, ENDIAN_REFUSED_INFO);
        r
    }

    /// The colour plane of `ENDIAN_REFUSED_INFO`'s format as the decode makes it once the ENDIAN is none (the plane the research pass sizes).
    fn endian_refused_len() -> u64 {
        let mut r = slot_regs(1, 27, COLOUR, 0);
        set(&mut r, 0x28C70 + 0x3C, ENDIAN_REFUSED_INFO & !(1 << 28) & !3);
        target_bytes(&color_target_spec(&r, 1).unwrap(), false).unwrap().len
    }

    /// Every value of the swizzle-mode field: a zero base refuses, a base off the mode's block refuses, a base on it is accepted
    /// (a mode with no block size here, the linear and variable modes, takes any non-zero base as the depth plane does).
    #[test]
    fn the_colour_planes_base_must_be_non_zero_and_on_its_swizzle_block() {
        for sw in 0..32u32 {
            for base in [0u64, 0x100, 0x1000, 0x1_0000, 0x1_8000, 0x10_0000_0000] {
                let mut r = slot_regs(1, sw, base, 0);
                let want_ok = base != 0 && depthproof::block_bytes(sw).is_none_or(|b| base % b == 0);
                match color_target_spec(&r, 1) {
                    Ok(_) => assert!(want_ok, "mode {sw} base {base:#x} was accepted"),
                    Err(e) => {
                        assert!(!want_ok, "mode {sw} base {base:#x} was refused as {e}");
                        assert_eq!(e, TARGET_BASE_UNPROVEN_COLOUR, "mode {sw} base {base:#x}");
                    }
                }
                // The extension word (bit 40 up) is part of the base.
                set(&mut r, 0x28E40 + 4, 1);
                let want_ok = depthproof::block_bytes(sw).is_none_or(|b| (base | 1 << 40) % b == 0);
                assert_eq!(color_target_spec(&r, 1).is_ok(), want_ok, "mode {sw} base {base:#x} with the extension");
            }
        }
    }

    /// DCC on with no base refuses; with a base it is accepted, whatever its alignment (no source for one); DCC off ignores a DCC base word.
    #[test]
    fn dcc_without_a_base_refuses_and_a_base_is_enough() {
        let mut r = slot_regs(1, 27, COLOUR, 0);
        set(&mut r, 0x28C70 + 0x3C, (12 << 2) | (7 << 8) | (1 << 28));
        assert_eq!(color_target_spec(&r, 1).unwrap_err(), TARGET_BASE_UNPROVEN_DCC);
        for dcc in [DCC, 0x10_ea7f_9000, 0x10_ea7f_0100] {
            assert!(color_target_spec(&slot_regs(1, 27, COLOUR, dcc), 1).is_ok(), "dcc {dcc:#x}");
        }
        // Without DCC the word is not a plane (a stale DCC base inside the colour plane changes nothing).
        let mut r = slot_regs(1, 27, COLOUR, 0);
        set(&mut r, 0x28C94 + 0x3C, (COLOUR >> 8) as u32);
        assert!(color_target_spec(&r, 1).is_ok());
    }

    /// Every pair of the four planes, each as the first of its pair in `PLANES` order: laid end to end they pass, one byte overlapped
    /// they refuse by the pair's name. CMASK and FMASK have no size, so the overlap is a base inside the other's range or on the same
    /// base.
    #[test]
    fn every_pair_of_the_four_planes_that_overlaps_refuses_by_name() {
        let len = colour_len();
        let dcc_len = 0x48000u64;
        // End to end: the game's layout, the CMASK and FMASK past the DCC, each on its own base.
        let (cmask, fmask) = (DCC + dcc_len, DCC + dcc_len + 0x1000);
        let mut r = slot_regs(1, 27, COLOUR, DCC);
        assert!(color_target_spec(&r, 1).is_ok());
        set_aux(&mut r, 1, cmask, fmask);
        assert!(color_target_spec(&r, 1).is_ok());
        assert!(COLOUR + len <= DCC, "the game's colour plane ends before its DCC");

        let cases: [(&str, u64, u64, u64, u64); 6] = [
            // (name, colour base, dcc base, cmask base, fmask base)
            ("target_ranges_overlap:colour+cmask", COLOUR, DCC, COLOUR + len - 0x100, 0),
            ("target_ranges_overlap:colour+fmask", COLOUR, DCC, 0, COLOUR + 0x100),
            ("target_ranges_overlap:colour+dcc", COLOUR, COLOUR + len - 0x1000, 0, 0),
            ("target_ranges_overlap:cmask+fmask", COLOUR, DCC, cmask, cmask),
            ("target_ranges_overlap:cmask+dcc", COLOUR, DCC, DCC + dcc_len - 0x100, 0),
            ("target_ranges_overlap:fmask+dcc", COLOUR, DCC, 0, DCC + 0x100),
        ];
        for (name, cb, dcc, cm, fm) in cases {
            let mut r = slot_regs(1, 27, cb, dcc);
            set_aux(&mut r, 1, cm, fm);
            assert_eq!(color_target_spec(&r, 1).unwrap_err(), name);
        }
        // The edge: a DCC that starts exactly where the colour plane ends is no overlap (half open); one byte earlier is.
        assert!(color_target_spec(&slot_regs(1, 27, COLOUR, COLOUR + len), 1).is_ok());
        assert_eq!(color_target_spec(&slot_regs(1, 27, COLOUR, COLOUR + len - 0x1000), 1).unwrap_err(), "target_ranges_overlap:colour+dcc");
        // The colour plane starting inside the DCC's range overlaps the same way round.
        assert_eq!(color_target_spec(&slot_regs(1, 27, 0x10_ea80_0000, DCC), 1).unwrap_err(), "target_ranges_overlap:colour+dcc");
        // The slot's own planes only: another slot's DCC over this colour plane is not this slot's question.
        let mut r = slot_regs(1, 27, COLOUR, DCC);
        set(&mut r, 0x28C94, (COLOUR >> 8) as u32);
        set(&mut r, 0x28C70, (12 << 2) | (7 << 8) | (1 << 28));
        assert!(color_target_spec(&r, 1).is_ok());
    }

    /// covcb2m (rows ctx-1043, 1045, 1051, 1052): a base word with its flag clear names no plane and is not read; with the flag on the plane is
    /// present, a zero base is `target_base_unproven:cmask` or `:fmask`, and distinct bases pass. Every flag combination.
    #[test]
    fn covcb2m_planes_present_by_flag() {
        let far = 0x30_0000_0000u64;
        for flags in 0..4u32 {
            // Words on the colour plane's own base (Mesa's form for a plane the surface lacks) with the flags off: not read, no overlap.
            let mut r = slot_regs(1, 27, COLOUR, DCC);
            set_aux_words(&mut r, 1, COLOUR, COLOUR);
            or_info(&mut r, 1, flags << 13);
            let want = match flags { 0 => Ok(()), 1 | 2 => Err("target_ranges_overlap:colour+cmask"), _ => Err("target_ranges_overlap:colour+cmask") };
            assert_eq!(color_target_spec(&r, 1).map(|_| ()), want, "flags {flags} words on the colour base");
            // Zero words: absent planes are fine, present planes have no address.
            let mut r = slot_regs(1, 27, COLOUR, DCC);
            or_info(&mut r, 1, flags << 13);
            let want = match flags { 0 => Ok(()), 1 | 2 | 3 => Err("target_base_unproven:cmask"), _ => unreachable!() };
            assert_eq!(color_target_spec(&r, 1).map(|_| ()), want, "flags {flags} zero words");
            // CMASK present, FMASK zero: COMPRESSION (bit 14) names FMASK too.
            let mut r = slot_regs(1, 27, COLOUR, DCC);
            or_info(&mut r, 1, flags << 13);
            set_aux_words(&mut r, 1, far, 0);
            let want = if flags & 2 != 0 { Err("target_base_unproven:fmask") } else { Ok(()) };
            assert_eq!(color_target_spec(&r, 1).map(|_| ()), want, "flags {flags} cmask only");
            // Distinct bases: every flag combination passes.
            let mut r = slot_regs(1, 27, COLOUR, DCC);
            or_info(&mut r, 1, flags << 13);
            set_aux_words(&mut r, 1, far, far + 0x10000);
            let t = color_target_spec(&r, 1).unwrap_or_else(|e| panic!("flags {flags}: {e}"));
            assert_eq!(t.compressed, true);
            // The same registers with the observing decode (run-all) give the same answer.
            assert_eq!(observe_slot1(&r).0, Ok(t), "flags {flags} observe");
        }
        // Flags on with a base inside another plane still names the pair.
        let mut r = slot_regs(1, 27, COLOUR, DCC);
        set_aux(&mut r, 1, DCC + 0x100, far);
        assert_eq!(color_target_spec(&r, 1).unwrap_err(), "target_ranges_overlap:cmask+dcc");
        // Flags with no DCC: the DCC plane is absent (its stale base is not a plane) and the surface is still compressed storage.
        let mut r = slot_regs(1, 27, COLOUR, 0);
        set(&mut r, 0x28C94 + 0x3C, (COLOUR >> 8) as u32);
        set_aux(&mut r, 1, far, far + 0x10000);
        let t = color_target_spec(&r, 1).unwrap();
        assert!(t.compressed && !dcc_on(&r, 1));
    }

    /// `meet` over every combination of proven and unproven sizes.
    #[test]
    fn meet_takes_a_base_inside_a_proven_range_and_equal_bases_of_unproven_ones() {
        let known = |b: u64, e: u64| (b, Some(e));
        let open = |b: u64| (b, None);
        assert!(meet(known(0x100, 0x200), known(0x1FF, 0x300)));
        assert!(!meet(known(0x100, 0x200), known(0x200, 0x300)));
        assert!(!meet(known(0x200, 0x300), known(0x100, 0x200)));
        assert!(meet(known(0x100, 0x200), open(0x100)));
        assert!(meet(known(0x100, 0x200), open(0x1FF)));
        assert!(!meet(known(0x100, 0x200), open(0x200)));
        assert!(!meet(known(0x100, 0x200), open(0xFF)));
        assert!(meet(open(0x1FF), known(0x100, 0x200)));
        assert!(!meet(open(0x200), known(0x100, 0x200)));
        assert!(meet(open(0x300), open(0x300)));
        assert!(!meet(open(0x300), open(0x301)));
    }

    /// The failing rules and the research lines of a run-all decode of slot 1.
    fn observe_slot1(r: &Regs) -> (Result<TargetSpec, &'static str>, Vec<String>, Vec<String>) {
        let mut evidence = crate::gpu::native_frame::issue::allwhy::Evidence::default();
        let result = observe_target_spec(r, Some(1), &mut evidence);
        let lines = evidence.reason_lines();
        let failures = lines.iter().filter(|l| l.starts_with("failure ")).cloned().collect();
        let research = lines.iter().filter(|l| l.starts_with("research ")).cloned().collect();
        (result, failures, research)
    }

    /// fixm4tgt: the colour proof stops where strict stops. The run-all decode's result is strict's (`color_target_spec`), its one failing
    /// rule is that stop, and every plane rule after it is a research line only: a stop inside the colour proof (the colour base off its
    /// swizzle block, then a DCC with no base), a stop before it (ENDIAN, then DCC over the colour plane), an overlap stop alone, and the
    /// game's layout (must change nothing: no failing rule, no research line).
    #[test]
    fn fixm4tgt_colour_proof_stops_where_strict_stops_and_later_planes_are_research() {
        let len = colour_len();
        // The stop inside the colour proof.
        let mut r = slot_regs(1, 27, COLOUR | 0x100, 0);
        set(&mut r, 0x28C70 + 0x3C, (12 << 2) | (7 << 8) | (1 << 28));
        assert_eq!(color_target_spec(&r, 1), Err(TARGET_BASE_UNPROVEN_COLOUR));
        let (result, failures, research) = observe_slot1(&r);
        assert_eq!(result, Err(TARGET_BASE_UNPROVEN_COLOUR));
        assert_eq!(failures.len(), 1, "{failures:#?}");
        assert!(failures[0].starts_with(&format!("failure {TARGET_BASE_UNPROVEN_COLOUR} ")), "{failures:#?}");
        assert_eq!(research, [format!("research {TARGET_BASE_UNPROVEN_DCC}: color slot 1: DCC base: after native stop at {TARGET_BASE_UNPROVEN_COLOUR}")]);
        // The stop before it: ENDIAN, then the DCC over the colour plane.
        let r = endian_refused_regs(COLOUR + endian_refused_len() - 0x1000);
        assert_eq!(color_target_spec(&r, 1), Err(name::TARGET_ENDIAN));
        let (result, failures, research) = observe_slot1(&r);
        assert_eq!(result, Err(name::TARGET_ENDIAN));
        assert_eq!(failures.len(), 1, "{failures:#?}");
        assert!(failures[0].starts_with(&format!("failure {} ", name::TARGET_ENDIAN)), "{failures:#?}");
        assert_eq!(research, [format!("research target_ranges_overlap:colour+dcc: color slot 1: overlapping color target planes: after native stop at {}",
            name::TARGET_ENDIAN)]);
        // The overlap as the stop: one failing rule, nothing after it.
        let r = slot_regs(1, 27, COLOUR, COLOUR + len - 0x1000);
        assert_eq!(color_target_spec(&r, 1), Err("target_ranges_overlap:colour+dcc"));
        let (result, failures, research) = observe_slot1(&r);
        assert_eq!(result, Err("target_ranges_overlap:colour+dcc"));
        assert_eq!(failures.len(), 1, "{failures:#?}");
        assert!(research.is_empty(), "{research:#?}");
        // Must change nothing: the game's layout.
        let r = slot_regs(1, 27, COLOUR, DCC);
        let (result, failures, research) = observe_slot1(&r);
        assert_eq!(result, color_target_spec(&r, 1));
        assert!(result.is_ok() && failures.is_empty() && research.is_empty(), "{failures:#?} {research:#?}");
    }

    /// fixm4tgt: the what-if survey seals nothing past the native stop. With ENDIAN refused (proved words), the ENDIAN row is the exact
    /// refusal and every later field and plane row of the slot is `earlier_target_predicate_refused`; with ENDIAN clean the same rows
    /// keep their exact outcomes (must change nothing).
    #[test]
    fn fixm4tgt_survey_rows_after_the_native_stop_are_unresolved() {
        use crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::test_checks;
        let at = crate::gpu::native_frame::compute::At { queue: 0, submit: 0, seq: 1, packet: 0 };
        let after = Outcome::Unresolved("earlier_target_predicate_refused");
        // The refused ENDIAN must be one the CB plan really refuses: RGBA16F under 8IN16 is admitted, so its row is `Exact(true)`.
        assert!(format_table::color_plan_endian(10, 0, 0, 3).is_err() && format_table::color_plan_endian(12, 7, 0, 1).is_ok());
        let r = endian_refused_regs(COLOUR + endian_refused_len() - 0x1000);
        assert_eq!(color_target_spec(&r, 1), Err(name::TARGET_ENDIAN));
        let mut scope = Scope::default();
        what_if_target_spec(&r, Some(1), &mut Visit { at, scope: &mut scope });
        let endian = test_checks(&scope, at, "draw.color.endian");
        assert!(endian.iter().any(|(part, outcome, _)| *part == 1 && *outcome == Outcome::Exact(false)), "{endian:?}");
        for id in ["draw.color.view_mip", "draw.color.max_mip", "draw.color.sw_mode", "draw.color.slice_order", "draw.color.sample_fragment_match",
            "target_ranges_overlap:colour+dcc"] {
            let rows = test_checks(&scope, at, id);
            assert!(!rows.is_empty() && rows.iter().all(|(_, outcome, _)| *outcome == after), "{id}: {rows:?}");
        }
        let r = slot_regs(1, 27, COLOUR, DCC);
        let mut scope = Scope::default();
        what_if_target_spec(&r, Some(1), &mut Visit { at, scope: &mut scope });
        for id in ["draw.color.endian", "draw.color.sample_fragment_match", "target_ranges_overlap:colour+dcc"] {
            let rows = test_checks(&scope, at, id);
            assert!(!rows.is_empty() && rows.iter().all(|(_, outcome, _)| *outcome == Outcome::Exact(true)), "{id}: {rows:?}");
        }
    }

    /// fixm4tgt: the survey's ENDIAN row is the decode's own answer on the proved INFO word, not a fixed refusal. RGBA16F under 8IN16 is a
    /// channel-aligned unit of an 8 byte element, admitted through the packed plan: strict does not stop at ENDIAN and the row is `Exact(true)`
    /// with the word as its operand (the failure this fixture produced when it was taken for a refusal). 8_8_8_8 under 8IN64 is refused by
    /// both plans: strict stops at ENDIAN and the row is `Exact(false)` on the same operand. Every unit of every format agrees with strict.
    #[test]
    fn fixm4tgt_endian_row_follows_the_plan_for_admitted_and_refused_words() {
        use crate::gpu::native_frame::issue::allwhy::what_if::wifdraw::test_checks;
        let at = crate::gpu::native_frame::compute::At { queue: 0, submit: 0, seq: 1, packet: 0 };
        let row = |r: &Regs| {
            let mut scope = Scope::default();
            what_if_target_spec(r, Some(1), &mut Visit { at, scope: &mut scope });
            test_checks(&scope, at, "draw.color.endian")
        };
        // Admitted: 8IN16 on 16_16_16_16 FLOAT.
        let mut admitted = slot_regs(1, 27, COLOUR, DCC);
        let word = (12 << 2) | (7 << 8) | (1 << 28) | 1;
        set(&mut admitted, 0x28C70 + 0x3C, word);
        assert_ne!(color_target_spec(&admitted, 1), Err(name::TARGET_ENDIAN));
        assert_eq!(row(&admitted), [(1, Outcome::Exact(true), Some(u64::from(word)))]);
        // Refused: 8IN64 on 8_8_8_8 UNORM.
        let refused = endian_refused_regs(DCC);
        assert_eq!(color_target_spec(&refused, 1), Err(name::TARGET_ENDIAN));
        assert_eq!(row(&refused), [(1, Outcome::Exact(false), Some(u64::from(ENDIAN_REFUSED_INFO)))]);
        // The row is the plan's answer for every FORMAT and ENDIAN of a UNORM, RGBA-ordered target.
        for format in 1..32u32 {
            for endian in 0..4u32 {
                let mut r = slot_regs(1, 27, COLOUR, DCC);
                let word = (format << 2) | (1 << 28) | endian;
                set(&mut r, 0x28C70 + 0x3C, word);
                let ok = endian == 0 || format_table::color_plan_endian(format, 0, 0, endian).is_ok();
                if let [(1, Outcome::Exact(pass), Some(_))] = row(&r)[..] {
                    assert_eq!(pass, ok, "format {format} endian {endian}");
                    assert_eq!(color_target_spec(&r, 1) == Err(name::TARGET_ENDIAN), !ok, "format {format} endian {endian}");
                }
            }
        }
    }

    /// The game's own layouts change nothing: the colour planes of every slot the registers of the game name, DCC on or off, every slot
    /// index, the answer of an unchanged target again, and a changed target after it.
    #[test]
    fn the_games_own_layout_changes_nothing_in_every_slot_and_is_answered_again_when_unchanged() {
        for slot in 0..8u32 {
            let plain = slot_regs(slot, 27, COLOUR, 0);
            let with_dcc = slot_regs(slot, 27, COLOUR, DCC);
            for _ in 0..3 {
                assert!(color_target_spec(&plain, slot).is_ok(), "slot {slot}");
                assert!(color_target_spec(&with_dcc, slot).is_ok(), "slot {slot} dcc");
            }
            // Another target in the same slot is a new question, not the remembered answer.
            let moved = slot_regs(slot, 27, COLOUR + 0x1_0000, DCC);
            assert!(color_target_spec(&moved, slot).is_ok());
            let bad = slot_regs(slot, 27, COLOUR | 0x100, DCC);
            assert_eq!(color_target_spec(&bad, slot).unwrap_err(), TARGET_BASE_UNPROVEN_COLOUR);
            assert_eq!(color_target_spec(&bad, slot).unwrap_err(), TARGET_BASE_UNPROVEN_COLOUR);
            assert!(color_target_spec(&plain, slot).is_ok(), "slot {slot} after a refusal");
        }
    }
}
