//! Two proofs a depth target's own registers owe before its planes are taken as they are given: each bound plane's base is a base
//! the address library can lay a surface on (`depth_base_unproven`), and the depth plane, the stencil plane and the HTILE of one
//! target are three different pieces of memory (`depth_ranges_overlap`).
//!
//! Sources:
//! - Base alignment: AMD's address library (addrlib, `Gfx10Lib::HwlComputeSurfaceInfo`): a surface's `baseAlign` is its swizzle
//!   mode's block size (`AddrSwizzleMode` in `addrtypes.h`: the 256B modes 1 to 3 are 256 bytes, the 4KB modes 4 to 7 and 20 to 23 are
//!   4096, the 64KB modes 8 to 11, 16 to 19 and 24 to 27 are 65536; the same table as `detile::block_log2`). A base that is not a
//!   multiple of it is not an address the layout describes. The old core refused a base off 64 KiB (`images.rs depth_planes`) and
//!   the game ran on it, so the game's own depth bases are aligned. A base of 0 is no address (DB_Z_READ_BASE 0 is the register's
//!   reset value, a plane that was never programmed).
//! - Disjoint planes: the three byte ranges (depth: the proven layout, `target_bytes`; stencil: `stencil_bytes`; HTILE:
//!   `metaclear::htile_size`) are laid end to end by the driver; two that overlap mean a base or a size is wrong (the old core's
//!   `RangesOverlap`). Ranges are half open: the game's own 3840x2160 target lays its depth plane, stencil plane and HTILE exactly
//!   end to end, which is no overlap.
//!
//! Cost: `bases_proven` is two integer compares (and two remainders) per depth bind. `planes_disjoint` is three range compares per
//! distinct target; a target equal to the last one asked about (and the same HTILE words) is one equality test on a few words, the
//! layout sizes are not made again.

use super::*;
use std::cell::Cell;

/// A depth or stencil plane base that is zero or off its swizzle block (see the module text).
pub const DEPTH_BASE_UNPROVEN: &str = "depth_base_unproven";
/// Two of a target's depth, stencil and HTILE byte ranges overlap (see the module text).
pub const DEPTH_RANGES_OVERLAP: &str = "depth_ranges_overlap";

const DEPTH_BASE: DrawRule = DrawRule::new("draw.depth.base", DEPTH_BASE_UNPROVEN, ADDRLIB);
const STENCIL_BASE: DrawRule = DrawRule::new("draw.stencil.base", DEPTH_BASE_UNPROVEN, ADDRLIB);

/// The block size of a swizzle mode in bytes (addrlib `baseAlign`), None for a mode with no block size here (linear, the variable
/// block sizes): those modes are refused by name by their layout, not here.
pub(in crate::gpu::native_frame::images) fn block_bytes(sw_mode: u32) -> Option<u64> {
    Some(match sw_mode {
        1..=3 => 1 << 8,
        4..=7 | 20..=23 => 1 << 12,
        8..=11 | 16..=19 | 24..=27 => 1 << 16,
        _ => return None,
    })
}

/// A plane base is no address when it is zero or off its swizzle block.
pub(in crate::gpu::native_frame::images) fn base_ok(base: u64, sw_mode: u32) -> bool {
    admit_plane_base(&mut rdna::seal::Evaluation::off(), base, sw_mode)
}

#[inline(always)]
fn plane_base_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, base: u64, sw_mode: u32,
) -> bool {
    if base != 0 && block_bytes(sw_mode).is_none_or(|block| base % block == 0) {
        rdna::decide!(P, evaluation, "draw.plane.base.aligned", true)
    } else {
        rdna::decide!(P, evaluation, "draw.plane.base.zero_or_unaligned", false)
    }
}

#[inline(always)]
fn admit_plane_base<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, base: u64, sw_mode: u32,
) -> bool {
    let valid = plane_base_predicate(evaluation, base, sw_mode);
    rdna::consume_decision!(P, evaluation, "draw.plane.base.admission", valid)
}

fn report_base(rule: DrawRule, part: u8, base: u64, mode: u32, visit: &mut Visit<'_>) -> bool {
    let valid = base_ok(base, mode);
    visit.check(rule, part, Outcome::Exact(valid), Some(base));
    valid
}

/// Every plane the target binds has a base the address library can lay it on: the depth plane at `t.base` in `t.sw_mode`, the stencil
/// plane (when it is on) at `t.stencil_base` in `t.stencil_sw_mode`.
pub(in crate::gpu::native_frame::images) fn bases_proven(t: &TargetSpec) -> Result<(), &'static str> {
    if !base_ok(t.base, t.sw_mode) || (t.stencil && !base_ok(t.stencil_base, t.stencil_sw_mode)) {
        return Err(DEPTH_BASE_UNPROVEN);
    }
    Ok(())
}

pub(super) fn observe_bases<const OBSERVE: bool>(checks: &mut TargetChecks<OBSERVE>, depth: Option<(u64, u32)>, stencil: Option<(u64, u32)>) -> Result<(), &'static str> {
    for (plane, rule, field, select, lo, hi) in [
        (depth, DEPTH_BASE, "depth base and swizzle block", 0x28040, 0x28048, 0x28068),
        (stencil, STENCIL_BASE, "stencil base and swizzle block", 0x28044, 0x2804c, 0x2806c),
    ] {
        if let Some((base, mode)) = plane {
            let mut marked = None;
            if OBSERVE && let Some((regs, at, scope)) = &mut checks.shadow {
                let mut visit = Visit { at: *at, scope };
                let word = |addr| target_word(regs, addr);
                let prior = [0x28008, 0x28040, 0x28044].into_iter().all(|addr| word(addr).is_some())
                    && (select == 0x28040 || [0x28048, 0x28068].into_iter().all(|addr| word(addr).is_some()));
                if prior && checks.first.is_some() {
                    visit.check(rule, 8, Outcome::Unresolved("earlier_target_predicate_refused"), Some(base));
                } else if prior && word(lo).is_some() && word(hi).is_some() {
                    marked = Some(report_base(rule, 8, base, mode, &mut visit));
                } else {
                    let check = |visit: &mut Visit<'_>| {
                        what_if_base(rule, 8, word(lo), word(hi), word(select).map(|info| (info >> 4) & 31), visit);
                    };
                    if prior {
                        check(&mut visit);
                    } else {
                        visit.assuming("earlier_depth_target_gates_pass", check);
                    }
                }
            }
            checks.require(marked.unwrap_or_else(|| base_ok(base, mode)), DEPTH_BASE_UNPROVEN, field)?;
        }
    }
    Ok(())
}

fn overlap(a: (u64, u64), b: (u64, u64)) -> bool {
    admit_depth_pair(&mut rdna::seal::Evaluation::off(), a, b)
}

#[inline(always)]
fn depth_pair_predicate<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, a: (u64, u64), b: (u64, u64)) -> bool {
    if a.0 < b.1 && b.0 < a.1 {
        rdna::decide!(P, evaluation, "draw.depth.planes.overlap", true)
    } else {
        rdna::decide!(P, evaluation, "draw.depth.planes.disjoint", false)
    }
}

#[inline(always)]
pub(in crate::gpu::native_frame::images) fn admit_depth_pair<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, a: (u64, u64), b: (u64, u64)) -> bool {
    let overlap = depth_pair_predicate(evaluation, a, b);
    rdna::consume_decision!(P, evaluation, "draw.depth.planes.admission", overlap)
}

pub(in crate::gpu::native_frame::images) fn depth_pair_row(check: &'static str) -> rdna::seal::RowKey<'static> {
    rdna::seal::RowKey { family: "wifdraw", owner: "images/depthproof.rs::observe_overlaps", check,
        part: "8", prerequisite: "both planes enabled and extent and bases proved" }
}

/// Whether any two of the half-open byte ranges `[base, end)` that are known overlap. A range that is not known (its size is not
/// proven) is not compared: that plane is refused by its own name where its size is asked for.
pub(in crate::gpu::native_frame::images) fn ranges_overlap(spans: &[Option<(u64, u64)>]) -> bool {
    spans.iter().enumerate().any(|(i, a)| match a {
        Some(a) => spans[i + 1..].iter().flatten().any(|b| overlap(*a, *b)),
        None => false,
    })
}

pub(super) fn observe_overlaps<const OBSERVE: bool>(checks: &mut TargetChecks<OBSERVE>, t: &TargetSpec, htile: u64, pipe_aligned: bool) -> Result<(), &'static str> {
    let [mut depth, mut stencil, meta] = spans_of(t, htile, pipe_aligned);
    if !base_ok(t.base, t.sw_mode) { depth = None; }
    if t.stencil && !base_ok(t.stencil_base, t.stencil_sw_mode) { stencil = None; }
    for (pair, field) in [
        (t.stencil.then_some((depth, stencil)), "depth+stencil"),
        (t.compressed.then_some((depth, meta)), "depth+HTILE"),
        ((t.stencil && t.compressed).then_some((stencil, meta)), "stencil+HTILE"),
    ] {
        let mut checked = None;
        let all_prior_pass = checks.first.is_none();
        if OBSERVE && let Some((regs, at, scope)) = &mut checks.shadow {
            let mut visit = Visit { at: *at, scope };
            let rule = DrawRule::new(field, DEPTH_RANGES_OVERLAP, ADDRLIB);
            if depth_span_inputs(regs) && let Some((Some(a), Some(b))) = pair && all_prior_pass {
                let disjoint = if let Some(mut evaluation) = visit.evaluation(depth_pair_row(field),
                    "decoded_spans", "two_ranges", rdna::seal::Provenance::Exact {
                        facts: "command-local DB plane bases and proved AddrLib extents",
                    }, 0, "depth_plane_overlap") {
                    !admit_depth_pair(&mut evaluation, a, b)
                } else {
                    !overlap(a, b)
                };
                visit.check(rule, 8, Outcome::Exact(disjoint), None);
                checked = Some(disjoint);
            } else {
                let outcome = if !depth_span_inputs(regs) {
                    Outcome::Unresolved("depth_plane_span_operand_absent")
                } else {
                    match pair {
                        Some((Some(_), Some(_))) => Outcome::Unresolved("earlier_target_predicate_refused"),
                        Some(_) => Outcome::Unresolved("depth_plane_extent_not_proved"),
                        None => Outcome::NotApplicable("depth_plane_unbound"),
                    }
                };
                visit.check(rule, 8, outcome, None);
            }
        }
        match pair {
            Some((Some(a), Some(b))) => { checks.require(checked.unwrap_or_else(|| !overlap(a, b)), DEPTH_RANGES_OVERLAP, field)?; }
            Some(_) => checks.blocked(field, "proved plane spans"),
            None => {}
        }
    }
    Ok(())
}

fn depth_span_inputs(regs: &Regs) -> bool {
    let proved = |addr| regs.proven_addr(addr);
    if ![0x28008, 0x2801c, 0x28040, 0x28044].into_iter().all(proved) { return false; }
    let zinfo = ctx_reg(regs, 0x28040);
    let sinfo = ctx_reg(regs, 0x28044);
    (zinfo & 3 == 0 || [0x28048, 0x28068].into_iter().all(proved))
        && (sinfo & 1 == 0 || [0x2804c, 0x2806c].into_iter().all(proved))
        && (!depth_htile_enabled(zinfo) || [0x28014, 0x28078, 0x28abc].into_iter().all(proved))
}

/// AMD CB/DB BASE and BASE_HI store address bits 39:8 and 47:40 respectively.
pub(super) fn what_if_base(rule: DrawRule, part: u8, lo: Option<u32>, hi: Option<u32>, mode: Option<u32>, visit: &mut Visit<'_>) {
    let hi = hi.map(|word| word as u8);
    let base = lo.zip(hi).map(|(lo, hi)| (u64::from(lo) << 8) | (u64::from(hi) << 40));
    if let (Some(base), Some(mode)) = (base, mode) {
        report_base(rule, part, base, mode, visit);
    } else {
        // BASE and BASE_HI reconstruct every address in units of 256 bytes.
        // For each permitted block size the decision depends only on whether
        // the whole address is zero and whether its low alignment bits are zero.
        // Those classes cover both known and missing words; any high bits are
        // multiples of all three block sizes and cannot change the alignment.
        let record = |mode, visit: &mut Visit<'_>| {
            let alignment = block_bytes(mode).unwrap_or(256);
            let units = (alignment >> 8) as u32;
            let scenario = match alignment {
                4_096 => "alignment_4k",
                65_536 => "alignment_64k",
                _ => "alignment_256_or_deferred",
            };
            visit.check(rule, part, Outcome::DrawDomain(Domain::PlaneBase { lo, hi, low_mask: units - 1 }), None);
            // The low word is zero, nonzero aligned, or unaligned. A high
            // word can change the result only in the first class. Keep known
            // operands and run one representative of each feasible class.
            let low_words = match lo {
                Some(lo) => [Some(lo), None, None],
                None => [Some(0), Some(units), (units > 1).then_some(1)],
            };
            for low in low_words.into_iter().flatten() {
                let high_words = [Some(hi.unwrap_or(0)), (hi.is_none() && low == 0).then_some(1)];
                for high in high_words.into_iter().flatten() {
                    let base = (u64::from(low) << 8) | (u64::from(high) << 40);
                    let class = if base == 0 { "plane_base_zero" } else if low & (units - 1) == 0 {
                        "plane_base_nonzero_aligned"
                    } else { "plane_base_unaligned" };
                    let valid = if let Some(mut evaluation) = visit.plane_base_evaluation(rule, part, scenario, class) {
                        admit_plane_base(&mut evaluation, base, mode)
                    } else {
                        base_ok(base, mode)
                    };
                    visit.check(rule, part, Outcome::Assumed { pass: valid, proof: class }, Some(base));
                }
            }
        };
        if let Some(mode) = mode {
            record(mode, visit);
        } else {
            // Bases have 256-byte units, so the 256-byte alignment class and
            // modes with no block rule give the same base-predicate result.
            // These classes cover all 32 modes and retain any known base words.
            for (guard, representative) in [
                ("SW_MODE in 0..=3,12..=15,28..=31", 0),
                ("SW_MODE in 4..=7,20..=23", 4),
                ("SW_MODE in 8..=11,16..=19,24..=27", 8),
            ] {
                visit.guarded(guard, |visit| record(representative, visit));
            }
        }
    }
}

pub(in crate::gpu::native_frame::images) fn what_if_planes(regs: &Regs, visit: &mut Visit<'_>) {
    let word = |addr| target_word(regs, addr);
    for (rule, select, format_mask, lo, hi, guard) in [
        (DEPTH_BASE, 0x28040, 3, 0x28048, 0x28068, "DB_Z_INFO.FORMAT!=0"),
        (STENCIL_BASE, 0x28044, 1, 0x2804c, 0x2806c, "DB_STENCIL_INFO.FORMAT=1"),
    ] {
        let info = word(select);
        let check = |visit: &mut Visit<'_>| {
            visit.assuming("earlier_depth_target_gates_pass", |visit| {
                what_if_base(rule, 8, word(lo), word(hi), info.map(|info| (info >> 4) & 31), visit);
            });
        };
        match info {
            Some(info) if info & format_mask == 0 => visit.check(rule, 8, Outcome::NotApplicable("plane_unbound"), None),
            Some(_) => check(visit),
            None => visit.guarded(guard, check),
        }
    }
}

/// The question `planes_disjoint` was last asked and its answer: the target, the HTILE base and PIPE_ALIGNED.
type Asked = (TargetSpec, u64, bool, bool);

thread_local! {
    static LAST: Cell<Option<Asked>> = const { Cell::new(None) };
}

/// The depth, stencil and HTILE byte ranges of the target `t` (HTILE at `htile` with PIPE_ALIGNED `pipe_aligned`), each None when
/// its size is not proven.
fn spans_of(t: &TargetSpec, htile: u64, pipe_aligned: bool) -> [Option<(u64, u64)>; 3] {
    let end = |r: GuestRange| Some((r.base, r.base.saturating_add(r.len)));
    let depth = if t.has_depth() { target_bytes(t, true).ok().and_then(end) } else { None };
    // The stencil plane's mode is its own (DB_STENCIL_INFO bits 8:4); `stencil_bytes` reads it from the register word's shape.
    let stencil = if t.stencil { stencil_bytes(t, (t.stencil_sw_mode << 4) | 1, t.stencil_base).ok().and_then(end) } else { None };
    let htile = if t.compressed {
        // A chain's HTILE holds every level (`htile_stride`, one slice); one level is the plain size.
        let size = if t.levels > 1 {
            depth_layout::htile_stride(t, pipe_aligned).ok().and_then(|stride| stride.checked_mul(u64::from(t.layers)))
        } else {
            metaclear::htile_size(t.width, t.height, t.layers, t.sw_mode, pipe_aligned).ok()
        };
        size.map(|size| (htile, htile.saturating_add(size)))
    } else {
        None
    };
    [depth, stencil, htile]
}

/// The target's three planes are three different pieces of memory. `htile` is the HTILE base (DB_HTILE_DATA_BASE and its high bits),
/// `pipe_aligned` DB_HTILE_SURFACE.PIPE_ALIGNED: the words `htile_bind` reads.
pub(in crate::gpu::native_frame::images) fn planes_disjoint(t: &TargetSpec, htile: u64, pipe_aligned: bool) -> Result<(), &'static str> {
    let key = (*t, htile, pipe_aligned);
    let known = LAST.with(|last| last.get().filter(|l| (l.0, l.1, l.2) == key));
    let overlap = match known {
        Some(l) => l.3,
        None => {
            let overlap = ranges_overlap(&spans_of(t, htile, pipe_aligned));
            LAST.with(|last| last.set(Some((key.0, key.1, key.2, overlap))));
            overlap
        }
    };
    if overlap { Err(DEPTH_RANGES_OVERLAP) } else { Ok(()) }
}

#[cfg(test)]
#[test]
fn missing_plane_base_uses_the_alignment_predicate_for_each_feasible_class() {
    use crate::gpu::native_frame::{compute::At, issue::allwhy::what_if::wifdraw::test_checks};
    let at = At { queue: 0, submit: 0, seq: 0, packet: 0 };
    for (mode, lo, hi, expected) in [
        (0, None, None, &[false, true, true][..]),
        (4, None, None, &[false, true, true, false][..]),
        (24, None, None, &[false, true, true, false][..]),
        (24, None, Some(5), &[true, true, false][..]),
        (24, Some(0), None, &[false, true][..]),
        (24, Some(1), None, &[false][..]),
        (24, Some(256), None, &[true][..]),
    ] {
        let mut scope = Scope::default();
        what_if_base(DEPTH_BASE, 8, lo, hi, Some(mode), &mut Visit { at, scope: &mut scope });
        let checks = test_checks(&scope, at, DEPTH_BASE.id());
        assert!(matches!(checks[0].1, Outcome::DrawDomain(_)));
        let outcomes: Vec<_> = checks[1..].iter().map(|(_, outcome, addr)| {
            let Outcome::Assumed { pass, .. } = outcome else { panic!("unexpected verdict {outcome:?}") };
            let address = addr.unwrap();
            assert!(lo.is_none_or(|word| (address >> 8) as u32 == word));
            assert!(hi.is_none_or(|word| (address >> 40) as u32 == word));
            assert_eq!(*pass, base_ok(address, mode));
            *pass
        }).collect();
        assert_eq!(outcomes, expected);
    }
}
