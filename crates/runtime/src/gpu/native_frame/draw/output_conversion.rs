//! Per-sample values for an ordered output stage and the native output route.

use super::super::targetstate::{self, ColorOutput, OutputOrder, OutputPath, RasterRepeatProof};
use crate::gpu::native_pass::tables::{self, BlendEquation, ReplaceRef};
use ash::vk;

/// The operation and write mask determine which factor inputs are read.
/// MIN and MAX read the source and destination components directly.
pub(crate) fn drop_inactive_src1(mut equation: BlendEquation, write_mask: u8) -> BlendEquation {
    use super::super::drawstate::dual_source;
    use vk::{BlendFactor as F, BlendOp as O};
    let remove = |factor: F| if dual_source(factor) { F::ONE } else { factor };
    if write_mask & 7 == 0 || matches!(equation.color_op, O::MIN | O::MAX) {
        (equation.src_color, equation.dst_color) = (remove(equation.src_color), remove(equation.dst_color));
    }
    if write_mask & 8 == 0 || matches!(equation.alpha_op, O::MIN | O::MAX) {
        (equation.src_alpha, equation.dst_alpha) = (remove(equation.src_alpha), remove(equation.dst_alpha));
    }
    equation
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DualExport {
    Single,
    Dual,
    /// Record the material and its depth/stencil/storage effects with no
    /// color attachment writes. No color receipt may be published.
    SuppressColor(&'static str),
}

/// Use the final equation and any prepared FORCE_DST_ALPHA_1 fold, then
/// inspect the game's real exports before requesting a dual-source form.
/// A carry copies an actual source for the alternate equation. It does not
/// satisfy a live read of the game's second export.
pub(crate) fn dual_export(equation: BlendEquation, write_mask: u8, fold: Option<rdna::translate::AlphaFold>, actual_exports: u32) -> DualExport {
    use super::super::drawstate::{dual_source, refusal::BLEND_DUAL_NO_SECOND_EXPORT};
    use rdna::translate::FoldOp;
    if write_mask == 0 {
        return DualExport::Single;
    }
    let e = drop_inactive_src1(equation, write_mask);
    let rgb_written = write_mask & 7 != 0;
    let alpha_written = write_mask & 8 != 0;
    let carry = rgb_written && fold.is_some_and(|fold| fold.carry);
    let reads_fixed_export = [e.src_color, e.src_alpha, e.dst_alpha].into_iter().any(dual_source) || (dual_source(e.dst_color) && !carry);
    let reads_game_second = reads_fixed_export
        || fold.is_some_and(|fold| {
            (rgb_written && fold.rgb_mul.reads_second())
                || (alpha_written
                    && matches!(fold.op, FoldOp::Add | FoldOp::Subtract | FoldOp::ReverseSubtract)
                    && (fold.src.second | fold.dst.second) << 1 != 0)
        });
    if !carry && !reads_game_second {
        return DualExport::Single;
    }
    if actual_exports & 1 == 0 || (reads_game_second && actual_exports & 2 == 0) {
        return DualExport::SuppressColor(BLEND_DUAL_NO_SECOND_EXPORT);
    }
    DualExport::Dual
}

/// Reuse the draw decoder for a conventional attachment or depth slot. A
/// reset witness is only one way to know a word. An ordered setter is equally
/// valid. Nonuniform masks keep the draw decoder's named refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FixedCoverage {
    pub mask: [u32; 2],
    pub alpha_to_coverage: bool,
}

pub(crate) fn fixed_coverage(regs: &super::super::regs::Regs, samples: u32) -> Result<FixedCoverage, &'static str> {
    use super::super::{drawstate, targets::ctx};
    if !matches!(samples, 1 | 2 | 4 | 8 | 16) {
        return Err(super::super::msaa::refusal::SAMPLES_UNSUPPORTED);
    }
    if !regs.proven_addr(0x28C38) || !regs.proven_addr(0x28C3C) {
        return Err("sample_mask_unread");
    }
    let mask = drawstate::sample_mask_of(ctx(regs, 0x28C38), ctx(regs, 0x28C3C), samples)?;
    if !regs.proven_addr(0x28B70) {
        return Err("alpha_to_coverage_unread");
    }
    let alpha = ctx(regs, 0x28B70);
    let alpha_to_coverage = if alpha & 1 != 0 {
        if !regs.proven_addr(0x2880C) {
            return Err("alpha_to_coverage_unread");
        }
        drawstate::alpha_to_mask_on(alpha, ctx(regs, 0x2880C))
    } else {
        false
    };
    Ok(FixedCoverage { mask, alpha_to_coverage })
}

/// The single stencil channel of the fragment export can feed the test, the
/// replace operation or both. The register's references remain available to
/// operations that don't use the export.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct StencilExport {
    pub test: bool,
    pub operand: bool,
    pub value: Option<u8>,
}

/// Turn a proven draw-uniform stencil export into fixed-function references.
/// Use a prepared fragment form that drops exactly this export and preserves
/// its depth, coverage and effects. The normal stencil decoder still checks
/// whether the references can share Vulkan's reference bits.
pub(crate) fn uniform_stencil_references(refs: [u32; 2], export: StencilExport, stencil_control: u32) -> Result<[u32; 2], &'static str> {
    if !export.test && !export.operand {
        return Ok(refs);
    }
    let value = u32::from(export.value.ok_or("stencil_export_sample_unavailable")?);
    // The op reference is shared by REPLACE_OP and the register-only logic
    // selectors. Changing it would change those logic ops, even in the
    // same face. Leave such draws for the ordered path.
    if export.operand && (0..6).any(|slot| (stencil_control >> (slot * 4)) & 0xF >= 10) {
        return Err("stencil_export_replace_opval");
    }
    Ok(refs.map(|mut word| {
        if export.test {
            word = (word & !0xff) | value;
        }
        if export.operand {
            word = (word & 0x00ff_ffff) | (value << 24);
        }
        word
    }))
}

/// Apply one covered sample in primitive order. The prepared stage supplies
/// coverage, the depth test result, and the stencil export for this fragment.
/// An absent export is admissible only if the selected test and op do not read it.
pub(crate) fn stencil_sample(
    ops: u32,
    func: u32,
    refmask: u32,
    export: StencilExport,
    old: u8,
    depth_passed: bool,
) -> Result<(bool, u8), &'static str> {
    let register_test = refmask as u8;
    let compare_mask = (refmask >> 8) as u8;
    let write_mask = (refmask >> 16) as u8;
    let register_operand = (refmask >> 24) as u8;
    let compare = tables::compare_op(func).map_err(|_| "stencil_sample_compare_undefined")?;
    let exported = || export.value.ok_or("stencil_export_sample_unavailable");
    let test = || {
        if export.test { exported() } else { Ok(register_test) }
    };
    let passed = match compare {
        vk::CompareOp::NEVER => false,
        vk::CompareOp::ALWAYS => true,
        _ => {
            let reference = if compare_mask == 0 { 0 } else { test()? & compare_mask };
            let stored = old & compare_mask;
            match compare {
                vk::CompareOp::LESS => reference < stored,
                vk::CompareOp::EQUAL => reference == stored,
                vk::CompareOp::LESS_OR_EQUAL => reference <= stored,
                vk::CompareOp::GREATER => reference > stored,
                vk::CompareOp::NOT_EQUAL => reference != stored,
                vk::CompareOp::GREATER_OR_EQUAL => reference >= stored,
                _ => return Err("stencil_sample_compare_undefined"),
            }
        }
    };
    if write_mask == 0 {
        return Ok((passed, old));
    }
    let selector =
        (ops >> (if !passed {
            0
        } else if depth_passed {
            4
        } else {
            8
        })) & 0xF;
    use vk::StencilOp as S;
    let next = match selector {
        2 => u8::MAX,
        10 => old & register_operand,
        11 => old | register_operand,
        12 => old ^ register_operand,
        13 => !(old & register_operand),
        14 => !(old | register_operand),
        15 => !(old ^ register_operand),
        _ => match tables::stencil_op(selector).ok().map(|op| (op.op, op.reference)) {
            Some((S::KEEP, _)) => old,
            Some((S::ZERO, _)) => 0,
            Some((S::REPLACE, ReplaceRef::Test)) => test()?,
            Some((S::REPLACE, ReplaceRef::Op)) => {
                if export.operand {
                    exported()?
                } else {
                    register_operand
                }
            }
            Some((S::INCREMENT_AND_CLAMP, _)) => old.saturating_add(1),
            Some((S::DECREMENT_AND_CLAMP, _)) => old.saturating_sub(1),
            Some((S::INVERT, _)) => !old,
            Some((S::INCREMENT_AND_WRAP, _)) => old.wrapping_add(1),
            Some((S::DECREMENT_AND_WRAP, _)) => old.wrapping_sub(1),
            _ => return Err("stencil_sample_operation_undefined"),
        },
    };
    Ok((passed, (old & !write_mask) | (next & write_mask)))
}

/// Splitting fixed-function targets repeats pre-raster and fragment work.
/// Prefer one native pass, then one execution with ordered outputs. Only use
/// disjoint native passes with a proof of safety and direct support for each
/// output on its own. The same check covers counters and read dependencies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ColorRoute {
    Once(OutputPath),
    SeparateNativeTargets,
}

pub(crate) fn color_route(
    slots: &[ColorOutput],
    native_logic: bool,
    order: OutputOrder,
    repeat: RasterRepeatProof,
) -> Result<ColorRoute, &'static str> {
    match targetstate::color_output_path(slots, native_logic, order) {
        Ok(path) => Ok(ColorRoute::Once(path)),
        Err(reason) => {
            if slots.len() < 2
                || !slots.iter().all(|slot| {
                    targetstate::color_output_path(std::slice::from_ref(slot), native_logic, OutputOrder::Unproven) == Ok(OutputPath::Attachment)
                })
            {
                return Err(reason);
            }
            targetstate::check_raster_repeat(repeat)?;
            Ok(ColorRoute::SeparateNativeTargets)
        }
    }
}

#[cfg(test)]
#[test]
fn n13r_stencil_export_keeps_register_and_shader_references_separate() {
    use StencilExport as E;
    // Compare with exported 0x05. On pass write the register operand to the
    // low nibble. A following fragment must see the resulting 0xA3.
    let refmask = 0xC30F0F00;
    let export = E { test: true, operand: false, value: Some(5) };
    let first = stencil_sample(0x40, 2, refmask, export, 0xA5, true).unwrap();
    assert_eq!(first, (true, 0xA3));
    assert_eq!(stencil_sample(0x40, 2, refmask, export, first.1, true), Ok((false, 0xA3)));
    assert_eq!(stencil_sample(0x40, 7, refmask, E { test: false, operand: true, value: Some(9) }, 0xA5, true), Ok((true, 0xA9)));
    assert_eq!(stencil_sample(0, 7, refmask, E { test: true, operand: true, value: None }, 0xA5, true), Ok((true, 0xA5)));
    assert_eq!(
        stencil_sample(0x40, 7, refmask, E { test: false, operand: true, value: None }, 0xA5, true),
        Err("stencil_export_sample_unavailable")
    );
    assert_eq!(uniform_stencil_references([refmask; 2], export, 0x40), Ok([0xC30F0F05; 2]));
    let export_operand = E { operand: true, ..export };
    assert_eq!(uniform_stencil_references([refmask; 2], export_operand, 0x40), Ok([0x050F0F05; 2]));
    assert_eq!(uniform_stencil_references([refmask; 2], export_operand, 0xB0), Err("stencil_export_replace_opval"));
}

#[cfg(test)]
#[test]
fn n13r_slot_coverage_reads_effective_state_and_needs_no_reset_witness() {
    use super::super::regs::{Regs, Space};
    let mut regs = Regs::unwritten();
    assert_eq!(fixed_coverage(&regs, 4), Err("sample_mask_unread"));
    regs.set(Space::Ctx, (0x28C38 - 0x28000) / 4, 0x0009_0009);
    regs.set(Space::Ctx, (0x28C3C - 0x28000) / 4, 0x0009_0009);
    assert_eq!(fixed_coverage(&regs, 4), Err("alpha_to_coverage_unread"));
    regs.set(Space::Ctx, (0x28B70 - 0x28000) / 4, 0xAA01);
    assert_eq!(fixed_coverage(&regs, 4), Err("alpha_to_coverage_unread"));
    regs.set(Space::Ctx, (0x2880C - 0x28000) / 4, 0);
    assert_eq!(fixed_coverage(&regs, 4), Ok(FixedCoverage { mask: [0xffff_0009, !0], alpha_to_coverage: true }));
}

#[cfg(test)]
#[test]
fn n13r_color_alternative_repeats_only_independent_native_outputs() {
    use targetstate::ColorOperation;
    let color = |operation| ColorOutput { operation, partial_packed_write: false };
    let blend = color(ColorOperation::Blend { native_equation: true });
    let logic = color(ColorOperation::Logic { rop3: 0x66, native_format: true, packed_bits_defined: true });
    let slots = [blend, logic];
    let repeat = RasterRepeatProof {
        stages_have_no_side_effects: true,
        invocation_counters_inactive: true,
        depth_stencil_read_only: true,
        identical_reads_and_coverage: true,
        disjoint_outputs_in_source_order: true,
    };
    assert_eq!(color_route(&slots, true, OutputOrder::Unproven, repeat), Ok(ColorRoute::SeparateNativeTargets));
    let writes = RasterRepeatProof { stages_have_no_side_effects: false, ..repeat };
    assert_eq!(color_route(&slots, true, OutputOrder::Unproven, writes), Err("output_repeat_side_effects_unproven"));
    assert_eq!(color_route(&slots, true, OutputOrder::OrderedFragments, writes), Ok(ColorRoute::Once(OutputPath::OrderedFragments)));
    assert_eq!(color_route(&[blend], true, OutputOrder::Unproven, writes), Ok(ColorRoute::Once(OutputPath::Attachment)));
}

#[cfg(test)]
#[test]
fn n13r_missing_dual_source_suppresses_color_only_when_the_operand_is_read() {
    use rdna::translate::{AlphaFold, FoldFactor, FoldOp, FoldRgb};
    use vk::{BlendFactor as F, BlendOp as O};
    let equation = BlendEquation {
        src_color: F::SRC1_COLOR,
        dst_color: F::ONE,
        color_op: O::MIN,
        src_alpha: F::SRC1_ALPHA,
        dst_alpha: F::ONE,
        alpha_op: O::ADD,
    };
    assert_eq!(dual_export(equation, 7, None, 1), DualExport::Single);
    let active = DualExport::SuppressColor("blend_dual_source_no_second_export");
    assert_eq!(dual_export(equation, 8, None, 1), active);
    assert_eq!(dual_export(equation, 8, None, 2), active);
    assert_eq!(dual_export(equation, 8, None, 3), DualExport::Dual);
    let zero = FoldFactor { constant: 0, slope: 0, second: 0 };
    let fold = AlphaFold {
        slot: 0,
        clamp: 1,
        op: FoldOp::Add,
        src: zero,
        dst: zero,
        rgb_saturate: false,
        srgb: 0,
        carry: true,
        rgb_mul: FoldRgb::None,
    };
    let carried = BlendEquation { src_color: F::ONE, dst_color: F::SRC1_ALPHA, color_op: O::ADD, src_alpha: F::ONE, ..equation };
    assert_eq!(dual_export(carried, 15, Some(fold), 1), DualExport::Dual);
    let reads_second = AlphaFold { src: FoldFactor { second: 1.0f32.to_bits(), ..zero }, ..fold };
    assert_eq!(dual_export(carried, 15, Some(reads_second), 1), active);
}
