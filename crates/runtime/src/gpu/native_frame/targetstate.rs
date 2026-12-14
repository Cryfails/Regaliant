//! The colour and depth target state rules of a draw that are not a Vulkan word of their own: CB_COLORn_INFO.SIMPLE_FLOAT,
//! CB_COLORn_INFO.BLEND_BYPASS with the integer number types, and DB_RENDER_CONTROL on a draw with no depth or stencil plane.
//!
//! Pure decisions over the register file, plus the census counts of the rows (`census_names`, only when the census tool asked).
//!
//! * SIMPLE_FLOAT (CB_COLORn_INFO bit 17): both values are taken. Mesa `ac_descriptors.c` (`ac_init_cb_surface`, "S_028C70_SIMPLE_FLOAT(1)")
//!   and PAL `gfx9ColorTargetView.cpp` (`cbColorInfo.bits.SIMPLE_FLOAT = Pal::Device::CbSimpleFloatEnable`) write it on every target, so a
//!   conformant Vulkan driver draws and blends under it. The draw has no Vulkan word for it; census `target_simple_float:<v>`.
//! * BLEND_BYPASS (bit 16), or an integer number type (NUMBER_TYPE bits 10:8 UINT 4 or SINT 5): the slot writes the source. Mesa
//!   `ac_descriptors.c`: "set blend bypass according to docs if SINT/UINT"; PAL: "Set bypass blending for any format that is not
//!   blendable". Vulkan, Fragment Operations (Blending): "Blending is only defined for floating-point, UNORM, SNORM, and sRGB formats", so
//!   the slot is drawn with `blendEnable` false. Census `blend_bypass_writes_source` (a written slot whose blend enable is set).
//! * DB_RENDER_CONTROL (0x28000; Mesa `gfx103.json`: DEPTH_CLEAR_ENABLE 0, STENCIL_CLEAR_ENABLE 1, DEPTH_COPY 2, STENCIL_COPY 3,
//!   RESUMMARIZE_ENABLE 4, STENCIL_COMPRESS_DISABLE 5, DEPTH_COMPRESS_DISABLE 6, COPY_CENTROID 7, COPY_SAMPLE 11:8, DECOMPRESS_ENABLE 12,
//!   PS_INVOKE_DISABLE 13): bits 12:0 are the depth and stencil block's clear, copy, resummarize, compress and decompress operations on a
//!   depth or stencil surface; with no plane bound (DB_Z_INFO.FORMAT and DB_STENCIL_INFO.FORMAT both invalid) they act on no surface and
//!   are ignored (census `attachless_db_control_inert`). PS_INVOKE_DISABLE with no plane bound: the pixel stage is never invoked, so the
//!   draw writes no colour; it takes `rasterizerDiscardEnable` (census `ps_invoke_disabled`). A bit above 13 has no field in the register
//!   database: refused.
//! * PS_INVOKE_DISABLE with a depth or stencil plane bound (census `ps_invoke_disabled_depth_only`): the pixel stage is never invoked, so
//!   no colour is written and no pixel program reads or writes anything; the depth and stencil block still tests and writes the plane
//!   from the rasterized fragments. The PC form is a draw with no fragment stage: Vulkan, `VkShaderCreateInfoEXT` `nextStage`: "specifying
//!   which stages can be used as a logically next bound stage when drawing with the shader bound" (a set of stages that may follow, not
//!   one that must), and a draw with the fragment stage bound to `VK_NULL_HANDLE` runs depth and stencil only. The draw's pixel stage is
//!   dropped from the pair before anything is decided from it (`StagePair::pixel_off`), so the draw is decided exactly as one whose game
//!   binds no pixel program: no colour slot is written (`ColorSelect` mask 0), no pixel resource is bound, no second form is asked for.
//!   The DB-copy bits (2, 3, 7, 11:8) and a depth or stencil clear (0, 1) stay refused with a plane bound (`targets::decode`).

use super::regs::Regs;
use super::targets::{ctx, ColorSelect, Targets};
use ash::vk;

/// An alternative consumes fragment results from one execution of the material,
/// including coverage and any depth/stencil outcome. It must reproduce the order
/// of every overlapping fragment at each destination sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputOrder {
    Unproven,
    OrderedFragments,
    /// A later pass applies each fragment record in source order. Material
    /// invocations must be independent of the outputs deferred to that pass.
    OrderedRecords,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputPath {
    Attachment,
    OrderedFragments,
    ApplyRecords,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorOperation {
    Copy,
    Blend { native_equation: bool },
    Logic {
        rop3: u8,
        native_format: bool,
        /// The packed bits and interpretation of the source and target are known.
        packed_bits_defined: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorOutput {
    pub operation: ColorOperation,
    pub partial_packed_write: bool,
}

/// Inputs are only the active, written slots. Vulkan's logic op is shared, and
/// a non-copy op replaces attachment blending. Preserve each slot's own
/// operation on the ordered routes, including any masked read-modify-write.
pub fn color_output_path(
    slots: &[ColorOutput], native_logic: bool, order: OutputOrder,
) -> Result<OutputPath, &'static str> {
    let mut fixed = true;
    let mut shared_logic = None;
    let mut packed_bits_known = true;
    for slot in slots {
        fixed &= !slot.partial_packed_write;
        let op = match slot.operation {
            ColorOperation::Copy => None,
            ColorOperation::Blend { native_equation } => {
                fixed &= native_equation;
                None
            }
            ColorOperation::Logic { rop3, native_format, packed_bits_defined } => {
                let op = super::drawstate::logic_op(u32::from(rop3))?;
                if op.is_some() {
                    packed_bits_known &= packed_bits_defined;
                    fixed &= native_logic && native_format;
                }
                op
            }
        };
        match shared_logic {
            None => shared_logic = Some(op),
            Some(previous) => fixed &= previous == op,
        }
    }
    if !fixed && !packed_bits_known {
        return Err("color_logic_packed_bits_unproven");
    }
    output_path(fixed, order)
}

/// The same proof applies when stencil or programmable coverage cannot run in
/// the attachment path. In particular a final coverage mask or a last-fragment
/// color buffer does not establish an ordered fragment record.
pub fn output_path(native: bool, order: OutputOrder) -> Result<OutputPath, &'static str> {
    if native {
        return Ok(OutputPath::Attachment);
    }
    match order {
        OutputOrder::OrderedFragments => Ok(OutputPath::OrderedFragments),
        OutputOrder::OrderedRecords => Ok(OutputPath::ApplyRecords),
        OutputOrder::Unproven => Err("output_fragment_order_unproven"),
    }
}

/// Evidence required to repeat rasterization for disjoint outputs. Even a
/// repeatable shader can see different inputs after a previous pass writes.
/// Unknown means false. Records produced once go through `output_path` instead.
#[derive(Clone, Copy, Debug, Default)]
pub struct RasterRepeatProof {
    pub stages_have_no_side_effects: bool,
    pub invocation_counters_inactive: bool,
    pub depth_stencil_read_only: bool,
    pub identical_reads_and_coverage: bool,
    pub disjoint_outputs_in_source_order: bool,
}

pub fn check_raster_repeat(proof: RasterRepeatProof) -> Result<(), &'static str> {
    if !proof.stages_have_no_side_effects || !proof.invocation_counters_inactive || !proof.depth_stencil_read_only {
        return Err("output_repeat_side_effects_unproven");
    }
    if !proof.identical_reads_and_coverage || !proof.disjoint_outputs_in_source_order {
        return Err("output_repeat_dependencies_unproven");
    }
    Ok(())
}

/// A color operation on the defined packed representation. Apply only the
/// writable bits, leaving all other channels and padding in the destination.
pub fn packed_logic(rop3: u8, source: u32, destination: u32, write_bits: u32) -> u32 {
    let table = super::drawstate::rop3_pattern_is_source(u32::from(rop3));
    let terms = [!source & !destination, !source & destination, source & !destination, source & destination];
    let result = terms.into_iter().enumerate().fold(0, |bits, (i, term)| {
        if table & (1 << i) != 0 { bits | term } else { bits }
    });
    (destination & !write_bits) | (result & write_bits)
}

/// Result of the stencil test and update for one covered sample. Call in source
/// order, after establishing the operation's early/late test and coverage
/// semantics. `depth_passed` is true when depth testing is disabled.
pub fn stencil_sample(
    ops: u32, func: u32, refmask: u32, old: u8, depth_passed: bool,
) -> Result<(bool, u8), &'static str> {
    use crate::gpu::native_pass::tables;
    let test = refmask as u8;
    let compare_mask = (refmask >> 8) as u8;
    let mask = (refmask >> 16) as u8;
    let operand = (refmask >> 24) as u8;
    let reference = test & compare_mask;
    let stored = old & compare_mask;
    let passed = match tables::compare_op(func).ok() {
        Some(vk::CompareOp::NEVER) => false,
        Some(vk::CompareOp::LESS) => reference < stored,
        Some(vk::CompareOp::EQUAL) => reference == stored,
        Some(vk::CompareOp::LESS_OR_EQUAL) => reference <= stored,
        Some(vk::CompareOp::GREATER) => reference > stored,
        Some(vk::CompareOp::NOT_EQUAL) => reference != stored,
        Some(vk::CompareOp::GREATER_OR_EQUAL) => reference >= stored,
        Some(vk::CompareOp::ALWAYS) => true,
        _ => return Err("stencil_sample_compare_undefined"),
    };
    let selector = (ops >> (if !passed { 0 } else if depth_passed { 4 } else { 8 })) & 0xF;
    use tables::ReplaceRef;
    use vk::StencilOp as S;
    let next = match selector {
        2 => u8::MAX,
        10 => old & operand,
        11 => old | operand,
        12 => old ^ operand,
        13 => !(old & operand),
        14 => !(old | operand),
        15 => !(old ^ operand),
        _ => match tables::stencil_op(selector).ok().map(|op| (op.op, op.reference)) {
            Some((S::KEEP, _)) => old,
            Some((S::ZERO, _)) => 0,
            Some((S::REPLACE, ReplaceRef::Test)) => test,
            Some((S::REPLACE, ReplaceRef::Op)) => operand,
            Some((S::INCREMENT_AND_CLAMP, _)) => old.saturating_add(1),
            Some((S::DECREMENT_AND_CLAMP, _)) => old.saturating_sub(1),
            Some((S::INVERT, _)) => !old,
            Some((S::INCREMENT_AND_WRAP, _)) => old.wrapping_add(1),
            Some((S::DECREMENT_AND_WRAP, _)) => old.wrapping_sub(1),
            _ => return Err("stencil_sample_operation_undefined"),
        },
    };
    Ok((passed, (old & !mask) | (next & mask)))
}

#[cfg(test)]
mod n13r_output_tests {
    use super::*;

    #[test]
    fn n13r_color_routing_keeps_order_for_mixed_outputs() {
        let logic = ColorOutput {
            operation: ColorOperation::Logic { rop3: 0x66, native_format: true, packed_bits_defined: true },
            partial_packed_write: false,
        };
        let blend = ColorOutput { operation: ColorOperation::Blend { native_equation: true }, partial_packed_write: false };
        let packed = ColorOutput { partial_packed_write: true, ..logic };
        assert_eq!(color_output_path(&[logic, logic], true, OutputOrder::Unproven), Ok(OutputPath::Attachment));
        assert_eq!(color_output_path(&[blend], false, OutputOrder::Unproven), Ok(OutputPath::Attachment));
        assert_eq!(color_output_path(&[logic, blend], true, OutputOrder::Unproven), Err("output_fragment_order_unproven"));
        assert_eq!(color_output_path(&[logic, blend], true, OutputOrder::OrderedFragments), Ok(OutputPath::OrderedFragments));
        assert_eq!(color_output_path(&[packed], true, OutputOrder::OrderedRecords), Ok(OutputPath::ApplyRecords));
        let unknown = ColorOutput {
            operation: ColorOperation::Logic { rop3: 0x66, native_format: false, packed_bits_defined: false },
            ..logic
        };
        assert_eq!(color_output_path(&[unknown], false, OutputOrder::OrderedRecords), Err("color_logic_packed_bits_unproven"));
    }

    #[test]
    fn n13r_packed_rop_covers_all_codes_and_preserves_unwritten_bits() {
        let src = 0xCC33_C30F;
        let dst = 0xAA55_A5FF;
        let mask = 0xFF03_00F0;
        for rop in 0..=255u8 {
            let mut expected = dst;
            for bit in 0..32 {
                if mask >> bit & 1 == 0 {
                    continue;
                }
                let pattern = if src >> bit & 1 == 1 { 6 } else { 0 };
                let bit_value = (u32::from(rop) >> (pattern | (dst >> bit & 1))) & 1;
                expected = (expected & !(1 << bit)) | (bit_value << bit);
            }
            assert_eq!(packed_logic(rop, src, dst, mask), expected);
        }
        let and_then_xor = packed_logic(0x66, 0x0F, packed_logic(0x88, 0x00, 0x55, 0x0F), 0x0F);
        let xor_then_and = packed_logic(0x88, 0x00, packed_logic(0x66, 0x0F, 0x55, 0x0F), 0x0F);
        assert_eq!((and_then_xor, xor_then_and), (0x5F, 0x50));
    }

    #[test]
    fn n13r_stencil_uses_separate_references_and_all_written_bits() {
        // Compare 0x09 against old's low nibble, then replace with OPVAL in
        // the high nibble. The two other outcomes run different operations.
        let refmask = 0xA5_F0_0F_09;
        let ops = 0x741;
        assert_eq!(stencil_sample(ops, 2, refmask, 0x59, true), Ok((true, 0xA9)));
        assert_eq!(stencil_sample(ops, 2, refmask, 0x39, false), Ok((true, 0xC9)));
        assert_eq!(stencil_sample(ops, 2, refmask, 0x58, true), Ok((false, 0x08)));
        for old in 0..=255u8 {
            let v = 0x69;
            let mask = 0xBA;
            let refmask = u32::from_le_bytes([0, 255, mask, v]);
            let expected = [old & v, old | v, old ^ v, !(old & v), !(old | v), !(old ^ v)];
            for (selector, next) in (10..=15).zip(expected) {
                assert_eq!(stencil_sample(selector << 4, 7, refmask, old, true), Ok((true, (old & !mask) | (next & mask))));
            }
        }
        assert_eq!(stencil_sample(0, 8, refmask, 0, true), Err("stencil_sample_compare_undefined"));
    }

    #[test]
    fn n13r_raster_repeat_rejects_each_unproven_side_effect_or_dependency() {
        let proof = RasterRepeatProof {
            stages_have_no_side_effects: true,
            invocation_counters_inactive: true,
            depth_stencil_read_only: true,
            identical_reads_and_coverage: true,
            disjoint_outputs_in_source_order: true,
        };
        assert_eq!(check_raster_repeat(proof), Ok(()));
        for incomplete in [
            RasterRepeatProof { stages_have_no_side_effects: false, ..proof },
            RasterRepeatProof { invocation_counters_inactive: false, ..proof },
            RasterRepeatProof { depth_stencil_read_only: false, ..proof },
        ] {
            assert_eq!(check_raster_repeat(incomplete), Err("output_repeat_side_effects_unproven"));
        }
        for incomplete in [
            RasterRepeatProof { identical_reads_and_coverage: false, ..proof },
            RasterRepeatProof { disjoint_outputs_in_source_order: false, ..proof },
        ] {
            assert_eq!(check_raster_repeat(incomplete), Err("output_repeat_dependencies_unproven"));
        }
    }
}

pub const SIMPLE_FLOAT_0: &str = "target_simple_float:0";
pub const SIMPLE_FLOAT_1: &str = "target_simple_float:1";
pub const BLEND_BYPASS_WRITES_SOURCE: &str = "blend_bypass_writes_source";
pub const ATTACHLESS_DB_CONTROL_INERT: &str = "attachless_db_control_inert";
pub const PS_INVOKE_DISABLED: &str = "ps_invoke_disabled";
pub const PS_INVOKE_DISABLED_DEPTH_ONLY: &str = "ps_invoke_disabled_depth_only";
/// A written slot with DCC_ENABLE and a lossy precision (CB_COLORn_DCC_CONTROL LOSSY_RGB_PRECISION bits 13:10 or LOSSY_ALPHA_PRECISION bits 17:14,
/// Mesa `gfx103.json`) that is not zero: the card's lossy encoder is a storage artifact, the native image stores exact colour (covcb2m).
pub const DCC_LOSSY_EXACT: &str = "target_dcc_lossy_exact";

/// DB_RENDER_CONTROL bits 0 to 3 and 7 to 12: the clears, copies and DECOMPRESS_ENABLE (bits 4 to 6 were never counted as effects).
pub const DB_EFFECT_BITS: u32 = 0x1F8F;
/// DB_RENDER_CONTROL.PS_INVOKE_DISABLE.
pub const PS_INVOKE_DISABLE: u32 = 1 << 13;
/// The bits of DB_RENDER_CONTROL the register database names (0 to 13).
pub const DB_NAMED_BITS: u32 = 0x3FFF;

/// Whether the registers bind a depth or stencil surface: DB_Z_INFO.FORMAT (bits 1:0) not Z_INVALID, or DB_STENCIL_INFO.FORMAT (bit 0)
/// STENCIL_8 (the test `targets::depth_of` makes). One bound plane is enough, whether or not the draw tests or writes it. Pure.
#[inline]
pub fn plane_bound(regs: &Regs) -> bool {
    ctx(regs, 0x28040) & 3 != 0 || ctx(regs, 0x28044) & 1 != 0
}

/// Whether a colour slot (its CB_COLORn_INFO word) writes the source with no blend: BLEND_BYPASS (bit 16) set, or an integer number type.
/// The native colour table maps NUMBER_TYPE 4 and 5 to the UINT and SINT formats and no other number type to one (checked by a test over
/// the whole table), so the register's number type is the format's, without a format-name test. Pure.
#[inline]
pub fn slot_bypasses_blend(info: u32) -> bool {
    info & (1 << 16) != 0 || matches!((info >> 8) & 7, 4 | 5)
}

/// Whether the draw's pixel stage is never invoked (PS_INVOKE_DISABLE) with no plane bound: the draw is a rasterizer discard. Pure.
#[inline]
pub fn ps_invoke_disabled(regs: &Regs) -> bool {
    ctx(regs, 0x28000) & PS_INVOKE_DISABLE != 0 && !plane_bound(regs)
}

/// Whether the draw's pixel stage is never invoked (PS_INVOKE_DISABLE) while a depth or stencil plane is bound: the draw runs depth and
/// stencil only, with no fragment stage. One register read for a draw without the bit (every ordinary draw); the plane test (two more
/// reads) only for the rare draw that has it. Pure.
#[inline]
pub fn ps_depth_only(regs: &Regs) -> bool {
    ctx(regs, 0x28000) & PS_INVOKE_DISABLE != 0 && plane_bound(regs)
}

/// What one draw adds to the census rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rows {
    /// Written colour slots by SIMPLE_FLOAT value.
    pub simple_float: [u64; 2],
    pub bypass: u64,
    pub db_inert: u64,
    pub ps_off: u64,
    /// PS_INVOKE_DISABLE with a plane bound.
    pub ps_depth_only: u64,
    /// Written slots with DCC_ENABLE and a non-zero lossy precision (`DCC_LOSSY_EXACT`).
    pub dcc_lossy: u64,
}

/// The census rows of a recorded draw over its decoded targets. Per draw: at most 8 slot reads of INFO and BLEND_CONTROL and two reads of
/// DB_RENDER_CONTROL and DB_*_INFO; no allocation. Called only when the census tool asked.
pub fn rows_of(regs: &Regs, t: &Targets, sel: ColorSelect) -> Rows {
    let mut r = Rows::default();
    for (i, slot) in t.colors.iter().enumerate() {
        if slot.is_none() {
            continue;
        }
        let info = ctx(regs, 0x28C70 + 0x3C * i as u32);
        r.simple_float[((info >> 17) & 1) as usize] += 1;
        if sel.mask(i) != 0 && ctx(regs, 0x28780 + 4 * i as u32) & (1 << 30) != 0 && slot_bypasses_blend(info) {
            r.bypass += 1;
        }
        // The lossy precisions are read for a written slot with DCC_ENABLE only (one more register read for the rare DCC slot).
        if sel.mask(i) != 0 && info & (1 << 28) != 0 && ctx(regs, 0x28C78 + 0x3C * i as u32) & (0xFF << 10) != 0 {
            r.dcc_lossy += 1;
        }
    }
    let db = ctx(regs, 0x28000);
    if plane_bound(regs) {
        r.ps_depth_only = u64::from(db & PS_INVOKE_DISABLE != 0);
    } else {
        r.db_inert = u64::from(db & DB_EFFECT_BITS != 0);
        r.ps_off = u64::from(db & PS_INVOKE_DISABLE != 0);
    }
    r
}

/// The recorded draws' target state rows for one frame of replay.
#[derive(Default)]
pub struct Tally([u64; 7]);

impl Tally {
    pub fn add(&mut self, r: Rows) {
        for (count, n) in self.0.iter_mut().zip([r.simple_float[0], r.simple_float[1], r.bypass, r.db_inert, r.ps_off, r.ps_depth_only, r.dcc_lossy]) {
            *count += n;
        }
    }

    /// Every row, including those with zero occurrences, then reset for the next frame.
    pub fn take(&mut self) -> impl Iterator<Item = (&'static str, u64)> {
        [SIMPLE_FLOAT_0, SIMPLE_FLOAT_1, BLEND_BYPASS_WRITES_SOURCE, ATTACHLESS_DB_CONTROL_INERT, PS_INVOKE_DISABLED, PS_INVOKE_DISABLED_DEPTH_ONLY, DCC_LOSSY_EXACT]
            .into_iter().zip(std::mem::take(&mut self.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::regs::Space;
    use crate::gpu::native_frame::targets::{self, refusal};
    use ash::vk;

    fn set(r: &mut Regs, a: u32, v: u32) {
        r.set(Space::Ctx, (a - 0x28000) / 4, v);
    }

    /// One RG16F-style colour slot 0 of 64x64 (format 5, number type given), written, with the given extra INFO bits and blend control.
    fn one_slot(info_extra: u32, ntype: u32, blend: u32) -> Regs {
        let mut r = Regs::new();
        set(&mut r, 0x28808, 0x00CC0010);
        set(&mut r, 0x28238, 0xF);
        set(&mut r, 0x2823C, 0xF);
        set(&mut r, 0x28714, 0x4);
        set(&mut r, 0x28C60, 0x10_0000);
        set(&mut r, 0x28C70, (5 << 2) | (ntype << 8) | info_extra);
        set(&mut r, 0x28EC0, (63 << 14) | 63);
        set(&mut r, 0x28EE0, 27 << 14);
        set(&mut r, 0x28780, blend);
        r
    }

    fn sel(r: &Regs) -> ColorSelect {
        ColorSelect::of(r, 0xFF)
    }

    #[test]
    fn simple_float_zero_and_one_are_both_taken_and_counted_by_value() {
        for v in [0u32, 1] {
            let r = one_slot(v << 17, 7, 0);
            let (t, _) = targets::decode(&r, sel(&r)).expect("SIMPLE_FLOAT is no refusal");
            let rows = rows_of(&r, &t, sel(&r));
            let mut want = [0u64; 2];
            want[v as usize] = 1;
            assert_eq!(rows.simple_float, want, "value {v}");
            assert_eq!((rows.bypass, rows.db_inert, rows.ps_off), (0, 0, 0), "must change nothing else");
        }
    }

    #[test]
    fn a_uint_slot_with_blend_on_is_a_bypass_slot_and_a_float_slot_is_not() {
        // CB_BLENDn_CONTROL: ENABLE (bit 30), COLOR_SRCBLEND SRC_ALPHA (4), COLOR_DESTBLEND ONE_MINUS_SRC_ALPHA (5) at bits 4:0 and 12:8, ADD.
        let blend = (1 << 30) | 4 | (5 << 8);
        for (ntype, bypass) in [(0u32, false), (1, false), (4, true), (5, true), (7, false)] {
            let r = one_slot(0, ntype, blend);
            let info = (5 << 2) | (ntype << 8);
            assert_eq!(slot_bypasses_blend(info), bypass, "number type {ntype}");
            if let Ok((t, _)) = targets::decode(&r, sel(&r)) {
                assert_eq!(rows_of(&r, &t, sel(&r)).bypass, u64::from(bypass), "number type {ntype}");
            }
        }
    }

    #[test]
    fn the_bypass_bit_alone_makes_a_slot_bypass_and_a_blend_off_slot_counts_nothing() {
        let blend = (1 << 30) | 4 | (5 << 8);
        let r = one_slot(1 << 16, 7, blend);
        assert!(slot_bypasses_blend(ctx(&r, 0x28C70)));
        let (t, _) = targets::decode(&r, sel(&r)).expect("BLEND_BYPASS with the blend on is no refusal");
        assert_eq!(rows_of(&r, &t, sel(&r)).bypass, 1);
        let r = one_slot(1 << 16, 7, 0);
        let (t, _) = targets::decode(&r, sel(&r)).expect("blend off");
        assert_eq!(rows_of(&r, &t, sel(&r)).bypass, 0, "nothing blends: nothing is bypassed");
        // Not written: the blend never shows, no count.
        let mut r = one_slot(1 << 16, 7, blend);
        set(&mut r, 0x28238, 0);
        let (t, _) = targets::decode(&r, sel(&r)).expect("unwritten");
        assert_eq!(rows_of(&r, &t, sel(&r)).bypass, 0);
    }

    #[test]
    fn the_number_type_names_an_integer_format_exactly_as_the_native_table_does() {
        let is_int = |f: vk::Format| {
            let n = format!("{f:?}");
            n.contains("UINT") || n.contains("SINT")
        };
        let mut seen = 0;
        for fmt in 0..32u32 {
            for ntype in 0..8u32 {
                for swap in 0..4u32 {
                    if let Ok(f) = crate::gpu::native_pass::tables::color_format(fmt, ntype, swap) {
                        seen += 1;
                        assert_eq!(is_int(f), slot_bypasses_blend(ntype << 8), "{f:?} fmt {fmt} number type {ntype}");
                    }
                }
            }
        }
        assert!(seen > 30, "{seen}");
    }

    #[test]
    fn db_render_control_with_no_plane_is_inert_and_ps_invoke_disable_is_a_discard() {
        // Every one of bits 0 to 12 alone, and all of them: taken, counted as inert when it is an effect bit, never a discard.
        for bit in (0..13).map(|b| 1u32 << b).chain([0x1FFF]) {
            let mut r = one_slot(0, 7, 0);
            set(&mut r, 0x28000, bit);
            let (t, _) = targets::decode(&r, sel(&r)).unwrap_or_else(|e| panic!("bit {bit:#x} refused {e}"));
            let rows = rows_of(&r, &t, sel(&r));
            assert_eq!(rows.db_inert, u64::from(bit & DB_EFFECT_BITS != 0), "bit {bit:#x}");
            assert_eq!(rows.ps_off, 0);
            assert!(!ps_invoke_disabled(&r));
        }
        let mut r = one_slot(0, 7, 0);
        set(&mut r, 0x28000, PS_INVOKE_DISABLE);
        let (t, _) = targets::decode(&r, sel(&r)).expect("PS_INVOKE_DISABLE with no plane");
        assert!(ps_invoke_disabled(&r));
        assert_eq!(rows_of(&r, &t, sel(&r)), Rows { simple_float: [1, 0], bypass: 0, db_inert: 0, ps_off: 1, ps_depth_only: 0, dcc_lossy: 0 });
        // Bits above 13 have no field: refused, with and without a colour slot (the attachless form has its own name).
        let mut r = one_slot(0, 7, 0);
        set(&mut r, 0x28000, 1 << 14);
        assert_eq!(targets::decode(&r, sel(&r)), Err(refusal::DB_RENDER_CONTROL_UNSUPPORTED));
        let mut r = Regs::new();
        set(&mut r, 0x28034, (64 << 16) | 64);
        set(&mut r, 0x28000, 1 << 31);
        assert_eq!(targets::decode(&r, ColorSelect::of(&r, 0)), Err(refusal::ATTACHLESS_DB_RENDER_CONTROL));
    }

    #[test]
    fn an_attachless_draw_with_a_depth_clear_passes_and_counts() {
        let mut r = Regs::new();
        set(&mut r, 0x28034, (64 << 16) | 64);
        for bit in [1u32, 2, 4, 8, 0x80, 0xF00, 0x1000, 0x1F8F] {
            set(&mut r, 0x28000, bit);
            let (t, _) = targets::decode(&r, ColorSelect::of(&r, 0)).unwrap_or_else(|e| panic!("bit {bit:#x} refused {e}"));
            assert!(t.attachless.is_some());
            assert_eq!(rows_of(&r, &t, ColorSelect::of(&r, 0)).db_inert, 1, "bit {bit:#x}");
        }
        // Bits 4 to 6 alone were never effects: nothing counted. PS_INVOKE_DISABLE alone: a discard, no inert count.
        set(&mut r, 0x28000, 0x70);
        let (t, _) = targets::decode(&r, ColorSelect::of(&r, 0)).unwrap();
        assert_eq!(rows_of(&r, &t, ColorSelect::of(&r, 0)), Rows::default());
        set(&mut r, 0x28000, PS_INVOKE_DISABLE);
        let (t, _) = targets::decode(&r, ColorSelect::of(&r, 0)).unwrap();
        assert!(ps_invoke_disabled(&r));
        assert_eq!(rows_of(&r, &t, ColorSelect::of(&r, 0)), Rows { ps_off: 1, ..Rows::default() });
    }

    #[test]
    fn a_bound_depth_plane_keeps_every_effect_bit_refused() {
        // DB_Z_INFO.FORMAT Z_16 (1), then a stencil-only plane (DB_STENCIL_INFO.FORMAT 1): each is a plane that is bound.
        for (z, s) in [(1u32, 0u32), (3, 1), (0, 1)] {
            // The copy parameters (bits 7 to 11) alone are read by no copy: admitted (`depth_block::render_control_allowed`); beside a copy bit the draw is a
            // copy (covdbs4) and the copy's own rule names what this draw lacks (this one writes a two channel colour slot of 0xF: `db_copy_target`, or the plane
            // is absent); a bit above 13 has no field and keeps the refusal.
            for bit in [1u32 << 2, 1 << 3, (1 << 7) | (1 << 2), (1 << 8) | (1 << 3), (1 << 11) | (1 << 2), PS_INVOKE_DISABLE | (1 << 3), 1 << 14] {
                let mut r = one_slot(0, 7, 0);
                set(&mut r, 0x28040, z);
                set(&mut r, 0x28044, s);
                set(&mut r, 0x2801C, (63 << 16) | 63);
                set(&mut r, 0x28000, bit);
                assert!(plane_bound(&r));
                let got = targets::decode(&r, sel(&r));
                if bit == 1 << 14 {
                    assert_eq!(got, Err(refusal::DB_RENDER_CONTROL_UNSUPPORTED), "plane {z} {s} bit {bit:#x}");
                } else {
                    assert!(matches!(got, Err(e) if e.starts_with("db_copy_")), "plane {z} {s} bit {bit:#x}: {got:?}");
                }
            }
            // The same with no colour slot and a plane bound: the copy is bound to the plane it reads (covdbs4c) and has no colour surface to write, the copy's own
            // name (a plane the draw does not copy still reads as it did: a depth or stencil clear alone is the attachless row, tested above).
            let mut r = Regs::new();
            set(&mut r, 0x28034, (64 << 16) | 64);
            set(&mut r, 0x28040, z);
            set(&mut r, 0x28044, s);
            set(&mut r, 0x28000, 1 << 2);
            // The depth copy of a stencil-only plane has no depth plane to read.
            let want = if z == 0 { refusal::DB_COPY_PLANE_ABSENT } else { refusal::DB_COPY_TARGET };
            assert_eq!(targets::decode(&r, ColorSelect::of(&r, 0)), Err(want), "plane {z} {s}");
        }
    }

    #[test]
    fn ps_invoke_disable_with_a_plane_bound_is_a_depth_only_draw_for_every_plane_and_nothing_else_changes() {
        // DB_Z_INFO.FORMAT Z_16 and Z_32_FLOAT, both planes, the stencil plane alone: each is a plane bound; the bit alone and beside the
        // bits 4 to 6 (these planes are not tested or written here, so the draw has no attachment: DECOMPRESS_ENABLE keeps its refusal).
        for (z, s) in [(1u32, 0u32), (3, 0), (3, 1), (0, 1)] {
            for extra in [0u32, 0x70] {
                let mut r = one_slot(0, 7, 0);
                set(&mut r, 0x28040, z);
                set(&mut r, 0x28044, s);
                set(&mut r, 0x2801C, (63 << 16) | 63);
                set(&mut r, 0x28000, PS_INVOKE_DISABLE | extra);
                assert!(plane_bound(&r) && ps_depth_only(&r) && !ps_invoke_disabled(&r), "plane {z} {s}");
                let (t, _) = targets::decode(&r, ColorSelect::of(&r, 0)).unwrap_or_else(|e| panic!("plane {z} {s} extra {extra:#x}: {e}"));
                assert!(t.colors.iter().all(Option::is_none), "no pixel stage: no colour slot is written");
                assert_eq!(rows_of(&r, &t, ColorSelect::of(&r, 0)), Rows { ps_depth_only: 1, ..Rows::default() });
            }
            // A bit above 13 beside it still refuses, with a colour slot and without.
            let mut r = Regs::new();
            set(&mut r, 0x28034, (64 << 16) | 64);
            set(&mut r, 0x28040, z);
            set(&mut r, 0x28044, s);
            set(&mut r, 0x28000, PS_INVOKE_DISABLE | (1 << 15));
            assert_eq!(targets::decode(&r, ColorSelect::of(&r, 0)), Err(refusal::ATTACHLESS_DB_RENDER_CONTROL));
        }
        // Must change nothing: no plane bound is the discard, not a depth-only draw; a plane bound without the bit is neither.
        let mut r = one_slot(0, 7, 0);
        set(&mut r, 0x28000, PS_INVOKE_DISABLE);
        assert!(!ps_depth_only(&r) && ps_invoke_disabled(&r));
        let mut r = one_slot(0, 7, 0);
        set(&mut r, 0x28040, 3);
        set(&mut r, 0x2801C, (63 << 16) | 63);
        assert!(!ps_depth_only(&r) && !ps_invoke_disabled(&r));
    }

    /// covcb2m, rows ctx-1036 and ctx-1037: every precision of each field counts once per written DCC slot when it is not zero, and nothing
    /// without DCC_ENABLE, with both zero, or on a slot the draw does not write.
    #[test]
    fn covcb2m_dcc_lossy_census_counts_only_a_written_dcc_slot_with_a_precision() {
        for dcc in [0u32, 1] {
            for rgb in 0..16u32 {
                for alpha in 0..16u32 {
                    let mut r = one_slot(dcc << 28, 7, 0);
                    set(&mut r, 0x28C94, 0x20_0000);
                    set(&mut r, 0x28C78, (rgb << 10) | (alpha << 14));
                    let Ok((t, _)) = targets::decode(&r, sel(&r)) else { panic!("dcc {dcc} rgb {rgb} alpha {alpha}: decode refused") };
                    let want = u64::from(dcc == 1 && (rgb | alpha) != 0);
                    assert_eq!(rows_of(&r, &t, sel(&r)).dcc_lossy, want, "dcc {dcc} rgb {rgb} alpha {alpha}");
                    assert_eq!(rows_of(&r, &t, ColorSelect::of(&r, 0)).dcc_lossy, 0, "slot not written");
                }
            }
        }
    }

    #[test]
    fn the_tally_adds_only_what_a_draw_has_and_starts_again() {
        let mut t = Tally::default();
        assert!(t.take().all(|(_, n)| n == 0));
        t.add(Rows { simple_float: [2, 3], bypass: 1, db_inert: 0, ps_off: 0, ps_depth_only: 2, dcc_lossy: 1 });
        t.add(Rows { simple_float: [0, 1], bypass: 0, db_inert: 1, ps_off: 1, ps_depth_only: 1, dcc_lossy: 0 });
        assert_eq!(
            t.take().collect::<Vec<_>>(),
            vec![(SIMPLE_FLOAT_0, 2), (SIMPLE_FLOAT_1, 4), (BLEND_BYPASS_WRITES_SOURCE, 1), (ATTACHLESS_DB_CONTROL_INERT, 1), (PS_INVOKE_DISABLED, 1), (PS_INVOKE_DISABLED_DEPTH_ONLY, 3), (DCC_LOSSY_EXACT, 1)]
        );
        assert!(t.take().all(|(_, n)| n == 0));
    }
}
