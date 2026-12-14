//! The depth-block second forms of a draw's pixel program (covdbs2): which of `forms::kind` a draw needs beyond the colour outputs. Each is a change of
//! the one stored program that the draw's registers ask for, built on the first draw that needs it and kept for the session (`forms`).
//!
//! * `MASK_DROP` (row 74): DB_SHADER_CONTROL.MASK_EXPORT_ENABLE (bit 8) is clear and the program exports a sample mask. The depth block reads no
//!   mask channel then (Mesa `radv_pipeline_graphics`: the bit is set exactly when the program writes the sample mask), so the exported mask changes
//!   no coverage: the form has no `SampleMask` output. (A set bit with no export stays `ps_sample_mask_export`.)
//! * `POST_DEPTH_COV` (row 83): PRE_SHADER_DEPTH_COVERAGE_ENABLE (bit 23) with the coverage input (SPI_PS_INPUT_ENA or ADDR bit 14) on a multisampled
//!   draw whose tests run early (DEPTH_BEFORE_SHADER, bit 12): RADV writes the bit from the SPIR-V `PostDepthCoverage` mode (`radv_shader_graphics.c`), so
//!   the form declares `PostDepthCoverage` (VK_EXT_post_depth_coverage). A one-sample draw has a coverage of one for any fragment that runs, with the
//!   bit either way. A device without the extension is the named stop `post_depth_coverage_unoffered`; late tests stay `post_depth_coverage_unsupported`
//!   (decided with the targets).
//! * `STENCIL_DROP` (rows 70 and 71): the registers' readers of the exported stencil value are none (`targets::stencil_export_form`); the form leaves the
//!   export out of the module where the device offers the extension (a device without it has no export in any module).
//! * `STENCIL_PASS` (L13a, a device without VK_EXT_shader_stencil_export): not decided here, since it is not one of the draw's own kinds. It is the module of
//!   one pass of a stencil export's plan (`targets::stencil_export_plan`: `StencilBitPass`, `StencilClassPass`), built by the recorder, once for each pass, as
//!   `FormKey::with_stencil_pass` of the draw's key with the pass's `pa_form()`. The module has no export (`Spec::stencil_dropped`) and discards the fragments
//!   outside the pass (`PaForm::stencil_bit`, `PaForm::stencil_class`); `kinds` of the draw says nothing of it (the draw's own kinds stay as they are, and the
//!   pass key keeps them). The clearing pass of a bit plan and the class pass of every fragment are the stored module and need no key.
//! * `MRTZ_ALPHA_L0` (row 73): COVERAGE_TO_MASK_ENABLE (bit 7) with alpha to coverage on selects the Z export's alpha for the coverage. Vulkan's alpha to
//!   coverage reads the alpha of the Location 0 output alone, so the form writes the Z export's alpha there; that is the draw the registers ask for
//!   exactly when nothing else reads the colour output's alpha: the program exports colour target 0 as one float class and an alpha through the Z
//!   export, the target 0 write mask has no alpha channel and its blend reads no source alpha. Otherwise the draw keeps `ps_coverage_to_mask`.
//!
//! Cost: a few register reads and ANDs per draw with a pixel program; a form lookup (one hash) only for a draw that needs a kind.

use super::*;
use crate::gpu::native_frame::forms::kind;
use crate::gpu::native_frame::targets::depth_block::{self, DepthResult};

/// DB_SHADER_CONTROL.COVERAGE_TO_MASK_ENABLE.
const COVERAGE_TO_MASK: u32 = 1 << 7;
/// DB_SHADER_CONTROL.MASK_EXPORT_ENABLE.
const MASK_EXPORT: u32 = 1 << 8;
/// DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER.
const DEPTH_BEFORE_SHADER: u32 = 1 << 12;
/// DB_SHADER_CONTROL.PRE_SHADER_DEPTH_COVERAGE_ENABLE.
const PRE_SHADER_DEPTH_COVERAGE: u32 = 1 << 23;

/// Whether the program can take the MRTZ alpha form (the program's half of the row 73 domain): it exports colour target 0 as one float class
/// and an alpha through the Z export. The draw's half is `kinds`.
pub(super) fn mrtz_alpha_domain(p: &StageIo) -> bool {
    p.mrtz_alpha && p.mrt_mask & 1 != 0 && p.mrt_split & 1 == 0 && p.mrt_classes[0] == 1
}

/// Whether a blend factor reads the fragment's source alpha.
fn reads_source_alpha(f: vk::BlendFactor) -> bool {
    matches!(f, vk::BlendFactor::SRC_ALPHA | vk::BlendFactor::ONE_MINUS_SRC_ALPHA | vk::BlendFactor::SRC_ALPHA_SATURATE)
}

/// The depth-block kinds (`forms::kind` bits) of a draw, or the refusal of a draw the registers ask for and no form gives.
pub(super) fn kinds(regs: &Regs, p: &StageIo, tgt: &Targets, facts: &DsFacts, state: &EmitState, sel: ColorSelect, modes: &crate::gpu::offer_modes::Modes) -> Result<u8, &'static str> {
    use super::super::drawstate as ds;
    let shader = targets::ctx(regs, 0x2880C);
    let mut k = 0u8;
    if shader & MASK_EXPORT == 0 && p.writes_sample_mask {
        k |= kind::MASK_DROP;
    }
    if shader & PRE_SHADER_DEPTH_COVERAGE != 0 && shader & DEPTH_BEFORE_SHADER != 0
        && (targets::ctx(regs, 0x286CC) | targets::ctx(regs, 0x286D0)) & (1 << 14) != 0 && tgt.raster.samples > 1
    {
        if !modes.post_depth_coverage {
            return Err(targets::refusal::POST_DEPTH_COVERAGE_UNOFFERED);
        }
        k |= kind::POST_DEPTH_COV;
    }
    if p.writes_stencil && modes.stencil_export && let Some(d) = tgt.depth.as_ref()
        && targets::stencil_export_form(regs, modes, facts, d.has_depth, d.has_stencil)? == targets::stencil_export::Form::Drop
    {
        k |= kind::STENCIL_DROP;
    }
    if shader & COVERAGE_TO_MASK != 0 && ds::alpha_to_mask_on(targets::ctx(regs, 0x28B70), shader) {
        let b = &state.colors[0];
        let alone = mrtz_alpha_domain(p)
            && tgt.colors[0].is_some()
            && sel.mask(0) & 8 == 0
            && !(b.enable && [b.color.0, b.color.1, b.alpha.0, b.alpha.1].into_iter().any(reads_source_alpha));
        if !alone {
            return Err(ds::refusal::PS_COVERAGE_TO_MASK);
        }
        k |= kind::MRTZ_ALPHA_L0;
    }
    Ok(k)
}

/// The draw state of the DB_RENDER_CONTROL clears (rows 1 and 2, `targets::depth_block::clear_refusal` is the domain): the depth test on with ALWAYS and the
/// depth write on (the viewport's depth range is [c, c], `state_of_faces_inner`), the stencil replaced by `stencil_clear` (`EmitState::clear_stencil`).
pub(super) fn apply_clear(state: &mut EmitState, facts: &DsFacts, stencil_clear: u32) {
    if facts.clear_z {
        state.depth_test = true;
        state.depth_write = true;
        state.depth_compare = vk::CompareOp::ALWAYS;
    }
    if facts.clear_s {
        state.clear_stencil(stencil_clear);
    }
}

/// The draw state of a depth result that moves the colour write (rows 68 and 69, `depth_block::depth_result_form`): the depth test off (colour for every
/// fragment, no depth write was asked) or the compare inverted (colour for the failing fragments only). `Split` is two states (`split_depth_result`).
pub(super) fn apply_depth_result(form: DepthResult, dctl: u32, state: &mut EmitState) -> Result<(), &'static str> {
    match form {
        DepthResult::Plain | DepthResult::Split => {}
        DepthResult::TestOff => {
            state.depth_test = false;
            state.depth_write = false;
        }
        DepthResult::Invert => {
            state.depth_compare = tables::compare_op(depth_block::inverse_compare(dctl >> 4)).map_err(|_| crate::gpu::native_frame::drawstate::refusal::STENCIL_OP)?;
        }
    }
    Ok(())
}

/// The two draws of a colour write on a depth pass or fail with the depth write on (`DepthResult::Split`): the colour draw (no depth test, no depth write) and the
/// depth-only draw (the game's test and write, every colour write mask 0). The caller checked that no stage writes memory (it runs twice).
pub(super) fn split_depth_result(state: EmitState) -> (EmitState, EmitState) {
    let mut depth = state.clone();
    for slot in depth.colors.iter_mut() {
        slot.write_mask = vk::ColorComponentFlags::empty();
    }
    let mut colour = state;
    colour.depth_test = false;
    colour.depth_write = false;
    (colour, depth)
}
